"""Independent validation of a plan against a scenario.

This module deliberately does **not** trust the planner's internal state. Given
only a scenario and a ``plan.json``-shaped list, it re-derives the road beliefs
and the blocked set, groups the plan lines per incident into one *team*, and
checks every operational constraint:

- every responder and incident exists;
- the path starts at the responder's current location and ends at the incident;
  a responder that was free at the start of a shift is back at its station;
- every step of the path is an existing road, and no road believed blocked is used;
- together the team has every required skill;
- all members depart at the same time, and no responder appears twice;
  so each incident is served by at most one team;
- the start time is >= the incident timestamp and >= the responder's free time
  (a member is busy until the whole team is on scene + ``time_required``), so a
  responder never has two overlapping assignments;
- every member is on duty at departure;
- whether the deadline is met by the whole team (reported, not required).

A reposition move (Phase B) is a line with ``incident_id`` null. It is checked
like a job without work on scene: the responder exists and is on duty at
departure, departs no earlier than it is free, the path starts where it is and
uses only existing, non-blocked roads. Afterwards it stands at the last node of
the path and is free from its arrival there.

The overtime limit is the planner's own policy, not a rule of the assignment,
so it is not checked here; statistics.txt reports the overtime instead.

Limitation: arrival times (and therefore deadline checks) are recomputed from
the same *expected* cost model the planner uses, so the validator confirms
internal consistency and constraint satisfaction, not what would happen under a
specific real road outcome.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .bayes import compute_road_status_beliefs
from .data_loader import Scenario, load_scenario
from .graph import PlanningGraph, PlanningParams, build_planning_graph
from .hmm import compute_traffic_beliefs


@dataclass
class AssignmentCheck:
    incident_id: Optional[str]  # None for a reposition move
    responder_id: str
    errors: List[str] = field(default_factory=list)
    arrival_time: Optional[float] = None       # this member's arrival
    team_arrival_time: Optional[float] = None  # the last member's arrival
    meets_deadline: Optional[bool] = None      # judged on the team's arrival

    @property
    def ok(self) -> bool:
        return not self.errors


@dataclass
class ValidationReport:
    checks: List[AssignmentCheck]
    global_errors: List[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not self.global_errors and all(c.ok for c in self.checks)

    def summary(self) -> str:
        lines = [f"Plan validation: {'VALID' if self.valid else 'INVALID'}"]
        for err in self.global_errors:
            lines.append(f"  [global] {err}")
        for c in self.checks:
            status = "ok" if c.ok else "FAIL"
            deadline = (
                "n/a"
                if c.meets_deadline is None
                else ("met" if c.meets_deadline else "MISSED")
            )
            target = "reposition move" if c.incident_id is None else c.incident_id
            lines.append(
                f"  [{status}] {c.responder_id} -> {target} "
                f"(deadline {deadline})"
            )
            for err in c.errors:
                lines.append(f"      - {err}")
        return "\n".join(lines)


def build_graph_for(scenario: Scenario, params: PlanningParams = PlanningParams()) -> PlanningGraph:
    status = compute_road_status_beliefs(scenario)
    traffic = compute_traffic_beliefs(scenario)
    return build_planning_graph(scenario, status, traffic, params)


def validate_plan(
    scenario: Scenario,
    plan: List[dict],
    params: PlanningParams = PlanningParams(),
) -> ValidationReport:
    """Validate a plan (list of assignment dicts) against a scenario."""
    graph = build_graph_for(scenario, params)
    responders = {r.id: r for r in scenario.responders}
    incidents = {i.id: i for i in scenario.incidents}

    report = ValidationReport(checks=[])

    # Per-responder running state, to check availability and overlaps in time.
    current_location: Dict[str, str] = {r.id: r.start_location for r in scenario.responders}
    free_time: Dict[str, float] = {r.id: r.free_at for r in scenario.responders}

    # One team per incident: group the plan lines by incident. Reposition
    # moves (incident_id null) are checked one by one.
    teams: Dict[str, List[dict]] = {}
    moves: List[dict] = []
    for entry in plan:
        if entry.get("incident_id") is None:
            moves.append(entry)
        else:
            teams.setdefault(entry.get("incident_id"), []).append(entry)

    # Process teams and moves in departure-time order, as they would occur.
    def first_departure(iid: str) -> float:
        return min(float(e.get("time", 0.0)) for e in teams[iid])

    steps = [((first_departure(i), 0, str(i)), i, None) for i in teams]
    steps += [((float(m.get("time", 0.0)), 1, str(k)), None, m) for k, m in enumerate(moves)]
    for _, iid, move in sorted(steps, key=lambda s: s[0]):
        if move is not None:
            report.checks.append(
                _check_move(move, scenario, graph, responders, current_location, free_time)
            )
            continue
        entries = teams[iid]
        checks = [
            AssignmentCheck(incident_id=iid, responder_id=e.get("responder_id"))
            for e in entries
        ]
        report.checks.extend(checks)

        if iid not in incidents:
            for c in checks:
                c.errors.append(f"unknown incident '{iid}'")
            continue
        incident = incidents[iid]

        # --- team-level checks (reported on every member's line) -------------
        team_errors: List[str] = []
        member_ids = [e.get("responder_id") for e in entries]
        if len(set(member_ids)) != len(member_ids):
            team_errors.append("a responder is listed more than once for this incident")
        if len({float(e.get("time", 0.0)) for e in entries}) != 1:
            team_errors.append(
                "team members depart at different times: incident served more than once"
            )
        skills = set()
        for rid in member_ids:
            if rid in responders:
                skills |= responders[rid].capabilities
        missing = incident.required_capabilities - skills
        if missing:
            team_errors.append(f"team lacks required skill(s) {sorted(missing)}")
        for c in checks:
            c.errors.extend(team_errors)

        # --- member-level checks ---------------------------------------------
        for entry, check in zip(entries, checks):
            rid = entry.get("responder_id")
            path = entry.get("path", [])
            start = float(entry.get("time", 0.0))
            if rid not in responders:
                check.errors.append(f"unknown responder '{rid}'")
                continue
            responder = responders[rid]

            # Free vs on duty: both are needed at departure.
            if not responder.on_duty(start):
                check.errors.append(f"off duty at departure ({start})")
            if start < incident.timestamp - 1e-9:
                check.errors.append(
                    f"starts at {start} before incident timestamp {incident.timestamp}"
                )
            if start < free_time[rid] - 1e-9:
                check.errors.append(
                    f"starts at {start} before responder free at {free_time[rid]}"
                )

            # Where is the responder? Back at its station if a shift started
            # while it was free (every shift starts at the station).
            location = current_location[rid]
            if any(free_time[rid] <= s <= start for s, _ in responder.shifts):
                location = responder.start_location

            # Path endpoints.
            if not path:
                check.errors.append("empty path")
                continue
            if path[0] != location:
                check.errors.append(f"path starts at {path[0]}, responder is at {location}")
            if path[-1] != incident.location:
                check.errors.append(
                    f"path ends at {path[-1]}, incident is at {incident.location}"
                )

            # Every step is a real, non-blocked road; accumulate travel time.
            travel = 0.0
            for u, v in zip(path, path[1:]):
                key = (u, v)
                if key not in scenario.graph.roads:
                    check.errors.append(f"road {u}->{v} does not exist")
                    continue
                if key in graph.blocked:
                    check.errors.append(f"road {u}->{v} is believed blocked")
                travel += graph.costs.get(key, 0.0)
            check.arrival_time = start + travel

        # --- the team arrives when its last member arrives ---------------------
        arrivals = [c.arrival_time for c in checks]
        if all(a is not None for a in arrivals):
            team_arrival = max(arrivals)
            for c in checks:
                c.team_arrival_time = team_arrival
                c.meets_deadline = team_arrival <= incident.deadline + 1e-9
            if all(c.ok for c in checks):
                # Every member is busy until the team's work is done, then
                # stays at the incident.
                for rid in member_ids:
                    free_time[rid] = team_arrival + incident.time_required
                    current_location[rid] = incident.location

    return report


def _check_move(entry, scenario, graph, responders, current_location, free_time) -> AssignmentCheck:
    """Check one reposition move and, if it is valid, update the responder state."""
    rid = entry.get("responder_id")
    check = AssignmentCheck(incident_id=None, responder_id=rid)
    path = entry.get("path", [])
    start = float(entry.get("time", 0.0))
    if rid not in responders:
        check.errors.append(f"unknown responder '{rid}'")
        return check
    responder = responders[rid]
    if not responder.on_duty(start):
        check.errors.append(f"off duty at departure ({start})")
    if start < free_time[rid] - 1e-9:
        check.errors.append(f"starts at {start} before responder free at {free_time[rid]}")
    location = current_location[rid]
    if any(free_time[rid] <= s <= start for s, _ in responder.shifts):
        location = responder.start_location
    if len(path) < 2:
        check.errors.append("a move needs a path of at least two nodes")
        return check
    if path[0] != location:
        check.errors.append(f"path starts at {path[0]}, responder is at {location}")
    travel = 0.0
    for u, v in zip(path, path[1:]):
        key = (u, v)
        if key not in scenario.graph.roads:
            check.errors.append(f"road {u}->{v} does not exist")
            continue
        if key in graph.blocked:
            check.errors.append(f"road {u}->{v} is believed blocked")
        travel += graph.costs.get(key, 0.0)
    check.arrival_time = start + travel
    if check.ok:
        free_time[rid] = start + travel
        current_location[rid] = path[-1]
    return check


def validate_plan_file(scenario_folder: str, plan_path: str) -> ValidationReport:
    """Convenience wrapper: load a scenario and a plan.json file, then validate."""
    import json

    scenario = load_scenario(scenario_folder)
    with open(plan_path, "r", encoding="utf-8") as fh:
        plan = json.load(fh)
    return validate_plan(scenario, plan)
