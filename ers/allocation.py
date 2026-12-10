"""Assign responders to incidents over time.

Course concept: **constraint satisfaction (backtracking + MRV + forward
checking)** driven by an **event-based simulation** that respects the
no-look-ahead rule.

Two layers:

1. *Event-driven simulation* (`run_simulation`). Incidents become known only
   when the release source returns them (``release_until(t)``, asked every
   second of the day), and responders free up only at the end of their job. We
   process decision moments in increasing time; at each one we know only what
   has happened so far — never the future. A decision is made only when
   something changed: an incident was released, a responder became free, or a
   shift started.

2. *CSP at each decision moment* (`solve_event_csp`). Variables are the
   currently-open incidents. Each variable's domain is the set of *teams*: minimal
   sets of free responders that together have all required skills and can all
   reach the incident (plus the option of leaving it unassigned). A single-skill
   incident, or a responder with every needed skill, gives a team of one.
   The deadline is a *soft* constraint: a team that would arrive late is still a
   valid value, it is just ranked below on-time teams. The only hard constraint
   between variables is that a responder serves at most one incident. We solve
   with backtracking, using MRV for variable ordering, value ordering (on-time
   first, then the fastest team, then the shortest total travel), and forward
   checking to prune every member of a chosen team from the other domains.
   Among complete assignments we keep the best by, in order: served priority,
   priority served *on time*, total lateness, total response time, total
   travel time (the last three: lower is better).

Multi-skill incidents (Assignment 2):

- The whole team is dispatched at the same decision moment; nobody is sent
  until a full team is free.
- An incident counts as reached when its *last* team member arrives (all skills
  on scene). Lateness and "deadline met" use that moment, the work
  (``time_required``) starts then, and every member stays busy until it ends.

Shifts (Assignment 2): being *free* (not busy with a job, tracked here in
``free_at``) and being *on duty* (inside a shift from the public roster) are
checked separately. Only responders that are free **and** on duty can be
dispatched.

- A responder must be on duty at departure. Overtime is allowed to finish a
  job, but only up to ``MAX_OVERTIME`` seconds after the shift ends: a job that
  is expected to be done later is not started (for a team: for every member).
- Every shift starts at the responder's station (``start_location``); the drive
  back during the (2-hour) off-duty gap is not modelled.
- Every shift start is a decision moment, because responders come on duty then.

Policy for incidents no free, capable team can reach in time: **wait if on
time is still possible, otherwise serve late.**

- *Wait:* if a team that includes a responder that is busy or off duty right
  now could still be complete on time (it departs together once its last member is free;
  that time + the slowest member's route ≤ deadline; an off-duty member can
  depart at its next shift start, from its station), the incident only accepts
  on-time teams at this moment. It stays open and is reconsidered at the next
  decision moment (e.g. when that responder frees). This keeps free responders
  available for incidents they can reach on time, instead of tying them up on a
  late job. For a single-skill incident the team is one busy responder, which
  is exactly the Assignment 1 rule.
- *Serve late:* if no team — free or busy — can still make the deadline,
  the best free team is dispatched immediately; waiting would only make the
  arrival later.

Repositioning (Phase B, only when a ``repositioner`` is given): every
``period`` seconds, idle responders may be sent to the station of a region
where the demand forecast expects more incidents (see ``ers.reposition``).
A move can be interrupted, but only at a node: while driving between two
nodes the responder counts as busy until the next node (``free_at`` = its
arrival there, ``location`` = that node), so the wait rule can already count
on it. At every node it is free and the CSP may dispatch it from there; the
move is then cut at that node. Otherwise it drives on to the next node.

This uses only what is known at time ``now`` (current busy times and
locations), so the no-look-ahead rule still holds. An incident is never left
open while a team that could serve it stays idle (serving more priority weight
is the CSP's first criterion, and the search is exhaustive).

Known limitation, starvation: an incident can still end unhandled even though
capable teams exist. With strict priority, higher-priority incidents can take
every team that could serve a Low incident at every decision moment, until all
shifts end. Also, incidents released shortly before the last shifts end may
find nobody left. (Without shifts, as in the Assignment 1 scenarios, an
incident ends unhandled only if no capable responder can ever reach it.)
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Optional, Tuple

from .data_loader import Incident, Responder, Scenario
from .graph import PlanningGraph
from .release import DAY_LENGTH, CsvReplay
from .search import a_star

# Priority weights used when scoring a set of served incidents. A more urgent
# incident is worth strictly more than any number of less urgent ones at the
# next level down in these scenarios (domains are small), which encodes "prefer
# higher priority".
PRIORITY_WEIGHT: Dict[str, float] = {
    "Critical": 1000.0,
    "High": 100.0,
    "Medium": 10.0,
    "Low": 1.0,
}

# Overtime limit in seconds. A responder may finish a job after its shift ends,
# but a job is only started if it is expected to be done at most MAX_OVERTIME
# after the end of the shift. 1362 s (22.7 min) is the median job length
# (departure -> work done) over the 96 training days (seed 42), measured with
# the planner before shifts were enforced.
MAX_OVERTIME = 1362.0


@dataclass
class Assignment:
    """One responder→incident assignment with its route and timing.

    A multi-skill incident served by a team gives one Assignment per member,
    all with the same ``start_time`` and ``team_arrival_time``.
    """

    responder_id: str
    incident_id: str
    path: List[str]
    start_time: float         # departure time = the decision moment ("time" in plan.json)
    travel_time: float        # this member's expected travel time along its route
    arrival_time: float       # when this member arrives: start_time + travel_time
    team_arrival_time: float  # when the last member arrives: all skills on scene
    deadline: float           # the incident's absolute deadline (for stats/validation)

    @property
    def meets_deadline(self) -> bool:
        """The deadline counts for the whole team: all skills must be on scene."""
        return self.team_arrival_time <= self.deadline + 1e-9


@dataclass
class AllocationResult:
    assignments: List[Assignment]
    unhandled_incident_ids: List[str]
    released_incidents: List[Incident]  # every incident released, in release order
    moves: Optional[List["Move"]] = None  # None when no repositioner was used


@dataclass(frozen=True)
class Move:
    """A reposition trip, as actually driven.

    ``path`` ends where the responder stopped: the standby station, or the
    node where a dispatch interrupted the move (``interrupted`` is then True).
    """

    responder_id: str
    path: List[str]
    start_time: float
    arrival_time: float
    target_region: str
    interrupted: bool


# One way to serve an incident at a decision moment: a team with one route per
# member. The three tuples are in the same member order.
@dataclass
class _Candidate:
    responder_ids: Tuple[str, ...]
    paths: Tuple[List[str], ...]
    travel_times: Tuple[float, ...]
    arrival_time: float    # when the LAST member arrives = now + max(travel_times)
    lateness: float        # max(0, arrival_time - deadline); 0 means on time

    @property
    def on_time(self) -> bool:
        return self.lateness <= 1e-9

    @property
    def total_travel(self) -> float:
        """Driving time summed over all members (responder-seconds on the road)."""
        return sum(self.travel_times)


class _RouteCache:
    """Memoises A* routes; the graph is static so (from, to) → route is stable."""

    def __init__(self, graph: PlanningGraph):
        self._graph = graph
        self._cache: Dict[Tuple[str, str], Optional[Tuple[List[str], float]]] = {}

    def route(self, frm: str, to: str) -> Optional[Tuple[List[str], float]]:
        if (frm, to) not in self._cache:
            self._cache[(frm, to)] = a_star(self._graph, frm, to)
        return self._cache[(frm, to)]


def _candidates_for_incident(
    incident: Incident,
    free_responder_ids: List[str],
    locations: Dict[str, str],
    responders_by_id: Dict[str, Responder],
    now: float,
    routes: _RouteCache,
    on_time_only: bool = False,
) -> List[_Candidate]:
    """Feasible teams for one incident at time ``now``.

    ``free_responder_ids`` must be free *and* on duty at ``now``. A team is
    feasible if it is a *minimal* set of them that together have every required
    skill, every member has a route to the incident, and the job is expected to
    be done within every member's overtime limit.
    Arriving after the deadline does *not* exclude it (soft constraint); its
    lateness is recorded instead, unless ``on_time_only`` is set, which is used
    when the incident should wait for a busy responder that can still be on
    time. Ordered on-time first, then fastest team, then shortest total travel.
    """
    needed = incident.required_capabilities

    # Responders that bring at least one needed skill and can reach the incident.
    # Kept in the order of free_responder_ids, so ties are broken as before.
    useful: Dict[str, Tuple[List[str], float]] = {}
    for rid in free_responder_ids:
        if responders_by_id[rid].capabilities & needed:
            route = routes.route(locations[rid], incident.location)
            if route is not None:
                useful[rid] = route

    out: List[_Candidate] = []
    # A minimal team never has more members than there are needed skills: every
    # member must bring at least one skill that no other member has.
    for size in range(1, len(needed) + 1):
        for team in combinations(useful, size):
            if not _is_minimal_team(team, needed, responders_by_id):
                continue
            paths = tuple(useful[rid][0] for rid in team)
            travels = tuple(useful[rid][1] for rid in team)
            arrival = now + max(travels)  # all depart now; the last one decides
            finish = arrival + incident.time_required
            if not all(
                _within_overtime(responders_by_id[rid], now, finish) for rid in team
            ):
                continue  # would be done too long after a member's shift ends
            lateness = max(0.0, arrival - incident.deadline)
            if on_time_only and lateness > 1e-9:
                continue  # this incident waits for an on-time responder instead
            out.append(_Candidate(team, paths, travels, arrival, lateness))
    # On-time teams first, then the fastest team, then the least total driving.
    out.sort(key=lambda c: (not c.on_time, c.arrival_time, c.total_travel))
    return out


def _within_overtime(responder: Responder, depart: float, finish: float) -> bool:
    """True if a job departing at ``depart`` and done at ``finish`` is allowed.

    The responder must be on duty at departure, and the job must be done at
    most MAX_OVERTIME seconds after the end of that shift.
    """
    end = responder.shift_end(depart)
    return end is not None and finish <= end + MAX_OVERTIME + 1e-9


def _next_departure(
    responder: Responder, t_free: float, location: str, now: float
) -> Optional[Tuple[float, str]]:
    """Earliest (time, place) from which the responder can depart, seen at ``now``.

    Free and on duty: now, from where it is. Busy: when its job ends, if it is
    still on duty then. Otherwise: at its next shift start, from its station
    (every shift starts at the station). None if no later shift exists.
    """
    t = max(t_free, now)
    if responder.on_duty(t):
        return t, location
    start = responder.next_shift_start(t)
    if start is None:
        return None
    return start, responder.start_location


def _is_minimal_team(
    team: Tuple[str, ...], needed: frozenset, responders_by_id: Dict[str, Responder]
) -> bool:
    """True if the team has every needed skill and no member can be left out."""

    def covers(members) -> bool:
        skills = set()
        for rid in members:
            skills |= responders_by_id[rid].capabilities
        return needed <= skills

    if not covers(team):
        return False
    # Minimal: leaving out any single member must lose a needed skill.
    return all(not covers([m for m in team if m != left_out]) for left_out in team)


def solve_event_csp(
    open_incidents: List[Incident],
    free_responder_ids: List[str],
    locations: Dict[str, str],
    responders_by_id: Dict[str, Responder],
    now: float,
    routes: _RouteCache,
    waiting_ids: frozenset = frozenset(),
) -> Dict[str, _Candidate]:
    """Backtracking CSP: choose responders for the open incidents at time ``now``.

    ``waiting_ids`` are incidents that may only take an on-time responder this
    round (a busy responder could still reach them on time later).

    Returns a mapping ``incident_id -> chosen _Candidate`` for the incidents that
    get served this round. Incidents left out are simply not in the mapping.
    """
    # Build each incident's domain (feasible candidates) once; forward checking
    # will prune responders from these as the search assigns them.
    domains: Dict[str, List[_Candidate]] = {
        inc.id: _candidates_for_incident(
            inc, free_responder_ids, locations, responders_by_id, now, routes,
            on_time_only=inc.id in waiting_ids,
        )
        for inc in open_incidents
    }
    incident_by_id = {inc.id: inc for inc in open_incidents}

    best_choice: Dict[str, _Candidate] = {}
    best_score: Tuple[float, ...] = (-1.0, 0.0, 0.0, 0.0, 0.0)

    def score(choice: Dict[str, _Candidate]) -> Tuple[float, ...]:
        # Compared lexicographically (tuples compare element by element):
        # 1. serve as much (priority-weighted) as possible, late or not;
        # 2. of that, have as much priority as possible arrive on time;
        # 3. then minimise total lateness, 4. then total response time (until
        # the whole team is there), 5. then total travel of all members.
        # Quantities to minimise are negated so that "bigger is better".
        served = sum(PRIORITY_WEIGHT[incident_by_id[iid].priority] for iid in choice)
        on_time = sum(
            PRIORITY_WEIGHT[incident_by_id[iid].priority]
            for iid, c in choice.items()
            if c.on_time
        )
        total_lateness = sum(c.lateness for c in choice.values())
        total_response = sum(c.arrival_time - now for c in choice.values())
        total_travel = sum(c.total_travel for c in choice.values())
        return (served, on_time, -total_lateness, -total_response, -total_travel)

    def backtrack(
        remaining: List[str], used: set, choice: Dict[str, _Candidate]
    ) -> None:
        nonlocal best_choice, best_score
        if not remaining:
            s = score(choice)
            if s > best_score:
                best_score = s
                best_choice = dict(choice)
            return

        # MRV: branch on the incident with the fewest still-available candidates.
        # Forward checking: a team is only available if none of its members is
        # already used by another incident in this partial assignment.
        def available(iid: str) -> List[_Candidate]:
            return [c for c in domains[iid] if used.isdisjoint(c.responder_ids)]

        iid = min(remaining, key=lambda i: len(available(i)))
        rest = [i for i in remaining if i != iid]

        # Value ordering: try feasible teams (on time, then fastest) via forward
        # checking, then the option of leaving this incident unassigned.
        for cand in available(iid):
            choice[iid] = cand
            used.update(cand.responder_ids)
            backtrack(rest, used, choice)
            used.difference_update(cand.responder_ids)
            del choice[iid]

        # Leave this incident unassigned this round.
        backtrack(rest, used, choice)

    backtrack(list(domains.keys()), set(), {})
    return best_choice


def busy_team_can_be_on_time(
    incident: Incident,
    free_at: Dict[str, float],
    locations: Dict[str, str],
    responders_by_id: Dict[str, Responder],
    now: float,
    routes: _RouteCache,
) -> bool:
    """True if a team with a busy or off-duty member could still be on time.

    For each responder we know, from ``_next_departure``, when and where it can
    depart next: when its current job ends, or at its next shift start (the
    roster is public). A team departs together once its last member can, so it
    is complete at that moment + the slowest member's route time. If that is
    still by the deadline (and within every member's overtime limit), the
    incident is worth waiting for. Teams that can all depart now are skipped:
    the CSP itself already considers them. Uses only information known at
    ``now`` (no look-ahead).
    """
    needed = incident.required_capabilities

    # Responders that bring a needed skill and can reach the incident:
    # rid -> (time it can depart, travel time to the incident).
    useful: Dict[str, Tuple[float, float]] = {}
    for rid, t_free in free_at.items():
        responder = responders_by_id[rid]
        if not responder.capabilities & needed:
            continue
        departure = _next_departure(responder, t_free, locations[rid], now)
        if departure is None:
            continue  # no shift left today
        t_depart, place = departure
        route = routes.route(place, incident.location)
        if route is not None:
            useful[rid] = (t_depart, route[1])

    for size in range(1, len(needed) + 1):
        for team in combinations(useful, size):
            if all(useful[rid][0] <= now for rid in team):
                continue  # all can depart now: handled by the CSP itself
            if not _is_minimal_team(team, needed, responders_by_id):
                continue
            depart = max(useful[rid][0] for rid in team)  # last member ready
            # Every member must still be in the shift in which it is first
            # ready, so the whole team is on duty together at departure.
            if any(
                responders_by_id[rid].shift_end(useful[rid][0])
                != responders_by_id[rid].shift_end(depart)
                for rid in team
            ):
                continue
            arrival = depart + max(useful[rid][1] for rid in team)
            finish = arrival + incident.time_required
            if not all(
                _within_overtime(responders_by_id[rid], depart, finish) for rid in team
            ):
                continue
            if arrival <= incident.deadline + 1e-9:
                return True
    return False


def run_simulation(
    scenario: Scenario, graph: PlanningGraph, source=None, day_length: float = DAY_LENGTH,
    repositioner=None,
) -> AllocationResult:
    """Event-driven allocation over the whole incident stream.

    Incidents only enter through ``source.release_until(t)`` (a ``CsvReplay``
    or ``GeneratorSource``). Without a source, the scenario's incidents.csv is
    replayed; ``scenario.incidents`` is then only used to build that replay,
    never read by the loop. The source is asked every whole second up to
    ``day_length``; after that the simulation only finishes the jobs it has.

    With a ``repositioner`` (Phase B), idle responders may also be moved; see
    the module docstring. Without one, nothing about the plan changes.
    """
    responders_by_id = {r.id: r for r in scenario.responders}
    if source is None:
        source = CsvReplay(scenario.incidents)
    routes = _RouteCache(graph)

    # Mutable responder state: when each is next free, and where it currently is.
    free_at: Dict[str, float] = {r.id: r.free_at for r in scenario.responders}
    locations: Dict[str, str] = {r.id: r.start_location for r in scenario.responders}

    released: Dict[str, Incident] = {}  # every incident released so far, by id
    assigned_incident_ids: set = set()
    assignments: List[Assignment] = []

    # Internal events: responder free-up times and shift starts. New free-up
    # times are pushed as assignments are made. Incident arrivals are NOT
    # known in advance: they are found by asking the source every second.
    event_heap: List[float] = []
    seen_times: set = set()

    def push_time(t: float) -> None:
        if t not in seen_times:
            seen_times.add(t)
            heapq.heappush(event_heap, t)

    for r in scenario.responders:
        push_time(r.free_at)

    # Reposition moves in progress: responder id -> (path, node times, index of
    # the node it is driving to or standing at, target region).
    moving: Dict[str, list] = {}
    moves: List[Move] = []
    reposition_times = set()
    if repositioner is not None:
        t = 0.0
        while t < day_length:
            reposition_times.add(t)
            push_time(t)
            t += repositioner.config.period

    def finish_move(rid: str, interrupted: bool) -> None:
        path, times, idx, target = moving.pop(rid)
        moves.append(Move(rid, path[: idx + 1], times[0], times[idx], target, interrupted))

    # Every shift start is a decision moment: responders come on duty then.
    shift_starts: Dict[float, List[str]] = {}
    for r in scenario.responders:
        for start, _ in r.shifts:
            shift_starts.setdefault(start, []).append(r.id)
            push_time(start)

    next_poll = 0.0  # next whole second at which to ask the source
    while True:
        # The next moment: the next internal event or the next poll second.
        next_event = event_heap[0] if event_heap else math.inf
        poll_time = next_poll if next_poll <= day_length else math.inf
        now = min(next_event, poll_time)
        if now == math.inf:
            break  # the day is over and no job is still running

        internal_event = False
        while event_heap and event_heap[0] <= now:
            heapq.heappop(event_heap)
            internal_event = True
        seen_times.add(now)  # a later push of this same time adds no new moment
        if now == poll_time:
            next_poll += 1.0

        new_incidents = source.release_until(now)
        for inc in new_incidents:
            released[inc.id] = inc
        if not new_incidents and not internal_event:
            continue  # nothing changed since the last decision

        # Every shift starts at the responder's station. (A responder still
        # busy at its shift start, which cannot happen with 2-hour breaks and
        # the overtime limit, keeps its location until it is free.)
        for rid in shift_starts.get(now, []):
            if free_at[rid] <= now:
                locations[rid] = responders_by_id[rid].start_location

        open_incidents = [
            inc for inc in released.values() if inc.id not in assigned_incident_ids
        ]
        # Free (no job) and on duty (in a shift) are checked separately.
        free_responder_ids = [
            rid
            for rid, t in free_at.items()
            if t <= now and responders_by_id[rid].on_duty(now)
        ]

        dispatched: set = set()
        if open_incidents and free_responder_ids:
            # Incidents that should wait: a team with a busy member can still be
            # on time. Waiting is safe because every busy responder's free-up time
            # is already a decision moment, so the incident will be reconsidered then.
            waiting_ids = frozenset(
                inc.id
                for inc in open_incidents
                if busy_team_can_be_on_time(
                    inc, free_at, locations, responders_by_id, now, routes
                )
            )

            choice = solve_event_csp(
                open_incidents, free_responder_ids, locations, responders_by_id, now,
                routes, waiting_ids,
            )

            for iid, cand in choice.items():
                incident = released[iid]
                # The work starts once the whole team is on scene; every member is
                # occupied until it is done and then stays at the incident.
                finish = cand.arrival_time + incident.time_required
                for rid, path, travel in zip(cand.responder_ids, cand.paths, cand.travel_times):
                    if rid in moving:
                        finish_move(rid, interrupted=True)  # dispatched from this node
                    assignments.append(
                        Assignment(
                            responder_id=rid,
                            incident_id=iid,
                            path=path,
                            start_time=now,
                            travel_time=travel,
                            arrival_time=now + travel,
                            team_arrival_time=cand.arrival_time,
                            deadline=incident.deadline,
                        )
                    )
                    free_at[rid] = finish
                    locations[rid] = incident.location
                    dispatched.add(rid)
                assigned_incident_ids.add(iid)
                push_time(finish)  # the team may take other incidents after finishing

        # Moving responders standing at a node and not dispatched drive on.
        for rid in sorted(moving):
            path, times, idx, target = moving[rid]
            if free_at[rid] > now:
                continue  # still between two nodes
            if idx == len(path) - 1:
                finish_move(rid, interrupted=False)  # arrived at the standby station
            else:
                moving[rid][2] = idx + 1
                locations[rid] = path[idx + 1]
                free_at[rid] = times[idx + 1]
                push_time(times[idx + 1])

        if now in reposition_times:
            idle_ids = [
                rid for rid in free_responder_ids if rid not in dispatched and rid not in moving
            ]
            open_now = [inc for inc in open_incidents if inc.id not in assigned_incident_ids]
            heading_to = {rid: state[3] for rid, state in moving.items()}
            decided = repositioner.decide(
                now, released.values(), idle_ids, heading_to, locations,
                responders_by_id, open_now, routes,
            )
            for rid, (path, target) in sorted(decided.items()):
                times = [now]
                elapsed = 0.0
                for u, v in zip(path, path[1:]):
                    elapsed += graph.costs[(u, v)]
                    times.append(now + elapsed)
                moving[rid] = [path, times, 1, target]
                locations[rid] = path[1]
                free_at[rid] = times[1]
                push_time(times[1])

    unhandled = [iid for iid in released if iid not in assigned_incident_ids]
    return AllocationResult(
        assignments=assignments,
        unhandled_incident_ids=unhandled,
        released_incidents=list(released.values()),
        moves=moves if repositioner is not None else None,
    )
