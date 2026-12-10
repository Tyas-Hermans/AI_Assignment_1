"""Compute the performance statistics written to ``statistics.txt``.

Definitions are written into the file itself so the output is self-documenting
(the assignment asks us to state how each statistic is computed and the units).
The first five lines keep the Assignment 1 format; the Assignment 2 figures
(teams, per-priority deadlines, overtime) follow below them.
"""

from __future__ import annotations

from typing import Dict, List

from .allocation import Assignment
from .data_loader import PRIORITY_RANK
from .planner import PlanResult

# Fixed metric definitions, echoed into statistics.txt.
_DEFINITIONS = (
    "Definitions:\n"
    "  * Times are in seconds.\n"
    "  * An incident is handled by one team: one or more responders that\n"
    "    together have every required skill and depart at the same time.\n"
    "  * Response time of a handled incident = the time the LAST team member\n"
    "    arrives (all skills on scene) - incident timestamp.\n"
    "  * First-on-scene time = the time the FIRST team member arrives - incident\n"
    "    timestamp. For a one-responder team both are equal.\n"
    "  * Averages are taken over handled incidents.\n"
    "  * Deadlines met = incidents whose whole team arrived <= deadline, as a\n"
    "    percentage of ALL incidents (per priority: of all incidents with that\n"
    "    priority). The planner also dispatches teams that will arrive late (a\n"
    "    missed deadline is not skipped), so late arrivals count as missed. An\n"
    "    incident that stays unhandled also counts as a missed deadline.\n"
    "  * A responder job = one responder's part of one incident. It ends when\n"
    "    the team's work is done (team arrival + time_required). Overtime of a\n"
    "    job = how long it ends after the shift in which it departed.\n"
)


# The priorities from most to least urgent.
PRIORITIES: List[str] = sorted(PRIORITY_RANK, key=PRIORITY_RANK.get)


def group_teams(result: PlanResult) -> Dict[str, List[Assignment]]:
    """incident id -> the assignments of its team (one per member)."""
    teams: Dict[str, List[Assignment]] = {}
    for a in result.assignments:
        teams.setdefault(a.incident_id, []).append(a)
    return teams


def compute_metrics(result: PlanResult) -> dict:
    """All statistics of one plan result as numbers.

    Used by statistics.txt (``build_statistics``) and by evaluate.py, so a
    figure is always computed in exactly one way.
    """
    incidents = result.scenario.incidents
    incident_by_id = {i.id: i for i in incidents}
    responder_by_id = {r.id: r for r in result.scenario.responders}
    teams = group_teams(result)

    handled = len(teams)
    response = [
        members[0].team_arrival_time - incident_by_id[iid].timestamp
        for iid, members in teams.items()
    ]
    first_on_scene = [
        min(a.arrival_time for a in members) - incident_by_id[iid].timestamp
        for iid, members in teams.items()
    ]
    met_ids = {iid for iid, members in teams.items() if members[0].meets_deadline}
    total = len(incidents)

    # Overtime per responder job.
    overtime_jobs = 0
    overtime_total = 0.0
    for a in result.assignments:
        finish = a.team_arrival_time + incident_by_id[a.incident_id].time_required
        shift_end = responder_by_id[a.responder_id].shift_end(a.start_time)
        if shift_end is not None and finish > shift_end + 1e-9:
            overtime_jobs += 1
            overtime_total += finish - shift_end

    metrics = {
        "incidents": total,
        "handled": handled,
        "unhandled": len(result.unhandled_incident_ids),
        "unhandled_ids": list(result.unhandled_incident_ids),
        "responders_used": len({a.responder_id for a in result.assignments}),
        "deadlines_met": len(met_ids),
        "pct_met": (100.0 * len(met_ids) / total) if total else 0.0,
        "avg_response": sum(response) / handled if handled else 0.0,
        "avg_first_on_scene": sum(first_on_scene) / handled if handled else 0.0,
        "multi_member_teams": sum(1 for members in teams.values() if len(members) > 1),
        "responder_jobs": len(result.assignments),
        "overtime_jobs": overtime_jobs,
        "overtime_total_s": overtime_total,
        "reposition_moves": len(result.moves or []),
        "reposition_interrupted": sum(m.interrupted for m in result.moves or []),
        "reposition_drive_s": sum(m.arrival_time - m.start_time for m in result.moves or []),
    }
    for priority in PRIORITIES:
        of_priority = [i.id for i in incidents if i.priority == priority]
        met = sum(1 for iid in of_priority if iid in met_ids)
        metrics[f"total_{priority}"] = len(of_priority)
        metrics[f"met_{priority}"] = met
        metrics[f"pct_met_{priority}"] = (100.0 * met / len(of_priority)) if of_priority else 0.0
    return metrics


def build_statistics(result: PlanResult) -> str:
    """Return the full text of ``statistics.txt`` for a plan result."""
    m = compute_metrics(result)
    lines: List[str] = []
    lines.append("System statistics:")
    lines.append("")
    lines.append(f" * {m['handled']} incidents handled")
    lines.append(f" * {m['responders_used']} responders used")
    lines.append(f" * Average response time: {m['avg_response']:.1f} s")
    lines.append(
        f" * Deadlines met: {m['pct_met']:.1f}% ({m['deadlines_met']} of {m['incidents']} incidents)"
    )
    lines.append(f" * Incidents unhandled: {m['unhandled']} of {m['incidents']}")
    if m["unhandled_ids"]:
        lines.append(f"   ({', '.join(m['unhandled_ids'])})")
    lines.append("")
    lines.append("Teams and shifts:")
    lines.append("")
    lines.append(f" * Average first-on-scene time: {m['avg_first_on_scene']:.1f} s")
    lines.append(
        f" * Incidents handled by a team of 2 or more: {m['multi_member_teams']} of {m['handled']}"
    )
    lines.append(" * Deadlines met per priority:")
    for priority in PRIORITIES:
        lines.append(
            f"     {priority}: {m[f'pct_met_{priority}']:.1f}% "
            f"({m[f'met_{priority}']} of {m[f'total_{priority}']})"
        )
    lines.append(
        f" * Responder jobs ending in overtime: {m['overtime_jobs']} of {m['responder_jobs']}"
        f" (total overtime {m['overtime_total_s']:.1f} s)"
    )
    if result.moves is not None:  # only when repositioning was used
        lines.append(
            f" * Reposition moves: {m['reposition_moves']} "
            f"({m['reposition_interrupted']} cut short by a dispatch; "
            f"total driving {m['reposition_drive_s']:.1f} s)"
        )
    lines.append("")
    lines.append(_DEFINITIONS)
    return "\n".join(lines)
