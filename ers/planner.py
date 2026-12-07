"""Orchestrate the full pipeline for one scenario.

Wires the four AI components together:

    load → Bayes (status belief) + HMM (traffic belief)
         → graph (expected travel times) → allocation (event-driven CSP)

and exposes the result in the shape the output writers and validator need.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import List

from .allocation import Assignment, AllocationResult, run_simulation
from .bayes import compute_road_status_beliefs
from .data_loader import Scenario, load_scenario
from .graph import PlanningGraph, PlanningParams, build_planning_graph
from .hmm import compute_traffic_beliefs
from .release import CITY_DIR, GeneratorSource


@dataclass
class PlanResult:
    """The complete outcome of planning one scenario."""

    scenario: Scenario
    graph: PlanningGraph
    assignments: List[Assignment]
    unhandled_incident_ids: List[str]

    def to_plan_json(self) -> list:
        """Serialise assignments into the required plan.json structure.

        Each entry: responder_id, incident_id, path (node ids), and time (the
        departure time). Ordered by departure time for readability.
        """
        ordered = sorted(self.assignments, key=lambda a: (a.start_time, a.incident_id))
        return [
            {
                "responder_id": a.responder_id,
                "incident_id": a.incident_id,
                "path": a.path,
                "time": _round(a.start_time),
            }
            for a in ordered
        ]


def _round(value: float) -> float:
    """Return an int for whole values, else the exact float.

    We deliberately do NOT round non-integer departure times. plan.json stores
    only the departure time; the validator reconstructs arrival and the next
    departure from it. Rounding here would make a responder appear to leave a
    fraction of a second before it is actually free, breaking that
    reconstruction. Clean scenarios still yield integer times (e.g. 0, 10).
    """
    if value == int(value):
        return int(value)
    return value


def _build_graph(scenario: Scenario, params: PlanningParams) -> PlanningGraph:
    """Bayes (road status) + HMM (traffic) -> expected travel times."""
    status_beliefs = compute_road_status_beliefs(scenario)
    traffic_beliefs = compute_traffic_beliefs(scenario)
    return build_planning_graph(scenario, status_beliefs, traffic_beliefs, params)


def plan_scenario(
    folder: str, params: PlanningParams = PlanningParams()
) -> PlanResult:
    """Run the whole pipeline on a scenario folder (incidents.csv is replayed)."""
    scenario = load_scenario(folder)
    graph = _build_graph(scenario, params)
    result: AllocationResult = run_simulation(scenario, graph)
    return PlanResult(
        scenario=scenario,
        graph=graph,
        assignments=result.assignments,
        unhandled_incident_ids=result.unhandled_incident_ids,
    )


def plan_generated_day(
    seed: int, split: str = "training", day: int = 0, demand_scale: float = 1.0,
    params: PlanningParams = PlanningParams(),
) -> PlanResult:
    """Run the pipeline on one generated day, released live by the generator.

    The city (graph, responders, shifts, road inputs) comes from generator/city;
    the incidents come only from ``GeneratorSource``. After the run, the released
    incidents are stored in the returned scenario, so statistics and validation
    can be computed afterwards exactly as for a scenario folder.
    """
    city = load_scenario(CITY_DIR, load_incidents=False)
    graph = _build_graph(city, params)
    source = GeneratorSource(seed, split, day, demand_scale)
    result = run_simulation(city, graph, source=source)
    scenario = dataclasses.replace(
        city, name=f"seed{seed}-{split}-day{day}", incidents=result.released_incidents
    )
    return PlanResult(
        scenario=scenario,
        graph=graph,
        assignments=result.assignments,
        unhandled_incident_ids=result.unhandled_incident_ids,
    )
