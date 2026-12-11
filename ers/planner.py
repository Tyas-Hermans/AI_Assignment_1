"""Orchestrate the full pipeline for one scenario.

Wires the four AI components together:

    load → Bayes (status belief) + HMM (traffic belief)
         → graph (expected travel times) → allocation (event-driven CSP)

and exposes the result in the shape the output writers and validator need.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import List, Optional

from .allocation import Assignment, AllocationResult, Move, run_simulation
from .bayes import compute_road_status_beliefs
from .data_loader import Scenario, load_scenario
from .graph import PlanningGraph, PlanningParams, build_planning_graph
from .hmm import compute_traffic_beliefs
from .release import CITY_DIR, GeneratorSource
from .reposition import RepositionConfig, Repositioner


@dataclass
class PlanResult:
    """The complete outcome of planning one scenario."""

    scenario: Scenario
    graph: PlanningGraph
    assignments: List[Assignment]
    unhandled_incident_ids: List[str]
    moves: Optional[List[Move]] = None  # reposition moves; None without repositioning

    def to_plan_json(self) -> list:
        """Serialise assignments into the required plan.json structure.

        Each entry: responder_id, incident_id, path (node ids), and time (the
        departure time). Ordered by departure time for readability.

        A reposition move is a line with ``incident_id: null`` (its path ends
        where the responder stopped). This departs from the Assignment 1
        format, which only has responder-incident lines.
        """
        lines = [
            ((a.start_time, 0, a.incident_id, ""), {
                "responder_id": a.responder_id,
                "incident_id": a.incident_id,
                "path": a.path,
                "time": _round(a.start_time),
            })
            for a in self.assignments
        ]
        lines += [
            ((m.start_time, 1, "", m.responder_id), {
                "responder_id": m.responder_id,
                "incident_id": None,
                "path": m.path,
                "time": _round(m.start_time),
            })
            for m in self.moves or []
        ]
        # Stable sort: the members of one team keep their order.
        return [line for _, line in sorted(lines, key=lambda kv: kv[0])]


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


# Instead of a model file: the control run, with the same repositioning rule but
# the non-learned forecast "the last hour repeats" (ers.forecast.last_hour_forecast).
LAST_HOUR = "last-hour"


def make_repositioner(graph: PlanningGraph, forecast_path: Optional[str],
                      config: RepositionConfig = RepositionConfig()) -> Optional[Repositioner]:
    """Build the repositioner (None: baseline).

    ``forecast_path`` is a saved ForecastModel, or ``LAST_HOUR`` for the control
    that separates the effect of learning from the effect of repositioning.
    """
    if forecast_path is None:
        return None
    from .forecast import last_hour_forecast, station_regions
    if forecast_path == LAST_HOUR:
        forecast = last_hour_forecast
    else:
        from .mlp import ForecastModel  # numpy is only needed with a model
        forecast = ForecastModel.load(forecast_path)
    return Repositioner(forecast, station_regions(graph), config)


def plan_scenario(
    folder: str, params: PlanningParams = PlanningParams(),
    forecast_path: Optional[str] = None, reposition: RepositionConfig = RepositionConfig(),
) -> PlanResult:
    """Run the whole pipeline on a scenario folder (incidents.csv is replayed).

    With ``forecast_path`` (a saved ForecastModel), idle responders are also
    repositioned; without it, this is the baseline.
    """
    scenario = load_scenario(folder)
    graph = _build_graph(scenario, params)
    repositioner = make_repositioner(graph, forecast_path, reposition)
    result: AllocationResult = run_simulation(scenario, graph, repositioner=repositioner)
    return PlanResult(
        scenario=scenario,
        graph=graph,
        assignments=result.assignments,
        unhandled_incident_ids=result.unhandled_incident_ids,
        moves=result.moves,
    )


def plan_generated_day(
    seed: int, split: str = "training", day: int = 0, demand_scale: float = 1.0,
    params: PlanningParams = PlanningParams(),
    forecast_path: Optional[str] = None, reposition: RepositionConfig = RepositionConfig(),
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
    repositioner = make_repositioner(graph, forecast_path, reposition)
    result = run_simulation(city, graph, source=source, repositioner=repositioner)
    scenario = dataclasses.replace(
        city, name=f"seed{seed}-{split}-day{day}", incidents=result.released_incidents
    )
    return PlanResult(
        scenario=scenario,
        graph=graph,
        assignments=result.assignments,
        unhandled_incident_ids=result.unhandled_incident_ids,
        moves=result.moves,
    )
