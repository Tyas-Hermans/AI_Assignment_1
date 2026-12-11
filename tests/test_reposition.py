"""Tests for repositioning (Phase B, step B3): the rule, interruptible moves,
the validator's move checks, and that the baseline is unchanged."""

import copy
import csv
import os
import subprocess
import sys

import pytest

import ers.allocation as allocation
import run as entrypoint
from ers.allocation import Move, _RouteCache, run_simulation
from ers.data_loader import Incident, Node, Responder, Scenario
from ers.graph import PlanningGraph
from ers.planner import PlanResult, plan_generated_day
from ers.reposition import RepositionConfig, Repositioner
from ers.stats import build_statistics, compute_metrics
from ers.validator import validate_plan

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GENERATOR = os.path.join(ROOT, "generator", "incident_generator.py")
MODEL = os.path.join(ROOT, "models", "forecast.npz")


def _graph(costs, kinds):
    nodes = {n: Node(n, n, 0.0, 0.0, kind) for n, kind in kinds.items()}
    adjacency = {n: [] for n in nodes}
    for (frm, to), cost in costs.items():
        adjacency[frm].append((to, cost, (frm, to)))
    return PlanningGraph(nodes, adjacency, costs, set(), max_speed=1.0)


def _responder(rid, skills=("cap",), station="H1", shifts=((0.0, 10_000.0),)):
    return Responder(rid, "t", station, frozenset(skills), "Available", 0.0, shifts=shifts)


# --- the rule, by hand: two regions H1 and P1, 100 s apart ------------------- #

REGION_OF = {"H1": "H1", "P1": "P1"}
ROUTES = _RouteCache(_graph({("H1", "P1"): 100.0, ("P1", "H1"): 100.0},
                            {"H1": "hospital", "P1": "police"}))


def _decide(demand, idle, heading_to=None, open_incidents=(), config=RepositionConfig(),
            responders=None, now=0.0):
    rep = Repositioner(lambda x: list(demand), REGION_OF, config)
    responders = responders or {rid: _responder(rid) for rid in idle}
    return rep.decide(now, [], idle, heading_to or {}, {rid: "H1" for rid in idle},
                      responders, list(open_incidents), ROUTES)


def test_moves_to_the_region_with_more_expected_demand():
    # Staying is worth 1/1, moving 4/(1+0): a gain of 3 >= 1.
    assert _decide([1.0, 4.0], ["R1"], config=RepositionConfig(min_gain=1.0)) == {
        "R1": (["H1", "P1"], "P1")}


def test_no_move_when_the_gain_is_below_min_gain():
    assert _decide([1.0, 1.5], ["R1"], config=RepositionConfig(min_gain=1.0)) == {}  # 0.5 < 1


def test_the_frozen_min_gain_is_the_one_chosen_on_validation():
    assert RepositionConfig().min_gain == 0.5


def test_supply_is_updated_after_every_move():
    # R1: stay 1/2, move 4/1 -> moves. R2 then: stay 1/1, move 4/2: gain 1 < 1.5.
    moves = _decide([1.0, 4.0], ["R1", "R2"], config=RepositionConfig(min_gain=1.5))
    assert list(moves) == ["R1"]


def test_responders_already_driving_there_count_as_supply():
    moves = _decide([1.0, 4.0], ["R2"], heading_to={"R9": "P1"},
                    config=RepositionConfig(min_gain=1.5))
    assert moves == {}                               # stay 1, move 4/2: gain 1 < 1.5


def test_no_move_longer_than_max_move():
    assert _decide([1.0, 4.0], ["R1"], config=RepositionConfig(max_move=50.0)) == {}


def test_no_move_that_ends_after_the_shift():
    late = {"R1": _responder("R1", shifts=((0.0, 80.0),))}   # the drive takes 100 s
    assert _decide([1.0, 4.0], ["R1"], responders=late) == {}


def test_a_responder_an_open_incident_needs_is_not_moved():
    waiting = Incident("I1", "P1", "High", 500, "cap", 0, 10)
    assert _decide([1.0, 4.0], ["R1"], open_incidents=[waiting]) == {}


def test_model_for_other_regions_is_rejected():
    class Model:
        regions = ["X", "Y"]
        def __call__(self, x):
            return [0.0, 0.0]
    with pytest.raises(ValueError, match="trained for regions"):
        Repositioner(Model(), REGION_OF)


# --- interruptible moves in the simulation ---------------------------------- #

class _OneMove:
    """Sends R from H1 towards station P1 at t = 0, and nothing after that."""
    config = RepositionConfig(period=1_000_000.0)

    def decide(self, now, *args):
        return {"R": (["H1", "A", "B", "P1"], "P1")} if now == 0 else {}


LINE = _graph(
    {("H1", "A"): 10.0, ("A", "B"): 10.0, ("B", "P1"): 10.0,
     ("P1", "B"): 10.0, ("B", "A"): 10.0, ("A", "H1"): 10.0},
    {"H1": "hospital", "A": "normal", "B": "normal", "P1": "police"},
)


def _run(incidents):
    scenario = Scenario(name="line", graph=None, responders=[_responder("R")],
                        incidents=incidents, road_reports=[], traffic_observations=[],
                        road_probabilities=None, traffic_probabilities=None)
    return scenario, run_simulation(scenario, LINE, day_length=60, repositioner=_OneMove())


def test_an_uninterrupted_move_ends_at_the_station():
    _, result = _run([])
    assert result.moves == [Move("R", ["H1", "A", "B", "P1"], 0.0, 30.0, "P1", False)]


def test_a_move_is_cut_at_the_node_where_the_responder_is_dispatched():
    # The incident at A is released at t = 15, while R drives from A to B. R
    # cannot turn around on the road: it is dispatched at B (t = 20), back to A.
    scenario, result = _run([Incident("I1", "A", "High", 100, "cap", 15, 5)])
    assert result.moves == [Move("R", ["H1", "A", "B"], 0.0, 20.0, "P1", True)]
    [job] = result.assignments
    assert (job.start_time, job.path, job.arrival_time) == (20.0, ["B", "A"], 30.0)
    plan = PlanResult(scenario, LINE, result.assignments, [], result.moves).to_plan_json()
    assert plan == [
        {"responder_id": "R", "incident_id": None, "path": ["H1", "A", "B"], "time": 0},
        {"responder_id": "R", "incident_id": "I1", "path": ["B", "A"], "time": 20},
    ]


def test_a_responder_on_the_road_is_dispatched_only_at_the_next_node():
    # The incident at B is released at t = 5, while R drives from H1 to A (it
    # reaches A at t = 10). R is busy until A: it departs from A at t = 10.
    _, result = _run([Incident("I1", "B", "High", 100, "cap", 5, 5)])
    assert result.moves == [Move("R", ["H1", "A"], 0.0, 10.0, "P1", True)]
    [job] = result.assignments
    assert (job.start_time, job.path) == (10.0, ["A", "B"])


# --- a generated day with the forecast policy -------------------------------- #

@pytest.fixture(scope="module")
def forecast_day():
    result = plan_generated_day(42, "validation", 0, forecast_path=MODEL)
    return result, result.to_plan_json()


def test_forecast_day_plan_is_valid_and_has_moves(forecast_day):
    result, plan = forecast_day
    assert validate_plan(result.scenario, plan).valid
    assert any(line["incident_id"] is None for line in plan)
    assert any(m.interrupted for m in result.moves) and any(not m.interrupted for m in result.moves)
    assert "Reposition moves:" in build_statistics(result)


def _first_move(plan, condition=lambda i, line: True):
    return next(i for i, line in enumerate(plan) if line["incident_id"] is None and condition(i, line))


def test_validator_checks_where_a_move_starts(forecast_day):
    result, plan = forecast_day
    bad = copy.deepcopy(plan)
    i = _first_move(bad)
    bad[i]["path"] = [bad[i]["path"][1]] + bad[i]["path"][1:]   # claims to start elsewhere
    report = validate_plan(result.scenario, bad)
    assert any("path starts at" in e for c in report.checks if c.incident_id is None for e in c.errors)


def test_validator_tracks_where_a_move_ends(forecast_day):
    # Drop a move after which the responder's next job starts at the move's end:
    # without the move, that job starts where the responder is not.
    result, plan = forecast_day

    def next_job_starts_at_move_end(i, line):
        later = [l for l in plan[i + 1:] if l["responder_id"] == line["responder_id"]]
        return later and later[0]["path"][0] == line["path"][-1] != line["path"][0]

    i = _first_move(plan, next_job_starts_at_move_end)
    report = validate_plan(result.scenario, plan[:i] + plan[i + 1:])
    assert not report.valid
    assert any("path starts at" in e for c in report.checks for e in c.errors)


def test_validator_rejects_a_move_while_off_duty(forecast_day):
    result, plan = forecast_day
    bad = copy.deepcopy(plan)
    i = _first_move(bad)
    bad[i]["time"] = 12 * 3600 + 1000                    # after every shift has ended
    report = validate_plan(result.scenario, bad)
    assert any("off duty at departure" in e for c in report.checks for e in c.errors)


def test_forecast_policy_keeps_the_rules(monkeypatch):
    """With repositioning: the forecast only sees released incidents, and an
    incident is never left open while a team that could serve it is idle."""
    original_decide = Repositioner.decide
    seen = []

    def decide_spy(self, now, released, *args):
        released = list(released)
        assert all(inc.timestamp <= now for inc in released)
        seen.append(now)
        return original_decide(self, now, released, *args)

    original_csp = allocation.solve_event_csp

    def csp_spy(open_incidents, free, locations, responders, now, routes, waiting_ids=frozenset()):
        choice = original_csp(open_incidents, free, locations, responders, now, routes, waiting_ids)
        used = {rid for cand in choice.values() for rid in cand.responder_ids}
        for inc in open_incidents:
            if inc.id not in choice:
                domain = allocation._candidates_for_incident(
                    inc, free, locations, responders, now, routes,
                    on_time_only=inc.id in waiting_ids)
                assert all(not used.isdisjoint(c.responder_ids) for c in domain)
        return choice

    monkeypatch.setattr(Repositioner, "decide", decide_spy)
    monkeypatch.setattr(allocation, "solve_event_csp", csp_spy)
    plan_generated_day(42, "validation", 1, forecast_path=MODEL)
    assert len(seen) == 144                              # every 5 minutes for 12 hours


def test_baseline_is_unchanged():
    """Without a model, day 0 gives exactly the committed baseline figures."""
    with open(os.path.join(ROOT, "results", "baseline_validation", "days.csv"),
              encoding="utf-8") as fh:
        committed = next(csv.DictReader(fh))
    result = plan_generated_day(42, "validation", 0)
    assert result.moves is None
    metrics = compute_metrics(result)
    for key, value in committed.items():
        if key in metrics and key != "unhandled_ids":
            assert float(metrics[key]) == pytest.approx(float(value)), key
    assert "Reposition" not in build_statistics(result)


def test_run_py_with_and_without_forecast(tmp_path):
    folder = tmp_path / "day"
    subprocess.run([sys.executable, GENERATOR, "--seed", "42", "--split", "validation",
                    "--day", "0", "--output", str(folder)], check=True, capture_output=True)
    assert entrypoint.main(["run.py", str(folder), str(tmp_path / "base")]) == 0
    assert entrypoint.main(["run.py", str(folder), str(tmp_path / "fc"), "--forecast", MODEL]) == 0
    assert "Reposition" not in (tmp_path / "base" / "statistics.txt").read_text(encoding="utf-8")
    assert "Reposition moves:" in (tmp_path / "fc" / "statistics.txt").read_text(encoding="utf-8")


# --- the control: the same rule with the non-learned forecast ---------------- #

def test_the_control_uses_the_non_learned_forecast_with_the_same_rule():
    from ers.data_loader import load_scenario
    from ers.forecast import last_hour_forecast
    from ers.graph import PlanningParams
    from ers.planner import LAST_HOUR, _build_graph, make_repositioner
    from ers.release import CITY_DIR

    graph = _build_graph(load_scenario(CITY_DIR, load_incidents=False), PlanningParams())
    control = make_repositioner(graph, LAST_HOUR)
    learned = make_repositioner(graph, MODEL)
    assert control.forecast is last_hour_forecast
    assert learned.forecast is not last_hour_forecast
    # Only the forecast differs: same regions, same frozen settings.
    assert control.region_of == learned.region_of
    assert control.config == learned.config == RepositionConfig()
    assert make_repositioner(graph, None) is None


def test_evaluate_runs_the_control(tmp_path, forecast_day):
    import evaluate
    from ers.planner import LAST_HOUR

    control = plan_generated_day(42, "validation", 0, forecast_path=LAST_HOUR)
    assert validate_plan(control.scenario, control.to_plan_json()).valid
    assert control.moves                                  # it does reposition ...
    assert control.moves != forecast_day[0].moves         # ... but not like the network
    out = tmp_path / "control"
    assert evaluate.main(["evaluate.py", "--seed", "42", "--split", "validation",
                          "--days", "1", "--policy", "last-hour", "--out", str(out)]) == 0
    with open(out / "days.csv", newline="", encoding="utf-8") as f:
        (row,) = list(csv.DictReader(f))
    assert row["valid"] == "True"
    assert int(row["reposition_moves"]) == len(control.moves)
