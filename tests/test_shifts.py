"""Tests for step A4: shifts in the allocation.

Unit tests use a tiny hand-made graph (drive times):

    P1 -> X: 10    P2 -> X: 20    P3 -> X: 500    P1 -> Y: 12    X -> Y: 5

The last test generates a real day with the supplied generator and checks every
assignment against the shift rules, independently of the planner's own state.
"""

import os
import subprocess
import sys

from ers.allocation import (
    MAX_OVERTIME,
    _candidates_for_incident,
    _RouteCache,
    busy_team_can_be_on_time,
    run_simulation,
)
from ers.data_loader import Incident, Node, Responder, Scenario
from ers.graph import PlanningGraph
from ers.planner import plan_scenario

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GENERATOR = os.path.join(ROOT, "generator", "incident_generator.py")


def _routes():
    costs = {
        ("P1", "X"): 10.0, ("P2", "X"): 20.0, ("P3", "X"): 500.0,
        ("P1", "Y"): 12.0, ("X", "Y"): 5.0,
    }
    nodes = {n: Node(n, n, 0.0, 0.0, "normal") for n in ("P1", "P2", "P3", "X", "Y")}
    adjacency = {n: [] for n in nodes}
    for (frm, to), cost in costs.items():
        adjacency[frm].append((to, cost, (frm, to)))
    return _RouteCache(PlanningGraph(nodes, adjacency, costs, set(), max_speed=1.0))


def _responder(rid, skills, station, shifts):
    return Responder(rid, "t", station, frozenset(skills), "Available", 0.0, shifts=shifts)


def _simulate(responders, incidents):
    scenario = Scenario(
        name="tiny", graph=None, responders=responders, incidents=incidents,
        road_reports=[], traffic_observations=[],
        road_probabilities=None, traffic_probabilities=None,
    )
    return run_simulation(scenario, _routes()._graph)


# --- free vs on duty -------------------------------------------------------- #

def test_free_but_off_duty_responder_waits_for_its_shift():
    a = _responder("A", {"CPR"}, "P1", ((100.0, 1000.0),))
    inc = Incident("I1", "X", "High", 5000, "CPR", 0, 10)
    result = _simulate([a], [inc])
    # A is free from t=0 but only on duty from 100 (a shift start = decision moment).
    assert [(x.responder_id, x.start_time) for x in result.assignments] == [("A", 100.0)]


# --- overtime limit (decision 1B + limit) ----------------------------------- #

def test_overtime_limit_boundary():
    a = _responder("A", {"CPR"}, "P1", ((0.0, 1000.0),))
    routes = _routes()
    # Drive 10 s; done at 10 + work. Allowed until shift end 1000 + MAX_OVERTIME.
    just_ok = 1000 + MAX_OVERTIME - 10
    for work, allowed in ((just_ok, True), (just_ok + 1, False)):
        inc = Incident("I1", "X", "High", 5000, "CPR", 0, work)
        cands = _candidates_for_incident(inc, ["A"], {"A": "P1"}, {"A": a}, 0.0, routes)
        assert bool(cands) == allowed


def test_overtime_limit_applies_to_every_team_member():
    m = _responder("M", {"Medical"}, "P1", ((0.0, 1000.0),))
    c = _responder("C", {"CPR"}, "P2", ((0.0, 100.0),))
    # Team complete at 20, done at 2020: fine for M (limit 1000 + 1362) but not
    # for C, whose shift ends at 100 (limit 100 + 1362 = 1462).
    inc = Incident("I1", "X", "High", 5000, "Medical;CPR", 0, 2000)
    cands = _candidates_for_incident(
        inc, ["M", "C"], {"M": "P1", "C": "P2"}, {"M": m, "C": c}, 0.0, _routes()
    )
    assert cands == []


# --- every shift starts at the station (decision 2A) ----------------------- #

def test_new_shift_starts_at_the_station():
    a = _responder("A", {"CPR"}, "P1", ((0.0, 100.0), (200.0, 1000.0)))
    first = Incident("I1", "X", "High", 5000, "CPR", 0, 10)    # A ends at X (t=20)
    second = Incident("I2", "Y", "High", 5000, "CPR", 150, 0)  # A off duty at 150
    result = _simulate([a], [first, second])
    i2 = next(x for x in result.assignments if x.incident_id == "I2")
    # At its next shift (200) A is back at P1: route P1 -> Y, not X -> Y.
    assert i2.start_time == 200.0
    assert i2.path == ["P1", "Y"]


# --- waiting for a responder whose shift starts soon (decision 3B) --------- #

def _cpr_case(b_shift_start):
    cf = _responder("CF", {"CPR"}, "P3", ((0.0, 5000.0),))             # 500 s away
    b = _responder("B", {"CPR"}, "P2", ((b_shift_start, 5000.0),))     # 20 s away
    inc = Incident("I1", "X", "Critical", 150, "CPR", 0, 10)
    return cf, b, inc


def test_waits_for_responder_whose_shift_starts_in_time():
    cf, b, inc = _cpr_case(b_shift_start=100.0)
    # B starts at 100 at its station and arrives at 120 <= 150.
    assert busy_team_can_be_on_time(
        inc, {"CF": 0.0, "B": 0.0}, {"CF": "P3", "B": "P2"}, {"CF": cf, "B": b}, 0.0, _routes()
    )
    result = _simulate([cf, b], [inc])
    (a,) = result.assignments
    assert (a.responder_id, a.start_time, a.meets_deadline) == ("B", 100.0, True)


def test_no_wait_when_next_shift_starts_too_late():
    cf, b, inc = _cpr_case(b_shift_start=140.0)
    # B would arrive at 160 > 150, so CF is sent now and arrives late (500).
    assert not busy_team_can_be_on_time(
        inc, {"CF": 0.0, "B": 0.0}, {"CF": "P3", "B": "P2"}, {"CF": cf, "B": b}, 0.0, _routes()
    )
    result = _simulate([cf, b], [inc])
    (a,) = result.assignments
    assert (a.responder_id, a.start_time, a.meets_deadline) == ("CF", 0.0, False)


def test_team_must_be_on_duty_together():
    # M is only on duty until 50, C only from 100: never on duty together.
    m = _responder("M", {"Medical"}, "P1", ((0.0, 50.0),))
    c = _responder("C", {"CPR"}, "P2", ((100.0, 1000.0),))
    inc = Incident("I1", "X", "High", 10000, "Medical;CPR", 0, 10)
    assert not busy_team_can_be_on_time(
        inc, {"M": 0.0, "C": 0.0}, {"M": "P1", "C": "P2"}, {"M": m, "C": c}, 0.0, _routes()
    )


# --- a real generated day --------------------------------------------------- #

def test_generated_day_respects_shift_rules(tmp_path):
    folder = tmp_path / "day"
    subprocess.run(
        [sys.executable, GENERATOR, "--seed", "42", "--output", str(folder)],
        check=True, capture_output=True,
    )
    result = plan_scenario(str(folder))
    responders = {r.id: r for r in result.scenario.responders}
    incidents = {i.id: i for i in result.scenario.incidents}

    previous = {}  # responder id -> (time its previous job was done, where)
    for a in sorted(result.assignments, key=lambda x: (x.start_time, x.responder_id)):
        r, inc = responders[a.responder_id], incidents[a.incident_id]
        finish = a.team_arrival_time + inc.time_required
        # On duty at departure, and done within the overtime limit.
        assert r.on_duty(a.start_time)
        assert finish <= r.shift_end(a.start_time) + MAX_OVERTIME + 1e-6
        # The route starts at the station if a shift started since the previous
        # job was done (or there was no previous job), else at that job.
        if r.id in previous:
            prev_done, prev_place = previous[r.id]
            assert a.start_time >= prev_done - 1e-9
            new_shift = any(prev_done <= s <= a.start_time for s, _ in r.shifts)
            expected_start = r.start_location if new_shift else prev_place
        else:
            expected_start = r.start_location
        assert a.path[0] == expected_start
        assert a.path[-1] == inc.location
        previous[r.id] = (finish, inc.location)
