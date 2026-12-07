"""Tests for step A2: multi-skill incidents served by teams.

A tiny hand-made graph, so every number can be checked by hand:

    responder  skills                at   drive to X   drive to Y
    M          Medical               P1   2            1
    C          CPR                   P2   1            -
    MC         Medical + CPR         P3   5            -
    CF         CPR (far away)        P4   5            -

Plus a road X -> Y of 1, so a responder that finished at X can reach Y.
"""

import pytest

from ers.allocation import (
    _candidates_for_incident,
    _RouteCache,
    busy_team_can_be_on_time,
    run_simulation,
    solve_event_csp,
)
from ers.data_loader import Incident, Node, Responder, Scenario
from ers.graph import PlanningGraph

LOCATIONS = {"M": "P1", "C": "P2", "MC": "P3", "CF": "P4"}
RESPONDERS = {
    "M": Responder("M", "t", "P1", frozenset({"Medical"}), "Available", 0.0),
    "C": Responder("C", "t", "P2", frozenset({"CPR"}), "Available", 0.0),
    "MC": Responder("MC", "t", "P3", frozenset({"Medical", "CPR"}), "Available", 0.0),
    "CF": Responder("CF", "t", "P4", frozenset({"CPR"}), "Available", 0.0),
}


def _team_routes():
    costs = {
        ("P1", "X"): 2.0, ("P2", "X"): 1.0, ("P3", "X"): 5.0, ("P4", "X"): 5.0,
        ("P1", "Y"): 1.0, ("X", "Y"): 1.0,
    }
    nodes = {n: Node(n, n, 0.0, 0.0, "normal") for n in ("P1", "P2", "P3", "P4", "X", "Y")}
    adjacency = {n: [] for n in nodes}
    for (frm, to), cost in costs.items():
        adjacency[frm].append((to, cost, (frm, to)))
    return _RouteCache(PlanningGraph(nodes, adjacency, costs, set(), max_speed=1.0))


def _x(deadline, priority="High"):
    """Incident at X that needs Medical and CPR."""
    return Incident("X", "X", priority, deadline, "Medical;CPR", 0, 0)


def test_only_minimal_teams_fastest_first():
    cands = _candidates_for_incident(
        _x(deadline=10), ["M", "C", "MC"], LOCATIONS, RESPONDERS, 0.0, _team_routes()
    )
    # {M, C} complete at 2, {MC} at 5. Teams like {M, MC} are not minimal:
    # MC alone already has both skills, so M would be a redundant member.
    assert [c.responder_ids for c in cands] == [("M", "C"), ("MC",)]


def test_team_arrives_when_last_member_arrives():
    cands = _candidates_for_incident(
        _x(deadline=1.5), ["M", "C"], LOCATIONS, RESPONDERS, 0.0, _team_routes()
    )
    team = cands[0]
    assert team.responder_ids == ("M", "C")
    assert team.travel_times == (2.0, 1.0)
    assert team.arrival_time == 2.0            # C is there at 1, but M only at 2
    assert team.lateness == pytest.approx(0.5)
    assert team.total_travel == 3.0


def test_forward_checking_removes_the_whole_team():
    # X needs Medical + CPR; Y needs only Medical and only M can reach Y.
    # Giving X the fast team {M, C} would leave Y without anyone, so the CSP
    # must give Y to M and X to MC.
    inc_y = Incident("Y", "Y", "High", 10, "Medical", 0, 0)
    choice = solve_event_csp(
        [_x(deadline=10), inc_y], ["M", "C", "MC"], LOCATIONS, RESPONDERS, 0.0,
        _team_routes(),
    )
    assert choice["Y"].responder_ids == ("M",)
    assert choice["X"].responder_ids == ("MC",)


# --- wait rule with teams (decision 4A) ----------------------------------- #

def test_multi_skill_incident_waits_for_busy_team_member():
    # Free team now: {M, CF}, complete at 5 -> late for deadline 3.
    # C is busy until 1: {M, C} leave together at 1 and are complete at
    # 1 + max(2, 1) = 3 -> on time, so the incident waits.
    free_at = {"M": 0.0, "C": 1.0, "CF": 0.0}
    routes = _team_routes()
    assert busy_team_can_be_on_time(_x(deadline=3), free_at, LOCATIONS, RESPONDERS, 0.0, routes)
    # While waiting, the late free team is not accepted.
    choice = solve_event_csp(
        [_x(deadline=3)], ["M", "CF"], LOCATIONS, RESPONDERS, 0.0, routes,
        waiting_ids=frozenset({"X"}),
    )
    assert choice == {}


def test_team_departs_together_so_no_wait():
    # Deadline 2.5. Checked per skill on its own, it looks possible: M could be
    # there at 2 and C at 1 + 1 = 2. But the team leaves together when C is
    # free (decision 1A), so M also leaves at 1 and arrives at 3 -> too late.
    free_at = {"M": 0.0, "C": 1.0, "CF": 0.0}
    routes = _team_routes()
    assert not busy_team_can_be_on_time(
        _x(deadline=2.5), free_at, LOCATIONS, RESPONDERS, 0.0, routes
    )
    # Nobody can be on time, so the best free team is sent now (serve late).
    choice = solve_event_csp([_x(deadline=2.5)], ["M", "CF"], LOCATIONS, RESPONDERS, 0.0, routes)
    assert choice["X"].responder_ids == ("M", "CF")
    assert not choice["X"].on_time


# --- whole simulation ------------------------------------------------------ #

def test_simulation_keeps_every_member_busy_until_the_work_is_done():
    # X (needs Medical + CPR, 4 s of work) at t=0, then Y (needs Medical) at t=1.
    inc_x = Incident("X", "X", "High", 10, "Medical;CPR", 0, 4)
    inc_y = Incident("Y", "Y", "Low", 100, "Medical", 1, 0)
    scenario = Scenario(
        name="tiny", graph=None,
        responders=[RESPONDERS["M"], RESPONDERS["C"]], incidents=[inc_x, inc_y],
        road_reports=[], traffic_observations=[],
        road_probabilities=None, traffic_probabilities=None,
    )
    result = run_simulation(scenario, _team_routes()._graph)
    by_key = {(a.incident_id, a.responder_id): a for a in result.assignments}

    # X: both leave at 0; C arrives at 1, M at 2, the team is complete at 2.
    assert set(by_key) == {("X", "M"), ("X", "C"), ("Y", "M")}
    assert by_key["X", "C"].arrival_time == 1.0
    assert by_key["X", "M"].arrival_time == 2.0
    assert by_key["X", "C"].team_arrival_time == by_key["X", "M"].team_arrival_time == 2.0
    # M is busy until team arrival 2 + work 4 = 6 (not its own arrival + 4),
    # then drives X -> Y (1 s).
    assert by_key["Y", "M"].start_time == 6.0
    assert by_key["Y", "M"].arrival_time == 7.0
    assert result.unhandled_incident_ids == []
