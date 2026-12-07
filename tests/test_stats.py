"""Tests for step A6: statistics with teams, per-priority deadlines and overtime.

A hand-made result, so every number can be checked by hand:

    incident  priority  timestamp  deadline  work  skills          served by
    X         Critical  0          400       100   Medical + CPR   M (arrives 300) + C (arrives 500)
    Y         Low       100        1000      300   CPR             C (departs 700, arrives 750)
    Z         High      0          500       100   CPR             nobody (unhandled)

    M works [0, 10000); C works [0, 1000).
"""

from ers.allocation import Assignment
from ers.data_loader import Incident, Responder, Scenario
from ers.planner import PlanResult
from ers.stats import build_statistics


def _result():
    m = Responder("M", "t", "S", frozenset({"Medical"}), "Available", 0.0, shifts=((0.0, 10000.0),))
    c = Responder("C", "t", "S", frozenset({"CPR"}), "Available", 0.0, shifts=((0.0, 1000.0),))
    x = Incident("X", "N1", "Critical", 400, "Medical;CPR", 0, 100)
    y = Incident("Y", "N2", "Low", 1000, "CPR", 100, 300)
    z = Incident("Z", "N3", "High", 500, "CPR", 0, 100)
    assignments = [
        # Team for X: complete at 500 (late), work done at 600.
        Assignment("M", "X", ["S", "N1"], 0.0, 300.0, 300.0, 500.0, 400),
        Assignment("C", "X", ["S", "N1"], 0.0, 500.0, 500.0, 500.0, 400),
        # Y by C alone: on time; work done at 750 + 300 = 1050, C's shift ends at 1000.
        Assignment("C", "Y", ["N1", "N2"], 700.0, 50.0, 750.0, 750.0, 1000),
    ]
    scenario = Scenario(
        name="hand", graph=None, responders=[m, c], incidents=[x, y, z],
        road_reports=[], traffic_observations=[],
        road_probabilities=None, traffic_probabilities=None,
    )
    return PlanResult(scenario=scenario, graph=None, assignments=assignments,
                      unhandled_incident_ids=["Z"])


def test_statistics_by_hand():
    text = build_statistics(_result())
    # Counted per incident, not per plan line (3 lines, 2 incidents).
    assert " * 2 incidents handled" in text
    assert " * 2 responders used" in text
    # Response = last member: X 500 - 0, Y 750 - 100 -> (500 + 650) / 2.
    assert " * Average response time: 575.0 s" in text
    # First on scene: X 300 - 0, Y 650 -> (300 + 650) / 2.
    assert " * Average first-on-scene time: 475.0 s" in text
    # Only Y is on time (X's team is complete at 500 > 400), out of all 3.
    assert " * Deadlines met: 33.3% (1 of 3 incidents)" in text
    assert "     Critical: 0.0% (0 of 1)" in text
    assert "     High: 0.0% (0 of 1)" in text
    assert "     Medium: 0.0% (0 of 0)" in text
    assert "     Low: 100.0% (1 of 1)" in text
    assert " * Incidents handled by a team of 2 or more: 1 of 2" in text
    # Only C's job for Y ends after its shift: 1050 - 1000 = 50 s.
    assert " * Responder jobs ending in overtime: 1 of 3 (total overtime 50.0 s)" in text
    assert " * Incidents unhandled: 1 of 3" in text
