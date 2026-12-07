"""Tests for step A5: incidents only enter the simulation through releases."""

import math
import os
import subprocess
import sys

import pytest

from ers.allocation import run_simulation
from ers.data_loader import Incident, Node, Responder, Scenario
from ers.graph import PlanningGraph
from ers.planner import plan_generated_day, plan_scenario
from ers.release import CsvReplay, GeneratorSource

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GENERATOR = os.path.join(ROOT, "generator", "incident_generator.py")


def _inc(iid, timestamp):
    return Incident(iid, "X", "High", timestamp + 100, "CPR", timestamp, 0)


# --- the release rule ------------------------------------------------------- #

def test_csv_replay_releases_each_incident_once_at_its_timestamp():
    # Deliberately not sorted: B and C share timestamp 5 and keep file order.
    replay = CsvReplay([_inc("B", 5), _inc("A", 0), _inc("C", 5), _inc("D", 10)])
    assert [i.id for i in replay.release_until(0)] == ["A"]
    assert replay.release_until(4) == []
    assert [i.id for i in replay.release_until(5)] == ["B", "C"]
    assert replay.release_until(5) == []           # never twice
    assert [i.id for i in replay.release_until(100)] == ["D"]


@pytest.mark.parametrize("times", [[10, 9], [-1], [math.inf], [math.nan]])
def test_csv_replay_rejects_bad_times(times):
    replay = CsvReplay([_inc("A", 0)])
    with pytest.raises(ValueError):
        for t in times:
            replay.release_until(t)


def test_generator_source_gives_incidents():
    released = GeneratorSource(seed=42, split="training", day=0).release_until(12 * 3600)
    assert len(released) > 100
    assert all(isinstance(i, Incident) for i in released)
    assert {"First aid", "Medical emergency", "Rescue"} & released[0].required_capabilities


# --- no look-ahead ----------------------------------------------------------- #

class _SpySource:
    """Wraps a source and records when each incident was released."""

    def __init__(self, inner):
        self.inner, self.released_at, self.calls = inner, {}, []

    def release_until(self, t):
        self.calls.append(t)
        new = self.inner.release_until(t)
        for inc in new:
            self.released_at[inc.id] = t
        return new


def test_simulation_only_sees_released_incidents():
    r = Responder("R", "t", "X", frozenset({"CPR"}), "Available", 0.0)
    spy = _SpySource(CsvReplay([_inc("A", 7), _inc("B", 7), _inc("C", 30)]))
    # incidents=None: the loop must never read the scenario's incident list.
    scenario = Scenario(
        name="tiny", graph=None, responders=[r], incidents=None,
        road_reports=[], traffic_observations=[],
        road_probabilities=None, traffic_probabilities=None,
    )
    # One-node graph: R stands at X, where every incident happens.
    graph = PlanningGraph({"X": Node("X", "X", 0.0, 0.0, "normal")}, {"X": []}, {}, set(), 1.0)

    result = run_simulation(scenario, graph, source=spy, day_length=60)
    assert spy.calls == sorted(spy.calls)          # time only moves forward
    assert spy.released_at == {"A": 7.0, "B": 7.0, "C": 30.0}  # exactly at its second
    for a in result.assignments:
        assert a.start_time >= spy.released_at[a.incident_id]
    # A is dispatched the moment it is released (R is free and already at X).
    assert any(a.incident_id == "A" and a.start_time == 7.0 for a in result.assignments)


# --- both sources give the same plan ---------------------------------------- #

def test_live_generator_equals_replayed_csv_of_the_same_day(tmp_path):
    folder = tmp_path / "day"
    subprocess.run(
        [sys.executable, GENERATOR, "--seed", "42", "--output", str(folder)],
        check=True, capture_output=True,
    )
    from_csv = plan_scenario(str(folder))
    live = plan_generated_day(seed=42, split="training", day=0)
    assert live.to_plan_json() == from_csv.to_plan_json()
    assert live.unhandled_incident_ids == from_csv.unhandled_incident_ids
    assert [i.id for i in live.scenario.incidents] == [i.id for i in from_csv.scenario.incidents]
