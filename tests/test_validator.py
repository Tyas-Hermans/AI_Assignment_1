"""Tests for the independent plan validator.

These check both directions: a correct plan passes, and each kind of corrupted
plan is actually rejected (so the validator is not a rubber stamp).
"""

import copy
import dataclasses

import pytest

from ers.data_loader import Incident

from ers.planner import plan_generated_day, plan_scenario
from ers.validator import validate_plan


def planned(scenario_folder):
    result = plan_scenario(scenario_folder)
    return result.scenario, result.to_plan_json()


def test_generated_plan_is_valid(any_scenario_folder):
    scenario, plan = planned(any_scenario_folder)
    report = validate_plan(scenario, plan)
    assert report.valid, report.summary()


def test_rejects_capability_mismatch(scenario1_folder):
    scenario, plan = planned(scenario1_folder)
    # Swap in a responder that lacks the required capability.
    bad = copy.deepcopy(plan)
    bad[0]["responder_id"] = _responder_without_capability(scenario, bad[0])
    report = validate_plan(scenario, bad)
    assert not report.valid


def test_rejects_nonexistent_road(scenario1_folder):
    scenario, plan = planned(scenario1_folder)
    bad = copy.deepcopy(plan)
    # Insert a fake node into the path so a step is not a real road.
    bad[0]["path"] = [bad[0]["path"][0], "GHOST", bad[0]["path"][-1]]
    report = validate_plan(scenario, bad)
    assert not report.valid
    assert any("does not exist" in e for c in report.checks for e in c.errors)


def test_rejects_blocked_road(scenario1_folder):
    scenario, plan = planned(scenario1_folder)
    # (N1,N2) is believed blocked in Scenario1; force a plan step to use it.
    bad = copy.deepcopy(plan)
    bad.append(
        {"responder_id": plan[0]["responder_id"], "incident_id": plan[0]["incident_id"],
         "path": ["N1", "N2"], "time": 0}
    )
    report = validate_plan(scenario, bad)
    assert not report.valid
    assert any("blocked" in e for c in report.checks for e in c.errors)


def test_rejects_duplicate_incident(scenario1_folder):
    scenario, plan = planned(scenario1_folder)
    bad = copy.deepcopy(plan)
    bad.append(copy.deepcopy(bad[0]))  # same incident twice
    report = validate_plan(scenario, bad)
    assert not report.valid
    assert any("more than once" in e for c in report.checks for e in c.errors)


def test_rejects_start_before_timestamp(scenario1_folder):
    scenario, plan = planned(scenario1_folder)
    # Find an incident with a positive timestamp and dispatch it too early.
    late = next(i for i in scenario.incidents if i.timestamp > 0)
    bad = copy.deepcopy(plan)
    bad.append(
        {"responder_id": plan[0]["responder_id"], "incident_id": late.id,
         "path": [scenario.responders[0].start_location], "time": -1}
    )
    report = validate_plan(scenario, bad)
    assert not report.valid


def _responder_without_capability(scenario, entry):
    incident = next(i for i in scenario.incidents if i.id == entry["incident_id"])
    for r in scenario.responders:
        if not incident.required_capabilities <= r.capabilities:
            return r.id
    pytest.skip("no capability-mismatched responder available")


# --------------------------------------------------------------------------- #
# Assignment 2: teams and shifts, on a generated day (seed 42, training day 0)
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def generated_day():
    result = plan_generated_day(seed=42, split="training", day=0)
    return result.scenario, result.to_plan_json()


def _errors(report):
    return [e for c in report.checks for e in c.errors]


def test_generated_day_plan_is_valid(generated_day):
    # Includes 2-member teams, shift starts at the station and overtime jobs.
    scenario, plan = generated_day
    report = validate_plan(scenario, plan)
    assert report.valid, report.summary()[:2000]


def _a_team(plan):
    """The plan lines of the first incident served by a team of two."""
    by_incident = {}
    for e in plan:
        by_incident.setdefault(e["incident_id"], []).append(e)
    return next(lines for lines in by_incident.values() if len(lines) == 2)


def test_rejects_team_missing_a_skill(generated_day):
    scenario, plan = generated_day
    dropped = _a_team(plan)[1]
    bad = [e for e in copy.deepcopy(plan) if e != dropped]
    assert any("lacks required skill" in e for e in _errors(validate_plan(scenario, bad)))


def test_rejects_team_members_departing_at_different_times(generated_day):
    scenario, plan = generated_day
    member = _a_team(plan)[1]
    bad = copy.deepcopy(plan)
    next(e for e in bad if e == member)["time"] += 1
    assert any("different times" in e for e in _errors(validate_plan(scenario, bad)))


def test_rejects_dispatch_while_off_duty(generated_day):
    scenario, plan = generated_day
    bad = copy.deepcopy(plan)
    entry = bad[0]
    off_duty = next(r for r in scenario.responders if not r.on_duty(entry["time"]))
    entry["responder_id"] = off_duty.id
    assert any("off duty" in e for e in _errors(validate_plan(scenario, bad)))


def test_team_member_stays_busy_until_the_team_work_is_done(generated_day):
    # A member that arrives before the rest of its team must stay busy until
    # team arrival + time_required (not its own arrival + time_required).
    scenario, plan = generated_day
    report = validate_plan(scenario, plan)
    incidents = {i.id: i for i in scenario.incidents}
    responders = {r.id: r for r in scenario.responders}
    for c in report.checks:
        own_done = c.arrival_time + incidents[c.incident_id].time_required
        team_done = c.team_arrival_time + incidents[c.incident_id].time_required
        if team_done - own_done > 2 and responders[c.responder_id].on_duty(own_done + 1):
            early = c
            break
    else:
        pytest.skip("no team with a clearly earlier member on this day")
    inc = incidents[early.incident_id]
    skill = sorted(responders[early.responder_id].capabilities)[0]
    # An extra incident at the same place, released when the early member's own
    # work would be done; it is sent there 1 s later, still before team_done.
    extra = Incident("EXTRA", inc.location, "Low", 1e9, skill, own_done, 1)
    scenario2 = dataclasses.replace(scenario, incidents=scenario.incidents + [extra])
    bad = copy.deepcopy(plan) + [{
        "responder_id": early.responder_id, "incident_id": "EXTRA",
        "path": [inc.location], "time": own_done + 1,
    }]
    errors = [e for c in validate_plan(scenario2, bad).checks
              if c.incident_id == "EXTRA" for e in c.errors]
    assert any("before responder free" in e for e in errors), errors
