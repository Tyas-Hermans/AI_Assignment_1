"""Tests for step A1: multi-skill requirements and responder shifts in the loader.

Uses a temporary scenario folder (the fixed city from generator/city plus two
hand-written incidents), so these tests do not depend on the git-ignored data/.
"""

import os
import shutil

import pytest

from ers.data_loader import ALWAYS_ON_DUTY, load_scenario

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CITY_DIR = os.path.join(ROOT, "generator", "city")

# One incident with a single skill and one that needs two skills.
INCIDENTS_CSV = (
    "incident_id,location,priority,deadline,required_capability,timestamp,time_required\n"
    "I1,N10,High,900,First aid,100,500\n"
    "I2,N20,Critical,800,Medical emergency;CPR,200,1000\n"
)


@pytest.fixture
def city_folder(tmp_path):
    """A temporary Assignment 2 scenario: the fixed city plus INCIDENTS_CSV."""
    for name in os.listdir(CITY_DIR):
        shutil.copy(os.path.join(CITY_DIR, name), tmp_path / name)
    (tmp_path / "incidents.csv").write_text(INCIDENTS_CSV, encoding="utf-8")
    return tmp_path


# --- multiple skills ------------------------------------------------------- #

def test_single_and_multi_skill_requirements(city_folder):
    incidents = {i.id: i for i in load_scenario(str(city_folder)).incidents}
    assert incidents["I1"].required_capabilities == {"First aid"}
    assert incidents["I2"].required_capabilities == {"Medical emergency", "CPR"}
    # Decision 1B: the raw text is kept unchanged next to the parsed set.
    assert incidents["I2"].required_capability == "Medical emergency;CPR"


def test_responder_capabilities_are_split(city_folder):
    responders = {r.id: r for r in load_scenario(str(city_folder)).responders}
    # responders.csv: R4,Ambulance,H1,Medical emergency;First aid;CPR;Life support
    assert responders["R4"].capabilities == {
        "Medical emergency", "First aid", "CPR", "Life support",
    }


# --- shifts ---------------------------------------------------------------- #

def test_shift_boundaries(city_folder):
    # shifts.csv: R2 works [3600, 18000) and [25200, 39600).
    r2 = {r.id: r for r in load_scenario(str(city_folder)).responders}["R2"]
    assert r2.shifts == ((3600.0, 18000.0), (25200.0, 39600.0))
    assert not r2.on_duty(3599)
    assert r2.on_duty(3600)        # the start is included
    assert r2.on_duty(17999)
    assert not r2.on_duty(18000)   # the end is excluded
    assert r2.on_duty(25200)       # second shift
    assert r2.shift_end(4000) == 18000
    assert r2.shift_end(20000) is None          # off duty between shifts
    assert r2.next_shift_start(0) == 3600
    assert r2.next_shift_start(20000) == 25200
    assert r2.next_shift_start(30000) is None   # no later shift


def test_on_duty_count_at_start(city_folder):
    responders = load_scenario(str(city_folder)).responders
    assert len(responders) == 30
    # Counted separately from shifts.csv: 17 responders have a shift containing t = 0.
    assert sum(r.on_duty(0) for r in responders) == 17


def test_assignment1_scenarios_are_always_on_duty(any_scenario):
    """Decision 3A: without shifts.csv every responder is always on duty."""
    for r in any_scenario.responders:
        assert r.shifts == ALWAYS_ON_DUTY
        assert r.on_duty(0) and r.on_duty(1e9)


# --- bad roster data fails loudly (decision 4B) ---------------------------- #

def _drop_r2(text):
    return "".join(
        line for line in text.splitlines(keepends=True) if not line.startswith("R2,")
    )


def _add_unknown(text):
    return text + "R99,0,100\n"


def _reverse_r2_shift(text):
    return text.replace("R2,3600,18000", "R2,18000,3600")


def _add_overlap(text):
    return text + "R1,100,200\n"  # R1 already works [0, 14400)


@pytest.mark.parametrize(
    "change, message",
    [
        (_drop_r2, "no shifts for responder"),
        (_add_unknown, "unknown responder"),
        (_reverse_r2_shift, "start >= end"),
        (_add_overlap, "overlapping shifts"),
    ],
)
def test_bad_roster_fails_loudly(city_folder, change, message):
    path = city_folder / "shifts.csv"
    path.write_text(change(path.read_text(encoding="utf-8")), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_scenario(str(city_folder))
