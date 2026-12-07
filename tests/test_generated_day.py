"""Step A7: whole-day tests on a generated day (seed 42, validation day 0).

1. Never idle while able: an incident is never left open while a team that
   could serve it stays idle. With shifts, this replaces the Assignment 1 rule
   "only unreachable incidents stay unhandled": an incident can now also stay
   unhandled because higher-priority incidents keep taking every team that
   could serve it until all shifts end (starvation, a documented limitation).
2. Reproducibility: the same seed gives the identical plan and statistics.
3. End-to-end: run.py on a generated folder writes a VALID plan and the new
   statistics lines.
"""

import os
import subprocess
import sys

import pytest

import ers.allocation as allocation
import run as entrypoint
from ers.planner import plan_scenario

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GENERATOR = os.path.join(ROOT, "generator", "incident_generator.py")


@pytest.fixture(scope="module")
def day_folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("generated") / "day"
    subprocess.run(
        [sys.executable, GENERATOR, "--seed", "42", "--split", "validation",
         "--day", "0", "--output", str(folder)],
        check=True, capture_output=True,
    )
    return folder


def test_no_incident_waits_while_a_team_for_it_is_idle(day_folder, monkeypatch):
    checked = []
    original = allocation.solve_event_csp

    def spy(open_incidents, free, locations, responders, now, routes, waiting_ids=frozenset()):
        choice = original(open_incidents, free, locations, responders, now, routes, waiting_ids)
        used = {rid for cand in choice.values() for rid in cand.responder_ids}
        for inc in open_incidents:
            if inc.id in choice:
                continue
            # The same domain the CSP had: a waiting incident only accepts
            # on-time teams, so a late team staying idle is allowed then.
            domain = allocation._candidates_for_incident(
                inc, free, locations, responders, now, routes,
                on_time_only=inc.id in waiting_ids,
            )
            idle = [c.responder_ids for c in domain if used.isdisjoint(c.responder_ids)]
            assert not idle, f"{inc.id} left open at t={now} while team {idle[0]} was idle"
        checked.append(now)
        return choice

    monkeypatch.setattr(allocation, "solve_event_csp", spy)
    plan_scenario(str(day_folder))
    assert len(checked) > 100  # the check really ran at many decision moments


def _fingerprint(hash_seed):
    """Plan + statistics of one generated day, computed in a fresh Python process."""
    code = (
        "import hashlib, json\n"
        "from ers.planner import plan_generated_day\n"
        "from ers.stats import build_statistics\n"
        "r = plan_generated_day(seed=42, split='validation', day=0)\n"
        "text = json.dumps(r.to_plan_json()) + build_statistics(r)\n"
        "print(hashlib.sha256(text.encode()).hexdigest())\n"
    )
    env = dict(os.environ, PYTHONHASHSEED=str(hash_seed))
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                         check=True, capture_output=True, text=True)
    return out.stdout.strip()


def test_same_seed_gives_the_same_plan():
    # Two separate processes with a different PYTHONHASHSEED: this also catches
    # any result that depends on the iteration order of a set of strings, which
    # changes between processes (two runs in one process would not show it).
    assert _fingerprint(1) == _fingerprint(2)


def test_run_py_on_a_generated_day(day_folder, tmp_path):
    code = entrypoint.main(["run.py", str(day_folder), str(tmp_path)])
    assert code == 0  # run.py returns 0 only when its own plan validates
    stats = (tmp_path / "statistics.txt").read_text(encoding="utf-8")
    for needle in (
        "incidents handled",
        "Teams and shifts:",
        "Average first-on-scene time",
        "Deadlines met per priority",
        "Critical:",
        "Responder jobs ending in overtime",
    ):
        assert needle in stats
