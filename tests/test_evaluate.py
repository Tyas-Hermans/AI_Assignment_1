"""Tests for evaluate.py (step A8), on 2 validation days."""

import csv

import pytest

import evaluate


@pytest.fixture(scope="module")
def outputs(tmp_path_factory):
    out = tmp_path_factory.mktemp("eval")
    code = evaluate.main(["evaluate.py", "--seed", "42", "--split", "validation",
                          "--days", "2", "--out", str(out)])
    days = list(csv.DictReader(open(out / "days.csv", encoding="utf-8")))
    incidents = list(csv.DictReader(open(out / "incidents.csv", encoding="utf-8")))
    summary = (out / "summary.txt").read_text(encoding="utf-8")
    return code, days, incidents, summary


def test_one_row_per_day_and_all_plans_valid(outputs):
    code, days, _, summary = outputs
    assert code == 0
    assert [(d["split"], d["day"]) for d in days] == [("validation", "0"), ("validation", "1")]
    assert all(d["valid"] == "True" for d in days)
    assert "All plans valid: True" in summary


def test_incident_rows_agree_with_day_rows(outputs):
    # Two ways of counting the same thing must give the same numbers.
    _, days, incidents, _ = outputs
    for d in days:
        rows = [r for r in incidents if r["day"] == d["day"]]
        assert len(rows) == int(d["incidents"])
        assert sum(r["handled"] == "True" for r in rows) == int(d["handled"])
        assert sum(r["met_deadline"] == "True" for r in rows) == int(d["deadlines_met"])
        assert sum(r["priority"] == "Critical" for r in rows) == int(d["total_Critical"])


def test_incident_timing_adds_up(outputs):
    _, _, incidents, _ = outputs
    for r in incidents:
        if r["handled"] == "True":
            assert float(r["queue_wait"]) >= -1e-9
            assert float(r["response"]) == pytest.approx(
                float(r["queue_wait"]) + float(r["drive_time"]))
            assert (r["met_deadline"] == "True") == (float(r["lateness"]) == 0.0)


def test_summary_has_mean_and_std(outputs):
    _, _, _, summary = outputs
    lines = summary.splitlines()
    assert lines[0] == "Command: python evaluate.py --seed 42 --split validation --days 2 --out " + lines[0].split("--out ")[1]
    assert lines[3].split() == ["figure", "mean", "std", "min", "max"]
    assert any(line.startswith("pct_met ") for line in lines)
