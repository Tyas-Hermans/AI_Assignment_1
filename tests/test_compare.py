"""Tests for compare.py: the paired day-by-day comparison of two evaluate.py runs."""

import csv
import math

import pytest

import compare


def _write_days(folder, rows):
    folder.mkdir()
    with open(folder / "days.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return str(folder)


def _row(day, pct_met, **extra):
    return {"split": "evaluation", "day": day, "pct_met": pct_met, **extra}


def test_paired_difference_worked_out_by_hand(tmp_path):
    # Day by day: 50 -> 52 (+2), 60 -> 59 (-1), 40 -> 45 (+5); the rows of the
    # second run are in another order, so pairing must go by day, not by row.
    a = _write_days(tmp_path / "a", [_row(0, 50), _row(1, 60), _row(2, 40)])
    b = _write_days(tmp_path / "b", [_row(2, 45), _row(0, 52), _row(1, 59)])
    (r,) = compare.compare(compare.read_days(a), compare.read_days(b))
    assert r["figure"] == "pct_met"
    assert r["first"] == pytest.approx(50.0)
    assert r["second"] == pytest.approx(52.0)
    assert r["diff"] == pytest.approx(2.0)          # mean of +2, -1, +5
    assert r["sd"] == pytest.approx(3.0)            # sqrt(((0)^2 + 3^2 + 3^2) / 2)
    assert r["se"] == pytest.approx(3.0 / math.sqrt(3))
    assert (r["higher"], r["lower"], r["equal"]) == (2, 1, 0)


def test_runs_on_different_days_are_refused(tmp_path):
    a = _write_days(tmp_path / "a", [_row(0, 50), _row(1, 60)])
    b = _write_days(tmp_path / "b", [_row(0, 50), _row(2, 60)])
    with pytest.raises(ValueError, match="same days"):
        compare.compare(compare.read_days(a), compare.read_days(b))


def test_a_figure_only_one_run_has_is_skipped(tmp_path):
    # The committed baseline was made before repositioning existed, so it has no
    # reposition columns; the comparison uses only the figures both runs have.
    a = _write_days(tmp_path / "a", [_row(0, 50), _row(1, 60)])
    b = _write_days(tmp_path / "b", [_row(0, 50, reposition_moves=80),
                                     _row(1, 60, reposition_moves=90)])
    results = compare.compare(compare.read_days(a), compare.read_days(b))
    assert [r["figure"] for r in results] == ["pct_met"]
    assert (results[0]["higher"], results[0]["lower"], results[0]["equal"]) == (0, 0, 2)
    # The same when the run without the column comes second.
    results = compare.compare(compare.read_days(b), compare.read_days(a))
    assert [r["figure"] for r in results] == ["pct_met"]


def test_command_line_writes_the_table(tmp_path, capsys):
    a = _write_days(tmp_path / "a", [_row(0, 50), _row(1, 60)])
    b = _write_days(tmp_path / "b", [_row(0, 51), _row(1, 63)])
    out = tmp_path / "cmp.txt"
    assert compare.main([a, b, "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert text == capsys.readouterr().out
    assert "Days: 2" in text
    assert "pct_met" in text and "+2.00" in text and "2/0/0" in text
