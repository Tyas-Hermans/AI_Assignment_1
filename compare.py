#!/usr/bin/env python3
"""Compare two evaluate.py runs on the same days, day by day.

Example (the frozen evaluation):
    python compare.py results/baseline_evaluation results/forecast_evaluation \\
        --out results/comparison_evaluation.txt

Both folders must hold a days.csv for exactly the same (split, day) pairs. Because
both policies plan the same days, the fair comparison is paired: for every day
take  difference = second - first,  then report the mean difference, its standard
deviation over the days, the standard error (sd / sqrt(days)), and on how many
days the second run was higher, lower or equal. Comparing paired days removes
the day-to-day variation in demand, which is much larger than the effect of a
policy.

A figure that only one run has (e.g. the reposition columns, absent from runs
made before repositioning existed) is skipped.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import statistics
import sys
from typing import Dict, List, Tuple

# The figures to compare, in this order (all columns of days.csv).
FIGURES = [
    "pct_met", "pct_met_Critical", "pct_met_High", "pct_met_Medium", "pct_met_Low",
    "deadlines_met", "unhandled", "avg_response", "avg_first_on_scene",
    "overtime_jobs", "overtime_total_s",
    "reposition_moves", "reposition_interrupted", "reposition_drive_s", "runtime_s",
]


def read_days(folder: str) -> Dict[Tuple[str, int], Dict[str, str]]:
    """The rows of folder/days.csv, keyed by (split, day)."""
    with open(os.path.join(folder, "days.csv"), newline="", encoding="utf-8") as f:
        return {(row["split"], int(row["day"])): row for row in csv.DictReader(f)}


def compare(first: Dict[Tuple[str, int], Dict[str, str]],
            second: Dict[Tuple[str, int], Dict[str, str]]) -> List[dict]:
    """One result per figure that both runs have; raises if the days differ."""
    if set(first) != set(second):
        raise ValueError("the two runs do not cover the same days: "
                         f"only in the first {sorted(set(first) - set(second))}, "
                         f"only in the second {sorted(set(second) - set(first))}")
    if len(first) < 2:
        raise ValueError("need at least 2 days for a standard deviation")
    days = sorted(first)
    some_first, some_second = first[days[0]], second[days[0]]
    results = []
    for name in FIGURES:
        if name not in some_first or name not in some_second:
            continue
        a = [float(first[d][name]) for d in days]
        b = [float(second[d][name]) for d in days]
        diff = [y - x for x, y in zip(a, b)]
        sd = statistics.stdev(diff)
        results.append({
            "figure": name,
            "first": statistics.mean(a),
            "second": statistics.mean(b),
            "diff": statistics.mean(diff),
            "sd": sd,
            "se": sd / math.sqrt(len(diff)),
            "higher": sum(1 for d in diff if d > 0),
            "lower": sum(1 for d in diff if d < 0),
            "equal": sum(1 for d in diff if d == 0),
        })
    return results


def report(first_name: str, second_name: str, n_days: int, results: List[dict]) -> str:
    lines = [
        f"First:  {first_name}",
        f"Second: {second_name}",
        f"Days: {n_days} (paired; difference = second - first)",
        "",
        f"{'figure':<24}{'first':>11}{'second':>11}{'diff':>10}{'sd':>10}{'se':>9}"
        f"  higher/lower/equal",
    ]
    for r in results:
        lines.append(
            f"{r['figure']:<24}{r['first']:>11.2f}{r['second']:>11.2f}{r['diff']:>+10.2f}"
            f"{r['sd']:>10.2f}{r['se']:>9.2f}  {r['higher']}/{r['lower']}/{r['equal']}")
    return "\n".join(lines) + "\n"


def main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("first", help="folder of the first run (e.g. the baseline)")
    parser.add_argument("second", help="folder of the second run")
    parser.add_argument("--out", help="also write the table to this file")
    args = parser.parse_args(argv)
    first, second = read_days(args.first), read_days(args.second)
    text = report(args.first, args.second, len(first), compare(first, second))
    print(text, end="")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
