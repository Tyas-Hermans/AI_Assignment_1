#!/usr/bin/env python3
"""Evaluate the planner on a range of generated days and save the results.

Example (the baseline on the 24 validation days):
    python evaluate.py --seed 42 --split validation --days 24 --out results/baseline_validation

With repositioning by the learned forecast (Phase B):
    python evaluate.py --seed 42 --split validation --days 24 --policy forecast \\
        --model models/forecast.npz --out results/forecast_validation

The control: the same repositioning rule with the non-learned forecast "the last
hour repeats" instead of the network (separates learning from repositioning):
    python evaluate.py --seed 73 --split evaluation --days 8 --policy last-hour \\
        --out results/lasthour_evaluation

Every day is generated live by the supplied generator from (seed, split, day
index), so the results can be reproduced from the seed alone; no scenario
folders are needed. Each plan is also checked by the validator. Writes:

    days.csv       one row per day (the statistics of statistics.txt as numbers,
                   plus whether the plan is valid and the planning run time)
    incidents.csv  one row per released incident (when its team departed and
                   arrived, whether it met its deadline, or that it stayed unhandled)
    summary.txt    mean, standard deviation, min and max of every day figure,
                   and the command that produced it
"""

from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
import time
from typing import List

from ers.planner import LAST_HOUR, PlanResult, plan_generated_day
from ers.reposition import RepositionConfig
from ers.stats import compute_metrics, group_teams
from ers.validator import validate_plan

INCIDENT_COLUMNS = [
    "split", "day", "incident_id", "priority", "required_capability", "timestamp",
    "deadline", "handled", "team_size", "departure", "first_arrival", "team_arrival",
    "queue_wait", "drive_time", "response", "lateness", "met_deadline",
]


def incident_rows(result: PlanResult, split: str, day: int) -> List[dict]:
    """One row per released incident.

    queue_wait = departure - timestamp (time before anyone leaves),
    drive_time = team_arrival - departure (until the whole team is there),
    response   = team_arrival - timestamp = queue_wait + drive_time,
    lateness   = max(0, team_arrival - deadline).
    Unhandled incidents have empty timing fields.
    """
    teams = group_teams(result)
    rows = []
    for inc in result.scenario.incidents:
        row = {
            "split": split, "day": day, "incident_id": inc.id, "priority": inc.priority,
            "required_capability": inc.required_capability, "timestamp": inc.timestamp,
            "deadline": inc.deadline, "handled": inc.id in teams,
        }
        if inc.id in teams:
            team = teams[inc.id]
            departure = team[0].start_time
            team_arrival = team[0].team_arrival_time
            row.update(
                team_size=len(team),
                departure=departure,
                first_arrival=min(a.arrival_time for a in team),
                team_arrival=team_arrival,
                queue_wait=departure - inc.timestamp,
                drive_time=team_arrival - departure,
                response=team_arrival - inc.timestamp,
                lateness=max(0.0, team_arrival - inc.deadline),
                met_deadline=team[0].meets_deadline,
            )
        else:
            row["met_deadline"] = False
        rows.append(row)
    return rows


def summarise(day_rows: List[dict], command: str) -> str:
    """Mean, standard deviation (n-1), min and max of every numeric day column."""
    numeric = [k for k, v in day_rows[0].items() if isinstance(v, (int, float))
               and not isinstance(v, bool) and k != "day"]
    lines = [f"Command: {command}", f"Days: {len(day_rows)}", "",
             f"{'figure':28s} {'mean':>10s} {'std':>10s} {'min':>10s} {'max':>10s}"]
    for key in numeric:
        values = [row[key] for row in day_rows]
        std = statistics.stdev(values) if len(values) > 1 else 0.0
        lines.append(f"{key:28s} {statistics.mean(values):10.2f} {std:10.2f} "
                     f"{min(values):10.2f} {max(values):10.2f}")
    lines.append("")
    lines.append(f"All plans valid: {all(row['valid'] for row in day_rows)}")
    return "\n".join(lines) + "\n"


def main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, required=True, help="generator master seed")
    parser.add_argument("--split", choices=("training", "validation", "evaluation"), required=True)
    parser.add_argument("--days", type=int, required=True, help="number of days")
    parser.add_argument("--first-day", type=int, default=0, help="first zero-based day index")
    parser.add_argument("--demand-scale", type=float, default=1.0)
    parser.add_argument("--policy", choices=("baseline", "forecast", "last-hour"),
                        default="baseline",
                        help="forecast: reposition with the trained network; last-hour: "
                             "the same rule with the non-learned forecast (control)")
    parser.add_argument("--model", default="models/forecast.npz",
                        help="saved forecast model (only with --policy forecast)")
    parser.add_argument("--min-gain", type=float, default=RepositionConfig.min_gain)
    parser.add_argument("--max-move", type=float, default=RepositionConfig.max_move)
    parser.add_argument("--out", required=True, help="output folder")
    args = parser.parse_args(argv[1:])

    os.makedirs(args.out, exist_ok=True)
    day_rows, all_incident_rows = [], []
    for day in range(args.first_day, args.first_day + args.days):
        started = time.perf_counter()
        result = plan_generated_day(
            args.seed, args.split, day, args.demand_scale,
            forecast_path={"baseline": None, "forecast": args.model,
                           "last-hour": LAST_HOUR}[args.policy],
            reposition=RepositionConfig(min_gain=args.min_gain, max_move=args.max_move),
        )
        runtime = time.perf_counter() - started
        valid = validate_plan(result.scenario, result.to_plan_json()).valid

        metrics = compute_metrics(result)
        metrics.pop("unhandled_ids")
        day_rows.append({"split": args.split, "day": day, **metrics,
                         "valid": valid, "runtime_s": runtime})
        all_incident_rows.extend(incident_rows(result, args.split, day))
        print(f"{args.split} day {day}: {metrics['pct_met']:.1f}% deadlines met, "
              f"{metrics['unhandled']} unhandled, {'VALID' if valid else 'INVALID'}, "
              f"{runtime:.1f} s", flush=True)

    with open(os.path.join(args.out, "days.csv"), "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(day_rows[0]))
        writer.writeheader()
        writer.writerows(day_rows)
    with open(os.path.join(args.out, "incidents.csv"), "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=INCIDENT_COLUMNS)
        writer.writeheader()
        writer.writerows(all_incident_rows)
    command = "python evaluate.py " + " ".join(argv[1:])
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(summarise(day_rows, command))
    print(f"wrote {args.out}/days.csv, incidents.csv, summary.txt")
    return 0 if all(row["valid"] for row in day_rows) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
