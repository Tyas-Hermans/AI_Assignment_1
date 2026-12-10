#!/usr/bin/env python3
"""Train the demand forecast (Phase B, step B2) and save it.

Example (the model used by the planner):
    python train_forecast.py --out models

Data, all from the generator with master seed 42 (offline training data):
    training days 0..79    fit the network and the input standardisation
    training days 80..95   hold-out: early stopping and the choice of hidden size
                           (default sizes 16, 32, 64, 128)
    validation days 0..23  only *reported* here (forecast errors vs the two
                           reference forecasts); they choose nothing

Writes:
    <out>/forecast.npz     weights, standardisation, region order (ForecastModel)
    <out>/config.json      settings, the command, hold-out loss per hidden size,
                           and the validation errors of the MLP and the references
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from typing import List

import numpy as np

from ers import forecast as F
from ers.data_loader import load_scenario
from ers.graph import PlanningParams
from ers.mlp import ForecastModel, TrainConfig, train_mlp
from ers.planner import _build_graph
from ers.release import CITY_DIR, DAY_LENGTH

SAMPLES_PER_DAY = int(DAY_LENGTH // F.STEP)


def main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=42, help="generator master seed")
    parser.add_argument("--train-days", type=int, default=80)
    parser.add_argument("--holdout-days", type=int, default=16)
    parser.add_argument("--validation-days", type=int, default=24)
    parser.add_argument("--hidden", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--init-seed", type=int, default=0, help="numpy seed for weights and shuffling")
    parser.add_argument("--out", default="models")
    args = parser.parse_args(argv[1:])

    city = load_scenario(CITY_DIR, load_incidents=False)
    region_of = F.station_regions(_build_graph(city, PlanningParams()))
    regions = sorted(set(region_of.values()))

    X, Y = map(np.array, F.dataset(args.seed, "training",
                                    args.train_days + args.holdout_days, region_of))
    cut = args.train_days * SAMPLES_PER_DAY
    X_train, Y_train, X_hold, Y_hold = X[:cut], Y[:cut], X[cut:], Y[cut:]
    mean, std = ForecastModel.standardiser(X_train)   # training days only

    # Choose the hidden size on the hold-out days.
    trials, best = [], None
    for hidden in args.hidden:
        config = TrainConfig(hidden=hidden, learning_rate=args.learning_rate, seed=args.init_seed)
        started = time.perf_counter()
        net, history, best_epoch = train_mlp((X_train - mean) / std, Y_train,
                                             (X_hold - mean) / std, Y_hold, config)
        # Measured on the returned (best) weights; best_epoch 0 means that no
        # epoch beat the initial weights.
        hold_mse = net.loss(net.predict((X_hold - mean) / std), Y_hold)
        trials.append({"hidden": hidden, "best_epoch": best_epoch, "epochs_run": len(history),
                       "train_mse": net.loss(net.predict((X_train - mean) / std), Y_train),
                       "holdout_mse": hold_mse, "seconds": round(time.perf_counter() - started, 2)})
        print(f"hidden {hidden}: hold-out MSE {hold_mse:.3f} (best epoch {best_epoch} of {len(history)})")
        if best is None or hold_mse < best[0]:
            best = (hold_mse, hidden, config, net)
    _, hidden, config, net = best
    model = ForecastModel(net, mean, std, regions)

    # Report (choose nothing): forecast errors on the validation days.
    X_val, Y_val = F.dataset(args.seed, "validation", args.validation_days, region_of)
    reference_avg = F.TimeOfDayAverage().fit(X_train.tolist(), Y_train.tolist())
    validation = {
        name: F.forecast_errors(predict, X_val, Y_val)
        for name, predict in [("mlp", model), ("last_hour", F.last_hour_forecast),
                              ("time_of_day_average", reference_avg)]
    }
    for name, e in validation.items():
        print(f"validation {name:20s} MAE {e['mae']:.2f}  RMSE {e['rmse']:.2f}  "
              f"top-region hit {100 * e['top_region_hit']:.1f}%")

    info = {
        "command": "python train_forecast.py " + " ".join(argv[1:]),
        "generator_seed": args.seed,
        "training_days": [0, args.train_days - 1],
        "holdout_days": [args.train_days, args.train_days + args.holdout_days - 1],
        "validation_days": [0, args.validation_days - 1],
        "features": {"windows_s": list(F.WINDOWS), "horizon_s": F.HORIZON, "step_s": F.STEP},
        "regions": regions,
        "chosen": dataclasses.asdict(config),
        "trials": trials,
        "validation_errors": validation,
    }
    os.makedirs(args.out, exist_ok=True)
    model.save(os.path.join(args.out, "forecast.npz"), info)
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2)
        fh.write("\n")
    print(f"chosen hidden size {hidden}; wrote {args.out}/forecast.npz and config.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
