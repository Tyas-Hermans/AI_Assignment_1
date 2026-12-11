# Emergency Response System (ERS)

An AI decision-support system for emergency response after a severe storm. For a
given scenario it estimates uncertain road conditions, assigns responders to
incidents, and plans routes through the city graph — then writes `plan.json` and
`statistics.txt`.

It implements four course concepts, each in its own module:

| Concept | Module | What it does |
|---|---|---|
| **Bayesian reasoning** | `ers/bayes.py` | posterior `P(Status \| weather, reports)` per road |
| **Hidden Markov Model** | `ers/hmm.py` | forward algorithm → belief over current traffic level |
| **Search** | `ers/search.py` | A* over expected travel times (Dijkstra as oracle) |
| **Constraint-based allocation** | `ers/allocation.py` | event-driven simulation + backtracking CSP |

A step-by-step explanation of every design decision is in
[`IMPLEMENTATION_NOTES.md`](IMPLEMENTATION_NOTES.md) (Assignment 1) and
[`IMPLEMENTATION_NOTES2.md`](IMPLEMENTATION_NOTES2.md) (Assignment 2).

**Assignment 2** adapts this system (multi-skill teams, shifts, incidents released
over time by the supplied generator) and adds a learning component: a demand
forecast (a small neural network) that repositions idle responders. See
[Assignment 2](#assignment-2) below.

## Requirements

- Python 3 (tested with Python 3.14). The planner itself (the baseline) uses
  only the standard library.
- `numpy` (pinned in `requirements.txt`) is needed for the learning component:
  training the forecast and planning with `--forecast` / `--policy forecast`.
- `pytest` is needed only to run the tests.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # installs numpy and pytest
```

## Running

```bash
python run.py <scenario_folder> [output_folder] [--forecast models/forecast.npz]
```

Examples:

```bash
python run.py Scenarios/Scenario1            # writes to the current directory
python run.py Scenarios/Scenario2 out/s2     # writes to out/s2/
```

This generates:

- **`plan.json`** — a list of assignments, each with `responder_id`,
  `incident_id`, `path` (list of node ids), and `time` (departure time).
  With `--forecast` it also holds **reposition moves**: lines with
  `"incident_id": null` (see [Format deviation](#format-deviation-reposition-moves-in-planjson)).
- **`statistics.txt`** — incidents handled, responders used, average response
  time, % deadlines met, unhandled incidents, and the definitions used.

The entry point also validates the plan it produced and prints whether it is
valid. All times are in **seconds**, distances in **metres**, speeds in **m/s**.

## Tests

```bash
python -m pytest -q        # 134 tests, about 50 s
```

The suite covers each component (a hand-checkable Bayes posterior, HMM beliefs
summing to 1, A* cost equal to Dijkstra, the CSP respecting capabilities and
availability) and runs all three scenarios through the independent validator,
including deliberately corrupted plans to confirm the validator rejects them.
The Assignment 2 tests are listed in [Assignment 2 → Tests](#tests-1).

## How it works (pipeline)

```
scenario folder
   ├─ bayes : P(Open/Congested/Blocked) per road from weather + noisy reports
   ├─ hmm   : P(Low/Medium/High) current traffic per road from observations
   ├─ graph : expected time = (distance/speed) · status_mult · traffic_mult;
   │          roads with P(Blocked) > 0.5 are removed
   ├─ allocation : event-driven simulation; at each decision moment a small CSP
   │               (backtracking + MRV + forward checking) assigns free, capable
   │               responders to open incidents, preferring priority then speed
   └─ outputs : plan.json + statistics.txt  (validated independently)
```

## Key parameters (tunable in `ers/graph.py` / `ers/allocation.py`)

- Traffic multipliers: Low 1.0, Medium 1.3, High 1.6.
- Congested multiplier: 1.5 (fixed by the assignment).
- Blocked threshold: drop a road when `P(Blocked) > 0.5`.
- Priority weights: Critical 1000, High 100, Medium 10, Low 1.

## Assumptions

1. Road-condition beliefs are computed once at `t = 0` and treated as static
   during the simulation (reports are available at time 0; traffic observations
   are historical).
2. A responder stays at the incident location after finishing.
3. A responder is occupied from **departure until arrival + time_required**.
4. `"time"` in `plan.json` is the **departure** time.
5. Deadline feasibility is judged on **expected** travel times, so a plan can be
   feasible in expectation yet miss under an unlucky road outcome.
6. **No look-ahead:** an incident exists for the planner only from its timestamp.
7. **Missed-deadline policy: wait if on time is still possible, otherwise
   serve late.** The deadline is a soft constraint. If no free responder can
   arrive in time but a *busy* one could still make it after it becomes free,
   the incident waits for it. If nobody can make the deadline any more, the
   best free responder is dispatched immediately and arrives late. An incident
   is only left unhandled if no capable responder can reach it at all.
8. A Busy responder departs from its `start_location` once
   `time_until_available` has passed.

## Known limitations

- Allocation is greedy **per decision moment**, not globally optimal over the
  whole incident stream.
- Road status and traffic penalties are combined by multiplying two independent
  factors — a defensible but not derived modelling choice.
- Serving late is still myopic: a responder sent to a hopeless (late) incident
  is busy when a later incident it could have reached on time appears. The
  wait rule only looks at responders that are busy *now*, not at incidents that
  have not appeared yet. Deadlines met on Scenario 1/2/3: skip policy 4/3/11,
  plain serve-late 4/4/8, current wait-or-serve-late 4/4/9 (all incidents
  served).

See `IMPLEMENTATION_NOTES.md` for the full reasoning, per-batch, including a bug
the validator caught during development.

---

# Assignment 2

## What changed (the adapted baseline)

| Requirement | Where | What it does |
|---|---|---|
| **Multi-skill incidents** | `ers/data_loader.py`, `ers/allocation.py` | `required_capability` may name several skills (`required_capabilities`). The CSP chooses among all *minimal* teams that cover them; the whole team departs together, and the deadline counts when the last member arrives. |
| **Shifts** | `ers/data_loader.py`, `ers/allocation.py` | `shifts.csv` gives every responder on-duty intervals. Being *free* (no job) is separate from being *on duty*. A job may only start on duty and must be expected to finish at most `MAX_OVERTIME` = 1362 s (the median job length on the training days) after the shift ends. Every shift starts at the responder's station. An incident may wait for a responder whose next shift starts early enough. |
| **Released incidents** | `ers/release.py` | The simulation only sees incidents through `release_until(t)`: `GeneratorSource` (the supplied generator, live) or `CsvReplay` (a scenario folder). |
| **Validator and statistics** | `ers/validator.py`, `ers/stats.py` | Team checks (skills covered, one joint departure), on-duty checks, response time of the whole team and of the first responder, deadlines met per priority, overtime. |
| **Evaluation** | `evaluate.py` | Plans a range of generated days and writes `days.csv`, `incidents.csv` and `summary.txt`. |

Without `shifts.csv` every responder is always on duty, so the Assignment 1
scenarios give the same plans as before.

## The learning component (deep learning)

- **Learning problem.** At time t, predict for every region how many incidents
  will be released in the next hour (t, t + 3600 s]. A region is a station area:
  each node belongs to the station (F1–F3, H1–H3, P1–P3) that reaches it
  fastest (`ers/forecast.py`, `station_regions`).
- **Inputs** (28 values). Per region, the number of incidents released in the
  last 15, 30 and 60 minutes, plus the time of day. Only released incidents are
  used, never the generator's seeds, demand rules or future rows.
- **Model.** A multilayer perceptron written by hand in numpy (`ers/mlp.py`):
  one hidden ReLU layer, mean squared error, mini-batch SGD with momentum, and
  early stopping. The inputs are standardised with the training mean and
  standard deviation.
- **Training** (`train_forecast.py`). Training days 0–79 fit the network.
  Training days 80–95 are the hold-out for early stopping and the hidden size
  (16, 32, 64 or 128; 64 was chosen). The 24 validation days are only reported.
  It writes `models/forecast.npz` (weights, standardisation, region order) and
  `models/config.json` (settings, command, losses, errors).
- **Decision it changes** (`ers/reposition.py`). Every 300 s, each idle
  responder compares staying (forecast demand of its region / responders
  there) with driving to another region's station (demand / (1 + responders
  there)). It moves only if the gain is at least `min_gain` (frozen at 0.5,
  chosen on the validation days), the drive takes at most 600 s, and it
  arrives before its shift ends. A responder whose skill an open incident still
  needs is not moved.
- **Control.** `--policy last-hour` (`evaluate.py`) or `--forecast last-hour`
  (`run.py`) runs the same rule with the same settings, but with the
  non-learned forecast "the last hour repeats" instead of the network. This
  separates the effect of *learning* from the effect of *repositioning at all*.
- **Interruptible moves.** A responder on a reposition move can still be
  dispatched. It leaves from the next node it reaches, and the move is cut
  there (`ers/allocation.py`).

### Format deviation: reposition moves in `plan.json`

A reposition move is written to `plan.json` as a line without an incident (this
one is from `run.py data/Evaluation/Scenario1 ... --forecast models/forecast.npz`):

```json
{"responder_id": "R1", "incident_id": null, "path": ["H1", "N33", "N34", "N35", "N36", "H2"], "time": 0}
```

This departs from the `plan.json` format of Assignment 1, where every line has
an incident id. The validator in `ers/validator.py` checks these lines as
moves: the responder is on duty and free at departure, the path starts where it is, and every road exists
and is open. A checker that expects an incident id on every line would reject
them. Without `--forecast` no such lines are written.

## Reproducing everything

All commands run from the repository root. Generated days are not committed
(`data/` is git-ignored); `evaluate.py` and `train_forecast.py` generate them
live from the seed, so the folders below are only needed to inspect or replay a
single day with `run.py`.

```bash
# 1. Generate the days (optional, for run.py)
python3 generator/incident_generator.py --seed 42 --training 96 --validation 24 --output data/Scenarios
python3 generator/incident_generator.py --seed 73 --evaluation 8 --output data/Evaluation

# 2. Train the forecast (seed 42, training days 0-95; deterministic)
python train_forecast.py --out models

# 3. Baseline and tuning on the 24 validation days (seed 42)
python evaluate.py --seed 42 --split validation --days 24 --out results/baseline_validation
for g in 0.5 1 2 4; do
  python evaluate.py --seed 42 --split validation --days 24 --policy forecast \
      --min-gain $g --out results/tuning_validation/min_gain_$g
  python compare.py results/baseline_validation results/tuning_validation/min_gain_$g \
      --out results/tuning_validation/comparison_min_gain_$g.txt
done

# 4. Frozen evaluation on 8 held-out days (seed 73), same workload for both
python evaluate.py --seed 73 --split evaluation --days 8 --out results/baseline_evaluation
python evaluate.py --seed 73 --split evaluation --days 8 --policy forecast --out results/forecast_evaluation
python compare.py results/baseline_evaluation results/forecast_evaluation --out results/comparison_evaluation.txt

# 5. The control: same rule, non-learned forecast "the last hour repeats"
python evaluate.py --seed 42 --split validation --days 24 --policy last-hour --out results/lasthour_validation
python compare.py results/baseline_validation results/lasthour_validation --out results/comparison_lasthour_validation.txt
python compare.py results/tuning_validation/min_gain_0.5 results/lasthour_validation --out results/comparison_network_vs_lasthour_validation.txt
python evaluate.py --seed 73 --split evaluation --days 8 --policy last-hour --out results/lasthour_evaluation
python compare.py results/baseline_evaluation results/lasthour_evaluation --out results/comparison_lasthour_evaluation.txt
python compare.py results/forecast_evaluation results/lasthour_evaluation --out results/comparison_network_vs_lasthour_evaluation.txt

# 6. One day, with and without repositioning
python run.py data/Evaluation/Scenario1 out/baseline
python run.py data/Evaluation/Scenario1 out/forecast --forecast models/forecast.npz
```

What stays fixed during the evaluation: the saved model (`models/`), the
standardisation, the region order, and the repositioning settings
(`RepositionConfig`: every 300 s, `min_gain` 0.5, at most 600 s of driving).

`compare.py` pairs the two runs by day and reports, per figure, both means, the
mean difference, its standard deviation and standard error, and the number of
days higher / lower / equal.

## Results files

| Folder / file | Contents |
|---|---|
| `results/baseline_validation/` | baseline, 24 validation days |
| `results/tuning_validation/` | forecast policy with `min_gain` 0.5 / 1 / 2 / 4 on the validation days, each compared with the baseline |
| `results/baseline_evaluation/`, `results/forecast_evaluation/` | both policies on the 8 evaluation days |
| `results/comparison_evaluation.txt` | the paired comparison of the frozen evaluation |
| `results/lasthour_validation/`, `results/lasthour_evaluation/` | the control (same rule, non-learned forecast) on both sets of days |
| `results/comparison_lasthour_*.txt`, `results/comparison_network_vs_lasthour_*.txt` | the control against the baseline, and the network against the control |
| `models/config.json` | training settings, hold-out loss per hidden size, forecast errors on the validation days |

## Tests

| File | What it covers |
|---|---|
| `tests/test_data_loader.py`, `tests/test_shifts.py`, `tests/test_teams.py` | skills, shifts, minimal teams, overtime limit |
| `tests/test_release.py`, `tests/test_generated_day.py` | releases (the simulation only sees released incidents), generated days (same seed gives the same plan; no incident waits while a team for it is idle) |
| `tests/test_validator.py`, `tests/test_stats.py`, `tests/test_evaluate.py` | validator, statistics, evaluation files |
| `tests/test_forecast.py` | regions, features and targets, reference forecasts |
| `tests/test_mlp.py` | numerical gradient check, training, save/load, the training script |
| `tests/test_reposition.py` | the rule, interrupted moves, the validator's move checks, the baseline unchanged, the control |
| `tests/test_compare.py` | the paired comparison |

## Assumptions and limitations (Assignment 2)

- **Repositioning is skill-blind.** The forecast counts all incidents in a
  region, not per responder type, so a responder can be moved to a region
  whose expected incidents need other skills.
- Regions are station areas, so a move always ends at a station.
- A responder on a move can only be dispatched from the next node, not halfway
  along a road.
- The baseline still decides per decision moment and does not look ahead; the
  forecast only influences where idle responders wait.
- The CSP stays exhaustive (no limits). At the generated workload it plans a
  day in a few seconds.
