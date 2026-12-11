# Project: AI Assignment 1

## Working rules30
- **Always ask before adding or changing any code.** Explain what you plan to
  write and wait for my explicit approval before creating or editing any code
  file. Do not add code unprompted.
- When you propose code, describe what it does and why, so I can learn from it.

## How we work (Assignment 2)
- **Let me make every decision.** For each choice, explain both options (A/B) with
  their pluses and minuses, give a recommendation, and wait for my answer.
- **Let me validate all code before it enters the codebase.**
  - Build and test it in a scratch copy of the repo first.
  - Run the full test suite, and use mutation checks to show the tests catch
    real bugs.
  - Show me the code with an explanation.
  - Copy it into the repo only after I approve.
- **Never `git commit` or push.** I commit myself.
- **Log everything:**
  - every prompt of mine goes verbatim into `Report2.md`, section "Appendix — LLM
    prompts (in order)" (at the end of the file), as `**Prompt N:**`;
  - every question and answer goes into `IMPLEMENTATION_NOTES2.md`, as
    `## QN — title` (decisions, code, checks, measurements).
- **Do not write report sections 1–3 for me.** The assignment forbids
  LLM-invented observations. Only help with structure and polishing my own text.
- Tests run with `.venv/bin/python -m pytest -q`. The repo path contains a space
  (`3de Bachelor`), so always quote it in shell commands.

## Resuming in a new session
1. Read the **last sections of `IMPLEMENTATION_NOTES2.md`**. They hold every
   decision taken, and the step that is open.
2. Check `git status`: code that is in the repo but not committed has already been
   approved.
3. Continue from the open step. Do not redo approved steps.

## Status (10 Dec 2026, deadline 11 Dec 2026 23:59)
- **Phase A (adapt the A1 model) is done and in the repo.**
  - Covers multi-skill teams, shifts, generator releases, validator, statistics,
    the A7 tests and `evaluate.py`.
  - The baseline is in `results/baseline_validation/`.
- **Phase B, learning component:** DL demand forecast + repositioning, an MLP by
  hand in numpy (Q24–Q25).
  - Decisions:
    - regions = station areas (1B);
    - target = all incidents per region in the next hour (2A);
    - reposition moves can be interrupted (3B);
    - moves go in `plan.json` with `incident_id: null` (4B, a known format
      deviation to report).
  - **B1 is done and in the repo** (`ers/forecast.py`, `tests/test_forecast.py`;
    Q25, Q27).
  - **B2 is done and in the repo** (`ers/mlp.py`, `train_forecast.py`,
    `tests/test_mlp.py`, `models/`, numpy pinned; Q29–Q30).
  - **B3 is done and in the repo** (`ers/reposition.py`,
    `tests/test_reposition.py`, changes to allocation, planner, stats,
    validator, `evaluate.py`, `run.py`; Q31–Q35).
    - No measurable effect; the diagnosis is a skill mismatch (the forecast is
      per region, not per responder type). Decision A (Q34): keep the rule as it
      is and report it honestly, with the per-type forecast as a further
      improvement.
    - Frozen setting: `min_gain = 0.5` (best on validation, within noise; Q35).
  - **B4 is done** (Q35–Q36): `compare.py`, `tests/test_compare.py`, and the
    runs in `results/` (`tuning_validation/`, `baseline_evaluation/`,
    `forecast_evaluation/`, `comparison_evaluation.txt`).
    - Evaluation (seed 73, 8 days): 52.70% → 53.14% met (+0.44, se 0.69);
      within the noise.
- **README.md is updated for Assignment 2** (Q37–Q38).
- **The control is done** (Q39–Q41): `--policy last-hour`, the same rule with the
  non-learned forecast; results in `results/lasthour_*` and
  `results/comparison_*lasthour*`.
- **Next: the report (Phase D), written by Tyas.** Only help with structure,
  polishing and the LLM-disclosure page. Remind Tyas to add the GitHub link and
  to commit.
- **Standing item:** keep re-checking whether the exhaustive CSP needs limits (A3).

## Data and reproducibility
- Generated days are in the git-ignored `data/`.
  - Training and validation:
    `python3 generator/incident_generator.py --seed 42 --training 96 --validation 24 --output data/Scenarios`
  - Evaluation:
    `python3 generator/incident_generator.py --seed 73 --evaluation 8 --output data/Evaluation`
- The baseline:
  `python evaluate.py --seed 42 --split validation --days 24 --out results/baseline_validation`
- Training: `python train_forecast.py --out models` (seed 42, deterministic).
- Tuning (validation):
  `python evaluate.py --seed 42 --split validation --days 24 --policy forecast --min-gain G --out results/tuning_validation/min_gain_G`
- Frozen evaluation:
  `python evaluate.py --seed 73 --split evaluation --days 8 [--policy forecast] --out results/{baseline,forecast}_evaluation`,
  then `python compare.py results/baseline_evaluation results/forecast_evaluation --out results/comparison_evaluation.txt`
- The model may use only released incidents and public city/roster data. Never use
  generator seeds, its internal demand rules or future incidents as model inputs.
