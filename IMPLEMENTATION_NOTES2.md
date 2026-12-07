# Implementation notes — Assignment 2

A log of every question I (Tyas) asked the LLM (Claude Opus 5.5, via Claude Code)
during Assignment 2, with its answer. The Assignment 1 notes are in
[`IMPLEMENTATION_NOTES.md`](IMPLEMENTATION_NOTES.md).

---

## Q1 — Go through the new assignment and make a plan

> we got a new assignment in the Assignment folder can you go through it but walk
> through it with me i wanna see all code first with an explanation also write all
> prompts in a new report2 in a llm section. give me a plan so everything is clear in
> the begin what the plan is

**Answer.** Read `Assignment2.pdf`, the package README, the generator code
(`incident_generator.py`, `demand_process.py`), the new city data and the
Assignment 1 code. Created `Report2.md` with a skeleton and an LLM section that logs
every prompt. No code was written yet.

### What the assignment asks
1. **Adapt Assignment 1** so it works with the new data. This becomes the **baseline**.
   - An incident can need several skills.
   - Responders have shifts, so "free" and "on duty" are now two separate things.
   - Incidents come in through `release_until(t)`.
2. **Add one learning part**, either reinforcement learning or deep learning, and it
   must change a real decision in the system.
3. **Evaluate** the baseline against baseline + learning on frozen evaluation days,
   using fixed seeds so anyone can reproduce it.
4. **Report**: 4 pages plus 1 page for the LLM section. Deadline **11 Dec 2026, 23:59**.

### What was found in the data
- There is one fixed city (150 nodes, 558 roads) with 30 responders that have several
  skills each.
- A generated day (seed 42, days 0–2) has about **400 incidents**. About 40% need two
  skills, and up to **36 arrive in 30 minutes**.
- The Assignment 1 CSP tries every combination. That's fine for 7–20 incidents, but it
  will not finish at this size, so it has to be bounded.
- Each day, the busy area is shifted to a random district. Time of day alone can't tell
  where demand will be; it has to be worked out from recent calls.
- The generator code may **not** be used as an oracle. Anything the system "knows"
  about demand has to be learned from released incidents, not hard-coded from
  `demand_process.py`.

### The plan
For every step: show the code with an explanation, wait for approval, write it, run
the tests.

**Step 0: Setup (no logic).**
- Tag the current commit as `assignment1`.
- Copy the generator and city files into `generator/`.
- Add generated days to `.gitignore`.

**Phase A: Adapt the baseline (4 points).**

| Step | File | Change |
|---|---|---|
| A1 | `data_loader.py` | Split `required_capability` on `;` into a set. Load `shifts.csv` and add `on_duty(t)`. Old scenarios S1–S3 keep working. |
| A2 | `allocation.py` | **Multi-skill teams.** A choice in the CSP is now a *team* of free, on-duty responders whose skills together cover the incident. The incident counts as reached when the last member arrives, and all members are busy until then + `time_required`. Forward checking removes the whole team from other incidents' choices. |
| A3 | `allocation.py` | **Keep the CSP fast enough.** Keep only the best *k* teams per incident, and solve for at most *N* open incidents per decision moment (highest priority first). The rest wait for the next moment. |
| A4 | `allocation.py` | **Shifts.** Dispatch only if free **and** on duty. Each shift starts at the responder's station. The "wait for a busy responder" rule only counts responders that will still be on duty. |
| A5 | new `ers/release.py` + simulation loop | **Releases.** The clock moves forward and asks `release_until(t)` for new incidents. Works with the live generator or a replayed CSV, under the same rule, so the planner structurally can't see the future. |
| A6 | `validator.py`, `stats.py` | Allow several plan entries per incident. Check that the team covers all skills and every responder is on duty. Add deadlines met per priority level. |
| A7 | `tests/` | Tests for team covering, off-duty dispatch being rejected, no incident visible before its timestamp, and S1–S3 still valid. |
| A8 | — | Run the baseline on the validation days and record its numbers. |

The Bayes, HMM, graph and A* parts stay the same. The city is fixed, so they are
computed once.

**Phase B: Learning part (6 points). Recommended: deep learning.**
- **What it predicts:** a small MLP predicts how many incidents each district will get
  in the next 30 minutes, split by skill group.
- **Inputs:** call counts per district over the last 15, 30 and 60 minutes, plus time
  of day. All public at that moment.
- **Training:** supervised, backpropagation written by hand in numpy, on the 96
  training days. Validation days are used to choose settings. No simulator needed, so
  training is fast.
- **Decision it changes:** when a responder becomes idle, it moves to the district with
  the most predicted demand for its skills. The baseline stays where its last job was.
- **Checks:**
  - Compare the network's prediction error with non-learned predictors ("same as the
    last 30 min", "average for this time of day").
  - Compare baseline, repositioning with a non-learned predictor, and repositioning
    with the network. This shows whether a gain comes from *learning* or just from
    *repositioning at all*.

The RL alternative is tabular Q-learning to decide where idle responders wait. It fits
the course, but every training episode is a full simulated day, so training is slow
and the reward signal is noisy. With 4 days left, deep learning is the safer choice
and easier to defend.

**Phase C: Evaluation and reproducibility.**
- `train.py` and `evaluate.py` with fixed seeds.
- Save model, input normalisation and configuration in `models/`.
- Frozen evaluation on held-out days (`--seed 73 --evaluation 8`).
- Report results per day, as the mean and spread across days, with paired comparisons.

**Phase D: Report.** Tyas writes sections 1–3. The LLM helps structure them, checks
claims against the code, polishes wording, and keeps the prompt log up to date.

### Open decisions (asked back)
1. RL or DL? Recommendation: DL.
2. Shift end rule. Recommendation: dispatch only if the job is expected to finish
   before the shift ends, and off-duty responders go back to their station.
   Alternative: allow overtime (serves more, but weakens the roster as a constraint).
3. Is numpy OK as a dependency? Needed for the network; Assignment 1 used only the
   standard library.
4. Defaults unless objected:
   - The whole team is dispatched together.
   - Clock step 30 s, plus extra decision moments whenever a responder becomes free.
   - k = 5 teams per incident, N = 8 incidents per CSP.
   - Keep the Assignment 1 policy: wait if on time is still possible, otherwise serve
     late.

---

## Q2 — Log questions and answers

> also write all my questions and your answers in a new implementation nodes

**Answer.** Created this file, `IMPLEMENTATION_NOTES2.md`. Every question and its
answer is added here from now on, alongside the prompt log in `Report2.md`. The open
decisions from Q1 are still waiting for an answer.

---

## Q3 — Step 0: set up the project

> ill answer the questions for recommendations when we get there first start with step
> 0 so everything is setup to start the project

**Answer.** The open decisions are postponed until the step where each one matters.
Step 0 is done; no logic was written.

1. **Tag `assignment1`** on commit `2513f03`, so the Assignment 1 submission state stays
   recoverable (`git checkout assignment1`). The tag is local only and not pushed yet.
2. **`generator/`**: a copy of the supplied package (`incident_generator.py`,
   `demand_process.py`, `README.md`, `city/` with the 7 fixed city files). The macOS
   `.DS_Store` files were left out, as was the duplicate PDF. The generator finds
   `city/` relative to its own file, so it runs from the repo root.
3. **Generated days go in `data/`, not `Scenarios/`.** The brief's example writes to
   `Scenarios/`, but the Assignment 1 scenarios `Scenario1`–`Scenario3` already live
   there. The generator would refuse, or with `--overwrite` it would replace them.
   `data/` is in `.gitignore`, because the days can be regenerated from their seeds.
4. **Datasets generated** (also a check that the setup works):

   ```sh
   python3 generator/incident_generator.py --seed 42 --training 96 --validation 24 --output data/Scenarios
   python3 generator/incident_generator.py --seed 73 --evaluation 8 --output data/Evaluation
   ```

   - `data/Scenarios/Scenario1–96` are training days and `Scenario97–120` are
     validation days, as listed in `splits.csv`.
   - `data/Evaluation/Scenario1–8` are the held-out evaluation days (seed 73), used
     only for the final frozen comparison.
   - Each folder holds the 7 city files plus `incidents.csv`, with about 380–440
     incidents per day.

Nothing is committed yet.

**Next:** step A1, the data loader (multi-skill requirements and `shifts.csv`).
