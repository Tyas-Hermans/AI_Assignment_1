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

---

## Q4 — Commit myself, start A1 (interrupted)

> i prefer to commit myself. next start with A1

**Answer.** Interrupted by Q5 before an answer was given.

---

## Q5 — Start A1; I make every decision and validate all code

> i prefer to commit mysfelf. next start with A1 but let me make every decision and
> explain both options. also let me validate everycode before adding it to the codebase.

**Answer.** New working rules: Tyas commits; every decision is presented as two
explained options; no code enters the codebase before Tyas has validated it.

**What was checked first.**
- `ers/data_loader.py` was read in full.
- Every use of the fields A1 changes was found: `required_capability` in
  `allocation.py:138,253`, `validator.py:125`, `tests/test_allocation.py:35,69` and
  `tests/test_validator.py:83`.
- The roster: all 30 responders have shifts, no shift has start ≥ end, no two shifts of
  the same responder overlap. On duty per hour: 17–25 responders. 17 are on duty at
  t = 0.

**A1 decisions put to Tyas (no code written yet):**
1. **Required skills.**
   - A: rename the field to `required_capabilities` (a set). Old code breaks loudly.
   - B: keep the raw text and add a `required_capabilities` set property. Old code
     keeps running, but would silently treat a multi-skill incident as unservable.
2. **Where shifts live.**
   - A: a `shifts` field plus `on_duty(t)`, `shift_end(t)`, `next_shift_start(t)` on
     `Responder`.
   - B: a separate `Scenario.shifts` dict plus a new `ers/shifts.py` module.
3. **Scenarios without `shifts.csv` (the Assignment 1 scenarios S1–S3).**
   - A: always on duty, so S1–S3 behave exactly as in Assignment 1.
   - B: `shifts.csv` is required, and S1–S3 can no longer be loaded.
4. **Bad roster data** (a missing or unknown responder, start ≥ end, overlapping
   shifts).
   - A: tolerate it (a missing responder is never on duty; overlaps are merged).
   - B: fail loudly with a `ValueError`.

**Proposed tests:** a new `tests/test_data_loader.py`, built on a temporary folder
(city files + a hand-written `incidents.csv`), so the tests don't depend on the
git-ignored `data/` folder.

---

## Q6 — A1 decisions

> 1 B, 2 A, 3 A, 4 B

**Decisions taken by Tyas:**
1. **B**: keep the raw `required_capability` text and add a `required_capabilities`
   set property.
2. **A**: shifts are stored on `Responder`, with `on_duty(t)`, `shift_end(t)` and
   `next_shift_start(t)`.
3. **A**: without `shifts.csv` every responder is always on duty (`[0, ∞)`).
4. **B**: bad roster data raises a `ValueError`.

**Answer.** Showed the complete code for the chosen options for review: the changes
to `ers/data_loader.py` and the new `tests/test_data_loader.py`. Before showing it,
the code was applied to a *copy* of the repo in a scratch folder and checked there.
The real codebase was untouched until approval.

**Checks run on the copy:**
- Full test suite: 58 passed (47 existing + 11 new).
- S1–S3 regression: `plan.json` and `statistics.txt` from the changed loader are
  byte-identical to the ones from the current code. That confirms decision 3A keeps
  Assignment 1 behaviour unchanged.

**Known gap until A2/A6 (consequence of decision 1B):** `allocation.py` and
`validator.py` still compare the raw text (`required_capability in capabilities`),
so a multi-skill incident would look unservable. They also don't check `on_duty` yet.

---

## Q7 — Add A1, start A2

> yes add it and start A2

**Answer.** A1 was added to the codebase: the reviewed `ers/data_loader.py` and the
new `tests/test_data_loader.py`, copied from the checked scratch copy. In the repo:
58 tests pass.

**A2: multi-skill teams in the allocation (`ers/allocation.py`).** Decisions put to
Tyas (no code written yet):

1. **How a team is dispatched.**
   - A: the whole team at one decision moment. Everyone departs now, and nobody is
     sent until the full skill set is available.
   - B: members one at a time as they become free. The incident remembers which
     skills are already coming.
2. **When a team meets the deadline.**
   - A: when the *last* member arrives, i.e. all skills are on scene.
   - B: when the *first* member arrives.
3. **Which team is preferred** when several can be on time.
   - A: the fastest team (earliest arrival of the last member).
   - B: the smallest team (fewest responders), then fastest.
4. **Waiting rule for multi-skill incidents.**
   - A: per-skill check. Wait if every required skill can still be on time, through
     a free or currently busy responder.
   - B: only single-skill incidents wait; multi-skill incidents take the best team
     immediately.

Fixed, not a choice: only *minimal* teams are considered (no member can be removed
without losing a required skill). A redundant member does not shorten the work and
would only tie up a responder.

Data check (96 training days): every multi-skill combination can be covered by one
responder, but only by 2–6 specific ones. `Medical emergency;Rescue` (4.3% of
incidents) only by R5 or R10. Teams of two are needed when those are busy or off duty.

---

## Q8 — A2 decisions 1–3; explain decision 4 better

> 1 A, 2 A, 3 A, and can explain the choice for decision 4 better

**Decisions taken by Tyas:** 1A (whole team dispatched at once), 2A (deadline met when
the last member arrives), 3A (fastest team first, then shortest total travel).

**Correction.** In Q7, Option A of decision 4 was called an "exact per-skill check".
That is wrong once decision 1A is taken. A team departs together, at the moment its
*last* member becomes free, so one member's waiting delays the others. Checking each
skill on its own is therefore too optimistic: it can say "wait" when no team can
actually be on time. Option A is corrected to a **team check**.

**Decision 4, explained with an example.** At t = 1000, incident I7 needs
{Medical emergency, Rescue} and has deadline 1600.
- R1 (Medical emergency) is free and 300 s away.
- R11 (Rescue) is free but 900 s away.
- R16 (Rescue) is busy until 1200, and 200 s away from its current job.

| | What happens | Team complete | Result |
|---|---|---|---|
| Free team now | R1 + R11 leave at 1000 | 1900 | 300 s late |
| Team with R16 | R1 + R16 leave together at 1200 | 1500 (R1 1500, R16 1400) | on time |

- **Option A (team check):** wait if some minimal covering team (members free now or
  busy now) can be complete by the deadline when it departs together at the moment
  its last member is free. Here {R1, R16} can, so I7 waits. At 1200 (R16 frees up,
  which is a decision moment) the CSP sends R1 + R16, and I7 is on time. R11 is not
  tied up on a 900 s drive. For single-skill incidents this is exactly the
  Assignment 1 rule, so S1–S3 must stay identical.
- **Option B (no waiting for multi-skill incidents):** I7 gets R1 + R11 immediately
  and is 300 s late. R11 is busy longer because of the long drive.
- **When A goes wrong:** waiting is a bet. Say a Critical incident needing Rescue
  appears at 1100 near R16. At 1200 the CSP gives R16 to that Critical incident
  (higher priority). I7 waited for nothing: R1 + R11 now leave at 1200 and arrive at
  2100, which is 500 s late instead of 300. The Assignment 1 rule had the same risk.
  The Assignment 1 evidence for waiting: Scenario 3 had 9/20 deadlines met with the
  wait rule versus 8/20 with plain serve-late.

---

## Q9 — Decision 4: B (later changed)

> 4 B

**Answer.** Work on A2 started with 4B (only single-skill incidents wait). Interrupted
by Q10 before it was finished.

---

## Q10 — Decision 4: A after all

> nevermind do 4A

**Final A2 decisions:** 1A (whole team at once), 2A (deadline = last member's
arrival), 3A (fastest team, then shortest total travel), **4A** (team check for
waiting).

**Answer.** Wrote A2 in a scratch copy of the repo and showed the full code for review
before it went into the codebase.

**Code changes (`ers/allocation.py`):**
- `_Candidate` is now a team: `responder_ids`, `paths` and `travel_times`, one per
  member. `arrival_time` is the last member's arrival.
- `_candidates_for_incident` enumerates all **minimal** teams
  (`itertools.combinations` of size 1…number of needed skills, filtered by the new
  `_is_minimal_team`). They are sorted on-time first, then fastest team, then
  shortest total travel.
- CSP: forward checking removes the **whole team** from other domains. The score gets
  one extra criterion, so it is now (served, on-time, −lateness, −total response,
  −total travel).
- `busy_responder_can_be_on_time` → `busy_team_can_be_on_time`. It tries every
  minimal team with at least one busy member; the team departs when its last member
  is free. For single-skill incidents this is exactly the Assignment 1 rule.
- `Assignment` gets `team_arrival_time`; `meets_deadline` uses it. One `Assignment`
  per team member. Every member stays busy until team arrival + `time_required`.

**Tests:**
- `tests/test_allocation.py` was updated for teams.
- New `tests/test_teams.py` (6 tests) uses a hand-checkable graph.

**Checks (scratch copy):**
- 64 tests pass.
- S1–S3 `plan.json` and `statistics.txt` are byte-identical to the Assignment 1
  output.
- Mutation checks: changing `max` → `min` for the team arrival makes 4 team tests
  fail; dropping "depart together" from the wait check makes 1 test fail.

**Observation, not a baseline:** shifts are not enforced yet, so all 30 responders
are on duty all day. On generated days 1–3 (seed 42) the planner ran in ~1 s per
day. At most 18–24 incidents were open in one CSP, but at those moments few
responders were free, so the search stayed small. Whether A3 (limiting the CSP) is
needed is re-measured after A4/A5.

**Still open:**
- `stats.py` counts `len(assignments)` as "incidents handled", which is wrong for
  teams.
- The validator rejects several plan entries per incident.
- Both are fixed in A6.

---

## Q11 — Add A2, start A3

> yes add it and start A3

**Answer.** A2 was added to the codebase (`ers/allocation.py`,
`tests/test_allocation.py`, new `tests/test_teams.py`). In the repo: 64 tests pass.

**A3 started with measurements instead of code.** The plan assumed the CSP would
explode on 400-incident days. A scratch script (not part of the project) timed every
CSP call and counted the backtracking nodes actually visited.

| Load | Days | CSP calls | Slowest CSP call | Most open incidents in one call | Most search nodes in one call |
|---|---|---|---|---|---|
| normal (scale 1.0, training days 1–20) | 20 | 13 941 | 0.014 s | 26 | 240 (day 1) |
| 1.5× (seed 5, scratch) | 3 | 3 588 | 0.014 s | 58 | — |
| 2.5× (seed 5, scratch) | 3 | 4 782 | 0.156 s | 235 | 7 830 (day 1) |

**Why it stays cheap (measured, then explained):**
- The upper bound (product of domain sizes) reaches about 10⁴⁵, but the search only
  visits a few thousand nodes.
- Many open incidents only happen when **few responders are free** (5–8 in the slowest
  calls). Once those few are used, forward checking leaves every other incident with
  only "unassigned", so each of those adds one node instead of a branching factor.
  MRV takes those incidents first.
- The worst case is still exponential: many open incidents *and* many free
  responders at the same time.
- Not measured yet: the start of a shift, when several responders come on duty at
  once while a queue exists. That needs A4.

**Side observation:** at 2.5× load a day took about 40 s, and only about 30% of that
was CSP time. The rest is other per-moment work (the wait check over all open
incidents, scanning the incident list). Relevant later if the simulator must run many
times (RL).

**Decision put to Tyas:**
- A: add limits now (k teams per incident, N incidents per CSP).
- B: no limits, keep the exhaustive CSP, and re-measure after A4/A5.

---

## Q12 — A3 decision; start A4

> B, start A4

**Decision taken by Tyas:** A3 = **B**. No limits on the CSP; keep it exhaustive and
re-measure after A4/A5, especially at shift starts. A3 adds no code.

**A4: shifts in the allocation.** Facts measured first (roster + generated day 1):
- Shifts: 70 in total, mostly 4 h, a few 1 h; 240 responder-hours on duty per day.
- The gap between two shifts of the same responder is **always exactly 2 h**.
- Shift starts happen on the hour (3600, 7200, …), with 2–7 responders each.
- Job length (departure → work done), day 1 before shifts were enforced: median
  23 min, 90th percentile 35 min, max 54 min.

**Fixed, not a choice:** every shift start becomes a decision moment. Otherwise a
responder coming on duty would only be noticed at the next incident or free-up
event, and an incident waiting for it might not be looked at again in time.

**Decisions put to Tyas:**
1. **Shift end.**
   - A: only dispatch if the job is expected to be done before the shift ends (for
     a team: for every member).
   - B: dispatch whenever the responder is on duty at departure; overtime is
     allowed to finish the job.
2. **Location at the start of a shift.**
   - A: back at its station (`start_location`).
   - B: where its last job ended.
3. **Who can an incident wait for?**
   - A: only responders that are on duty now.
   - B: also off-duty responders whose next shift starts early enough, using the
     public roster.

---

## Q13 — A4 decisions

> 1 B, but add an overtime limit of the median, so they can't have too long
> assignments at the end of their shift, 2A,  3B

**Decisions taken by Tyas:**
1. **B + limit.** On duty at departure is enough, and overtime is allowed, but a job is
   only started if it is expected to be done at most `MAX_OVERTIME` after the shift
   ends (for a team: for every member).
2. **A.** Every shift starts at the responder's station.
3. **B.** An incident may also wait for off-duty responders whose next shift starts
   early enough.

**`MAX_OVERTIME` = 1362 s (22.7 min).** This is the median job length (departure →
work done) over all **96 training days** (39 073 jobs). It was not taken from the
earlier one-day figure (23 min), and validation and evaluation days were not used.
It was measured with the A2 planner, before shifts were enforced.

**Code (scratch copy, `ers/allocation.py`):**
- `MAX_OVERTIME` constant.
- `_within_overtime(responder, depart, finish)`: on duty at departure **and** done by
  shift end + `MAX_OVERTIME`.
- `_next_departure(responder, t_free, location, now)`: depart now if free and on
  duty; otherwise when the job ends (if still on duty); otherwise at the next shift
  start, from the station.
- `_candidates_for_incident` drops teams that break a member's overtime limit.
- `busy_team_can_be_on_time` uses `_next_departure`, so off-duty responders count
  (3B). The team must be on duty together at departure, and the overtime limit is
  checked.
- `run_simulation`:
  - every shift start is pushed as a decision moment;
  - at a shift start a free responder's location is reset to its station (2A);
  - `free_responder_ids` requires free **and** on duty.

**Tests:** new `tests/test_shifts.py`, with 8 tests.
- Unit tests on a hand-checkable graph: off duty → waits for its shift; overtime
  boundary (exactly at the limit allowed, +1 s refused); the limit applies to every
  team member; a new shift starts at the station; waiting for a responder whose shift
  starts in time; no waiting when it starts too late; a team must be on duty
  together.
- Integration test: generates a real day (seed 42) with the supplied generator in a
  temporary folder and checks every assignment independently: on duty at departure,
  overtime limit respected, route starting at the station after a new shift or else
  at the previous job.
- A first version of one test failed because of a mistake in the *test* graph (the
  detour P1→X→Y was shorter than the direct road P1→Y); the graph was fixed.

**Checks:**
- 72 tests pass.
- S1–S3 output is byte-identical to Assignment 1.
- Mutations caught: no overtime limit (3 tests fail), no location reset (2 fail),
  wait rule ignoring off-duty responders (1 fails).
- Mutation *not* caught: removing the on-duty filter from `free_responder_ids`. Not a
  bug: `_within_overtime` also requires being on duty (`shift_end` is `None` when
  off duty), so the rule is enforced twice.

**A3 re-measured with shifts. The A3 question comes back.**
- Normal load, training days 1–20: 46 s for 20 days, 15 250 CSP calls.
  - At shift starts (220 calls): slowest call **1.8 s** (26 open incidents, 8 free
    responders).
  - At other moments: slowest 0.016 s.
- 2.5× demand (scratch, seed 5): 3 days did **not finish within 10 minutes** (it was
  stopped). Without shifts the same 3 days took about 2 minutes.
- Exactly the risk flagged in A3: at a shift start several responders come on duty
  while incidents are queued, so there are many open incidents *and* many free
  responders.

**Not a baseline yet** (stats and validator not adapted, A5 not done): training days
1–20 with shifts, 7 921 of 8 132 incidents handled, 55.6% deadlines met. Without
shifts it was about 78%, with 30 responders on duty instead of 17–25.

---

## Q14 — Does a new session start with the same context?

> when im on a new session can the start from the same context you have

**Answer.**
- **No, not automatically.** A new session does not see this conversation.
- **What does carry over:**
  - `CLAUDE.md` (project rules);
  - the memory files (working rules: decide every option, validate code before it
    is added, commit yourself, log every prompt);
  - everything in the repo, especially this file and `Report2.md`.
- **To continue this exact conversation:** start Claude Code with `claude --continue`
  (`-c`, the most recent conversation in this folder) or `claude --resume` (`-r`,
  choose from a list).
- **For a fresh session:** a memory pointer was saved that tells a new session to
  read `IMPLEMENTATION_NOTES2.md` first. All decisions, measurements and the current
  status are there.
- **Not durable:** the scratch copies with code that is not yet approved (in the
  session's temporary folder). Code that is still waiting for review is lost in a
  new session and would be rebuilt from these notes.

---

## Q15 — Add A4; keep both checks; A3 stays B

> yes add A4, keep both checks, A3 B but keep thinking if it is nessassary later

**Decisions taken by Tyas:**
- A4 is added.
- Both on-duty checks stay (the explicit filter on free responders plus the one
  inside `_within_overtime`).
- A3 stays **B** (exhaustive CSP), but it remains an **open item**. It is raised
  again:
  - after A5, because the clock choice changes the decision moments;
  - when choosing RL vs DL, because RL runs the simulator many times;
  - before the final evaluation.

**Answer.**
- A4 was added (`ers/allocation.py`, new `tests/test_shifts.py`). In the repo: 72
  tests pass.
- The A3 follow-up was also saved in the status memory, so a new session sees it.

**A5: incident releases.** A fact checked first: all timestamps are whole seconds
(39 in S1–S3, 48 862 in the generated days).

Fixed, not a choice:
- The simulation only keeps incidents that were released.
- Future timestamps are no longer pushed into the event list. Today every incident
  timestamp is added up front, which is structural look-ahead.
- The simulation keeps running after 12 h until the last job is done.
- "Unhandled" = released but never served.

Decisions put to Tyas:
1. **Clock.**
   - A: fixed 60 s ticks (the README example), releasing and deciding once a minute.
   - B: poll `release_until` every second, and decide only when something changed
     (new release, a responder free, a shift start).
2. **Where incidents come from.**
   - A: one `release_until(t)` interface with two sources: the live
     `IncidentGenerator` and a CSV replayer for scenario folders.
   - B: CSV replay only; the generator is only used to write folders.

---

## Q16 — A5 decisions; start A5

> 1 B, 2 A, start A5

**Decisions taken by Tyas:**
1. **B**: ask the source every second, and decide only when something changed (new
   release, a responder free, a shift start).
2. **A**: one interface, two sources (live generator + CSV replay).

**Code (scratch copy):**
- New `ers/release.py`:
  - `CsvReplay` and `GeneratorSource`, both with `release_until(t)` and the
    generator's rule (each incident once, at the first call at or after its
    timestamp; times finite and nondecreasing).
  - `GeneratorSource` imports the supplied `IncidentGenerator` from `generator/`.
  - `DAY_LENGTH = 12 h` (public in the README): the source is asked until then.
- `ers/data_loader.py`:
  - the row parsing became `incident_from_row` (used for CSV rows *and* generator
    rows);
  - `load_scenario(folder, load_incidents=False)` loads only the city.
- `ers/allocation.py` (`run_simulation`):
  - no incident timestamps in the event list any more;
  - every moment = min(next internal event, next whole second ≤ 12 h);
  - the source is asked at every moment;
  - decide only if something was released or an internal event happened;
  - only released incidents are kept;
  - `AllocationResult` gets `released_incidents`.
  - Without a source, incidents.csv is replayed (so `run.py` and the existing tests
    still work).
- `ers/planner.py`: new `plan_generated_day(seed, split, day, demand_scale)`, which
  plans a day straight from the generator without writing files.

**Tests:** new `tests/test_release.py`, 8 tests:
- the release rule;
- bad times are refused;
- the generator source returns `Incident`s;
- look-ahead test: the scenario's incident list is `None`, a spy source records each
  release, and nothing is dispatched before its release;
- the live generator and the replayed CSV of the same day give the **identical**
  plan.

**Checks:**
- 80 tests pass.
- S1–S3 byte-identical.
- Training days 1–5: A5 plans are identical to the A4 plans, so 1B keeps the
  decision moments the same. Same number of CSP calls on days 1–20 (15 250).
- Mutations caught: releasing 1 s late (3 tests fail), the loop reading the
  scenario's incident list (2 fail), no nondecreasing check (2 fail).
- Speed, training days 1–20: 28.7 s (A4: 46.1 s), because the loop now only scans
  released incidents.
- A3 (still open): the slowest call at a shift start is 1.0 s, so the problem is
  unchanged.

---

## Q17 — Add A5, start A6

> yes add A5 and start A6

**Answer.** A5 was added (`ers/release.py`, `ers/allocation.py`, `ers/data_loader.py`,
`ers/planner.py`, `tests/test_release.py`). In the repo: 80 tests pass.

**A6: validator and statistics.** What goes wrong today, measured on generated day 0
(seed 42, run live with `plan_generated_day`):
- The validator calls the plan **INVALID**:
  - 214 × "missing capability" (it compares the raw `"A;B"` text with single skills);
  - 348 × "path starts at …" (it doesn't know that a shift starts at the station, and
    it frees team members at their own arrival instead of the team's);
  - 38 × "incident assigned more than once" (exactly the 38 two-member teams).
- `statistics.txt` counts plan lines instead of incidents: "452 incidents handled"
  out of 420 (really 414), and deadlines met and response time per line.

Fixed, not a choice:
- The validator groups plan lines per incident into one team. It checks: same
  departure time for all members; together all required skills; on duty at
  departure; location reset to the station at a shift start; every member busy until
  team arrival + `time_required`; at most one team per incident.
- Statistics count per incident; the deadline uses the team's arrival (decision A2-2A).
- Minimal teams are a planner preference, not a validity rule, so they are not
  checked.

Decisions put to Tyas:
1. **The overtime limit in the validator.**
   - A: an error (the plan is invalid if a job ends later than shift end +
     `MAX_OVERTIME`).
   - B: only reported in the statistics.
2. **Response time with teams.**
   - A: only "until the whole team is on scene".
   - B: report both: whole team (main figure) and first responder on scene.
3. **Extra statistics.**
   - A: minimal: deadlines met per priority and the number of multi-member teams.
   - B: also shift figures: jobs that end in overtime and the total overtime.

---

## Q18 — A6 decisions

> 1 B, 2 B, 3 B

**Decisions taken by Tyas:**
1. **B**: the overtime limit is *not* a validator error (it is the planner's own
   policy). Overtime is reported in the statistics.
2. **B**: two response times. The main one is "whole team on scene"; next to it,
   "first responder on scene".
3. **B**: extra statistics: deadlines met per priority, the number of incidents with a
   team of 2 or more, jobs ending in overtime and the total overtime.

**Code (scratch copy):**
- `ers/validator.py`:
  - groups plan lines per incident into one team;
  - team checks: no responder twice, everyone departs at the same time (otherwise
    "served more than once"), and together every required skill;
  - member checks: on duty at departure, start ≥ timestamp and ≥ free time,
    location (back at the station if a shift started while it was free), path ends,
    existing and non-blocked roads;
  - team arrival = the last member's arrival; the deadline uses it; every member is
    busy until team arrival + `time_required`.
- `ers/stats.py`:
  - the first five lines keep the Assignment 1 format exactly, but now count per
    incident;
  - new "Teams and shifts" block: first-on-scene, teams of 2+, deadlines per
    priority, overtime;
  - definitions updated.

**Tests:**
- `tests/test_validator.py` +5 (on generated day 0, seed 42): the plan is VALID;
  refused: a team missing a skill, team members departing at different times, a
  dispatch while off duty, and a member re-dispatched before the *team's* work is
  done. The old helper now uses `required_capabilities`.
- New `tests/test_stats.py`: one hand-checkable example (2-member team, a late
  team, overtime, an unhandled incident) with every number derived in the docstring.

**Checks:**
- 86 tests pass.
- S1–S3: `plan.json` byte-identical, and the first 8 lines of `statistics.txt`
  identical.
- Mutations: 5 tried, and 4 were caught at first. Not caught: "the validator frees
  members at their own arrival", because it makes the validator *less* strict, so
  valid plans stay valid. A test was added that feeds such a plan (an early member
  re-dispatched before the team's work is done). Now all 5 are caught.
- `run.py` on generated training day 1: plan **VALID** (before A6: INVALID with 600
  errors).

**Observed on generated training day 1 (not yet the baseline analysis, which is
A8):**
- 414/420 handled, 6 unhandled;
- deadlines met 49.3% overall: Critical 20.6%, High 54.8%, Medium 60.6%, Low 39.7%;
- average response 2391.9 s (first on scene 2368.7 s);
- 38 incidents with a 2-member team;
- 53 of 452 responder jobs end in overtime (total 34 902 s).

Questions to look at in A8: why Critical is lowest, why the average response is so
long, and why 6 incidents stay unhandled.

---

## Q19 — Add A6, start A7

> yes add A6 and start A7

**Answer.** A6 was added (`ers/validator.py`, `ers/stats.py`,
`tests/test_validator.py`, new `tests/test_stats.py`). In the repo: 86 tests pass.

**A7: testing the adaptations.** Inventory: 86 tests across 12 files. The
Assignment 2 adaptations are covered by `test_data_loader.py`, `test_teams.py`,
`test_shifts.py`, `test_release.py`, `test_validator.py` and `test_stats.py`.

**Finding: why 6 incidents stay unhandled on generated training day 1.**
- I414 (11.6 h) and I418 (11.85 h) arrive just before every shift ends at 12 h.
- I68, I93 and I109 are Low incidents from 2–3 h, open for about 10 h. A trace of
  every CSP call while they were open: in 112, 103 and 93 calls a team for them was
  free, but in **every** one of those calls all those teams were given to other
  incidents (High 242×, Medium 194×, Critical 154×, Low 50×). Nothing was idle while
  it could have served them.
- So this is **starvation, not a bug.** The CSP does what its score says (most
  priority weight first). Under sustained load a Low incident can lose every round
  until all shifts end. I285 (8.2 h, Low) is most likely the same.
- Consequence for testing: the Assignment 1 rule "only unreachable incidents stay
  unhandled" (`test_reachable_incidents_are_never_skipped`) no longer holds with
  shifts. It was only tested on S1–S3, where everyone is always on duty.

**Decision put to Tyas: starvation.**
- A: accept it as a consequence of strict priority; document it as a limitation and
  test the correct invariant instead.
- B: add an anti-starvation rule (e.g. aging: a waiting incident's weight grows with
  its waiting time).

**Proposed extra tests (gaps):**
1. **Never idle while able:** at every CSP call on a generated day, an open incident
   that is not served has no candidate team whose members are all unused. This is
   the general form of "serve late, never skip".
2. **Reproducibility:** the same seed gives the identical plan twice (needed for the
   "reproducibility" grading point).
3. **End-to-end:** `run.py` on a generated folder writes VALID output with the new
   statistics lines (so far only tested on S1–S3).

---

## Q20 — Starvation: A; add the 3 tests

> A, yes add the 3 tests

**Decision taken by Tyas:** **A**. Starvation is accepted as a consequence of strict
priority and documented as a limitation; the correct invariant is tested instead.
No anti-starvation rule (aging is a candidate for "Further improvements").

**Code (scratch copy):**
- New `tests/test_generated_day.py`, using seed 42, validation day 0, generated once
  per test module into a temporary folder:
  1. `test_no_incident_waits_while_a_team_for_it_is_idle`: wraps `solve_event_csp`.
     At every decision moment, each open incident that is not served must have no
     candidate team whose members are all unused. It uses the same domain the CSP
     had, so a *waiting* incident may leave a late team idle. It also checks that it
     ran at more than 100 moments.
  2. `test_same_seed_gives_the_same_plan`: plans the day in **two separate Python
     processes with different `PYTHONHASHSEED`** and compares a SHA-256 of plan +
     statistics. The first version ran twice in one process; that cannot catch
     results that depend on the iteration order of a set of strings, which changes
     between processes.
  3. `test_run_py_on_a_generated_day`: `run.py` returns 0 (the plan validates) and
     `statistics.txt` contains the new lines.
- Documentation (decision A):
  - the `ers/allocation.py` docstring states the invariant ("never idle while
    able") and the starvation limitation;
  - the old `test_reachable_incidents_are_never_skipped` docstring says it only
    holds without shifts, and points to the new test.
  - Only docstrings changed in those two files.

**Checks:**
- 89 tests pass.
- Mutations, all caught by the intended test:
  - "the CSP never assigns Low incidents" → test 1 fails;
  - "free responders taken from a `set`" (order depends on the hash seed) → test 2
    fails;
  - "statistics without the new block" → test 3 fails.
- A first mutation for test 1 ("minimise lateness before serving") was dropped: it
  made the queue grow until the CSP exploded (the A3 problem again) and did not
  finish in 10 minutes.

---

## Q21 — Add A7, start A8

> yes add A7 and start A8

**Answer.** A7 was added (`tests/test_generated_day.py`, plus docstrings in
`ers/allocation.py` and `tests/test_allocation.py`). In the repo: 89 tests pass.
A1–A7 are not committed yet, so Tyas was reminded (Tyas commits).

**A8: the baseline on the validation days.** The goal is baseline numbers that the
learning component will be compared with later. They come from the 24 validation
days (seed 42); the 8 evaluation days (seed 73) stay untouched until the final
frozen comparison.

The open questions from A6/A7 are answered with these numbers:
- why Critical is the lowest;
- why the average response is about 40 minutes;
- how often starvation happens;
- A3 timing per day.

Decisions put to Tyas:
1. **Script.**
   - A: a reusable `evaluate.py` (any set of days, written per day + summary), which
     will be used again for the frozen evaluation in Phase C.
   - B: a one-off baseline script now; the evaluation script later.
2. **Where the days come from.**
   - A: live from the generator by seed/split/day (`plan_generated_day`), so
     nothing depends on the git-ignored `data/` folder.
   - B: the scenario folders in `data/` (CSV replay).
3. **What is saved.**
   - A: one row per day (CSV) + a summary (mean, standard deviation, min, max).
   - B: A + one row per incident (CSV), for deeper analysis such as waiting times
     per priority.

---

## Q22 — A8 decisions

> 1 A, 2 A, 3 B

**Decisions taken by Tyas:** 1A (a reusable `evaluate.py`), 2A (days live from the
generator), 3B (per day + per incident + summary).

**Code (scratch copy):**
- `ers/stats.py` was split:
  - `compute_metrics(result)` returns every figure as a number (dict);
  - `build_statistics` only formats it;
  - `group_teams` and `PRIORITIES` are shared helpers.
  - Reason: `statistics.txt` and `evaluate.py` must compute every figure in exactly
    one way (decision 1A). `statistics.txt` is byte-identical (S1–S3 + validation
    day 0).
- New `evaluate.py`:
  - CLI `--seed --split --days [--first-day] [--demand-scale] --out`;
  - per day: `plan_generated_day` (timed), the validator, `compute_metrics`;
  - writes `days.csv`, `incidents.csv` and `summary.txt` (mean, standard deviation
    with n−1, min, max per figure + the exact command);
  - exit code 1 if a plan is invalid.
  - `incidents.csv` columns: queue_wait = departure − timestamp, drive_time = team
    arrival − departure, response = their sum, lateness, met_deadline (team
    arrival), team_size.
- New `tests/test_evaluate.py` (4 tests, 2 validation days):
  - one row per day and all plans valid;
  - the incident rows agree with the day rows (two ways of counting);
  - the timing adds up;
  - the summary header and command.

**Checks:**
- 93 tests pass.
- The mutation "incidents.csv judges the deadline on the first member" is caught
  (2 tests fail).
- The baseline itself was **not run yet**; it is only run after approval.

---

## Q23 — Add A8, commit results, run the baseline

> yes add A8, A, run the baseline

**Decisions taken by Tyas:** A8 is added (`ers/stats.py`, `evaluate.py`,
`tests/test_evaluate.py`; 93 tests pass). `results/` is **committed** (A), not
git-ignored.

**Baseline run** (24 validation days, 27 s in total):

```sh
python evaluate.py --seed 42 --split validation --days 24 --out results/baseline_validation
```

All 24 plans are VALID. Mean ± standard deviation over the 24 days (`summary.txt`):

| Figure | Mean | Std | Min | Max |
|---|---|---|---|---|
| Incidents per day | 407.9 | 19.4 | 371 | 442 |
| Deadlines met (% of all) | 55.6 | 4.1 | 46.7 | 62.3 |
| Critical met (%) | 30.5 | 6.2 | 18.2 | 44.0 |
| High met (%) | 58.3 | 5.8 | 41.3 | 67.3 |
| Medium met (%) | 63.9 | 5.1 | 55.1 | 73.9 |
| Low met (%) | 52.6 | 7.8 | 36.8 | 65.7 |
| Unhandled per day | 11.8 | 7.3 | 2 | 29 |
| Average response (s) | 1784.9 | 231.9 | 1366 | 2286 |
| Average first-on-scene (s) | 1760.1 | 234.0 | 1327 | 2262 |
| Incidents with a 2-member team | 42.5 | 4.8 | 33 | 52 |
| Overtime jobs per day | 46.1 | 4.7 | 33 | 53 |
| Planning run time per day (s) | 1.09 | 0.42 | 0.61 | 2.41 |

**Analysis of the open questions** (from `incidents.csv`, 9 789 incidents). These are
measured facts; the interpretation for the report is Tyas's.

*Per priority, handled incidents, medians in seconds:*

| Priority | Handled | Multi-skill | Slack (deadline − timestamp) | Queue wait | Drive time | Response | Mean response |
|---|---|---|---|---|---|---|---|
| Critical | 1 376 | 67% | 422 | 176 | 372 | 655 | 759 |
| High | 2 764 | 48% | 776 | 225 | 335 | 676 | 1 028 |
| Medium | 3 796 | 33% | 1 318 | 331 | 353 | 851 | 1 983 |
| Low | 1 569 | 27% | 2 114 | 891 | 376 | 1 347 | 3 573 |

*Why late?* For late handled incidents, the share where one part alone is already
longer than the slack. "Drive" = the drive of the team that was actually sent; a
closer team may have been busy, so this does not prove on time was impossible.

| Priority | Late | Drive alone > slack | Queue alone > slack | Only the sum > slack |
|---|---|---|---|---|
| Critical | 956 | 632 (66%) | 379 (40%) | 145 |
| High | 1 149 | 350 (30%) | 623 (54%) | 292 |
| Medium | 1 304 | 70 (5%) | 1 081 (83%) | 198 |
| Low | 666 | 0 (0%) | 631 (95%) | 35 |

**Facts per open question:**
- **Critical lowest:**
  - Critical has the smallest median queue wait (176 s), so priority works in the
    queue.
  - But its median slack (422 s) is about the same as the median drive (372 s).
    Two thirds of the late Criticals are late on the drive alone.
  - 67% of Critical incidents need two skills.
- **Long average response:**
  - On these validation days it is about 30 min (1 785 s); training day 1 was about
    40 min.
  - The median response is much lower than the mean (e.g. Low: 1 347 vs 3 573 s).
  - Queue wait: median 269 s, mean 1 378 s, 90th percentile 4 681 s; 28% of
    incidents wait 0 s.
  - Drive: median 355 s, mean 413 s.
  - So the mean is driven by a long tail of queued (mostly Low/Medium) incidents,
    not by driving.
- **Unhandled:**
  - 284 of 9 789 (2.9%): Low 162, Medium 109, High 9, Critical 4.
  - 266 of them were released at ≥ 8 h, 102 in the last hour, and only 18 between
    1 h and 7 h.
  - So it is mostly end-of-day backlog that is still open when all shifts end at
    12 h, and less often starvation all day.
- **A3 (open item):** at normal load at most 2.4 s per day (mean 1.1 s), so no
  problem here. The heavy-load risk stays a documented limitation.

**Phase A is complete.** Next is Phase B, the learning component: the RL vs DL
decision from the start.

**Put to Tyas** (restored from the session transcript; it was missing here):

*Decision 1: RL or DL?*
- **A: DL, a demand forecast plus repositioning.**
  - An MLP predicts per district how many incidents come in the next hour, from
    what has been seen so far today (counts in recent windows) and the hour.
  - Idle responders are sent ahead to where most incidents are expected.
  - It is trained supervised on the 96 training days.
  - Why it fits: late Critical incidents are mostly late because of the drive,
    and being closer beforehand attacks that. The busy area moves every day, so
    a forecast from today's calls has something real to learn.
  - Downsides: repositioning has to be added to the simulator and the validator
    (a new kind of plan line). A good forecast does not automatically give a
    better plan, so that has to be measured.
- **B: RL, learning a decision in the dispatcher.**
  - For example, when to wait instead of serving late, or where an idle
    responder goes. It is trained in the simulator with a reward of
    priority-weighted deadlines met.
  - Upside: it optimises the goal directly.
  - Downsides:
    - the reward comes late and is noisy;
    - it needs thousands of simulated days (hours per experiment);
    - it is less stable and harder to explain;
    - if it changes the dispatch rules, the A3 risk returns.
- Recommendation: A.

*Decision 2: how is the network or policy built?*
- **A: by hand in `numpy`.** One small dependency, forward and backward pass
  written and explainable, but more code to test.
- **B: a library** (`scikit-learn` `MLPRegressor` or PyTorch). Less code and
  proven training, but a bigger dependency and more of a black box.

---

## Q24 — Phase B: DL with numpy

> A for both options

**Decisions taken by Tyas:**
- Decision 1 = **A, DL**: a demand forecast per region, used to reposition idle
  responders.
- Decision 2 = **A**: an MLP written by hand in `numpy`.

**Rules from the assignment that constrain the design** (Assignment2.pdf §2.2, §4):
- Model inputs may only be released incidents and public information. "Generator
  seeds, hidden demand patterns and future incident rows must not be used as model
  inputs."
- The incident stream does not react to the policy, so a forecast trained offline
  on generated days stays valid when the policy changes.
- The learned output must influence a meaningful decision.
- Save the model, configuration and preprocessing.
- Give commands and seeds for generation, training and frozen evaluation.

**Honesty note:** while preparing the design, Claude read `generator/demand_process.py`
to understand the data format and rules. The model must not encode its internal rules
(time blocks, district order, skill families). It may only learn from released
incidents, the clock and public city/roster data. Where a design choice happens to
coincide with the generator (see design decision 1), that must be said in the report.

**Facts checked:**
- `numpy` is not installed in `.venv`.
- `requirements.txt` says the runtime uses only the standard library, so that line
  changes.
- `plan.json` is required to contain only responder–incident assignments
  (Assignment1.pdf §5.1).
- The city has 150 nodes and 9 stations (3 hospitals, 3 fire stations, 3 police).
  On a 3×2 coordinate grid there are exactly 25 nodes per cell.

**Proposed design** (restored from the session transcript; later refined, see
Q25–Q31):
- **Pipeline:** released incidents so far → features → MLP → expected incidents
  per region in the next hour → reposition rule → the idle responder drives to
  the standby node of the chosen region.
- **Input:** per region, the counts in the last 15, 30 and 60 minutes, plus the
  time of day.
- **Output:** per region, the expected number of incidents in the next 60
  minutes.
- **Network:** one hidden ReLU layer, MSE loss, mini-batch gradient descent with
  a fixed seed.
- **Data:** train on the 96 training days, one sample every 5 minutes. Early
  stopping was first planned on the validation days; Q29 later moved it to
  hold-out training days 80–95. The evaluation days stay frozen.
- **Honesty check:** the MLP must beat "the last hour repeats" and "the average
  per hour from the training days".
- **Saved:** `models/forecast.npz` and `models/config.json`.
- **Evaluated** with `evaluate.py --policy baseline|forecast`.

**Design decisions put to Tyas:**
1. **Regions.**
   - A: a 3×2 grid on the node coordinates (6 regions, 25 nodes each). Enough
     data per region, but it is exactly the generator's internal district
     layout, known only from reading its code.
   - B: station areas (9 regions, each node to its fastest station). Defensible
     without generator knowledge, but the areas differ in size and the targets
     are noisier.
2. **Target.**
   - A: all incidents per region (the most data).
   - B: only Critical + High (aimed at the drive problem, but about 40% of the
     data, so noisier).
3. **Reposition move.**
   - A: not interruptible; the responder is free on arrival. Simple, but a
     moving responder cannot be dispatched.
   - B: interruptible; it can be dispatched from the next node on its route.
     More realistic, but more simulator and validator code.
4. **Where moves are written.**
   - A: a separate `repositions.json`, which keeps `plan.json` in the required
     format.
   - B: inside `plan.json` with `incident_id: null`. One file, but it breaks the
     required format.

Recommendations: 1B, 2A, 3A, 4A.

---

## Q25 — Design decisions for the forecast and repositioning

> 1B, 2A, 3B, 4B

**Decisions taken by Tyas:**
1. **1B, regions = station areas.** Every node belongs to the station (hospital, fire
   or police) that reaches it fastest; this needs no generator knowledge.
2. **2A, target = all incidents** per region in the next 60 minutes.
3. **3B, moves can be interrupted.** A responder on a reposition trip can still be
   dispatched, starting from the next node on its route. This means more simulator
   and validator work (positions along a route).
4. **4B, moves inside `plan.json`** with `incident_id: null`. Known consequence: this
   departs from the required `plan.json` format (Assignment1.pdf §5.1). An external
   checker that expects an incident id on every line could reject it. It must be
   stated in the report and README.

**Plan for Phase B:**
- B1: data pipeline + reference forecasts (standard library);
- B2: the MLP in numpy, plus a training script and the saved model;
- B3: repositioning in the simulator and validator (3B, 4B);
- B4: evaluation with `evaluate.py` (baseline vs forecast policy) on validation,
  then frozen on evaluation.

**B1 code (scratch copy):**
- New `ers/forecast.py`:
  - `station_regions(graph)`: Dijkstra from every station over the expected-travel-time
    graph, in the direction station → node. Ties go to the smallest station id. It
    raises an error for nodes no station reaches.
  - `DayIndex`: sorted release times per region; `count` uses binary search over
    (after, upto].
  - `features(t)`: counts per region in (t−900, t], (t−1800, t], (t−3600, t], plus
    t/12 h. With 9 regions that is 28 numbers.
  - `target(t)`: counts per region in (t, t+3600].
  - `samples()`: every 300 s, t = 0 … 42 900, so 144 samples per day.
  - `generated_day` / `dataset`: offline training data from the generator by seed,
    split and day.
  - `last_hour_forecast` ("the last hour repeats", scaled up when t < 1 h);
  - `TimeOfDayAverage` (the mean target per sample time over the training days);
  - `forecast_errors`: MAE, RMSE, and the top-region hit rate (is the region
    predicted busiest really one of the busiest?).
- New `tests/test_forecast.py` (9 tests):
  - regions follow travel time, not distance;
  - the tie rule;
  - unreachable nodes are an error;
  - feature and target windows are half-open (by hand);
  - no look-ahead on a real generated day (features from all incidents == features
    from only the incidents released by t);
  - samples every STEP;
  - the scaling of the last-hour forecast;
  - the time-of-day average by hand;
  - the error metrics by hand.

**Checks:**
- 102 tests pass.
- Mutations caught:
  - features that look 1 s ahead;
  - regions by straight-line distance;
  - a target that double-counts the incident at t.

**Measurements** (city with 9 station regions; 96 training days = 13 824 samples, 24
validation days = 3 456 samples):
- Region sizes: F1 22, F2 16, F3 30, H1 14, H2 19, H3 20, P1 12, P2 8, P3 9 nodes.
- Mean target per region-hour (validation): 1.8 to 7.2 incidents.

| Forecast (validation days) | MAE | RMSE | Top-region hit |
|---|---|---|---|
| Always 0 (sanity check) | 3.65 | 5.84 | 20.1% |
| The last hour repeats | 3.19 | 4.92 | 56.0% |
| Time-of-day average | 2.89 | 4.13 | 33.0% |

Facts:
- The time-of-day average is better at *how many* (lower MAE and RMSE).
- The last hour is better at *where* (top region 56% vs 33%).
- The MLP gets both kinds of input. To be useful it must beat both, especially on
  the top-region hit rate, because the repositioning rule depends on that.

---

## Q26 — A CLAUDE.md for resuming

> i have to go i will use claude --resume but can make a valid claude.md in case something fails

**Answer.** `CLAUDE.md` was extended. The original working rules are unchanged; added:
- the way of working (Tyas decides, code is validated first, Tyas commits, logging);
- how to resume (read the end of this file, then `git status`);
- the current status;
- data and reproducibility commands, and the rule against oracle inputs.

**Open step at this point:**
- B1 (`ers/forecast.py` + `tests/test_forecast.py`, see Q25) is proposed and awaits
  approval; it is **not in the repo**.
- If the scratch copy is gone, rebuild it from Q25.

---

## Q27 — Add B1, start B2

> yes add B1 to the codebase and start with B2

**Answer.** The scratch copy had been wiped (new session), so B1 was rewritten into the
repo from the reviewed text (Q25). To show it is the same code:
- 102 tests pass;
- the measurements are identical (region sizes; MAE 3.65 / 3.19 / 2.89; top-region
  hit 20.1% / 56.0% / 33.0%);
- the same 3 mutations are caught.

`CLAUDE.md` status updated: B1 is in the repo, B2 is open.

**B2 decisions put to Tyas:**
1. **Loss.**
   - A: mean squared error with a linear output (negative outputs clipped to 0 when
     used).
   - B: Poisson loss with an exp output (made for counts).
2. **Network size.**
   - A: one hidden layer, size chosen from 16/32/64 by hold-out error.
   - B: a fixed two-layer network (64, 32).
3. **Stopping and hold-out.**
   - A: early stopping on a hold-out of the last 16 training days (train on 80), so
     the 24 validation days stay untouched for the policy comparison.
   - B: early stopping on the validation days.
   - C: a fixed number of epochs.
4. **Optimiser.**
   - A: mini-batch SGD with momentum.
   - B: Adam.

---

## Q28 — What MAE, RMSE and top-region hit mean

> also what does the table with MAE and RMSE mean

**Answer.** Every validation sample is one moment t (every 5 min, 24 days = 3 456
moments). At each moment, the forecast gives 9 numbers (incidents expected per region
in the next hour), and they are compared with the 9 true counts. That makes 31 104
region-hours.
- **MAE (mean absolute error)** = the average of |predicted − actual| over all
  region-hours.
  - The time-of-day average has MAE 2.89: per region, its next-hour forecast is on
    average 2.9 incidents off.
  - For "always 0" the MAE equals the average count itself (3.65 incidents per
    region-hour). That gives the scale.
- **RMSE (root mean squared error)** = √(average of (predicted − actual)²).
  - Squaring makes large misses weigh more, so RMSE ≥ MAE always.
  - A big gap between RMSE and MAE means some large misses, e.g. a storm hour.
  - Training with MSE loss minimises exactly this measure (squared).
- **Top-region hit** = at how many moments the region the forecast calls busiest
  really was (one of) the busiest.
  - Guessing at random gives about 1/9 ≈ 11%.
  - Always naming the region with the most incidents on average gives 20.1% (the
    "always 0" row: with all predictions equal, the tie rule picks the first region,
    F1, which is the busiest on average).
  - It matters most for repositioning, which acts on the *ranking* of regions, not
    the exact counts.
- Reading the table: the time-of-day average is best at *how many* (lowest MAE/RMSE);
  the last hour is best at *where* (56% top region).

---

## Q29 — B2: the MLP in numpy

> 1A, 2A, 3A, 4A

(An earlier message holding only "é" looked accidental. It was not logged as a prompt.)

**Decisions taken by Tyas:**
- 1A: MSE loss, linear output.
- 2A: one hidden layer, size chosen from 16/32/64 by hold-out error.
- 3A: early stopping on hold-out training days 80–95; the network trains on days
  0–79.
- 4A: mini-batch SGD with momentum.

**Environment:** `numpy` 2.5.5 was installed into `.venv` (Python 3.14.4).

**Code (scratch copy):**
- New `ers/mlp.py`:
  - `MLP`:
    - He initialisation;
    - `forward`: z = XW1+b1, h = ReLU(z), p = hW2+b2;
    - `loss` = mean((p−y)²);
    - `backward`: the chain rule. dp = 2(p−y)/size, dW2 = hᵀdp, dh = dp·W2ᵀ,
      dz = dh·[z>0], dW1 = Xᵀdz.
  - `TrainConfig`: hidden 32, learning rate 0.01, momentum 0.9, batch 64, at most
    300 epochs, patience 20, seed 0.
  - `train_mlp`:
    - b2 starts at the mean target;
    - a new shuffle every epoch, then v = μv − η·g and w += v;
    - after each epoch: the train and hold-out MSE;
    - it keeps the best hold-out weights and stops after `patience` epochs without
      improvement.
  - `ForecastModel`:
    - input standardisation from the training samples only (a constant feature
      gets std 1);
    - negative outputs are clipped to 0;
    - `save`/`load` use one `.npz` (weights, mean, std, region order, info).
- New `train_forecast.py`:
  - CLI with `--seed 42 --train-days 80 --holdout-days 16 --validation-days 24
    --hidden 16 32 64 --learning-rate 0.01 --init-seed 0 --out models`;
  - trains each size and picks the lowest hold-out MSE;
  - *reports* the validation errors of the MLP and both reference forecasts (they
    choose nothing);
  - writes `forecast.npz` + `config.json` (command, days, features, regions, chosen
    config, all trials, validation errors).
  - Fix found by a mutation: with no epoch better than the initial weights
    (best_epoch 0), the first version crashed on `None`. It now measures the
    returned network directly.
- New `tests/test_mlp.py` (7 tests):
  - backward == numerical gradient (central differences);
  - it learns a linear function (hold-out MSE < 0.05);
  - early stopping keeps the best weights and stops exactly `patience` epochs after
    the best;
  - same seed → same weights, other seed → different;
  - the standardiser (constant column) and the clipping;
  - save/load gives the same forecast;
  - `train_forecast.py` end-to-end (tiny run, picks the lowest hold-out size).
- Not decided yet / to propose:
  - `requirements.txt` (numpy);
  - committing `models/`.

**Checks:**
- 109 tests pass.
- Mutations caught:
  - backward without the ReLU mask;
  - a gradient without the factor 2;
  - keeping the last weights instead of the best;
  - no clipping;
  - the script picks the worst size;
  - the momentum sign flipped.
- Training twice gives identical weights.

**Measurements** (full training, 15 s):
- Learning-rate trial with hidden 32 (hold-out MSE): 0.001 → 11.18, 0.003 → 11.06,
  **0.01 → 10.67**, 0.03 → 11.03. So 0.01 was chosen, on the hold-out only.
- Hidden-size search (hold-out MSE, best epoch / epochs run): 16 → 11.06 (45/65),
  32 → 10.67 (44/64), **64 → 10.36 (22/42)**.
- Extra check: 128 → 10.49, 256 → 10.57 (best epoch 17/37). So 64 is a real optimum
  on the hold-out, not the edge of the grid. 128 was slightly better on the
  validation days (MAE 2.17, top 67.2%), but the validation days choose nothing (3A).

| Validation days (24) | MAE | RMSE | Top-region hit |
|---|---|---|---|
| **MLP (hidden 64)** | **2.24** | **3.18** | **65.0%** |
| The last hour repeats | 3.19 | 4.92 | 56.0% |
| Time-of-day average (fit on days 0–79) | 2.90 | 4.14 | 32.8% |

The time-of-day average differs slightly from Q25 (2.89 / 4.13 / 33.0%) because it is
now fitted on the same 80 days as the MLP, not on all 96.

---

## Q30 — Add B2; start B3 (repositioning)

> yes add B2, 1A, 2A, start B3

**Decisions taken by Tyas:**
- 1A: `requirements.txt` pins `numpy==2.5.5`.
- 2A: the default hidden sizes are 16, 32, 64, 128.

**Added to the repo:**
- `ers/mlp.py`, `train_forecast.py` (default `--hidden 16 32 64 128`, docstring
  updated) and `tests/test_mlp.py`;
- `requirements.txt` (numpy pinned, comment updated);
- `models/forecast.npz` + `models/config.json`, made with
  `python train_forecast.py --out models`.

**Result of that run:**
- Hold-out MSE: 16 → 11.06, 32 → 10.67, **64 → 10.36**, 128 → 10.49, so 64 is chosen.
- Validation: MLP MAE 2.24 / RMSE 3.18 / top 65.0%.
- The weights are identical to the reviewed scratch run.
- 109 tests pass.
- Tyas commits `models/`.

**B3 design put to Tyas.** Four decisions (restored from the session transcript;
they were missing here):
1. **When to reposition.**
   - A: every 5 minutes (the forecast's step), for all idle responders. It reacts
     when the forecast changes, but gives more moves and more decision moments.
   - B: only when a responder becomes idle (after a job or at a shift start). Few
     moves, but an idle responder does not react to a changed forecast.
2. **The rule.**
   - A: "the most expected incidents per idle responder": per region, predicted
     demand ÷ (1 + idle responders there or on their way). Responders are placed
     one at a time, and only if the gain over their current region is at least a
     minimum gain. It accounts for helpers already there, but adds a parameter.
   - B: "the busiest region": every idle responder goes to the region with the
     highest predicted demand. Very simple, but everyone ends up in the same place.
3. **Maximum move length.**
   - A: at most 10 minutes of driving.
   - B: no limit (moves can be interrupted anyway), but a responder far from home
     is less flexible.
4. **Default in `run.py`.**
   - A: the baseline, with `--forecast models/forecast.npz` turning repositioning
     on. S1–S3 and all existing tests stay unchanged.
   - B: repositioning by default. Then S1–S3 output changes.

Recommendations: 1A, 2A, 3A, 4A. The parameters (minimum gain, 10 min) are tuned
on the validation days only and then frozen.

The mechanics that follow from the earlier decisions 1B/3B/4B are below.
- **Standby point:** the station of the region (a region is a station area).
- **Interruptible move (3B):**
  - Between two nodes the responder counts as busy until it reaches the next node
    (`free_at` = arrival at that node, `location` = that node). The existing wait
    rule can therefore already let an incident wait for it.
  - At every node of the move there is a decision moment, where it is free and can
    be dispatched.
  - If it is dispatched, the move line is cut at that node (the path actually
    driven).
  - So the validator only has to check a move like a job without on-scene work.
- **`plan.json` (4B):** a move is a line with `"incident_id": null`.
- **Validator** checks for moves:
  - on duty at departure;
  - the departure is ≥ the free time;
  - the path starts at the current location;
  - the roads exist and are not blocked.
  - After the move, the responder is at the last node and free from the arrival
    time.
- **Statistics:** an extra line for moves; moves never count as an incident or a
  team.
- **Without a forecast model, the plan must stay byte-identical** (S1–S3 and the
  baseline).

---

## Q31 — B3 decisions; first build and first results

> 1A, 2A, 3A, 4A

**Decisions taken by Tyas:**
1. **1A:** reposition every 5 minutes (300 s).
2. **2A:** the rule "most expected incidents per idle responder", with a minimum gain.
3. **3A:** moves of at most 10 minutes of driving.
4. **4A:** `run.py` is the baseline by default; `--forecast models/forecast.npz` turns
   repositioning on.

**Code (scratch copy, not yet in the repo, no B3 tests yet):**
- New `ers/reposition.py`:
  - `RepositionConfig(period=300, min_gain=1.0, max_move=600)`.
  - `Repositioner.decide`:
    - forecast = the model on `DayIndex(released).features(now)`;
    - supply per region = idle responders located there + responders driving there;
    - the idle responders are taken in id order;
    - staying is worth demand/supply in its own region, moving to g is worth
      demand[g]/(1+supply[g]);
    - it moves to the best g if the gain ≥ min_gain, travel ≤ max_move and it
      arrives before its shift ends;
    - the supply is updated after each move.
  - Safeguard (Claude's addition, flagged to Tyas): a responder with a skill that
    an open incident needs is not moved.
  - Checks that the model's regions equal the city's regions.
- `ers/allocation.py`:
  - a `Move` dataclass (path as driven, start, arrival, target, interrupted);
  - `AllocationResult.moves` (None without a repositioner);
  - `run_simulation(..., repositioner=None)`:
    - reposition moments every `period` s;
    - a move in progress keeps free_at = arrival at the next node and location =
      that node;
    - at each node, if the CSP dispatches the responder, the move is cut there
      (`interrupted`); otherwise it drives on;
    - the "no open incidents / no free responders → continue" shortcuts became
      if-blocks, so moves still advance when no CSP runs.
- `ers/planner.py`:
  - `PlanResult.moves`;
  - `to_plan_json` merges moves as `incident_id: null` lines, with a stable sort on
    (time, 0/1, incident, responder);
  - `make_repositioner`;
  - `plan_scenario`/`plan_generated_day(..., forecast_path=None, reposition=...)`.
- `ers/stats.py`:
  - `reposition_moves` / `reposition_interrupted` / `reposition_drive_s` in
    `compute_metrics` (0 for the baseline);
  - a "Reposition moves" line in statistics.txt only when repositioning was used.
- `ers/validator.py`:
  - null lines are checked as moves (`_check_move`);
  - teams and moves are processed in departure order.
- `evaluate.py`: `--policy baseline|forecast --model --min-gain --max-move`.
- `run.py`: `--forecast PATH`.

**Checks:**
- The 109 existing tests pass.
- **The baseline is unchanged:**
  - plan.json + statistics.txt are byte-identical for S1–S3 and generated days
    Scenario97 and Scenario110;
  - all committed columns of the 24 baseline days are identical;
  - incidents.csv is byte-identical;
  - days.csv only gains 3 reposition columns (0).

**First results** (24 validation days; paired difference = forecast − baseline per day,
in percentage points of deadlines met):

| min_gain | Met % | Mean diff/day | SD diff | Days better | Crit % | High % | Med % | Low % | Unhandled | Response (s) | Moves/day | Extra driving (h/day) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 55.58 | | | | 30.45 | 58.31 | 63.94 | 52.59 | 11.8 | 1785 | | |
| 0.5 | 55.78 | +0.20 | 2.40 | 12 of 24 | 30.47 | 59.51 | 63.94 | 51.72 | 11.9 | 1805 | 107.1 | 10.5 |
| 1.0 | 55.17 | −0.41 | 2.42 | 13 of 24 | 30.29 | 57.60 | 63.53 | 52.56 | 12.0 | 1809 | 85.5 | 8.5 |
| 2 | 55.45 | −0.13 | 2.40 | 10 of 24 | 30.46 | 57.71 | 63.86 | 52.85 | 12.5 | 1792 | 60.2 | 5.9 |
| 4 | 55.07 | −0.51 | 2.51 | 11 of 24 | 30.25 | 57.70 | 63.37 | 52.04 | 13.0 | 1791 | 32.3 | 3.2 |

- With an SD of the daily difference of about 2.4, the standard error of the mean
  over 24 days is about 2.4/√24 ≈ 0.5. **No setting differs from the baseline by
  more than the noise.**
- Planning time with repositioning: 3.6 s per day (min 1.9, max 6.4), against 1.1 s
  for the baseline. More decision moments (every node of a move), but no A3
  problem.

**Diagnosis** (validation days 0–5, min_gain 1.0; a measurement script only):
- About 5.3 idle responders per 5-minute moment; 32% of them are held back by the
  safeguard.
- 62% of the moves go to a region that really gets more incidents in the next hour
  than the region of origin. **So the forecast points mostly in the right
  direction.**
- **But** the drive of the first job after a move is not shorter: median 357 s,
  against 335 s over all jobs.
- Without the safeguard: 56.87% met against 56.43% with it, and 57.14% for the
  baseline on those 6 days. So the safeguard is not what blocks an effect.
- A further diagnosis (does the next job land in the target region, and does it
  need the moved responder's skills?) was killed (exit 137) when the session
  restarted.

---

## Q32 — Keep going: rebuild B3, tests, diagnosis

> keep going

**Answer.** The session had restarted and the scratch copy was gone. B3 was rebuilt
from the same code (Q31). To show it is the same code:
- 109 tests pass;
- S1–S3 and generated days 97/110 are byte-identical to the repo;
- with min_gain 1.0 the results match exactly: 55.17% met, 85.5 moves per day,
  3.56 s per day, all VALID.

One harmless difference: the `evaluate.py` docstring example now shows a literal
`\` at the line end.

**Diagnosis, continued** (validation days 0–5, min_gain 1.0, completed moves):
- After a move, the responder's next job is in the target region in only **25%** of
  cases (120 of 471).
- When it is, the drive is short: median **168 s**, against 435 s when it is
  elsewhere and 335 s for all jobs.
- Of the incidents in the target region in the next hour, on average only **23%**
  need a skill the moved responder has.
- **Conclusion (a measured fact, the interpretation is Tyas's):** the forecast
  counts all incidents (decision 2A), so the rule moves responders to regions
  where most of the coming incidents need skills they do not have.

The roster has 3 public responder types: Ambulance, FireTruck and PoliceUnit, 10 each.
Of the validation incidents:
- 2 549 need a skill of all three types (via "First aid");
- 2 216 need Ambulance or FireTruck;
- 2 109 need only Ambulance;
- 1 730 need only PoliceUnit;
- 654 need only FireTruck;
- 531 need FireTruck or PoliceUnit.

**New `tests/test_reposition.py` (18 tests):**
- *The rule, by hand* (two regions, 100 s apart, stub forecast):
  - it moves to more demand;
  - no move below min_gain;
  - the supply is updated after each move;
  - responders already driving there count;
  - the max_move limit;
  - the shift-end limit;
  - the safeguard;
  - a model trained for other regions is rejected.
- *Simulation on a line graph* H1–A–B–P1 (10 s per road, a stub repositioner sends R
  towards P1 at t=0):
  - an uninterrupted move ends at the station at t=30;
  - an incident at A released at t=15 (R is on A→B): the move is cut at B, R is
    dispatched at t=20 from B back to A, and `plan.json` has the null line first;
  - an incident at B released at t=5 (R is on H1→A): R departs only at A, at t=10.
- *Generated validation day 0 with the forecast:*
  - the plan is valid, has moves, both interrupted and complete, and the
    statistics line;
  - the validator catches a wrong start node of a move;
  - it tracks the end node of a move (dropping a move breaks the next job);
  - it rejects a move while off duty.
- *Validation day 1 with spies:*
  - the forecast only receives released incidents (144 decisions);
  - "never idle while able" still holds with repositioning.
- The baseline is unchanged: validation day 0 without a model equals the committed
  `days.csv` row, and statistics.txt has no "Reposition" line.
- `run.py` with and without `--forecast` on a generated folder: both VALID, and the
  move line only appears with the forecast.

**Checks:**
- 127 tests pass.
- Mutations caught (9 of 9):
  - supply not updated;
  - responders driving there not counted;
  - the safeguard removed;
  - the shift end ignored;
  - a moving responder free during its whole first road (only caught after adding
    the t=5 test);
  - an interrupted move keeping its full path;
  - the validator forgetting where a move ends;
  - the validator skipping the on-duty check;
  - the statistics always printing the move line.

**Put to Tyas:**
- approval of B3 (the mechanics);
- a decision on the rule's skill blindness:
  - A: keep it and report it;
  - B: a forecast per region × responder type.


---

## Q33 — Resume after a session restart

> resume--

**Answer.** Read Q31–Q32 and `git status`. B1 and B2 are in the repo, not yet
committed. B3 is still open. The scratch copy with B3 is gone again: no
`ers/reposition.py` exists anywhere under the session temp folders. It has to be
rebuilt from Q31–Q32 before Tyas can review it.

**Put to Tyas (still open from Q32):**
- the decision on the rule's skill blindness, A (keep it and report it) or B (a
  forecast per region × responder type), recommendation A because of the deadline;
- after that: rebuild B3 in a scratch copy, rerun the 127 tests and the
  byte-identical baseline checks, show the code, and copy it into the repo only
  after approval.

---

## Q34 — Skills: option A (keep the skill-blind rule and report it)

> A

**Decision.** A: the repositioning rule stays skill-blind (one forecast per
region, decision 2A). The measured skill mismatch from Q32 goes into the report
as an honest negative result and a "further improvement" (a forecast per
region × responder type). Q33–Q35 were in a parallel session: its partial
rebuild and the "undo" there are left aside, and none of it reached the repo.

**Rebuild.** The B3 scratch copy was rebuilt by replaying the exact commands of
Q32 from the session transcript, so the code is the code that was reviewed:
- 127 tests pass (18 in `tests/test_reposition.py`);
- all 9 mutations are caught again;
- the baseline is byte-identical: `plan.json` and `statistics.txt` for S1–S3,
  Scenario97 and Scenario110;
- the forecast policy (min_gain 1.0) on the 24 validation days gives the same
  figures as in Q31: 55.17% met, 85.5 moves per day, all plans valid;
- runtime: 14.3 s per day in that run, but the machine was busy (load average
  5.5). On a quiet machine it is again about 3 s per day.

**Put to Tyas:**
- approval to copy B3 into the repo (still open from Q32);
- which `min_gain` to freeze for the final evaluation (B4).

---

## Q35 — Add B3; freeze min_gain 0.5; start B4 (evaluation)

> yes add B3, A, start B4

**Done.**
- B3 copied from the rebuilt scratch copy into the repo (the 8 approved files:
  `ers/reposition.py`, `tests/test_reposition.py`, and changes to
  `ers/allocation.py`, `ers/planner.py`, `ers/stats.py`, `ers/validator.py`,
  `evaluate.py`, `run.py`). The full suite passes in the repo: 127 tests.
- Decision A: `min_gain = 0.5` is the setting frozen for the final evaluation. It
  was the best of 0.5 / 1 / 2 / 4 on the 24 validation days (55.78% vs 55.58% for
  the baseline), but within the noise (standard error about 0.5).

**B4 plan** (from the assignment and `generator/README.md`: fit on training,
select on validation, then run the baseline and the frozen model on the same
held-out evaluation days, seed 73, 8 days):
1. freeze min_gain 0.5;
2. the forecast policy on the 24 validation days → `results/forecast_validation`;
3. both policies on the 8 evaluation days → `results/baseline_evaluation`,
   `results/forecast_evaluation`;
4. a paired comparison per day.

**Drafted in a scratch copy (not in the repo):** `compare.py` + 4 tests in
`tests/test_compare.py`.
- It reads two `days.csv` files and pairs them by (split, day); it refuses runs
  on different days.
- Per figure it gives the mean of each run, the mean difference
  (second − first), its standard deviation, the standard error and the number of
  days higher / lower / equal.
- A figure only one run has is skipped. The committed baseline predates the
  reposition columns.
- On baseline vs min_gain 1.0 (validation) it reproduces Q31: −0.41, sd 2.42,
  13 days higher.
- All 8 mutations caught: reversed difference, unpaired sd, pairing by row
  order, no day check, se with n−1, and missing column in either run. The last
  two were caught only after adding the reverse case to the test.
- Full suite in the scratch copy: 131 tests.

**Put to Tyas:**
1. how to freeze 0.5: change the default in `RepositionConfig` (A), or pass
   `--min-gain 0.5` on the command line only (B);
2. keep all four tuning runs in `results/` as evidence (A), or only the chosen
   one (B);
3. add `compare.py` (A), or compute the comparison by hand (B).

---

## Q36 — B4: freeze, add compare.py, run the evaluation

> 1A, 2A, 3A, yes add compare.py

**Code added to the repo** (built and tested in a scratch copy first):
- `ers/reposition.py`: the default `min_gain` is now 0.5 (frozen), with a
  comment saying why.
- `tests/test_reposition.py`: the two rule tests that relied on the default now
  name `min_gain=1.0` explicitly. A new test pins the frozen 0.5.
- `compare.py` + `tests/test_compare.py` (Q35).
- Full suite in the repo: 132 tests pass.

**Runs**, one after another so the runtime figures are clean:
- `results/tuning_validation/min_gain_{0.5,1,2,4}`, each against
  `results/baseline_validation` in `comparison_min_gain_*.txt`.
  - The results reproduce Q31 exactly: +0.20, −0.41, −0.13 and −0.51
    percentage points; standard error ≈ 0.5.
  - There is no separate `results/forecast_validation`: the frozen policy's
    validation run is `tuning_validation/min_gain_0.5`.
- `results/baseline_evaluation` and `results/forecast_evaluation`: seed 73, 8
  evaluation days, same workload. All 16 plans are valid.
- `results/comparison_evaluation.txt` (paired, forecast − baseline, 8 days):

| figure | baseline | forecast | diff | sd | se | higher/lower/equal |
|---|---|---|---|---|---|---|
| pct_met | 52.70 | 53.14 | +0.44 | 1.95 | 0.69 | 5/2/1 |
| pct_met Critical | 32.67 | 33.20 | +0.53 | 4.06 | 1.44 | 5/3/0 |
| pct_met High | 53.95 | 54.98 | +1.03 | 4.16 | 1.47 | 3/3/2 |
| pct_met Medium | 60.06 | 59.50 | −0.56 | 2.80 | 0.99 | 3/5/0 |
| pct_met Low | 50.20 | 51.54 | +1.34 | 2.25 | 0.80 | 5/2/1 |
| unhandled | 10.88 | 11.62 | +0.75 | 2.76 | 0.98 | 3/4/1 |
| avg_response (s) | 2001.7 | 1964.2 | −37.4 | 95.0 | 33.6 | 3/5/0 |
| overtime_total_s | 31853 | 30949 | −904 | 3715 | 1313 | 4/4/0 |
| reposition moves | 0 | 97.5 | | | | (7.0 cut short by a dispatch) |
| reposition driving (s) | 0 | 33228 | | | | (≈ 9.2 h per day) |
| runtime (s/day) | 3.16 | 4.41 | +1.24 | | | |

Facts only; the interpretation is for Tyas to write. Every difference is within
about one standard error of 0. The extra driving is about 9.2 h per day.

**Next (put to Tyas):** update `README.md` for Assignment 2. It still describes
Assignment 1 only, and the assignment asks for commands and seeds to reproduce
generation, training and the frozen evaluation.

---

## Q37 — Draft the README for Assignment 2

> yes draft the README

**Drafted in the scratch copy** (`README.md`; not in the repo yet). The
Assignment 1 sections stay as they are. The changes:
- intro: a link to `IMPLEMENTATION_NOTES2.md` and a short Assignment 2
  paragraph;
- requirements: numpy is needed only for the learning component, and the
  baseline uses the standard library only (checked: only `ers/mlp.py` imports
  numpy, and the planner imports it lazily);
- running: the `--forecast` option and the null lines;
- tests: `python -m pytest -q`, 132 tests;
- a new **Assignment 2** part:
  - what changed;
  - the learning component (problem, inputs, model, training, the decision it
    changes, interruptible moves);
  - the format deviation, with a real move line from evaluation day 1;
  - every reproduction command with its seed;
  - what stays fixed during the evaluation;
  - the results files;
  - the test files;
  - assumptions and limitations, including that repositioning is skill-blind.

**Checks on the facts in the draft:**
- the example move line is a real line from
  `run.py data/Evaluation/Scenario1 ... --forecast`;
- both `run.py` examples run and give VALID plans;
- the test-file descriptions match the test names;
- "the Assignment 1 scenarios give the same plans" matches the S1–S3
  byte-identical checks of Phase A.
- One fix made while checking: "no look-ahead" is tested in `test_release.py`,
  not in `test_generated_day.py`.
- No results interpretation in the README, only where the files are. The
  conclusions belong to Tyas's report.

**Put to Tyas:** approval to copy the README into the repo.

---

## Q38 — Add the README

> yes add the README

**Done.** The reviewed draft (Q37) was copied over `README.md`. With that,
Phases A–C (code, evaluation, documentation) are complete and approved.

**Left for Tyas:**
- the report (Phase D): sections 1–3 are Tyas's own work. Claude only helps with
  structure and polishing, and with the LLM-disclosure page (the prompts are in
  the "LLM usage" section of `Report2.md`);
- the GitHub link, prominently in the report;
- committing.

---

## Q39 — Is everything else in the plan done?

> is for the rest everything done in the plan

**Answer.** Checked against the plan of Q1.

**Done:**
- Step 0: the `assignment1` tag, `generator/`, and `data/` in `.gitignore`.
- A1–A8 and the baseline.
- B1–B4.
- Phase C: `train_forecast.py`, `evaluate.py`, `compare.py`, `models/`, the
  frozen evaluation on seed 73, and paired comparisons.
- The README.

**Changed on purpose by Tyas's decisions**, to explain in the report:
- A3: the CSP was planned with limits (k teams, N incidents) but stayed
  exhaustive (decision B, Q12). It is fast enough at this workload.
- The forecast target: the plan said 30 minutes split by skill group. The
  decision was 60 minutes, all incidents (2A, Q25).
- The move rule: the plan said "most predicted demand for its skills". It became
  skill-blind (follows from 2A, kept with decision A in Q34).

**Not done (missed until now):** the control from the Q1 plan, "repositioning
with a non-learned predictor". Without it, the report cannot separate the effect
of *learning* from the effect of *repositioning at all*.
- It is cheap: `last_hour_forecast` (B1) takes the same 28 inputs, so it plugs
  into `Repositioner` without changes.
- It needs a small code change: a `--policy last-hour` option in `evaluate.py`
  and in `ers/planner.py`, plus a test.

**Still open:** the report (Tyas).

**Put to Tyas:** do the control (A) or leave it out and name it as a limitation
(B).

---

## Q40 — Build the control (repositioning with a non-learned forecast)

> A, build the control

**Built in a scratch copy** (not in the repo yet):
- `ers/planner.py`:
  - `LAST_HOUR = "last-hour"`;
  - `make_repositioner` uses `last_hour_forecast` (B1) for it, and the saved
    network otherwise. Same rule, same regions, same frozen settings.
- `evaluate.py`: `--policy last-hour`, plus a docstring example.
- `run.py`: the docstring mentions `--forecast last-hour`. It works without a
  code change, because the value is passed straight to the planner.
- `tests/test_reposition.py`: 2 tests.
  - The control uses `last_hour_forecast`, with the same regions and the same
    frozen config as the network.
  - Validation day 0 with the control: a valid plan, with moves that differ
    from the network's. `evaluate.py --policy last-hour` writes that same
    number of moves.
- 4 mutations, all caught:
  - `evaluate.py` maps last-hour to the baseline;
  - `evaluate.py` maps last-hour to the network;
  - the control forecast predicts 0;
  - the control gets other settings.
- Full suite: 134 tests.
- The network policy is unchanged: rerunning the 8 evaluation days gives
  identical `days.csv` figures (apart from the runtime).
- `README.md` (draft): the control in the learning-component section, the
  commands as step 5, two rows in the results table, and 134 tests.
- One run failed first because `$PY` was not quoted (a space in the repo path).
  The rerun succeeded.

**Results** (paired per day; all plans valid; facts only):

| Comparison (second − first) | days | pct_met diff | se | days higher/lower/equal |
|---|---|---|---|---|
| control − baseline, validation | 24 | −0.48 | 0.48 | 11/13/0 |
| network − control, validation | 24 | +0.68 (55.78 vs 55.10) | 0.53 | 12/11/1 (network higher) |
| control − baseline, evaluation | 8 | −0.03 | 0.76 | 4/4/0 |
| network − control, evaluation | 8 | +0.47 (53.14 vs 52.68) | 0.62 | 6/2/0 (network higher) |

Other control figures on the evaluation days:
- 85.25 moves per day (network: 97.5), about 7.5 h of driving per day;
- Critical met: 30.44% (baseline 32.67%, network 33.20%).
Every difference is within about one standard error.

**Put to Tyas:** approval to copy into the repo:
- `ers/planner.py`, `evaluate.py`, `run.py`, `tests/test_reposition.py`;
- `README.md`;
- the new results: `results/lasthour_validation/`,
  `results/lasthour_evaluation/`, and four comparison files.

---

## Q41 — Add the control

> yes add the control

**Done.** Copied into the repo:
- `ers/planner.py`, `evaluate.py`, `run.py`, `tests/test_reposition.py`;
- `README.md`;
- `results/lasthour_validation/`, `results/lasthour_evaluation/`;
- the four comparison files (`comparison_lasthour_*`,
  `comparison_network_vs_lasthour_*`).

All of the Q1 plan is now done except the report (Phase D, Tyas).

---

## Q42 — Help with the structure of the report

> help me with the structure of the report

**Answer.** Proposed a heading structure only: no content, observations or
conclusions, because the assignment (§7.2) requires Tyas to write those.
- It follows §5 (three required parts, 4 content pages, plus 1 page of LLM
  disclosure).
- The page budget follows the grading points: part 1 about 1 page (adaptations,
  4 points), part 2 about 2¼ pages (learning 6 + evaluation 4), part 3 about
  ¾ page (improvements, 4).
- For each section it gives the questions the rubric asks and where the facts
  are (Q numbers, `results/`, `models/config.json`).

**Put to Tyas:**
- whether to put the empty headings into `Report2.md`;
- the full prompt log (44 prompts) will not fit on the one extra disclosure
  page. Keep it in the report as an appendix (A), or move it to a separate file
  in the repo and keep only the first substantive prompt plus a link in the
  report (B).

---

## Q43 — Add the headings; keep the prompt log in the report (A)

> yes add the headings, A

**Done in `Report2.md`:**
- the headings 1.1–1.6, 2.1–2.8 and 3, with only invisible HTML comments that
  give the page budget and the source (Q numbers, files);
- Tyas's own text was kept word for word: the sentence in 1.1, and "How I used
  it" / "How I checked its output";
- the disclosure got a line pointing to Prompt 1 in the appendix;
- decision A: the prompt log stays in the report, after a page break, as
  "Appendix — LLM prompts (in order)", which was "### Prompts (in order)"
  before. New prompts keep being added at the end of it.

---

## Q44 — Check section 1 of the report

> can you check my section 1 and what would you add in some parts

**Answer.** Every claim in Tyas's section 1 was checked against the notes and
the code. Nothing in `Report2.md` was changed: the corrections and suggestions
are given back for Tyas to write.

**Correct:**
- 1.1;
- 1.2 decisions 1–3;
- 1.3 decision 3 (roughly);
- the roster facts (Q12);
- the training-day figures. Rerun with the current code, they are still exactly
  49.3%, 20.6 / 54.8 / 60.6 / 39.7%, 2391.9 s, 53 of 452 jobs. They are for
  day **0** (folder Scenario1), not "day 1".

**Not correct:**
- 1.3.1: MAX_OVERTIME was not "decided by AI". Tyas chose the median rule; it
  was measured over all 96 training days (39 073 jobs): 1362 s = 22.7 min. The
  23 min was the earlier one-day figure.
- 1.3.2: responders do not drive back. At the start of the next shift the
  location is reset to the station (an assumption; the 2 h gap between shifts
  makes it plausible).
- 1.4: Assignment 1 did not decide every minute. It was event-driven, and every
  incident timestamp was put in the event list up front, which is structural
  look-ahead. The 60 s ticks were option A of the clock decision; the choice was
  B (poll every second, decide only when something changes). "So more deadlines
  can be met" was not measured.
- 1.2.4 is phrased as "picked before". In fact the incident *waits* for that
  team, and nothing is reserved.

**Suggested additions:**
- 1.2: minimal teams and why, the tie-breaker, the data motivation (about 40%
  need two skills; Medical emergency;Rescue only R5/R10), and the risk of
  waiting;
- 1.3: on duty at departure, the limit applies to every member, overtime is not
  a validator error, and the roster facts move here;
- 1.4: no look-ahead, the identical live/CSV plans, and "unhandled" = released
  but never served;
- 1.5: the validator checks, the statistics, the exhaustive CSP and its runtime.
  The training-day figures fit better in 2.6/2.7, with the 24-day baseline as the
  reference;
- 1.6: a component table.
- Language: capitals, and typos ("deadlinen", "reponders", "repsonder", "where"
  → "were", "to much", "chance" → "change").

---

## Q45 — Apply the remaining section 1 changes

> can you make the changes that aren't yet implemented

**Done in `Report2.md`.** Corrections, language and moves only, keeping Tyas's
wording where it was right:
- language throughout: capitals, typos, grammar;
- 1.2: decision 4 and the sentence on the risk of waiting rewritten so that
  they say what the code does;
- 1.3:
  - the roster facts moved here from 1.5;
  - decision 1: 22.7 min used consistently (there was a "23 min"), and "on duty
    when the job starts" added;
  - decision 2 corrected: the location is reset, nobody drives back;
- 1.4: "generate" → "generator", and the three things that trigger a decision
  named;
- the training-day figures moved from 1.5 to 2.7, with "day 1" corrected to
  "training day 0 (folder Scenario1)";
- LLM page: "chance" → "change".

**Not written by Claude** (CLAUDE.md: sections 1–3 are Tyas's own text). The
missing content was left as invisible `<!-- TODO (you) ... -->` comments that
list the facts:
- 1.3: overtime is not a validator error;
- 1.4: look-ahead in A1, the two sources, what "unhandled" means;
- 1.5: validator, statistics, the CSP;
- 1.6: the component table;
- 2.7: the one-day caveat.

---

## Q46 — A part missing between Q23 and Q24

> in the implentation notes2 it looks like there is a part missing between Q23 and Q24

**Answer.** Correct. Two "put to Tyas" blocks were never logged, and a third
one in Q30. All three were restored from the session transcript:
- at the end of Q23, the RL vs DL choice and the numpy vs library choice (the
  options behind "A for both options" in Q24);
- in Q24, the proposed design and the four design decisions with their options
  (the options behind "1B, 2A, 3B, 4B" in Q25). It had only said "see the answer
  in the conversation".
- the same gap in Q30: the four B3 decisions (when to reposition, the rule, the
  maximum move length, the default in `run.py`), the options behind "1A, 2A,
  3A, 4A" in Q31.

Where the first design was changed later (early stopping on hold-out training
days instead of the validation days), the restored text says so.

---

## Q47 — The steps for section 2 again

> can you give the steps for the second part again

**Answer.** The structure of report section 2 (2.1–2.8) again. For each
subsection: the questions the rubric asks, and the verified facts with their
source (Q numbers, `models/config.json`, `results/`). The text is Tyas's to
write; nothing was changed in `Report2.md`.

---

## Q48 — A baseline table in 1.7

> can you also add a table in 1.7 with the baseline data we have

**Done.** Added section 1.7 "Baseline" to `Report2.md`: one table with the mean ±
standard deviation per day of the baseline on the validation days (seed 42, 24
days) and the evaluation days (seed 73, 8 days). The figures are copied from the
two `summary.txt` files and rounded. No interpretation was added.

---

## Q49 — The other two baseline tables

> also add the other 2 tables

**Done.** Added the two analysis tables of Q23 to section 1.7 of `Report2.md`:
- the per-priority medians (slack, queue wait, drive, response) of the handled
  incidents;
- "why late", with the definitions of slack and drive.

Both are from `results/baseline_validation/incidents.csv` (24 validation days).
They were recomputed from that file before adding them, and they match.

---


---

## Q50 — Check section 2 of the report

> can you check part 2

**Answer.** Section 2.1–2.7 was checked against the results files and the code.
All figures and claims are correct. Three wording fixes were made:
- 2.4: the top-region hit is not an error measure. The text now says "the lowest
  MAE and RMSE and the highest top-region hit";
- 2.7: the control row stood in the tuning table as if it had been tuned. It is
  now labelled "Control (frozen settings)", with a note that it was run after the
  freeze;
- 2.6: "pairing removes the variation between days" was too strong. It now says
  it removes what affects every policy alike, with figures: sd 4.1 between days
  against about 2.4 for the per-day differences.

**Still open:** 2.8 and 3 are only TODO notes. They are 8 of the 20 grading
points (evaluation/interpretation 4, improvements 4) and are Tyas's own writing.
Section 2 is long for the 4-page limit.

---

## Q51 — Check 2.8 and add what is needed

> can you check 2.8 and make changes if you think extra things are needed

**Answer.** Tyas's draft of 2.8 was checked against the results and the
diagnosis (Q31–Q32), then corrected and completed.

**Corrected:**
- "learning doesn't add anything on top of repositioning" contradicted the
  "unclear" that followed it. Network − control is +0.47 (se 0.62), so it is now
  "it is unclear whether learning adds anything";
- "0.5 was best because the others lose value": all four settings were within
  about one standard error, so the text now says the choice may partly be luck;
- "the Critical and High deadlines met go up": +0.53 (se 1.44) and +1.03
  (se 1.47) are within noise. Medium (−0.56) and unhandled (+0.75) are now
  mentioned as well;
- "baseline didn't change much": the result changed, not the baseline;
- spelling.

**Added (measured facts only):**
- the skill fit of 23%, linked to decision 2A;
- the safeguard check;
- the driving hours;
- that the diagnosis used min_gain 1.0;
- a list of limitations.

Tyas's own conclusions were kept. No new conclusions were added beyond what the
measurements state.

---

## Q52 — Why the diagnosis used min_gain 1.0

> why is the diagnosis done with a minimum gain of 1.0 and not the frozen 0.5

**Answer.** It is a matter of order. The diagnosis (Q31–Q32) was run during B3,
when 1.0 was still the default of `RepositionConfig`. It was run to find out why
repositioning showed no effect at all. The tuning sweep and the freeze at 0.5
came later (Q35–Q36), and the diagnosis was not rerun after that.
- What min_gain changes: how many moves are made (0.5 gives about 107 per day,
  1.0 gives 85.5), not where a responder goes. The skill blindness is the same
  at both settings.
- The exact percentages (62% / 25% / 23%, 168 s) are only measured at 1.0.
- The diagnosis scripts used the default config, which is now 0.5, so they can
  be rerun unchanged in a scratch copy. This is a measurement only; no code goes
  into the repo.

**Put to Tyas:** rerun the diagnosis at 0.5 and update 2.8 (A), or keep 1.0 and
leave it as a limitation (B).

---

## Q53 — Rerun the diagnosis at 0.5

> A, rerun the diagnosis at 0.5

**Done.** The two diagnosis scripts of Q31–Q32 were rerun unchanged (from the
session transcript) against the current code, whose default is the frozen
min_gain 0.5. This was a measurement only; nothing was written to the repo.
- Check: the script gives 56.74% met and 664 moves on validation days 0–5,
  exactly the official `results/tuning_validation/min_gain_0.5` run.

| Measure (validation days 0–5) | min_gain 1.0 (Q31–Q32) | min_gain 0.5 (now) |
|---|---|---|
| Moves to a region that really gets more incidents | 62% | 58% |
| Next job in the target region | 25% | 24% (140 of 590) |
| Drive of that job: in target / elsewhere / all jobs (median) | 168 / 435 / 335 s | 174 / 404 / 341 s |
| Next-hour target-region incidents with a matching skill | 23% | 26% |
| Deadlines met: with safeguard / without / baseline | 56.43 / 56.87 / 57.14% | 56.74 / 57.15 / 57.14% |
| Idle responders per tick; blocked by the safeguard | 5.3; 32% | 5.05; 32% |

The picture is the same at both settings. 2.8 now uses the 0.5 figures, and the
limitation "the diagnosis was done with 1.0" was removed.

---

## Q54 — Is the whole report updated to the 0.5 diagnosis?

> is everything in the report changed with the new 0.5 data

**Answer.** Yes. The report body (everything before the prompt appendix) was
searched for every old diagnosis figure (62%, 25%, 23%, 168 / 335 / 435 s,
56.87%, 56.43%, "1.0"). None is left. The remaining hits are correct and are
not diagnosis figures:
- 335 s in the 1.7 per-priority table (the median drive of High incidents in
  the baseline);
- the `min_gain` 1 row of the tuning table in 2.7 (a real tuning result).
The README contains no diagnosis figures either. The old 1.0 figures remain
only in the history of `IMPLEMENTATION_NOTES2.md` (Q31–Q32), next to the 0.5
figures in Q53.

---

## Q55 — Final check of the report; converting it to PDF

> alright the report is all done check it so it is all uploadable
>
> how to easily convert this md file to pdf

**Checked:**
- the code is committed and pushed (`main` = `origin/main`), and 134 tests pass;
- the GitHub link is correct.

**Fixed in `Report2.md`:**
- section 3 still used the old 1.0 figure (23%); it now says 26%;
- typos: "that that", "workmpad", "delabd";
- a leftover HTML comment in 2.7.

**Problems put to Tyas:**
- **Length.** Sections 1–3 have about 4 700 words and 71 table rows, which is
  roughly 9–11 pages. The limit is 4 content pages.
- **The page breaks are gone**, so the LLM disclosure does not start on its own
  page.
- **The disclosure** ("checking the report by adding some things I missed and
  grammatically") understates what Claude did: it drafted 1.4–1.6 and 2.1–2.7
  and edited 2.8. The prompt appendix is also incomplete: Prompt 46 is gone, and
  the prompts for the drafting were never logged.

**PDF:** there is no pandoc, LibreOffice or wkhtmltopdf on the machine. Suggested:
- in the JetBrains IDE: the export action of the Markdown editor (PDF);
- in VS Code: the "Markdown PDF" extension (it honours the page-break div);
- or the Markdown preview, then the browser's print to PDF.

---

## Q56 — Add the page breaks back

> add the page breaks back

**Done.** `<div style="page-break-after: always;"></div>` added back before
"## LLM usage" (the disclosure starts on its own page) and before "## Appendix —
LLM prompts (in order)".

---

## Q57 — Make the report into a PDF

> can you make the md file into a pdf and add it

**Done.** `Report2.pdf` was added to the repo folder (not committed).
- No pandoc or LibreOffice is installed. So `markdown` 3.11.4 was installed into
  a scratch folder (the project `.venv` is unchanged), the report was converted
  to HTML (A4, 10.5 pt), and headless Firefox printed it through geckodriver's
  WebDriver print command.
- The conversion step only adds the blank line Python-Markdown needs before a
  list, plus line breaks in the title block. `Report2.md` itself was not
  changed.
- Layout checked visually: lists, tables, and the page breaks (the disclosure
  and the appendix each start on a new page).
- Result: 14 pages. Sections 1–3 take 8 pages, against a limit of 4 content
  pages. The disclosure is 1 page, and the prompt appendix comes after it.
- If `Report2.md` changes, the PDF has to be rebuilt.

---

## Q58 — A shortened report with the tables in an appendix

> make the shortened version in a separate file also you can make the text smaller
>
> make the shortened version in a separate file also you can make the text smaller and add the tabels to the appendix next to the prompts

**Done.** `Report2_short.md` and `Report2_short.pdf` were made. `Report2.md` was
not changed (apart from the prompt log).
- **Body:** sections 1–3 have about 2 200 words, down from 4 800, and take 3.2
  pages at 9.5 pt (the limit is 4). The cuts were structural:
  - repetitions removed;
  - the roster list and the validator checks merged into sentences;
  - the training-day-0 bullets dropped;
  - each table replaced by its key figures in the text, with a reference
    ("Table A2").
  - Tyas's decisions, interpretation and section 3 kept their wording; only the
    section 3 headings were made bold.
- **Layout:** sections 1–3 → disclosure (own page) → "Appendix — Tables" (all
  9 tables of the full report, A1–A9, with captions) → the prompt log.
- **Build** (scratchpad):
  - `assemble_short.py` builds the file from the short body plus the
    disclosure, the tables and the prompt log, all taken from `Report2.md`. So
    new prompts logged in `Report2.md` reach the short version on a rebuild.
  - Then `build.py` (Markdown → HTML) and `print.py` (headless Firefox → PDF).
- Every figure in the text was taken from the full report. Nothing new was
  measured.

---

## Q59 — Disclosure on the same page as section 3

> make the llm disclosure on the same page as 3 and add to it that ai was also used for the shortening of the report

**Done, in the short version only** (`Report2_short.md` and `.pdf`). The
assignment says "You *can* use an extra page for your LLM disclosure", so it may
also share page 4.
- The page break before "LLM usage" was removed: the disclosure now follows
  section 3 on page 4. The tables appendix still starts on a new page.
- Added to "How I used it" (Tyas's text unchanged): "AI was also used to
  shorten the report to the page limit and to move the tables to the appendix."
- The full `Report2.md` keeps its own disclosure page and its original text.

---

## Q60 — Fill the free half page

> you still have half a page so include a bit more again

**Done** (`Report2_short.md` and `.pdf`). Page 4 now ends just after the
disclosure; sections 1–3 plus the disclosure take exactly 4 pages.
- Back in the body:
  - in 1.2, Tyas's reason for decision 2 (the deadline counts when the whole
    team is on scene);
  - in 1.3, Tyas's roster facts (shifts start on the hour with 2–7
    responders; the longest job was 54 min, the median 23 min);
  - in 1.7, Tyas's training-day-0 bullets (verbatim) and the "why late" table
    (late Critical: 66% late on the drive alone);
  - in 2.4, the forecast-error table;
  - in 2.7, a compact results table: deadlines met, Critical met,
    moves/driving, and the difference with the baseline.
- The appendix still has all 9 tables. Each caption is now a real table
  caption, so it stays with its table, and tables no longer split over pages.

---

## Q61 — Is the report ready to upload?

> do you think it is now ready to be uploaded

**Checked `Report2_short.pdf` against assignment §5 and §7.2–7.3.**

| Requirement | Status |
|---|---|
| Part 1: what stayed and what changed; data, skills, shifts, behaviour; components and interaction | OK |
| Part 2: problem, inputs, outputs, method, training, integration, checks, comparisons, results, limitations, unsuccessful behaviour | OK |
| Part 3: why it helps, data, components and interactions, test | OK; the "why it would help" of improvement 2 is thin |
| Implemented vs proposed kept apart | OK |
| GitHub link prominent | OK (graders must be able to open the repo) |
| 4 content pages + disclosure | OK (exactly 4 with the disclosure) |
| §7.3 tools and purposes | Incomplete: does not mention that Claude drafted parts of sections 1–2 |
| §7.3 how generated code, explanations and claims were checked | Only code (tests) is mentioned, not the report's claims |
| Proofreading | "some things i missed and grammatically" is ungrammatical |
| Prompt appendix "(in order)" | Not complete: prompts Tyas asked not to log are missing (e.g. 46) |

**Answer:** the layout and content are ready. The disclosure is the remaining
risk (§7.2–7.3 and the oral defence). The wording is Tyas's to choose. Also:
commit and push the report files, and check that the repo is accessible.
