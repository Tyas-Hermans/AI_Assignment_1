# Emergency Response System — AI Practicum Assignment 2

**Author:** Tyas Hermans, 20242017
**Course:** Artificial Intelligence — University of Antwerp
**GitHub repository:** <https://github.com/Tyas-Hermans/AI_Assignment_1>

## 1. Changes to the original model

### 1.1 What stayed the same

Bayes, HMM, the graph, A*, the core of the CSP and the wait-or-serve-late policy stayed the same from Assignment 1. The CSP changed in what a choice is: it is now a team instead of one responder. The waiting rule also became a team check.

### 1.2 Multiple skills

For the multi-skill teams I had to make a few decisions:
1. A whole team is dispatched at the same time, so no team members are waiting at the scene while others are still busy with another incident.
2. The deadline is met when all the members of the team are on the scene. Otherwise, when one member is at the scene and the rest are still driving, the incident can't be handled correctly.
3. The preferred team is the fastest team, so it is free again as quickly as possible; when two teams are equally fast, the one with the shortest total driving time.
4. The incident waits if a team in which at least one member is not free yet, departing together when its last member is free, can still be complete before the deadline. A free team that would not make the deadline is then not sent.

Teams are needed because about 40% of the incidents need two skills, and every combination can be covered by only a few specific responders. We only consider minimal teams (no member can be removed): an extra member wouldn't shorten the work and would tie up an extra responder. The waiting rule can also go wrong: if a higher-priority incident takes the busy responder first, the waiting incident has waited for nothing.

### 1.3 Shifts

The roster has 70 shifts, mostly of 4 hours (240 responder-hours per day), the gap between two shifts of the same responder is always exactly 2 hours, and shifts start on the hour with around 2–7 responders each. On one generated day, before shifts were enforced, the longest job took 54 min and the median job about 23 min. For the shifts I made a few decisions:
1. Overtime is allowed, but limited to the median job length. I let the AI measure that median over all 96 training days: 1362 s, about 22.7 min. A responder must be on duty when the job starts, and a job is only accepted if its expected finish time is at most the end of the shift + 22.7 min, for every team member. Overtime is not a validator error; it is only reported in the statistics.
2. Every responder starts a new shift at its station: its location is reset to the station when the next shift starts.
3. An incident can also wait for an off-duty responder whose next shift starts early enough to still be on time.

### 1.4 Incident releases

In Assignment 1 every incident timestamp was put in the event list at the start, which is a form of look-ahead. Now the planner only knows the incidents that `release_until(t)` has returned. The system asks the generator every second and only decides when something has changed: a new incident, a responder that becomes free, or a shift start. Incidents come from the live `IncidentGenerator` or from a CSV replay of a scenario folder; a test checks that both give an identical plan. An incident is unhandled when it was released but never served.

### 1.5 Validator, statistics and the CSP

The validator groups the plan lines of one incident into a team and checks that the team covers all skills, departs together, is on duty at departure and stays busy until the whole team has arrived and the work is done, that a shift starts at the station, and that an incident gets at most one team. The statistics are counted per incident, with two response times (whole team on scene, the main figure, and first responder on scene), the deadlines met per priority and the overtime; `evaluate.py` runs many generated days at once. The CSP stays exhaustive: at the normal workload it plans a day in 1–3 s on average. In a test during development, 3 days at 2.5 times the normal demand did not finish within 10 minutes, so a higher workload would need limits.

### 1.6 How the components interact

Table A1 in the appendix lists which components changed. New incidents flow from the release source into the simulation; at every decision moment the CSP chooses teams with the travel times from the graph and the shifts from the data loader; the plan is then checked by the validator.

### 1.7 Baseline

What we observed on generated training day 0 (folder Scenario1), with the baseline:
* 414/420 incidents were handled;
* deadlines were met 49.3% of the time: 20.6% Critical, which needs to improve, 54.8% High, 60.6% Medium and 39.7% Low. With the deep learning part I hope to improve the Critical deadlines that are met;
* the average response time to get on scene is 2391.9 s, so about 40 min;
* 53 of 452 responder jobs end in overtime, so not too much overtime.

On the 24 validation days (seed 42) the baseline meets 55.6% ± 4.1 of the deadlines per day, but only 30.5% of the Critical ones; on the 8 evaluation days (seed 73) it meets 52.7% ± 5.3. All plans are valid (Table A2, with the medians per priority in Table A3). Why late: for the late handled incidents of the validation days, how often one part alone is already longer than the time between release and deadline (the drive is that of the team that was sent):

| Priority | Late | Drive alone too long | Queue wait alone too long |
|---|---|---|---|
| Critical | 956 | 632 (66%) | 379 (40%) |
| High | 1 149 | 350 (30%) | 623 (54%) |
| Medium | 1 304 | 70 (5%) | 1 081 (83%) |
| Low | 666 | 0 (0%) | 631 (95%) |

## 2. DL implementation

### 2.1 Learning problem

I chose deep learning, and the learned part decides where an idle responder waits between jobs. Reasons for DL instead of RL:
* 66% of the late Critical incidents are late on the drive alone (1.7). Being closer to the next incidents before they happen tackles exactly that.
* The busy area is not the same every day: over the 96 training days the region with the most incidents is F3 on 56 days, F1 on 18, H3 on 17, F2 on 4 and H2 on 1. So today's released incidents say something about where the next ones will come.
* The incident stream does not react to the planner, so a forecast can be trained offline and supervised on the generated training days. RL would have to learn inside the simulator, which I estimated would need thousands of simulated days, with a late and noisy reward.

The learned part is a demand forecast per region for the next hour. A fixed rule uses it to move idle responders to regions with more expected incidents per available responder. The forecast counts all incidents together, without a weight for priority or skill.

### 2.2 Inputs and outputs

The city is divided into 9 regions, one per station (H1–H3, F1–F3, P1–P3): every node belongs to the station that reaches it fastest. I did not use a grid on the node coordinates, because that grid matches the generator's internal district layout, which is only known from reading the generator's code. **Input (28 values)** at time t: per region, the number of incidents released in the last 15, 30 and 60 minutes, plus the time of day. **Output (9 values):** per region, the expected number of incidents in the next hour. A sample is taken every 5 minutes (144 per day). The model only uses released incidents, the clock and the public city graph; a test checks that the forecast never sees an incident before it is released.

### 2.3 Method and training

A multilayer perceptron written by hand in numpy (`ers/mlp.py`): 28 inputs → a hidden ReLU layer → 9 outputs, with z = XW₁ + b₁, h = max(0, z), p = hW₂ + b₂, mean squared error, and backpropagation by hand (a test compares the gradients with a numerical estimate). He initialisation; the output bias starts at the mean target; inputs standardised with the training mean and standard deviation; mini-batch SGD with momentum 0.9, learning rate 0.01, batch size 64; early stopping with patience 20 that keeps the best weights. Training days 0–79 (seed 42) fit the network; days 80–95 are the hold-out for early stopping and the hidden size: 64 hidden units gave the lowest hold-out MSE, 10.36 (Table A5). Training is deterministic. The model, standardisation and region order are saved in `models/forecast.npz`, the settings in `models/config.json`.

### 2.4 Forecast quality

Errors on the 24 validation days, against two forecasts that do not learn:

| Forecast | MAE | RMSE | Top-region hit |
|---|---|---|---|
| MLP | 2.24 | 3.18 | 65.0% |
| The last hour repeats | 3.19 | 4.92 | 56.0% |
| Time-of-day average (training days 0–79) | 2.90 | 4.14 | 32.8% |

MAE is the average absolute error in incidents per region per hour, RMSE punishes large errors more, and the top-region hit is how often the region with the highest prediction really gets the most incidents. The MLP is best on all three.

### 2.5 Integration in the system

Every 300 s each idle responder (in id order) compares staying, worth demand(own region) ÷ supply(own region), with driving to the station of another region g, worth demand(g) ÷ (1 + supply(g)); supply counts the idle responders in a region plus those already driving there. It moves to the best region only if the gain is at least `min_gain` = 0.5, the drive takes at most 600 s and it arrives before its shift ends; a responder with a skill that an open incident still needs is not moved. A move can be interrupted at the next node: the responder is dispatched from there and the move is cut. Moves are written to `plan.json` as lines with `"incident_id": null`, which deviates from the Assignment 1 format; the validator checks them like a job without work. Fixed during the evaluation: the saved model (weights, standardisation, region order) and the settings (300 s, 0.5, 600 s). Without `--forecast` the planner is exactly the baseline.

### 2.6 Evaluation procedure

The baseline is the adapted system of section 1. Every policy plans exactly the same days. `min_gain` 0.5, 1, 2 and 4 were tuned on the 24 validation days, and 0.5 (the best) was frozen. Then three policies ran on 8 held-out evaluation days (seed 73): the baseline, the **control** (the same rule and settings with the forecast "the last hour repeats", to separate learning from repositioning) and the **network**. `compare.py` compares them day by day and reports the mean difference, its standard error (sd / √days) and the days higher/lower. Pairing removes what affects every policy alike: the baseline varies with a standard deviation of 4.1 percentage points between days, the per-day differences only about 2.4.

### 2.7 Results

On the validation days, `min_gain` 0.5 / 1 / 2 / 4 gave +0.20 / −0.41 / −0.13 / −0.51 percentage points against the baseline, each with a standard error of about 0.5 (Table A7). On the 8 evaluation days (mean per day, all plans valid; full figures in Tables A8–A9):

| | Baseline | Control | Network |
|---|---|---|---|
| Deadlines met | 52.70% | 52.68% | 53.14% |
| Critical met | 32.67% | 30.44% | 33.20% |
| Moves / extra driving per day | 0 / 0 | 85.3 / 7.5 h | 97.5 / 9.2 h |
| Difference with the baseline (standard error; days higher/lower/equal) | | −0.03 (0.76; 4/4/0) | +0.44 (0.69; 5/2/1) |

The network against the control: +0.47 percentage points (standard error 0.62; higher on 6 days, lower on 2).

### 2.8 Interpretation and limitations

* The network vs the baseline: +0.44 percentage points with a standard error of 0.69, less than one standard error, so adding the deep learning part did not change the result measurably.
* The network vs the control: +0.47 with a standard error of 0.62, so with only 8 evaluation days it is unclear whether learning adds anything on top of repositioning itself.
* On the validation days 0.5 gave the best result, but all four settings were within about one standard error of the baseline, so the choice of 0.5 may partly be luck.

Why a better forecast does not give a better plan (validation days 0–5, frozen `min_gain` 0.5):
* 58% of the moves go to a region that really gets more incidents, so the forecast points the right way.
* But the moved responder's next job is in that region in only 24% of the cases; when it is, the drive is indeed shorter (174 s instead of 341 s for all jobs).
* Only 26% of the incidents coming in the target region need a skill the moved responder has: the forecast counts all incidents together, so it does not know which skills will be needed.
* The safeguard is not the cause: without it the result is about the same (57.15% vs 56.74%; baseline 57.14%).

There is also much more driving (9.2 h per day for the network) without a clear gain in deadlines. Critical (+0.53) and High (+1.03) go up a little, but Medium goes down (−0.56) and unhandled goes up (+0.75); all within about one standard error. Limitations: only 8 evaluation days and one seed; the rule does not look at skills; moves deviate from the required `plan.json` format.

## 3. Further improvements

**Improvement 1: a forecast per region with the responder type.**
* why: we see that when relocating, the skills are often mismatched: only about a 26% fit
* data: the same as we already have
* components: the forecast targets, retraining and the rule counting supply per type
* test: the same procedure: forecast errors against the simple forecast, and see if the skill fit is better than the 26%

**Improvement 2: limits for the CSP at a higher workload.**
* why: when trying to plan 3 days at 2.5x demand, it didn't finish within 10 minutes
* data: no extra needed
* components: the allocation CSP
* test: runtime and deadlines met at 1x and 2.5x, compared to the old CSP

## LLM usage

**Model and tool:** Claude Opus 5.5 (`claude-opus-5-5`), used through Claude Code.

**How I used it:** implementation, testing and checking the report by adding some things i missed and grammatically. AI was also used to shorten the report to the page limit and to move the tables to the appendix. 

**How I checked its output:** I ran the tests after every change and made all the decisions for the project.

**First substantive prompt:** Prompt 1 in the appendix below.

<div style="page-break-after: always;"></div>

## Appendix — Tables

**Table A1. Which components changed**

| Component | Changed? | What changed |
|---|---|---|
| Data loader | yes | several skills per incident; shifts per responder |
| Bayes, HMM, graph, A* | no | the city is fixed, so they are computed once |
| Incident release | new | `release_until(t)`: live generator or CSV replay |
| Allocation (simulation + CSP) | yes | teams, shifts with the overtime limit, the team waiting rule, the new clock |
| Validator | yes | team and shift checks |
| Statistics, `evaluate.py` | yes, new | per incident, two response times, per priority, overtime; many days at once |

**Table A2. Baseline per day, mean ± standard deviation (results/baseline_validation and baseline_evaluation, summary.txt)**

| Figure (per day) | Validation (seed 42, 24 days) | Evaluation (seed 73, 8 days) |
|---|---|---|
| Incidents | 407.9 ± 19.4 | 404.1 ± 25.7 |
| Handled | 396.0 ± 16.1 | 393.3 ± 23.3 |
| Unhandled | 11.8 ± 7.3 | 10.9 ± 4.9 |
| Deadlines met | 55.6% ± 4.1 | 52.7% ± 5.3 |
| Critical met | 30.5% ± 6.2 | 32.7% ± 8.4 |
| High met | 58.3% ± 5.8 | 54.0% ± 6.0 |
| Medium met | 63.9% ± 5.1 | 60.1% ± 4.9 |
| Low met | 52.6% ± 7.8 | 50.2% ± 7.1 |
| Average response, whole team (s) | 1785 ± 232 | 2002 ± 361 |
| Average first on scene (s) | 1760 ± 234 | 1976 ± 361 |
| Incidents with a 2-member team | 42.5 ± 4.8 | 44.4 ± 3.7 |
| Jobs ending in overtime | 46.1 ± 4.7 | 47.1 ± 5.3 |
| Planning time (s) | 1.1 ± 0.4 | 3.2 ± 1.7 |

**Table A3. Baseline per priority, handled incidents of the 24 validation days (medians in seconds; slack = deadline − timestamp)**

| Priority | Handled | Multi-skill | Slack | Queue wait | Drive time | Response | Mean response |
|---|---|---|---|---|---|---|---|
| Critical | 1 376 | 67% | 422 | 176 | 372 | 655 | 759 |
| High | 2 764 | 48% | 776 | 225 | 335 | 676 | 1 028 |
| Medium | 3 796 | 33% | 1 318 | 331 | 353 | 851 | 1 983 |
| Low | 1 569 | 27% | 2 114 | 891 | 376 | 1 347 | 3 573 |

**Table A4. Why late: late handled incidents where one part alone is longer than the slack (the drive of the team that was sent)**

| Priority | Late | Drive alone > slack | Queue wait alone > slack | Only the sum > slack |
|---|---|---|---|---|
| Critical | 956 | 632 (66%) | 379 (40%) | 145 |
| High | 1 149 | 350 (30%) | 623 (54%) | 292 |
| Medium | 1 304 | 70 (5%) | 1 081 (83%) | 198 |
| Low | 666 | 0 (0%) | 631 (95%) | 35 |

**Table A5. Hidden-layer size (training days 0–79, hold-out days 80–95)**

| Hidden units | Train MSE | Hold-out MSE | Best epoch |
|---|---|---|---|
| 16 | 10.39 | 11.06 | 45 |
| 32 | 9.23 | 10.67 | 44 |
| **64** | 8.66 | **10.36** | 22 |
| 128 | 8.18 | 10.49 | 17 |

**Table A6. Forecast errors on the 24 validation days**

| Forecast | MAE | RMSE | Top-region hit |
|---|---|---|---|
| MLP | 2.24 | 3.18 | 65.0% |
| The last hour repeats | 3.19 | 4.92 | 56.0% |
| Time-of-day average | 2.90 | 4.14 | 32.8% |

**Table A7. Tuning on the 24 validation days (difference with the baseline of 55.58%, percentage points; the control row was run after freezing)**

| Policy | Deadlines met | Difference | Standard error | Days higher / lower / equal | Moves per day | Extra driving per day |
|---|---|---|---|---|---|---|
| Network, `min_gain` 0.5 | 55.78% | +0.20 | 0.49 | 12/11/1 | 107.1 | 10.5 h |
| Network, `min_gain` 1 | 55.17% | −0.41 | 0.49 | 13/9/2 | 85.5 | 8.4 h |
| Network, `min_gain` 2 | 55.45% | −0.13 | 0.49 | 10/14/0 | 60.3 | 5.9 h |
| Network, `min_gain` 4 | 55.07% | −0.51 | 0.51 | 11/12/1 | 32.3 | 3.2 h |
| Control (frozen settings) | 55.10% | −0.48 | 0.48 | 11/13/0 | 92.4 | 8.4 h |

**Table A8. Frozen evaluation on the 8 evaluation days (mean per day)**

| Figure | Baseline | Control | Network |
|---|---|---|---|
| Deadlines met | 52.70% | 52.68% | 53.14% |
| Critical met | 32.67% | 30.44% | 33.20% |
| High met | 53.95% | 53.95% | 54.98% |
| Medium met | 60.06% | 60.91% | 59.50% |
| Low met | 50.20% | 49.87% | 51.54% |
| Unhandled | 10.88 | 10.88 | 11.62 |
| Average response (s) | 2002 | 2021 | 1964 |
| Reposition moves | 0 | 85.3 | 97.5 |
| Moves cut short by a dispatch | 0 | 5.8 | 7.0 |
| Extra driving | 0 | 7.5 h | 9.2 h |
| Planning time (s) | 3.2 | 4.3 | 4.4 |

**Table A9. Paired differences on the evaluation days (deadlines met, percentage points)**

| Comparison | Difference | Standard error | Days higher / lower / equal |
|---|---|---|---|
| Network − baseline | +0.44 | 0.69 | 5/2/1 |
| Control − baseline | −0.03 | 0.76 | 4/4/0 |
| Network − control | +0.47 | 0.62 | 6/2/0 |


<div style="page-break-after: always;"></div>

## Appendix — LLM prompts (in order)

**Prompt 1 — first substantive prompt (exact text):**

```text
we got a new assignment in the Assignment folder can you go through it but walk through it with me i wanna see all code first with an explanation also write all prompts in a new report2 in a llm section. give me a plan so everything is clear in the begin what the plan is
```

**Prompt 2:**

```text
also write all my questions and your answers in a new implementation nodes
```

**Prompt 3:**

```text
ill answer the questions for recommendations when we get there first start with step 0 so everything is setup to start the project
```

**Prompt 4 (interrupted before an answer):**

```text
i prefer to commit myself. next start with A1
```

**Prompt 5:**

```text
i prefer to commit mysfelf. next start with A1 but let me make every decision and explain both options. also let me validate everycode before adding it to the codebase.
```

**Prompt 6:**

```text
1 B, 2 A, 3 A, 4 B
```

**Prompt 7:**

```text
yes add it and start A2
```

**Prompt 8:**

```text
1 A, 2 A, 3 A, and can explain the choice for decision 4 better
```

**Prompt 9 (interrupted while the code was being written):**

```text
4 B
```

**Prompt 10:**

```text
nevermind do 4A
```

**Prompt 11:**

```text
yes add it and start A3
```

**Prompt 12:**

```text
B, start A4
```

**Prompt 13:**

```text
1 B, but add an overtime limit of the median, so they can't have too long assignments at the end of their shift, 2A,  3B
```

**Prompt 14:**

```text
when im on a new session can the start from the same context you have
```

**Prompt 15:**

```text
yes add A4, keep both checks, A3 B but keep thinking if it is nessassary later
```

**Prompt 16:**

```text
1 B, 2 A, start A5
```

**Prompt 17:**

```text
yes add A5 and start A6
```

**Prompt 18:**

```text
1 B, 2 B, 3 B
```

**Prompt 19:**

```text
yes add A6 and start A7
```

**Prompt 20:**

```text
A, yes add the 3 tests
```

**Prompt 21:**

```text
yes add A7 and start A8
```

**Prompt 22:**

```text
1 A, 2 A, 3 B
```

**Prompt 23:**

```text
yes add A8, A, run the baseline
```

**Prompt 24:**

```text
A for both options
```

**Prompt 25:**

```text
1B, 2A, 3B, 4B
```

**Prompt 26:**

```text
i have to go i will use claude --resume but can make a valid claude.md in case something fails
```

**Prompt 27:**

```text
yes add B1 to the codebase and start with B2
```

**Prompt 28:**

```text
also what does the table with MAE and RMSE mean
```

**Prompt 29:**

```text
1A, 2A, 3A, 4A
```

**Prompt 30:**

```text
yes add B2, 1A, 2A, start B3
```

**Prompt 31:**

```text
1A, 2A, 3A, 4A
```

**Prompt 32:**

```text
keep going
```

**Prompt 33:**

```text
resume--
```

**Prompt 34:**

```text
A, rebuild B3
```

**Prompt 35:**

```text
undo what you just did
```

**Prompt 36:**

```text
A
```

**Prompt 37:**

```text
yes add B3, A, start B4
```

**Prompt 38:**

```text
1A, 2A, 3A, yes add compare.py
```

**Prompt 39:**

```text
yes draft the README
```

**Prompt 40:**

```text
yes add the README
```

**Prompt 41:**

```text
is for the rest everything done in the plan
```

**Prompt 42:**

```text
A, build the control
```

**Prompt 43:**

```text
yes add the control
```

**Prompt 44:**

```text
help me with the structure of the report
```

**Prompt 45:**

```text
yes add the headings, A
```

**Prompt 47:**

```text
can you make the changes that aren't yet implemented
```

**Prompt 48:**

```text
in the implentation notes2 it looks like there is a part missing between Q23 and Q24
```

**Prompt 49:**

```text
can you give the steps for the second part again
```

**Prompt 50:**

```text
can you also add a table in 1.7 with the baseline data we have
```

**Prompt 51:**

```text
also add the other 2 tables
```

**Prompt 52:**

```text
can you check part 2
```

**Prompt 53:**

```text
can you check 2.8 and make changes if you think extra things are needed
```

**Prompt 54:**

```text
why is the diagnosis done with a minimum gain of 1.0 and not the frozen 0.5
```

**Prompt 55:**

```text
A, rerun the diagnosis at 0.5
```

**Prompt 56:**

```text
is everything in the report changed with the new 0.5 data
```

**Prompt 57:**

```text
alright the report is all done check it so it is all uploadable
```

**Prompt 58:**

```text
how to easily convert this md file to pdf
```

**Prompt 59:**

```text
add the page breaks back
```

**Prompt 60:**

```text
can you make the md file into a pdf and add it
```

**Prompt 61:**

```text
make the shortened version in a separate file also you can make the text smaller
```

**Prompt 62:**

```text
make the shortened version in a separate file also you can make the text smaller and add the tabels to the appendix next to the prompts
```

**Prompt 63:**

```text
make the llm disclosure on the same page as 3 and add to it that ai was also used for the shortening of the report
```

**Prompt 64:**

```text
you still have half a page so include a bit more again
```
