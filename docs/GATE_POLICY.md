# Gate policy (D59): how a challenger is promoted

**Status: approved 2026-11-27 (owner: "agreed with all"), the recommended option in each choice:** m = +0.10%, route 2T yes, half-season live windows, a floor-check failure raised to the owner. The route checks are coded, with tests, before the first challenger uses them.

The owner agreed the direction on 2026-11-27, after a review of what was rejected. Each owner
choice below lists the recommended option first. Nothing changes until approval, and the
UEFA holdout now running keeps its own pre-registered gate (`config/uefa_gate.yml`).

## Why

The D18 gate asks for proof that a challenger is better: the paired 95% interval of its gain
must exclude zero. That is the right rule for claiming an effect is real. It is the wrong rule
for choosing what to serve, because a challenger whose best estimate is better, and whose
worst plausible case is only trivially worse, gives the better expected forecast.

Two seasons of holdout can detect only gains of about 0.3-0.5% or more, so several
challengers lost on power rather than on merit:
- the full model on the eight C2 leagues: -0.38% [-0.81%, +0.06%];
- A3 on the league matches: -0.04% [-0.08%, +0.00%];
- C1 on the five alone: about -1%, intervals including zero.

Others failed on substance and stay failed:
- P3-d's lineup offset learned a negative weight;
- P3-i was degenerate;
- B3' was miscalibrated on the holdout;
- the style term failed its over-2.5 calibration check.

## The routes

A challenger is promoted against the **current production model** for its competitions, on a
window that it has never been tuned on: an unopened holdout or a live period. Every route
also needs all of the **safeguards** below.

**Route 1, proven better (D18, unchanged).** 1X2 log loss and RPS both improve, each with
the paired 95% interval excluding 0.

**Route 2, non-inferior.**
- 1X2 log loss and RPS are each lower than production's on the point estimate.
- The upper end of each paired 95% interval, relative to production, is below the margin
  **m = +0.10%** (owner choice 1).

**Route 2T, non-inferior on totals (owner choice 2).** For terms that act on total goals
(weather, tempo), D36's route B is applied in the same form:
- total-goals CRPS and OU2.5 log loss are each better on the point estimate, with each
  upper bound below m;
- 1X2 log loss and RPS are no worse on the point estimate;
- the ECE of each 1X2 outcome and of OU2.5 is within +0.005 of production's.

**Route 3, a blend.** Component models are combined by stacking their predictive
distributions.
- The weights are fitted on dev only and fixed before the judging window opens.
- The blend is judged once, as one challenger, by route 1, 2 or 2T.
- A component need not pass alone. Each one must pass the inference gates and the leakage
  tests, and a component with a weight near zero is reported, not dropped by hand.

**Models with their own markets** (cards, corners, goal types, scorers) state their primary
metric in their acceptance, and routes 1 and 2 apply to that metric in the same way.

## Safeguards (every route; unchanged from today)

1. Inference gates: R-hat, ESS, divergences, PPC including dispersion, prior sensitivity,
   identifiability (§14.5).
2. Calibration (D85, for acceptances drafted after 2026-12-01): each 1X2 outcome, and
   each market line the acceptance names, passes `calibration_check` against the
   comparator: calibration slope in [0.85, 1.15], or its 95% interval including 1, or
   within 0.05 of the comparator's distance from 1; and the bias within max(0.005, 1.96 se)
   or within the comparator's + 0.005. ECE is reported and decides nothing. Earlier
   acceptances keep the check they registered (1X2 ECE per outcome within its noise floor,
   or within +0.005 of production's).
   **D144 (2026-12-18):** where the comparator is a baseline (nothing served), acceptances
   drafted from 2026-12-18 drop both comparator branches: slope in the band or its interval
   holding 1, bias within max(0.005, 1.96 se). D132's stat-count gates also gate on each main
   line's ECE within its noise floor + 0.005, a written exception for count markets on dev.
3. Segments: no league x market segment worse than production by more than 1.0% (D28, point
   estimate).
4. Feasibility: it runs within the production budget.
5. Leakage tests pass.
6. Pre-registration: the acceptance, the window and the route are written before any score
   on that window is read.

**Amended by D135 (2026-12-16):** in safeguard 1, a refit passes on divergences after D73's
redo if they are at most 0.1% of post-warm-up transitions and, once there are more than two,
no chain holds more than half of them; prior sensitivity passes within 1 posterior sd, or if
the 1X2 forecasts under the halved and doubled priors move by at most 0.005. In safeguard 2,
D85's check also replaces the old rule in O1, O4, O5 and O6; a comparator with one value (a
climatology) has no slope, so the band or the challenger's own interval decide. In safeguard
3, a segment fails only if worse by more than 1.0% and its own paired 95% interval lies
wholly above 0. Code: `adatta/eval/looks.py`.

## Guards against creep

- **One step at a time.** A challenger is always compared with the model currently served,
  never with an older one. Two challengers are never promoted together unless they are
  judged as one (a blend, or a combined model).
- **The floor check.** On every judging window, production must stay **provably** better
  than Phase 1a (route 1 form). On the five's holdout today it is: -0.48% [-0.76%,
  -0.20%]. If production fails this, the result is raised to the owner (owner choice 4).
- **No re-judging.** Holdouts already opened are not re-scored under this policy. Past
  rejects come back as new, pre-registered challengers, judged on the live period.

## Power, stated in every acceptance

Every acceptance states the smallest gain its window can detect at 80% power. It uses the
dev paired-difference spread and the window's expected match count. When the plausible gain
is smaller than that, the acceptance says so and chooses route 2, route 3 or a longer live
window, rather than a route 1 test it cannot pass.

## Per-league decisions

Where a model is decided league by league (for example C2), each league is judged alone,
by the route its acceptance names. The pooled result is reported and decides nothing.
Picking leagues after seeing a pooled result is not allowed.

## Live windows (owner choice 3)

A live judging window is fixed in advance: a start date, an end date and a minimum match
count. It is read once, at its end, with no interim looks that could stop it early.
**Amended by D135 (2026-12-16):** an acceptance may fix up to four looks in advance, each read
once, in order, at O'Brien-Fleming intervals (`adatta/eval/looks.py`); a pass closes the
window, a fail goes on to the next look, and only the last is final.
Default: one half-season (for 2026/27, the matches from approval to the winter break).
The acceptance may set a longer window.

## Owner choices

1. **Margin m:**
   - (a) +0.10% (recommended): about a fifth of 1b's whole gain over 1a;
   - (b) +0.05%;
   - (c) +0.25%.
2. **Route 2T for totals:**
   - (a) yes (recommended): weather, tempo and referee terms act on totals and cards, not
     1X2;
   - (b) 1X2 only.
3. **Live window default:**
   - (a) a half-season with a minimum count set per acceptance (recommended);
   - (b) a full season.
4. **If the floor check fails:**
   - (a) raise to the owner, nothing changes automatically (recommended);
   - (b) revert serving to Phase 1a automatically.

## On approval

- `docs/DECISIONS.md` D59 records the choices.
- The Phase 1b gate line in `CLAUDE.md` gains the routes, with the owner's sign-off on that
  edit.
- The gate code gains route 2, 2T and 3 checks with tests, before any challenger uses them.

## D85: noise-aware calibration checks (drafted 2026-12-01; owner: "Draft D85")

**Status: approved 2026-12-01 (owner: "Approve D85"), the recommended option in each
choice:** slope and level, ECE reported; bands [0.85, 1.15] or within 0.05, level 0.005;
acceptances drafted after approval only. Coded as `adatta/eval/calibration.py`
(`calibration_check`, `check_1x2`), with tests (`tests/test_calibration.py`). No closed
test is re-judged under it, and no window already registered changes its checks.

### Why

The calibration safeguard is a binned ECE (10 equal-count bins) held to a fixed tolerance:
within +0.005 of production's, or within its noise floor + 0.005. On the 1,000-6,000
matches of a live window or a holdout, that tolerance is smaller than the measure's own
noise. Recent results where the challenger beat its comparator on proper scores and failed
on ECE alone:
- D78 internationals (row 57): log loss −0.22%, RPS −0.34%, intervals excluding 0, failed
  draw ECE +0.0106. With 12 bins the same rows give −0.0081 (5: −0.0025, 8: +0.0014, 15:
  −0.0003, 20: +0.0024). The comparator's own 0.0148 was below a perfectly calibrated
  forecast's median ECE at that n (0.0209). Passed later only by an after-the-fact
  amendment (D84).
- UEFA holdout (row 41): log loss −7.6%, RPS −11.5% against B_own, failed draw
  calibration on 560 matches.
- Stage B B3 (P(advance)): log loss −1.13% with the interval clear of 0, failed
  ECE 0.0576 > 0.05 while the baseline it beat had 0.0653.

The check also catches real faults, and must keep doing so: P3b-4's corners were
over-spread (O/U 9.5 calibration slope 0.71 on 17,721 matches).

### How often the current rule is wrong (simulation, 2026-12-01)

Draw outcome, 300 repetitions per cell. Probabilities are the D78 weekly grid's p_draw,
resampled to each n. Outcomes are drawn from the production forecast, so production is
calibrated by construction (seed 20261201). The script was a one-off; on approval it
becomes a test of `calibration_check`.
- **Null:** the challenger is production plus noise (sd 0.006 in p, about D78's change),
  so it is equally well calibrated.
- **Over-spread:** the challenger's logits are production's stretched by 1/0.75 about
  their mean (a calibration slope of 0.75, like corners).
- **Biased:** the challenger's p_draw is production's + 0.02.

Share of repetitions failing:

| Scenario | n | Current (ECE ≤ production's + 0.005) | Proposed (slope + level) |
|---|---|---|---|
| Null | 1,250 | **0.17** | 0.00 |
| Null | 2,344 | **0.17** | 0.00 |
| Null | 6,000 | 0.04 | 0.00 |
| Null | 17,700 | 0.00 | 0.00 |
| Over-spread 0.75 | 1,250 | 0.53 | 0.59 |
| Over-spread 0.75 | 2,344 | 0.68 | 0.83 |
| Over-spread 0.75 | 6,000 | 0.84 | 0.96 |
| Over-spread 0.75 | 17,700 | 0.99 | 1.00 |
| Draw + 0.02 | 1,250 | 0.49 | 0.49 |
| Draw + 0.02 | 2,344 | 0.57 | 0.68 |
| Draw + 0.02 | 6,000 | 0.82 | 0.95 |
| Draw + 0.02 | 17,700 | 0.98 | 0.99 |

So the current rule fails about one equally calibrated challenger in six at live-window
sizes. The proposed rule fails none of them, and it catches the real faults at least as
often at every n. A paired-bootstrap version of the ECE difference was also tried; it
added no detection beyond the slope and level checks, so it is left out.

### The proposed check

For each 1X2 outcome, and each market line the acceptance names, on the judging window.
The comparator is production, or the baseline the acceptance names where nothing is served
(for example B_clim for corners).
1. **Spread (calibration slope).** Fit a logistic recalibration of the outcome on logit p
   (unbinned). The slope b passes if any one of these holds:
   - b lies in [0.85, 1.15];
   - b's 95% interval includes 1;
   - |b − 1| ≤ |b_comparator − 1| + 0.05.
2. **Level (calibration in the large).** The bias, mean p minus the observed rate, passes
   if either holds:
   - |bias| ≤ max(0.005, 1.96 × the binomial se of the observed rate);
   - |bias| ≤ |bias_comparator| + 0.005.
3. **ECE stays reported**, with its floor and the comparator's, and decides nothing.

Both rows are computed from the scored rows the gate already reads; no new data.

What the rule would have said, for illustration only (nothing is re-judged):
- D78 internationals draw: slope 1.13 (in band), bias +0.0017: pass.
- Corners K1 on dev: O/U 9.5 slope 0.71: fail.
- D83 shrunk corners: 2022-2023 slope 0.98 passes; cross-fitted 0.79 fails.

### Owner choices

1. **The rule:**
   - (a) slope and level as above, ECE reported (recommended);
   - (b) keep ECE, judged by its paired-bootstrap interval (fail only if credibly worse);
   - (c) keep the current rule.
2. **The bands:**
   - (a) slope [0.85, 1.15], or within 0.05 of the comparator; level 0.005 (recommended);
   - (b) tighter: slope [0.90, 1.10], or within 0.03; level 0.003.
3. **Scope:**
   - (a) acceptances drafted after approval (recommended). Windows already registered (P3-j,
     C1 v2, Stage B live, C2 step 5, P3b-3 cards live, the D80 edge test) keep their
     checks, and closed tests stay closed;
   - (b) also registered windows not yet read.

### On approval (done 2026-12-01)

- `docs/DECISIONS.md` D85 records the choices, and safeguard 2 above is rewritten.
- The gate code gains `calibration_check` (slope with its interval, bias with its se, the
  three rules) with tests on known cases, before any acceptance uses it: built,
  `adatta/eval/calibration.py`, 7 tests.
- The test register notes, for each later test, which calibration rule it used.

## A register of every test (D70, approved 2026-11-28: "approve d70", the recommended choices)

**Why.** Each gate is sound alone: a route 1 pass on a 95% interval is wrong about 2.5% of
the time when the challenger is truly no better. Across a long backlog those chances add
up, and the risk is highest when several challengers are judged on the same matches (the
2026/27 live period now holds P3-j, P3-h2, C1 v2, Stage B and the C2 leagues). Nothing
records how many tests have been run, so nobody can say how many passes to expect by luck.

**Proposed:**
1. **A register**, `docs/TEST_REGISTER.md`: one row per judged test, opened when its
   acceptance is pre-registered and closed when it is read. The register is append-only;
   a closed row is never edited.
   - Columns: item, decision row, window and its dates, route, n, the headline difference
     and interval, the detectable gain, pass or fail, and what it changed.
   - Every judged test gets a row: dev gates that decide go or stop, holdout and live
     verdicts. Fails and abandoned tests count too.
   - The rows to date are backfilled from the task docs (counts and verdicts only, no
     match-level data).
2. **A family rule for shared windows.**
   - Tests that promote into the same served market and are read on the same window form
     a family: for example two challengers to the 1X2 forecast judged on 2026/27.
   - A family's k tests each use a 1 − 0.05/k interval (Bonferroni; 97.5% for two), stated
     in each acceptance before the window is read.
   - Tests on different windows, or for different markets, stay at 95%.
3. **A running count** in the register's header: the tests read, the passes, and the
   expected false passes if every challenger were no better (the sum of each test's
   one-sided error).

**What it costs:** the register and backfill are a documentation task (about half a day);
the family rule changes no gate already pre-registered. P3-j's live gate is alone in its
family (the 1X2 forecast, lineups known) unless another 1X2 challenger is registered on
2026/27, which would then share it at 97.5% each.

**Owner choices:**
1. **The register:**
   - (a) as above (recommended);
   - (b) not kept.
2. **Stricter intervals:**
   - (a) the family rule for shared windows only (recommended): it targets the real
     multiplicity risk and leaves independent tests alone;
   - (b) every promotion at 99% from now on;
   - (c) none: the register only.

## A quick check before a full test (improvement 3, built 2026-11-28)

`python -m adatta.eval.quick_check --signal <parquet> --expect +|-|0` checks a candidate
team-match signal on the dev seasons in about a minute: no PyMC, no CI, 0 API requests.
- **Input:** a parquet of match_id, team_id, value and known_at. A value known after
  kickoff is refused and counted.
- **Method:** the Phase 1a point fit on the 28-day grid. It reports the out-of-sample
  Poisson slope of goals on the signal beyond strength, and the paired 1X2 log loss and
  RPS gain with b fitted per refit on training rows.
- **It is guidance only.** It decides nothing, and every pre-registered test stays as it is.

Checked against P3-j's known results:

| signal | quick check (57 s / 44 s) | full test |
|---|---|---|
| S_miss | worth a full test: log loss −0.061% [−0.101%, −0.021%], RPS −0.106% | step 2 (J, with S_rat): −0.07%, −0.12% |
| S_apm | unlikely: slope interval spans 0, log loss +0.000% | step 1: fail, dropped |

A new signal goes through it before its acceptance is drafted. Its result is stated in
the draft and recorded as context, not as a test, so it takes no register row.

## D135: gates that fail good models less often, and read sooner (drafted 2026-12-16; approved 2026-12-16: "approve d135", the recommended choice in each)

Owner, 2026-12-16: "do the current model promotion thresholds feel to restrictive/strict. i
feel that they are but what do you think?", then "Draft D135".

### Why

The accuracy bar (paired intervals on log loss and RPS, D18 and D59's routes) is sound. The
safeguards stacked on it fail good models on noise, and the live windows are read too late.
Recent failures were hairline misses on a safeguard, with the accuracy checks passed:

| Challenger | Accuracy | Failed on |
|---|---|---|
| C1, UEFA holdout | −7.6% / −3.1% log loss against B_own / B_elo | draw ECE 0.043 against a floor of 0.040 |
| B3, P(advance) | −1.13% log loss, every cup better | ECE 0.0576 against 0.05 |
| D123 A, goal walk | checks 1-5 and 7 passed | refit gates 94.1% against P's 99.2%; prior sensitivity in two Spain audits |
| C1 v3, first dev | proven better than C1 v2 | 1 divergence in 16,000 draws, on 2 of 44 refits |
| C1, first dev | better on every point estimate | Conference League segment +4.27% on 11 matches |

The safeguards must keep catching real faults: corners' over-spread forecasts (slope 0.71),
and the Champions League draws C1 priced at 23.4% against 16.3% observed.

### The four changes

1. **Calibration: D85's check everywhere it can still apply.** D85 replaced the per-outcome
   ECE noise floor with slope and level checks for acceptances drafted after 2026-12-01;
   earlier windows kept the old rule. That rule fails an equally calibrated challenger
   about one time in six (D85's table), and a perfectly calibrated forecast at least one of
   the three outcomes 13% of the time at 300 matches and 15% at 560 (simulation,
   2026-12-16, 200 repetitions each, `continental.calibration`). D85's rule fails none of
   them and catches the real faults at least as often: its level check rejects C1's
   holdout draws (bias +0.043, about 2.5 standard errors). Open windows still on the old
   rule whose scores have never been computed move to D85's check (scope below).
2. **Inference: a small, checked allowance for divergences.** Today one divergence fails a
   refit, even after D73's redo. After the redo, a refit passes on divergences if they are
   at most 0.1% of post-warm-up transitions (16 in 16,000), no chain holds more than half
   of them once there are more than two, and R-hat ≤ 1.01 and ESS ≥ 400 hold as now. Prior sensitivity is judged in
   posterior sds (limit 1, as D62's amendment) or, where a parameter moves more, by its
   effect on the forecasts: it passes if the 1X2 probabilities under the ×0.5 and ×2
   priors move by at most 0.005 on the audited matches. R-hat, ESS, the PPC and
   identifiability are unchanged.
3. **Segments: fail a segment only when it is credibly worse.** Today (D28) a segment fails
   when its point estimate is worse than the comparator by more than 1.0%, at any size.
   Proposed: it fails when the point estimate is worse by more than 1.0% **and** its own
   paired 95% interval lies wholly above 0. Every segment stays reported.
4. **Live windows: planned interim looks.** Today a live window is read once at its end
   ("Live windows (owner choice 3)"). Proposed: an acceptance may fix up to four looks in
   advance, at dates or match counts, the first at no less than a quarter of the planned
   matches. Each look reads the paired intervals at an O'Brien-Fleming boundary, so the
   overall false-promotion rate stays at 5% (two-sided) and the last look barely moves:

   | Looks | Interval at each look, first to last |
   |---|---|
   | 1 | 95% |
   | 2 | 99.48%, 95.2% |
   | 3 | 99.95%, 98.59%, 95.49% |
   | 4 | 99.995%, 99.58%, 98.06%, 95.7% |

   Every safeguard is checked at each look. A pass promotes. A fail continues to the next
   look; only the last is final. Early looks pass only large gains (C1's −7.6% would; a
   gain of −0.1% would wait for the end), so they speed up the clear winners without
   lowering the bar.

**Unchanged:** the routes and their margins (D18, D59), the floor check against Phase 1a,
one step at a time, pre-registration, no tuning on a holdout, no re-judging an opened
holdout, leakage, odds never features, power stated in every acceptance.

### Which open tests could change (amended before any of their scores exists, as D134)

| Test | Old rule today | Scores computed? | Proposed |
|---|---|---|---|
| O1 P3-j J vs P | ECE floor | no (judge refuses before 2027-06-15) | changes 1-3; looks: end of January and the season end |
| O4 C1 v3, UEFA | ECE floor | no (judge not built) | changes 1-3; D134's three looks keep Bonferroni |
| O5 Stage B, P(advance) | ECE floor | no (judge not built) | changes 1-3; looks: after the winter rounds and the season end |
| O6 cards | ECE floor | no (judge refuses before its date) | changes 1-3; looks: end of January and the season end |
| O3 C2 step 5 | ECE floor | **yes**: a C2 shadow scored 801 of the 2026/27 matches in November | unchanged |
| O8 edge test | ECE at 0.99 | sealed to 2027-03-02, half run | unchanged |
| D128 W2 dev | its gate | run under way | unchanged |
| D85-era tests (O13-O30) | D85 already | per test | changes 2-3 only where no score exists; looks only for windows not yet started |

*Noted 2026-12-27 (the table is D135's record as of 2026-12-16 and is left as it was):* O4's
and O5's judges have since been built (`adatta/eval/uefa_live.py`, `adatta/eval/cups_live.py`,
workflows `uefa_live.yml` and `cups_live.yml`).

**Live reads rehearsed 2026-12-27, counts only (no metric computed or shown, no claim, no
marker):** the three nearest reads assemble their matches from what is stored.
- O4 (UEFA, look0 after 2027-02-07; `python -m adatta.eval.uefa_live plan`): 171 matches so far
  (CL 85, EL 54, ECL 32), 142 with both sides already rated, 6 refits; no match past its
  kickoff lacks a result (the 72 counted are still to be played).
- O17 (goal level, look 1 after 2027-03-02; `goal_level.live_rows` to now): the five 119
  matches, the eight 61, none without a forecast or cold, every one rebuilt from the refit
  that served it and equal to its stored T-24h rows.
- O5 (cup P(advance), look0 after 2027-03-07; `python -m adatta.eval.cups_live plan`): 66 ties
  so far (Coppa Italia 28, DFB-Pokal 25, Copa del Rey 10, Coupe de France 3), all fitting their
  rule; no cup match past its kickoff lacks a result.

### Owner choices (D135)

1. **Calibration (change 1):** (a) D85's check for O1, O4, O5 and O6 **(recommended)** /
   (b) new acceptances only.
2. **Inference (change 2):** (a) the divergence allowance and the forecast-effect prior
   check **(recommended)** / (b) the divergence allowance only / (c) unchanged.
3. **Segments (change 3):** (a) credibly worse by more than 1.0% **(recommended)** /
   (b) the point-estimate rule kept for segments of 500 matches or more, smaller ones
   reported / (c) unchanged.
4. **Interim looks (change 4):** (a) allowed in new acceptances, and added to O1, O5 and O6
   as the table says **(recommended)** / (b) new acceptances only / (c) unchanged.

### On approval

- Safeguards 1-3 and "Live windows" above are rewritten; DECISIONS D135 records the choices.
- Code, with tests on known cases before any gate uses it: the divergence allowance and the
  forecast-effect prior check in the inference gates; the segment rule in the harness; the
  O'Brien-Fleming intervals (`adatta/eval/looks.py`).
- O1, O4, O5 and O6's gate files get a dated amendment note and their new looks, before any
  of their scores exists; the test register's rows follow.

## D144: no comparator clause when the comparator is a baseline (drafted 2026-12-18; owner: "Draft narrower D144"; approved 2026-12-18: "Approve D144", the recommended choice in each)

Owner, 2026-12-18: "Draft it" (a decision on calibration bars), then, after the simulation below
showed the first idea was wrong, "Draft narrower D144".

### Why

D85's spread check passes a challenger whose calibration slope is within 0.05 of the
comparator's distance from 1, and its level check one whose bias is within the comparator's
+ 0.005. "The comparator is production, or the baseline the acceptance names where nothing is
served." Against production that is the right question: no worse than what is served. Against a
baseline it asks only that the model be no worse calibrated than a simple benchmark, and
benchmarks can be badly mis-spread. Two reads passed on that clause alone:

| Read | Line | Slope [95%] | Comparator's slope |
|---|---|---|---|
| Shots dev under D140 (2026-12-18, row 83) | total O/U 24.5 | 0.764 [0.724, 0.805] | B_team 0.726 |
| P3b-8 half markets, dev (2026-12-02) | HT over 1.5 | 0.558 [0.426, 0.691] | B_clim 0.444 |

Both are real faults (forecasts too spread out), not noise: shots' total line was caught only
by D132's separate ECE bar, and HT over 1.5 was found too spread after the verdict. D116's
national cups acceptance already wrote "No comparator clause" for the same reason.

**What was checked first, and found wrong.** The first idea was that ECE bars fail good models.
At small samples across three outcomes they did (D135's simulation: 13-15%), but every
unread window of that kind is already corrected (O32 by D141, at 1 - 0.05/3 per outcome; O8 at
0.99). At large samples they don't. On S2's own shots forecasts (dev, already read; outcomes
simulated, 200 draws each, seed 20261218), the share of draws failing each bar:

| True slope | ECE bar, total line | D85 band or interval, total line | ECE bar, team line | D85 band or interval, team line |
|---|---|---|---|---|
| 1.00 (calibrated) | 0% | 3.5% | 0% | 2.5% |
| 0.95 | 1.5% | 6% | 2.5% | 13% |
| 0.90 | 15% | 11% | 66.5% | 40.5% |
| 0.85 | 75% | 53% | 100% | 88.5% |
| 0.80 | 99.5% | 98.5% | 100% | 100% |

So loosening a bar would let real faults through; the gap is the comparator clause.

### The change

Where the acceptance's comparator is a baseline (nothing is served for that market or
population), D85's check drops its comparator branches:
- **Spread:** the slope is in [0.85, 1.15], or its 95% interval contains 1.
- **Level:** |bias| ≤ max(0.005, 1.96 × the binomial se of the observed rate).
- ECE and the baseline's slope, level and ECE stay reported.

Against production nothing changes. A comparator with one value (a climatology) already has no
slope (D135), so only the level branch changes there.

**Also recorded:** safeguard 2 says ECE decides nothing for acceptances drafted after
2026-12-01, but D132's stat-count gates (O34-O36, O35 still open) gate on each main line's ECE
within its noise floor + 0.005 as well as D85's check, as approved. The simulation above shows
that bar fails a calibrated count line about 0% of the time at these sizes, so it is kept as a
written exception for count markets read on dev at large samples, not removed.

### Owner choices

1. **Which branches go, against a baseline:**
   - (a) both, slope and level (recommended): a benchmark's bias shouldn't excuse the model's;
   - (b) the slope branch only;
   - (c) neither: keep D85 as it is.
2. **Scope:**
   - (a) acceptances drafted after approval (recommended);
   - (b) also registered windows with no score yet whose comparator is a baseline: O13
     (shots on target M2 live, vs B_R1) and O35 (shots on target counts, vs B_team; its gate
     file says it is never edited, so a new one). O37 (C1 wide, vs B_elo) is being scored now
     and is left out under either choice.
3. **D132's ECE bar:**
   - (a) a written exception, kept for count markets on dev (recommended);
   - (b) dropped from the next stat step's gate (D85 alone, as changed here).

**Not changed:** no read is re-judged; shots stays a fail (row 83); O36's and O34's results
stand. Code: a `baseline` flag on `calibration_check` (default off, so every current gate is
unchanged), with tests on known cases; gate files written after approval set it.

**Approved 2026-12-18** ("Approve D144"): (1) (a) both branches go against a baseline;
(2) (a) acceptances drafted from 2026-12-18 on; (3) (a) D132's ECE bar kept as a written
exception for count markets on dev. **Built the same day:** `calibration_check(...,
baseline=True)` and `check_1x2(..., baseline=True)` in `adatta/eval/calibration.py`, default
off, with tests in `tests/test_calibration.py` (a slope and a bias as far off as a mis-spread
baseline pass without the flag and fail with it; calibrated forecasts and small windows still
pass). No gate file and no register row changed: O13, O35 and O37 keep their checks.

## D163: segment checks need a minimum size (owner, 2026-12-27)

A segment check ("no segment worse than X%") judges each segment on its own, so a tiny segment
can fail a whole gate on noise: D162's holdout failed on the Coppa Italia's 11 ties. From now
on every gate's segment check states, before any score, a minimum segment size (by default the
size at which the test could tell a 5% log loss difference at 80% power, from the dev paired
SD); a segment below it is labelled not checked, never failed. Where a gate serves segments
separately (cups, regions), its labels are given per segment: a segment that fails its own
check is failed, the rest take the gate's verdict on its other checks. Gates already scored are
not changed; D163 relabelled D162's cups once, openly, after its score.

## D164: per-league checks in the open goal-level and Laplace tests (drafted 2026-12-27; owner: "I'd go through which ones are affected and draft the amendments"; approved 2026-12-27: "Approve D164", the recommended choice in each)

D163's flaw, a small segment failing a whole gate on its point estimate, checked against every
open register row before any of their scores. Most are already safe: D135's credible rule
(O1, O4, O5, O6, O31/O37, O33, O34-O38, the UEFA and cup live gates), a minimum segment of 100
(O18, O29, O55, O56), a league judged alone (O3, the C2 retest, the wave and women's and youth
retests O14, O15, O30, O40-O44, where the "segments" are the league's own four markets), or a
read that is reported, not gating (O53, O54, O57's live reads, raised to the owner).

### Affected (four tests, none scored)

Each fails a whole group when any one league is more than 1.0% worse on the point estimate,
with no minimum size and no interval:
- **O49 (D154, `config/goal_level_more_gate.yml`, check 4):** groups A (9 leagues), D (34)
  and youth (8), three metrics each (102 point checks in group D). Look 1 reads kickoffs
  2026-12-28 to 2027-06-15, about a quarter of dev's per-league counts (dev: 196-1,074 per
  league over two seasons). Its gate allows no edit once its window opens: **2026-12-28**.
- **O17 (D110, `config/goal_level_gate.yml`, check 4):** groups five (10 leagues) and eight
  (8); first look after 2027-03-02, about 2.5 months of matches, a tenth of dev's per-league
  counts. On dev LaLiga 2 was already +0.64% on total CRPS (882 matches), Serie A and the
  Premier League -1.0% or better. Its gate also says nothing is edited once its window is
  open (2026-12-14); no score has been read.
- **O28 (D125, `config/c2_laplace_gate.yml`, check 2):** the eight top flights, point
  estimate; window opens 2027-06-21, no shadow forecast yet.
- **O11 (D100, `config/player_cards_live_gate.yml`, check 3):** M3 at most +1.0% against
  B_R1 in every bundle league (10), point estimate; player-level rows, so thousands a league
  and a lower risk; read after 2027-06-15, no score yet.

### The amendment

1. A league fails check 4 (O28: check 2; O11: check 3) only when credibly worse: more than 1.0% worse on the
   point estimate **and** its paired interval at the look's level wholly above 0 (D135's
   `looks.segment_fails`).
2. A league that fails is judged alone: it is left on today's forecast and the rest of its
   group is judged on checks 1-3, 5 and D85 without it (as D52 3a for the C2 segments). If a
   group's pooled checks fail, the whole group fails as now.
3. Nothing else changes: metrics, thresholds, looks, windows, W and K.

### Owner choices

1. Rule: (a) credible and alone (recommended); (b) D163's minimum size (a league under the
   size at which its test could tell a 5% difference is not checked) and alone, point
   estimate kept; (c) alone only.
2. O17, whose window is already open with no score read: (a) amended the same way, openly,
   as D163 (recommended: its first look is after 2027-03-02); (b) left as registered.
3. O49 must be amended today (its window opens 2026-12-28) or stays as registered; O28 and O11
   can be amended any time before their first score (2027-06-21 and 2027-06-15).

On approval: the four gate files get a dated note and the rule (O49 today), `goal_level.judge`,
the Laplace judge and the player cards judge take it, serving leaves a failed league unadjusted, and the register
rows note the amendment.

**Built 2026-12-27, before O49's window opened (2026-12-28) and before any live score of the
four:** the four gate files carry a dated note and `league_rule: credible_alone`;
`adatta.eval.goal_level.judge` (O17 and O49's live looks) and
`adatta.eval.player_cards.verdict_alone` (O11's read) apply it, each verdict listing its
`dropped_leagues`; O28's live judge is not built yet and is built to its amended gate. The
goal-level adjustment is not served yet: when a group passes, its serving leaves the dropped
leagues on today's forecast. The dev checks, already read, are unchanged. Tests:
`tests/test_goal_level.py` and `tests/test_player_cards.py` (a league credibly worse is
dropped, the rest pass; a noisy small league is not dropped).

**Raised, not changed:** O33's gate (`config/goal_walk_gate.yml`) already says "no league
credibly worse" (D135), but `adatta.eval.goal_walk.judge`, the dev judge, uses the point
estimate. Its live judge is not built; it must take D135's rule when it is.

**Built 2026-12-27, before either window opens (O28 2027-06-21, O33 2027-06-21):**
- O28: `python -m adatta.eval.c2_laplace read --run-id <id>` (`read`, `live_frame`,
  `judge_live`), once on or after `read_on` (2028-01-08), claiming opening `c2_laplace_live`
  first; the verdict goes to `c2_laplace/live.json`. It pairs the `c2_laplace_shadow` rows of
  the window's finished, warm, in-scope top-flight matches (unpaired and cold counted, never
  imputed; failed draws counted), applies D110's level to both arms for the leagues O17's look
  judged for the eight if it passed (D125 (2) (a); a league O17 dropped stays on the point fit),
  and judges checks 1-3 with D164's rule: a league credibly worse is dropped and the rest
  judged; under the gate as first written any failing league fails all. It refuses if the gate
  file's thresholds differ from the judge's.
- O33: `adatta.eval.goal_walk.judge_look` on a look's pairs: checks 1-5 at the look's
  O'Brien-Fleming interval with D135's credible check 4 (`judge(..., credible=True)`; the dev
  judge is unchanged), and check 6 (`refit_share`); refused below the look's `min_matches` or
  with pairs after its `final_by`. Still to build before 21 June 2027 (docs/PHASE1B_TASKS.md
  "A's live gate"): W2's weekly live refit beside the served one, the `goal_walk_shadow` table
  and capture step, and the command that reads the pairs and records the look.
  *(Built 2026-12-28: `adatta.model.goal_walk_live`, `adatta.sim.goal_walk_shadow`, table
  `goal_walk_shadow`, and `python -m adatta.eval.goal_walk look`; docs/PHASE1B_TASKS.md
  "A's live pieces, built".)*
- Tests: `tests/test_c2_laplace.py` (a league credibly worse dropped, a noisy one kept, the old
  rule failing all; O17's level read per league; read refused before `read_on`) and
  `tests/test_goal_walk.py` (D135's check 4 against the dev rule, the look's interval, the
  min_matches and final_by refusals).


## D165: improvements judged now, on data already played (drafted 2026-12-28; approved 2026-12-28: "Approve D165", the recommended choice in each; owner: "going forward, any improvements made HAVE to be on an immediate basis not judging on next season or two"; "why not use the same training/test/holdout as previopus model proposals"; "ok agreed")

### Why

Today a challenger is promoted only "on a window that it has never been tuned on: an unopened
holdout or a live period", and "holdouts already opened are not re-scored". Once a group's
holdout was opened (for Phase 1a, P, a wave), every later idea for it had to wait for a live
window: O33 reads after 2028-01-08, the retests of rejected leagues (O14, O30, O40-O44) run to
2028-07-01. Reusing a split is sound when the idea is fixed on dev and the holdout only
confirms it. The risks are in using one holdout many times:
- **Repeated tries:** a challenger that is truly no better passes route 1 by luck about 2.5% of
  the time; ten on one holdout make it about 1 in 5 that one slips through.
- **Tweak and retry:** a version changed after seeing its holdout read, then read again, has
  been tuned on the holdout.
- **Quiet leakage:** holdout results already seen (which leagues failed) can steer what is
  proposed.

### The rule

1. **Reuse the existing split.** A challenger is fitted and tuned on its group's dev seasons,
   then judged once on that group's holdout seasons, opened or not. The served model's holdout
   forecasts are rebuilt or reused as they were stored; the read can run as soon as the
   challenger is built.
2. **Fixed before the read.** The challenger's settings, checks, segments (with D163's minimum
   size) and detectable gain are written to its gate file before the read. One read per
   challenger, under a claimed opening as today.
3. **No retry on the same holdout.** A version changed after a failed read is a new
   challenger and is judged on matches the failed read did not touch: the **fresh window**,
   every completed match of the group from the end of its last holdout to the day the gate is
   written (for split seasons today, 2026/27 so far; for calendar-year leagues whose holdout is
   2024-2025, the whole 2026 season). The same applies to an idea prompted by a holdout result
   (for example, a fix aimed at the leagues that failed): its gate says so, and it goes to the
   fresh window. A different idea, not shaped by the failure, may use the holdout, counted.
4. **A tally per holdout.** Each opened holdout keeps a count of the challengers judged on it
   from D165 on (earlier reads not counted). Reads past a set number need a stricter interval
   (owner choice 2).
5. **Fresh windows grow, read in looks.** A fresh window too small for the gain it must show
   may be read in up to four looks fixed in advance at match counts, at D135's O'Brien-Fleming
   intervals, each read once; a pass ends it. The first look can be today's matches.
6. **Live tracking monitors, it does not decide.** After a pass the challenger is served; its
   live forecasts are tracked and a clear live failure is raised to the owner (as the floor
   check), not auto-reverted.

**Unchanged:** the routes and margins (D18, D59), the safeguards, one step at a time against
the served model, the floor check against Phase 1a, D85, D135's credible segments, D163, D164.
A holdout's earlier verdicts are never re-scored: a challenger already judged on it keeps its
verdict, and only a new challenger may read it.

### Owner choices

1. **Reuse opened holdouts:** (a) yes, under rules 1-6 (recommended); (b) fresh windows only.
2. **Stricter interval by tally:** (a) the first three challengers on a holdout at 95%, from
   the fourth at 99% (recommended: over ten challengers, about a 1 in 10 chance that one
   no-better challenger passes, against 1 in 5); (b) 95% always, tally reported only; (c) a
   share of 5% spent across all reads (about 3%, 0.8%, 0.3%...: few chances after the second).
3. **Open live tests:** (a) each re-routed to an immediate read where its challenger qualifies,
   drafted one by one before any of its scores, longest waits first: O33, O28, the retests
   (O14, O15, O30, O40-O44), O3 (recommended); (b) left as registered, D165 for new
   challengers only.

### On approval

- `docs/DECISIONS.md` D165 records the choices.
- CLAUDE.md's D59 line is edited with the owner's sign-off: "live windows are fixed in advance
  (default a half-season) and read once; opened holdouts are never re-judged" becomes "a
  challenger is judged once, on its group's holdout or its fresh window (D165); a changed
  version or one prompted by a holdout result goes to the fresh window; live windows monitor".
- `adatta/eval/looks.py` gains the tally (per opening marker, stored beside the claim) and
  its interval, with tests, before any challenger uses it.
- The open tests' re-routes (choice 3) are drafted after approval, each before its first score.

**Built 2026-12-28:** the tally sits beside the holdout claim, in `adatta/eval/holdout.py`, not
in `looks.py`: `claim_reread(store, opening, challenger, run_id, model, commit, changed_from=,
prompted_by_holdout=)` registers one read under `backtest/holdout/d165/<opening>.json` and
returns its rank and interval (`reread_z`: 95% for ranks 1-3, 99% from 4); `unlock_reread`
gives that run its `HoldoutKey`. Refused: an unopened holdout (claimed as usual), a second read
of a challenger, a changed version of a model already judged on that opening (the first
opening's models included), and a challenger prompted by a holdout result. CLAUDE.md's D59
line edited with the owner's approval. Tests: `tests/test_holdout.py`.
