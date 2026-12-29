# Phase 1b — production team model (spec §5, §8.1, §12, §14.5–14.6, §19.4)

Goal: replace the static benchmark with the production team model, i.e. Layers 1–2 synthesised
through Layer 6 as a Dixon-Coles bivariate Poisson, with full posterior simulation and
intervals. It is promoted only by the pre-registered holdout gate. The Phase 1a static model
stays the permanent floor (§14.4). Spec estimate: 60–100 h (§19.5).

Tick each item only when its acceptance check passes.

## Acceptance test (stated before building, per CLAUDE.md)

Order matters (§14.5): the diagnostics gate first, the backtest comparison second.

1. **Inference gate (§14.5)** on every production-configuration fit in a fixed audit sample
   (one refit per bundle per dev season, seeds logged):
   - R-hat <= 1.01 for every parameter; bulk and tail ESS >= 400.
   - Divergences: 0 after tuning (target_accept may be raised; the value is recorded).
   - Posterior predictive checks per league: total goals, home and away goal counts, draw
     rate, and the goal-count dispersion (variance / mean) each inside the central 90% of
     the PPC distribution.
   - Identifiability: attack and defence centred per time step; no posterior correlation
     > 0.9 between a league's mean level and its team effects.
   - Prior sensitivity: refit with every prior scale x0.5 and x2. Dev 1X2 log loss moves
     < 0.2% relative and no headline posterior mean moves > 1 posterior sd. The log-loss
     part is measured on the dev walk-forward (task 4), not on one fit's next 4 weeks;
     the gate script reports that 4-week figure as a non-blocking warning (decided
     2026-11-06).
   - Score-matrix truncation: tail mass < 1e-4 for 99.9% of predictions.
   - Reproducibility: the same seed and data give identical draws.
2. **Dev window (2019/20–2023/24), iterate freely:** 1b beats 1a on 1X2 log loss and RPS,
   paired 95% interval excluding zero, overall and for the England bundle. Each added
   component (AR(1) form, xG auxiliary, manager-change widening) is kept only if it improves
   dev log loss on the segments where it applies. Ablations are recorded in `model_run`.
3. **Locked holdout (2024/25–2025/26), opened once,** with the gate pre-registered in
   `config/evaluation.yml` (`phase1b_gate`, D18): any gain on 1X2 log loss and RPS vs 1a,
   paired 95% interval excluding zero, and no league x market segment worse than 1.0% relative. 1a is scored on the holdout in the same run. The outcome is recorded
   as `champion` or `rejected` in `model_run`, with reasons (§14.6).
4. **Calibration:** reliability per 1X2 outcome reported for dev and holdout. Recalibration,
   if ever wanted, is a separate challenger (§14.7).
5. **Serving (passed 2026-11-11, section 7):** posterior-predictive simulation from stored draws writes `market_projection`
   rows (probability + 90% interval) under a `projection_run` with the full §14.8 manifest.
   No live NUTS on request (§12.1).

## Decisions (all resolved 2026-11-05)

- **D9 Compute host — resolved: GitHub Actions** (free on the public repo; matrix jobs of
  bundle x season, up to 20 in parallel, 6 h per job). Logs are public: metrics only.
- **D10 Inference engine — resolved:** PyMC model, NumPyro (JAX) sampler, ArviZ diagnostics.
- **D11 Refit cadence — resolved:** weekly refits in production and backtest; daily
  resimulation from stored draws.
- **D12 Manager data — resolved:** probe `/coachs` coverage first; build only if adequate.
- **D13 Local model runs — resolved:** Linux Docker (`scripts/model.sh`); the Intel Mac
  can't install JAX or numba.
- **D14 Dev iteration cadence — resolved:** refit every 4 weeks while iterating (all models
  on the same grid); weekly for the final dev run and the holdout.

### D15 strength + openness: acceptance test (stated 2026-11-06, before building)

Dev window only, 28-day refit grid (D14), every model on the same grid:
- **Phase 1a probe** (static, minutes): adding an openness prior to the static model raises
  the actual-on-predicted total-goals slope towards 1 and improves OU2.5 log loss and total
  CRPS, with 1X2 log loss not worse than 0.1% relative. This tests the mechanism only; the
  1a benchmark itself stays as tuned (D7) unless a later decision changes it.
- **Phase 1b model:** the §14.5 total-goals dispersion PPC passes for both England leagues at
  2023-08-07 and every other gate check still passes or is no worse; then, once the harness
  runs 1b (task 4), dev OU2.5 log loss and total CRPS improve and 1X2 log loss is not worse
  than 0.5% relative vs the independent-prior 1b model.
- **Phase 1a probe result (2026-11-06): pass.** Static model, half-life 365, prior sd 0.5,
  18,601 warm dev matches, openness sd grid {none, 0.4, 0.25, 0.15, 0.1, 0.05}. Best
  0.15: slope 0.53 -> 1.04 (second tiers 0.24 -> 0.47); OU2.5 log loss -0.51% (paired 95%
  interval excludes 0), total CRPS -0.60% (excludes 0), BTTS -0.34%, 1X2 log loss -0.04%
  (interval includes 0, so no worse). Second tiers remain overspread: open item.
- **Phase 1b gate result (2026-11-06, England as of 2023-08-07, 4 x 1,000 draws): the
  dispersion PPC now passes in both leagues** (Championship quantile 0.006 -> 0.088, PPC
  median 1.057 -> 1.018 vs observed 0.971; PL 0.73). The data shrink openness hard:
  sigma_open 0.058 vs sigma_strength 0.28, openness walk sd 0.005 vs 0.028. Other checks
  unchanged or still passing: 0 divergences, prior and predictive sensitivity pass, seed
  reproducible, identifiability |corr| <= 0.13. Bulk ESS minimum fell 718 -> 407
  (sigma_strength, just above 400). Still failing, as before: one innovation at R-hat 1.011
  (was 1.010) and truncation at max_goals 10 (85%). Fits 13–18 min. Remaining D15 test:
  the dev harness comparison once task 4 exists.
- **Rerun (2026-11-06) with max_goals 15 and 2,000 tuning steps:** truncation passes (100%
  of predictions under 1e-4), dispersion PPCs still pass (Championship 0.084, PL 0.72),
  sensitivity and reproducibility pass. Longer tuning did not fix mixing: R-hat 1.015 on
  sigma_walk_open (3 of 16,280 over 1.01), bulk ESS 399 on sigma_strength, tail ESS 346.
  The slow parameters are now the hyperparameters; sigma_walk_open sits near zero
  (posterior ~0.005), a funnel more tuning doesn't remove. 18–19 min per fit; the first
  attempt exited silently after the third fit (likely out of memory in the container) and
  the report was rebuilt from the saved fits with --reuse.
- **Static openness (2026-11-06, decided after the rerun above):** openness no longer
  walks; strength still does. Gate 20/22: mixing now passes (R-hat <= 1.008, 0 of 8,221
  over 1.01; bulk ESS >= 586, tail >= 624; 0 divergences), truncation, all PPCs (Championship
  dispersion 0.095), identifiability, parameter sensitivity and reproducibility pass.
  sigma_open 0.075 +/- 0.021 vs sigma_strength 0.285. Fits ~8 min (half the walk version).
  **Failing: predictive sensitivity**, 1X2 log loss 1.0076 -> 1.0101 (x0.5, +0.25%) and
  -> 1.0109 (x2, +0.33%) vs the 0.2% limit. The gate measures it on the 87 matches in the
  4 weeks after the as-of date; the acceptance test says dev log loss, which needs the
  harness (task 4). Resolved: measured on dev log loss; the 4-week figure is a warning.
- Failing either: revert to the spec model and record the misfit as known (affects totals
  markets, not 1X2).

### D16 promotion/relegation shift: acceptance test (stated 2026-11-06, before building)

Measured on dev only, on the D14 28-day refit grid, warm matches; "mover matches" are a
promoted or relegated team's matches in its first season in the new tier.
- **Bias:** expected-minus-actual points per team-match for promoted and for relegated
  teams, in matches 1–10 and 11+, each within ±0.05 with a 95% interval that includes 0
  (today: −0.16, −0.09, +0.06, +0.12). Established teams stay within ±0.03.
- **Accuracy:** 1X2 log loss and RPS on mover matches improve (paired 95% interval
  excludes 0); overall dev 1X2 log loss is not worse than 0.1% relative, and no league is
  worse than 0.5% relative.
- **Sense check:** delta_up < 0 and delta_down > 0 in every bundle, or the bundle's
  posterior interval includes 0 (few movers); reported per bundle.
- **No leakage:** mover status for a match at as-of t uses the team's tier in the previous
  season's results and the target fixture's own league only (unit-tested).
- **Order:** first a Phase 1a probe (static model, an optional learned shift; minutes), as
  for D15. If it passes, add it to the 1b model and confirm with the dev backtest (task 4
  workflow) against 1b without it; the §14.5 gate must still pass. The 1a benchmark itself
  stays as tuned unless a later decision changes it.
- **Phase 1a probe result (2026-11-06): partial pass, so it fails the test as stated.**
  Static model, half-life 365, prior sd 0.5, 28-day grid, all 5 bundles, 18,601 warm dev
  matches (4,872 involve a mover). At the pre-stated prior sd 0.2:
  - Bias (actual − expected points per team-match): promoted 1–10 −0.165 -> **−0.103 ±
    0.087 (fail)**; promoted 11+ −0.087 -> −0.048 ± 0.053 (pass); relegated 1–10 +0.044 ->
    −0.002 ± 0.092 (pass); relegated 11+ +0.121 -> **+0.091 ± 0.056 (fail)**; established
    teams −0.003 to −0.004 (pass).
  - Accuracy: mover-match 1X2 log loss −0.18% [−0.34, −0.02] and RPS −0.28% [−0.54,
    −0.02] (pass); overall 1X2 log loss +0.02% [−0.03, +0.07] (pass); worst league +0.11%
    (2. Bundesliga) (pass).
  - Signs: mean delta_up < 0 and delta_down > 0 in every bundle (pass): up −0.08 (Spain) to
    −0.19 (Italy), down +0.004 (Italy) to +0.22 (Spain).
  - Prior sd 0.1 removes less bias; sd 0.5 removes more but makes overall 1X2 log loss
    worse (+0.08%, interval excludes 0) and still leaves relegated 11+ at +0.077.
  - Reading: a fixed shift halves the bias and fixes the early-season relegated case, but
    relegated teams' underrating grows through the season and promoted teams stay
    overrated early. A single offset in a static model can't follow that drift.
- **Exception (decided 2026-11-06):** despite the partial probe pass, D16 goes to the 1b
  model, because the residual bias drifts through the season and 1b's weekly strength walk
  may follow it where a static offset can't. The 1b criteria are unchanged from above (bias,
  accuracy, signs, gate) and are judged on the dev backtest, 1b with vs without D16; 1a
  stays as tuned. If 1b also misses, D16 is recorded as failed.
- **1b gate result (2026-11-06, England as of 2023-08-07): fail, so D16 is recorded as
  failed** under the exception's terms. 18/20 gating checks: mixing (R-hat <= 1.009, ESS >=
  509), PPCs, identifiability of league levels, truncation and reproducibility pass; **prior
  sensitivity fails** (delta moves 2.3 posterior sds at x0.5, 1.4 at x2). Posterior delta_up
  −0.43 ± 0.10, delta_down +0.44 ± 0.10.
  - Cause: the shifts are not identified. Within a bundle, the strength gap between tiers is
    learnt only from teams that move (no cross-tier matches are modelled), so any
    "promoted down, relegated up" shift is the same thing as a bigger tier gap. With D16 the
    fitted gap (top-flight minus second-tier mean strength) falls from 0.58 ± 0.11 to
    0.26 ± 0.11, corr(delta_up, gap) +0.40, corr(delta_down, gap) −0.37; the identified
    part, (delta_up + delta_down) / 2, is 0.005 ± 0.056. The prior then decides how the
    movers' jump is split between gap and shift, which the sensitivity check catches.
  - Reading: the bias is evidence that movers' carry-over is miscalibrated, but it can only
    be fixed with information that pins the tier gap independently: cross-tier matches
    (domestic cups, already loaded) or Q_league (§10.1). The shift code stays in the model
    and harness, off by default, for that later test.
- Failing: keep the unchanged carry-over and record the bias as known until Q_league.
- Reports gain promoted / relegated segments so this stays visible for every later model.

## Tasks

### 1. Data for Layer 2 (D8 follow-through)
- [x] `team_match_stat` table (migration 0006): per match x team, xG, shots, shots on target,
      corners, cards, possession, from the stored R2 detail payloads (0 API requests).
      Temporal contract: usable from kickoff + 3h, like results; provider revisions are
      versioned, not overwritten. Loaded 2026-11-05 by `adatta stats-load`: 82,336 rows for
      41,168 matches (the other 8,308 finished matches, mostly cups, have no statistics
      block). New matches get detail and stats from the daily `detail` capture job.
- [x] xG gating by the capability table per league-season (available from 2022/23 only for
      the Top-5, 2023 for the Championship; other second tiers mostly absent): `harness.load_xg`.
- [x] Manager data (D12), measured 2026-11-07 from the stored detail payloads, 0 API requests,
      so the `/coachs` probe was not needed. Before looking, adequate meant: a coach id on at
      least 98% of team-matches in the 10 bundle leagues, about 0.5 to 1.5 changes per
      team-season, and few spurious flips. Result: **adequate.** 79,002 of 79,306 regular-season
      team-matches 2016–2026 (99.6%) have `lineups.coach.id`; the lowest league-season is
      Segunda 2018 at 94.6%, and the gaps are whole matches without lineups. 2,214 coach
      changes, 0.7 to 1.2 per team-season (740 at a team's first match of a season, the rest
      in-season); median spell 19 matches; 276 spells of 1–2 matches (caretakers); 23 A-B-A
      interruptions of 3 matches or fewer. A change is known from the new coach's first
      lineup (about an hour before kickoff), so in training it is observable; a change after a
      refit's as-of is unknown for its targets. `/coachs` stays a fallback for appointment
      dates. Next: a `manager_change` flag per team-step from these lineups (no new table
      needed until a coach table is wanted), then the widening component.
- [x] Migration: allow `model_run.status` values `challenger` and `rejected` (§14.6), in 0006.

### 2. Model v1: Layers 1–2 on goals (PyMC)

First timing (2026-11-05, Docker, 4 cores): England bundle as of 2023-08-07, 2,808
matches, 51 teams, 158 weekly steps: 878 s for 4 x 1,000 draws, but 57 divergences, R-hat
1.02 and ESS 118 on sigma_walk / sigma_season. Sampling needs fixing before the gate.
After two fixes (zero-sum innovations over teams; the season reset expressed as
`reset_weeks` of extra drift, LogNormal(log 16, 0.5), with target_accept 0.95): 783 s,
0 divergences, hyperparameter R-hat <= 1.005, ESS >= 1,062, BFMI 0.94–1.01. Still open:
PyMC warns R-hat > 1.01 for some team-level parameters (not yet inspected), and
`reset_weeks` is prior-dominated (posterior 16.3 +/- 7.8 vs prior 16), which the prior-
sensitivity check must report.

- [x] Priors as §5.1: mu_league ~ Normal(log 1.35, 0.3); sigma_attack, sigma_defence ~
      HalfNormal(0.5); sigma_home_adv ~ HalfNormal(0.3).
- [x] Attack and defence as non-centred Gaussian random walks per matchweek, sigma_walk ~
      HalfNormal(0.15) (§5.2). The prior season's final state carries over with inflated
      variance at season transitions (soft reset, §5.3). Promoted and relegated teams carry
      over within the bundle (§10.3).
- [x] Hierarchical home advantage: h_team ~ Normal(h_league, sigma_home_adv). Regular season
      only, so no neutral venues yet (play-offs and cups come later, with the neutral flag).
- [x] Dixon-Coles rho with a weak prior, per bundle (§8.1).
- [x] Draws stored in R2 (§12.1); trace retention per §12.3. Superseded by the
      draw-storage decision of 2026-11-11 (section 7): 400 thinned draws as .npz; full
      traces as netCDF only for gate runs.

### 3. Diagnostics and simulation
- [x] `adatta/model/diagnostics.py`: every check in acceptance item 1, as a report.
- [x] Posterior-predictive score matrices give market probabilities with intervals; the
      full-time matrix is primary and halves are binomial thinning (§8.2), deferred until
      half markets are needed.

### 4. Walk-forward at production cadence

Acceptance test (stated 2026-11-06, before building):
- **Same grid:** for a bundle, seasons and cadence, the 1b runner's (match_id, as_of) pairs
  are exactly the 1a harness's pairs on the same cadence (one shared refit plan).
- **No leakage:** every 1b refit trains only on matches with kickoff + 3h <= as_of
  (asserted per refit and unit-tested); holdout seasons raise `HoldoutLocked`.
- **Resumable:** each refit's prediction draws are cached under (config hash, bundle,
  as_of); a rerun with a warm cache does zero fits (unit-tested with a fake sampler). The
  config hash covers the model code, sampler settings, prior scale, structure and
  `config/evaluation.yml`, so any change refits.
- **Scored like 1a:** the same metrics per match (1X2, OU2.5, BTTS, total CRPS) from the
  posterior-mean score matrix at max_goals 15, plus each refit's R-hat / ESS / divergences.
- **Report:** paired 1b vs 1a comparison per bundle and overall (relative change, 95%
  interval), cold-start matches reported apart, and the dev predictive prior sensitivity
  (x0.5 / x2 vs x1) when those runs exist. Logs print metrics only (public CI).
- **Smoke:** two consecutive England refits run locally end to end in Docker, and a rerun
  hits the cache.
- [x] Harness runs the 1b model as one more model on the same as-of grid. Each refit's draws
      are cached by (bundle, as_of, config hash), so reruns are resumable.
      `adatta/model/backtest.py` (2026-11-06): `harness.refit_plan` is the one grid both
      models use (1a predictions reproduced exactly after the refactor); the cache holds
      the prediction draws only (400 thinned draws of the final-step state, ~0.45 MB per
      refit as .npz; full traces stay a gate/debug artefact). Smoke: two England 2019
      refits, 532 s and 539 s, 0 divergences, ESS >= 926, R-hat 1.011 / 1.012 (recorded per
      refit; the gate threshold is 1.01); the rerun hit the cache (12 s, identical
      predictions). Assembly scores 1a on the same plan, flags any grid mismatch, writes
      paired comparisons, refit diagnostics and the dev predictive prior sensitivity, and
      can record `model_run` rows.
- [x] `backtest.yml` workflow (D9): manual dispatch, matrix of bundle x season, each job
      resumable from cached draws in R2, results written to Neon; a final job assembles the
      report. Built 2026-11-06, not yet dispatched. Parts and full reports go to R2; the
      only artifact is the metrics summary (public repo).

### First dev backtest (2026-11-06)

GitHub Actions run 42210383573: phase1b_strength_open, prior scale 1, all 5 bundles x dev
seasons 2019–2023, 28-day grid, 266 refits (~140 s each on the runners), 26/26 jobs green.
The CI assembly compared 1a on a joint 5-season grid while each 1b part was planned per
season, so up to 4 weeks separated the two models' fits for the same match (grid check
said NO). Fixed (assembly now plans 1a exactly as each part was planned) and re-assembled
locally from the R2 parts: `reports/phase1b/backtest/20261106T124229Z` (grid identical).
The `model_run` row written by the CI run held the uncorrected comparison; it was deleted
on 2026-11-06, with that run's R2 parts and report (the 1,000-draw fits stay cached in R2).

Results, 18,591 warm matches, 1b vs 1a (negative = 1b better):
- **1X2: no gain.** Log loss +0.03% [−0.05, +0.11], RPS +0.06% [−0.06, +0.17]. Acceptance
  item 2 (1b beats 1a, interval excluding 0) **fails**; the holdout gate needs >= 1.0% (before D18).
  Per bundle: Italy −0.14% (RPS −0.34%, excludes 0), England −0.02%, Germany +0.04%,
  France +0.11%, Spain +0.16% (La Liga +0.32%, interval excludes 0).
- **Totals: better (D15).** OU2.5 log loss −0.34% [−0.55, −0.12], total CRPS −0.41%
  [−0.60, −0.21]; BTTS −0.14% (includes 0).
- **Cold start: better.** 663 matches, 1X2 log loss −1.06% [−1.73, −0.39].
- **Promoted / relegated bias: unchanged** (promoted 1–10 −0.161, relegated 11+ +0.118).
- **Sampling, per refit:** 160 of 266 refits have R-hat > 1.01 (most 1.010–1.014; worst
  1.025, Germany), 22 have ESS < 400 (13 Spain), 4 have divergences (3 Spain). The §14.5
  audit sample would fail on these as things stand.

### Sampling fix: 2,000 draws (2026-11-06)

Run 42220325734 refitted the two worst-mixing bundles (Spain, Germany; 108 refits) at
2,000 draws and 2,000 tuning steps per chain, everything else unchanged:

| | 1,000 draws | 2,000 draws |
|---|---|---|
| refits with R-hat > 1.01 | 70 of 108 | 1 (1.013, Germany) |
| refits with bulk ESS < 400 | 20 (min 239) | 0 (min 604) |
| refits with tail ESS < 400 | 0 | 0 (min 899) |
| refits with divergences | 4 (24 in all) | 1 (2 in all, Spain) |
| median fit time on a runner | 147 s / 231 s | 158 s / 346 s |

The slowest parameter is `sigma_walk` (63 of 108 refits) or a single strength innovation.
Both remaining misses are the 2022-12-26 refit, the first after the winter World Cup break
(six weeks with no league matches mid-season). Production setting is now 2,000 draws
(backtest default, workflow default); the full dev backtest should be rerun at 2,000 for
all bundles before the audit sample, and the World Cup refit looked at (target_accept or a
break-aware step) if it still misses.

### Full dev backtest at 2,000 draws (2026-11-06)

Run 42239760464 (commit 4bb5218), all 5 bundles x 2019–2023, 266 refits, 26/26 jobs green,
grid identical to 1a. Report `reports/phase1b/backtest/20261106T161314Z` (R2), recorded as
`model_run` 3.

- **Sampling: clean.** R-hat > 1.01 in 2 of 266 refits (Germany 2022-12-26 1.013, Italy
  2019-12-09 1.011), bulk ESS < 400 in 0, divergences in 2 (Spain 2022-12-26: 2, Italy
  2019-08-19: 1). Was 160 / 22 / 4 at 1,000 draws. The World Cup refit (2022-12-26) is
  marginal but no longer systematic; not worth a special case.
- **Scores: unchanged from 1,000 draws** (all within 0.02 points), so the earlier
  conclusions stand, now on clean sampling:
  1X2 log loss +0.03% [−0.05, +0.11], RPS +0.06% [−0.05, +0.18] (no gain; acceptance
  item 2 still fails); OU2.5 log loss −0.35% [−0.56, −0.13], total CRPS −0.41%
  [−0.61, −0.22]; cold start 1X2 log loss −1.18% [−1.84, −0.52]; La Liga/Spain +0.12%
  [−0.04, +0.28]; promoted/relegated bias unchanged.
- **Reading:** a weekly random walk on strength adds nothing over a static fit with a
  365-day half-life on 1X2 at a 28-day refit cadence. The gains are in totals (D15
  openness) and cold start (hierarchical shrinkage). Task 5 components (AR(1) form, xG
  auxiliary likelihood) are where a 1X2 gain would have to come from.

### 5. Components, each added only if it earns its place on dev
- [x] AR(1) short-term form, phi in (0, 1) (§5.2). **Closed as failed 2026-11-07 (run
      42267331196); the code stays off by default.**

#### AR(1) form: design and acceptance test (stated 2026-11-06, before building)

Design (`form=True`, strength_open only; off by default, so the reference model is
unchanged byte for byte):
- Per team, a weekly zero-sum AR(1) on the strength axis, m_t = phi m_{t-1} + sigma_form
  e_t, started at its stationary sd sigma_form / sqrt(1 - phi^2); added to strength, so
  attack and defence each move by m / sqrt 2 (form is about results, not openness). No
  season reset: the summer's ~13 empty weeks decay it by phi^13.
- Priors (§5.2 only fixes phi in (0, 1)): logit(phi) ~ Normal(logit 0.8, 0.75 k), i.e. a
  half-life of ~3 weeks with wide support; sigma_form ~ HalfNormal(0.1 k).
- Prediction for a match h weeks after the last training step uses phi^h m_last, so form
  fades over the 0–4 week horizon of a 28-day refit (reported by horizon week).
- Known risk: a random walk plus an AR(1) on the same axis are only weakly separable (they
  differ only in how fast shocks fade); sigma_form may collapse towards 0 or trade off
  against sigma_walk.

Acceptance test, dev only, 28-day grid, against `phase1b_strength_open` at 2,000 draws
(run 42239760464, same grid):
1. **Gate (§14.5)** on England as of 2023-08-07: every gating check passes, with phi and
   sigma_form added to the prior-sensitivity headline (posterior means move < 1 sd at x0.5
   and x2).
2. **Mixing on dev:** no more refits over R-hat 1.01 / under ESS 400 / with divergences
   than the reference (2 / 0 / 2 of 266), give or take 2.
3. **Accuracy:** 1X2 log loss improves vs the reference, paired 95% interval excluding 0;
   RPS not worse; OU2.5 log loss and total CRPS not worse than 0.1% relative; no bundle
   worse than 0.3% on 1X2 log loss.
4. **Sense:** posterior phi and sigma_form reported per bundle; a gain should be largest at
   horizon week 1 and fade by week 4.
- Failing: record it as failed and keep the code off by default, as for D16.

Result (2026-11-07, run 42267331196, commit dd32735, report `backtest/reports/20261106T233957Z`
in R2): **failed; the code stays off by default.** 255 of 266 refits and 17,795 of 18,591
warm matches: `refit (spain, 2021)` failed after 255 minutes with no log kept, so its 796
matches are missing and were not rerun. 10 of its 11 refits are cached, and adding them could
not change the verdict, because item 2 fails on the refits already counted.
- Item 1, gate: not run; it was only worth running after a gain.
- Item 2, mixing: **fails.** R-hat over 1.01 in 19 of 255 refits against 2 of 266 (worst
  1.018; Germany 8), ESS under 400 in 0, divergences in 1.
- Item 3, accuracy: **fails.** 1X2 log loss -0.02% [-0.04%, +0.00%] (exactly -0.0175%
  [-0.0361%, +0.0011%]), so the interval includes 0. RPS -0.03% [-0.06%, -0.00%]; OU2.5 +0.01%
  and CRPS -0.00%, both inside 0.1%. No bundle is worse than 0.3%: England -0.05% [-0.09%,
  -0.02%], France -0.03%, Germany -0.04%, Spain +0.00%, Italy +0.04% [+0.01%, +0.06%].
- Item 4, sense: **no sign of form.** Horizon weeks 0 to 3 give -0.03%, -0.01%, -0.02%, -0.01%,
  all intervals including 0, with no peak at week 1 and no fade. Posterior phi is close to its
  prior: means 0.76 to 0.78 with 94% intervals of about [0.47, 0.94] against a prior of about
  [0.49, 0.94], so the data barely inform it. sigma_form is not kept in the slim draws;
  implied from sd(form_last) sqrt(1 - phi^2) it is 0.017 (Spain) to 0.045 (Germany), with
  intervals reaching 0.001, which is the collapse named as a risk above. The spread of
  teams' posterior mean form is worth 0.2% to 0.7% on a scoring rate.
- Reading the report: with a challenger incomplete, the `base` column of `compare` still
  averages every base match, so it does not match the paired n. `rel` and its interval use the
  paired differences; only their denominator is that wider mean, which changes nothing here.
- [x] xG auxiliary likelihood where `has_xg` holds (joint goals + xG likelihood).

#### xG auxiliary likelihood: design and acceptance test (stated 2026-11-07, before building)

Design (`xg=True`, strength_open; off by default; §5.2 allows a joint likelihood or a two-stage
prior, and the joint one is taken because it needs no second model):
- Each team-match with xG adds xG ~ Gamma(mean = lambda * exp(xg_bias[league]), shape =
  xg_shape), on the same lambda as the goals, so it informs strength and openness directly.
  xG never enters prediction: `attack_last` and `defence_last` are read as before.
- Priors: xg_shape ~ LogNormal(log 4, 0.5 k), i.e. a per-match CV of ~0.5; xg_bias ~ Normal(0,
  0.1 k). Values under 0.01 are floored at 0.01 (a Gamma has no mass at 0).
- Gate: a match counts only if its league-season has `has_xg` available or partial and both
  teams have xG; otherwise goals alone, and a window with no xG is exactly the goals model
  (principle 8). xG is usable from kickoff + 3h, like the result.
- Known risks: goals and xG are treated as independent given lambda though they come from the
  same chances, so the posterior may be overconfident (xg_shape absorbs only part of this).
  xG was fetched in 2026, so a later provider revision cannot be ruled out; it is a value of
  the same match, not a future result.

Coverage on dev (audited 2026-11-07): only the five top flights from about mid-January 2023,
plus all of 2023/24 for them and the Championship. No second tier other than the Championship
has any, and nothing before 2022/23. So xG can only affect about 1 in 6 dev matches, and the
all-dev figures would dilute any effect.

Acceptance test, dev only, 28-day grid, seasons 2022 and 2023 only (earlier seasons cannot
change), against `phase1b_strength_open` at 2,000 draws (run 42239760464, same grid).
"Informed" means warm matches in a league with at least 50 xG matches in that refit's
training window; everything else in those seasons is "control":
1. **Gate (§14.5)** on England as of 2023-08-07: every gating check passes, with xg_shape and
   xg_bias added to the prior-sensitivity headline; run only if item 3 passes.
2. **Mixing:** no more refits over R-hat 1.01 / under ESS 400 / with divergences than the
   reference has on the same refits, give or take 2.
3. **Accuracy, informed matches:** 1X2 log loss improves, paired 95% interval excluding 0; RPS
   not worse; OU2.5 log loss and total CRPS not worse than 0.1% relative; no bundle worse than
   0.3% on 1X2 log loss.
4. **Control:** 1X2 log loss on control matches within 0.1% of the reference, since only
   indirect effects should reach them.
5. **Sense:** posterior xg_shape and xg_bias reported per bundle; xg_bias near 0 (|mean| under
   0.1); the gain should be larger early in a season than late, as §5.2 predicts.
- Failing: record it as failed and keep the code off by default, as for D16.
- A pass means xG earns its place where it exists. It does not by itself reach the Phase 1b
  gate on 1X2 against Phase 1a; that gate (D18) is judged on all its segments.

Result (2026-11-07, run 42348756027, commit b778c00, report `backtest/reports/20261107T075827Z`
in R2, `model_run` 5): **passed on every item; xG earns its place where it exists.** All 10
jobs succeeded, 110 refits each for xG and the reference, none from the cache.
- Item 1, gate: **passes**, 20 of 20 gating checks, England as of 2023-08-07 at 4 x 2,000
  draws (`reports/phase1b/gate/20261107T090019Z_england_20230807_strength_open_xg`): R-hat
  1.004, ESS bulk 961, 0 divergences, every PPC and identifiability check. Prior sensitivity
  moves no posterior mean by 1 sd; the worst is xg_bias, 0.72 sd at x0.5 and 0.54 at x2. The
  4-week predictive proxy warns at x0.5 (+0.25%, non-blocking, as for D15). The x2 fit was
  rerun with `--reuse` after the first attempt ran out of container memory; the x1 and x0.5
  fits are from that attempt, on commit b778c00, which has the same model code.
- Item 2, mixing: **passes.** R-hat over 1.01 / ESS under 400 / with divergences in 1 / 0 / 1
  of 110 refits, the same as the reference on the same refits.
- Item 3, accuracy on 2,840 informed matches: **passes.** 1X2 log loss -0.60% [-1.00%,
  -0.20%]; RPS -1.02% [-1.68%, -0.37%]; OU2.5 -0.04%; CRPS -0.15%. No bundle is worse than
  0.3%: Germany -1.50% [-2.67%, -0.32%], Italy -0.63% [-1.22%, -0.03%], England -0.63% (Premier
  League -0.21%, Championship -1.06%), Spain -0.42%, France +0.13% [-1.06%, +1.32%].
- Item 4, control (4,664 matches): **passes**, +0.03% [-0.04%, +0.10%]. Refits with no xG in
  the window give the reference's predictions to machine precision (2,012 matches, largest
  difference 1e-16), so the comparison isolates xG.
- Item 5, sense: **passes, except one weak point.** xg_shape is 3.3 to 3.8 per bundle (prior
  centre 4), and xg_bias is within 0.1 everywhere: Premier League +0.08, Serie A -0.09, the
  rest under 0.06. The gain early in a season is only slightly larger than late (2023/24:
  -0.82% in weeks 0 to 12, -0.71% after), and the two can't be told apart.
- Limits: most of the gain is in 2023/24 (-0.74% [-1.22%, -0.27%]); the 638 informed matches
  of 2022/23 show -0.10% [-0.80%, +0.59%]. On all 2022–23 dev matches, 1b with xG vs Phase 1a
  is -0.17% [-0.37%, +0.04%], so it does not yet beat 1a with an interval excluding 0.
- Turned on in the production configuration (2026-11-07): `RunSpec.xg` defaults to true, so
  the 1b model is `phase1b_strength_open_xg`; the backtest's `xg` input defaults to true, and
  `--no-xg` gives the goals-only model for comparisons.
- [x] Manager-change widening of sigma_walk for a fixed post-change window (if D12 allows).
      **Closed as failed 2026-11-07 (run 42367775370); the code stays off by default.**

#### Manager-change widening: design and acceptance test (stated 2026-11-07, before building)

Design (`manager=True`, strength_open; off by default; §5.2 "regime changes"):
- Data: the coach in each team's lineup (`match_coach`, from the stored detail payloads, D12).
  A change is a team's match whose coach differs from its previous known coach, using only
  matches observable at the as-of (training matches, kickoff + 3h); a coach missing from a
  lineup carries the previous one. A team's first known coach is not a change.
- Model: for the 6 weekly steps from a change (the window, fixed here), the team's strength
  innovation sd is multiplied by sqrt(1 + change_weeks / 6), so a change adds change_weeks
  weeks' worth of drift spread over 6 weeks. Innovations are re-centred over teams so the
  walk stays zero-sum. Prior change_weeks ~ LogNormal(log 8, 0.75 k). Openness is unchanged,
  and so is prediction (it reads the last state). Caretaker spells count as changes.
- No coach data for a window means the model is unchanged (principle 8).

Acceptance test, dev only, 28-day grid, all five dev seasons, against the production model
`phase1b_strength_open_xg` on the same grid (run 42359964241). "Recent change" means a warm
target where either team's last training step is inside a change window (a change in the 6
weeks before the as-of); "other" is the rest:
1. **Gate (§14.5)** on England as of 2023-08-07, with change_weeks in the prior-sensitivity
   headline; run only if item 3 passes.
2. **Mixing:** no more refits over R-hat 1.01 / under ESS 400 / with divergences than the
   reference on the same refits, give or take 2.
3. **Accuracy:** on recent-change targets, 1X2 log loss improves with the paired 95% interval
   excluding 0. On all warm targets: 1X2 log loss and RPS not worse; OU2.5 log loss and total
   CRPS not worse than 0.1%; no bundle worse than 0.3% on 1X2 log loss.
4. **Other targets:** 1X2 log loss within 0.1% of the reference.
5. **Sense:** change_weeks reported per bundle; its posterior should move away from the prior
   (a median under 1 week would mean no widening is wanted).
- Failing: record it as failed and keep the code off by default, as for D16.

Result (2026-11-07, run 42367775370, commit 57eff38, report `backtest/reports/20261107T131824Z`
in R2): **failed; the code stays off by default.** All 266 refits and 18,591 warm matches,
paired with the reference run 42359964241.
- Item 1, gate: not run; item 3 fails.
- Item 2, mixing: **passes.** R-hat over 1.01 in 1 refit against 3 for the reference (worst
  1.013 for both), ESS under 400 in 0 against 0, divergences in 1 against 2.
- Item 3, accuracy: **fails on its main condition.** On the 3,264 recent-change targets, 1X2
  log loss is -0.00% [-0.07%, +0.06%] and RPS -0.02% [-0.12%, +0.08%], so there is no gain. The
  other conditions hold: on all warm targets 1X2 log loss is -0.01% [-0.03%, +0.02%], RPS -0.02%,
  OU2.5 +0.01% and CRPS +0.02% [+0.00%, +0.03%]. On 1X2 log loss every bundle is within 0.3%
  (England -0.04%, France -0.02%, Germany +0.03%, Italy -0.03%, Spain +0.03%).
- Item 4, other targets: passes. 1X2 log loss on the 15,327 other targets is -0.01%
  [-0.03%, +0.02%].
- Item 5, sense: **the data do not inform change_weeks.** In every bundle the posterior stays
  on its prior: the median of refit medians is 7.3 to 9.7 weeks against a prior median of 8,
  and the posterior sd of log change_weeks is 0.92 to 0.98 of the prior's. With about one
  change per team-season and a window of a few matches, the results carry too little
  information to fit it, so any widening is set by the prior.
- Against Phase 1a the combined model is unchanged from the reference: 1X2 -0.06%
  [-0.17%, +0.04%].

### 6. Promotion

Final dev run (2026-11-08, run 42385535603 attempt 2, commit 57eff38, 7-day cadence per D14,
report `backtest/reports/20261107T233754Z` in R2), production model `phase1b_strength_open_xg`:
928 refits; R-hat over 1.01 in 6, ESS under 400 in 0, divergences in 5 (worst R-hat 1.014).
Attempt 1 lost every refit job to runner shutdowns about two-thirds of the way through (about
36 refits per job, likely memory, since nothing is freed between refits); the rerun resumed
from the R2 cache.
- **Acceptance item 2 as written fails.** Over all 18,682 warm dev matches, 1X2 log loss is
  -0.07% [-0.18%, +0.03%] and RPS -0.12% [-0.28%, +0.03%]; England -0.18% [-0.44%, +0.08%]
  and -0.25% [-0.64%, +0.15%]. OU2.5 is -0.37% and CRPS -0.47%, both excluding 0.
- The gain is all in xG coverage. xG-informed matches show 1X2 -0.67% [-1.11%, -0.22%] and
  RPS -1.15% [-1.87%, -0.43%] (n 2,935). The rest show +0.03% [-0.06%, +0.13%] (n 15,747).
  By season, 1X2 log loss is +0.10%, +0.09%, -0.12%, -0.01% for 2019 to 2022 (all intervals
  include 0) and -0.42% [-0.75%, -0.09%] for 2023, with RPS -0.75% [-1.28%, -0.22%].
- `has_xg` coverage (capability table, metadata only): available for the five top flights and
  the Championship from 2023 onwards, including both holdout seasons; second tiers and
  cups are absent or partial. So 2023/24 is the only dev season whose xG coverage matches
  the holdout's, and 2019 to 2022 measure the goals-only model.
- D19 (2026-11-08): item 2 is judged on 2023/24. Overall it passes (above). England alone in
  2023/24 is 1X2 -0.55% [-1.51%, +0.40%] and RPS -0.79% [-2.30%, +0.73%] (n 910), so the
  England intervals include 0. The project owner ruled that a gain in the right direction
  is enough for England (D19). **Item 2 passes under D19.**

Audit sample for acceptance item 1 (fixed 2026-11-08, before any audit gate ran):
- One fit per bundle per dev season, 25 in all, each on the first weekly refit of the shared
  plan on or after 1 January of the season (`gate.py --season`; mid-season, one rule, no
  choosing). Dates: 2020-01-06, 2021-01-04, 2022-01-03, 2023-01-02, 2024-01-01 for every
  bundle except Germany 2020-01-13 / 2023-01-16 / 2024-01-08 and France 2024-01-08 (winter
  breaks: no targets that week).
- Production configuration: strength_open + xG, 4 chains x 2,000 draws, 2,000 tuning, seed
  20261105, run by `.github/workflows/gate.yml` (one job each). Every gating check of
  item 1 must pass in all 25: R-hat, bulk and tail ESS, 0 divergences, PPC per league,
  identifiability, parameter prior sensitivity x0.5 / x2, truncation, reproducibility.
- Predictive prior sensitivity on the dev walk-forward: backtests at prior scale 0.5 and 2
  (28-day grid, all five seasons) paired with the scale-1 reference run 42359964241; dev
  1X2 log loss must move < 0.2% relative for each.
- A failure is reported as it stands, not tuned away on this sample; any fix (for example a
  higher target_accept) is recorded and the whole sample rerun.

Audit attempt 1 (2026-11-08, run 42452857162, commit 67b0681): **3 of 25 pass** (England
2022, 2023, 2024). Sampling is clean everywhere: worst R-hat 1.007, min bulk ESS 696, min
tail ESS 1015, 0 divergences, identifiability and truncation pass in all 25, reproducible.
The failures:
- **PPC draw rate**, in 21 fits, always with more observed draws than the PPC (quantiles
  0.96 to 1.00): for example Bundesliga 0.240 to 0.245 against 0.211 to 0.215, Serie B 0.31
  against 0.26. Cause, at least in part, a defect in the check: the fitted likelihood adds
  the Dixon-Coles tau as a `pm.Potential`, and PyMC's posterior predictive ignores
  Potentials (it warns so), so the PPC simulated independent Poisson scores, not the fitted
  model. Rho is negative in every fit (down to -0.14, Germany), which raises 0-0 and 1-1;
  at rho -0.13 that is worth about +0.03 on the draw rate, the size of the Bundesliga gap.
- **PPC total dispersion**, in 11 fits, observed under-dispersed (0.93 to 0.96 against a PPC
  median of 1.02 to 1.08; quantiles 0.005 to 0.04), mostly top flights; plus Ligue 2 over
  (1.11, quantile 0.97). The tau omission touches this too.
- **Prior sensitivity x2**, in 5 fits (France 2020, 2021, 2023; Germany 2020, 2024):
  `reset_weeks` moves 1.01 to 1.51 posterior sds. It is prior-dominated (posterior 13 to 20
  weeks with sd 6 to 11 against a prior median of 16), as flagged when it was introduced.
- Fix to the check (not the model): the gate's PPC now recomputes each match's rates from
  1,000 thinned posterior draws and draws scores with the Dixon-Coles tau
  (`diagnostics.dixon_coles_sample`, unit-tested against the exact score probabilities).
  The whole sample is rerun with it; `team_strength.py` is unchanged, so backtest caches
  stay valid. Smoke (Germany as of 2021-01-04, 2 x 300 draws, rho -0.14): Bundesliga draw
  rate observed 0.245, old PPC 0.214, new 0.244; 2. Bundesliga 0.294, old 0.236, new 0.268,
  so a second-tier gap remains. Total dispersion is unchanged by the fix (Bundesliga
  observed 0.926 against 1.040 old, 1.054 new), so that failure is the model's.

Audit attempt 2 (2026-11-08, run 42456268735, commit defd112, PPC with tau): **5 of 25 pass**
(England 2022, 2023, 2024; France 2024; Spain 2021). Sampling unchanged and clean. What
fails now is the model:
- **Total dispersion, 22 checks in 18 fits**, all but two on the low side: observed goal
  totals vary less than Poisson (dispersion 0.926 to 0.985 in top flights and some second
  tiers) while the model's PPC median is 1.02 to 1.08 (quantiles 0.003 to 0.048). Any
  Poisson-family model, Dixon-Coles included, puts this at 1 or above, because varying rates
  only add variance; the spec's own likelihood (§8.1) cannot pass this check where goals are
  under-dispersed. Ligue 2 (2021, 2022) fails on the high side (1.11 against 1.02).
- **Draw rate, 6 checks**, second tiers only (Serie B 4, 2. Bundesliga 1, Ligue 2 1):
  observed 0.296 to 0.329 against PPC 0.268 to 0.285. One rho per bundle is set mostly by
  the top flight; second tiers draw more.
- **Prior sensitivity x2, 5 fits** (France 2020, 2021, 2023; Germany 2020, 2024):
  `reset_weeks` moves 1.01 to 1.51 posterior sds; it is not identified by the data.
- Decided (2026-11-08): D20, total dispersion becomes a warning; D21, one rho per league and
  reset_weeks fixed at 16. Backtest refits now free memory after each fit (gc and JAX caches)
  so 7-day jobs survive. Because the model changed, the order from here is: the final dev
  backtest at the 7-day cadence (item 2 under D19, rechecked), the audit sample (attempt 3),
  then the x0.5 / x2 sensitivity backtests, then the holdout.
  Smoke (Italy as of 2021-01-04, 2 x 300 draws, container): rho Serie A -0.087 +/- 0.036,
  Serie B -0.132 +/- 0.034; Serie B draw rate observed 0.309 against PPC 0.289 (quantile
  0.885, was 0.952 with one rho); Serie A 0.252 against 0.247. Scoring uses each league's
  rho (mean p_draw over the next 4 weeks: Serie A 0.243, Serie B 0.291). Container model
  tests pass.

Final dev run, D20/D21 model (2026-11-08, run 42461215335, commit 2e2b80f, 7-day cadence,
report `backtest/reports/20261108T162632Z` in R2): 928 refits, all fresh (the model change
invalidated the cache); R-hat over 1.01 in 14, ESS under 400 in 0, divergences in 2 (worst
R-hat 1.014; the old model's run had 6 / 0 / 5, same worst). No job hit a runner shutdown,
so the memory release works. Two jobs (Germany 2022, France 2019) failed at setup on a
GitHub 504 downloading uv and were rerun unchanged.
- All 18,682 warm dev matches: 1X2 log loss -0.06% [-0.17%, +0.04%], RPS -0.12% [-0.27%,
  +0.03%]; OU2.5 -0.36% and CRPS -0.46%, both excluding 0. Essentially the old model's
  figures.
- By season, 1X2 log loss +0.11%, +0.10%, -0.12%, -0.00% for 2019 to 2022 (all include 0).
  xG-informed -0.63% [-1.08%, -0.18%], RPS -1.14% [-1.85%, -0.42%] (n 2,935); not
  informed +0.04% [-0.05%, +0.13%].
- **Item 2 under D19 still passes.** 2023/24: 1X2 log loss -0.39% [-0.72%, -0.06%], RPS
  -0.71% [-1.24%, -0.18%] (n 3,734). England 2023/24 -0.54% [-1.48%, +0.40%] and RPS
  -0.77% [-2.27%, +0.73%] (n 910), in the right direction as D19 requires. By bundle in
  2023/24: Germany -1.40% [-2.29%, -0.50%], Spain -0.27%, France -0.13%, Italy +0.20%
  [-0.32%, +0.72%] (log loss; Italy's RPS is -0.19%).

Audit attempt 3 (2026-11-08, run 42503977432, commit 2e2b80f, D20/D21 model): **20 of 25
pass.** Sampling is clean in all 25 (worst R-hat 1.008, min bulk ESS 693, 0 divergences);
identifiability, truncation, reproducibility and parameter prior sensitivity pass everywhere
(worst move 0.63 posterior sd, England 2024; reset_weeks no longer sampled). Total dispersion
is outside the band in 20 checks, warning only under D20.
- **The only blocking failure: second-tier draw rate, 5 fits**, all on the high side:
  Championship 2021 (observed 0.280 against a PPC median of 0.257, quantile 0.958),
  2. Bundesliga 2020 and 2021 (0.296 / 0.260, q 0.973; 0.294 / 0.263, q 0.955), Serie B 2020
  and 2023 (0.329 / 0.297, q 0.979; 0.313 / 0.284, q 0.952). Top-flight draw rates pass in all
  25 (quantiles 0.13 to 0.91).
- It is systematic, not chance: 24 of the 25 second-tier draw quantiles are above 0.4, median
  about 0.84. Rho per league helped (Serie B 2021 went from q 0.952 to 0.88) but does not
  close it, and no league's rho sits at the -0.2 bound (lowest -0.154). Dixon-Coles tau only
  moves 0-0, 1-1, 1-0 and 0-1, so it cannot add 2-2s and higher draws.
- Out of sample it is small. Mean predicted p_draw against observed draw rate over the 7-day
  dev backtest (warm matches): Serie B 0.289 against 0.316 (z +2.5), the only league outside
  2 se; Ligue 2 +0.017, Segunda +0.016, Serie A +0.017 (z 1.6 to 1.8); 2. Bundesliga +0.008,
  Championship +0.005. Phase 1a has the same Serie B gap (0.291 against 0.316, z +2.3); 1b's
  p_draw runs about 0.005 below 1a's in most leagues.
- Decided (2026-11-08): D22, a per-league draw-inflation term. Acceptance test, stated before
  building (the gates of item 1 and item 2 are unchanged; these are the extra conditions):
  1. Audit sample (the same 25 fits, same rule and seed): every blocking check passes,
     draw rate included; kappa is a headline parameter, so its x0.5 / x2 prior sensitivity
     must move it < 1 posterior sd; no posterior correlation between a league's rho and
     kappa beyond 0.9 (identifiability), reported per fit.
  2. 7-day dev backtest: item 2 under D19 still passes (2023/24 1X2 log loss and RPS
     intervals exclude 0; England in the right direction), and out-of-sample draw
     calibration improves: no league's mean p_draw more than 2 se from its observed draw
     rate (Serie B is z +2.5 now).
  3. Then the x0.5 / x2 sensitivity backtests, then the holdout, as before.
  Order: smoke, the 7-day dev backtest, audit attempt 4, the sensitivity backtests.
  The gate now also reports corr(rho, kappa) per league as a blocking identifiability check.
  Smoke (Italy as of 2022-03-07, not an audit date; 2 x 300 draws, container, 0 divergences):
  kappa Serie A 0.053 +/- 0.086, Serie B 0.274 +/- 0.098; rho Serie A -0.085, Serie B 0.000
  (was about -0.1 to -0.15 without kappa); corr(rho, kappa) 0.63 and 0.73. Draw-rate PPC:
  Serie B observed 0.312 against 0.307 (quantile 0.59), Serie A 0.248 against 0.247 (0.52).
  Mean p_draw over the next 4 weeks: Serie A 0.241, Serie B 0.301. Container model tests pass.

Final dev run, D22 model (2026-11-09, run 42530225909, commit fa9b21e, 7-day cadence, report
`backtest/reports/20261109T102214Z` in R2): 928 refits; R-hat over 1.01 in 9, ESS under 400 in
0, divergences in 2 (worst R-hat 1.019). Refits are about 1.6x slower than D21 (median over
the 12 jobs that finished in both runs; the draw mass is a 16-term sum per match), so 8 jobs
hit GitHub's 6-hour job limit and were rerun from the R2 cache. A refit is still about 10
minutes per bundle, well inside the §12.3 wall-clock budget (30 to 60 minutes per league).
- **Acceptance condition 2 of D22 passes.** Item 2 under D19: 2023/24 1X2 log loss -0.47%
  [-0.81%, -0.13%], RPS -0.74% [-1.28%, -0.21%] (n 3,734); England 2023/24 -0.52% [-1.47%,
  +0.43%] and RPS -0.77% [-2.28%, +0.74%], right direction. Draw calibration: every
  league's mean p_draw is within 1.1 se of its observed draw rate (Serie B 0.311 against
  0.316, z +0.4, was +2.5; Serie A +1.1, was +1.8; the rest within 0.7).
- All 18,682 warm dev matches: 1X2 log loss -0.09% [-0.20%, +0.02%] (was -0.06%), RPS
  -0.12% [-0.28%, +0.03%]; OU2.5 -0.36% and CRPS -0.44%, both excluding 0. Italy improves
  most: -0.20% [-0.41%, +0.01%], RPS -0.31% [-0.58%, -0.04%] (was -0.06% / -0.23%). By
  season 2019 to 2022: +0.10%, +0.05%, -0.10%, -0.02%, all including 0. xG-informed -0.67%
  [-1.12%, -0.22%]; not informed +0.01%.

Audit attempt 4 (2026-11-09, run 42601918654, commit 89e2bdd, D22 model): **24 of 25 pass.**
Sampling is clean in all 25 (worst R-hat 1.006, min bulk ESS 694, 0 divergences);
identifiability, truncation and reproducibility pass everywhere. corr(rho, kappa) is 0.44 to
0.79 (limit 0.9). The draw-rate PPC now passes in all 50 league checks, quantiles 0.44 to
0.62 (attempt 3: second tiers up to 0.98). Total dispersion is outside the band in 23 checks,
warning only under D20.
- **The only blocking failure: prior sensitivity x0.5 in Italy 2023**, kappa[Serie B] moves
  1.015 posterior sd (limit 1.0; posterior 0.289 +/- 0.096).
- It is systematic, not a one-off: kappa is the worst-moving parameter at x0.5 in 21 of 25
  fits, and 5 fits are at 0.90 or above (Germany 2020 0.97, France 2022 0.96, Italy 2020 and
  2024 0.90). The Normal(0, 0.25) prior is tight against second-tier kappas of 0.2 to 0.3
  (posterior sd about 0.1), so halving it pulls them back by about one posterior sd.
- Decided (2026-11-09): D23, kappa ~ Normal(0, 0.5). The D22 acceptance test is unchanged
  and applies to the widened prior: the 7-day dev backtest (item 2 under D19, draw
  calibration within 2 se per league) and audit attempt 5 (every blocking check in all 25).

Audit attempt 5 (2026-11-09, run 42619784416, commit 1c43a39, D23 model): **25 of 25 pass.**
Sampling is clean in all 25 (worst R-hat 1.006, min bulk ESS 785, 0 divergences);
identifiability, truncation and reproducibility pass everywhere. The draw-rate PPC passes in
all 50 league checks, quantiles 0.47 to 0.56. corr(rho, kappa) is 0.46 to 0.80 (limit 0.9).
Prior sensitivity: the worst move at x0.5 is now 0.65 posterior sd (xg_bias in England 2023;
attempt 4: kappa[Serie B] 1.015), and kappa is no longer the worst-moving parameter in any of
the top five fits. Non-blocking warnings: 25 (total dispersion, warning only under D20).
- [x] Inference gate passes (acceptance item 1): audit attempt 5, all 25 fits.

Final dev run, D23 model (2026-11-10, run 42619779486, commit 1c43a39, 7-day cadence, report
`backtest/reports/20261110T003219Z` in R2): 928 refits; R-hat over 1.01 in 7, ESS under 400 in
0, divergences in 2 (worst R-hat 1.014). 4 jobs hit the 6-hour limit and were rerun from the
R2 cache. **The D22 acceptance test passes under D23** (with audit attempt 5 above).
- Item 2 under D19: 2023/24 1X2 log loss -0.48% [-0.82%, -0.14%], RPS -0.75% [-1.29%,
  -0.22%] (n 3,734); England 2023/24 -0.53% [-1.48%, +0.42%], right direction. Germany
  2023/24 -1.33% [-2.23%, -0.42%]; no bundle is worse in 2023/24.
- Draw calibration: every league's mean p_draw is within 1.0 se of its observed draw rate
  (Serie A +1.0, Serie B +0.2; the baseline is at +2.3 for Serie B).
- All 18,682 warm dev matches: 1X2 log loss -0.09% [-0.20%, +0.01%], RPS -0.13% [-0.29%,
  +0.02%]. By season 2019 to 2022: +0.12%, +0.05%, -0.11%, -0.05%, all including 0. By
  bundle, all-season: France +0.01% and Spain +0.02% are the only ones above 0, both well
  inside 1.0%. xG-informed -0.68% [-1.13%, -0.23%]; not informed +0.01%.
Prior sensitivity backtests (§14.5 predictive part: dev 1X2 log loss moves < 0.2% relative
vs the scale-1 run 42619779486, 7-day cadence, same model code):
- **x0.5: pass** (2026-11-10, run 42762332765, report `backtest/reports/20261110T161539Z`;
  grid identical to 1a). 1X2 log loss +0.009% (n 18,682); RPS +0.02%, OU2.5 -0.02%, CRPS
  -0.02%. 928 refits: R-hat over 1.01 in 9, ESS under 400 in 0, divergences in 1 (worst
  1.014). 4 jobs hit the 6-hour limit and were rerun from the cache. (The x2 run was first
  dispatched alongside it and cancelled: two runs fill the 20-job limit and delayed capture
  by about 20 minutes on 2026-11-10 05:37 to 05:57.)
- **x2: pass** (2026-11-11, run 42853606964, report `backtest/reports/20261111T031759Z`;
  grid identical to 1a). 1X2 log loss +0.012% (n 18,682); every other metric within
  +0.02%. 928 refits: R-hat over 1.01 in 7, ESS under 400 in 0, divergences in 0 (worst
  1.014). Timed-out jobs were rerun from the cache.
- **Acceptance item 1 is now complete** (audit attempt 5 plus both sensitivity backtests).
  Next: the locked holdout, opened once, on the owner's go-ahead.

Holdout tooling (stated 2026-11-10, before building; nothing here opens the holdout).
Until now every path refuses the holdout seasons (`HoldoutLocked`). The run that opens it:
- **Gate pinned first (D28):** the segment rule is the point estimate per league on one
  score per market (1X2 log loss, 1X2 RPS, OU2.5 log loss, BTTS log loss, total CRPS), warm
  matches, in `config/evaluation.yml` (`phase1b_gate.segment_metrics`).
- **Opened once:** a holdout run first claims a marker in the store
  (`backtest/holdout/opened.json`: run id, model, commit, time). A different run id is
  refused; the same run id may resume (timed-out jobs rerun from the cache).
- **Only the pre-registered run:** the production spec exactly (`phase1b_strength_open_xg`,
  prior scale 1, 4 x 2000 draws), the weekly cadence (D11), holdout seasons only; anything
  else raises `HoldoutLocked`. Phase 1a is scored on the same grid.
- **Verdict:** `champion` if 1X2 log loss and RPS both improve with the paired 95% interval
  below 0 and no league segment is worse than +1.0% on a gate metric; otherwise `rejected`,
  with every failed condition listed. Recorded in `model_run` (window `holdout`), with
  reliability per 1X2 outcome (acceptance item 4) and refit diagnostics in the report.
- **Acceptance test (unit tests, synthetic data only):** without the marker, or with the
  wrong run id, a non-production spec, dev seasons mixed in or a 28-day cadence, the plan
  raises `HoldoutLocked`; a second run id is refused; the verdict function returns
  `champion` and `rejected` on constructed comparisons, including a single segment at
  +1.01% and one at +0.99%. Existing tests still pass.
- **Built 2026-11-10; acceptance test passes** (`tests/test_holdout.py`, 5 tests; full suite
  131 passed). `adatta/eval/holdout.py` (claim, unlock, verdict, reliability), the key in
  `harness.refit_plan`, and `.github/workflows/holdout.yml` (dispatch with the confirm text:
  claim, then 10 refit jobs (5 bundles x 2 seasons), then assembly with the gate and
  `--record`). Assembly also refuses missing parts or a grid that differs from Phase 1a's.
  Not yet run: it waits for the x0.5 / x2 sensitivity backtests and the owner's go-ahead.
- [x] Holdout opened once and the gate applied; outcome recorded in `model_run` and
      summarised in `reports/phase1b/`. **Champion** (2026-11-11, run 42983498620, code
      f35b32c, report `backtest/reports/20261111T143819Z` in R2; summary
      `reports/phase1b/HOLDOUT.md`). 7,261 warm holdout matches: 1X2 log loss -0.48%
      [-0.76%, -0.20%], RPS -0.75% [-1.19%, -0.32%]; England -1.06% [-1.74%, -0.39%]. All
      50 league x metric segment checks within +1.0% (worst Segunda BTTS log loss +0.70%).
      373 refits, 0 over R-hat 1.01, 0 divergences. Watch item: Spain BTTS log loss +0.53%
      [+0.00%, +1.07%] at bundle level.

### 7. Serving (acceptance item 5; spec §12.1–12.3, §14.8, §15.2)

Design (stated 2026-11-11, before building):
- **Weekly refit** (`.github/workflows/serve.yml`, `adatta/model/live.py`): the champion spec
  (`production_spec`), one job per bundle, as of Monday 00:00 UTC, the same grid as the
  backtest (D11), so live predictions are made exactly as the holdout's were. Scheduled for
  Monday midday so Sunday's results are in; runs one bundle at a time (max-parallel 1), so a
  backtest running alongside still leaves the capture poller a slot. Draws plus the refit's
  team and league index go to R2 under `serving/<config_hash>/<bundle>/<as_of>.npz`; each
  refit gets a `model_run` row (component `phase1b`, window `live`) with its manifest and
  convergence numbers.
- **Inference gates per refit:** R-hat <= 1.01, bulk ESS >= 400, 0 divergences. A refit that
  fails is stored and recorded `failed`, and serving keeps the bundle's last passing refit
  (principle 8); the failure and any refit older than 9 days raise the capture alert.
- **Projection** (`adatta/sim/serve.py`, numpy only, inside the 15-minute capture tick):
  for every regular-season fixture of a bundle league within 14 days, from the latest
  passing refit with as_of <= now. Milestones (§12.3, §15.2): `initial` (first tick that
  can project it), `T-7d`, `T-24h`, `T-60m` and `close`, each in the same window as the odds
  milestone of that name, written once and never late. They are tracked from
  `market_projection` itself: sim code never reads odds (principle 1). Intermediate
  resimulations aren't stored. `lineup` isn't a projection milestone yet: 1b has no lineup
  input, so it would repeat the T-60m numbers.
- **Rows:** 1X2 (home, draw, away), OU 1.5 / 2.5 / 3.5 (over, under) and BTTS (yes, no) from
  the full-time score matrix (principle 6). Probability = posterior mean (the backtest's
  posterior-mean matrix); interval = 5th and 95th percentiles of the per-draw probability
  (90%). One `projection_run` per tick that writes rows, with the §14.8 manifest: code SHA,
  lockfile and config hashes, component_versions (bundle -> model_run id and refit as_of),
  training-snapshot hash, override-set hash (no overrides yet), seed.

Acceptance test:
1. **Same numbers as the backtest:** for one refit's draws and a set of fixtures, served
   1X2, OU2.5 and BTTS probabilities equal `backtest.score_targets` to 1e-9 (unit test).
2. **Intervals:** lo <= p <= hi for every row; each market's selections sum to 1.
3. **No leakage, no live NUTS:** a projection uses only a refit with as_of <= now, of a
   fixture with kickoff > now; serving runs without PyMC/JAX installed (test: importing and
   running it leaves them out of `sys.modules`); refit training rows obey kickoff + 3 h <=
   as_of (existing `prepare` assertion).
4. **Milestones:** idempotent across ticks; each (match, milestone) at most once; a timed
   milestone only inside its window; a failing or stale refit is skipped for the last
   passing one and reported (unit tests on SQLite with a fake clock).
5. **Live:** after the first weekly refit, a capture tick writes initial rows for every
   upcoming bundle fixture within 14 days, and the projection step adds under 60 s to the
   tick. Each refit job finishes inside the 6-hour limit.

Tasks:
- [x] `adatta/sim/serve.py`: vectorised score matrices, markets with intervals, milestone
      writer; wired into `run_capture`. Items 1–4 pass in `tests/test_serve.py`; 128
      fixtures x 400 draws project in about 1 s.
- [x] `adatta/model/live.py` and `serve.yml`: weekly refit, gates, R2 draws, `model_run`.
      Built and unit-tested; not yet run on GitHub.
- [x] First live refit and projection tick (item 5). **Pass, 2026-11-11.** Refits as of
      2026-11-09 (serve runs 43067196649 and 43071409227, code 4866132), `model_run` 20–24,
      all passing the gates: R-hat 1.004–1.005, bulk ESS 1,225–1,674, tail ESS 1,188–3,017,
      0 divergences; fits 4.6 min (Germany, France) to 10.0 min (Spain). The first run lost
      the England, Spain and Italy rows to Neon's idle-in-transaction timeout during the fit
      (fixed in 4866132); the rerun reused their stored draws. Capture tick 43074670596
      (18:07 UTC) wrote projection_run 1: initial projections for all 128 upcoming bundle
      fixtures (1,408 rows), none outside its interval; the whole capture step took 46 s
      (27–52 s on the three ticks before).
- **Decision 2026-11-11 (owner), amends §12.1 draw storage.** Serving and the backtest cache
  store the 400 thinned draws prediction reads, as .npz (a few MB per bundle-week), not the
  full ArviZ netCDF trace (about 0.7 GB per bundle-week, ~3.5 GB a week for five bundles,
  which would fill R2's free 10 GB in three weeks). Why this loses nothing that is used:
  - served probabilities equal the backtest's to 1e-9 (tests/test_serve.py);
  - the inference gates (R-hat, bulk/tail ESS, divergences) are computed on the full
    trace before thinning and kept in each refit's model_run manifest;
  - any full trace can be regenerated: the row records code SHA, uv.lock hash, data
    snapshot hash, config hash and seed (§14.8), and a refit takes 5-10 min;
  - .npz keeps serving numpy-only (no ArviZ/xarray/PyMC; enforced by a test).
  Full traces stay netCDF where they are inspected: the inference-gate runs
  (`adatta/model/gate.py`) and any one-off diagnostic run.

### 7b. Results-triggered refits (D33; spec §12.1 "after each matchday")

Problem: with Monday refits only, a midweek result (Tuesday-Thursday, or a Monday-night
match) is not used until the following Monday, so the weekend's T-24h, T-60m and close
forecasts ignore it. The end goal is cup, continental and international football, where
midweek-to-weekend turnarounds are the norm.

Design (stated 2026-11-12, before building):
- **Trigger rule** (`harness.refit_triggers`, the same function in production and in the
  backtest). For each UTC day D with bundle matches, let t = the last kickoff on D + the
  result lag (3 h, `result_available_after_hours`). A team is pending when its latest
  result is newer than the latest refit (this week's Monday or an earlier trigger) and its
  next match is after t and before the next Monday. Refit as of t when a team is pending
  and waiting for the next match day's t would be later than 26 h before a pending team's
  next kickoff (the T-24h milestone plus time for the refit). So a Tuesday-Wednesday block
  gets one refit after Wednesday, a Monday-night result is refitted by midweek (not on
  Friday night, after Saturday's T-24h), and a weekend gets none (Monday covers it). The
  rule reads only kickoff times from the published fixture list. On the dev seasons it
  adds 3-44 refits per bundle-season, mostly 27-40 (Bundesliga 2021-2023: 3-6), against
  about 45 Mondays. First version (next match day only) refitted Monday-night results on
  Friday night, after the T-24h forecast; replaced before any run.
- **Results arrive fast enough:** a new capture job (every tick) fetches `/fixtures?ids`
  (20 per request) for bundle matches that kicked off 2 h to 3 days ago and are not final,
  and ingests the result and the match detail (xG for the auxiliary likelihood). Today the
  calendar refresh is daily, so a result could take up to a day to arrive.
- **Dispatch:** when a trigger is due (t <= now and no `model_run` as of t), the capture tick
  dispatches `serve.yml` (GITHUB_TOKEN, `actions: write`), at most once an hour per as_of.
  `serve.yml` with no input refits everything due for each bundle: this week's Monday and
  any trigger since. A run that a newer dispatch replaces in the concurrency queue loses
  nothing, because the next run refits whatever is still due.
- **Storage and serving:** a trigger refit is stored as
  `serving/<hash>/<bundle>/<YYYYmmddTHHMM>.npz` (Monday keys are unchanged), and serving
  already uses the latest passing refit with as_of <= now. Same gates as Monday. A failing
  trigger refit keeps the last passing one.
- **Backtest:** `RunSpec.grid = "results"` (model tag `_rd`) plans Mondays plus triggers.
  Targets are predicted from the latest grid point before their kickoff. Draws are cached
  under the weekly spec's hash, so the Monday fits are shared with a weekly run. The
  holdout stays weekly-only.

Acceptance test (stated 2026-11-12, before building):
1. **No leakage, same rule everywhere (unit tests):** every trigger refit's training rows
   satisfy kickoff + 3 h <= as_of; the trigger list is a function of kickoffs and results
   observable at t only; production and the backtest call the same function; with no
   midweek matches the results grid equals the weekly grid.
2. **Monday refits unchanged:** same config hash and storage key as before, so the live
   weekly refits and their cached draws are untouched.
3. **Dev backtest** (2019-2023, five bundles, production spec, 2,000 draws): `_rd` against
   the weekly run, paired by match. On the matches it predicts from a trigger refit, the
   mean 1X2 log loss and RPS differences must be <= 0 (no worse), and the same over all
   matches. ECE no worse by more than 0.005. The share of trigger refits failing the
   inference gates is no more than the Monday refits' + 2 points. A gain whose interval
   excludes 0 is not required: this adds information, not a model term.
4. **Live:** after a midweek round, the refit as of its trigger passes and is recorded
   within 60 minutes of t, and the next weekend's T-24h projections use it (component
   versions in `projection_run`).

Switch: trigger refits run only when the repository variable `RESULTS_REFITS` is `on`
(read by `serve.yml` and `capture.yml`). It stays off until item 3 passes, so pushing the
code changes nothing in production except that results are fetched every tick.

Tasks:
- [x] Trigger rule, results grid, `_rd` backtest spec with shared Monday fits, live due
      mode, per-tick results job, refit dispatch, the switch. Items 1-2 pass in
      `tests/test_results_refits.py` (14 tests). Live check of the rule on the real
      calendar (read-only): no trigger this week (international break); recent weeks give
      e.g. England Wed 23:00 (week of 2 Nov), Spain and France Monday nights.
- [x] Item 3: two backtests, one at a time after the Phase 2 group runs: the production
      spec at `every_days` 7 on the weekly grid (fits the Mondays), then `grid` results
      with `vs` = that run (fits only the triggers).
      - Step 1 done 2026-11-13: run 43421580602 (commit 548ba33), production spec,
        weekly grid, 2,000 draws. 928 Monday refits: R-hat > 1.01 in 7 (worst 1.016),
        ESS < 400 in 0, divergences in 0. Four jobs (Spain 2019, 2022, 2023; England
        2019) hit the 6-hour runner limit and were rerun from the fit cache (8-51 min).
        At weekly cadence the biggest bundle-seasons do not fit one job, so the M4 weekly
        run needs its jobs split (Phase 2 combined item 4). Step 2 after G3.
      - Step 2 done 2026-11-14: run 43587864763 (commit ecd2eab), `grid` results, `vs`
        43421580602, 2,000 draws, jobs split in two parts. **Item 3 passes.** 928 Monday
        refits (cached from step 1) + 699 trigger refits; 18,682 warm matches paired, 11,074
        predicted from a trigger refit. Affected matches: 1X2 log loss -0.02% [-0.06%,
        +0.01%], RPS -0.03% [-0.09%, +0.03%]; all matches: log loss -0.01% [-0.03%, +0.01%],
        RPS -0.02% [-0.05%, +0.02%] (all point estimates <= 0, as required; no interval
        excludes 0, not required). ECE on affected matches: home +0.0001, draw -0.0003,
        away +0.0012 (limit +0.005). Trigger refits failing the inference gates 1.0% against
        Monday 0.8% (limit 2.8%): R-hat > 1.01 in 5, divergences in 2, worst R-hat 1.016.
        Forecasts on matches not predicted from a trigger are unchanged (largest p_home
        difference 2.2e-16). "Grid identical to 1a: NO" is expected (the trigger refits are
        not on 1a's weekly grid) and only matters to a holdout verdict; the holdout stays
        weekly.
- [x] Set `RESULTS_REFITS=on`, then item 4 on the first midweek round. Switched on
      2026-11-14 18:05 UTC by the project owner after item 3 passed. **Item 4 passes
      (read 2026-12-06, read-only):**
      - The 30 Nov-3 Dec midweek round's trigger refits all passed: Italy as of Mon 30 Nov
        22:45 (run 111), Spain Wed 2 Dec 23:30 (116) and England Thu 3 Dec 23:00 (118).
        They were recorded 19, 29 and 21 minutes after t, within the 60.
      - The weekend's T-24h projections use them: every T-24h row of a 4-7 Dec fixture
        made after its bundle's trigger names that trigger's refit in
        `projection_run.component_versions` (Italy 49, Spain 34, England 46). England's
        10 rows naming the Monday refit (84) were made before the Thursday trigger, for
        Friday kickoffs.
      - Evidence so far (2026-11-25, read-only), not yet the midweek round item 4 names:
        - Spain's trigger refit as of Fri 2026-11-20 23:00 (run 32) passed and was
          recorded at 23:18. The weekend's T-24h projections used it (e.g. projection
          run 116 at 11-21 17:37, for the 11-22 17:30 kickoff).
        - The Mon 2026-11-23 23:00 trigger (run 39) was recorded at 23:18, and its D41
          refit milestone re-projected the coming fixtures at 23:22 (run 170).
        - The strict check is the 1-3 December midweek round.

### 7c. Strength uncertainty ahead of the refit (D34)

Problem: a forecast is made from the refit's last weekly step as if the match were that
week. Team strength is a weekly random walk (sd `sigma_walk`), so a match h weeks later
should carry h more weeks of drift, and a match in a season with no training match yet
should carry the season-start reset (16 weeks of drift, D21) as the training likelihood
does. Today the initial and T-7d forecasts of matches 1-2 weeks out, and every forecast
of a season's opening matches, are too sure of themselves.

Design (stated 2026-11-12, before building):
- **At prediction only** (`adatta/model/horizon.py`): for each team in a target match, a
  strength innovation N(0, sigma_walk^2 * w) per posterior draw, w = horizon weeks + 16 if
  the target's season has no training match (`RESET_WEEKS`). With strength + openness
  (D15) it moves attack and defence by the same delta / sqrt 2, so log lambda_home gains
  (delta_home - delta_away) / sqrt 2 and log lambda_away the opposite; the independent
  structure draws attack and defence innovations apart. It enters as an offset on log
  lambda, like the Phase 2 terms. Cold-start teams get none (already the league average).
- **Deterministic:** the innovations come from a generator seeded by (spec seed, team id),
  so the backtest and serving give the same numbers.
- **The fit is unchanged:** only `sigma_walk` is added to the stored draws, so every config
  hash changes once (new keys from the next refit) but the posterior is bit-identical
  (`adatta.model.identical`, extended to allow added stored variables).
- **Spec flag** `RunSpec.widen` (model tag `_hz`), off by default, so the Phase 2 group
  runs stay comparable with their reference.

Acceptance test (stated 2026-11-12, before building):
1. **Unit tests:** with w = 0 the predictions are bit-identical to before; serving equals
   the backtest to 1e-9 with widening on; the same seed gives the same numbers; the spread
   of the per-draw log lambda grows with w; cold-start teams are untouched.
2. **Dev backtest**, 28-day grid (horizons 0-3 weeks; the weekly grid only has horizon
   0), production spec + widen against reference run 42359964241, paired by match, warm
   matches. Widened matches (horizon >= 1 or a new season): mean 1X2 log loss and RPS
   differences <= 0, OU2.5 log loss no worse than +0.1%, ECE of each 1X2 outcome no worse
   by more than 0.005. Matches with w = 0 must be unchanged (reported; non-zero means the
   reference has to be rerun on the current code first).
3. **Promotion (if 2 passes):** `production_spec` gets widen = True. The locked holdout was
   scored on the weekly grid, where every target has horizon 0, so only its season-opening
   matches would change; the holdout is not reopened for this (recorded in D34).

Tasks:
- [x] `adatta/model/horizon.py`, `RunSpec.widen` (`_hz`), serving and backtest plumbing,
      `sigma_walk` stored, assemble report; widened runs share cached fits with the plain
      model. Item 1 passes in `tests/test_horizon.py` (6 tests). Storing `sigma_walk`
      changes `team_strength.py`, so every config hash changes once (including the
      Monday hash D33 item 2 refers to; D33 itself still leaves it unchanged).
- [x] **Failed (below): not promoted, `widen` stays off.** Item 2: 28-day dev backtest, production spec + `widen`, `vs` 42359964241, after the
      Phase 2 group runs (one backtest at a time).
      - 2026-11-13, run 43395856862 (commit 9765e73): **not judged, the reference is not
        clean.** Matches with w = 0 differ from 42359964241 by up to 0.039 in p_home
        (limit 1e-12), so the reference was fitted on code that differs from today's
        (before the Python 3.12 upgrade and `sigma_walk` storage). As read against it:
        warm 18591, widened 14168; widened 1X2 log loss -0.00% [-0.06%, +0.06%] (pass),
        RPS +0.01% [-0.04%, +0.06%] (fail), OU2.5 -0.00% (pass), ECE home/draw/away
        -0.0014/-0.0011/-0.0013 (pass); new-season log loss -0.07% [-0.26%, +0.11%],
        1-3 weeks ahead +0.00%. Next: rerun the reference (production spec, widen off,
        28-day grid) on current code, then compare this run's predictions with it.
      - 2026-11-13, reference rerun 43419004255 (commit 9765e73, same code, fits shared
        from the cache), compared locally with `assemble --vs phase1b_strength_open_xg`:
        **fail.** w = 0 unchanged (max |p_home| difference 1.7e-16). Widened (14168 of
        18591 warm): 1X2 log loss +0.00% [-0.00%, +0.01%] (fail), RPS +0.00%
        [-0.00%, +0.01%] (fail), OU2.5 -0.00% (pass), ECE home/draw/away
        -0.0000/-0.0008/+0.0008 (pass); new season +0.03% [-0.00%, +0.07%], 1-3 weeks
        ahead +0.00%. Widening is neutral to slightly worse; the gains read against
        42359964241 were code drift, not widening. Not promoted; `widen` stays off.
- [x] Item 3: not applicable (item 2 failed).

### 8. Faster refits: warm starts (D68, drafted 2026-11-27, approved 2026-11-28: "approve d68")

Problem: every backtest is limited by one CI backtest at a time, and a P refit (2,000 tune +
2,000 draws, 4 chains) takes about 450 s on CI. Each weekly refit starts from scratch,
although its posterior is close to the previous week's (one more week of results, the window
shifted by a week). Results-triggered serving refits (D33) start from scratch too.

**Measured before any build** (local probe in the model container, not committed: England,
dev season 2022, refits 2022-11-28 and 2022-12-05, 2,815 training rows, 50 teams, 158 weekly
steps; local fits are about 2.4x slower than CI, so only the ratios carry over):

| Fit (refit 2022-12-05 unless noted) | Tune | Wall time | R-hat max | ESS bulk / tail min | Divergences | Max \|mean diff\| / sd vs cold |
|---|---|---|---|---|---|---|
| Cold, refit 2022-11-28 (the warm source) | 2,000 | 1,114 s | 1.0053 | 1,594 / 2,720 | 0 | - |
| Cold (reference) | 2,000 | 1,098 s | 1.0055 | 1,483 / 2,567 | 0 | - |
| Cold, second seed (the Monte Carlo floor) | 2,000 | 1,015 s | 1.0048 | 1,744 / 2,643 | 0 | 0.036 |
| Warm | 500 | 538 s | 1.0044 | 1,493 / 2,483 | 0 | 0.058 (sigma_walk) |
| **Warm** | **250** | **491 s** | 1.0053 | 1,691 / 2,790 | 0 | **0.036** |

All fits draw 2,000 per chain. "Max |mean diff| / sd" is the largest difference in posterior
mean against the cold reference, in posterior sds, over every stored parameter (each team's
final attack and defence, mu, home advantage, rho, kappa, sigma_walk, sigma_home). The warm
fit at tune 250 takes 55% less time (2,250 iterations instead of 4,000, and the early
warm-up iterations that cost most are gone), passes the same gates with as much ESS, and
lands as close to the cold posterior as a second cold seed does.

Second refit, two weeks apart across an international break (source 2023-03-13, target
2023-03-27, 2,787 rows, a two-step shift):

| Fit (refit 2023-03-27 unless noted) | Tune | Wall time | R-hat max | ESS bulk / tail min | Divergences | Max \|mean diff\| / sd vs cold |
|---|---|---|---|---|---|---|
| Cold, refit 2023-03-13 (the warm source) | 2,000 | 984 s | 1.0041 | 1,586 / 2,748 | 0 | - |
| Cold (reference) | 2,000 | 968 s | 1.0050 | 1,735 / 2,465 | 0 | - |
| Cold, second seed (the Monte Carlo floor) | 2,000 | 945 s | 1.0051 | 1,842 / 2,776 | 0 | 0.038 |
| Warm | 500 | 549 s | 1.0044 | 1,851 / 2,944 | 0 | 0.053 (sigma_home) |
| **Warm** | **250** | **495 s** | 1.0050 | 1,396 / 1,425 | 0 | **0.056** (sigma_walk) |

At both refits the warm fit at tune 250 saves 48-55% of the wall time, with every gate
passing and the posterior within 0.02 sd of the cold-vs-cold floor. The tail ESS at the
second refit (1,425) is lower than cold but 3.5 times the gate (400); tune 500 keeps more
margin for about 10% more time. Acceptance item 2 decides on CI across every dev refit.

**Item 2 (avoid per-refit recompiling): not proposed now.** Model build plus compile is
27-40 s per refit locally (tune 5, draws 5), against about 1,000-1,100 s for a full refit
locally: at most about 3%. Padding shapes would not remove it anyway: PyMC builds a
new compiled function for every `pm.sample` call, so the saving needs a direct NumPyro path
with the data as inputs, a larger change than the gain. Revisit only if a CI timing shows
compile above 10% of a refit.

**Design (item 1):**
- **Source:** the previous refit of the same bundle in the same job. Jobs today take every
  `part[1]`-th refit (`plan[part[0]::part[1]]`), so that refit is weeks back; a warm spec
  instead gives each job a contiguous block of refits, so the source is one week back
  (two across an international break, as probed). Each refit stores a warm state next to its
  cached draws (`<cache key>.warm.npz`, about 100 KB): 4 posterior draws of every free
  variable, the per-element posterior variance of every unconstrained value variable, and
  the median adapted step size.
- **Mapping to the new refit** (`adatta/model/warm.py`, a new file, so
  `team_strength.py` and every cached P refit keep their hash): steps shift by
  `off = (start_new - start_old) / 7 days`; the walk's initial level absorbs the dropped
  steps (`z0_new = z0 + sum of the dropped innovations / sigma0`); teams are matched by id,
  a new team starts at 0, and zero-sum variables are re-centred. Each chain starts from a
  different posterior draw (no jitter), so the four chains start spread over the previous
  posterior and R-hat still compares independent starts.
- **Sampler:** NumPyro NUTS with the stored inverse mass diagonal and step size as the
  starting values of adaptation (adaptation still runs), tune 250 instead of 2,000; draws
  unchanged (2,000).
- **Cold start (as today)** at the first refit of a job, after a gap of more than 4 weeks
  (summer), when the source refit failed a gate, and for every redo (0.99 / 4,000). Each
  refit records its source in its diag (`warm_from`, the source as_of or none), so a rerun
  of the same block reproduces it, and a warm chain never crosses jobs.
- **Serving** (D33 results-triggered refits and Monday refits) can use the same warm state
  later; not part of this step.
- **Spec:** a new `RunSpec.warm` field (default False, dropped from the hash when False, as
  `lineup` is), so warm refits cache under their own hash and P's cached refits stay valid.
  The holdout and live gates keep running on the spec they were registered with; a warm
  spec is a sampler change, not a model change, and is promoted only through the acceptance
  below.

**Acceptance (stated before building; dev refits only, never the holdout):**
1. **Same posterior:** on a dev backtest of the 5 bundles at the production cadence, scored
   against a cold P run of the same refits that is already cached:
   - (amended 2026-11-28 before any run, see "Raised while building") per refit, z_mc =
     |posterior mean difference| / its Monte Carlo standard error over the cached
     parameters (team final attack and defence, mu, home advantage, rho, kappa,
     sigma_walk): every refit's largest z_mc at most 5, and the mean z_mc^2 over every
     parameter and refit at most 1.5. The approved form, the largest difference in cold sds
     at most 0.10 on at least 95% of refits and 0.20 on all (the probe: cold-vs-cold-seed
     0.036-0.038, warm 0.036-0.058), is reported beside it;
   - the paired mean difference in 1X2 log loss and in RPS, warm minus cold, is within
     +/-0.10% of the cold value each (D59's non-inferiority margin, here as an equivalence
     bound, since the model is the same).
2. **Same gates:** the share of refits passing R-hat <= 1.01, bulk/tail ESS >= 400 and
   0 divergences is at least the cold run's.
3. **Faster:** median wall time per refit at least 25% lower than the cold run's on the same
   CI runners.
4. If 1 or 2 fails, the warm spec is not used; P and every gate stay as they are.

Cost: about 2-3 days to build and test locally, then one dev backtest on CI (one at a time,
not on a Monday), comparable with an existing cached cold run.

**Built (2026-11-28; not run on CI):**
- `adatta/model/warm.py`: the warm state (`State`, stored as `<cache key>.warm.npz`), the
  contiguous blocks, the cold rules (`gap_weeks`: no source, a failed source, a gap of more
  than 4 weeks or a negative one), the mapping onto the next refit (`inits`,
  `inverse_mass`, by coordinate value for teams and leagues, by week offset for steps) and
  the fitter (`Chain`, `team_strength.build` unchanged, P's draws and target_accept, tune
  250 warm and P's 2,000 cold). Each refit's diag records `tune` and `warm_weeks` (weeks
  since its source, -1 for a cold start) in place of the drafted `warm_from`.
- `backtest.RunSpec.warm`: dropped from the hash when False, so P's fit hash is unchanged
  (`a215d52e759864ed` before and after); a warm spec hashes `warm.py` too
  (so any edit to it starts a new cache), is named `..._warm`, and is not a holdout spec, so the holdout
  refuses it. `backtest.run` takes a warm spec's parts as contiguous blocks and stores and
  reads the warm state next to each cached refit (`--warm` on the CLI).
- The dev check: `python -m adatta.model.warm run` (a block of a dev bundle-season: W
  fitted, P read from its cache, both scored on the same targets, the per-refit agreement)
  and `assemble` (the acceptance, `adatta/eval/warm.py`); `.github/workflows/warm.yml`,
  dispatch only, 50 jobs (5 bundles x 5 dev seasons x 2 blocks).
- No redo stage: the dev check compares raw gate pass rates (acceptance 2), so a failing
  refit is counted, not redone. A later production use would cold-redo a failing refit as
  today.
- Tests: `tests/test_warm.py` (7, local: blocks, cold rules, the state round trip, the
  remap, P's hash, the block split in `backtest.run`, the verdict);
  `tests/test_warm_model.py` (4, model container and CI: the mapped start reproduces each
  source path exactly on the shared weeks at a one- and a two-week gap, with every chain at
  a finite density and a mass matrix of the right size; a cold refit, then a warm one, then
  a cold one after a failed source, the warm and cold refits of the same week agreeing; the
  stored variances, taken from 1,000 thinned draws through the model's own transforms,
  equal those of the unconstrained trace, which is no longer kept: keeping it doubled a
  refit's time locally). The two hash tests that list every field added since 1b now list
  `warm`. All 11 pass in the container; ruff, mypy and the full pytest pass.
- Local check on real data (England 2022, refits of 12, 19 and 26 Dec 2022, P from its R2
  cache): the cold W refit equals P's cached one (z_mc 0); the two warm refits pass the
  gates with no divergences, max z_mc 2.7 and 2.9 (raw z 0.19 and 0.21, the cached draws'
  noise), mean z_mc^2 0.67. 1b fails on RPS with 62 targets (interval +/-0.6%: noise, not
  a verdict). Speed is not judged locally: the machine was shared (load average up to 12),
  the same cold refit took 1,760 s and 1,273 s on two runs and one warm refit 3,176 s, while
  the probe on a quiet machine measured 491-495 s warm against 945-1,114 s cold. Check 3
  is read on CI, where P's cached times are recorded beside W's.
- Run size: 928 dev refits (as P3-d's run), 56 of them cold starts (one per block plus the
  gaps over 4 weeks), 872 warm. At about 450 s cold and 215 s warm on CI, about 59
  runner-hours: about 4-4.5 h at 18 jobs at a time.
- Suggested order: a one-job timing pilot first (`bundles ["england"]`, `seasons [2022]`,
  `parts ["0/2"]`, `assemble false`: about 20 refits, about 1.5 h), then the 50 jobs only
  if the warm refits there are at least 25% faster than P's cached ones.

**Raised while building (before any run; approved 2026-11-28 by the owner: "Approve as
drafted"; acceptance 1 above now reads this way):** acceptance 1's per-refit bounds
(0.10 on 95% of refits, 0.20 on all) were set from the probe's full traces (8,000 draws on
each side). The cached cold refits keep only 400 thinned draws, so each cold mean carries
a Monte Carlo error of about sd / 20 = 0.05 sd. Over about 110 compared parameters, the
largest difference would then reach about 0.15-0.2 sd for two identical posteriors, and the
check would fail on noise. Instead, computed from the same rows (`adatta.eval.warm` gates on it and reports the
replaced form beside it):
- (1a') per refit, z_mc = |mean difference| / its Monte Carlo standard error
  (sd / sqrt(draws) on each side); every refit's largest z_mc at most 5 (one parameter off
  by about 0.35 sd), and the mean z_mc^2 over every parameter and refit at most 1.5
  (1 for identical posteriors; a shift of 0.05 sd on every parameter gives about 1.5).
- 1b (log loss and RPS within +/-0.10%), 2 and 3 unchanged.
Re-fitting the cold refits in full instead would cost a second 928-refit cold run.


**Dev result, 2026-11-28: pass** (pilot 46161283530, then run 46172543265; 50 jobs, 928
refits, 867 warm and 61 cold starts). Measured against P's cached cold refits of the same
weeks.

| check | result | pass |
|---|---|---|
| 1a max z_mc (limit 5) / mean z_mc² (limit 1.5) | 4.29 / 0.885 (median z_mc 2.73) | yes |
| 1b 1X2 log loss, W − P (within ±0.10%) | −0.002% [−0.021%, +0.017%] | yes |
| 1b RPS, W − P | −0.004% [−0.034%, +0.026%] | yes |
| 2 refits passing the gates | W 99.2%, P 99.2% | yes |
| 3 median refit time (25% lower) | W 277 s (warm 274 s, cold 419 s) vs P 438 s: −37% | yes |

- **Reported only:** the form 1a replaced, in cold sds: max 0.309, median 0.195, 6.1% of
  refits at or under 0.10. It would have failed. Read as z_mc, that spread is Monte Carlo
  noise, which is why 1a was amended before the run.
- **What changes:** new dev backtests may use the warm spec (`RunSpec.warm`), so a P-sized
  run takes about a third less runner time.
  - P, the holdout and the live gates keep the spec they were registered with.
  - Serving refits using the warm state remain a separate later step, as stated.

### 8b. Warm starts for the live serving refits (D75, drafted 2026-11-29, approved 2026-11-29: "Approve both")

D68 passed on dev (section 8). Its plan left serving for later: the Monday and
results-triggered refits of P (`adatta.model.live`) and now J's shadow refits
(`adatta.model.lineup_j_live`) still start cold. About 1.1× P's time is added each week
for J.

- **What changes:**
  - A live refit starts from the bundle's latest passing live refit of the same model when
    it is at most 14 days older: its last draws, mass matrix and step size, with tune 250,
    as D68. Otherwise it starts cold: the first refit of a season (after more than 4 weeks
    without one), after a failed refit, and any redo.
  - The warm state (about 100 KB) is stored next to each serving refit's draws in R2. The
    refit's manifest records `warm_from` (the source refit, or none).
  - The model, priors, gates and served probabilities are unchanged, and P's and J's fit
    hashes stay as they are. A warm refit failing the gates is refitted cold at once, in
    the same job, before anything is recorded.
- **Acceptance (stated before building):**
  1. **Shadow for two weeks.** Each due refit runs both ways: cold, as served, and warm,
     stored and not used.
     - Over the pairs: every refit's largest z_mc at most 5 and the mean z_mc² at most
       1.5 (D68's 1a, amended form).
     - Every 1X2 probability served from the cold refit, re-projected from the warm one,
       within 0.005.
     - The warm refits pass the gates at least as often.
  2. **Faster:** the median warm refit is at least 25% quicker than its cold twin on the
     same runner.
  3. **On a pass,** serving switches to warm and the cold twin stops. On a fail, nothing
     changes.
  4. Holdout and live-gate verdicts stay on the specs they were registered with. This is
     a sampler change; the served model is the same.
- **Cost:** two weeks of doubled serving fits, about 1 h extra per Monday on CI. After the
  switch, about a third less serving time each week. 0 API requests.
- **Owner choices:**
  1. **Before switching:**
     - (a) the two-week shadow (recommended);
     - (b) switch at once on D68's dev result.
  2. **J's shadow refits:**
     - (a) warm too, by the same rule (recommended): its comparison with P stays fair,
       since both are then warm;
     - (b) J stays cold.

**8b built, 2026-11-29: the shadow** (owner: "Approve both"). Fixed here, before any twin:
- **Twins** (`adatta/model/warm_serving.py`; `serve.yml` job `warm_twin`, after the
  refits, one bundle at a time):
  - every passing live P refit with as-of from 2026-11-30 to 2026-12-13 gets a warm twin
    (D68's `warm.Chain`) on the same runner;
  - a twin starts from the previous twin when that refit is at most 14 days older, else
    cold; the twin is never served;
  - stored under `serving/warm_shadow/`: the state, z_mc against the served draws, the
    largest 1X2 difference over the bundle's fixtures of the next 7 days, both fit times
    and the twin's gates.
- **Acceptance** (`python -m adatta.model.warm_serving assess`, after 2026-12-13):
  - every largest z_mc at most 5, and the mean z_mc² at most 1.5;
  - every 1X2 difference at most 0.005;
  - the twins pass the gates at least as often as every served refit of the window;
  - the median warm twin at least 25% quicker than its served cold refit. The warm twins
    are counted; the cold-started ones are reported.
- **Raised while building:** D68's warm chain is P's model (`team_strength`). J's model is
  `lineup_strength`, so warm J needs its own adapter. It is built with the switch after the
  shadow passes, as D75's choice 2 says. The shadow judges P, the served model.
- **Tests:** `tests/test_warm_serving.py` (2): the twins inside the window only, warm from
  the previous twin, and the acceptance.

**Found 2026-12-06: the twin job had failed in every serve run with a twin due.**
- **2026-11-30 (both runs):** a database transaction idle through the fit, ended by the
  server. Fixed in `warm_serving.twin` before this check, which is why the Monday twins
  exist.
- **From 2026-12-02:** NumPyro's warmup stopped on mismatched dtypes (float32 mass matrix,
  float64 sampler) whenever a job's first fit was warm. PyMC turns on JAX's 64-bit mode
  only inside `pm.sample`, and the warm start built its mass matrix before that. After a
  cold fit in the same job it worked, so Italy's warm twin of 30 Nov 22:45 passed, while
  Spain's of 2 Dec and England's of 3 Dec were never fitted. D68's dev runs always began
  cold, so they never hit it.
- **Fix:** `warm.Chain.fit` turns 64-bit mode on before making the mass matrix.
  `tests/test_warm_model.py` gains a test whose fresh process fits warm first. It fails
  with the production error without the fix and passes with it (model container).
- **Twins stored so far:** five cold-started Monday twins of 30 Nov and one warm twin.
  The two missed twins are fitted by the next twin job (`todo` takes every refit of the
  window without one). They run on a later runner than their cold refit, so their timing
  is not the like-for-like comparison check 2 describes. That is raised with the owner
  before `assess` is run, and nothing else changes.
- **D106 (approved 2026-12-06, owner: "proceed with recommendations"; before either was
  fitted):** a twin fitted more than 24 h after its refit was recorded is marked `late`.
  Late twins count in the agreement checks (z_mc, 1X2 differences) and the gates, and are
  left out of check 2's speed median, where they are reported apart (`late_twins`). Test:
  `test_a_late_twin_counts_in_agreement_but_not_in_speed`.
  Both twins were fitted in the 2026-12-07 00:07 run, by code from before the `late` field,
  so `warm_serving.LATE_TWINS` names them (test:
  `test_the_two_twins_d106_names_are_late_without_the_field`). Reading that run's log to
  confirm the fix showed this week's interim figures; nothing changes because of them.
- **Disclosed:** reading the stored twins to diagnose the failure showed their interim
  figures (z_mc and 1X2 differences). The acceptance stays as registered and is applied
  once, after 2026-12-13.

**Assessed 2026-12-14 (`warm_serving assess`, once): FAILS on the 1X2 check; serving stays
cold.** All 17 passing live P refits of 2026-11-30 to 2026-12-13 have a twin (England 4,
Spain 4, Italy 4, Germany 2, France 3): 10 warm, 2 late (D106), 5 cold-started.

| check | result | limit | |
|---|---|---|---|
| largest z_mc | 3.33 | 5 | pass |
| mean z_mc² | 0.73 | 1.5 | pass |
| largest 1X2 difference | 0.0157 | 0.005 | **fail** |
| gates, twins vs served | 100% vs 100% | twins at least served | pass |
| median warm twin vs its cold refit (10 warm) | 422.5 s vs 571.5 s, 26.1% quicker | 25% | pass |

- **Where it fails:** every warm twin, late or not: 0.0080 to 0.0157 (the non-late England
  twin of 2026-12-07 alone is 0.0155), so the verdict does not depend on D106.
- **Stated plainly, after the verdict:** the five cold-started twins are a second cold fit of
  the same refit. Two match exactly; Spain, Germany and France differ by 0.0037, 0.0047 and
  0.0068. So two cold fits can already differ by more than the 0.005 limit, and the warm
  twins' differences are about twice that. The parameters agree within Monte Carlo error
  (z_mc). The registered acceptance is applied as written and not re-judged.
- Late twins (reported only): 994 s vs 753 s and 519 s vs 347 s.
- **Closed 2026-12-14** (owner: "Close D75"): serving stays cold; no new shadow, no switch,
  and J's warm adapter is not built. The gain was about 2.5 minutes a refit. The `warm_twin`
  job in `serve.yml` has nothing due after the window and exits at once.

### 9. A dispersion tilt on the served score matrix (D82, approved 2026-11-30: "Approve D82"; dev check failed 2026-11-30, closed)

*Code removed 2026-12-01 (owner: cleanup); it stays in git history at 9b67248, which the register's runs cite.*

**Approved 2026-11-30**, the recommended choice in each: the five bundles with one δ per
side, route 2T, a separate family from P3-j at 95%, the ten failed derived markets
re-judged on the same window. The live gate is `config/dispersion_live_gate.yml`
(register O9 and O10).

Owner, 2026-11-30, after D81's derived markets: "what can we do about this", then "Draft
D82". Stated before any fit and before any tilted forecast is scored.

**The problem (dev, the five bundles, 19,254 matches; D81 Part 1):**
- Mean home goals are right (predicted 1.455, observed 1.450).
- Their spread is too wide: predicted variance/mean 1.04 against 0.95 observed (away 1.02
  against 0.99). This is D20's finding: real goal counts are under-dispersed, and a
  Poisson-family likelihood can't go below 1.
- So the tails are overrated and the middle underrated:
  - the home side scoring 0: predicted 25.4%, happened 23.9%;
  - the home side winning by 2+: 22.2% against 20.9%;
  - a one-goal home win: 20.3% against 21.8%.
- Ten derived markets fail D81's checks here: nine on these tails, plus odd/even.

**The tilt (no refit, no change to the fitted model):**
- Each served score matrix m (per posterior draw) becomes
  m'(i, j) ∝ m(i, j) · w_h(i) · w_a(j), with w(k) = exp(β·k) · (k!)^(−δ).
- That is the Conway-Maxwell-Poisson shape (the cards model's likelihood, P3b-3): δ > 0
  tightens a side's goal count, δ = 0 is today's matrix.
- β_h and β_a are solved per matrix so each side's expected goals is unchanged: the tilt
  moves spread, not strength.
- Dixon-Coles' low-score dependence and the draw term (kappa) stay in m, so they are kept.
- Two parameters, δ_h and δ_a, shared by the five bundles (owner choice 1).
- Point forecasts are the posterior mean of the per-draw tilted markets and the 90%
  intervals their quantiles, as today; every served market, 1X2 included, comes from the
  tilted matrix, so they stay coherent (§11.2).

**Fit and dev check:**
- **Inputs:** per-draw matrices of the dev targets, rebuilt from the production weekly run's
  fit cache (run 43421580602) as P3b-1's `matrices` stage did, each target's 1X2 equal to
  the run's stored one to 1e-9. Locally, no CI.
- **Fit:** δ_h and δ_a by maximum likelihood of the observed 90' scores on dev 2019-2021,
  with a profile 95% interval each. Fixed before 2022-2023 is scored.
- **Dev check, on 2022-2023 (not used by the fit; about 7,700 matches):**
  1. **Route 2T in dev form:** total-goals CRPS and O/U 2.5 log loss lower than today's on
     the point estimate, each paired 95% upper bound below +0.10%; 1X2 log loss and RPS no
     worse on the point estimate; the ECE of each 1X2 outcome and of O/U 2.5 within +0.005.
  2. **Dispersion:** the tilted home and away goal counts' predictive variance/mean within
     0.02 of the observed residual variance/mean.
  3. **The tails:** home 0, home by 2+, home by exactly 1, total 0-1: each event's mean
     forecast within the 95% interval of its observed rate.
  4. **Segments:** no bundle worse than 1.0% on total-goals CRPS.
  5. **The fit:** δ_h's interval excludes 0 (else the tilt is noise, and nothing goes live).
- **On a dev pass:** the live window below opens. **On a fail:** closed, reported, nothing
  tuned; an under-dispersed likelihood inside the model (option 2 of 2026-11-30) would
  then be its own design.

**Live window (pre-registered now, read once):**
- **Matches:** the five bundles' regular-season league matches kicking off 2026-12-07 to
  2027-02-28, final, read once after 2027-03-02.
- **Forecasts:** today's served forecast at T-24h against the tilt of the same refit's
  draws. No shadow table: the served refits are stored, so the tilted forecast is rebuilt at
  read time from the refit that served each match (the D41 refit milestones included).
- **Gate:** route 2T (GATE_POLICY), with D18's segment safeguard (no bundle worse than
  1.0%) and the safeguards' floor check against Phase 1a.
- **Family (D70):** route 2T judges 1X2 on the point estimate only, and its intervals are on
  the totals, a different market from P3-j's 1X2 test, so both stay at 95% (owner choice
  3).
- **The derived markets ride on it (owner choice 4):** on the same window, D81's checks on
  the tilted matrices for the ten markets that failed on the bundles, as new tests. A
  market is served only if the tilt passes and the market passes.
- **Detectable gain (D59):** about 2,000 matches. From P3-k's live estimate, a 1X2 log loss
  half-width near ±0.16%; the totals' is assumed similar (it will be measured on dev).
  Route 2T needs the upper bound (gain + half-width) under +0.10%, so the observed gain on
  the totals must be at least about 0.06%.

**On a live pass:** the tilt is applied in serving (`serve`, the match page's recompute,
the half split's input matrix) from the next refit; the parameters are recorded in each
projection run's `component_versions`. **On a fail:** closed; nothing changes.

**Cost:** 0 API requests; no migration; no CI. The dev matrices are rebuilt locally from
the cached fits (about an hour); the fit and checks take minutes. The live read is local
after 2027-03-02.

**Owner choices (D82):**
1. **Scope:**
   - (a) the five bundles, one δ per side shared across them (recommended: two parameters);
   - (b) one δ per side per league (twenty parameters);
   - (c) the five bundles and the C2 leagues, C2 with its own pair.
2. **The live gate:**
   - (a) route 2T, non-inferior on totals, 1X2 no worse (recommended: the tilt acts on goal
     counts);
   - (b) route 1, proven better on 1X2 (about ±0.16% detectable: unlikely to pass).
3. **The family rule:**
   - (a) a different market from P3-j's (totals, 1X2 on the point only): 95% each
     (recommended);
   - (b) one family with P3-j: 97.5% each, P3-j's gate amended before its window is read.
4. **The failed derived markets:**
   - (a) re-judged on the same live window, pre-registered now (recommended: one read);
   - (b) re-judged on a later window, only if the tilt passes.

**Dev result (2026-11-30): FAILS check 3 alone; D82 closes, nothing tuned, no live
window.** `python -m adatta.eval.dispersion dev`, local; metrics in `reports/dispersion/`.
- **Built:**
  - `adatta/sim/tilt.py`: the tilt, mean-preserving per side and per draw;
    `tests/test_tilt.py` (3).
  - `adatta/eval/dispersion.py`: the fit and the check.
  - The fit tilts the posterior-mean matrix. The check tilts every draw, as it would be
    served.
- **Fit (2019-2021, 11,517 matches):** δ_home 0.140 [0.096, 0.185], δ_away 0.065
  [0.017, 0.114]; likelihood ratio 48 against no tilt.
- **Check (2022-2023, 7,737 matches; per-draw rates rebuilt from run 43421580602's fit
  cache, every 1X2 equal to the run's to 1e-9), tilted minus production:**
  - 1X2 log loss −0.035% (upper −0.004%), RPS −0.054% (upper −0.015%);
  - O/U 2.5 log loss −0.024% (upper +0.004%), total-goals CRPS −0.003% (upper +0.030%);
  - ECE: every 1X2 outcome and O/U 2.5 lower (−0.001 to −0.004);
  - variance/mean, home 0.956 (production 1.036) against 0.969 observed; away 0.989
    (1.024) against 0.972;
  - by bundle, total CRPS within ±0.03%.
- **Checks:** 1 (route 2T) pass; 2 (dispersion) pass; 4 (segments) pass; 5 (δ_home's
  interval excludes 0) pass. **3 (the tails) fails** on one of its four events:
  - home scores 0: tilted 24.1%, production 25.6%, observed 23.8%: pass;
  - home by 2+: 21.7%, 22.0%, 21.1%: pass;
  - total 0-1: 25.9%, 26.8%, 26.4%: pass;
  - **home by exactly 1: tilted 20.9%, production 20.3%, observed 22.6%** (95% interval
    21.6% to 23.5%): fail.
- **Reading:** the tilt fixes the spread of each side's goal count, as designed, but not
  the one-goal home win. That shortfall is in the margin, the joint of the two counts,
  which a per-side tilt can't reach. Narrow home wins are more common than two independent
  goal counts (with Dixon-Coles' low-score correction) allow: a game-state effect (a side
  a goal up protecting the lead) is the usual explanation.
- **What follows:** D82 is closed as pre-registered; O9 and O10 close unread (the window
  never opened). Since the tilt's 1X2 log loss and RPS intervals exclude 0 on dev, a later
  challenger built for the margin (a score-dependence or game-state term) could include
  the tilt. It would be its own design and test.

### 10. A goal level that follows the season (D110, approved 2026-12-07: "Approve")

**Approved 2026-12-07**, the recommended choice in each: (1) (a) goals only, 1X2 kept; (2) (a)
the five and the eight, judged apart; (3) (a) two looks at 97.5%. Register O17.

Owner, 2026-12-07: "ok check them" (whether we forecast too few goals), then "Yes, draft it".
Written before any adjusted forecast is scored on 2026/27.

**The problem (served forecasts, league matches 13 Nov to 7 Dec 2026, 458 with a price;
cups, UEFA, internationals and the four rejected wave A leagues left out):**

| | matches | over 2.5: ours | market | happened | ours − market |
|---|---|---|---|---|---|
| All | 458 | 52.1% | 56.2% | 56.6% | −4.1 ± 0.5 pts |
| Full model (the five bundles) | 330 | 51.3% | 55.6% | 53.6% | −4.3 ± 0.6 |
| Baseline (Phase 1a leagues) | 128 | 54.0% | 57.6% | 64.1% | −3.7 ± 1.0 |

- We are below the market on 78% of the matches. Results alone don't settle it (happened −
  ours: +4.5 ± 4.5 pts over all, +2.3 ± 5.3 in the five).
- **Scoring is up this season.** Goals a match, to 7 December: the five 2.89 (2.69 and 2.70
  in the last two full seasons), the eight C2 top flights 3.11 (2.80 and 2.78).
- **The models notice slowly.** The production model has one `mu_league` per league over a
  three-year window, unweighted; Phase 1a weights by a one-year half-life. On dev the same
  lag shows when scoring jumps: over 2.5 came in 3.1 pts above an earlier 1b's forecast in
  2023/24 (five), 4.5 above Phase 1a's in 2022/23 (the eight).

**The adjustment (no refit; the fitted model is unchanged):**
- At each refit, per league: G = goals in the league's matches of the last W days final by
  the refit's as-of; E = the goals that refit's own current rates expect for those matches
  (from the stored fit: `attack_last`, `defence_last`, `mu_league`, home terms).
- The level f has prior Gamma(K, K) (mean 1) and posterior Gamma(K + G, K + E), one f drawn
  per posterior draw (seed fixed and logged). Phase 1a, a point fit, uses the mean.
- Each served score matrix m becomes m'(i, j) ∝ m(i, j) · f^(i + j), then the home wins,
  the draws and the away wins are each rescaled to the total they had. **So 1X2 is
  unchanged, draw by draw; only goals move.** On a typical match f = 1.03 adds 1.8 pts to
  over 2.5 and 1.6 to both teams score.
- Every other 90' market comes from m', so the markets stay coherent (§11.2).
- *Raised (CLAUDE.md):* the spec's league baseline is one fixed term (§5.1), so this is a
  step after the model that the spec doesn't have. Approval covers it.

**Dev check (local, one backtest, not on a Monday; after D109's):**
- **Fit:** W from {90, 180, 365} days and K from {300, 1000, 3000}, the pair with the best
  likelihood of the observed total goals on 2019-2021, one pair for the five and one for
  the eight. Fixed before 2022-2023 is scored.
- **Inputs:** the five from the production weekly run's fit cache (run 43421580602), each
  1X2 equal to the run's to 1e-9; the eight from local Phase 1a fits.
- **Check on 2022-2023, the five and the eight apart:**
  1. total-goals CRPS and O/U 2.5 log loss lower on the point estimate, each paired 95%
     upper bound below +0.10%;
  2. 1X2 equal to today's to 1e-9 on every match;
  3. BTTS log loss no worse on the point estimate;
  4. no league worse than 1.0% on O/U 2.5 log loss, BTTS log loss or total CRPS;
  5. no served derived market (D81) worse than 1.0% on log loss;
  6. leakage: for 100 sampled refits, G and E use only matches final by the as-of.
- A group that fails closes; nothing is tuned. A group that passes goes to the live window.
- **Not blind:** a rough trial on 2026-12-07 read all five dev seasons with these nine pairs
  by league, by bundle and pooled (27 settings; an earlier 1b without xG, and Phase 1a on
  the eight). By league, W 180 and K 1000: O/U 2.5 log loss −0.086% ± 0.061% (five), −0.016%
  ± 0.058% (eight). So dev only decides whether to go live.

**Live window (pre-registered, `config/goal_level_gate.yml`, written before it opens):**
- **Matches:** warm regular-season matches (the eight: and their post-split phases) of each
  group that passed dev, kickoffs from 2026-12-14. If the check or the gate file is late,
  from the first Monday after both. The matches above, already seen, are never in it.
- **Forecasts:** the served T-24h forecast against its adjustment. No shadow table: rebuilt
  at read time from the stored refit that served each match.
- **Gate, per group:** the dev check's 1-5 at the look's interval, plus D85's
  `calibration_check` on over 2.5 and BTTS against today's forecast. The floor check (1X2
  against Phase 1a) can't move and is reported.
- **Family (D70):** no other open test promotes into the goals markets on these matches.
- **Power** (simulated on O/U 2.5 alone, a 1.5-pt shift, so a little generous; about 1,000
  matches to 28 February and 2,150 to the season's end for the five, 470 and 950 for the
  eight). Chance of a pass:

  | true miss on over 2.5 | five: Feb only | five: June only | five: two looks | eight: two looks |
  |---|---|---|---|---|
  | none | 4% | 5% | 4% | 3% |
  | 2 pts | 32% | 59% | 52% (24% by Feb) | 26% |
  | 3 pts | 58% | 89% | 83% (46% by Feb) | 47% |
  | 4 pts | 80% | 98% | 97% (73% by Feb) | 71% |

**Other open tests are untouched:** nothing is served before the first look, after O8's
edge window closes (28 February). P3-j (O1), the scorers (O12, O13) and C2 step 5 (O3) read
the fitted models, which don't change, and keep them unadjusted until they are read.

**On a pass:** served for that group from the next refit (forecasts, the match page's
recompute, the half split), f recorded in each run's `component_versions`. **On a fail:**
nothing changes. It should remove much of the lean to unders and BTTS No; it is not
expected to make an edge by itself.

**Cost:** 0 API requests, no migration, no CI; about a day to build, an hour to check.

**Owner choices (D110):**
1. **What moves:**
   - (a) goals only, 1X2 kept exactly (recommended: the miss is in goals, and 1X2 can't get
     worse);
   - (b) both sides' expected goals, so 1X2 moves too (fewer draws, which we don't
     over-forecast);
   - (c) a season term inside the model: the purer fix, but a full CI backtest, and it
     changes the model that P3-j and the scorers are being judged on.
2. **Leagues:**
   - (a) the five and the eight, judged apart (recommended);
   - (b) the five only.
   Wave A's nine leagues wait: too new to judge.
3. **When it is read:**
   - (a) two looks, 97.5% each: after 2 March, and for a group not yet passed after 15 June
     on the whole window (recommended: a chance to serve from March, little lost by June);
   - (b) once, after 2 March;
   - (c) once, after 15 June.

**Built 2026-12-07, not yet run:** `adatta/sim/goal_level.py` (the level and the adjustment),
`adatta/eval/goal_level.py` (`dev`, refused on a Monday; `read --look 1|2`, once each),
`config/goal_level_gate.yml`, `tests/test_goal_level.py`. Details the text above leaves open:
- E is the mean of the model's own score distribution, so it includes the draw term (D22),
  which the rates alone leave out; each posterior draw uses its own E.
- The choice of W and K and the dev checks are on warm matches, as live.
- Check 5 scores correct score on D81's table (result by total goals).
- The gate file's `groups` is empty until the dev check names each group's W and K.
- Tried without scoring anything: 32 recently served matches (24 in Spain, 8 in the
  Netherlands) rebuild to their stored T-24h forecasts.

**Dev check, 2026-12-08: both groups pass** (`reports/goal_level/dev/20261208T064942Z/`), so
both go to the live window from 2026-12-14; the gate file's `groups` is filled.

| 2022/23-2023/24, against today's forecast | the five (7,530) | the eight (4,349) |
|---|---|---|
| W and K, chosen on 2019-2021 | 365 days, 300 | 90 days, 3000 |
| 1. total-goals CRPS | −0.147% [−0.259, −0.035] | −0.024% [−0.045, −0.002] |
| 1. O/U 2.5 log loss | −0.135% [−0.251, −0.019] | −0.034% [−0.057, −0.012] |
| 2. 1X2, largest change | 8e−16 | 3e−16 |
| 3. BTTS log loss | −0.031% [−0.135, +0.073] | −0.006% [−0.026, +0.014] |
| 4. worst league (limit +1.0%) | +0.64%, Segunda Division, total CRPS | +0.02%, Turkey, BTTS |
| 5. worst derived market (limit +1.0%) | +0.08%, over 0.5 | 0.00% |
| 6. leaks | 0 of 100 | 0 of 100 |
| f, mean and range | 1.000, 0.91 to 1.09 | 1.000, 0.99 to 1.01 |

**Reading: a pass, but it doesn't lift the average.** Over 2.5, today, adjusted, happened:
48.1%, 48.0%, 49.4% (the five); 53.0%, 53.1%, 55.7% (the eight).
- The likely reason: the recent matches that set f are also in the refit's training data, so
  over many leagues the refit already expects about as many goals as were scored, and f
  averages 1. The gain comes from moving leagues apart.
- On the eight, f moves a typical over 2.5 by 0.6 points at most.
- So it may close little of the 4-point gap to the market that prompted it, and the power
  table, which assumed a 1.5-point shift, is generous, most of all for the eight. The live
  window decides; nothing is tuned.

### 11. The goals markets: O/U 2.5 and both teams to score (D123; drafted 2026-12-10 before building, approved 2026-12-10: "approve")

Owner, 2026-12-10: "what steps are we taking towards improving our results, particularly
log-loss for 1x2, ou2.5 and btts?", then "draft the plan aimed at O/U 2.5 and BTTS". No new
model has been fitted. The sizing below reads dev 2022-2023 only (already read by D82 and
D110), so it is not blind; dev decides only whether a part goes live.

**What the served forecasts miss (dev 2022-2023, the five bundles, 7,737 matches; per-draw
rates from run 43421580602's fit cache):**

| | forecast | happened |
|---|---|---|
| over 2.5 | 48.0% | 49.4% |
| both teams score | 50.2% | 52.1% |
| the home side scores 0 | 25.6% | 23.8% |
| a one-goal home win | 20.3% | 22.6% |
| a draw | 26.8% | 26.9% |

Live, 13 Nov to 7 Dec 2026, our over 2.5 sat 4 points below the market (D110). So both markets
lean the same way: too few goals, and the home side blanks too often.

**Sizing (cross-fitted: fitted on one dev season, scored on the other):**

| Candidate | 1X2 | O/U 2.5 | BTTS | correct score |
|---|---|---|---|---|
| D82's tilt (fitted 2019-2021) | −0.033% | −0.026% | −0.100% | −0.065% |
| the same, 2022 alone | −0.025% | +0.017% | +0.013% | −0.057% |
| the same, 2023 alone | −0.040% | −0.070% | −0.215% | −0.074% |
| a one-goal-margin term | +0.070% | −0.014% | −0.003% | +0.009% |
| a both-score term | +0.009% | +0.011% | −0.013% | −0.003% |
| recalibrating each market (logistic) | | +0.239% (worse) | +0.092% (worse) | |
| D110's goal level (its dev check) | 0 | −0.135% | −0.031% | |

- **Reshaping the matrix gains little and doesn't hold across seasons.** The tilt's O/U and
  BTTS gains come from 2023 alone. The margin and both-score terms fit different values each
  season.
- **Recalibration makes things worse,** because the bias moves with the season: fitted on 2023,
  over 2.5 needs +0.14 on the log-odds; on 2022, −0.02.
- **So the lever is the goal level, and how fast it follows the season.** The production model
  has one `mu_league` per league over a three-year window, unweighted. D110 (live from
  2026-12-14, register O17) corrects it after the fit. Its dev check showed that the refit
  already absorbs much of a new season's level, so the adjustment averages 1.

**The plan, three parts:**

**A. A league goal level that moves, inside the model (the main part).** `mu_league` becomes
`mu_league[l, t]`: a Gaussian random walk by calendar month per league, step sd
σ_l ~ HalfNormal(0.03), starting from today's prior. It is D110's choice (c), which D110 left
for later. Team strengths stay centred within each league (D15), so the level is identified
apart from them. Everything else is unchanged: rates, ρ and κ per league, xG.
- **Dev (CI, one run, not on a Monday, no other backtest running):** the production
  walk-forward on the five bundles' dev seasons, against the served model's stored dev run.
  Checks:
  1. route 2T: total-goals CRPS and O/U 2.5 log loss lower on the point estimate, each paired
     95% upper bound below +0.10%;
  2. 1X2 log loss and RPS: upper bounds below +0.10% (D59 route 2), since the term moves 1X2
     too;
  3. BTTS log loss no worse on the point estimate (reported with its interval);
  4. no league worse than 1.0% on O/U 2.5, BTTS, total CRPS or 1X2 log loss;
  5. D85's calibration check on over 2.5 and on BTTS;
  6. inference gates: R-hat, ESS, divergences, prior sensitivity (σ_l's scale halved and
     doubled), and identifiability (the posterior correlation of each league's level with its
     teams' mean attack below 0.9). The dispersion PPC stays a warning (D20);
  7. leakage: 50 sampled refits, each refit's level uses only matches final by its as-of.
- **Live:** a window fixed before it opens. The five bundles' warm league matches, kickoffs
  from the first Monday after both the dev pass and the gate file
  (`config/goal_walk_gate.yml`), half a season by default (D59). The forecasts are judged
  against whatever is served then: today's model with D110 if O17 has passed, else without.
  Checks 1-5 at 95%. A shadow table stores the walk's T-24h forecasts.
- **Detectable gain:** about 2,000 matches in half a season. If O/U 2.5's paired half-width is
  near the 1X2's (±0.16%, measured on dev), route 2T passes only with an observed gain of at
  least about 0.06%. D110's dev gain on the five (−0.135%) is the scale to expect; a gain
  under 0.05% would most likely not pass.
- **Serving, on a live pass:** after the open tests that read today's fitted model have been
  read (P3-j O1, the scorers O12 and O13, after June 2027), so they aren't judged against a
  moving base. D110's adjustment then sits on the new model only if a fresh dev check
  shows it still helps.

**B. The Phase 1a leagues (the eight C2 top flights, wave A's nine, later waves): parameter
uncertainty.** Their point fits carry none, so their tails are too sharp: 10 of 26 derived
markets pass there against 16 of 26 on the bundles (D81). Each fit would get a Laplace
approximation (draws from the curvature at the optimum), and each served matrix would become
the mean over those draws, as on the bundles. 1X2 moves only slightly. First a sizing step on the eight's dev
seasons (local, no CI), reported before any acceptance is fixed. If it shows a gain of at
least 0.05% on O/U 2.5 or BTTS, the acceptance (D108's checks, per league, route 2T) is
drafted for approval; otherwise B stops.

**C. Not proposed:** a re-test of D82's tilt. It closed on its own dev check (the one-goal
home win), its O/U and BTTS gains rest on one season, and A addresses the level, which is
where the miss is. Recalibrating each market, a margin term and a both-score term are left
out on the sizing above.

**Other open tests:** A's dev run reads no live window. Its live window shares the goals
markets with D110's O17 on the same matches, so if both are open at once they form one
family at 97.5% each (D70). That would mean amending O17's gate before its first look. The
recommended timing below avoids it.

**Cost:** 0 API requests, no money. A: about two days to build, one CI dev run (several hours),
then a live window. B's sizing: half a day, local.

**Owner choices (D123):**
1. **Parts:**
   - (a) A and B's sizing **(recommended)**;
   - (b) A only;
   - (c) B's sizing only.
2. **When A's live window opens:**
   - (a) after D110's second look (after 15 June 2027), so the two never overlap, and A judges
     against what is then served **(recommended: no family, no amendment)**;
   - (b) straight after A's dev pass, with O17 and A one family at 97.5% (O17's gate amended
     before its first look).
3. **The walk's step:**
   - (a) by calendar month **(recommended)**;
   - (b) by half-season: fewer steps, slower to follow.

Owner, 2026-12-10: "approve", the recommended choice in each: (1) (a) A and B's sizing; (2) (a)
A's live window after D110's second look; (3) (a) by calendar month. A's dev run takes its turn
among the CI backtests (one at a time, not on a Monday), after wave B's loads.

**B's sizing, 2026-12-10 (local; dev 2019-2023, the eight C2 top flights, 10,780 warm matches).**
The weekly walk-forward of the C2 dev runs, with Phase 1a's settings; its point predictions match
`harness.walk_forward` exactly. At each refit, draws come from a normal around the optimum with
the inverse Hessian of the penalised weighted objective (200 draws, seed 20261210), and the
matrix is the mean over them. Paired against the point fit, as a share of the point fit's score
(negative is better):

| | full Laplace | half its covariance |
|---|---|---|
| 1X2 log loss | +0.066% [+0.030, +0.102] | +0.029% [+0.007, +0.052] |
| 1X2 RPS | +0.049% [+0.004, +0.094] | +0.019% [−0.012, +0.049] |
| O/U 2.5 log loss | **−0.110%** [−0.161, −0.059] | **−0.065%** [−0.097, −0.034] |
| BTTS log loss | −0.025% [−0.055, +0.006] | −0.015% [−0.036, +0.005] |
| total-goals CRPS | +0.031% [−0.030, +0.091] | −0.001% [−0.036, +0.033] |
| correct score log loss | +0.070% [+0.034, +0.107] | +0.022% [+0.003, +0.042] |

- O/U 2.5 improves in every season and every league, so the 0.05% bar is met.
- **But the gain is mostly a level shift, not better tails.** The point fits forecast over 2.5
  at 52.7% against 54.1% observed, and BTTS at 52.6% against 53.6%: the same "too few goals"
  as the five. Averaging over rate uncertainty widens the goals distribution, which lifts
  over 2.5 to 53.3%. Total-goals CRPS doesn't improve, and the correct score and 1X2 get
  worse. In full, 1X2's upper bound (+0.102%) is just over D59's +0.10%.
- Half the covariance (chosen on dev, which may be tuned on) keeps 1X2 within the bound, and
  O/U 2.5 improves in every league (the smallest gain −0.030%).
- Owner, 2026-12-10: "Size a level fix first".

**The level fix, sized the same day: it is D110, and the level is already right.** D110 already
covers the eight (group `eight`, W 90 days, K 3,000; live from 2026-12-14, O17). Its dev check on
2022-2023 (4,349 matches): O/U 2.5 −0.034% [−0.057, −0.012], BTTS −0.006%, total CRPS −0.024%,
with its factor between 0.990 and 1.013. Below 0.05%, because the point fits' mean is right.
On the 10,780 matches above:
- goals forecast 2.813 a match against 2.824 scored, and the variance about the forecast is
  close too (observed / forecast 0.976);
- the miss is the shape: by total goals, forecast against happened, 0: 7.0% / 6.4%, 1: 16.4 /
  16.0, 2: 23.8 / 23.5, 3: 21.5 / 22.2, 4: 15.2 / 16.4. Too many goalless games and blanks (home
  23.6% / 23.1%, away 30.8% / 29.7%), too few three- and four-goal games.

So a level fix can't add more than D110 already does, and B's gain is partial: the draws widen
the tails, which lifts over 2.5, but they don't remove the extra goalless games.

Owner, 2026-12-10: "Draft B at half width".

**B's acceptance (D125; drafted 2026-12-10 before building, approved 2026-12-10).**

*Why 1X2 is kept.* Route 2T (GATE_POLICY.md) needs 1X2 log loss and RPS no worse on the point
estimate. Plain half-width draws move 1X2 by +0.029% [+0.007, +0.052] on dev, so they would fail
it. As in D110, each served matrix's home wins, draws and away wins are rescaled to the point
fit's totals: 1X2 is exactly the point fit's, and only the goals inside each result move. The
same dev matches (10,780, 2019-2023), against the point fit:

| | half width, 1X2 kept | full width, 1X2 kept |
|---|---|---|
| 1X2 log loss, RPS | 0 (identical) | 0 (identical) |
| O/U 2.5 log loss | **−0.064%** [−0.091, −0.037] | −0.109% [−0.153, −0.065] |
| BTTS log loss | −0.018% [−0.039, +0.002] | −0.030% [−0.060, −0.000] |
| total-goals CRPS | −0.001% [−0.034, +0.032] | +0.030% [−0.027, +0.088] |
| correct score log loss | +0.013% [−0.006, +0.031] | +0.048% [+0.014, +0.083] |

- Half width, 1X2 kept: O/U 2.5 improves in every league (−0.030% to −0.088%) and every
  season (−0.014% to −0.126%). The worst league is +0.007% on BTTS and +0.051% on CRPS. Over 2.5's
  ECE goes from 0.0280 to 0.0268, BTTS's from 0.0287 to 0.0277.
- Full width fails route 2T on dev: its CRPS is worse on the point estimate.

*The model (challenger).* Each Phase 1a refit of an eight bundle as today
(`adatta.model.c2_live`), plus the Hessian of its penalised weighted objective at the optimum.
200 draws come from a normal with half the inverse Hessian (seed fixed per bundle and as-of);
ρ is clipped to its bounds. The served matrix is the mean of the draws' matrices, with its three
result blocks rescaled to the point fit's 1X2. The draws also give these leagues intervals,
which they lack today (D54).

*Dev, before any live window (local, committed code, no CI):*
1. route 2T on the pooled dev seasons: O/U 2.5 log loss and total CRPS better on the point
   estimate, each 95% upper bound below +0.10%; 1X2 identical (max difference under 1e-9);
2. no league worse than 1.0% on O/U 2.5, BTTS, CRPS or 1X2 log loss;
3. D85's calibration check on over 2.5 and BTTS;
4. the Hessian positive definite at every refit (any jitter needed is counted and reported);
5. leakage: 50 sampled refits, each using only matches final by its as-of (the point fit's
   own rows; the draws add no data);
6. the point path reproduces `harness.walk_forward` exactly (done in the sizing).

*Live (after D110's second look, choice 2):* the eight's warm top-flight matches, kickoffs from the first
Monday after both the dev pass and the gate file (`config/c2_laplace_gate.yml`), over half a
season (D59). Since D110's second look is in June 2027, the window opens with the 2027-28
seasons. A shadow table stores B's T-24h forecasts. The comparison is with whatever is served
then: the point fit with D110's level if O17 passed, else without; B is applied on top in the
same way. Route 2T at 95%, plus checks 2 and 3. Read once.

*Detectable gain.* Half a season is about 1,080 matches (2,150 a season across the eight).
Scaling dev's intervals, O/U 2.5's half-width is about ±0.085% and CRPS's about ±0.105%. O/U 2.5
should pass comfortably, at an expected −0.064%. **CRPS is the weak point:** its expected effect
is about zero, so it needs an observed gain of at least 0.005%, which is roughly an even chance.
A longer window doesn't change that, because the requirement is on the point estimate.

*Serving, on a live pass:* through `adatta.sim.c2_serve` for the eight, after the open tests that
read the C2 forecasts (none today). Wave A's nine and later waves each get their own dev check
before the same form is used.

*Cost:* 0 API requests and no money. About a day to build (code, tests, shadow table, gate file);
the dev run is local and takes minutes.

**Owner choices (D125):**
1. **Form:**
   - (a) half width, 1X2 kept **(recommended: passes route 2T on dev, about an even chance live)**;
   - (b) full width, 1X2 kept (larger O/U gain, but fails route 2T on CRPS on dev);
   - (c) stop B here (D110 covers the level; the goalless excess is left for later).
2. **Live window:**
   - (a) after D110's second look, so from the 2027-28 seasons, with no overlap with O17
     **(recommended)**;
   - (b) straight after the dev pass, one family with O17 at 97.5% each (O17's gate amended
     before its first look on 2027-03-02).
3. **Window length:**
   - (a) half a season **(recommended, D59's default)**;
   - (b) a full season (tighter on O/U 2.5; CRPS stays about even).

Owner, 2026-12-10: "Approve", the recommended choice in each: (1) (a) half width, 1X2 kept;
(2) (a) the live window after D110's second look; (3) (a) half a season.

**B's dev check (D125), 2026-12-10: pass** (TEST_REGISTER row 78; `python -m
adatta.eval.c2_laplace dev`, reports/c2_laplace/dev/20261210T123132Z). Built:
`adatta/model/laplace.py` (training rows as `c2_live.fit_as_of`, the Hessian by central
differences of the analytic gradient, seeded draws, the mean matrix with 1X2 kept), and
`adatta/eval/c2_laplace.py` (the checks), with 7 tests (`tests/test_c2_laplace.py`). c2_live and
dixon_coles are unchanged, so the served fits and their hashes are too. Each refit is the served
cold fit, `fit_as_of`; the sizing used the weekly grid's warm starts, hence small differences.
On 10,780 warm matches:
1. route 2T: O/U 2.5 log loss −0.071% [−0.098%, −0.043%]; total CRPS −0.004% [−0.037%, +0.028%];
   1X2 identical (largest difference 0). Pass;
2. all 32 league checks within 1.0% (worst: Austria's CRPS, +0.086%). Pass;
3. D85: over 2.5 slope 0.624 [0.529, 0.718] (point 0.612), bias −0.011; BTTS slope 0.442
   (point 0.434), bias −0.011. Pass on both;
4. the Hessian was positive definite at all 1,325 refits, with no jitter;
5. leakage: 0 of 50 sampled refits.
Reported: BTTS −0.022% [−0.042%, −0.001%]. Over 2.5 is forecast at 53.0% against 52.7% for the
point fit, with 54.1% observed.

Both fits' over 2.5 and BTTS slopes are well below 1 (0.61 and 0.43): their goals-market
probabilities are too spread out, and the draws hardly change that. This is a finding for later,
not a part of D125.

**Next for B:** the live window opens after D110's second look (June 2027), so with the 2027-28
seasons. Before then: the gate file `config/c2_laplace_gate.yml` and a shadow table for B's
T-24h forecasts, both built before the window, nothing served.

**B's live gate and shadow (2026-12-12, before any live shadow forecast).** The gate is
`config/c2_laplace_gate.yml`, never edited after it.
- **Window:** kickoffs from Monday 2027-06-21 (the first Monday after D110's second look) to
  before 2028-01-01, season 2027, warm matches. Read once, on or after 2028-01-08. This is half a
  season: 1,085 of the eight's 2,111 matches of 2025-26 kicked off from 21 June to 31 December.
- **Draws:** `serve.yml` gains a step after the C2 refits (`adatta.model.c2_laplace_live`,
  seconds each). Beside each passing refit of an eight bundle, from the week before the window,
  it repeats the refit from the same rows and stores its draws. If the repeated fit differs from
  the served one (other rows or another optimum), or the Hessian can't be made positive
  definite, the draws are recorded as failed and write no pair.
- **Pairs:** the capture tick writes one pair per in-scope fixture inside the T-24h window
  (`adatta.sim.c2_laplace_shadow`, table `c2_laplace_shadow`, not shown): B's matrix (1X2
  kept) and the point fit's, from the served refit. A fixture whose refit has no passing draws
  is counted, never imputed.
- **Comparator:** whatever is served then. If O17 passed for the eight, D110's level (90 days,
  k 3000) is applied to both arms at the reading, from the same refit; otherwise both are read
  as stored.
- **Gate:** route 2T at 95% (O/U 2.5 log loss and total CRPS better, each upper bound under
  +0.10%; 1X2 identical), no league worse than 1.0% on O/U 2.5, BTTS, CRPS or 1X2 log loss,
  D85 on over 2.5 and BTTS, and pairs only from passing draws. Power as stated above: O/U 2.5
  should pass; CRPS is about an even chance.
- **Checked on today's data:** draws beside the latest served Portugal and Denmark refits repeat
  them exactly (parameters to 1e-11), with no jitter, in about a second each. The training hash
  can't be compared across machines: it hashes raw array bytes, so the check compares teams,
  counts and parameters instead.

**A built (2026-12-13), dev run not yet dispatched.** The acceptance is fixed in
`config/goal_walk_dev.yml` before the run (checks 1-7 above, made concrete).
- **The model** (`adatta/model/goal_walk.py`): P's strength_open build with xG, with
  `mu_league[l]` replaced by `level[l, m]`. `level[l, 0]` has today's prior; each month adds
  `sigma_level[l] * z`, with `sigma_level ~ HalfNormal(0.03)`. A training match reads its
  league's level in its weekly step's month (the month of the step's Thursday). Empty months
  drift on the prior. The deterministic `mu_league` is the level in the as-of's month, so
  prediction, scoring and the fit cache read it as they read P's level.
- **P is untouched.** `team_strength.py` is in every fit hash, so the walk copies P's build
  rather than changing it. Built with the walk off, it gives P's log density exactly; with the
  walk on, the only extra terms are the walk's own priors (`tests/test_goal_walk_model.py`,
  run on CI with the model tests). P's fit hash is unchanged (`efa6d7d31585afb4`). The walk's
  specs (`RunSpec(goal_walk=True)`, model `phase1b_strength_open_xg_gw`) hash
  `goal_walk.py` too, so its refits are cached apart.
- **The dev run** (workflow `goal_walk.yml`, manual, never on a Monday, no other backtest
  running):
  - P's weekly walk-forward on the five bundles' dev seasons, 2,000 draws, each
    bundle-season in two parts (50 jobs, at most 18 at once).
  - Then one audit refit per bundle and season (25 jobs) at the walk's prior and at its
    scale halved and doubled.
  - Then `python -m adatta.eval.goal_walk dev`, which pairs W's warm targets one for one
    with P's run 43421580602 (18,682 warm matches, 928 refits) and applies checks 1-7.
- **How check 6 is made concrete:**
  - Convergence: the share of weekly refits passing R-hat, ESS and divergences must be at
    least P's share minus 2 points (D68's rule).
  - Identifiability: |corr| of each league's as-of level with its teams' mean attack must
    be at most 0.9 at every refit.
  - The audits judge identifiability, the PPC (dispersion a warning) and prior sensitivity.
    Their convergence is reported only.
- **Detectable gain:** about ±0.05% on O/U 2.5 at this size, so a gain of about 0.05% or more
  passes check 1; D110's −0.135% on the five is the scale to expect.
- **Smoke runs (local, Docker, England, before any dev run):**
  - The first 2022-23 refit (as of 2022-07-25) at 500 draws: the walk fitted in 674 s
    against P's 516 s (1.31×). Both had R-hat just over 1.01 at that size (1.017, 1.019) and
    no divergences.
  - P's slowest half bundle-season in run 43421580602 (Spain 2022) took 3.4 h of fitting, so
    the walk's should take about 4.5 h, inside the 6-hour job. A job that times out keeps its
    cached refits, and a re-dispatch fits only the rest.
  - The audit at 200 draws (England 2022): identifiability −0.03 in both leagues, every PPC
    statistic inside its band, and prior sensitivity 0.50 and 0.37 posterior sds under the
    halved and doubled scale. R-hat and ESS are short at 200 draws, which is reported only.

**B's holdout read (D167, drafted 2026-12-29; owner: "Draft O28"; approved 2026-12-29).** Under D165,
O28 (B, the Laplace draws on the eight C2 top flights) is judged once now on the eight's
holdout, instead of a live window from June 2027 read in January 2028.

*Why it qualifies (D165 rule 1):*
- B's form was fixed and passed on dev on 2026-12-10 (row 78): half the inverse Hessian, 200
  draws, seed 20261210, 1X2 kept. Nothing changes.
- What prompted it was dev and D81's window (i) (2026/27 to date: 10 of 26 derived markets pass
  on C2), never a holdout result.
- The eight's holdout (opening `c2`: 2024/25 and 2025/26) was opened once, on 2026-11-26, for
  Phase 1b (run 45837877281), never for B. This would be its first D165 read: 95%.

*The read, once (local, no CI, committed code):*
- **Matches:** the eight's warm top-flight matches of 2024/25 and 2025/26, about 4,200
  (2,111 in 2025/26; second tiers are training rows only, D49). Weekly Phase 1a refits as
  served (`c2_live`), each with its draws, exactly as on dev; B against the point fit of the
  same refit.
- **Checks (O28's, unchanged):**
  1. O/U 2.5 log loss and total-goals CRPS better on the point estimate, each paired 95% upper
     bound below +0.10%; 1X2 identical (under 1e-9);
  2. no league credibly worse than 1.0% on O/U 2.5, BTTS, CRPS or 1X2 log loss (D164: a league
     that fails is left on the point fit, the rest judged without it);
  3. D85's calibration check on over 2.5 and BTTS;
  4. the Hessian positive definite at every refit (jitter counted);
  5. leakage: 50 sampled refits use only matches final by their as-of.
- **Comparator:** the point fit, as served on those seasons. D110 isn't applied: O17 hasn't
  been read, and its level isn't served.
- **Gate and register, written before the claim:** `config/c2_laplace_holdout_gate.yml`,
  register O59; O28's row notes the re-route. The claim registers the read in the `c2` tally
  (`holdout.claim_reread`), and the verdict is stored once and never re-read.

*Detectable gain, before any score.* Scaling dev's intervals (10,780 matches) to about 4,200:
O/U 2.5's half-width is about ±0.043% and CRPS's about ±0.053%. O/U 2.5 should pass at dev's
−0.064% (its upper bound under +0.10% for any observed gain). **CRPS is again the weak
point:** dev's −0.001% is about zero, and the point estimate must be below 0, roughly an even
chance. Pass chance about 0.45 to 0.5, the same as the planned live window, but now.

*Cost:* 0 API requests, no money. About half a day to build (a holdout stage in
`adatta.eval.c2_laplace`, the gate file, tests). The run is local, under an hour, not on a
Monday, after D166's judge (one backtest at a time).

*The conflict with O17, raised.* O17's read rebuilds each served T-24h forecast of the eight
from the Phase 1a refit and stops if O/U 2.5 or BTTS differ from the stored rows. If B is
served for the eight before O17 is read, that read stops. O17 has pairs but no score yet.

**Owner choices (D167):**
1. **The read:** (a) once on the eight's holdout now, as above **(recommended)**; (b) leave
   O28 as registered (read in January 2028).
2. **If B passes:**
   - (a) serve B for the eight at once (goals markets only; 1X2 unchanged), and amend O17's
     read before its first look so that, for the eight, it rebuilds whatever was served (the
     point fit before the switch, B after, from the same refit and seed) and applies D110's
     level to it **(recommended: no wait; O17 still judges D110 against the served forecast)**;
   - (b) serve B after O17's eight group is decided (from 2 March 2027 if it passes at its
     first look, else after its last look in June 2027);
   - (c) don't serve; keep O28's live window as the decider.
3. **O28's live window after the read:** (a) it monitors only, like O33's (D165 rule 6)
   **(recommended)**; (b) close it.

Owner, 2026-12-29: "Approve D167", the recommended choice in each: (1) (a) read once on the
holdout now; (2) (a) if B passes, served for the eight at once with O17's read amended before
its first look; (3) (a) O28's live window then monitors only.

**Built 2026-12-29, not run.** `config/c2_laplace_holdout_gate.yml` (register O59, written
before the claim) and `python -m adatta.eval.c2_laplace holdout --run-id <id>`: it refuses on a
Monday or once a verdict is stored, checks the gate's interval against the read's tally rank,
registers the read in the `c2` tally (`holdout.claim_reread`, models `phase1a_c2_laplace` and
`phase1a_c2`), then scores every weekly refit of 2024/25 and 2025/26 with its draws, exactly as
on dev (`steps` takes the read's key; without it, dev seasons only). Checks 1-3 by O28's live
judge (D164's league rule), then checks 4 and 5 as on dev. The verdict goes to
`c2_laplace/holdout/verdict.json` (metrics only); match rows stay local. Three new tests. It
runs after D166's judge, one backtest at a time. Serving B and O17's amended read are built only
if B passes.

**Read 2026-12-29 (local run local-c2-laplace-20261229, once; `reports/c2_laplace/holdout/verdict.json`):
FAIL on check 1.** 4,259 warm matches of the eight, 557 weekly refits. B relative to the
point fit (negative is better):
- **Check 1 fails on total CRPS:** +0.044% [-0.006, +0.095] (the point estimate must be below
  0; dev had -0.001%). O/U 2.5 log loss -0.007% [-0.048, +0.035] passes; 1X2 identical (max
  difference 3e-16).
- **Check 2:** no league credibly worse than 1.0%, none dropped. Denmark's Superliga (218)
  BTTS +0.151% [+0.043, +0.260] is the only interval above 0.
- **Check 3 passes:** D85 on over 2.5 (slope 0.729, comparator 0.726) and BTTS (0.702 vs
  0.705; bias -0.0151 vs -0.0143).
- **Checks 4 and 5 pass:** no Hessian jittered in 557 refits; no leakage in 50.
- **Reported:** BTTS +0.022% [-0.010, +0.053]. Rates: over 2.5 B 53.0%, point 52.8%, happened
  54.1%; BTTS 52.7%, 52.7%, 54.2%.
- The run's commit reads `f5a0fff-dirty`: the tree held D166's uncommitted record (docs only).
- **What follows (D167):** B is not served; O17's read is not amended. O28's live window only
  monitors. A changed version would go to the fresh window. The c2 opening's D165 tally is now 1.

**A's dev run, 2026-12-15 (run 49493447012, against P's 43421580602): FAIL, on check 6
only.** 18,682 warm matches, 928 weekly refits. Relative to P (negative is better):
- 1: total-goals CRPS −0.192% [−0.297, −0.087]; O/U 2.5 log loss −0.184% [−0.296, −0.072].
  Pass.
- 2: 1X2 log loss +0.005% [−0.024, +0.035]; RPS −0.014% [−0.049, +0.021]. Pass.
- 3: BTTS log loss −0.100% [−0.186, −0.013]. Pass.
- 4: no league worse than 1.0% (the worst, 136 on O/U 2.5, +0.103%). Pass.
- 5: D85's calibration, O/U 2.5 (slope 0.954, P 0.971) and BTTS (0.856, P 0.856). Pass.
- 6: **fail.**
  - Weekly refits passing the gates: 94.1% against P's 99.2%. The rule needs at least 97.2%.
    W had 41 refits with R-hat over 1.01, 13 with divergences, and 1 each short on bulk and
    tail ESS; P had 7 over on R-hat and nothing else. 30 of W's 55 failures are Spain 2022,
    all R-hat between 1.011 and 1.018.
  - Identifiability: the largest |corr| was 0.256. Pass.
  - Audits: 23 of 25 pass. Spain 2022 and 2023 fail prior sensitivity under the halved scale
    (0.015): Segunda's step sd moves 1.03 and 1.01 posterior sds (the limit is 1.0). Its
    posterior there is about 0.04, above the prior's 0.03 scale. Under the doubled scale
    (0.06) it moves 0.64 and 0.53.
- 7: leakage, 0 of 50. Pass.

A's checks need every part to pass, so A's dev run fails as committed. Its live window does
not open on this run.

**A's second attempt (D128; drafted 2026-12-16, approved 2026-12-16: "Approve").** Owner, 2026-12-16:
"Draft a second attempt."
- **The model, W2:** A unchanged except sigma_level ~ HalfNormal(0.06), twice A's scale
  (backtest spec `goal_walk`, `walk_scale` 2, model `phase1b_strength_open_xg_gw_w2`).
- **Why 0.06:** the data in Segunda want a step near 0.04, which 0.03's halving squeezes.
  This choice reads A's audits: A's doubled-scale audit is already a fit at 0.06, and all 25
  passed. So W2's halving check (0.03 against 0.06) repeats a comparison already read; only
  the doubling (0.12) is fresh. That is allowed on dev, and is stated here so it is not
  mistaken for an independent pass. The live window stays the real test.
- **The redo, both sides (D73's standard second attempt, as A3, P3-j and C1 v2):** every
  weekly refit failing R-hat, ESS or divergences is refitted once at target_accept 0.99 and
  4,000 draws, and the redone refit (diagnostics and predictions) replaces the first. P's 7
  failing refits in 43421580602 get the same redo, so check 6 compares like with like.
- **Acceptance:** `config/goal_walk_dev2.yml`, A's seven checks with every threshold
  unchanged, on W2's own run, judged once.
- **To build (about half a day):**
  - `goal_walk audit --walk-scale`, so the audit's prior and its halving and doubling are
    relative to W2's scale;
  - a redo stage: list each run's failing refits, refit them once with the redo settings,
    and merge them into the run (as `cards.merge_redo`);
  - `eval.goal_walk dev --gate config/goal_walk_dev2.yml`, reading both runs with their
    redos;
  - `goal_walk.yml` inputs for the walk scale and the redo stage.
- **Cost:** 0 API requests, no money. One CI run of about 10 hours (A's took 9.6 h), plus
  about 2-3 hours of redo, not on a Monday, with no other backtest running.
- **If W2 passes:** the live gate (`config/goal_walk_gate.yml`) is drafted for approval, and
  the window opens after D110's second look, as D123 (2)(a). **If it fails:** A closes. There
  is no third attempt.

**Owner choices (D128):**
1. **Shape:**
   - (a) the wider prior and the redo on both sides **(recommended)**;
   - (b) the wider prior only, with no redo (the convergence gap may remain);
   - (c) close A now.
2. **The step's prior scale:**
   - (a) 0.06, twice A's **(recommended: the one scale A's audits already fitted)**;
   - (b) 0.05.

Owner, 2026-12-16: "Approve", the recommended choice in each: (1) (a) the wider prior and
the redo on both sides; (2) (a) 0.06.

**D128 built, 2026-12-16:**
- `backtest run --only DATES --only-tag TAG --target-accept X`: refits only the listed as-of
  dates (every one must be in the plan) into a part tagged so a redo's chunks never collide.
- `goal_walk audit --walk-scale 2`: the audit at W2's prior, halved and doubled from it; the
  report records its scale, and the judge refuses an audit at another scale than the gate's.
- `eval.goal_walk failing --base RUN --gate config/goal_walk_dev2.yml`: the redo's matrix,
  every failing refit of W2's run and of P's 43421580602, in jobs of at most 6, in date order.
  Read on A's run in place of W2's, it finds A's 55 and P's 7.
- `eval.goal_walk dev --gate config/goal_walk_dev2.yml --redo REDO_RUN`: rebuilds that plan,
  puts each redone refit's rows in place of the first fit's (the same targets, or it stops)
  and applies checks 1-7 once. A gate with a redo refuses to be judged without one.
- `goal_walk.yml`: stage `dev` (inputs `walk_scale` 2, `assemble` false for W2), then stage
  `redo` with `base` = the dev run (plan, redo, judge).

**W2's dev run, 2026-12-17 (run 49764289427, redo 49876088278, against P's 43421580602):
PASS, judged once.** 18,682 warm matches, 928 weekly refits. The redo refitted W2's 151
failing refits and P's 7. Relative to P (negative is better):
- 1: total-goals CRPS −0.179% [−0.292, −0.066]; O/U 2.5 log loss −0.176% [−0.297, −0.055].
  Pass.
- 2: 1X2 log loss +0.010% [−0.022, +0.041]; RPS −0.011% [−0.047, +0.025]. Pass.
- 3: BTTS log loss −0.100% [−0.193, −0.006]. Pass.
- 4: no league worse than 1.0% (the worst, 136 on total-goals CRPS, +0.126%). Pass.
- 5: D85's calibration, O/U 2.5 (slope 0.948 [0.867, 1.028], P 0.971) and BTTS (0.850
  [0.732, 0.969], P 0.856); bias within tolerance on both. Pass.
- 6: weekly refits passing the gates after the redo, W2 100% and P 100%; identifiability,
  largest |corr| 0.248; all 25 audits at W2's scale pass. Pass.
- 7: leakage, 0 of 50. Pass.

As stated in the draft, the audits' halving (0.03) repeats a comparison A's audits already
read, so the live window is the real test. Next, per D123 (2)(a): `config/goal_walk_gate.yml`
is drafted for approval, and the window opens after D110's second look (after 15 June 2027).

**A's live gate (D137; drafted 2026-12-17, before any live W2 forecast).** Owner, 2026-12-17:
"draft the goal walk live gate". The draft is `config/goal_walk_gate.yml` (register O33 on
approval). D123 fixed the shape: the five bundles' warm league matches at T-24h, from the
first Monday after D110's second look (21 June 2027), against whatever is served then, with
checks 1-5 at 95%. What is new here:
- **The window is too short at half a season.** Dev's paired intervals, scaled to the live
  count (about 1,800 warm matches a half-season), give O/U 2.5 a 95% half-width near ±0.39%
  against dev's gain of 0.176%. Simulated from dev's intervals, checks 1-3 together pass:

  | window | at dev's gain | at half of it | at no totals gain |
  |---|---|---|---|
  | half a season (D59's default) | 0.08 | 0.04 | 0.02 |
  | one season, two looks | 0.27 | 0.12 | 0.04 |
  | two seasons, four looks | 0.66 | 0.34 | 0.10 |

  "No totals gain" can still pass: route 2T is a non-inferiority test with a +0.10% margin.
  O/U 2.5's smallest gain that passes at 80% power is about 0.30% over one season and about
  0.20% over two. So, as GATE_POLICY's power rule requires, the draft names a longer window.
- **Looks (D135):** one after each half-season, at O'Brien-Fleming intervals (99.99%,
  99.58%, 98.06%, 95.70%). A large gain can pass early; the last look is almost a plain 95%.
- **Checks at each look:** D123's 1-5 (route 2T on O/U 2.5 and CRPS; 1X2 log loss and RPS
  upper bounds under +0.10%; BTTS no worse; no league credibly worse than 1.0% (D135); D85
  on over 2.5 and BTTS), plus 6: W2's weekly live refits pass the gates (after D128's redo
  and D135's divergence allowance) at least as often as the served refits, minus 2 points.
- **D110 if O17 passes for the five:** the comparator is then the served model with D110's
  level, and W2 is judged without it (D123: D110 sits on the new model only after a fresh
  dev check). D110's dev gain on the five (−0.135% on O/U 2.5) is most of W2's (−0.176%), so
  W2's live gain may be about half of dev's or less: about 0.34 over two seasons.
- **To build before 21 June 2027 (about two days):** W2's weekly live refit for the five in
  CI beside the served refit (with the redo), a `goal_walk_shadow` table and capture step
  writing T-24h pairs, and the look judge. *(2026-12-27: the look judge is built,
  `adatta.eval.goal_walk.judge_look`, with D135's credible check 4; the rest is still to
  build. docs/GATE_POLICY.md "D164".)* 0 API requests, no money; CI minutes are free on
  the public repo. *(2026-12-28: built; see "A's live pieces, built" below.)*
- **Other open tests:** O17 closes before the window opens, so there is no family (D70). No
  other registered test reads the five's goals markets in those dates. O1, O12 and O13 still
  decide when the walk could be served.

**Owner choices (D137):**
1. **Window:**
   - (a) two seasons, 2027/28 and 2028/29 (kickoffs 21 June 2027 to 30 June 2029), four
     looks **(recommended: the only length with a better than even chance at dev's gain)**;
   - (b) one season, 2027/28, two looks (about 0.27);
   - (c) half a season, D59's default (about 0.08);
   - (d) close A now: the live test is long for a gain this size.
2. **If O17 passes for the five:**
   - (a) as D123: W2 against the served model with D110 **(recommended: it tests what
     would actually replace today's forecasts)**;
   - (b) D110's level applied to both arms from the same refit, as O28 does, testing
     whether the walk adds to D110.

Owner, 2026-12-17: "Approve D137", the recommended choice in each: (1) (a) two seasons with
four looks; (2) (a) W2 against the served model with D110. Register O33. The live refit,
shadow table and judge are built before 21 June 2027.

**A's live pieces, built 2026-12-28 (owner: "Build O33 now"), before any live W2 forecast.**
Nothing in `config/goal_walk_gate.yml` changed; nothing runs before the window.
- **W2's live refit** (`adatta.model.goal_walk_live`, serve.yml job `goal_walk` after P's
  refits): W2 is P's production spec with the walk at the gate's `walk_scale` (its name is
  checked against the gate's `model`), fitted at the as-of time of every passing live P
  refit of the bundle, on P's own training rows (`same_training_as_p` recorded). A refit
  failing P's live gates is redone once at the gate's redo settings (0.99, 4,000 draws);
  after the redo D135's divergence allowance applies (`looks.divergences_ok`, each chain's
  count kept). A refit still failing is recorded `failed` and not used; a failed one is not
  retried. Refits are due from 14 June 2027 (a week before `opens`: the refit the first
  T-24h pairs read) to `closes`; before then the job prints that none is due. Rows:
  `model_run` component `d123a`, window `shadow`; draws under `serving/goal_walk/`.
- **The pairs** (`adatta.sim.goal_walk_shadow`, in the capture tick; table `goal_walk_shadow`,
  migration 0033): for each regular-season league fixture of the five kicking off in
  [`opens`, `closes`), once, 24 to 20 hours before kickoff, the served arm is P's latest
  passing live refit projected as serving projects it at T-24h (`serve.latest_refits`,
  `fixture_matrices` with the same walk; lineup J is served only at T-60m and close), and
  the W2 arm is W2's refit of that same as-of. No W2 refit of the served as-of: no pair,
  counted. Each row keeps its warm flag (both sides at the warm-up count in the served
  refit). Numpy only; the API never reads the table (a test).
- **D110 if O17 passes for the five:** serving does not apply D110's level today. If it is
  ever served at T-24h, the served arm must take its matrix from that same serving code
  before the window opens, so the pairs keep comparing W2 with what was served.
- **The look** (`python -m adatta.eval.goal_walk look`): the first look not yet read
  (`looks.due`: refused before its `opens_after`, after a pass, or once all are read), its
  warm finished pairs kicking off before its `final_by` (unpaired and cold counted, never
  imputed), W2's and the served refits up to then, `judge_look` (refused below
  `min_matches`); the look's marker is stored before the verdict is written
  (`goal_walk/live/<look>.json`; match rows local only). Check 6 now reads each live
  refit's recorded pass (W2's with D135's allowance after the redo, P's at its live gates)
  where the frame has it; the dev judge is unchanged.
- **Rehearsal** (`goal_walk_rehearse.yml`, manual): one W2 fit at a bundle's latest passing P
  refit, diagnostics printed, nothing stored and no row written, so it never reaches the
  test. To run once before June (not yet run).
- Tests: `tests/test_goal_walk_live.py` (the spec is the gate's; the redo's allowance and
  none on the first fit; refits follow P's inside the range and are not retried; one pair per
  fixture from the same as-of, never another's; no pair counted; nothing outside the window;
  check 6 on the recorded pass; the API never reads the table).

**Ranges for the leagues that show a single number (D153; drafted 2026-12-21 before
building; approved the same day).** Owner, 2026-12-21: "Show uncertainty in more leagues".

*Today.* 96 leagues are served by Phase 1a's point fit and show one number: the C2 eight, 60 men's
leagues of waves A to D, 20 women's and 8 youth. The five bundles and the internationals show a
90% range beside each 1X2 number. D54 left ranges out for the eight.

*Two different things.* D125 changes the forecasts: its draws move the goals markets, and O28 judges
that live, in January 2028. This draft changes no forecast. It puts a range beside the 1X2
numbers already served, so the test is whether the range is the right width.

*D125's draws are too narrow for that.* They use half the inverse Hessian, chosen for goals scores,
not for coverage. Sized on **made-up scores** over three bundles' real fixture lists (Portugal,
Poland, Japan; 960 pairs each; no real result judged), each side's attack and defence drifting
with a yearly sd of δ. The share of 90% ranges for a home win that hold the true chance, lowest
to highest of the three:

| | half (D125) | full | double |
|---|---|---|---|
| no drift | 85% to 92% | 97% to 98% | 100% |
| δ = 0.15 | 68% to 74% | 83% to 89% | 95% to 97% |
| δ = 0.30 | 48% to 53% | 64% to 69% | 79% to 84% |
| mean width (points) | 16 to 19 | 23 to 26 | 32 to 37 |

So the width has to be fitted, and an honest range is wide: with some drift, about 12 to 18
points either side of the number shown.

*How a width can be checked on real results.* The true chance of a match is never seen, but a
team's summed miss is. Take a refit, and each team's next eight matches: the sum of (goal
difference − forecast) varies by the matches' own luck, which the forecast gives, plus the
error in the strengths. That excess over what the draws predict is the ratio **r** (1: the
draws are the right width). On made-up scores it finds the truth, within its noise: r from the
results 1.17 and 1.45 (se 0.5) where the truth was 1.17 and 1.32, and 4.13 and 3.58 (se 0.6 to 0.7)
where it was 3.25 and 3.85.

*The range (challenger).* D125's draws at a scale s in place of ½, one s for all 96 leagues,
s = r measured with full-width draws on dev 2019-2021. The range is the draws' 5% to 95% for home,
draw and away. **Every probability stays exactly the served one.** A number outside its own range
(the draws are not centred exactly on it) is counted, and the range is widened to hold it.

*Dev acceptance, stated before building* (dev 2019-2023; refits about every eight rounds; intervals
by a bootstrap over league-seasons):
1. on 2022-2023, not used to set s: r against the scaled draws, pooled, between 0.75 and 1.33, with
   its 95% interval holding 1;
2. each group (the eight, waves A, B, C and D, women, youth) not credibly off: a group fails if its r
   is outside 0.5 to 2 and its 95% interval excludes 1. A group that fails shows no range;
3. on made-up scores with the drift that gives s, 90% ranges hold the true home, draw and away chance
   86% to 94% of the time;
4. the served probabilities unchanged (largest difference 0), every Hessian positive definite or
   its league-week shown without a range, and leakage 0 of 50 refits.

Reported: r by league, and r for the five bundles' own ranges, which have never been checked this way.

*Power.* An r from 324 runs has a standard error of about 0.5. The check years hold about 12,000 runs
(96 leagues, 16 teams, four runs a season), so r's 95% interval is about ±0.16 pooled and ±0.4 for a
group of 15 leagues. The one league of wave C can't be judged alone; nor can any single league. The
runs of one match's two sides are not independent, so the true intervals will be a little wider.

*Live.* The same r on 2027's matches to 30 June, read once after 2027-07-07: about 3,000 runs, ±0.3.
It passes under dev check 1's rule; a fail takes the ranges down. No odds are read.

*Not touched:* D125's own test (O28), its draws and gate; the served fits; Bets and Edge, which would
keep using the single number for these leagues.

*Cost:* 0 API requests, no money. About a day to build; the dev run is local, one at a time, not on a
Monday, after the runs already booked for 22 and 23 December. Live, a few seconds a league a week.

**Owner choices (D153):**
1. **What:**
   - (a) ranges only, forecasts unchanged **(recommended)**;
   - (b) ranges, and D125's goals change tested on these leagues too. Its live test on the eight is
     about an even chance and is read in 2028, so this is early.
2. **Which leagues:**
   - (a) all 96 at once, one width **(recommended: one league or wave alone is too few to judge)**;
   - (b) the eight and wave A first (17 leagues; the pooled interval is then about ±0.4).
3. **When they show:**
   - (a) after the dev pass, with the live check in July 2027 able to take them down
     **(recommended: no forecast changes, so nothing is bet or scored on them)**;
   - (b) only after the live check.

Owner, 2026-12-21: "Approve D153", the recommended choice in each: (1) (a) ranges only; (2) (a)
all 96 at one width; (3) (a) shown after the dev pass, with the live check able to take them down.

**The check, built 2026-12-21, not run** (register O48; before any real result was compared with a
range): the gate `config/ranges_gate.yml`, the draws `adatta/model/ranges.py`, the checks
`adatta/eval/ranges.py` (`counts`, `dev`, `live`; dev and live are read once, never on a Monday),
tests `tests/test_ranges.py`. Two corrections to the draft, both before any score:
- **101 leagues, not 96.** The draft's count missed five that are served: the eight, 65 men's
  leagues of waves A to D, 20 women's and 8 youth. "All at once" covers them all.
- **The statistic.** The draft took a match's own luck from the forecast's variance. If goals vary
  more than the forecast says, that would read as uncertain strengths and make the ranges too wide.
  r now uses only products of two different matches of one side, so luck within a match cancels
  whatever its size. On made-up scores r is right (1.0) with ordinary luck and with half as much
  again.

*Also set while building:* a parameter a refit did not estimate (a `no_home` league's home term, a
league with no match in the window) is held at its value; a side short of 10 matches of history
gets no range; a run needs at least 4 of its 8 matches with both sides warm.

*Power, restated.* From fixtures alone: 11,187 runs to set the width and 8,994 to check it (the draft
said 12,000). r's 95% half-width is about ±0.14 pooled, ±0.23 for wave D, and ±0.34 to ±0.61 for the
other groups, a little wider with the bootstrap over league-seasons. So check 2 only catches a group
whose ranges are far off. If one width were right in both periods, check 1 would pass about 85% of the
time, since the width itself is estimated.

*Rehearsal.* Coverage on made-up scores: 97% with no drift, 83% at a yearly drift of 0.2, for a width
of 1.3. On 2018, which no window judges, only times were read: about 3 seconds a league-season, so
the dev run should take about 10 minutes.

*Next:* the dev run, booked for 24 December (owner, 2026-12-21: "Run it Thursday"), after the runs booked for 22 and 23 December. If it
passes, the ranges are added to the weekly refits and the match pages.

**Dev read 2026-12-23, once, a day early (owner: "Both"; `reports/ranges/dev.json`, code 309917f):
FAILS, so no range is shown and the served numbers are unchanged.**
- **The width:** r 1.87 [1.63, 2.12] on 2019-2021 (10,785 runs): Phase 1a's own curvature is
  too narrow by that factor in variance, so the draws are scaled by 1.87.
- **Check 1 fails:** on 2022-2023 at that width, pooled r 1.35 [1.09, 1.65] (8,866 runs): outside
  0.75-1.33 and its interval excludes 1. Even at the fitted width the ranges would be too narrow
  on later seasons: the width is not stable.
- **Check 2 fails for the women's group:** r 2.55 [1.29, 4.09]. The other six pass: A 1.16, B 1.40,
  C 1.22, D 1.06, the eight 0.80, youth 1.06, each interval holding 1.
- **Check 3 passes:** on made-up scores a 90% range holds the truth 89.1% of the time at the drift
  (0.21 a year) that gives the fitted width. **Check 4 passes:** leakage 0 of 50. Refits without
  a range: 2 of 776 and 0 of 613.
- So one fixed width does not carry over; the live check is not run. A retest would be a new
  decision (for example a width that grows with the gap since the fit seasons).

**Ranges, a second form (D157; drafted 2026-12-23 before building).** Owner, 2026-12-23: "can we
get intervals for all probabilities not point estimates", then "Draft it".

*Today.* Of the next week's 138 forecast matches, 47 show a 90% range (the five bundles, the
internationals) and 91 show one number (the 101 Phase 1a leagues). D153's ranges failed dev, so
none is shown for these.

*What D153 found.* Its ranges were the fit's own curvature (the inverse Hessian) times one number.
That number had to be 1.87 on 2019-2021, and about 2.5 (1.87 × 1.35) on 2022-2023; the women's
leagues needed about 2.5 times more again. A multiple of the curvature says how precisely a fit
averaged the past (each match's weight halves in a year), not how far teams have moved since.
The first shrinks as data piles up; the second does not. So one multiple cannot carry over.

*The new form (challenger).* Each side's attack and defence get two sources of spread:
- the fit's own curvature, as fitted (multiple 1, not tuned);
- drift: each strength wanders as a random walk with a yearly sd τ. Its share is worked out from
  the fit's own match weights (a year's half-life lags the present) plus the time from the refit
  to the kickoff, so a match three weeks off gets a wider range than one tomorrow.

τ is the one number fitted: one for the men's leagues, one for the women's, on dev 2019-2021, by
the same statistic r as D153 (products of two different matches of a side, so a match's own luck
cancels). The range is the draws' 5% to 95% for home, draw and away. **Every probability stays
exactly the served one.** A number outside its own range is counted, and the range widened to hold it.

*Dev acceptance, stated before building* (dev 2019-2023, the same runs and refits as D153; a new
gate `config/ranges_drift_gate.yml`, D153's left as read):
1. on 2022-2023, r against the new ranges, pooled, between 0.75 and 1.33, its 95% interval holding 1;
2. each group (the eight, waves A, B, C and D, women, youth) not credibly off, as D153's check 2;
   a group that fails shows no range;
3. on made-up scores drifting at the fitted τ, 90% ranges hold the true home, draw and away chance
   86% to 94% of the time;
4. served probabilities unchanged, every Hessian positive definite or that league-week without a
   range, leakage 0 of 50 refits.

*The catch, said plainly.* 2022-2023 was D153's check years and has been seen; the new form was
chosen knowing D153 failed there. So a dev pass here is needed but not proof. The proof is live.

*Live, pre-registered* (written after dev, before any live score; register O52): the same r on
kickoffs 2027-01-11 to 2027-06-30 (about 3,000 runs, ±0.3), read once after 2027-07-07, by check
1's and check 2's rules. A fail takes a group's ranges down. No odds are read. The holdout seasons
(2024-2025) are never read.

*Power.* About 11,000 runs fit τ and 9,000 check it: pooled ±0.14; women's about ±0.6 at dev
(973 runs), so check 2 only catches a group far off.

*Not touched:* D125 and O28, the served fits, the five bundles' own ranges, Bets and Edge (single
numbers still).

*Cost:* 0 API requests, no money. About half a day to build (D153's code with the drift term
added); the dev run about 15 minutes, local, one at a time, not on a Monday, after D154's (25
December). Live, a few seconds a league a week.

**Owner choices (D157):**
1. **Form:**
   - (a) the fit's own curvature plus drift, one τ for men, one for women **(recommended:
     the women's leagues were far off alone)**;
   - (b) the same with one τ for all;
   - (c) D153's multiple, fitted per group (the eight, A, B, C, D, women, youth).
2. **When they show:**
   - (a) after a dev pass, labelled "checked on past seasons, live check July 2027", with the
     live read able to take them down **(recommended: no forecast changes, nothing bet or scored
     on them)**;
   - (b) only after the live read in July 2027.
3. **Live window:**
   - (a) kickoffs 2027-01-11 to 2027-06-30, read once after 2027-07-07 **(recommended: the
     default half-season)**;
   - (b) to 2027-12-31: more calendar-year leagues, read in January 2028.

Owner, 2026-12-23: "Approve D157", the recommended choice in each: (1) (a) drift, one τ for men and
one for women; (2) (a) shown after a dev pass, labelled, with the live read able to take them down;
(3) (a) live kickoffs 2027-01-11 to 2027-06-30, read once after 2027-07-07.

**The check, built 2026-12-23, not run** (register O52; before any real result was compared with
one of these ranges): the gate `config/ranges_drift_gate.yml`, the draws
`adatta/model/ranges_drift.py`, the checks `adatta/eval/ranges_drift.py` (`counts`, `dev`, `live`;
dev and live read once, never on a Monday), tests `tests/test_ranges_drift.py`. D153's gate and
code are left as read. Two corrections to the draft, both before any score:
- **The fit's own noise is the sandwich, not the inverse Hessian.** These fits weight each match by
  its age (half-life a year). For such a fit H⁻¹ overstates its own noise; the right spread is
  H⁻¹JH⁻¹, with J the likelihood's curvature at the weights squared. D153's own made-up scores
  showed it (full-width draws twice too wide with no drift, r 0.49). Rehearsed on made-up scores
  only: with H⁻¹ a 90% range held the truth 95% to 97% of the time; with the sandwich, 85% to 95%
  over Portugal, Poland and England's women at drifts 0, 0.15 and 0.3. The down-weighting is there
  for drift, which the drift term now carries, so nothing is counted twice.
- **132 leagues, not 101.** The 31 second divisions served since 2026-12-23 are Phase 1a point fits
  too, in their own group ("second"); England's women's Championship goes with the women.

*Counts, from fixtures alone:* 14,685 runs to fit the drift and 11,859 to check it (eight 948,
A 1,042, B 1,498, C 468, D 3,241, women 1,055, youth 789, second 2,818 check runs). *Times,* on
2018, which no window judges: about 4 seconds a league-season, so the dev run takes about 25
minutes.

*Next:* the dev run, once, after D154's on 25 December, not on a Monday, on the owner's word. If
it passes, the ranges go on the weekly refits and the match pages, labelled "checked on past
seasons, live check July 2027".

**Dev check run 2026-12-25 (owner moved it from Saturday: "proceed with all"; once, local, 4
workers; verdict in the store as `ranges_drift/dev.json`): PASS.** The drift's yearly sd, fitted on
2019-2021: men 0.209 [0.193, 0.227] (13,265 runs; the fit's own curvature alone gives r 3.67),
women 0.311 [0.248, 0.377] (815 runs; curvature alone r 5.72). Checked on 2022-2023 with those
taus (r = what was seen over what the range expects; 1 is right):

| check | result |
|---|---|
| 1 pooled r in [0.75, 1.33], interval holds 1 | r 1.08 [0.92, 1.26], 11,572 runs: pass |
| 2 no group outside [0.5, 2.0] with its interval excluding 1 | A 0.95 [0.67, 1.29]; B 1.25 [0.95, 1.60]; C 1.37 [0.96, 1.76]; D 1.01 [0.77, 1.27]; eight 0.59 [0.32, 0.83]; second 1.19 [0.98, 1.42]; women 1.12 [0.59, 1.79]; youth 1.14 [0.72, 1.52]: all pass |
| 3 a 90% range holds made-up truth 86-94% of the time | 90.2%: pass |
| 4 leakage | 0 of 50 refits: pass |

Reading: the drift carries what D153's fixed multiple could not (curvature alone was 3.7 to 5.7
times too narrow); pooled the ranges are about right. The eight C2 top flights' ranges are on the
wide side (r 0.59, inside the gate but its interval excludes 1); B and C lean narrow. 2022-2023
was seen by D153, so this pass is needed, not proof: the live check (kickoffs 2027-01-11 to
2027-06-30, read once from 2027-07-08) decides, and a group that fails it loses its ranges.
Nothing is shown yet: per the owner's choice (2) the ranges go on the 132 leagues' match pages
labelled "checked on past seasons, live check July 2027", on the owner's word.

**Shown, 2026-12-25 (owner: "Show the ranges").** `adatta/model/ranges_live.py`, a new last
step of the Monday serve run (`refit`, after every family's refit): for each served refit of the
leagues D157 showed (its failed groups none), the curvature draws (the sandwich at the refit's own
training rows, 200 draws, the dev check's seed) and each side's lag go to the store
(`ranges_drift/live/<model_run_id>.npz`). A refit whose training rows the dev check's loader
cannot rebuild (the same sides, match count and matches per side) gets none that week. Serving
(`c2_serve`) adds the drift walk on its own seeded stream, as the dev check did, and writes each
home, draw and away number's 5% to 95% range, widened to hold the number, with
`market_projection.interval_kind = 'drift'` (migration 0032) and the run's
`component_versions[bundle].ranges` naming D157 and the label.
- **Every probability exactly the served one** (a test compares with the same forecast served
  without draws). Only 1X2 carries a range; every other market stays one number.
- **No range** for a league D157 did not show, a blended league (D158 part 2), a side below the
  warm-up count (as the check), or a week without draws.
- **The match page** says "point forecast; home, draw and away with a 90% range, checked on past
  seasons, live check July 2027", and its Intervals note says which markets carry one.
- **Bets and Edge** stay on the single numbers: these forecasts are still the baseline model
  there, and Edge's width table reads no range from them. The sealed tests read no range.
- **The live read (O52)** refits on its own, so nothing served feeds it; a group that fails it
  loses its ranges.
- **This week** (refits of 2026-12-21): 117 bundles stored, 12.5 MB; 8 skipped (results came in
  after the refit: England PL2, Indonesia 2, Italy Primavera 1, Japan 2, Poland U19, Russia
  youth, Tunisia 2, Vietnam 2) and San Marino (no passing refit). Rehearsed on the next 7 days,
  rolled back: 182 of 255 fixtures ranged (the rest blended), every number inside its range,
  median width 30 points (10% to 90%: 11 to 39). A forecast already written gets its range at
  its next milestone.
- **The four youth club bundles, 2026-12-28.** England PL2, Italy Primavera 1, Poland U19 and
  Russia youth were skipped again on the refits of 2026-12-28, so late results were not the
  cause. A youth refit adds each renamed side as a copy of the side it was trained as
  (`youth_live.with_aliases`: 27, 20, 2 and 2 copies), so its side list was longer than the
  training rows'. The draws and the drift walk are now taken on the trained sides, as the dev
  check's, and each copy takes its side's (`Stored.src`). A refit whose extra sides are not
  exact copies is still skipped. Dry run on that week's refits, nothing written: the four would
  be stored, none skipped. They get their draws at the next serve run.

**A's holdout read (D166, drafted 2026-12-28; owner: "Draft O33's read"; not approved).**
D165 lets a challenger fixed on dev read an opened holdout once. W2 qualifies:
- **Fixed on dev:** its form, prior (σ ~ HalfNormal(0.06)), redo and checks were fixed by
  D128 and passed on dev (run 49764289427, redo 49876088278, 2026-12-17). Nothing is changed.
- **Not prompted by a holdout result:** section 11's case rests on dev 2022-2023 (too few
  goals, the home side blanking too often) and the live market gap of 13 Nov to 7 Dec 2026.
  The five's holdout (2024/25, 2025/26) was opened for P (2026-11-11) and P2, never for W2.
- **Tally:** the first D165 read of the `phase1b` opening, so 95% (`holdout.claim_reread`).

**The read, once:**
- **Matches:** the five bundles' warm league matches of 2024/25 and 2025/26, about 7,400 (dev
  had 18,682 over five seasons). Nothing else reads those seasons.
- **Forecasts:** W2's weekly walk-forward refits on the holdout seasons as on dev, failing
  refits redone once at target_accept 0.99 and 4,000 draws (D128), against P's holdout run
  (the 2026-11-11 opening's refits, P's failing ones redone the same way, as on dev). Each
  match's forecast is the last weekly refit before its kickoff.
- **Checks:** O33's six, unchanged in their thresholds, at 95% (one read, no looks):
  route 2T on O/U 2.5 log loss and total CRPS; 1X2 log loss and RPS upper bounds below
  +0.10%; BTTS no worse on the point estimate; no league credibly worse than 1.0% (D135,
  D164: a league credibly worse is dropped and left on P, the rest judged), a league under
  D163's minimum size not checked; D85's calibration on over 2.5 and BTTS; refit gates and
  identifiability (check 6).
- **Power, stated before any score:** about the same as O33's two-season window: checks 1-3
  together pass with probability about 0.66 at dev's gain, 0.34 at half of it; O/U 2.5's
  smallest gain passing at 80% power about 0.20% (dev's 0.176%).
- **Cost:** GitHub CI only, a new `holdout` stage in `goal_walk.yml` (dev's five seasons took
  about 9 hours plus 5.7 for the redo; two seasons about 6 hours in all). 0 API requests, no
  money. Not on a Monday, nothing else backtest-type running, the judge not landing on a
  Monday.
- **After the read:** O33's live window no longer decides. Its pairs are still written from
  21 June 2027 and monitor W2 if it is served; a clear live failure is raised to the owner.
  If W2 fails, A is closed for the five on this form; a changed version would be judged on
  the fresh window (2026/27 onwards) as a new challenger.

**Owner choices (D166):**
1. **Matches:** (a) the holdout, 2024/25 and 2025/26, alone **(recommended: no other test
   reads those seasons)**; (b) the holdout plus 2026/27 so far (about 9,200 matches), which
   shares dates with O17's live window on the same markets, so both would be judged at 97.5%
   as a family (D70), cancelling most of the extra matches' gain.
2. **If W2 passes:** (a) W2 served for the five at every milestone up to T-24h from the next
   Monday's refit; lineup J at T-60m and close moved onto W2 after O1's first look is read
   (after 2027-01-31), so O1's window keeps one base **(recommended)**; (b) W2 everywhere at
   once, J's offset applied on W2; (c) served only after O1, O12 and O13 are read, as D123
   said.

On approval: the gate file `config/goal_walk_holdout_gate.yml` and register row O58 written
before any score; the `holdout` stage, the read's claim (`claim_reread` on `phase1b`) and its
judge built with tests; then one run on GitHub.

**Approved 2026-12-28 (owner: "Approve D166"), the recommended choice in each. Built the same
day, not run:**
- `config/goal_walk_holdout_gate.yml` and register row O58, before any score; O33's row notes
  the re-route.
- `goal_walk.yml` stage `holdout`: `holdout_claim` (`python -m adatta.eval.goal_walk
  holdout-claim`: D165's `claim_reread` on the phase1b opening, refused if the rank's interval
  differs from the gate's) → `holdout_fit` (W2 and P on 2024 and 2025, five bundles, two parts
  each: 40 jobs) → `holdout_plan` and `holdout_redo` (every failing refit of either side once,
  D128) → `holdout_judge` (`goal_walk holdout`, refused on a Monday, without the claim, or once
  a verdict exists; the verdict goes to R2 at `goal_walk/holdout/verdict.json`, copied to
  reports/ by `holdout-report`, never recomputed).
- `backtest run --holdout RUN --reread` takes the key from `holdout.unlock_reread`; that key
  lists the models the read registered (W2 and P), which `backtest.run` accepts on the holdout
  seasons. Every other holdout path is unchanged.
- The judge (`goal_walk.judge_holdout`): O33's checks 1-5 at 95%, check 4 by D164 (a league
  credibly worse dropped, left on P, the rest judged without it; a league under 100 warm
  matches not checked) and check 6 on the refits after the redo.
- **Changed from the draft, raised to the owner before the run:** P is refitted in the same run
  beside W2 rather than taken from the 11 Nov opening: P's two stored holdout runs (11 and
  16 Nov) differ by up to 1.2 points on England's 1X2, so a stored run would not match W2's
  data and code. Twice the jobs, still free (about 6-10 CI hours).
- **Check 6 is stricter than O33's:** the backtest parts carry no per-chain divergences, so
  D135's allowance after the redo can't be applied. Both sides use the dev rule (0 divergences).
- Tests: `tests/test_goal_walk.py` (a league credibly worse dropped and the rest judged, a small
  league not checked, the read claimed first and read once, a gate at the wrong interval
  refused) and `tests/test_holdout.py` (a registered read scores its models only).

**Read 2026-12-29 (GitHub run 52413838792, once; `reports/goal_walk/holdout/verdict.json`):
FAIL on check 1.** 7,261 warm matches, 373 weekly refits; W2's failing refits redone once
(67, P's 0).
- **Check 1 (route 2T), fails:** total CRPS +0.030% [-0.131, +0.191], O/U 2.5 log loss
  +0.018% [-0.154, +0.190]. W2 is no better than P on goals in 2024/25 and 2025/26 (dev
  had O/U 2.5 -0.176%).
- **Check 2 passes:** 1X2 log loss -0.057% [-0.102, -0.011], RPS -0.083% [-0.139, -0.027].
- **Check 3 passes:** BTTS -0.056% [-0.184, +0.073].
- **Check 4:** no league credibly worse than 1.0%, none dropped, none under 100 matches.
  Two leagues are worse on total CRPS with intervals above 0 but well under 1.0%: Ligue 1
  (61) +0.706% [+0.128, +1.284] and Serie B (136) +0.275% [+0.072, +0.477].
- **Check 5 passes:** D85 on over 2.5 (slope 0.808, comparator 0.790; bias -0.0145 vs
  -0.0167) and BTTS (slope 0.646 vs 0.622; bias -0.0281 vs -0.0298).
- **Check 6 passes:** every refit of both sides passes the gates after the redo;
  identifiability max 0.230.
- **What follows (D166):** W2 is not served. A is closed for the five on this form; a changed
  version would be a new challenger judged on the fresh window (2026/27 on). O33's live window
  only monitors. The phase1b opening's D165 tally is now 1.

### 12. The goal level for the other Phase 1a leagues (D154, drafted 2026-12-22; approved 2026-12-22: "others are fine", the recommended choice in each)

Owner, 2026-12-22: "proceed with all 3" (after the goals check found the served forecasts expect
too few goals). Written before any adjusted forecast of these leagues is scored.

**Why.** D110's goal level (section 10) covers the five bundles and the eight C2 top flights only.
The other 93 Phase 1a leagues (D153's groups A, B, C, D, women and youth: families p6a, p6b, p6c,
p6d, p6e, wclub, youth) have nothing coming, and they use the same one-year half-life that lags
when scoring rises.
- **Scoring is up in every one of these families this season** (goals a match; the current season
  so far, then the last two full seasons): wave A 2.92 (2.75, 2.65); B 2.83 (2.75, 2.67); C 2.66
  (2.61, 2.52); D first half 2.68 (2.60, 2.56); D second half 2.64 (2.49, 2.59); women 3.19 (3.13,
  3.10); youth 3.71 (3.50, 3.52). A part season can differ from a whole one, so this is a reason
  to test, not proof.
- **Their own forecasts can't show it yet:** 145 of this season's matches with odds (wave A 100:
  over 2.5 came in 10 points above ours, ± 9.8; wave B 44: −1 ± 15). Most of these leagues
  started being served in December.
- **Past seasons show the mechanism:** the five bundles' dev forecasts were within noise except
  in 2023, when scoring rose (+3.0 ± 1.6 points on over 2.5).

**The adjustment:** D110's, unchanged (`adatta/sim/goal_level.py`): per league and refit, f from
the league's goals in the last W days against what the refit expects, the mean of Gamma(K + G,
K + E) for a point fit, and each score matrix tilted by f^(i + j) with home wins, draws and away
wins rescaled to their totals. **1X2 unchanged, so D153's ranges are unaffected;** only goals
markets move. No family module or config changes: the live read rebuilds the adjustment from the
stored refit that served each match, as O17's does.

**Acceptance (stated before building), per group, judged apart:**
- **Dev, once, local:** W in {90, 180, 365} and K in {300, 1000, 3000} chosen by the likelihood of
  observed total goals on 2019-2021, one pair per group, fixed before 2022-2023 is scored. Then
  on 2022-2023, warm matches: D110's checks 1-6 unchanged (total CRPS and O/U 2.5 log loss lower,
  each paired 95% upper bound under +0.10%; 1X2 equal to 1e-9; BTTS no worse; no league worse than
  1.0% on O/U 2.5, BTTS or total CRPS; no derived market worse than 1.0%; leakage 0 of 100). A group
  that fails closes; nothing is tuned. The holdout seasons (2024-2025) are never read.
- **Live, pre-registered** (`config/goal_level_more_gate.yml`, written after dev and before the
  window opens; register O49): each passing group's warm league matches at T-24h, kickoffs from the
  first Monday after the dev pass and the gate file; the same checks at each look's interval, plus
  D85's calibration on over 2.5 and BTTS. The detectable gain is stated in the gate file (D59).
- **Served** only for a group that passes live, with the owner's word.

**Cost:** 0 API requests, no money, no migration; about a day to build; one local dev run of
about an hour, after the runs booked for 22-24 December, never on a Monday.

**Owner choices (D154):**
1. **Groups.**
   - (a) D153's six groups, each judged apart, so a group with a different scoring pattern (youth,
     women) can't hide behind the others **(recommended)**;
   - (b) all 93 leagues pooled: more power, but a pass can cover a group that is worse.
2. **The cups.** Cup matches show the biggest miss (+17 points on 26 matches) but have no league of
   their own to take f from.
   - (a) Not now: leagues only, and the cups after O17's first look and D151 have been read
     **(recommended)**;
   - (b) Include them now with f the geometric mean of the two sides' league levels, a form never
     tested anywhere.
3. **Live looks.** Many of these leagues play a calendar year (wave D, most women's), so a winter
   start sees little of them.
   - (a) Two looks at 97.5%: after 2027-06-15 and after 2027-12-15; a group that passes the first is
     not read again **(recommended)**;
   - (b) One look after 2027-12-15 at 95%: more power, a later answer.

**Built 2026-12-22, not run** (register O49): the gate `config/goal_level_more_gate.yml` (D110's
checks and thresholds, unchanged; W and K and the window filled after dev), the check
`adatta/eval/goal_level_more.py` (`dev`: refuses on a Monday and once its verdict is stored),
tests `tests/test_goal_level_more.py`. 93 served leagues in 88 bundles (A 9, B 19, C 3 in one
bundle, D 34 in 31, women 20, youth 8). Timed on real fixtures, refits only: about 2 seconds a
bundle-season, so the dev run should take under half an hour with four workers. The live judge
is built with the gate's live lines, after dev.

**Dev check run 2026-12-25 (booked by the owner 2026-12-22, "Book it Friday"; once, local, 4
workers; verdict stored as `goal_level_more/dev.json`): A, D and youth pass; B, C and women's
fail and close.** W and K chosen on 2019-2021 by the likelihood of observed total goals, before
2022-2023 was scored; the holdout seasons were never read; nothing was tuned. Relative change,
adjusted against served, on the 2022-2023 warm matches (negative is better):

| group | W, K | scored | 1 total CRPS [95%] | 1 O/U 2.5 log loss [95%] | 2 1X2 | 3 BTTS log loss | 4 worst league row | 5 worst derived | 6 leakage | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| A (wave A) | 90 d, 1000 | 4,991 | -0.056% [-0.108, -0.003] | -0.050% [-0.105, +0.004] | equal | -0.075% | +0.14% (of 27) | +0.014% | 0 of 100 | **pass** |
| B (wave B) | 90 d, 300 | 7,223 | -0.020% [-0.112, +0.071] | -0.024% [-0.120, +0.072] | equal | +0.117% | +0.39% (of 57) | +0.065% | 0 of 100 | fail (3) |
| C (third tiers) | 90 d, 1000 | 2,154 | -0.004% [-0.066, +0.059] | -0.005% [-0.074, +0.063] | equal | +0.011% | +0.05% (of 9) | +0.034% | 0 of 100 | fail (3) |
| D (wave D, both halves) | 90 d, 1000 | 16,057 | -0.040% [-0.069, -0.011] | -0.022% [-0.053, +0.009] | equal | -0.010% | +0.20% (of 102) | +0.010% | 0 of 100 | **pass** |
| women's | 365 d, 300 | 4,938 | +0.015% [-0.093, +0.124] | +0.014% [-0.093, +0.122] | equal | +0.005% | +0.97% (of 60) | +0.075% | 0 of 100 | fail (1, 3) |
| youth | 365 d, 1000 | 3,754 | -0.006% [-0.061, +0.048] | -0.038% [-0.097, +0.021] | equal | -0.004% | +0.10% (of 24) | +0.041% | 0 of 100 | **pass** |

Check 1 needs both point estimates lower and each upper bound under +0.10%; check 3 the BTTS point
estimate no worse; check 4 no league worse than 1.0%; check 5 no served derived market worse than
1.0%. Reading: the gains are small (the passing groups' totals CRPS -0.04% to -0.06%); B and C
miss only on BTTS's point estimate, women's on the totals too. A pass here opens only the live
window (O49): nothing is served from dev.

**Live lines filled and live judge built 2026-12-25** (owner: "Fill and build"), before the
window opened: `chosen` A {W 90 d, K 1000}, D {90 d, 1000}, youth {365 d, 1000}, as the dev check
chose; `window_from` 2026-12-28, the first Monday after. The judge is
`python -m adatta.eval.goal_level_more read --look N --run-id <id>` (D110's read, per bundle of
each passing group): every warm finished match of a served league kicking off in
[window_from, look's `to`) with a T-24h forecast from the champion's refit, rebuilt from that
refit and checked against the stored rows to 1e-9 (a mismatch stops the read), its level from
the chosen W and K; matches served blended (D158 part 2) or without a forecast are counted and
left out. Checks 1-5 at 97.5% (`judge(..., live=True)`, which adds D85's calibration on over 2.5
and BTTS). Each look claims its opening once (`goal_level_more_{look}`), refuses before its
`opens_after` date, and look 2 reads only the groups that did not pass look 1. Tests:
`tests/test_goal_level_more.py` (the rebuild, the skips, the mismatch stop, the refusals).
Nothing is served from this: the adjustment reaches the site only after a live pass and the
owner's word.

*Next:* look 1 after 2027-06-15, then look 2 after 2027-12-15 for any group not yet passed.

## Out of scope for 1b (spec places them later)
Global cross-league layer / Q_league (§10.1; needs continental bridging data), neutral and host
flags (needed with play-offs and cups), attendance modifier (`has_attendance_data` is absent),
Layer 3+ covariates, lineup offset (Phase 3).
