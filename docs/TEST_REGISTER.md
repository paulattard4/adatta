# Test register (D70)

Every judged test, one row each: opened when its acceptance is pre-registered, closed when
it is read. Append-only; a closed row is never edited (a correction is a new row citing
it). Counts and verdicts only, no match-level data.

**What counts as a test:** a dev gate that decides go or stop, a holdout verdict, a live
window verdict. Build checks (tests, coverage, "(a)-(f) pass" of a pipeline) and the quick
check (GATE_POLICY, improvement 3) are not tests.

**Family rule (D70):** tests that promote into the same served market and are read on the
same window form a family. Each of a family's k tests uses a 1 − 0.05/k interval, stated
in its acceptance before the window is read. Tests on different windows, or for
different markets, use 95%.

## Running count

As of 2026-12-11, from the rows below (the backfill covers the result lines recorded in
the task docs; a test found later is added as a new row).

- Tests read: 73 (79 rows: some tests were read again under an approved amendment).
- Passed: 38; failed or rejected: 32 (the cards dev gate counted once, read three times:
  it passed on the third, under D73); judged piece by piece: 3 (rows 53-54, D81's derived
  markets: 16 of 26 markets pass on the bundles, 10 of 26 on C2; row 68, Phase 6 wave A's
  holdouts: 9 of 13 leagues pass).
- **Expected lucky passes if every challenger had been no better:** about 1.7 (2.5%
  one-sided × 69: the 70 pass-or-fail tests less row 62, a data check that reads no
  outcome). That is a rough guide, since not every gate is a single interval test. So
  one or two of the 38 passes could be luck; the live windows and the floor check are
  the backstop.
- Open, pre-registered, not yet read: 25 (O9 and O10, D82's live window, closed unread
  when its dev check failed, row 55; O12, the scorers' live verdict, registered
  2026-11-20 and added here 2026-12-06; O14, D105's retest, opened 2026-12-06; O15 and
  O16, D109 and D108, opened 2026-12-07; O17, D110, opened the same day; O18 to O20, D115 to
  D117, opened 2026-12-08; O20 closed the same day on its dev fail, row 75, its holdout unopened; O21, D118, and O22, D119, opened 2026-12-09; O21 closed the same day on its dev fail, row 76, its holdout unopened; O23 to O27, D120 and D121, opened the same day; O28, D125, and O29, D126, opened 2026-12-10; O19 closed the same day on its one reading, row 77; O30, D108's retest, gate written 2026-12-13, added here the same day). Of these,
  the 2026/27 live families are:
  - **1X2, lineups known:** P3-j alone, so 95% (P3-k passed dev but is not judged
    live, D76).
  - **Cup P(advance):** Stage B live alone.
  - **UEFA matches:** C1 v3 alone (it replaced C1 v2 before any score, D112).
  - **National 1X2:** O18 (D115) and O29 (D126), one family on the same window, so 97.5%
    each (D70).
  - **The C2 leagues:** judged league by league (GATE_POLICY "Per-league decisions"),
    one family per league.
  - **Cards on O6's window:** O6, O11 and P3b-7's C3 if put forward. D100 states 97.5%
    for each. O11 uses 97.5%; O6's gate, written before D100 and never edited, stays at
    95% as registered (raised in PHASE3B P3b-9, not changed).
  - **Player markets on the scorers' window:** goals, assists (O12) and shots on target
    (O13) are different markets, so 95% each.
  - **Phase 6 wave A's four rejected leagues (O14):** judged league by league, as the
    holdout, one family per league, so 95% each; one reading.

## Open (pre-registered, not read)

| # | item | decision | window | route / gate | read |
|---|---|---|---|---|---|
| O1 | P3-j J live vs P (J served at T-60m since D133; this is its confirmation) | D65; D135 (2026-12-16, before any score): D85 calibration, credible segments, two looks | 2026/27 bundle leagues from the first shadow forecast; look0 to 2027-01-31 | D59 route 1 or 2, `config/lineup_j_live_gate.yml`, looks at 99.48% and 95.2% | after 2027-02-07 (at least 450 pairs), then after 2027-06-15 if not passed |
| O2 | P3-h2 replaced pitch vs last lineup | D64 | 2026-11-27 to the winter break, ≥ 1,000 team-matches | P3-h2 (d) | once eligible |
| O3 | C2 step 5, eight leagues | D61 | 2026/27-2027/28 | `config/c2_league_gate.yml`, two looks at 97.5% | June 2027, June 2028 |
| O4 | C1 v3: the UEFA draw term and each club's European offset | D62, window amended by D111 and model by D112 (2026-12-08), looks by D134 (2026-12-16), each before any 2026/27 score | 2026/27 to 2027-01-31, then 2026/27, then 2026/27-2027/28 | `config/uefa_live_gate.yml`, three looks at 98.33% | after 2027-02-07, then after 2027-06-30, then after 2028-06-30, each only if the earlier failed |
| O5 | Stage B live, P(advance) | D63; D135 (2026-12-16, before any score): D85 calibration, credible cups, two looks | 2026/27 cup ties; look0 to 2027-02-28 | `config/cups_live_gate.yml` (look0: check 1 needs the paired 99.48% upper bound below 0) | after 2027-03-07, then after 2027-06-15 if not passed |
| O6 | P3b-3 cards C2, live window (shadow) | D74 revised; D135 (2026-12-16, before any score): D85 calibration vs B_clim, two looks | 2026/27 from the first shadow row, at least 1,500 matches | `config/cards_live_gate.yml` (window (i)'s checks 1, 3, 4) | after 2027-02-07 (at least 450 matches), then after 2027-06-15 (1,500) if not passed |
| O7 | P3-f status-informed availability | D39 | live, about seven weeks of captures | P3-f (d) | 2027-01-04 |
| O8 | Edge test: CLV of EV > 0 selections at T-24h | D80 | kickoffs 2026-12-07 to 2027-02-28 | `config/edge_live_gate.yml` (CLV interval > 0 and both calibration checks; own family, 95%; the five outcome ECEs at 0.99 each, amended 2026-11-30 before the window; population amended 2026-12-06 before the window, D103: the competitions served at registration, Phase 6 wave A's 13 target leagues left out) | after 2027-03-02, once |
| O11 | P3b-9 player cards (M3), live window | D100 | O6's 2026/27 matches with both lineups captured before kickoff | `config/player_cards_live_gate.yml` (dev's checks 1-4 at lineups-known; family with O6 and C3 if put forward, so 97.5%, as D100 states) | after 2027-06-15, once, if O6's minimum is met |
| O12 | P3-e scorers (M), live verdict, goals and assists separately | P3-e (f), 2026-11-20 (owner: "Approve as drafted") | 2026/27 bundle league matches with both lineups captured before kickoff (from 2026-11-07) | P3-e (e)1-5 unchanged, at lineups-known; as-of batch (`scorers_live`); interim runs reported only; D133 (2026-12-16): P's goal distribution from P's own latest forecast before the lineup, a milestone served by J passed over | after the last 2026/27 bundle league matchday, once |
| O13 | P3-e2 shots on target (M2), live verdict | D99 | O12's targets (choice 3 (a)) | checks 1-4 at lineups-known, check 4 D85's `calibration_check` vs B_R1 (amended before any live score); `scorers_live assemble --final` | with O12, once |
| O14 | Phase 6 wave A retest of the four rejected leagues (League Two, Malta PL, Malta CL, Switzerland), Phase 1a vs base rates, live shadow | D105 | kickoffs 2026-12-07 to before 2028-07-01, forecast stored before kickoff, warm matches | `config/p6a_retest_gate.yml` (the holdout's gate, `config/p6a_gate.yml`, unchanged; each league alone, 95%) | after 2028-07-01, once (`eval.p6a retest`) |
| O15 | Malta's two leagues, Phase 1a with no home advantage vs base rates | D109 | warm matches from the start of 2026/27, kickoffs before 2028-01-01 | `config/p6m_gate.yml` (each league alone, 97.5%: a family of two with O14, whose own gate stays at 95%); dev check passed 2026-12-08 | after 2027-12-31, once (`eval.shared_grounds read`) |
| O16 | Phase 6 wave B holdouts, 25 top flights, Phase 1a vs base rates | D108 | 2024/25-2025/26, warm matches, opening "p6b" | `config/p6b_gate.yml`, written 2026-12-13 before the opening (D108 (f); each league alone, 95%; goals markets market by market) | read 2026-12-13 (run `local-20261213-p6b`): 19 pass; Poland, Ireland, Lithuania, Kosovo, Albania, Gibraltar rejected; closed |
| O17 | Goal level that follows the season, adjusted vs served forecast at T-24h, the five bundles and the eight C2 top flights apart | D110 | kickoffs from 2026-12-14 (or the first Monday after the dev check and the gate file), each group that passes dev | `config/goal_level_gate.yml` (route 2T form on totals with 1X2 unchanged, D85, 1.0% segments; two looks at 97.5%); dev check passed 2026-12-08, both groups | after 2027-03-02, then after 2027-06-15 for a group not yet passed |
| O18 | Missing regulars for national teams vs the served national model | D115 | dev 2019-2023 first, go or stop; then kickoffs from 2027-03-01, the last forecast before kickoff with a lineup in | dev: D59 route 1 or 2, 1.0% segments, D85, inference, leakage (docs/BEYOND_LEAGUES_PLAN.md "National teams: missing regulars"); live: two looks at 97.5%, gate file to be written before the window; dev passed 2026-12-08 (row 74); gate file 2026-12-12 (config/national_regulars_gate.yml), lineups-known shadow pairs in `national_shadow` | live after November 2027, then after November 2028 if not passed |
| O22 | Women's club leagues, Phase 1a per league vs its base rates | D119 | each of 24 top flights' 2024 and 2025 seasons (2024/25 and 2025/26 where split), locked from 2026-12-09 | docs/BEYOND_LEAGUES_PLAN.md "Women's club leagues": D108's checks, each league alone at 95%, `config/wclub_gate.yml` written first | once, after the dev bar |
| O23 | Wave C, the third tiers, Phase 1a per league vs its base rates | D120 | each third tier's 2024/25 and 2025/26 (England's League One, France's National, Germany's 3. Liga, Serie C's three groups, Primera RFEF's two groups), locked from 2026-12-09 | docs/BEYOND_LEAGUES_PLAN.md "More men's leagues: wave C and wave D": D108's checks, each league alone at 95%, its gate file written first | once, after the dev bar |
| O24 | Wave D, first half: the 19 top flights of the Americas, Phase 1a per league vs its base rates | D120 | each league's 2024/25 and 2025/26, or the 2024 and 2025 seasons where calendar-year, locked from 2026-12-09 | as O23 | once, after the dev bar |
| O25 | Wave D, second half: the 25 top flights of Asia, Africa and Europe's four, Phase 1a per league vs its base rates | D120 | as O24 | as O23 | once, after the dev bar |
| O26 | Men's youth internationals, the national model with a country strength shared by age bands, vs Elo | D121 | dev 2023-2024, then the locked holdout 2025-01-01 to 2026-12-09 | docs/BEYOND_LEAGUES_PLAN.md "Youth football": D117's checks, segments by age band too | dev once, after a form passes the four-goal check; the holdout once, on a dev pass |
| O27 | 13 youth club leagues, Phase 1a per league vs its base rates | D121 | each league's 2024/25 and 2025/26 (2024 and 2025 where calendar-year), locked from 2026-12-09 | as O23 | once, after the dev bar |
| O28 | Laplace draws for the eight C2 top flights (half the inverse Hessian, 1X2 kept), vs whatever is served then, at T-24h | D125 | the eight's warm top-flight matches, kickoffs from the first Monday after D110's second look, the dev pass and `config/c2_laplace_gate.yml`, half a season | docs/PHASE1B_TASKS.md section 11 "B's acceptance": route 2T at 95% (1X2 identical), no league worse than 1.0%, D85 on over 2.5 and BTTS; dev check passed 2026-12-10; gate file 2026-12-12 (`config/c2_laplace_gate.yml`): kickoffs 2027-06-21 to 2027-12-31, read on or after 2028-01-08; T-24h pairs in `c2_laplace_shadow` | once, after the window |
| O29 | National travel: a trip-length term on the served national model | D126 | dev 2019-2023 first, go or stop; then kickoffs from the first Monday after the dev pass and the gate file, T-24h | dev: D59 route 1 or 2, 1.0% segments (confederation, competition type, trip band), D85, inference with prior sensitivity on τ, leakage (docs/BEYOND_LEAGUES_PLAN.md "National travel"); live: a family with O18 (same market and window), 97.5% each, gate file before the window; dev passed 2026-12-11 (row 79); gate file 2026-12-12 (config/national_travel_gate.yml), kickoffs from 2026-12-14, T-24h shadow pairs in `national_shadow` | live after November 2027, then after November 2028 if not passed |
| O30 | Phase 6 wave B retest of the six rejected leagues (Poland, Ireland, Lithuania, Kosovo, Albania, Gibraltar), Phase 1a vs base rates, live shadow | D108 | kickoffs 2026-12-14 to before 2028-07-01, forecast stored before kickoff, warm matches | `config/p6b_retest_gate.yml` (the holdout's gate, `config/p6b_gate.yml`, unchanged; each league alone, 95%; goals markets market by market) | after 2028-07-01, once (`eval.p6b_retest read`), with O14 |
| O31 | C1 wide: European matches with a Phase 1a club (13 v Phase 1a, Phase 1a v Phase 1a), vs B_own and B_elo | D136 | dev 2019/20-2023/24 first (go or stop); then the 2024/25-2025/26 holdout once (marker `uefa_wide`); then 2026/27 live | `config/uefa_wide_gate.yml`, checks 1-6 all gating at each stage (D135's credible segments, D85 vs B_elo, D135's inference allowance); live `config/uefa_wide_live_gate.yml` at 99.48% then 95.2%; gate files 2026-12-16 | dev and holdout once each; live look0 after 2027-02-07 (matches final by 2027-01-31), then after 2027-06-30 if not passed; dev read 2026-12-17 (run 49942251840): fail (check 4), row 80; holdout and live unopened; closed; re-specified as O37 (D142, 2026-12-18) |
| O32 | Play-off trial forecasts (D129; amended 2026-12-18 by D141 before any 2026/27 score: the 0.06 bar, which a perfectly calibrated forecast can't meet at this size, replaced by each outcome's noise floor; the dev reference, scored 2026-12-17, no longer gates): play-offs between two modelled sides, the five bundles and the baseline leagues pooled | D129, D141 | 2026/27 play-offs at T-24h (the dev reference's 2019-2023 matches reported, never gating) | `config/playoffs_live_gate.yml`: pooled 1X2 ECE of home, draw and away each within its noise floor (A1's form, at 1 - 0.05/3, so a correct model fails about 5%); per group, level, second legs' draws, log loss and RPS reported; judge `adatta/eval/playoffs_look.py` | once, after 2027-07-01 |
| O33 | Goal walk W2 live: a league goal level moving by month, vs whatever is served then (with D110 if O17 passed for the five), at T-24h, the five bundles | D123, D128, D137 | warm league matches, kickoffs 2027-06-21 to before 2029-07-01 | `config/goal_walk_gate.yml`: route 2T on O/U 2.5 and total CRPS, 1X2 log loss and RPS upper bounds under +0.10%, BTTS no worse, no league credibly worse than 1.0% (D135), D85 on over 2.5 and BTTS, refit gates | four looks at O'Brien-Fleming intervals, after each half-season (from 2028-01-08); a pass closes the window |
| O34 | Shots, team and match counts (D132 step 1): S0/S1/S2 nested, vs B_clim and B_team, at T-24h, the five bundles | D132 | dev 2019/20-2023/24 first (go or stop); then its own half-season live shadow, gate written before it opens | `config/stats_dev_gate.yml`, checks 1-5 all gating (team and total RPS vs both baselines, main lines' ECE and D85, D135's credible segments, refit gates at 97%, leakage) | dev read 2026-12-17 (run 50101200186): fail (checks 1, 2, 4), row 81; holdout and live unopened; closed |
| O35 | Shots on target, team and match counts (D132 step 1; amended 2026-12-18 by D139 before any score: the match term a shared part plus a part of opposite sign, and the sides' correlation PPC gating; amended again 2026-12-18 by D140 before any score: a Poisson base with the two match parts carrying all the extra spread, the PPCs judged across refits, 2,500 draws): S0/S1/S2 nested, vs B_clim and B_team, at T-24h, the five bundles | D132, D139, D140 | a local check first (D140's); then dev 2019/20-2023/24 first (go or stop); then its own half-season live shadow, gate written before it opens | `config/stats_dev_gate_d140.yml` (was `config/stats_dev_gate.yml`, then `config/stats_dev_gate_d139.yml`, until 2026-12-18), checks 1-5 all gating (team and total RPS vs both baselines, main lines' ECE and D85, D135's credible segments, refit gates at 97% with the total's dispersion and the sides' correlation PPCs judged across refits, leakage) | dev once (`stats/reports/<run>/sot/gate.json`) |
| O36 | Shots, team and match counts in D139's form (D132 step 1 re-specified after O34's fail: the match term a shared part plus a part of opposite sign; amended 2026-12-18 by D140 before any score: a Poisson base, the PPCs judged across refits, 2,500 draws): S0/S1/S2 nested, vs B_clim and B_team, at T-24h, the five bundles; dev years already read once under O34 (row 81) | D139, D140 | a local check first (D140's: S1 on training rows at D139's three refit dates: inference gates pass at all three, each PPC's median q in [0.1, 0.9], sigma_s and sigma_d identified, or stop); then dev 2019/20-2023/24 (go or stop); then its own half-season live shadow, gate written before it opens | `config/stats_dev_gate_d140.yml` (was `config/stats_dev_gate_d139.yml` until 2026-12-18), checks 1-5 all gating (as O34, with the PPCs judged across refits: at most 10% of refits outside each 95% band, median q in [0.25, 0.75]) | dev once (`stats/reports/<run>/shots/gate.json`) |
| O37 | C1 wide in D142's form (D136 re-specified after O31's dev fail on check 4: a fitted scale on Phase 1a strengths and a home term for Phase 1a hosts): European matches with a Phase 1a club (13 v Phase 1a, Phase 1a v Phase 1a), vs B_own and B_elo; dev years already read once under O31 (row 80) | D142 | a dev re-run first, a go/stop only (the form was designed on dev); then the 2024/25-2025/26 holdout once (marker `uefa_wide`), the real test; then 2026/27 live | `config/uefa_wide_gate_d142.yml`, D136's checks 1-6 unchanged, all gating at each stage; live `config/uefa_wide_live_gate.yml` (amended to this form 2026-12-18, before any live score) at 99.48% then 95.2%; holdout: about 2.9% detectable on 1X2 log loss at 834 matches | dev re-run and holdout once each; live look0 after 2027-02-07, then after 2027-06-30 if not passed |

## Closed (backfilled from the task docs, 2026-11-28)

| # | date | item | window | result | verdict | source |
|---|---|---|---|---|---|---|
| 1 | 2026-11-06 | Phase 1a probe: openness prior (mechanism) | dev, 18,601 | OU2.5 log loss −0.51%, slope 0.53 to 1.04 | pass | PHASE1B 68 |
| 2 | 2026-11-06 | Phase 1a probe: promoted/relegated bias | dev | relegated 11+ +0.091 ± 0.056 | fail | PHASE1B 120 |
| 3 | 2026-11-06 | Phase 1b vs 1a, 1X2 | dev, 18,591 | log loss +0.03% [−0.05, +0.11] | fail | PHASE1B 264 |
| 4 | 2026-11-07 | D16 promoted-team shifts | dev | log loss −0.02% [−0.04%, +0.00%]; mixing | fail | PHASE1B 350 |
| 5 | 2026-11-07 | xG auxiliary signal | dev, 2,840 informed | log loss −0.60% [−1.00%, −0.20%] | pass | PHASE1B 415 |
| 6 | 2026-11-07 | Recent-change term | dev, 3,264 targets | log loss −0.00% [−0.07%, +0.06%] | fail | PHASE1B 476 |
| 7 | 2026-11-10 | Prior sensitivity ×0.5 (production spec) | dev | every check | pass | PHASE1B 701 |
| 8 | 2026-11-11 | Prior sensitivity ×2 | dev | every check | pass | PHASE1B 707 |
| 9 | 2026-11-11 | Phase 1b locked holdout (run 42983498620) | 2024/25-2025/26, 7,261 | log loss −0.48% [−0.76%, −0.20%], RPS −0.75% | pass (champion) | PHASE1B 741 |
| 10 | 2026-11-13 | D34 widened walk | dev | log loss +0.00%, RPS +0.00% | fail | PHASE1B 977 |
| 11 | 2026-11-14 | D33 results-triggered refits | dev, 18,682 | item 3 passes (no harm) | pass | PHASE1B 897 |
| 12 | 2026-11-12 | Phase 2 G1 rest | dev | active log loss −0.02% [−0.10%, +0.07%] | fail | PHASE2 309 |
| 13 | 2026-11-12 | Phase 2 G2 travel | dev | no gain | fail | PHASE2 322 |
| 14 | 2026-11-12 | Phase 2 G5 importance | dev | log loss +0.02%, RPS +0.06% | fail | PHASE2 336 |
| 15 | 2026-11-12 | Phase 2 G4 referee | dev | total CRPS +0.02% [−0.00%, +0.04%] | fail | PHASE2 352 |
| 16 | 2026-11-13 | Phase 2 G6 kickoff | dev | mixing and CRPS | fail | PHASE2 365 |
| 17 | 2026-11-13 | Phase 2 G7 style | dev | total CRPS −0.12% [−0.18%, −0.05%] | pass | PHASE2 380 |
| 18 | 2026-11-15 | Phase 2 G3 weather | dev | no gain | fail | PHASE2 405 |
| 19 | 2026-11-15 | Phase 2 M4 combined (G7), item 1 | dev | inference gates | fail | PHASE2 505 |
| 20 | 2026-11-15 | Phase 2 M4b G7 respecified | dev | route B, CRPS −0.15% [−0.25%, −0.05%] | pass | PHASE2 575 |
| 21 | 2026-11-16 | Phase 2 holdout (style vs 1b) | 2024/25-2025/26, 7,261 | route A and B intervals include 0 | fail (rejected) | PHASE2 691 |
| 22 | 2026-11-16 | Stage A terms (A1/A2 cup terms) | dev | no term passes | fail | BEYOND 508 |
| 23 | 2026-11-17 | P3-b availability, selection, minutes | dev | (d) checks | pass | PHASE3 367 |
| 24 | 2026-11-17 | P3-c formation and slot roles | dev | (e) checks | pass | PHASE3 534 |
| 25 | 2026-11-18 | P3-d0 player rates | dev | (f) checks | pass | PHASE3 774 |
| 26 | 2026-11-19 | P3-d lineup offset (L vs P) | dev, 18,682 | (e)1-3 | fail | PHASE3 1056 |
| 27 | 2026-11-20 | P3-e goalscorers, first verdict | dev | (e)5 gap, assists E/O | fail | PHASE3 1243 |
| 28 | 2026-11-20 | P3-e goalscorers, after amendments | dev | goals −0.79% vs B0; assists −0.64% | pass | PHASE3 1272 |
| 29 | 2026-11-20 | P3-g projected formation and XI | dev, 16,318 | (d) | fail (closed, D42) | PHASE3 1583, 1665 |
| 30 | 2026-11-20 | P3-h formation view, amendment 1 | dev | (d) | pass | PHASE3 1776 |
| 31 | 2026-11-21 | P3-i0 attack and defence offset | dev | passes by the letter, degenerate k | fail (closed, D44) | PHASE3 2063 |
| 32 | 2026-11-21 | C1 dev (European matches) | dev | gate | fail | BEYOND 1972 |
| 33 | 2026-11-22 | Stage D v0 (national teams) | dev | prior sensitivity | fail | BEYOND 2809 |
| 34 | 2026-11-24 | A3 cup strength | dev, 816 ties | log loss −0.10% [−0.66%, +0.45%] | fail | BEYOND 699 |
| 35 | 2026-11-24 | Stage D v2, check 2 as first stated | dev | one Monte Carlo comparison | fail | BEYOND 3470 |
| 36 | 2026-11-24 | Stage D v2 under amended check 2 | dev and opened window | all five checks | pass | BEYOND 3542 |
| 37 | 2026-11-25 | P3b-1 half split, dev | dev | check 2 (S0 chosen) | fail | PHASE3B 228 |
| 38 | 2026-11-25 | P3b-1 half split, window (i) | 2026/27 to 2026-11-25 | gating checks | pass | PHASE3B 295 |
| 39 | 2026-11-25 | C2 step 1 | dev | (a)-(e) | pass | BEYOND 1222 |
| 40 | 2026-11-25 | C2 step 2, D28 segments per top flight | dev | all eight | pass | BEYOND 1655 |
| 41 | 2026-11-27 | UEFA holdout (C1) | holdout | check 4, draw ECE 0.043 vs 0.040 | fail | BEYOND 2239 |
| 42 | 2026-11-27 | C1 v2 dev check (c), rerun | dev | (c) | pass | BEYOND 2488 |
| 43 | 2026-11-27 | P3-j step 1, three signals | dev, 38,508 team-matches | S_miss, S_rat pass; S_apm fails | pass (2 of 3) | PHASE3 2206 |
| 44 | 2026-11-27 | P3-j step 2, J vs P | dev, 18,682 | log loss −0.07% [−0.11%, −0.04%], RPS −0.12% | pass (to shadow) | PHASE3 "Step 2 run" |
| 45 | 2026-11-28 | P3b-3 cards, dev | dev, 17,721 | refits passing (c) 73.9% vs 97% | fail | PHASE3B "Dev run, 2026-11-28" |
| 46 | 2026-11-28 | P3b-5 penalty takers (M') vs M, goals | dev, lineups known | all rows +0.16% [+0.13%, +0.19%]; penalty matches −0.45% | fail | PHASE3B "Dev result, 2026-11-28" |
| 47 | 2026-11-28 | P3b-3 cards, dev rerun under D69 (b) | dev, 17,721 | PPC passes everywhere; (c) C2 82.0% vs 97% (convergence only) | fail | PHASE3B "Dev rerun under D69 (b)" |
| 48 | 2026-11-28 | D68 warm refits vs cold P (equivalence) | dev, 928 refits | max z_mc 4.29, log loss −0.002% [−0.021%, +0.017%], −37% time | pass | PHASE1B 8 "Dev result" |
| 49 | 2026-11-29 | P3b-3 cards, dev gate with D73's redo | dev, 17,721 | every refit passes (c); C2 RPS −2.52% vs B_clim | pass | PHASE3B "Dev gate with D73's redo" |
| 50 | 2026-11-29 | P3b-3 cards, window (i), C2 | 2026/27 to 2026-11-27, 1,269 | RPS −2.57% (pass); O/U 4.5 interval to +0.0015, O/U 5.5 ECE 0.0397 vs 0.0388 | fail | PHASE3B "Window (i) result, 2026-11-29" |
| 51 | 2026-11-29 | P3-k Q (penalty-free xG) vs P, dev | dev 2022-2023, 7,530 | log loss −0.02% [−0.08%, +0.03%], RPS −0.04% | pass (not judged live, D76) | PHASE3 P3-k "Dev result" |
| 52 | 2026-11-30 | D78 C2 results-triggered refits vs weekly (Phase 1a) | dev, 10,780 warm (3,928 from a trigger) | affected log loss −0.03% [−0.08%, +0.02%], RPS −0.04%; all −0.01%; ECE ≤ +0.0016 | pass (D33's no-worse rule) | BEYOND_LEAGUES D78 "C2 dev result" |
| 53 | 2026-11-30 | D81 derived markets, the five bundles (dev and window (i)) | dev 19,254; window 1,247 | per market: calibrated (1 − 0.05/k) and below the base rate | 16 of 26 markets pass | DASHBOARD "Part 1 result" |
| 54 | 2026-11-30 | D81 derived markets, the C2 leagues (Phase 1a, dev and window (i)) | dev 10,780; window 799 | as row 53 | 10 of 26 markets pass | DASHBOARD "Part 1 result" |
| 55 | 2026-11-30 | D82 dispersion tilt, dev (fit 2019-2021, check 2022-2023) | dev, 7,737 | route 2T, dispersion, tails, segments, δ interval | fail (check 3: home by exactly 1) | PHASE1B 9 "Dev result" |
| 56 | 2026-12-01 | P3b-4 corners, dev gate (K1 chosen) | dev, 17,721 | K1 vs B_clim RPS −0.65%; ECE O/U 9.5 0.0196, 10.5 0.0191 over floor + 0.005 | fail (check 4, calibration) | PHASE3B P3b-4 dev result |
| 57 | 2026-12-01 | D78 internationals results-triggered refits vs weekly (v1) | dev, 4,137 (2,344 from a trigger) | affected log loss −0.22% (diff −0.00183 [−0.00328, −0.00038]), RPS −0.34%; draw ECE +0.0106 vs +0.005 | fail (draw ECE) | BEYOND_LEAGUES D78 "Internationals dev result" |
| 58 | 2026-12-01 | Row 57 under D84's amended draw check | as row 57 | draw ECE diff +0.0020 [−0.0083, +0.0133]; mean p_draw +0.0004; draw Brier −0.00011 | pass (amended after the result, D84) | BEYOND_LEAGUES D78 "Draw diagnostic" |
| 59 | 2026-12-01 | P3b-4a corners shrink (D83), fit 2019-2021, check 2022-2023 and cross-fitted | dev, 6,206 (17,721 cross-fitted) | RPS vs K1 +0.02% [−0.0019, +0.0028]; cross-fitted O/U 9.5 ECE 0.0149 vs 0.0146 | fail (checks 1 and 2) | PHASE3B P3b-4a "Dev result" |
| 60 | 2026-12-02 | P3b-8 C2 half markets (D87), dev, S0 chosen | dev, 10,437 | HT 1X2 log loss vs B_clim −4.5% [−0.0548, −0.0437]; HT/FT −0.1024; D85 HT 1X2 passes | pass | PHASE3B P3b-8 "Dev (2026-12-02)" |
| 61 | 2026-12-02 | P3b-8 C2 half markets (D87), window (i) | 2026/27 to 2026-12-02, 863 | HT 1X2 log loss −4.1% (passes); HT draw level +0.0437 vs bound 0.0397 | fail (check 4, D85 level) | PHASE3B P3b-8 "Window (i)" |
| 62 | 2026-12-04 | D98 national squad offset, data check (no outcome read) | dev team-matches | share with 7+ of 11 starters rated: UEFA 51.0%, CONMEBOL 41.5%, CAF 28.1%, the rest under 8%; bar 70% | fail (below the bar everywhere) | BEYOND_LEAGUES "National squad offset: the data check" |
| 63 | 2026-12-04 | P3-e2 player shots on target (M2, D99), dev | dev, 780,104 player rows | P(1+) log loss vs B0 −0.46% [−0.52%, −0.40%], vs B_line −3.02%, vs B_R1 −0.14% [−0.20%, −0.09%] | pass | PHASE3 P3-e2 "Result 2026-12-04" |
| 64 | 2026-12-05 | P3b-7 goals and cards dependence (C3, D79/D100), dev | dev, 17,721 | six-cell log loss vs independence −0.17% [−0.21%, −0.13%]; cards RPS vs C2 −0.22%; 261 of 261 refits | pass | PHASE3B "P3b-7 dev result" |
| 65 | 2026-12-05 | P3b-9 player cards (M3, D100), dev | dev, 718,117 player rows | P(carded) log loss vs B0 −0.34% [−0.38%, −0.30%], vs B_line −1.48%, vs B_R1 −0.56% [−0.61%, −0.50%]; D85 slope 1.035 | pass | PHASE3B "P3b-9 dev result" |
| 66 | 2026-12-06 | P3-l lineup cohesion (B.2, D101) vs served, dev | dev, 18,591 | 1X2 log loss −0.03% [−0.06%, +0.01%], RPS −0.04% [−0.10%, +0.02%]; 259 of 266 refits pass | fail (B.2 closes) | PHASE3 P3-l "Dev result" |
| 67 | 2026-12-06 | Phase 6 wave A, the Phase 1a bar per league (D103 (d)) | dev 2019/20-2023/24, 13 leagues | every league beats both base rates and a league-only Poisson on 1X2 log loss, intervals excluding 0 | pass (13 of 13) | BEYOND_LEAGUES "Phase 6 wave A step 2 result" (d) |
| 68 | 2026-12-06 | Phase 6 wave A holdouts, league by league vs base rates (D103 (f), run local-20261206-p6a) | 2024/25-2025/26, 13 leagues, 341-1,066 each | every league better on 1X2 (−2.00% to −11.86%); four rejected on OU2.5, BTTS or D85 home slope | 9 of 13 leagues pass | BEYOND_LEAGUES "Phase 6 wave A step 2 result" (f) |
| 69 | 2026-12-08 | Malta's two leagues with no home advantage (Z, D109), dev | dev 2019/20-2023/24, 1,693 | 1X2 log loss vs base rates −8.47% and −6.29% (both intervals below 0); vs Phase 1a −0.10% [−0.32%, +0.11%] | pass | BEYOND_LEAGUES "Leagues that share stadiums" (b) |
| 70 | 2026-12-08 | Goal level that follows the season (D110), the five bundles, dev | dev 2022/23-2023/24, 7,530 | total CRPS −0.147% [−0.259%, −0.035%]; O/U 2.5 log loss −0.135% [−0.251%, −0.019%]; 1X2 unchanged | pass | PHASE1B section 10 "Dev check" |
| 71 | 2026-12-08 | Goal level that follows the season (D110), the eight C2 top flights, dev | dev 2022/23-2023/24, 4,349 | total CRPS −0.024% [−0.045%, −0.002%]; O/U 2.5 log loss −0.034% [−0.057%, −0.012%]; 1X2 unchanged | pass | PHASE1B section 10 "Dev check" |
| 72 | 2026-12-08 | A club's own European results (C1 v3, D112) vs C1 v2, dev | dev 2019/20-2023/24, 1,082 | 1X2 log loss −0.87% (diff −0.0085 [−0.0158, −0.0012]), RPS −1.23% (−0.0025 [−0.0049, −0.0000]); 2 of 44 refits with 1 divergence each | fail (check 4, inference gates) | BEYOND_LEAGUES "A club's own European results" |
| 73 | 2026-12-08 | Row 72 with its two failing refits redone (D114) | as row 72 | 1X2 log loss −0.87% (diff −0.0085 [−0.0158, −0.0012]), RPS −1.23%; 44 of 44 refits pass | pass (proven better; amended after the result, D114) | BEYOND_LEAGUES "A club's own European results" |
| 74 | 2026-12-08 | Missing regulars for national teams (D115) vs the served national model, dev | dev 2019-2023, 3,515 | 1X2 log loss −0.23% (diff −0.0019 [−0.0041, +0.0002]), RPS −0.34% (−0.0006 [−0.0012, +0.0001]); upper bounds +0.02% and +0.04% | pass (not worse, route 2; not proven better) | BEYOND_LEAGUES "National teams: missing regulars" |
| 75 | 2026-12-08 | Women's internationals (D117): the national model on women's results vs B_elo, dev | dev 2023-2024, 1,151 | 1X2 log loss −10.42% (diff −0.0951 [−0.1189, −0.0712]), RPS −15.42% (−0.0304 [−0.0379, −0.0229]); 55 of 55 refits fail the PPC of margins of 4 or more | fail (check 4, inference gates) | BEYOND_LEAGUES "Women's internationals" |
| 76 | 2026-12-09 | Women's internationals v2 (D118): D117's model with a levelling-off gap and a faster-falling weaker side, vs B_elo, dev | dev 2023-2024, 1,151 | 1X2 log loss −10.42% (diff −0.0951 [−0.1213, −0.0688]), RPS −15.63% (−0.0308 [−0.0388, −0.0227]); 20 of 55 refits fail the PPC of margins of 4 or more (median 0.935); v2 minus v1: log loss +0.00%, RPS −0.25% | fail (check 4, inference gates) | BEYOND_LEAGUES "Women's internationals v2" |
| 77 | 2026-12-09 | Regional cups (D116): the served national model vs base rates and B_elo, read once | 2019 to July 2026, 286 matches, 12 cups | 1X2 log loss vs base rates −17.95% (diff −0.1863 [−0.2460, −0.1266]), RPS −25.77% (−0.0603 [−0.0789, −0.0417]); vs B_elo −13.53%; slopes home 1.168 [0.859, 1.477], away 1.020; leakage 0 of 50 | pass | BEYOND_LEAGUES "National teams: regional cups" |
| 78 | 2026-12-10 | Laplace draws for the eight C2 top flights (D125), half the inverse Hessian with 1X2 kept, vs the Phase 1a point fits, dev | dev 2019/20-2023/24, 10,780 | O/U 2.5 log loss −0.071% [−0.098%, −0.043%]; total CRPS −0.004% [−0.037%, +0.028%]; 1X2 identical; BTTS −0.022% (reported); every league within 1.0% (worst +0.086%, CRPS); D85 on over 2.5 and BTTS pass; Hessian positive definite at all 1,325 refits; leakage 0 of 50 | pass | PHASE1B section 11 "B's dev check" |
| 79 | 2026-12-11 | National travel (D126): the served national model with a trip-length term, vs the same model refitted on today's host roles (D127), dev | dev 2019-2023, 4,137 (2,900 with both trips) | 1X2 log loss −0.12% (diff −0.0011 [−0.0025, +0.0003]), RPS −0.19% (−0.0003 [−0.0007, +0.0001]); upper bounds +0.04% and +0.07%; worst checked segment CONCACAF +0.09%; D85 pass; 0 of 302 refits fail; τ +0.0166 per 1,000 km (sd 0.0031), shifts 0.16 and 0.04 sd under prior sd 0.015 and 0.06; leakage 0 of 50 | pass (not worse, route 2; not proven better) | BEYOND_LEAGUES "National travel" |
| 80 | 2026-12-17 | C1 wide (D136): C1 v3 extended to the Phase 1a leagues' clubs vs B_own and B_elo, dev, read once | dev 2019/20-2023/24, 1,550 (13vP 863, PvP 687) | 1X2 log loss vs B_own −7.27% (diff −0.0721 [−0.0873, −0.0570]), RPS −11.44%; vs B_elo −10.32%, −16.31%; no segment worse; D85 vs B_elo: home bias −0.0526 (se 0.0127; B_elo −0.0251) and away slope 1.264 [1.105, 1.423] fail; 0 of 47 refits fail; leakage 0 of 50 | fail (check 4, calibration); holdout unopened | BEYOND_LEAGUES "C1 wide" |
| 81 | 2026-12-17 | Shots, team and match counts (D132 step 1, O34): S0/S1/S2 vs B_clim and B_team, dev, read once | dev 2019/20-2023/24, 19,248 | every refit of every variant fails the total's dispersion PPC (0% passing against 97%), so every forecast is B_clim's; B_team beats it by 5.69% (team RPS) and 4.20% (total RPS); worst league +11.53%; within-match correlation of the sides' shots −0.25, which the shared match term cannot produce; leakage 0 of 50 | fail (checks 1, 2, 4); holdout unopened; O35 (shots on target) held, same form | PHASE3B P3b-10 |
| 82 | 2026-11-26 | C2 holdout (g): Phase 1b vs Phase 1a, the eight C2 top flights (run 45837877281, opening `c2`, claimed once; added 2026-12-18, found missing while building D143) | 2024/25-2025/26, 4,259 warm top-flight matches | D28 segments per top flight: all eight pass (largest Denmark OU2.5 log loss +0.99% vs +1.00%); D18 pooled: 1X2 log loss −0.38% [−0.81%, +0.06%], RPS −0.50% [−1.18%, +0.18%], both intervals reach 0 | fail (rejected, all eight; nothing served) | BEYOND_LEAGUES "(g) result (2026-11-26)" |
| 83 | 2026-12-18 | Shots, team and match counts in D140's form (D139 re-specified by D140, O36): S0/S1/S2 vs B_clim and B_team, dev, read once (run 50297449166) | dev 2019/20-2023/24, 19,248 | check 1 passes (S2 chosen; refits 100% of fitted; PPCs across refits: 0% outside, median q 0.250 dispersion, 0.275 correlation); check 2: S2 beats B_team by 3.22% (team RPS) and 2.26% (total RPS), B_clim by 8.43% and 6.19%; check 3: ECE above its floor + 0.005 on both main lines (total O/U 24.5 0.0251 vs 0.0159; team O/U 12.5 0.0152 vs 0.0126), D85 slope and level pass on both; check 4 worst league +0.04%; leakage 0 of 50 | fail (check 3, ECE); holdout unopened; O35 (shots on target) not yet run | PHASE3B P3b-10b "Dev read under D140" |

Rows 27 and 28, 35 and 36, 57 and 58, and 72 and 73 are a first verdict and the later verdict under the
amendment the owner approved; the count treats each pair as one test read twice. Rows 45,
47 and 49 are one test read three times. So 69 tests, 75 rows. Rows 37 and 38, and 60 and
61, are two tests each (dev, then window (i)).
