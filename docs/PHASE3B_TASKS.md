# Phase 3b — half split, goal decomposition, discipline (spec §8.2, §8.3, §11, §19.3)

Goal: markets split by half and goal-type and discipline sub-models, built on the
production full-time model (`phase1b_strength_open_xg`) without changing it. Order: (1) the
half split for goals, (2) discipline and corners, (3) goal decomposition (penalty, own goal;
set pieces need another signal, SOURCE_FEASIBILITY.md).

Status (2026-11-25): **P3b-1 acceptance approved (owner: "Approve as drafted"); building.
Dev result: FAILS check 2 alone (the 0-0 PPC on six 2020 refits); checks 1, 3-5 pass.
Owner: "Amend, judge on (i)" (D50): re-gated on dev, PASSES. Window (i) PASSES
(run `local-9de69db`). P3b-2 (serving) approved (D51), built; (e) 1-5 pass, (e) 6 is the first live week.**

Tick each item only when its acceptance check passes.

## Tasks

- [x] **P3b-1 Half split for goals (§8.2).** Drafted 2026-11-25 before building; owner,
      2026-11-25: "Approve as drafted" (D46: window (i); D47: logit-normal).

      **Seen so far** (metrics only, no requests, 2026-11-25; the holdout and 2026/27
      half-time outcomes not inspected beyond coverage counts):
      - Half-time score stored on 99.97% of dev matches (19,394 in the ten bundle
        leagues; 5 missing, in 62 and 136), 100% of the holdout (7,575) and of 2026/27
        so far (1,261). No row has a half-time score above the full-time one (40,097
        checked).
      - First-half share of 90' goals, warm-up + dev: home 0.442 (45,697 goals), away
        0.434 (36,284). By league 0.426 (141) to 0.453 (136); with about 8,000 goals per
        league the binomial SE is about 0.0055, so the league spread is small. 31.5% of
        matches are 0-0 at half time.
      - `has_half_split_stats`: 297 open rows available, 16 partial, 3 unknown (all
        stored competitions).

      **Scope.** Team goals only, in regular-season league matches of the ten bundle
      leagues (Phase 1a's scope), in league-seasons where `has_half_split_stats` is
      available (rule 8: otherwise no half markets, never an imputed split). Cups,
      national teams, player-level splits (which need event minutes), and corner and card
      splits come later.

      **(a) Mechanism (spec §8.2, as written).** The full-time matrix is primary. Within
      each posterior draw d of the production model, the 90' matrix M_d (Dixon-Coles rho
      and draw inflation kappa included, max_goals 15) is split by binomial thinning: the
      h home goals fall in the first half with probability p_home, independently, and the
      a away goals with p_away:

          P(HT = (x, y), FT = (h, a)) = M_d[h, a] · Bin(x; h, p_home) · Bin(y; a, p_away)

      Half scores sum to full time in every draw and the full-time matrix keeps rho.
      Second-half goals are FT − HT. Stated simplification (§8.2): no effect of the
      half-time score on the second half beyond what thinning implies. Layer 2 is
      untouched: half-time scores never enter it.

      **(b) The share model.** For side j of match i with N_ij 90' goals,
      x_ij ~ Binomial(N_ij, p_ij) (sides with N = 0 carry no information). Three nested
      variants, pre-registered in this order:
      - **S0, side only:** logit p = β_side, β ~ Normal(logit 0.44, 0.5).
      - **S1, + league:** + α_league, α ~ Normal(0, σ_league), centred,
        σ_league ~ HalfNormal(0.2).
      - **S2, + scoring team (the spec's pooling by team and league):** + u_team,
        u ~ Normal(0, σ_team), σ_team ~ HalfNormal(0.2). A team with no training match
        gets u = 0 (the pool mean).
      A conceding-team term and covariates (congestion, importance, formation) are §8.2's
      later refinement, not part of this item.

      Fitted jointly over the ten leagues by NUTS, 2,000 draws, as of each refit date on
      matches final by then (kickoff + 3 h ≤ as-of) within `lookback_days` (1,095, as
      Layer 2). Grid: every 28 days on the dev Mondays (D14); the share moves slowly.
      Share draws are paired with the full-time draws by index. They are independent
      fits, so no correlation is claimed from that (§11.3); mean probabilities don't
      depend on the pairing.

      **(c) Inference gates, every share refit:** R-hat ≤ 1.01, bulk ESS ≥ 400, no
      divergences.
      - PPC, dispersion: the variance of x given N, for N = 1, 2, 3, 4 and 5+, inside the
        posterior predictive 95% band. The same for the share of 0-0 half times among
        matches with goals.
      - Prior sensitivity: refit with the σ prior scales halved and doubled. The mean
        share of every league moves by less than 0.005.
      - Identifiability: α centred, and the σ_team posterior is reported against its
        prior.
      A refit that fails the gates falls back to the next simpler variant for that date
      and is counted. The chosen variant must pass at ≥ 97% of refits. If the dispersion
      PPC fails, I raise it rather than switching on my own to a beta-binomial (a
      per-match Beta share, which still sums exactly).

      **(d) Dev run.** Dev seasons 2019-2023. The full-time draws come from the fit cache
      of the production weekly run 43421580602 (no Layer 2 refits), predicted at the
      headline horizon exactly as its 1X2 was. Markets:
      - half-time 1X2 (headline);
      - HT/FT (nine combinations);
      - half-time O/U 0.5 and 1.5;
      - second-half 1X2;
      - half-time correct score.

      Baselines:
      - **B_clim:** each league's half-time 1X2 and HT/FT frequencies over the same
        training window as the share refit.
      - **S0 thinning:** the comparison for S1 or S2.

      **(e) Dev gate (all must pass):**
      1. **Coherence, exact, every match:**
         - the HT/FT nine sum to 1 and marginalise to the stored FT 1X2 (to 1e-9) and to
           the half-time 1X2;
         - the half-time matrix sums to 1 − the FT tail mass;
         - within a draw, 1H + 2H = FT (unit and property tests).
      2. **Share model chosen by the conditional score.** The score is
         −log P(HT score | FT score) per match, with the share integrated over its draws.
         S1 replaces S0 only if the paired 95% interval of the mean difference is below
         0; S2 replaces the chosen one likewise. Otherwise the simpler variant stays. The
         chosen variant passes (c) at ≥ 97% of refits.
      3. **Better than climatology:**
         - half-time 1X2 log loss and RPS below B_clim, paired 95% interval excluding 0;
         - HT/FT log loss likewise.
      4. **Calibrated:** ECE of each half-time 1X2 outcome and of half-time O/U 1.5 no
         more than 0.005 above its noise floor.
      5. **Segments (D18 rule):** no league worse than B_clim by more than 1.0% on
         half-time 1X2 log loss. If S1 or S2 is chosen, no league worse than S0 by more
         than 1.0% on the conditional score.
      6. **Leakage:** adding matches after the as-of changes no forecast and no share
         draw (tests). The share fit reads only outcomes final by its as-of. Odds are not
         read.

      **Reported, not gated:**
      - each variant's conditional score;
      - the posterior share per league and side, and the spread of team shares;
      - HT/FT ECE per combination;
      - the simplification check: among matches level at half time, the observed
        second-half goal rate against the one thinning implies.

      **(f) Promotion window (D46, owner).** On a dev pass, checks 1, 3 and 4 are run
      once on a window never used for half-time work, with the same share variant and
      the same rules:
      - **(i) 2026/27 to date, fixed now. Recommended.** The window is every 2026/27
        match in scope with kickoff before 2026-11-24 (1,261 matches, final before this
        draft; none of their half-time outcomes inspected):
        - matches from 9 November (126) use the stored live refits exactly as served;
        - the 1,135 earlier matches use a production-spec weekly walk-forward over the
          Mondays without a stored live refit, about 65 NUTS refits in CI;
        - the share is refit on the same Mondays.
        It is the live period of D38, scored as-of, and it answers once the refits have
        run.
      - **(ii) Live only, from the first stored live refit (9 Nov 2026),** judged at
        2,000 matches. At about 100 matches a week in the ten leagues, plus the winter
        breaks, that is around April 2027. Shadow until then. No CI cost.
      - **(iii) Open the 2024/25-2025/26 holdout a third time** (7,575 matches, half-time
        outcomes untouched). D38 declined a third opening for step (d).

      **(g) Spec point (D47, owner).** §8.2 says "share_1H ∼ Beta, hierarchically pooled by
      team and league". I propose the logit-normal hierarchy in (b): the same pooling, and
      it adds the side term (home 0.442 against away 0.434 above) without a nested Beta
      construction. A Beta hierarchy (league mean ~ Beta, team ~ Beta(m·κ, (1 − m)·κ)) is
      the alternative. The per-match Beta share in (c) stays an option for overdispersion
      either way.

      **Raised while building (2026-11-25), before any dev score:** the dispersion PPC
      in (c) fails. This was found at the first share refit (as of 2019-07-22, training
      2016-2019). The half-time splits are **under-dispersed**: goals are spread across
      the halves more evenly than binomial thinning allows.
      - PPC quantiles: N = 1 0.73, N = 2 0.47, N = 3 0.00, N = 4 0.01, N = 5+ 0.00. The
        0-0 half-time PPC passes at 0.05. S0, S1 and S2 are alike.
      - Direct check on warm-up + dev (62,138 sides with a goal, pooled share 0.4385):
        the variance of first-half goals against binomial is 0.986 at N = 2, 0.96 at
        N = 3, 0.92 at N = 4 and 0.78 at N = 5. At N = 5, all five or none in the first
        half happen 3.7% of the time against 7.2% for a binomial. Per match (total
        goals), the ratio is 0.94 at 3 goals and 0.85 at 6.
      - (c)'s named fallback, a per-match Beta share, can only widen the split
        (over-dispersion), so it doesn't apply. Nothing has been changed; it is raised to
        the owner.
      - Also seen: S2's R-hat was 1.012 at that refit (S0 1.007, S1 1.010; no
        divergences).
      - Cost: grouping the sides by (side, league, team) gives the same likelihood up to
        a constant and the same posterior, at 13 s, 14 s and 38 s per fit. That is about
        3.3 hours for the dev share refits with the sensitivity fits, in the local model
        container (D13).

      *Amended 2026-11-25, before any dev score (owner: "Report-only, as D20"; D48):*
      1. The dispersion PPC (N = 1, 2, 3, 4, 5+) is **reported, not gating**, as D20 did
         for goal totals. Binomial thinning stays as §8.2 writes it, a stated
         simplification (goals spread across the halves more evenly than it implies).
         The 0-0 half-time PPC stays gating. Checks 3-5 decide whether it matters for
         the markets.
      2. NUTS warm-up is 1,000 steps (draws stay 2,000), a sampler setting.
      3. Reported, not gated, beside the dispersion PPC: half-time O/U 0.5 and 1.5 ECE
         in the top fifth of matches by expected total goals, where most sides with 3+
         goals are.

      **Built (2026-11-25), before any dev score:**
      - `adatta/sim/half_split.py` (numpy): thinning, the half markets (half-time 1X2,
        HT/FT, half-time O/U 0.5 and 1.5, second-half 1X2, half-time correct score),
        check 1's coherence, and the conditional score.
      - `adatta/model/half_split.py` (model container, D13):
        - the data (half-time score null when not stored; scope = league-seasons with
          `has_half_split_stats` available; training uses any stored half-time score);
        - the 28-day share plan (dev only), S0-S2, and the gates of (c) as amended;
        - CLI `run --variant`.
        The fit groups the sides by (side, league, team): the same likelihood up to a
        constant and the same posterior.
      - `adatta/eval/half_split.py`:
        - `matrices` rebuilds each dev target's posterior-mean 90' matrix from run
          43421580602's own fit cache (its stored config hash `2a82dbe0285182f9`). Every
          target's 1X2 must equal the run's stored one to 1e-9, or the stage stops. The
          current production hash `a215d52e759864ed` holds later refits at a few dates
          (France 2019: up to 0.0084 apart in p_home), so it is not used.
        - `assemble` implements (e) and the reported items.
        - B_clim uses Jeffreys pseudo-counts (0.5 per outcome).
        - A target's share is the latest share refit at or before its forecast's as-of.
      - `adatta/model/backtest.py`: `score_targets(..., matrix=True)` adds the
        posterior-mean matrix using the vectorised `serve.score_matrices` (equal to the
        per-draw loop to 1e-12). The default path is unchanged.
      - The posterior-mean half probabilities come from the mean 90' matrix and 200 share
        draws: the split is linear in the matrix and the fits are independent.
      - `tests/test_half_split.py` (12).

      **Dev result (2026-11-25): FAILS check 2 alone; checks 1, 3, 4 and 5 pass. Not
      promoted; nothing tuned.** Run `local-7d419a7`: matrices from run 43421580602's fit
      cache, identical to its 1X2 on all 19,254 dev targets, and 183 share refits (S0, S1
      and S2 × 61 dates).
      - **Rerun of killed refits:** the S1 and S2 containers were killed mid-run, likely
        out of memory: S1 after 58 dates, S2 after 45. The missing dates were rerun with
        `--only`, with the same seed and code apart from that option.
      - **Scope:**
        - 17,723 targets scored. The 1,531 out of scope are 4 matches with no half-time
          score, plus the 2022 seasons of Ligue 2, 2. Bundesliga, Serie B and Segunda.
          Those four have no open `has_half_split_stats` row in the capability table (an
          audit gap; their half-time scores are stored).
        - Of the 17,723, 1,550 fall on the 6 S0 refits that failed (c) and have no
          fallback, so checks 3-5 score 16,173.
      1. **Coherence:** 0 of 16,173 incoherent. **Pass.**
      2. **Share model chosen by the conditional score:** S0. **FAIL.**
         - S1 vs S0: +0.0000 [-0.0002, +0.0002]. S2 vs S0: +0.0000 [-0.0002, +0.0003].
           Neither league nor team terms help, so S0 stays.
         - S0 passes (c) at 55 of 61 refits (90%, against the 97% needed). All 6 failures
           are the 0-0 half-time PPC, at quantiles 0.000-0.020 against the 0.025 band
           edge. They are the six refits from 2020-05-25 to 2020-11-09, whose training
           windows include the 2020 restart (no crowds, five substitutes, drinks breaks).
           Elsewhere that quantile has a median of 0.135 and a maximum of 0.37.
         - S1 fails (c) at 11 of 61 refits and S2 at 59 of 61 (mostly convergence: tiny
           league and team spreads). Neither is chosen anyway.
      3. **Better than climatology: pass.**
         - Half-time 1X2 log loss 1.0463 against B_clim 1.0759: -0.0296 [-0.0332, -0.0261]
           (-2.8%).
         - RPS: -0.0084 [-0.0094, -0.0074].
         - HT/FT log loss 1.9098 against 1.9683: -0.0585 [-0.0635, -0.0534] (-3.0%).
      4. **Calibrated** (ECE against its noise floor): half-time home 0.0083 (floor
         0.0102), draw 0.0069 (0.0092), away 0.0043 (0.0092), over 1.5 0.0091 (0.0093).
         **Pass.**
      5. **Segments:** every league beats B_clim on half-time 1X2 log loss. **Pass.**
      - **Reported, not gated:**
        - Conditional score: S0 1.33369, S1 1.33344, S2 1.33347.
        - Simplification check: after a level half time, 1.401 second-half goals observed
          against 1.441 implied. Thinning overstates them by about 3%, the same
          under-dispersion D48 recorded.
        - Top fifth by expected goals: half-time O/U 0.5 ECE 0.0170 (floor 0.0162),
          O/U 1.5 0.0140 (floor 0.0210).
      - **Reading:** the half markets themselves do well: better than climatology by
        about 3%, calibrated, and better in every league. The failure is in the share
        model's own gate: the 0-0 PPC on six 2020 training windows. Following the
        acceptance, the gate is not relaxed after seeing the score. Raised to the owner;
        window (i) stays unopened.

      *Amendment 2 (2026-11-25, after the dev result; owner: "Amend, judge on (i)"; D50),
      disclosed as made after seeing the dev score:*
      1. **The 0-0 half-time PPC is reported, not gating,** like the dispersion PPC (D48).
         Both measure the shape of the split, which binomial thinning cannot fit exactly.
         A share refit then passes (c) on convergence (R-hat, ESS, divergences) and prior
         sensitivity.
      2. **Dev is re-gated from the stored refits of run `local-7d419a7`,** with no refit
         and nothing else changed: the same matrices, draws, variants, selection rule and
         checks 1-5. The result is recorded beside the first, which stands as run.
      3. **Window (i) (D46) decides,** with checks 1, 3 and 4 as in (f). It has never been
         inspected for half-time work.

      **Dev re-gated under amendment 2 (2026-11-25, run `local-a21ae9d` on the stored
      refits of `local-7d419a7`; no refit): PASSES, S0.** The first result above stands
      as run.
      - 17,723 scored (out of scope as before).
      - **Check 2:** S0 passes (c) at 61 of 61 refits. S1 vs S0: -0.0000 [-0.0002,
        +0.0002]; S2 vs S0: +0.0000 [-0.0002, +0.0002]; S0 stays.
      - **Check 1:** 0 incoherent.
      - **Check 3:**
        - Half-time 1X2 log loss 1.0467 against 1.0755: -0.0287 [-0.0321, -0.0254]
          (-2.7%).
        - RPS: -0.0081 [-0.0091, -0.0072].
        - HT/FT log loss 1.9111 against 1.9687: -0.0576 [-0.0624, -0.0528] (-2.9%).
      - **Check 4, ECE against its floor:** home 0.0063 (0.0097), draw 0.0057 (0.0088),
        away 0.0037 (0.0086), over 1.5 0.0095 (0.0090). Over 1.5 is within the 0.005
        margin.
      - **Check 5:** every league better than B_clim.
      - **Reported:**
        - After a level half time, 1.398 second-half goals observed against 1.441
          implied.
        - Top fifth by expected goals: O/U 0.5 ECE 0.0178 (floor 0.0149), O/U 1.5 0.0146
          (floor 0.0198).
      - Window (i) decides (checks 1, 3, 4).

      **Window (i) result (2026-11-25, run `local-9de69db`): PASSES, S0.** Gating checks 1,
      3 and 4 (D46, D50).
      - **Scored:** 1,247 matches, the 2026/27 matches with kickoff before 2026-11-24,
        none out of scope.
        - 1,137 use walk-forward matrices from CI run 45603457907.
        - 110 use the live Monday refit they were served from, identical to the served
          1X2 to 1e-9.
      - **Shares:** S0 refit on the 17 weekly Mondays from 2026-08-03 to 11-23
        (`local-81f6449`). All 17 pass (c).
      - **Check 1:** 0 incoherent.
      - **Check 3:**
        - Half-time 1X2 log loss 1.0592 against 1.0849: -0.0257 [-0.0377, -0.0138]
          (-2.4%).
        - RPS: -0.0074 [-0.0107, -0.0040].
        - HT/FT log loss 1.9232 against 1.9788: -0.0557 [-0.0731, -0.0383] (-2.8%).
      - **Check 4, ECE against its floor:** home 0.0279 (0.0358), draw 0.0135 (0.0313),
        away 0.0138 (0.0328), over 1.5 0.0269 (0.0332). All are under the floor.
      - **Reported, not gating on (i):**
        - **Check 5:** nine leagues are better than B_clim. Serie B (136, 120 matches)
          is worse: +3.07%, a log loss difference of +0.0329 [+0.0067, +0.0592] by
          bootstrap.
          - It comes from the full-time model, not the split. Serie B's full-time 1X2
            log loss on the same matches is 1.1001, against 1.0931 for a constant fitted
            in-sample to these results.
          - Recorded for the Layer 2 watch; nothing tuned.
        - After a level half time: 1.567 second-half goals observed against 1.476
          implied. On dev it was 1.398 against 1.441, so the sign differs and neither
          window points to a correction.
        - Top fifth by expected goals (250 matches): O/U 0.5 ECE 0.0219 (floor 0.0579),
          O/U 1.5 0.0398 (floor 0.0742).
      - **Fixed while assembling, no score effect:** live rows carried `as_of` labelled
        GMT and walk-forward rows UTC, which polars would not concatenate. Both are now
        UTC: at the source, and on load for the parts already stored.

      **Then.** A serving acceptance is drafted after the promotion result, before
      anything is shown. It covers the markets in the same projection run as the 1X2,
      the match-page panel, and the coherence checks at serve time.

      **Cost:** 0 API requests and no Layer 2 refits for dev. About 180 small share fits
      (3 variants × about 60 dates), roughly 3 hours. They run as one backtest-type
      workflow, alone, and not on a Monday. Window option (i) adds about 65 Layer 2 NUTS
      refits in CI, as a second workflow after the dev one.

- [x] **P3b-2 Serve the half markets. Served (D51), the share refit weekly in `serve.yml`.** Drafted 2026-11-25, after the P3b-1 window (i)
      pass and before building or showing anything. Owner, 2026-11-25: "Approve as
      drafted" (D51: the three gated markets; to the page after (e) 1-5).

      **What is served.** Only the markets that gated on dev and window (i):
      - half-time 1X2 (`HT1X2`: home, draw, away; checks 3 and 4);
      - HT/FT (`HTFT`: the nine combinations `1/1` ... `2/2`; check 3);
      - half-time O/U 1.5 (`HTOU` 1.5: over, under; check 4).

      Half-time O/U 0.5, second-half 1X2 and the half-time correct score were scored
      but never gated (the top-fifth O/U 0.5 ECE was above its floor on dev; the
      second-half rate after a level half time has opposite signs on dev and the
      window). They stay unserved; owner choice (h).

      **Scope.** As P3b-1: regular-season league matches of the ten bundle leagues, in
      league-seasons where `has_half_split_stats` is available. Cup ties (served as the
      home side's league fixture), national teams and the C2 leagues get no half markets
      until their own acceptance. Out of scope means no half rows (rule 8), never an
      imputed split.

      **(a) The share refit in production.** S0 as chosen, with the (c) gates as amended
      (D48, D50: convergence and prior sensitivity gate; both PPCs are reported).
      - One refit every Monday as of 00:00 UTC, jointly over the ten leagues, on matches
        final by then within `lookback_days`. These are the same Mondays as window (i).
        Results-trigger refits of Layer 2 (D41) reuse the latest Monday share.
      - It runs as its own job in `serve.yml`, on the Monday dispatch, after the bundle
        refits. It is a single S0 fit plus two sensitivity fits, about 1 minute, with
        `max-parallel 1` unchanged.
      - Draws go to R2 under `serving/half/`. A `model_run` row (window live, component
        `half_split`) records the as-of, the gates and the training hash.
      - A refit that fails its gates is recorded and not used. There is no simpler
        variant than S0, so the last passing refit stays in use. A share refit more than
        28 days old (the dev grid) is not used, and in-scope fixtures then get no half
        rows; the stale-refit report covers it as for Layer 2 (`STALE_AFTER`).

      **(b) Projection.** Half markets are written by `serve.run_projection` in the same
      projection run, for the same match and milestone as the 90' markets, and from the
      same Layer 2 refit's draws. `component_versions` names the share refit used.
      - The 2,000 share draws are thinned evenly to the 400 stored 90' draws
        (`max_pred_draws`) and paired by index (as (b) of P3b-1; no correlation is
        claimed).
      - The published probability is the mean over draws. The 5th-95th interval is
        taken per draw, as for every other market.
      - A fixture already projected before deployment gets half markets from its next
        milestone. No past milestone is rewritten.
      - The leak rule is the same as Layer 2's. The share refit used has as-of ≤ the
        projection time and reads only outcomes final by its as-of. Odds are not read.

      **(c) Coherence at write time.** Before a fixture's half rows are written:
      - the HT/FT nine sum to 1;
      - they marginalise to the 90' 1X2 being written for that milestone, to 1e-9, and to
        the half-time 1X2;
      - half-time O/U 1.5 is computed from the same half-time matrix.
      A fixture that fails is reported as a problem, and gets its 90' rows and no half
      rows.

      **(d) API and match page.**
      - A "Half time" panel shows the half-time 1X2, the HT/FT 3×3 grid and half-time
        O/U 1.5, with intervals, for the latest milestone.
      - As for the score matrix (§11.2), the view recomputes the half markets from the
        stored Layer 2 refit and share refit and checks them against the stored rows to
        1e-9 (`COHERENCE_TOL`). An incoherent recomputation is not shown, and the
        coherence flag says why.
      - Out of scope, or no passing share refit: the panel says which, in one line.
      - No odds anywhere on the panel.

      **(e) Acceptance (all must pass before the panel is shown):**
      1. **The 90' markets are untouched.** With the half split switched on, every 90'
         row a projection writes is identical to the one written with it off (test, on a
         stored refit).
      2. **Replay of window (i).** For the 110 live window matches, the half-time 1X2,
         HT/FT and O/U 1.5 recomputed by the serving code from the stored live refits
         and the window's S0 Monday refits match the window (i) rows (`local-9de69db`)
         to within 0.001 absolute. The difference is Monte Carlo only: the window used
         the posterior-mean matrix with 200 share draws.
      3. **Coherence:** (c) holds on every replayed match, and the unit tests break it
         on purpose.
      4. **Scope:** tests show no half rows for a cup tie, a national match, a
         league-season without `has_half_split_stats`, a share refit failing its gates,
         or a share refit older than 28 days.
      5. **Leakage and idempotence:**
         - a share refit dated after the projection time is refused;
         - writing the same (match, milestone) twice adds nothing.
      6. **Live, first week after deployment:** every in-scope fixture with a 90'
         milestone has its half rows, or a stated reason. The page's coherence flag is
         true on all of them. The Monday share refit passes its gates in CI.

      **Reported, not gated:** the live half-time record (log loss and RPS against B_clim
      per league, half-time 1X2 and HT/FT) on the played page, from the first served
      match. Serie B is watched there (P3b-1 window: +3.1% against climatology, from its
      90' model).

      **(h) Owner choices.**
      - **Markets: the three gated markets only (recommended),** or also O/U 0.5 and
        second-half 1X2, shown as unvalidated.
      - **Deployment: straight to the page after (e) 1-5 (recommended).** Window (i) was
        the promotion test, and (e) 6 is checked in the first week. The alternative is a
        shadow week with rows written but the panel hidden.

      **Cost:** 0 API requests (half-time scores already arrive with results). About 1
      minute of CI a week for the share refit. Projection time rises by the thinning:
      400 draws × a 16 × 16 matrix per fixture, well under a second.

      **Built (2026-11-25), (e) 1-5 pass; (e) 6 after deployment.**
      - **Share refit:** `python -m adatta.model.half_split live`. S0 as of Monday 00:00
        UTC, 400 thinned draws, the (c) gates as amended. It writes to
        `serving/half/S0/<date>.npz` and a `model_run` row (`half_split_S0`, component
        `half_split`, live), and waits ("not ready") while a result before the as-of is
        missing. It is the new `share` job in `serve.yml`, after the bundle refits, skipped
        for a trigger as-of.
      - **Projection:** `serve.run_projection(..., half_split=True)` from the capture tick
        (`adatta/sim/half_serve.py`). The rows are `HT1X2` (1, X, 2), `HTFT` (`1/1` ...
        `2/2`) and `HTOU` 1.5 (over, under). `component_versions["half_split"]` names the
        share refit used.
      - **Match view:** `half_coherence` and `half_reason` on the match API, and the "Half
        time" panel (half-time 1X2, the HT/FT grid, half-time O/U 1.5). The half markets
        are left out of the 90' market grid. The "Half-split" entry under "Not available
        yet" is removed.
      - **(e) 1:** the 90' rows are identical with the split on and off (probability and
        interval, every selection).
      - **(e) 2:** replay of window (i): 110 live matches through the serving code against
        `local-9de69db` (`python -m adatta.eval.half_split replay --matrices local-81f6449
        --shares local-81f6449 --rows local-9de69db`). The maximum absolute difference is
        5.5e-5 on half-time 1X2, 5.5e-5 on HT/FT and 6.2e-5 on O/U 1.5, against 0.001.
        **Passes.**
      - **(e) 3:** the HT/FT nine sum to 1 and marginalise to the stored 90' 1X2 and the
        half-time 1X2 to 1e-9; the per-draw markets equal P3b-1's split to 1e-12. Tests
        break coherence on purpose:
        - at write, the fixture keeps its 90' rows only and a problem is reported;
        - at view, a stored row moved by 1e-6 is not shown.
      - **(e) 4:** no half rows for a cup tie, a league-season with the capability
        `partial`, a failed share refit, one older than 28 days, or none. The last passing
        refit is used when the newest one failed.
      - **(e) 5:** a share refit dated after the projection time is not used, and a second
        tick adds no rows. The production refit records itself once, refuses a non-Monday
        and waits for missing results.
      - 583 tests pass; ruff and mypy are clean.
      - **Local page check:** match 135 shows the reason line ("no usable share refit"),
        because production has no share refit until this code runs in CI.
      - **(e) 6, live, from deployment:**
        - The first share refit runs on the next Monday dispatch (2026-11-30). A serve
          dispatch with `as_of` 2026-11-23 would start the half markets this week: the
          bundle refits for that Monday already exist and are reused.
        - Then for a week: every in-scope fixture with a 90' milestone has its half rows
          or a stated reason, the page's coherence flag is true, and the share refit
          passes in CI.

- [ ] **P3b-3 Discipline: team cards with referee strictness (§8.4, Layer 5c). Open: live
      shadow window (O6, D74 revised), read after 2027-02-07, then 2027-06-15 if not passed.** Drafted
      2026-11-27 before building (owner: "Yes, that order", item 3). **Approved
      2026-11-27** (owner: "Approve as drafted", D66): window (i), negative binomial,
      league matches only.

      **Seen so far** (counts and spreads only, no requests, 2026-11-27). Card numbers
      come from warm-up + dev (2016-2023). Holdout and 2026/27 card outcomes were not
      inspected beyond coverage.
      - **Coverage:** card, foul and corner counts for both teams on 100% of stored
        matches in the ten bundle leagues, 2016-2025. The referee is named on 99.6-100%.
      - **Cards per match** (yellow + red as the provider counts, both teams),
        2016-2023:
        - top flights: Premier League 3.64, Ligue 1 4.00, Bundesliga 3.92, Serie A 4.77,
          La Liga 5.24;
        - second tiers: 3.73 to 5.30.
        - Variance / mean 0.93-1.26, close to Poisson at match level.
        - Red cards 0.21 per match.
        - The yearly mean moves 4.16 (2020) to 4.61 (2019).
      - **Referees:** 26-61 per league with at least 10 dev matches (median 28-72 each).
        The sd of their true cards-per-match means (method of moments) is 0.19
        (Bundesliga) to 0.59 (Segunda), against a single match's sd of 2.1-2.6.
      - **Teams:** the sd of a team-season's true cards per team-match is 0.19-0.38,
        against 1.4-1.7 for a single team-match. Two teams together are about the same
        size as the referee. Each is roughly 5-12% of a match's cards: real, but modest.
      - **When the referee is known** (2026/27 matches tracked from at least 72 h
        before kickoff; 9-26 per league):
        - every top flight and second tier except Spain's is named at least 24 h ahead
          in 74-100% of matches, with a median of 35-58 h;
        - La Liga's median is 8 h (none at 24 h, 80% by T-60m) and Segunda's 10 h (4% at
          24 h, all by T-60m).

        This matches D26.

      **Scope.** Team cards (yellow + red, as the provider counts) in regular-season
      league matches of the ten bundle leagues, where `has_cards_data` holds (rule 8:
      otherwise no card markets).
      - **Markets:** total match cards (the distribution; O/U 3.5, 4.5, 5.5) and team
        cards (O/U 1.5, 2.5).
      - **Later items:** red-card probability (a separate, heavily shrunk process,
        §8.4), fouls (tier 2), player cards, corners (P3b-4), cups, national teams, and
        importance and derby terms (§8.4's other inputs, as a gated refinement).
      - Layer 2 is untouched. Cards feed markets only (§8.4: "Layer 6 only as minor
        context", not used here).

      **(a) The model.** For team j against opponent o in match i, with referee r of
      country c:

          y_ij ~ NegBinomial(mu_ij, phi)          (owner choice 2)
          log mu_ij = c[l, s] + h·home_ij + a[j] + b[o] + s_ref[r]

      - **c[l, s]**, league-season level: ~ Normal(c_l, σ_season), so the current
        season's level is pooled to the league's while it has few matches.
      - **h**, home term.
      - **a[j]**, own card tendency: ~ Normal(0, σ_a), team pooled to league through
        c_l.
      - **b[o]**, the cards a team draws from its opponents (the spec's "opponent foul
        tendency"): ~ Normal(0, σ_b).
      - **s_ref[r]**, referee strictness: ~ Normal(0, σ_ref), one per referee identity
        (`features.referees`, the country's pool across tiers). A referee with no
        training match gets a draw from the pool, Normal(0, σ_ref), as does any match
        whose referee isn't known at the horizon. A new team gets a = b = 0.
      - **Priors:** σ ~ HalfNormal(0.3); c_l ~ Normal(log 2.2, 0.5); h ~ Normal(0, 0.2);
        phi ~ Gamma(2, 0.1).
      - **Fitting:** per bundle (one referee pool per country), on league matches final
        by the as-of (kickoff + 3 h) within 730 days. NUTS, 2,000 draws, refit every 28
        days on the dev Mondays (D14).
      - The two teams' counts are independent given the referee and teams. That's an
        assumption: the PPC below checks it, and a shared match term is the named fix,
        raised first.

      **Three nested variants, pre-registered in this order:**
      - **C0:** league-season level and home only (climatology with pooling).
      - **C1:** + a and b (team only).
      - **C2:** + s_ref (the referee). The item is about C2. The referee enters only if
        C2 beats C1.

      **(b) Horizons:**
      - **Headline T-60m:** the referee from the final record. Live, it is known by then
        in 80-100% of matches in every league.
      - **T-24h, reported:** the actual referee in every league except La Liga and
        Segunda, which draw from the pool (from the live timing above, not D26's
        optimistic rule).

      **(c) Inference gates, every refit:**
      - R-hat ≤ 1.01, bulk and tail ESS ≥ 400, no divergences;
      - PPC: dispersion of team cards and of total cards inside the posterior predictive
        95% band; the correlation between the two teams' counts reported;
      - prior sensitivity: σ priors halved and doubled, every referee's posterior mean
        moves by less than 1 posterior sd;
      - identifiability: the correlation between a and b reported.

      A failing refit falls back to the next simpler variant for that date and is
      counted. The chosen variant must pass at ≥ 97% of refits.

      **(d) Dev run.** Dev seasons 2019-2023, at T-60m.
      - **Score:** the RPS of the total-cards distribution (0-40, team caps at 20) per
        match, plus O/U 4.5 log loss and team O/U 1.5 log loss.
      - **B_clim:** each league's empirical distribution of team cards, home and away,
        over the same 730-day training window.

      **(e) Dev gate (all must pass):**
      1. **Coherence, exact:** the total distribution is the two team distributions
         convolved, and sums to 1 minus the cap's tail. O/U probabilities are monotone
         across lines (tests).
      2. **Variant chosen by total-cards RPS:** C1 replaces C0, and C2 replaces C1, only
         if the paired 95% interval of the mean difference is below 0.
      3. **Better than B_clim:** total-cards RPS and O/U 4.5 log loss, paired 95%
         interval below 0.
      4. **Calibrated:** ECE of O/U 3.5, 4.5 and 5.5 within its noise floor + 0.005.
      5. **Segments:** no league worse than B_clim by more than 1.0% on total-cards RPS,
         and, if C2 is chosen, none worse than C1 by more than 1.0%.
      6. **Leakage:** adding later matches changes no forecast. A referee's estimate
         reads only matches final by the as-of. Odds are not read.

      **Reported:** each variant's scores; σ_ref, σ_a, σ_b and phi over time; the
      referee effect for the T-24h pool leagues; RPS at T-24h; scores by league.

      **(f) Promotion window (owner choice 1).** On a dev pass, checks 1, 3 and 4 run
      once on a window never used for card work, with the chosen variant:
      - **(i) 2026/27 to date, fixed now (recommended).** Every in-scope 2026/27 match
        with kickoff before 2026-11-27 (1,269 matches). The card model refits on the
        same 28-day Mondays, with no Layer 2 dependency.
      - **(ii) Live only,** from the first shadow forecast, judged at 2,000 matches
        (around April 2027).
      - **(iii) Open the 2024/25-2025/26 holdout** for card outcomes (never used for
        cards). That would be the holdout's third opening.

      **(g) On a pass,** serving the card markets is its own item, with the dashboard
      and the market comparison where card odds are stored. **On a fail,** nothing is
      served.

      **Power (D59):**
      - Dev has about 19,000 matches, enough to detect a referee gain in RPS of a few
        tenths of a percent.
      - On window (i) (1,269 matches) the comparison is against climatology. There
        the team and referee terms together move about 10-15% of the cards' spread, so
        the expected gain is larger.
      - Recomputed from dev pairs before the window is read.

      **Cost:** 0 API requests. Small fits (about 90 team and 70 referee effects per
      bundle, about 1,500 matches): an estimated 20-60 s each, so about 1,000 fits for
      dev with the sensitivity runs. That is one backtest-type CI run of about 25 jobs,
      under an hour, one at a time, not on a Monday.

      **Owner choices:**
      1. **Promotion window:** (i) 2026/27 to date, fixed (recommended) / (ii) live only
         / (iii) the holdout's third opening.
      2. **Count likelihood:**
         - (a) negative binomial with a learned phi (recommended): Poisson is its limit,
           and the match-level ratio up to 1.26 includes referee and team spread the
           model explains;
         - (b) Poisson.
      3. **Cups:**
         - (a) league matches only now, with cups added in the tier-3 / cups-in-training
           work (item 5 of the agreed order) (recommended);
         - (b) domestic cup matches between two bundle sides in training now, which add
           referee matches.

      **Built 2026-11-27, not run.** Details fixed here, before any score:
      - **Table** (`adatta/features/cards.py`, built locally, `features/cards/v1/
        bf5eba3cbfc7fa50`): 76,408 team-matches; referee named on 99.7-100% per league.
        All three variants train on rows with a named referee, so they share their rows.
      - **Model** (`adatta/model/cards.py`):
        - NUTS 1,000 draws × 4 chains (D67), target_accept 0.95 (P's); the league-season
          level is c_l + δ with δ ~ Normal(0, 0.1) fixed (D67); the team and referee terms
          non-centred; 400 draws kept.
        - C2 refitted at prior ×0.5 and ×2 on every refit (the sensitivity check);
        - the PPC uses 200 draws.
      - **Scores** (`adatta/eval/cards.py`):
        - `rps_total` is the discrete CRPS of the total over 0-40 (unnormalised; only
          differences are read);
        - B_clim uses 0.5 pseudo-counts per value 0-20;
        - a refit failing (c) is replaced by the next simpler variant for that refit
          (C2 → C1 → C0 → B_clim). The gate reads these effective rows.
      - **Window (i)'s refits** train, as P3b-1's did, on the 730 days before each
        Monday, which reach into 2024/25 and 2025/26. Those are history for a live
        forecast, not holdout targets.
      - **Judging:** the judge step refuses to read window (i) unless the named dev run
        passed, and a store marker allows one reading.
      - **Tests:** 9 in `tests/test_cards.py`: table, leakage, holdout refusal,
        distributions, referee pool, scoring, PPC calibration, variant choice, fallback.
        2 in `tests/test_cards_model.py` (CI model job): each variant's terms, and
        recovery of six referee effects.
      - **Run:** `cards.yml`, stage dev: 25 jobs, about 60 fits each, estimated 3-4 hours
        at 1,000 draws (D67). It runs after P3-j step 2's run, one at a time, not on a
        Monday.
      - **D67 applied:** `ppc` gates on the total's dispersion alone. The team's dispersion
        and the teams' correlation are kept in each refit's diagnostics. The dev report
        adds the team O/U ECE against its floor and the median team-PPC quantile
        (reported). Tests pass locally (9) and in the model container (2).

      **Raised while building (2026-11-27), before any score: D67. Approved 2026-11-27**
      (owner: "Approve as drafted").

      The recovery test in CI (runs 46014739829 and the next) and one real refit run
      locally (England as of 2021-01-25: 3,552 rows, 49 teams, 46 referees, 6
      league-seasons; diagnostics only, no forecast scored) found three things.

      1. **The learned league-season sd diverges.** With only 2-3 seasons per league in a
         730-day window, σ_season isn't identified: 3 divergences non-centred, 72
         centred. This is D21's reset problem again. **Proposed:** a fixed sd, δ ~
         Normal(0, 0.1). Yearly card levels moved about ±5% over 2016-2023. With it:
         - the recovery tests pass in the local container (0 divergences);
         - the real refit is clean in all three variants (R-hat ≤ 1.003, ESS ≥ 2,300,
           0 divergences);
         - C2's prior sensitivity moves no referee more than 0.04 sd.
      2. **Team cards are under-dispersed, and the two teams are positively linked.** At
         that refit, under C2:
         - the Pearson dispersion of team cards is 0.91;
         - the team-dispersion PPC quantile is 0.00 (C1 0.005);
         - the observed correlation of the two teams' counts is 0.14, against the
           model's 0.03;
         - the match-total PPC passes (quantile 0.70; C1 0.94).

         A negative binomial can't go below Poisson, and the draft's named fix (a shared
         match term) would add spread, making the team check worse. The two errors
         offset in the total, which is the headline market.

         **Proposed (as D48 did for the half split):**
         - the team-dispersion PPC is reported, not gating;
         - the total-dispersion PPC stays gating;
         - team O/U calibration is reported, and team markets aren't served without
           their own check;
         - same-game combinations of the two teams' cards are not claimed (§11.3).

         An under-dispersed likelihood (Conway-Maxwell-Poisson) with a match term is
         the larger alternative, left for later.
      3. **Fits are slower than the draft's estimate.** In the container a refit's five
         fits take about 16 minutes (C0 120 s, C1 207 s, C2 218 s, sensitivity about
         440 s). At 2,000 draws, bulk ESS was 2,300-3,000, against a gate of 400.
         **Proposed:** 1,000 draws × 4 chains (the fit time roughly halves, and ESS stays
         well above 400). The dev run is then about 25 jobs of 1.5-2 h, about 3-4 h in
         all.

      Nothing has been scored, and these change no metric or gate threshold. They're
      raised because 1 and 3 change approved settings and 2 changes what gates.

      **Dev run, 2026-11-28: the gate fails on (c); window (i) is not opened.** Run
      46078971953 (25 jobs, cards table bf5eba3cbfc7fa50), 17,721 dev matches at T-60m.

      | check | result | pass |
      |---|---|---|
      | 1 coherence | largest tail beyond the caps 1.2e-06 | yes |
      | 2 C1 vs C0, total-cards RPS | −1.17% [−0.0173, −0.0116] | C1 replaces C0 |
      | 2 C2 vs C1, total-cards RPS | −0.59% [−0.0101, −0.0044] | C2 replaces C1 |
      | 2 refits passing (c), chosen variant | C0 57.1%, C1 72.8%, C2 73.9% (97% needed) | **no** |
      | 3 C2 vs B_clim, total-cards RPS | −1.83% [−0.0270, −0.0186] | yes |
      | 3 C2 vs B_clim, O/U 4.5 log loss | −1.82% [−0.0147, −0.0095] | yes |
      | 4 ECE, O/U 3.5 / 4.5 / 5.5 (floor) | 0.0115 (0.0105) / 0.0124 (0.0110) / 0.0124 (0.0100) | yes |
      | 5 segments, by league vs B_clim / vs C1 | worst −0.42% / +0.00% | yes |

      - **Reported:** T-24h vs B_clim RPS: C2 −1.68%. Team O/U ECE (floor): 1.5 0.0089
        (0.0072), 2.5 0.0111 (0.0073). Medians: σ_ref 0.106, σ_a 0.101, σ_b 0.085,
        phi 64.5.
      - **Every failing refit fails one check, the total-cards dispersion PPC.**
        Convergence (R-hat, ESS, divergences) and C2's prior sensitivity pass at all 261
        refits of every variant.
        - **The failures go both ways** (corrected 2026-11-28; the draft below first said
          only "too narrow", read from a C0 refit). Under C2, 54 failing refits have a
          model total *wider* than observed (PPC quantile about 0): Italy 44, France 7,
          Spain 3. 14 have it *narrower* (quantile about 1): Spain 13, England 1. Under C0
          almost all are narrower (107 of 112).
        - Medians over dev (observed): total dispersion is 1.19 in England, 1.18 in Spain,
          1.14 in Germany, 1.10 in France and 1.01 in Italy. Team dispersion is 1.03,
          1.03, 0.99, 0.95 and **0.88**.
        - The two teams' counts are linked in every league: observed correlation 0.14-0.18
          (median), against the model's 0.03-0.05 under C2. Over dev, observed minus
          replicated is +0.124 (median).
        - The failures cluster by league: under C2, Italy fails 44 of 51 refits, Spain
          2023 10 of 11, France 2020 6 of 10. England fails 1 of 54 and Germany none.
        - D67 expected the team-level errors to offset in the total, from one England
          refit; over dev they do not in these leagues.
      - The dev scores are the tuning window's, so the rule gives "do not proceed", and
        nothing is served. The window (i) marker is untouched.

      **Raised: D69, drafted 2026-11-28. Approved 2026-11-28 (owner: "Approve D69 (a)").** The team terms are independent
      given the rates, so nothing in the model links the two sides of a match.
      - **(a) A shared match frailty, closed form (recommended).** Both teams' rates share
        one Gamma(phi, phi) multiplier per match. Integrated out, the joint pmf is the
        bivariate negative binomial:

        P(y₁, y₂) = Γ(φ+y₁+y₂) / (Γ(φ) y₁! y₂!) · (φ/(φ+λ₁+λ₂))^φ ·
        λ₁^y₁ λ₂^y₂ / (φ+λ₁+λ₂)^(y₁+y₂).

        - There are no latent variables per match, so fit time stays about the same.
        - The total is NB(λ₁+λ₂, φ), and the correlation is positive.
        - Each team's own count is NB(λᵢ, φ), so it is a little over-dispersed, while
          observed team counts are slightly under. That is the team PPC D67 already made
          reported only, and team markets stay unserved.
        - Check 1 becomes: the total is the sum along the joint matrix's anti-diagonals,
          not the convolution of the two marginals. Same-game team combinations can then
          be read from the joint.
      - **(b) Conway-Maxwell-Poisson teams with a latent match term:** D67's larger
        alternative. It fits both the team under-dispersion and the link, but adds a
        latent term per match and a numerically summed normaliser. It would take days to
        build and is about 2-3× slower to fit.
      - **(c) Stop P3b-3 here.** Cards stay unserved.

      With (a) or (b), C0-C2 are rebuilt on the same frailty and the dev run is repeated:
      the same gate, thresholds and dev seasons, and window (i) is still read once, after
      a dev pass. It takes about 25 jobs and 3-4 h, one backtest at a time, not on a
      Monday.

      **D69 (a) built and probed, 2026-11-28: it fixes one direction only. Raised to the
      owner before any CI run.**
      - **Built (uncommitted):**
        - the likelihood is the match total ~ NB(μ₁+μ₂, φ) × home | total ~ Binomial,
          with a single row fitted by its NB margin;
        - `joint_pmf` and `joint_total` give the prediction, and `coherent` is check 1 as
          amended;
        - the PPC replicates share each match's frailty.
        - Tests: 11 in `tests/test_cards.py`, and 3 in the model container, including
          the likelihood equal to the bivariate NB summed over matches, and referee
          recovery.
      - **Probe**, C2 refitted with the frailty at two dev refits that failed (metrics only;
        `data/scratch/cards_frailty_probe.py`):

        | refit | φ | correlation, replicated (observed) | total PPC q | before |
        |---|---|---|---|---|
        | Spain 2023-12-25 | 26.3 | 0.13 (0.21) | 0.415, **pass** | too narrow |
        | Italy 2019-10-14 | 80.0 | 0.06 (0.21) | 0.000, fail | too wide |

        Gates were clean in both: R-hat ≤ 1.006, ESS ≥ 680, 0 divergences, 70-100 s.
      - **Why Italy can't pass under (a):** a shared Gamma frailty only adds spread. Italy's
        team counts are under-dispersed (0.85 at this refit), so φ goes towards Poisson
        and the frailty vanishes. The total stays wider than observed, as it was without
        the frailty. If (a) fixes the 14 "too narrow" refits and none of the 54 "too
        wide", C2 passes about 79% (97% needed), and the gate fails again.
      - **Owner choice (D69 reopened):**
        - (a) as approved: run it anyway. Expected to fail (c) at about 79%.
        - (b) **team counts under-dispersed as well as linked (recommended if continuing).**
          A Conway-Maxwell-Poisson team likelihood (ν per league; ν > 1 is
          under-dispersed), with the link as a latent match term on the log rate,
          non-centred. It is D67's larger alternative, now with evidence for both halves.
          It takes about 1-2 days to build and fits about 2-3× slower, so the dev run is
          about 6-9 h. A probe on these two refits comes first.
        - (c) stop P3b-3. Cards stay unserved, and the (a) code is not committed.
        - Widening the PPC band after seeing dev is not offered: that would loosen a gate
          on the evidence it was meant to judge.

      **D69 (b) chosen 2026-11-28** (owner: "Build (b), CMP + link"). **Built and probed the
      same day, before any CI run.**
      - **Model** (`adatta/model/cards.py`):
        - each team's count is Conway-Maxwell-Poisson with log λ = ν(η + e), where ν is
          per league with log ν ~ Normal(0, 0.5), and the normaliser is summed over 0-40;
        - e ~ Normal(0, σ_match) is shared by a match's two sides, non-centred, with
          σ_match ~ HalfNormal(0.3 × scale), so the sensitivity fits scale it too;
        - η is unchanged, and all three variants carry ν and the match term.
      - **Prediction:** the match term is integrated out by 9-node Gauss-Hermite quadrature
        within each draw. The total is the joint's anti-diagonals.
        - Check 1 becomes: each team's joint margin is at most its own distribution, and
          the joint loses at most the two teams' tails beyond the cap.
      - **PPC:** the replicates draw one match term per match and draw.
      - **Tests:**
        - `tests/test_cards.py`, 10: ν = 1 is Poisson, ν > 1 is under-dispersed, the
          quadrature joint matches a simulation within 0.003, no match term gives
          independence, and coherence.
        - Model container, 3: the variants' terms, the likelihood equal to the CMP log
          pmf summed by hand, and referee recovery with the PPC passing.
      - **Probe**, C2 at the two dev refits that failed (metrics only):

        | refit | total PPC q | team PPC q | correlation, replicated (observed) | ν by league | σ_match | fit |
        |---|---|---|---|---|---|---|
        | Italy 2019-10-14 (was too wide) | 0.45, pass | 0.355 | 0.198 (0.209) | 1.54, 1.95 | 0.21 | 1,045 s |
        | Spain 2023-12-25 (was too narrow) | 0.445, pass | 0.315 | 0.200 (0.211) | 1.20, 1.26 | 0.24 | 1,175 s |

        Gates were clean in both: R-hat ≤ 1.007, ESS ≥ 660, 0 divergences.
      - **Cost:** a fit takes about 10× the negative binomial's locally (about 470 s on CI at
        the usual 2.4× ratio), so a refit's five fits take about 40 min on CI.
        - A bundle-season job of about 10 refits would exceed GitHub's 6-hour limit, so the
          dev run needs parts (as P3-j's: each bundle-season split across jobs).
        - A shorter normaliser (0-25 instead of 0-40) is to be measured first; cards above
          25 per team don't occur.
      - **The normaliser, measured:** 0-25 instead of 0-40 at the Italy refit took 1,010 s
        instead of 1,045 s, with the same result (PPC q 0.455 and 0.385, ν 1.54 and 1.95).
        The latent match term is the cost, not the normaliser, so 0-40 stays. The most
        cards any team had in that window was 9.
      - **The dev rerun, sized** (`cards.yml`, `parts` input, default three parts per
        bundle-season):
        - 75 jobs of about 3-4 refits each, about 2.5 h a job on CI at about 40 min a refit;
        - 18 at a time (as before), so about 10-12 h in all;
        - the same gate, thresholds and dev seasons. `assemble` reads the parts
          (`--parts 3`), and window (i) stays one job per bundle.

- [x] **P3b-5 Penalty takers in the goalscorer forecast (§8.3; improvement 9, 2026-11-27). Closed as failed (owner, 2026-11-28: "Close it").**
      *Code removed 2026-12-01 (owner: cleanup); it stays in git history at 9b67248, which the register's runs cite.*
      **Drafted 2026-11-28. Approved 2026-11-28 (owner: "approve d72"; 365 days, at the kick).** P3b-4 stays reserved for corners.
      Stated before building and before any score.

      **Why.** P3-e's goalscorer forecast (M) shares each team's expected goals among its
      players by their scoring shares, penalties included.
      - Penalty goals are 4,285 of 46,034 dev goals (9.3%), and on those rows M is +0.78%
        worse than B_R1 (P3-e's verdict, reported). That is M's largest known miss.
      - A penalty goes to one player, the team's taker, not by open-play shares. M spreads
        a taker's penalty goals over every match he plays, and gives the other players'
        shares a piece of penalties they don't take.

      **What the data gives** (dev 2019/20-2023/24, the stored appearances, counts only;
      0 API requests):
      - 5,782 team-matches with a penalty taken.
      - In 90% of them, someone who took one of the team's penalties in the previous 365
        days played in the match.
      - The team's usual taker (most attempts in those 365 days, among those who played)
        took it 56% of the time. That rule counts a player who'd been substituted before
        the kick.
        - The goal and missed-penalty events carry the minute, so "on the pitch at the
          time" can be built, which should raise that share.

      **What changes (challenger M'):** each team's expected goals are split in two.
      1. **Penalty goals:** the team's expected penalties times the conversion rate. Each
         is the league-season rate in the training window, with the team's own count
         shrunk towards it (as P3-e's rates). The split takes nothing from P's 90'
         total, which stays as served.
      2. **Who takes it:** each player's probability of taking a penalty if on the pitch,
         from the team's previous 365 days of attempts, Dirichlet-smoothed over the XI,
         weighted by his expected minutes (P3-b).
      3. **Open-play goals** (the rest) go by open-play shares: P3-e's shares with
         penalty goals taken out of the history.

      A team with no penalty history gives every player the smoothed prior (rule 8, no
      invented taker). Assists are unchanged.

      **Acceptance (dev, P3-e's verdict with M as the baseline):** P(at least one goal)
      log loss per player row at lineups known, paired:
      1. M' better than M overall (point estimate), and on the rows of team-matches with
         a penalty goal (point estimate);
      2. no league worse than M by more than 1.0%;
      3. E/O and ECE within P3-e's limits;
      4. leakage: a taker's probability reads only penalties final by the as-of time.

      On a dev pass, M' is judged live against M on a pre-registered 2026/27 window, as
      D59 states; a fail changes nothing.

      **Cost:** P3-e's player table plus the penalty columns, rebuilt locally (about a
      minute), and one verdict run on CI. P is read from the cache, so there's no new team
      fit. It is small, but it is a backtest-type run: one at a time, after the cards run.

      **Owner choices:**
      1. **The usual taker's history:**
         - (a) the previous 365 days of the team's attempts (recommended);
         - (b) all history, weighted towards recent attempts.
      2. **On the pitch:**
         - (a) at the kick's minute, from the events (recommended);
         - (b) played at all in the match.

      **Built 2026-11-28** (owner: "approve d72"). Fixed here, before the dev verdict is
      read:
      - **M'** (`adatta/eval/penalty_takers.py`) gives each player a per-goal probability
        p′ = (1 − o)(π·τ + (1 − π)·share_open), so the players still share (1 − o) of the
        team's goals, as in M.
        - **π:** the team's penalty goals over its non-own goals in the 730 days final by
          t, shrunk to the league's share with 20 pseudo-goals.
        - **τ:** e·(a + 0.5) normalised over the team-match's population, where a is the
          player's attempts for the team in 365 days and e his expected share of the match
          on the pitch (e_lk; at T-24h, P3-b's). A kick at a random minute finds him on the
          pitch with probability e: (a) in expectation.
        - **share_open:** M's weight × (1 − his line's penalty share of the league's goals
          over the 730 days), normalised: P3-e's line rates with the penalties taken out
          of the history.
      - **Inputs:** P3-e's passing table (0e81c3ec404d3635), P's distributions (pmf run
        44688838616) and the stored appearances. Pure polars and numpy: it runs on the Mac
        with no CI.
      - **Tests:** `tests/test_penalty_takers.py` (2) covers the inputs reading only
        matches final by t (a penalty in the target match isn't read), M' equal to M with
        no penalties, and the taker rising while the team total is kept. The tests caught
        a first draft that moved own goals onto players; it was fixed before any score.

      **Dev result, 2026-11-28: fails; M' is not judged live.** Goals at lineups known
      (local run, table 0e81c3ec404d3635, pmf run 44688838616); negative means M' is
      better.

      | check | value | 95% interval | pass |
      |---|---|---|---|
      | M' vs M, all rows | +0.16% | [+0.13%, +0.19%] | **no** |
      | M' vs M, team-matches with a penalty goal | −0.45% | [−0.56%, −0.33%] | yes |
      | worst league vs M (limit +1.0%) | +0.39% (league 62) | | yes |
      | E/O | 1.0023 | | yes |
      | ECE, overall / worst league | 0.0032 / 0.0055 | | yes |

      - T-24h (reported): +0.12% [+0.09%, +0.15%].
      - M' helps where a penalty is scored but costs more everywhere else. Every match
        moves π of the expected penalty goals onto the likely taker, and most matches have
        no penalty. The cost is spread across nine of ten leagues; England is +0.00%.
      - By (c), nothing changes and M stays.
      - The constants (20 pseudo-goals, 0.5 pseudo-attempts, 365 days) were fixed before
        the reading and are not tuned after it.
      - The first two attempts at this run were killed for memory before printing
        anything (exit 137); the third, with cumulative-sum windows, read it once.

      **Closed 2026-11-28** (owner: "Close it"). M stays as served. A taker term returns only
      as a new, pre-registered item, not as a retune of this one.

      **Dev rerun under D69 (b), 2026-11-28: fails (c) again, on convergence only.** Run
      46128927347 (75 part jobs, all succeeded), 17,721 dev matches.

      | check | result | pass |
      |---|---|---|
      | 1 coherence | largest tail beyond the caps 7.3e-06 | yes |
      | 2 C1 vs C0, C2 vs C1 (total-cards RPS) | −0.80%, −0.56% (intervals below 0) | C2 chosen |
      | 2 refits passing (c) | C0 88.9%, C1 90.0%, C2 82.0% (97% needed) | **no** |
      | 3 C2 vs B_clim | RPS −2.01% [−0.0296, −0.0204]; O/U 4.5 log loss −1.96% | yes |
      | 4 ECE O/U 3.5 / 4.5 / 5.5 (floor) | 0.0115 (0.0106) / 0.0133 (0.0110) / 0.0120 (0.0100) | yes |
      | 5 by league vs B_clim / vs C1 | worst −0.92% / −0.19% | yes |

      - **The PPC passes on all 783 refits** (0 failures; 54 + 14 before). The teams' count
        correlation is now observed minus replicated +0.005 (+0.124 before), and the team
        PPC's median quantile is 0.345 (0.000 before). D69 (b) fixed the misfit.
      - **Every failing refit fails convergence only:** C2 47 (R-hat > 1.01 in 39, worst
        1.021, most 1.010-1.015; bulk ESS < 400 in 24, lowest 139), C1 26, C0 29. No
        divergences anywhere, and C2's prior sensitivity passes everywhere (worst 0.22 sd).
        This is the price of a latent term per match at the 1,000 draws D67 set.
      - **Reported:** medians σ_match 0.217, ν 1.345; T-24h C2 vs B_clim RPS −1.89%; team
        O/U ECE 1.5 0.0078 (0.0071), 2.5 0.0127 (0.0074).

      **Raised: D73, drafted 2026-11-28. Approved 2026-11-28 (owner: "Approve D73 (a)").** Cards have no redo rule; every
      other model here redoes a failing refit once (A3, P3-j, C1 v2 under D62).
      - **(a) One redo of each refit failing (c), at target_accept 0.99 and 4,000 draws
        (recommended),** as those models do. It runs as a redo stage over this run's failing
        refits (102 fits; about 3 h on CI), and the gate is re-read once with the redone
        refits. A refit still failing falls back as (c) says. Thresholds and the 97%
        are unchanged.
      - **(b) Rerun everything at 2,000 draws:** about twice this run, so 20+ h.
      - **(c) Stop P3b-3.**

      The dev scores have been seen, but (a) changes no threshold and no score rule. It
      only applies the project's standard second attempt at the same model.

      **D73 built, 2026-11-28:**
      - `cards.yml` stage `redo` with input `base`: `plan` lists each part's refits that
        failed (c) (`python -m adatta.model.cards failing`).
      - `redo` refits each once at target_accept 0.99 and 4,000 draws (`run --only`); C2's
        prior-sensitivity fits keep the usual settings.
      - `assemble_redo` re-reads the dev gate once over the base run, with the redone
        (variant, refit) pairs replacing the base's (`merge_redo`). The report is stored
        under the redo run.
      - The redone refits are marked `redone` in the diagnostics. A refit still failing
        falls back as (c) says.
      - Test: `tests/test_cards.py` (12) covers the failing list, the parse, and a merge
        that replaces exactly the failing pairs.
      - **Run:** after the D68 dev run (CI 46172543265),
        `gh workflow run cards.yml -f stage=redo -f base=46128927347 -f table=bf5eba3cbfc7fa50`.

      **Dev gate with D73's redo, 2026-11-29: PASSES; C2 chosen.** Redo run 46199119074
      (102 fits redone once at 0.99 / 4,000 draws; 55 jobs) over base run 46128927347;
      17,721 dev matches.

      | check | result | pass |
      |---|---|---|
      | 1 coherence | largest tail beyond the caps 7.3e-06 | yes |
      | 2 C1 vs C0, C2 vs C1 | −1.02%, −0.80% (intervals below 0) | C2 chosen |
      | 2 refits passing (c) | C0, C1, C2 100.0% | yes |
      | 3 C2 vs B_clim | RPS −2.52% [−0.0364, −0.0263]; O/U 4.5 log loss −2.51% | yes |
      | 4 ECE O/U 3.5 / 4.5 / 5.5 (floor) | 0.0120 (0.0107) / 0.0109 (0.0112) / 0.0127 (0.0098) | yes |
      | 5 by league vs B_clim / vs C1 | worst −0.93% / −0.20% | yes |

      - **Reported:** T-24h C2 vs B_clim RPS −2.23%. Team O/U ECE 1.5 0.0072 (0.0073), 2.5
        0.0115 (0.0075). σ_match 0.217, ν 1.345.
      - **Window (i)** (2026/27 kickoffs before 2026-11-27) is read once with C2 (run
        46220951651), by checks 1, 3 and 4 as (f) states. A window refit failing (c) falls
        back to the simpler variant, as on dev.

- [x] **P3b-6 Serve the card markets. Closed: withdrawn 2026-11-29 (D74); the cards went to
      P3b-3's live shadow instead.** **Drafted 2026-11-29, not approved (D74). Window (i) failed the same day, so the draft below is not used as written; D74 revised follows.**
      Conditional on P3b-3's window (i) passing (read once, run 46220951651); if it fails,
      this draft is not used. Stated before building or showing anything, as P3b-2 was.

      **What is served:** only what gated on dev and window (i), C2 (referee strictness):
      - total cards over/under 3.5, 4.5 and 5.5;
      - the expected total.

      Team-card markets stay unserved (D67: their dispersion check is reported, not
      gating). Same-game combinations are not claimed.

      **Scope:** regular-season league matches of the ten bundle leagues, as on dev. Cup
      ties, national teams and the C2 leagues get no card markets until their own
      acceptance (rule 8: no rows, never an imputed count).

      **(a) The cards refit in production.**
      - C2 refitted per bundle every 28 days, as of Monday 00:00 UTC (the dev grid, D14),
        on matches with a named referee final by then within 730 days.
      - It runs as a `cards` job in `serve.yml` on the Monday dispatch when due, one
        bundle at a time. A C2 fit plus its two sensitivity fits take about 25 minutes per
        bundle on CI, so about 2 h every 28 days.
      - The gates are (c) as passed: convergence, the total-dispersion PPC and prior
        sensitivity, with D73's one redo at 0.99 / 4,000 draws.
      - If the redone C2 still fails, C1 is fitted and used, then C0, as on dev. A refit
        older than 35 days is not used.
      - Draws go to R2 under `serving/cards/`, with a `model_run` row (component cards,
        window live).

      **(b) Projection, in the capture tick** (numpy only, from the stored draws), at every
      milestone of the 90' markets:
      - The referee is the one named in the latest fixture snapshot observed before the
        milestone, else a draw from the league pool, as on dev. At T-24h in La Liga and
        Segunda, that is usually the pool.
      - Each row records whether the referee was known (`referee_known`). The headline is
        T-60m, as judged.
      - Rows go into `market_projection` as market `CARDS`, lines 3.5, 4.5 and 5.5
        over/under, with the 5-95% interval per draw as every market has. The 90' rows are
        untouched.

      **(c) Coherence at write time:** the over probabilities fall across lines, and each
      line is read from the same total distribution (the joint's anti-diagonals, check 1).
      A fixture that fails is reported and gets no card rows.

      **(d) Dashboard:**
      - fixtures, played and in play get a "Cards 4.5" cell beside goals and BTTS;
      - the hover gives 3.5 and 5.5, the expected total and the referee (or "pool");
      - the match page shows the total-cards distribution.

      **(e) The market comparison:** "Cards Over/Under" is in the stored odds payloads
      (seen 2026-11-29 in recent captures), so it's parsed from what is already stored and
      from new captures, with 0 extra requests.
      - It is shown as quoted (never de-margined) and marks the selection above the market,
        as the other markets do. It is display only and never a model input (principle 1).
      - The bets page gains the cards market.
      - **Definition check first:** bookmakers count a second yellow followed by a red
        differently. The comparison is shown only for bookmakers whose settled lines agree
        with our yellow + red count on at least 95% of a stored sample. Others are left out
        and counted.

      **(f) Acceptance before anything is shown:**
      1. the 90' rows are identical with cards on and off (a test on a stored refit);
      2. the served probabilities equal a recomputation from the stored draws to 1e-9;
      3. leakage: a referee read only from a snapshot observed before the milestone, and a
         refit with as-of ≤ the projection time (tests);
      4. the first week's rows exist for at least 95% of in-scope fixtures;
      5. calibration on the served matches is reported each month, not gating, since the
         dev and window gates have been read.

      **Cost:** 0 API requests; about 2 h of CI every 28 days.

      **Owner choices:**
      1. **Milestones:**
         - (a) every milestone, referee or pool, flagged (recommended);
         - (b) T-60m only.
      2. **Card odds:**
         - (a) parsed now from the stored payloads, after the definition check
           (recommended);
         - (b) later.
      3. **Dashboard:**
         - (a) a "Cards 4.5" cell with the others on hover (recommended);
         - (b) the match page only.

      **Window (i) result, 2026-11-29 (run 46220951651, read once): FAILS; nothing is
      served.** C2, 1,269 matches of 2026/27 before 2026-11-27.

      | check | result | pass |
      |---|---|---|
      | 1 coherence | largest tail 8.3e-07 | yes |
      | 3 vs B_clim, total-cards RPS | −2.57% [−0.0449, −0.0144] | yes |
      | 3 vs B_clim, O/U 4.5 log loss | −1.30% [−0.0187, +0.0015] | **no** |
      | 4 ECE O/U 3.5 / 4.5 (floor + 0.005) | 0.0229 (0.0438) / 0.0357 (0.0435) | yes |
      | 4 ECE O/U 5.5 | 0.0397 (limit 0.0388) | **no** |

      - The main score agrees with dev (RPS −2.57% here, −2.52% on dev). The O/U 4.5
        interval crosses zero by 0.0015, and the O/U 5.5 ECE is over its limit by 0.0009,
        on a window an eighth of dev's size.
      - The window is opened and is never judged again (GATE_POLICY: no re-judging).
      - By (g), nothing is served. D74 as drafted (serve on a window pass) is withdrawn; see
        D74 revised under P3b-6.

      **D74 revised, drafted 2026-11-29. Approved 2026-11-29 (owner: "Approve both"): shadow,
      then a pre-registered live window.** Window (i) can't be re-judged. The route D59 leaves is a new window, fixed
      in advance and read once.
      - **Shadow:** build (a)-(c) above as drafted. The cards refit and the projection rows
        are stored at every milestone, not shown, and not in the API (as P3-j's shadow).
        The card odds are parsed and stored for the comparison, after the definition
        check, and not shown.
      - **Live window (pre-registered now, before any shadow row exists):** 2026/27 bundle
        league matches from the first shadow row to the end of the season, at least 1,500
        matches, read once after 2027-06-15.
        - It applies the same checks 1, 3 and 4 as window (i), with C2 (dev's choice) and
          the same fallbacks.
        - Under D70 the family is one test (total cards), so the interval is 95%.
        - **Power:** at about 1,800 matches, dev's per-match RPS spread gives an interval
          about 0.8 times window (i)'s width at 1,269. O/U 4.5's −1.3% would then likely
          clear zero, though it isn't guaranteed.
      - **On a pass:** (d) and (e) are built and shown. **On a fail:** P3b-3 closes.
      - **Cost:** as above, about 2 h of CI every 28 days, and 0 API requests.
      - **Owner choice:**
        - (a) shadow plus the season-end live window (recommended);
        - (b) close P3b-3 now.


      **D74 revised built, 2026-11-29, not deployed** (owner: "Approve both").
      - **Raised while building:** D74's card-odds "definition check" can't be done from
        stored data. Odds payloads carry prices, not settlements, so a bookmaker's count
        can't be compared with ours.
        - Card odds are left for after a pass: D74's choice (b), "later". The raw payloads
          are kept for at least a year (principle 4), so nothing is lost.
        - The comparison isn't needed before a pass, since nothing is shown.
      - **Refit** (`adatta/model/cards_live.py`; `serve.yml` job `cards`, Monday dispatch,
        one bundle at a time):
        - when the bundle's newest live refit is 28 days old, as of this Monday 00:00 UTC;
        - the cards table is rebuilt at refit time (not stored as dev's `latest`);
        - C2 with its sensitivity fits and D73's one redo, else C1, else C0;
        - draws, index and B_clim are stored under `serving/cards/`, with a `model_run`
          (component cards, window live).
      - **Shadow** (`adatta/sim/cards_shadow.py`, in the capture tick, numpy only):
        - every milestone of the 90' markets, once each, from the latest passing refit at
          most 35 days old;
        - the referee is the identity named in the newest snapshot observed by then, else
          the pool (`referee_known`);
        - stored: the mean total distribution 0-40, O/U 3.5 / 4.5 / 5.5 with intervals,
          the expected total, and B_clim's total beside it;
        - check 1 is applied at write time.
      - **Table:** `cards_shadow` (migration 0021, append-only). A test checks the API never
        reads it.
      - **Gate:** `config/cards_live_gate.yml`, written before any row. The judge is
        `python -m adatta.eval.cards_live judge`: once, after 2027-06-15, with at least 1,500
        matches, T-60m.
      - **Tests:** `tests/test_cards_live.py` (6) covers the due rule, the store
        round-trip, C2 giving way to C1 after its redo, each milestone written once with
        the referee or the pool, no recent refit writing nothing, the judge reading once,
        and the API guard. The tick still loads without the model group.
      - **To go live:** apply migration 0021, push, then run `serve` once (the first cards
        refits, about 2 h for the five bundles).

- [x] **P3b-4 Corners: team corners from territory, with game state (§8.4; improvement
      6). Closed with P3b-4a (D83 failed, 2026-12-01); code removed 2026-12-01, in git history at 9b67248.** **Drafted 2026-11-29. Approved 2026-11-29 (owner: "Approve D77"; game state as a
      variant, the live window, all three markets).** Stated before building and before
      any score.

      **What the data shows** (dev 2019/20-2023/24, the ten bundle leagues, counts only):
      - **Coverage:** both teams' corners are stored on 99.9-100% of matches in every
        league (19,248 matches).
      - **Per match:** the home side takes 5.26 corners (dispersion 1.52) and the away side
        4.40 (1.50). The total is 9.67, at a dispersion of only 1.16. League totals run
        from 8.9 (league 62) to 10.4 (league 39).
      - **The two sides are negatively linked: correlation −0.23.** One side's corners come
        at the other's expense (territory), the opposite of cards (+0.21). So each side's
        count is over-dispersed while the total is near Poisson.
      - **The final score matters little on its own.** By home margin (won by 2+, 1, draw,
        lost by 1, 2+), home corners were 5.19, 5.05, 5.40, 5.46 and 5.19, and the total
        9.46-9.82. The side that is behind takes a few more (about ±4%), but team strength
        is mixed into that. The game-state effect is therefore a variant to test, not an
        assumption.
      - **Odds:** "Corners Over Under", team corners, corners 1X2 and handicaps are in 44 of
        60 recent stored payloads. Corners are counted the same way everywhere, so there's
        no definition problem as with cards.

      **(a) The model:** a total and a split, which gives the negative link and the
      team-level spread without a latent term per match. That keeps it fast, close to the
      first cards fits.
      - **The total:** T ~ NegBinomial(μ_T, φ), with log μ_T = c[l, s] + p[home] + p[away].
        Here p is a team's pace: how many corners its matches produce.
      - **The split:** home corners | T ~ BetaBinomial(T, π, ω), with logit π = h_l + t[home]
        − t[away]. Here t is territory: the share of a match's corners a team takes.
      - **Variants, nested:**
        - K0: league level, home share, φ and ω;
        - K1: adds pace and territory per team (non-centred, as the cards terms);
        - K2: adds game state, logit π += γ·g(final margin) in training, g clipped to
          ±2. At prediction it is mixed over P's score matrix for the match, so corners
          stay coherent with the served goals. It uses no information beyond P's own
          forecast.
      - **Priors:** as the cards model (σ ~ HalfNormal(0.3); the total's league level
        Normal(log 9.7, 0.5); the home share's logit Normal(0.18, 0.3), the dev mean
        5.26 / 9.66; γ ~ Normal(0, 0.2)), the league-season sd fixed at 0.1 (D67), and the
        730-day window on the 28-day dev grid.

      **(b) Inference gates, every refit:**
      - R-hat ≤ 1.01, ESS ≥ 400, no divergences, with one redo at 0.99 and 4,000 draws
        (D73's rule from the start);
      - PPC on the total's dispersion and on the teams' correlation (both gating, since the
        model is built for them);
      - prior sensitivity (σ priors halved and doubled, team terms move under 1 sd);
      - a failing refit falls back to the simpler variant, and the chosen one must pass at
        least 97% of refits.

      **(c) Dev gate (2019-2023, T-60m; all must pass):**
      1. **Coherence:** each side's distribution and the total's come from one joint, and
         O/U probabilities fall across lines (tests).
      2. **Variant by total-corners RPS:** K1 replaces K0, and K2 replaces K1, only if the
         paired 95% interval is below 0. K2 is also judged on corner 1X2 log loss, the
         market game state should move.
      3. **Better than B_clim** (each league's empirical totals and splits over the same
         window): total-corners RPS and O/U 9.5 log loss, paired 95% upper bound below 0.
      4. **Calibrated:** O/U 8.5, 9.5 and 10.5 ECE within the noise floor + 0.005.
      5. **Segments:** no league worse than B_clim by more than 1.0%, nor worse than the
         next simpler variant.
      6. **Leakage:** a refit reads only matches final by its as-of. K2's prediction reads
         P's forecast as of the milestone, never the result. No odds.

      **(d) After a dev pass, the judging window:**
      - (i) **2026/27 to date** (about 1,300 matches, read once now): quick, but the cards
        window failed on width at this size;
      - (ii) **a pre-registered live window** in shadow, to the season end (at least 1,500
        matches, read once after 2027-06-15), as cards now are.

      **(e) On a pass:** the corner markets get their own serving item (total O/U, team
      corners and corners 1X2), with the market comparison from the stored payloads.
      **On a fail:** nothing is served.

      **Cost:**
      - 0 API requests.
      - A cards-sized dev run without the per-match latent term: about 25 jobs of
        1.5-2.5 h, one at a time, not on a Monday.
      - The quick check (improvement 3) doesn't apply here: it is built for goal
        covariates.

      **Owner choices:**
      1. **Game state (K2):**
         - (a) tested as a variant, mixed over P's score matrix (recommended);
         - (b) left out: pre-match terms only.
      2. **Judging window:**
         - (a) (ii), the live window in shadow to the season end (recommended, after the
           cards lesson);
         - (b) (i), 2026/27 to date, read now.
      3. **Markets on a pass:**
         - (a) total O/U, team corners and corners 1X2 (recommended);
         - (b) total O/U only.

      **Built 2026-11-29, not run.** Details fixed here, before any score:
      - **Table** (`adatta/features/corners.py`, `features/corners/v1/d88260e43dbd2e7e`):
        38,274 matches of league-seasons with `has_corners_data`, both teams' corners and
        the 90' score.
      - **Model** (`adatta/model/corners.py`):
        - the total is NegBinomial and the home share BetaBinomial, as (a);
        - the joint is computed exactly per draw over totals 0-40 (200 thinned draws);
        - K2 is mixed over the home margin from P's cached weekly dev refit of the same
          Monday (fitted if missing), clipped to ±2, so it reads P's forecast and never the
          result;
        - B_clim is each league's empirical total over the window, split Binomial at its
          home share.
      - **Gates (b):**
        - the PPCs on the total's dispersion and the teams' correlation (both gating);
        - prior sensitivity on K1 and K2 (team pace and territory, less than 1 sd);
        - D73's one redo, as a `redo` stage.
      - **Gate (c)** (`adatta/eval/corners.py`): checks 1-6. K2's step also reports corner
        1X2 log loss.
      - **Run:** `corners.yml` stage `dev`, 25 bundle-seasons × 3 parts; then `redo` if
        needed. One backtest at a time, not on a Monday.
      - **Tests:**
        - `tests/test_corners.py` (5): the joint's NB total and negative link, game state
          moving the split but not the total, the training window and holdout refusal,
          climatology, the variant steps and the fallback;
        - `tests/test_corners_model.py` (2, model container): each variant's terms, and
          territory recovered with both PPCs passing.
      - **Probe** (one real dev refit, England 2022-07-25, local container, diagnostics
        only):

        | variant | R-hat | ESS bulk / tail | div | PPC q (total, correlation) | sensitivity | fit (local) |
        |---|---|---|---|---|---|---|
        | K0 | 1.003 | 1,671 / 1,897 | 0 | 0.16, 0.20 | | 242 s |
        | K1 | 1.005 | 1,027 / 1,705 | 0 | 0.22, 0.20 | 0.16 / 0.23 sd | 456 s |
        | K2 | 1.006 | 1,058 / 1,434 | 0 | 0.19, 0.18 | 0.21 / 0.19 sd | 459 s |

        - φ is about 63 (totals near Poisson) and ω about 19.
        - K2's γ is −0.036 per goal of lead: small, in the expected direction.
        - The whole refit took about 50 min locally, about 21 min on CI at the usual
          2.4× ratio. That makes about 1.2 h per part job and about 6 h for the 75-job
          run.

      **Dev result (2026-12-01, run 46542597342, 17,721 matches): FAILS check 4 alone;
      chosen K1. Nothing is served.**
      - **Check 2:** K1 replaces K0 (total-corners RPS −0.28%, [−0.0079, −0.0024]). K2
        stays out (−0.02%, interval crosses 0; corner 1X2 log loss +0.06%).
      - **Refits passing (b):** K0 99.6%, K1 97.3%, K2 95.4%, so no redo is needed.
      - **Check 3, K1 against B_clim:** RPS −0.65% and O/U 9.5 log loss −0.27%, both
        intervals below 0: pass.
      - **Check 4, ECE (floor + 0.005):** O/U 8.5 0.0140 (0.0147) passes; O/U 9.5 0.0196
        (0.0151) and O/U 10.5 0.0191 (0.0147) fail.
      - **Checks 1 and 5 pass.**

- [x] **P3b-4a Corners: shrinking the stale terms (D83). Closed as failed on dev (2026-12-01).** **Drafted 2026-12-01. Approved
      *Code removed 2026-12-01 (owner: cleanup); it stays in git history at 9b67248, which the register's runs cite.*
      2026-12-01 (owner: "Approve D83"; the shrink, λ_s and λ_p, cross-fitted).** Owner,
      2026-12-01: "draft D83", after P3b-4's dev gate failed on
      calibration alone. Stated before any shrunk forecast is scored.

      **Why it fails (dev diagnostics on the stored predictions, run 46542597342):**
      - **The average is right:** K1 forecasts 49.7% over 9.5 corners against 49.5%
        observed.
      - **The spread is too wide:** the calibration slope (logistic, outcome on the
        forecast's log-odds) is 0.76 / 0.71 / 0.75 at O/U 8.5 / 9.5 / 10.5, where 1 is
        calibrated. The top tenth of O/U 9.5 forecasts says 63.4%; 58.8% happened.
      - **Where the spread comes from** (O/U 9.5 log-odds split into the league mean, the
        season within the league, and the rest):

        | part of the forecast | its sd (log-odds) | slope |
        |---|---|---|
        | league | 0.22 | 0.93 |
        | season within the league | 0.16 | 0.78 |
        | within a league-season (team pace, the level's updates) | 0.19 | **0.34** |

        - The leagues are calibrated.
        - The team terms and the season level carry signal (K1 beats K0 and B_clim), but
          only about a third of the within-season spread and three quarters of the
          season's spread show up.
      - **By time of season:** forecasts made July-October have slope 0.55; those made
        November-June 0.79.
      - **The reading:**
        - Pace is averaged over 730 days as if it were fixed, but teams change (managers,
          squads). A two-year average overstates a team's pace now.
        - The new season's level (δ, its sd fixed at 0.1 by D67) swings on the first
          rounds.
        - Corner 1X2 (territory) is slightly too spread as well: slope 0.84 (not gated by
          check 4).

      **The remedy (owner choice 1 (a)): two shrink factors at prediction, fitted.**
      - **The fitted model is unchanged** (same priors, window, seeds). Each draw's
        expected total becomes
        log μ_T = c_l + λ_s·δ[l, s] + λ_p·(p[home] + p[away]).
      - λ = 1 is today's K1; λ < 1 pulls the season level and the team pace towards
        their league's level.
      - **Owner choice 2 (b) only:** also λ_t on territory, in logit π = s_l + λ_t·(t[home]
        − t[away]).
      - The joint is computed per draw as now, so every corner market stays coherent.
      - **Fit:** λ_s and λ_p by maximum likelihood of the observed totals on dev 2019-2021,
        with profile 95% intervals. They are fixed before 2022-2023 is scored.

      **Inputs:** each refit's thinned posterior draws. The dev run kept only predictions,
      so K0 and K1 are refitted once more, as run 46542597342 was:
      - same table, refits and seeds;
      - each refit's 200 thinned draws stored in R2 (corners/draws/...);
      - K2 and the prior sensitivity are left out (K2 stayed out; sensitivity passed in run
        46542597342);
      - the λ = 1 metrics are reported beside the failed run's, as a check that the inputs
        match.

      **Dev check (all must pass):**
      1. **Calibrated:** O/U 8.5, 9.5 and 10.5 ECE within the noise floor + 0.005:
         - on 2022-2023 (not used by the fit; about 6,200 matches);
         - and on the whole dev window cross-fitted (2019-2021 scored with the λ fitted on
           2022-2023, and the reverse). This matches the size of the failed check, whose
           floor is tighter.
      2. **No worse than unshrunk K1** on 2022-2023: total-corners RPS lower on the point
         estimate, paired 95% upper bound below +0.10%.
      3. **Better than B_clim** on 2022-2023: total-corners RPS and O/U 9.5 log loss, paired
         95% upper bound below 0 (P3b-4's check 3).
      4. **Segments:** no league worse than B_clim by more than 1.0%, nor worse than K0
         (P3b-4's check 5).
      5. **The fit:** λ_p's or λ_s's 95% interval excludes 1 (else the shrink is noise:
         closed).
      6. **Reported, not gated:** the slopes and the decomposition above, corner 1X2 and
         team O/U 4.5 ECE, and the λ values.

      **On a dev pass:** P3b-4's judging window (D77 (d)(ii)) opens with λ fixed:
      - the shrunk K1 in shadow, written at T-60m by a corners shadow writer built then (as
        the cards shadow is);
      - every regular-season match of the ten bundle leagues from the first Monday after
        the writer runs, to the season end;
      - at least 1,500 matches, read once after 2027-06-15, on P3b-4's checks 2-5;
      - (e) as D77: a pass gives the corner markets their own serving item.

      **On a fail:** closed. Nothing is tuned further on dev, and corners are not served.
      A model with drifting pace (option 1 (b)) would be its own design.

      **Cost:**
      - 0 API requests and no migration.
      - One CI run of K0 and K1, about two thirds of the dev run: about 4 h over 75 jobs.
      - One backtest at a time: after D78's internationals run and its verdict, not on a
        Monday.
      - The fit and checks run locally in minutes.
      - R2: about 200 draws × a few hundred parameters per refit, a few MB in all.

      **Owner choices (D83):**
      1. **What to do:**
         - (a) the fitted shrink above (recommended: it targets the diagnosed terms,
           changes no fitted model, and is a single fit and check);
         - (b) a model change: pace per team per season, or with time decay, then the full
           P3b-4 dev gate again (larger; a second design on the same dev window);
         - (c) close corners as failed.
      2. **The terms shrunk:**
         - (a) the total's two, λ_s and λ_p (recommended: what failed);
         - (b) also territory, λ_t (corner 1X2's slope is 0.84, but check 4 passed it by).
      3. **The calibration check:**
         - (a) on 2022-2023 and on the whole dev window cross-fitted (recommended: the
           failed check's size);
         - (b) on 2022-2023 only (a looser floor on about 6,200 matches).

      **Built 2026-12-01, not run.**
      - **Draws:** `corners.yml` stage `draws` (`python -m adatta.model.corners run
        --draws`): K0 and K1 on the same 75 parts, table d88260e43dbd2e7e, seeds and
        refits as run 46542597342, with no prior sensitivity. Each part keeps its refits'
        200 thinned draws and index (`corners/parts/RUN/KEY.draws.npz`) beside its rows.
      - **Parts:** `model.corners.target_parts` splits each target's log μ into league,
        season and pace (their sum is `target_lin`, the same draws for an unseen
        league-season).
      - **Fit and check:** `adatta/eval/corners_shrink.py` (`python -m
        adatta.eval.corners_shrink --fetch RUN`), local, metrics to
        `reports/corners_shrink/`.
        - Per bundle and refit, K1 serves if it passed (b) with the base run's prior
          sensitivity, else K0, else B_clim.
        - λ is fitted by maximum likelihood of the totals, with profile intervals.
        - Checks 1-5 run as stated. Check 4 compares with K0 as P3b-4 served it.
        - An inputs check: K1 at λ = 1 from the stored draws against the rows the run
          scored, and its mean RPS against run 46542597342's.
      - **Scores:** `model.corners.score` also returns team O/U 4.5 probabilities, for the
        reported ECE.
      - **Tests** (`tests/test_corners.py`, 4 more):
        - the draws stage keeps K0 and K1 without sensitivity, and the draws round-trip;
        - the parts sum to the linear predictor;
        - a known shrink is recovered with an interval excluding 1, and λ = 1 is K1;
        - a refit serves K1, else K0, else B_clim.
      - **Run:** after D78's internationals run and verdict, not on a Monday.

      **Dev result (2026-12-01): FAILS checks 1 and 2; closed as stated, nothing served,
      nothing tuned.** Draws run 46629179088 (75 parts, all succeeded; 5 jobs skipped),
      check run locally, `reports/corners_shrink/46629179088.{json,md}`. Inputs check:
      K1 at λ = 1 from the stored draws matches the scored rows to 5.3e-15 (RPS), and its
      mean RPS 1.8602 against the base run's 1.8603.
      - **Fit 2019-2021 (11,515 matches):** λ_s 0.596 [0.427, 0.765], λ_p 0.612
        [0.438, 0.786]. Fit 2022-2023 (cross-fit only, 6,206): λ_s 0.516 [0.257, 0.774],
        λ_p 0.992 [0.742, 1.242].
      - **1 ECE, 2022-2023:** O/U 8.5 0.0100, 9.5 0.0084, 10.5 0.0091 against limits
        0.0203, 0.0208, 0.0199: pass. **Cross-fitted (17,721):** 8.5 0.0087 (0.0145),
        **9.5 0.0149 (0.0146)**, 10.5 0.0101 (0.0144): **FAIL** on O/U 9.5 by 0.0003.
      - **2 shrunk vs unshrunk K1, total-corners RPS on 2022-2023:** +0.02% (diff +0.0004
        [−0.0019, +0.0028], about +0.15% relative upper bound): **FAIL** (point estimate
        above 0, upper bound over +0.10%).
      - 3 vs B_clim: RPS −0.82% [−0.0197, −0.0112], O/U 9.5 log loss −0.44%: pass.
      - 4 by league, vs B_clim and vs K0: every league better (−0.50% to −1.74%; −0.06% to
        −1.02%): pass.
      - 5: both λ intervals from 2019-2021 exclude 1: pass.
      - Reported: O/U slopes on 2022-2023, shrunk / K1 / cross-fitted: 8.5 1.08 / 0.88 /
        0.86; 9.5 0.98 / 0.82 / 0.79; 10.5 1.10 / 0.93 / 0.83. O/U 9.5 split, shrunk:
        league 1.12, season 0.71, within 0.70 (K1: 1.01, 0.71, 0.55). Scores on 2022-2023:
        RPS B_clim 1.8730, K0 1.8681, K1 1.8572, shrunk 1.8576.
      - **Reading:** the shrink fixes the spread on 2022-2023 but buys no accuracy there,
        and λ_p fitted on 2022-2023 is about 1: K1 was already close to calibrated in those
        seasons (its slopes 0.82-0.93 against 0.71-0.76 over the whole dev window), so the
        over-spread sits mostly in 2019-2021. The cross-fitted check, which uses that
        λ_p ≈ 1 on 2019-2021, misses on O/U 9.5 by 0.0003.
      - **Closed (D83 "on a fail").** Corners are not served and no shadow window opens.
        D83's option (b), a model with drifting pace, would be a second design on the same
        dev window and needs its own decision.

- [x] **P3b-7 Cards and the score: validating goals-cards dependence (§11.3, §20.1;
      improvement 7).** **Drafted 2026-11-30. Approved 2026-11-30 (owner: "Approve both", D79; own margin, proven better, record only).** Stated before building
      and before any score.

      **Why now, and what it is not.** Same-game combinations are deferred by design until
      dependence between sub-models is validated (§20.1, §11.3). This item is that
      validation for goals and cards. It serves nothing: no combination market, and it
      does not touch the cards shadow or its pre-registered live window (O6, D74 revised).

      **What the data shows** (dev 2019/20-2023/24, the ten bundle leagues, 17,721 matches
      of the cards dev table joined with the corners table's 90' score; within
      league-season, counts only):
      - **Total goals and total cards are almost independent:** correlation −0.028. Over 2.5
        goals and over 4.5 cards happen together at 0.215 against 0.219 if independent
        (ratio 0.98, se of the observed rate 0.003); with over 3.5 cards the ratio is 0.98.
      - **Cards depend on the margin:** correlation with the final |margin| −0.143. Total
        cards against the league-season mean: level +0.17, one goal +0.25, two −0.16,
        three or more −0.77.
      - **The side far ahead is the one that calms down.** A team's own cards against the
        mean, by its own final margin: −2 or worse −0.01, −1 +0.14, 0 +0.09, +1 +0.11,
        +2 or better −0.40.
      - **So the product of the marginals is wrong for result-and-cards combinations.**
        Home win and over 4.5 cards: 0.178 observed against 0.191 if independent (−7%);
        draw and over 4.5 cards 0.131 against 0.122 (+7%); away win and over 4.5 cards
        0.139 against 0.135.
      - These are raw, not conditional on each match's forecasts, so team strength is
        mixed in. That is what the test below separates.

      **(a) The model, C3 = C2 + game state:**
      - **Training:** C2's CMP team counts with the latent match term (log λ = ν(η + e)),
        with η += δ[b] for a team whose own 90' margin falls in bucket b ∈ {≤ −2, −1, 0, +1,
        ≥ +2}, level as the base (4 parameters, Normal(0, 0.2) each). The score is read
        only for training rows final by the refit's as-of.
      - **Prediction:** mixed over P's score matrix for the match, as corners K2: for each
        of the five home-margin classes, the two teams' card pmfs given their buckets,
        with e integrated by the same 9-node Gauss-Hermite quadrature. The joint (score,
        total cards) is P(score) × pmf(cards | class(home − away goals)). Summed over
        cards, it returns P's score matrix exactly; summed over scores, it gives C3's cards
        marginal. P's matrix comes from its cached weekly refit as of the milestone (as
        K2 reads it), never the result.
      - Everything else is C2's: priors, the 730-day window, the 28-day dev grid, the
        referee term, and D73's one redo.

      **(b) Inference gates, every refit:** as cards C2: R-hat ≤ 1.01, ESS ≥ 400, no
      divergences after D73's one redo; the total-dispersion PPC gating, the team PPC
      reported (D67); prior sensitivity with the δ priors halved and doubled (each δ moves
      under 1 sd). A failing refit falls back to C2 for that refit, and C3 must pass at
      least 97% of refits.

      **(c) Dev gate (2019-2023, T-60m; all must pass):**
      1. **Coherence (tests):** the joint sums to 1; summed over cards it equals P's
         matrix to 1e-12; with δ = 0 C3's cards marginal equals C2's to 1e-9.
      2. **The cards marginal is no worse:** total-cards RPS against C2, paired, point
         ≤ 0 and 95% upper bound under +0.10% (D59 route 2's margin); O/U 3.5, 4.5 and
         5.5 ECE within the noise floor + 0.005.
      3. **Dependence is real (the §11.3 test):** the six-cell outcome 1X2 × total cards
         O/U 4.5, C3's joint against the independence product of P's 1X2 and C2's O/U
         4.5, paired log loss, 95% interval below 0. Reported, not gating: O/U 3.5 and
         5.5, and goals O/U 2.5 × cards O/U 4.5 (expected near 0).
      4. **The joint is calibrated:** ECE of each of the six cells within the noise
         floor + 0.005.
      5. **Segments:** no league's six-cell log loss worse than the independence product
         by more than 1.0%.
      6. **Leakage:** a refit reads only matches final by its as-of; the prediction reads
         P's forecast as of the milestone, never the result; no odds.

      **Detectable gain (D59):** about ±0.15% on the six-cell log loss over 17,721
      matches, judged from the cards dev intervals; the run reports the actual width. The
      raw bias above (about 7% on two of the six cells) is far larger, so check 3 is
      expected to be decided, either way.

      **(d) On a pass:** dependence between the 1X2 and total cards is recorded as
      validated (§20.1's precondition), with C3's joint as the way to price it.
      Combination markets remain a separate serving item, with its own live window. It
      comes only after the cards live window (O6) passes, since the cards marginal itself
      is not served yet. If C3 is later put forward to replace C2 as the cards model, its
      live test would share O6's 2026/27 window, so both would use 97.5% (D70).
      **On a fail:** combinations of the result and cards stay deferred, and the
      independence product is never used to price them.

      **Cost:**
      - 0 API requests.
      - A cards-sized dev run (C2's 783 refits plus C3's four parameters): about 25 jobs of
        2-3 h, one backtest at a time, not on a Monday.
      - It reuses corners K2's mixing over P's cached score matrices, so it is built after
        Tuesday's corners dev result.

      **Owner choices (D79):**
      1. **Game-state term:**
         - (a) per team, its own final margin in five buckets (recommended: the data show
           the side 2+ ahead calming down while the side behind does not);
         - (b) match closeness, |margin| in four buckets, the same for both sides.
      2. **Dependence test (check 3):**
         - (a) proven better, the 95% interval below 0 (recommended: claiming
           dependence needs evidence);
         - (b) non-inferior.
      3. **What a pass unlocks:**
         - (a) a validated record only; combination serving is a later item after O6
           (recommended);
         - (b) start building combination serving straight after.

- [x] **P3b-8 Half markets for the C2 leagues (D81 Part 3; §8.2). Closed as failed
      2026-12-02 (window (i), D87).** **Drafted 2026-12-02,
      before building and before any half-time score on C2. Approved 2026-12-02 (D87) with
      the recommended choices: (1) (a) fit S0/S1 on C2; (2) (a) window (i), fixed now;
      (3) (a) all eight with the segment rule; (4) (a) the three markets as points.**
      D81 choice 5 (a) set this after D81 Parts 1-2, both done.

      **Seen so far** (counts only, 0 API requests, 2026-12-02; no C2 half-time outcome
      read beyond coverage):
      - Half-time score stored on regular-season top-flight matches:
        - warm-up 2016-18: 4,751 of 4,752;
        - dev 2019-23: 8,986 of 9,016;
        - holdout 2024-25: 3,360 of 3,360;
        - 2026/27 to date: 863 of 863.
      - 2026/27 by league: Primeira Liga 107, Eredivisie 126, Jupiler Pro League 117,
        Austrian Bundesliga 84, Scottish Premiership 89, Super Lig 117, Czech Liga 127,
        Danish Superliga 96.
      - `has_half_split_stats`: 85 C2 top-flight rows available, 1 partial.

      **Scope.** Team goals in regular-season matches of the eight C2 top flights (C2's
      served scope, D54), in league-seasons where `has_half_split_stats` is available
      (rule 8: otherwise no half markets, never an imputed split).

      **(a) Mechanism.** As P3b-1 (a), on C2's served model. C2 serves Phase 1a, a
      deterministic point fit (D54 choice 1a), so the 90' matrix is one matrix, not
      draws. It is split by binomial thinning with the share's posterior mean, and the
      half markets are point forecasts with no intervals, as C2's full-time ones are.
      Half scores sum to full time; the full-time matrix (rho included) is unchanged.

      **(b) The share model** (D87 (1)). P3b-1's S0 (side only) and S1 (+ league),
      fitted jointly over the eight top flights. S2 (+ team) is left out: it failed
      convergence at 59 of 61 refits on the five, and its team spread was tiny. Fitted by
      NUTS (2,000 draws, 1,000 warm-up, D48) as of each refit date on matches final by
      then, within `lookback_days`. Grid: every 28 days on the dev Mondays.

      **(c) Gates per share refit, as P3b-1 amended (D48, D50):**
      - gating: R-hat ≤ 1.01, bulk ESS ≥ 400, no divergences; prior sensitivity (σ prior
        scales halved and doubled move each league's mean share by < 0.005);
      - reported only: the dispersion PPC and the 0-0 half-time PPC.
      The chosen variant passes at ≥ 97% of refits; a failing refit falls back to S0.

      **(d) Dev run.** Dev seasons 2019-2023, about 8,980 scored matches. The 90'
      matrices come from the C2 Phase 1a walk-forward on the weekly Mondays: the same
      plan and arithmetic as the C2 dev run and as `c2_live.fit_as_of`, scored to 20
      goals (D53). Each match's full-time 1X2 must equal that walk-forward's to 1e-9, or
      the stage stops. Markets: half-time 1X2, HT/FT, half-time O/U 0.5 and 1.5,
      second-half 1X2, half-time correct score. Baseline **B_clim**: each league's
      half-time 1X2 and HT/FT frequencies over the share refit's training window.

      **(e) Dev gate (all must pass):**
      1. **Coherence, exact, every match** (P3b-1 check 1): the HT/FT nine sum to 1 and
         marginalise to the full-time and half-time 1X2 (1e-9); the half-time matrix
         sums to 1 − the full-time tail mass.
      2. **Share variant by the conditional score** (−log P(HT | FT)): S1 replaces S0
         only if the paired 95% interval of the mean difference is below 0. The chosen
         variant passes (c) at ≥ 97% of refits.
      3. **Better than climatology (route 1 against B_clim):** half-time 1X2 log loss
         and RPS, and HT/FT log loss, each with the paired 95% interval below 0.
      4. **Calibrated (D85, the first acceptance under it):** for each half-time 1X2
         outcome and half-time O/U 1.5, the recalibration slope in [0.85, 1.15], or its
         95% interval holding 1, or within 0.05 of B_clim's distance from 1; and the
         level (mean p − observed rate) within max(0.005, 1.96 se) or within B_clim's
         |bias| + 0.005. ECE is reported beside it and decides nothing.
      5. **Segments (D18 rule):** no top flight worse than B_clim by more than 1.0% on
         half-time 1X2 log loss.
      6. **Leakage:** adding matches after the as-of changes no forecast and no share
         draw (tests). Odds are not read.

      **Reported, not gated:** each variant's conditional score; the share per league
      and side; HT/FT ECE per combination; the second-half rate after a level half time
      against what thinning implies; half-time O/U 0.5 and 1.5 in the top fifth by
      expected goals.

      **(f) Promotion window (D87 (2)).** On a dev pass, checks 1, 3 and 4 run once on a
      window never used for half-time work, with the chosen variant and the same rules.
      Check 5 is reported there (as P3b-1 (f)).
      - **(i) 2026/27 to date, fixed now. Recommended.** Every 2026/27 match in scope
        with kickoff before 2026-12-02: 863 matches, all final before this draft, none
        of their half-time outcomes inspected. Matrices from the C2 Phase 1a
        walk-forward on the 2026/27 Mondays (the served refits are those same point
        fits; the 62 matches served since 23 Nov are checked to equal their served 1X2
        to 1e-9). The share is refit on the same Mondays.
      - **(ii) Live only,** from the first served C2 forecast, judged at 1,500 matches
        (about April 2027 at roughly 70 a week). No half markets until then.
      - **(iii) The C2 holdout 2024-25** (3,360 matches, half-time outcomes untouched).
        It was opened once for C2's full-time gate (D52); a second use for half-time
        work is not recommended.
      None of these touches D61's windows: those score the full model (Phase 1b) on
      C2's 2026 and 2027 seasons, and this item scores only the served Phase 1a.

      **Power (GATE_POLICY: stated in every acceptance).**
      - P3b-1's per-match sd of the half-time 1X2 log loss difference against B_clim was
        0.23 on dev (17,723) and 0.22 on its window (1,247).
      - At 80% power and a 95% interval, the smallest detectable gain is 2.8 × 0.22 /
        √n: about 0.0066 (0.6%) on C2 dev (about 8,980 matches), and about 0.021 (2.0%)
        on window (i) (863).
      - On the five, the gain was 0.029 (2.7%) on dev and 0.026 (2.4%) on its window.
        C2's served model is results-only Phase 1a, so its gain may be smaller. At 0.026
        the window's power is about 93%; at 0.021, 80%.
      - Below that, the window can't confirm a real gain, and the item stays unserved
        (route 2 does not apply: nothing is served to be non-inferior to).

      **(g) On a pass: serving (D87 (3), (4)),** as P3b-2 serves the five.
      - The gated markets only, written in the same projection run as C2's full-time
        markets at every milestone, as point forecasts: half-time 1X2, HT/FT and
        half-time O/U 1.5.
      - The share refit joins the Monday serve job (S0 or S1 as chosen, the (c) gates;
        a failing refit keeps the last passing share).
      - Serve-time coherence check (check 1) on every write.
      - Shown on the match page and in the market switcher's "Half time" group for C2
        fixtures, from the first serve after the pass.
      Out of scope stays without half rows.

      **Cost:** 0 API requests; no migration.
      - About 2,100 C2 Phase 1a point fits for dev (seconds each) and about 130 small
        share fits (2 variants × about 65 dates), with sensitivity fits.
      - Roughly 2-3 hours in the local model container (D13), as one backtest-type run,
        alone and not on a Monday.
      - Window (i) adds about 17 Monday point fits and 17 share refits (minutes).

      **Owner choices (D87):**
      1. **The share:**
         - (a) fit S0 and S1 on the eight C2 top flights; S1 only if it improves the
           conditional score (recommended);
         - (b) the five's served S0 share applied unchanged (no C2 fit; tests transfer
           only).
      2. **The window:** (a) 2026/27 to date, 863 matches, fixed now (recommended);
         (b) live only, about April 2027; (c) the C2 holdout, a second use.
      3. **How leagues pass:**
         - (a) all eight together, with the per-league segment rule on dev (recommended);
         - (b) league by league on the window: about 110 matches each, too few to
           confirm a 2% gain.
      4. **Markets on a pass:**
         - (a) the three P3b-2 serves on the five: half-time 1X2, HT/FT and half-time
           O/U 1.5, as points (recommended);
         - (b) half-time 1X2 only.

      **Build (2026-12-02).** `adatta/eval/c2_half.py` (matrices, shares, assemble),
      `tests/test_c2_half.py` (6 tests: the served fit and no leakage after the as-of, the
      20-goal cap, the served check, the share plans, coherence at 21 x 21, B_clim's over
      1.5 and the D85 and segment checks). Shared code, behaviour unchanged for P3b-1:
      `half_split.attach_half` (the half-time columns for any frame), `choose` skips a
      variant not fitted (no S2 here), and `markets` / `level_2h` read the matrix size.
      Disclosed before any half-time score on C2 is read:
      - **Matrices are the served fits.** Each Monday's Phase 1a is fitted cold with
        `c2_live.fit_as_of`, exactly as C2 serves. The multi-week walk-forward warm-starts
        each refit, so it differs from the served fit by up to 2.3e-4 by design
        (`tests/test_c2_live.py`), and (d)'s "equal to that walk-forward's to 1e-9" can't
        hold. The 1e-9 check is against what was served: on the window, the 62 matches
        served from their Monday refit equal it (largest difference 5.7e-10). Run
        `c2h20261202`: dev 10,780 targets, window 863, about 2 minutes (not hours).
      - **D85 check 4 on half-time O/U 1.5 needs a comparator:** B_clim's over 1.5 is the
        league's frequency over the share refit's training matches (Jeffreys, as its 1X2).
      - **Check 5 as registered:** B_clim only. P3b-1's code also held S1's conditional
        score per league against S0; that is reported here, not gating.
      - **The coverage counts above used the five's round filter**, which drops C2's
        post-split rounds (Scotland kept 179 dev matches). On C2's served scope
        (`c2.load_matches`, D54): dev 10,780 top-flight targets; 10,437 in scope, of which
        972 are post-split phase matches (Denmark 294, Austria 300, Belgium 144, Scotland
        120, Czechia 114). Turkey 2022 (341) is out: `has_half_split_stats` partial
        (rule 8). Window (i) is unchanged: 863, no phase match played yet. Owner's call
        before the share fits: the served scope including phase matches (recommended;
        it's what would be served), or regular season only (9,465 on dev). **Owner,
        2026-12-02: the served scope** (phase matches in, for the share's training and
        for scoring).

      **Dev (2026-12-02, run `c2h20261202`): passes, S0 chosen** (`reports/c2_half/
      dev_verdict.md`). Share refits: S0 61/61 pass; S1 57/61 (4 fail convergence, fall
      back to S0; the container ran out of memory before S1's last two, refitted alone,
      both pass). 10,437 scored.
      - 1 coherence: 0 incoherent. 2 S1 vs S0: +0.0001 [-0.0003, +0.0005], so S0.
      - 3 vs B_clim: HT 1X2 log loss -0.0493 [-0.0548, -0.0437] (-4.5%); RPS -0.0142
        [-0.0158, -0.0126]; HT/FT -0.1024 [-0.1099, -0.0948].
      - 4 (D85): HT home / draw / away slopes 1.067, 0.864, 1.042, levels within 0.009,
        all pass. HT over 1.5: slope 0.558 [0.426, 0.691], passes only on the comparator
        clause (B_clim's 0.444); level -0.0035 passes.
      - 5 segments: every league better than B_clim on HT 1X2 (worst Denmark -1.75%).
      - Power: detectable 0.0079 (0.73%) at n 10,437.
      - **Not gated, read after the verdict:** HT over 1.5 has no measurable skill over
        B_clim. Log loss -0.0014 [-0.0041, +0.0012], Brier -0.0007 [-0.0019, +0.0005],
        leagues from -1.06% to +0.51%. It is too spread: the top decile says 0.484 and
        0.434 happens, the bottom says 0.244 and 0.297 happens. Raised with the owner
        before the window is read.

      **Owner, 2026-12-02, before the window is read: HT over 1.5 dropped** from the
      served markets; P3b-8 serves HT 1X2 and HT/FT. Check 4 on the window gates on the
      three HT 1X2 outcomes; HT over 1.5's D85 check, its skill against B_clim and its
      deciles are reported (`c2_half.over_skill`). Decided on dev only.

      **Window (i) (2026-12-02, read once): FAILS on check 4** (`reports/c2_half/
      window_verdict.md`). 863 scored; 17/17 S0 refits pass; served check 62 matches
      equal to 1e-9.
      - 1 coherence: 0 incoherent.
      - 3 vs B_clim: HT 1X2 log loss -0.0454 [-0.0640, -0.0268] (-4.1%); RPS -0.0146
        [-0.0199, -0.0094]; HT/FT -0.1004 [-0.1249, -0.0759]. Passes.
      - 4 (D85): HT home passes (bias -0.0040), HT away passes (bias -0.0397, B_clim
        -0.0391). **HT draw fails on level:** bias +0.0437 (se 0.0163) against a bound of
        0.0397 (B_clim's +0.0347 plus 0.005) or 0.0319 (1.96 se). This season has fewer
        half-time draws than either expects: observed 0.357, model 0.401, B_clim 0.392;
        away leads 0.304 against 0.264 and 0.265. Slopes all pass.
      - Reported: worst league Scotland +3.17% (n 89), the rest better; power: detectable
        0.0265 (2.41%) at n 863. HT over 1.5 (not served): log loss +0.0006 [-0.0077,
        +0.0088], no skill, as on dev.
      **P3b-8 fails and stays failed** (GATE_POLICY, no re-judging): C2 serves no half
      markets. A further attempt needs its own decision and a window not yet read.

- [x] **P3b-9 Cards: player cards from the team cards model, with P3b-7 on the same dev
      run (D100, approved 2026-12-04).** Owner, 2026-12-04: "Approve all three": (1) (a)
      carded, (2) (a) P3b-7 on the same rerun, (3) (a) shown only if O6 and the player check
      both pass. Before that: "proceed with player yellow cards (cards in general)".

      **Where cards stand (surveyed 2026-12-04):**
      - **Team cards (P3b-3, C2):** CMP team counts with referee strictness. Window (i)
        failed narrowly on 29 Nov. The model is in a live shadow (D74 revised): 388 rows on
        240 matches since 30 Nov, 5 live refits with their draws stored. The live window
        (O6) is read once after 2027-06-15, with at least 1,500 matches. Nothing is
        served before then.
      - **Goals and cards (P3b-7, D79):** approved on 30 Nov, never built. It was to follow
        the corners dev result, and corners then closed (D83).
      - **Player rates:** P3-d0's yellow-card rate passed on dev (vs R0 −1.48%; Poisson at
        every line; R1's c = 50). The provider also has per-player red cards.
      - **What's missing for player cards:** the cards dev run stored per-match scores and
        team over/under probabilities, not each team's card distribution. The cards fits
        weren't cached. So a player allocation needs one rerun of C2's dev refits (783,
        about 25 jobs of 2-3 h) that also stores each side's distribution. P3b-7's C3
        needs a cards-sized dev run too. **One run can serve both**, saving a second
        multi-day CI run.

      **Model M3 (player cards), mirroring P3-e's goals:**
      - **Team count:** N, the side's total cards (yellow plus red, the provider's team
        count, as C2 models it), with C2's team distribution averaged over draws, as of
        the forecast.
      - **Shares:** s_i = e_i q_i / Σ_j e_j q_j over the matchday squad. q_i is P3-d0's
        yellow rate as of kickoff − 24 h; the line-level goalkeeper term is kept (P3-d0
        gives goalkeepers a player term for yellows).
      - **Player:** P(i shown at least one card) = 1 − E_N[(1 − s_i)^N]: binomial thinning,
        as P3-e. So summed player means equal E[N] exactly.
      - **Outcome:** the player's yellow plus red cards in the provider's player statistics.
        The headline is "carded" (one or more): the common market, which counts either
        colour.
      - **Baselines:** B0 (e_i q_i, Poisson, no team or referee context), B_line,
        B_R1 (c = 50), as P3-e.

      ### Acceptance test (stated before building; dev seasons 2019-2023, the ten bundle leagues, league matches, lineups-known; no holdout loaded)

      **P3b-9 (player cards), on player rows of the announced matchday squad:**
      1. M3 beats B0 on log loss of "carded", with the paired 95% interval excluding 0.
      2. M3 beats B_line the same way.
      3. M3 is no worse than B_R1 by more than 1.0% (point estimate), overall and in every
         bundle league.
      4. E/O between 0.95 and 1.05; ECE of P(carded) at most 0.02 overall, 0.03 per
         league. *Amended 2026-12-04, before any build or score (owner: "Apply D85"): D85
         applies to this acceptance. Check 4 becomes `calibration_check`
         (slope and level) for P(carded) against B_R1, with E/O and ECE reported.*
      5. Consistency: summed player means equal each side's E[N] under C2, to 1e-9.
      6. Leakage: 100 sampled rows; nothing final after the as-of time changes e, q, or
         C2's distribution.

      Reported, not gating:
      - T-24h with P3-b's pool;
      - by line (goalkeepers apart), starter or bench, and referee known or pool;
      - the share of cards that are reds.

      **P3b-7:** unchanged as approved (D79: own margin, proven better, a validated record
      only). It is built on the same run: C3's four parameters fitted beside C2 at each
      refit.

      **Live:**
      - **The rule:** player cards are judged once, after 2027-06-15, on O6's matches
        (2026/27 bundle league matches from the first shadow row), with checks 1-4. C2's
        team distribution is recomputed as of each forecast from the stored live refits,
        as an as-of batch like the scorers'. Nothing is shown before then.
      - **They follow the team model:** player cards are served only if O6 passes too.
        Their team count is C2's, and C2 isn't served before O6.
      - **Multiple testing:** O6, P3b-7's C3 if put forward, and player cards then share
        the 2026/27 window. D70's family rule applies, so each uses 97.5%.

      **Cost:** 0 API requests.
      - **The rerun:** C2's dev refits writing team distributions, plus C3 (about 25 jobs of
        2-3 h, one backtest at a time, never on a Monday).
      - **Then:** P3-d0's yellow quality refits (about 66, under an hour, as for shots), the
        player table and the verdict.

      **Build (2026-12-04), before any run:**
      - **The rerun** (`adatta/model/cards_dep.py`, workflow `cards_dep`):
        - **Input:** P3b-3's cards table with each side's own 90' margin (`with_margin`;
          rows without a 90' score dropped), built locally as `features/cards_dep/v1`.
          `features.cards` and the live shadow are untouched.
        - **Per 28-day dev refit:** C2 as on dev (`model.cards.fit`, D73's redo inline),
          and C3 = C2 + `delta_gs` (`build_c3`) with its PPC and prior sensitivity (δ
          priors halved and doubled). C3 failing after the redo falls back to C2 there.
        - **Side card distributions** of C2 at T-60m and T-24h, per match and team (P3b-9's
          input).
        - **At T-60m, per match:** C2's and C3's total-cards scores, the six cells of
          1X2 × cards O/U 4.5 for C3 (mixed over P's cached score matrix by home-margin
          class) and for the independence product, and the goals O/U 2.5 × cards cells.
      - **P3b-7's gate:** `adatta/eval/cards_dep.py`, checks 2-5 and the 97% refit rule;
        check 1 is `tests/test_cards_dep.py`.
      - **Player cards** (`adatta/model/player_cards.py`, `adatta/eval/player_cards.py`,
        workflow `player_cards`):
        - P3-d0's yellow rate refits (`lineup quality --stat yellow`) and P3-e's table;
        - the outcome "carded" is the provider's player yellows plus reds, null where the
          team-match has no statistics block;
        - binomial thinning of C2's side distribution;
        - checks 1-6, check 4 by D85.
      - **Tests:** `tests/test_cards_dep.py` (4) and `tests/test_player_cards.py` (3):
        - buckets and margins;
        - δ = 0 gives C2's marginal to 1e-9 and the independence cells to 1e-12;
        - the cells sum back to P's 1X2;
        - game state moves the cells and leaves P's 1X2 alone;
        - "carded" and its null rule;
        - thinning sums to E[N];
        - check 4 by D85.
      - **P's fits:** read under hash `a215d52e759864ed`, the one P3-d and P3-e read. The
        current spec hashes differently only because D90 added the `post` group (playwright,
        greenlet) to `uv.lock`; no model package changed. Found by the smoke run 47380954928,
        which stopped before any fit.
      - **Smoke run 47382262504 (2026-12-04):** one refit (England 2019-07-29), 26 min.
        - C2 R-hat 1.009, C3 1.008, both passing.
        - 90 matches, all with P's matrix.
        - Side distributions over 0-20 cards, each summing to 1.
        - First deltas −0.07, +0.02, 0, +0.02, −0.24.
        - The gate run locally on those 90 matches only to check the code end to end: its
          "fail" is the sample's width, read as nothing, and nothing was changed because of
          it.
        - The assemble step's `tee` hid its missing-part exit; the step now runs with
          `pipefail`.
      - **Run order,** one at a time and never on a Monday:
        1. `cards_dep` dev (75 jobs, about 8-12 h of wall-clock);
        2. `player_cards` quality, table, then assemble with that run's id.

      **P3b-7 dev result, 2026-12-05 (run 47388023653, 76 jobs, all success, 17:32-02:47
      UTC): PASS.** Every check of P3b-7 (c), on 17,721 matches, all with P's forecast:
      - **Refits:** C3 passes its gates in 261 of 261 refits (100%; 97% needed).
      - **2. The cards marginal:** total-cards RPS vs C2 −0.22% [upper −0.17%], so better,
        not only no worse. O/U ECE (noise floor) 3.5 0.0084 (0.0107), 4.5 0.0082 (0.0110),
        5.5 0.0086 (0.0100).
      - **3. Dependence:** six-cell log loss against the independence product −0.17%
        [−0.21%, −0.13%] (stated detectable gain about ±0.15%).
      - **4. The joint's calibration:** each cell's ECE within its noise floor + 0.005 (worst
        A_under 0.0109 against 0.0127).
      - **5. Segments:** every league better than independence, −0.04% (40, 62) to −0.39%
        (135).
      - **Reported:** goals O/U 2.5 × cards O/U 4.5 against independence −0.11%.
      - **Mean game-state terms** (own margin ≤ −2, −1, 0, +1, ≥ +2): −0.037, +0.029, 0,
        +0.008, −0.210. A side two or more ahead gets about 19% fewer cards; the rest are
        near 0. That is the raw data's pattern, now conditional on each match's forecasts.
      - **Outcome (D79 (a)):** dependence between the 1X2 and total cards is recorded as
        validated (§20.1's precondition), with C3's joint as the way to price it.
        Combination markets remain a later serving item, after O6.

      **P3b-9 dev result, 2026-12-05: PASS.**
      - **Runs:** yellow quality 47469628403 (66 refits, all pass, worst R-hat 1.004);
        table 47473296510 (`d2cc3af29f49a18a`: 1,292,331 rows, leakage 0 of 100, outcomes
        collected on every squad row, 10.4% carded); verdict 47474476128 over the cards rerun
        47388023653.
      - **Result:** P(carded) log loss at lineups-known, paired by player row; 718,117 rows,
        74,055 carded:

        | check | value | 95% interval |
        |---|---|---|
        | 1 vs B0 | −0.34% | [−0.38%, −0.30%] |
        | 2 vs B_line | −1.48% | [−1.55%, −1.41%] |
        | 3 vs B_R1 | −0.56% | [−0.61%, −0.50%] |
        | 3 worst league vs B_R1 | −0.16% (39) | |
        | 4 calibration (D85) vs B_R1 | slope 1.035 | [1.023, 1.046], spread and level pass |
        | 5 largest gap | 0.0000 | |
        | 6 leakage | 0 of 100 | |

      - **Reported:** E/O 1.029 (leagues 0.99-1.05); ECE 0.0027.
      - **Against the player's own rate:** unlike goals and shots on target, player cards
        beat B_R1 clearly, in every league. The team count carries the referee and the
        match, which a player's rate alone does not.
      - **Next (D100 choice 3 (a)):** the live verdict is judged once after 2027-06-15 on
        O6's 2026/27 matches with checks 1-4, as an as-of batch from the stored live cards
        refits. Player cards are shown only if O6 (the team model) passes too. The live
        pipeline is not built yet (built 2026-12-06: "Live batch" below).

      **Live batch: acceptance (stated 2026-12-06 before building; owner: "Yes, build it").**
      Built now so that a missing input is found while the window is young: the shadow,
      the refits' draws and the lineup snapshots can't be recreated later. A build, not a
      test: no score, card or player statistic of the window is read.
      - **Why a rebuild:** `cards_shadow` stores the match total, not each side's count.
        Each side's distribution is rebuilt from the shadow row's own refit (its stored
        draws) and referee, by the same code the shadow writes with, and checked against
        the stored total (largest gap at most 1e-9). A row that fails is dropped and
        counted, never repaired.
      - **Horizons, as dev:** lineups-known from the T-60m row, the pool from the T-24h row.
      - **(a) `inputs`, the dry run, read-only:** over O6's window so far (2026/27 regular-
        season bundle league matches kicking off from the first shadow row, finished),
        counts of: matches; with a T-60m and a T-24h row; rows rebuilt coherently (and the
        largest gap); refits missing; both lineups captured before kickoff; snapshot
        players our player table doesn't know; a stored detail with player match stats
        (the flag only). **Passes** if every shadow row's refit loads and rebuilds within
        1e-9. Coverage gaps are reported and raised, not failures.
      - **(b) The gate file, `config/player_cards_live_gate.yml`, written now,** before any
        player cards score on the window: O6's matches; read once after 2027-06-15 and only
        if O6's own minimum (1,500 matches at T-60m) is met; checks 1-4 at lineups-known as
        on dev, at **97.5%** (D100: O6, C3 if put forward, and player cards share the
        window; D70's family rule); D85 unchanged. Checks 5 (consistency) and 6 (leakage)
        need no outcome: a failure stops the run before anything is read.
      - **(c) `table` and `judge` for June:** the live player table as the scorers' (P3-b
        minutes and P3-d0's yellow rate continued through the live season by the
        `scorers_live` workflow's prep, minutes and quality (stat yellow) stages), the
        side distributions, then the judge. It refuses before the date, under the minimum
        and after a stored verdict.
      - **(d) Tests:** the rebuilt sides reproduce the shadow's total; the 97.5% interval;
        the judge's refusals.
      - **Register:** a new open row (O11).

      **Live batch: built 2026-12-06; (a)-(d) pass.**
      - **Code:** `adatta/model/player_cards_live.py` (`inputs`, `table`, `judge`),
        `.github/workflows/player_cards_live.yml`. `sim.cards_shadow.match_pmfs` is the
        shadow's own per-side step, now shared, so the rebuild runs the code that wrote the
        rows. `eval.scorers.paired` and `eval.player_cards.verdict` take the interval's `z`
        (95% by default, unchanged for every existing caller). `scorers_live.live_leakage`
        takes the table's own input columns and counts (the scorers' defaults unchanged).
      - **(a) Dry run, 2026-12-06 13:06 UTC** (counts only; no card, score or player
        statistic read):

        | | matches |
        |---|---|
        | finished regular-season window matches so far | 81 |
        | with a T-60m row / a T-24h row | 81 / 76 |
        | shadow rows rebuilt coherently | 157 of 157 (largest gap 8.3e-17) |
        | refits missing / rows incoherent | 0 / 0 |
        | both lineups captured before kickoff | 81 |
        | stored detail with player match stats | 81 |
        | snapshot players our player table doesn't know | 54 of 3,378 squad entries (1.6%) |

        - The 5 matches without a T-24h row kicked off on 30 Nov, before the shadow's first
          T-24h row (20:07 UTC that day): a start-up gap, not a recurring one. Their
          lineups-known (T-60m) rows are there.
        - The 54 unknown snapshot players are players first seen in this season's lineups;
          the June run registers them when it rebuilds the season's appearances
          (`scorers_live` prep), as for the scorers. Reported again then.
      - **(b) Gate file:** `config/player_cards_live_gate.yml`, written before any player
        cards score on the window.
      - **(c) `table` and `judge`:** built; not run (the window opens after 2027-06-15).
      - **(d) Tests:** `tests/test_player_cards_live.py`, 3 tests (the rebuild reproduces
        the stored total, and a mismatched or missing refit is dropped and counted; the dry
        run's code reads no outcome table; 97.5% is z 2.2414 and the judge refuses before
        the date, under O6's minimum, on a failed check 5 or 6, and after a verdict).
      - **Raised, not changed:** D100 says O6, C3 if put forward, and player cards each use
        97.5%. O6's gate file, written before D100 and never edited, uses 95%, and D70
        changes no gate already registered. So player cards use 97.5% here and O6 stays at
        95%, as registered.

      ### Owner choices (D100)

      1. **The outcome player cards are judged on.**
         - (a) Carded, yellow or red, which is the common market **(recommended)**.
         - (b) Yellow cards only, matching P3-d0's rate exactly. Reds are left to
           discipline.
      2. **Run P3b-7 on the same rerun.**
         - (a) Yes: one cards-sized run for both **(recommended)**.
         - (b) No: player cards only. P3b-7 waits for its own run.
      3. **When player cards can be shown.**
         - (a) Only if both O6 (the team model) and the player check pass at the same
           season-end read **(recommended)**.
         - (b) Judged on their own, shown with the team count labelled as unserved.

### P3b-10 Stat markets at player, team and match level (drafted 2026-12-16 before building; D132, approved 2026-12-16: "approve all four")

Owner, 2026-12-16: "lets work on any possible stat at player/team/match level which we are
currently not offering. shots is an example of many others", and earlier: "anything offered
at player level should also be offered at team level and then at match level".

**Today:**
- **Served:** goals markets only (1X2, goal lines, BTTS, half time, correct score, double
  chance and handicaps, team goals).
- **In live tests, not shown:** team and match cards (O6), player cards (O11), scorers and
  assists (O12), player shots on target (O13). P3-e2 builds a team shots-on-target count
  inside O13 (P's expected goals × shots on target per goal), but it is not offered.
- **Closed:** corners (D83, calibration on dev).

**What the provider gives (stored per match, where the capability holds):**
- **Team:** total shots, shots on target, shots off target, blocked shots, shots inside and
  outside the box, corners, fouls, offsides, yellow and red cards, goalkeeper saves,
  possession, passes and pass accuracy.
- **Player:** shots, shots on target, passes, key passes, tackles, interceptions, blocks,
  duels and duels won, dribbles, fouls committed and drawn, offsides, saves, cards,
  penalties won, scored, missed and saved.

**The rule for every stat (the owner's ladder):** one model per stat at team level (each
side's count in a match), from which the match total is the sum; the player market splits
the team's count by each player's share given his minutes (P3-e and P3-e2's form). So the
three levels always agree: players sum to their team, teams to the match. A stat is offered
at player level only once its team level passes.

**Model, one form for every count stat:** each side's count is negative binomial with a
mean from the side's own rate and its opponent's concession rate (shrunk to the league,
weighted to recent matches, as cards C2), times the match's expected goals where the stat
follows the game (shots, shots on target, saves: the side's share of P's expected goals),
with the league level and home term. Dispersion per league. Fitted weekly, as cards are.

**Order, by what bettors use most and what the data supports:**
1. shots and shots on target (team, match, then player);
2. goalkeeper saves (team = the opponent's shots on target not scored; player = the keeper);
3. fouls and offsides (team, match, then player fouls committed);
4. player passes, tackles and key passes (team totals first);
5. corners again, as a fresh spec stated before any dev score, since D83's failure was
   calibration from team pace and the season level, which this form handles differently.

**Acceptance per stat (stated now, the cards form):**
- **Dev, 2019-2023, the five bundles, at T-24h:** (1) RPS on the count better than the
  league-average baseline and the team-average line, paired 95% intervals below zero;
  (2) the main lines' over/under ECE within its noise floor and D85's calibration check;
  (3) no league worse than 1.0%; (4) inference or fit checks; (5) leakage, 0 of 50
  refits.
- **Then a live shadow** to the season end (D59: half a season by default), read once,
  the same checks; shown only on a pass. Player levels add lineups-known checks as O13
  does.

**Step 0 (no model, this week):** a coverage table per stat and league-season from the
stored payloads, so each stat's scope is known before its dev run, and the stat list is
cut to what the provider fills in at least 95% of matches.

**Cost:** 0 API requests (the stats are stored with each match's detail). Each stat: about
a day to build, one CI dev run, then its live window. One backtest at a time, so the stats
run one after another.

**Owner choices (D132):**
1. **Order:** the five steps above, shots first **(recommended)** / another order.
2. **Live windows:** each stat's own half-season window **(recommended)** / one window
   shared by all stats as a family (D70), read together.

      **D132 step 0, 2026-12-16 (`python -m adatta.eval.stat_coverage`, counts only,
      `reports/stat_coverage/`).** Competition-seasons from 2019 with any finished match:
      1,053. 596 have no team statistics stored at all: competitions loaded without detail
      (the calendar cups, most national, women's and youth competitions, and seasons before
      their detail backfill). Of the 457 with some:
      - 298 have both teams' statistics on at least 95% of finished matches; in those, every
        listed stat but xG is filled at the 95% bar in nearly all (shots 296, offsides 284,
        fouls 292, saves 291, passes 292).
      - By tier: top flights 174 of 242 with detail at the bar, second tiers 59 of 76,
        third 11 of 18, cups 16 of 62, national 31 of 51.
      - So the provider is not the limit; the detail loaded is. Each stat's scope is the
        league-seasons at the bar, and wider scope comes from loading detail (D130 Part A
        does it for the calendar cups).

      **D132 step 1 built, 2026-12-17: shots and shots on target, team and match (O34, O35),
      pending their dev runs.** The acceptance above, made exact in
      `config/stats_dev_gate.yml` before any dev score:
      - **Table:** `python -m adatta.features.stats` stores every finished match's team
        counts (shots, shots on target, fouls, offsides, saves, corners) in the league-seasons
        where both sides' statistics are present on at least 95% of matches: digest
        d6ec7018c86a8325, 79,538 team-matches, the ten bundle leagues 2016-2026 (Ligue 2 has
        10 seasons, one below the bar).
      - **Model** (`adatta/model/stat_counts.py`): each side's count negative binomial,
        dispersion per league, mean from the league-season level and home (S0), plus the
        side's own rate and its opponent's concession, shrunk to the league (S1), plus P's
        expected goals for the side, centred (S2), with a match term shared by the two sides
        (the cards form, D69). The total is the joint's sum, so team and match agree. Nested:
        S1 replaces S0, then S2 replaces S1, only when the total's RPS is better, paired 95%
        upper bound below 0. P's expected goals are P3-e's pmf run (44688838616, P's weekly
        refits, no refit here); S2 is fitted where at least 1,500 training rows have them,
        else S1 stands in (early 2019, before P's dev rows).
      - **Baselines:** B_clim, each league's team counts at home and away; B_team, the
        side's average for and its opponent's against (shrunk with 5 matches to the league),
        scaled to the league's home or away mean, negative binomial at the league's moment
        dispersion.
      - **Gate** (`adatta/eval/stat_counts.py`): (1) the chosen variant's refits pass the
        inference gates, the total's dispersion PPC and the prior sensitivity at 97% or
        more; (2) team and total RPS better than both baselines; (3) main lines (shots
        24.5 total, 12.5 team; shots on target 8.5 and 4.5): ECE within the noise floor +
        0.005 and D85 against B_team; (4) no league credibly worse than 1.0% (D135);
        (5) leakage, 0 of 50 refits, including P's expected goals taken before each match.
      - **Run:** `.github/workflows/stats.yml`, stage dev, one stat at a time, the five
        bundles x five seasons x three parts (75 jobs, at most 11 at once), read once per
        stat. Checked: ruff, mypy, the tests (`tests/test_stat_counts.py`, the model build
        in the Linux image), and a smoke run of the refit loop on synthetic data in the
        model image. Not yet run on real data: queued behind C1 wide, never on a Monday.

      **Shots dev read, 2026-12-17 (CI run 50101200186): FAIL (checks 1, 2 and 4); shots on
      target held.**
      - Every refit of every variant failed the total's dispersion PPC (S0, S1 and S2: 0%
        passing against 97%), so every forecast fell back to B_clim: the chosen S0 scores
        exactly B_clim's (team RPS 2.6843, total RPS 3.3476), and B_team beats it by 5.69%
        (team) and 4.20% (total). Check 3 passed for the total line and failed for the team
        line; leakage 0 of 50.
      - **Why:** within a match the two sides' shot counts are negatively correlated (dev,
        19,248 matches: −0.25 overall, −0.28 within leagues; shots on target −0.10 and
        −0.11). The shared match term (the cards form) can only add positive correlation,
        so its scale fell to 0.011 and the model's totals stay more dispersed than the
        observed ones (variance/mean 1.43 against team counts' 2.01). The PPC caught a
        mis-specification, not noise.
      - **Shots on target held:** its dev read would test the same form, which the data
        above says cannot fit it either. Not dispatched; O35 stays unread.
      - The holdout is unopened. A form with a term that moves the two sides apart (one
        side's chances up, the other's down) is a re-specification, so a new decision.

### P3b-10a Shots and shots on target, a match term that moves the sides apart (D139; drafted 2026-12-17; approved 2026-12-18: "Approve D139")

Owner, 2026-12-17: "Draft it", after the shots dev read failed (above; run 50101200186).

**What is known, and what has been seen.** The shots dev read is open: its scores were seen
before this draft, so a new form is tested on dev years already looked at, as a new test in
the register (not O34 again). The fault it found is in the fit, not the scores: every refit
failed the total's dispersion PPC before any forecast was made, because within a match the
sides' counts pull apart (shots −0.25, shots on target −0.10 on 19,248 dev matches) and
D132's shared match term only adds a positive pull. Shots on target's dev read (O35) has
not been run, and the holdout (2024/25-2025/26) is unopened for both.

**Proposed form (everything else as D132's):** each side's match term is now the sum of a
shared part and a part with opposite signs for the two sides:

- home: log mean = η_home + σ_s z_s + σ_d z_d; away: η_away + σ_s z_s − σ_d z_d;
  z_s, z_d ~ N(0, 1) per match, σ_s, σ_d ~ HalfNormal (D132's scale);
- so the sides' match terms have covariance σ_s² − σ_d²: negative when the game tilts one
  way more than both sides rise together. The data decides which.
- Forecasts integrate both terms out (9 × 9 Gauss-Hermite nodes instead of 9); team counts,
  match totals and lines still come from one joint, so they still agree.
- S0, S1, S2, the baselines, the nesting and the 730-day window are unchanged.

**Acceptance, stated before any score of this form:**
- D132's dev gate unchanged (checks 1-5 and their limits, `config/stats_dev_gate.yml`),
  with one gating check added to the refit pass: the sides' correlation PPC (observed
  inside the replicated 95% band), as well as the total's dispersion. It is what failed,
  so it gates.
- Shots under a new register line (O36), read once on dev. Shots on target: O35 amended
  to this form before any score, with a dated note, read once on dev after shots.
- **A local check before CI (no forecast scored):** S1 fitted on training rows only at
  three refit dates (one bundle each, spread over 2019-2023). The dev run is dispatched
  only if the total's dispersion and the sides' correlation PPCs pass at all three and
  σ_s and σ_d are identified (posterior sd under half the prior's). If not, stop and
  report; no further form without a new decision.

**Cost:** about half a day to build; the local check about an hour (Docker, no CI); then
one CI dev run per stat, about 6 to 7 hours each (shots took 5 h 20 min; the 81 nodes
add to the forecast step, not the fit). No money, no API requests. One backtest at a
time, never on a Monday.

**Owner choices (D139):**
1. **The match term:**
   - (a) shared plus opposite parts, as above **(recommended)**: covers counts that pull
     apart (shots, shots on target, saves) and ones that may rise together (fouls);
   - (b) the opposite part only: simpler, but cannot fit a stat whose sides rise together;
   - (c) stop: shots and shots on target are not offered; D132 moves to its next step
     (saves, which would meet the same issue).
2. **Local check before CI**, as above: yes **(recommended)** / no, dispatch directly.
3. **The correlation PPC gating:** yes **(recommended)** / reported only.

      **D139 built, 2026-12-18:** the match term a shared part plus a part of opposite sign
      (`adatta/model/stat_counts.py`), both integrated out on a 9 x 9 Gauss-Hermite grid; the
      sides' correlation PPC gates with the total's dispersion; gate
      `config/stats_dev_gate_d139.yml`; shots registered as O36, O35 amended before any score.

      **Local check, 2026-12-18 (S1, training rows only, no forecast scored):**

      | Refit | sides' correlation, observed / replicated (q) | total dispersion q | sigma_s | sigma_d | sampling |
      |---|---|---|---|---|---|
      | England, 2019-12-16 | −0.365 / −0.322 (0.04) | 0.03 | 0.023 | 0.161 | R-hat 1.017, ESS 303: fail |
      | Italy, 2022-01-03 | −0.310 / −0.264 (0.035) | 0.06 | 0.031 | 0.155 | R-hat 1.035, ESS 170: fail |
      | Germany, 2023-12-11 | −0.264 / −0.216 (0.105) | 0.055 | 0.029 | 0.148 | ESS 377: fail |

      - D139's rule is met: both PPCs pass at all three, and sigma_s and sigma_d are
        identified (posterior sd 0.05-0.11 of the prior's). The opposite part carries the
        term (sigma_d about 0.15, sigma_s near 0). The PPC quantiles sit close to the band's
        lower edge.
      - But the inference gates fail at all three (R-hat or ESS), as D132's S1 already did
        (R-hat 1.016-1.020 in run 50101200186). A dev run now would most likely fail check 1
        on sampling alone. Not dispatched; raised to the owner.

      **Sampling-only fix tried, 2026-12-18 (owner: "Try the sampling fix"):** the worst-mixing
      parameter was sigma_s (near 0: R-hat 1.035, ESS 170 at Italy), then log_alpha and sigma_d
      (R-hat about 1.014), which trade off against it; the per-match terms and team effects
      mixed well. The same three fits with 2,500 tuning steps and 2,500 draws per chain (from
      1,000; the model and priors unchanged):

      | Refit | R-hat | ESS bulk | total dispersion q | correlation q | passes |
      |---|---|---|---|---|---|
      | England, 2019-12-16 | 1.005 | 826 | **0.015** | 0.04 | no (PPC) |
      | Italy, 2022-01-03 | 1.006 | 572 | 0.04 | 0.08 | yes |
      | Germany, 2023-12-11 | **1.0115** | 746 | 0.07 | 0.10 | no (R-hat) |

      - Longer chains fix ESS and most of R-hat, but not at all three.
      - The total's dispersion PPC sits low at every fit (q 0.015-0.07 over six fits, three
        dates): the model's match totals are still a little more spread than the observed
        ones. That is a small, consistent misfit, not noise, and it would fail check 1 on a
        share of refits whatever the sampler does.
      - Check 1 also asks 97% of refits to pass two PPCs each judged in a 95% band: a
        perfectly specified model would fail one of them in about a tenth of refits on
        average, so the bar is close to unreachable as written. D139 added the second PPC
        on my recommendation; the flaw is raised here, not changed.
      - **Not dispatched** (D139: no further form without a new decision). O35 and O36 stay
        unread; the holdout is unopened.

### P3b-10b Shots and shots on target: the dispersion misfit and check 1's bar (D140; drafted 2026-12-18; approved 2026-12-18: "Approve D140")

Owner, 2026-12-18: "Draft it", after D139's local check and the longer-chain retry (above).

**What is known, and what has been seen.** Only fits on training rows (PPCs and sampling
diagnostics) have been looked at since D132's shots dev read; no forecast of D139's form has
been scored. O35 and O36 are unread, and the holdout (2024/25-2025/26) is unopened.

Across the six local fits (three dates, two chain lengths):

- Each side's own spread fits: the team-count dispersion PPC sits mid-band (q 0.27-0.39).
- Both match-level PPCs lean the same way at every fit. The replicated correlation between
  the sides is less negative than the observed one (e.g. −0.32 against −0.365; q 0.035-0.105),
  and the replicated match totals are more spread out than the observed ones (q 0.015-0.07).
  In other words, the model's sides do not pull apart enough.
- The opposite part carries the match term (σ_d about 0.15, σ_s near 0). Each side also
  keeps its negative binomial's own extra spread, which is independent between the sides:
  it widens the total and dilutes the correlation. The slow mixing was σ_s against the
  league dispersions (log α), which share the same job.
- Why the fit prefers the negative binomial's spread to a larger σ_d is not established
  (the α prior is weak: log 20, sd 1, per league). The local check below tests the obvious
  candidate rather than assuming it.

**Check 1's bar.** It asks 97% of refits to pass the inference gates and both PPCs, each
judged inside its 95% band. A perfectly specified model passes both PPCs at a refit about
90% of the time (0.95²), so it would fail check 1 on the PPCs alone. D139 added the second
PPC on my recommendation; that flaw is mine. A bar per refit also cannot tell a correct
model's 5% misses from a small, consistent misfit like D139's. D139's own local-check rule
had the same flaw: a correct model passes "both PPCs at all three fits" about 74% of the time.

**Proposed (everything else as D139's):**

1. **A Poisson base.** Each side's count is Poisson given its mean, and the two match parts
   (shared and opposite) carry all the extra spread, as a bivariate log-normal per match.
   The sides' variance then comes from σ_s² + σ_d² and their covariance from σ_s² − σ_d²,
   with no independent per-side spread to widen the total. This drops the league
   dispersions (one parameter per league) and the trade-off that slowed sampling.
   Forecasts as D139's (9 × 9 Gauss-Hermite); S0, S1, S2, the baselines, the nesting and
   the 730-day window are unchanged.
2. **The PPCs judged across refits** (stat counts only; the inference gates stay per refit
   at 97%, and other models' gates are unchanged). For each PPC (the total's dispersion and
   the sides' correlation):
   - at most 10% of refits outside the 95% band (a correct model sits at 5%; refits share
     training rows, so the allowance is wider than a binomial bound);
   - the median q across refits within [0.25, 0.75]. This catches a misfit that is small
     but always on one side; D139's fits would fail it (median q about 0.04).
3. **Longer chains:** 2,500 tuning steps and 2,500 draws per chain (from 1,000) for stat
   counts. The dev run's longest job was 76 min (shots, run 50101200186); about 2 to 2.5
   times that fits the 350-minute job limit.

**Acceptance, stated before any score of this form:**

- D139's checks 2-5 and their limits unchanged; check 1 as in (2) and (3); written in a new
  gate file (`config/stats_dev_gate_d140.yml`). D139's gate file is left as written and
  closes unread.
- Shots stays O36 and shots on target O35, both amended to D140 before any score, with a
  dated note. Each is read once on dev, shots first.
- **A local check before CI (no forecast scored):** S1 in the new form, fitted on training
  rows only at D139's three dates, with the longer chains. The dev run is dispatched only if:
  - the inference gates pass at all three;
  - each PPC's median q over the three lies in [0.1, 0.9] (a correct model meets this
    about 89% of the time; D139's fits would not);
  - σ_s and σ_d are identified (posterior sd under half the prior's).
- If not, stop shots and shots on target: no further form without a new decision. D132
  then moves to its next step (saves, which may meet the same issue).

**Cost:** about two hours to build; the local check about an hour (Docker, no CI). Then
one CI dev run per stat, about 10 to 12 hours each (the shots run took 5 h 20 min at 1,000
draws). No money, no API requests. One backtest at a time, never on a Monday.

**Owner choices (D140):**
1. **The form:**
   - (a) the Poisson base, as above **(recommended)**: the one change that removes the
     independent per-side spread the PPCs point at;
   - (b) D139's form unchanged, judged under the new bar: expected to fail, since all six
     local fits sat in the lowest 7% of the total's band;
   - (c) stop shots and shots on target now.
2. **Check 1's PPC bar:**
   - (a) across refits, as above **(recommended)**;
   - (b) per refit, with each band widened to 99%: a correct model passes both about 98% of
     the time, which is barely above 97% and still blind to a small, consistent misfit.
3. **Chains:** 2,500 tuning steps and draws **(recommended)** / keep 1,000.

      **D140 built, 2026-12-18:** the Poisson base (`adatta/model/stat_counts.py`: no league
      dispersions; each side Poisson given its mean and the match term's two parts), 2,500
      tuning steps and draws; a refit passes on the inference gates and the prior
      sensitivity, and the two PPCs are judged across the chosen variant's refits
      (`adatta/eval/stat_counts.py`, `ppc_across`); gate `config/stats_dev_gate_d140.yml`
      (D139's left as written, closed unread); O35 and O36 amended before any score.

      **D140 local check, 2026-12-18 (S1, training rows only, no forecast scored; 2,500
      draws):**

      | Refit | R-hat | ESS bulk | total dispersion q | correlation, observed / replicated (q) | sigma_s | sigma_d | minutes |
      |---|---|---|---|---|---|---|---|
      | England, 2019-12-16 | 1.0035 | 973 | 0.135 | −0.365 / −0.336 (0.175) | 0.062 | 0.176 | 5.9 |
      | Italy, 2022-01-03 | 1.004 | 1,695 | 0.095 | −0.310 / −0.277 (0.145) | 0.089 | 0.178 | 4.3 |
      | Germany, 2023-12-11 | 1.0033 | 2,354 | 0.125 | −0.264 / −0.233 (0.21) | 0.088 | 0.172 | 3.0 |

      - D140's rule is met: the inference gates pass at all three, each PPC's median q over
        the three lies in [0.1, 0.9] (total dispersion 0.125, correlation 0.175), and sigma_s
        and sigma_d are identified (posterior sd 0.04-0.08 of the prior's). The dev run may
        be dispatched.
      - The Poisson base moved both PPCs off the band's edge (from q 0.015-0.07) and fits two
        to four times faster than D139's form. Each side's own dispersion still fits (q
        0.32-0.37).
      - Both PPCs still lean low (q 0.095-0.21). The dev gate asks for a median q of at
        least 0.25 across refits, so check 1 may still fail on it; that bar was set before
        any score and stays as written.

      **Shots dev run under D140 dispatched 2026-12-18** (owner: "Push and dispatch"; CI run
      50297449166, commit e228cee, stats table d6ec7018c86a8325): read once against
      `config/stats_dev_gate_d140.yml` (O36). Shots on target (O35) waits for it; no other
      backtest meanwhile.

      **Dev read under D140 (2026-12-18, run 50297449166, read once; register row 83): FAIL
      on check 3 alone.** `stats/reports/50297449166/shots/gate.json`; S2 chosen, 19,248
      matches.
      - Check 1 passes: S1 replaces S0 (total RPS -1.50% [-1.94%, -1.06%]), S2 replaces S1
        (-0.20% [-0.35%, -0.05%]); refits passing 100% of fitted (S2 fitted at 78% of refits); PPCs across
        refits 0% outside the 95% band, median q 0.250 (total dispersion, exactly at the
        bar) and 0.275 (sides' correlation).
      - Check 2 passes: S2 vs B_team -3.22% team RPS, -2.26% total RPS; vs B_clim -8.43%,
        -6.19%; every interval below 0.
      - **Check 3 fails:** each main line's ECE must be within its noise floor + 0.005.
        Total O/U 24.5: ECE 0.0251, bar 0.0159. Team O/U 12.5: ECE 0.0152, bar 0.0126.
        D85's slope and level pass on both (slope 0.76 vs B_team's 0.73; 0.88 vs 0.76), and
        B_team's own ECE is higher on both (0.0288, 0.0325), so the bar is one no baseline
        here meets. Raised, not changed: the bar was set before any score.
      - Check 4 passes (worst league +0.04% vs B_team); check 5, leakage 0 of 50.
      - Nothing is served; the holdout stays unopened. Shots on target (O35) is "read once
        on dev after shots"; it has not been dispatched.

### P3b-10c Shots and shots on target: team effects that know for and against move together (D145; drafted 2026-12-18; approved 2026-12-18: "Approve D145", the recommended choice in each)

Owner, 2026-12-18: "Look into it" (shots' over-spread total line, after the D140 dev read),
then "Draft D145".

**What is known, and what has been seen.** Shots' dev years have been read twice (O34, row 81;
O36, row 83). The look below used only those already-read forecasts and the training table; it
re-judges nothing. Shots on target's dev years have not been read (O35). The holdout
(2024/25-2025/26) is unopened.

- **The predicted spread is right; the predicted means are not.** From each forecast's three
  total lines (normal approximation), S2's predictive sd is 5.53 shots against a residual sd
  of 5.58 (variance ratio 1.02). Regressing the observed total on the forecast's mean gives a
  slope of 0.79 (S1 0.77, S0 0.87, B_team 0.68): matches the model calls high or low are
  less so.
- **League levels are right; teams are over-spread.** Split by league-season, the slope is
  0.94 across league-seasons but 0.62 within one (S1 0.58, B_team 0.53). Worse early in the
  season (August-October 0.71) than late (March-May 0.81).
- **Why:** each side has an own rate a (shots taken) and an opponent rate b (shots
  conceded), with independent priors. On the dev seasons (1,008 team-seasons, centred on
  the league-season) a team's log shots for and against correlate at −0.62. The match total
  leans on a team's a + b, its openness; independent priors imply an openness spread of
  0.196 when the data's is 0.121, so openness is barely shrunk. Openness also repeats less
  between halves of a season than strength (a − b) does: 0.49 against 0.67.
- The team line (slope 0.93) leans on strength, which is well estimated: that is why it
  nearly passed and the total did not.

**Proposed (everything else as D140's):**

1. **Strength and openness.** For each team, a = o + s and b = o − s, with s ~ Normal(0,
   σ_str) and o ~ Normal(0, σ_open), each σ ~ HalfNormal(0.3 × scale), non-centred. The
   correlation of a and b, (σ_open² − σ_str²) / (σ_open² + σ_str²), is then learned: on the
   dev seasons' averages σ_open ≈ 0.06 and σ_str ≈ 0.125 give −0.62. Openness gets its own,
   smaller scale, so it is shrunk as hard as the data says. S0, S2's γ x, the match term's
   two parts, the Poisson base, the 730-day window, the baselines and the nesting are
   unchanged; S1 and S2 replace σ_a, σ_b with σ_str, σ_open.
2. **Calibration under D144:** check 3's D85 check against B_team takes `baseline=True`
   (this acceptance is drafted after D144's approval). The ECE bar stays (D144 (3)).

**Acceptance, stated before any score of this form:**

- D140's checks 1-5 and their limits, check 3 as in (2), in a new gate file
  (`config/stats_dev_gate_d145.yml`). D140's is left as written.
- Shots under a new register line (O38), read once on dev. Shots on target: O35 amended to
  this form before any score, with a dated note, read once on dev after shots.
- **A local check before CI, on a season no gate reads:** 2018/19 is in the table, before the
  dev seasons (2019/20-2023/24) and outside every window. S1 in D140's form and in this form,
  fitted on training rows only at four 28-day as-ofs in 2018/19 per bundle (October,
  December, February, April), each forecasting its next 28 days. The dev run is dispatched
  only if, for this form:
  - the inference gates pass at every fit, and the two PPCs' median q lies in [0.1, 0.9];
  - σ_str and σ_open are identified (posterior sd under half the prior's);
  - the within-league-season slope of the observed total on the forecast's mean is at
    least 0.85, and above D140's form's on the same matches.
  If not, stop: no further form without a new decision. A form with time decay (choice 2
  (b)) would then be the next candidate.

**Cost:** about two hours to build; the local check two to three hours (40 fits, Docker, no
CI). Then one CI dev run per stat, about 10 to 12 hours each. No money, no API requests. One
backtest at a time, never on a Monday; D142's dev run goes first.

**Owner choices (D145):**
1. **The form:**
   - (a) strength and openness, as above **(recommended)**: the one change aimed at the
     measured fault, with two scales that read directly;
   - (b) a correlated pair (a, b) with an LKJ prior on the correlation: as general, but the
     scale that matters (openness) is not a parameter of its own;
   - (c) stop shots and shots on target.
2. **Time:**
   - (a) no time decay in this step **(recommended)**: one change at a time, so the local
     check can tell what helped;
   - (b) also weight older matches down (half-life 365 days): aimed at the early-season gap,
     but if the slope moves the two changes can't be told apart.
3. **The local check's bar:** slope at least 0.85 and above D140's **(recommended)** / only
   above D140's.

      **D145 built, 2026-12-18:** `adatta/model/stat_counts.py` FORM "d145" (S1 and S2's a and
      b from z_str, z_open with sigma_str, sigma_open; D140's form kept as "d140" for the
      local check only); `local_plan`, `mean_totals`, `within_slope`, `local_verdict` and the
      `local` command (rows of 2018/19 only; a guard refuses a dev or holdout season);
      `adatta/eval/stat_counts.py` reports D145 and passes D144's `baseline=True` in check 3;
      gate `config/stats_dev_gate_d145.yml` (D140's left as written); O38 added and O35
      amended before any score. Tests in `tests/test_stat_counts.py` (a and b from strength
      and openness and their implied correlation; the local check's season and as-ofs; the
      slope; the verdict's four conditions; the mean totals; both forms build in the model
      container).
      **Local check, first try (2026-12-18):** the run stopped at its 32nd and last fit
      (Germany, 2019-04-08, d145) before writing its verdict; no cause in its log. Nothing
      was read from it. The check now keeps each fit's record and mean totals in the store
      (`stats/local/d145/shots/`) and a rerun reuses them; rerun started the same day.
      The rerun was killed for memory at fit 29 (exit 137: the container's 4 GB fill over
      successive fits, likely the first try's cause too) and resumed from the 28 kept fits.

      **Local check read, 2026-12-19: fail; a stop.** S1 on 2018/19's 1,534 matches, five
      bundles, four as-ofs each (20 fits per form):
      - **within-league-season slope** of the observed total on the forecast mean: d145 0.748,
        d140 0.640. Above D140's, but under the 0.85 bar: **fail**;
      - **gates:** 19 of 20 d145 fits pass; Spain 2019-04-22 R-hat 1.0102 (limit 1.01; ESS 727,
        reproduced exactly on the rerun's fixed seed): **fail**;
      - **PPCs:** median q 0.40 (total's dispersion) and 0.43 (correlation), d140 about 0.25:
        pass;
      - **identified:** sigma_str's posterior sd 0.07-0.11 of its prior's, sigma_open's
        0.03-0.05: pass. sigma_open settles at 0.03-0.06 against sigma_str's 0.10-0.17, so
        openness is shrunk hard, as intended.
      - **What it says:** separating openness from strength closed about a third of the gap
        (0.64 to 0.75 of 1). The rest is not the prior's shape; D145's note names time decay
        (choice 2 (b)) as the next candidate. Per D145: no further form, no dev run, for shots
        or shots on target, without a new decision. Register O35 and O38 closed.
