# Phase 4 — explainability and monitoring (spec §4.5, §13, §16.6, §17.1, §19.3)

Goal: watch what is served and the data it is built from, so that a silent pipeline bug, a
stale feed or a model losing to its baseline is raised within a day, and show with each
forecast how much it rests on. The spec runs Phase 4 "incremental, alongside 3", with no
hard gate ("ongoing").

Status (2026-12-02): **approved (owner: "Approve D86"), the recommended choice in each:
a Discord or Slack webhook; the spec's 20% + 5 pp drift threshold with the replay reported
first; the score-trend alert only when production is provably worse; no headline label.**
P4-a done and verified. P4-b done: replayed (0 alerts since every league was captured) and switched on 2026-12-02. P4-c switched on 2026-12-02. P4-d switched on 2026-12-02. P4-e done (mostly built in wave 1; one gap closed). P4-f done 2026-12-02. **Phase 4's six items are done**; the monitors keep running.

## What exists today, and what is missing

| Spec item | Today | Missing |
|---|---|---|
| Decomposition output (§13.1) | On the match page, per projection | Nothing for Phase 4 |
| Coherence checks | The match page's coherence check covers served markets, derived markets included | Nothing for Phase 4 |
| Alert delivery (§17.1: "Slack webhook or similar") | `adatta/capture/alert.py` writes one line to stderr and posts to `ALERT_WEBHOOK_URL` if set. **The secret is not set**, so a capture problem shows only as a failed Actions run. Serve and refit failures alert nowhere. | A delivery channel; serve failures routed to it |
| Freshness (§4.5) | Missed odds and lineup milestones alert from the capture tick (`detect_missed`). A stale refit alerts once a day. | "No new results for an active league in the expected window"; "next week's fixtures not loaded" |
| Score sanity (§4.5: continuous) | Checked during ingestion only | A continuous check over `match_result` |
| Schema drift (§4.5) | The adapters are the only code that knows the payload shape, but nothing counts unknown or missing keys | Response-shape checks per endpoint |
| Prediction drift (§4.5) | None | Week-over-week alerts on league aggregates |
| Score trends against the baseline (§16.6) | Judged only on pre-registered windows. Production has no live Phase 1a for the five bundles (C2 serves Phase 1a itself). | A running watch of production against Phase 1a on played matches |
| Confidence profile (§13.2) | *Corrected 2026-12-02: built in dashboard wave 1 (owner, 2026-11-27), not "none" as first drafted.* The six components plus Model, in one checklist on every fixture row and the match page, for the champion, C2, national and cup ties; no headline label | The champion's "Historical data strength" flagged only a side with 0 training matches, not the data-sufficiency threshold |
| Model operations view (§16.6, lean first version) | None | Champion status, score trends, the alert feed, quota |

## Rules for every item

1. **A watch decides nothing.** No monitor promotes, demotes, reverts or re-judges anything.
   A failure is raised to the owner (GATE_POLICY.md, owner choice 4). Verdicts stay with
   the pre-registered windows.
2. **No peeking at windows that haven't been read.** Monitors score only what is served
   (production, and Phase 1a as its floor). Shadows and challengers stay hidden until
   their window is read: P3-f, P3-j J, the cards shadow (O6), the warm twins (D75), and
   the D80 edge window from 7 Dec. Holdouts are never scored.
3. **No leakage.** Phase 1a's live forecasts for the watch are refitted as of each served
   projection's `as_of`, from data observable then (the temporal contract). They are never
   fitted on later results.
4. **0 API requests.** Everything reads stored rows and payloads.
5. **The repo is public.** Actions logs carry counts and metrics only. Alert detail that
   names matches or teams goes to the webhook and `capture_log`, as `alert.py` already does.
6. **No new paid service.** Monitors run inside the existing `capture.yml` and `serve.yml`
   jobs. Results go to `capture_log` (job `monitor_<name>`), so no migration is needed
   until the operations view needs one.
7. **Each monitor is verified two ways:**
   - **Fault injection:** it fires on a synthetic fault and stays silent on a clean copy
     (unit tests).
   - **Replay:** it runs over stored history (live since 9 Nov, plus dev weekly refits where
     relevant). Its alarm count is reported **before** the alert is switched on. A monitor
     that would alarm more than about once a month per league in the replay is raised
     rather than switched on.

## Items, in order

- [x] **P4-a Alert delivery.** Route `alert.send` to the channel chosen in D86 (1). Add it
      to `serve.yml` and `national_serve.yml`, so a failed refit, serve or gate step alerts
      with its run link. (A daily digest of open problems comes with P4-b's monitors.)
      `_alert_once` keeps repeats to one a day.
      **Done when:** a test alert from each workflow arrives; a deliberately failed
      `workflow_dispatch` serve run alerts with its link; logs show the summary line only.
      **Your step:** create the webhook and add it as the `ALERT_WEBHOOK_URL` repository
      secret. I cannot create accounts or integrations for you.
      **Built 2026-12-02:**
      - `adatta alert-run` (`adatta/cli.py`), with `failed_jobs`, `previous_conclusion` and
        `run_text` in `adatta/capture/alert.py`; the webhook body carries `text` (Slack)
        and `content` (Discord, 2,000 characters).
      - `serve.yml`: a last `alert` job that needs the six others and runs when any failed.
      - `national_serve.yml`: a last step on failure.
      - `capture.yml`: a last step on every tick that alerts only when the outcome changes
        (failed after a success, or recovered after a failure), so a broken 15-minute tick
        alerts once.
      - The step always exits 0, and the logs carry the first line only.
      - Tests: `tests/test_alert_run.py`.
      **Verified 2026-12-02:**
      - The secret was set.
      - A deliberately failed serve run (46840389243, impossible as_of, nothing refitted)
        alerted "serve: 1 job(s) failed: refit" with its link, and the owner confirmed it
        arrived.
      - The first capture tick on the new code logged "nothing to alert".

- [x] **P4-b Data-quality monitors (§4.5).** In the capture tick (cheap checks) and once a
      day (the rest):
      - **Freshness:** a captured league with a fixture finished more than N hours ago and
        no stored result (N from `result_available_after_hours`, plus a margin); a league
        whose next 7 days have fixtures upstream but not in `match`, read from the stored
        calendar payload.
      - **Score sanity:** goals ≥ 0; half-time ≤ normal time per side; extra time only when
        level after normal time; penalties only when level after extra time; a finished
        status has a result; no result on a match that is not finished; no change to a
        result after 72 h without a supersession row.
      - **Schema drift:** each adapter's parser records the set of keys it saw per
        endpoint. A key missing where it was always present, or a new top-level key, is
        counted and alerted once.
      **Done when:** each check fires on its injected fault and is silent on a clean
      fixture; the replay over stored history reports its count (a real past problem it
      finds is listed, not fixed silently).

      **Built 2026-12-02 (alerts off until the owner switches `MONITORS` on):**
      - Code:
        - `adatta/monitor/data_quality.py` (freshness and sanity);
        - `adatta/monitor/shapes.py` (payload shapes);
        - `adatta/monitor/replay.py`.
      - Commands:
        - `adatta monitor-shapes-build` writes `config/payload_shapes.json`, from 30 days of
          stored payloads, 3 per endpoint and day;
        - `adatta monitor-replay` writes `reports/monitors/replay.{json,md}`.
      - Run by the capture tick every 6 hours (`MONITOR_EVERY`). Each run is logged in
        `capture_log` (job `monitor`). With the repository variable `MONITORS=on`, each
        problem alerts once a day (`_alert_once`), which also acts as the daily digest.
        A monitor problem never fails the run.
      - Tests: `tests/test_monitors.py`. Each check fires on an injected fault and is silent
        on clean rows; the capture wiring is covered too.
      **Disclosed changes from the draft, made after seeing stored rows (before any alert):**
      - "Extra time only when level after normal time" is dropped. Second legs of two-legged
        ties (promotion play-offs, cup ties) go to extra time on a level aggregate: 321 of the
        324 hits on stored history were AET or PEN matches. It is replaced by "extra-time goals on a
        match whose status is FT".
      - "Shoot-out only when level" is replaced by "a shoot-out on a match whose status is
        not PEN", for the same reason.
      - PEN without a shoot-out score, and final matches with no score at all, are provider
        gaps, mostly early Coupe de France rounds: the stored payload has
        `"penalty": {"home": null, "away": null}`. They are counted, never alerted.
      - The calendar check also stands for "next week's fixtures not loaded", since the daily
        calendar loads them. No separate horizon check: international and winter breaks
        would make one fire falsely.
      - Freshness covers the 62 captured leagues; sanity covers every stored match.
      **Replay 2026-12-02** (`reports/monitors/replay.md`; capture from 2026-11-05, shape
      baseline before 2026-11-18):
      - **Late first results (> 6 h):** W45 260, W46 86, W47 51, W48 4. Every one is a
        league's first capture day loading its earlier results: 5 Nov for the bundles,
        25 Nov for the C2 leagues (all four W48 hits arrived 25 Nov 13:50). Since 26 Nov: 0.
        Overdue now: 0.
      - **Calendar gaps over 36 h:** none since 5 Nov; none stale now.
      - **Sanity, last 30 days (what would alert):** nothing.
      - **Sanity, all history (listed, not fixed):** negative 3, half-time above full time
        8, extra time on an FT match 5. All are provider values in backfilled seasons
        (for example Liga Portugal 2: normal time `None`-`-1`).
      - **Provider gaps:** all history noscore 249, nopens 29; last 30 days 20 and 5.
      - **Shapes:** 250 non-empty payloads checked after the 18 Nov cut, over 17
        endpoints: no drift.
      So on stored history the switched-on monitors would have alerted **0 times** since
      every league was captured, well under rule 7's limit.
      **Switched on 2026-12-02** (owner: "Commit and switch on"; `MONITORS=on`). First run:
      capture tick 09:07 UTC, `monitor_problems=0`, nothing sent.

- [x] **P4-c Prediction drift (§4.5).** After each Monday refit, per served league:
      - mean expected goals (home + away);
      - mean P(home), P(draw), P(away);
      - mean P(over 2.5),
      over that week's fixtures at the `initial` milestone, compared with the previous
      week's. The alert threshold is D86 (2). A cause recorded beforehand (a new season,
      a promotion, a config change named in `projection_run.config_hash`) mutes it, and
      the mute is logged. The fixture mix itself (a week of top-against-bottom matches)
      is handled by also comparing against each fixture's mean under the previous week's
      refit, so the alert measures the model moving, not the schedule.
      **Done when:** fault injection (a doubled home advantage, a dropped league term) fires;
      the replay over the live weeks and the dev weekly refits reports false alarms per
      league-season.

      **Built 2026-12-02 (alert off until the owner sets `MONITORS_DRIFT=on`):**
      - `adatta/monitor/drift.py`, run in the capture tick's monitor every 6 hours. It
        reads projections from the last 21 days and alerts on a new refit's shifts once.
      - It covers the 18 served leagues: the five bundles' ten, and the eight C2 top
        flights.
      - Tests in `tests/test_monitors.py`:
        - fault injection: a doubled home advantage (+8 points), and a dropped league term
          (implied goals about +40%), both fire;
        - silent cases: team news moving fixtures both ways, fewer than 5 shared fixtures,
          and a promotion or config change (muted with its cause).
      **Disclosed changes from the draft, made before any alert:**
      - **Expected goals.** No projection stores them, so they are implied from P(over 2.5)
        under a Poisson total. The 20% rule applies to that.
      - **Consecutive refits, not calendar weeks.** Monday refits and results-triggered
        refits alike.
      - **Same fixtures only.** The league mean over this week's own fixtures (the draft's
        first comparison) is dropped: it mixes the model's move with the fixture list. The
        alert reads only the fixtures projected under both refits, the earliest projection
        under each, with at least 5 shared fixtures.
      - **The mute rule.** A recorded cause is a change of model (a promotion) or of the
        model run's config hash. It is logged, not alerted.
      - **No dev replay.** Each dev fixture is forecast by one refit only, so the
        same-fixture comparison does not exist on dev. The replay covers every stored live
        refit since 9 Nov.
      **Replay 2026-12-02** (`reports/monitors/replay.md`):
      - Scope: 635 fixtures; 55 consecutive-refit pairs across 18 leagues, all with at
        least 5 shared fixtures.
      - 24 pairs muted: the champion's config hash changed on 16 Nov and 20 Nov, and has been
        stable since.
      - **0 flagged.**
      - Largest mean change: P(home) 1.7 points, P(draw) 0.9, P(away) 2.0; implied goals
        2.1%.
      - The thresholds (5 points, 20%) sit 2.5 times and 10 times above anything seen, so
        only a gross shift (the bug kind) alerts.

- [x] **P4-d Score trends: production against Phase 1a (§16.6; GATE_POLICY's floor).** For
      every played league match with a served projection, Phase 1a is refitted as of the
      same `as_of` and both are scored at each milestone. The scores are 1X2 log loss and
      RPS, plus O/U 2.5 log loss.
      Reported per league and bundle:
      - cumulative since serving started (9 Nov for the five bundles);
      - over the last 8 weeks;
      - each with the paired 95% interval.
      C2 serves Phase 1a, so its comparison is with the naive baseline (B_clim) instead.
      **Alert:** D86 (3). It is raised, never auto-reverted.
      **Done when:** a test reproduces the floor check's holdout number from stored
      predictions (−0.48% [−0.76%, −0.20%] on the five's holdout), so the watch is the same
      computation; the live table is produced; Phase 1a refits are checked for leakage
      (as-of training rows only).

      **Built 2026-12-02 (alert off until the owner sets `MONITORS_TREND=on`):**
      - Code: `adatta/monitor/trend.py`.
      - Command: `adatta monitor-trend` writes `reports/monitors/trend.{json,md}`
        (metrics only).
      - Run by the capture tick's monitor every 6 hours (about 10 s, 0 API requests).
      - Each played match is scored on production's last stored forecast before
        kickoff. The comparator is refitted as of that forecast's refit time with
        `c2_live.fit_as_of`.
      - The relative change is `harness.paired` divided by the comparator's mean, exactly
        `backtest.compare`'s arithmetic.
      **Same computation, checked:** `backtest.compare` on the stored holdout predictions
      (`backtest/reports/20261111T143819Z/predictions.parquet`, read-only, not re-judged)
      gives 1X2 log loss −0.4788% [−0.7591%, −0.1985%] and RPS −0.7532% [−1.1889%,
      −0.3176%] over 7,261 matches, the floor check's −0.48% [−0.76%, −0.20%]. A unit test
      checks that the watch's `rel` equals `backtest.compare` to 1e-12.
      **Leakage:** a test rewrites every result after the refit time. The Phase 1a fit
      (training hash and parameters) and the base rate are unchanged.
      **Disclosed changes from the draft, made before any alert:**
      - **The C2 comparator** is the league's 1X2 base rate (unweighted, over the same
        training window), standing in for "B_clim".
      - **Two groups, never pooled:** "five vs Phase 1a" and "C2 vs base rate".
      - **1X2 only.** O/U 2.5 log loss is not scored; the floor check is 1X2 log loss and
        RPS.
      - **Minimum sample.** An alert needs n ≥ 50 matches in the segment
        (`MIN_ALERT_N`). In the replay, the alert fired on 21 Nov (France, 6 matches)
        and 28 Nov (Turkey, 2 matches); a normal interval on that few means nothing.
        Smaller segments are shown, never alerted.
      **Replay 2026-12-02** (from the first scored match, 16 Nov):
      - 285 matches scored: 223 five, 62 C2; 0 cold start.
      - Cumulative:
        - five vs Phase 1a: 1X2 log loss −0.69% [−2.62%, +1.25%], RPS −1.09% [−4.03%,
          +1.85%], in line with the holdout's −0.48%;
        - C2 vs base rate: −4.67% [−11.69%, +2.34%].
      - Day by day since 16 Nov, under the n ≥ 50 rule: **0 alerts**. Without that
        rule there would have been 2, both the small-sample cases above.

- [x] **P4-e Confidence profile (§13.2).** Six named components for each projection,
      computed in the API from existing tables (no migration):
      - **Historical data strength:** each team's league matches in the training window;
        prior-dominated if under a threshold (the spec's "data-sufficiency threshold").
        The threshold is reported, not tuned.
      - **Source capability:** the capabilities that apply for the competition, season
        and date (`competition_source_capability`), with coverage ratios and the layers
        that fell back (principle 8).
      - **Lineup certainty:** confirmed, projected (P3-b), or none.
      - **Cross-league prior dependence:** for UEFA and international matches, whether
        Q_league is bridged or reputation-dominated; national and youth sides flagged as
        their own sparse process.
      - **Model stability:** days since the champion's promotion; whether the last refit
        passed its inference gates (R-hat, ESS, divergences) for this segment.
      - **Data freshness:** time since the last passing refit and the last capability
        audit.
      The headline label is D86 (4).
      **Done when:** every served projection has all six components (or an explicit
      "not applicable"); tests cover a C2 match, a UEFA match, a national match and a
      projected-lineup match; it shows on the match page.

      **Done 2026-12-02, mostly already built.**
      - The checklist (`adatta/api/views.py` `confidence`, `CHECKLIST`; C2 in `api/c2.py`,
        national in `api/national.py`) has shipped since dashboard wave 1 on 27 Nov, with
        the six components and no headline label (D86 (4)).
      - One gap closed: the champion's "Historical data strength" now applies §13.2's
        data-sufficiency threshold, the harness's cold-start rule
        (`min_warmup_matches` = 10, as C2 already did). A side with 1 to 9 training
        matches is "Prior-dominated" (limited); 0 matches is still "Cold start".
      - Test: `tests/test_dashboard_api.py::test_a_team_under_the_warmup_threshold_is_prior_dominated`.
      - Live API (2026-12-02): 397 upcoming fixtures. 367 league fixtures are "ok"; the
        30 cold starts are FA Cup and Copa del Rey ties against sides outside the bundles,
        unchanged. The threshold changes nothing today and matters at season starts and
        for promoted sides.
      **Disclosed against the draft's done-when:**
      - The draft's four test cases are covered by the existing suites:
        - C2: `test_c2_projection`;
        - national: `test_national_serve`;
        - the champion and cup ties: `test_dashboard_api`.
      - **No UEFA test:** no UEFA match is served (C1 closed, D45), so there is no UEFA
        forecast to profile.
      - **No projected-lineup test:** lineups are not in any served model (D40, D44), so
        "Lineup certainty" reads "not modelled" for every forecast, as it should.

- [x] **P4-f Model operations view (§16.6, lean first version).** A dashboard page with:
      - champion status per bundle and league (model, since when, last refit, gate state);
      - P4-d's score trends;
      - the alert feed (open, then resolved) from `capture_log`;
      - API quota per day against the ~70% upgrade trigger.
      **Done when:** the page renders from live data in light and dark at phone width; the
      quota numbers match `capture_log`'s totals.

      **Done 2026-12-02:**
      - `GET /api/ops` (`adatta/api/ops.py`, schemas `Ops*`) and the page `/ops`
        (`web/app/ops/page.tsx`, linked "Ops" in the top bar). Read-only; 0 API requests.
      - **Champions:** the five bundles (Phase 1b), the eight C2 leagues (Phase 1a), national
        teams and the half split. Each shows its model, champion date, and latest live refit
        (as of, age, gates).
      - **Score trends:** P4-d's table with competition names, cumulative or last 8 weeks.
        Segments under 50 matches are dimmed ("too few to alert"). Recomputed at most once an
        hour per process (about 10 s).
      - **Alert feed:** 14 days of alert rows, missed milestones and job errors from
        `capture_log`, newest first, plus the latest monitor run's open problems.
      - **Quota:** capture's API-Football requests per UTC day for 14 days, against the
        7,500 limit, with the 70% upgrade trigger marked. Manual backfills are not counted
        (they are not in `capture_log`), and the page says so.
      **Checked 2026-12-02:**
      - Tests: `tests/test_ops_view.py`.
      - Live: 15/15 served refits passing, 0 open problems, five vs Phase 1a −0.69%, quota
        today 6% (14-day peak 32%), 36 feed entries (mostly short Open-Meteo errors).
      - Browser: desktop, and phone width (375 px) with no page scroll; tables scroll
        inside their panels.
      **Not done:** no light theme; the dashboard is dark-only throughout, as the other
      pages are.

Order: P4-a first, since without it no monitor reaches anyone. Then P4-b, P4-c and P4-d
(each small and independent), then P4-e, then P4-f, which shows them all.

- [x] **P4-g A headline confidence label, backtested first (§13.2; D156, drafted 2026-12-22 before
      building; approved 2026-12-22: "others are fine", the recommended choice in each).** Owner, 2026-12-22: "proceed with all 3". D86 (4) chose no label because §13.2
      wants any label decomposable and backtested, and none was. This is that backtest, stated
      before any label is computed.

      **The label.** Three levels, Standard / Reduced / Limited, from the components a backtest can
      rebuild as of each forecast: historical data strength (each side's prior matches against
      the data-sufficiency threshold; cold start), source capability (the season's audited flags
      for the layers the model uses) and data freshness (kickoff minus the refit's as-of). The
      label is the weakest of them, and it names the component that set it, so it is decomposable
      by construction. Lineup certainty, cross-league prior and model stability have no
      past-forecast record; they stay as components beside the label, and the label says it
      leaves them out.

      **What "works" means.** A forecast's own entropy is the log loss it expects; the excess
      (observed log loss minus expected) is about 0 for a trustworthy forecast and above 0 for an
      overconfident one. A useful label sorts forecasts by that excess.

      **Acceptance, on dev only** (walk-forward predictions of 2019-2023: the five bundles and the
      Phase 1a leagues' dev runs; the holdout seasons 2024-2025 are never read):
      1. **Standard is trustworthy:** 1X2 ECE within its noise floor (D141's form, 5% over three
         outcomes) and the mean excess's 95% interval (clustered by match day) reaching 0.
      2. **The order holds:** mean excess Limited ≥ Reduced ≥ Standard on the point estimate, and
         Limited − Standard credibly above 0.
      3. **Each level is used:** at least 2% of forecasts in each, else that level is dropped.
      4. **No look-ahead:** every component as of the forecast's as-of (a test plants a later
         audit and a later match and moves no label).
      Thresholds (for example how old a refit is "stale") are written in the gate file before
      the backtest is scored, from the existing components' statuses, never tuned on its result.
      A fail: no label, the components only, as today.

      **Then:** shown on fixture rows and the match page with its reason, plus §16.2's
      confidence-tier filter; a live check (register O51) read once after 2027-07-01 on the
      season's settled forecasts, the same checks; a fail there takes the label down.

      **Cost:** 0 API requests, no money, no migration; about a day to build; one local backtest
      read of stored predictions (minutes, no refits).

      **Built 2026-12-22, not run** (register O51): gate `config/confidence_label_gate.yml`
      (thresholds written before any label was computed), check `adatta/eval/confidence_label.py`
      (`dev`, read once), tests `tests/test_confidence_label.py`. Sources: the five bundles'
      production dev run (storage) and the eight Phase 1a families' dev-bar runs (136,652
      forecasts, local). How the past components are rebuilt, each as of the forecast's refit:
      history from the sides' training matches (under 10: Reduced); freshness from kickoff
      minus refit (over 9 days: Limited); capability from the league's xG matches in the
      training window, for the five only. Phase 1a uses results alone, so xG says nothing
      about its forecasts and is left out (a past audit row does not exist either). Lineup,
      cross-league and stability have no past record and stay beside the label. Check 2's gap
      takes one interval clustered by kickoff date (both levels of a date move together).

      **Dev read 2026-12-22, once: FAIL in both scopes, so no headline label is shown**; the
      components stay as they are, and the live check is not run.
      - *Five bundles* (19,254 forecasts): 83% are Reduced, because the league had no xG match in
        the refit's training window, and they score no worse than Standard (Reduced minus
        Standard +0.014 [-0.002, +0.029] in excess log loss): check 2 fails. Standard itself is
        calibrated (check 1 passes).
      - *Phase 1a* (136,652): thin history does mark worse forecasts (Reduced minus Standard
        +0.042 [+0.027, +0.057]), but Standard misses check 1 narrowly: home and away ECE 0.0062
        and 0.0065 against floors of 0.0049 and 0.0046, excess -0.003 [-0.005, -0.001], a slight
        under-confidence that so large a sample can see.
      - Freshness never fired (weekly refits), so Limited was never used.
      Nothing is tuned on it. A new label would be a new test with new thresholds.

      **Owner choices (D156):**
      1. **Form.** (a) The weakest component, three levels **(recommended)**; (b) a score fitted on
         the components to predict the excess: finer, but less plain and it needs its own
         held-out check.
      2. **Scope.** (a) The five bundles and the Phase 1a leagues **(recommended)**; (b) the five
         only (one model, simpler, and the Phase 1a leagues get no label).
      3. **Shown.** (a) After the dev backtest passes, the live check able to take it down
         **(recommended)**; (b) only after the live check, in July 2027.

## Owner choices (D86, approved 2026-12-02: (a) in each)

1. **Alert channel.**
   - (a) A Discord or Slack incoming webhook: free; you create it and add the secret
     **(recommended)**.
   - (b) GitHub's failed-run emails only: no new integration, but serve-side problems only
     show as failed runs and there is no digest.
   - (c) ntfy push to your phone: free, but a public topic is readable by anyone who
     guesses its name, so only counts would go there.
2. **Prediction-drift threshold.**
   - (a) The spec's example: 20% week over week in league mean expected goals, plus
     5 percentage points in a mean 1X2 probability, with the replay's false-alarm count
     reported before switching on **(recommended)**.
   - (b) Thresholds set from the replay to about one false alarm per league per season.
3. **Score-trend alert (P4-d).**
   - (a) Alert only when production is **provably** worse than Phase 1a in a league or
     bundle: the cumulative paired interval lies entirely above 0 on 1X2 log loss or RPS
     **(recommended)**. This is the floor check's form, read continuously as a watch.
   - (b) Also a warning when the 8-week point estimate is worse, which will fire often
     on small samples.
4. **Confidence headline label.**
   - (a) None: the six components only. The spec requires any label to be decomposable
     and backtested, and none is yet **(recommended)**.
   - (b) A derived label now, with its backtest as a later item.
