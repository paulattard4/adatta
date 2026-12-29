# Dashboard, wave 1: fixture browser and match projection view

Spec §16.2 (fixture and competition browser) and §16.3 (match projection dashboard), with
the stack of §17.1: a read-only FastAPI service over Postgres and the stored refit draws, and
a Next.js frontend. Owner decisions 2026-11-11: it runs **locally only** for now (no hosting
cost, no sign-in; deploying behind Supabase or Clerk auth is a later step, priced first), and
the frontend is **Next.js per the spec** (Node 22 LTS, the official nodejs.org build).

## What the first version can show, and what it says is not there yet

Shown from data that exists today: the champion's milestone projections (1X2, OU 1.5/2.5/3.5,
BTTS, each with its 90% interval), the correct-score matrix and the log-rate decomposition from
the same stored refit, kickoff, venue, latest weather forecast, referee, competition capability
flags, refit freshness and inference diagnostics.

Not yet available, shown as an explicit "not available" panel with the reason, never filled
with placeholders (principle 8): squad and lineup panel and player projections (lineup layer,
Phase 3), half-split toggle (§8.2, deferred), knockout panel (regular season only), edge strip
(§16.4 edge analytics, wave 2), override entry point (§16.4 override interface, built with the
§8.5 override mechanisms), a derived headline confidence label and the confidence-tier filter
(§13.2 requires the combining formula to be backtested first), the "has edge" filter.

## Acceptance test (stated 2026-11-11, before building)

1. **Coherent with what was published (§11.2).** For every match, the API's correct-score
   matrix comes from the refit named in the latest milestone's `projection_run`; the 1X2,
   OU and BTTS probabilities read off that matrix's draws equal the stored `market_projection`
   rows to 1e-9; the matrix is renormalised (sums to one) and the mass clipped by the
   truncation is reported. A recomputation that does not reproduce the published rows is
   not shown. Unit-tested on a synthetic world.
2. **Decomposition is exact (§13.1).** The waterfall terms (league baseline, home advantage
   (league + team), attack incl. form, minus opponent defence) reproduce `rates_from_draws`
   per draw to 1e-9, and their posterior means sum to the posterior mean of log lambda.
   Unit-tested, including an unseen (cold-start) team, which is labelled as such.
3. **Uncertainty is never dropped (§16.1).** Every probability the API returns carries its
   interval (schema-enforced), and every view that renders a probability renders its interval.
4. **Confidence as named components (§13.2).** Each fixture carries the six components
   (historical data strength, source capability, lineup certainty, cross-league prior
   dependence, model stability, data freshness), each with its value and a plain status;
   components the model does not have yet say so. No collapsed score.
5. **Browser (§16.2).** Fixtures grouped by competition; each competition header shows its
   capability badge and refit freshness (tier, refit as_of, age); each fixture shows teams,
   kickoff in the viewer's local time, the 1X2 headline with intervals and the confidence
   components; filters by competition, date range and team level.
6. **Match view (§16.3), in the spec's order:** header strip, confidence components, headline
   markets with intervals and the milestone history, correct-score heatmap, decomposition
   waterfall, then the not-available panels. Numbers in monospace, dark instrument-panel
   styling.
7. **Read-only, local, no odds.** The API opens read-only transactions, binds to 127.0.0.1,
   and never reads odds tables (test). Tests use synthetic data only; no match data in git.
8. **Fast enough on live data.** Against Neon with the current 128 fixtures: fixture list
   under 1 s, match view under 2 s once the refit's draws are cached in the process.
9. **Checks pass:** ruff, mypy, pytest; `npm run lint`, `tsc --noEmit` and `npm run build`.

## Tasks
- [x] `adatta/api/`: read-only FastAPI app (`/api/fixtures`, `/api/matches/{id}`), draws
      cache per model_run, decomposition, confidence components;
      `tests/test_dashboard_api.py` (8 tests: items 1–4, 7).
- [x] `web/`: Next.js 15 app, browser and match views (items 3, 5, 6); `npm run lint`,
      `tsc --noEmit` and `npm run build` pass.
- [x] Live check against Neon (item 8) and a walk through both views in the browser.
      **Pass, 2026-11-12.** All 132 projected fixtures (10 competitions): every match view
      recomputes the published initial milestone, max difference 2.2e-16. Fixture list
      0.67 s warm (4.4 s on a cold process, loading five refits from R2); match view median
      0.69 s, max 1.03 s. Both views checked at desktop and phone width (no sideways scroll).

## Running it (local only)

```bash
uv run python -m adatta.api                 # API on 127.0.0.1:8000 (reads .env)
```

```bash
PATH="$HOME/.local/node22/bin:$PATH" npm --prefix web run dev   # UI on 127.0.0.1:3000
```

Node 22 LTS lives in `~/.local/node22` (the official nodejs.org build, checksum verified):
Homebrew has no bottle for this macOS and was compiling OpenSSL and Node from source.

## Notes from the build
- **Capability audit for the current season: run 2026-11-12.** No `competition_source_capability`
  rows existed for any 2026/27 bundle season, so every fixture showed "capabilities not
  audited" and "xG unknown". `adatta audit --league L --season 2026` for the 10 leagues (40
  sampled finished fixtures each, seed 20261105; 40 requests, details already in the raw store),
  reports `reports/capability_audit/20261112T0546*`–`T0548*`. Same pattern as 2025/26: xG
  available in 8 leagues, partial in Ligue 2 (22.5%) and Segunda (87.5%); the four player-prop
  capabilities stay unknown, as in every season. **Effect on the model:** `harness.load_xg`
  admits xG only where `has_xg` is available or partial, so the refits up to 2026-11-09 fitted
  2026/27 matches on goals only (graceful fallback, principle 8). The next scheduled weekly
  refit (Monday 2026-11-16) includes 2026/27 xG. Re-audit each new season before its first refit.
- `npm audit`: the PostCSS advisory inside Next 15 is closed with an override to PostCSS
  8.5.32; six moderate advisories remain in the ESLint toolchain (minimatch ReDoS), dev-only
  and fixed only by major upgrades.
- The decomposition leaves out the form term because the champion has none (no zero rows).
- CI: `ci.yml` has a `web` job (Node 22: `npm ci`, `npm audit --audit-level=high`, lint, build,
  typecheck), added 2026-11-12.

## Played view: forecasts against results (requested 2026-11-12)

Live forecasting began 2026-11-11, so the first forecast matches are played from
2026-11-21. The view shows only forecasts actually published before kickoff: no
reconstruction (the owner chose to wait for real results over a retrospective backtest).

Acceptance test (stated 2026-11-12, before building):
1. **Only real pre-kickoff forecasts.** A match appears when it is finished with a 90'
   result and has a projection whose run was generated before the match's kickoff; the
   forecast shown is the latest such milestone (initial, T-7d, T-24h, T-60m, close). A
   projection generated at or after kickoff is never used. Unit-tested, including a
   post-kickoff run that must be ignored.
2. **The stored numbers.** Probabilities and intervals are the `market_projection` rows of
   that milestone, unchanged (1X2, OU 2.5, BTTS).
3. **Scored like the backtest.** Per match: 1X2 log loss, RPS and Brier, OU 2.5 and BTTS
   log loss, computed with `adatta.eval.metrics` (the backtest's functions); tested against
   hand-computed values.
4. **Summary with its uncertainty.** Overall and per competition: the number of matches and
   each mean score with a 95% interval, and a note that a few dozen matches say little.
   A uniform 1X2 forecast (log loss ln 3) is shown as the only fixed yardstick: no odds
   (principle 1; market comparison is the wave 2 edge view).
5. **Filters and links.** Competition and date range; each row links to its match view.
6. **Empty state** says forecasts began 2026-11-11 and when the first results are due.
7. Read-only and no odds (the existing AST test covers the new code); ruff, mypy, pytest,
   lint, typecheck and build pass.

- [x] Played view built 2026-11-12: `GET /api/played` (`views.played`), page `/played`
      (nav: Fixtures · Played). **Pass on synthetic data** (`tests/test_played_view.py`,
      4 tests: items 1–3 and the endpoint, incl. a post-kickoff run with a better-looking
      forecast that must be ignored, and played-but-never-forecast matches left out);
      checked in the browser on a six-match synthetic world at desktop and phone width (no
      sideways scroll). Live it shows the empty state (forecasting began 2026-11-11,
      0 forecast matches played). **To confirm after 21 November:** the first real rows
      match their match views and the stored projections.

## Fair odds (requested 2026-11-14)

The model's own price beside each probability: decimal odds of 1/p, with no margin. Derived
from the published probabilities in the browser; no bookmaker odds are read (principle 1;
market comparison stays with the wave 2 edge view).

Acceptance test (stated 2026-11-14, before building):
1. **Exact transform of what is shown.** Fair odds are 1/p of the posterior-mean probability,
   and their 90% interval is 1/hi to 1/lo of the probability's interval (1/p is monotone, so
   it maps the interval exactly). Decimal, two places; a bound with p below 0.001 shows as
   ">1000". Not the posterior mean of 1/p, which is larger and not the break-even price.
2. **Where.** Every probability cell in the fixture browser (1X2 headline) and the match view
   markets (1X2, OU, BTTS). The milestone history and correct-score heatmap stay as
   probabilities.
3. **Senior only (principle 10).** Shown only when the fixture's team level is `senior`; the
   match header carries `team_level` for this. Other levels show probabilities only until
   reviewed.
4. **Read-only and no odds** (the AST test still passes); ruff, mypy, pytest, lint,
   typecheck and build pass; checked in the browser at desktop and phone width.

- [x] Built 2026-11-14: `fairOdds`/`oddsInterval`/`showsOdds` in `web/lib/format.ts`,
      `ProbCell odds`, `Header.team_level` (asserted in `test_dashboard_api.py`). Checked live:
      fixture list and match view (1X2, OU 1.5/2.5/3.5, BTTS) at desktop and phone width, no
      sideways scroll; 68.7% shows @1.46. ruff, mypy, API tests, lint and typecheck pass;
      `npm run build` not run while the dev server was up (CI runs it). Only senior fixtures
      exist today, so the youth path (no odds) is untested in the browser.

## Competition tier beside league names (requested 2026-11-14)

Every league name in the dashboard carries its tier from `competition.tier`
(config/competitions.yml): "tier 1", "tier 2", "cup" or "national teams" (`tierLabel` in
`web/lib/format.ts`). The API adds `tier` to `CompetitionGroup` and `ScoreSummary`, and
`competition_tier` to the match `Header` and `PlayedMatch` (asserted in
`test_dashboard_api.py` and `test_played_view.py`). Shown as a small chip in the fixture
headers, the match header and the played view, and in brackets in the competition filters.
Checked live on all three pages.
Competition lists (fixture sections, both filters, the played summary) are ordered by
country, then tier 1 before tier 2 (then cups, then national teams), by
`views.competition_order` (tested).

## In play: live matches with their pre-match projection (requested 2026-11-14)

Owner decision 2026-11-14: option 1 only. In-play **recalculation** stays out of scope (spec
§1.1, §12.2, §20.1); this shows the live score beside the last projection published before
kickoff, labelled as such. No new model output.

Design: `ApiFootballClient.live_fixtures` reads `/fixtures?live=<bundle league ids>` (one
request covers every live match) through the quota planner (live budget). It is a display
feed only: nothing is normalised from it, so no raw payload is kept and the dashboard API
stays read-only (principle 4 covers payloads that build tables). `adatta/api/live.py`
caches it for 60 s, calls the provider only when a bundle match kicked off in the last
4 hours or kicks off within 5 minutes, and stops at 500 dashboard requests per UTC day
(under 7% of the 7,500 quota). Pre-match fair odds are hidden for live matches: a stale
pre-kickoff price must not look like an in-play price.

Acceptance test (stated 2026-11-14, before building):
1. **Pre-match only.** A live match shows the latest milestone generated before kickoff
   (the played view's rule and function), never a run generated at or after kickoff; the
   label says it is the pre-match projection and not updated in play.
2. **Live state from the feed.** Score, status (1H, HT, 2H, ET, P, ...) and minute come from
   the provider's live response, matched on the fixture id; matches not in the feed are not
   shown as live. Parsing lives in the adapter (principle 3). Unit-tested on a synthetic
   payload.
3. **Quota-bounded.** At most one provider request per 60 s however many viewers poll; no
   request when no bundle match is in the live window; none after the daily cap; every
   request goes through `QuotaPlanner.acquire(live=True)`. Unit-tested with a fake clock.
4. **Degrades, never invents.** A failed or capped feed returns the last good state with
   its time and a note, or an empty list with the reason; the page says so.
5. **Shown** in an "In play" section at the top of the fixture browser (refreshing every
   60 s) and in the match header; no fair odds while live. Checked in the browser.
6. Read-only and no odds (existing tests); ruff, mypy, pytest, lint and typecheck pass.

- [x] Built 2026-11-14: `ApiFootballClient.live_fixtures` + `parse_live`, `adatta/api/live.py`
      (`LiveFeed`), `views.live`, `GET /api/live`, `web/components/Live.tsx`, match header
      live state. **Pass:** `tests/test_live_view.py` (7 tests: items 1-4 and the endpoint);
      full suite, ruff, mypy, lint and typecheck pass. Checked live on 2026-11-14 against a
      real Segunda Division match (Valladolid v Castellón, HT 0-0) on the fixture browser and
      the match view, desktop and phone width (no sideways scroll); fair odds hidden while live.
      Found while checking: the provider rejects `live=<one id>` (only `all` or `id-id...`),
      reporting it in a 200 body, so the feed asks for `all` and filters to the bundle
      leagues, and a body `errors` field now raises (`ProviderError`) instead of reading as
      "nothing in play".
- [x] 2026-11-27 (owner: no live updates for the new leagues): `views.live` had kept the
      bundle scope after the fixture and played views gained every served competition.
      It now takes the played view's scope: the bundles and their cups, the C2 top flights
      (baseline point forecasts shown without an interval, D54) and the national
      competitions at every team level (D60). Still one `live=all` request a minute for
      all of them. **Pass:** `tests/test_live_view.py` (9 tests; the new one fails without
      the change). Checked live: 7 matches in play, 4 of them C2 top flights.

### Follow-up: provider errors on the main fetch path
The same 200-with-`errors` body on `ApiFootballClient.fetch` (capture, backfill, audit) would
read as an empty answer: detail backfill would record every fixture in the batch as "not
returned", a fake gap.
- **Acceptance:** (1) a body with a non-empty `errors` field raises `ProviderError` from
  `fetch`, stores no raw payload and no index row, and the quota still syncs from the header;
  (2) a request-limit error (`requests` / `rateLimit` keys) raises `ProviderQuotaExceeded`, a
  `QuotaExceeded`, so backfill stops as on its own budget and capture reports it as quota;
  (3) in backfill, a detail batch answered with an error records no `match_detail` rows and
  the season job is `failed` with the provider's message, retried next run; (4) an empty
  `errors` (`[]` or `{}`) is a normal answer.
- **Built, passes (1–4):** `check_errors` in the adapter, shared by `fetch` and the live feed;
  the message names the endpoint and parameter names only (no ids, since capture errors reach
  CI logs and email). Tests: `test_backfill.py` (error body is not a gap; request limit stops
  like the quota), `test_live_view.py` (fetch raises, keeps nothing, syncs quota).

## Played matches: side markets and the result on the match page (requested 2026-11-14)
Owner: "show props for played matches too". The Played rows show 1X2 only, although the
API already carries the pre-kickoff Over/Under 2.5 and BTTS projections; a finished match's
page still shows a countdown and no result.

Design: on each Played row, one cell per side market showing the selection that came in
(Over or Under 2.5; BTTS Yes or No) with the probability the forecast gave it and its 90%
interval, and that market's log loss in the tooltip. The match page header shows the
90-minute score of a finished match in place of the countdown, and the markets mark the
selections that came in. Scores are 90-minute (the model's target), from the current
`match_result` row; nothing is recalculated.

Acceptance (stated 2026-11-14, before building):
1. API: `/api/matches/{id}` carries `result` (home and away 90-minute goals) for a finished
   match with a current result, and `null` otherwise (scheduled, in play, or a finished
   match without a result row); a superseded result is never used.
2. Played rows show the side-market cells: under 2.5 for a 0–1, BTTS Yes for a 2–2, the
   probability equal to the API's (1 − p for Under/No, interval flipped); a match whose
   forecast lacks the market shows "—".
3. A finished match's page shows "FT h–a" instead of the countdown, and exactly one
   selection per market is marked as came in, matching the score.
4. Phone width (375 px): no sideways scroll on the Played page or the match page.
- **Built, passes (1–4):** `Header.result` from the current `match_result` row of a
  finished match (tests in `test_played_view.py`: shown, corrected result replaces it, none
  while in play, before kickoff or without a row). Played rows add "Goals 2.5" and "Both
  score" cells; checked on the three Segunda matches of 13–14 Nov against the API (Under 2.5
  = 1 − P(over), BTTS No = 1 − P(yes)). Match 3960 (0–1) shows "FT 0–1" and exactly one
  selection per market outlined (Away, Under 1.5/2.5/3.5, BTTS No). 375 px: no sideways
  scroll on either page.

### Follow-up: fair odds on played matches (requested 2026-11-14)
The owner meant fair odds for played matches (the side markets stay).
- **Acceptance:** (1) `/api/played` rows carry `team_level`; (2) on a senior match every
  probability cell of a Played row (Home, Draw, Away, Goals 2.5, Both score) shows fair
  decimal odds 1/p of the probability shown (for Under/No that is 1/(1 − p)), with the
  interval in the tooltip, as on the fixtures page; (3) youth matches show none
  (principle 10); (4) 375 px: no sideways scroll.
- **Built, passes (1–4):** `PlayedMatch.team_level`; every cell passes `showsOdds(team_level)`,
  the same senior-only rule as the fixtures and match pages. On the three Segunda matches
  all 15 prices equal 1/p from the API (e.g. Valladolid–Castellón 3.80 / 3.91 / 2.08, Under
  2.5 2.08, BTTS No 2.18). 375 px: no sideways scroll.

## Fair odds everywhere a probability is shown; spacing pass (requested 2026-11-14)
Owner: show fair odds wherever the dashboard shows a probability, and make spacing and
borders consistent. Audit before building: odds were missing from the In play rows, the
match page markets while live (hidden on purpose earlier, now the owner's call: every price
there is labelled pre-match), the milestone history, the correct-score heatmap and the
Played row's "p" figure. Spacing: the probability bar's track was the same colour as the
market boxes (invisible), the match page's came-in outline sat outside its cell, last rows
kept a bottom border in some tables and not others, and list rows used different padding.

Acceptance (stated 2026-11-14, before building):
1. Every probability shown for a senior match has its fair odds 1/p beside it or one toggle
   away: fixtures rows, In play rows (`/api/live` rows carry `team_level`), match page markets
   (also while live, labelled pre-match), milestone history, correct-score heatmap (a
   % / odds switch; "Any side above" line too), Played rows including the "p" figure.
2. Youth: no odds anywhere (one rule, `showsOdds`).
3. Spacing: list rows (fixtures, in play, played) share padding and gaps, and their headers
   line up with the cell content; no table or list ends on a bottom border inside its panel;
   came-in and hit marks are drawn inside their cell without shifting it; the probability
   bar track is visible on both panel backgrounds.
4. 375 px: no sideways scroll on any page (the heatmap and score tables scroll inside their
   own box, as before).
- **Built, passes (1–4):** odds added to In play rows (`LiveMatch.team_level`, test in
  `test_live_view.py`), match page markets while live (heading says pre-match), milestone
  history, the heatmap (% / Fair odds switch; tooltips carry both; "Any side above" line) and
  the Played "p" figure; all through `showsOdds`. Spacing: one row padding, column gap and
  marked-cell padding (CSS variables); headers line up with cell content; no trailing border
  in any list or table; came-in / hit marks are borders on every cell (transparent when
  unmarked), so nothing shifts; bar track visible on both backgrounds; three-way markets span
  two columns so their odds ranges fit; Played cells all labelled so values line up. Widths:
  rows that need more room than the window now stack (fixtures and in play below 960 px,
  played below 1040 px) — before this, 761–960 px windows scrolled sideways on the fixtures
  and match pages. Checked at 375, 800, 960, 1024 and 1280 px on the fixtures, played and
  three match pages (scheduled, live, finished): page width equals window width and no cell
  overflows.

## Squad and availability panel (requested 2026-11-20)

Owner: "Squad panel first". The match page's "Squad and lineup" entry is still in the
not-available list, although the capture has been storing the injury feed daily since
2026-11-05 (`player_status_snapshot`) and announced lineups from 75 minutes before kickoff
(`lineup_snapshot`). This shows that captured data as it stood, with when it was seen. No
model output: P3-b's selection model and P3-e's scorer forecasts are not served (P3-e (f)).

Acceptance (stated 2026-11-20, before building):
1. **Availability as of the match.** For each side, the status spells of this match valid at
   t = min(now, kickoff): observed by t, not superseded by t, and not closed by t. Shown with
   the player's name, "Out" (missing) or "Doubtful" (questionable), the reason, and since
   when (the spell's start). A spell first seen after kickoff never shows; a spell the feed
   cleared before t never shows. Unit-tested on a synthetic world, including both.
2. **When the feed was checked.** The time of the last successful status capture of the
   competition at or before t. Without one the panel says availability isn't captured for
   this competition, so an empty list never reads as "no absences".
3. **Lineups as announced.** Each side's `lineup_snapshot` observed by now: formation, coach,
   starters and bench (number, name, position), with when it was first seen. Before one
   exists: "not announced yet" with the polling start (75 minutes before kickoff) for a match
   ahead, "not captured" for a match that has started.
4. **Senior only (principle 10).** For any other team level the panel lists no players and
   says why.
5. The "Squad and lineup" entry leaves the not-available list. "Player projections" stays,
   with its reason updated: P3-d failed (D40) and P3-e's scorer forecasts are not shown before
   their live verdict.
6. Read-only and no odds (the AST test still passes); ruff, mypy, pytest, lint and typecheck
   pass; checked in the browser on a match with a lineup and one with absences, at desktop and
   phone width (no sideways scroll).
- [x] **Built 2026-11-20, passes (1–6):** `views.squad` and `MatchView.squad` (schemas
      `Squad`, `TeamSquad`, `Lineup`, `Absence`, `SquadPlayer`), `web/components/Squad.tsx`,
      a "Squad and availability" panel after the decomposition. `tests/test_squad_view.py`
      (6 tests): spells as of min(now, kickoff), including one cleared before and one first
      seen after kickoff; no capture is not "no absences"; lineups not shown before they were
      seen; a started match without one says not captured; youth levels list no players; the
      not-available list. `test_dashboard_api.py` now asserts the panel in place of the old
      entry. Checked live: Bayern München v 1. FC Köln (5 absences a side, feed checked
      03:37 UTC, lineup not announced yet) and Albacete v Celta de Vigo II on 16 Nov (both
      lineups, first seen 23 minutes before kickoff), at desktop and phone width: no sideways
      scroll, the two sides stack on a phone.

## Forecast freshness (requested 2026-11-20)

Owner: "data freshness is over 1 week now". The match pages for the 21-22 Nov fixtures
showed "refit 11.3 d old, stale": their latest forecast (T-7d, written 15 Nov) came from the
9 Nov refit, while the 16 Nov refit had passed a day later. Forecasts are only written at the
milestones, so they kept the old refit until T-24h. The fixture list meanwhile said "4.3 d
old" for the same forecasts: it reported the newest refit, not the one behind the
probabilities on the row. Owner chose both fixes ("proceed"), the second as D41.

Acceptance, display (stated 2026-11-20, before building):
1. **The age shown is the age of what is shown.** A fixture row's data freshness component
   reports the refit behind the forecast on that row (the latest milestone's projection run),
   as the match page already does. A fixture with no forecast yet reports the serving refit.
   The competition header keeps the serving refit (that competition's current refit).
2. **A newer refit is named.** When the bundle's serving refit is newer than the one behind
   the forecast, the component says so and gives its date, on the row and the match page.
3. Tested on a synthetic world: a forecast from an older refit with a newer one serving.

Acceptance, refit milestone (D41, stated 2026-11-20, before building):
1. **When.** In a capture tick, a fixture gets a refit milestone when it already has a
   forecast, no other milestone is due for it in that tick, and its bundle's latest passing
   refit (as_of at or before now) is newer than every refit its forecasts came from.
2. **What.** The same projection as any milestone (same function, same markets and
   intervals), labelled `refit MM-DD HHh` from that refit's as_of, written once per fixture
   and refit (idempotent like the others). Timed milestones and their windows are unchanged.
3. **Order.** Milestones are ordered by when they were published, everywhere: the fixture
   headline, the match page's latest milestone and history, the in-play and played views
   (the latest published before kickoff). A refit milestone between T-7d and T-24h sorts
   between them.
4. **No leakage.** A refit with as_of after now is never used (as now); a refit milestone
   written at or after kickoff is never shown or scored (the existing played-view rule).
5. Tested on a synthetic world: T-7d from refit A, then refit B passes: the next tick writes
   one refit milestone from B, the tick after writes nothing; when T-24h opens it uses B and
   no refit milestone is added; the headline, match page and played view pick the latest
   published.
6. Read-only API and no odds (existing tests); ruff, mypy, pytest, lint, typecheck pass;
   checked live on a 21-22 Nov fixture.
- [x] **Built 2026-11-20, passes (display 1-3; refit milestone 1-5; 6 once pushed):**
      `serve.refit_label`, `_refits_used` and the D41 rule in `run_projection`;
      `views._published_order` (fixture headline, match page, in-play and played views order
      by publication), `_run_behind` (a row's freshness from the refit behind its forecast),
      and the "newer refit" detail. `tests/test_refit_milestone.py` (4 tests): one refit
      milestone per newer refit, none for a fixture already projected from it or when T-24h
      opens; none from a failed or future refit; match page, headline and played view take
      the latest published; row and page freshness name the newer refit until the tick, then
      not. Checked on live data before the push: of 223 fixtures on the list, 168 show
      forecasts 10-11 days old with the 16 Nov refit named (the list said 4.3 days for all of
      them before); match 108 page and row agree. The first capture tick after the push writes
      the refit milestones.

## Projected lineups (requested 2026-11-20)

Owner: "yes simple first then proceed with using injury feed". Before the lineup is
announced, show each upcoming fixture's projected XI, bench and minutes from P3-b, which
passed on dev (docs/PHASE3_TASKS.md) but is not served. P3-b does not use the injury feed:
status cannot be reconstructed for past seasons (D39). So this first version shows the feed
next to the projection and says plainly that the model doesn't use it. A status-informed
version follows with its own acceptance, judged on live data (D39).

Acceptance (stated 2026-11-20, before building):
1. **The validated model, unchanged.** Projections are P3-b as it passed on dev: the same
   features, design, sub-models, coherence (11 starters with one goalkeeper, the expected
   bench size, the newcomer allowance) and minutes. Fitted on CI every 28 days on the 730
   days of rows final by the refit time, 500 draws per chain. A refit that fails the gates
   (R-hat, ESS, divergences) is not served; the previous passing one is used, and an alert
   says so. Tested: the serving path gives exactly the dev path's numbers for the same
   rows and draws.
2. **Features for fixtures not played yet.** The pool and every feature are built as of
   the generation time t (at most kickoff - 24 h, as on dev, or earlier): appearances final
   by t - RESULT_LAG, the same 365-day pool rule. The h48 context snapshot gives rest days,
   days to next and the next match's kind where it has the fixture. Where it doesn't, the
   value is missing and takes the training mean, as on dev, and the count is reported.
   Tested: a played match rebuilt as "not played yet" gives the dev features, and nothing
   after t changes them.
3. **Daily, stored, as of.** A daily job projects every regular-season bundle fixture
   kicking off in the next 7 days, after rebuilding the live season's appearances. Rows go
   to a new table `lineup_projection` (forward-only migration): match, team, player,
   generated_at, the serving refit, P(start), P(bench), P(out), and expected minutes as a
   starter, from the bench, and overall. Each run adds rows and never edits earlier ones,
   so what was shown can be scored later.
4. **Shown honestly.** The match page's squad panel adds "Projected lineup (P3-b)" per
   side: players by P(start) with P(start), P(bench) and expected minutes, the generation
   time and the refit date. A player the injury feed lists as out or doubtful carries that
   tag with "not used by the model". Once the lineup is announced the announced one leads
   and the projection stays below it, labelled as the pre-announcement projection. Senior
   team levels only (principle 10). No odds.
5. Read-only API and no odds (existing tests); ruff, mypy, pytest, lint and typecheck pass;
   checked in the browser on an upcoming fixture at desktop and phone width.
- **Built 2026-11-20 (runs and the browser check pending):**
  - `features.selection.build` takes an `as_of` per target, for a fixture not played yet;
    dev targets build exactly as before;
  - `model.selection serve-refit --bundle B`: the serving refit (dev grid, 730 days, 500
    draws, gates). It is stored under `serving/lineups/<bundle>/`, and made the bundle's
    latest only if it passes;
  - `adatta/sim/lineups.py` and `adatta lineups-project`: the daily projection into
    `lineup_projection` (migration 0016, applied 2026-11-20);
  - the squad panel's "Projected lineup (P3-b)" block, with injury tags marked as not used
    by the model;
  - `.github/workflows/projected_lineups.yml`: daily at 04:41 UTC. It rebuilds the
    appearances, refits when due, then projects;
  - `tests/test_projected_lineups.py` (5): unplayed-fixture features against dev; the
    serving path against the dev path, and the refit's storage; refits due every 28 days;
    which fixtures are projected and their as-of; the panel's latest run and injury tags.
- **First run 2026-11-20** (projected_lineups 44729664015):
  - **Refits:** all five passed the gates (R-hat 1.0056-1.0071, ESS 598 or more, no
    divergences; fits 11-31 min). Each bundle keeps its own 28-day grid, as on dev, so the
    refit dates are 26 Oct to 9 Nov. The refit jobs were marked failed after storing: the
    DB session stayed open through the fit and Neon closed it at its idle-in-transaction
    timeout. The read transaction now ends before the fit and before the projection's
    build.
  - **Projection:** 121 fixtures, 8,567 player rows, no context missing. Expected starters
    add up to 10.91 a side (11 less the newcomer allowance).
  - **Checked in the browser** on Hull City v Brighton (22 Nov), at desktop and phone
    width with no sideways scroll. It shows why P3-f matters: players the feed lists as
    out still get 9-20% to start. Players the feed lists are now always shown (some had
    fallen under the 10% cut), and the panel heading now says the projection is P3-b's.
- **Fix 2026-11-20 (owner: "we always need a gk projected to start"):** the panel's most
  likely XI is now the keeper most likely to start plus the 10 outfield players most
  likely to start, by line. Before, it was the top 11 by P(start), which picked two keepers
  for 1 of 242 team-matches in the first run and could have picked none. The probabilities
  were already coherent (keeper starts add up to 1); only the cut was wrong. Also fixed: an
  unescaped apostrophe in the panel heading, which failed the web lint.
- **Run 2026-11-20 12:46** (44737792285, after the fix): every job succeeded, the refits
  were skipped as not due, and 121 fixtures were projected with P3-f in shadow. 475 pool
  players are listed by the feed; ρ so far is missing 0.076 and questionable 0.44.

## Lineups, bench, shape and how the projection did (requested 2026-11-20)

Owner: tactical shape on played matches, how the projected lineup did, the stale "Lineup
certainty" note, out players in the projected XI, and a projected bench that obeys each
league's limit with every squad player shown.

Seen before drafting (no projection scored):
- Named bench sizes by league-season in the stored lineups (team-matches with 11 starters):
  the usual maximum is 9 in 39, 40, 61, 78 and 79; 12 in 136, 140 and 141; 15 in 135. Limits
  change (62: 7 to 2025, up to 10 in 2026), and a few team-matches exceed the usual
  maximum (single cases of 13 or 14), so the limit is measured, not typed in.
- 99.4% of named benches have a keeper (2025-2026, 9,848 team-matches; lowest league 97.4%).
- The squad lists (open registrations) cover 198 teams since 2026-11-16. Captured lineups
  keep each starter's grid position (538 snapshots since 2026-11-07).
- On live captures so far, players the feed lists as missing keep about 7.6% of their
  start-or-bench chance (P3-f's ρ_missing, in shadow).

Acceptance (stated 2026-11-20, before building):
1. **Lineup certainty.** The note says what is true now: the score forecasts don't use
   lineups because the lineup offset failed on dev (D40); projected and announced lineups
   are shown beside the forecast, not in it. Status stays "not modelled".
2. **Out players leave the projected XI (a display rule; P3-b's numbers unchanged).** A
   player the feed lists as missing at the projection's as-of time isn't placed in the
   projected XI or bench; the next player takes the place. Doubtful players stay eligible,
   with their tag. Every probability shown is still P3-b's, labelled as such. P3-f stays in
   shadow for its live verdict (D39), not served early. Tested: no "out" player in the XI
   or bench; with nobody listed, the XI is exactly today's.
3. **Projected bench and the whole squad.** Per side, four sections, each player once:
   - *Projected XI:* the keeper most likely to start plus the 10 outfield players most
     likely to start (as now, after rule 2).
   - *Projected bench:* the rest by P(start) + P(bench), at least one keeper, N players.
     N is the team's expected bench size (P3-b's, the mean of its last 5 named benches),
     rounded, and never more than the league's limit. The limit is the largest bench size
     named in at least 5% of the league's team-matches this season so far, final by the
     as-of time (last season's if fewer than 50).
   - *Not in the matchday squad:* every other pool player, by P(start) + P(bench), with
     tags. The 10% cut goes.
   - *Squad, not modelled:* registered players (open registration at the as-of time) with
     no appearance in the pool window, such as new signings or long-term absentees: names
     and tags, no numbers.
   Tested: XI 11 with one keeper; bench ≤ limit with a keeper when one is available;
   sections disjoint, and together they are the pool plus the registered squad.
4. **Tactical shape on played (and announced) matches.** Once a lineup is announced, it is
   drawn on the pitch from its grid positions, with slot codes where the league-season
   passes the grid test and lines otherwise (as P3-h). The formation chips stay as
   projected, and the formation actually played is marked with the probability P3-c gave it.
5. **How the projection did.** For each finished match with stored projections as of
   kickoff - 24 h (the latest generated by then; nothing reconstructed):
   - XI: projected starters who started, out of 11, per side;
   - bench: projected bench players named on the bench, and named in the squad at all;
   - formation: the probability P3-c gave the formation played, and whether it was the top
     pick.
   Shown on the match page and as columns on the Played list, with a summary over the
   filtered matches: mean XI hits out of 11, bench hits, formation top-pick rate, each with
   n and the existing "few matches" caveat. The summary also gives the XI hits of P3-b's
   own top 11 without rule 2, so the rule's effect is visible. Reported, not a gate;
   P3-f and P3-h keep their own verdicts. Projections only exist from 2026-11-20, so the
   numbers start small.
6. Read-only API, no odds, senior levels only, 0 API requests, no migration (all from
   existing tables); ruff, mypy, pytest, lint and typecheck pass; checked in the browser on
   an upcoming and a finished match at desktop and phone width.
- **Approved 2026-11-21** (owner: "Approve as drafted"). **Built 2026-11-21:**
  - `formations-project` also writes the panel's squad rules beside each run
    (`serving/squad_rules/<generated_at>.json`, no migration), as of the run's earliest
    as-of time: each league's bench limit, each team's mean of its last 5 named benches,
    and the league-seasons that pass the grid test. The 20 Nov run's file was written
    afterwards with that run's own cutoff. Its limits match the counts above (62 is now 9).
  - Rule 3's N is the team's mean of its last 5 named benches from that file. P3-b's
    P(bench) summed over the pool runs short by the newcomer allowance: rounded, it gave 8
    in 2. Bundesliga and Ligue 2, where benches are always 9. Without a rules file (the
    matches scored before formation runs began), N falls back to that sum and no limit
    is shown.
  - Rule 2 uses the status stored with the projection (its as-of time). A player listed
    out after that stays where the projection put them, tagged "out since", until the next
    daily run.
  - An announced lineup with no formation run for its fixture takes the grid test from the
    latest rules file. This is display only: bench limits and scores use the as-of file.
  - `adatta/api/lineups.py` (sections, pitch, scoring); the panel and Played page;
    `tests/test_lineup_panel.py` (5): the out rule and sections, measured limits and bench
    sizes as of the cutoff, the announced grid, the panel end to end, and the Played
    scores using the projection as of kickoff - 24 h.
  - **Checked on live data:** all 234 team sides of the 20 Nov run have 11 starters with
    one keeper, no player listed out in the XI or bench, a keeper on every bench and no
    bench over its limit. Benches: 9 in the Premier League, Championship, Bundesliga,
    2. Bundesliga, Ligue 1 and Ligue 2 (a few 8s); 11-12 in La Liga; 9-12 in Segunda and
    Serie B; 9-15 in Serie A. Played so far: 24 team-matches scored, 8.58 of 11 starters
    right (the same without the out rule), 63% of projected bench players on the bench;
    no formation scores yet (the first formation run came after those matches' as-of
    time). Checked in the browser on Sabadell v Granada (upcoming) and Athletic v Espanyol
    (finished), and the Played page, at desktop and phone width with no sideways scroll.
  - **Seen, not changed:** a few pools list the same name twice under two player ids
    (Sabadell: "J. Ortega", "Y. Owusu"), so a player can appear in two sections. This
    comes from the provider's player records, not from this panel.

## Projected XI on the pitch (requested 2026-11-21)

Owner: "so right now we are projecting the most likely formation then filling that
formation for each specific position with the player most likely to fill it?", then, on
the proposed rule, "this would make it possible for us to mark the projected specific
position too right? not just g,d,m,f".

Today the pitch (P3-h) is the team's last lineup in the most likely formation, and the
projected XI (P3-b with the out rule) is a separate list. They can disagree: the pitch can
hold a player who is out or outside the projected XI. This is a display rule that makes
them agree. It is not a placement model: D42 closed those.

Acceptance (stated 2026-11-21 before building, owner: "yes and i want to see projected
formation and projected lineup match. also make sure everything is aligned and spaced
neatly with each other"). Already seen:
- P3-g's dev results. The nearest dev analogue, B_xi_last (the B_top XI placed by each
  player's code in the team's last match in that formation, the rest by line), scored
  0.695 slot accuracy against 0.709 for the last lineup unchanged (B_last). That is on
  team-matches with the formation right, about 1.4 points worse.
- P3-h's pre-check: the last lineup holds 8.29 of the actual starters, against 8.59 for
  B_top.
- So the rule is expected to trade a little slot accuracy for 0.3 more correct starters,
  and an XI that matches the list beside it. No new dev run is made (D42).

(a) **The rule.** Start from P3-h's pitch: the last lineup in the most likely formation,
    with its slots.
    - **Who leaves:** every player on it who is not in the projected XI section (the out
      rule applies, so a player listed out never stays).
    - **Who comes in:** the projected-XI players not on it, highest P(start) first.
    - **Where they go.** Each incoming player takes a vacated slot, in this order:
      1. the slot code he has played most often in his last 10 starts final by the
         as-of time (positional league-seasons only);
      2. else a vacated slot in his line (G / D / M / F), the line he has played most
         often in those starts;
      3. else any vacated outfield slot.
      The keeper slot only takes a keeper. If the XI has no keeper, it stays empty, as
      today.
    - With no last lineup in the formation, there is no pitch, as today.

(b) **What is shown.**
    - **Labels:** slot codes (LB, LCB, ...) where the league-season passes the grid test,
      which is 72 of the 234 sides in the first run; elsewhere lines (G / D / M / F), as
      today.
    - **Moved-in players:** marked, with a note under the pitch: "Projected XI placed in
      the last lineup in this formation. Players marked ◆ replace someone from that lineup
      and take a vacated position." Where a player's usual position differs from his
      slot, it is shown on hover (title).
    - **History:** the last match's date stays in the caption. The unchanged last lineup
      is no longer drawn.

(c) **Inputs.** Each pool player's usual slot code and line (from their last 10 starts
    final by the run's earliest as-of time) are added to the formation run's squad rules
    file. The swap is done in the API from the stored rows. No new table and no requests.

(d) **Checks (on the first run after the build, all 234 team sides):**
    1. the pitch's players are exactly the projected XI wherever there is a pitch;
    2. no player listed out is on the pitch;
    3. every slot is filled, except a keeper slot when the XI has no keeper (counted);
    4. slot codes appear only for positional league-seasons;
    5. no sideways scroll at phone width.
    Tests cover the three placement steps, the keeper rule, the out rule and an XI that
    already matches.

(e) **Reported, not a gate.** On the Played page, for finished matches with an announced
    lineup on the grid and P3-c's top formation right, slot accuracy of the pitch shown
    (as of kickoff - 24 h) beside that of the last lineup unchanged, so the trade in
    (a) is measured live.

- **Built 2026-11-21:**
  - **Code:**
    - `sim.formations.usual_positions`: each recent starter's usual slot and line, in
      the squad rules file;
    - `api.lineups.place`, `grid_slots`, `slot_accuracy` and `pitch_scores`;
    - `views._place_xi`, which builds the pitch and gives the XI list the pitch's slot
      codes, in the pitch's order, with ◆ on the same players;
    - the panel: two sides on shared grid rows (CSS subgrid), so each block starts level
      across home and away; the projected table on fixed columns (Pos, Player, Start,
      Bench, Min); the pitch with ◆ and the usual position on hover; the Played page's
      "Positions right" column.
  - **Amendments while building:**
    - With no last lineup in the formation, the XI is placed on an empty grid of it by
      the same steps (stated in the caption), so the pitch and the list always match.
      None of the 234 sides needed it in the first run.
    - "P3-c's top formation right" in (e) is read as the announced formation being the
      pitch's, which is the most likely named formation.
  - **Rules backfilled:** the 20 Nov run's rules file was rewritten with usual
    positions. It has 12,102 recent starters, 4,935 of them with a positional slot.
    Daily runs write their own after the push.
  - **Checks (d), all 234 team sides, through the API:**
    1. the pitch is the projected XI in 234 of 234, and the list's slots equal the
       pitch's in 234;
    2. 0 players listed out are on a pitch;
    3. 11 slots filled in 234, with no empty keeper slot;
    4. codes are correct in 234, with 72 positional.
    361 players were moved in, about 1.5 a side. At phone width (375 px) there is no
    sideways scroll.
  - **Tests:** `tests/test_lineup_panel.py` (+2, and the panel test extended), covering:
    - slot, then line, then any slot;
    - a keeper only in goal, and an empty keeper slot when the XI has none;
    - an XI that matches moves nobody;
    - the empty grid;
    - usual positions over the last 10 starts;
    - slot accuracy.
- **Amendment 1 (2026-11-21, owner: "the formation projection needs to be the same size
  for both teams regardless of what formations they use", and "for inter we have bisseck
  at striker which makes no sense").**
  - **Cause:**
    - Inter's likely XI by P(start) had one forward: Thuram was listed out at the as-of
      time, Bonny was out, and Lautaro's P(start) was 0.006 after his absence.
    - Its 10th outfield player was Bisseck, a centre-back.
    - Step (3), "any vacated outfield slot", put him at striker.
  - **Change: the XI is fitted to the formation**, not just placed in it
    (`api.lineups.place`/`fit`). After steps (1) and (2), a slot still free goes to:
    - (3) the most likely player of its line in the whole pool, never one listed out;
    - (4) else an unplaced XI player of a neighbouring line (D-M, M-F), then a pool
      player of one;
    - (5) else any unplaced XI player.
    A likely-XI player left without a slot goes back among the rest (bench or out by the
    usual rule). The projected XI section and the Played scores use the fitted XI. The
    "P3-b top XI" column on Played still scores the unfitted one, so the cost of fitting
    is measured live.
  - **Inter now:**
    - Lavelli, a forward at 4% to start, plays striker beside Esposito;
    - Bisseck is on the bench;
    - the 4% is shown on the pitch.
    The next daily run sees that Thuram is no longer listed.
  - **Checks, all 234 sides:**
    - pitch = XI = list, 234 of 234;
    - 0 players listed out on a pitch;
    - 11 filled in 234;
    - no moved-in player two lines from his P3-b line.
    The 5 two-line cases left are players who kept the slot they played in the team's
    last lineup in that formation (Ceesay up front for Empoli, for example). Their P3-b
    line is an older label.
  - **Same size:** every pitch is 320 px high with its rows spread evenly, so a four-row
    3-5-2 and a five-row 4-2-3-1 fill the same box. Six rows (4-1-2-1-2) still fit.
  - **Tests:** +1 (the Inter case: a line fill from the pool, a neighbouring line before
    anyone else, the centre-back to the bench, and an out player never used). The test
    pool now has a 4-4-2-shaped XI.
- **Amendment 2 (2026-11-21, owner):** "why is lavelli the replacement not lautaro
  martinez ...", "for bench and out please put them in order by position", "we need to
  try fill the bench where possible".
  - **Why Lavelli.** P3-b's P(start) comes from recent selection. It can't tell "injured,
    now back" from "dropped" (no status input, D39). Lautaro last started on 19 Sep and
    was last in a squad on 10 Oct, so P3-b gave him 0.006 and Lavelli (on the bench)
    0.039. The feed never listed Lautaro, because capture began on 5 Nov. Thuram was
    listed out at 02:37 on 20 Nov and unlisted at 22:52; the projection ran at 21:56.
  - **Changes:**
    1. *The out rule reads the feed as the page stands* (the spells valid at
       min(now, kickoff)), not as at the projection's as-of time. A player the feed
       has dropped is back in the pool; one it lists now is out. P3-b's numbers are as
       stored, and the stored as-of status stays in the API (`status_as_of`). The
       "out since" tag goes. Played scores keep the as-of status (kickoff - 24 h), so
       nothing scored uses later information.
    2. *The line fill (steps 3 and 4) ranks pool players* by their starts for the team
       this season (final by the run's cutoff, `starts` in the squad rules file), then
       by P(start). The % shown stays P3-b's.
    3. *Benches fill to the league's limit* where the squad allows, instead of the
       team's usual size. Without a limit, the team's usual size as before.
    4. *Bench and "not in the matchday squad" are ordered by position* (G, D, M, F),
       then by P(start) + P(bench).
  - **Checks, all 234 sides:**
    - 233 benches at the limit. The other is Inter: 14 of 15, with every fit pool player
      named and only Stankovic and Bonny, both listed out, left.
    - No bench short while a fit player is left over.
    - 0 players listed out now in an XI or bench.
    - Ordered by position in 234; pitch = XI = list in 234.
    - Inter: Thuram back in the XI with Esposito; Lautaro on the bench.
  - **Injury feed cadence (owner asked):** once a day per league. Each league's status
    job runs when its last successful one is over 24 h old, from the 15-minute capture
    poller, so the time drifts; Serie A's were 18 Nov 10:07, 19 Nov 06:22, 20 Nov 02:37
    and 20 Nov 22:52 UTC. It costs one request per league.
  - **Tests:** +2 (the feed now drives the out rule; the bench at the limit, ordered by
    line; the Lautaro case: starts this season before P(start)).
  - **Cadence changed (owner, "Yes, every 6 hours"):** the status job now re-runs once
    5 h 45 min have passed since its last success (`capture.jobs.STATUS_EVERY`), so the
    next 15-minute tick reads the feed about every 6 hours. It runs for all 54 captured
    competitions, not just the ten bundle leagues: about 216 requests a day instead of
    about 57, roughly 3% of the Pro quota. The other daily jobs are unchanged. Test:
    `test_injury_feed_is_read_about_every_6_hours`.

## Default date windows (requested 2026-11-27)

Owner: "by default, for the dashboard show only matches from the next 3 days for fixtures
and matches from the last day for played".
- Fixtures default from today to the end of the third day ahead.
- Played defaults from yesterday to today.
- The date pickers still widen either view.
- A played range with no finished match now says so and suggests widening the dates. The
  "no forecast match has been played yet" note appears only when nothing has been played
  at all.

## Market benchmark on the played view (requested 2026-11-27)

Owner: "Yes, add it", after the played matches were scored against the bookmakers. This is
the first piece of the wave 2 edge view. It is for evaluation only: odds never reach a
model (principle 1).

**The market forecast for a match:**
- For each bookmaker, the last price observed at or before kickoff for every selection.
- The margin is removed proportionally.
- The result is averaged over the bookmakers that quote the whole market. A bookmaker
  missing a selection is not used.
- Markets: 1X2, over/under 2.5 and both teams to score.

**The page:**
- An "Against the market" table: the market's mean score and ours minus the market's,
  paired by match, with a 95% interval. It is green when ours is clearly better and red
  when clearly worse.
- Each played match shows a "Market:" line with the de-margined probabilities.

**Amends acceptance item 7 ("never reads odds tables"):**
- `adatta/api/market.py` is the one API module that reads odds, and only `views.played`
  imports it.
- No model, simulation, evaluation or feature code imports it.
- The AST test in `tests/test_dashboard_api.py` enforces all of this.

**Checked live on 132 played matches:** 1X2 log loss, ours minus the market, +0.016
[-0.007, +0.040]. **Tests:** 2 new in `tests/test_played_view.py`.

## One confidence checklist for every competition (requested 2026-11-27)

Owner: "every league will have the same confidence checklist simply differing in colour
whether they include the relevant part or not". Before this, the five's leagues showed the
six §13.2 components, their cup ties added a seventh, and the C2 leagues and internationals
showed five (a "Model" component, but no source capability or cross-league dependence).

**Now every fixture carries the same seven, in this order:**
1. Model
2. Historical data strength
3. Source capability
4. Lineup certainty
5. Cross-league prior dependence
6. Model stability
7. Data freshness

The six §13.2 components are unchanged. "Model" is the one extension:
- **The five's leagues:** full model.
- **The five's cup ties:** the league model on a 90-minute cup tie. This replaces the old
  separate "Cup tie" component.
- **C2 leagues:** baseline.
- **Internationals:** team-only.

**C2 and internationals gain the two components they lacked:**
- **Source capability:** results only.
- **Cross-league dependence:** within the bundle for C2; one global scale for
  internationals.

**Enforcement:** `views.checklist` refuses a missing, extra or repeated component.
**Checked live:** 601 fixtures over two weeks (494 league, 105 cup, 2 international) all
carry the seven, and every row on the page draws seven dots.

## Source capability reports the data; Model reports what is used (owner, 2026-11-27)

The owner noticed Eredivisie showing "results only" while second tiers showed "results + xG
partial". The model choice was never about xG: the full model failed the C2 holdout (D54),
and Eredivisie stores xG for about 99% of matches.

**The fix:**
- **Source capability** is now one shared check (`views.capability_component`) for every
  competition. It shows what the audit found for the competition and season, with the
  audit date.
- **Model** says what the model uses:
  - full model: results + xG;
  - baseline: results only;
  - team-only: results only.

**The 2026 audit:** the eight C2 top flights showed "capabilities not audited" because the
25 November audit covered 2016-2025, not the 2026 season the badge reads. The owner agreed
a 2026 audit on 2026-11-27. It took 32 requests and found every league with lineups,
player stats, shots, xG, corners, cards, half-time splits and substitution times available
(Scotland's referee history partial).

## Played view for every competition, closing-line value, calibration, market lines (owner, 2026-11-27)

The owner asked for items 1-5 of the dashboard review ("yes and then do these for the
dashboard"). Item 4, the audit, is recorded above.

**1. Every competition on the played page.** `views.played` now also scores the C2 top
flights and senior internationals; the five's cups were already in scope. C2 baseline
forecasts are shown as point forecasts. Youth internationals stay out (principle 10).

**2. Closing-line value.** Per played match:
- the opening market is each bookmaker's first whole 1X2 at or after our *first*
  forecast;
- the closing market is its last at or before kickoff;
- a bookmaker counts only if its closing price is later than its opening one, and the
  prices are averaged over those bookmakers.

With d = our first forecast − the opening market and m = the closing market − the opening
market, each segment of the "Against the market" table shows:
- the share of matches where the market moved towards us (d·m > 0), with a 95% interval;
- the share of our disagreement it closed, Σd·m / Σd·d, with a bootstrap 95% interval
  (2,000 resamples, seed 20261127).

First read, 132 matches: moved our way 44% [35%, 52%]; closed −0.03 [−0.08, +0.02]. No
sign yet that the market moves towards us.

**3. Calibration and trend.**
- A reliability chart: home, draw and away pooled, in tenths.
- The running 1X2 log loss gap to the market by kickoff day, with its 95% band, from the
  tenth match on.

Both are single-series SVG charts (`web/components/Charts.tsx`) with hover read-outs.

**5. The market line on upcoming matches.** The bookmakers' latest de-margined prices
appear under each upcoming senior fixture with a forecast, and on the match page beside
ours. It is information only: no edge flag and no "has edge" filter until an edge test is
written and passed.

**5a. The largest gap to the market (owner, 2026-11-27, later that day).** "Show/highlight
the selection for each market which has the highest positive probability difference between
our model and the market, both for fixtures and played." Per market, the selection with
the largest ours − market (de-margined) above zero is marked ▲ with the gap in percentage
points: 1X2 on the fixture browser (its rows carry only our 1X2) and 1X2, over/under 2.5
and both teams score on the played view, where the two-way cell shows the selection that
came in, so a gap on the other one is named under it. Computed in the page from what the
API already sends (`topGap`, `web/lib/format.ts`); nothing is stored and the model never
sees it (principle 1). The pages call it a comparison, not a betting signal: calibration
against the market is the edge test's job, and the "has edge" filter still waits for it.
Checked in the browser: one mark per priced market on 144 fixtures and on the played
rows, none on unpriced ones, no overlap with the interval or the bar.

**5b. Totals and BTTS on the fixture browser; the same pick on played (owner, same day).**
"Also find a way to include the totals and btts for fixtures, showing the selection with
highest positive difference and replicate it for played, always keeping everything tidy.
For played highlight it if the selection was a winning selection."
- The fixture headline (`schemas.Headline`) carries over/under 2.5 and both teams score
  from the same milestone's rows as the 1X2 (point forecasts for the C2 baseline; null
  where withheld, the internationals). Tested in `test_dashboard_api.py`,
  `test_c2_projection.py` and `test_national_serve.py`.
- Fixture rows gain Goals 2.5 and BTTS columns. Each shows the selection we rate furthest
  above the market, marked ▲ with its gap, or Over 2.5 / BTTS Yes when the market has no
  price for it. The market line adds the over 2.5 and BTTS prices, so each gap can be read
  off the row. Every cell names its selection, so values line up.
- Played: the two-way cells show the same pick, or the selection that came in when there
  was no price. A cell is green when its selection came in, and a marked selection that
  came in has a green ▲ ✓ (1X2 too).
- Tidy: no cell overflow and no sideways scroll at 1366 px or at phone width (375 px).
  Below 960 px a fixture row stacks into 1X2 then Goals 2.5 and BTTS, and the gap tag
  wraps under the price when the cell is narrow.
- In play (owner: "also do this for inplay matches"): live rows show the pre-match 1X2,
  Goals 2.5 and BTTS with the same marks against the market at kickoff (each bookmaker's
  last price at or before kickoff, `views._kickoff_market_lines`; a price observed in play
  never shows, tested in `test_live_view.py`), and that market under the teams. No win
  highlight while the match is open.

**5c. Every positive gap, and the market's odds (owner, same day).** "If more than one
selection has a positive difference then show it for every positive difference", and "show
market odds not just market probability ... as long as it's accurate and tidy".
- 1X2 (the only three-way market shown) marks every selection we rate above the market
  (`positiveGaps`): two when the market is lower on two outcomes. A two-way market has at
  most one, so its cells are unchanged.
- Each priced cell adds "mkt @x.xx": the bookmakers' average decimal odds for that
  selection, margin included, over the same bookmakers whose margin-free probabilities
  the market line averages (`market._average`, `schemas.MarketPrice`: mean and best). The
  hover adds the best price, the margin-free probability and the bookmaker count. Owner:
  "do not demarginise when showing bookmaker odds": odds are only ever shown as quoted;
  the margin is removed from the market's probabilities alone (the gaps use those). Fixtures use the latest price, played and in play the last before
  kickoff. Tested in `test_live_view.py` (two bookmakers' mean and best; a bookmaker
  without the whole market and a price after kickoff are left out).
- Checked in the browser at 1366 and 375 px: no overflow and no sideways scroll; on 147
  priced rows every mark agrees with ours above the market, and every "mkt @" equals the
  average in its hover.

**5d. Bets above the market (owner, 2026-11-27).** "A page where I can see how our
selections which had a positive difference compared against market, ie placing 1 unit on
each selection with a positive difference and seeing the p/l, win rate, etc. ... filterable
by market, selection, country, league, margin and anything else you think would make sense."
- What it measures (stated before building): every selection of a played match we rated
  above the market before kickoff (ours minus the de-margined market > 0, the ▲ elsewhere),
  1 unit each at the bookmakers' odds as quoted (never de-margined; their average, or the
  best as an upper bound), the last before kickoff, settled on the 90-minute score. Ours is
  the last forecast published before kickoff. 1X2, over/under 2.5, both teams score. A
  selection whose odds were not quoted whole is no bet. Profit per bet: odds − 1 if it came
  in, else −1; ROI is the mean with a 95% interval (± 1.96 sd/√n).
- `GET /api/bets` (`views.bets`, `views.bet_rows`) returns every bet from the played
  view's own matches, forecasts and market (`views._played_matches`, now shared); the page
  `/bets` filters and totals in the browser: dates, market, selection, country,
  competition, team level, model (full / baseline), gap range in points, odds range, and
  average or best odds. It shows bets, win rate beside ours and the market's implied rate,
  profit, ROI [95%], average odds and gap, the running profit, breakdowns by selection,
  competition, gap band and odds band, and the bets themselves (cards on a phone).
- Tests: `tests/test_bets_view.py` (two 1X2 selections above the market are two bets;
  settlement at 90'; no market or no quoted price is no bet; the endpoint reads the last
  quoted prices before kickoff, mean and best). Checked in the browser against an
  independent sum over the API's rows: all bets, home only, best odds, gap ≥ 5 with odds
  ≤ 2.50, England BTTS; no sideways scroll at 1366 or 375 px.
- First read, 27 November: 498 bets on 138 matches, −17.05 units at average odds, ROI
  −3.4% [−15.8%, +9.0%]: far too few to say anything yet.

**The odds guard** (`tests/test_dashboard_api.py`) now checks imports by syntax tree:
`adatta/api/market.py` is the only module that reads odds, and `adatta/api/views.py` is
the only module that imports it.

**Tests:** 4 new in `tests/test_played_view.py`, plus one in `tests/test_c2_projection.py`.

## No youth restriction (D60, owner, 2026-11-27)

Owner: "never exclude youth matches, we can remove that restriction entirely". CLAUDE.md
rule 10 is replaced. Every policy exclusion of youth sides is removed:
- fair odds show at every level (`showsOdds` is gone);
- the market line shows on youth fixtures;
- the squad panel lists youth players;
- the played view includes youth internationals;
- the national view no longer gives a "youth sides get nothing betting-facing" reason.

Youth internationals still have no forecast. The Stage D model rates the 218 senior men's
sides only, so they show `NOT_COVERED` ("Stage D covers senior men's national teams
only"): not in the model, rather than excluded. A youth model would be its own task.

## Wave 2: edge analytics and the edge test (spec §15, §16.4; D80, approved 2026-11-30)

**Approved 2026-11-30** (owner: "Approve D80", the recommended choice in each): T-24h, EV > 0,
the consensus close, kickoffs 2026-12-07 to 2027-02-28 read once after 2027-03-02, the
running trend shown with no early stop, the old measure renamed "market moved our way", a
local weekly report. The gate is `config/edge_live_gate.yml` (register O8).

Owner, 2026-11-30: "Dashboard wave 2". Stated before building and before any edge figure is
read. Nothing here reaches a model: odds stay evaluation-only (principle 1).

**What the spec's wave 2 is.** §16.1's wave 2 has four views:
- edge analytics (§16.4);
- competition management and coverage (§16.6);
- team and player profiles (§16.8, §16.9);
- the knockout and tournament tracker (§16.10).

This section is the first: the most used, and the one the "has edge" filter (§16.2) waits
for. The other three are later, one at a time. The override interface (§16.3) is a wave 1
view in the spec, deferred because it needs §8.5's override mechanisms in the simulator; it
gets its own design.

**What exists already** (wave 1 extras, 2026-11-27):
- the played view's "Against the market" table (ours minus the de-margined market, paired
  by match);
- a market-movement measure, currently labelled closing-line value: the share of matches
  where the market moved towards our first forecast;
- the ▲ gaps on fixtures, played and in play;
- the bets page (1 unit on every selection above the market, last price before kickoff).

None of these is §15's closing-line value, and none is a test. Since the bets page settles
at the last price before kickoff, its prices are the close itself, so it cannot measure
CLV.

### Definitions (§15.1, §15.2)

- **Decision time:** a forecast milestone (initial, T-7d, T-24h, T-60m, close; "lineup" is an odds capture, not a forecast), with the
  forecast published at it.
- **Decision prices:** each bookmaker's prices observed from 6 h before that forecast to
  30 min after it, the last in that span. The capture tick writes odds and forecasts in
  the same run, so a milestone's odds are stamped minutes after its forecast; 30 min
  covers that and no later capture.
- **Closing prices:** each bookmaker's last price at or before kickoff.
- **The market:**
  - each bookmaker's prices are de-margined proportionally (as now);
  - **consensus:** the mean over the bookmakers quoting the whole market;
  - **sharp:** Pinnacle alone, where it quotes;
  - **best:** the best quoted price (an upper bound, never the headline).
  - Snapshot metadata (§15.2: bookmakers, line, odds and projection timestamps, de-margin
    method, consensus rule) is returned with every figure.
- **Probability edge** (a diagnostic): ours − the de-margined decision market.
- **Expected value:** ours × the decision odds − 1, at the consensus's average quoted odds,
  as quoted, never de-margined.
- **Closing-line value:** the decision odds × the de-margined closing consensus
  probability − 1. That is the value of the price taken, judged by the close.
- **A selection** at a milestone: every selection of 1X2, over/under 2.5 and both teams to
  score with EV > 0 at the decision odds. It needs decision and closing prices, and a
  forecast at that milestone.

The headline reads CLV, with realised ROI beside it. CLV leads (§15.1) because ROI's
spread over practical samples is several times larger.

### The edge analytics view (§16.4): `/edge`

- **Headline:** the CLV trend, a running mean by kickoff week with its 95% band. The
  intervals are clustered by match: the selections of one match are not independent.
- **Segments (§15.3), each with its count and 95% interval:**
  - market and selection;
  - competition, country, team level and model (full, baseline, team-only);
  - odds source: consensus, sharp or best;
  - favourite or underdog, by the closing market's probability (≥ 0.5, 0.25-0.5,
    < 0.25);
  - time to kickoff: the decision milestone;
  - confidence bucket: the count of the seven checklist components at full status.
- **Thin segments:** under 200 selections or 100 matches, drawn de-emphasised and never
  given a headline figure.
- **The calibration cross-check (§15.4), hard-wired beside every edge figure.** In the same
  segment:
  - (a) our ECE per market against its noise floor: the 95th percentile of ECE when
    outcomes are drawn from our own forecasts (`continental.calibration`);
  - (b) the selections' hit rate minus our mean probability for them, with its interval.
    Rating the selections we disagree on too highly is exactly the model error §15.4
    warns about.
  - A segment whose CLV looks positive while (a) or (b) fails is labelled "calibration
    not validated", never "edge".
- **Below the headline:**
  - the EV distribution as a histogram, so outliers show;
  - realised ROI beside CLV;
  - edge against confidence: CLV by confidence bucket.
- **The match page's collapsed edge strip (§16.3):** per selection, the probability edge
  and EV at the latest milestone, and the CLV once the match has closed. It is labelled a
  comparison until the edge test passes.
- **The edge test's status:** its rule, window and read date, with progress as counts
  only.

### The edge test (pre-registered; gates the "has edge" filter)

- **Rule:**
  - EV > 0 at the T-24h milestone, consensus odds;
  - 1X2, over/under 2.5 and both teams to score;
  - every competition with a forecast and both prices (youth included, D60).
- **Window:** kickoffs from 2026-12-07 (after the build, so nothing seen so far counts) to
  2027-02-28. It is read once after 2027-03-02, when the last results are in.
- **Passes when all three hold:**
  1. **CLV:** the mean is above 0 and its 95% interval, clustered by match, excludes 0.
  2. **Calibration (a):** every market's ECE on the window's T-24h forecasts is within its
     noise floor (each outcome at its 0.99 noise floor, the five sharing 0.95: amended
     2026-11-30 before the window, see "Built" below).
  3. **Calibration (b):** the selections' hit rate minus our mean probability has a 95%
     interval reaching 0 or above. We do not systematically overrate what we would bet.
- **Segments are reported, not gating.** It is one test in its own family (D70, not a 1X2
  challenger), so 95% intervals. It becomes a register row when approved.
- **Detectable gain (D59), stated now, from the data before the window (spread and volume
  only, no mean read):**
  - 648 T-24h selections on 270 finished matches;
  - CLV sd per selection 4.6%;
  - about 166 matches and 400 selections a week.
  - Over the window, about 4,000 selections give a 95% half-width of about ±0.2% CLV, so a
    true CLV near +0.3% or more is detectable.
- **On a pass:** the fixture browser gets the "has edge" filter: upcoming selections that
  meet the rule at the current T-24h forecast, each still beside its calibration
  cross-check. The view keeps reporting CLV live, and a sustained fall below 0 is raised.
- **On a fail:** no filter. The view stays analytics only. A new rule needs its own
  pre-registered window. An opened window is never re-judged.

### Build acceptance (before any figure is read)

1. **Definitions, unit-tested on synthetic odds:**
   - decision and closing prices are picked as defined (a price after kickoff never;
     a later capture never at decision time);
   - proportional de-margining;
   - consensus over whole markets only;
   - EV and CLV per the formulas;
   - a selection without both prices is not a selection.
2. **Intervals:** clustered by match, with a bootstrap over matches (seed fixed), checked
   against the analytic clustered SE on a synthetic sample. Every figure the API returns
   carries its interval and count (schema-enforced).
3. **Guardrail:** every segment row carries the calibration cross-check, and an edge with
   a failing check is labelled "calibration not validated" (tested).
4. **Odds guard:**
   - the new `adatta/edge/` package and `adatta/api/market.py` are the only odds readers;
   - only `adatta/api/` imports them;
   - no model, simulation, evaluation or feature module imports either (the syntax-tree
     test, extended).
5. **The test's window is enforced in code:**
   - the verdict function refuses to read before 2027-03-02;
   - it reads only kickoffs in the window;
   - it writes its verdict once, refusing a second read with a different rule.
6. **Speed on live data:** `/api/edge` under 3 s with every played match, with the forecasts
   and odds read once (as the bets page).
7. **The page:**
   - every probability and CLV shows its interval;
   - thin segments de-emphasised;
   - no sideways scroll at 1366 or 375 px;
   - charts per the house chart rules (single axis, legend for two or more series, hover
     read-outs).
8. **Checks:** ruff, mypy, pytest; `npm run lint`, `tsc --noEmit`, `npm run build`.

**Cost:**
- 0 API requests, no migration: everything is computed from stored forecasts and odds.
- No CI: the report command below runs locally.

### Owner choices (D80)

1. **Decision milestone of the test:**
   - (a) T-24h (recommended: most forecasts, and a day for the price to move);
   - (b) every milestone pooled;
   - (c) T-60m.
2. **Selection rule:**
   - (a) EV > 0 (recommended: the spec's primary metric, and the most selections);
   - (b) EV above a threshold, such as 2%;
   - (c) probability edge > 0.
3. **The close CLV is judged by:**
   - (a) the consensus (recommended: every bookmaker, so the most matches);
   - (b) Pinnacle alone, where quoted (a stronger claim, §15.3, on fewer matches;
     reported either way).
4. **Window:**
   - (a) 2026-12-07 to 2027-02-28 (recommended: a half-season, D59's default, about
     ±0.2%);
   - (b) to the season's end, 2027-05-31.
5. **During the window:**
   - (a) the running CLV chart is shown, with the verdict read once at the end and no
     early stop (recommended: §16.4 makes the trend the headline);
   - (b) the test's own selections are hidden until the read.
6. **The played view's current "closing-line value":**
   - (a) renamed "market moved our way" (recommended: two different measures should not
     share a name);
   - (b) removed.
7. **The weekly report (§15.5):**
   - (a) `adatta edge report`, local, writing `reports/edge/<date>.md` (metrics only,
     recommended: no CI slot);
   - (b) a scheduled workflow.

### Built 2026-11-30 (before the window opens)

- **`adatta/edge/`**: `clv` (decision and closing prices, de-margining, the three odds sources,
  EV, edge, CLV, selections), `stats` (intervals clustered by match, the bootstrap over
  matches, ECE against its noise floor, segment summaries and their reading), `gate` (the
  test from `config/edge_live_gate.yml`: counts only before 2027-03-02, then one stored
  verdict; a different gate file is refused) and `report` (the weekly markdown). The package
  already held P3-e's `scorers`; its docstring now names both.
- **Who reads odds:** `adatta/api/market.py` alone reads `odds_snapshot`; `views` hands the
  prices to `adatta.edge`, whose new modules name no odds table. No model, simulation,
  evaluation or feature module imports `adatta.edge` (tested). `scorers` still reads the kept
  raw odds payloads itself, as before.
- **API:** `GET /api/edge` (`views.edge`): milestone, odds source and the list filters;
  headline, CLV trend by kickoff week, ten segment tables (odds source, milestone, market,
  selection, favourite band, confidence, model, team level, country, competition), the EV
  histogram and the test's status. The played matches' forecasts and odds are read once and
  kept five minutes in the process (`refresh=true` re-reads). `MatchView.edge` is the strip.
- **Pages:** `/edge` (filters in the address, Refresh re-reads for the filters it was
  pressed on); the match page's collapsed Edge panel; "Edge" in the top bar. The played
  page's old measure is now "market moved our way" (D80 choice 6), and the match page's
  "Edge: wave 2" placeholder is gone.
- **CLI:** `adatta edge-report [--out reports/edge]` and `adatta edge-verdict` (the design's
  `adatta edge report`, named as the CLI's other commands).
- **Tests:** `tests/test_edge.py` (10): the definitions (price windows, de-margining, the
  sources, EV and CLV, no selection without both prices or after kickoff), the clustered
  interval against the bootstrap, ECE and its noise floor, the guardrail's readings, the
  test read once, the odds guard, and the view and strip end to end.
- **Speed (acceptance 6):** 2.7-3.0 s on a fresh read against Neon, 0.3-0.5 s from the
  process copy. Checked in the browser at 1366 and 375 px: no sideways page scroll (the
  segment tables scroll inside their own frame on a phone).

**Two differences from the design, both reported only:**
- **Confidence bucket:** the design's "count of the seven checklist components at full
  status" can't be rebuilt for played matches: the components are not stored and need each
  match's refit. The segment uses our own 90% interval width for the selection instead
  (narrow < 10 points, medium 10-20, wide ≥ 20, point forecast). Not part of the test.
- **Calibration check, many outcomes:** the test reads five outcome ECEs (home, draw, away,
  over 2.5, BTTS yes). At each one's 95% noise floor, as the project's other calibration
  gates (UEFA, cups, J), a perfectly calibrated forecast fails at least one of five about one
  time in five; a unit test's synthetic sample did exactly that. **Amended 2026-11-30, before
  the window opens** (owner: "Amend to 99%"): each check at its 0.99 noise floor, the five
  sharing 0.95 (`ece_quantile: 0.99` in the gate file). The page's segment cross-check uses
  the same 0.99, so a segment is labelled by the test's own rule.

**First reading, before the window (not the test):** at T-24h, consensus odds, 648
selections on 254 matches since 2026-11-16: CLV −5.60% [−6.05%, −5.15%]; ROI −6.6%
[−19.6%, +6.4%]; mean EV at decision +11.8%; the selections came in 7.0 points less often
than we said [−11.0, −3.0], so the cross-check flags them as overrated. Read with §15.4:
where we disagree with the market a day out, the market moves against us by the close.

## The bets page's filters on the played page (owner, 2026-11-30)

Owner: "for the played, can you put the same filters as the bets page".
- **Match filters:** dates (still defaulting to the last day), country, competition (both
  multi-select), team level and model (full or baseline).
- **Selection filters:** market, selection, gap range in points, odds range, and average or
  best odds. These keep the matches with at least one selection above the market meeting
  them: the bets the bets page counts (`views.bet_rows`), so the two pages agree.
- **Every summary follows the filters:** scores, against the market, calibration and trend,
  lineups (`views.PlayedFilter`, applied on the server before the summaries).
- **As on the bets page:** filters in the address (a cleared date stays cleared), Reset and
  Refresh. The market and selection labels are shared (`BET_MARKETS`, `BET_SELECTIONS` in
  `web/lib/format.ts`); `PlayedMatch` carries its competition's country.
- **Tests:** `tests/test_bets_view.py::test_the_played_page_takes_the_bets_filters`. Checked
  live and in the browser at 1366 and 375 px (no sideways scroll). The endpoint takes 7-10 s
  per request on live data, as before the filters.

## Decision at on the bets and played pages (owner, 2026-11-30)

Owner: "can we also do decision at for bets and played?". As on the edge page:
- **Decision at:** the last forecast before kickoff (the default, as before), or a forecast
  milestone: initial, T-7d, T-24h, T-60m or close (T-20m).
- **At a milestone:** each match is read at that milestone's forecast, against the market
  when it was published: each bookmaker's last price from 6 h before it to 30 min after
  (`adatta.edge.clv`'s window). Bets settle at those odds; the played page's scores, market
  comparison and gaps move with it. A match without that milestone is left out.
- `views._played_matches(milestone=)`, `market.market_view(not_before=)`;
  `GET /api/bets?milestone=` and `GET /api/played?milestone=`; the choice is in the
  address as `decision`.
- **"Lineup" is not a forecast milestone:** it is an odds-capture time; forecasts are
  published at initial, T-7d, T-24h, T-60m and close. The edge page offered it and showed
  nothing; it now offers close instead.
- **Played, the odds filter:** "Odds at" is now "Odds range reads", disabled until an odds
  range is entered (it only picks which price the range reads; the scores and the market
  comparison read the margin-free market).
- **First read across milestones (bets, all played matches):** last before kickoff 985 bets,
  P/L −88.0 units; T-24h 963, −73.8; T-60m 979, −87.6; initial 189 on 51 matches (odds
  were often not yet captured when the first forecast was published), +30.5. Samples are
  small; the edge page reads these with intervals.
- **Tests:** `tests/test_bets_view.py::test_decision_at_reads_the_forecast_milestone_and_its_odds`.

## More markets, and every served market on every page (D81, approved 2026-11-30)

**Approved 2026-11-30** (owner: "Approve D81", the recommended choice in each): every
derived market listed, gated on dev and window (i); the market switcher; every served
market's odds for bets and edge; C2 half-time markets designed and tested after Parts 1-2.
Order: Part 1's checks first (they decide what Part 2 shows).

Owner, 2026-11-30: "yes, add what can be added. can we show all of these in every section of
the dashboard ... also why are some of them not available for The eight C2 leagues?"
Stated before building and before any new market is scored.

**What is served today, by competition** (`market_projection`, every milestone):

| | 1X2 | O/U 1.5, 2.5, 3.5 | BTTS | correct score | HT 1X2, HT/FT, HT O/U 1.5 |
|---|---|---|---|---|---|
| The five bundles' leagues | yes | yes | yes | match page (from the refit) | yes (P3b-2) |
| Their cup ties (90') | yes | yes | yes | match page | no |
| The eight C2 top flights | yes, point | yes, point | yes, point | match page | no |
| Senior internationals | yes | withheld | withheld | match page | no |

Half-time O/U 0.5, second-half 1X2 and half-time correct score are served nowhere: they
failed or never gated on dev (P3b-2, D51).

**Why the C2 leagues have less:**
- **Point forecasts:** they are served by the Phase 1a baseline (Dixon-Coles point fits),
  because the full model failed the C2 holdout (D54). A point fit has no posterior, so no
  90% intervals.
- **No half-time markets:** the half split (P3b-1/2) was built and judged on the ten
  bundle leagues only, and its live share refit fits those leagues. Rule 8: a competition
  outside a model's tested scope gets no rows, never an untested split. The 2026 audit
  found half-time scores stored for all eight leagues, so a C2 half split is possible; it
  needs its own dev and window check.
- **Not missing:** 1X2, O/U 1.5/2.5/3.5 and BTTS are all forecast for C2. The pages show
  only 1X2, O/U 2.5 and BTTS for everyone (below).

**Why the pages show fewer markets than are served:**
- **Fixtures, played, in play:** a row has room for three markets (1X2, Goals 2.5, BTTS).
  O/U 1.5 and 3.5 and the half-time markets are on the match page only.
- **Bets and edge:** only 1X2, O/U 2.5 and BTTS odds are normalised into `odds_snapshot`.
  The stored raw payloads hold 124 bet types, every market above among them (exact score,
  first-half winner, HT/FT, every goal line, double chance, handicaps, team totals, clean
  sheets).

### Part 1: derived full-time markets

Each is a sum over the served full-time score matrix (§8.2, principle 6), so it is
coherent with 1X2 and totals by construction. No new model:
- **Goal lines:** O/U 0.5, 4.5, 5.5 (beside 1.5, 2.5, 3.5); exact total goals (0 to 5+).
- **Result variants:** double chance (1X, 12, X2), draw no bet (home, away; a draw voids).
- **Handicaps:** Asian handicap ±0.5, ±1.5, ±2.5 for each side (no push lines); European
  handicap home −1 and +1 (three-way).
- **Team markets:** each side's O/U 0.5, 1.5, 2.5; clean sheet (each side); win to nil.
- **Margin and parity:** winning margin (home by 1, 2, 3+; draw; away by 1, 2, 3+);
  odd/even total.
- **Correct score:** every score to 5-5 plus "any other", from the stored milestone's
  matrix (today it is recomputed on the match page only).

**Acceptance, per market (stated now):**
1. **Coherence:** at every served milestone, each derived market sums to 1, and its 1X2
   and O/U 2.5 parts reproduce the served rows to 1e-9 (the §11.2 rule).
2. **Calibration, dev:** on the dev window's walk-forward forecasts, every selection's ECE
   within its noise floor. The quantile is 1 − 0.05/k for a market with k selections, so
   a market's selections share 0.95 (as D80's amendment).
   - The five bundles: P3b-1's stored dev score matrices (`half/matrix/...`), rebuilt from
     the cached production refits and checked equal to them to 1e-9. No refit, no CI.
   - The C2 leagues: Phase 1a's dev walk-forward, run locally (L-BFGS, minutes).
3. **Better than the base rate, dev:** log loss below each league-season's climatology
   (the base rates of the seasons before), paired 95% upper bound < 0.
4. **The same on window (i):** 2026/27 to date, from the live refits' matrices (as P3b-1).
5. **Per market, not pooled:** a market that fails 2-4 is not served and says why on the
   match page. Segments (bundle, league) are reported.

Detectable gain: dev has about 19,000 bundle matches, so ECE noise floors near 0.01 for
two-way markets; a correct score cell is thin, so correct score is judged on the 1X2 ×
exact-total table it implies rather than cell by cell.

### Part 2: every served market on every page

- **Fixtures, played, in play:** a market switcher above the list, in one row:
  - Main: 1X2, Goals 2.5, BTTS (as now, the default);
  - Goal lines: O/U 1.5, 2.5, 3.5 (and the derived lines once they pass);
  - Half time: HT 1X2, HT/FT (the likeliest three), HT O/U 1.5;
  - Correct score: the three likeliest scores;
  - Handicaps and double chance (once they pass).
  Each view keeps the ▲ against the market and the green came-in mark, and shows "not
  forecast for this competition" (and why) where a competition has no such market, never a
  blank. The choice is in the address.
- **Played summaries:** "Scores so far" and "Against the market" gain a row per shown
  market (log loss, with its interval); the calibration chart takes the switcher's market.
- **Bets and edge:** every served market with odds. The adapter normalises the matching
  bet types; a one-off command re-reads the stored raw payloads into `odds_snapshot` (new
  rows only, nothing changed or deleted, 0 API requests). The bets and edge market filters
  list every market. The edge test is unchanged: pre-registered on 1X2, O/U 2.5 and BTTS;
  the other markets are reported, with their own calibration cross-check.

### Part 3 (separate, later): half-time markets for the C2 leagues

*P3b-8 (docs/PHASE3B_TASKS.md), D87: approved 2026-12-02; dev passed, window (i) failed the same day on the half-time draw level. C2 serves no half markets.*

The half split on the eight C2 leagues, judged as P3b-1 (dev, then window (i)). It needs
its share fitted on those leagues and the C2 baseline's matrices; a local or CI run after
the corners dev run.

**Cost:** 0 API requests; no migration. Part 1's dev checks run locally from stored
matrices; the odds backfill re-reads stored payloads once.

**Owner choices (D81):**
1. **Derived markets:** (a) all listed above (recommended); (b) goal lines, double chance
   and draw no bet only.
2. **Their gate:** (a) dev and window (i), as P3b-1 (recommended); (b) dev only.
3. **Pages:** (a) the market switcher (recommended: every market fits at phone width);
   (b) every market in every row (too wide for a row: on desktop only).
4. **Odds for bets and edge:** (a) normalise every served market from the stored payloads
   (recommended); (b) keep 1X2, O/U 2.5 and BTTS.
5. **C2 half-time markets (Part 3):** (a) design and test them after Parts 1-2
   (recommended); (b) not now.

### Part 1 built and judged (2026-11-30)

- **Built:**
  - `adatta/sim/derived.py`: every derived market from a matrix or per-draw matrices, and
    which selections came in.
  - `adatta/eval/derived_markets.py`: checks 2-5, per market, dev and window (i).
  - `harness.walk_forward(keep_matrix=True)` keeps Phase 1a's matrices for C2. The fit
    fingerprints don't cover `harness.py`, so no refit is touched.
  - `tests/test_derived_markets.py` (12).
- **Inputs:**
  - The bundles: P3b-1's stored matrices (`local-7d419a7` dev: 19,254 matches;
    `local-81f6449` window (i): 1,247, kickoffs to 2026-11-24).
  - C2: Phase 1a's walk-forward run locally (dev 10,780 warm top-flight matches, window
    799).
  - Reports (metrics only): `reports/derived_markets/{bundles,c2}.md`.

**Part 1 result: the five bundles, 16 of 26 markets pass** (register row 53):
- **Pass:**
  - O/U 0.5 and 4.5; double chance; draw no bet;
  - Asian handicap −0.5, +0.5, +1.5, +2.5; European handicap +1;
  - home team total 1.5 and 2.5; away team total 0.5, 1.5 and 2.5; home clean sheet;
  - correct score (judged on its 1X2 × exact-total table).
- **Fail, each on dev calibration** (every one is better than the base rate, and every
  window (i) check passes):
  - O/U 5.5 (0.0063 against 0.0061); exact total goals; Asian handicap −1.5 and −2.5;
  - European handicap −1; home total 0.5 and away clean sheet (the same event: the home
    side failing to score, ECE 0.0162 against 0.0115);
  - win to nil; winning margin; odd/even (also no better than the base rate).
- **The pattern:** the failures sit in two places. The home side scoring nothing (predicted
  25.4%, happened 23.9%), and the home side winning by two or more (22.2% against 20.9%),
  while a one-goal home win is underrated (20.3% against 21.8%). Mean home goals are right
  (1.455 against 1.450), but the model's home goal count is more spread than the data
  (variance/mean 1.04 against 0.95; away 1.02 against 0.99). This is D20's finding: real
  goal counts are under-dispersed, and a Poisson-family likelihood can't go below 1.

**Part 1 result: the C2 leagues, 10 of 26 markets pass** (register row 54):
- **Pass:** Asian handicap −1.5, +0.5, +1.5; European handicap +1; home team total 0.5,
  1.5, 2.5; away team total 0.5; both clean sheets.
- **Fail:** the rest, mostly on dev calibration. The Phase 1a point fits carry no parameter
  uncertainty, so their probabilities are too sharp in the tails. Every market still beats
  the base rate on dev except O/U 0.5, O/U 5.5 and odd/even.

Nothing is tuned and no market is re-judged: a failing market is not served, and says why
on the match page.

**Next (Part 1 serving, then Part 2):**
- Write the passing markets at every milestone (`serve`, `c2_serve`): with 90% intervals
  for the bundles, as point forecasts for C2.
- Then the market switcher and every served market's odds.

### Part 1 served (built 2026-11-30, live once pushed)

- **`config/derived_markets.yml`:** the markets that passed, per scope, generated from the
  two verdicts (bundles 16, C2 10). Never edited by hand.
- **Five bundles (`serve.run_projection`):** every new milestone of a league fixture writes
  the bundles' passing markets from the same per-draw matrices as its 1X2, with 90%
  intervals. Cup ties get none: D81 judged league matches.
- **C2 (`c2_serve.markets`):** the C2 list, as point forecasts.
- **Traceability:** each projection run records the list's hash
  (`component_versions["derived"]`).
- **Coherence:** the match page's check recomputes the derived markets too (`views.recompute`,
  the C2 view), so every stored row is still checked to 1e-9.
- **Match page:** a "More markets" block under the main markets. Handicaps are labelled as
  the home side's line, correct score shows its six likeliest scores (the heatmap has the
  rest), and every selection is marked when it came in.
- **Forward only:** milestones written before the push keep the markets they had; the
  derived markets appear from the next milestone of each fixture.
- **Tests:** the serving tests count the new rows (a league fixture gets them, a cup tie
  doesn't); the full suite passes (759).

**Next:** Part 2, the market switcher on fixtures, played and in play, then every served
market's odds for bets and edge.

### Part 2: the market switcher (built 2026-11-30)

- **API:** `?markets=goals|half|score|result|team` on `/api/fixtures`, `/api/played` and
  `/api/live` adds that group's served selections, from each row's own milestone, as
  `extra` (`views.MARKET_GROUPS`, `group_selections`, `group_rows`). Correct score and HT/FT
  send their three likeliest. Without the parameter nothing changes, so the default pages
  are as light as before.
- **Pages:** fixtures (with in play) and played get a "Markets" switcher: Main, Goal lines,
  Half time, Correct score, Double chance & handicaps, Team goals. The choice is in the
  address.
  - A group replaces the five market columns with one wrapping strip of chips, one per
    market, each selection's 90% interval and fair odds in its hover.
  - A selection that came in is green with ✓ (played).
  - A row without the group says "Not forecast for this competition", and its hover says
    why (half time: the five bundles' league matches only; derived markets: where each
    passed D81).
- **Played:** a "scores so far" table for the group's markets, ours alone (mean log loss
  per match, 95% interval); no market comparison until their odds are parsed.
- **Live check:** goal lines on all 368 upcoming fixtures, half time on 236. The derived
  groups are empty until the push: no milestone has written them yet. The fixtures
  endpoint takes about 14 s over its full two-week horizon with or without a group (the
  page's three-day default asks for far fewer). No sideways scroll at 1366 or 375 px.
- **Tests:** `tests/test_played_view.py::test_the_market_switcher_groups`.

**Left of D81:** every served market's odds, parsed from the stored payloads, for the bets
and edge pages (and then each group's comparison with the market).

### Part 2: odds for every served market, and the main markets' format (2026-11-30)

Owner: "keep the format similar to the way we are showing main markets. this will need odds
so proceed with that", then "Compact summary table" (every bookmaker's price would have
added about 2.5 M rows, ~400 MB, and ~95 MB a week).
- **`odds_summary` (migration 0022, run by the owner):** one row per capture and selection of
  a served market beyond odds_snapshot's three: the bookmakers quoting it whole, their mean
  margin-free probability, mean and best quoted odds, Pinnacle's odds and probability.
  Every bookmaker's price stays in the raw payload.
- **Back-filled 2026-11-30 (after the owner ran 0022):** 4,360 captures, 388,151 rows, 89 MB,
  no payload missing (about 89 rows per capture, more than the 59 estimated: correct score
  keeps 36 cells). Correct score is de-margined over every quoted score but stored only to
  5-5, as served; the first 20 trial captures keep a few scores beyond 5-5, never read.
- **Checked live:** goal lines 252 of 270 selections and half time 136 of 136 carry the
  bookmakers' quote; in the browser the half-time group shows "mkt @" on all 119 cells and
  ▲ on 79. Result variants, team goals and correct score fill in after the push, when the
  capture tick first writes our forecasts for them.
- **Mapping (adapter only):** `api_football_capture.parse_extra_odds` maps 13 provider bet
  types to our names (goal lines, double chance, "Home/Away" as draw no bet, Asian handicap
  with the home side's line, "Handicap Result" as the European handicap, exact score,
  first-half winner, HT/FT, first-half goals, team totals, clean sheets), served lines only.
- **Summary (`adatta/capture/odds_summary.py`):** proportional de-margining per bookmaker;
  double chance scaled to 2 (its selections overlap); correct score scaled over the quoted
  scores (no bookmaker quotes "any other": an approximation).
- **Written:** by the capture tick for every new capture, and back-filled from the stored
  payloads by `adatta odds-summary-backfill` (resumable, new rows only, 0 API requests).
- **API:** each switcher selection carries `mkt` (p, mean, best, books): the last summary
  row before now (fixtures), before kickoff (in play, played) or in the Decision-at window
  (played). Over/under 2.5 comes from the main market line. `market.py` stays the only
  module that reads odds.
- **Pages:** each selection is the main markets' cell (label, probability, interval, fair
  odds, bar) in the same five columns, wrapping onto more lines; ▲ and "mkt @" where the
  bookmakers quote it; a two-way market shows the side we rate above the market, else the
  one that came in, else over / yes / home (as Goals 2.5).
- **Tests:** `tests/test_odds_summary.py` (4).

**Also fixed:** the warm twins (D75's shadow) failed on 2026-11-30 in every bundle. A read
transaction sat idle through the ~8 min fit and Neon ended it. `warm_serving.twin` now
reads everything from its rows before committing. The missed twins are fitted on the next
serve run after the push.

**Bets and edge over every market (2026-11-30, D81 done).** Both pages take the market
switcher (`?markets=` on `/api/bets` and `/api/edge`). A group's bets are every selection we
forecast above odds_summary's consensus, at its mean or best odds, settled on the 90-minute
score (`derived.came_in`); half-time markets settle on the half-time score (none without
one), and draw no bet on a draw is void (the stake returned). The edge view reads the same
§15 definitions from the summary (`clv.summary_selections`): the decision is the last capture
from 6 h before the forecast to 30 min after, never after kickoff; the close the last at or
before kickoff; sharp is Pinnacle's own. O/U 2.5 stays priced from odds_snapshot, as in the
main view (checked: the goal-lines bets on 2.5 equal the main ones, 284 of 284). The
calibration cross-check stays on the five main outcomes of the same matches, and the
pre-registered edge test (O8) on its own markets. First read (last forecast before kickoff /
T-24h consensus): goal lines 852 bets on 284 matches, edge CLV −5.4% on 567 selections; half
time 517 bets on 90 matches, CLV −10.6% (thin). Correct score, result variants and team goals
have no played match yet: their forecasts are written from the push of 59112dd on. The played
page's half-time cells and scores now settle on the half-time score too.

## Backtest explorer (spec §16.11, wave 1; D88, approved 2026-12-02)

Owner, 2026-12-02: "Approve D88": (1) (a) the five's runs, (2) (a) the opened holdout shown and
labelled, (3) (a) Phase 1a where stored plus any run, (4) (a) live stays on the ops page.

**Job (§16.1):** investigate calibration by segment, for the operator. §16.11 asks for
slicing by league, market, metric, evaluation span, team level and confederation, the
naive-baseline overlay on every chart, and a per-segment breakdown table that makes §14.1's
regression warning actionable ("one aggregate hides regressions").

**What exists to explore (surveyed 2026-12-02).**
- `backtest/parts/<run>/` in R2: 35 walk-forward runs of the five bundles in one row format
  (one row per match: as-of, forecast 1X2 / over 2.5 / BTTS, scores for 1X2 log loss,
  Brier and RPS, OU 2.5 and BTTS log loss and Brier, total-goals CRPS, refit diagnostics,
  cold start). 30 runs are dev 2019-2023 (Phase 1b variants, the Phase 2 context groups,
  the sensitivity and timing reruns); 4 are the opened Phase 1b holdout 2024-2025; 1 is
  2026.
- The Phase 1a dev report (`reports/baseline/20261105T162900Z/predictions.parquet`, local
  and git-ignored): 19,254 matches x {Dixon-Coles, league Poisson, base rate}.
- Elsewhere, in their own formats: C2, cups, internationals, UEFA, half split, cards,
  corners, scorers. Their verdicts are in `docs/TEST_REGISTER.md`.
- Live: production against its floor on played matches is P4-d, on the ops page.

**Not shown, ever:** a window registered and not read (TEST_REGISTER "Open": O1-O8, the
shadow tables). The explorer reads `backtest/parts` and the Phase 1a report only, and
refuses a run with a season inside a locked holdout whose opening marker
(`backtest/holdout/opened*.json`) is absent.

### Acceptance test (stated before building)

1. **Equal to the recorded verdicts.** For each run named in a gate result, the explorer's
   paired difference against that gate's reference (rel and 95% interval, by
   `backtest.compare` / `harness.paired`, the gate's own arithmetic) equals the recorded
   number to the printed precision. Checked on three: the Phase 1b holdout (run
   42983498620: log loss -0.48% [-0.76%, -0.20%], RPS -0.75%), one dev pass and one dev
   fail from the register. Any mismatch blocks the build.
2. **Slices add up.** Facets: league, bundle, season, market (1X2, OU 2.5, BTTS, total
   goals), metric (log loss, Brier, RPS for 1X2, CRPS for the total), evaluation span
   (dev, opened holdout, or a date range), team level and confederation. Each segment's n
   sums to the slice total; cold-start matches are a separate segment, out of the
   headline by default (§14.2). Team level comes from `team.team_level`; confederation
   from `competition.country` by a fixed map. In today's rows each has one value (senior,
   UEFA), and the facet says so rather than hiding.
3. **The naive overlay on every chart, without leakage.** The naive baseline is the
   league's base rate as of each row's as-of: training rows with kickoff plus the result
   lag at or before the as-of, the same window as the run. On dev it equals the Phase 1a
   report's `base_rate` rows to 1e-9. Unit-tested on a synthetic world, including a row
   whose own result would change the rate if leaked.
4. **The breakdown table makes regressions actionable.** For the chosen run, reference
   and metric, one row per segment: n, mean score of each, the paired difference with its
   95% interval, and a flag where a segment is worse by more than 1.0% (D18's segment rule)
   or under the data-sufficiency threshold (P4-e's). Sorted worst first.
5. **Uncertainty is never dropped (§16.1).** Every difference shown has its interval;
   every chart's series has a band or the table beside it does.
6. **Charts:** the score over time (monthly, with the naive and the reference overlaid),
   and a reliability diagram per outcome (predicted vs observed by decile, with the
   naive). Read-only; no control changes a stored row.
7. **The repo stays metrics-only.** Rows are read from R2 (the Phase 1a report uploaded
   there once); the API is local; nothing match-level is written to the repo or logs.
8. **Fast enough:** a run's rows load once per API process (about 3 MB each); a slice
   answers in under 2 seconds locally.

### Owner choices (D88)

1. **Scope.**
   - (a) The five bundles' harness runs and the Phase 1a report; the other experiments are
     listed with their register verdicts, not sliced **(recommended)**. One row format,
     so one tested path.
   - (b) Also convert C2, cups, internationals and the half split into the row format
     first. More coverage; several converters, each needing its own equality check.
2. **The opened Phase 1b holdout (2024-2025).**
   - (a) Shown, labelled "opened holdout: read-only, never for tuning" **(recommended)**.
     It is spent (no re-judging), and a challenger is judged on dev and live windows.
   - (b) Hidden, so slicing it can't shape a later idea.
3. **Reference beside the naive baseline.**
   - (a) Phase 1a wherever it is stored (dev from the report; the holdout's recomputed
     once by the harness's Phase 1a and stored in R2), plus any run as the user picks
     **(recommended)**.
   - (b) The naive baseline only.
4. **Live period.**
   - (a) Stays on the ops page (P4-d); the explorer is backtests only **(recommended)**.
   - (b) Store P4-d's per-match rows and add "live" as a span.

### Built 2026-12-02

`adatta/eval/explorer.py` (reports, the guard, the naive baseline, slices, the checks),
`adatta/api/backtests.py` with `/api/backtests` and `/api/backtests/{stamp}`, the page
`web/app/backtests` ("Backtests" in the top bar), and `tests/test_explorer.py` (9 tests).
Disclosed against the draft:
- **The unit is the assembled report, not the raw parts.** `backtest/reports/<stamp>/`
  holds each gate's `predictions.parquet` (its challengers and Phase 1a on the same plan)
  with the recorded `compare_*.csv`, `vs_*.csv` and `gate.json`. So Phase 1a on the opened
  holdout was already stored, and no recompute was needed (choice 3). R2 has 41 reports:
  34 shown (32 dev, the Phase 1b and Phase 2 holdouts), 7 not: 6 cover the C2 bundles
  (choice 1; they are in the same row format, so adding them later is a scope change only)
  and 1 scores 2026 (the live period, choice 4). The page lists each with its reason.
- **Acceptance 1, equal to the recorded verdicts:** `python -m adatta.eval.explorer verify`
  recomputes every all / bundle / league / cold-start row of three recorded CSVs (136
  rows each); the largest difference is 3e-17 and every n is equal.
  - Register row 9, the Phase 1b holdout: log loss -0.48% [-0.76%, -0.20%], RPS -0.75%.
  - Row 3, 1b vs 1a on dev (fail): log loss +0.03% [-0.05%, +0.11%].
  - Row 17, G7 style vs 1b on dev (pass): total CRPS -0.12% [-0.18%, -0.06%]. The
    register prints the upper bound as -0.05%; the recorded CSV has -0.057%, so that is
    the register's rounding, not a difference.
- **Acceptance 3, the naive baseline:** `naive-check` reproduces the Phase 1a report's
  `base_rate` rows exactly (19,254 rows, every probability and metric, difference 0). That
  report was scored with a 10-goal cap, before the cap rose to 15 (2026-11-06 09:05); every
  report in R2 is later, so the explorer's naive uses the config's 15. Its rows are now in
  R2 (`backtest/phase1a/20261105T162900Z/`), not the repo.
- **Acceptance 4's "small" flag:** the draft named "P4-e's data-sufficiency threshold", but
  that is the cold-start rule (10 prior matches), which these segments already apply. A
  segment is flagged small when a 1.0% regression is not detectable at 80% power (2.8 sd /
  sqrt(n), GATE_POLICY's power statement). The detectable change is shown per segment.
- **Team level and confederation:** every match in these reports is senior and UEFA. The
  facets show the one value and say so. A side with no `team.team_level` shows "unknown",
  never a guess.
- **Acceptance 8, speed:** a report's first slice takes 2-3 s (rows from R2, the naive
  baseline, once per API process); later slices 0.1-0.25 s.
- **Charts:** the axis of the monthly chart follows the three lines. A thin month's wide
  band (the summer break) is clipped rather than squashing the rest. In the reliability
  chart, tenths with under 20 forecasts are dots, not joined to the line.

## Backtest explorer, widened (D143; drafted 2026-12-18; approved 2026-12-18; built 2026-12-18)

Owner, 2026-12-18: "Draft D143", then "Approve D143": (1) (a) the five and the six C2
reports, (2) (a) a filterable table with the open tests beside it, (3) (a) no per-check
detail. Amends D88 (1).

**Why.** D88 scoped slicing to the five bundles. Two things have changed since:
- **Six C2 reports sit in R2 in the explorer's own row format** (`backtest/reports/`
  20261126T000658Z, T053938Z, T090420Z, T112721Z, T141356Z, T191651Z). The page lists them
  under "Reports not shown" with the reason "outside the five bundles (D88 (1))". D88's
  build note already said adding them is a scope change only.
- **The register has grown to 81 closed tests** (C1, C2, the waves, cups, internationals,
  women, cards, shots, play-offs and others). The page shows them as one collapsed list at
  its foot, unfiltered, and not the 32 open (registered, unread) tests.

**What was looked at (2026-12-18).** R2 holds 47 stored verdict files outside the five's
reports. Most record `passed` and a pass/fail per named check, but in about a dozen shapes.
They cover only about half the register: C2's and the waves' verdicts, play-offs, rates,
selection, formation, goal walk and the extra cups have none in R2. Register rows almost
never cite their run ids (1 of 10 tried), so linking a stored verdict to its row would need
a hand-kept index.

### Owner choices

1. **What can be sliced.**
   - (a) The five bundles and the six C2 reports **(recommended)**. One row format, one
     tested path; the guard (no season inside a locked holdout without its opening marker)
     and D88's labels apply unchanged.
   - (b) The five only (D88 as it is).
   - (c) Also convert the other tests' predictions (C1, cups, internationals, half split,
     ...) into the row format. About a dozen converters, each needing its own equality
     check; several days.
2. **The register on the page.**
   - (a) A table, open by default: one row per closed test (date, item, window, result,
     verdict), filterable by verdict (pass / fail), window (dev / holdout / live) and text.
     The open tests are listed beside it (id, item, window, when it is read), with no
     score, because none exists yet **(recommended)**.
   - (b) The same table, closed tests only.
   - (c) As now.
3. **Per-check detail from the stored verdict files.**
   - (a) No: the register's result column says what each read found **(recommended)**.
   - (b) Yes: show each stored verdict's checks next to its register row, through a
     hand-kept index of the 47 files. It covers about half the tests and must be kept up to
     date by hand.

### Acceptance test (stated before building)

1. **Equal to the recorded verdicts, C2 too.** `python -m adatta.eval.explorer verify` adds
   one C2 report: its explorer paired differences equal its recorded `compare_*.csv` /
   `vs_*.csv` to the printed precision, every n equal. Any mismatch blocks the build.
2. **The guard holds.** No report with a season inside a locked holdout whose opening
   marker is absent is listed; the live period stays off the page (D88 (4)). Tested with a
   synthetic C2 report in each case.
3. **The register table is the file.** Every closed row of `docs/TEST_REGISTER.md` appears
   once, its cells unchanged; each filter keeps exactly the rows it names (tested); open
   rows carry no score field.
4. **Nothing else changes:** the five's reports slice as before (the existing tests pass),
   and the repo stays metrics-only.

**Cost.** About a day: the scope change and its verify case (half), the register table and
its filters (half). 0 API requests.

### Built 2026-12-18

`adatta/eval/explorer.py` (`classify` / `Store` take the bundles that may be sliced; a holdout
opens through the manifest's own `opening`, and a report with a C2 bundle only through C2's
marker; the naive baseline takes each bundle's leagues; `open_register`, `window_kind`,
`verdict_kind`), `adatta/api/backtests.py` (the five and C2), `adatta/api/schemas.py`
(`BtOpenRow`, the kinds), `web/app/backtests/page.tsx` (the register section), 3 new tests in
`tests/test_explorer.py`.
- **Acceptance 1:** `python -m adatta.eval.explorer verify` adds two C2 reports, the C2
  holdout (20261126T191651Z) and a C2 dev run (20261126T000658Z): 136 rows each, largest
  difference 7e-18, every n equal. The C2 holdout reads 1X2 log loss -0.38% [-0.81%, +0.06%],
  RPS -0.50% [-1.18%, +0.18%], as recorded.
- **Acceptance 2:** 43 reports shown (37 before), the one live-period report still not.
  Tested: a C2 holdout is refused through the five's marker, and a C2 holdout naming no
  opening is refused even with every marker present.
- **Acceptance 3:** 81 closed rows and 32 open rows, each once, cells as in the file
  (tested against the file itself). Windows: 71 dev, 4 holdout, 3 live, 3 other ("as row
  N" twice, one span 2019 to July 2026). Verdicts: 38 pass, 40 fail, 3 partly passed.
- **Found while building:** the C2 holdout's read (2026-11-26, run 45837877281, rejected in
  all eight top flights) has no row in the register; it is recorded in BEYOND_LEAGUES_PLAN
  "(g) result". Not added here: the register is append-only and a new row is the owner's
  call. Added as row 82 the same day (owner: "Add the row").

## Team profile (spec §16.9 team part, wave 2; D89, approved 2026-12-02)

Owner, 2026-12-02: "Approve D89": (1) (a) the five's teams now, (2) (a) cached refits from 2016
plus the live ones, (3) (a) log-rate relative to the league average, plus rank.

**Job (§16.1):** inspect a team's strength trajectory and current parameters, for analysts.
§16.9 asks for: a strength trajectory with the interval widening at season transitions and
manager changes; current parameters (attack, defence, home advantage, form, level and
Q_league context); recent normal-time form; manager context with formation tendencies; for
national teams, the squad-offset history.

**What exists (surveyed 2026-12-02).**
- The champion (`phase1b_strength_open_xg`, five bundles) stores, per refit, each team's
  posterior draws of attack and defence at the last step (`attack_last`, `defence_last`,
  400 draws), the team and league home advantage, and the league means. A refit keeps no
  path, so a trajectory is the sequence of refits: what the model believed each week, with
  no hindsight.
- The champion's spec has about 300 cached refits per bundle in R2 (`backtest/a215d52e.../`),
  2016-08 to 2026-11, mostly weekly (gaps of 2-4 weeks in places, longest 10-11 weeks over
  summers). They hold draws only. The team order is rebuilt from the training window
  (`team_strength.prepare`, the code that built them). Live refits (26 passing since
  2026-11-09) store their team order.
- In the production model: the season reset (D21: the walk widens for 16 weeks at a season
  start). Not in it: manager-change widening (failed, PHASE1B row 6), AR(1) form (failed),
  Q_league (C1 failed). Lineups carry the formation and coach; `manager_tenure` has the
  spells.
- C2 teams are served by Phase 1a point fits (D54): no intervals. National teams by
  Stage D.

### Acceptance test (stated before building)

1. **The latest point is what is served.** A team's current attack, defence and home
   advantage equal those the match page's decomposition reads from the same live refit, to
   1e-12.
2. **The team order is right or the refit is dropped.** At every as-of where a cached
   refit and a live refit both exist, the rebuilt team order equals the stored one. On any
   cached refit, the rebuilt order must have exactly as many teams as the draws; otherwise
   that refit is left out and counted. A strength is never attributed to the wrong team.
3. **No hindsight.** Each point is one refit's posterior, fitted on results observable at
   its as-of. Unit-tested: a result planted after an as-of moves no earlier point.
4. **Intervals always (§16.1).** Every point carries its 90% interval (5th-95th percentile
   of the draws). The chart marks season starts (the reset widens the band) and manager
   changes from `manager_tenure`. The page says manager-change widening is not in the
   production model.
5. **Not available, said so (principle 8).** Form (AR(1) failed), Q_league (C1 failed) and
   manager-change widening show "not in the production model" with the reason. A team with
   fewer than 10 training matches in a refit is marked prior-dominated at that point (the
   cold-start rule).
6. **Recent form and manager context from stored rows.** The last 10 league matches with
   90' scores (from `match_result`). The current coach and the start of the spell. The
   formation counts over the spell's lineups (`lineup_snapshot`). Nothing is fetched from
   the API.
7. **Fast enough.** The history is a summary table (team x as-of: mean and 5th / 95th
   percentiles), built once from the cache. A team page answers in under 1 second. The
   table grows when the Monday refit passes, and that refit's row equals its live
   draws' summary.
8. **The repo stays metrics-only:** the summary table lives in R2.

### Owner choices (D89)

1. **Teams.**
   - (a) The five bundles' teams now, with intervals; C2 (point fits only) and national
     teams (Stage D, squad-offset history) as later items **(recommended)**.
   - (b) All three now, C2 labelled "point estimate, no interval".
2. **History.**
   - (a) The cached refits from 2016 plus the live ones, each as the model saw it then
     **(recommended)**. This covers seven seasons and the opened holdout. It is checked by
     item 2.
   - (b) Live refits only (from 2026-11-09): four weeks of points so far.
3. **Scale.**
   - (a) Attack and defence on the log-rate scale, relative to the league average, as the
     match page's decomposition shows them, plus each team's rank in its league at each
     point **(recommended)**.
   - (b) Expected goals against an average league side at a neutral venue (easier to
     read; one more transformation to test).

### Built 2026-12-02

`adatta/sim/team_profile.py` (the summary, the cache reader, the team-order check, the
merge), `adatta/api/teams.py` with `/api/teams` and `/api/teams/{id}`, the pages `/teams`
and `/teams/[id]` ("Teams" in the top bar), the match page's team names linked to their
profiles, and `tests/test_team_profile.py` (5 tests).
- **The history table** (`python -m adatta.sim.team_profile build`, about 2 minutes) is in
  R2 at `teams/history/v1/`. It has 1,553 refits (1,537 cached, 26 live, 10 as-ofs in
  both, where the live one is kept) and 74,387 team rows over 290 teams, from 2016-08-15 to
  2026-11-30. No cached refit was dropped: every rebuilt order has one team per row of its
  draws.
- **Acceptance 2:** at all 10 as-ofs with both a cached and a live refit, the rebuilt team
  order equals the live refit's stored order. Before 2026 there is no live refit to check
  against. There, the guard is the count, plus the rebuild being the same code
  (`team_strength.prepare`) on the same rows. A later correction to a past match's teams
  would change the count and drop that refit, not misattribute it.
- **Acceptance 1** is unit-tested against `views.decompose` on the same draws: attack, the
  negated "Opponent defence", and home advantage (league plus team), to 1e-12.
- **Acceptance 7:** a refit newer than the table is summarised from its live draws when
  the API next refreshes (at most hourly). Only refits after the table's last as-of per
  bundle are loaded. Timing: the first `/api/teams` takes 1.5 s (the table), the first
  profile 1.0 s (the formation table), later profiles 0.5 s. Rebuilding the table now and
  then keeps the first load short.
- **Formations** come from the stored lineup table (`players/lineups/v1`, to June 2024)
  and the captured lineups (`lineup_snapshot`, from November 2026). The page says how many
  of the spell's matches have one: Arsenal under Arteta, 223 of 340. 2024/25 to October
  2026 is a gap in the stored lineups.
- **Not in the production model,** with the run that decided it: form (AR(1), run
  42267331196), Q_league (C1, D45) and manager-change widening (run 42367775370). Manager
  changes are still marked on the chart.
- **Team links:** every match page links both sides. A team outside the five (C2, cups,
  internationals) gets a page saying profiles cover the five bundles for now.

## Dashboard pages on Discord (D90, approved 2026-12-03)

Owner, 2026-12-03: "Approve D90": (1) (a) matchday fixtures plus Tuesday's ops, played and
edge pages, (2) (a) screenshots of the real pages, (3) (a) a new `DASHBOARD_WEBHOOK_URL`.

Owner, 2026-12-03: "can you make dashboard pages available on discord"; then chose
**scheduled posts** (not a bot, not hosting) for **their own use** (a private channel).

**Job:** read the dashboard's main pages on a phone, in a private Discord channel, with the
Mac switched off. The site stays local-only (owner decision 2026-11-11): nothing is hosted,
and no link in a post points at it.

**How (proposed).** A new workflow, `discord.yml`, on GitHub Actions (public repo: free
minutes). Each run starts the read-only API and a production build of the web app on the
runner, against Neon and R2 through the existing secrets. It opens the chosen pages in
headless Chromium (Playwright) at phone width, screenshots them, and posts each image to a
Discord incoming webhook with one line of text: the page, the competition or day, and when
its numbers were made. 0 API-Football requests.

### Acceptance test (stated before building)

1. **What is posted is what is served.** Each image is the dashboard page itself, rendered
   by the same API and web code at post time; nothing is drawn a second way. The text line
   carries the latest refit's as-of and the newest milestone's time on that page.
2. **Stale is said, never posted as current.** If the champion's latest passing refit is
   more than 8 days old, or a matchday's fixtures have no milestone yet, the post says so
   in place of the image (principle 8).
3. **Pre-match only.** A matchday post is made before that day's first kickoff and shows
   the latest milestone generated before the post; nothing is edited after kickoff.
4. **The public log stays metrics-only.** Actions logs carry counts only (pages rendered,
   images posted, bytes, HTTP status). Never a team, a number, a screenshot or the webhook
   URL; screenshots are never uploaded as run artifacts.
5. **Within Discord's limits.** At most 10 images per message and 10 MB per image; a
   day's posts go in one thread; a 429 is retried after the `retry_after` Discord gives.
6. **Fails visibly.** A failed run or post alerts through `ALERT_WEBHOOK_URL` (P4-a) with
   the run link.
7. **Free and light.** No paid service. One run takes under 10 minutes. Neon reads are a
   few queries per page, small beside the 15-minute capture.
8. **Tested.** Unit tests of the poster with a mocked webhook: batching, the size limit,
   a 429 retry, the stale message, and a log line that names no team.

### Owner choices (D90)

1. **Pages and cadence.**
   - (a) **Matchday morning** (06:00 UTC, on days with fixtures): that day's fixture
     list, one image per competition, in a thread for the day. **Tuesday**, after the
     Monday refit has passed: the operations page, last week's played page (forecasts
     against results) and the edge page **(recommended)**.
   - (b) As (a), plus every match page of the day (about 10 to 40 images on a weekend
     day).
   - (c) Tuesday only.
2. **Format.**
   - (a) Screenshots of the real pages at phone width (390 px), plus the one text line
     **(recommended)**: what you see is the page, with its intervals and labels.
   - (b) Discord text embeds built from the API's numbers: lighter, but a second
     rendering that must be kept in step with the pages.
3. **Channel.**
   - (a) A new webhook for a `#dashboard` channel, added as the secret
     `DASHBOARD_WEBHOOK_URL`, so alerts stay apart **(recommended)**. Your step: create it
     in Discord (channel settings, Integrations, Webhooks) and add the secret.
   - (b) The existing alert webhook.

### Built 2026-12-03

`adatta/api/discord.py` (plan, render, post; CLI `python -m adatta.api.discord matchday |
weekly [--day] [--check] [--dry-run DIR]`), `.github/workflows/discord.yml` (matchday 06:00
UTC daily, weekly Tuesday 15:00 UTC, and by hand), `tests/test_discord.py` (8 tests). The
fixture page takes `?from=&to=&competition=` in its address, and each competition's panel
carries `data-competition`. Playwright is in its own dependency group (`post`). Settings:
`DASHBOARD_WEBHOOK_URL` (secret), `DASHBOARD_TZ` (repository variable, the reader's time
zone; UTC when unset), `LIVE_FEED=off` (the runner's API never asks API-Football; the
in-play panel is not posted).

**Dry run (2026-12-03, local API and web app, in the Linux image).** Saturday 5 December:
89 matches in 18 competitions; 20 images and 1 note (the FA Cup: no forecast, with the
page's reason). Weekly for Tuesday 8 December: 17 images over the three pages. Every image
was looked at.

**Where the build differs from the acceptance text, and why.**
- **Stale rule (item 2):** the page's own rule, `serve.STALE_AFTER` (9 days), not 8, so
  a post and the page never disagree about staleness.
- **The text line (item 1):** forecasts are named by their milestone label, which names
  the refit they came from (for example "refit 11-30 00h (7)").
- **Threads (item 5):** a Discord webhook can open a thread only in a forum channel. Each
  day instead starts with a header message (the day, the match and competition counts).
- **Phone width:** the fixture lists render at 390 px. A page whose tables scroll sideways
  at that width (ops, played, edge) is widened just enough to show them whole, up to
  1,200 px; the images are at twice the pixel density, so they stay sharp when zoomed.
- **Tall panels:** cut where a row or block ends (a match is never split), at most 2,000
  px per image and 4 images per panel. The rest of a longer panel is named in a note, not
  posted.
- **Local rendering:** Playwright no longer supports Chromium on macOS 13, so the local dry
  run uses the project's Linux image (`adatta-model`, with `libatomic1`); GitHub's runners
  need nothing extra.

**Owner's steps before the first post.** (1) In Discord: create a private `#dashboard`
channel, then Edit Channel, Integrations, Webhooks, New Webhook, Copy Webhook URL. (2) In
the repository settings, Secrets and variables, Actions: add the secret
`DASHBOARD_WEBHOOK_URL`, and the variable `DASHBOARD_TZ` (an IANA name). (3) Push, then
run the workflow once by hand (Actions, discord, Run workflow).

## Player profile (spec §16.9 player part, wave 2; D91, approved 2026-12-03)

Owner, 2026-12-03: "Approve D91": (1) (a) a current line-only fit in CI every 28 days, (2) (a)
every stored player, rates for the ten, (3) (a) list, team squad and match lineups.

Owner, 2026-12-03: "Player profile" (after D90, from the two wave 2 views left).

**Job (§16.1):** inspect a player's rates, for analysts. §16.9 asks for: fitted rates against
the cold-start prior (how far real data has moved the estimate); position-code history; ramp
status; and, once those backlog terms exist, WOWY and cohesion partnerships. It also says
under-18 pages follow §18.3's privacy rule. The owner removed that restriction (D60,
2026-11-27): youth players are shown like senior ones. This is a standing owner decision
that departs from the spec, recorded in D60, not a new divergence.

**What exists (surveyed 2026-12-03).**
- **Appearances:** `players/appearances/v1` in R2, one row per player per team-match
  (starters and bench), every stored competition, 2016 to today (refreshed daily). Each
  row has minutes on the 90' scale, the provider's line (G/D/M/F) and grid slot, goals,
  assists, shots, key passes, tackles and cards. 103,815 players in `player`.
- **Rates (P3-d0, Layer 5):** passed on dev 2026-11-18 (run 44289602612). Per statistic,
  Poisson within a player with a Gamma(k, k) player multiplier, pooled to line and league:
  a player's posterior is closed-form given the fit, and the data weight Λ/(k + Λ) is
  exactly "how far real data has moved the estimate" (0: the cold-start prior; near 1: the
  player's own record). **But it was only ever fitted on dev (2016-2023, the ten bundle
  leagues): there is no fit as of today.** The slot-code variant needs the lineup table,
  which ends June 2024; the line-only variant needs only the appearances.
- **Ramps:** the P3-d0 table's definitions, as of any date: a new-club ramp (the first 5
  appearances for a club with none in the previous 365 days) and a return ramp (the first
  3 after 3 or more consecutive club league matches out of the matchday squad). On dev the
  ramp multipliers were near zero (-0.08 to +0.05 on the log scale).
- **Selection and minutes (P3-b, served):** `lineup_projection`, since 2026-11-20, 7,034
  players: P(start), P(bench), expected minutes for each upcoming match.
- **Status:** `player_status_snapshot`, live since 2026-11-05 (3,536 rows).
- **Not built:** WOWY and cohesion terms (backlog). Scorer forecasts (P3-e) wait for their
  live verdict (register, after 2027-06-15), as the match page says. Market values wait
  for the licensing review.

### Acceptance test (stated before building)

1. **The rates are the model's own.** A player's shown rate per 90, its 90% interval and
   the cold-start prior come from one fit's posterior: the prior is the cell rate for the
   player's line and league; the posterior is the Gamma update of that player's counts and
   exposure. Unit-tested against the model's own likelihood terms to 1e-12. The data
   weight Λ/(k + Λ) is shown beside each rate.
2. **No hindsight.** A fit uses only appearances final at its as-of (kickoff + the result
   lag), and the page states the as-of. Unit-tested: an appearance planted after the
   as-of changes nothing.
3. **Intervals always (§16.1).** Every rate has its 90% interval. A rate with data
   weight under 0.5 is marked "mostly the prior". A player outside the ten leagues of the
   rate model gets "no rate: outside the rate model's leagues", never an imputed one
   (principle 8).
4. **Positions from the record.** Line and grid slot per season, as shares of appearances
   with minutes. The counts add up to the appearances shown.
5. **Ramp status by the same code.** "New club, 2 of 5" or "returning, 1 of 3" as of now,
   computed by the P3-d0 table's functions. Unit-tested to match the table's flags.
6. **Selection and status from stored rows.** The next match's P(start), P(bench) and
   expected minutes from `lineup_projection`; the status history from
   `player_status_snapshot`. 0 API-Football requests.
7. **Not available, said so.** WOWY, cohesion, scorer forecasts and market value, each with
   its reason.
8. **Fast, and metrics-only in the repo.** Per-player summaries are built in R2; a page
   answers in under 1 second after the first load. Fits run in CI; logs carry metrics only.

### Owner choices (D91)

1. **Rates.**
   - (a) A current fit of the P3-d0 model, line-only, on the ten bundle leagues through
     today, run in CI (6 statistics, about 12 minutes), refreshed every 28 days (P3-d0's
     own grid), labelled "validated on dev, not judged live" **(recommended)**.
   - (b) The last dev fit's league and line levels (data to 2023) applied to each player's
     counts through today: no CI run, but levels three seasons old.
   - (c) No rates yet: the panel says so.
2. **Players.**
   - (a) Every player with a stored appearance (positions, appearances, ramps, status),
     with rates for the ten bundle leagues' players **(recommended)**.
   - (b) The ten bundle leagues' players only.
3. **Ways in.**
   - (a) A searchable player list, the team profile's squad (players with minutes this
     season) and the match page's lineups all link to the profile **(recommended)**.
   - (b) Search only.

### Built 2026-12-03

`adatta/sim/player_rates.py` (the current fit and its summaries; CLI `fit --table`, `due`),
`adatta/sim/player_profile.py` (seasons, slot codes, last squads, ramps; CLI `build`),
`adatta/api/players.py` with `/api/players?q=` and `/api/players/{id}`, the team profile's
`squad`, player ids on the match page's lineups, projected XI, pitch and absences;
`web/app/players/` (search, profile) and `web/components/PlayerRates.tsx`;
`.github/workflows/players.yml` (profile daily 05:40 UTC; rates on Wednesdays when the last
fit is 28 days old, or by hand); tests `tests/test_player_rates.py` (5) and
`tests/test_player_profile.py` (2).

**First fit (2026-12-03, as of 10:55 UTC; run locally in the Linux image, the same code the
workflow runs).** A live counts table through 2026/27 (built in 121 s), then the line-only
fit at 2,000 draws: six statistics, 244-385 s each, 7,917 players in training (7,776 for
goals), 7,923 with a rate. Every fit passes the inference gates (R-hat 1.002-1.003). Total
32 minutes. The data weight's median by statistic: goals 0.33, assists 0.25, shots on target
0.58, key passes 0.76, tackles 0.73, yellow cards 0.22. So the model leaves most players'
goal, assist and card rates close to the prior ("mostly prior": 70%, 80% and 94% of
players), and moves shots, key passes and tackles with the record: the rare statistics
carry little information per player, as the dev fits' large k said.

**Acceptance, as built.**
1. The shown rate equals `ev.predict`'s mean for the hypothetical next appearance to
   1e-12, the interval equals the Gamma posterior's quantiles (one draw, to 1e-9) and a
   large sample's (mixture, within 1%); the data weight and the posterior mean of θ
   satisfy θ = 1 - w + w Y / Λ (tests).
2. No hindsight: results planted after the as-of change nothing (test).
3. Every rate has its 90% interval; weight under 0.5 is tagged "mostly prior"; players
   outside the ten leagues' last 730 days get the reason, never a rate.
4. Positions: line counts per season from the provider's codes; slot codes by P3-c's
   `lineups.build` on all stored appearances (positional where the league-season passes
   the grid test, from 2022/23).
5. Ramps: a hypothetical next appearance appended and the P3-d0 table's own functions
   applied; matches the table's flags at every week of a test season (test).
6. Next matches from `lineup_projection` (P3-b), status from `player_status_snapshot`.
7. WOWY, cohesion, scorer forecasts, market value and rates by slot: said not available.
8. Summaries built in 27 s from 371 stored appearance files (461k season rows, 6,487
   active ten-league players with a ramp); a profile answers in about 0.4 s.

**Disclosures.**
- The fit window includes 2024/25 and 2025/26, the rate model's held-out seasons (as P3-e's
  live run does). This is a display fit: nothing is scored or chosen from it, and P3-d0's
  dev verdict is unchanged.
- Rates are by line, not slot (the slot variant needs positional grids for the whole
  window).
- Exposure counts league matches of the ten leagues only (cups, Europe and internationals
  are in the record, not the rates).
- `birth_date` is missing for many players in `player`; the age is then not shown.
- Local Docker needed no `.env` passing: the mounted repo's `.env` is read by the settings.

## Competition coverage (spec §16.7 "Competition management and coverage map", the spec's §16.6 view; wave 2; D92, approved 2026-12-03)

Owner, 2026-12-03: "Approve D92": (1) (a) all 79 grouped, (2) (a) read-only, (3) (a) bridges shown.

Owner, 2026-12-03: "ok proceed" (the last wave 2 view, after D91).

**Job (§16.1):** onboard and monitor competitions, for the operator. The spec asks for an
onboarding checklist per competition (adapter configuration, detected capability flags as
a confirm-or-override list, initial prior, refit tier, bundle), and a competition ×
capability grid (lineups, player stats, xG, corners, cards, half split) with coverage ratios
and last-audited dates, refit freshness, bundle membership and Q_league support status
(bridged or reputation-dominated), showing where continental or international data would
add the most calibration value.

**What exists (surveyed 2026-12-03).**
- **79 competitions** in `competition`: 13 top flights, 13 second tiers, 14 third tiers,
  17 cups (domestic and UEFA) and 22 national-team competitions. Each comes from a config
  file that says why it is loaded: `competitions.yml` (the five bundles, their cups, UEFA),
  `c2_competitions.yml`, `tier3_competitions.yml`, `national_competitions.yml`,
  `calendar_competitions.yml` (fixture calendar only).
- **The capability table** (`competition_source_capability`, §3.4): 7,698 rows for 67
  competitions, audited 2026-11-05 to 2026-11-27, with status (available / partial /
  absent / unknown) and coverage ratio per competition, season and capability. 12
  competitions have no audit row.
- **What serves each competition:** the champion for the five bundles, Phase 1a point fits
  for the eight C2 top flights (D54), the national model for national teams, Stage B for
  cups where a tie is forecast; the half split and cards where they passed. Refit freshness
  per model is on the operations page.
- **Q_league is not in production:** C1 (strength across leagues) failed its dev gate
  (D45). Bridging data does exist: matches where a league's clubs meet other leagues' clubs
  (UEFA competitions), stored for every season.

### Acceptance test (stated before building)

1. **The grid is the table.** Every cell (competition × season × capability) shows the
   status and coverage ratio of the open row of `competition_source_capability`, with its
   last-audited date; a competition-season with no row shows "not audited", never a guess.
   Unit-tested on a synthetic table: a closed (superseded) row is never shown.
2. **One source per answer.** Config membership comes from the config files the capture
   and backfill already load; the serving model and its latest refit from the same lookups
   the match and operations pages use. No second list is kept.
3. **What is stored, counted.** Per competition and season: matches, finished matches,
   results, and the share of finished matches with stored lineups, team statistics,
   xG, odds snapshots and referee, from the database. These are counts of stored rows, set
   beside the audit's coverage of the provider.
4. **Q_league status, said honestly.** "Not in the production model (C1 failed, D45)"
   for every league, and beside it the bridge count: matches the league's clubs played
   against clubs of other leagues in the last three seasons (UEFA competitions). A league
   with few bridges is labelled where continental data would add the most.
5. **Read-only.** No override or audit is triggered from the page (no API-Football
   requests); each checklist step shows its state and the command that changes it.
6. **Fast:** the grid answers in under 2 seconds (one grouped query per source, cached).

### Owner choices (D92)

1. **Competitions shown.**
   - (a) All 79, grouped by why they are loaded (bundles, C2, third tiers, cups, UEFA,
     national, calendar only) **(recommended)**.
   - (b) Only the modelled ones.
2. **Overrides.**
   - (a) Read-only: the checklist shows each step's state and the command or config line
     that changes it; overrides stay in the config files and the audit **(recommended)**.
     A write path (with the audit log of §16.7) is a later item.
   - (b) An override form now: needs a write API, a new table and an audit log.
3. **Q_league bridges.**
   - (a) Show the bridge count per league with C1's status **(recommended)**.
   - (b) State C1's status only.

### Built 2026-12-03

`adatta/api/coverage.py` (config membership, the open capability rows, stored counts,
bridges, the serving model; cached hourly), `/api/coverage` and `/api/coverage/{id}`; the
odds count is read in `adatta/api/market.py` (`matches_priced`, counts only) and reached
through `views.market_counts`, so odds stay in the one module the rule allows;
`web/app/coverage/` (overview and detail), `web/components/Coverage.tsx`, the "Coverage" nav
link; `tests/test_coverage.py` (4).

**As built, on 2026-12-03's data.** 79 competitions in eight groups: five bundles (10),
domestic cups (5), UEFA (3), C2 top flights (8), C2 second tiers (8, from
`config/c2_history.yml`, which the survey above missed), third tiers (14), national teams
(22), calendar only (9). Every competition sits in a config file. 12 have never been
audited: the three UEFA competitions and the calendar-only cups and super cups. Bridges over
the seasons 2024, 2025 and 2026 (the current one to date) for the top flights run from 50 (Danish Superliga) to 208 (Premier League); every
top flight is above the "bridged" mark of 30, every second and third tier has none. The
overview answers in about 4 s on first load, then in 0.02 s; a detail in 0.01 s.

**Acceptance, as built.**
1. The grid shows only open rows (`valid_to` NULL); "not audited" where none (test, with a
   superseded row underneath).
2. Membership from the config files capture and backfill load (a test checks every
   `*competitions.yml` and `c2_history.yml` is a group); the serving model and refit from
   `ops.champions`, the operations page's own lookup.
3. Stored counts per season from the database: matches, finished, results, team
   statistics, xG, matches with a stored price, referee and lineups seen live, and whether
   player appearances are stored (R2). **Narrowed:** referees and lineups are counted only
   where the live capture stored them (from November 2026); past referees come from the
   stored fixture-list payloads and past lineups from the match details in R2, which the
   page says and does not count.
4. Q_league: C1's failure (D45) on every league, the bridge count beside it (test).
5. Read-only: every checklist step names the command or config line that changes it; no
   request is made.
6. Under 2 seconds after the first load (4 s cold, one grouped query per source).

### Getting every tick green (owner, 2026-12-21)

Owner, 2026-12-21: "i want to work on getting full green ticks on all competitions we have at thw
moment. can we look into what is achievable and work on getting them?"

382 competitions, six checklist steps and nine capability cells each. A tick was missing for one
of four reasons:

1. **The page was wrong (fixed 2026-12-21, 0 requests).** It knew only the five bundles, C2 and the
   national model. It now reads every served family (`c2_serve.families`): 48 more leagues show
   their model, refit and bundle (League One, 8 of wave A, 19 of wave B, 20 women's); Serie C and
   the champions of the youth leagues and wave D show their model and "waiting for its live
   capture";
   the 12 regional cups show the national model (served since 9 December). History tiers and
   calendar lists show the model steps as "not needed", not as undone; that is not a tick.
2. **Never audited (fixed 2026-12-21).** 173 competitions had no audit and 28 more had an
   unaudited newest season. New: `adatta audit --newest`, each competition's newest unaudited season
   with a finished match. Run once: 201 seasons, 769 requests, no errors. No served forecast reads
   these rows for these competitions. Older seasons of the 173 stay unaudited (about 1,270 seasons,
   3,700 requests): the grid shows the newest only.
3. **No proven model.** Nothing to tick until a model passes:
   - Serie C, youth (8), wave D (19 and 15): from the capture queue of 26 December to about 23
     January, on the owner's word;
   - 35 leagues or tiers that failed their holdout: retested live, read once after 2028-07-01 (O14,
     O30, O40-O44; Malta after 2027-12-31, O15);
   - UEFA club competitions: C1 v3 is a trial until O4, first read after 2027-02-07;
   - women's internationals: no form has passed (D147);
   - the other countries' cups: D130 Part B's model check, not drafted yet. 51 cups, 33 of them with
     100 or more matches between two sides of a fitted league; the 27 super cups have at most 9.
4. **The provider doesn't have it.** "part" and "no" cells are measured from its payloads: most
   often xG, then shots, corners and player stats in smaller leagues. No setting or model changes
   them, and an audit is never edited to look better. The only route is another data source.

**Where it stands (2026-12-21):**
- **Checklist:** 194 of 382 competitions have every step done or not needed. The capture queue would
  add 45 (Serie C's 3 groups, youth 8, wave D 34).
- **Data cells:** all nine "yes" in 30 of 382. 39 more lack only xG. Of 3,438 cells: 1,470 yes, 580
  part, 1,361 no, 27 unknown (no finished match to sample yet).
- **Both:** 22 competitions.

**Rechecked 2026-12-22:** the same counts. Of the 188 incomplete checklists: 45 wait for the capture
queue, 143 have no passed model (78 other countries' cups: D151's dev test runs today; 47 leagues
and tiers retested live; 19 women's national teams; 4 UEFA; 3 play-off competitions, stored apart
from their league). No missing tick can be fixed by a setting or an audit now.

### Goals mark on the bets page (2026-12-22)

Served forecasts expect too few goals this season (Over 2.5 came in 57.7% against our 52.0% on 921
club matches; past dev seasons were within noise except 2023, when scoring rose). That flatters
draws, under 2.5 and BTTS no, so the bets page marks those club bets ⚠ with a note
(`views.goals_caution`), display only, until D110's live test (O17) has its first look read. No
forecast, bet or total changes.

## Team profiles for C2 and national teams (§16.9; D93, approved 2026-12-03)

Owner, 2026-12-03: "Approve D93": (1) (a) C2 history recomputed from 2016, (2) (a) top flights,
(3) (a) national cached refits from 2018 plus live.

Owner, 2026-12-03: "proceed" (the item left from D89 (1): "C2 and national teams as later
items").

**Job:** the D89 team profile for the eight C2 top flights' teams and the national teams,
which today open a "no profile" page. §16.9 asks, for national teams, for the squad-offset
history.

**What exists (surveyed 2026-12-03).**
- **C2 (D54):** Phase 1a, a deterministic Dixon-Coles point fit per bundle each Monday
  (`adatta.model.c2_live`): attack, defence and home advantage per team, no draws, so no
  intervals. 21 live refits stored (`serving/c2_phase1a/`), from 2026-11-23. No earlier
  history is stored, but `c2_live.fit_as_of` is the exact refit and is deterministic, so
  the weekly history from 2016 can be recomputed with the same code.
- **National (Stage D v1):** strength s (the attack-defence margin) and openness o per
  team, confederation effects, 400 draws per refit. The promoted model's (friendlies at
  1.0) walk-forward refits are cached in R2 (`national/refits/v1c/w1_s1/`): 365 refits,
  2018-12-31 to 2026-07-13, each with its team ids. Plus the live refits (one so far,
  2026-11-30). National refits happen only in weeks with a servable match, so the history
  has gaps between windows.
- **Squad offset:** not in the production national model (v1 is team-only, from
  results), so the spec's squad-offset history does not exist yet.

### Acceptance test (stated before building)

1. **The latest point is what is served.** C2: a team's attack, defence and home
   advantage equal the parameters `c2_serve` projects from (the same stored refit), to
   1e-12. National: strength and openness are the summaries of the served refit's draws
   (mean and 5th / 95th percentiles), to 1e-12.
2. **No hindsight.** Each point is one refit fitted on results observable at its date. The
   recomputed C2 history equals the 21 stored live refits at every shared date (params to
   1e-9), or that refit is dropped and counted; a test plants a later result and moves no
   earlier point.
3. **Intervals where the model has them, said where it does not.** National points carry
   90% intervals. C2 points are labelled "point fit: no interval (D54)", and the chart
   draws no band for them, never an invented one.
4. **Not available, said so.** National: the squad offset (v1 is team-only). C2: the same
   list as the five (form, Q_league, manager widening) plus the interval note. The national
   chart notes the gaps between international windows.
5. **Ranks:** C2 within its league; national within its confederation and overall.
6. **Fast and metrics-only:** summaries in R2, extended by new live refits; a profile
   answers in under 1 second after the first load.

### Owner choices (D93)

1. **C2 history.**
   - (a) Recompute the weekly Phase 1a refits from 2016 with the live code (point fits,
     no sampling; run locally), checked against the 21 stored live refits
     **(recommended)**.
   - (b) Live refits only (from 2026-11-23): a few points for now.
2. **C2 teams.**
   - (a) The top flights' teams (the ones forecast) **(recommended)**.
   - (b) Also the second tiers' teams, fitted in the same bundle but not forecast.
3. **National history.**
   - (a) The promoted model's cached refits from 2018 plus the live ones, each as the
     model saw it then **(recommended)**.
   - (b) Live refits only (one so far).

### Built 2026-12-03

`adatta/sim/team_profile.py` gains `build-c2` and `build-national` (with `summarise_c2`,
`summarise_national`, `c2_history`, `c2_check`, `merge_on`); `adatta/api/teams.py` serves the
two new kinds (`kind` "c2" / "national") and adds newer live refits hourly, as for the five;
the team page and chart draw no band for a point fit and show strength and openness for
national teams; tests (3 more in `tests/test_team_profile.py`).

**The histories (2026-12-03).**
- **National:** 366 refits (365 cached walk-forward refits of the promoted model plus the
  live one of 2026-11-30), 218 teams, from 2018-12-31; built in about 6 s.
- **C2:** 4,207 weekly refits recomputed with `c2_live.fit_as_of` (about 4 minutes) plus
  the 21 live refits, 340 teams, from 2016-08-15. **The check:** of the 21 live refits, 19
  equal their recomputation to 1e-9; two differ by up to 1.9e-9 in attack (Austria
  2026-11-23, Czechia 2026-11-30), with the same teams and training count but a different
  training hash: a stored row (most likely a kickoff time, which moves the time weights)
  changed after those refits ran. As acceptance 2 says, the served live refit is the one
  kept at those dates and the recomputed one dropped and counted (`c2_check.json`).

**Acceptance, as built.**
1. C2 terms are the fit's own parameters (attack, defence, the league's home advantage;
   the rates `dc.Params.rates` forms from them, test); national strength and openness are
   the draws' mean and 5th / 95th percentiles (test, 1e-12).
2. No hindsight: a result planted after the as-of moves no C2 fit (test); national points
   are the cached walk-forward refits, each fitted on its own window.
3. National: 90% band. C2: "point fit: no interval (D54)" on every tile and the chart, no
   band drawn.
4. Not available: national squad offset (v1 team-only) and separate attack / defence; C2:
   the five's list plus the interval note.
5. Ranks: C2 within its league; national within its confederation and overall. **Fixed
   while building:** C2 second tiers are loaded once a summer, so a club relegated in May
   still has a top-flight match as its last observed one; the current list and rank use
   the top flight's current-season fixtures instead (Eredivisie 18, not 21).
6. The list answers in about 3 s on first load; a profile in 0.6-1.0 s after the first load
   (2.8 s for the first C2 one, which reads the table).

## Knockout and tournament tracker (§16.10; D94, approved 2026-12-03)

Owner, 2026-12-03: "Approve D94": (1) (a) every tie, (2) (a) UEFA rules written now,
(3) (a) current and next rounds open, (4) (a) the page and a match-page strip.

Owner, 2026-12-03: "Draft D94" (the last of §16.1's four wave 2 views).

**Job:** follow every knockout tie and tournament in one place. §16.10 asks for one card per
tie showing its legs, the aggregate and the going-through breakdown (normal time, extra time
and penalties apart), with the tie's state made explicit (not started, leg 1 complete, a
single leg going to extra time), away-goals context where the rule has it, and group and
bracket probabilities for tournaments.

**What exists (surveyed 2026-12-03).**
- **Rules.** The five domestic cups have written rules by season and round
  (`config/cup_formats.yml`, Stage B0: legs, replays, extra time, away goals), and the
  ties are grouped by `knockout.group` (side A is the home side of the single match or of
  leg 1). National ties have their rules in `config/tournament_formats.yml` (`ties`), grouped
  by `sim/ties.group`. UEFA club knockouts have **no written rule**. CONCACAF Nations
  League rounds have none either (they need the regulations themselves).
- **Results** keep 90', extra-time and penalty scores separately (`match_result`), so
  aggregates and the way a tie was decided come from stored rows.
- **Ties now (2026/27):**
  - **Domestic cups:** Copa del Rey round of 64 (28 matches, 22 played); Coppa Italia
    round of 16 (8, 2 played, the rest to 26 Jan); Coupe de France round of 64 (32, on
    19 Dec); FA Cup first round proper (20, from 4 Dec); DFB-Pokal round of 16 (8, all
    played).
  - **National:** UEFA Nations League quarter-finals and play-offs A/B and B/C, 25-30 March
    2027 (12 ties).
  - **UEFA club knockouts:** none yet. The league phases end on 27-28 January; the
    knockout play-offs follow in February.
- **Served 90' forecasts on those ties:** the cups' A1 forecasts exist only where both
  sides play a league of the cup's bundle (Copa del Rey 5 of 28, Coppa Italia 4 of 8 so far,
  DFB-Pokal 8 of 8; none in the FA Cup's first round or the Coupe de France's round of 64).
  UEFA matches have none (C1 closed, D45; the C2 step 4 live gate reads after 30 June 2027).
- **Served going-through probability:**
  - **National ties:** yes (`Qualify`: P(advance) per side with its 90% interval, and the
    path: normal time or aggregate, extra time, penalties). First written at the milestones
    after the national refit of 15 March 2027.
  - **Domestic cup ties: no, and none is computed for this page.** B3's P(advance) on
    2026/27 cup ties is the Stage B live window (D63, `config/cups_live_gate.yml`): no B3
    score on 2026/27 has been computed, and the window is read once after 15 June 2027.
    Showing B3 on the tracker before then would be reading the window early. The card says
    so instead.
  - **UEFA ties:** no (no 90' forecast to build one from).
- **Tournaments:** the national tournament pages (`/tournament/[key]`: group positions and
  bracket probabilities with their Monte Carlo SE) exist; no edition is live now. The UEFA
  league phase (36 teams) has no simulator, so no qualification probabilities.

### Acceptance test (stated before building)

1. **One card per tie, grouped as the models group them.** Cup ties by `knockout.group`
   (extended to unplayed matches), national ties by `ties.group`, UEFA ties by the same
   club grouping with their new rules. Side A is the home side of the single match or of
   leg 1. Tested on synthetic single, replay and two-legged ties, played and unplayed.
2. **The state is explicit.** One of: not started; leg 1 played (with the aggregate);
   level after 90' and going to extra time (single leg or leg 2); decided, with how (90' or
   aggregate, extra time, penalties, or replay); awaiting a replay. The aggregate and the
   way it was decided come from the stored 90', extra-time and penalty scores. Away-goals
   context shows only where the round's rule has away goals; otherwise the card says "away
   goals: not used". A round with no written rule is listed with its results and "no
   written rule", never a state the rule would decide. Tested state by state.
3. **Going through only where served.** National ties show the stored `Qualify` rows, equal
   to the match page's panel to 1e-12, with the 90% interval and the path summing to 1.
   Domestic cup ties show no probability and name the gate (D63, read after 15 June 2027);
   a test asserts the endpoint never calls B3 or reads a B3 score. UEFA ties say there is
   no served forecast.
4. **Leg forecasts are the served ones.** Each leg shows the stored 1X2 with its interval
   (the same as the fixture list), linking to the match page, or why there is none: a side
   outside the cup's bundle, not projected yet (a forecast is written from 7 days before
   kickoff), or no model for this competition.
5. **Read-only and odds-free.** 0 API requests, no migration, no write; the module does not
   import `market.py`. It works at phone width (390 px).
6. **Fast:** the page answers in under 1 second after the first load.

**Not in this step, and said on the page:** UEFA league-phase qualification probabilities
(no league-phase simulator); CONCACAF Nations League rounds (no written rule); going-through
for domestic cups until the D63 gate passes and its own serving acceptance follows.

### Owner choices (D94)

1. **Which ties.**
   - (a) Every tie of the five cups, the UEFA club knockouts and the national ties, with a
     forecast where one is served **(recommended)**: the state, legs and aggregate are
     useful without a forecast.
   - (b) Only ties with a served forecast (about 17 cup ties now; national from March).
2. **UEFA club knockouts.**
   - (a) Write their rules now from UEFA's regulations, with sources (two legs with extra
     time and penalties; no away goals from 2021/22, away goals after extra time before;
     single-match final), checked against stored ties of 2016-2023 and 2026 by `adatta
     knockout-rules` (the holdout seasons are not read), so their ties appear from the
     February knockout play-offs **(recommended)**. The provider labels both August's
     qualifying play-offs and February's knockout play-offs "Play-offs", so the rule
     separates them by the league phase (before or after it).
   - (b) Leave UEFA out until a UEFA forecast is served.
3. **Rounds shown.**
   - (a) The current and next rounds open; the season's finished rounds collapsed with
     their results **(recommended)**.
   - (b) Open rounds only.
4. **Where.**
   - (a) A `/knockouts` page in the top bar, with links to the tournament pages, and a tie
     strip on each knockout match page ("Leg 2 of 2, aggregate 1-0") linking to its card
     **(recommended)**.
   - (b) The page only.

### Built 2026-12-03

- **`adatta/api/knockouts.py`:** `load` (the eight club competitions' current seasons and the
  national knockout rounds from 60 days back to 200 ahead), `build` (`cup_ties.label` and
  `knockout.group`, unplayed legs included), `state` and `describe`, `cards`, `overview`,
  `round_view`, `strip` and `check`. Routes `/api/knockouts` and `/api/knockouts/round`, with
  a five-minute cache (the rows they read change on the 15-minute capture tick).
- **`config/uefa_knockouts.yml`:** the Champions, Europa and Conference League rules from 2016,
  with sources. `python -m adatta.api.knockouts check` over 2016-2023 and 2026 (no holdout):
  2,205 ties, 9 that don't fit, none a rule error (listed in the file: the provider labels the
  Champions League preliminary round "1st Qualifying Round" in 2019 and 2021, the two 2019/20
  Europa League round-of-16 ties played as one match, a 2016 tie with one stored leg, a 2021
  leg stored as FT with extra-time goals, and a 2026 leg whose 90' score is half stored).
  **Draft corrected:** the provider does not label February's knockout play-offs "Play-offs":
  they are "Knockout Round Play-offs" (2021-2024) or "Round of 32" (2025), so no date rule
  was needed.
- **`adatta/api/national.py`:** the going-through panel is split out as `panel(session, tie,
  names, by_ms)`; the match page and the tracker call the same function. Building the panel
  through `qualify` cost 2.7 s per tie (it rebuilds the national frame), so the tracker passes
  the tie it already has.
- **Match page:** `MatchView.tie` (cup matches and national knockout rounds): the leg, the
  rule and the state, with a link to the card (`/knockouts?competition=&season=&round=#tie-`),
  which opens a collapsed round and scrolls to the card.
- **Web:** `/knockouts` (top bar), `web/components/GoingThrough.tsx` (moved from the match
  page). A going-through reason shared by a round's undecided ties is said once under the
  round's heading.
- **States added while building:** "no_score" (a finished leg whose 90' score isn't stored:
  Pafos v Hajduk Split, and 6 Coupe de France matches), "postponed", "awarded".
- **What it shows now:** 10 competitions. Open: FA Cup first round (20 ties), Coupe de France
  rounds of 128 and 64, DFB-Pokal and Coppa Italia rounds of 16, Copa del Rey round of 64, the
  CONCACAF Nations League semi-finals (no written rule: results only) and the 12 UEFA Nations
  League ties of March (no national refit yet: the panel arrives with the refit of 15 March).
  The UEFA club seasons show only their finished qualifying rounds until the knockout
  play-offs in February.

**Acceptance, as built.**
1. One card per tie, grouped by `knockout.group` (unplayed legs included); national ties by
   the same pair-and-round key with two-legged pairing. Tested on synthetic single, replay
   and two-legged ties, played and unplayed (`tests/test_knockouts.py`, 8 tests).
2. The state, state by state: not started, in play, leg 1 played with the aggregate, a replay
   due, decided (90', aggregate, away goals after 90' or also in extra time, extra time,
   penalties, replay), no rule, postponed, awarded, irregular, unclear, no score (tests).
3. National ties: the card's panel equals the match page's (`model_dump`, the same
   function); its sides are those of the leg it was read from. Domestic cups: the D63 gate
   named; an AST test checks that the module reaches no P(advance) model (B3 or the national
   tie model). UEFA: "no served forecast".
4. Leg forecasts are the stored 1X2 of the latest milestone; reasons otherwise (outside the
   bundle, not projected yet, no published forecast before kickoff, no national refit).
5. Read-only, no requests, no migration; the module doesn't import `market.py` (the existing
   odds test covers it). Checked at 375 px: cards stack, no horizontal scroll.
6. The overview takes 3.4 s fresh and 5 ms from the cache; a collapsed round 1.2 s; the
   match page about 0.6 s more for the strip (it loads one competition's season).

## Override interface (§16.3, the spec's §16.4 view, with the §8.5 mechanisms; D95, approved 2026-12-03)

Owner, 2026-12-03: "Approve D95": (1) (a) a new override_projection table, (2) (a) the model
stays the headline, (3) (a) attack, defence, total goals and neutral venue, (4) (a) C1
bundle leagues and their A1 cup ties.

Owner, 2026-12-03: "proceed" (after wave 2 closed with D94: the last spec view of waves 1
and 2 not built).

**Job:** change one thing about an upcoming match and see the forecast with and without it.
§16.4 asks for a drawer on one scheduled match covering both §8.5 mechanisms (structural
edits, and parametric scale factors). The override applies to that match only, the match is
re-simulated immediately, and the who, when, what and why are logged. The log is also a
diagnostic: a term overridden in one direction again and again points at model bias, which
§16.12 (wave 3) mines. §8.5 rules:
- applied at simulation time only;
- posterior draws and source data are never modified, so with and without are always
  reconstructable;
- precedence is explicit override > inferred value;
- fully logged and fully reversible.

**What exists (surveyed 2026-12-03).**
- **Tables:** `override_parametric` (match, team or player, attribute, additive or
  multiplicative, value, applied_at, applied_by, note, revoked_at) and
  `override_structural` (match, entity type, entity, field, JSON value, who, when, why,
  revoked_at), from migration 0005. Both are empty; nothing reads or writes them.
- **Manifest:** every projection run stores `override_set_hash`, today the hash of "no
  overrides" (`serve.NO_OVERRIDES`).
- **Hook:** `serve.fixture_matrices(extra_offset=...)` already adds per-(match, draw) terms
  to log lambda_home and log lambda_away (P3-j's shadow uses it). A parametric override is
  exactly such a term, so the stored draws are untouched.
- **What the served model has to act on:**
  - **C1 bundles (Phase 1b):** attack, defence, home advantage (league + team), the
    strength walk, rho and draw inflation.
  - **Not served:** lineup terms (D40, the lineup offset failed on dev; P3-j is a shadow)
    and referee, weather and venue covariates (Phase 2 closed without a promotion, D37).
  - **Neutral venues:** cup ties already handle these, through `neutral.venue_roles`.
  - **C2 leagues:** Phase 1a point fits (no draws). **National teams:** their own draws
    (`national_serve`).
- **Who reads `market_projection`:**
  - the fixture list, the match page, the played view, the bets page and the edge test;
  - drift and trend monitoring;
  - the half-split and C2 evaluations;
  - Discord pages.
  None of them filters on `override_set_hash`.
- **API:** bound to 127.0.0.1 with no sign-in. `app.py` says it must not be exposed until
  auth (§17.1) is in front of it. This step adds the first write endpoints.

### Acceptance test (stated before building)

1. **Nothing changes without an override.** With no active override, every stored
   projection, the edge test's inputs, the played view and the monitors are identical
   (byte-equal rows) before and after this step. With overrides present, all those readers
   still see only the model's forecasts. Tested on a world with overrides on half its
   matches.
2. **The arithmetic is §8.1's.**
   - **Overridden forecast:** the served refit's draws with the override's log-space term
     added through `extra_offset`. The test recomputes this independently to 1e-12.
   - **Override terms:**
     - attack ±x on the team's own log lambda;
     - defence ±x on the opponent's log lambda;
     - a multiplicative factor m enters as log m;
     - "neutral venue" removes that match's home-advantage draws.
   - **Nothing else changes:** the stored refit blob's hash and the match's
     `market_projection` rows do not change.
   - **Revoking:** every override revoked gives back the model's forecast exactly.
3. **Logged and reversible:**
   - adding and revoking each write a row with who, when, what and why;
   - revoking sets `revoked_at` and nothing is deleted;
   - the overridden forecast's manifest carries the active set's hash and the refit it used.
4. **No leakage, no training use.**
   - Overrides lock at kickoff: adding or revoking after it is refused.
   - An overridden forecast uses only overrides applied before its time.
   - Nothing under `adatta/model`, `adatta/eval` or `adatta/edge`, and no backtest or refit,
     imports the override module (an AST check like D94's).
5. **Refused with a reason, never approximated (principle 8):**
   - a term the served model doesn't have, e.g. a player's minutes, a lineup slot, a
     referee or the weather;
   - a match with no served forecast;
   - a value outside the bounds: additive ±0.5 on log lambda; multiplicative 0.5-2.0.

   The drawer lists the fields the spec names and says, for each one, why it is not
   available yet.
6. **Shown honestly.**
   - The match page shows the model's forecast and the overridden one side by side. Both
     have their 90% intervals, plus the change in each 1X2 selection and the override list.
   - A badge appears on the fixture list.
   - The drawer works at phone width (390 px).
   - Re-simulating one match takes under 2 seconds.

**Not a model change:** no gate, holdout or live window is read. An override is an
operator's input, not a challenger. Its with/without pairs are kept for §16.12's review
(wave 3), which judges them per match only by the change in proper score.

### Owner choices (D95)

1. **Where an overridden forecast is stored.**
   - (a) A new table, `override_projection` (forward-only migration), keyed by match and
     override-set hash, with its own manifest. `market_projection` stays the model's record,
     so none of its readers can pick an overridden row up by mistake **(recommended)**.
   - (b) In `market_projection`, as a projection run with a non-empty `override_set_hash`.
     Every current reader must then filter on that hash: about a dozen modules, the edge test among them,
     whose window opens on 7 December.
2. **What the pages show as the forecast.**
   - (a) The model's forecast stays the headline everywhere (fixture list, bets, edge,
     Discord). The overridden one sits beside it on the match page, and the fixture list
     shows an "overridden" badge **(recommended)**.
   - (b) The overridden forecast becomes the match page's headline, with a "model only"
     toggle. The other pages keep the model's.
3. **Which mechanisms now.**
   - (a) **Parametric:** team attack, team defence and total goals (multiplicative on both
     lambdas). **Structural:** only "neutral venue", the one structural field the served
     model reads. The other spec fields are listed as not available, with the reason
     (no lineup, referee or weather term is served) **(recommended)**.
   - (b) As (a), and also log the other structural fields (availability, formation, lineup
     slot, referee, weather, competition_eligible, call-up status) marked "no effect on
     the served forecast", as diagnostics for §16.12.
4. **Which competitions.**
   - (a) C1 bundle leagues and their A1 cup ties: the Phase 1b draws, with intervals
     **(recommended)**. C2 and national matches are listed as not available yet.
   - (b) Also C2 (point fits, no interval) and national matches (their own draws), through
     their own serving paths.

**Defaults stated, not choices:**
- `applied_by` is the operator name from `.env` (`ADATTA_OPERATOR`, default "owner").
- An override applies to its match only.
- An override made before a later milestone or refit is carried onto that milestone's
  overridden forecast.
- The write endpoints are refused unless the request comes from 127.0.0.1.

### Built 2026-12-03

- **Tables (migration 0023, to be run by the owner before the push):**
  - `override_event`: the audit log, one row per add and per revoke, with who, when and
    why.
  - `override_projection`: the overridden forecast, keyed by match, base projection run,
    milestone and override-set hash, with the refit used, the git commit, the override ids,
    the log-space term per side, and every re-simulated selection with its interval.
  - Both append-only. `market_projection` is untouched.
- **`adatta/sim/overrides.py`:** validation, the active set at a time, the set hash, and the
  terms on log λ:
  - attack: the team's own rate;
  - defence: the goals the team concedes, i.e. the opponent's rate;
  - total goals: both rates;
  - neutral venue: removes the match's league and team home-advantage draws;
  - re-simulation: through `serve.fixture_matrices(extra_offset=)`.
  Refused with a reason: player overrides, unknown attributes or fields, values out of
  bounds (factor 0.5–2.0, additive ±0.5), a team not in the match, and total goals not
  stored against the home side.
- **`adatta/api/overrides.py`:**
  - finds the base: the latest stored milestone, its refit, and the kickoff as known then;
  - re-simulates only if the model's own forecast recomputes from those draws to 1e-9;
  - adds and revokes, both locked at kickoff;
  - builds the panel;
  - `refresh_all`: the capture tick's step, after the bundle projections (`cli._projector`).
    It carries active overrides onto each new milestone and touches `override_projection`
    only when an override is active.
- **API:**
  - `GET /api/matches/{id}/overrides`, on the read-only engine.
  - `POST /api/matches/{id}/overrides` and `POST .../{kind}/{override_id}/revoke`:
    - a writable session of their own; every other endpoint stays read-only;
    - refused (403) unless from 127.0.0.1 with the `x-adatta-override` header and, when
      the browser sends an Origin, the dashboard's own;
    - refusals answer 422 with the reason.
  - `applied_by` comes from `ADATTA_OPERATOR` (default "owner").
- **Fixture list:** an "overridden" tag where an override is in force. The headline stays
  the model's.
- **Match page:**
  - The strip's "Override…" button opens the drawer, which also opens from `#overrides`.
  - The drawer shows:
    - the model's forecast beside the overridden one (1X2, O/U 2.5 and BTTS), each with
      its 90% interval and the change in points;
    - the override term per side;
    - the overrides in force, each with its own revoke and reason;
    - the full log;
    - the fields not available yet, with the reasons.
  - Half-time markets are not re-simulated; the drawer says so.
  - The "Override" not-available entry is gone for C1 matches. C2 and national matches
    say they come later.
- **Tests:** `tests/test_overrides.py`, 7 tests:
  - draws plus the term, recomputed independently to 1e-12. The stored rows, the refit
    blobs and the match page are unchanged.
  - revoking everything gives the model back exactly, and the log rows are written.
  - the lock at kickoff, and that overrides applied later are not used.
  - refusals, with nothing logged.
  - the tick carries overrides onto T-7d.
  - no model, evaluation, edge, monitor or capture code reads overrides.
  - HTTP: the header, the origin, 422, 404, the badge and the revoke.
- **Checked in the browser** against a throwaway copy of the stack on a synthetic
  database, so no test override reached production:
  - apply, re-simulate, neutral venue, revoke and the log;
  - phone width: the comparison table scrolls inside its panel.
  - The badge was checked in the API only: the fixture page starts at today, after the
    synthetic fixture.

## Settings, notifications and audit (spec §16.8, the §16.7 view; wave 1, minimal; D96, approved 2026-12-04)

Owner, 2026-12-04: "Approve D96": (1) (a) overrides and promotions, (2) (a) read-only,
(3) (a) the dashboard Discord channel, (4) (a) counts only until the edge test is read.

Owner, 2026-12-04: "proceed" (after D95: the last wave 1 view not built).

**Job:** one place for the operator to see what the system will tell them, where it goes,
and what has been decided by hand. The spec asks for four things: alert routing and
severity thresholds; a consolidated, filterable audit log of overrides and promotions;
minimal authentication for a small known group; and a daily digest of notable edge,
confidence downgrades and recent override activity. §18.1 adds persistent
"informational projections, not betting advice" language in the footer.

**What exists (surveyed 2026-12-04).**
- **No footer.** No page carries §18.1's wording. The top bar says "local · read-only ·
  champion projections", and "read-only" stopped being true with D95's override drawer.
- **Alerts:**
  - capture, serve, national, C2, shadow and monitor problems go through
    `capture.alert.send` to `ALERT_WEBHOOK_URL`;
  - they are deduplicated per scope for a day (`capture.jobs._alert_once`, keyed on the
    text before the first colon);
  - workflow failures go through `adatta alert-run`;
  - the thresholds are constants in the code (e.g. the drift monitor's `ABS_P`, the
    trend monitor's `MIN_ALERT_N`), each pre-registered with its monitor (D86);
  - the operations page (P4-f) already shows the last days' alert feed.
  Nothing shows which alert goes where, or the thresholds, in one place.
- **Overrides:** `override_event`, one row per add and per revoke with who, when, what and
  why (D95). Empty in production so far.
- **Promotions:** `model_run` rows whose status is champion, rejected or retired
  (19 today: 10 champion, 9 rejected, 0 retired), each with its decision in the
  manifest. A status is written when its run is judged. No separate status-change
  history is kept, so a promotion's time is its run's `created_at`. The owner's words
  are in this file and `docs/DECISIONS.md`, not in the database.
- **Digest:** none. D90 posts screenshots of dashboard pages to a private Discord
  channel (`DASHBOARD_WEBHOOK_URL`): matchday at 06:00 UTC daily, and a weekly set on
  Tuesdays.
- **Edge:** the edge test's window opens on 7 December and is read once after 2 March
  2027. Until then the edge page shows counts only.
- **Confidence:** §13.2's components per match (model, history, capability,
  lineup, cross-league, stability, freshness), each ok / limited / stale / missing.
  The statuses a digest can call "downgraded" are reconstructable as of any time:
  - freshness: refit age against `serve.STALE_AFTER`;
  - stability: the serving refit's gates;
  - capability: `competition_source_capability` rows close and reopen with timestamps.
- **Authentication:** none. The API binds 127.0.0.1 and the site is local-only (owner,
  2026-11-11).
- **Stale entry:** the match page's "Not available yet" list still says "Knockout:
  only regular-season fixtures are projected so far" (`views.py`, `UNAVAILABLE`).
  Cup ties have been forecast since Stage A and have had their tie strip since D94.

### Acceptance test (stated before building)

1. **The footer is on every page.**
   - It reads "Informational projections, not betting advice." on every route of the
     web app, and it is in the layout, so no page can leave it out.
   - It stays readable at phone width (390 px) without covering content.
   - The digest ends with the same sentence.
   - The top bar no longer says "read-only".
2. **The audit log is complete and filters correctly.**
   - Every `override_event` row and every champion, rejected or retired `model_run`
     appears exactly once, newest first. Each entry has its time, its kind (override
     added, override revoked, promoted, rejected, retired), who, what (match or model,
     competition), why, and a link to the match page or the decision.
   - Filters by kind, competition, who and date range give the same rows as an
     independent filter in the test, on a world with both kinds of entry.
   - No odds are read.
3. **Routing and thresholds are shown from one source.**
   - Each alert source shows its destination as "alert webhook" or "dashboard webhook",
     with "set" or "not set". The URL is never shown or sent to the browser.
   - Each source also shows its deduplication rule and its thresholds.
   - The test imports the constants the monitors use and compares them with the page's
     values, so the page cannot drift from the code.
4. **The digest is honest and leaks nothing.**
   - It is built from the database as of its time; a rerun as of the same time gives
     the same text.
   - **Overrides:** those added or revoked in the last 24 hours, and those active on
     matches in the next 7 days.
   - **Confidence downgrades:** competitions whose freshness, stability or capability
     status got worse in the last 24 hours, and the upcoming matches affected. Each
     downgrade is recomputed as of both ends of the window.
   - **Edge:** what choice 4 says. Until the edge test is read, the test checks that the
     text holds no EV, CLV or selection figure.
   - **Limits:** at most 2,000 characters per post (split otherwise). The Actions log
     carries counts only. 0 API-Football requests. A dry run writes the text to a local
     file.
   - **Quiet days:** a day with nothing to report still posts one line saying so. A
     missing post then means a broken workflow, not a quiet day.
5. **Nothing downstream reads it.** Nothing under `adatta/model`, `adatta/eval` or
   `adatta/edge` imports the settings, audit or digest code (an AST check like D94's).
   Odds stay in `adatta/api/market.py`, imported only by `views.py`.
6. **The stale Knockout entry is gone.** The match page no longer lists it, and the
   test that checks the unavailable list says so.

**Not a model change:** no gate, holdout or live window is read.

### Owner choices (D96)

1. **What the audit log covers.**
   - (a) Overrides (added, revoked) and promotions (champion, rejected, retired), as the
     spec says **(recommended)**. Alerts stay on the operations page.
   - (b) Also refit gate failures and alerts, so everything that happened is in one list
     (it repeats the operations page's feed).
2. **Alert routing and thresholds.**
   - (a) Shown read-only. Changes are still made in `.env` and the code, where each
     threshold was pre-registered with its monitor (D86) **(recommended)**.
   - (b) Editable from the page: a new settings table, write endpoints behind D95's
     local-only guards, and the monitors read their thresholds from the database.
     Thresholds could then move without a commit.
3. **Where the daily digest goes.**
   - (a) A short text post on the dashboard Discord channel, in the 06:00 UTC matchday
     run, before that day's page images **(recommended)**.
   - (b) On the alert webhook, beside the capture alerts.
   - (c) No post yet: the digest is a panel on the settings page only.
4. **"Notable edge" in the digest before the edge test is read.**
   - (a) Counts only until the test is read after 2 March 2027: how many upcoming
     selections are priced above the model's fair odds, and the test's progress (as
     the edge page shows). Per-selection edge appears only if the test passes
     **(recommended)**.
   - (b) The selections with the largest expected value now, as the bets page lists
     them, marked "edge not proven". The digest would then act as a "has edge" filter
     before the test allows one.

**Defaults stated, not choices:**
- **Authentication:** stays out of scope. The site is local-only and the API binds
  127.0.0.1. The settings page says so, and that sign-in comes with any hosting step
  (§17.1).
- **Problem-gambling link:** §18.1 asks for one only "if the product becomes public".
  The footer leaves it out while the site is local, and the settings page says so.
- **Page:** `/settings`, linked from the top bar, built at phone width like the others.

### Built 2026-12-04

- **Footer (§18.1):** "Informational projections, not betting advice." in the root layout
  (`web/lib/site.ts`, the same text as `adatta.api.settings.FOOTER`), so every page has it.
  The top bar now says "local · champion projections" (D95's drawer writes, so "read-only"
  was wrong). At phone width the top bar wraps: with the Settings link its eleven links had
  widened every page to 789 px.
- **`adatta/api/settings.py`** (read-only, 0 API requests):
  - **Routing:** five sources (the capture tick, the monitors, workflow failures, dashboard
    pages, the digest), each with its webhook named by variable, "set here" from this
    machine's `.env`, and the workflows that pass that secret, read from
    `.github/workflows`. The URL is never sent. Last sent is the latest deduplicated alert
    in `capture_log` where one is logged. Actions secrets and variables cannot be read from
    here, and the page says so.
  - **Thresholds:** 13 constants read from their modules (serve, capture jobs, data
    quality, shapes, drift, trend, quota).
  - **Audit log:** override adds and revokes from `override_event` (with the override's
    text, match, competition, who and why) and the `model_run` decisions (19 in production:
    10 promoted, 9 rejected). Who is "owner" for a run carrying a decision (D54),
    "holdout gate" for a run judged by its holdout, "not recorded" otherwise. Filters: kind,
    competition, who, from and to.
  - **Digest:** as of one time.
    - Overrides added or revoked in the last 24 hours, and the matches in the next 7 days
      with one in force.
    - Downgrades: freshness and stability per served area (the five bundles, the eight C2
      bundles, national teams) from refits made and as of by each end of the window, and
      source capability per competition from the capability rows valid then. Only where
      matches in the next 7 days are affected.
    - Edge: the test's status and counts, plus how many of the next 24 hours' priced main
      selections have EV above 0 at the bookmakers' average odds. Selections are listed
      only once the test has passed; a failed test says no selection is called edge.
    - A quiet day says "Nothing to report on overrides or confidence in the last 24 h."
    - Posts of whole lines, at most 2,000 characters each, ending with the footer.
  - `views.edge_test_status`: the edge test's status alone, through `views` (odds stay in
    `market.py`, imported by `views.py` only).
- **API:** `GET /api/settings`, `GET /api/audit` (kind, competition_id, who, start, end),
  `GET /api/digest`.
- **Discord:** `python -m adatta.api.discord digest [--dry-run DIR]` fetches `/api/digest`
  and posts each text; the log gets counts only. `discord.yml` runs it in every matchday
  run, before the "anything to post" check, so it posts on days without fixtures too.
- **Web:** `/settings` (routing, thresholds, digest preview on click, the audit log with its
  filters, what is not here), linked from the top bar.
- **Stale entry:** "Knockout" is gone from the match page's "Not available yet" list.
- **First digest on production (read-only run, 2026-12-04):** nothing to report on
  overrides or confidence; edge test not started (window 7 Dec 2026 to 28 Feb 2027, read
  once after 2 Mar 2027). Built in about 23 seconds, mostly the edge test's inputs and the
  fixture list.
- **Tests:** `tests/test_settings.py`, 10:
  - the footer is in the only layout, and matches the API's text;
  - the audit log lists every event and decision once, newest first, and every filter
    combination equals an independent filter;
  - thresholds equal the constants, the workflows are read right, and no webhook URL reaches
    a response;
  - downgrades recomputed at both ends (stale refit, failed refit, capability);
  - the digest reruns to the same text; before the read the edge line has no percentage and
    no team; failed and passed states;
  - a quiet day still posts;
  - splitting on lines;
  - text posts and counts-only logging;
  - nothing under model, eval, edge, sim, monitor or capture imports it, and it names no
    odds table.

  `tests/test_dashboard_api.py` also asserts that "Knockout" is not listed. Full suite:
  874 passed, 13 skipped.
- **Checked in the browser** on the local stack (production, read-only): routing,
  thresholds, the audit log with kind and competition filters (1 of 19 for rejected and
  Eredivisie), the digest preview, the footer, and phone width (375 px, no sideways scroll).


## Fixture congestion calendar (spec §16.13, the §16.14 view; wave 3; D97, approved 2026-12-04)

Owner, 2026-12-04: "Approve D97": (1) (a) the served leagues' teams, one league at a time,
(2) (a) the density rule, (3) (a) its own page.

Owner, 2026-12-04: "proceed" (after D96: the last spec view buildable now; §16.12's
override impact review has no played overridden match to review yet).

**Job:** see which teams face a crowded run of matches before it happens. The spec asks for
teams as rows and the next two weeks as columns, fixtures coloured by competition type, and
a plain-language list of teams heading into heavy rotation risk, "surfacing the
forward-looking congestion covariate as something a person can act on". The action
available today is D95's override drawer, so each listed match links to it.

**What exists (surveyed 2026-12-04).**
- **Fixtures:** 5,623 upcoming matches stored, to June 2027. Next 14 days:
  - 205 top-flight, 127 second-tier, 153 third-tier;
  - 94 cup or UEFA (Champions League 18, Europa League 18, Conference League 36, FA Cup 20,
    Coppa Italia 2);
  - 2 national-team friendlies.
  - 550 teams play in that time: 89 of them in more than one competition, 124 at least
    three times, at most 4 matches.
- **One team, one id:** fixtures from every captured competition share the provider's team
  ids, so a club's league, cup and UEFA matches fall on one row with no matching step.
- **Gaps in what is captured:**
  - domestic cups and super cups are captured for the five C1 countries only (England,
    France, Germany, Italy, Spain);
  - the eight C2 countries' cups are not, so a C2 club's row can look emptier than its real
    schedule;
  - national-team call-ups of club players are not captured (27 national registrations
    stored), so no club row can show international duty.
- **Model:** no served forecast uses congestion.
  - The Phase 2 context table computed days since the last match and days to the next
    (`adatta/features/context.py`), but Phase 2 closed without a promotion (D37).
  - The selection model behind the projected lineups (P3-b) reads rest days and the next
    match's kind. Those lineups are shown beside the forecast, not in it (D40, D43), and
    cover about the next 5 days of bundle matches.
- **Postponed and cancelled:** `serve.NO_MATCH` statuses (PST, CANC, ABD, AWD, WO, TBD) have
  no kickoff to count.

### Acceptance test (stated before building)

1. **Every fixture, once, in the right place.**
   - Each stored fixture of a shown team in the next 14 days appears once, in its local
     day's column. Postponed and cancelled fixtures are shown struck through and not
     counted.
   - It is coloured by kind (league, domestic cup, UEFA, national team), with a legend and
     the competition named on hover, so colour is never the only cue.
   - Checked against an independent listing of the same world.
2. **Rest is computed right.**
   - Each fixture shows the days since the team's previous match and to its next.
   - The previous match may fall before the window: the last 14 days of played matches are
     read for that.
   - The test recomputes both independently, including across competitions.
3. **The heavy list is exactly the rule's.**
   - The teams listed are those the stated rule (choice 2) picks, recomputed independently
     in the test.
   - Each comes with a plain-language reason naming the matches and the gaps, e.g. "3
     matches in 7 days: Sat (league), Tue (Champions League), Fri (league); 3 days rest
     before Tuesday".
   - Each listed C1 or cup match links to its match page's override drawer.
4. **Honest about what it is.**
   - The page says no served forecast uses congestion (D37, D40).
   - A team whose domestic cup is not captured says so on its row.
   - National-team call-ups are listed as not available, with the reason.
   - No odds and no model are read; 0 API-Football requests.
5. **Isolated:** nothing under `adatta/model`, `adatta/eval`, `adatta/edge` or `adatta/sim`
   imports it (an AST check like D96's).
6. **Usable.**
   - At phone width (390 px) the grid scrolls inside its panel with the team column fixed,
     and the page itself does not scroll sideways.
   - The page loads in under 2 seconds (one query for the window and the 14 days before).

**Not a model change:** no gate, holdout or live window is read.

### Owner choices (D97)

1. **Which teams are rows.**
   - (a) The teams of the leagues the served models forecast: the five bundles' top
     flights and second tiers, and the eight C2 top flights, picked one league at a time
     (default: the first league with matches in the window). Plus an "every heavy team"
     list across all of them **(recommended)**.
   - (b) Every team with a stored fixture in the window (550 now), including third tiers
     and UEFA opponents whose own league is not captured, so their rows are mostly empty.
2. **The rotation-risk rule.**
   - (a) A density rule, fixed in the code and shown on the page: 3 or more matches within
     8 days, or two matches less than 72 hours apart (kickoff to kickoff), anywhere in the
     next 14 days **(recommended)**.
   - (b) As (a), with each match weighted by its competition's kind (e.g. a UEFA or late
     cup round heavier than a league match). No served model estimates those weights, so
     they would be chosen by hand.
3. **Where it shows beyond its page.**
   - (a) Its own page, `/congestion`, linked from the top bar and from each team profile
     **(recommended)**.
   - (b) Also a "congested" tag on fixture-list rows and a line in the daily digest. The
     fixture list shows forecasts, so a tag there may read as if the forecast took it into
     account.

**Defaults stated, not choices:**
- **Days:** local days in the reader's time zone, as on the other pages.
- **Window:** the next 14 days from now, matching the spec.
- **Projected lineups:** the selection model's expected changes from the last XI are not
  shown on this page; they stay on the match page, where they already are.

### Built 2026-12-04

- **`adatta/api/congestion.py`** (read-only; no odds, no model; 0 API requests):
  - **Rows:** the sides of each served league's latest season: the five bundles' top
    flights and second tiers and the eight C2 top flights (18 leagues, 322 teams).
  - **Fixtures:** each team's fixtures in the next 14 days from every stored competition,
    in one query that also reads the 14 days before (for the first fixture's rest) and the
    7 after (for the last one's). Each fixture carries:
    - its kind: league, domestic cup, UEFA, national team, or other (the Club World Cup);
    - days since the previous counted match and to the next, across competitions;
    - whether the D95 drawer applies (the bundle leagues and their cups, not UEFA).

    Postponed and cancelled (`serve.NO_MATCH`) are listed but not counted.
  - **Heavy:** the tightest 3-match span of at most 8 days, else the shortest gap under 72
    hours, among the window's counted matches.
  - "Cups not captured" marks a team whose country has no captured domestic cup.
- **API:** `GET /api/congestion` (`competition_id`, or `team_id` to open that team's league
  with its row marked); the default is the first league in page order with matches in the
  window. Built in about 1.5 seconds on production.
- **Web:** `/congestion`, linked from the top bar and from each club's team profile.
  - **Heavy weeks:** the shown league's teams, with plain-language reasons (the matches,
    the span or gap, and the shortest rest). Every served league's list opens on click.
    Each match links to its page, at the override drawer where it applies.
  - **The grid:** teams by the next 14 local days. A chip per match carries a kind letter
    and colour, the opponent and the rest before it; hover gives the competition, the time
    and the rest after it. The team column stays fixed while the grid scrolls.
  - **Not available:** the effect on the forecasts (none), international duty, and cups
    outside the five C1 countries.
- **First look at production (2026-12-04):** the rule picks 101 of the 322 teams, 96 of them
  on "3 in 8 days". A Saturday-Tuesday-Saturday week makes 3 matches in about 7 days, so the
  rule picks every team with a midweek round: 24 of the Championship's 24, and 20 Serie B
  teams. For comparison, on the same window:
  - two matches under 72 hours apart alone picks 52;
  - "3 within 7 days" or under 72 hours picks 74;
  - "3 within 6 days" or under 72 hours picks 52.
- **Tests:** `tests/test_congestion.py`, 4:
  - every fixture once against an independent query, its kind, and rest across
    competitions (including a played match before the window and one after it);
  - postponed not counted, the drawer flag, cups captured;
  - the heavy list equals a brute-force rule on every team, with the boundaries on the real
    function (exactly 8 days counts, just over does not; exactly 72 hours is not under);
  - focus by team, the not-available entries over HTTP;
  - nothing under model, eval, edge, sim, monitor or capture imports it, and it names no
    odds, projection or model-run table.

  Full suite: 878 passed, 13 skipped.
- **Checked in the browser** on the local stack (production, read-only): the Premier League
  grid and heavy list, the team link (`?team=` marks the row), and phone width (375 px, no
  sideways scroll, team column fixed).


## Odds-release alerts on Discord (D124; drafted 2026-12-10 before building, approved 2026-12-10)

Owner, 2026-12-10: "would it be possible to create some sort of notification for when odds are
initally released by bookmakers. we can create a discord channel for this. and even more
specifically then when betfair exchange are released, we can have a separate discord channel
for them". No code yet; the counts below come from the database only.

**What we have:**
- **Discord:** posting already works through incoming webhooks (`ALERT_WEBHOOK_URL` for failures,
  `DASHBOARD_WEBHOOK_URL` for the daily pages, D90). Each new channel needs only its own webhook,
  stored as a GitHub secret.
- **Bookmaker odds:** the 15-minute capture asks API-Football for a fixture's first market
  (`initial`) once a day, up to 14 days ahead, so a first price is found up to a day late. Ten
  bookmakers appear: 1xBet, Marathonbet, Betano, Bet365, BetVictor, Betfair, William Hill,
  Pinnacle, SBO, Dafabet. The median first market we find is 5.6 days before kickoff.
- **"Betfair" here is the Betfair Sportsbook, not the exchange.** Its 1X2 margin is 7.5% (the
  exchange runs near 100%, with no margin), and its prices sit on the sportsbook ladder (3.3,
  1.73, 2.1). API-Football has no exchange prices.

**A. Bookmakers' first odds (channel 1).**
- **When:** each capture tick, fixtures within 8 days with no market yet are asked again once 3
  hours have passed since their last try, instead of once a day. Today that is 71 fixtures,
  about 570 extra requests a day (1,660 were used in the last 24 hours; the quota is about
  7,500, upgrade trigger 70%). Beyond 8 days, once a day as now.
- **What is posted,** once per fixture, in one message per tick (split at Discord's 2,000
  characters):
  - the competition, the match and the kickoff, in the reader's time zone (`DASHBOARD_TZ`);
  - which bookmakers opened and the best price on 1X2, O/U 2.5 and BTTS;
  - our forecast for each, where one is served, and the price at which a bet would have
    positive expected value; a competition we don't serve shows prices only.
- **Fixed:** no fixture is posted twice (the `initial` capture row is the marker); a missing
  webhook posts nothing; the public Actions log carries counts only. Odds stay out of every
  model (principle 1; the existing test covers the new code).

**B. Betfair Exchange (channel 2).** It needs Betfair's own Exchange API:
- **Access:** a Betfair account (yours; check that the exchange is open to you where you
  live) and an application key. The delayed key is free: its prices arrive with a short delay
  (Betfair's pages give from 1-60 to 1-180 seconds) and it can't place bets, which an alert
  doesn't need. The live key costs a one-off £299 and isn't needed. Unattended logins from
  GitHub Actions use a self-signed certificate attached to the account.
- **An adapter of its own** (`adatta/adapters/betfair.py`, source id `betfair`, raw payloads
  kept as for every source): each tick lists the Match Odds markets of the competitions we cover
  and reads their best back and lay prices and matched money. Markets are tied to our fixtures by
  the two teams (a name map for Betfair's names, as for other sources) and the kickoff. Any
  market left unmatched goes on a review list, never guessed. Its prices go into
  `odds_snapshot` as evaluation data only. Later the closing exchange price can also serve as
  a sharper benchmark for the edge test.
- **What is posted:** a match's first exchange prices. Betfair often opens a market days before
  anyone bets on it, so the alert waits for real prices, by default when back and lay prices
  are both shown on all three outcomes. Each alert gives the match, the kickoff, back and lay on
  1X2, the money matched so far and our forecast.
- **Polling:** one market-list call and one price call per batch of markets per tick, inside
  Betfair's limits. API-Football's quota isn't touched.

**Acceptance (stated before building):**
1. Tests: a fixture whose first market appears is posted exactly once, across ticks and
   reruns; a long list splits under 2,000 characters; with no webhook nothing is sent and
   nothing fails; the 3-hour recheck applies only within 8 days and only before a market
   exists; nothing from odds reaches model, feature or simulation code.
2. For B, also: a Betfair market is tied to a fixture only on both teams and a kickoff within 2
   hours, and an unmatched market is listed, not posted.
3. A week live: each channel's posts checked against the capture rows (none missing, none
   doubled), and API-Football use at or below the estimate.

**Your steps** (I never handle the keys):
- In your Discord server, create two channels (for example `#odds-open` and `#betfair-open`).
  In each: Edit Channel → Integrations → Webhooks → New Webhook → Copy Webhook URL.
- Add them as GitHub repository secrets `ODDS_WEBHOOK_URL` and `EXCHANGE_WEBHOOK_URL`
  (Settings → Secrets and variables → Actions).
- For B: a Betfair account, the free delayed application key (Betfair's developer site), and a
  self-signed certificate attached to the account (I'd write the exact steps when we get there),
  stored as secrets `BETFAIR_USERNAME`, `BETFAIR_PASSWORD`, `BETFAIR_APP_KEY`,
  `BETFAIR_CERT` and `BETFAIR_KEY`.

**Cost:** A: about 570 API-Football requests a day, no money, about a day to build. B: no money
with the delayed key, about two days to build once the account and key exist.

**Owner choices (D124):**
1. **Parts:**
   - (a) A now, and B once your Betfair key exists **(recommended)**;
   - (b) A only;
   - (c) both together, waiting for the key.
2. **How quickly A finds a first market:**
   - (a) every 3 hours within 8 days, about 570 requests a day **(recommended)**;
   - (b) every hour, about 1,700 a day: close to the upgrade trigger once wave B loads;
   - (c) once a day as now, no extra requests, up to a day late.
3. **Which matches:**
   - (a) every match we capture, our forecast shown where we serve one **(recommended)**;
   - (b) only the competitions we serve;
   - (c) a list you choose.
4. **B's trigger:**
   - (a) first real prices, back and lay on all three outcomes **(recommended)**;
   - (b) the market's creation, even with no prices;
   - (c) both, as two posts.

Owner, 2026-12-10: "Approve", the recommended choice in each: (1) (a) A now, B once the Betfair key
exists; (2) (a) every 3 hours within 8 days; (3) (a) every match we capture; (4) (a) first prices.

**Part A built 2026-12-10, not live until pushed and the webhook is set.**
- `capture.snapshots.INITIAL_SOON` (8 days) and `INITIAL_RECHECK` (3 hours): a fixture with no
  market yet is asked again every 3 hours within 8 days of kickoff, once a day beyond. This starts
  with the push, webhook or not.
- `adatta/capture/odds_alert.py`, run as the capture's `odds_alert_post` step after the
  projections, so a forecast written in the same tick is shown. It posts first markets found in
  the last 12 hours for fixtures not yet kicked off, one message per tick, split under 2,000
  characters and never inside a fixture. Each block gives the competition, the match, the
  kickoff in `DASHBOARD_TZ`, up to four bookmakers by name (the rest counted), the best price and
  its bookmaker on 1X2, O/U 2.5 and BTTS, then each market's latest served forecast with fair
  prices and any selection priced above fair.
- A post that fails is retried on later ticks within the 12 hours, and never fails the capture
  run. With no `ODDS_WEBHOOK_URL` the step doesn't run.
- `capture.yml` passes `ODDS_WEBHOOK_URL` (secret) and `DASHBOARD_TZ` (variable);
  `.env.example` lists the new key.
- Tests (`tests/test_capture.py`, 3): the 3-hour recheck within 8 days and daily beyond, with no
  tries once a market is found; one post per fixture with prices, forecast and fair prices, and
  nothing sent or marked without a webhook; a failed post retried within 12 hours, never later,
  and long lists split.
- Tried on the live database without posting: 107 first markets in the last 3 days, which would
  be about 35 posts a day.

Owner, 2026-12-10: "webhook created and saved, we can defer the betfair part for now". Part B is
deferred until the owner asks; nothing for it is built.

**Layout and "new only", 2026-12-10** (owner: "give messages only for new odds … categorise
messages by country, league name and tier number … include the country flag").
- Only odds just released: a first market posts only if an earlier first-market try found no
  market, so a fixture first seen with its market already open (a newly covered league, or a
  fixture loaded late) is not announced. In the 7 days to 2026-12-10, 331 of 423 first markets
  qualified. Unposted odds are dropped after 1 hour, not 12, so a backlog is never posted.
- Posts are Discord embeds, one per league, sorted by country (regions last), then tier, league
  and kickoff. Each title carries the country's flag, the country and the league; the
  description gives the tier ("Tier 1", "Cup", "Internationals", with the level when it isn't
  senior); the colour follows the tier. Each match is a field: the kickoff and how many
  bookmakers opened, then a monospaced table per market with the best price, its bookmaker and
  our fair price, the best price starred when above fair.
- Messages keep to Discord's limits: 25 matches an embed (a longer league continues in
  another), 10 embeds and 6,000 characters a message.

## Today by default, and ordering fixtures and in-play matches (requested 2026-12-20)

Owner: "for fixtures, played and bets page, make the default dates from today to today. For
fixtures I want an option where I can sort matches by start time, similarly for in-play an
option where I can sort them by time played in the match". This replaces the 2026-11-27 default
windows.
- **Dates:** fixtures, played and bets each open on today to today, in the viewer's own time
  zone (`localDay` in `web/lib/format.ts`; the bets page now reads a bet's day in that zone
  too). Reset returns to today. The bets page used to open with no dates: it now keeps cleared
  dates in its address as the played page does, so clearing them still shows every bet.
- **Fixtures order:** "By competition" (as before) or "By start time": one list across
  competitions by kickoff, each row naming its competition. Kept in the address (`order=kickoff`).
- **In play order:** "By start time" or "By time played" (most played first: the clock plus
  stoppage, half-time counted as 45 minutes). Shown when two or more matches are in play; kept in
  the address (`live_order=played`).
- **Forecast matches first (owner, 2026-12-22):** "can we exclude matches which we do not have
  projections for from in play and put them last for fixtures". In play lists only matches with
  a pre-match projection and counts the rest ("N more in play without a pre-match projection,
  not listed"); with none, the panel is hidden. Fixtures: by start time, forecast rows first, then
  the rest, each by kickoff; by competition, competitions with any forecast first, and within
  each, forecast rows first. Web only (`web/components/Live.tsx`, `web/app/page.tsx`). Checked
  live: 7 matches in play with none forecast (panel hidden); 6 of 20 rows forecast, first.

## Bets results on Discord (D168; owner, 2026-12-29)

Owner: "i want a discord channel for bets results, we can use last before kickoff as a
standard". Choices (owner, 2026-12-29, the recommended one in each): each result as it settles
plus a morning summary; the bets page's defaults; units only, no bankroll.
- **What counts:** exactly what the bets page counts with its defaults, from the bets view
  itself (`views.bets`, which now takes a kickoff window): decision at the last forecast before
  kickoff, against the last odds before kickoff; every competition; 1X2, O/U 2.5 and BTTS; every
  selection above the market; 1 unit at the bookmakers' average odds as quoted, settled on the
  90-minute score (a void returns the stake). So the channel and the page always agree.
- **Each result** (`python -m adatta.api.bets_post settled`, in `results.yml` after its results
  step, every 5 minutes). Owner, 2026-12-29: "use the flags of the specific country and make it
  look as tidy as possible". Discord embeds in the odds alerts' style (D124): one per league,
  titled with the country's flag, the country and the league, in the same order (countries
  alphabetical, regions last, then tier and kickoff); the description gives the tier, the
  league's bets, wins and profit; the colour is green, red or grey by that profit. Each match is
  a field, "Home 1–1 Away · +1.40", with its kickoff over an aligned table of its bets (selection,
  ✓ won, ✗ lost or – void, average odds, profit, ours and the market's probability). Up to 10
  embeds a message within Discord's limits, the footer on the last. Kickoffs from the last 36
  hours, so a result the 15-minute backstop stored late still posts. Each bet is posted once:
  the keys posted are kept in the store (`discord/bets_posted.json`, a week of them), saved
  after every message.
- **Each morning** (`python -m adatta.api.bets_post daily`, in `discord.yml`'s 06:00 UTC
  matchday run): one embed, "📊 Bets · Mon 28 Dec 2026", coloured by yesterday's profit:
  yesterday's bets in the reader's day (DASHBOARD_TZ) as a table (all, 1X2, O/U 2.5, BTTS: bets,
  won, profit, ROI), the best and worst league by flag, a draws block (owner, 2026-12-29: "add a
  focus specifically on draws": yesterday, to date with its 95% interval, and to date by our gap
  over the market, under 2, 2 to 5 and 5 points or more, with the draws' win rate against ours
  and the market's), then every bet to date in the same table
  with the page's ROI and 95% interval (mean ± 1.96 sd/√n), and the goals-caution line while O17
  is unread.
- **Webhook:** `BETS_WEBHOOK_URL` (a GitHub secret; off when unset). The repo is public: logs
  carry counts only. 0 API-Football requests. Evaluation only: odds never reach a model.
- Dry run on 2026-12-29 (nothing posted): 58 bets from 17 matches in the last 36 hours, in one
  message of 6 league embeds; Monday 28 Dec: 37 bets, 16 won, −4.57 units; to date 3,946 bets.
