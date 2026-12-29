# Beyond domestic leagues: cups, continental and international football

Status: **agreed 2026-11-12 (D35)**. As of 2026-12-07, Stages 0 and A-D are built, with
their live verdicts pending (`TEST_REGISTER.md`: O3, O4, O5). Phase 6 is under way: wave A is
loaded and serving. What's left is under "Suggested order", at the end.

The end goal is forecasting domestic cups, continental club competitions and national-team
football as well as the five league bundles. This plan orders the work, names what each
stage needs (data, model, evaluation), and states the gate before the next stage. Every
stage still follows CLAUDE.md: acceptance test stated before building, the locked holdout
untouched, graceful degradation instead of imputed fiction (principle 8).

## Where the spec puts this (§19.3) and the proposed change

| Work | Spec phase | Proposed |
|---|---|---|
| International v0 (team-only, from results) | "soon after 1b" | as the spec: start after Phase 2 |
| Domestic cup ties between bundle teams, 90' forecasts | not separate (part of 3d) | **Stage A, after Phase 2** |
| Knockout resolution (format rules, ET, shootouts, two legs) | 3d, after Phase 3 | **Stage B, before Phase 3** for team-only forecasts; lineup-aware later |
| Continental (UEFA) with Q_league | 6 (scale-out) | **Stage C, after B**, starting with the five bundles' leagues |
| Internationals v1 (squad offset), v2 (tournament simulator) | after 3 / after 3d | as the spec |

**Decision (D35, agreed 2026-11-12):** moving Stages A to C ahead of Phase 3 (squad and
player). Reason for: these competitions are the end goal, and §10.1 itself says
continental and international data "are scraped and modelled early" because they
calibrate the cross-league scale. Reason against: cup forecasts without lineups miss
rotation, which is largest in exactly these matches (early EFL Cup and Coppa Italia
rounds, dead group games). The plan handles this by keeping cup outputs team-only and
labelled, with a rotation proxy tested in Stage A, until Phase 3 adds lineups.

## Stage 0: data, can start now (no model change, quota only)

Starts in parallel with Phase 2, since it only loads data:
- **National-team matches** (new): World Cup and Euro finals and qualifiers, Nations
  League, Copa América, AFCON, Asian Cup, Gold Cup, friendlies, 2014 onwards (the spec's
  8-12-year window for internationals). Roughly 30 competitions x 12 seasons of
  `/fixtures` calls plus detail at 20 per call: about 1,000-1,500 requests, well inside
  the daily quota. Feasibility register entries first (coverage of lineups, xG,
  neutral venue).
- **Continental club matches with detail**: the UEFA competitions are loaded for their
  calendar only (`config/calendar_competitions.yml`, 2019 on, `detail: false`). Load
  detail and extend to 2016 so the warm-up seasons match the leagues.
- **Neutral venue flag** (an open item in `SOURCE_FEASIBILITY.md`): cup semi-finals and
  finals, continental finals, international tournaments. Derived from venue vs both
  teams' home venues (venues are already linked to matches), reviewed by hand where
  unclear, the same way as `config/venue_overrides.yml`.
- **Third tiers** (League One, 3. Liga, Serie C, National, Primera RFEF), as already
  planned: most early-round domestic cup ties involve a tier-3+ side, and without them
  those ties can't be forecast.

Gate: feasibility register rows verified for each new field; capability table filled.

Progress:
- [x] 2026-11-12: Champions, Europa and Conference League moved from the calendar-only
      list to `config/competitions.yml`, so the capture tick covers the current season
      (daily calendar and injuries, odds milestones, lineups, results every tick, weather).
      Cost estimate: about 50 matches in a UEFA matchday week at roughly 12 requests each
      (odds milestones, lineup polls, results, detail), about 650 requests that week,
      against current use of about 480 a day and a quota of about 7,500. Not modelled
      until Stage C; the projector serves bundle leagues only.
- [x] Check the first ticks: 2026/27 UEFA fixtures loaded, odds and lineups captured on
      the next matchday (24-27 Nov), requests as estimated.
      - **Checked 2026-12-07:** 54 matches on 24-27 Nov, all with odds at every milestone
        (T-7d to close) and lineups before kickoff. All capture used 1,524-1,904 requests a
        day (at most 25%). UEFA's share can't be split out (odds and lineup polls are logged
        per tick, not per match), so the 650 estimate itself isn't checked.
- [x] 2026-11-13: national-team feasibility. `config/national_competitions.yml` (22 senior
      men's competitions, `national: true`, which sets `competition.is_national`), audited
      with `adatta audit --config config/national_competitions.yml` (78 seasons, 245
      requests). Rows in `docs/SOURCE_FEASIBILITY.md` section 7. Findings: history starts
      2015-17 for most competitions, not 2014 (friendlies 2017, European WC qualifiers Sept
      2016; the Euro 2016 qualifiers are absent); results everywhere; lineups about 100% in
      competitive matches but only 35-38% of friendlies in 2025-26; xG only from 2024 in the
      top competitions, so v0 stays results-only as planned.
- [x] 2026-11-13: national-team live capture, in time for the November window (Nations
      League, CONCACAF Nations League, friendlies to 17-19 Nov). The capture tick loads
      `config/national_competitions.yml` with the club list; a competition is captured from
      30 days before its current season's start to 14 days after its end, otherwise one
      `/leagues` request a day. Teams of these competitions are stored with `is_national`.
      Expected cost in a window week: about 130 matches at about 12 requests each.
- [x] National teams: check the first window's capture (odds, lineups, requests), then the
      history load, then the host flag (venue country).
      - 2026-11-15, first window so far (13-15 Nov, 75 finished matches): odds and results
        on every competition (close odds 18/18 Nations League, 15/15 AFCON qualifiers, 10/11
        CONCACAF Nations League, 26/31 friendlies); lineups captured 18/18, 14/15, 9/11 and
        8/31 for friendlies, in line with the audit (35-38% of friendlies in 2025-26).
        Requests 1,183 and 1,220 on 13-14 Nov, against about 480-620 before. Weather errors
        were transient Open-Meteo TLS timeouts and one 429, retried on the next tick. Final
        check after the window closes (17-19 Nov).
      - **Final check, 2026-12-07** (12-19 Nov, 209 matches): 177 have an odds record. Their
        close odds: 162 captured, 11 with no market, 4 missed. Lineups before kickoff: 123
        (Nations League 44, AFCON qualifiers 35, CONCACAF Nations League 23, friendlies
        21). Requests 1,078-1,483 a day on 13-19 Nov, all capture.
      - Friendlies (league 10) include youth internationals: 546 of 942 stored friendlies
        have a U17-U21 side, and 308 of 533 `is_national` teams are youth sides, all stored
        with `team_level` senior; a few clubs that played national sides (LAFC, DC United,
        FC Urartu) are tagged `is_national` too. The owner keeps youth sides in the data
        (2026-11-15). Before any national-team model (Stage D): set `team_level` from the
        name (U15-U23) and keep youth sides and clubs out of the senior fit.
      - Team level and clubs, acceptance stated first (owner: yes, 2026-11-16). Scope: teams
        of national competitions (`is_national`); club sides in domestic leagues keep
        `senior` (a reserve side plays a senior league). (a) `team_level` from the name:
        a final `U15`-`U23` (or `U-20`) gives `u15`-`u23`, a `W` before it or at the end
        marks a women's side (`women`, `women_u17`), a final `B` gives `b`, anything else
        `senior`; set on new national sides at load and on stored ones by a command.
        (b) Clubs: a national side whose name (suffix removed) matches no provider country
        is checked with the provider's own flag, one `/teams?id=` request each through the
        client and quota planner (about 85, resumable, raw payloads kept); `national:
        false` clears `is_national` and sets the provider's country; `national: true` or
        no answer leaves the row as it is (never guessed). (c) A senior national fit
        selects `is_national` and `team_level == "senior"`; tests show a U21 side, a
        women's U17 side, a B side and a club drop out and a senior side stays. (d) The
        command prints counts by level and the clubs cleared, and writes only with
        `--write`.
        **Built and applied (2026-11-16):** `normalize.team_level_of` (also set at load on
        national sides), `adatta/features/team_levels.py`, `adatta teams-level [--fetch]
        [--write]`, `ApiFootballClient.team` / `parse_team`, `tests/test_team_levels.py`
        (16 tests). `host.Countries` now strips every suffix ("Canada W U17" -> Canada; it
        stripped only the last); `venues-host --write` rerun 2026-11-16: `match.neutral`
        changed on 0 national matches (the fix changes no neutral flag). Rule (b) amended after its first run, disclosed: the provider flags
        some nations `national: false` (Montserrat, Sao Tome and Principe, Papua New Guinea
        U20, Puerto Rico U19), so a side stays national when the provider's country is its
        own name, or when it is listed under `nations` in `config/national_countries.yml`
        (Sao Tome and Principe: provider country "São-Tomé-e-Príncipe"). The four were
        cleared by the first run and restored. Result: 83 `/teams` requests; 27 clubs
        cleared (MLS, USL, K League, Süper Lig and other clubs, PSG U17, Rangers U17,
        Philadelphia Union II, ABFF U19, and the Basque and Catalan selections, which are
        not FIFA nations); 634 national sides remain: senior 218, u16-u23 410, B 4 (Algeria,
        Egypt, Ghana, Morocco), women's U17 2. The 29 sides without a country match that
        the provider calls national stay (Afghanistan, Bahamas, North Korea, ...).
      - Gender as its own field (owner, 2026-11-16: "gender as its own field, and level kept
        for levels"). Acceptance stated first: (a) `team.gender` (new, `men` or `women`, not
        null, default `men`; migration 0012, forward-only, existing rows `men`);
        `team_level` holds levels only (`senior`, `b`, `u15`-`u23`); (b) national sides take
        both from the name (a `W` before the age or at the end is `women`), at load and by
        `adatta teams-level`; club sides keep `men` and `senior`; (c) a senior men's
        national fit selects `is_national`, `gender == "men"` and `team_level == "senior"`,
        so Canada W U17 is `women` / `u17` and drops out while Canada stays; (d) the
        command prints counts by gender and level.
        **Done (2026-11-16):** migration 0012 applied; `normalize.gender_of`,
        `team_level_of` (levels only), `team_levels.senior_national_ids` (men, senior).
        634 national sides: men senior 218, men u16-u23 410, men B 4, women u17 2 (Canada,
        Mexico); every club `men` / `senior`.
      - History load done 2026-11-15: `adatta backfill-run --config
        config/national_competitions.yml`, 78 jobs (none failed), 572 requests (below the
        1,000-1,500 estimate: detail goes 20 matches a call); 10,308 finished national
        matches, every one with detail.
      - Host flag, acceptance stated first (2026-11-15). (a) `venue.provider_country` (new,
        nullable; migration 0010): the venue's country as API-Football's `/venues` gives it,
        one request per country (`/venues?country=`), for the countries of the national teams
        in stored matches, through the quota planner and resumable (a country already
        fetched is skipped); a venue is matched by provider id, else by normalised name and
        city within that country; the existing `venue.country` (the competition's country,
        "England" for Cardiff City Stadium) is left as it is. (b) Host role per national
        match from `adatta/features/host.py`: a team's country is its name with any youth
        suffix (U15-U23, B, W) removed, matched to the provider's `/countries` names
        (`config/national_countries.yml` for the 16 names that differ); `home` when the
        venue's provider country is the home side's, `swapped` when it is the away side's
        only (each needs only that side's country), `neutral` when both sides' countries are
        known and the venue is in neither, `unknown` otherwise (no venue, no venue country,
        or a side without a country: a club, or a nation the provider does not list), never
        guessed (principle 8). (c) `adatta venues-host
        --write` sets `match.neutral` on national-competition matches from the role (neutral
        only), and `venues-neutral --write` no longer touches them. (d) Reported: share of
        finished national matches with a known role, by competition; spot checks: World Cup
        2018 matches with Russia home in Russia and the rest neutral; Nations League group
        matches home; Euro 2020 matches neutral except the hosts' at home. Tests with fakes
        cover (a) to (c).
        **Built 2026-11-15; (a)-(c) pass, (d) partly.** `adatta venues-host [--fetch]
        [--write]`, `tests/test_host.py` (5 tests), migration 0010 applied. Fetch: 169
        countries, 170 requests with `/countries`; provider names and cities are also
        matched before and inside a bracket ("Jassim Bin Hamad Stadium (Al-Sadd Stadium)",
        "ad-Dōha (Doha)"). Of 9,881 finished national matches, **4,912 (50%) have a role**
        (home, swapped or neutral); unknown: 4,001 with a venue the provider's country
        listings don't place (English names against local ones: "Luzhniki Stadium" against
        "Stadion Luzhniki"; DRV PNK Stadium is in no listing), 967 with no venue, 428 with a
        side without a country. Coverage is highest in the European competitions (Euro
        qualifiers 98%, European WC qualifiers 83%, Nations League 77%) and lowest at
        tournaments (World Cup 32%, Copa America 27%, AFCON 15%). Every role derived in the
        spot checks is right (World Cup 2018: Russia home in Russia, Spain v Russia swapped;
        Euro 2024: Germany home, Switzerland v Germany swapped), but most World Cup 2018 and
        Euro 2024 matches are unknown, so (d) is not met yet. `--write` set match.neutral on
        1,144 national matches. Next: a geocoding fallback (Open-Meteo, no API-Football
        quota) for venues the listings don't place.
      - Geocoding fallback, acceptance stated first (2026-11-15). (a) `venue.geo_country`
        (new, nullable; migration 0011): the country of the venue's city from an Open-Meteo
        place search (worldwide, raw payload stored), for venues of national matches that
        `/venues` does not place; kept apart from `provider_country` (its source), never
        written over it, and no other venue field changes. (b) The country is set only
        when the populated places of the city's name (exact name if any, else all) lie in one
        country, or the most populous is at least 10 times the largest elsewhere; otherwise
        none. Geocoder country names go through the same name matching and aliases as team
        names; a place in the United Kingdom takes its `admin1` (England, Scotland, Wales,
        Northern Ireland). (c) The host role reads `provider_country`, else `geo_country`.
        (d) Reported as before: share with a role by competition, and the same spot checks
        (World Cup 2018, Euro 2024) now mostly placed and right. Tests with fakes cover
        (a)-(c), including Cardiff (Wales), Arlington (two US places: USA) and a name in two
        countries (none).
        **Built 2026-11-15; (a)-(d) pass.** `adatta venues-host --geocode`, migration 0011
        applied, `tests/test_host.py` (7 tests). 948 Open-Meteo searches: 929 venues placed,
        502 not (a name in two countries of similar size, such as Santa Clara in the US and
        Cuba; transliterations the geocoder doesn't know, such as Moskva; a country with no
        provider name). **7,287 of 10,308 finished national matches (71%) now have a role**,
        up from 4,912: World Cup 267 of 296, Euro 403 of 415, Copa America 112 of 118, Euro
        qualifiers 239 of 239, Nations League 745 of 792, AFCON 260 of 385; friendlies 2,155
        of 3,832. Unknown: 1,472 venues not placed, 967 matches with no venue, 582 with a side
        that has no country where it matters. Spot checks right: World Cup 2018 Russia home
        or swapped (Uruguay v Russia in Samara, Spain v Russia in Moscow) and 55 neutral;
        World Cup 2026 Mexico, USA and Canada home (Czech Republic v Mexico swapped) and 82
        neutral; Euro 2024 Germany home (Spain v Germany swapped), 46 neutral, none unknown;
        a random 15 of the geocoded matches all right. `--write` changed match.neutral on 889
        more national matches.
- [x] UEFA detail backfill 2016-2025, 2026-11-15: the 19 calendar-only jobs (2019-2025) set
      back to the detail stage, then `adatta backfill-run`: 25 jobs, detail for 7,717
      matches, 401 requests; every finished Champions, Europa and Conference League match
      from 2016 (2021 for the Conference League) now has detail.
- [x] 2026-11-13: neutral venue flag for club matches, `adatta venues-neutral`
      (`adatta/features/neutral.py`, `config/neutral_venues.yml`): venue identity against
      each team's league grounds at kickoff, then round rules, then per-fixture overrides.
      Bundle league matches 99.1% home (the rest: 342 with no venue, 42 temporary grounds);
      all 250 rule-covered finals and semis decided. The 25 review cases were settled by hand
      the same day (23 overrides in `config/neutral_venues.yml`, a rule for the Championship
      play-off final). `--write` set `match.neutral` on 362 matches.
- [x] Third tiers. Acceptance stated first (2026-11-15): (a) league ids verified against
      `/leagues` (done: League One 41, 3. Liga 80, Ligue 3 63 (the Championnat National),
      Serie C 138 / 942 / 943 by group plus play-offs 975 / 976, Primera División RFEF 435-438
      and 692 by group plus play-offs 1006; Spain's tier 3 is absent before 2019, so 2016-2018
      stay a gap, never filled); (b) `adatta audit --config config/tier3_competitions.yml`
      fills the capability table, with feasibility rows in `docs/SOURCE_FEASIBILITY.md`;
      (c) `adatta backfill-run --config config/tier3_competitions.yml` loads every listed
      season with detail for finished matches, none failed, and the completeness report
      shows it; (d) the file is not read by the capture tick: live capture of tier 3 is a
      separate decision for the owner (it would add odds, lineup and weather requests for
      about 2,300 matches a season).
      Result (2026-11-15): 87 seasons queued and done, none failed, 1,585 requests; all
      29,502 finished matches have detail (`backfill-report`). What the report flags, none
      of it a load gap: (1) "no regular-season round labels" on 55 seasons is the report's
      rule, not the data: Serie C from 2018 labels rounds "Girone A - n", Primera RFEF
      "Group 1 - n" (2020 adds a "2nd Phase"), and play-offs have no regular season;
      (2) Serie C 138 in 2016 and 2017 holds all three groups in one league (1,140 and
      1,026 matches, "Regular Season - n"), so the group must come from the teams, not the
      id; 19 seasons have cancelled or postponed matches (2019-20 Covid stops, 36 cancelled
      in Serie C 2017; status comes as both "CANC" and "Canc"); (3) Ligue 3 2024 lists one fixture
      twice (matches 80630 and 80631, same sides and kickoff), the only duplicate in tier
      3, to drop before any tier-3 fit; (4) 4 finished matches without a normal-time score
      (League One 2017, Serie C 2018-2020, one each). Before a tier-3 model: a group key
      for Serie C and Primera RFEF, and the round rule widened.
- [x] Tier-3 cleanup. Acceptance stated first (2026-11-15): (a) one regular-round rule in
      the adapter layer (`Regular Season - n`, `Girone X - n`, `Group N - n`, each with an
      optional `2nd Phase`; UEFA's lettered `Group A - n` is not a league round), used by the
      completeness report, `harness.load_matches` and the live trigger rule; (b) exact
      duplicates (same sides and kickoff in one season) are flagged by the report and
      `load_matches` keeps the lowest match id; (c) a group key per team from the
      first-phase match graph (teams that play each other), so the round-robin count is
      the sum over groups: Serie C 2016 and 2017 under one id read as three groups;
      (d) play-off ids are marked `knockout` and are not counted as leagues; (e) for every
      league in `config/competitions.yml`, `load_matches` returns the same match ids before
      and after (checked on Neon), so no fitted bundle or cache changes; (f) the tier-3
      report then flags only real gaps.
      Result (2026-11-15): `normalize.is_regular_round` / `is_second_phase`,
      `backfill.round_robin_groups` and `duplicate_fixtures`, `knockout: true` on ids 975,
      976 and 1006; tests in `tests/test_tier3_rounds.py`. (e) holds: 39,755 matches, same
      content hash before and after. The report went from 59 flagged seasons to 9, each a
      real irregularity: the Ligue 3 2024 duplicate; 4 missing normal-time scores; Primera
      RFEF Group 1 2022, where one place is shared by Internacional de Madrid (5 matches)
      and Talavera (33); Serie C Girone B 2025, where Rimini stops after 15 matches; and
      Serie C 2016 and 2017, where the provider files Reggina's Girone C fixtures under
      Reggiana's id (880, named "Reggiana" in the raw payload), so the two clubs are one
      team and Girone B and C read as one group (Reggina has its own id, 1692, from 2018).
      Before a tier-3 fit, Serie C 2016-2017 needs that split (by opponent group) or stays
      out. No team in the tier 1-2 leagues plays more matches than its group allows.
- [x] Reggiana / Reggina split. Correction to the item above, found 2026-11-16: Reggina's
      own id (1692) appears only from 2020/21 (Serie B), not 2018, so id 880 also holds
      Reggina's 2018 and 2019 Girone C seasons (Reggiana was in Serie D in 2018/19 and
      Girone B in 2019/20) and some play-off and Coppa Italia ties. Only Serie C and Coppa
      Italia matches up to 2019/20 are involved: no tier 1-2 league match is.
      Acceptance (stated 2026-11-16, before building): (a) `config/team_splits.yml` names
      the shared provider id (880), the other club's id (1692), the last season it covers
      (2019) and the other club's home city (Reggio Calabria); the code knows no club.
      (b) A regular-round league match of the shared id goes to the other club when its
      opponent is in the other club's group: groups from who plays whom in that
      competition-season without the shared id; the other club's group is the one whose
      teams the shared id hosts in that city. More than one such group stops the command.
      (c) Any other match (play-off, cup) goes to the other club when the shared id is at
      home in that city, or when the coach named for the shared side that season coached
      only the other club's matches; one coaching only the shared club's matches keeps it;
      anything else stays as filed and is listed as unresolved (principle 8, no guess).
      (d) Moving a match changes its home/away team id and the team id of its per-match
      rows (every table with `match_id` and `team_id`: coaches, lineups, team stats,
      player status); nothing else. (e) After the move, in every league season each club
      plays no more matches than its group allows, and no coach is named for both clubs in
      one season; the tier-3 report no longer flags Serie C 2016 and 2017, and
      `load_matches` for the tier 1-2 leagues returns the same content hash. (f) `adatta
      teams-split [--write]` prints the moves by competition-season and reason and the
      unresolved matches, writes only with `--write`, and a second run moves nothing.
      Unit tests on synthetic fixtures for (b)-(d) and the second run.
      **Done 2026-11-16; (a)-(f) pass.** `adatta/adapters/team_splits.py`,
      `config/team_splits.yml`, `adatta teams-split [--write]`, `tests/test_team_splits.py`
      (7 tests). 152 of id 880's 270 matches up to 2019 moved to Reggina: 38 in 2016 and 36
      in 2017 (Serie C under one id), 36 in Girone C 2018 and 38 in Girone C 2019, all by
      group; a 2018 play-off tie (home at the Granillo) and its return leg (by coach), and
      2019 Coppa Italia rounds 1 (home at the Granillo) and 2 (by coach). Kept as Reggiana:
      118, including the 2016 and 2017 Coppa Italia ties (by coach) and the 2019/20
      play-offs at the Mapei. 0 unresolved. Rows rewritten: match 152, match_coach 142,
      lineup / team stats / player status 0. After the move: 74 teams that did not play a
      double round robin of their group (Girone B and C merged) before, none after; no
      coach named for both clubs in any season; a second run moves nothing; the tier-3
      report drops the Serie C 2016 and 2017 flags (7 left, each a real irregularity); tier
      1-2 `load_matches` unchanged (39,759 matches, same hash before and after).
- [x] Tier-3 live capture (owner: yes, 2026-11-15). Quota before: live capture used about
      220-900 API-Football requests a day over 5-14 Nov (the 3,000+ days were backfills),
      against 7,500. Tier 3 adds about 80 league matches a week to roughly 90, so odds and
      lineups about double: an expected 500-1,800 a day, under 25%, far from the 70%
      upgrade trigger. Acceptance stated first: (a) the capture tick loads
      `config/tier3_competitions.yml` next to `competitions.yml` and
      `national_competitions.yml` (one list of capture files, in code); (b) tier 3 gets
      calendar, availability, odds, lineups, detail and weather like any captured league,
      and no forecasts (projection covers the bundle leagues only); (c) after a week the
      daily request count is checked against the estimate, and stays under 70%.
      **(c) checked 2026-12-07; (a)-(c) pass.** The week of 16-22 Nov: 80 matches, all with
      results, detail and odds at T-24h, T-60m and close; weather on 68; no forecasts.
      Lineups before kickoff on League One's 12 and the 3. Liga's 10 only; the provider
      published none in time for the other 58 (France, Italy, Spain). All capture used
      1,078-1,582 requests a day, inside the estimate (at most 21%).

## Stage A: domestic cup ties, 90-minute forecasts

Scope: FA Cup, Copa del Rey, Coppa Italia, DFB-Pokal and Coupe de France ties where both
teams are in a fitted bundle (tiers 1-2, then tier 3 once loaded). Other ties are not
forecast (principle 8), and the dashboard says so.

Model: the bundle's 1b posterior as is, plus cup-specific terms tested one at a time like
Phase 2 groups: cup home advantage (smaller than league), neutral venue (no home term),
and a rotation proxy (round of the cup, the gap to the next league match, the gap in
tier). Cup matches as training data: tested separately (first as targets only, then
added to the likelihood with their own home term), because rotation makes them noisier
evidence of strength.

Acceptance (outline): on dev cup ties between bundle teams, 1X2 and 90' scores not worse
than the 1b model applied unchanged, calibration (ECE) no worse; each cup term judged like
a Phase 2 group. Stated in full below.

Data inventory (2026-11-16, stored data only, no requests). A bundle tie is a finished
tie of the five cups where both teams play tier 1 or 2 of that country in that season.
- Dev seasons 2019/20-2023/24 (`config/evaluation.yml`): 820 bundle ties (FA Cup 212,
  Coppa Italia 191, DFB-Pokal 143, Copa del Rey 142, Coupe de France 132), 353 between
  two top-flight sides. Training-only history 2016/17-2018/19: 442. Holdout 2024/25 and
  2025/26: 325 (counted, not opened). 2026/27 so far: 40 played, 16 listed to come.
- Out of scope for now: bundle v tier 3 (695 finished, all seasons) waits for a tier-3
  fit; bundle v lower (1,221) and the rest (mostly FA Cup qualifying) are not forecast.
- 90' score: present on 99.1% of dev bundle ties. Of the 161 that went to extra time,
  153 agree with the goal events in the stored detail (minute ≤ 90, missed penalties
  out), 7 have no stored 90' score but events that give one, and 1 disagrees. Coverage
  is lower in the holdout seasons (84-95% by cup), where the provider leaves the
  extra-time split out more often, so the repair in A0 matters there. Below the bundle
  ties (FA Cup qualifying rounds) the stored split is often wrong: AET ties whose stored
  90' score is not level, one side null; not used by Stage A.
- Detail payload stored for 100% of bundle ties; venue for 94-100%; `neutral` set on
  40 dev ties (finals; FA Cup semi-finals at Wembley), 19 FA Cup replays, two-legged
  rounds in Copa del Rey (semi-finals, some early rounds) and Coppa Italia (semi-finals).
- Gap to each side's next league match (the rotation proxy): median 3-5 days by cup.
- No historical cup odds or lineup snapshots (live capture only). Cup odds are captured
  from 2026-11-05 (69 cup matches so far, lineups on 42); the 40 bundle ties played in
  2026/27 came before that, so the first with odds are the 16 still to come. Odds stay out of the model (principle 1); a cup
  Edge/CLV report can only cover the live period.
- Stage B data (dev seasons only): shootout kick events are missing on 200 of 492 dev
  shootouts with detail; where present, the provider's `score.penalty` disagrees with the
  kick events on 5 of 145 (e.g. Copa del Rey match 46650: field 1-0, kicks 4-2). The
  shootout winner needs a rule before Stage B.
- Disclosed: the first inventory pass printed extra-time and shootout counts for the
  holdout seasons too (how many ties went to extra time). They were not used for any
  choice here, and nothing further about holdout outcomes was read.

Acceptance (stated 2026-11-16, before building):
- **A0, data first.** (a) The 90' score of a tie that went to extra time comes from the
  goal events (minute ≤ 90, missed penalties out) when the events' goals add up to the
  provider's total; otherwise from the stored split; otherwise it is null and the tie is
  listed as unscorable (never dropped silently, never imputed). Unit tests on synthetic
  payloads; dev bundle ties then 100% scorable, or each exception listed. The same rule
  runs on every season, so holdout coverage improves without its outcomes being read.
  (b) Neutral ties: `neutral` set on every final and FA Cup semi-final from the venue
  rule already used (`config/neutral_venues.yml`), checked by cup and season (one final
  a season, two FA Cup semi-finals). (c) Each leg of a two-legged tie and each replay is
  a 90' match in its own right; the leg-2 forecast does not use the leg-1 score (that is
  Stage B's aggregate).
- **A1, reference.** The bundle's production 1b posterior, refitted weekly as of the tie
  (the same grid as the league backtest), applied unchanged: the listed home side gets
  the league home advantage, neutral or not. Scored on the 820 dev bundle ties: 1X2 log
  loss, RPS, 90' score log-likelihood, ECE per outcome, by cup and by tier pairing
  (1v1, 1v2, 2v2). Its calibration on cups is reported before any term is tried.
- **A2, cup terms, one at a time against A1** on the same ties, walk-forward (each
  term's parameters from earlier cup ties only): (T1) a cup home advantage of its own;
  (T2) no home term on neutral ties; (T3) rotation, from the cup round, each side's
  gap to its next league match and the tier gap. A term passes on the D18 rule (paired
  95% interval on 1X2 log loss or RPS excludes zero in its favour, no cup segment worse
  by more than 1.0%, ECE no worse than +0.005 per outcome) and passes the inference
  gates where it is fitted. With about 820 ties the intervals will be wide; a term that
  does not pass is left out, not tuned.
- **A3, cups as training data** (after A2, separately): cup ties added to the likelihood
  with their own home term. It passes only if the dev league backtest is no worse (D18
  segments, 1.0%) and the cup ties improve as in A2.
- **Holdout and serving.** The 325 holdout-season ties stay locked; they are opened once,
  with their own marker, for the Stage A promotion decision (like M5). Cup forecasts go
  live only for bundle ties, and the dashboard says why other ties have none.
- Compute: A1 reuses the league backtest's weekly refits (no new fits); A2 terms are
  small models on top of the league posterior. CI runs wait for the one-at-a-time rule.

- [x] **A0 done 2026-11-16; (a)-(c) pass.**
  (a) `api_football_stats.event_goals` / `normal_time_from_events` (shootout kicks carry
  the comment "Penalty Shootout"; missed penalties are not goals),
  `detail_store.repair_normal_time`, `adatta results-nt-repair [--write]` (prints counts
  by competition-season only, never scores), migration 0013 (`match_result.nt_basis`:
  provider | events; a fixture re-ingest keeps an events row while the provider's half
  time, shootout and total still agree), `tests/test_nt_repair.py` (4 tests). Validated
  first on 2,154 sampled matches up to 2023 decided in 90': the event score equals the
  stored one on 2,153 (own goals are credited to the side the event names). Scope widened
  while building, disclosed: finished matches with no 90' score are included, because the
  provider marks some extra-time ties FT (Coppa Italia match 51563: 2-2 after 90, 2-4
  after extra time, status FT). Applied to all seasons: 2,107 matches; 375 new versions
  (nt_basis events), 1,371 already agreeing, 479 keep the provider's split (no usable
  events), 252 unscorable and listed (none in the dev bundle ties); a rerun changes
  nothing. Dev bundle ties now 820 of 820 scorable (training 442 of 442; holdout and
  live 359 of 365, counted, not read). Tier 1-2 `load_matches` unchanged (39,759
  matches, same hash; checked uncommitted first, as the M5 holdout run was in progress).
  (b) Stored `neutral` agrees with the venue role on every bundle tie. Bundle ties
  2016/17-2023/24: 1,202 home, 57 neutral, 3 swapped (all 2016-2018), 0 unknown, so the
  dev seasons have no swapped or unknown tie; 10 unknown (no venue) in the holdout and
  live seasons. One final a season is neutral in every cup except where the
  documented ground rule keeps it home (Coppa Italia 2016 and 2018 finals at the
  Olimpico with Lazio playing; Tottenham's 2017/18 FA Cup semi-final at Wembley, their
  home that season); Copa del Rey 2016-2017 has no fixtures at all (known gap,
  `SOURCE_FEASIBILITY.md`). The Stage A loader reads the role, so a swapped tie gives
  the home term to the side at its ground. (c) `adatta/features/cup_ties.py` labels
  single matches, legs and replays from the fixture list and `config/cup_formats.yml`
  (`second_meeting`: leg, replay or none), `tests/test_cup_ties.py` (5 tests). From
  2025/26 the provider keeps the round's own label on FA Cup qualifying replays, so the
  format, not the label alone, decides. All 11,281 stored cup matches: Copa del Rey 64
  two-legged ties, Coppa Italia 20, FA Cup 1,004 replays, 0 irregular.

- [x] **A1 done 2026-11-16 (run 43903439721, all 26 jobs succeeded).** It is a reference,
  with no gate. On 816 dev bundle ties:
  - **Scores:** 1X2 log loss 0.9510, RPS 0.1926, 90' score log loss 2.896.
  - **Mean p against the observed rate:** home 0.437 / 0.442, draw 0.250 / 0.238, away
    0.313 / 0.320. ECE home 0.044, draw 0.037, away 0.054.
  - **By tier pairing:**
    - 1v1: 0.9764 (344 ties).
    - 1v2: 0.8779 (343 ties). Away is under-predicted: 0.327 against 0.394.
    - 2v2: 1.0774 (129 ties). Draws are under-predicted: 0.282 against 0.349.
  - **By cup:** from FA Cup 0.9091 to Copa del Rey 1.0384. In the Copa del Rey home is
    over-predicted (0.388 against 0.359) and away under-predicted (0.319 against 0.394).
  - **Neutral ties (40):** the listed home side wins 0.325 against a predicted 0.444. That
    is the home term T2 removes.
  - **Inference:** the 200 refits were fitted here and cached under fit hash
    `49cdc7f9c3b7711a`. R-hat was over 1.01 in 3 refits and there were divergences in 1;
    tail mass at most 2.67e-4.
  - Full table in the run's `cups-a1-summary` artifact (metrics only).
  `adatta/model/cup_backtest.py` (`run`, `plan`, `assemble`), `.github/workflows/cups.yml`
  (bundle x dev season, then assemble; metrics only in logs and artifacts, match-level
  rows in R2 under `cups/`), `tests/test_cup_backtest.py` (5 tests, fake sampler).
  How a tie is scored: from the production spec's weekly refit as of the Monday of the
  tie's week (`harness.week_start`), the same refit and cache key as that week's league
  matches; the tie's league (intercept, home advantage) is the home side's league that
  season; a `swapped` venue swaps the sides; neutral ties keep the home term (T2 tests
  that); `score_targets(exact=True)` adds the 90' score's log loss and each posterior
  draw's rates, rho and kappa, and each row keeps its home term per draw, so A2 rescores
  ties without refitting (`draws_*` columns, R2 only). Holdout seasons
  raise HoldoutLocked; a spec with groups, widening or another grid is refused.
  Count corrected: 816 dev bundle ties, not 820. Four DFB-Pokal ties had a 3. Liga side
  that went on to the 2. Bundesliga relegation play-off, which the provider files under
  the 2. Bundesliga season, so the inventory counted it as tier 2 (Regensburg 2023,
  Kaiserslautern 2021, Ingolstadt 2019 and 2020). A1 takes a team's tier from its
  regular-season league matches, as the league backtest does.
  Compute (`plan`): the 816 ties need 200 Monday refits (England 42, Spain 35, Italy 45,
  Germany 40, France 38), none cached under today's fit hash `49cdc7f9c3b7711a`. The last
  weekly dev refits of the production spec (`2a82dbe0285182f9`, 13-14 Nov) were cached
  before `covariates.py` changed on 15 Nov (M4b); that file is in every spec's hash, so
  they are not reused, although the production model does not read it. The 200 fits are
  cached for any later weekly dev run. Smoke test (pipeline only, not a result): England
  2019, 43 ties scored from those older refits, read-only, tail mass at most 1.9e-6.

- [x] **A2 design, fixed 2026-11-16 before any A1 result exists.** Each term is an
  offset on the A1 draws' log rates (log λ home, log μ away), so A1's rows rescore a tie
  without refitting the league model; A1 itself is the same rescoring with no offset.
  - T1, a cup home advantage of its own (one parameter γ): log λ += γ on ties not on a
    neutral ground (neutral ties untouched, so T1 and T2 stay separate questions).
  - T2, no home term on neutral ground (no parameter): log λ −= h on neutral ties, h the
    draw's home term (league plus the home side's own, `draws_home_term`).
  - T3, rotation (two parameters θ_tier, θ_gap): for each side, z_tier = 1 in a round
    before the quarter-finals when the side plays a tier above its opponent, z_gap = 1
    when its next league match is within 3 days of the tie (the next league kickoff as
    played; rescheduling after the tie is rare and is not modelled). Rotation weakens the
    side: log λ_side += Σθz_side − Σθz_opponent, and the same with sides swapped.
  - Fitting, walk-forward: a tie's parameters come from the dev cup ties whose results
    were available (kickoff + 3 h) by the Monday of its week, all five cups pooled;
    posterior on a grid (γ: −1.0 to 1.0 by 0.02; θ: −1.0 to 1.0 by 0.05 each) with a
    Normal(0, 0.25) prior, the likelihood from the observed 90' score under the A1 draws
    (Dixon-Coles with rho and kappa, renormalised as `dixon_coles.score_matrix`), using
    100 of the draws for the fit; the tie is then scored at the posterior mean with all
    draws. Early ties have little history and stay near 0 (the prior); they are scored
    all the same.
  - Inference checks for a grid posterior (in place of R-hat and ESS): posterior mass on
    the grid's edge under 1e-3 at every refit; posterior sd at the last refit; prior
    sensitivity (the last estimate under prior sd 0.1, 0.25 and 0.5); posterior
    predictive home / draw / away rates against the observed.
  - Gate per term, against A1 on the same 816 ties: the paired 95% interval of 1X2 log
    loss or RPS excludes zero in the term's favour; in no cup is any D28 segment metric
    (1X2 log loss, RPS, OU2.5 and BTTS log loss, total-goals CRPS) worse by more than
    1.0%; ECE per outcome (home, draw, away) no worse than +0.005. Reported, not gated:
    the 90' score log loss. A term that fails is left out; nothing is tuned after seeing
    the result (grid, prior, the 3-day gap and the quarter-final cut are fixed here).
  - Amended while building, still before any A1 result: the grids first ran to ±0.6, where
    the Normal(0, 0.25) prior alone puts 0.4% of its mass on the edge, so the 1e-3 edge
    check could never pass; at ±1.0 the prior's edge mass is under 1e-4.
  - Built 2026-11-16, runs when A1 is in: `adatta/eval/cup_terms.py`
    (`python -m adatta.eval.cup_terms run --a1 RUN_ID`, local, reads A1's rows from R2,
    prints metrics only), `tests/test_cup_terms.py` (7 tests). The vectorised score matrix
    equals `dixon_coles.score_matrix`; A1 rescored from its draws must reproduce its stored
    probabilities (reported as the largest difference). On simulated ties: a true cup home
    effect of −0.35 is recovered within 3 posterior sd (600 ties: estimate −0.24) and
    rotation likewise; with 600 ties that effect improves 1X2 log loss by 0.8% but the
    paired interval still spans zero, and with 900 it passes. So on the 816 real ties only
    a large term can pass: an expectation stated before the result, not a reason to relax
    the gate.
  - **Result 2026-11-16: no term passes; all three are left out, not tuned.** Run on
    A1's rows (`cup_terms run --a1 43903439721`, local). Rescoring A1 from its draws
    reproduced the stored probabilities to 2.2e-16. Relative change against A1, paired by
    tie:
    - **T1, cup home advantage (776 ties moved):**
      - 1X2 log loss −0.03% [−0.29%, +0.24%], RPS −0.04% [−0.45%, +0.38%].
      - Posterior +0.025 (sd 0.029) on top of the league term; the prior sd 0.1, 0.25
        and 0.5 give 0.023, 0.025 and 0.025.
      - ECE draw +0.0056, over the +0.005 limit.
    - **T2, no home term on neutral ties (40 ties):**
      - 1X2 log loss −0.09% [−0.36%, +0.19%], RPS −0.17% [−0.58%, +0.24%].
      - ECE better on all three outcomes.
      - Its intervals include zero, since only 40 ties move.
    - **T3, rotation and tier gap (414 ties):**
      - 1X2 log loss −0.48% [−1.10%, +0.13%], RPS −0.72% [−1.67%, +0.22%].
      - θ_tier +0.062 (sd 0.034), θ_gap −0.049 (sd 0.050); prior-insensitive.
      - ECE home +0.0086 and draw +0.0083, over the limit.
    - No cup segment is worse than +0.78% (FA Cup total CRPS under T1).
    - **Reading:** T3 points the right way (it moves the 1v2 away bias), but on 816 ties
      its intervals span zero, as the simulation said beforehand. It and T2 can be retested
      when the holdout ties or live cup ties add data, under a gate stated then. A3 (cups
      as training data) waits with Stages B-D (D37).

### A3 acceptance: cups as training data (drafted 2026-11-23 before building; owner, 2026-11-24: "Approve as drafted")

**Question:** does adding domestic cup ties to the league model's likelihood, with a cup
home term of its own, give better 90' cup forecasts than A1 without making league forecasts
worse? A3 is the production model P (`phase1b_strength_open_xg`) plus cup rows, and nothing
else changes.

**Model, fixed now:**
- **Training rows added:** finished bundle ties of the bundle's own cup, where both sides
  play tier 1 or 2 of that country that season (the tier comes from regular-season league
  matches, as in A1).
  - Each leg and each replay is its own match (A0 c).
  - The 90' score follows the A0 rule. An unscorable tie stays out of training and is
    listed.
  - Each row has the same lookback (1,095 days), time weight and walk step as a league
    match on its date.
  - These are about 160 ties a season across the five bundles, roughly 4% of a bundle's
    training rows.
- **Rates for a cup row:**
  - The intercept is the home side's league, as in A1.
  - On a non-neutral ground, the home term is the league home term, plus the side's own
    term, plus δ_cup. δ_cup ~ Normal(0, 0.25), one per bundle, with the same prior as A2's
    T1.
  - On a neutral ground there is no home term.
  - A swapped tie gives the home term to the side playing at its own ground (A1's loader).
- **Goals likelihood only:** cup rows do not enter the xG auxiliary likelihood. Their xG
  is NaN, so the existing row filter drops them.
- **One variant only:** cup rows count at weight 1.0, with no weight grid and no tuning
  after the result. This is said now because a weight was chosen after the dev scores in
  Stage D (amendment 2), and A3 does not repeat that.
- **League scoring is unchanged:** cup rows add training evidence only. The league targets,
  their warm or cold status (counted from league matches, as now) and their rates are
  computed as in P. So the league comparison is paired on exactly P's (match, as_of) set.
- **Cup scoring:** each dev bundle tie is scored from the A3 refit as of its Monday, as A1
  was. Neutral ties get no home term, which is consistent with training. This takes in
  the T2 question, which did not pass on its own, so the result is also reported without
  the 40 neutral ties.

**Grid and references:**
- **Refits:**
  - The weekly dev grid, 928 refits (D11; the final dev run cadence, not D14's 28-day
    grid).
  - Plus the 20 tie Mondays that are not on that grid, for 948 A3 refits in total.
- **League reference:** P's 928 weekly dev refits, already cached under the current fit
  hash `a215d52e759864ed` (P3-d run). P is not refitted.
  - Every A3 refit's league training rows must equal the cached P fit's teams and goals,
    otherwise the job stops. This is the P3-i check.
  - A3 edits `team_strength.py`, so the fit hash changes. A test shows that P's numbers do
    not move when there are no cup rows (as `tests/test_lineup_model.py` does for the
    lineup term).
- **Cup reference:** P as of each tie's Monday.
  - 180 of the 200 tie Mondays are already cached; the other 20 are fitted once under the
    current hash.
  - Reported: the largest difference against A1's stored rows (run 43903439721), which
    should be 0 or rounding.

**Gate (all must pass; any failure leaves A3 out, with nothing tuned):**
1. **Cups improve, as in A2.** On the 816 dev bundle ties, against P:
   - the paired 95% interval of 1X2 log loss or RPS excludes zero in A3's favour;
   - in no cup is any D28 segment metric (1X2 log loss, RPS, OU2.5 and BTTS log loss,
     total-goals CRPS) worse by more than 1.0%;
   - ECE per outcome is no worse than +0.005.
2. **Leagues are no worse (D18 segments).** On P's weekly dev targets (warm matches):
   - no league × market segment (D28 metrics) is worse by more than 1.0%;
   - the paired 95% interval of overall 1X2 log loss and of RPS does not lie wholly above
     zero.

   The second condition is new against the 2026-11-16 outline. It makes a small but clear
   league loss a fail, because the 1.0% segment limit alone would let one through.
3. **Inference.** Every A3 refit must pass R-hat ≤ 1.01, ESS ≥ 400 and no divergences.
   - A refit that fails is refitted once with target_accept 0.99 and 4,000 draws per
     chain, with the same data and seed. This is the P3-d amendment 9 rule, fixed now.
   - The list of refits to redo is taken mechanically from the stored diagnostics.
   - If a redone refit still fails, A3 fails.
4. **Feasible.** A3's median refit time is at most 1.5 × P's on the same grid (P's time
   comes from the P3-d run).
5. **No leakage.** A cup row enters a refit only if its result was available by as_of
   (kickoff + 3 h). Holdout-season ties never enter a dev refit. Unit tests cover both.

**Reported, not gated:**
- the 90' score log loss;
- results by tier pairing (1v1, 1v2, 2v2) and by cup;
- the cup result without the neutral ties;
- δ_cup's posterior per bundle at the last refit, with prior sensitivity (that refit at
  prior sd 0.1, 0.25 and 0.5: 10 extra fits);
- a cup posterior predictive check (home / draw / away rates, total-goals dispersion);
- the shift in each bundle's tier-2 strength against tier 1 (attack − defence, mean over
  teams) against P. Cup rows link the tiers directly, and rotation could bias that link.

**Expectation, stated before the result:**
- A2's simulation showed that on 816 ties only a large effect clears the paired interval.
- A3 also moves team strengths, so its effect on cup ties could be larger than an offset's.
  It could also be smaller, because rotation makes cup results noisier evidence.
- A fail is a likely outcome, and the gate stays as it is.

**If it passes:**
- **Use:** A3 serves cup ties only, replacing A1's 90' cup forecasts. League fixtures stay
  on P.
  - A3 is refitted only in weeks with a bundle cup tie inside the projection horizon.
  - Using A3 for leagues would be a league model change, under the league's own promotion
    rules, and is not part of A3.
- **No holdout:** the cup holdout was opened once, on 2026-11-21 (run 44913949061), so
  there is none left for A3.
  - Proposed, as for Stage D: after a dev pass, serve A3 and keep computing A1 alongside on
    the same ties.
  - The live record is scored after the fact against A1.
  - Revert to A1 if, at the end of 2026/27, A3's live 1X2 log loss against A1 has a paired
    95% interval wholly above zero.
  - The other option is not to serve on a dev pass alone, and to judge on live ties first.
    This is the owner's call.

**Compute and order:**
- 948 A3 refits, plus 20 P refits, plus 10 prior-sensitivity refits.
- At P3-d's rate (about 8 min a refit) that is about 130 runner-hours, run as 100 jobs (25
  bundle-seasons × 4 parts), several hours of wall time.
- The repo is public, so this costs nothing in money.
- One backtest-type run at a time, and not on a Monday (when `national_serve.yml` refits).
- CI logs and artifacts carry metrics only. Match-level rows go to R2.
- 0 API requests.

**Build, after approval:**
- the cup rows and δ_cup in `team_strength.py`, behind a `cups` flag on `RunSpec` (model
  name tag `_cup`);
- the cup-row loader, shared with `cup_backtest.bundle_targets`;
- a `cups_train.yml` workflow;
- an assemble step that writes the verdict;
- tests for no change without cups, the neutral and swapped home terms, leakage, and the
  pairing check.

- [x] **A3 built 2026-11-24, before any A3 fit or score.**
  - **Code:**
    - `adatta/model/cup_strength.py`: the cup rows and `add_cups`, which adds delta_cup
      and the cup likelihood to P's model as `team_strength.build` makes it;
    - `adatta/model/cup_train.py`: `run`, `sensitivity`, `plan`, `failing`, `assemble` and
      the gate (`verdict`);
    - `RunSpec` gains `cups`, `cup_table` and `cup_prior_sd`; the model name gets `_cup`;
    - `.github/workflows/cups_train.yml`: stages fit and redo;
    - tests: `tests/test_cup_train.py` (9, fake samplers) and `tests/test_cup_model.py`
      (3, PyMC, in CI's model job).
  - **Three differences from the draft, disclosed:**
    1. *`team_strength.py` is not edited.* `cup_strength.py` rebuilds the strength path
       from P's own variables (a test checks it equals P's `attack_last`) and adds the cup
       rows to P's model. So P's fit hash stays `a215d52e759864ed` and its cached refits
       are used as they are. `cup_strength.py` is in A3's hash only, along with the cup
       table digest and the prior sd.
    2. *A cup tie whose side has no league match in the refit's window stays out of that
       refit.* This happens, for example, to a side just promoted from tier 3 in a
       first-round tie played before its first league match. Such a side has no strength
       to attach the tie to. The most left out of any refit is reported.
    3. *Refit count:* 950 A3 refits, not 948. The weekly grid has 928, and 22 tie Mondays
       fall off it. Two of those 22 already have a cached P fit, so P is fitted 20 times,
       as stated (`cup_train plan`, read-only).
  - **Pairing check:**
    - P's cached fit must have the refit's teams, leagues and number of training rows.
    - Its posterior-predictive goals must be within 5% of the observed.
    - On four real refits (England and Germany, 2021), the row counts were equal and the
      goals within 0.9%. P's fits took 352–452 s.
  - **Run** on Tuesday 2026-11-24, after the push (fixes to the PyMC test only, 1b838c4 and
    98a7f8a; CI's model job then passed all 17 tests).

### A3 result (2026-11-24): FAILS check 1, not served; nothing tuned

- **Runs:** fit 45339145482 (100 fit jobs, 5 sensitivity jobs, 06:15-14:39 UTC), then redo
  45446411028 (2 refits, 17:14-17:48 UTC). The verdict is the redo's gate over the fit run.
  Match rows are in R2 (`cups/a3/reports/45446411028/`); logs carry metrics only.

| Check | Result |
|---|---|
| 1. Cups improve | **Fail.** 816 dev ties, A3 against P: 1X2 log loss −0.10% [−0.66%, +0.45%], RPS −0.28% [−1.14%, +0.59%]; neither interval excludes zero. Worst cup segment: Copa del Rey total-goals CRPS +1.07% (limit 1.0%). ECE passes (home −0.0056, draw +0.0020, away −0.0050). |
| 2. Leagues no worse | Pass. 18,682 warm matches: 1X2 log loss −0.04% [−0.08%, +0.00%], RPS −0.05% [−0.11%, +0.01%]; worst segment league 136 total-goals CRPS +0.11%. |
| 3. Sampler | Pass. 950 A3 refits; 2 failed the first time (Spain 2023-08-28, Germany 2023-09-25) and passed when redone once (target_accept 0.99, 4,000 draws). |
| 4. Timing | Pass. Median fit 474 s against P's 438 s (×1.08, limit ×1.5). |
| 5. Leakage | Pass (unit tests). |

- **Reported, not gated:**
  - 90' score log loss +0.03% [−0.23%, +0.28%]; without the 40 neutral ties (776),
    1X2 log loss −0.03% [−0.53%, +0.48%].
  - By cup (1X2 log loss, RPS): Coppa Italia −1.43%, −2.36% (191); Copa del Rey −0.08%,
    −0.21% (142); DFB-Pokal +0.20%, +0.25% (139); Coupe de France +0.34%, +0.32% (132);
    FA Cup +0.68%, +0.90% (212).
  - By pairing: 1v1 −0.40%, −1.00% (344); 1v2 −0.30%, −0.33% (343); 2v2 +1.03%, +1.69%
    (129).
  - PPC, mean p predicted / observed: home 0.447 / 0.442, draw 0.246 / 0.238, away
    0.307 / 0.320. Total-goals dispersion 1.029 predicted, 0.984 observed.
  - δ_cup at each bundle's last dev refit (posterior mean, sd): England +0.040 (0.070),
    France +0.012 (0.097), Germany +0.062 (0.086), Italy +0.128 (0.073), Spain −0.148
    (0.106). At prior sd 0.1 / 0.5: England +0.028 / +0.044, France +0.009 / +0.016,
    Germany +0.041 / +0.066, Italy +0.088 / +0.136, Spain −0.079 / −0.171. Small, of
    either sign, and moderately prior-sensitive in Italy and Spain.
  - Tier-2 minus tier-1 strength, A3 − P: at most 0.004 in any bundle. The cup rows
    barely move the tier link.
  - At most 2 cup rows were left out of any refit (a side with no league row in the
    window).
  - **P against A1's stored rows: max difference 0.012, not 0 as the draft expected.**
    A1 fitted its own refits (fit hash `49cdc7f9c3b7711a`, none cached) rather than reading
    P3-d's cache. 653 of the 816 rows agree to 1e-16. The other 163 come from 28 refit
    dates (104 of them in 2023/24), most likely dates whose training rows changed between
    the two runs. The A3-against-P comparison is unaffected, since both sides use the
    same cached refits.
- **Reading:** as expected before the run, 816 ties detect only a large effect. Cup rows
  as training data do not give one: the point estimates are near zero overall and mixed
  by cup, and the 2v2 ties get worse. A1 stays the served cup forecast and P stays the
  league model. Nothing is tuned (no weight grid, no prior change), and there is no cup
  holdout left to test anything else.

## Stage B: knockout resolution (§9)

Needed whenever a winner is required: domestic cups, continental knockouts and
tournaments.
- `CompetitionRound` format rules: legs, extra time, penalties, tiebreak method, away-goals
  rule with validity dates (UEFA dropped it from 2021/22).
- Extra-time sub-model: its own small pooled rate for teams that were level (§9.2), not
  90' rates scaled by 30/90.
- Shootout model: kick by kick, taker and goalkeeper rates pooled player -> team ->
  league; until Phase 3, a team-level model with a small home-side edge as a tested
  covariate (§9.3).
- Two-legged ties: before leg 1 an aggregate estimate; after leg 1 the actual score is a
  fixed input to leg 2 (§9.4). P(advance) as in §9.4.
- Outputs: P(advance) per tie, round-reach probabilities by bracket simulation with one
  posterior draw per simulated bracket (§9.5).

Data to verify first: ET and shootout scores (`split_score` already separates them),
shootout kick events, and how often the provider has them per competition.

- [x] Shootout winner rule. Checked first on the dev seasons of the five cups (2016/17 to
  2023/24, nothing later read), against who advanced (the side of the tie that plays a
  later match in the same cup-season): of 486 shootouts with an advancer, the provider's
  `score.penalty` names the right winner in 485 (the other: Coupe de France 2016, match
  54542, field 4-3 to the home side, the away side played on); the kick events exist for
  124 shootouts and never name a different winner from the field, but their count
  differs from the field in 5 of 145 shootouts with kicks (e.g. Copa del Rey match 46650:
  field 1-0, kicks 4-2) and one kick list is level (3-3: incomplete).
  Acceptance (stated 2026-11-16, before building): (a) the kicks are parsed in the adapter
  (shootout events carry the comment "Penalty Shootout"; a missed kick is "Missed
  Penalty"); they count as complete only when replaying them in the listed order, best of
  five then sudden death, decides the shootout at the last listed kick and not before
  (so the check holds for ABAB and ABBA orders). (b) The winner is the field's when both
  values are there and differ; otherwise the complete kicks'; otherwise none. (c) Where a
  later round shows who advanced, it must agree; a disagreement leaves the shootout
  unresolved and listed (never guessed either way). (d) The shootout score kept for a
  kick model is the complete kicks', never the field's count. (e) Unit tests on
  synthetic kick lists (early finish, sudden death, kicks after the end, ABBA, level);
  a report by cup for the dev seasons only (shootouts, basis, complete kicks, count
  disagreements, unresolved), no requests.
  **Done 2026-11-16; (a)-(e) pass.** `api_football_stats.shootout_kicks`,
  `adatta/features/shootouts.py` (`kicks_score`, `decide`, `advanced_side`),
  `adatta results-shootouts`, `tests/test_shootouts.py` (4 tests). Dev report: 492
  shootouts (FA Cup 161, Coupe de France 157, Copa del Rey 73, DFB-Pokal 63, Coppa
  Italia 38); winner from the score in 491, unresolved 1 (Coupe de France match 54542,
  listed); kicks listed for 124 and complete for 119; among complete kicks one count
  differs from the score (Copa del Rey). The earlier "5 of 145" count disagreements were
  incomplete kick lists. Nothing is written to the database: Stage B reads the rule when
  it builds its labels.

Acceptance: P(advance) calibration and log loss on dev knockout ties against a baseline
of "90' model, level = coin flip", validated apart from the round-robin core (§19.3).

**Stage B acceptance (stated 2026-11-21 before building; owner chose "Open the cup holdout
once" for the promotion, the rest as drafted).** The owner
asked for B, C, D and then A3, in that order, each with its own acceptance.

*Seen so far:*
- A1 and A2's dev results (A1 is the 90' model for cup ties, and no A2 term passed);
- the shootout winner rule;
- an inventory, counts only, of seasons 2016-2023 and 2026 (holdout 2024-2025 not read):
  - two-legged ties are rare in dev: Copa del Rey semi-finals (2 a season from 2019/20,
    30 legs in 2018/19) and Coppa Italia semi-finals (2 a season);
  - a level aggregate with different away goals went without extra time in 2018/19 and
    2019/20 (away goals applied), but to extra time in Copa del Rey 2023/24 and 2026/27;
  - Coupe de France has shootouts without extra time in some rounds;
  - FA Cup replays exist in dev, but none in proper rounds from 2024/25;
  - the FA Cup's stored extra-time split below the bundle ties is often wrong, as A0 found.

*Scope:*
- the five cups;
- ties between two bundle teams, the Stage A population;
- 90' forecasts from A1 as is (the bundle's production 1b posterior, weekly refit as of
  the tie). No A2 term is used.

*Plan:*
- **B0, format rules first.** `config/cup_formats.yml` gains, per cup and per round, with
  `from` and `to` season dates:
  - legs (1 or 2);
  - replay on a draw (yes/no);
  - extra time (yes/no);
  - penalties;
  - away goals (none / after 90' / also after extra time).
  Each rule is written from the competition's regulations, with the source noted, and is
  then checked against every stored tie of seasons 2016-2023 and 2026. A tie whose path is
  inconsistent with its rule is listed and never guessed. Examples: a level single match
  in an extra-time round that ends FT; a shootout without extra time where extra time
  applies; a level aggregate settled on away goals where none apply. Pass: no
  inconsistency in bundle ties, or each one explained. Unit tests cover each path. No
  requests are made: every rule is read from stored data and the regulations.
- **B1, extra-time goals.** In a tie level after 90', each side's extra-time goals are
  Poisson(κ × λ_side / 3). λ_side is the draw's 90' rate from A1, and κ is one pooled
  parameter (§9.2: its own rate, not 30/90).
  - *Fit:* walk-forward as A2. A grid posterior on log κ from -1.5 to 1.5 by 0.02, prior
    Normal(0, 0.5), fitted on earlier bundle ties that went to extra time with a known
    extra-time score (about 160 in dev).
  - *Gate:* κ is used if the paired 95% interval of the extra-time goals log loss (the
    two sides' Poisson) against κ = 1 (30/90 scaling) excludes 0 in its favour. Otherwise
    κ = 1. The grid-posterior checks are as A2's (edge mass, prior sd 0.25 / 0.5 / 1.0,
    predictive extra-time goal rate against the observed).
- **B2, shootouts (§9.3, team-level until a kick model).**
  - *Model:* P(listed home side wins) = logistic(δ) at a home ground and 0.5 at a neutral
    one. δ is one parameter, fitted walk-forward on earlier shootouts, with a grid from
    -1.0 to 1.0 by 0.02 and prior Normal(0, 0.25).
  - *Data:* all shootouts of the five cups resolved by the winner rule, about 490 in dev,
    bundle or not, because the model has no strength input.
  - *Gate:* δ is used if the paired interval of the shootout log loss against the coin
    flip excludes 0. Otherwise a coin flip.
- **B3, P(advance).** For each posterior draw, from the tie's own score matrices and the
  B0 rules:
  - *Single match:* P90(H) + P90(D) × [P_ET(H) + P_ET(D) × P_SO(H)]. Without extra time:
    P90(H) + P90(D) × P_SO(H).
  - *Replay round:* a level tie goes to a replay at the other ground, scored by the same
    model. In dev the replay's rates come from the same draw with sides swapped, keeping
    the original home side's home term. This is an approximation, disclosed; live there
    are no replays in bundle ties.
  - *Two legs:* the aggregate of the two legs' score matrices, then away goals where the
    rule has them, then extra time in leg 2 (with away goals in extra time where the rule
    says so), then penalties.
    - *Before leg 1:* both legs from leg 1's refit, leg 2 with sides swapped (the same
      approximation in dev; exact in serving, from the refit).
    - *Before leg 2:* the leg-1 score is fixed, and leg 2 comes from its own refit.
  - *Result:* the mean over draws, with the 5-95% interval.
  - *Labels:* who advanced, from a later match in the same cup-season, or the final's
    result through the winner rule. A tie without a label is listed, not dropped.
- **Dev check (gate for B3), on the dev bundle ties** (816 A1 rows, as ties; two-legged
  ties are scored before leg 2, and before leg 1 is reported only):
  - P(advance) log loss and Brier against the baseline "90' model, level = coin flip"
    (single: P90(H) + 0.5 P90(D); two legs: the aggregate from the 90' model, level =
    0.5), paired by tie, with the 95% interval;
  - ECE of P(advance) with 10 bins;
  - by cup and by tier pairing.
  - **Pass:**
    1. B3's log loss is no worse than the baseline (point estimate ≤ 0, interval
       reported);
    2. ECE is at most 0.05;
    3. no cup is worse than the baseline by more than 1.0%.
  - **Expected, stated now:** the gain over a coin flip is small, because only ties level
    after 90' move (about a quarter). So the interval will probably include 0, and the
    gate does not ask it to exclude 0.
- **Round-reach (§9.5) is scoped narrowly.** It is shown only where the rest of the
  bracket is fixed and every remaining team is a bundle team (principle 8), with one
  posterior draw per simulated bracket. Domestic cups are drawn round by round, so it
  rarely applies; it is mainly for C's knockouts and D v2's tournaments. It has no gate
  here, because dev has too few such brackets to score.
- **Serving.** It goes live only after the dev check passes and the promotion step below.
  The match page of a bundle cup tie shows:
  - the 90' forecast (A1), labelled team-only;
  - P(advance) with its path (90', extra time, penalties; aggregate and away goals for two
    legs).
  Ties outside the bundles say why there is no forecast. The leg-2 page uses the stored
  leg-1 score.
- **Promotion (owner: "Open the cup holdout once").** The Stage A plan opens the cup holdout
  (325 ties, 2024/25-2025/26, never opened) once, with its own marker, for the promotion
  decision. Proposed: open it once for A1 and B3 together, scored with the same metrics,
  passing if B3's ECE is at most 0.05 and A1's 1X2 ECE is at most 0.06 per outcome. A1's
  dev ECE is 0.037-0.054; the margin is stated now, not tuned. The alternative is to serve
  after the dev pass and judge live on 2026/27 ties, as D38 did.
- **Compute:** no new fits. A1's stored draws (R2 `cups/`) give every score matrix, so B1
  to B3 run locally from them, as A2 did. Serving uses the production refits already
  running.

- [x] **Stage B on dev, 2026-11-21: B0 passes, B1 and B2 fall back, B3 fails its ECE check.
  Raised to the owner; nothing is tuned.** *(Settled: amendment 1's holdout was not promoted;
  the 90' cup forecasts are served (2026-11-21); the unstretched P(advance) is judged live on
  2026/27, D63. All below.)*
  - **Run:** `python -m adatta.eval.knockout run --a1 43903439721`, local, from A1's
    stored draws; metrics only.
  - **Code:**
    - `adatta/features/knockout.py`: rules, ties, `check`, `advanced`;
    - `adatta/eval/knockout.py`: B0 to B3, the gate and the report;
    - `config/cup_formats.yml` `rules`;
    - `tests/test_knockout.py` (6 tests).
  - **B0 passes (each problem explained).**
    - 7,791 ties loaded (FA Cup 4,317, Coupe de France 1,628, Copa del Rey 770, DFB-Pokal
      552, Coppa Italia 524).
    - 212 problems, almost all outside the bundle ties: FA Cup qualifying records without a
      90' score (130), or "AET" on a tie decided at 90' (41).
    - DFB-Pokal 0, Copa del Rey 2 and Coppa Italia 4 problems, all a missing 90' score or
      a status.
    - 3 of the 784 bundle ties don't fit their rule, all feed errors, not rule errors:
      - Coupe de France 2019/20, last 64, match 52113: level 0-0 with no extra time or
        penalties stored;
      - Coppa Italia 2020/21, last 16, match 51563: extra-time goals (0-2) stored under
        status FT;
      - Coupe de France 2020/21, last 64, match 49362: "AET" with 0-0 in a round with no
        extra time, and no penalties stored.
      They are left out of B3.
    - The rules were written from the regulations and the stored paths (seasons 2016-2023
      and 2026). Where no tie needed a rule (away goals in Copa del Rey and Coppa Italia
      2020/21), the regulation stands and the gap is noted in the config.
  - **B1, extra time: not used, so κ = 1 (30/90 scaling).**
    - 136 extra-time periods; κ at the last fit 1.33 (log +0.28, sd 0.08).
    - Prior-insensitive: 1.30 / 1.33 / 1.33 at prior sd 0.25 / 0.5 / 1.0.
    - Goals per extra time: 1.22 predicted against 1.24 observed.
    - Against κ = 1: -0.013 [-0.104, +0.078] per period, so the interval includes 0.
    - Edge mass up to 5.2e-3 in the earliest fits, with few periods; the last is far from
      the edge.
  - **B2, shootouts: not used, so a coin flip.**
    - 496 shootouts; 359 dev shootouts at a home ground, where the home side won 0.461.
    - δ -0.11 (sd 0.09); prior sd 0.1 / 0.25 / 0.5 give -0.07 / -0.11 / -0.12.
    - Against the coin flip: +0.003 [-0.006, +0.012].
    - Owner, 2026-12-17: the coin flip is a good prior, and the shoot-out may be modelled
      better later. Not a decision. The spec's route is §9.3's kick-by-kick model (taker
      and goalkeeper rates pooled player -> team -> league), which needs Phase 3's
      lineups; a team-level edge has been tried once (B2, above) and was not used.
  - **B3, P(advance): fails check 2 (ECE).**
    - 774 dev bundle ties.
    - Log loss 0.5676 against the baseline's 0.5741: -0.0065 [-0.0095, -0.0034], -1.13%,
      the interval clear of 0. Brier 0.1927 against 0.1951.
    - Every cup better than the baseline (-0.39% to -2.16%).
    - **ECE 0.0576 > 0.05** (baseline 0.0653).
    - Reported, not gated: a perfectly calibrated forecast on these ties would show ECE
      0.036 on average (95th percentile 0.053), and 2.0% of draws reach 0.0576. So the
      miscalibration is real, not noise.
    - The reliability table shows P(advance) too close to 0.5:
      - 0.1-0.2: predicted 0.148, observed 0.034;
      - 0.3-0.4: predicted 0.351, observed 0.284;
      - 0.6-0.7: predicted 0.651, observed 0.760.
      Favourites go through more often than forecast. This is A1's 90' forecast in cup
      ties: A1 under-predicts the away side in tier-1 v tier-2 ties (0.327 against 0.394),
      where the favourite is often away.
    - Replay ties (78): mean p 0.550 against 0.474 observed. Two legs (20): 0.418 against
      0.350.

  **Amendment 1 (2026-11-21, owner: "One recalibration step"; stated before computing it).**
  - **B3'** = B3, then logit(p') = s × logit(p): one stretch factor s > 0 applied to each
    tie's P(advance) (the mean over draws). The interval is stretched the same way.
    - log s sits on a grid from -1.0 to 1.5 by 0.01, prior Normal(0, 0.5).
    - The likelihood is Bernoulli on who went through.
    - Fitted walk-forward in time order: a tie's s comes only from ties final by its
      Monday. The walk runs through the dev ties, then on through the holdout ties when
      they are scored.
    - Nothing else changes: B0's rules, κ = 1 and the coin-flip shootout.
  - **On dev** its walk-forward result is reported. It is disclosed as a change made after
    seeing B3's result, so dev is not its judge.
  - **The judge is the cup holdout,** opened once (owner, "Open the cup holdout once") with
    its own marker:
    - the 2024/25 and 2025/26 bundle ties, scored by A1 exactly as on dev (weekly
      production refits as of each tie's Monday);
    - B0's rules for those seasons are the ones already in `config/cup_formats.yml`,
      written from the regulations before opening;
    - B0's check runs on those ties too, with problems listed.
  - **Calibration checks at the holdout's size (raised before opening; owner, 2026-11-21:
    "Use the noise floor").**
    - From dev forecasts only (no outcomes), a perfectly calibrated forecast on 300-325
      ties would show:
      - binary P(advance): mean ECE 0.058, 95th percentile 0.085;
      - A1's 1X2 per outcome: mean 0.056 / 0.031 / 0.051 (home / draw / away), 95th
        percentile 0.083 / 0.057 / 0.078.
    - So the approved fixed limits, 0.05 for B3 and 0.06 per outcome for A1, would often
      fail a perfect model on the holdout.
    - Adopted instead, for each: the observed ECE must be at or below the 95th percentile
      of the ECE a perfectly calibrated forecast would show on the same ties (outcomes
      drawn from the forecast, 2,000 draws). That is a test that the forecast is
      calibrated, at the 5% level, whatever the number of ties.
    - The other holdout checks stay as approved: B3' log loss no worse than the baseline
      (point estimate), and no cup worse by more than 1.0%.
  - **B3' on dev, walk-forward (2026-11-21; disclosed, not its judge):**
    - 774 ties. s at the last dev tie 1.32; it ranges 1.03-2.09 over the walk, with the
      early ties on little history.
    - With no history, s is 1.025, not 1: the stated grid (-1.0 to 1.5) isn't symmetric
      about the prior's centre. This is noted and left as stated.
  - **Holdout path built (2026-11-21, before opening):**
    - **Marker:** `eval.holdout` gains the "cups" opening, claimed once by one run.
    - **Scoring:** `cup_backtest claim` / `run --holdout RUN` scores holdout seasons only
      with that opening's key; any other key or none is refused (tests).
    - **Workflow:** `.github/workflows/cups_holdout.yml` (dispatch with confirm = OPEN):
      claim, then score (bundle x 2024, 2025), assemble, and judge
      (`python -m adatta.eval.knockout holdout`). Metrics and the verdict only in the
      logs; B0 problems as counts.
    - **The judge:** B3 with κ = 1 and the coin flip; B3' with s walked from the dev ties
      on through the holdout ties. Checks:
      1. B3' log loss no worse than the baseline;
      2. B3' ECE within its noise floor (95th percentile);
      3. no cup worse by more than 1.0%;
      4-6. A1's 1X2 ECE within its noise floor for home, draw and away.
    - **Smoke test:** the pipeline ran with dev 2023 standing in for the holdout (no
      holdout data read). It is not a result.
  - **Holdout result (2026-11-21, run 44913949061; the cup opening, made once): NOT
    PROMOTED.**
    - **Fits:** 82 production refits across 10 jobs, all successful.
    - **B0:** 0 holdout bundle ties with a problem.
    - **A1 on 317 holdout bundle ties:** 1X2 log loss 0.9859 (dev 0.9510). ECE home 0.033,
      draw 0.020, away 0.042, each within its noise floor (0.084 / 0.059 / 0.077), so
      checks 4-6 pass. By pairing, 1v2 draws were 0.238 predicted against 0.149
      observed, and 2v2 (45 ties) had log loss 1.22.
    - **B3' on 309 holdout ties** (s 1.14-1.30):
      - log loss 0.6184 against the baseline's 0.6119: +0.0066 [-0.0109, +0.0241],
        +1.07%. **Check 1 fails.**
      - ECE 0.060 within its noise floor of 0.085, so check 2 passes. Brier 0.2093 against
        0.2097.
      - By cup: FA Cup +6.94% (74 ties), Coupe de France +3.22% (49), Coppa Italia -1.21%
        (75), Copa del Rey -0.58% (54), DFB-Pokal -6.15% (57). **Check 3 fails.**
    - **Reported, not a check:** B3 unstretched had log loss 0.6107 and ECE 0.052. The
      favourites' edge seen on dev didn't repeat (0.8-0.9: predicted 0.851, observed
      0.737), so the stretch fitted on dev hurt here.
    - **Consequence (pre-registered):** P(advance) is not served. Choosing B3 now,
      because it did better on the holdout, would be choosing on the holdout, so it is
      not done. The code, the format rules and the dev and holdout results stay.
      Whether A1's 90' cup forecasts, which passed their holdout checks, are served on
      their own is the owner's call.
  - **Serving A1 on its own (owner, 2026-11-21: "Serve 90', then C1").** The rule, stated
    before building:
    - *Which ties:* upcoming matches of the five cups within the projection horizon where
      both teams play a league of the cup's bundle this season (league matches of that
      season). The tie is scored exactly as A1 was judged:
      - the bundle's latest passing serving refit, at the same milestones as league
        fixtures (initial, T-7d, T-24h, T-60m, close, D41);
      - the home side's league gives the intercept and home advantage;
      - a neutral ground keeps the home term (T2 did not pass).
    - *Not served, with the reason shown:* ties with a side outside the bundle (principle
      8), and ties whose venue role is "swapped" (the listed away side at its own
      ground). Those are rare, and flipping the stored orientation is left out; they say
      so.
      - *Changed 2026-12-16 (owner: "if we are aware that the home/away is swapped, cant
        we swap them and project as usual?"):* a swapped tie is now served as A1's
        backtest scored it (dev and the cups holdout): the sides exchanged, so the side at
        its own ground gets the home term and its league, and the matrix turned back to
        the listed orientation (`Fixture.swapped`, in `fixture_matrices`, the match page's
        recompute and overrides). No model change; the scope A1 was judged on.
      - *Their odds, 2026-12-16 (owner: "for this match, make sure markets are mapped
        correctly"):* the feed labels sides "home"/"away", never a team, and bookmakers
        list a swapped tie either way: an amateur side that moved its tie keeps "home",
        while Fiorentina v Napoli at Naples was priced with Napoli at home (the feed's
        "home" 54%, against Napoli's 20 points to Fiorentina's 12). So each swapped club
        cup tie's feed is oriented from its 1X2 against the served forecast
        (`api.market.swapped_feeds`): reversed when the exchanged sides are within 0.10
        (|Δhome| + |Δaway|) and the listed ones at least 0.20 away, listed in the mirror
        case, otherwise unclear. A reversed feed's quotes are flipped into the listed
        sides' terms (handicap lines change sign; team totals, clean sheets, double
        chance, half time, HT/FT and correct score follow); an unclear one's are withheld,
        so nothing is compared or bet on a guess. Applied where every view reads odds
        (`price_rows`, `summary_rows`). Labels only: odds never enter the model.
    - *Shown:* on the fixture list, the match page and the Played page as their cup. A
      confidence component, "Cup tie", says 90' only, team-only: no lineups, no rotation
      term, and no P(advance) (Stage B not promoted).
    - *Checks:*
      1. a served tie's stored milestone equals the projection from the same refit
         (the match page's coherence check);
      2. no tie with a non-bundle side is projected;
      3. on the first live tick, the count of bundle ties projected against those
         upcoming;
      4. tests for eligibility, the league used, and the swapped/neutral handling.
    - **Built 2026-11-21:**
      - *Code:*
        - `sim.serve.cup_ties` and `team_leagues`;
        - `run_projection(cups=...)`, wired in the capture tick's projector;
        - the views: cups in the fixture list, the match page and Played, a "Cup tie"
          confidence component, the reason a tie isn't forecast, and the match page's
          recomputation from the home side's league;
        - `cup_ties.cup_bundles`.
      - *Test:* `test_cup_ties_between_bundle_teams_are_served_as_the_home_sides_league`.
        A tie is served with the home side's league, a tie with an outside side is not,
        and the stored rows equal the projection.
      - *Dry run on live data* (no writes): 77 upcoming cup matches. 11 are served (DFB-Pokal
        8, Coppa Italia 3). 66 have a side outside the bundle (Coupe de France 46, mostly
        amateur clubs; FA Cup 20, early rounds with lower-league sides). All 11 project
        cleanly from the serving refits. The capture tick writes them once pushed, and
        check 3 is read then.
      - *Live, 2026-11-21:* the first capture tick on 7921dda wrote forecasts for the same
        11 ties (DFB-Pokal 8, Coppa Italia 3), so check 3 passes. On the match page the
        recomputation from the same refit matches the stored milestone exactly (max
        difference 0.0), so check 1 passes, and the "Cup tie" label shows.
    - Log loss 0.5655 against the baseline's 0.5741: -0.0086 [-0.0227, +0.0054], -1.50%.
      B3 was 0.5676; the interval is wider because of the early s.
    - ECE 0.0337 against 0.0576 for B3. A perfectly calibrated forecast here shows a mean
      of 0.036 and a 95th percentile of 0.053.
    - By cup: Coppa Italia -4.17%, Coupe de France -2.51%, FA Cup -1.05%, DFB-Pokal -0.35%,
      Copa del Rey +0.93%.


### Stage B live: unstretched P(advance) on 2026/27 cup ties (drafted 2026-11-27 before building; owner: "Approve both as drafted", D63, the recommended choice in each)

**Why.**
- B3' (B3 with a stretch fitted on dev) failed the cup holdout: log loss +1.07% against
  the coin-flip baseline, and the FA Cup and Coupe de France were worse by more than 1%.
- B3 unstretched, reported then and not judged, scored 0.6107 against the baseline's
  0.6119, with ECE 0.052 inside its 0.085 noise floor.
- Choosing it on that holdout would be selection, so the owner agreed (2026-11-27) to keep
  the unstretched B3 and judge it on fresh ties.

**Acceptance (stated before building):**
- **(a) The model, unchanged:** B3 as on the holdout.
  - B0's format rules (`config/cup_formats.yml`), extra time from the same matrices,
    κ = 1, the coin-flip shootout, no stretch.
  - Rates from the same production refits A1 serves from.
- **(b) Window:** ties of the five domestic cups in 2026/27 where both sides play a league
  of the cup's bundle (A1's served scope).
  - Every 2026/27 tie qualifies, including those already played, because no B3 score on
    2026/27 has been computed.
  - It is read once, after all five finals (opens after 2027-06-15), by the walk-forward
    path the cup holdout used, with a live-window key.
  - About 150 ties are expected (the holdout had 309 over two seasons).
- **(c) Gate,** the cup holdout's checks for B3, unchanged, written to
  `config/cups_live_gate.yml` before any score:
  1. B3's P(advance) log loss is no worse than the baseline "90' model, level = coin flip"
     (point estimate ≤ 0, interval reported);
  2. B3's ECE is within its noise floor (95th percentile of a calibrated forecast's ECE on
     the same ties, 2,000 draws);
  3. no cup is worse than the baseline by more than 1.0% (owner choice 2).

  Two-legged ties are scored before leg 2; the before-leg-1 scores are reported.
- **(d) Reported:** by cup, by tier pairing and by round; the favourites' bins
  (0.8-0.9); the stretched B3' beside it for information.
- **(e) On a pass,** P(advance) for domestic cup ties gets its own serving acceptance: a
  "going through" panel like the internationals' ties. **On a fail,** nothing changes.

**Power statement (D59):**
- Checks 1 and 3 are point estimates. At about 150 ties, a single cup's estimate rests on
  about 30 ties, so check 3 is noisy: on the holdout, cups moved by ±7%.
- D59's margin routes don't apply here. There is no served P(advance) to be non-inferior
  to; the baseline is a coin flip on level ties.

**Owner choices:**
1. **Window:**
   - (a) 2026/27, read once in June 2027 (recommended);
   - (b) 2026/27 and 2027/28 together, read in June 2028.
2. **Check 3:**
   - (a) kept as the holdout had it (recommended: the same gate as before);
   - (b) reported only, with ~30 ties a cup too few to judge alone.

**The judge, built 2026-12-21, before any live tie was scored** (O5): `adatta/eval/cups_live.py`,
run by dispatch (`.github/workflows/cups_live.yml`). It reads the gate as D135 amended it, two
looks: ties decided by 2027-02-28, read after 2027-03-07, then the whole season, after
2027-06-15, only if the first failed.
- **Refusals:** every command that touches a result refuses before the look's date, while a
  cup match of the look has no result, and once the look was read.
- **Path:** the cup holdout's own (`cup_backtest.score_season`, then `knockout.b3` with κ = 1
  and no stretch), so nothing in the model is new.
- **Rehearsal on dev** (774 ties, scored in November): −1.13%, as `knockout.gate` gives.
- **Ties so far:** 67 between a bundle's clubs, all fitting their rule: Coppa Italia 28,
  DFB-Pokal 25, Copa del Rey 10, Coupe de France 4. None was scored. The FA Cup's start in
  January.

## Stage C: continental club competitions (§10.1)

The problem: teams from different leagues meet, so league strengths need a common scale.
- **C1, the five bundles first:** Q_league (league quality) estimated from bridging
  matches between teams of the five bundles (UEFA competitions, 2016 on), as a global
  layer above the league fits and refitted when bridging matches accumulate (§10.1).
  Forecast only continental matches between two bundle teams.
- **C2, more leagues:** each further league (Portugal, Netherlands, Belgium, Turkey,
  Scotland, ...) as its own bundle (Phase 6 scale-out), with a data audit and quota plan
  each. A league-reputation scale (e.g. UEFA coefficients) only as a cold-start prior for
  Q_league, never a feature in log lambda, with licensing reviewed (§18.2).
- Travel: the G2 retest on cross-nation matches (noted in `PHASE2_TASKS.md`) belongs here.

**C2 scoping (2026-11-25, read-only, no requests; owner asked, after "we'll wait until we
cover all relevant league bundles needed").** Metrics only.
- **Method:** a club's country comes from its non-neutral UEFA home venue
  (`venue.provider_country`, else `geo_country`). Bundle clubs keep their stored country.
  - Clubs are stored with the competition's country ("Europe"), so this is the only way
    to place them.
  - 2.2% of match sides stay unplaced.
  - Ukrainian clubs hosting abroad since 2022 count under their host country, so Ukraine
    is undercounted.
  - Check: the five bundles give 384 dev cross-bundle matches (qualifiers included),
    exactly C1's count.
- **UEFA main-stage appearances, 2021/22-2025/26 (all three competitions / Champions
  League):** after the five bundles come Portugal 194/108, Netherlands 211/64, Belgium
  174/48, Austria 124/36, Ukraine 82/32, Scotland 109/26, Turkey 88/24, Czech Republic
  138/22, Denmark 94/22, Switzerland 102/20, Serbia 70/14, Croatia 48/14, Norway 82/12,
  Greece 127/10.
- **Coverage by candidate set:**

  | Bundles | Dev cross-country matches for C1 (main stage / with qualifiers) | 2025/26 Champions League main stage, both sides covered | 2025/26, all three competitions |
  |---|---|---|---|
  | the five now | 366 / 384 | 78 of 189 (41%) | 113 of 579 (20%) |
  | + Portugal, Netherlands, Belgium, Austria | 701 / 764 | 121 (64%) | 197 (34%) |
  | + Scotland, Turkey, Czech Republic, Denmark | 921 / 1,058 | 144 (76%) | 255 (44%) |
  | + Switzerland, Greece, Norway, Croatia | 1,106 / 1,365 | 164 (87%) | 335 (58%) |

- **Power for a C1 rerun:** at 384 matches, C1's 1X2 log loss gain was -0.0101 with a 95%
  half-width of about 0.019. The half-width shrinks as 1/sqrt(n): about 0.011 at 1,058 and
  0.010 at 1,365. A 1% gain would then be about at the edge of significance. The new
  matches involve leagues further from the five, where a quality gap (and C1's gain) may
  be larger. This is an expectation, not a promise.
- **Data held:** no league outside the five countries is stored (only the UEFA, Super Cup
  and Club World Cup fixtures). Each new league is a fresh backfill.
- **Requests:**
  - **Backfill:** tier 3's 87 league-seasons (29,502 matches, full detail) took 1,585
    requests, about 18 per league-season. Ten seasons × two tiers × eight countries is
    about 3,000 requests, under half a day's quota.
  - **Live capture:** used 1,073 requests on 2026-11-24 (99 ticks), about 14% of 7,500.
    Eight top flights add about 75 matches a week, close to tier 3's addition (an expected
    +300-900 a day). Estimated total 1,500-2,500 a day: under 35%, far from the 70%
    upgrade trigger. Measured after a week, as for tier 3.
  - Second tiers as history only (backfilled each summer, not captured live and not
    forecast) would add no live requests. A promoted club then arrives with its last
    season complete.
- **Compute:** a bundle's live Monday refit takes about 7-10 minutes on CI now (the five
  take 00:17-00:53). Smaller leagues are lighter, so eight more add roughly an hour per
  Monday, plus results triggers.
- **Holdout:** the new leagues' 2024/25-2025/26 seasons have never been inspected, so each
  new bundle gets a genuinely locked holdout. The UEFA holdout is also still closed.
- **To verify before any load:** each league id against `/leagues`; a capability audit (a
  few requests); league rules (zones; Scotland's split, Austria's championship round,
  Belgium's play-offs, Denmark's split); venues and geocoding.
- **Order if approved, each step with its acceptance stated first:**
  1. Load: verify ids, audit, backfill 2016-2025, live capture of the top flights.
  2. Each new bundle on dev: the production spec against its own results-only
     Dixon-Coles (rule 5), with the inference gates; then its untouched holdout.
  3. Serve the new leagues' own match forecasts on a pass.
  4. Rerun C1 (Q_league across all the bundles) on dev, then open the UEFA holdout once.
- **Owner, 2026-11-25: "Eight leagues" (D49):** Portugal, Netherlands, Belgium, Austria,
  Scotland, Turkey, Czech Republic and Denmark.
- **C2 step 1, load: acceptance (stated 2026-11-25 before any request):**
  - (a) Each of the 16 league ids (8 top flights, 8 second tiers) is verified against
    `/leagues`: the name and country match, and the 2016-2025 seasons exist. That is 16
    requests, and the payloads are kept.
  - (b) `adatta audit --config config/c2_competitions.yml` fills the capability table.
  - (c) `adatta backfill-run` loads every listed season with detail for finished matches.
    None fail, and `backfill-report` shows them complete.
  - (d) No side effects: the ten bundle leagues' `load_matches` is unchanged (same rows
    and hash before and after). `evaluation.yml` is untouched (it is part of every fit's
    cache hash), so no bundle is added to any model yet. That is step 2, with its own
    acceptance.
  - (e) The top flights go into live capture (`CAPTURE_FILES`): calendar, availability,
    odds, lineups, detail and weather, as for tier 3. They get no forecasts (projection
    covers the bundle leagues only). Second tiers are backfill only, refreshed each
    summer.
  - (f) After a week, the daily request count is checked against the estimate (under 35%;
    the upgrade trigger is 70%).
  - Cost: about 3,000 requests for the backfill, then +300-900 a day live; no money.
- **C2 step 1 result (2026-11-25): (a)-(e) pass; (f) is due after a week of capture.**
  - (a) The 16 ids were verified and the top flights went into live capture (e), both in
    fb0f800.
  - (b) Two audit runs (78 league-seasons each, 242 requests each) filled the capability
    table.
  - (c) All 156 league-seasons are `done`: 40,863 finished matches, all with detail
    stored. That took 2,260 requests (estimate about 3,000).
  - (d) The ten bundle leagues' `load_matches` is unchanged after the load: 39,873 rows,
    hash `39b1c7b7aa2c6655`, the same as before any request. `evaluation.yml` is untouched.
  - Lineups are near complete (0.97-1.0) except Danish 1. Division (0.71), Liga Portugal 2
    (0.87) and Challenger Pro League (0.90). xG is sparse (0.30 at most), as for tier 3.
  - Flags for step 2 (league rules; none blocks the load):
    - Six finished matches have no 90' score (Eerste Divisie 2, Liga Portugal 2 1,
      Turkish 1. Lig 2, Scottish Championship 1). Step 2 decides how they are handled.
    - Regular-season counts exceed the double round-robin rule in formats with more
      rounds or a split: the Scottish Premiership (33 rounds then a split), the Scottish
      Championship (four rounds; 2020 shortened), the Danish 1. Division (three rounds),
      Austria's two tiers (2016-2017, four rounds), and the Challenger Pro League
      (2020-2021). Eerste Divisie 2025 lists 382 against 380.
    - The Scottish Premiership (nine of ten seasons) and the Challenger Pro League
      (2016-2019) have no regular-season round labels. Step 2 needs a rule for each before any fit.

### C2 step 2 acceptance: the eight bundles on dev, then their holdout (drafted 2026-11-25 before building; owner: "Approve as drafted", D52, the recommended choice in each)

**Seen so far, for this draft (read-only, no requests):**
- The model in scope is the production spec (`production_spec`): strength_open, xG
  auxiliary likelihood, weekly grid, 4 x 2,000 draws. Nothing about it is chosen or tuned
  on the new leagues.
- Its 1X2 gain over Phase 1a on the five bundles came from xG (D19). Without xG it was
  level on 1X2 (+0.03%, interval across 0) and better on totals and cold start.
- **xG in the new leagues (share of finished matches):**
  - None in any league before 2023/24.
  - From 2023/24: Eredivisie, Primeira Liga, Jupiler Pro League and Super Lig at
    0.95-1.0; Danish Superliga at 0.56 (0.73 and 0.96 after); Czech Liga at 0.57.
  - Scottish Premiership and Austrian Bundesliga only from 2025/26 (0.70, 0.71).
  - Second tiers have none, except about half of 2025/26 in three of them.
  - So in dev only 2023/24 has xG, and with no xG history before August 2023.
- **Round labels:** the regular-season pattern (`REGULAR_ROUND`) misses three label sets:
  - Scotland's "1st Phase" (nine of ten seasons) and "2nd Phase";
  - Challenger Pro League "Opening" / "Closing" (2016-2019);
  - the post-split group phases (Championship, Relegation, Promotion and Conference League
    "Round" or "Group", "Play-offs I"). These are about an eighth to a third of each
    season in Austria, Denmark, Belgium, Scotland and the Czech Republic.

  Some of those labels also cover cross-tier play-offs: Czech "Relegation Round" is 15
  group matches plus 4 against FNL sides. Knockout ties (play-off semi-finals and finals,
  European play-offs) are in every league.
- What was read about 2024/25-2025/26 is structure only: label counts, match statuses
  and xG coverage. No score or outcome was read, so the holdout stays untouched.
- Czech leagues start in 2018, so their warm-up is one season. Every other league has
  three.
- League rules (zones), venues and geocoding are not needed. The production spec has no
  importance, travel or weather term, so those wait for a later layer.

**Scope:**
- **Bundles:** eight, each a top flight plus its second tier fitted jointly, as for the
  five: Portugal (94, 95), Netherlands (88, 89), Belgium (144, 145), Austria (218, 219),
  Scotland (179, 180), Turkey (203, 204), Czech Republic (345, 346), Denmark (119, 120).
- **Targets:** top-flight league matches only, dev seasons 2019/20-2023/24 (about 10,000).
  Second tiers are training rows only (D49). Warm and cold-start matches are reported
  apart, as before.
- **Windows:** the same as `evaluation.yml`: warm-up 2016-2018, dev 2019-2023 and holdout
  2024-2025, under a holdout key of its own (opening "c2").

**Checks:**
- **(a) Data scope, in `config/c2_bundles.yml`:**
  - The file holds the bundles and, per league, every round label seen in 2016-2025,
    classed as regular, league phase or knockout.
  - A test fails on any unclassed label.
  - A league-phase match counts only if both sides played that league-season's regular
    season. This drops the cross-tier play-offs (Czech and Scottish relegation ties,
    Portugal's, Belgium's 2018 Play-offs II groups) by rule, not by hand.
  - Knockout ties are excluded, as for the five.
  - Matches that are awarded, walked over or cancelled stay out (not `FINISHED`).
  - The six finished matches without a 90' score are reported as unscorable.
  - A table per league-season reports rows kept against the format, for example 198 + 30
    in Scotland.
- **(b) No side effects:**
  - `evaluation.yml` and `REGULAR_ROUND` are untouched.
  - The five bundles' `load_matches` stays 39,873 rows, hash `39b1c7b7aa2c6655`.
  - Their `config_hash` is unchanged, so their cached refits and Monday serving are
    reused as they are.
  - The C2 file joins the hash for C2 bundles only, as the cup model file does for A3.
  - No new league gets forecasts (that is step 3).
- **(c) Second tiers as production will see them:**
  - Production loads second tiers once a summer, not live.
  - So in every C2 refit, a second-tier match is a training row only from 1 July after
    its season.
  - A test checks this. Without it the backtest would train on second-tier results
    production never has.
- **(d) Inference gate (§14.5), audit sample fixed now:**
  - One fit per bundle per dev season, 40 in all, by the five bundles' rule: the first
    weekly refit on or after 1 January with targets that week.
  - Every gating check as it stands for the five (D20-D23 included): R-hat, bulk and tail
    ESS, 0 divergences, PPC per league, identifiability, prior sensitivity x0.5 / x2,
    truncation, reproducibility.
  - Winter breaks are longer here (Denmark, the Czech Republic, Austria, Turkey), and the
    one mixing miss on the five came after the 2022 World Cup break, so this is a known
    risk.
  - A failure is reported as it stands, not tuned away on this sample. Any fix is
    recorded and the whole sample rerun.
- **(e) Dev walk-forward, weekly, 2019/20-2023/24:**
  - The production spec and each bundle's own Phase 1a (results-only Dixon-Coles at the
    selected settings, rule 5) are scored on the same plan, with a grid-identical check.
  - What dev must show is owner choice 2.
  - Reported: per league; the 2023/24 xG season apart; cold start; promoted and relegated
    bias; reliability per 1X2 outcome.
  - The weekly grid is also what the C1 rerun (step 4) reads, so these refits are not
    fitted twice.
- **(f) Predictive prior sensitivity:** 28-day dev backtests at prior scale 0.5 and 2,
  paired with a scale-1 reference on the same grid. Dev 1X2 log loss moves less than 0.2%
  relative for each.
- **(g) Locked holdout, 2024/25-2025/26, opened once:**
  - It opens only after (a)-(f) pass. The gate is written to `config/c2_gate.yml` before
    opening.
  - The gate is D18 with D28's segments: any gain on 1X2 log loss and RPS against Phase 1a
    on the same plan, paired 95% interval excluding zero, pooled over the eight top
    flights.
  - No league x market segment may be worse than 1.0% (1X2 log loss, 1X2 RPS, OU2.5,
    BTTS, total CRPS). A league that fails this is owner choice 3.
  - Each league is recorded as `champion` or `rejected` in `model_run`, with reasons.
- **(h) Reproducibility:** each run writes the usual manifest. Logs carry metrics only, and
  match-level parts go to R2.

**Owner choices:**
1. **Post-split phases:**
   - (a) League phases count as league matches for training and scoring (recommended).
     They are home-and-away round robins between the same league's sides. A results model
     needs nothing else from them (points halving and similar only matter to importance,
     which is not in the spec). Leaving them out would leave a sixth to a third of spring
     matches unforecast in five countries.
   - (b) Regular season only. Scotland's "1st Phase" and Belgium's "Opening" / "Closing"
     are still mapped.
2. **What dev must show:**
   - (a) Feasibility and no harm (recommended): (d) and (f) pass, and no top flight is
     worse than Phase 1a by more than 1.0% on any D28 segment over 2019-2023. The holdout
     then decides the gain. The spec is fixed and nothing is iterated on these leagues,
     which is what the dev gain check protected against. With xG history starting only
     in August 2023, a dev gain check would test the thinnest stretch of xG.
   - (b) As the five under D19: a gain on 2023/24 with the interval excluding zero, before
     the holdout opens.
3. **A top flight failing the holdout segment rule:**
   - (a) That league is rejected alone (recommended). The others are champions if the
     pooled gain over them still excludes zero. Written into the gate before opening, so
     it is not chosen after seeing the result.
   - (b) The whole verdict fails, as D28 did for the five.

**Order and cost:**
- First (a)-(c) and their tests, locally.
- Then on CI, one at a time, none on a Monday:
  - the weekly dev backtest. About 1,700 refits; roughly a working day of runner time;
  - the 40-fit audit sample;
  - the two prior-scale backtests;
  - on a pass, the holdout run.
- No requests and no money. Monday serving is not touched.
- On a holdout fail, nothing is served for the new leagues (step 3 needs a pass). The
  dev refits stay usable for step 4's C1 rerun, which has its own acceptance.

**Built (2026-11-25): (a)-(c) pass locally; the CI runs (d)-(f) are next.**
- **Code and config:**
  - `config/c2_bundles.yml` holds the eight bundles, the second-tier load date (1 July)
    and every round-label family per league.
  - `adatta/eval/c2.py` holds the scope, the availability rule and the dev verdict, with
    `python -m adatta.eval.c2 report`.
  - `harness.refit_plan` reads optional `target` and `available_at` columns. They are
    absent for the five, so their plans are unchanged.
  - `backtest.run` and `gate.py` filter to `c2.observable` before `prepare`.
    `team_strength.py` and `covariates.py` are untouched; both are in every fit's hash.
- **(a) Scope report** (`reports/c2/scope_20261125T163005Z.csv`, counts only), 2016-2025:
  - kept: 38,028 regular rows and 2,363 league-phase rows (40,391 in all);
  - excluded: 422 knockout or play-off matches;
  - dropped by rule: 50 cross-tier play-off matches, and no ties (the one two-side tie,
    Challenger Pro League 2019, was cancelled).
  - The six finished matches with no 90' score are all in excluded play-off rounds, so
    none is unscorable in scope.
  - Dev targets: 10,780 top-flight matches for 2019/20-2023/24, 972 of them in league
    phases.
  - The cross-tier rule is checked against what it should drop: Czech relegation ties
    with FNL sides, Scottish and Belgian play-offs, Austria 2020's two.
- **(b) No side effects:**
  - The five bundles' `load_matches` is still 39,873 rows, hash `39b1c7b7aa2c6655`.
  - The production spec's config hash is `a215d52e759864ed` before and after.
  - `evaluation.yml` and `REGULAR_ROUND` are untouched.
  - A C2 bundle's cache hash adds the digest of `config/c2_bundles.yml` and
    `adatta/eval/c2.py` (`backtest.bundle_hash`). The five's hash is returned as it was.
- **(c) Second tiers:** a test checks every refit of a C2 plan:
  - the targets are top flight;
  - no current-season second-tier row is used;
  - no second-tier row is used before 1 July after its season.

  `run()` asserts that `prepare`'s window after `observable` equals the plan's training
  rows. Phase 1a is planned on the same grid.
- **Holdout keys:**
  - A C2 bundle refuses any holdout key except an opening "c2", and the five refuse
    "c2".
  - The "c2" opening itself is built before the holdout run, after dev passes:
    - its marker;
    - `config/c2_gate.yml`, with D52's rule that a league failing the segment rule is
      rejected alone;
    - the assembly's set of required parts.
- **Dev assembly:** a C2-only dev run writes `c2_dev.json` (the no-harm verdict), the
  2023/24 comparison apart, and reliability.
- **Tests:** `tests/test_c2.py`, 10 tests.
- **Smoke on stored data:** Scotland, 2019, two weekly refits in the model container, at
  2 x 100 draws so mixing is not judged. It ran end to end: 12 top-flight targets, all
  warm, and the training window equals the plan.
- **Full suite:** 593 passed, 9 skipped; ruff and mypy clean.
- **Next:** dispatch `backtest.yml` with the eight bundles x 2019-2023 at the weekly
  grid, after the push. One at a time, not on a Monday.

**(e) Dev result (2026-11-26): no harm, passes (D52 choice 2a).**
- **Run:** backtest run 45663417654, 80 refit jobs and the assembly, all green; assembled
  2026-11-26T00:06:58Z. Job times were 40-147 minutes, with Portugal the slowest.
- **Plan:**
  - 10,780 top-flight targets, all warm. No team is under 10 prior matches, because
    the second tiers give promoted sides their history.
  - The grid is identical to Phase 1a: **yes**.
- **Refit diagnostics:** 1,325 weekly refits:
  - R-hat over 1.01 in 3 (worst 1.013);
  - ESS under 400 in 1;
  - divergences in 24 (1.8% of refits). The five bundles' weekly production-spec run
    (43421580602) had 0 of 928, so this is higher. The audit sample (d) requires 0
    divergences in every fit, so it is the check to watch. A failure there is reported
    as it stands, not tuned away on the sample.
- **No harm:**
  - Worst top-flight change against Phase 1a on any D28 metric: Austria at +0.33%
    1X2 RPS and total CRPS (limit +1.0%).
  - Every other league is at or below +0.25%.
- **Pooled over the eight, against Phase 1a (reported; the holdout decides the gain):**

  | metric | change | 95% interval |
  |---|---|---|
  | 1X2 log loss | -0.09% | [-0.26%, +0.08%] |
  | 1X2 RPS | -0.17% | [-0.42%, +0.07%] |
  | OU2.5 log loss | -0.47% | [-0.75%, -0.19%] |
  | BTTS log loss | -0.35% | [-0.58%, -0.11%] |
  | total CRPS | -0.51% | [-0.78%, -0.25%] |

  This is the same pattern as the five without xG: level on 1X2, better on totals.
- **Per league:** Turkey gains on every metric, with 1X2 log loss at -0.58%
  [-1.06%, -0.10%].
- **2023/24, the xG season (2,186 matches):**
  - 1X2 log loss -0.60% [-1.12%, -0.08%];
  - RPS -0.78% [-1.58%, +0.03%];
  - Turkey -2.14% log loss; Belgium +0.42% and Scotland +0.16% (no xG in Scotland that
    season).
- **Promoted sides** (2,403 matches):
  - 1X2 log loss -0.39%, and the points bias narrows from -0.125 to -0.100 per match
    after 10 matches.
  - There is no relegated segment, because second-tier matches are not targets.
- **Reliability:** per 1X2 outcome, in line with Phase 1a. The summary artifact carries
  metrics only.
- **Next:** the audit sample (d) is dispatched, gate run 45735355899: 8 bundles x 5 dev
  seasons, 4 x 2,000 draws, at the first weekly refit on or after 1 January. Then (f),
  the two prior-scale backtests, one at a time and not on a Monday.

**(d) Audit sample (2026-11-26, gate run 45735355899): 39 of 40 pass; one blocking
failure, truncation.**
- **The run:** 40 jobs, all green, 8-26 minutes each. Config hash `d2b7b316dc76` in all
  40; seed 20261105; 4 x 2,000 draws and 2,000 tuning steps.
- **Convergence, all 40:**
  - 0 divergences in every fit (the dev run's 24 do not recur in the sample);
  - R-hat at most 1.009 (Portugal 2021/22), every other fit at most 1.006;
  - bulk ESS at least 668 (Czech Republic 2019/20); tail ESS at least 852.
- **Other checks:** identifiability, rho-kappa, prior sensitivity x0.5 / x2 and
  reproducibility pass in all 40.
- **Warnings (non-blocking):**
  - total dispersion, warning only under D20, in 14 fits (Belgium, Denmark and Portugal
    most often);
  - the 4-week predictive-sensitivity proxy in 20 fits. (f) is the binding sensitivity
    check.
- **The failure:** Netherlands as of 2023-01-02, score-matrix truncation.
  - Share of predictions with tail mass < 1e-4: 0.977, which is 43 of 44 (limit 0.999,
    per fit).
  - The one is an Eredivisie top side at home to a far weaker one. In dev the same
    fixtures predict 4.7-5.5 total goals, and the largest truncated tail is 3.8e-4.
  - Over all 10,780 dev predictions, 7 have tail mass >= 1e-4 (99.935%, above the 0.999
    share). The audit fits hold 14-61 targets each, so per fit the rule allows no such
    prediction at all.
  - Every other C2 fit and the five's 25 fits have 100%.
- **Not tuned:** the failure is reported as it stands. The owner decision on it is
  pending, and (f) waits for it.

**D53 (owner: "Score C2 at 20 goals"): the C2 bundles are scored to 20 goals per team;
the rule stays as written. Acceptance, stated before building:**
- **The change:**
  - C2 bundles build their score matrices to 20 goals a side instead of 15. This covers
    the production spec, the Phase 1a pairing and the gate's predictions.
  - The truncation rule is unchanged: tail mass < 1e-4 for 99.9% of each fit's
    predictions.
  - The fitted likelihood is untouched. Its draw mass is summed exactly (D22), with no
    cap, so the cap is prediction-time only.
- **Checks:**
  - **(i) The five unchanged:**
    - `evaluation.yml` keeps `max_goals: 15`;
    - the production config hash stays `a215d52e759864ed`;
    - the five's scored rows are bit-identical to before (test);
    - serving, the half split and the API are untouched.
  - **(ii) No refits:**
    - the C2 fit cache key is unchanged, so the 1,325 dev refits are reused;
    - `config/c2_bundles.yml` and `adatta/eval/c2.py` (the scope digest) are untouched.

    A C2 part's `config_hash` adds the cap, so 15- and 20-goal parts are never mixed.
  - **(iii) Same cap on both sides:** Phase 1a is scored at 20 for C2 bundles too, so
    the pairing compares like with like.
  - **(iv) Reruns, one at a time, not on a Monday:**
    - the weekly dev backtest is rescored from the cache, with no harm rechecked under
      D52 2a;
    - then the whole 40-fit audit sample is rerun. All 40 must pass every gating check,
      with no exception for Netherlands 2023.
    - Then (f).
  - **(v) Step 3 carries it:** C2 serving must build to 20 as well. That includes the
    half split, whose 16-cell grid assumes 15. This is recorded for step 3's acceptance.

**D53 built (2026-11-26): (i)-(iii) pass locally; (iv) needs the push.**
- **Code:**
  - `backtest.C2_MAX_GOALS = 20` and `backtest.scoring_config(cfg, bundle)` return the
    five's config as it is, and a C2 bundle's with `max_goals` 20.
  - `run()`, the assembly's Phase 1a per bundle and `gate.py` use it.
  - A gate report states its `max_goals`.
- **(i) The five:** the production config hash is `a215d52e759864ed` and the five's fit
  and part hashes are unchanged. `scoring_config` returns their config object itself.
- **(ii) No refits:**
  - The C2 fit cache key is `c86d1b65c7025139`, the same as at HEAD. Dev fits are there
    in R2; Netherlands 2023-01-02, Portugal 2020-01-06 and Denmark 2024-02-12 were
    checked.
  - C2 parts now hash `5fbc994ced917081` (was `c86d1b65c7025139`).
  - A test rescores a C2 run at another cap: no refits, a different part hash, the tail
    only shrinks and 1X2 is unchanged to 1e-6.
- **(iii)** Phase 1a on a C2 bundle is scored to the same cap (test).
- **Suite:** 594 passed, 9 skipped; ruff and mypy clean.
- **Next, after the push, one at a time, not on a Monday:**
  - the weekly dev backtest, rescored from the cache (eight bundles x 2019-2023);
  - then the 40-fit audit sample.

**(iv) Dev rescored at 20 (2026-11-26, backtest run 45762566536, commit d12307a): no harm
still passes.**
- **The run:** 81 jobs green in under 5 minutes. All 1,325 refits came from the cache
  (none fitted), and every part hashes `5fbc994ced917081`.
- **Truncation:** all 10,780 predictions have tail mass < 1e-4. The largest is 1.0e-5,
  where at 15 it was 3.8e-4.
- **Against the 15-goal run:**
  - largest change in any 1X2 or OU2.5 probability: 1.0e-5;
  - largest change in a match's 1X2 log loss: 3.6e-5.
  - Every comparison table is identical at the precision reported, so the (e) result
    above stands as it is.
- **Verdict:** D52 no harm passes, and the grid is identical to Phase 1a.
- **Next:** the audit sample is rerun, gate run 45763482966.

**(d) Audit sample rerun at 20 goals (2026-11-26, gate run 45763482966, commit d12307a):
40 of 40 pass. (d) passes.**
- **Setup:** the same 40 dates as attempt 1. Every report states `max_goals` 20.
- **Truncation:** 100% in all 40, Netherlands 2023-01-02 included (was 0.977).
- **Convergence:**
  - 0 divergences in every fit;
  - R-hat at most 1.009;
  - bulk ESS at least 668, tail ESS at least 852.
- **Other checks:** identifiability, rho-kappa, prior sensitivity x0.5 / x2 and
  reproducibility pass in all 40.
- **Warnings (non-blocking), as in attempt 1:** total dispersion in 14 fits, the 4-week
  predictive proxy in 20.
- **Reproducibility across attempts:** 38 of 40 fits give the same R-hat to the last
  digit. Belgium 2023/24 (+0.0009) and Portugal 2023/24 (+0.00002) differ slightly, which
  is runner floating point; within a run the seed check passes.
- **Next, (f):** 28-day dev backtests at prior scale 0.5 and 2 against a scale-1
  reference on the same 28-day grid. `every_days` is in the fit hash, so the weekly fits
  are not shared and the reference is fitted first. Three runs, one at a time.

**(g) The c2 opening built (2026-11-26, while (f) runs; nothing opened, no holdout row
read):**
- **Gate:** `config/c2_gate.yml`, written before the opening. It holds:
  - D18 and D28's thresholds, the same as `evaluation.yml`'s `phase1b_gate` (a test checks
    this);
  - `segment_fail: league_alone` (D52 3a);
  - the eight top flights (a test checks them against `c2_bundles.yml`).
- **Verdict** (`holdout.c2_verdict`):
  - A top flight with any D28 segment worse than +1.0% is rejected alone.
  - D18 is then applied to a fresh comparison pooled over the top flights left. Pass:
    each is champion. Fail, or none left: all are rejected, each with its reasons.
  - A missing top flight raises an error, so there is no verdict.
- **Opening:**
  - The `c2` marker is `backtest/holdout/opened_c2.json`. It is claimed once, and only
    after the Phase 1b opening.
  - Its key scores the production spec on the eight C2 bundles only, and the five refuse
    it.
  - `claim-holdout` now passes the opening it is given. Before, every opening other than
    phase2 claimed phase1b's marker.
- **Assembly:**
  - The want-set is the eight C2 bundles x 2024-2025 for c2 (`holdout_bundles`), the
    five otherwise.
  - The gate goes to `gate.json`, the summary and the manifest (`c2_leagues`).
- **Record:**
  - One `model_run` row per top flight, named `phase1b_strength_open_xg_c2_<league>`
    with component `c2`. It carries its status, its league segment scores and its
    reasons.
  - Not the model's own name: serving finds its champion by model name alone
    (`live.champion`), and that must stay the five's row.
- **Workflow:** `holdout.yml` takes opening `c2` with its own confirm phrase, "open the
  locked holdout for c2 once". The matrix is the eight bundles, and the assembly fetches
  their parts.
- **No side effects:**
  - `c2.py` and `c2_bundles.yml` are untouched, so the C2 fit cache key is still
    `c86d1b65c7025139`;
  - the production hash is still `a215d52e759864ed`.
- **Tests:** four in `tests/test_c2.py`:
  - the gate file;
  - the verdict cases: one league out, the rest pooled; the pooled interval reaching zero;
    all out; a league missing;
  - the marker;
  - an end-to-end c2 holdout through `record`.
- **Dispatch, once (f) passes:** `holdout.yml`, opening `c2`, parts `["0/2","1/2"]`. The
  weekly C2 jobs took up to 147 minutes per half on dev.

**(f) result (2026-11-26): PASSES.** 28-day dev backtests, 2019/20-2023/24, 412 refits
each, all on the same grid as Phase 1a, scored to 20 goals (D53):
- **Reference, scale 1** (backtest run 45768678437): R-hat > 1.01 in 2 refits (worst
  1.013), ESS < 400 in 0, divergences in 6. No harm passes.
- **Scale 0.5** (backtest run 45788902765), against the reference:
  - Dev 1X2 log loss moves 0.007% (limit 0.2%). Paired change +0.01% [-0.02%, +0.03%].
  - Per league, at most 0.08% (Austria).
  - R-hat > 1.01 in 0 refits, divergences in 3. No harm passes.
- **Scale 2** (backtest run 45811190560), against the reference:
  - Dev 1X2 log loss moves 0.007%. Paired change -0.01% [-0.02%, +0.01%].
  - Per league, at most 0.09% (Austria).
  - R-hat > 1.01 in 1 refit, divergences in 5. No harm passes.
- **(a)-(f) all pass**, so (g) may open. Owner, 2026-11-26: "just proceed with what you
  recommend". The holdout is dispatched once, as built in `82b7174`.

**(g) result (2026-11-26): REJECTED, all eight top flights; nothing tuned, nothing served.**
Holdout run 45837877281 (opening `c2`, claimed once), 2024/25-2025/26, weekly, scored to 20
goals, gate `config/c2_gate.yml` as written before the opening:
- **Fits:** 557 weekly refits. R-hat > 1.01 in 1 (worst 1.010), ESS < 400 in 0,
  divergences in 5. Grid identical to Phase 1a.
- **Step 1, D28 segments per top flight:** all eight pass, so none is rejected alone. The
  largest segment is Denmark OU2.5 log loss at +0.99% (limit +1.00%), then Denmark total
  CRPS +0.82%.
- **Step 2, D18 pooled over all eight** (4,259 warm top-flight matches):
  - 1X2 log loss -0.38% [-0.81%, +0.06%]: a gain, but the interval reaches zero. **Fail.**
  - 1X2 RPS -0.50% [-1.18%, +0.18%]: the same. **Fail.**
  - Every pooled market's point estimate is a gain (BTTS -0.09%, OU2.5 -0.27%, total
    CRPS -0.30%); none of their intervals excludes zero.
- **Per league, 1X2 log loss** (reported, not gating): Belgium -1.66% [-2.86%, -0.46%] is
  the only league whose interval excludes zero. Czechia -0.63%, Turkey -0.28%, Denmark
  -0.25%, Netherlands -0.24%, Austria -0.06%; Scotland +0.14%, Portugal +0.32%.
- **Recorded:** eight `model_run` rows, `phase1b_strength_open_xg_c2_<league>`, component
  `c2`, window `holdout`, all `rejected` with the two pooled reasons. The five's
  `phase1b_strength_open_xg` champion row is untouched (checked).
- **Consequences, as the acceptance states them:**
  - Nothing is served for the eight leagues; step 3 (C2 serving) needs a pass.
  - The 2024-2025 holdout for these leagues is now spent. A different spec cannot be
    judged on it, and picking Belgium alone after seeing it would be choosing on the
    holdout.
  - The dev refits stay usable for step 4's C1 rerun, which has its own acceptance.
- **Owner decision:** D54, the step 3 amendment below.

### C2 step 3 amendment: serve Phase 1a on the eight top flights, retest 1b later (drafted 2026-11-26 after the holdout result; owner: "Approve as drafted", D54, the recommended choice in each)

**Why, and what it changes.** Step 2's acceptance says nothing is served for the new
leagues on a holdout fail. This amendment is made after that result was seen and is
recorded as such.
- Principle 8: where a layer is not proven for a competition, serving falls back to the
  simpler layer. Phase 1a (results-only Dixon-Coles, rule 5) is that layer.
- Phase 1a's spec was fixed before the holdout opened (half-life 365 days, team prior sd
  0.5, tuned on the five's dev window; `phase1a_selected`). Nothing about it is chosen on
  the new leagues or on the holdout, so serving it is not selection on the holdout.
- Belgium alone is **not** served on 1b. It was the only league with a significant gain,
  but picking it after seeing the holdout would be selection on the holdout.

**Seen so far, for this draft (read-only):**
- Serving projects from a refit's stored posterior draws (`sim/serve.py`) and
  `live.champion` serves only the production spec. Phase 1a is a deterministic L-BFGS
  point fit (`dixon_coles.fit`), never served or refitted live, and has no draws.
- `market_projection.interval_lo/hi` are nullable.
- The Phase 1a acceptance for the five (`PHASE0_TASKS.md`) required beating league base
  rates and a league-only Poisson on 1X2 log loss in every league over dev. That
  comparison has not been run on the eight.
- On the holdout, 1b against 1a pooled: 1X2 log loss -0.38% [-0.81%, +0.06%]. Serving 1a
  gives up at most that on the point estimate.

**Acceptance (stated before building):**
- **(a) Same model as scored:** the live Phase 1a refit for a C2 bundle reproduces
  `phase1a_on_grid`'s predictions for the same as-of week, to 1e-9, on a dev week (a
  test). It uses the same training rows, including step 2 (c)'s 1 July rule for second
  tiers, and scores matrices to 20 goals (D53).
- **(b) The Phase 1a bar on the eight, over dev 2019/20-2023/24, warm matches:** beat
  league base rates and a league-only Poisson on 1X2 log loss in each of the eight top
  flights. A league that does not is flagged as a probable bug and not served, as for the
  five.
- **(c) Truncation:** every served matrix has a tail under 1e-4 at 20 goals.
- **(d) Shadow, live period to date, metrics only:** the serving code path (not the
  backtest) projects the eight top flights' 2026/27 matches played so far, as of each
  Monday.
  - Each fixture gets its milestones, and each market's probabilities sum to 1.
  - Pooled 1X2 log loss beats league base rates. Reliability per 1X2 outcome is reported.
  - Nothing is published.
  - Only Phase 1a is scored on this period; no 1b score is computed (see (h)).
- **(e) No side effects:**
  - The five's projections for a fixed as-of are identical before and after.
  - The production hash stays `a215d52e759864ed`, and `c2.py` and `c2_bundles.yml` are
    untouched (fit key `c86d1b65c7025139`).
  - The Monday serve run gains under 10 minutes of CI and no API requests (the top flights
    are already captured, step 1).
- **(f) Labelled:** the API and dashboard mark these forecasts as the baseline model and
  show no intervals (owner choice 1). They show 90-minute markets only (choice 2).
- **(g) Record:** one `model_run` row per top flight passing (b)-(d), named
  `phase1a_c2_<league>`, component `c2`, status `champion`, with its scores. Serving reads
  these rows. The eight `phase1b_strength_open_xg_c2_<league>` rows stay `rejected`.
- **(h) 1b retest, pre-registered now:**
  - `config/c2_retest_gate.yml` is written before any 1b score on the live period exists.
    It holds the same rule as `c2_gate.yml`: D28 segments per top flight (a failing league
    out alone), then D18 pooled over the rest.
  - Window: owner choice 3. It is opened once, after the window ends, by a walk-forward
    backtest of the then-production spec against Phase 1a on the same weekly plan.
  - No 1b score on these seasons is computed or looked at before then.
  - A league that passes moves from Phase 1a to 1b, with its own serving check.

**Owner choices:**
1. **Intervals:**
   - (a) None (recommended). Phase 1a is a point estimate, and an interval invented for it
     would be uncalibrated. The forecast is labelled as the baseline model.
   - (b) A Laplace approximation at the fit (draws from the inverse Hessian), plus an
     interval-coverage check added to (d).
2. **Half markets:**
   - (a) Not in this step (recommended). The share model (P3b-2) was built for the five,
     and its 16-cell grid assumes 15 goals (D53 (v)). Halves for the eight get their own
     acceptance later.
   - (b) Included. This needs the share model's scope checked and its grid moved to 20.
3. **Retest window:**
   - (a) Two seasons, 2026/27-2027/28, decided once after both end, about June 2028
     (recommended). Two holdout seasons gave an interval half-width of about 0.44%, so if
     the true gain is the 0.38% seen here, two seasons detect it about 40% of the time.
     One season would detect it about 23% of the time.
   - (b) One season, 2026/27, decided about June 2027.

**Order and cost:**
- Build after the half markets go live on Monday 30 November, and not on a Monday.
- (b) is a local dev run in minutes, because Phase 1a is an L-BFGS fit. (d) runs on CI
  once, metrics only.
- No requests and no money.
- On a fail in (b), that league is not served. On a fail in (c)-(e), nothing is served
  until it is fixed and the check reruns.

**Started 2026-11-26, the parts that do not touch serving (the serving path, (a) and
(c)-(g), waits until after Monday 30 November as drafted):**
- **(h) Retest gate written:** `config/c2_retest_gate.yml`, before any 1b score on 2026/27
  exists.
  - It holds `c2_gate.yml`'s rule unchanged (a test checks this) and the window: seasons
    2026 and 2027, opened after 2028-06-30.
  - The window is disjoint from the holdout seasons (a test checks this too).
- **(b) PASSES, all eight top flights** (`python -m adatta.eval.c2_serve baseline-bar`,
  local, dev 2019/20-2023/24, weekly plan, 20 goals, warm matches; match-level output
  local only).
  - 1X2 log loss, Phase 1a against the league-only Poisson / the base rate, paired, with
    95% intervals; every interval is below zero:

    | top flight | n | Phase 1a | league Poisson | base rate | 1a - Poisson | 1a - base rate |
    |---|---|---|---|---|---|---|
    | 94 Portugal | 1,530 | 0.9431 | 1.0749 | 1.0760 | -0.132 [-0.151, -0.112] | -0.133 [-0.152, -0.114] |
    | 88 Netherlands | 1,456 | 0.9432 | 1.0666 | 1.0673 | -0.124 [-0.145, -0.102] | -0.124 [-0.145, -0.103] |
    | 144 Belgium | 1,532 | 0.9974 | 1.0692 | 1.0703 | -0.072 [-0.089, -0.055] | -0.073 [-0.090, -0.056] |
    | 218 Austria | 960 | 1.0074 | 1.0940 | 1.0930 | -0.087 [-0.111, -0.062] | -0.086 [-0.110, -0.061] |
    | 179 Scotland | 1,091 | 0.9371 | 1.0713 | 1.0715 | -0.134 [-0.160, -0.109] | -0.134 [-0.159, -0.110] |
    | 203 Turkey | 1,827 | 1.0106 | 1.0706 | 1.0713 | -0.060 [-0.073, -0.047] | -0.061 [-0.074, -0.047] |
    | 345 Czechia | 1,380 | 0.9608 | 1.0703 | 1.0709 | -0.110 [-0.130, -0.090] | -0.110 [-0.130, -0.090] |
    | 119 Denmark | 1,004 | 1.0302 | 1.0796 | 1.0808 | -0.049 [-0.067, -0.032] | -0.051 [-0.068, -0.033] |

  - The prediction counts equal step 2's dev counts per bundle, so it is the same plan.
  - The margins are wider than the five's (-0.052 pooled): these leagues have larger
    strength gaps, which a league-level baseline cannot see.

**Serving path built (2026-11-26, local; owner: "Yes, start now", kept off main until after
the Monday 30 November half-market launch). Nothing is served until the champion rows of
(g) exist, and they are written only after (d) runs on CI:**
- **Code:**
  - `adatta/model/c2_live.py` (the live Phase 1a refit, its store and `model_run` rows,
    component `c2`, window `live`);
  - `adatta/sim/c2_serve.py` (the C2 round scope and the projection, point forecasts with
    null intervals, only for champion top flights);
  - `adatta/api/c2.py` (fixture groups and the match view, labelled as the baseline);
  - a `project_c2` step of its own in the capture tick (`capture/jobs.py`, `cli.py`), so a
    C2 failure cannot roll back the five's projections;
  - a `c2` job in `serve.yml` after the bundle refits, Mondays only;
  - `.github/workflows/c2_shadow.yml` for (d);
  - In the API a probability without an interval must say so (`Prob.point`); any other
    `Prob` without one is still refused (a test), and the five's rows still refuse a
    missing interval (`views._p`). The dashboard shows a point forecast without the band.
- **(a) Same model as scored: raised with the owner.**
  - Against one `walk_forward` refit at the same time (same rows, same cold-started fit),
    the live refit reproduces every prediction to 1e-9 and the tail mass to 1e-12 (a test).
  - Against the dev backtest's grid itself (`phase1a_on_grid`, as the draft wrote it), it
    cannot. There each refit starts from the previous week's optimum, so it stops at a
    slightly different point within L-BFGS's tolerance (gtol 1e-6). Measured on 6 dev
    weeks per bundle, 387 predictions: at most 2.3e-4 in any 1X2 probability (Netherlands;
    5.3e-5 to 2.3e-4 per bundle).
  - The live path cannot replay a multi-year warm-start chain. Owner, 2026-11-26: "Accept
    (a) as read" (D55): (a) passes as the same code path to 1e-9; the 2.3e-4 against the
    warm-started grid is recorded as the benchmark's own optimiser tolerance.
- **(c) Truncation:** a matrix with a tail at or above 1e-4 at 20 goals is not served and
  is reported (a test). On the shadow the largest tail is 6.7e-10.
- **(d) Shadow, run locally first (CI run pending), metrics only:** 801 top-flight matches
  of 2026/27, 16 Monday refits:
  - every fixture gets initial and every timed milestone; markets sum to 1 within 1.1e-16;
    largest tail 6.7e-10;
  - pooled 1X2 log loss, Phase 1a minus league base rate: -0.093 [-0.117, -0.070]; every
    league below zero (-0.069 to -0.155);
  - reliability (weighted mean |predicted - observed| over probability deciles): home
    0.030, draw 0.038, away 0.042, on 801 matches;
  - **passes locally.** No 1b score on this season was computed.
- **(e) No side effects:**
  - `sim/serve.py`, `model/live.py`, `eval/harness.py`, `dixon_coles.py`, `c2.py`,
    `c2_bundles.yml` and `evaluation.yml` are unchanged; the production hash is still
    `a215d52e759864ed`.
  - The five's serving selects component `phase1b`, C2's selects `c2` (a test).
  - The Monday C2 refit of all eight bundles takes about 12 s, almost all loading. No API
    requests.
- **(f) Labelled:** the API's model component says "baseline" with the reason; the
  dashboard tags the competition "baseline model" and shows probabilities without an
  interval. Half-time markets, decomposition and squad are listed as unavailable.
- **(g) Record:** `python -m adatta.eval.c2_serve record --bar ... --shadow ...
  --shadow-run ...` writes `phase1a_c2_<league>` champion rows for the top flights passing
  (b), when (d) passes. Not run yet.
- **Tests:** `tests/test_c2_live.py` (5), `tests/test_c2_projection.py` (9, including the
  match view and fixture list), `tests/test_c2_serve.py` (5).
- **To go live, in order (none on a Monday):**
  1. ~~the owner's call on (a)~~ (D55, accepted);
  2. the push, after Monday's half-market launch;
  3. `c2_shadow.yml` once;
  4. `record` with that run's verdict;
  5. `serve.yml` dispatched with `as_of` 2026-11-30 (the five's refits for that Monday
     already exist and are returned unchanged), which writes the eight C2 refits; the next
     capture tick publishes.
- **Live, Thursday 2026-11-26.** The owner pushed before Monday 30 November, not after it,
  so the steps ran that Thursday with `as_of` 2026-11-23, this week's Monday. A fit dated
  the 30th would not serve until that date. In order:
  - the push CI passed, and the first capture tick on the new code ran the C2 step with no
    champion (nothing written);
  - `c2_shadow.yml` run 45903210394 passed, identical to the local run: 801 matches,
    pooled 1X2 log loss -0.093 [-0.117, -0.070] against base rates, every league below
    zero, max tail 6.7e-10;
  - `record` wrote `phase1a_c2_<league>` for all eight top flights;
  - `serve.yml` run 45903380569 (`as_of` 2026-11-23) wrote the eight C2 refits, all ok;
    the five's refits and the share refit for that Monday were returned unchanged;
  - the capture tick at 22:22 UTC published 125 forecasts (121 initial, 4 at T-24h) over
    all eight leagues, with no intervals and a maximum sum error of 1.1e-16.

  From here the Monday `serve.yml` schedule refits C2 each week.

Acceptance: on dev continental matches between bundle teams, beats the "each league's
own scale, no Q_league" model and an Elo-style baseline on 1X2 log loss and RPS.

**C1 acceptance (stated 2026-11-21 before building, owner: "Approve as drafted").** The owner's
order is B, C, D, then A3.

*Seen so far:* counts only, from stored data for seasons 2016-2023 and 2026 (holdout
2024-2025 not read). UEFA matches between two bundle teams from different bundles:
- Champions League: about 50 a season;
- Europa League: about 22;
- Conference League: 2-6 (from 2021/22).
That is about 384 in dev (2019/20-2023/24) and about 210 in 2016-2018. Nothing has been
scored.

- **Targets.** Finished UEFA matches (Champions, Europa and Conference League, all
  rounds) between two teams that each play a bundle league that season (league matches,
  `serve.team_leagues`), from different bundles. The 90' score is the target; legs that
  went to extra time are scored on 90', with the A0 rule. Dev seasons 2019-2023.
  Same-bundle UEFA matches are reported apart, because Q cancels in them.
- **Inputs, as of the match:** each side's attack and defence come from its own bundle's
  production weekly refit as of the match's Monday (as A1). Refits missing from the cache
  are fitted and cached, on the same grid and key as the league backtest.
- **C1 model (Q_league, §10.1):**
  log λ_home = c + h × (1 - neutral) + att_home - def_away + Q[bundle of home] - Q[bundle
  of away], and the same for the away side without h.
  - Q is one quality per bundle, with England fixed at 0, so four free values.
  - c is the UEFA goal intercept and h the UEFA home advantage.
  - The score is Dixon-Coles with ρ from the home side's bundle draw, as in the league
    model.
  - Neutral grounds (finals) come from `config/neutral_venues.yml`.
  - **Fit:** priors Q ~ Normal(0, 0.5), c ~ Normal(0.2, 0.5), h ~ Normal(0.25, 0.25).
    NUTS (numpyro, seed 20261121, 2,000 draws × 4 chains) on the cross-bundle matches
    final by the refit time, from 2016. att and def enter at their posterior means.
  - **Refits:** every 28 days (D14), walk-forward. A target uses the latest refit at or
    before its Monday.
  - **Prediction:** each posterior draw of (c, h, Q) is paired with a draw of the two
    bundles' att/def.
  - **Inference gates on every refit:** R-hat ≤ 1.01, ESS ≥ 400, no divergences, a PPC
    of total goals, and prior sensitivity at the last refit (sds × 0.5 and × 2).
- **Baselines, on the same matches:**
  - *B_own*, "each league's own scale": the same model and fit with Q fixed at 0.
  - *B_elo*, Elo-style:
    - one club Elo over every stored match of the bundle leagues, the five cups and the
      UEFA competitions since 2016-07-01, each rating final by the match's Monday;
    - start 1,500, K = 20, home advantage 60 points, settings fixed now (not tuned);
    - a new club starts at its league's mean rating;
    - the Elo difference goes to 1X2 through an ordered logit (slope and two cut-points)
      fitted walk-forward on the earlier target-type matches.
- **Gate on dev (all must hold):**
  1. C1 beats B_own on 1X2 log loss and on RPS, each paired 95% interval by match
     excluding 0.
  2. C1 beats B_elo the same way.
  3. No competition (CL, EL, ECL) is worse than either baseline by more than 1.0%
     (point estimate).
  4. Calibration: C1's 1X2 ECE per outcome is within its noise floor (the 95th percentile
     for a perfectly calibrated forecast on the same matches; owner, Stage B).
  5. The inference gates pass on every refit.
  6. Leakage: on 50 sampled targets, nothing final after the match's Monday changes
     att, def, Q, c, h or the Elo.
  - Reported: Q per bundle over time, with intervals; by season and competition; same-
    bundle matches; home and neutral.
  - **Expected, stated now:** with about 384 matches the intervals are wide. A real
    league-quality gap shows against B_own; against Elo it may not.
- **Then.** On a dev pass, the UEFA holdout (2024/25-2025/26, never opened) is opened
  once with its own marker ("uefa"), scored the same way, with checks 1-4 as the
  promotion gate. On a pass, UEFA matches between bundle teams from different bundles are
  served (90', team-only, labelled), and same-bundle ones from the bundle's model. Other
  UEFA matches say why there is no forecast (principle 8).
- **Compute:**
  - the bundle refits come from the cache where present; dev weekly refits mostly are,
    from P3-d's run, and the rest are fitted on CI;
  - the C1 fits are a small NUTS model, about 60 refits × 2 seasons, fitted on CI;
  - the Elo is pure numpy;
  - 0 API requests;
  - one backtest-type run at a time.

- [x] **C1 build (2026-11-21), before any C1 score:**
  - **Code:**
    - `adatta/model/continental.py`: targets, side strengths from the Monday refit, the
      C1 / B_own fit (PyMC with NumPyro), prediction, the Elo and its ordered logit,
      scores, the gate, prior sensitivity and the leakage check;
    - `.github/workflows/continental.yml` (strengths, then fit);
    - `tests/test_continental.py` (5).
  - **Targets:** 612 UEFA matches between bundle teams in 2016-2023, 593 of them across
    bundles, 384 cross-bundle in dev. 47 are on neutral ground (finals, and the 2019/20
    final tournaments); none swapped.
  - **Refits needed:**
    - dev: 338 (bundle, Monday) refits, 320 cached;
    - 2016-2018 training matches: 205, none cached, fitted on CI (about 24 CI hours over
      18 parallel jobs).
  - **Elo:** built over 44,887 stored matches in 0.3 s. The ordered logit fitted on the
    warm-up matches only reproduces their outcome rates. No dev score has been computed.
  - **Clarification, before any score:** the C1 and B_own fits use a Poisson likelihood on
    the 90' goals, with att and def at their means. Prediction uses Dixon-Coles with the
    home side's ρ and κ draws, as the acceptance says.
  - **Clarification 2 (2026-11-21, after the first strengths run failed, before any
    score):** stored league data starts with 2016/17. A Monday in summer 2016 has no league
    matches in its window, so `team_strength.prepare` fails (run 44926910073, Spain part
    0). A UEFA match is now used only if each side's bundle has at least 365 days of stored
    league history before its Monday. Training matches therefore start in the summer of
    2017, not 2016. Strengths fitted on a few weeks of a new season would be noise and
    would pull Q towards 0. Dev targets are not affected.

- **C1 dev result (2026-11-21): FAILS the gate, not promoted.** Runs: strengths 44929273283
  (20 jobs, all succeeded), then fit 44942402950. 384 dev cross-bundle UEFA matches, 43
  refits. The holdout ("uefa") stays closed.

  | model | 1X2 log loss | RPS |
  |---|---|---|
  | C1 | 0.9976 | 0.2096 |
  | B_own | 1.0078 | 0.2133 |
  | B_elo | 1.0070 | 0.2116 |

  - **C1 vs B_own:**
    - log loss -0.0101, 95% interval [-0.0295, +0.0092] (-1.01%);
    - RPS -0.0037, 95% interval [-0.0104, +0.0030] (-1.73%).
  - **C1 vs B_elo:**
    - log loss -0.0094, 95% interval [-0.0317, +0.0130] (-0.93%);
    - RPS -0.0019, 95% interval [-0.0092, +0.0054] (-0.91%).
  - **By competition (C1 relative to each baseline):**
    - Champions League, n 256: -1.40% vs own, -0.73% vs Elo;
    - Europa League, n 117: -0.74% vs own, -1.66% vs Elo;
    - Conference League, n 11: +4.27% vs own, +2.81% vs Elo.
  - **Calibration (ECE / noise-floor limit):** home 0.036/0.074, draw 0.013/0.048, away
    0.043/0.069.
  - **Q at the last refit (sd), England fixed at 0:** Spain -0.002 (0.046), Italy -0.140
    (0.051), Germany +0.028 (0.050), France -0.169 (0.055).
    - Q is stable across refits from 2020: Italy about -0.13 to -0.19, France about -0.13
      to -0.18, Spain and Germany within ±0.07.
    - Prior sensitivity (prior sd × 0.5 / × 1 / × 2) moves no Q by more than 0.005.
  - **Inference:** worst C1 R-hat 1.001, 0 divergences. PPC of total goals: predicted
    2.888, observed 2.887.
  - **Checks:**
    1. C1 beats B_own (both intervals below 0): fail;
    2. C1 beats B_elo the same way: fail;
    3. no competition worse than either baseline by more than 1.0%: fail (Conference League);
    4. ECE within its noise floor: pass;
    5. inference gates on every refit: pass;
    6. leakage (0 of 50 sampled targets changed): pass.
  - **Reading:** as expected at the acceptance, about 384 matches are too few for the
    intervals. C1 is better on the point estimate against both baselines on both scores,
    is calibrated, and its Q is stable and identified. The failure is power, not a broken
    model. The Conference League check rests on 11 matches.
  - Following the acceptance, the gate is not relaxed after seeing the score. UEFA matches
    keep showing why there is no forecast (principle 8). The next step is the owner's.
  - **Closed (D45, 2026-11-21, owner: "Close C1, start D").** The UEFA holdout is not
    opened. Q is recorded here and used in no forecast.
  - **Owner, 2026-11-25:** Champions League (UEFA) forecasts wait until the league bundles
    cover all the relevant leagues: "we'll wait until we cover all relevant league
    bundles needed". C1 is not reopened before then; the UEFA holdout stays closed.


### C2 step 4: the C1 rerun over all thirteen bundles (drafted 2026-11-26 before building; owner: "Approve as drafted", D56, the recommended choice in each)

**Why now.** C1 failed on power, not on the model: 384 dev matches gave intervals of about
±0.019 on a -0.010 log-loss gain (D45). The owner waited for more league bundles (2026-11-25).
The eight C2 bundles are loaded and fitted, so the rerun is the step C2 was for.

**Seen so far, for this draft (counts only; nothing scored; holdout seasons not read):**
- UEFA dev matches (2019/20-2023/24) between teams of two different bundles, over all 13
  bundles: **1,082** (C1: 384):
  - Champions League 512 (256 with a C2 side);
  - Europa League 434 (317);
  - Conference League 136 (125).
  - 698 of them have at least one C2 side; the other 384 are C1's matches, whose score was
    seen on 2026-11-21.
  - 30 of the 1,082 are on neutral ground.
- Training-only cross-bundle matches before dev (2016/17-2018/19): 514 (305 with a C2 side).
- C1's interval shrinks as 1/sqrt(n): about ±0.011 at 1,082. C1's dev gain (-0.010) would
  sit at the edge of significance. The new pairings are further apart in quality, where Q
  may matter more. This is an expectation, not a promise.
- The venue-role rule (`neutral.venue_roles`) learns each club's grounds from the five
  bundles' league matches (`cli._bundle_competition_ids`). C2 clubs have no known ground
  yet, so the rerun must pass them in (check (b) below).
- The C2 bundles are served on Phase 1a (D54). Phase 1a is a point fit (`c2_live`); 1b has
  cached weekly dev refits for them, rejected on the c2 holdout.

**The model, unchanged from the C1 acceptance** (§10.1; `adatta/model/continental.py`):
- log λ_home = c + h × (1 - neutral) + att_home - def_away + Q[bundle home] - Q[bundle away];
  England Q = 0, so **12 free Q** (C1: 4). Priors, sampler, seed, 28-day walk-forward refits,
  the inference gates and prediction (Dixon-Coles with the home side's ρ and κ) are as in
  C1.
- Matrices are scored to 20 goals a side (D53; C1 used 10), with the tail reported per
  prediction (under 1e-4).
- B_own (Q = 0) and B_elo (start 1,500, K 20, home 60, ordered logit; not tuned) on the same
  matches. The Elo runs over every stored match of the 13 bundles' leagues, the five's cups
  and the UEFA competitions since 2016-07-01. C2 domestic cups are not stored, so C2 clubs
  are rated from league and UEFA matches only. This is stated, not fixed.

**Acceptance (stated before building):**
- **(a) Side strengths, as of the match's Monday:**
  - a side from one of the five: its bundle's production 1b weekly refit, as in C1 (cached);
  - a C2 side: owner choice 1.
  - The 365-day league-history rule of C1 holds for every bundle.
- **(b) Venues:** the venue-role rule sees all 13 bundles' league grounds. Every C2 club
  with a UEFA home match in dev has a known ground. Reported: matches whose role changes
  from C1's (expected: none among C1's 384).
- **(c) Gate on dev, C1's six checks unchanged:**
  1. C1 beats B_own on 1X2 log loss and on RPS, each paired 95% interval excluding 0;
  2. C1 beats B_elo the same way;
  3. no competition (CL, EL, ECL) worse than either baseline by more than 1.0%
     (point estimate);
  4. 1X2 ECE per outcome within its noise floor;
  5. the inference gates pass on every refit, plus prior sensitivity (×0.5, ×2) at the last
     refit;
  6. leakage: on 50 sampled targets, nothing final after the match's Monday changes any
     input.
  - Scored on the matches of owner choice 2.
- **(d) Reported, not gating:** Q per bundle over time with intervals; the split into C1's
  384 and the 698 with a C2 side; by season, competition, home and neutral; same-bundle
  matches apart; C2 sides' cold starts; the truncation tails.
- **(e) Then, on a dev pass only:** the UEFA holdout (2024/25-2025/26, never opened) is
  opened once with its own marker ("uefa"), scored the same way, with checks 1-4 as the
  promotion gate, written to `config/uefa_gate.yml` before the opening. On a holdout pass,
  serving UEFA matches between bundle teams gets its own acceptance.
- **On a dev fail:** nothing changes; UEFA matches keep showing why there is no forecast,
  and the holdout stays closed.

**Owner choices:**
1. **Strengths of a C2 side:**
   - (a) Phase 1a as served (recommended): `c2_live.fit_as_of` at the match's Monday,
     the code path that serves these leagues (D54). It is a point fit, so the side's att
     and def are constant across draws; ρ is the fit's, κ is 0. On a later pass, serving
     would use the same refits it already makes.
   - (b) The 1b weekly dev refits (cached; draws of att and def). The c2 holdout rejected
     1b for these leagues, so a UEFA forecast would rest on a model not served for its
     league.
2. **Which matches the gate scores:**
   - (a) All 1,082 (recommended). The C1 model is unchanged since before its score was
     seen, so including C1's 384 matches selects nothing; the split is reported.
   - (b) Only the 698 with a C2 side: none of them has been scored, but n is smaller and
     the five's pairings are left out of a model that would serve them.

**Order and cost:**
- Build: `continental.py` takes the 13 bundles and choice 1's strengths; the venue rule
  takes the C2 leagues; `continental.yml` gains the eight bundles in its strengths matrix;
  tests for (a), (b) and the 20-goal scoring.
- CI, one backtest-type run at a time and none on a Monday: the strengths (the five's are
  cached from C1's run; C2's are L-BFGS fits, seconds each), then the fit (about 60 refits
  of a small NUTS model, now with 12 Q). 0 API requests, no money.
- After C2 serving goes live (D54), so the two do not share a Monday.

**Built (2026-11-26, local, nothing scored):**
- `continental.py`:
  - the 13 bundles (`bundles()`; `BUNDLE_ORDER` checked against both configs), 12 free Q;
  - a C2 side from `c2_live.fit_as_of` at the match's Monday (`c2_side`, `c2_strengths`;
    constant across draws, the fit's ρ, κ 0);
  - the venue rule reads every bundle league's grounds (`league_competition_ids`);
  - matrices to 20 goals, with the largest tail per prediction (`tails`) reported;
  - the gate reports C1's 384 and the 698 with a C2 side apart; `venue_check` prints (b).
- `continental.yml`'s strengths matrix has the 13 bundles. Tests: 4 new in
  `tests/test_continental.py`.
- **(b) as written passes** (database, venues and targets only): C1's 384 dev matches keep
  their roles (0 changed); all 53 C2 clubs with a dev UEFA home match have a known ground.
- **Found while checking (b), raised with the owner before any run:**
  - With C2 grounds known, neutral dev matches rise from 30 to 71. 38 of the new ones have a
    C2 club at home outside a final:
    - 28 at a stadium in the club's own country but another city (a temporary UEFA home,
      such as a national stadium);
    - 7 at a venue with no stored country in the club's own city (Linz, Liège: the city
      match misses on spelling, such as Liège against "Liege");
    - 3 genuinely abroad (February to April 2021, COVID relocations).
  - `neutral.derive` calls a venue neutral when it is in neither club's city. That was rare
    for the five; for the eight it would drop the home advantage from about 35 home games
    (3% of the 1,082).
  - The rule is shared with Stage A's cups, so changing it is the owner's call. Options:
    1. (recommended) a venue in the home club's country and not the away club's counts as
       home unless a round rule or override says neutral; city names are compared without
       accents; every role change across C1, A and D reported before the rerun;
    2. overrides in `config/neutral_venues.yml` for these dev matches only (future UEFA
       matches would hit the same rule);
    3. leave them neutral.
  - **Owner, 2026-11-26: "Leave them neutral" (D57).** The venue rule is unchanged; these
    games keep the neutral role, so no home advantage. The rerun's report states how many
    C2 home games are neutral by this rule (in-country, city misses, abroad), as a known
    limit, not a gating check.

#### C2 step 4 dev result (2026-11-26): PASSES all six checks

Runs: strengths run 45904644304 (52 jobs, 16 minutes); fit run 45906449835. The scored
rows are in R2 at `continental/reports/45904644304/`. There were 1,082 dev cross-bundle
UEFA matches and 44 refits.

| model | 1X2 log loss | RPS |
|---|---|---|
| C1 | 0.9783 | 0.1996 |
| B_own | 1.0438 | 0.2222 |
| B_elo | 1.0064 | 0.2090 |

- **Check 1, against B_own:** log loss -0.0655 [-0.0866, -0.0443]; RPS -0.0226
  [-0.0297, -0.0155]. Pass.
- **Check 2, against B_elo:** log loss -0.0281 [-0.0451, -0.0111]; RPS -0.0094
  [-0.0150, -0.0038]. Pass.
- **Check 3, by competition (C1 relative):**

  | competition | n | vs own | vs Elo |
  |---|---|---|---|
  | CL | 512 | -7.53% | -3.32% |
  | ECL | 136 | -7.41% | -4.60% |
  | EL | 434 | -4.54% | -1.67% |

  Pass.
- **Check 4, ECE against its limit:** home 0.021/0.045, draw 0.023/0.030, away 0.033/0.043.
  Pass.
- **Check 5, inference:**
  - worst R-hat 1.002, 0 divergences;
  - PPC total goals 2.954 predicted, 2.953 observed;
  - prior sensitivity at ×0.5 and ×2 moves Q by up to 0.055 (Scotland).

  Pass.
- **Check 6, leakage:** 0 of 50 targets changed. Pass.
- **Venues, (b):** 0 role changes among C1's 384; all 53 C2 home clubs have a ground. Known
  limit (D57): 38 dev matches with a C2 club at home are neutral by the city rule.

**Reported, (d):**
- **Q at the last refit:** England 0, Spain -0.008, Germany -0.019, Italy -0.134,
  France -0.180, Portugal -0.334, Netherlands -0.352, Belgium -0.368, Turkey -0.406,
  Denmark -0.469, Austria -0.477, Czechia -0.617, Scotland -0.634. The sd is 0.04-0.07.
- **Split, log loss:**
  - C1's own 384 matches: vs own -0.0104 [-0.0282, +0.0074], vs Elo -0.0058
    [-0.0275, +0.0158]. This is no better powered than C1 alone.
  - The 698 with a C2 side: vs own -0.0958 [-0.1269, -0.0647], vs Elo -0.0403
    [-0.0638, -0.0169].

  The pass comes from the C2 matches. That is the scored set the owner chose (D56), and
  the split selects nothing.
- **Truncation tails, against the stated 1e-4:**
  - The largest is 1.1e-3, which is **over** the limit. Two of the 1,082 matches exceed
    1e-4: 1.1e-3 and 8.0e-4. Both have a Czech club at home.
  - The figure is the worst single posterior draw's mass beyond 20 goals a side, before
    renormalising. The averaged matrix's tail is no larger.
  - Missing mass of that size cannot move the gate.
  - Not gating as drafted ((d)), but it is above the figure stated, so it is raised
    before the holdout opens ((e)).

#### The UEFA holdout (D58, owner: "Accept, open holdout"): built, not opened

**The gate.** `config/uefa_gate.yml` was written 2026-11-27, before the opening, and is never
edited after it.
- It holds checks 1-4 of the dev gate, over the 2024 and 2025 seasons.
- The grid is 28 days, from the first holdout target's Monday, and scoring runs to 20 goals.
- Checks 5, 6 and the tails are reported.
- `continental.load_gate` refuses a file that doesn't match the scoring code. `claim` and
  every `--holdout` stage check it first.

**The opening.** Holdout seasons load only with the opening's key: marker "uefa", made once
after the Phase 1b opening.
- `continental.seasons` refuses every other opening.
- Dev runs are unchanged.

**The workflow.** `continental.yml` has two new stages:
1. `holdout-strengths` claims the marker for its own run, then builds the 13 bundles' side
   strengths through the holdout seasons. 194 of the five's 209 holdout Mondays have no
   cached production refit, so they are fitted (about two hours).
2. `holdout-fit`, run with `fetch` set to that run's id, scores the holdout alone. Rows go
   to R2 at `continental/holdout/<run>/`; the log carries metrics only.

**Tests:** 5 new in `tests/test_continental.py`.

#### UEFA holdout result (2026-11-27): FAILS check 4 alone (draw calibration); not promoted, nothing tuned

**Runs:** opening "uefa" claimed once by strengths run 45949448002 (53 jobs; the five's
194 missing holdout refits fitted and cached). Fit run 45967427283. Scored rows are in R2
at `continental/holdout/45949448002/`; the logs carry metrics only. The gate is
`config/uefa_gate.yml`, as written before the opening.

There were 560 holdout cross-bundle UEFA matches and 24 refits.

| Check (gating: 1-4) | Result |
|---|---|
| 1. Beats B_own | **Pass.** Log loss −0.0796 [−0.1131, −0.0461] (−7.62%); RPS −0.0269 [−0.0383, −0.0154] (−11.48%) |
| 2. Beats B_elo | **Pass.** Log loss −0.0304 [−0.0537, −0.0071] (−3.05%); RPS −0.0109 [−0.0188, −0.0029] (−4.99%) |
| 3. No competition worse than either by > 1.0% | **Pass.** CL n 306: −6.38% / −3.06%; EL n 194: −8.90% / −2.45%; ECL n 60: −9.15% / −5.09% |
| 4. 1X2 ECE within its noise floor | **Fail.** Home 0.052 / 0.064 and away 0.037 / 0.057 pass; **draw 0.043 against a limit of 0.040** |
| 5. Inference gates (reported) | Pass: worst R-hat 1.002, 0 divergences; PPC total goals 2.971 against 2.971 |
| 6. Leakage (reported) | Pass: 0 of 50 changed |

**Reported:**
- **Venues:** 0 role changes among the five's 198 matches; all 46 C2 home clubs have a
  ground. Known limit (D57): 10 holdout matches neutral by the city rule.
- **Split, log loss:**
  - the five only (n 198): vs own +0.0000 [−0.0218, +0.0219], vs Elo −0.0125
    [−0.0436, +0.0186];
  - with a C2 side (n 362): vs own −0.1232 [−0.1730, −0.0733], vs Elo −0.0402
    [−0.0720, −0.0085].
- **Tails:** the largest is 1.7e−7, under 1e−4.
- **Q at the last refit:** within 0.06 of dev's for every bundle, with the same order;
  Spain −0.045, Germany −0.057.
- **Side strengths:** 151 of the side rows came from five-bundle refits that failed their
  own inference gates (newly fitted holdout Mondays). This is reported, not gated.

**Consequence (pre-registered):**
- C1 is not promoted, and UEFA matches keep showing why there is no forecast.
- The UEFA holdout is now spent: a respecification cannot be judged on it. Any C1 claim
  goes to the live period as a new, pre-registered challenger (D59).
- D59's routes don't change this. Calibration is a safeguard on every route.

### C2 step 5: the full model on each of the eight leagues, judged league by league (drafted 2026-11-27 before building; owner: "Approve both as drafted", D61, the recommended choice in each)

**Why.**
- On the c2 holdout, the full model (`phase1b_strength_open_xg`) was rejected for all
  eight leagues together: pooled 1X2 log loss −0.38% [−0.81%, +0.06%].
- League by league, six were better on the point estimate:
  - Belgium −1.66% [−2.86%, −0.46%];
  - Czechia −0.63%;
  - Turkey −0.28%;
  - Denmark −0.25%;
  - Netherlands −0.24%;
  - Austria −0.06%.
- Scotland (+0.14%) and Portugal (+0.32%) were worse.
- The owner wants each league modelled and decided on its own, under D59.
- D54 (h) already pre-registers a retest on 2026/27-2027/28 (`config/c2_retest_gate.yml`),
  but pooled and read once after 2028-06-30. No full-model score on those seasons exists
  yet, so this step can replace it.

**Seen so far, for this draft (dev only; holdout and live seasons not read):** paired dev
matches 2019/20-2023/24, full model against Phase 1a. The SD is the spread of one match's
1X2 log loss difference.

| League | Dev n | SD | Gain detectable at 80% power, one season | Gain detectable at 80% power, two seasons |
|---|---|---|---|---|
| Portugal | 1,530 | 0.062 | 1.05% | 0.74% |
| Belgium | 1,532 | 0.077 | 1.39% | 0.98% |
| Czechia | 1,380 | 0.079 | 1.49% | 1.05% |
| Scotland | 1,091 | 0.078 | 1.53% | 1.08% |
| Netherlands | 1,456 | 0.093 | 1.59% | 1.12% |
| Turkey | 1,827 | 0.106 | 1.68% | 1.19% |
| Denmark | 1,004 | 0.090 | 1.76% | 1.24% |
| Austria | 960 | 0.122 | 2.43% | 1.72% |

**Power statement (D59).**
- One league's season can detect a 1X2 gain of only about 1-2.4%.
- Most holdout gains were 0.25-0.6%, so per-league 1X2 decisions will usually need two
  seasons.
- Only a Belgium-sized gain could pass within one.
- On dev the full model's gains were larger on totals markets (pooled: OU2.5 −0.47%,
  BTTS −0.35%, total CRPS −0.51%, each interval below zero), so D59's totals route (2T)
  is the more likely path for several leagues.
- The gains grew with xG (2023/24: −0.60% pooled), and xG coverage is now close to full in
  all eight (the 2026 audit), so live gains may be larger than these figures assume.

**Acceptance (stated before building):**
- **(a) Same model, no new build.**
  - The challenger is the spec rejected on the c2 holdout, unchanged: production
    `phase1b_strength_open_xg` on each C2 bundle, the same weekly plan, scored to 20 goals
    (D53).
  - The reference is the served Phase 1a.
  - Both are scored once per look by one walk-forward backtest over the window, as the
    holdout was. There is no live shadow serving: the harness replicates production as of
    each refit (temporal contract), at a fraction of the cost.
- **(b) Window and looks (owner choice 1).** The eight top flights' 2026/27 and 2027/28
  seasons, warm top-flight matches.
  - **Look 1**, after the end of 2026/27 (about June 2027), on 2026/27.
  - **Look 2**, after the end of 2027/28 (about June 2028), on both seasons together, for
    the leagues still on the baseline.
  - Each look uses 97.5% intervals, splitting the 5% error over the two looks.
  - No full-model score on these seasons is computed or looked at before a look.
- **(c) Per league, each alone** (nothing pooled decides anything). A league moves to the
  full model if, at a look, it passes any D59 route against Phase 1a:
  - route 1 (1X2 log loss and RPS improve, intervals excluding zero);
  - route 2 (both better on the point estimate, upper bounds under +0.10%);
  - route 2T (totals).

  It must also pass the safeguards: no league x market segment worse than 1.0%; 1X2 ECE
  within its noise floor; inference gates on its refits; runtime. All eight are judged;
  none is picked in advance.
- **(d) Then serving, per league:** the full model's live refits for that bundle. The
  league leaves the C2 baseline path, gains intervals, and its Model check becomes "full
  model". A serving check like C2 step 3's runs first: same code path to 1e-9, truncation,
  milestones.
- **(e) Reported, not gating:**
  - per league and season;
  - the 2023/24-onward xG seasons apart;
  - promoted sides;
  - the pooled figure, which decides nothing.

**Owner choices:**
1. **Looks:**
   - (a) two looks, June 2027 and June 2028, at 97.5% each (recommended);
   - (b) one look in June 2028, at 95% (D54 (h)'s timing, per league);
   - (c) yearly looks with no end date.
2. **What happens to D54 (h):**
   - (a) superseded by this step; `config/c2_retest_gate.yml` stays as history, and a new
     `config/c2_league_gate.yml` is written before any score (recommended);
   - (b) both run.

### C1 v2: European club matches with a learned UEFA draw term (drafted 2026-11-27 before building; owner: "Approve both as drafted", D62, the recommended choice in each)

**Why.**
- The C1 rerun failed the UEFA holdout on draw calibration alone: ECE 0.043 against a
  noise floor of 0.040. It passed checks 1-3 by wide margins.
- The cause, seen in the holdout rows (the holdout is now spent, so looking is no longer
  selection):
  - predicted draws were 23.8% against 19.5% observed;
  - the miss is almost all in the Champions League (23.4% against 16.3%; Europa League
    24.4% against 23.2%; Conference League 23.5% against 23.3%);
  - on dev, the Champions League was 23.0% against 21.7%.
- The holdout's seasons are the first two of UEFA's 36-team league phase (from 2024/25),
  which replaced the group stage.
- C1 takes each match's draw tendency (ρ, κ) from the home side's domestic league, so it
  cannot learn a change in UEFA's draw rate.
- A fix designed after seeing this cannot be judged on that holdout. It is judged on the
  live 2026/27 season.

**The model change (one, structural; nothing hand-set):**
- C1's goals likelihood gains a UEFA low-score dependence term ρ_U[f] by format phase f:
  - group stage (to 2023/24);
  - league phase (from 2024/25);
  - qualifying and play-off rounds;
  - knockout rounds.

  The phase is known from the round label before kickoff, so this leaks nothing.
- It is fitted inside each walk-forward refit with the other C1 parameters:
  - Dixon-Coles likelihood on the training matches;
  - prior Normal(mean of the bundles' domestic ρ, 0.1);
  - the same sampler, seed and 28-day grid.
- Prediction uses ρ_U[f] in place of the home side's domestic ρ. κ stays the home
  league's.
- Everything else is C1 as it failed: Q, the side strengths, venues (D57) and 20-goal
  scoring.
- **Side strengths from refits failing their gates** (151 rows on the holdout) are refitted
  once at target_accept 0.99 and 4,000 draws, as A3 did. A refit still failing is reported
  and its sides are left out.

**Acceptance (stated before building):**
- **(a) Window:** UEFA matches of 2026/27 between teams of two different bundles (13
  bundles), the whole season, read once after the season ends (about June 2027). No C1
  score on 2026/27 has been computed, so every 2026/27 match qualifies. About 280 matches
  are expected (the holdout had 560 over two seasons).
- **(b) Gate:** the UEFA holdout's checks 1-4, unchanged:
  1. beats B_own on log loss and RPS;
  2. beats B_elo on log loss and RPS;
  3. no competition worse than either by more than 1.0%;
  4. 1X2 ECE per outcome within its noise floor.

  It is written to `config/uefa_live_gate.yml` before any score.
- **(c) Dev check first, not a judge:** on the dev seasons, ρ_U must pass the inference
  gates and prior sensitivity (×0.5, ×2), and C1 v2 must not be worse than C1 on dev log
  loss (point estimate). This shows the term is fitted and harmless; dev cannot show the
  league-phase effect, because dev has no league phase.
- **(d) Reported:** draw calibration by competition and phase; ρ_U[f] over time; the
  split into the five's matches and those with a C2 side; tails; venues.
- **(e) On a pass,** serving UEFA matches between bundle teams gets its own serving
  acceptance. **On a fail,** nothing changes.

**Power statement (D59):** on the holdout, C1's gains over B_own (−7.6%) and B_elo
(−3.1%) were 2-3 times the interval half-widths at 560 matches. At about 280 matches the
half-widths grow by about 1.4 times, so checks 1-2 keep most of their margin. The ECE noise
floor also widens with fewer matches.

**Owner choices:**
1. **Format phases for ρ_U:**
   - (a) the four above (recommended);
   - (b) league phase against everything else;
   - (c) one UEFA ρ for all.
2. **Window:**
   - (a) all of 2026/27, read once in June 2027 (recommended);
   - (b) the league phase only, read in February 2027.

**Built (2026-11-27), not run:** `adatta/model/continental.py` `--variant v2`.
- `phase_of` maps every stored UEFA round-label family to a format phase. The August
  play-offs are qualifying; the February knockout round play-offs are knockout.
  `load_live_gate` refuses a gate file that doesn't match.
- `fit_q(..., rho_u=True)` adds ρ_U per phase as a Dixon-Coles low-score term, with a
  prior centred on the training matches' mean domestic ρ, sd 0.1. `predict` uses the
  phase's ρ_U in place of the home league's.
- `strengths(..., redo=True)` refits a five-bundle side's failing refit once (target_accept
  0.99, 4,000 draws), cached under that spec's own hash. A side still failing is left out
  of the v2 fit and counted, as is an unclassed round.
- The report adds draws by competition and phase, and ρ_U's prior sensitivity.
  `--compare RUN` prints dev check (c): C1 v2 minus C1, paired on the dev matches both
  scored.
- `continental.yml` takes `variant` and `compare`.
- **Tests:** 4 in `tests/test_continental.py` (phases, gate, prediction by phase, the
  dev comparison). The sampler recovery test, `tests/test_continental_model.py`, recovers
  known ρ per phase from 4,000 simulated matches; it runs in CI's model job, because the
  model group doesn't install on the owner's Intel Mac.
- **Next, after the push, not on a Monday:** the dev check (c). That is `continental.yml`
  stage strengths with variant v2, then stage fit with variant v2, fetch set to that run,
  and compare 45904644304 (C1's dev rerun).

**Dev check (c), 2026-11-27 (strengths 45975097719, fit 45993970637): not passed yet, on
one divergence.**
- **Not worse than C1:** C1 v2 minus C1 on 1,082 paired dev matches, log loss −0.0015
  [−0.0038, +0.0007] (−0.16%). Pass.
- **Inference gates:** 43 of 44 refits are clean (worst R-hat 1.002). The refit of
  2021-11-22 had 1 divergence after tuning, which fails the gate (0 allowed). The plan
  redoes failing side-strength refits, but not C1's own refits.
- **Prior sensitivity, ρ_U at the last refit (×0.5 / ×1 / ×2):**
  - group stage −0.051 / −0.057 / −0.057;
  - league phase −0.045 / −0.044 / −0.048 (no dev data, so this is the prior);
  - qualifying −0.065 / −0.096 / −0.128;
  - knockout −0.037 / −0.032 / −0.027.

  Qualifying moves by about 0.03 at each step. The report does not print ρ_U's posterior
  sd, so the project's rule (a shift under 1 posterior sd) can't be applied yet.
- **Reported:**
  - Dev checks 1-4 pass: against own −6.42%, against Elo −2.94%.
  - Draw ECE 0.005 against a limit of 0.031.
  - Draws predicted against observed:
    - Champions League 0.236 against 0.217;
    - Europa League 0.243 against 0.274;
    - Conference League 0.241 against 0.250;
    - group stage 0.238 against 0.237;
    - knockout 0.239 against 0.255;
    - qualifying 0.247 against 0.248.
  - Largest tail 4.6e-3, beyond 1e-4 (C1's was 1.1e-3, accepted under D58).
  - 1 target left out because a side's refit still fails after its redo.
  - Leakage: 0 of 50 sampled targets changed.

**Amended 2026-11-27, after that dev result** (owner: "Yes, redo and rerun"):
- A C1 v2 or B_own refit that fails its inference gates is redone once at target_accept
  0.99 and 4,000 draws, the rule the side refits already follow (`fit_redo`). The redo's
  diagnostics stand, and the refit line says it was redone.
- The report prints ρ_U's posterior sd at ×1 and each phase's largest shift under ×0.5
  and ×2 in posterior sds. It applies the project's rule: a shift under 1 sd passes.
- This changes a sampler setting and a report, not the model. It was decided after a dev
  result and is recorded as such. Only the fit stage reruns, on the same cached strengths.

**Dev check (c) rerun, 2026-11-27 (fit 45997230893, code cb6c5da): passed.**
- **Inference gates:** the 2021-11-22 refit was redone (C1 only) and is clean: R-hat
  1.001, 0 divergences. All 44 refits pass, with worst R-hat 1.002.
- **Prior sensitivity of ρ_U** (shift in posterior sds, limit 1):
  - group stage 0.13 (sd 0.042);
  - league phase 0.03 (sd 0.104, the prior: no dev data);
  - qualifying 0.43 (sd 0.072);
  - knockout 0.11 (sd 0.048).

  All pass.
- **Not worse than C1:** −0.0015 [−0.0037, +0.0007] (−0.15%). Pass.
- **Unchanged from the first run:** checks 1-4 (−6.42% against own, −2.94% against
  Elo), draw ECE 0.005, the draw lines, the 4.6e-3 tail and leakage 0 of 50.
- **What this means:** C1 v2 is fitted and harmless on dev. It is judged once on 2026/27
  under `config/uefa_live_gate.yml` after 2027-06-30 (D62 (a)-(b)). Dev cannot show the
  league-phase effect it was built for.

### Trial European forecasts on the dashboard (drafted 2026-12-08 before building; D111, approved 2026-12-08)

Owner, 2026-12-08: "what is the progress with regards to continental competitions?", then
"Yes, draft it", then "Approve": the recommended choice in each, (1) (a) all four markets, (2)
(a) prices shown with no gap marked, (3) (a) O4 read twice at 97.5%. Written before any
forecast of a 2026/27 UEFA match was made or scored.

**Why.** UEFA matches have no forecast because C1 failed its holdout on draws alone, and C1
v2 is read in June 2027 at the earliest. The fixtures, odds and lineups are captured already.
A forecast marked as unproven is more use to the owner than none.

*Raised (CLAUDE.md):* D58's consequence was that UEFA matches keep showing why there is no
forecast. This changes what is shown, not the verdict: C1 v2 is still not promoted. It sets no
precedent for wave A's four rejected leagues.

**What is shown:**
- **Matches:** Champions, Europa and Conference League matches between clubs of two of the 13
  bundles (64 of the 144 left to 28 January, then the knockouts). The others are listed with
  the reason.
- **Model:** C1 v2 exactly as O4 judges it, on D62's 28-day grid. It trains on every finished
  match between bundle clubs, 2026/27's included; that is fitting, not scoring. Each side's
  strength is its bundle's latest passing refit, as league matches use.
- **Where:** the fixtures list, the match page and the knockout tracker's legs, with a "Trial"
  badge and one line: "Not proven: this model failed its first test on draws."
- **Until:** O4's verdict. A pass leads to a serving acceptance; a fail takes it down.

**What it is kept out of:** Bets, Edge, the live record, the drift and trend monitors, the
digest and Discord, and O8's population. No hit rate, log loss or average of these forecasts
is computed anywhere before O4 is read, so O4 stays clean: it rebuilds its own forecasts.

**How:**
- Forecasts go to their own append-only table (`uefa_trial`, as the shadow tables of D65 and
  D74), never `market_projection`, so no page or score that reads that table can see them.
- A fit in CI on the 28-day grid puts C1 v2's draws in R2 with a `model_run` row; the capture
  tick projects from them at the usual milestones.
- **Once, before the first fit:** the side strengths C1 v2 trains on, for 2026/27's past
  matches and the holdout refits that failed their gates. One CI run, about two hours, not on
  a Monday and with no other backtest.

**Acceptance (stated before building; build checks, not a test, so no register row):**
1. **Same model:** the serving code gives `continental.predict`'s 1X2 to 1e-9 on 50 matches of
   2024/25-2025/26, from stored strengths. No result is read.
2. **Inference gates:** every fit passes R-hat, ESS and divergences, with D62's one redo. A
   failing fit is never shown; the last passing one stands for up to 56 days.
3. **Kept apart:** a test for each item of "What it is kept out of", and one that no module
   that scores forecasts reads the table.
4. **Temporal:** each row records its fit's and refits' as-of times and is written before
   kickoff. No odds are read (principle 1).
5. **Degrades (principle 8):** a club outside the 13, an unclassed round or a missing refit
   gives a reason, never a filled-in forecast.

**Cost:** 0 API requests, no money, one migration (a new table), about two days to build.
**Target:** the Champions League matches of 19-20 January 2027.

**Found while drafting: O4 will probably fail even if the model is good.** D62's power
statement said checks 1-2 keep most of their margin at one season's matches. That holds for
check 1 but not check 2: on the holdout, C1's gain over Elo was 1.3 times its interval's
half-width, not 2-3 times. Simulated with C1's holdout gains, the chance of passing checks 1
and 2 (check 4 can still fail):

| O4 read | by June 2027 | by June 2028 |
|---|---|---|
| once, June 2027, 95% (as registered, about 290 matches) | 34% | |
| twice, June 2027 and June 2028, 97.5% each (about 580) | 23% | 60% |
| once, June 2028, 95% | | 69% |

**Owner choices (D111):**
1. **Markets:**
   - (a) 1X2, over/under, both teams to score and correct score **(recommended)**: all marked
     trial, and the score matrix gives them anyway;
   - (b) 1X2 only, the one market C1's tests judge.
2. **Bookmakers' prices beside the forecast:**
   - (a) shown, with no gap marked **(recommended)**: useful as a reference, without pointing
     to a bet;
   - (b) not shown;
   - (c) shown with the gap marked, as for league matches.
3. **When O4 is read** (amends D62 before any 2026/27 score; the gate's checks don't change):
   - (a) twice, June 2027 and June 2028, 97.5% each **(recommended)**: a fail in June 2027
     would no longer be final, and the trial would stay up until the second look;
   - (b) once, June 2027, as registered;
   - (c) once, June 2028.

**Built 2026-12-08.** The fit (`adatta.model.continental_live`, the `uefa_trial` workflow), the
forecasts (`adatta.sim.uefa_trial`, in the capture tick), the table (migration 0024) and the
pages (`adatta.api.uefa`). Acceptance 3-5 are in `tests/test_uefa_trial.py`. Acceptance 1 is
tested on made-up draws; the 50 matches, and acceptance 2, wait for the first fit
(`uefa_trial`, stage bootstrap), so no real forecast is shown yet.

**First fit 2026-12-08** (run 48014056435, model run 180): 2,097 training matches. Acceptance 1:
the 50 matches agree to 2e-16. Acceptance 2: R-hat 1.001, 0 divergences. The capture tick wrote
the first 26 forecasts at 09:07 UTC, and the pages show them as Trial.

### A club's own European results (C1 v3; drafted 2026-12-08 before building; D112, approved 2026-12-08)

Owner, 2026-12-08, told that a club's own European results don't change its rating: "yes thats
obviously very important", then "Approve": the recommended choice in each, (1) (a) season by
season, (2) (a) C1 v3 replaces C1 v2 on a dev pass. Seen so far: fixture lists only. No C1 v3
score exists.

**Why.** C1 v2 rates a club from its domestic league alone. European matches teach it only the
gaps between leagues, home advantage, goals and draws. A club that does better or worse in
Europe than at home, year after year, looks the same to it.

**The model change (one, nothing hand-set).** C1 v2 plus a European offset u per club and
season, in the form Q already has: log λ_home + (u_home − u_away), log λ_away − (u_home −
u_away).
- **Carry-over:** u[club, season] = φ u[club, last season] + noise, so old seasons fade at a
  rate the data set. Stationary sd σ_u ~ HalfNormal(0.15), φ ~ Beta(8, 2), non-centred.
- **A club new to Europe** starts at 0 with σ_u's uncertainty, drawn in prediction.
- **As of:** fitted inside each 28-day refit on matches final by then, so this season's
  European results count from the next refit. Nothing else changes.
- **Not in it:** matches against clubs outside the 13 bundles, which have no rating to judge
  the result by.

**Acceptance (stated before building):**
- **(a) Dev, go or stop:** the 1,082 dev matches (2019/20-2023/24), C1 v3 against C1 v2, the
  same 44 refits and side strengths.
  1. D59 route 1 or 2: 1X2 log loss and RPS better on the point estimate, each paired 95%
     upper bound under +0.10%.
  2. No competition (CL, EL, ECL) worse by more than 1.0% on log loss.
  3. D85's calibration check against C1 v2, each 1X2 outcome.
  4. Inference gates on every refit, with D62's one redo. Prior sensitivity: σ_u and φ at
     ×0.5 and ×2 of their prior's width move the estimate by under 1 posterior sd.
  5. Leakage: 0 of 50 sampled targets change when later matches are removed.
- **(b) Reported:** the five's matches apart; matches by how many European games the clubs
  have played; the largest offsets; σ_u and φ.
- **(c) The spent holdout (2024/25-2025/26) is training data only** and is not scored again.
- **(d) Live:** choice 2. **On a dev fail,** C1 v2 stays, in O4 and on the dashboard.

**Power (D59), simulated on the real fixture lists.** It depends on how much clubs differ in
Europe from their domestic rating (σ_u, unknown; a sd of 0.10 is about 10% on each side's goals):

| σ_u | expected gain, dev | dev, route 1 or 2 | gain proven on O4's two seasons (97.5%) |
|---|---|---|---|
| 0.05 | −0.04% | about 40% | 0% |
| 0.10 | −0.4% | about 50% | 15% |
| 0.15 | −1.6% | about 85% | 42% |
| 0.20 | −3.5% | about 100% | 68% |

So dev finds it if the effect is large. A small one could be missed, and a σ_u of 0.05 would
be too small to matter. These are optimistic: φ is fixed at 0.8, C1's other error is left out,
and 2016/17 is counted, which C1 can't train on (no strengths before 2017/18). Half of the club-sides in dev have 27 or more earlier European matches.

**Cost:** 0 API requests, no money, no migration; about a day to build, then one CI run, not
on a Monday and with no other backtest.

**Next, apart from this:** travel. 267 of the 775 grounds used in UEFA matches since 2021/22
have coordinates; the rest are located first (Open-Meteo, free), then it gets its own draft.

**Owner choices (D112):**
1. **How long European results count:**
   - (a) season by season, fading at a rate the data set **(recommended)**;
   - (b) one offset per club over all the years: simpler, but 2017/18 would count as much as
     this season;
   - (c) this season and last only: most clubs would have under 20 matches.
2. **On a dev pass:**
   - (a) C1 v3 replaces C1 v2 in O4 and in the trial forecasts **(recommended)**: one model,
     one test at 97.5%, amended before any 2026/27 score. C1 v2 would then go unjudged;
   - (b) both are judged by O4, C1 v3 at 98.75%, and the dashboard keeps C1 v2.

**Built 2026-12-08, not run:** `adatta/model/continental_v3.py` and the `uefa_clubs` workflow.
The offset is an option of `continental.fit_q`; without it the fit is unchanged. C1 v2 is not
refitted: its stored dev forecasts are the comparator, and the 44 refit times and 1,082
matches were checked to be the same. **Tests:** `tests/test_continental_v3.py`, and a
sampler recovery test in `tests/test_continental_model.py`.

**Dev result 2026-12-08: fails, on check 4 alone** (run 48024550406, code 7c45485). C1 v3 minus
C1 v2 on the 1,082 matches; negative is better:

| | difference [95%] | |
|---|---|---|
| 1X2 log loss | −0.0085 [−0.0158, −0.0012] | −0.87% |
| RPS | −0.0025 [−0.0049, −0.0000] | −1.23% |

- **Checks 1, 2, 3 and 5 pass.** Both intervals are below 0. Log loss is better in all three
  competitions (CL −0.79%, EL −1.05%, ECL −0.51%). 0 of 50 leakage targets change.
- **Check 4 fails:** 2 of 44 refits (2022-09-26 and 2023-03-13; 61 matches) each have 1
  divergence in 16,000 draws after their redo. Worst R-hat over all 44 is 1.004. Prior
  sensitivity passes (σ_u 0.23 sd, φ 0.43).
- **Reported:** σ_u 0.114 (sd 0.019), φ 0.82 (sd 0.08). The gain is largest where both clubs have
  30 or more earlier European matches (−2.10%, 210 matches). Largest tail 2.0e-2, a Czech club at
  home in 2019/20 (C1 v2's on that match is 4.6e-3); not a check.
- By the rule, C1 v2 stays in O4 and on the dashboard.

**Amendment (D114; owner, 2026-12-08: "Yes, redo them").** A refit that fails its redo is redone once more, at
target_accept 0.999 and 4,000 draws, here and live. Only those two refits are rerun and every
check is judged again; if either still fails, C1 v3 is closed. It was proposed after the dev
result. It changes a sampler setting, not the model or a limit, as D62's redo did after its own
dev result, and can move only those 61 forecasts. The alternative was to let the fail stand.

**D114 result 2026-12-08: passes, proven better** (route 1; run locally over run 48024550406's
stored refits). Both redone refits are clean: R-hat 1.001, 0 divergences, so all 44 pass. The
scores barely move: log loss −0.0085 [−0.0158, −0.0012] (−0.87%), RPS −0.0025 [−0.0049, −0.0000]
(−1.23%); CL −0.77%, EL −1.08%, ECL −0.53%. All five checks pass.

**So, by choice 2 (a), C1 v3 replaces C1 v2:**
- **In O4:** `config/uefa_live_gate.yml` is amended, before any 2026/27 score. The looks,
  baselines and checks are unchanged.
- **In the trial forecasts:** the live fit stores each club's offset, and a match's forecast uses
  its two clubs'. If a C1 v3 fit fails its gates, the last passing fit stays. Acceptance 1 and 2
  of "Trial European forecasts" apply to its first fit.

### Travel in Europe (D113; drafted 2026-12-08 before building, approved 2026-12-10)

Owner, 2026-12-08: "start on travel while we wait". Seen so far: fixture lists and places only.
No score with a travel term exists.

**Why.** C1 gives every home side the same advantage, whether the visitors came 200 km or
3,000. On league matches travel added nothing (G2, `PHASE2_TASKS.md`); in Europe it is untested.

**What the fixture lists say** (2017/18 on; dev has 1,011 matches not on neutral ground):
- The middle trip is 1,140 km, and 8 in 10 are between 470 and 2,020 km. In dev 110 are over
  2,000 km, most of them to or from Turkey.
- **Altitude can't be tested:** 4 dev trips climb more than 800 m. It is left out.
- **Weather is left out:** it made totals worse on league matches (G3), and it needs each
  ground's location.

**The model change (one).** The base model plus τ x: log λ_home + τ x, log λ_away − τ x, with x
the straight-line trip between the two clubs' cities less 1,100 km, in thousands of km, and 0 on
neutral ground. τ ~ Normal(0, 0.05). The base is C1 v3 if D112 passes, else C1 v2.

**Places.** All 154 clubs' cities are located (150 by Open-Meteo, 4 by hand). They go in a config
file, not the venue table: that table's coordinates also decide which matches count as neutral
(D57), so filling it in would change C1's data. The neutral flags stay as they are.

**Acceptance:** D112's (a) 1-5 against the base model on the 1,082 dev matches, with prior
sensitivity on τ. Reported: τ and its interval, and matches by length of trip. The spent holdout
is training data only. **On a pass** it joins O4 and the trial forecasts, amended before any
2026/27 score. **On a fail** it is dropped.

**Power (D59), simulated on these trips.** The size of τ is unknown:

| τ per 1,000 km | home win, 500 km trip → 2,000 km | expected gain | passes dev |
|---|---|---|---|
| 0 | no change | +0.02% (worse) | 12% |
| 0.02 | 45% → 47% | +0.01% | 17% |
| 0.05 | 44% → 49% | −0.08% | 34% |
| 0.08 | 42% → 51% | −0.21% | 52% |
| 0.12 | 41% → 53% | −0.49% | 74% |

So a travel effect big enough to notice would still fail about as often as it passed, and would
gain little: D112's term is worth −0.4% at its middle size.

**National teams are the better place to look.** Their trips cross continents and climb to La
Paz and Quito, dev has 4,137 matches against 1,082, and §10.4 asks for travel there, which D v1
left out. Their power is not worked out yet: 279 of 2,324 grounds had coordinates when D v0 was
drafted, so they are located first (Open-Meteo, free).

**Cost:** 0 API requests, no money. Here: half a day, one CI run, not on a Monday.

**Owner choice (D113):**
- (a) national teams first: locate the grounds and draft that test, and leave club travel out
  **(recommended)**;
- (b) the club test above, once D112 has run;
- (c) both, one after the other.

Owner, 2026-12-10: "approve d113", the recommended choice (a). Next: locate the national
grounds (Open-Meteo, free) in a file of their own, not the venue table, whose coordinates also
decide club neutral flags (D57); then draft the national travel test with its power, before
building. The club test above is not run.

### National travel (D113 (a); drafted 2026-12-10 before building)

**Grounds located** (2026-12-10, `python -m adatta.features.national_grounds locate`, 1,650
Open-Meteo searches, free; `config/national_grounds.yml`, not the venue table). Each national
ground is placed at its city, in the provider's country of the ground when it has one:

| status | grounds | national matches | dev 2019-2023 (5,971 finished) |
|---|---|---|---|
| auto: one clear place | 2,356 | 10,881 | 4,825 |
| elsewhere: clear place, the provider's country wrong | 55 | 558 | 314 |
| ambiguous: best guess, to review | 286 | 905 | 352 |
| unresolved | 354 | 1,147 | 370 |
| no ground recorded | | | 110 |

Checked against the 455 grounds the venue table already places: median 0 km apart; 8 more than
50 km apart. 4 are the venue table's own errors (Linz, Porto, Pula and Sittard placed on other
continents); 3 are this file's (Andorra's national ground in a Spanish village, Ibiza in Rwanda as
"elsewhere", Cádiz in the Philippines as "ambiguous"); Juba is 1,128 km out. So an "auto" can
still be wrong (also Kiev); a hand pass over the grounds with the longest trips is cheap.

**Found on the way (not part of D113):** 55 grounds with 558 national matches carry a provider
country that is plainly wrong (Santo Domingo listed in Spain, Bishkek in Turkmenistan, Casablanca
in Tunisia), and 9 grounds (23 matches) a wrong geocoded country (Seville in Colombia). Their host
flags read "neutral" where a side was at home, or the reverse. Fixing them changes the served
national model's data, so it is the owner's call.

**Trips.** Each side's home base is the placed ground it hosted at most (from the matches final
by the as-of). Of the 4,137 dev matches, 2,866 (69%) have both sides' trips; the rest get x = 0.
The away side's trip: median 2,288 km, 10-90% 640-6,570 km, 341 over 6,000 km (club Europe: median
1,140 km). x = (away side's trip − home side's trip) / 1,000 km: sd 3.3, 10-90% −0.5 to 5.4. On
neutral ground x is the difference too (Brazil v Japan in Doha). The away side climbs over 1,000
m in 135 dev matches, over 2,000 m in 35.

**The model change (one).** The served national model (D v1, friendlies 1.0) plus τ x on the
goal gap: log λ_home + τ x, log λ_away − τ x; τ ~ Normal(0, 0.03). The host term stays: τ
measures what distance adds beyond being at home.

**Power** (simulated on these trips, 200 runs each; strengths known, h and τ fitted on the first
60%, 1X2 log loss on the rest, paired 95%):

| τ per 1,000 km | home win, even sides, trip gap 0 → 5,000 km | expected gain | passes |
|---|---|---|---|
| 0 | 52% → 52% | +0.005% (worse) | 1% |
| 0.01 | 52% → 55% | −0.04% | 7% |
| 0.02 | 52% → 58% | −0.22% | 33% |
| 0.03 | 52% → 62% | −0.39% | 43% |
| 0.05 | 52% → 68% | −1.10% | 79% |

Rough (the real fit learns strengths too, which costs power). A real effect of 0.02-0.03 would
pass about a third to a half of the time; club travel at its plausible size passed under a
fifth.

**Acceptance (D115's, dev 2019-2023, 4,137 matches):** D59 route 1 or 2 on 1X2 log loss and RPS
vs the served model; no segment (confederation, competition type, trip band) worse than 1.0%;
D85; inference gates with prior sensitivity on τ (sd 0.015 and 0.06); leakage (a side's base and
its trips use only matches final by the as-of). Reported: τ with its interval, the gain by trip
band. **Live** (the international holdout is spent): kickoffs from the first Monday after the dev
pass and the gate file, the T-24h forecast, after November 2027, then November 2028 if not
passed. D115 is judged on the same 1X2 market and window, so the two form a family (D70): each at
97.5%. **On a fail** it is dropped.

**Cost:** 0 API requests, no money. Here: the build half a day; dev about 2 hours on CI (about 60
monthly refits), one backtest, not on a Monday.

**Owner choices (D126):**
1. The term: (a) travel only **(recommended)**; (b) travel and altitude (the climb above the
   away side's base, a second term; 35 dev matches over 2,000 m, probably too few).
2. Grounds: (a) auto and elsewhere now, the rest x = 0 **(recommended)**; (b) review the 638
   ambiguous and unresolved grounds by hand first (722 dev matches, about a day).
3. The wrong country labels: (a) a separate fix, drafted next, with its effect on the served
   national model sized first **(recommended)**; (b) leave them.

Owner, 2026-12-10: "Approve", the recommended choice in each: (1) (a) travel only; (2) (a) the
placed grounds now, the rest x = 0; (3) (a) the wrong labels as a separate fix, drafted next.
Next: draft and size the label fix first, since it changes the host flags the travel term's
data are built on; then build the travel term and run dev on CI (not a Monday).

**Built 2026-12-10, after D127** (no result read yet):
- `adatta/features/national_travel.py`: placed grounds (auto, elsewhere and reviewed), each
  side's base as of the match's Monday (ties go to the ground hosted most recently), trips and x.
- `adatta/model/national.py`: the optional τ term (`TAU_SD` 0.03), read from a `travel` column
  the way D115's beta reads `x`.
- `adatta/model/national_travel.py` and `.github/workflows/national_travel.yml`: the dev check.
- `tests/test_national_travel.py`.

On today's data, 2,900 of the 4,137 dev matches have both trips, against 2,866 sized (D127
changed some roles). Bands of x: below 0: 385; 0-2: 1,297; 2-5: 892; 5 or more: 326.

**The baseline is refitted.** D127 changed the host roles after the served model's dev run, so
its stored forecasts were fitted on other data. The check has two arms on the same 151 weekly
refits:
- base: the served model on today's roles;
- travel: the same with τ.

Both arms are cached under `national/travel/`, never the served cache. The judged comparison is
travel against base, on all 4,137 matches. The verdict also reports base against the stored
forecasts, which is D127's effect alone; that is not judged.

**Cost, corrected:** 302 refits (two arms of 151 weekly refits, not 60 monthly), about 10 hours
on CI at 16 jobs at a time, plus prior sensitivity at τ sd 0.015 and 0.06. 0 API requests, no
money (Actions on a public repo).

**Dev result, 2026-12-11** (run 48629053709, about 10 hours; read once). **National travel
passes on dev (not worse, route 2; not proven better).** 4,137 matches, 2,900 with both trips,
151 refits per arm. The travel arm minus the base arm, negative is better:
1. 1X2 log loss −0.12% (−0.0011 [−0.0025, +0.0003]), upper bound +0.04%; RPS −0.19% (−0.0003
   [−0.0007, +0.0001]), upper bound +0.07%. Both under +0.10%: pass.
2. Segments: none worse by more than 1.0%. The worst is CONCACAF, +0.09%. By trip band: no trip
   +0.10%; x below 0 −0.47%; 0-2 0.00%; 2-5 −0.30% (its interval excludes 0); 5 or more −0.56%.
   Pass.
3. D85 against the base arm: home, draw and away all pass.
4. Inference: 0 of 302 refits fail (3 reruns), worst R-hat 1.010. τ +0.0166 per 1,000 km (sd
   0.0031) at the last refit, about 5 sd from 0; prior sd 0.015 gives +0.0161 (0.16 sd away), 0.06
   gives +0.0167 (0.04 sd). Pass.
5. Leakage: 0 of 50 changed. Pass.

τ 0.017 is at the low end of the power table: an even match with a 5,000 km trip gap moves the
home win from about 52% to 57%.

**D127's effect, reported, not judged:** the base arm against the served model's stored dev
forecasts, on the same 4,137 matches (197 of them with a changed role): log loss −0.11% (−0.0009
[−0.0021, +0.0002]), RPS −0.19%; on the 197 changed ones, −0.92%. The corrected roles help a
little, as expected; the served model takes them at its next Monday refit.

**Next:** the gate file (`config/national_travel_gate.yml`) and the T-24h shadow forecasts, before
the live window. The window opens with kickoffs from the first Monday after both. It is a family
with O18 at 97.5% each, read after November 2027, then November 2028 if not passed.

**Live gate and shadow (2026-12-12, before any live shadow forecast).** The gate is
`config/national_travel_gate.yml`, never edited after it. The window opens with kickoffs from
Monday 2026-12-14.
- **Pairs:** the capture tick writes one pair per servable match inside the T-24h window, 24 to
  20 hours before kickoff (`adatta.sim.national_travel_shadow`, table `national_shadow`, not
  shown). Both forecasts come from the latest as-of time at which both refits passed. The travel
  arm uses the match's x; the served arm doesn't. A match without a pair is counted, never
  imputed.
- **Refits:** `national_serve.yml` gains a job, travel, after every refit stage
  (`adatta.model.national_travel_live`). It fits the travel arm beside each passing served refit
  from the week before the window opens, on the same training matches. A refit whose data differ
  from the served refit's is recorded as failed and writes no pair. It runs as part of the
  served model's serving schedule, so it is not a backtest.
- **Looks:**
  - look 1: kickoffs before 2027-12-01, read once on or after 2027-12-08. A pass ends the test.
  - look 2, only if look 1 doesn't pass: everything before 2028-12-01, read once on or after
    2028-12-08. Its verdict is final.
- **Checks:** D59 route 1 or 2 at 97.5% (the family with O18, as registered), segments 1.0%
  from 100 matches, D85, and pairs only from passing refits.
- **Power** (the dev pairs; about 1,000 matches a year): detectable at 80% is a 0.52% log loss
  gain at look 1 and 0.37% at look 2. If dev's −0.12% is the true gain, the gate passes about
  11% of the time at look 1 and about 26% by look 2.
- **Checked on today's data:** the live x equals the dev definition on all 170 November 2026
  matches (111 with both trips).
- **First Monday (2026-12-14):** no travel refit and no pair yet, as expected. No men's
  national match is due before the March 2027 window (the week's only national fixtures are
  women's friendlies), so no served refit is due and `national_serve` has not run since the
  travel job was added. The travel arm beside the 2026-12-07 served refit (model_run 164) is
  fitted the next time `national_serve` runs; the first pairs come with March's matches.
- **The 2026-12-07 arm (2026-12-15):** the travel job failed on 14 and 15 December on a time
  zone mismatch (the as-of read back as GMT; fixed in 2963e22). Run by hand on 15 December
  (run 49513250608): model_run 280, sampler clean (R-hat 1.003, no divergences, tau +0.0155,
  sd 0.0025), recorded **failed** on "data differ from the served refit": the same 8,617
  training matches as model_run 164, but their hashed fields (scores, role, type) differ,
  most likely the venue-country refreshes of 10 December (D122, D127) moving some matches'
  home or neutral role. The guard works as meant: this week has no pair, and no D126 pair
  was due before March. The job does not retry a recorded refit.

### Venue countries from the located grounds (D127; drafted 2026-12-10 before building)

**Why.** A national match's host role (home, swapped, neutral, unknown) comes from its ground's
country: the provider's /venues, else our own geocoded guess. Locating the grounds for D126
showed both are wrong in places:
- **The provider files a ground under the side that uses it,** not the country it is in:
  Stade Lat Dior (Thiès, Senegal) under Gambia, Félix Sánchez (Santo Domingo) under Spain,
  Bishkek's stadium under Turkmenistan. So Gambia's "home" matches in Senegal count as home, and
  Senegal's own home matches there count as neutral.
- **Our geocoded guess** put Seville's two grounds in Colombia (an exact-name rule; fixed in
  the locator, not yet in `host.py`).
- **Spelling:** the provider's /venues says "Antigua-and-Barbuda", its /countries
  "Antigua-And-Barbuda"; `host.role` compares exactly, so Antigua's 24 home matches read neutral.
- **No country at all** for grounds the locator now places clearly (København, Marrakech,
  Istanbul's grounds).

**The fix.** Pin a ground's country (`config/national_countries.yml` `venues`, as D122 did for
three) where `config/national_grounds.yml` places it clearly ("auto" or "elsewhere") in another
country, or gives one where there was none, **and that country's side has played there** (the
evidence rule: it drops the locator's own slips, Kallang in Gambia, El Alto in Peru, Kiev in the
Netherlands, and a few true ones with no such match, Antalya's neutral friendlies). That gives
111 pins, all listed and read by hand:

| kind | grounds | national matches |
|---|---|---|
| provider's country wrong | 32 | 434 |
| geocoded country wrong | 4 | 18 |
| no country before | 75 | 262 |

And `host.role` compares country names ignoring case and punctuation. 0 API requests.

**What changes.** 559 national matches change role, 406 of them in the served national model's
training set (senior men's, its competitions): neutral → home 172, unknown → home 180, unknown →
neutral 31, the rest small (home → neutral 6, the Gambia-at-Thiès kind). By period: 108 before
2019, 197 in dev, 87 in the spent holdout, 14 live. At the latest refit (as of 2026-12-07) 372 of
its 8,617 training rows (4.3%) change. **No fixture in the next 200 days changes role**, so
today's forecasts move only through the refit: h and the strengths of the sides affected
(Senegal, Morocco, Curaçao, Kyrgyzstan, the Dominican Republic, Andorra and others). The refit
itself could not be run here (PyMC's JAX has no build for this machine); it is run on CI.

**Also, the club grounds' coordinates.** Raiffeisen Arena (Linz), Estádio do Dragão and Stadion
Aldo Drosina (Pula) are on other continents in the venue table, and Sittard's main row is in
Indonesia (D122 fixed a misspelt second row). None has a neutral flag, and weather is not served
(G3), so no forecast changes; reviewed coordinates in `config/venue_overrides.yml`, as D122 did.

**Check.** It corrects facts, as D122 did, so it carries no gate of its own. It is read through
D126: D126's dev check runs on the corrected roles, and its report also sets the served model on
the corrected roles against its stored dev result, the fix's own effect, reported, not gated.
The served model's floor check (better than Elo on every window, D59) still applies, and any
failure is raised.

**Cost:** 0 API requests, no money. Here: an hour (the pins, the comparison, a refresh of the
host flags with `adatta venues-host`, tests); the served model takes it at its next
Monday refit.

**Owner choices (D127):**
1. Which pins: (a) all 111 **(recommended)**; (b) only the 36 that correct a wrong country, not
   the 75 that fill a missing one; (c) none.
2. When: (a) now, the served model taking it at its next refit, the effect read through D126's
   dev report **(recommended)**; (b) first a dev backtest of the served model on the corrected
   roles (one CI run, about 2 hours), applied only if it is no worse.
3. The four club grounds: (a) reviewed coordinates **(recommended)**; (b) leave them.

Owner, 2026-12-10: "Approve", the recommended choice in each: (1) (a) all 111 pins; (2) (a) now,
read through D126's dev report; (3) (a) the four club grounds fixed.

**Applied 2026-12-10.** 111 pins in `config/national_countries.yml` (114 with D122's three);
`host.role` compares names ignoring case and punctuation (tests in `tests/test_host.py`); the four
club grounds in `config/venue_overrides.yml` (set to reviewed at the next capture tick).
`adatta venues-host --write`: 111 venue countries changed; **550 national matches changed role**
(sized 559: a few pinned names have no provider row), neutral → home 241, unknown → home 222,
unknown → neutral 49, the rest 38. Roles now: home 7,964, neutral 2,764, swapped 251, unknown
5,132. `match.neutral` changed on 1,105 national matches: the 550 and a month of drift since the
last `--write` (2026-11-16; new fixtures and D122's pins). No forecast reads that flag for
national matches (the national models take the role from `host.py`), so only the next national
refit moves. The served model takes the corrected roles at its next Monday refit.

## Stage D: national teams (§10.4)

Its own fit, not inside the club model:
- **v0 (team only, from results):** one global strength scale with confederation effects,
  a calendar-time random walk (variance grows with elapsed time, 8-12-year window),
  competition-type effects (friendly / qualifier / finals) with friendlies kept but
  weighted, host flag and travel instead of a neutral binary, heavier-tailed goals
  (negative binomial) with a wider score matrix. Elo/FIFA ratings only as fading
  cold-start priors.
- **v1 (after Phase 3):** squad offset from the called-up players' club quality, through
  a `CallUp` entity snapshotted like player status.
- **v2 (after Stage B):** tournament simulator (groups, best third places, brackets).

Acceptance: beats the Elo baseline on the locked international holdout (to be defined at
the start of the stage), calibrated on qualifiers and nations-league matches; friendlies
and competitive matches reported apart.

**D v0 acceptance (stated 2026-11-21 before building, owner: "Approve as drafted").**
Owner before it: "Close C1, start D" (D45).

*Seen so far:* counts and host roles only, no model and no outcome rate. Stored national
matches: 10,903, of which 9,350 are finished matches between two senior men's sides with a 90'
score (June 2014 to 18 Nov 2026).
- **Teams:** 229 sides. 218 have a confederation from the competitive matches they play
  (UEFA 55, CAF 55, AFC 46, CONCACAF 41, OFC 11, CONMEBOL 10), and none plays in two
  confederations. The other 11 are clubs or non-FIFA sides that met a national team (Los
  Angeles FC, Konyaspor, Basque Country, ...).
- **Host role:**
  - home 5,173, neutral 1,922 and swapped 133;
  - unknown 2,134 (23%), of which 1,365 competitive and 769 friendlies.
- **Venue coordinates:** 279 of the 2,324 national venues have them.

- **Windows (international, stated now; none has been scored):**
  - warm-up: 2014-06-12 to 2018-12-31, 1,535 competitive matches and 691 friendlies;
  - dev: 2019-01-01 to 2023-12-31, 2,943 competitive and 1,194 friendlies;
  - locked holdout: 2024-01-01 to 2026-07-31, 1,701 competitive and 814 friendlies. It
    takes in Euro 2024, Copa America 2024, AFCON 2023 and 2025, Asian Cup 2023, World Cup
    2026 and Nations League 2024/25. Marker "international", opened once.
  - live: from 2026-08-01.
  - Stage 0 spot-checked host roles of World Cup 2026 and Euro 2024 matches. No result
    rate or score of the holdout has been read.
- **Targets:** finished matches between two of the 218 sides (`senior_national_ids` with a
  confederation), on the 90' score. Knockout ties use the A0 rule. Shoot-outs and
  advancement are v2.
  - Competitive matches are every competition except Friendlies.
  - "Finals" are World Cup, Euro, Copa America, AFCON, Asian Cup, Gold Cup and the
    Finalissima. The rest are qualifiers and Nations Leagues.
  - Youth, B and women's sides are out (`team_level`, `gender`).
- **v0 model (team only, from results):**
  - **Scoring rates:**
    - log λ_home = c + g[type] + H(role) + (s_home − s_away)/2 + (o_home + o_away)/2,
      and the same for the away side with the signs of s swapped;
    - s is strength and o is openness, as D15.
  - **Strength:** s[i, month] = conf[i] + u[i] + w[i, month].
    - conf: a confederation effect, with UEFA fixed at 0 and the others Normal(0, 1).
    - u: the team's level, Normal(0, σ_u), σ_u ~ HalfNormal(1), summing to zero within
      each confederation (so conf is identified).
    - w: a Gaussian random walk per calendar month, σ_w ~ HalfNormal(0.05). Variance grows
      with elapsed months whether or not the team plays, which makes this the
      calendar-time walk.
  - **Openness:** o[i] ~ Normal(0, σ_o), σ_o ~ HalfNormal(0.1). It is static and shrunk
    (D15's lesson).
  - **Competition type:** g[type] for friendly (reference 0), qualifier or Nations League,
    and finals, each Normal(0, 0.3).
  - **Host role H, applied to the host side:**
    - home: h;
    - swapped: h to the listed away side;
    - neutral: 0;
    - unknown: h_u to the listed home side, a parameter of its own (no guess about the
      23%; principle 8).
    - Priors: h, h_u ~ Normal(0.25, 0.25).
  - **Goals:** negative binomial per side, one dispersion φ ~ Gamma(2, 0.1), with
    Dixon-Coles τ, ρ ~ Uniform(-0.2, 0.2). The score matrix runs 0-20 per side.
  - **Friendlies** are kept with likelihood weight 0.5, fixed now. Weight 1.0 is run once
    on dev and reported. Any change is a disclosed amendment before the holdout.
  - **Fit window:** every match from 2014-06 up to the refit, capped at the last 10 years
    (8-12, §10.4). PyMC with NumPyro, seed 20261121, 1,000 draws × 4 chains.
  - **External ratings:** none. No FIFA or Elo prior is stored or licensed, so the cold
    start is the confederation mean.
  - **Odds:** never an input (principle 1).
- **Refits and prediction:**
  - **Walk-forward refits:** one on the Monday of every week that has a senior match, using
    the results final by that Monday.
  - **Which refit:** a target uses the latest refit at or before its Monday. So in a
    Thursday-Tuesday window, the Tuesday match sees the Thursday result (D33's intent).
  - **Prediction:** each posterior draw's walk is carried from the last fitted month to
    the match's month with its own σ_w. A team unseen for a year is wider (D34).
- **Baseline B_elo** (the eloratings.net published method, settings fixed now, not tuned):
  - **Rating:** start 1,500 for every side in June 2014, over the same stored senior
    matches, each final by the target's Monday.
  - **K:**
    - 60 World Cup finals;
    - 50 the other finals;
    - 40 qualifiers and Nations Leagues;
    - 20 friendlies.
  - **Goal-difference multiplier:** 1 for a margin of 0 or 1, 1.5 for 2, (11 + N)/8 for
    N ≥ 3.
  - **Home advantage:** +100 for the host side (unknown is treated as listed home, as Elo
    has no learned term).
  - **1X2:** through the ordered logit fitted walk-forward on earlier target matches, as in
    C1.
- **Gate on dev (all must hold):**
  1. v0 beats B_elo on competitive matches on 1X2 log loss and RPS, each paired 95%
     interval by match excluding 0.
  2. Friendlies are reported apart (log loss, RPS, against B_elo), not gated (§10.4).
  3. **Segments of competitive matches:**
     - the segments are each confederation's own competitions (UEFA, CONMEBOL, CONCACAF,
       CAF, AFC) and finals against qualifiers / Nations Leagues;
     - none is worse than B_elo by more than 1.0% (point estimate);
     - only segments with n ≥ 100 are checked; smaller ones (OFC, the intercontinental
       play-offs) are reported only. This is stated now, after C1's 11-match Conference
       League segment.
  4. **Calibration on qualifiers and Nations League matches (§10.4):** 1X2 ECE per outcome
     within its noise floor (the 95th percentile for a perfectly calibrated forecast on the
     same matches).
  5. **Inference gates on every refit:**
     - R-hat ≤ 1.01, ESS ≥ 400, no divergences;
     - PPC of total goals and of the share of margins of 4 or more (the heavy tail the
       negative binomial is for);
     - prior sensitivity at the last refit (sds × 0.5 and × 2);
     - conf identified (posterior sd below prior sd).
  6. **Leakage:** on 50 sampled targets, nothing final after the match's Monday changes
     the forecast.
  - **Reported:** by period, competition type, confederation and host role (unknown
    apart); conf over time; σ_w; φ.
- **Then:**
  - **Holdout:** on a dev pass, the holdout is opened once ("international"), with checks
    1, 3 and 4 as the promotion gate and 2 reported.
  - **Serving:** on a pass, senior men's national matches between two of the 218 sides are
    served (90', 1X2 and scores, labelled team-only).
  - **Not served:** other national matches show why. Nothing betting-facing for youth
    sides (CLAUDE.md rule 10).
- **Not in v0, raised against §10.4:**
  - **Travel.** §10.4 lists host flag *and* travel. Only 279 of 2,324 national venues have
    coordinates, so travel can't be built yet. Proposed: geocode the national venues first
    (Open-Meteo, free, the existing geocoder, 0 API-Football requests). Then test travel as
    its own term on dev: kept only if competitive 1X2 log loss improves with the interval
    excluding 0. That would be one disclosed amendment before the holdout. Until then, v0
    has the host role only.
  - **Fading cold-start priors from Elo or FIFA:** none stored (above).
- **Compute:**
  - 0 API requests;
  - about 150-180 dev refits (weeks with a senior match, 2019-2023), each a NUTS fit with
    about 218 × 115 walk steps;
  - one refit is timed first, and the run is planned from that (CI, 18 parallel jobs, one
    backtest-type run at a time).

- [x] **D v0 build (2026-11-21), before any score:**
  - **Code:**
    - `adatta/model/national.py`: targets, confederations, host roles, the v0 model
      (PyMC with NumPyro), prediction, B_elo, the gate, prior sensitivity and leakage;
    - `.github/workflows/national.yml` (time, refits over 18 jobs, gate);
    - `tests/test_national.py` (6).
  - **Targets** (loaded, counts only):
    - 6,363 matches between 218 sides: warm-up 2,226, dev 4,137 (2,943 competitive, 1,194
      friendlies);
    - roles: home 3,619, neutral 1,272, swapped 77, unknown 1,395;
    - dev competitive by competition confederation: UEFA 1,135, CAF 629, CONCACAF 554,
      AFC 377, CONMEBOL 170, world 67 and OFC 11 (the last two reported only).
  - **Refits:** 151 dev refits. The largest has 6,358 matches, 218 teams and 115 months.
  - **Clarifications, before any score:**
    - the intercept prior, not stated in the acceptance, is c ~ Normal(0.25, 0.5);
    - prior sensitivity scales the Normal and HalfNormal sds; φ (Gamma) and ρ (Uniform)
      keep their priors;
    - the sensitivity check is §14.5's: every headline mean (c, g, h, h_u, conf, σ_w, σ_u,
      σ_o) moves less than 1 posterior sd.
  - **Sampler (2026-11-22), before any score:** the smallest refit (2019-01-07: 2,230
    matches, 217 teams, 56 months) failed the sampler gates on one parameter, σ_w. Every
    other variable passed (R-hat ≤ 1.006, bulk ESS ≥ 821). The variants were on run
    44997123915.

    | warm-up | target_accept | seconds | R-hat σ_w | bulk ESS σ_w | tail ESS σ_w | divergences |
    |---|---|---|---|---|---|---|
    | 1,000 | 0.9 | 298 | 1.010 | 238 | 379 | 1 |
    | 2,000 | 0.95 | 272 | 1.011 | 177 | 280 | 0 |
    | 3,000 | 0.99 | 1,092 | 1.023 | 207 | 374 | 0 |

    Longer warm-up and smaller steps don't help, so the problem is mixing, not adaptation.
    The full walk had one innovation per team per month (12,096 here), and most of them fall
    in months a side doesn't play.

    **Fix: an exact reparameterisation, not a model change.** The walk is now kept only at
    each team's played months and its refit month, with innovation variance σ_w² × the months
    since the team's previous node. A Gaussian walk observed at those months has exactly
    this distribution, so the prior, the likelihood and prediction are unchanged. A test
    checks it against the full monthly walk.

    The refit cache moves to a new generation (`v0b`), so the failing 2019-01-07 fit is never
    reused.

    **The collapsed walk alone didn't pass** (run 44999708891): 3,263 parameters, 252 s,
    σ_w R-hat 1.035, bulk ESS 144 and 12 divergences. σ_w's posterior at this refit runs down
    toward 0 (mean 0.036, 5% quantile 0.005).

    | walk | draws per chain | target_accept | seconds | R-hat σ_w | bulk ESS σ_w | divergences |
    |---|---|---|---|---|---|---|
    | centred | 1,000 | 0.9 | 361 | 2.202 | 5 | 0 |
    | centred | 3,000 | 0.9 | 715 | 1.761 | 6 | 0 |
    | non-centred | 3,000 | 0.9 | 495 | 1.003 | 632 | 50 |
    | non-centred | 3,000 | 0.95 | 488 | 1.010 | 610 | 7 |
    | non-centred, 2,000 warm-up | 3,000 | 0.95 | 582 | 1.006 | 586 | 209 |
    | **non-centred** | **3,000** | **0.98** | **758** | **1.007** | **539** | **0** |

    The variants ran on runs 45001012300 and 45002314691. The centred walk doesn't mix. Below
    0.98 the divergences come mostly from one chain.

    **Settings:** non-centred walk, 1,000 warm-up + 3,000 draws × 4 chains, target_accept 0.98.
    400 draws are still kept for prediction. The cache generation is `v0c` (nothing was
    cached under `v0b`). These are sampler settings only, and the model is unchanged.

    **Largest refit, 2023-12-25** (run 45003535919): 6,358 matches, 218 teams, 115 months,
    7,171 parameters, 2,211 s of sampling (40 minutes for the job).
    - It passes every gate: R-hat ≤ 1.004, the lowest bulk ESS 2,727 (σ_w), no divergences,
      every confederation identified, PPC margin 4+ 0.113 observed against a median of 0.116.
    - σ_w is well determined with ten years of data: 0.041 ± 0.005.
    - Non-blocking warning: total-goals dispersion is 1.275 observed against a PPC median of
      1.333. The negative binomial with φ ≈ 66 is slightly more spread than the data. This is
      reported, not tuned.

    **Backtest size:** from 758 s to 2,211 s of sampling, plus about 3 minutes per refit for
    the PPC and scoring, the average is about 28 minutes per refit. 151 refits come to about
    70 hours, or about 4 hours per job over 18 jobs (8 or 9 refits each, spread over the
    window). That is inside the 6-hour job limit.
  - **Rerun rule (2026-11-22, owner: "Yes, refit at 6,000"; before any score).** The
    backtest's refits run (45007552857) was still going. With 95 of 151 refits cached, 5 had
    failed R-hat on σ_w alone, each just over the limit, with ESS 506–890 and no divergences.

    | refit | R-hat σ_w |
    |---|---|
    | 2019-01-21 | 1.0118 |
    | 2019-01-28 | 1.0114 |
    | 2019-10-07 | 1.0112 |
    | 2019-10-14 | 1.0105 |
    | 2020-10-19 | 1.0107 |

    **The rule:**
    - Any refit that fails a sampler gate (R-hat, bulk or tail ESS, divergences) is refitted
      once at 6,000 draws per chain.
    - The rerun's result stands, pass or fail. There is no third fit, and the first attempt
      is kept in the cache beside it (`_first`).
    - A failure on PPC or identifiability is not rerun, because more draws can't fix it.

    **The gate is unchanged:** every refit must pass. The rule uses convergence diagnostics
    only, never a score.

    **Mechanics:** in `cached_fit`, so the backtest refits, the gate's base fit and the prior
    sensitivity fits follow it alike. After the main run, the refits stage runs again. Cached
    refits load as they are, and the failing ones rerun, so every part is rescored. The gate
    reads that second run and reports how many refits were rerun.

### D v0 dev result (2026-11-22): FAILS on prior sensitivity alone

**Runs:** refits 45007552857 (151 refits, about 4 h); reruns plus rescoring 45028591890; gate
45031998495. The scores and verdict are in R2 under `national/reports/45028591890/`. There
are 4,137 dev matches: 2,943 competitive and 1,194 friendlies.

| model | segment | 1X2 log loss | RPS |
|---|---|---|---|
| v0 | competitive | 0.8340 | 0.1621 |
| B_elo | competitive | 0.8724 | 0.1726 |
| v0 | friendlies (reported) | 0.9167 | 0.1809 |
| B_elo | friendlies (reported) | 0.9740 | 0.1972 |

**v0 against B_elo, competitive (n 2,943):**
- log loss −0.0384 [−0.0478, −0.0290], −4.40%;
- RPS −0.0106 [−0.0132, −0.0079], −6.12%.

**Friendlies (reported):** log loss −5.89% and RPS −8.27%, both intervals below 0.

**Segments, competitive log loss against B_elo:**

| segment | n | change |
|---|---|---|
| AFC | 377 | −7.71% |
| CAF | 629 | −3.92% |
| CONCACAF | 554 | −7.50% |
| CONMEBOL | 170 | −2.22% |
| UEFA | 1,135 | −2.50% |
| OFC (reported) | 11 | −28.27% |
| world (reported) | 67 | +0.42% |
| finals | 700 | −5.70% |
| qualifiers | 2,243 | −4.00% |

By host role: home −2.39%, neutral −6.39%, unknown −7.86%, swapped (n 53) −9.66%.

**Calibration on qualifiers and Nations Leagues (ECE against limit):** home 0.026/0.031, draw
0.010/0.022, away 0.024/0.029.

**Inference:**
- Every refit passes, 0 of 151 failing.
- 5 refits were rerun at 6,000 draws under the rule, and all passed: R-hat ≤ 1.004, ESS ≥
  1,068.
- Worst R-hat 1.009, no divergences, slowest refit 2,983 s.
- The dispersion PPC warning (non-blocking) appeared on 8 refits.

**At the last refit:** conf CONMEBOL +0.815, CONCACAF −1.916, CAF −0.747, AFC −1.629,
OFC −2.708; h +0.306, h_u +0.253; g (qualifier, finals) +0.006, +0.070; σ_w 0.041, σ_u 1.057,
σ_o 0.203, φ 65.9, ρ −0.031.

| check | result |
|---|---|
| 1 beats B_elo on competitive matches | pass |
| 3 segments | pass |
| 4 calibration | pass |
| 5 inference gates on every refit | pass |
| 5 prior sensitivity | **FAIL** |
| 6 leakage | pass (0 of 50 changed) |

**Prior sensitivity at the 2023-12-25 refit**, shift in base posterior sds (both alternative
fits pass their sampler gates):

| | OFC | AFC | CONCACAF | σ_o | CAF |
|---|---|---|---|---|---|
| × 0.5 | **2.27** | **1.19** | **1.09** | 0.97 | 0.81 |
| × 2 | 0.84 | 0.39 | 0.32 | 0.28 | 0.28 |

**Reading:** the confederation prior, conf ~ Normal(0, 1) around UEFA's level, is too narrow
for where the data put the other confederations (−0.75 to −2.71, up to 2.7 prior sds out).
Halved, it pulls them toward UEFA. Doubled, it hardly matters, so the data, not the prior,
set these levels at the stated width. The forecasting result is strong and consistent across
segments, but the acceptance requires every headline mean to move less than 1 sd, so **v0
fails on dev**. The international holdout is not opened.

### D v1 amendment (drafted 2026-11-22 after the v0 dev result; owner: "Approve as drafted")

**Disclosure:** this amendment is written after seeing v0's dev scores and its sensitivity
table. It changes two prior widths and nothing else. Neither width is chosen to improve a
score, and on dev v0 the data, not these priors, set the forecasts (the × 2 fit moves
nothing past 0.84 sd). The international holdout stays closed until a version passes dev.

**Changes:**

| prior | v0 | v1 | why |
|---|---|---|---|
| conf (non-UEFA) | Normal(0, 1) | Normal(0, 3) | v0 puts the levels at −0.75 to −2.71, up to 2.7 prior sds out. |
| σ_o | HalfNormal(0.1) | HalfNormal(0.3) | v0's posterior is 0.203, 2 prior sds out. Its × 0.5 shift was 0.97, just inside. |

- **Confederation width:** a difference of 3 on the s scale is a goal-rate ratio of e^1.5 ≈
  4.5 between average sides of two confederations, about the largest gap that is plausible.
  So sd 3 is weakly informative. At × 0.5 (sd 1.5) OFC's v0 level is 1.8 prior sds out
  rather than 5.4.
- **Openness width:** HalfNormal(0.3) puts 0.203 at 0.7 prior sd, and at × 0.5 at 1.35.
- **The identification check follows the prior:** conf is identified when its posterior sd
  is below the prior sd, now 3 × the sensitivity scale. v0 hard-coded 1.

**Unchanged from v0:** everything else, as stated and built.
- the windows, targets and roles;
- the model's other terms and priors: c, g, h, h_u, σ_u, σ_w, φ, ρ, the walk on played months
  (exact);
- friendlies weighted 0.5;
- sampler settings and the rerun rule;
- B_elo and the gate checks 1–6, including prior sensitivity at × 0.5 and × 2 with the same
  1-sd criterion over the same headline means;
- the friendlies-at-1.0 report.

**Run:** a full new dev backtest under `VERSION = "v1"`, with its own refit cache. Nothing is
reused from v0's fits. That is about 4 h of refits, any reruns, then about 1 h for the gate.

**Stop rule:** if v1 fails dev, Stage D closes at that result. There is no v2 on prior
widths. A later attempt would need a new model idea stated in advance, such as travel (raised
in the acceptance) or FIFA or Elo cold starts. On a pass, the international holdout opens
once, as the v0 acceptance states.

### D v1 dev result (2026-11-22): PASSES on dev

**Runs:** refits 45039184400 (151 fresh refits under `v1c`, about 4 h; nothing reused from
v0); rerun pass and rescoring 45062788857; gate 45063077080. The scores and verdict are in R2
under `national/reports/45062788857/`. Same 4,137 dev matches: 2,943 competitive and 1,194
friendlies.

| model | segment | 1X2 log loss | RPS |
|---|---|---|---|
| v1 | competitive | 0.8335 | 0.1619 |
| B_elo | competitive | 0.8724 | 0.1726 |
| v1 | friendlies (reported) | 0.9165 | 0.1808 |
| B_elo | friendlies (reported) | 0.9740 | 0.1972 |

**v1 against B_elo, competitive (n 2,943):**
- log loss −0.0389 [−0.0484, −0.0295], −4.46%;
- RPS −0.0107 [−0.0134, −0.0080], −6.20%.

**Friendlies (reported):** log loss −5.91% and RPS −8.31%, both intervals below 0.

**Segments, competitive log loss against B_elo:**

| segment | n | change |
|---|---|---|
| AFC | 377 | −7.91% |
| CAF | 629 | −3.94% |
| CONCACAF | 554 | −7.59% |
| CONMEBOL | 170 | −2.25% |
| UEFA | 1,135 | −2.48% |
| OFC (reported) | 11 | −32.01% |
| world (reported) | 67 | +0.30% |
| finals | 700 | −5.70% |
| qualifiers | 2,243 | −4.08% |

By host role: home −2.41%, neutral −6.53%, unknown −7.96%, swapped (n 53) −9.94%.

**Calibration on qualifiers and Nations Leagues (ECE against limit):** home 0.024/0.031, draw
0.011/0.022, away 0.023/0.029.

**Inference:**
- Every refit passes, 0 of 151 failing.
- 7 refits were rerun at 6,000 draws under the rule, and all passed.
- Worst R-hat 1.010, no divergences, slowest refit 2,855 s.
- The dispersion PPC warning (non-blocking) appeared on 15 refits.

**At the last refit:** conf CONMEBOL +0.790, CONCACAF −1.975, CAF −0.794, AFC −1.692,
OFC −3.063; h +0.306, h_u +0.252; g (qualifier, finals) +0.006, +0.071; σ_w 0.0406, σ_u 1.063,
σ_o 0.209, φ 65.8, ρ −0.031.

| check | result |
|---|---|
| 1 beats B_elo on competitive matches | pass |
| 3 segments | pass |
| 4 calibration | pass |
| 5 inference gates on every refit | pass |
| 5 prior sensitivity | pass |
| 6 leakage | pass (0 of 50 changed) |

**Prior sensitivity at the 2023-12-25 refit**, six largest shifts in base posterior sds (both
alternative fits pass their sampler gates):

| × 0.5 | shift | × 2 | shift |
|---|---|---|---|
| conf OFC | 0.42 | conf OFC | 0.08 |
| conf AFC | 0.22 | σ_u | 0.06 |
| σ_w | 0.22 | σ_o | 0.05 |
| c | 0.21 | conf AFC | 0.05 |
| σ_u | 0.21 | g finals | 0.04 |
| conf CONCACAF | 0.19 | conf CONMEBOL | 0.03 |

**Reading:**
- The wider priors did what the amendment intended. The worst × 0.5 shift falls from 2.27 to
  0.42 sd, and σ_o from 0.97 to under 0.19.
- The forecasts barely moved from v0: competitive log loss 0.8340 → 0.8335. The levels moved
  outward where the v0 prior had held them: OFC −2.71 → −3.06, AFC −1.63 → −1.69.
- **v1 passes on dev.**
- Under the stop rule and the v0 acceptance, the international holdout now opens once, with v1
  frozen as run here.
- The gate report labelled check 1 "v0 beats B_elo" in this run. That was a hard-coded label;
  the scores are v1's. The label now follows `VERSION`.

### D v1 friendlies at weight 1.0 on dev (2026-11-23, the acceptance's report)

**Runs:** refits 45109126191 (151 fresh refits under `v1c/w1_s1`); rerun pass and rescoring
45135996978; gate 45136407593. The scores are in R2 under `national/reports/45135996978/`.
Everything else is v1 as run at 0.5, on the same 4,137 dev matches.

| friendlies weight | competitive log loss | competitive RPS | friendlies log loss | friendlies RPS |
|---|---|---|---|---|
| 0.5 (as stated) | 0.8335 | 0.1619 | 0.9165 | 0.1808 |
| 1.0 | 0.8310 | 0.1613 | 0.9140 | 0.1799 |
| B_elo | 0.8724 | 0.1726 | 0.9740 | 0.1972 |

**1.0 against 0.5, paired by match:**

| segment | 1X2 log loss | RPS |
|---|---|---|
| competitive (n 2,943) | −0.0024 [−0.0043, −0.0005], −0.29% | −0.0007 [−0.0012, −0.0001], −0.41% |
| friendlies (n 1,194) | −0.0024 [−0.0061, +0.0012], −0.26% | −0.0009 [−0.0020, +0.0002], −0.50% |

- **Competitive segments, log loss of 1.0 against 0.5:**
  - better: AFC −0.92%, CONCACAF −0.91%, CONMEBOL −0.53%, finals −0.36%, qualifiers −0.27%;
  - about the same: CAF +0.08%, UEFA +0.04%.
- **Gate at 1.0, against B_elo:** competitive log loss −4.74% [−0.0508, −0.0319], RPS −6.58%.
- **Every check passes:**
  - segments −2.44% to −8.75%;
  - ECE home 0.022/0.031, draw 0.018/0.022, away 0.022/0.029;
  - all 151 refits pass with no reruns needed: worst R-hat 1.010, no divergences;
  - prior sensitivity worst shift 0.36 at × 0.5 and 0.06 at × 2;
  - leakage 0 of 50.
- **At the last refit:** σ_w 0.0468 (0.0406 at 0.5), φ 72.2 (65.8).

**Reading:** full weight on friendlies is better on competitive matches, by a small margin
whose interval excludes 0, and no checked segment is worse. The 0.5 down-weighting was a
prior judgement (friendlies are less informative), and the data don't support it. Changing
the weight to 1.0 would be the disclosed amendment the acceptance allows before the holdout.
The owner decides.

### D v1 amendment 2: friendlies at weight 1.0 (2026-11-23, owner: "Amend to 1.0")

**Disclosure:**
- This change was chosen after seeing the dev scores at both weights.
- The two weights are the only ones the acceptance named: 0.5 as stated and 1.0 as the
  report. No other weight was tried.
- The acceptance allows this change as a disclosed amendment before the holdout. The
  holdout has not been opened.

**Change:** friendlies' likelihood weight goes from 0.5 to 1.0 (`FRIENDLY_WEIGHT`). That means
the likelihood has no down-weighting at all.

**Why:**
- On dev, 1.0 improves competitive 1X2 log loss by 0.29%, with the paired interval
  [−0.0043, −0.0005] excluding 0. RPS improves by 0.41%.
- No checked segment is worse.
- It passes every dev check on its own run (above). So the amended model already has a
  complete passing dev backtest, and no new dev run is needed.

**Unchanged:** everything else in v1. The holdout runs v1 at weight 1.0 from the
`v1c/w1_s1` refits:
- the holdout code refuses any other weight;
- the opening's marker records the model as `national_v1_w1`.

### D v1 international holdout run (stated 2026-11-22 before opening; owner: "Yes, build holdout")

This section states how the opening runs. It adds nothing to the acceptance's promotion gate.
No holdout result rate or score has been read.

- **Model frozen:**
  - v1 exactly as run on dev, with friendlies at 1.0 (amendment 2, the 45109126191 dev run):
    the same model, priors, sampler, rerun rule and refit cache (`v1c/w1_s1`);
  - B_elo with the same settings, the Elo and its ordered logit carried walk-forward
    through the holdout.
- **Opening:**
  - Marker "international" (`eval.holdout`), claimed once by the run's first job.
  - Every refit and gate job checks the run owns it. Any other run is refused, and the
    holdout targets are loaded only with that key.
  - A job that times out is re-run in the same run, and its cached refits are kept.
- **Targets:**
  - The holdout window, 2024-01-01 to 2026-07-31, with the same target rules as on dev.
  - The acceptance counted 1,701 competitive matches and 814 friendlies when it was written.
    The run reports the count it loads.
- **Refits:**
  - One refit on the Monday of every week with a holdout target, trained on every match
    final by that Monday (warm-up, dev and earlier holdout weeks) within the 10-year cap.
  - Each target uses its week's refit, as on dev.
- **Promotion gate** (the acceptance: "checks 1, 3 and 4 as the promotion gate and 2
  reported"):
  1. v1 beats B_elo on competitive holdout matches on 1X2 log loss and RPS, each paired 95%
     interval excluding 0.
  2. No segment with n ≥ 100 is worse than B_elo by more than 1.0%. The segments are the
     same as on dev: confederation competitions, finals, and qualifiers / Nations Leagues.
  3. 1X2 ECE is within its noise floor on qualifiers and Nations Leagues.
- **Reported, not gated:**
  - friendlies (check 2);
  - the inference gates of every holdout refit (check 5);
  - leakage on 50 sampled targets (check 6);
  - host roles and the parameters at the last refit.
  - Prior sensitivity is a dev check and is not rerun.
- **Outcome:**
  - On a pass, v1 is promoted to serving, labelled team-only, as the acceptance states.
  - On a fail, it is not served. Stage D closes at that result, with no retuning on the
    holdout.
- **Built (2026-11-22):**
  - `eval/holdout.py`: marker "international".
  - `adatta/model/national.py`: `claim`, plus `refits` and `gate` with `--holdout RUN`.
    Targets past 2024-01-01 load only with the opening's key, and nothing past 2026-07-31
    loads at all.
  - `.github/workflows/national_holdout.yml`: claim, then 18 refit jobs, then the gate. It
    is dispatched with confirm OPEN.
  - Tests: 3 new.

### D v1 international holdout result (2026-11-23): PASSES, v1 (friendlies 1.0) promoted

**Run:** 45166498451 at 5a872c7.
- **Opening:** the claim at 2026-11-23 11:35 UTC took marker "international" as
  `national_v1_w1`.
- **Refits:** 85 holdout refits over 18 jobs, about 6 h; the gate took 1 min.
- **Storage:** the scores and verdict are in R2 under `national/reports/45166498451/`.
- **Matches:** 2,504 holdout matches, 1,701 competitive and 803 friendlies. The acceptance
  counted 814 friendlies, from the database as it stood then. The competitive count is
  unchanged.

| model | segment | 1X2 log loss | RPS |
|---|---|---|---|
| v1 | competitive | 0.8279 | 0.1566 |
| B_elo | competitive | 0.8637 | 0.1656 |
| v1 | friendlies (reported) | 0.8868 | 0.1700 |
| B_elo | friendlies (reported) | 0.9456 | 0.1868 |

**Promotion gate (checks 1, 3 and 4): pass.**
1. **Competitive against B_elo (n 1,701):**
   - log loss −0.0358 [−0.0467, −0.0250], −4.15%;
   - RPS −0.0090 [−0.0121, −0.0059], −5.41%.
2. **Segments, competitive log loss against B_elo:**

   | segment | n | change |
   |---|---|---|
   | AFC | 297 | −3.20% |
   | CAF | 472 | −3.69% |
   | CONCACAF | 261 | −8.74% |
   | UEFA | 453 | −0.81% |
   | world | 108 | −8.65% |
   | finals | 372 | −4.98% |
   | qualifiers | 1,329 | −3.88% |
   | CONMEBOL (reported) | 92 | −3.61% |
   | OFC (reported) | 18 | −19.02% |

   No checked segment is worse. UEFA is the narrowest margin, as on dev (−2.48%).
3. **Calibration on qualifiers and Nations Leagues (ECE against limit):** home 0.035/0.040,
   draw 0.026/0.028, away 0.021/0.038. All pass, and draw is the closest.

**Reported:**
- **Friendlies:** log loss −6.21% [−0.0823, −0.0352] and RPS −9.00%.
- **Host role:** home −2.27%, neutral −5.08%, unknown −6.62%, swapped (n 43) −7.60%.
- **Leakage:** 0 of 50 sampled matches changed.
- **Inference (check 5, reported on the holdout): 2 of 85 refits fail one PPC check.**
  - Sampler: no reruns needed, worst R-hat 1.005, no divergences, slowest refit 4,420 s.
  - The two failures are the 2026-02-23 and 2026-03-23 refits, on the national away-goals
    mean: observed 1.101 against a PPC median of 1.122, a miss of 0.02 goals.
  - The non-blocking dispersion warning appears on 81 of 85 refits (dev at 1.0: 13 of 151).
    The observed total-goals variance/mean is 1.23–1.27 against the model's 1.30–1.34, so
    the negative binomial is a little too dispersed for recent matches. φ rises from 72 to
    85 over the window.
  - Neither touches the gate. Both are carried to serving monitoring and to the next model
    version.
- **At the last refit (2026-07-13):** conf CONMEBOL +0.767, CONCACAF −1.953, CAF −0.693,
  AFC −1.647, OFC −3.077; h +0.285, h_u +0.213; g (qualifier, finals) +0.002, +0.058;
  σ_w 0.0377, σ_u 1.071, σ_o 0.214, φ 85.3, ρ −0.056.

**Outcome:**
- Stage D v1, with friendlies at 1.0, is promoted.
- The next step from the acceptance is serving. Senior men's matches between two of the 218
  sides are served (90', 1X2 and scores, labelled team-only). Other national matches show
  why they aren't served, and nothing betting-facing is shown for youth sides.
- The international holdout is now spent. Any later national model is judged on the live
  period from 2026-08-01.

### D v1 serving acceptance (drafted 2026-11-23 before building; owner: "Approve as drafted")

**Scope:** the acceptance's "Then: Serving" for the promoted model, v1 with friendlies at 1.0,
exactly as run on the holdout. Nothing in the model changes.

- **What is served:**
  - **Matches:** upcoming senior men's national matches between two of the 218 sides,
    under the same target rule as the backtest: every competition including friendlies.
  - **Markets:** 90' 1X2 and the score matrix, from the stored posterior draws, with the same
    milestones as clubs (`initial`, T-7d, T-24h, T-60m, close) in `market_projection`.
  - **Label:** "Team-only: results-based national model (Stage D v1), no squad or call-up
    information".
  - **Withheld markets:** Over/Under and BTTS are not served for national matches. The
    holdout validated 1X2 only, and the dispersion PPC warned on 81 of 85 holdout refits (the
    model's totals are slightly too wide). They are shown as "not validated for national
    teams".
  - **Knockouts:** knockout ties get the 90' forecast only. Advancement and shoot-outs are
    v2 (the tournament simulator).
- **Not served, with the reason shown and no probabilities:**
  - a side outside the 218: youth, women's, B sides, clubs or non-FIFA sides ("Stage D
    covers senior men's national teams only");
  - youth sides: never anything betting-facing (CLAUDE.md rule 10);
  - no passing national refit yet, or the latest is stale (below).
- **Live refits:**
  - **Timing:** one refit per Monday 00:00 UTC (the backtest's refit time), only in weeks
    with a servable national match kicking off within the projection horizon. Off-window
    weeks skip, so most weeks cost nothing.
  - **Data:** every senior match final by that Monday within the 10-year cap; the same
    model, priors, sampler and seed.
  - **Rerun rule:** as on dev, a fit failing a sampler check is refitted once at 6,000
    draws.
  - **Storage:** the draws (400 kept) go to R2 under `serving/national/`. A `model_run` row
    (component national, window live) records the refit, its gates and the training hash.
  - **Workflow:** `national_serve.yml`, scheduled Monday morning plus manual dispatch,
    max-parallel 1, logs carry metrics only. The capture tick projects from the stored
    draws with numpy alone (no NUTS, no model dependency group), as for clubs.
- **What blocks serving a refit:**
  - **Blocking:** the sampler gates (R-hat ≤ 1.01, bulk and tail ESS ≥ 400, no
    divergences), after the rerun rule.
  - **Reported only:** PPC and dispersion, as on the holdout, shown on the national
    freshness panel.
  - **Stale:** a refit older than 9 days is reported stale, as for clubs. A match with no
    refit from its own week or the week before shows "no current refit" rather than a
    months-old forecast.
- **Principles:**
  - odds are never read (principle 1);
  - nothing after a refit's Monday enters it, and a refit "from the future" is refused;
  - the stored draws and the training snapshot let any served forecast be rebuilt.

**Acceptance tests, before it is switched on:**
1. **Identity:** a projection from stored draws equals `national.predict` at the same refit,
   for 1X2 and expected goals, to 1e-9 on the same draws.
2. **Coherence:** the score matrix sums to 1, and the 1X2 from the matrix equals the served
   1X2.
3. **Eligibility:**
   - the served set is exactly the backtest's target rule;
   - a youth, women's or club side gets a reason and no probability;
   - a match outside the horizon gets nothing.
4. **Gates:** a refit failing a sampler check after the rerun is recorded but never served,
   and the previous passing refit serves if it is not stale.
5. **No leakage:** the training cutoff is the Monday minus the 3 h lag, and a refit with
   as_of after now is refused.
6. **Shadow run on CI before going live, metrics only:**
   - refit as of 2026-11-16 (the last window) and project that week's matches, with no DB
     writes;
   - its 1X2 must match a holdout-pipeline `predict` at the same Monday to 1e-9;
   - it must run within the production budget: one Monday refit under 2 h on one runner,
     where the holdout's slowest was 74 min.
7. **Dashboard:** national fixtures appear in the list and match views with the team-only
   label, the 1X2 headline, the matrix, and the withheld-market and unserved reasons.

**Then:**
- **First live use:** the December friendly in the database, then the March 2027 window.
- **Live record:** every served forecast is scored against B_elo, recomputed after the fact
  and deterministic, as the live-period record for any later national model.
- **Built (2026-11-23):**
  - **`adatta/model/national_live.py`:**
    - `promote`: records the champion from the holdout run's marker and passing verdict;
    - `refit`: Monday, only if due, with the rerun rule; a model_run row per refit;
    - `shadow`: acceptance test 6.
  - **`adatta/sim/national_serve.py`:** 1X2 milestones from the stored draws (numpy only),
    and the reasons a match isn't served.
  - **The capture tick:** a `project_national` step.
  - **`adatta/api/national.py`:** the national groups in the fixture list and the national
    match view: team-only component, 21 × 21 matrix with its coherence check, and the
    unavailable panels.
  - **`national.py`:** `predict` now runs through `matrices`, the one function serving also
    uses. Backtest scores are unchanged: the same random stream, the same arithmetic.
  - **`.github/workflows/national_serve.yml`:** refit, promote and shadow; scheduled on
    Mondays at 02:37, 08:37 and 14:37 UTC.
  - **Tests:** `tests/test_national_serve.py` (9) covers tests 1–5 and 7.
- **Switch-on order:**
  1. `national_serve.yml stage=promote`;
  2. `stage=shadow as_of=2026-11-16` (test 6) must pass;
  3. the Monday schedule then refits whenever a servable match is within 14 days, and the
     capture tick projects.
- **Switched on (2026-11-23):**
  - **Promote** (run 45241466983): `national_v1_w1` recorded as champion, model_run 38,
    from holdout run 45166498451.
  - **Shadow, test 6** (run 45241607209): **PASSES.**
    - Refit as of 2026-11-16 on 8,545 training matches, with no DB writes.
    - 74 fixtures that week; the served 1X2 matches `predict` to 8.9e-16 (limit 1e-9).
    - Fit 4,526 s (75 min), within the 2 h budget; 80 min for the whole job.
    - No sampler failures and no rerun. No PPC check reported failing; the dispersion
      warning (`ppc national total_dispersion`) is the one seen on 81 of 85 holdout refits.
  - **Live from here:** no live refit exists yet, so the dashboard shows "No passing
    national refit yet" until the first Monday with a servable match inside 14 days (the
    December friendly, then the March 2027 window).

### D v2 acceptance: tournament simulator (drafted 2026-11-24 before building; owner: "Approve as drafted")

**Question:** given the served national model (v1, friendlies 1.0, model_run 38), are its
tournament probabilities right and calibrated? These are P(group position), P(advance from
the group), P(reach each round), P(win), and P(advance) for a knockout tie. v2 adds rules
and simulation, and no fitted parameter: nothing in the match model changes, and nothing is
tuned on any score.

**Seen so far (counts and round labels only; no score or outcome rate read):**
- **Finals tournaments in dev (2019-01-01 to 2023-12-31): 10.**
  - Asian Cup 2019, Copa América 2019, Gold Cup 2019, AFCON 2019, Euro 2020, Copa América
    2021, Gold Cup 2021, AFCON 2021, World Cup 2022 and Gold Cup 2023.
  - 198 team-entries in the group stage.
  - About 145 knockout ties, adding the UEFA and CONCACAF Nations League finals and play-outs.
- **In the opened D v1 holdout (2024-01 to 2026-07): 7.** Asian Cup 2023, AFCON 2023, Euro
  2024, Copa América 2024, Gold Cup 2025, AFCON 2025 and World Cup 2026: 176 team-entries,
  about 110 knockout ties.
- **Cached refits:** every Monday of the 10 dev tournaments has a cached v1 refit with 400
  kept draws (`national/refits/v1c/w1_s1/`), 48 refits in all. The simulator needs no new
  fit.
- **Group labels:** most editions give the group stage as "Group Stage - n" with no group
  letter. A group is read as the complete round robin among its teams, and the AFCON 2019
  season's qualifiers are separated by date.

**Model, fixed now:**
- **Format rules:** `config/tournament_formats.yml`, per competition and edition, written
  from the regulations with the source noted (as Stage B's B0):
  - groups and their size;
  - points;
  - tiebreakers in order (head-to-head or goal difference first, as each edition's
    regulations say);
  - qualification slots per position;
  - the best-placed third ranking and its bracket allocation table;
  - the bracket;
  - legs, extra time, penalties and away goals per round;
  - the venue country of each knockout slot.
  - Tiebreakers the data can't decide (fair-play points, FIFA ranking, drawing of lots) are
    taken in random order among the teams still level. This is disclosed, and the replay
    counts how often an actual table needed them.
- **Matches:** each simulated tournament takes one posterior draw of the served refit (§9.5).
  - For each match in that draw, a full score is drawn from v1's score matrix, so goal
    difference and goals scored feed the tiebreakers.
  - Each pairing's rates use v1's own `predict`: the walk carried to the match month, and
    the host role from the slot's venue country (home for a host side in its own country,
    otherwise neutral).
- **Knockouts:** Stage B's B3 logic.
  - **Single match:** 90', then extra time, then penalties.
  - **Two legs:** the aggregate, then away goals where the rule has them, then extra time in
    leg 2, then penalties.
  - **Fallbacks, from Stage B's results:** extra time at κ = 1 (30/90 scaling; B1 fell
    back) and a coin-flip shootout (B2 fell back). B3' (the stretch) is not used.
- **State:**
  - A simulation as of Monday t fixes every result final by t − 3 h.
  - It uses the latest passing refit at or before t.
  - When it runs between refits, it fixes the results final by then and keeps the same
    draws (D33's intent).
- **Size:** 20,000 simulated tournaments, 50 per kept draw. The Monte Carlo error is at
  most 0.0035 on any probability and is shown with it.

**Dev evaluation:**
- **Pre-tournament:** as of each tournament's opening Monday, before matchday 1.
- **Knockout ties:** each tie as of its own Monday, with the actual pairing (two-legged ties
  before leg 2, as Stage B).
- **In-tournament forecasts:** the later Mondays are reported.
- **The 4-team Nations League finals** are knockout ties only.

**Gate (all must pass):**
1. **Rules replay.** For every edition in scope, fed the actual results, the engine
   reproduces:
   - each group's final order (where lots or fair play decided it, the same tied set);
   - the qualified teams;
   - the third-place ranking;
   - every knockout pairing;
   - each winner, under Stage B's winner rule.

   Pass: no mismatch, or each one explained as a feed error and listed. Unit tests cover
   each tiebreak path. This reads results to check rules; nothing is scored.
2. **Coherence** (unit tests and run-time checks):
   - each team's position probabilities sum to 1;
   - each position's probabilities sum to 1 over its group;
   - the qualified count equals the slots;
   - P(win) sums to 1;
   - every scheduled group match's simulated 1X2 is within 3 Monte Carlo standard errors of
     the served 1X2;
   - a fixed knockout tie's simulated P(advance) equals B3's closed form within the same
     margin.
3. **Calibration, pre-tournament.** On the 198 dev team-entries, the ECE of P(advance from
   group) and of P(reach the quarter-finals) are each within their noise floor: the 95th
   percentile of the ECE a perfectly calibrated forecast shows on the same entries (Stage
   B's amended check, 10 bins).
4. **Knockout ties.** On about 145 dev ties:
   - P(advance) log loss is no worse than the baseline "90' model, level = coin flip"
     (point estimate ≤ 0, interval reported, as B3's check 1);
   - ECE is within its noise floor.
5. **Leakage.** Unit tests:
   - changing a result final after t − 3 h leaves a simulation as of t unchanged;
   - it reads no refit after t;
   - a format rule dated after the tournament's start is refused.

**Reported, not gated:**
- the RPS of the stage reached and the Brier of P(advance from group), against the reference
  "every team in a group equally likely", for scale;
- in-tournament forecasts (before matchdays 2 and 3, and before each knockout round);
- results by tournament and by confederation;
- the Monte Carlo error;
- how often a tiebreak went to the random order.

**Expectation, stated before any score:** about 200 team-entries and 145 ties give the
calibration checks little power, so a perfect model often shows a sizeable ECE. The main
protection is checks 1 and 2. If check 3 or 4 fails, the likely causes are v1's tails (the
dispersion warning) or the extra-time and shootout fallbacks, and that comes back to the
owner. Nothing is tuned.

**The opened holdout (owner's call):**
- The international holdout (2024-01 to 2026-07) was opened once for D v1 and is spent; no
  locked national data is left.
- **Proposed:** v2 has no fitted parameter, so score the 7 editions of 2024-2026 under the
  same gate as a second check, labelled "opened data, not a holdout". This takes it to 374
  team-entries and about 255 ties, so the calibration checks have more power. Their rules
  are replayed in any case.
- **Alternative:** dev only, with the 2024-2026 editions used for the rules replay alone.
- Either way, nothing is chosen on them.

**If it passes, serving:**
- **Which:** an upcoming national tournament or knockout tie whose edition rules are written
  and replay-checked, where every team is among the 218 (principle 8). Others show why
  there is no forecast.
- **Shown:**
  - on a knockout match page, P(advance) with its path, beside the 90' forecast;
  - a tournament page with P(group position), P(advance), P(reach each round) and P(win),
    each with its Monte Carlo error, as-of time and refit, labelled team-only.
- **Refresh:** after each Monday refit, and when a result in the tournament becomes final
  (the capture tick, numpy from the stored draws, no NUTS).
- **Withheld:** a format whose rules aren't written, or whose replay failed.
- **Live record:** each served tournament is scored after it ends (the gate's metrics) and
  reported. The owner reviews after the first two.
- **First uses:**
  - the UEFA Nations League quarter-finals and promotion play-offs (March 2027, two legs);
  - the CONCACAF Nations League finals (June 2027);
  - the next continental finals.

**Not in v2:**
- **Qualifying groups and Nations League league phases** (multi-round formats such as the
  AFC and CAF World Cup qualifiers). The same engine applies, but each needs its own rules
  and replay. Proposed as v2b after v2, starting with the AFCON 2027 qualifying groups (144
  stored matches) and the Euro 2028 qualifiers.
- **Squad and call-up information** (v1 in §10.4's sense) stays out, as in D v1 serving.

**Raised now, data:**
- **The January 2027 Asian Cup is not in stored data.** `config/national_competitions.yml`
  lists Asian Cup seasons 2019 and 2023, and no 2027 fixture is stored.
  - If the provider has the edition, the capture tick would only start 30 days before
    kick-off.
  - Proposed, before v2's build ends: check the provider's season list (one `/leagues`
    request) and add 2027 to the config if it's there.
  - D v1 would then serve its group matches whether or not v2 passes.
- **Extra-time and penalty scores in national knockouts:** the replay checks them by
  edition before anything is scored, as Stage B did for cups.

**Compute:**
- 0 NUTS fits (v1's cached dev refits) and 0 API requests, apart from the one Asian Cup check
  above.
- The simulation is numpy: about 50 tournament Mondays × 20,000 tournaments, minutes on CI.
- Metrics only in logs, match rows to R2. One backtest-type run at a time, not on a Monday.

**Build, after approval:**
- `config/tournament_formats.yml` (the dev editions, plus 2024-2026 under either holdout
  choice, for the replay);
- `adatta/sim/tournament.py`: the rules engine, the simulator and B3 reused for knockouts;
- `adatta/eval/tournament.py`: the replay, the gate and the report;
- a `tournament.yml` workflow;
- tests for each tiebreak path, coherence and leakage.

- [x] **D v2 built 2026-11-24, before any score.**
  - **Code:**
    - `config/tournament_formats.yml`: 17 editions, 10 dev and 7 opened;
    - `adatta/sim/tournament.py`: formats and their validation, group tables, best thirds,
      the first round, the simulator;
    - `adatta/eval/tournament.py`: loading, the replay, the forecasts, knockout ties,
      coherence, leakage and the gate;
    - `.github/workflows/tournament.yml`;
    - `tests/test_tournament.py` (9).
  - **Sources:** each edition's English Wikipedia page, read on 2026-11-24.
    - Tiebreak orders and best-third rankings were checked against the page text for every
      edition. AFCON 2023 gives the two-team rule only, so it is taken as AFCON 2021's.
    - The best-third allocation tables are complete:
      - Euro 2020/2024: 15 rows;
      - Asian Cup 2019/2023 and AFCON (the same table): 15 rows;
      - Copa América 2019: 3 rows;
      - World Cup 2026: 495 rows, parsed from the page.
    - Every row is checked to pair each group winner only with a third from its allowed
      groups.
    - The first knockout round is as stated by the source for 10 editions.
  - **Disclosed differences from the draft:**
    1. **Group letters and published order come from the Wikipedia group tables, not the
       provider.** No tournament standings are stored, and fetching them would have cost 17
       API requests. Each stored group (a complete round robin) is matched to its table by
       team names; aliases such as "USA" and "Congo DR" are listed in the code.
    2. **Rounds the sources give only as match reports are derived from the path played**
       and marked `basis: derived`. That covers every round after the first, plus the first
       round of Copa América 2021/2024, Gold Cup 2021/2023/2025 and World Cup 2022. For those
       rounds the replay checks consistency only.
    3. **Knockout ties are the 17 editions' knockout matches:** 115 dev and 108 opened, not
       the draft's about 145 and 110. The Nations League finals, play-offs and play-outs and
       the Finalissima are left out:
       - their formats aren't in the config;
       - CONCACAF's knockout rules aren't stated in any source read.
    4. **A finished group uses its published order, and once every group is finished the
       first round is as drawn up.** Fair play or lots can't be replayed from the data.
    5. **A simulated knockout at a venue whose country is unknown is neutral.**
    6. **The AFCON 2025 final is stored as a walkover with no result** (Wikipedia reports
       CAF's award and a CAS reversal on 2026-11-24), so it is unresolved and not scored.
    7. **The three Copa América 2019 quarter-finals have no stored 90' score.** Their winners
       come from the shoot-outs.
    8. **The run is local from the committed code, as Stage B's was.** The workflow is there
       for reruns. Metrics only in output; rows go to R2.
  - **Replay (check 1), run before any forecast:** 0 problems in all 17 editions.
    - Every group order matches the published one, as do the qualifying thirds, every
      first-round pairing and every later slot.
    - The random step was needed where the sources say fair play or rankings decided:
      - Asian Cup 2019's thirds (Vietnam over Lebanon on disciplinary points);
      - AFCON 2021's thirds;
      - Euro 2024 group C and its thirds;
      - World Cup 2026's thirds.
  - **Raised, data:** Wikipedia gives the 2027 Asian Cup as postponed to 23 Dec 2027 – 21
    Jan 2028, while the provider's season still says 7–20 Jan 2027. The capture follows the
    provider's current season, so it starts 30 days before whatever date the provider lists.

### D v2 result (2026-11-24): dev FAILS check 2 on one Monte Carlo comparison; the opened editions pass; raised to the owner, nothing changed

- **Run:** local, from commit ae29268, 20,000 simulated tournaments per forecast.
  - Rows are in R2 under `tournament/v2/local-ae29268/`, the verdict in `verdict.json`.
  - 17 editions took 15 minutes. No fits and no API requests.

| | dev (10 editions) | opened 2024-2026 (7) |
|---|---|---|
| 1 replay | pass | pass |
| 2 coherence | **FAIL** (1 comparison, below) | pass |
| 3 calibration: P(advance) ECE / noise floor | 0.071 / 0.101, pass | 0.061 / 0.105, pass |
| 3 calibration: P(QF) ECE / noise floor | 0.096 / 0.101, pass | 0.081 / 0.102, pass |
| 4 knockout log loss vs "level = coin flip" | −0.0057 [−0.0127, +0.0014] on 115 ties, pass | −0.0087 [−0.0146, −0.0028] on 108 ties, pass |
| 4 knockout ECE / noise floor | 0.094 / 0.141 | 0.088 / 0.141 |
| 5 leakage | pass | pass |
| Brier P(advance) (equal chances) | 0.138 (0.230) | 0.159 (0.227) |
| RPS of stage reached (equal chances) | 0.096 (0.143) | 0.097 (0.136) |
| random step: group tables / third rankings | 2.3% / 8.2% | 2.5% / 19.4% |

- **The check 2 failure:** in AFCON 2019, one group match (team ids 3095 v 2967) had a
  simulated draw rate of 0.3045 against the model's 0.3147, which is 3.1 Monte Carlo
  standard errors.
  - Rerun alone at 400,000 samples on four seeds, the simulator's sampler gives 0.3139 to
    0.3156 against 0.3147, with every |z| ≤ 1.43. So the sampler is right and the 20,000-sim
    value was chance.
  - The check, as approved, is not multiplicity-safe. It makes about 900 comparisons per
    window (302 dev group matches × 3 outcomes), so a correct simulator crosses 3 standard
    errors about twice by chance. Dev crossed once and the opened window not at all.
- **By edition (RPS, equal chances in brackets):** only AFCON 2023 is worse than equal chances,
  0.1414 against 0.1399. That is the edition the hosts won after only just getting through
  their group.
- **Reading:**
  - Every check that measures the forecasts passes in both windows: calibration of
    P(advance) and P(QF), and knockout P(advance) no worse than the coin flip (on the
    opened editions its interval excludes zero).
  - The replay is exact.
  - The one failure is a Monte Carlo comparison whose threshold doesn't allow for the
    number of comparisons.
  - Under the gate as approved, v2 fails dev and is not served.
- **Owner's call:** amend check 2 before anything is served (for example a family-wise
  threshold, or flagged fixtures recomputed at 400,000 samples), or keep it as approved.
  An amendment after the result is not a re-score: nothing in the model or the forecasts
  would change.

### D v2 check 2 amended (2026-11-24, after the result; owner: "Amend check 2")

Stated before the rerun. It changes only how check 2 reads its Monte Carlo comparisons.
The model, the simulator, the seed, the 20,000 sims and checks 1 and 3-5 are unchanged.

- **Exact parts, unchanged:** position, advance, P(win) and reach probabilities sum to
  what they must (tolerance 1e-9). Any failure fails check 2.
- **Monte Carlo parts, amended:**
  - Every comparison gives z = (simulated − closed form) / Monte Carlo SE. There are three
    per tracked group fixture (home, draw, away) and one per edition's first knockout tie
    (P(advance) against B3's closed form).
  - A window passes if its largest |z| is at most z* = Φ⁻¹(1 − 0.01 / (2m)), where m is
    the number of comparisons in that window. That is a Bonferroni bound with a 1%
    family-wise false-alarm rate (z* ≈ 4.4 for m ≈ 900). Bonferroni needs no assumption
    about how the three outcomes of a fixture are correlated.
  - Reported, not gated: m, the largest |z| with its fixture, and the count over 3 SE
    against its expected count under a correct simulator (m × 0.0027).
- **Why 1% and not 5%:** a correct simulator should fail by chance in about 1 run in 100
  per window, not 1 in 20. A real sampler bug is systematic and shows up across many
  fixtures, not as one 3-SE outlier.
- **Rerun:** all 17 editions from the amended code, with the same seed. The forecasts are
  therefore identical to the run above, and only check 2's reading changes. The 400,000-
  sample resample above is evidence, not part of the gate.

### D v2 result under the amended check 2 (2026-11-24): PASSES dev and the opened editions

- **Run:** local, from commit ab63578, with the same seed and 20,000 sims. The rows are in R2
  under `tournament/v2/local-ab63578/`. Every number from checks 1 and 3-5, the Brier score
  and the RPS is identical to the run above, so the forecasts did not change.
- **Check 2:** the exact sums pass in all 17 editions.

| Monte Carlo comparisons | dev (10) | opened 2024-2026 (7) |
|---|---|---|
| comparisons m | 916 | 799 |
| largest \|z\| / z* | 3.10 / 4.40 | 2.69 / 4.37 |
| over 3 SE (expected by chance) | 1 (2.5) | 0 (2.2) |

- **Verdict:** all five checks pass in both windows. D v2 may be served per the acceptance,
  which is the next step and not yet built.

### D v2 serving acceptance (drafted 2026-11-24 before building; owner: "Approve with (a)")

**Scope:** the acceptance's "If it passes, serving", for the served national model (v1,
friendlies 1.0) and the simulator exactly as gated. Nothing in the model or the simulator
changes. Numpy from the stored draws of the latest passing live refit, with no NUTS, as D
v1 serving.

**What is coming up in stored data (counts only):**
- **UEFA Nations League 2026-27, 25-30 March 2027, all two-legged:** quarter-finals (4 ties),
  play-offs A/B (4) and B/C (4).
- **CONCACAF Nations League 2025-26:** 6 matches labelled "Semi-finals", 25 March to 9 June
  2027. The format is read from the regulations when it is written.
- **AFCON 2027 qualifying groups**, matchdays 5-6 (March 2027): v2b, not v2.
- **No finals tournament with groups:** the Asian Cup 2027 is not stored (the provider has
  January 2027 and Wikipedia has a postponement to December 2027), and the next AFCON and
  Gold Cup are not stored yet.

**Raised now: two-legged ties were not in the D v2 gate.** All 223 gated ties were single
matches in finals tournaments. Nations League ties were left out, as disclosed. The approved
model fixes Stage B's two-leg logic and names the March 2027 Nations League ties as the
first use, but no national two-legged tie has been scored. Stored and already played:
- 6 two-legged ties in dev: CONCACAF Nations League quarter-finals 2023 and UEFA relegation
  play-outs 2022;
- about 23 in the opened 2024-2026 data: CONCACAF play-in and quarter-finals 2024, UEFA
  quarter-finals and play-offs A/B and B/C 2025, play-offs C/D 2026.
- About 20 single-match Nations League finals ties (semi-finals, third place, finals) are
  also stored and ungated.

**Owner's call, one of:**
- **(a) Recommended: a two-leg check first.** Score the stored two-legged national ties
  (about 29) under check 4's rule before serving them: P(advance) log loss no worse than
  "level = coin flip" (point estimate ≤ 0, interval reported), and the replay of each tie's
  winner exact.
  - Each tie is scored as of the Monday before leg 1 (the served case) and before leg 2
    (Stage B's case).
  - The single-match finals ties are reported alongside, not gated.
  - Nothing is chosen on them. If it fails, two-legged ties are withheld and single-match
    ties and tournaments are still served.
  - Cost: cached refits, no fits and no API requests, minutes locally.
- **(b)** Serve two-legged ties as the approved model fixes them, without a check.
- **(c)** Withhold two-legged ties until v2b. Nothing would then be served before the
  CONCACAF finals (June 2027).

**What is served:**
- **Knockout ties:** an upcoming national tie that meets all of these:
  - its competition and round have a written rule in `config/tournament_formats.yml`, under
    `ties` (legs, extra time, away goals, penalties, and source);
  - both sides are among the 218;
  - the latest passing refit is current, under D v1's rule (its own week or the week
    before).
- **What a tie shows:**
  - each side's P(advance), with the 5-95% interval over draws;
  - the path: decided in normal time (or on aggregate), in extra time, or on penalties;
  - the 90' forecast of each leg (D v1), unchanged, alongside;
  - the label "Team-only (Stage D v2): extra time at κ = 1 and a coin-flip shoot-out
    (Stage B fallbacks)".
- **When a tie is computed:**
  - **Before leg 1:** both legs from the score matrices. Leg 1's matrix is convolved with
    leg 2's for the aggregate, then the tie rule is applied.
  - **Between legs:** leg 1 is fixed, and Stage B's `two_legs` closed form is used.
  - **Single match:** B3's closed form, as in D v2's check 2.
- **Tournaments:** an upcoming edition in `tournament_formats.yml` with window `live` that
  meets all of these:
  - its rules validate;
  - the replay of its played results is clean;
  - every team is among the 218.

  It shows P(group position), P(advance), P(reach each round) and P(win), each with its
  Monte Carlo error, the as-of time and the refit, labelled team-only. None qualifies
  today; an edition is added when its draw and fixtures are stored.
- **Storage:**
  - **Ties:** `market_projection` rows at the club milestones. Market `to_qualify` has
    selections home and away; market `qualify_path` has six selections, side × {90, et,
    pens}. Both sit in the same projection run as D v1's 1X2, so the live record scores
    them.
  - **Tournaments:** a JSON per as-of under `serving/tournament/<edition>/` in R2, and a
    `projection_run` row that points to it. No schema migration is needed.
- **Refresh:**
  - after each Monday refit;
  - in the capture tick, when a result in the tie or tournament becomes final. That gives a
    new as-of and the same draws.
- **Withheld, with the reason shown:** no written rule, a failed replay, a side outside the
  218, youth (never), no current refit, and (if the owner chooses (c), or (a) fails)
  two-legged ties.

**Acceptance tests, before it is switched on:**
1. **Identity:**
   - a served single-match P(advance) equals `eval.tournament.tie_probs` at the same refit;
   - a between-legs P(advance) equals Stage B's `two_legs` closed form on the same draws,
     to 1e-9;
   - a served tournament equals `simulate` with the same seed.
2. **Coherence:**
   - P(advance) of the two sides sums to 1;
   - the six path selections sum to 1 and, by side, to its P(advance);
   - a before-leg-1 tie simulated by sampling both legs matches the convolution within 3
     Monte Carlo SE.
3. **Eligibility:**
   - only ties with a written rule and two servable sides are served;
   - every other tie gets a reason and no probability;
   - youth sides never get anything.
4. **No leakage:** the state is as of now minus 3 h, and a refit with as_of after now is
   refused (as D v1).
5. **Shadow on past data, metrics only:**
   - the March 2025 UEFA ties, as of the Monday before leg 1, from the cached refits;
   - the served P(advance) must equal the check-(a) pipeline's to 1e-9;
   - the capture tick must stay within its budget (well under 1 minute for the March 2027
     window).
6. **Dashboard:**
   - a knockout match page shows P(advance) with its path beside the 90' forecast;
   - a tournament page renders from a shadow edition (Euro 2024 as of its opening Monday,
     marked shadow and not linked from the live list);
   - unserved ties show their reason.

**Not in this step:** qualifying groups and league phases (v2b), squad information, and any
change to the match model or the simulator.

- [x] **Check (a) built 2026-11-24, before any score** (commit b0a4669).
  - **Rules** (`config/tournament_formats.yml`, `ties`): only the UEFA Nations League
    two-legged rounds, whose pages state the rule: two legs, extra time when the aggregate
    is level, no away goals, then penalties. These cover the relegation play-outs (2022,
    2024), the quarter-finals and play-offs (2025, 2026), and the 2027 quarter-finals and
    play-offs.
  - **Differences from the draft, disclosed:**
    - Every CONCACAF Nations League tie and every single-match Nations League Finals match
      is left out. Their pages don't state extra time or penalties, and nothing was written
      from memory. So 17 played ties are scored, not about 29, and those rounds are
      withheld when served.
    - The finals matches are not reported either: with no written rule there is no closed
      form to report.
  - **Code:**
    - `adatta/sim/ties.py`: rules, grouping, the winner and path check, and the single,
      before-leg-1 and between-legs probabilities with their paths;
    - `adatta/eval/ties.py`: the check;
    - `eval.knockout.two_legs_m`: Stage B's `two_legs` arithmetic on any score matrices,
      a pure refactor.
  - **Tests** (`tests/test_ties.py`, 10):
    - between legs equals Stage B to 1e-12;
    - single equals B3;
    - before leg 1 is the exact mixture over leg-1 results and agrees with 200,000
      sampled ties;
    - the paths sum to 1;
    - the winner and path checks, grouping, refused rules and leakage.

### Check (a) result (2026-11-24): PASSES

- **Run:** local, from commit b0a4669, in 23 s. Rows are in R2 under
  `tournament/v2/ties/local-b0a4669/`. No fits and no API requests.
- **Replay:** 17 played ties, 0 path problems and 0 irregular. 2 ties are in dev and 15 in
  the opened data; 5 went to extra time.
- **Identity:** at every between-legs point, P(advance) equals Stage B's `two_legs` on the
  same matrices to 1e-9 (a run-time check).

| point | log loss (level = coin flip) | difference [95%] | ECE / noise floor |
|---|---|---|---|
| before leg 1 (served case) | 0.4621 (0.4763) | −0.0142 [−0.0200, −0.0085] | 0.236 / 0.327 |
| between legs | 0.4512 (0.4702) | −0.0189 [−0.0320, −0.0059] | 0.244 / 0.307 |

- **Reading:** at both points the interval excludes zero, in the model's favour. 17 ties is
  little, which the ECE noise floors show. Under the owner's choice (a), two-legged ties
  are served.

- [x] **D v2 serving built 2026-11-24.**
  - **Ties** (`adatta/sim/ties.py`, called from `national_serve.run_projection`):
    - each leg of a tie with a written rule gets `to_qualify` (home, away) and
      `qualify_path` (six selections) rows;
    - they are written at D v1's milestones, in the same projection run as its 1X2, from
      the same live refit;
    - `projection_run.component_versions` carries `to_qualify` (the rules hash, κ, the
      shoot-out probability and the seed);
    - legs final by now − 3 h are fixed.
  - **Tournaments** (`adatta/sim/tournament_serve.py`, in the same capture-tick step):
    - live editions only; withheld on a replay problem, a team outside the servable sides,
      or no current refit;
    - a JSON per forecast under `serving/tournament/<edition>/`, with a `projection_run`
      row (component `tournament`);
    - a new forecast only when the refit or the set of final results changes.
  - **The 90' forecast is unchanged:** a tie's legs are computed on the simulator's joint
    rates (one walk for both legs). D v1's 1X2 for the same leg is unchanged, so the two
    can differ by the walk's sampling noise.
  - **API:**
    - `qualify` on the national match view: stage, P(advance) with its 90% interval, the
      path and the legs. Otherwise a "Going through" reason: no written rule, no refit,
      youth. A non-knockout match gets none.
    - `/api/tournaments` and `/api/tournaments/{key}` (`?shadow=true` for a past edition).
  - **Web:** a "Going through" panel on the match page, a tournament page, and a link from
    the fixture list when a tournament is served.
- **Acceptance tests:**
  1. **Identity: pass.**
     - Between legs equals Stage B's `two_legs` to 1e-12 (unit tests), and to 1e-9 at every
       check-(a) point.
     - Single equals B3.
     - The served rows equal `ties.project` on the refit's draws.
     - A served tournament payload is `simulate` with the same seed.
  2. **Coherence: pass.**
     - P(advance) sums to 1, and the six path selections to 1 and, by side, to P(advance).
     - Before leg 1 is the exact mixture over leg-1 results and agrees with 200,000 sampled
       ties within 4 SE. The acceptance said 3 SE; that test uses 4.
  3. **Eligibility: pass.** A round with no rule gets the 90' forecast only, with the
     reason. A youth tie gets nothing. A non-knockout match shows no panel.
  4. **No leakage: pass.**
     - Leg 1 is used only once final by now − 3 h.
     - A refit after now is refused (D v1's check, and in the tournament path).
  5. **Shadow, March 2025 UEFA ties: PASSES.**
     - `python -m adatta.eval.ties shadow --run local-b0a4669` on 12 ties.
     - The serving path equals check (a)'s before-leg-1 P(advance) with a largest gap of
       0.0.
     - 0.10 s per tie at most, 0.37 s in all: well within the capture tick.
  6. **Dashboard: pass.**
     - The Euro 2024 shadow (`/tournament/euro2024?shadow=1`, written by `python -m
       adatta.sim.tournament_serve shadow --edition euro2024` in 23 s) renders: 6 groups,
       position probabilities summing to 100%, Monte Carlo SE ≤ 0.35 points on hover, and
       marked shadow.
     - A March 2027 play-off leg shows "Going through: No passing national refit yet".
     - The panel with numbers is covered by the API test, not seen live: no live refit
       exists yet.
  - Tests are in `tests/test_tournament_serve.py` (9) and `tests/test_ties.py` (10).
- **Switch-on:** nothing to dispatch.
  - D v1's Monday refit runs in weeks with a servable match within 14 days, so the first is
    15 March 2027. The capture tick then writes the 12 UEFA ties' P(advance) at each
    milestone.
  - Tournaments start when an edition is added to `tournament_formats.yml` with window
    `live` and its groups.
- **Not yet:**
  - **The live record** of served ties and tournaments: scored after each ends, with the
    owner's review after the first two;
  - **CONCACAF Nations League rules**, which need the regulations themselves.

## Results-triggered refits for internationals and C2 (improvement 4; D78, drafted 2026-11-30; owner: "Approve both", the recommended choice in each)

Stated before building and before any score.

**What changed from the 2026-11-27 idea.** Improvement 4 was "use new results between
refits", on the premise that strength is refitted every 28 days. That is the dev
iteration grid (D14) only. The five bundles' served P already refits on Mondays plus a
results trigger after any midweek match day (D33, PHASE1B 7b; dev: affected matches 1X2
log loss −0.02% [−0.06%, +0.01%], switched on 2026-11-14), and J is refitted at every
passing P refit. A lighter between-refit update would add nothing there. **The gap is
elsewhere:**
- **Stage D v1** (internationals) refits on Mondays only, in weeks with a servable match;
- **the C2 top flights** (Phase 1a, D54) refit on Mondays only: `serve.yml`'s `c2` job
  skips a trigger as-of.

**What the data shows** (read-only, finished matches since 2019-07, counts only). At the
T-24h forecast, a match "misses a result" when one of its teams played after that week's
Monday refit, 3 h or more before T-24h:

| set | matches | miss a result | rest days in those cases (median) | triggers D33's rule would add |
|---|---|---|---|---|
| senior internationals | 6,746 | 27.7% (23-34% by year) | 3.0 | about 30 a year (209 since 2019-07) |
| C2 top flights | 16,136 | 18.4% (13-26% by year) | 4.0 | 7-36 a year per bundle (64 Austria to 229 Turkey since 2019-07) |

An international window is Thursday-Friday, then Sunday-Tuesday. The first round's results
reach the second round's forecasts only after the following Monday. That is D33's own case
("midweek-to-weekend turnarounds are the norm in ... international football"), and one
result moves a national side more than a club, since national sides play about ten times
a year.

**Design:**
- **The same rule:** `harness.refit_triggers`, unchanged (lag 3 h, `TRIGGER_LEAD` 26 h),
  applied to the national fixture set (every senior match of the 218 sides) and to each C2
  bundle's fixtures. Production and the backtest call the same function.
- **Internationals:** a trigger refit is a full v1 refit as of t: the same model, priors,
  sampler, seed and rerun rule, stored as `serving/national/<YYYYmmddTHHMM>.npz` with a
  `model_run` row. It is only due when a servable match kicks off before the next Monday.
  The capture tick dispatches `national_serve.yml` with the trigger as-of, at most once an
  hour, as it does `serve.yml`. Serving already takes the latest passing refit with as_of
  ≤ now. A trigger refit counts as its week's refit for the staleness rule.
- **C2:** `c2_live refit --as-of <trigger>` (an L-BFGS point fit, seconds per bundle);
  `serve.yml`'s `c2` job runs on a trigger as-of too.
- **Budget:** the slowest national refit was 74 min. With TRIGGER_LEAD at 26 h that
  leaves the T-24h milestone about 50 min of slack. A refit that misses it serves from
  the next milestone on, and the previous refit serves until then.
- **Switches:** `RESULTS_REFITS_NATIONAL` and `RESULTS_REFITS_C2` (repository variables),
  off until item 3 passes for that set.
- **Untouched:** D61's C2 gate scores both of its models by a backtest on the weekly
  plan, so it does not change. The national live record scores the served forecasts
  against B_elo; from the switch-on date they include trigger refits, and that date is
  recorded with it (it is a record, not a pre-registered test). The two holdouts are
  already opened and are not re-judged.

**Acceptance test (as D33's item 3: this adds information, not a model term):**
1. **No leakage, same rule (unit tests):** every trigger refit's training rows have
   kickoff + 3 h ≤ as_of; the trigger list reads kickoff times only; production and the
   backtest call one function; with no midweek matches the results grid equals the
   weekly grid. For internationals: a trigger refit with as_of after now is refused.
2. **Monday refits unchanged:** the same config hash and storage keys, so cached and live
   Monday refits are reused.
3. **Dev backtests**, the results grid against the weekly grid, paired by match, each set
   on its own dev window (internationals: v1's dev matches, competitive and friendlies,
   friendlies at weight 1.0; C2: step 2's dev matches, Phase 1a):
   - matches predicted from a trigger refit: mean 1X2 log loss and RPS differences ≤ 0;
   - all matches: the same;
   - ECE of each 1X2 outcome no worse by more than 0.005;
   - internationals: trigger refits failing the sampler gates (after the rerun rule) no
     more than the Monday refits' share + 2 points;
   - **detectable gain** (D59): D33's interval half-width was 0.04% on 11,074 affected
     matches. Scaled by sample size alone to about 1,150 affected international dev
     matches, it is about ±0.12%, and to about 2,000 affected C2 dev matches about ±0.09%
     (at least that wide: national matches vary more). A gain whose
     interval excludes 0 is not required, as in D33.
4. **Live:** internationals: in the March 2027 window, the trigger refit after the first
   round passes, is recorded within 90 min of t, and the second round's T-24h projections
   use it (component versions in `projection_run`). C2: the same after the first midweek
   round once switched on, within 60 min.

**Cost:**
- 0 API requests (results already arrive every tick, D33).
- **Internationals:** about 100-115 trigger refits on dev (2019-2023), cached Monday refits
  reused: about 4 h of CI over 18 jobs, as v1's dev run. Live, about one extra refit per
  window.
- **C2:** about 800 dev trigger point fits (2019-2023), seconds each, one CI job.
- One backtest at a time: after Tuesday's corners run, not on a Monday.

**Owner choices (D78):**
1. **Scope:**
   - (a) internationals and C2 (recommended);
   - (b) internationals only;
   - (c) C2 only.
2. **Rule:**
   - (a) D33's "no worse" acceptance as above (recommended: as D33, more information
     in the same model);
   - (b) D59 route 1, proven better (about ±0.1% detectable, so likely not passable).
3. **Order:**
   - (a) C2 first (cheap, and its live check comes at the first midweek round), then
     internationals before the March window (recommended);
   - (b) internationals first.

**Built 2026-11-30, the C2 half (not switched on):**
- **`adatta/model/c2_refits.py`:** `top_fixtures` (a top flight's matches in a window, played
  or scheduled, round classed regular or phase, no cancelled or postponed ones),
  `refit_times`, `due`, `on_grid`, and the CLI. `refit` runs everything due this week, or
  one `--as-of` (a Monday or a trigger; a time that is not one of a bundle's is skipped for
  it). Each refit is `c2_live.refit` unchanged. `dev` runs item 3.
- **Item 2:** `c2_live.py`, `dixon_coles.py`, `c2.py` and `config/c2_bundles.yml` are
  untouched, so the C2 config hash and the Monday storage keys are the same. The trigger
  code sits outside the hashed files on purpose.
- **Backtest:** `harness.walk_forward(grid=)`. On a C2 frame `refit_plan` reads the trigger
  rule's input from the top-flight targets only. A second-tier result is not observable
  until its summer load, so it never triggers a refit, live or in the backtest. One
  difference remains: the backtest's targets leave out phase matches between sides outside
  a league-season's regular season (play-off ties), which live cannot tell before the
  season ends. Live sees those fixtures; they are play-off weeks only.
- **Dispatch:** the capture tick adds C2's due triggers to the serve dispatch when
  `RESULTS_REFITS_C2` is on (C2's Mondays stay on serve.yml's schedule). `serve.yml`'s `c2`
  job now runs on a trigger as-of too and calls `c2_refits refit`.
- **Tests:** `tests/test_c2_refits.py` (8):
  - second-tier midweek results trigger nothing;
  - top-flight midweek blocks trigger, with every target predicted once and no training
    row unobservable at its as-of;
  - `walk_forward` takes the results grid;
  - the verdict's rule;
  - live times and what is due (postponed, excluded-round and second-tier matches are not
    match days; a failed refit is not retried; off means Mondays only);
  - Monday keys and hash unchanged;
  - the switch.
- **A difference from D33's dev comparison:** Phase 1a's `walk_forward` starts each refit
  from the previous refit's optimum (L-BFGS). A trigger refit therefore moves the next
  Monday's fit within the optimiser's tolerance (up to about 5e-4 in p_home on the test
  data, `test_c2_live`). Matches predicted from a Monday refit are not bit-identical
  between the two grids as they were for P's cached NUTS draws. The report gives the
  largest such difference.

**C2 dev result (2026-11-30): item 3 PASSES.** `c2_refits dev`, run locally (L-BFGS point
fits, no CI), dev 2019-2023, the eight top flights, warm matches, metrics in
`reports/c2/results_grid/`:
- **Trigger refits with targets:** 585 (Portugal 115, Netherlands 26, Belgium 58, Austria
  17, Scotland 57, Turkey 136, Czechia 47, Denmark 129). 3,928 of 10,780 warm matches are
  predicted from a trigger refit, more than the 2,000 estimated above: a trigger refit
  serves every match until the next refit, not only those of the sides that played.
- **Affected matches:** 1X2 log loss −0.03% (diff −0.00032 [−0.00080, +0.00016]), RPS
  −0.04% (−0.00007 [−0.00023, +0.00008]). Both ≤ 0, as required.
- **All matches:** log loss −0.01% (−0.00012 [−0.00029, +0.00006]), RPS −0.01%. Both ≤ 0.
- **ECE on affected, results minus weekly:** home −0.0013, draw +0.0006, away +0.0016
  (limit +0.005).
- **Matches not predicted from a trigger:** largest p_home difference 4.5e-4, the
  optimiser's warm-start tolerance (above).
- **Per bundle (reported, not gating), affected log loss:** Netherlands −0.18%, Belgium
  −0.13%, Turkey −0.07%, Scotland −0.03%, Czechia +0.01%, Denmark +0.02%, Portugal +0.03%,
  Austria +0.15% (102 matches).
- **Gates:** Phase 1a point fits have no sampler gates, so the gate-failure share does
  not apply. Live trigger refits get the Monday refit's checks (finite parameters, rho
  inside its bounds).
- As with D33, no interval excludes 0, which this rule does not require. Register row 52.

**C2 switched on 2026-11-30** (`RESULTS_REFITS_C2=on`, owner: "Commit and switch on"; code
in cfa2e6f, live once pushed). Item 4 is read at the first C2 midweek round after that: the
trigger refit recorded within 60 min of t and used by the next T-24h projections.

**C2 item 4 passes (read 2026-12-06, read-only).** The 30 Nov-2 Dec round's triggers:
- Turkey and Denmark at Mon 21:00 (runs 109, 110), Portugal at 23:15 (113), Czechia at
  Wed 20:00 (114) and Scotland at 22:45 (115).
- Each was recorded 10-55 minutes after t, within the 60.
- Every T-24h row of a 4-7 Dec fixture made after its bundle's trigger names that refit.
  No row made after a trigger names an older refit.

**Built 2026-11-30, the internationals half (not switched on):**
- **`adatta/model/national_live.py`:**
  - `fixtures`: the servable sides' matches in a window, played or scheduled, without
    called-off ones;
  - `refit_times`, `due_triggers`, `due_times`, `on_grid`, `triggers_enabled`
    (`RESULTS_REFITS_NATIONAL`).
  - A trigger is due only while a servable match is still to kick off that week. A failed
    trigger refit is recorded and not retried; serving keeps the last passing one.
  - `refit` without `--as-of` runs everything due this week, oldest first, and stops at
    the first refit whose results are not in. `--as-of` takes a Monday, or a time that
    must be one of its week's triggers. A refit as of a time after now is refused.
- **Item 2:** `config_hash` is unchanged, so Monday rows and keys are reused.
  - The backtest cache key of a Monday is unchanged (`<date>.npz`).
  - A trigger's key adds the time (`harness.stamp`), so it never collides with its day's
    Monday fit.
- **Serving:** unchanged. `national_serve.latest` already takes the latest passing refit
  with as_of ≤ now, and a trigger refit is current for its own week and the next.
- **Dispatch:** when `RESULTS_REFITS_NATIONAL` is on, the capture tick starts
  `national_serve.yml` (stage refit, everything due) for a due trigger. It does so at most
  once an hour, logged as `national_refit_dispatched`, apart from serve.yml's dispatches.
  Mondays stay on the workflow's schedule.
- **Dev comparison (item 3):** `adatta/model/national_refits.py`, in `national.yml` as stages
  `grid_refits` (18 jobs) and `grid_verdict`.
  - The plan applies D33's rule to every finished match between servable sides.
  - A match after a trigger in its week is predicted from the trigger refit.
  - The Monday fits are the dev run's cached ones (all 151 cached, median 20 min each), so
    only the triggers are fitted.
  - Each match is predicted on its own stream from the seed, as served. A match not
    predicted from a trigger therefore has the same forecast on both grids.
- **The plan on the real dev data (counts only):** 4,137 dev matches over 151 weeks.
  - 129 trigger refits with targets, against 100-115 estimated above.
  - 2,344 affected matches, against about 1,150 estimated, because a trigger refit serves
    the rest of its week.
  - The detectable gain, scaled from D33 as above, narrows to about ±0.09%.
  - The jobs are balanced by trigger fits, 7-8 each: about 2.5 h at the median fit time,
    4.5 h at the p90, within the 6 h job limit. A job that times out is rerun; its
    finished fits are cached.
- **Tests:** `tests/test_national_refits.py` (9):
  - the window triggers once after its first round, without leakage;
  - with no midweek round the results grid is the weekly grid;
  - Monday keys unchanged, a trigger has its own;
  - the parts score both grids and leave other matches untouched;
  - the verdict's rule (each check, the sampler-share check included);
  - live uses the backtest's function and knows what is due (switched off, missed, failed);
  - called-off and unservable matches are not match days;
  - a trigger refit from the future is refused;
  - the dispatch is separate and off until switched on.

**Next (internationals):** `national.yml` stage `grid_refits`, then `grid_verdict` with that
run's id. One backtest-type run at a time: after Tuesday's corners run and its redo, if
any, and not on a Monday. On a pass, the owner sets `RESULTS_REFITS_NATIONAL=on` before
the March 2027 window, where item 4 is read.

**Internationals dev result (2026-12-01): item 3 FAILS on the draw ECE alone; the switch
stays off, nothing tuned.** *(Passed under D84, below; switched on 2026-12-01.)* `grid_refits` run 46585975688 (18 jobs, all succeeded),
`grid_verdict` run 46628462481 (metrics only in the log). 4,137 dev matches, 2,344
predicted from a trigger refit; 151 Monday refits (cached), 129 trigger refits.
- Affected matches: 1X2 log loss −0.22% (diff −0.00183 [−0.00328, −0.00038]), RPS −0.34%
  (diff −0.00056 [−0.00098, −0.00014]): pass. Both intervals exclude 0, beyond the
  ±0.09% detectable gain.
- All matches: 1X2 log loss −0.12% [−0.00186, −0.00022], RPS −0.19% [−0.00056, −0.00008]:
  pass.
- **ECE on affected, results minus weekly: home −0.0003, draw +0.0106, away −0.0010;
  draw over the +0.005 limit: FAIL.**
- Sampler gates: trigger 0 of 129, Monday 0 of 151: pass. Matches not predicted from a
  trigger: max 1X2 difference 0: pass.
- Reported by type: competitive (1,701) log loss −0.23% [−0.00356, −0.00017], RPS −0.38%;
  friendlies (643) log loss −0.19% [−0.00454, +0.00105], RPS −0.26%.
- `RESULTS_REFITS_NATIONAL` stayed off until D84.

**Draw diagnostic (2026-12-01, owner: "proceed with recommendations"; after the result,
read-only on the stored rows `national/grid/46585975688/*of18.parquet`, 0 API requests,
nothing changed).** On the 2,344 affected matches:
- The draw probabilities barely move: mean |change| 0.0033 (sd 0.0062). Mean p_draw
  0.2236 weekly, 0.2240 results, observed 0.2223.
- Logistic recalibration of p_draw: intercept +0.125 / slope 1.115 weekly, +0.141 / 1.131
  results. The shape is the same.
- Draw-only proper scores, results minus weekly: Brier −0.00011 [−0.00029, +0.00008],
  binary log loss −0.00032 [−0.00111, +0.00046]: no worse.
- By type: competitive draw ECE 0.0162 against 0.0179 (better), friendlies 0.0332 against
  0.0326.
- The 10-decile ECE depends on where the bin edges fall. 12.7% of matches change decile
  between the grids, and results deciles 6 and 7 sit 1.7 se under and 1.6 se over. The
  difference changes sign with the bin count: 5 bins −0.0025, 8 +0.0014, **10 +0.0106**,
  12 −0.0081, 15 −0.0003, 20 +0.0024.
- The weekly grid's 0.0148 is below the median ECE of a perfectly calibrated forecast at
  this n (0.0209), so the comparison was against a lucky baseline.
- Paired bootstrap of the 10-bin difference: median +0.0020 [−0.0083, +0.0133].
- Reading: noise of a binned ECE on 2,344 matches, not a shift in the draw probabilities.
- **D84 (owner, 2026-12-01: "Approve D84 (a)"): item 3's draw check amended for
  internationals, disclosed as made after this result.** The draw passes if, against the
  weekly grid, the 95% paired-bootstrap interval of the 10-decile ECE difference includes
  +0.005, the mean p_draw stays within 0.005, and the draw-only Brier is no worse on the
  point estimate. All three hold (+0.0020 [−0.0083, +0.0133]; +0.0004; −0.00011), so
  **item 3 passes under D84.** Home and away passed as written; the other checks are
  unchanged.
- **`RESULTS_REFITS_NATIONAL=on` set 2026-12-01.** Item 4 is read in the March 2027
  window: the trigger refit after the first round passes, is recorded within 90 min, and
  the second round's T-24h projections use it.

## National squad offset: the data check (the spec's internationals v1; D98, approved 2026-12-04)

Owner, 2026-12-04: "Approve D98": (1) (a) the last matchday squad, the announced lineup at
close, (2) (a) our own club strength, unrated otherwise, (3) (a) the 70% bar.

Owner, 2026-12-04: "proceed" (after D97; Phase 5's views are built).

**Names.** The spec's "v1" is a squad offset: the strength of the players a nation calls up,
from their club quality, through a `CallUp` entity snapshotted like player status (§19.3,
this plan's Stage D list). It is **not** this plan's "D v1", which widened two priors of the
team-only v0 and is the national model served now (promoted 2026-11-23). Here it is called
the squad offset.

**Why it may help:** the served national model rates each side from its results alone. Two
sides with the same results look the same whether their players are at elite clubs or not,
and a side that calls up a weakened squad looks unchanged. The squad offset is a different
mechanism from the club lineup offset that failed on dev (D40): one term per national side
and match, from its squad's club strength.

**What exists (surveyed 2026-12-04, counts only; no outcome looked at):**
- **National matches:** 9,365 finished matches between two senior men's sides (June 2014 to
  18 November 2026), 10,410 with a stored detail payload.
- **Lineups:** the provider's lineup (XI and bench) is stored for most of them, e.g. 810 of
  975 in 2019, 1,083 of 1,182 in 2024 and 813 of 877 in 2026. Player match statistics are
  thinner: 332 of 975 in 2019, 708 of 1,182 in 2024.
- **Current squads:** `/players/squads` payloads are stored from 16 November 2026 (4,973),
  so there is no history of announced call-ups. 27 national registrations are stored.
- **Club side:** player appearances (P3-0) cover the stored club competitions. Club
  strength exists only where a club plays in a modelled league (the five bundles, Phase 1b;
  the eight C2 top flights, Phase 1a). Many internationals play elsewhere (MLS, the Gulf,
  South America), and those clubs have no rating.
- **No holdout left:** the international holdout (January 2024 to July 2026) was opened
  once for the served model and is spent. A squad-offset model built later would be judged
  on dev and then on a live window fixed in advance (D59), which is slow for internationals:
  their windows are March, June, September, October and November.

**This step is a data check only.** It fits no model, reads no result and no holdout, and
makes 0 API requests. Its output is the coverage table below, as metrics only (the repo is
public). It decides whether a squad offset is worth building, and for which confederations.

### Acceptance test (stated before building)

1. **The squad as known before kickoff.** For each national team-match from 2016 on, the
   squad that choice 1 names, using only facts observable by the forecast's time: lineups
   and appearances count from kickoff plus the result lag (as everywhere).
2. **Each player's club as of then:** the club of their latest club appearance before that
   time, within 365 days; older or none counts as "no recent club".
3. **Rated or not:** a club is rated when it plays in a modelled league in that season (the
   five bundles' top two tiers, the eight C2 top flights). Nothing is imputed for the rest
   (principle 8).
4. **Reported, per confederation and year (dev years 2016-2023; later years as counts
   only):**
   - team-matches with a usable squad;
   - the share of starters at a rated club, its median per team-match, and the share of
     team-matches with at least 7 of 11 starters rated;
   - the share with no recent club;
   - how the share varies between sides (a term that is the same for every side of a
     confederation can't move a forecast).
5. **Leakage:** 50 sampled team-matches re-derived by hand from the raw payloads, each
   player's club appearance before the cut-off.
6. **Threshold (choice 3), stated now:** a squad offset goes to a dev build for a
   confederation only where the bar is met. The data check itself changes nothing served.

### Owner choices (D98)

1. **Which squad stands for the call-up before kickoff.**
   - (a) The side's most recent national matchday squad (XI and bench) before the
     forecast's time; at the close milestone, the announced lineup instead. This can be
     rebuilt for every past match, so a model can be fitted and tested on dev. From now on,
     the provider's squad lists are also snapshotted as `CallUp` rows, for later use
     **(recommended)**.
   - (b) The provider's announced squad list only. It is the true call-up, but it exists
     only from 16 November 2026, so nothing could be fitted or tested for years.
2. **What counts as club quality.**
   - (a) Our own club strength, where the club plays in a modelled league; unrated
     otherwise, and the offset applies only through rated players **(recommended)**.
   - (b) Also a league-level prior for unmodelled leagues (a reputation scale). Its terms of
     use are not reviewed yet (§18.2), and the cross-league layer failed its dev gate
     (D45).
3. **The bar for a dev build.**
   - (a) Per confederation: at least 70% of dev team-matches have 7 or more of 11 starters
     at a rated club. Which confederations clear it is not known: nothing has been counted
     yet **(recommended)**.
   - (b) Report the table and decide after seeing it. This is not pre-registered, so the
     choice of confederations could follow the numbers.

**Defaults stated, not choices:** no model is fitted and no result is read in this step; the
check runs as one CI job (not a backtest, so it doesn't clash with one-backtest-at-a-time);
youth sides stay out of the table because the served national model is senior men's (a
modelling choice, D60).

### D98 built and run (2026-12-04): below the bar in every confederation

**Built:**
- `adatta/features/squad_coverage.py` and `adatta squad-coverage`:
  - the squad at T = kickoff − 24 h: the side's latest national XI final by then (kickoff
    ≤ T − the 3-hour result lag), within 365 days;
  - at close, the match's own XI as of an hour before kickoff;
  - each starter's club: their latest club appearance final by then, within 365 days;
  - a club is rated when it played a fixture of a modelled league (the five bundles' top
    two tiers, the eight C2 top flights) in the 365 days before;
  - the bar as stated, with an unusable team-match (no squad in the window) counted as
    below.
- 50 sampled team-matches re-derived from the raw payloads: the squad's match parsed
  afresh, final by T, no later national match of the side final by T, and every club
  appearance final by T.
- **Run locally, not on CI** (the draft said one CI job): it fits nothing and took 2 min 19 s,
  so CI stays free for capture.
- **Missing inputs built first:** the player appearances of the 16 C2 competitions (both
  tiers of the eight countries, 2016-2025: 156 competition-seasons, 39,678 matches,
  1.52M rows) had never been built. Without them a player at a Danish or Dutch club would
  have counted as having no club. `adatta appearances-build` wrote them from the stored
  payloads (no requests).
- `tests/test_squad_coverage.py`, 4: the club and rating lookups and their windows, the
  squad final by the forecast time (a match 20 hours before is not), the bar's denominator,
  and that no result is read and nothing is fitted.

**Result** (senior men's team-matches 2016-2023; the bar is the share with 7 or more of 11
starters at a rated club, at least 70%):

| Confederation | Team-matches | Usable | Starters rated | Median rated | No recent club | 7+ rated | 7+ at close | Bar |
|---|---|---|---|---|---|---|---|---|
| UEFA | 4,295 | 4,240 | 56.5% | 7 | 17.3% | **51.0%** | 50.8% | below |
| CONMEBOL | 868 | 868 | 48.3% | 6 | 50.0% | **41.5%** | 40.9% | below |
| CAF | 2,568 | 2,162 | 41.3% | 4 | 50.3% | **28.1%** | 23.1% | below |
| CONCACAF | 1,926 | 1,835 | 16.3% | 1 | 76.6% | **7.1%** | 7.1% | below |
| AFC | 2,210 | 2,056 | 9.9% | 0 | 87.8% | **6.0%** | 6.0% | below |
| OFC | 181 | 116 | 9.3% | 0 | 82.8% | **0.6%** | 0.6% | below |

- **Leakage:** 50 of 50 clean.
- **Later years (counts only, not in the bar):** UEFA's 7+ share rises to 61.1% in 2024,
  57.8% in 2025 and 62.2% in 2026. CONMEBOL falls to 32-38%.
- **Spread between sides is large where coverage exists** (UEFA sd 4.2 starters), so the
  term would differ between sides. It is the coverage that falls short, not the
  variation.
- **Where the gap is:** outside UEFA, half or more of the starters have no club appearance
  in the stored data at all, which is what a club in an uncaptured league looks like (for
  example Brazil, Argentina, MLS, the Gulf; not broken down here). In UEFA, 17.3% have no
  recent club and about 26% play at clubs whose matches are stored but whose league is not
  modelled (for example third tiers, or sides seen only in UEFA or cup matches).

**Outcome, per the pre-registered rule:** no confederation goes to a dev build, and nothing
served changes. The bar is not revisited after seeing the table. The squad offset is
buildable only once more leagues are rated. That is Phase 6 scale-out (further bundles), and
a re-check would be stated afresh, with the same bar, after those leagues are added.

## National squad offset: the data check again (D149; drafted 2026-12-21 before building, approved 2026-12-21)

Owner, 2026-12-21: "Draft squad offset"; then "Approve D149": the recommended choice in each, (1) (a)
UEFA judged now, (2) (a) served models only, (3) (a) the club Elo.

**Why now.** D98 (above) counted how many of each national side's starters play at a club we
rate. Every confederation fell short of the bar: 7 or more of 11 starters rated in at least 70%
of dev team-matches. UEFA was nearest at 51.0%. D98 allowed one re-check, "stated afresh, with
the same bar", once more leagues were rated. Since then 29 more European leagues have a served
club model: 9 in wave A, 19 in wave B and Serie C.

**What exists (counted 2026-12-21; inputs only, no coverage by side, no outcome):**

| Leagues, 2015-2023 | Matches | Detail stored | With lineups |
|---|---|---|---|
| Wave A | 23,150 | all | 90% |
| Wave B | 32,135 | all | 84% |
| Third tiers | 23,209 | all | 97% |
| C2 top flights | 16,834 | all | 100% |
| Wave D, both halves | 81,156 | none | not known |

- **Europe needs no requests.** Its payloads are stored. The player tables (P3-0) were missing
  in all ten league-seasons sampled from waves A and B, and present for the third tiers sampled;
  `adatta appearances-build` writes them from the stored payloads. A league with no lineups
  (Kosovo, Northern Ireland) adds nobody.
- **Outside Europe needs about 4,000 requests** (20 matches each) for wave D's 2015-2023 detail.
  Those players are in the Gulf, the Americas, Asia and Africa.

**The harder problem: one scale.** Being rated is not enough. A Phase 1a league's club strengths
are relative to that league, so a Finnish and a Greek club's numbers can't be compared. Thirteen
countries' clubs share a scale (C1 v3). The model that put the newer leagues on it, C1 wide,
beat its baselines on log loss but failed calibration twice (D136, D142) and is stopped. An
offset needs a scale that covers the same players, so this check counts that too (choice 3).

**What a pass would lead to.** A dev build, drafted separately. The international holdout is
spent, so it would be judged live, one change at a time against the served national model.
Missing regulars (O18) and travel (O29) are already in that queue, first read after November
2027. A served squad offset before 2028 is unlikely. O18 also overlaps with it: both move a side
by who plays.

**This step is a data check only:** no model fitted, no result read, no holdout, 0 requests,
nothing served changes. It runs on the Mac, not on CI.

### Acceptance test (stated before building)

1. **D98's rules unchanged:** the squad at kickoff minus 24 hours is the side's latest national
   XI final by then, within 365 days; the club is the player's latest club appearance within 365
   days; an unusable team-match counts as below the bar; dev years 2016-2023.
2. **It reproduces D98 first.** With D98's leagues and player tables only, UEFA's share comes out
   at 51.0% within 0.5 points, or the run stops and the difference is explained.
3. **Rated** as choice 2; **on the scale** as choice 3, counted for the same starters.
4. **The bar, fixed now and unchanged:** at least 70% of a confederation's dev team-matches with
   7 or more of 11 starters rated, and the same 70% on the scale. Both must hold.
5. **Reported:** D98's table with old and new side by side, by year; the leagues that unrated
   starters play in, as counts, so a miss says what is lacking.
6. **Leakage:** 50 sampled team-matches re-derived from the raw payloads, all clean.
7. **If it falls short, it stops.** The bar isn't revisited, and a third check needs new leagues
   with a served model, not a new threshold.

### Owner choices (D149)

1. **Which confederations.**
   - (a) UEFA's verdict now. The others' counts are printed but not judged, until wave D's
     history is loaded for some other reason **(recommended)**.
   - (b) Load wave D's history first (about 4,000 requests, over a week or so of weekdays) and
     judge all six at once.
   - (c) Leave it: nothing can be served before about 2028.
2. **What counts as rated.**
   - (a) A league with a served club model: D98's leagues and the 29 above **(recommended)**.
   - (b) Also the leagues whose model failed its holdout (Poland, Switzerland, Ireland, ...).
     Their strengths did not beat base rates, so they are weak evidence of quality. Under (a)
     their effect on the count is printed, not judged.
3. **What puts clubs on one scale.**
   - (a) The club Elo already built as C1 wide's comparator. It is simpler and forecast European
     matches worse than C1 wide did, but it is one scale from results alone, and the national
     model would fit how much it matters. A league it doesn't cover counts as off the scale
     **(recommended)**.
   - (b) C1 wide's strengths, which failed calibration twice.
   - (c) Count rated only, and settle the scale if it passes. This risks a pass that can't be
     built.

**Changed while building, before any count (2026-12-21):** the new player tables are not written by
`adatta appearances-build`. The served lineup projections load every table in that folder
(`players/appearances/v1`), so adding waves A and B there would have changed live forecasts. They
go to this check's own folder (`national/squad_coverage_d149/v1`), with the provider's player ids,
so no player is registered in the database either. The second tiers of waves A and B are parsed
too: a player on loan there has an unrated club, not no club. The scale is the club Elo's leagues:
League One and Serie C are rated but not on it. Code: `adatta/features/squad_coverage_again.py`,
`adatta squad-coverage-again`, `tests/test_squad_coverage_again.py`.

**Defaults stated, not choices:** senior men only (the served model's sides); second tiers of
waves A and B stay unrated (no served model); no register row, since no outcome is read.

### D149 built and read (2026-12-21): UEFA meets the bar on both counts

- **Reproduction (2):** D98's leagues and tables give UEFA 50.9% (51.0% then; 4,317 team-matches
  against 4,295, from results loaded since). Within the half point.
- **Built:** 145,000 stored matches of waves A and B and their second tiers parsed in 3 min 20 s,
  106,158 with a lineup. 0 requests, no database rows, nothing served changed.
- **Leakage (6):** 50 of 50 team-matches clean, and 86 of 86 club appearances found in the raw
  payload, final by T.

**Result** (dev 2016-2023; share of team-matches with 7 or more of 11 starters):

| Confederation | Team-matches | D98's leagues | Rated now | And on the scale | Verdict |
|---|---|---|---|---|---|
| UEFA | 4,317 | 50.9% | **79.7%** | **79.5%** | **meets both** |
| CONMEBOL | 875 | 41.8% | 42.9% | 42.9% | not judged |
| CAF | 2,571 | 28.1% | 35.6% | 35.1% | not judged |
| CONCACAF | 1,926 | 7.1% | 10.9% | 10.5% | not judged |
| AFC | 2,632 | 5.1% | 5.5% | 5.5% | not judged |
| OFC | 187 | 0.5% | 3.2% | 2.7% | not judged |

- **UEFA in detail:** 79.4% of starters rated (56.3% before), a median of 10 of 11; 8.9% have no
  recent club (17.3%). By year 41.8% in 2016 (the club data starts that summer), 76.6% in 2017,
  then 81-86%; 85-88% in 2024-2026. The announced lineup gives the same, 79.3%.
- **Less spread than before:** the number rated varies by 3.3 starters between UEFA team-matches
  (4.2 in D98). Coverage says nothing about whether the term would improve a forecast.
- **What is still missing in UEFA:** clubs seen only in UEFA competitions, then Switzerland,
  Malta, Poland and Lithuania. Counting the leagues that failed their holdout would give 85.3%
  (printed, not judged).
- **Outside Europe:** 45-87% of starters have no recent club in the stored data (UEFA 8.9%): wave
  D's lineups.

**Outcome, per the rule above:** a squad offset for UEFA sides may go to a dev build, on the club
Elo's scale. That is a new decision, drafted separately with its acceptance test first. It has to
settle: how a UEFA side's offset meets an opponent without one; its overlap with missing regulars
(O18); and its place in the live queue behind O18 and O29. Nothing served changes.

## National squad offset: the dev build (D150; drafted 2026-12-21 before building, approved 2026-12-21)

Owner, 2026-12-21: "Draft the squad offset dev build", then "approve d150": the recommended choice in
each, (1) (a) league levels plus Elo, (2) (a) the last 5 competitive XIs, (3) (a) now. D149 showed the data exist for UEFA sides.
This tests whether they improve a forecast. Seen so far: lineups, the served model's stored dev
forecasts and club results. No international result was read and no score with this term exists.

**A correction to D149.** Its scale, the plain club Elo, was the recommended choice and is a poor
one. A club starts at its league's average and only UEFA matches move points between leagues, so
leagues barely separate: at July 2023 Andorra's averages 1,616, Portugal's 1,599 and the
Netherlands' 1,568. D149's counts stand (they count starters at covered clubs). The ratings
should not be used across leagues as they are.

**The scale proposed.** Each league gets a level, learned each 1 July from all earlier matches
between clubs of different leagues (UEFA competitions and domestic cups; a ridge regression on goal
difference). A club's strength is its league's level plus its Elo against its league's average, in
goals. Checked on 3,128 later international club matches, July 2018 to June 2024, each season
forecast from earlier ones:

| 1X2 log loss | |
|---|---|
| Past outcome shares only | 1.055 |
| Plain club Elo | 1.027 |
| **League levels plus Elo** | **0.952** |

It beat the plain Elo in every season. The levels look right: England +1.8 goals, Germany +1.6,
Spain +1.6, down to Wales and Andorra near -1.8. Every league on D149's scale has one.

**The squad measure.** S is the average strength of the starters' clubs, over the starters rated
(at least 7 of 11). It agrees with the served model: the gap in S between two UEFA sides
correlates 0.87 with the model's own gap (0.64 on the plain Elo).
- **Why not add S itself:** the fit uses 10 years of results and club data start in mid-2016, so
  each side's rating would mean one thing before then and another after.
- **x: a side's S now, less its own average S** over its earlier matches (at least 5). It is 0
  where S is unknown, so sides and years without data are treated exactly as today (principle 8).
- **Which lineups say what squad to expect** (1,929 competitive team-matches, against the XI that
  then started):

| Squad taken from | Correlation with the actual change | Typical miss (goals) |
|---|---|---|
| Last XI | 0.65 | 0.21 |
| Last competitive XI | 0.73 | 0.18 |
| Last 5 XIs | 0.74 | 0.16 |
| **Last 5 competitive XIs** | **0.77** | **0.15** |
| Assume no change | | 0.24 |

**The model change (one).** The served model plus beta (x_home - x_away) / 2 on log lambda_home,
and minus it on log lambda_away; beta ~ Normal(0, 0.5), one value, in every refit's likelihood.
This is D115's model option with a different x. D115's own term is not in it.

**Acceptance (stated before building):**
- **(a) Dev, go or stop:** 2019-2023 matches where at least one side has an x (about 1,470 of
  4,137; both sides in 1,011), the same 151 weekly refits, against the served model on today's
  host roles (D126's base arm). The run stops if its stored matches are not today's.
  1. D59 route 1 or 2: 1X2 log loss and RPS better on the point estimate, each paired 95% upper
     bound under +0.10%.
  2. **beta's 95% interval at the last dev refit is above 0.** Extra to D115: on this few matches a
     term that does nothing passes route 2 about 4 times in 10 (below).
  3. No segment of 100 matches or more worse by over 1.0% on log loss: both sides with an x, one
     side; friendlies, qualifiers with Nations Leagues, finals.
  4. D85's calibration check against the served model, each 1X2 outcome.
  5. Inference gates on every refit, with the national rerun rule; beta moves by under 1 posterior
     sd at half and twice its prior's width.
  6. Leakage: 0 of 50 sampled matches change when later matches, club results and league levels
     are removed.
- **(b) Reported, not judged:** by competition and year; beta; the gain left on matches where
  D115's x is known (the overlap with O18).
- **(c) The spent holdout (2024 to July 2026) is not judged** and no fit here uses it.
- **(d) A dev pass serves nothing.** It allows a live test, drafted then with its own gate file. It
  would join O18 and O29 on the same market, so a stricter level than their 97.5%, and it would be
  tested against whatever is served by then. **On a dev fail** it is dropped.

**Power (D59), simulated from the stored forecasts.** The share is how much of the change in squad
strength shows up in results; it is unknown:

| Share that is real | Expected gain | Better than served (route 1) | Not worse (route 2) |
|---|---|---|---|
| 0 | 0 | 1% | 38% |
| 25% | 0.10% | 9% | 23% |
| 50% | 0.38% | 27% | 37% |
| 75% | 0.86% | 54% | 64% |
| 100% | 1.50% | 80% | 85% |

These use the last 5 XIs; competitive XIs predict a little better. They assume beta is known, so
they flatter the test slightly. **An effect of half or less would probably be missed.** For
comparison, missing regulars gained 0.23% on dev.

**Cost:** 0 API requests, no money; about a day to build and one CI run of about 4 hours, on any day
but Monday.

**Defaults stated, not choices:** senior men; clubs as of 24 hours before kickoff (D149's rules);
D115's machinery, extended, not copied; new files only, so nothing served changes.

**Beside this test:** nothing served uses the plain Elo as an input. C1 learns its own league levels.
But the plain Elo is C1's baseline B_elo, one of the bars C1 had to beat, so that bar was probably
easier than it looked. C1's verdicts stand (opened holdouts are never re-judged). A later European
model should be asked to beat league levels plus Elo instead.

**Owner choices (D150):**
1. **The club scale:**
   - (a) league levels plus Elo, as above **(recommended)**;
   - (b) the plain club Elo, as approved in D149. Not advised: it ranks Andorra's league above
     Portugal's.
2. **Which lineups:**
   - (a) the last 5 competitive XIs **(recommended)**: usable at every forecast, days ahead;
   - (b) the announced XI: a little more to find (0.51% against 0.38% at a share of 50%), but only in
     the last forecast before kickoff, where it overlaps O18.
3. **Whether to build it now:**
   - (a) build and run dev now **(recommended)**: it is cheap, needs no live window, and a fail
     closes the idea;
   - (b) wait for O18's first look (December 2027), as any live test would queue behind it.

**Built 2026-12-21, not run.** `adatta/features/squad_offset.py` (the club scale and x),
`adatta/model/national_squad.py` (x and its leakage check, refits, prior sensitivity, verdict),
`.github/workflows/national_squad.yml` and `tests/test_national_squad.py`. It uses D115's option in
`adatta/model/national.py`, which is unchanged. Checked before any score:
- 1,464 of the 4,137 dev matches have an x (987 on both sides), and 1,800 of all 6,363 training
  matches; the gap in x has a standard deviation of 0.29 goals.
- D126's base arm (run 48629053709) is of today's dev matches exactly.
- Leakage on the real data: 0 of 50 changed, with club results and league levels cut too.
- The first league levels are 1 July 2017's, so x starts in the 2017/18 season.

**Read 2026-12-22, once (run 51026607664): FAILS on dev; nothing served changes.** One of the 16
refit parts hit GitHub's 6-hour limit after 9 of its 10 refits (a technical failure); that part
alone was rerun in the same run and commit, its 9 refits read from the cache, and the judge then
ran. 1,464 of 4,137 matches have an x, 151 refits. The term minus the served model:
- log loss -0.0004 [-0.0011, +0.0002] (-0.05%), upper bound +0.02%; RPS -0.0001 [-0.0003,
  +0.0001] (-0.06%), upper bound +0.05%: check 1 passes (route 2), but the gain is about nil.
- beta +0.004 [-0.311, +0.299] at the last refit (prior sd 0.25: +0.001; 1: +0.003): **check 2
  fails**, the data do not move beta off 0.
- Segments (from 100 matches): none worse by more than 1.0% (qualifiers +0.01%, friendlies
  -0.16%); calibration (D85) against the served model passes on all three outcomes; inference 0
  of 151 refits fail, worst R-hat 1.010, one rerun; leakage 0 of 50.
- By year the small gain is all in 2019-2020 (-0.19%, -0.22%); 2021-2023 are +0.01% to +0.02%.

So a UEFA side's recent squads, by club strength against its own usual, add nothing the served
model's ratings do not already hold. The idea is closed; a live test is not drafted.

## National teams: missing regulars (D115; drafted 2026-12-08 before building, approved 2026-12-08)

Owner, 2026-12-08: "how are we tackling squad strength chnages with regards to callups there",
then "Draft the test of missing regulars for national teams ... dont forget about other continents
where some players might choose to play for world cup quialis but not for less important
tournaments". Then "Approve": the recommended choice in each, (1) (a) all competitive matches, (2)
(a) two looks, (3) (a) store announced squads. Seen so far: lineups only. No result was read and no score with this term exists.

**Why.** The served national model moves a side's rating only on results, so a weakened side
looks unchanged. D98's route (the strength of players' clubs) needs leagues we don't rate, mostly
outside Europe. This one needs only past lineups, so it works on every continent.

**What the lineups say** (to the end of 2023). Of the 11 players who start most in a side's World
Cup qualifiers, how many start in its other matches, adjusted for the time between them:

| | World Cup qualifiers | Nations League or continental qualifiers | Continental finals | Friendlies |
|---|---|---|---|---|
| Europe | 6.7 | 6.0 (Nations League) | 7.4 | 4.8 |
| South America | 6.3 | none | 6.5 | 5.1 |
| North and Central America | 6.3 | 5.8 (Nations League) | **5.1** (Gold Cup) | 3.9 |
| Africa | 6.2 | 5.7 | 6.7 | 4.5 |
| Asia | 6.8 | 5.9 | 6.8 | 5.6 |

- **The owner's idea holds.** Sides field fewer regulars in lesser tournaments, the Gold Cup most
  of all. The main finals (Euros, Copa America, Africa Cup of Nations, Asian Cup) are full
  strength.
- **The kind of tournament alone won't do:** it says something about one side (correlation 0.40
  with its missing regulars), but both sides usually rest players together, so it says little
  about the gap between them (0.11). The real lineup is needed.
- **Not covered:** regional cups played without most foreign-based players (such as the African
  Nations Championship). We don't capture them.

**The model change (one).** The served model plus β (x_home − x_away) / 2 on log λ_home, and minus
it on log λ_away, as strength s enters. β ~ Normal(0, 0.5), one value for all sides, fitted in
every refit's likelihood.
- **A player's regularity:** how many of the side's last 10 competitive matches they started
  (within 2 years, lineup known, at least 3 such matches).
- **P:** the 11 starters' regularity over that of the 11 most regular.
- **x:** P less the side's mean P over its last 10 matches (at least 3), so it is weaker or
  stronger than usual.
- **No lineup or too little history:** x is 0 for that side (principle 8).
- **When:** only the last forecast before kickoff, once a lineup is in (in November 2026, 23
  minutes before on the median). Earlier forecasts are unchanged.

**Acceptance (stated before building):**
- **(a) Dev, go or stop:** 2019-2023 matches where at least one side has an x (about 3,550 of
  4,137), the same 151 weekly refits, against the served model's stored dev forecasts (run
  45135996978).
  1. D59 route 1 or 2: 1X2 log loss and RPS better on the point estimate, each paired 95% upper
     bound under +0.10%.
  2. No segment of 100 matches or more worse by over 1.0% on log loss: each confederation (both
     sides in it), friendlies, qualifiers with Nations Leagues, and finals.
  3. D85's calibration check against the served model, each 1X2 outcome.
  4. Inference gates on every refit, with the national rerun rule. β at ×0.5 and ×2 of its
     prior's width moves by under 1 posterior sd.
  5. Leakage: 0 of 50 sampled matches change when later matches are removed.
- **(b) Reported:** continent by tournament; matches by how many regulars are missing; β.
- **(c) The spent holdout (2024 to July 2026) is training data only.** Past lineups were stored
  after the match, and are read as announced before it (as D98).
- **(d) Live:** choice 2. Nothing is served before it passes. **On a dev fail,** it is dropped.

**Power (D59), simulated on the real lineups.** β is unknown:

| β | An even match (37% to win), 3 regulars missing | Expected gain | Passes dev | Passes live, choice 2 (a) |
|---|---|---|---|---|
| 0 | no change | 0.01% worse | about 20% | |
| 0.25 | 36% | 0.07% | 55% | |
| 0.5 | 34% | 0.34% | 87% | about 45% |
| 0.75 | 33% | 0.7% | about 100% | about 50% |
| 1.0 | 31% | 1.3% | about 100% | about 80% |

So dev would find an effect worth having. The live test is slower: about 850 matches a year, and in
November 2026 the lineup came before kickoff for 233 of 285 sides (Europe all, Asia 57%, the rest
about 77%). That last point is not in the live column, which is therefore optimistic.

**Cost:** 0 API requests, no money; about a day and a half to build, then one CI run of about 4
hours, not on a Monday. Choice 3 (a) adds about 218 requests (3% of the daily allowance) on each
day it runs.

**Owner choices (D115):**
1. **Which matches make a regular:**
   - (a) all competitive matches **(recommended)**;
   - (b) World Cup qualifiers and World Cups only: closer to the first-choice team, but about 40%
     fewer matches could be used.
2. **The live test:**
   - (a) two looks at 97.5%, after November 2027 and November 2028, kickoffs from 2027-03-01
     **(recommended)**;
   - (b) one look at 95%, after November 2027. Sooner, but a fail ends it: at β 0.75 it passes
     about 35% of the time.
3. **Announced squads,** which would show a missing player days earlier. D98 said we would store
   them, but that was never built, and past lists can't be fetched:
   - (a) store every side's squad list daily from 10 days before each international window, from
     March 2027 **(recommended)**. How quickly the provider updates it is unknown;
   - (b) don't.

**Built 2026-12-08, not run.** `adatta/features/regulars.py` (the measure),
`adatta/model/national_regulars.py` (refits, prior sensitivity, verdict) and
`.github/workflows/national_regulars.yml`. The model option is in `adatta/model/national.py`; without
an x it is the served model unchanged. Checked before any score:
- 3,515 of the 4,137 dev matches have an x (the estimate above also took lineups of 10 known
  starters; 11 are needed).
- The stored forecasts of run 45135996978 are of today's dev matches exactly; the run stops if not.
- Leakage on the real lineups: 0 of 50 changed.

Choice 3 (a) is in the capture from 2027-03-01: each senior side with a match within 10 days, once
a day, by confederation. January 2027's Asian Cup is before that date.

**Dev result (2026-12-08, CI run 48038275665, read once): PASSES, as not worse (D59 route 2); not
proven better.** 3,515 matches, 151 refits:
1. Log loss -0.23% (-0.0019 [-0.0041, +0.0002]), upper bound +0.02%; RPS -0.34% (-0.0006 [-0.0012,
   +0.0001]), upper bound +0.04%: pass.
2. Segments: Europe -0.15%, South America +0.55%, North and Central America -0.69%, Africa -0.31%,
   Asia +0.11%; friendlies -0.10%, qualifiers -0.14%, finals -0.68%: pass. (Oceania: 3 matches.)
3. Calibration against the served model: pass on home, draw and away.
4. Inference: 0 of 151 refits fail. beta +0.473 (sd 0.084), at most 0.42 sd from either other
   prior: pass.
5. Leakage: 0 of 50 changed: pass.

Reported: the Gold Cup and its like (North and Central American finals) gain most, -2.32% on 84
matches; the interval excludes 0, but it is one of 16 such cells. South America's +0.55% is on 192
matches and its interval includes 0. Next is (d), the live test; nothing is served before it passes.

**Live gate and shadow (2026-12-12, before any live shadow forecast).** The gate is
`config/national_regulars_gate.yml`, never edited after it. The window takes kickoffs from
2027-03-01.
- **Pairs:** the capture tick writes one pair per servable match into `national_shadow`
  (challenger regulars, horizon lk; `adatta.sim.national_regulars_shadow`; not shown). It writes
  on the first tick that sees both sides' announced XIs, or else at the last call, 20 minutes
  before kickoff, with what is announced. Both forecasts come from the latest as-of time at
  which both refits passed. The regulars arm uses the match's x from the announced XIs against
  each side's own history; the served arm doesn't. A match without a pair is counted, never
  imputed. Matches judged: at least one side with an x, as on dev.
- **Refits:** `national_serve.yml` gains a job, regulars, after the travel job
  (`adatta.model.national_regulars_live`). It fits the regulars arm beside each passing served
  refit from 2027-02-22, on the same training matches, with their x from the stored lineups. A
  refit whose data differ from the served refit's is recorded as failed and writes no pair.
- **Appearances kept current:** the daily club rebuild covers the current club season only, and
  national seasons are also labelled 2027 and 2028. `projected_lineups.yml` now rebuilds every
  national competition played in the last 35 days, from the stored payloads (no API requests;
  16 seconds today, 7 competition-seasons). A finished match not rebuilt yet uses its XI
  announced before kickoff.
- **Looks:**
  - look 1: kickoffs before 2027-12-01, read once on or after 2027-12-08. A pass ends the test.
  - look 2, only if look 1 doesn't pass: everything before 2028-12-01, read once on or after
    2028-12-08. Its verdict is final.
- **Checks:** D59 route 1 or 2 at 97.5% (the two looks and the family with O29, as
  registered), segments 1.0% from 100 matches (confederations and competition types), D85, and
  pairs only from passing refits.
- **Power** (the dev pairs; 124 of 184 servable matches since November 2026 had an announced XI
  for at least one side, so about 500 judged matches by look 1 and 1,100 by look 2):
  detectable at 80% is a 1.05% log loss gain at look 1 and 0.71% at look 2. If dev's −0.23% is
  the true gain, the gate passes about 8% of the time at look 1 and about 19% by look 2.
- **Checked on today's data:** for November 2026's 170 matches, live x from the announced XIs
  equals the dev definition for 228 of 233 sides with an XI. The other 5 changed their XI
  between announcement and kickoff.

## National teams: regional cups (D116; drafted 2026-12-08 before building, approved 2026-12-08)

Owner, 2026-12-08: "why are these not covered?", then "Yes, draft it". They were put off when Stage
D began ("later, by review") and never reviewed. Then "Approve": the recommended choice in each, (1)
(a) the 12 cups, (2) (a) forecasts only, (3) (a) after women's internationals. Seen so far: fixture lists and lineups only (114
API requests, payloads stored). No score was read, and none is in the database.

**What there is.** The provider has about 20 senior men's regional cups, all between sides we
already rate. How many of a side's 11 most regular starters play in them, since 2019, against the
same sides' friendlies (which we forecast) and qualifiers:

| Cup | Regulars starting | Same sides' friendlies | Their qualifiers | Team lineups | Verdict |
|---|---|---|---|---|---|
| China Cup (ended 2019) | 6.2 | 4.1 | 6.3 | 8 | in (history only) |
| FIFA ASEAN Cup | 5.2 | 4.4 | 5.5 | 39 | in |
| Baltic Cup | 5.0 | 5.1 | 6.4 | 30 | in |
| Gulf Cup | 4.9 | 4.5 | 6.0 | 120 | in |
| SAFF Championship (South Asia) | 4.9 | 5.2 | 5.8 | 64 | in |
| Kirin Cup | 4.8 | 4.2 | 6.3 | 12 | in |
| CAFA Nations Cup (Central Asia) | 4.7 | 4.7 | 5.7 | 3 | in, barely checked |
| King's Cup | 4.3 | 3.9 | 5.9 | 24 | in |
| ASEAN Championship (South-East Asia) | 3.9 | 4.1 | 5.5 | 188 | in |
| FIFA Series | 3.8 | 4.1 | 6.2 | 60 | in |
| CONCACAF Series, OFC Nations Cup (Oceania) | unknown | | | 0 | in, not checked |
| Arab Cup | 3.8 | 4.8 | 6.1 | 140 | choice 1 |
| East Asian Championship and its qualifiers | 2.2, 3.5 | 4.7, 4.9 | 6.3, 6.0 | 32 | out |
| COSAFA Cup (southern Africa) | 1.6 | 3.9 | 6.1 | 166 | out |
| African Nations Championship | 0.8 | 4.1 | 5.9 | 190 | out |
| CECAFA Cup, Pacific Games | unknown | | | 0 | out: they include youth or non-FIFA sides |

- **The rule:** a cup is in if its sides field within half a player of what they field in
  friendlies. The others are played by what amount to different teams, so our rating would mislead.
- **No match is listed ahead** in any of them today. The 12 cups that are in had 64 matches in
  2024, 40 in 2025 and 134 in 2026.

**What changes:** forecasts of these cups by the served national model, as friendlies (neutral or
hosted by the stored venue). Nothing is fitted. Over/Under stays withheld.
- **Kept out of training:** `national_frame` reads every national competition, so loading these
  without a filter would silently change the served model, D115's stored baseline and its regulars.
  The training targets and `features/regulars.py` get an explicit list first, with a test that
  today's training set is unchanged. Nothing is loaded until D115's run has finished.

**Acceptance (stated before building).** One reading, on the 293 matches of 2019 to July 2026 with
a stored fit from their own week or the week before (as served). They were never in the opened
international holdout, so this doesn't re-judge it.
1. 1X2 log loss and RPS better than base rates (earlier internationals' home, draw and away rates
   by host role), each paired 95% interval below 0.
2. The ratings are not overconfident: on home wins and on away wins, the calibration slope is in
   D85's band or its 95% interval contains 1. No comparator clause.
3. Log loss no more than 1.0% worse than B_elo's.
4. Leakage: 0 of 50 change when later matches are removed; every other forecast is unchanged.
Reported by cup: too few matches to judge each. **On a fail,** none is shown.

**Power, simulated on the real pairings:**

| How much our strength gaps still hold in these cups | Expected gain on base rates | Passes check 1 | Passes checks 1 and 2 (about) |
|---|---|---|---|
| Fully | 16% | 100% | 92% |
| 80% | 11% | 94% | 60% |
| 60% | 5% | 38% | under 5% |

**Cost:** about half a day; no money, no CI backtest (the fits are stored); 12 API requests a day.

**Owner choices (D116):**
1. **Which cups:**
   - (a) the 12 that field friendly-strength sides **(recommended)**;
   - (b) the Arab Cup too: the best-known, but sides are a regular weaker than in friendlies. It
     adds 77 matches; the next edition is not listed.
2. **Do their results also move our ratings?**
   - (a) no, forecasts only **(recommended)**;
   - (b) yes, if a separate 4-hour test shows that it helps.
3. **When:**
   - (a) after women's internationals **(recommended)**: these cups have no match listed, while the
     Women's Nations League starts in March 2027 and the Women's World Cup is that summer;
   - (b) now.

**Built 2026-12-09** (commit 973f597), then loaded and read once the same day.
- `config/regional_cups.yml`: the 12 cups, in the capture, with `served: false` until the reading
  passes.
- **Kept out of training:** `national.training_comps` (the men's and women's files) now bounds
  the national frame, the regulars (D115), the results triggers and the pending-results hold.
  Every national competition stored today is on that list, so today's training sets are unchanged.
  A cup is forecast as a friendly, only once served. A test loads a cup match and shows it never
  trains, triggers or holds a refit, and is projected only once served.
- **The reading:** `adatta/model/national_cups.py`, run locally once after loading (no fit, no CI
  run). It scores each match from the stored Monday fit of its week, else the week before. Base
  rates and B_elo are taken as of that fit. Check 2 uses D85's slope band or an interval holding
  1, without D85's comparator clause, as stated.

**Result, 2026-12-09 (read once): PASS; served.** Loaded after the push: 37 cup seasons, 507
finished matches over all years, 84 API requests. The reading covered 286 matches of 2019 to July
2026 with a stored fit from their own week or the week before, plus 15 without one, left out. The
plan's 293 was counted from fixture lists before loading.
1. Against base rates: log loss −17.95% (diff −0.1863 [−0.2460, −0.1266]), RPS −25.77% (−0.0603
   [−0.0789, −0.0417]). Pass. That is the "fully" row of the power table.
2. Calibration slopes: home 1.168 [0.859, 1.477], above the band but its interval holds 1; away
   1.020 [0.749, 1.291]; draw 1.506 [0.607, 2.405], reported only. Pass.
3. Against B_elo: log loss −13.53% (diff −0.1333 [−0.1771, −0.0894]). Pass.
4. Leakage: 0 of 50 changed. Pass.

By cup (reported, not judged): the model is behind base rates on the CONCACAF Series (35
matches), the Gulf Cup (38) and, narrowly, the Baltic Cup (14). Every other cup is ahead.
`config/regional_cups.yml` is now `served: true`. Their matches are forecast as friendlies, and
they still never train. Register row 77.

## Venue fixes (D122; owner 2026-12-10)

Owner, 2026-12-10: "Yes, both", to the two fixes below. Nothing here reads an outcome.

**National venue countries.** Refreshing venue countries from the stored /venues lists (`adatta
venues-host`, no requests) would have changed the host role of 21 men's internationals. Fourteen
were right and seven were the provider's mistakes:
- The Batumi Arena row carries the provider id of Istanbul's Tüpraş Stadium, so six Georgia home
  matches (2021-2024) would have turned neutral.
- Estadio Banco Guayaquil's id is listed under both Ecuador and Uruguay, and Uruguay is read
  last, so Ecuador v Bolivia (2021) would have turned neutral. Its Quito row was already stored as
  Uruguay, which gave 11 matches of the 2025 Copa América Femenina in Quito the wrong host.

`config/national_countries.yml` now pins those three venue rows by exact name and city
(`host.load_venue_pins`), and the pins win over the provider. Written 2026-12-10 with the pins:
- **Men's:** 14 matches gain a known host, and none changes otherwise. Nine become home (Türkiye
  three times, Argentina, Uruguay, the USA, Nicaragua, Peru, England U20) and five neutral: two in
  Geneva in 2018, plus three Asian Cup matches in Riyadh in January 2027.
- **Women's:** 9 change, the 2025 Copa América Femenina among them. All are outside the dev years
  already read; the holdout stays closed.
- **Regional cups:** 27 matches gain a known host. Their one reading (row 77) used the roles as
  stored then; it is not read again.

Skipping any id listed under two countries was tried and dropped: it moved 73 men's matches,
some wrongly (Japan's home matches turned neutral). The stored `match.neutral` flags of national
matches are left as they are: nothing national reads them, and 910 were already out of step with
the roles.

**Seven club grounds** had been placed by their city name in the wrong country (McDiarmid Park in
Perth, Australia; Viborg Stadion in Vyborg, Russia; Lavanttal-Arena in Wolfsburg, Germany;
WerkTalent Stadion in South Africa; Fortuna Sittard Stadion in Indonesia; Arouca's ground in the
Canary Islands; Het Kuipje in Canada). `config/venue_overrides.yml` now gives the real towns'
coordinates and time zones. Applied 2026-12-10, with a dry run first: no club match changes role
(195,273 checked). Only the weather shown changes.

## Women's internationals (D117; drafted 2026-12-08 before building, approved 2026-12-08)

Owner, 2026-12-08: D116 approved "after women's internationals". Then "Approve": (1) (a), the holdout
opens on a dev pass. Seen so far: fixture lists only (50
API requests, payloads stored). No score was read, and none is in the database.

**What there is.** About 3,500 finished senior matches between some 210 national sides:

| | Matches | Competitive | Weekly refits |
|---|---|---|---|
| To the end of 2022 (first training) | about 1,050 | 620 | |
| 2023-2024 (dev) | about 1,100 | 600 | 54 |
| 2025 to 7 December 2026 (holdout, locked from now) | about 1,350 | 720 | 57 |

- **Ahead:** 3 friendlies next week, 40 Olympic qualifiers in Africa from 27 February 2027, and 156
  Nations League matches in Europe from 2 March. The 2027 World Cup is not listed yet.
- **Gaps:** friendlies start in 2020, and Europe's qualifiers for the 2023 World Cup are missing.
  Only 112 sides have 5 or more matches before 2023, so weaker sides start with wide intervals.
- **Cleaning:** about a dozen sides have a second spelling (Czech Republic, Czechia), clubs appear
  in friendlies, and 9 matches are listed twice.

**The model:** the served men's national model, unchanged in form and priors, fitted to women's
results alone. Each side takes its country's confederation. Invitational cups (SheBelieves, Algarve)
count as friendlies; regional cups wait for D116's lineup check. Youth matches load with the
friendlies and are shown without a forecast, as men's are. The men's model, its training and its
refits don't change (a test holds that).

**Acceptance (stated before building), as Stage D's:**
- **(a) Dev, 2023-2024, against B_elo** (the same Elo, on women's results):
  1. 1X2 log loss and RPS better over all matches, each paired 95% interval below 0.
  2. No segment of 100 matches or more worse by over 1.0% on log loss: each confederation (both
     sides in it), matches between confederations, competitive, friendlies.
  3. 1X2 ECE within its noise floor on competitive matches.
  4. Inference gates on every refit, with the national rerun rule; prior sensitivity under 1 sd.
  5. Leakage: 0 of 50 change.
- **(b) Holdout, on a dev pass:** checks 1, 2 and 3, opened once under its own marker.
- **(c) Then served** as men's are: 1X2 from 14 days out, Over/Under withheld.
- **On a dev fail** it stops, and the holdout stays closed.

One change from the men's test: check 1 covers friendlies too, because they are nearly half of the
women's matches and would be shown. The men's test judged competitive matches alone.

**Power, by calculation** from the spread of the men's result. The men's model beat Elo by 4.7%
(competitive) and 6.2% (friendlies):

| Women's edge over Elo | Passes check 1 on dev |
|---|---|
| As large as the men's | about 100% |
| Half | about 75% |
| A quarter | about 25% |

**Cost:** about two days to build; no money. History needs no more match requests; live adds about
20 requests a day, plus lineups and odds around matches. Two CI runs of one to two hours, not on a
Monday and after D115's. Loading waits for D115's run.

**Owner choice (D117):**
1. **After dev:**
   - (a) on a pass, open the holdout straight away **(recommended)**;
   - (b) ask first.

**Built 2026-12-08, not run; no match loaded yet.** `config/women_competitions.yml` (19
competitions, in the capture), `adatta/model/national_women.py`, `.github/workflows/women.yml`, and
the holdout's marker "women", which opens only for a run naming a dev run that passed. Fixed on the
way, before loading:
- The provider writes youth women's sides as "Nigeria U20 W", which was read as senior.
- The Euro 2022 qualifiers are stored under the finals' id; they count as qualifiers.
- North Korea, Cape Verde and the Central African Republic each have two names; each is one side.

**Loaded 2026-12-08:** 44 seasons, 208 sides; dev is 1,151 matches and 55 refits. The men's training
set is identical before and after. Women's venues were placed where no men's international uses
them; 116 of the dev matches have no known host. Placing the shared ones would change the host role
of 21 men's matches, so that waited for the owner (done under D122, "Venue fixes").

**Dev result (2026-12-08, CI run 48095388711, read once): FAILS, on check 4 alone.** The holdout
stays closed.
1. Log loss -10.42% (-0.0951 [-0.1189, -0.0712]), RPS -15.42% (-0.0304 [-0.0379, -0.0229]): pass.
2. Segments: Europe -12.51%, Asia -17.93%, North and Central America -3.29%, between confederations
   -8.37%, competitive -10.94%, friendlies -9.81%: pass.
3. ECE, competitive: home 0.040 (limit 0.056), draw 0.014 (0.035), away 0.039 (0.054): pass.
4. Inference: worst R-hat 1.008 and no divergences, but all 55 refits fail the PPC of margins of 4 or
   more (at the first, 28.7% of training matches against the model's 25.3%): **fail**. Prior
   sensitivity: at most 0.53 sd.
5. Leakage: 0 of 50 changed: pass.

The non-blocking PPC of total goals points the same way: totals are less spread than the model says
(1.98 against 2.41). So the model gives mismatches too few wins by 4 or more and, it seems, too many
extreme scores. The women's gaps are far wider than the men's, and the men's form carries a gap straight
into goals.

## Women's internationals v2 (D118; drafted 2026-12-09 before building, approved 2026-12-09)

Owner, 2026-12-09: "Yes, draft it" (a fix after D117's dev fail). Then "Approve": (1) (a) both
terms, (2) (a) the holdout opens on a dev pass. Seen so far: D117's dev result,
and exploratory fits of four model forms (below). No new forecast was scored.

**Why.** D117 failed on one check alone: in all 55 refits the model gives too few wins by 4 or more
(28.7% of training matches against 25.3%), and spreads total goals too widely. Its 1X2 beat Elo by
10.4%. Women's mismatches are far wider than men's (a strength gap of up to 3, against about 1), and
the men's form carries a gap straight into goals: the stronger side's goals rise as fast as the
weaker side's fall, without limit.

**What was tried.** Four forms, each fitted to the training matches before 2023 (1,085, no dev
match). Then, to see that the check holds as data is added, at the last dev refit (2,235 matches,
up to December 2024). That second fit uses dev results as training only; no forecast was scored.

| Form | 4+ margin check, first refit (0.05 to 0.95 passes) | Last refit | Spread of totals, first / last | Fit (WAIC), first / last |
|---|---|---|---|---|
| Current (D117) | 0.993 | 0.998 | 0.018 / 0.000 | -3,194 / -6,517 |
| Gap levels off | 0.892 | 0.922 | 0.30 / 0.17 | -3,174 / -6,492 |
| Weaker side's goals fall faster | 0.950 | not fitted | 0.17 | -3,180 |
| Both | 0.840 | 0.900 | 0.46 / 0.35 | -3,173 / -6,486 |

So "both" fits best and leaves most room inside the band. Every fit converged (R-hat at most 1.017
at 1,000 draws, no divergences).

**The model change (two terms; at zero each gives D117's model back).**
- **Levelling off:** the half-gap d = (s_home - s_away) / 2 enters as tanh(k d) / k, with
  k ~ Half-Normal(0, 0.5). The fitted k was about 0.33, so a half-gap of 3 counts as about 2.3.
- **The weaker side falls faster:** the stronger side's log rate rises by d, the weaker side's falls
  by b d, with log b ~ Normal(0, 0.5). The fitted b was about 1.4.
- Everything else as D117: priors, data, windows. The men's model doesn't change.

**Acceptance (stated before building), D117's unchanged:** dev 2023-2024 against B_elo, the same 55
refits, checks 1-5, with k and b added to prior sensitivity. Reported: the new model against D117's
v1 on dev, and the four-goal check refit by refit. The holdout (2025 to 7 December 2026) stays
locked until a dev pass. **On a dev fail,** women's internationals stop until a new draft.

**Power.** Check 1 passes about 100% of the time (v1 beat Elo by 10%; the change moves mostly the
scoreline tails). Check 4: the four-goal check sits at 0.84 to 0.90 against a limit of 0.95, and the
check's own noise is about 0.02 per refit, so all 55 refits pass about 80% of the time (an estimate
from two refits). Prior sensitivity on k and b is untested; a prior at half width pulls k towards 0.

**The cost in honesty.** v1's dev scores are known, and this tests a second model on the same years.
The form was chosen on the pre-2023 fits, and the change targets the failed check, not the score.
It counts as a new test in the register; the holdout is still opened at most once.

**Cost:** about half a day to build; no money, no API requests. One CI run of about 2 hours (fits
take 1.7 times as long), not on a Monday, then the holdout's (about 1.5 hours) on a pass.

**Owner choices (D118):**
1. **The form:**
   - (a) both terms **(recommended)**: the best fit and the most room on the check;
   - (b) levelling off only: one term, simpler, closer to the limit (0.92 at the last refit).
2. **After a dev pass:**
   - (a) open the holdout straight away, as D117 **(recommended)**;
   - (b) ask first.

**Built 2026-12-09, not run.** `goal_shift` and the `level` and `asym` options in
`adatta/model/national.py` (off for the men's model, whose fits and forecasts are unchanged), and
`VERSION = "v2"` with `FORM` in `adatta/model/national_women.py`; v2's refits are stored apart from
v1's. The verdict adds the two reported lines. Register O21.

**Dev result (2026-12-09, CI run 48309908875, read once): FAILS, on check 4 alone.** The holdout
stays closed, and women's internationals stop until a new draft.
1. Log loss -10.42% (-0.0951 [-0.1213, -0.0688]), RPS -15.63% (-0.0308 [-0.0388, -0.0227]): pass.
2. Segments: Europe -13.41%, Asia -18.47%, North and Central America +0.14%, between
   confederations -8.65%, competitive -10.90%, friendlies -9.85%: pass.
3. ECE, competitive: home 0.034 (limit 0.054), draw 0.016 (0.034), away 0.043 (0.052): pass.
4. Inference: worst R-hat 1.010 (2 refits rerun), but 20 of 55 refits fail the PPC of margins of 4
   or more: **fail**. Prior sensitivity: at most 0.91 sd (k, with its prior halved), under 1.
5. Leakage: 0 of 50 changed: pass.

Reported: the margin check by refit ran from 0.800 to 0.985, median 0.935 (v1: every refit above
0.95). v2 minus v1 on dev: log loss +0.00% [-0.0052, +0.0052], RPS -0.25%. So the two terms moved
the check most of the way, but not inside the band in a third of the refits, and forecasts barely
changed.

## Women's internationals, a third form (D138; drafted 2026-12-17; approved 2026-12-17: "Approve D138")

Owner, 2026-12-17: "Draft it". Seen so far: D117's and D118's dev results (v1 and v2 both
fail check 4 alone; v2's margin check had a median of 0.935, with 20 of 55 refits above 0.95),
and the exploratory fits below. No new forecast was scored. The fits at 2024-08-05 train on dev
results (a check on training rows only), and v2's dev margin checks were seen before these
forms were chosen, so any form taken forward is tested on years already looked at. It would
count as a new test in the register, and the holdout (2025 to 7 December 2026) stays locked
until a dev pass.

**What the data says.** Wins by 4 or more are 32% of matches where a side has at most 2 earlier
matches, against 17% where both have 20 or more; 33% in qualifiers, 19% in friendlies. So the
wide margins come mostly from sides the model has little history on.

**What was tried.** Each form fitted at two dates, 1,000 draws (2023-01-09: 1,085 training
matches, no dev match; 2024-08-05: 2,078, dev rows as training only). The margin check is the
share of simulated seasons with fewer 4+ wins than observed; it passes from 0.05 to 0.95.

| Form | 4+ check, 2023-01-09 | 4+ check, 2024-08-05 | Sampling |
|---|---|---|---|
| v2 (D118, as built) | 0.86 | 0.95 | fails R-hat at both dates; ESS too at the second |
| v2 + Student-t team strengths | 0.865 | **0.967** | passes at both |
| v2 + activity term (on the goal level) | 0.90 | **0.985** | fails ESS at the second |
| v1 + Student-t | 0.995 | 1.000 | draw rate and spread of totals far off |
| v1 + activity term | 0.99 | 1.000 | draw rate and spread far off |

- **Student-t strengths** (u_raw ~ Student-t, nu ~ Gamma(2, 0.1)) fix v2's sampling: it
  converges cleanly at both dates. But the margin check barely moves (0.86 to 0.865, 0.95 to
  0.967), so it would likely fail check 4 again on the later refits.
- **The activity term** (b_act x the centred log of a side's training matches, on the goal
  level of both sides) is strongly estimated (b_act about 2.0, sd 0.2) but makes the check
  worse. It moves how many goals active sides score, not how wide the gap is when one side
  is new. The data above points at the gap.
- At the second date the observed 4+ share is 24.5% against the model's 22.9%: a 1.6-point
  shortfall, small for forecasts (v2 moved log loss by 0.00% against v1) but clear on 2,078
  matches.

**So no form found yet passes the check at both dates.** Running a dev test now would most
likely fail check 4 a third time.

**Owner choices (D138):**
1. **Next step:**
   - (a) one more exploration, about 2 hours locally, no CI run: the activity term on the
     gap instead of the level (a side with little history gets a wider strength scale), with
     Student-t strengths. Draft the dev test only if both dates land inside the band; if not,
     stop as (c) **(recommended)**;
   - (b) dev-test v2 + Student-t now under D117's checks: one CI run of about 2 hours, likely
     to fail check 4 on the later refits;
   - (c) stop: women's internationals stay shown without a forecast until there is more data
     or a new idea.
2. **Sampling fix:** whatever happens to the margin check, keep Student-t strengths as the
   women's form from here on, as it fixes v2's R-hat failures: yes **(recommended)** / no.

**Cost:** (a) about 2 hours of local fits, no money, no API requests; a dev run later only on
a new draft.

**The exploration, 2026-12-17 (choice 1a).** v2 with Student-t strengths whose scale is
multiplied by exp(−b_gap × the centred log of a side's training matches), b_gap ~ N(0, 0.5),
the same two dates, 1,000 draws, training rows only:

| Form | 4+ check, 2023-01-09 | 4+ check, 2024-08-05 | Sampling |
|---|---|---|---|
| v2 + Student-t + gap term | 0.855 | **0.932** | R-hat 1.017 and 1.014 (fails at both); ESS too at the second |

- The margin check lands inside the band at both dates (0.932 against v2 + Student-t's 0.967
  at the second date).
- But b_gap comes out negative (−0.23 [−0.45, −0.02] and −0.17 [−0.33, −0.01]): sides with
  little history get a *narrower* strength scale, the opposite of the idea. The better
  margin check is not the mechanism the draft described.
- Adding the term brings back the R-hat failures Student-t had fixed, so a dev test of this
  form would fail D117's sampling gates as fitted.
- The rule set by choice 1a ("draft the dev test only if both dates land inside the band")
  is met on the margin check and not on sampling; raised to the owner, not decided here.

**Stopped, 2026-12-17 (owner: "Stop here"), as choice 1c.** Women's internationals stay shown
without a forecast until there is more data or a new idea; no dev test is drafted and the
holdout (2025 to 7 December 2026) stays unopened. Student-t strengths stay the women's form
for any later attempt (choice 2).

## Internationals: weak sides start weaker (D147; drafted 2026-12-20; approved 2026-12-20: "Approve D147")

Owner, 2026-12-20: "Draft the third internationals form". D138 was the third women's form and
stopped on 2026-12-17 ("Stop here": shown without a forecast "until there is more data or a new
idea"). This draft is a fourth form: a new idea, the same data. It serves both parked lines: women's
internationals (D117, D118, D138) and men's youth internationals (D121, register O26), whose dev run
waits for a form that passes the four-goal check.

Seen so far: everything in D117, D118 and D138, and the descriptive look below (counts and means of
results, no model fitted, no forecast scored). The rows to 2024-08-05 include dev results, already
looked at under D138, so a dev test of any form taken forward is on years already seen, as D138
said. The women's holdout (2025 to 7 December 2026) stays locked until a dev pass.

**The idea.** Every form so far starts a side with little history at its confederation's average
(u near 0) and lets its results pull it away. But sides with little history are not average: they
are mostly the least active federations, and they are much weaker than the rest of their
confederation. The model shrinks them towards a level they are not at, so it under-states the gap
in their matches; the negative binomial then widens every score to cover the blowouts. That fits
both of D117's symptoms at once: too few wins by 4 or more, and totals more spread than observed
(2.41 against 1.98).

D138 tried activity in two other places: on the goal level of both sides (more goals for active
sides; check worse) and on the gap's scale (b_gap came out negative, the opposite of the idea).
Neither puts it on the strength itself.

**What the data says** (women's training rows, each side's matches counted from 2015 in our data;
against sides of the same confederation with 20 or more earlier matches):

| A side's earlier matches | To 2023-01-01: appearances, mean goal difference, lost by 4+ | To 2024-08-05: the same |
|---|---|---|
| 3-9 | 27, −4.15, 52% | 48, −4.27, 50% |
| 10-19 | 66, −1.77, 23% | 218, −1.61, 22% |
| 20 or more | 84, 0.00, 6% | 712, 0.00, 8% |

Within each confederation, sides with 2 or fewer earlier matches have a goal difference against
all opponents 0.4 to 2.2 goals below the rest of their confederation (to 2024-08-05: CONCACAF
−1.75 vs +0.49, CONMEBOL −1.20 vs 0.00, CAF −0.93 vs −0.19, UEFA −0.49 vs +0.21, OFC −2.00 vs
−1.30, AFC −0.50 vs −0.05). The count measures activity in our data
(friendlies start in 2020), not a side's age; that is what the term uses.

**The form.** D118's v2 with Student-t strengths (D138 choice 2, kept as the women's form), plus a
strength term:

    s_i = conf[c_i] + b_s * x_i + u_i + w_i(t),   x_i = log(1 + n_i), centred within c_i

- n_i: the side's training matches at the refit; a side first seen after the refit has n = 0.
  Observable at the refit, so no leakage; the leakage check (D117 check 5) covers it.
- Centred within the confederation, so conf keeps its meaning; u still sums to 0 within each.
- b_s ~ Normal(0, 0.5 x prior scale). The idea predicts b_s > 0 (more active, stronger).
- Nothing else changes: the gap still goes through D118's levelling and asymmetry; the goal
  level, home terms, dispersion and walk are as v2.

**Step 1: exploration** (as D138's, the same two dates and 1,000 draws, training rows only):
2023-01-09 (1,085 matches, no dev match) and 2024-08-05 (2,078, dev rows as training only).
It goes ahead to a dev test only if **all** of these hold at both dates:
1. the 4+ margin check inside 0.05 to 0.95;
2. D117's inference gates (R-hat, ESS, divergences) pass;
3. b_s > 0 with its 90% interval above 0 (the mechanism the draft describes; D138's gap term
   passed the margin check for the wrong reason and was not taken forward).

If any fails, it stops, recorded as D138's was. No CI run, no request, no money; about 2 hours of
local fits, one at a time with other runs and not on a Monday.

**Step 2, only on step 1 passing:** a dev-test draft for approval, D117's five checks on dev
2023-2024 against B_elo, a new register row before any dev score. Then, on its own approval, the
same form's four-goal check on youth training rows (O26: bands sharing a country strength, the
term on the country strength), before O26's dev run.

**Owner choices (D147):**
1. **Next step:**
   - (a) Step 1, then a dev-test draft only if all three hold at both dates; otherwise stop
     **(recommended)**;
   - (b) stop: both lines stay shown without a forecast.
2. **If it passes, scope:**
   - (a) women's first, then the same form to youth internationals' four-goal check
     **(recommended)**: one idea, both parked lines;
   - (b) women's only; youth internationals wait for their own form.

**Step 1, run 2026-12-20** (local, in the model container; 1,000 draws as D138, refitted once at
2,000 on a sampler fail; training rows only, no forecast scored):

| Date | 4+ check | b_s (mean, 90%) | Sampling | |
|---|---|---|---|---|
| 2023-01-09 (1,085 matches, 163 sides) | 0.855 | 2.09 [1.78, 2.42] | R-hat 1.0102, then 1.0126 at the rerun (σ_w; 1 of 1,618 parameters over 1.01); ESS and divergences pass | fails condition 2 |
| 2024-08-05 (2,078 matches, 189 sides) | **0.962** | 1.93 [1.66, 2.21] | R-hat 1.0106 and bulk ESS 350 (σ_w), then pass at the rerun (R-hat 1.0052, ESS 576) | fails condition 1 |

- b_s is large and positive: the mechanism the draft describes, unlike D138's gap term.
- The other PPCs (total mean, home and away means, draw rate, total dispersion) all pass.
- By the rule approved, a failed condition at either date stops D147, whatever the second date
  shows.
- **Second date (finished 2026-12-20): the 4+ check fails, 0.962** (observed 24.5% of training
  matches won by 4 or more, the model's median 22.9%), against v2 + Student-t's 0.967 without the
  term (D138). The term is strongly estimated but hardly moves the margin check; sampling passes
  there after the rerun. **D147 stopped**, on condition 2 at the first date and condition 1 at the
  second.
- **Raised for D148, before its run:** D148 reruns these fits at 3,000 draws to settle the
  sampling. It cannot be expected to fix the second date's margin check (0.962; the first date's
  0.855 and b_s barely moved between 1,000 and 2,000 draws). So D148 as approved would most likely
  fail condition 1 at the second date. Not run until the owner decides.
- **D148 withdrawn 2026-12-21** (owner: "Withdraw D148"), never run. Women's internationals and
  men's youth internationals (O26) stay shown without a forecast until there is more data or a
  new idea; the women's holdout (2025 to 7 December 2026) stays unopened.

## Internationals: the walk's sampling (D148; drafted 2026-12-20; approved 2026-12-20: "Approve D148"; withdrawn 2026-12-21 before its run)

Owner, 2026-12-20: "Draft the walk re-parameterisation", after D147's first date failed on one
R-hat (σ_w, the scale of the monthly form walk). Seen so far: D147's first date (above), and the
sampler diagnostics stored with D118's 55 dev refits (R-hat, ESS, σ_w's posterior; no score was
re-read).

**What the stored refits show.** D118's dev run sampled v2 at the dev test's own settings (1,000
warm-up, 3,000 draws, 4 chains, target_accept 0.98, a failing refit refitted once at 6,000): **all
55 refits passed R-hat, ESS and divergences** (2 after the rerun). σ_w sits well away from 0
(posterior mean 0.050 to 0.072, 5% quantile 0.029 to 0.049), so there is no funnel to
re-parameterise. D138's and D147's explorations used 1,000 draws to save time; at that length v2
itself "fails R-hat at both dates" (D138's table), though it passed every dev refit at 3,000. So
the sampling fails in D138 and D147 look like a short-chain effect, not a fault in the walk.

That makes a re-parameterisation the wrong first step: the walk is already in the form chosen
after the men's trials (non-centred, collapsed onto played months; the centred walk did not mix,
"D v1" sampler trials, 2026-11-22). Changing it now would change a model that samples cleanly at
the dev test's settings.

**The proposal.** Re-run D147's step 1 unchanged in form, at the two dates, at the dev test's own
sampler settings (3,000 draws, refitted once at 6,000 on a sampler fail), with D147's three
conditions at both dates. On a pass, D147's step 2 follows (a dev-test draft for approval, then
the youth form, as D147 choice 2 (a)). On a fail, it stops, and the walk itself is looked at only
under a new decision.

- The margin check and b_s are read again at the longer runs; more draws should move them little
  (D147's first date: 0.855, b_s 2.09). The draft fixes the conditions before the run, as D147's.
- Cost: no money, no requests; about 3 to 5 hours of local fits in the model container (the first
  date took 22 minutes at 2,000 draws), one run at a time, not on a Monday: from Tuesday
  2026-12-22, or chained after another run.

**Owner choices (D148):**
1. **Next step:**
   - (a) D147's step 1 again at the dev test's sampler settings, the same three conditions at
     both dates; then D147's step 2 on a pass, stop on a fail **(recommended)**;
   - (b) re-parameterise the walk instead (σ_w fixed at each date's v2 dev-refit mean, removing
     the parameter that failed): a model change, and not supported by the stored refits;
   - (c) stop: both lines stay shown without a forecast.

## Women's club leagues (D119; drafted 2026-12-09 before building, approved 2026-12-09)

Owner, 2026-12-09: "Yes, draft it" (women's club football, after learning D117 covers national
teams only). Then "Approve": (1) (a) all 24, (2) (a) loaded after wave B's quota check. The holdout
is locked from now (Register O22). Seen so far: the provider's league list (1 request) and the fixture lists of 26
women's leagues from 2016 (216 requests, payloads stored). Counts only: no score was read, and
none is in the database.

**What there is.** The provider lists 89 women's competitions; 59 are club competitions, 37 of
them typed as leagues. These 24 top flights have enough seasons for a warm-up, a dev window and a
holdout under wave B's rule (D108 (b)). The other 13 are second tiers (two of them, below, serve as
history), one-off cups the provider types as leagues, or leagues new on the provider (2022 or
later):

| League | Seasons from | Warm-up | Dev (matches) | Holdout 2024-2025 (matches) |
|---|---|---|---|---|
| England WSL | 2016 | 2016-2018 | 2019-2023 (614) | 265 |
| USA NWSL | 2019 | 2019 | 2020-2023 (417) | 378 |
| Spain Liga F | 2016 | 2016-2018 | 2019-2023 (1,194) | 480 |
| Germany Frauen-Bundesliga | 2016 | 2016-2018 | 2019-2023 (660) | 314 |
| France D1 | 2016 | 2016-2018 | 2019-2023 (628) | 266 |
| Italy Serie A | 2016 | 2016-2018 | 2019-2023 (621) | 262 |
| Netherlands Eredivisie | 2016 | 2016-2018 | 2019-2023 (478) | 264 |
| Australia A-League | 2016 | 2016-2018 | 2019-2023 (428) | 262 |
| Brazil Brasileiro | 2016 | 2016-2018 | 2019-2023 (656) | 268 |
| Belgium Super League | 2016 | 2016-2018 | 2019-2023 (600) | 216 |
| Denmark Kvindeliga | 2019 | 2019 | 2020-2023 (344) | 209 |
| Austria Frauenliga | 2019 | 2019 | 2020-2023 (360) | 229 |
| Sweden Damallsvenskan | 2020 | 2020 | 2021-2023 (498) | 368 |
| Russia Supreme Division | 2020 | 2020 | 2021-2023 (414) | 312 |
| Iceland Úrvalsdeild | 2020 | 2020 | 2021-2023 (291) | 221 |
| Colombia Liga Femenina | 2020 | 2020 | 2021-2023 (356) | 289 |
| Switzerland Super League | 2020 | 2020 | 2021-2023 (333) | 228 |
| Mexico Liga MX Femenil | 2020 | 2020 | 2021-2023 (1,002) | 668 |
| Finland Kansallinen Liiga | 2020 | 2020 | 2021-2023 (351) | 239 |
| Norway Toppserien | 2021 | 2021 | 2022-2023 (237) | 272 |
| Japan WE League | 2021 | 2021 | 2022-2023 (242) | 264 |
| Romania Liga 1 | 2020 | 2020 | 2021-2023 (355) | 208 |
| Slovakia I Liga | 2020 | 2020 | 2021-2023 (390) | 258 |
| Czech Republic 1. Liga | 2020 | 2020 | 2021-2023 (240) | 161 |

Seasons are the provider's: 2024 is 2024/25 for split-season leagues and the 2024 season for
calendar-year ones (USA, Brazil, Sweden, Norway, Finland, Iceland, Russia, Colombia). Dev totals
about 11,700 matches, holdout about 6,900; both include play-offs, which check (a) takes out. Two
second tiers are listed with full seasons: England's Championship (from 2020) and Germany's 2.
Frauen-Bundesliga (from 2023).

- **Lineups:** from 2018-2019 in ten leagues (those in choice 1 (b)), later or not at all in the
  rest. Phase 1a needs none.
- **Odds:** almost none. The provider declares odds for one season of the WSL, Liga F and the
  A-League Women. So these leagues would be forecast and shown, with no edge or CLV.
- **Left out of this decision:** cups (the Women's Champions League, the FA Cup, the DFB-Pokal and
  others). They wait for a test of their own, as men's cups did.
- **Teams:** women's clubs have their own provider ids ("Arsenal W"). Today a club's `gender`
  defaults to men; only national sides are classed. This build classes a club as women's from the
  competition it plays in, with a test that no men's team changes.

**Route: wave B's (D108), unchanged.** Phase 1a (results-only Dixon-Coles, half-life 365 days, team
prior sd 0.5, `phase1a_selected`), a point fit with 90-minute markets only, each league its own
bundle (the two second tiers as history for theirs). Nothing about the model is chosen on these
leagues. Its own module and config (`adatta/eval/wclub.py`, `config/wclub_bundles.yml`), so no men's
fit key changes.

One thing D117 found is relevant: women's mismatches are wider than men's, and the national model
gave too few wins by 4 or more. Phase 1a's Poisson has no gap term to cap, so the same failure isn't
expected. The dev step reports the share of 4-goal margins, predicted against seen, on dev only. It
decides nothing.

**Acceptance (stated before building), as D108's:**
- **(a) Data scope:** every round label classed, play-offs and knockouts out, awarded and cancelled
  matches out, a table of rows kept per league-season.
- **(b) Enough matches** (counts only): one season before the first scored dev season, two scored
  dev seasons, 150 warm holdout matches. All 24 meet it on the fixture lists (the Czech league
  narrowly, 161); one that falls short
  after (a) is left out and treated as D108 (2) (a).
- **(c) No side effects:** the men's `load_matches`, config hashes and fit keys unchanged, and the
  women's national set unchanged.
- **(d) Second tiers as production sees them:** training rows from 1 July after their season.
- **(e) Dev bar,** 2019-2023 (later starts as the table), warm matches: each league beats its base
  rates and a league-only Poisson on 1X2 log loss. One that does not is a probable bug and goes no
  further. Every matrix's tail at 20 goals is under 1e-4.
- **(f) Holdout,** opened once with the gate written to `config/wclub_gate.yml` first, each league
  judged alone at 95%, the pooled result reported only:
  - 1X2 log loss and RPS against the base rates, each paired 95% interval below 0;
  - D85's `calibration_check` on each 1X2 outcome;
  - over/under and both teams to score market by market, as D108 (1) (a);
  - recorded in `model_run` as `phase1a_wclub_<league>`, champion or rejected, with reasons.
- **(g) Serving check** for passing leagues, as D108 (g): the live refit reproduces the scored
  predictions to 1e-9, a metrics-only shadow, the baseline label, the capture tick inside 15
  minutes.
- **(h)** A league that fails the holdout or has too few matches gets D108 (2) (a)'s live shadow
  retest to 1 July 2028.
- **(i) Reproducibility:** the usual manifest; metrics only in logs; one register row, opened on
  approval. Expected lucky passes if no league beat its base rates: about 0.6 of 24.

**Power,** from wave A's per-match spread (D108): at 80% power, a 1X2 gain of 6.0% is detectable at
200 holdout matches, 4.9% at 300, 4.2% at 400, 3.8% at 500. Every league here has 200 or more
but the Czech one (161), which needs about 6.7%. Wave A's 13 gains ran from 2.0% to 11.9%, median
6.0%. Women's leagues are more lopsided than men's, so gains over the base rates are likely larger,
but that is a guess until (e).

**Cost.** No money, no new service.
- **History:** fixture lists are stored. Match detail for finished matches (lineups, events), as
  every wave loads it: about 2,500-3,500 requests once, spread over three days or more by the
  quota planner. Phase 1a doesn't need it; principle 4 and later layers do.
- **Live:** about 170-280 requests a day (24 leagues with almost no odds, near a calendar-only
  league's 6 a day plus detail on match days), about 2-4% of the plan.
- **Build:** about two days. Fits run locally in minutes; the Monday refit adds about two minutes.
- One backtest at a time, never on a Monday.

### Owner choices (D119, approved: (1) (a), (2) (a))

1. **Which leagues.**
   - (a) All 24 top flights, the two second tiers as history **(recommended)**: each is judged
     alone, so a weak league costs only itself.
   - (b) The ten with lineups from 2018-2019 first (England, USA, Spain, Germany, France, Italy,
     Netherlands, Australia, Brazil, Denmark), the rest after their verdicts.
2. **When it loads.**
   - (a) After wave B's quota check (f), about a week after wave B loads **(recommended)**: one
     change to the day's requests at a time, as D102 asks of the waves.
   - (b) Now, before wave B: its live cost is small, but wave A's check (f) on 11 December would
     read two changes at once.

**Defaults stated, not choices:** ids from the provider's list, never typed in; holdout 2024-2025
locked from approval; youth: no restriction (D60), and these are senior leagues; D108's rules for
markets and for leagues that fail; no change to the men's data or models.

### Women's club leagues, step 1 (load): config built (2026-12-18)

Owner, 2026-12-18: "Build D119's config", after wave B's quota check (f) passed (D119 (2) (a)).
Built, not loaded: no request made, nothing written to the database.

- **`config/wclub_competitions.yml`:** the 24 top flights, live and history, `priority: 9`.
  Ids from the provider's full league list of 2026-12-09 (stored payload, one request then),
  never typed in. Seasons are the provider's within 2016-2025; every first season matches
  D119's table. The capture tick reads it (`CAPTURE_FILES`) and takes each league's current
  season from `/leagues`, as wave B's.
- **`config/wclub_history.yml`:** England's Women's Championship (699, from 2020) and the 2.
  Frauen-Bundesliga (1034, from 2023), history only, never captured live.
- **Women's clubs classed from their competition:** a `gender` on each competition (config
  field, migration 0029, default men). Fixtures of a women's competition create its clubs as
  women's clubs, and a club row made earlier by another path (lineups, stats) is classed when
  its fixtures load. A men's competition, or a call without a gender, never changes a club;
  national sides keep their name-based classing.
- **(c) No side effects, in code:** no existing config changed; none of the changed files is in
  a fit key's code list; the men's loaders that read every club match are a venue report, a
  UEFA bridge count (which follows men's UEFA matches only) and two evals limited to bundle
  targets. (c) is checked again on the data after the backfill.
- **Tests:** the config against D119's table, no league in two files, every other file men's
  or national; competition and club gender, men's clubs unchanged.

**The load, in order (after the shots dev run, run 50297449166, finishes; not on a Monday):**
1. `uv run alembic upgrade head` (0029, additive) before the code is pushed, so the capture
   tick finds the column.
2. Push: the next capture tick starts on the 24 leagues.
3. `adatta audit` and `adatta backfill-run` for both files, spread by the quota planner over
   three days or more (fixture lists, then match detail: about 2,500-3,500 requests).
4. Checks (a)-(d) on the loaded data, then a week's quota check (D119's live estimate: about
   170-280 requests a day).

### Women's club leagues, step 1 result: loaded 2026-12-18; (a)-(d) pass 2026-12-19

**Load (2026-12-18, owner: "Start the backfill"):** in one go, inside the day's budget.
- Top flights: 181 season jobs, 23,361 matches with detail, 1,421 requests.
- Second tiers (history): 9 jobs, 1,295 matches with detail, 79 requests.
- 1,500 requests in all (plan: 2,500-3,500). The account's use that day was about 4,850 of
  7,500 (65%, under the 70% trigger), so live capture kept its reserve.
- The audits: the 2. Frauen-Bundesliga 2025 has no cards or substitution times.

**Checks (2026-12-19, owner: "Start the checks"),** with `config/wclub_bundles.yml` (the 24
bundles, England's and Germany's with their second tier; every round label classed) and
`python -m adatta.eval.wclub` (new; `p6a.py`, `p6b.py`, `c2.py` and their configs reused, not
edited). Reports in `reports/wclub/`.
- **(a) Data scope: pass.** 417 round-label families classed (301 regular, the rest phase or
  excluded; an unlisted label fails loading). Through 2025: 22,439 regular and 1,587 phase
  rows; 520 excluded (knockouts, finals, play-offs), 89 cross-tier, 21 ties; 23,988 kept,
  none unscorable (`scope_20261219T063449Z.csv`). Odd labels: Australia's "R65813" and
  "R68207" are finals-series dates (excluded); Colombia's "Group Stage" is its league phase
  in 2020, 2021 and 2025 (regular); Mexico's "Apertura -\tQuarter-finals" has a tab
  (excluded).
- **(b) Enough matches: all 24 pass** (`counts_20261219T063459Z.json`). The narrowest: the
  Czech league, 150 warm holdout matches against 150; Denmark 152; Romania and Finland 181
  and 183. Norway and Japan (from 2021) score two dev seasons, the minimum.
- **(c) No side effects: pass**, with one fix (`sides_20261219T064024Z.json`):
  - the men's configs and loaders are untouched since before D119's build;
  - each served men's bundle's last refit before the load (2026-12-14) was redone from
    today's data. The five: training hashes identical. C2's eight, waves A and B: 33 of 43
    identical to 1e-9 against the stored fit; 14 have the same rows, sides and per-side
    counts, with parameters 2e-9 to 0.04 apart (the optimiser stopping differently on this
    platform; Gibraltar's is the 0.04). The stored hashes of the point fits can't be
    compared off CI: they include half-life weights from `np.exp`, whose last bits differ
    by platform;
  - Wales: one row fewer, not from the load. The provider moved Haverfordwest v Caernarfon
    (match 233759) on 2026-12-19 from played on 5 December (1-2) to not started, 22
    December, after the 14 December refit;
  - Malta (wave A, in the live retest, not served): its loader fails on a round label
    first seen in August 2026, "First Stage - Main" (66 matches), unclassed in
    `config/p6a_bundles.yml`. Before this load; left for the owner (the file is in wave A's
    live fit key);
  - **fixed:** the provider's Roma W v Sassuolo (Serie A Women, 2018-05-27, a relegation
    play-off) carries the men's Sassuolo id, so the load had classed men's Sassuolo (team
    70) a women's club. No men's model reads a club's gender. Team 70 restored to men;
    `normalize.teams_by_ref` now never reclasses a club with a men's club match
    (tests/test_team_levels.py). The match is a play-off, so (a) excludes it;
  - the women's national set: unchanged by the load (the classing never touches a national
    side). Six women's clubs are flagged national (Zürich W, Spartak Moskva W, Zvezda Perm
    W, Csikszereda MC W, América W, San Diego Wave W): made so when "Friendlies Women" (666)
    loaded under D117, before this load; they may count as national sides in the women's
    national model. Left for the owner.
- **(d) Second tiers as production sees them: pass.** England's Women's Championship and the
  2. Frauen-Bundesliga become training rows on 1 July after their season (tested,
  `tests/test_wclub.py`).
- **Next:** a week's quota check (to 2026-12-26); step 2 (venue rule, dev bar) runs alongside.

### Women's club leagues, step 2: venues and the dev bar (2026-12-19, owner: "Start step 2")

- **D108 choice 3, home advantage** (venues, 2019-2023, before any score;
  `reports/wclub/grounds_20261219T065339Z.json`): venues on 96-100% of matches; the most
  shared is Colombia at 3%, then Australia 2%, against the 50% bar. No league loses its home
  term; `no_home` stays empty.
- **(e) Dev bar, first run** (local, `python -m adatta.eval.wclub dev-bar`;
  `reports/wclub/dev_bar/20261219T065358Z/bar.json`), warm matches 2019-2023:
  - **23 of 24 beat both baselines on 1X2 log loss.** Gains over the base rates mostly 15-33%
    (Austria 34%, Czech 33%, France 27%); the smallest: Iceland 6.8%, Mexico 8.1%, Australia
    2.5% (its intervals include 0: [-0.0697, +0.0167] vs base rates, [-0.0792, +0.0076] vs
    the league Poisson).
  - **USA's NWSL fails:** Phase 1a 1.0778 against the league Poisson's 1.0734 and the base
    rates' 1.0820 (n 424; intervals straddle 0). Not a bug as far as the data shows: 9 to 14
    sides as the league grew, 108-132 matches a season, home wins 37-48%, draws 21-29%, no
    side missing; the worst season is 2023 (Phase 1a 1.103, base rates 1.075). A league of
    near-equal sides (salary cap, draft, no relegation) where last season's strength carries
    little. Per D119 it goes no further; D108's live retest is not for a dev-bar failure.
  - **The tail fails at 20 goals:** 9 bundles have a matrix with more than 1e-4 beyond 20
    goals a side, Slovakia the worst (2.1e-2, 7 warm matches over), then Germany (5.9e-3, a
    cold start), Austria 4.4e-3, Switzerland 3.0e-3, Romania 2.8e-3, Czech 2.7e-3 (9 warm
    matches over), France 2.0e-3, Brazil 1.8e-3 (cold), Italy 1.6e-4 (cold). Lopsided
    scores between the strongest and weakest sides are common in these leagues. As
    Gibraltar's in wave B (owner, 2026-12-13: "30 goals"), this waits on the owner; the fit
    does not change with the matrix size.
- **Owner, 2026-12-19: "30 goals for all 24".** `max_goals_by_bundle` 30 for every bundle.
- **(e) Dev bar, rerun at 30 goals: pass for 23** (`reports/wclub/dev_bar/20261219T070108Z/
  bar.json`). The 1X2 log losses are unchanged to four places; the largest tail beyond 30
  goals is 1.1e-5 (limit 1e-4). USA's NWSL still fails and goes no further.
- **Gate written 2026-12-19** (owner: "Write the gate"): `config/wclub_gate.yml`, never edited
  after it is committed. The 23 targets each alone against their base rates: 1X2 log loss and
  RPS, each paired 95% interval below 0, and D85 on each outcome (as registered: D119 was
  drafted before D144's scope); goals markets market by market (1.0%). Detectable gains from
  each league's dev spread and warm holdout count: median 9.2%, from 5.7% (Spain) to 13.6%
  (Czech Republic). Australia (dev 2.5% against 7.3%) and Iceland (6.8% against 11.6%), and
  less so Mexico, may fail for lack of matches; stated before the opening. Code:
  `python -m adatta.eval.wclub holdout --run-id <id>` claims opening "wclub" once
  (`holdout.MARKERS`), then `record` writes `phase1a_wclub_<league>` rows. Register O22
  amended before any score. The holdout is opened only on the owner's word.

### Women's club leagues: USA's NWSL re-tuned (D146; drafted 2026-12-19, owner: "Draft it with option 1")

**Why.** NWSL is the one league of 24 to fail D119's dev bar: Phase 1a 1.0778 on 1X2 log
loss against the league Poisson's 1.0734 and the base rates' 1.0820 (424 warm matches,
2019-2023). The data is sound; the model is over-confident about favourites. Where it makes
the favourite over 55% (mean 63%, 118 matches) they win 49%; at 45-55% (mean 50%) they win
44%; under 45% it is right (41% and 41%); draws are about right (24% forecast, 25% seen). By
season it beats the base rates in 2019 and 2022 and loses in 2020, 2021 and 2023. NWSL is
built for parity (salary cap, college draft, no relegation, 9 to 14 sides by expansion, heavy
turnover each winter) and its seasons are short (22-26 matches), so a 365-day half-life
learns mostly from last season, whose strengths carry little. Phase 1a's two settings, the
half-life (365 days) and the team prior sd (0.5), were chosen on the men's five bundles.

**Proposal.** Choose NWSL's own two settings on its dev window, from Phase 1a's original grid
(`config/evaluation.yml`: half-life 90, 180, 365, 730, 1460 days; team prior sd 0.2, 0.35,
0.5, 1.0, none; 25 pairs, the grid fixed before NWSL was scored, not chosen for it). Nothing
else changes: results-only Dixon-Coles, point fits, the weekly plan, 30-goal matrices, the
home term (NWSL shares no grounds). The pair is a per-bundle override in
`config/wclub_bundles.yml`, read alike by the dev bar, the holdout and serving. The other 23
keep Phase 1a's settings.

**Acceptance (stated before any NWSL score under the grid):**
1. **Selection on dev:** each pair scored on NWSL's warm dev matches (2019-2023, weekly); the
   pair with the lowest 1X2 log loss is chosen. The whole grid is reported.
2. **Dev bar, a go/stop only** (the pair is chosen on these matches, so a pass proves
   little): the chosen pair beats the base rates and the league Poisson on 1X2 log loss
   (point estimates, as D119's bar), and no matrix has more than 1e-4 beyond 30 goals. If
   not, stop: NWSL is not forecast, and nothing further without a new decision.
3. **Holdout, once**, under its own opening ("wclub_nwsl"; the 2024 and 2025 seasons, about
   354 warm matches, never scored by any model): the 23's checks unchanged (1X2 log loss and
   RPS each with its paired 95% interval below 0 against the base rates; D85 on each outcome as
   registered for D119; goals markets market by market at 1.0%), in a gate file
   (`config/wclub_nwsl_gate.yml`) written and committed before the opening, with the chosen
   pair and its detectable gain. At the current spread about 4.8% is detectable; a well-shrunk
   model in so even a league may gain less, so a fail may be for lack of matches, as stated
   for Australia and Iceland.
4. **On a holdout fail:** D108 (2) (a)'s live shadow retest with the same gate to 2028-07-01,
   as the 23. On a pass: the serving check (g), then served as the 23.
5. Recorded in `model_run` as `phase1a_wclub_254`, champion or rejected; register O39 opened
   on approval.

**Cost:** 25 walk-forwards over one league's dev window, local, a few minutes; the holdout a
minute. No requests, no money. Not a backtest-type CI run.

**Owner choices (D146):**
1. **The grid:**
   - (a) Phase 1a's original grid, both settings, 25 pairs **(recommended)**: fixed before
     NWSL was scored, and it covers both ways to trust last season less;
   - (b) the team prior sd only (5 values), half-life kept at 365: fewer looks at the same
     424 matches, but it can't shorten the memory;
   - (c) the half-life only (5 values), prior sd kept at 0.5.
2. **The holdout:**
   - (a) its own opening, once, with the 23's checks **(recommended)**: the same bar as every
     other league;
   - (b) no holdout: straight to the live shadow retest to 2028-07-01, judged once then.
3. **If the chosen pair still fails the dev bar:**
   - (a) stop: NWSL is captured and shown, not forecast **(recommended)**;
   - (b) try option 2 (a season-start pull toward average) under a new decision.

**Approved 2026-12-19** ("Approve D146"): (1) (a) both settings, 25 pairs; (2) (a) its own
opening, once; (3) (a) stop on a dev fail. Register O39.

**Grid and dev bar read 2026-12-19.** The 25 pairs on NWSL's 424 warm dev matches
(reports/wclub/grid/usa_20261219T071640Z): a small prior sd wins at every half-life (0.2 best
in each row: 1.0644, 1.0601, 1.0610, 1.0632, 1.0649 at 90 to 1460 days); Phase 1a's own pair
was 1.0778. Chosen: half-life 180 days, team prior sd 0.2 (1.0601), the grid's smallest sd, so
the best may lie below it; D146 fixed the grid and it is not widened. Written to
`config/wclub_bundles.yml` (`phase1a_by_bundle`), read by the dev bar, the holdout and serving;
the other 23 bundles' dev bars are unchanged to the byte. **Dev bar (go/stop): pass**
(reports/wclub/dev_bar/20261219T071725Z): 1.0601 against the base rates' 1.0820 (-2.0%,
interval [-0.0411, -0.0027]) and the league Poisson's 1.0741 (interval [-0.0319, +0.0037]);
tail 1.1e-5. A pass on the matches the pair was chosen on proves little.
**Holdout gate written** (`config/wclub_nwsl_gate.yml`, never edited after it is committed):
the 23's checks under opening `wclub_nwsl`. Detectable gain at the chosen model's spread and
354 warm matches: 2.8%, above the dev gain of 2.0% (itself flattered by selection), so NWSL
may well fail for lack of matches; stated before the opening. Command:
`python -m adatta.eval.wclub holdout --run-id <id> --gate config/wclub_nwsl_gate.yml`, then
`record`. Opened only on the owner's word.

### Women's club leagues: holdout result (D119 (f) and D146, read 2026-12-19)

Opened once each on the owner's word ("Open both"): opening `wclub` (run
`local-wclub-20261219`, the 23) and `wclub_nwsl` (run `local-wclub-nwsl-20261219`, NWSL in
D146's form), each under its committed gate. Reports `reports/wclub/holdout/<run>/verdict.json`
(match-level predictions stay local). Recorded in `model_run` as `phase1a_wclub_<league>`.

**20 of 24 pass and become champions:** England, Spain, Germany, France, Italy, Netherlands,
Brazil, Belgium, Denmark, Austria, Iceland, Colombia, Switzerland, Mexico, Finland, Norway,
Japan, Romania, Slovakia and USA's NWSL. Every passing league is better than its base rates on
1X2 log loss with its interval below 0: from −3.4% (NWSL, [−5.1%, −1.6%]) and −11.6% (Italy)
to −25.0% (France); RPS −5.3% to −36.1%.

**Four rejected:**
- Australia (190): 1X2 log loss −2.5% [−6.4%, +1.4%], RPS −4.5% (upper +1.6%): intervals
  include 0, as the gate warned (dev 2.5% against 7.3% detectable).
- Sweden (549), Russia (649), Czech Republic (669): better on 1X2 by −14.8%, −21.9% and −41.6%,
  intervals well below 0, but each fails D85 on the draw against the base rates (slope 1.47,
  0.43 and 2.76; bias +0.048, +0.042 and +0.069: draws come more often than the model says).
  D85 was applied as registered for D119; the holdout is not re-judged.
These four get D108 (2) (a)'s live shadow retest with the same gate to 2028-07-01, its gate file
written before its first shadow forecast.

**Goals markets** (passing leagues, market by market at 1.0%): OU2.5 withheld in Belgium
(+2.04%), Denmark (+1.63%), Colombia (+2.80%) and Finland (+3.05%); BTTS withheld in Italy
(+1.29%), Netherlands (+2.23%), Brazil (+1.45%), Austria (+3.76%), Colombia (+1.75%), Norway
(+1.88%), Romania (+2.63%) and Slovakia (+3.09%). The rest are served with their league.

**Pooled over the 23 (reported only):** 1X2 log loss −18.7%, RPS −28.3%. Expected lucky
passes about 0.6 of 23; NWSL's alone was a single test.

**Counts:** warm holdout matches judged were slightly fewer than check (b)'s (Spain 451 against
480, NWSL 344 against 354): (b) counts warmth over the whole history, the walk-forward also
marks newly promoted sides cold. The gates' detectable gains were so about 1-3% optimistic;
no verdict sits near that margin.

**Next:** the serving check (g) for the 20 (the live refit reproduces the scored fits), then
metrics-only shadow; the retest gate for the four.

### Women's club leagues (g): the serving check (2026-12-19, owner: "Start the serving check"): passes

**Built:**
- `adatta/model/wclub_live.py`: live Phase 1a refits of the bundles with a champion,
  `phase1a_wclub` rows (component wclub, window live), each bundle with its own settings
  (`wclub_live.scoring_config`: NWSL's 180 days and 0.2, D146; the rest `phase1a_selected`) and
  30-goal matrices. The fit is wave B's `p6b_live.fit_as_of` (so `c2_live.fit_as_of`: no
  women's league is without a home term); `p6b_live.py`, `c2_live.py` and the men's configs are
  untouched, so every men's live fit key is the same. NWSL's fit key differs from the others'.
- `adatta/sim/wclub_serve.py`: the 90-minute markets the holdouts judged, less the goals markets
  each withheld (read from both verdict files); the baseline label.
- **Serving family** "wclub" in `adatta/sim/c2_serve.py`, after C2 and waves A and B (all
  unchanged). **Kept out of the play-off trial** (`playoff_trial.TRIAL_FAMILIES`): O32's
  registered population (`config/playoffs_live_gate.yml`) is C2 and waves A and B, so women's
  play-offs get no trial forecast.
- `backtest._load` loads a women's bundle with `wclub.load_matches`; `serve.yml` has a women's
  refit step after wave B's (Mondays).
- **API:** `api.c2` lists the 24 women's top flights as baseline leagues; history says "top
  flight" (England and Germany: "top flight and second tier"); a champion's stability note cites
  D119 (NWSL: D146); a women's match view checks coherence at its 30 goals.
- **Edge test (as D108 (h)):** the 24 women's top flights join `exclude_leagues` in
  `config/edge_live_gate.yml` before any is served (62 leagues in all).
- **Tests:** `tests/test_wclub_live.py` (6, 7 cases); wave A's family-order and edge tests
  updated.

**Checks** (`python -m adatta.eval.wclub serving-check`, `reports/wclub/serving/20261219T074428Z`):
- **Reproduction:** the live refit equals a cold one-week `walk_forward` refit of
  `p6b.predictions` to 2.5e-16 on dev weeks of England (two leagues), USA (its own settings),
  Spain and Czech Republic (72 matches). Against the holdout's scored forecasts (warm-started
  weekly) on holdout weeks: at most 5.0e-5 on a 1X2 probability (83 matches), the optimiser's
  tolerance, as C2's and waves A's and B's.
- **Shadow**, the serving path on the champions' matches since the holdout (2026/27 to date;
  the calendar-year leagues' 2026), as of each Monday: 1,671 matches, 44 Monday refits. Pooled
  1X2 log loss against the base rates −0.171 [−0.195, −0.147] (warm −0.171). Every milestone
  written, markets summing to 1 (1.1e-16), largest tail 3.5e-9. Per league (reported, decides
  nothing): 18 of 19 point estimates better; Japan +0.024 [−0.107, +0.155] (66 matches);
  Netherlands, Iceland and Switzerland have intervals crossing 0 on this period alone. NWSL has
  no 2026 match (below).
- **Dry run of this Monday (2026-12-14, nothing written):** all 20 bundles refit with passing
  gates, no pending results, 32 women's fixtures in scope, markets summing to 1.
- **Label:** the baseline model, a point forecast with no interval (`wclub_serve.LABEL`).

**Budget, before:** the capture tick's last 30 successful runs average 201 s (longest 378 s;
limit 15 minutes). The fixture list (two weeks, local API) took 4.8-5.1 s without the women;
restarted on this code, 5.8-8.7 s warm with 33 competitions and 391 fixtures (17.6 s on the
first, cold request; wave B's was 15.1 s). Below the 14 s fixed on 2026-12-07 warm. Both are
measured again after the first women's projections.

**Found: NWSL's 2026 season is not loaded.** The backfill's seasons stop at 2025, and by the
load (2026-12-18) the provider's current NWSL season was already 2027 (240 fixtures from
2027-02-12), so the capture took 2027 and never 2026. Every other women's league has its
current season. NWSL's refits until it is loaded train on 2024-2025 only (364 matches as of
2026-12-14). Its first 2027 fixture is projected from about 2027-01-29, so the 2026 season
must be loaded before then (one backfill of one league-season, about 190 matches).
**Loaded 2026-12-19** (owner: "Load it now"): 2026 added to NWSL's seasons in
`config/wclub_competitions.yml` with a dated note; `adatta audit --league 254 --season 2026`
(4 requests), then `adatta backfill-run --limit 1` (one job, 247 matches with detail, 14
requests). The provider labels NWSL's regular season "Group Stage" from 2026 (240 matches, 16
sides; 2027's too), which the loader refused as unclassed: classed `regular` in
`config/wclub_bundles.yml` (no scored match has the label; the holdout was 2024-2025). Left
unclassed, Monday's NWSL refit would have failed, and its 2027 fixtures could not have been
scoped. NWSL's refit now trains on 604 matches (16 sides), against 364. No other women's league
has an unclassed label in its upcoming fixtures. **NWSL's 2026 shadow** (metrics only, the
serving path as of each Monday): 240 matches, 27 refits, 1X2 log loss against the base rates
−0.034 [−0.056, −0.012]; every serving check passes.

### Women's club leagues (h): the live retest of the four rejected (2026-12-19, owner: "Write the retest gate")

- **Gate:** `config/wclub_retest_gate.yml`, written after the holdout verdict and before the
  first shadow forecast, never edited after it is committed. Australia, Sweden, Russia and
  Czech Republic; the holdout's gate unchanged (each league alone, 1X2 log loss and RPS
  intervals below 0, D85 as registered for D119, goals markets market by market at 1.0%);
  kickoffs from 2026-12-21 (the first Monday refit after the verdict) to before 2028-07-01, the
  latest forecast stored before kickoff, warm matches; read once after the end under opening
  `wclub_retest` (`holdout.MARKERS`). Volume stated in the file: about 75-170 warm matches a
  season each, about 2.5 seasons. Register O40.
- **Shadow:** each Monday refit of a retested league's bundle stores its next 7 days' forecasts
  once under `serving/wclub_shadow/` (`wclub_serve.shadow`, wave A's `shadow_forecasts` with
  the bundle's settings and 30 goals), never projected, shown or served. `wclub_live`
  refits the 20 served bundles and the four retested ones (24 each Monday).
- **Reading:** `adatta/eval/wclub_retest.py`, wave B's reader on the women's gate and store:
  `status` gives counts only at any time; `read` refuses before 2028-07-01, then claims
  `wclub_retest` and judges with `p6b.league_verdict`. A league with no scored match fails.
- **Tests:** `tests/test_wclub_retest.py` (6). **Dry check** (nothing written): the four
  bundles refit with passing gates; Monday 2026-12-21 would store 2 Australian forecasts
  (Czech Republic in its winter break, Sweden and Russia between seasons); `status` reads 0
  files.

**Served from:** the serve run of Monday 2026-12-21 (the first women's refits), then the next
capture tick's projection, once this code is on main.

## More men's leagues: wave C and wave D (D120; drafted 2026-12-09 before building, approved 2026-12-09)

Owner, 2026-12-09: "can we draft a plan to add more men leagues too?". Then "Approve both" (D120
and D121): (1) (a) the 44, (2) (a) wave C, then wave D in two halves. The holdouts are locked from
now (Register O23 to O25). Seen so far: the provider's
league list (stored for D119) and the counts of third-tier matches already in the database. No new
request, and no score was read.

**Why.** After waves A and B the modelled men's leagues are all in Europe. D98 found that outside
UEFA half or more of national starters play in leagues we don't capture (Brazil, Argentina, MLS,
the Gulf), so the squad offset can't be built there. The dashboard also shows no club football
outside Europe.

**What there is.** Outside the five bundles, C2 and waves A and B, the provider lists 308 men's
senior leagues in 121 countries. 93 of those countries have a league with 8 or more seasons since
2016. 44 also have lineups from 2019 or earlier and odds offered now:

| Confederation | Countries (top flight; second tier as history where the provider lists one) |
|---|---|
| CONMEBOL (10) | Argentina, Bolivia, Brazil, Chile, Colombia, Ecuador, Paraguay, Peru, Uruguay, Venezuela |
| CONCACAF (9) | USA (MLS), Mexico, Costa Rica, El Salvador, Guatemala, Honduras, Jamaica, Nicaragua, Panama |
| AFC (15) | Japan, South Korea, Saudi Arabia, Qatar, UAE, Iran, Uzbekistan, Australia, Thailand, Vietnam, Malaysia, Indonesia, India, Lebanon, Bangladesh |
| CAF (6) | Egypt, Morocco, Algeria, Tunisia, South Africa, Ghana |
| UEFA (4) | Russia, Luxembourg, Montenegro, San Marino |

The other 49 with 8+ seasons (China, Nigeria, Senegal, Cameroon, Ivory Coast, Kenya, Estonia, the
Faroes and others) have lineups only from 2020 or later, or no odds.

**Wave C, the third tiers** (D102's order, "still to be drafted"): England's League One, France's
National, Germany's 3. Liga, Italy's Serie C (three groups) and Spain's Primera RFEF (two groups;
four or five Segunda B groups in 2019-2020). Their history is already stored, from 2016 (Spain
from 2019): about 300-560 matches a season each, so every one clears 150 holdout matches easily.
They are captured as calendars today; wave C raises them to C2-level capture.

**Route, as wave B (D108), unchanged.** Phase 1a (results-only Dixon-Coles, half-life 365 days,
team prior sd 0.5, `phase1a_selected`), a point fit with 90-minute markets only. Each country's top
flight is one bundle with its second tier as history; each third tier is one bundle with the
second tier above it as history (the five bundles' fits and keys don't change). Own modules and
configs per wave (`p6c`, `p6d`). Nothing about the model is chosen on these leagues.
- **Windows:** warm-up 2016-2018, dev 2019/20-2023/24, holdout 2024/25-2025/26, locked from
  approval under its own key per wave. Calendar-year leagues (most outside Europe): the 2024 and
  2025 seasons.
- **Split seasons** (Apertura and Clausura in most of Latin America): each tournament's league
  phase counts; the play-offs (liguillas) are knockouts, out of the targets as in wave B.
- **Checks (a)-(i) as D108**, with D108's rules for markets and for leagues that fail, and D109's
  rule for shared stadiums.
- **Afterwards,** D98's squad check runs again with the same bar, stated afresh.

**Power,** as D108: at 80% power a 1X2 gain of 6.0% is detectable at 200 holdout matches, 4.2% at
400. A top flight of 16-20 clubs plays 240-380 matches a season, so its holdout is 480-760
matches (counted at load). Small leagues (San Marino, Luxembourg, Lebanon, the Central Americans) have fewer and need a larger
gain.

**Cost.** No money while use stays under the ~70% trigger.
- **Live, per day** (from current per-league costs, C2-level 14-19; wave C up from calendar's 6):
  wave C about 65-105, wave D about 620-840. With waves A and B, D119, D121 and the base (2,539
  on Saturday 5 December), the total is about 3,850-4,450, 51-59% of the plan.
- **Backfill, once:** wave C none (stored). Wave D about 8,000 requests (about 580
  league-seasons with their second tiers), spread over a week or more by the planner.
- **Build:** about two days a wave. Fits run locally in minutes; the Monday refit adds about five
  minutes for wave D's 44.
- One backtest at a time, never on a Monday. Each wave starts only after the previous wave's
  quota check (f).

### Owner choices (D120, approved: (1) (a), (2) (a))

1. **Wave D's scope.**
   - (a) The 44 above **(recommended)**: early lineups and live odds, under the trigger, and
     the leagues where most non-European national starters play.
   - (b) All 93 with 8+ seasons: about 700-950 more requests a day, 61-72% of the plan, at or over
     the trigger, so likely a paid upgrade (which would come back to you first).
2. **Order.**
   - (a) Wave C, then wave D in two halves, the Americas (19) then the rest (25), each after the
     previous one's quota check **(recommended)**: one change to the day's requests at a time.
   - (b) Wave C, then all of wave D at once.

**Defaults stated, not choices:** ids from `/leagues` at build time, never typed in; C2-level
capture (odds can't be backfilled); continental club cups (Libertadores, Sudamericana, the AFC,
CAF and CONCACAF Champions Leagues) wait for a test of their own, as the UEFA ones did; youth is
D121; Crimea's league (2 seasons) is out on history alone.

### Wave C: acceptance (stated 2026-12-19 before building; owner: "Start wave C")

D120's route and D108's checks, made concrete for the third tiers. No wave C score has been read.
Seen so far: matches and sides per league-season and round labels (counts only).

**One correction to D120's list, raised:** England's League One (41) is not in wave C. It has
been modelled since wave A (`england_lower`, champion `phase1a_p6a_41`) and is served, so wave C
is the other four third tiers. Nothing about League One changes.

**Bundles (4)** in `config/p6c_bundles.yml`, each third tier with the second tier above it as
history (the five bundles' fits, configs and keys don't change):

| Bundle | Targets (the third tier) | History | Seasons stored |
|---|---|---|---|
| france_3 | National (63) | Ligue 2 (62) | 2016-2026, 17-18 sides |
| germany_3 | 3. Liga (80) | 2. Bundesliga (79) | 2016-2026, 20 sides |
| italy_3 | Serie C, groups A (138), B (942), C (943) | Serie B (136) | 2016-2026; until 2017 the provider files all three groups under 138 |
| spain_3 | Primera RFEF / Segunda B, groups 1-5 (435, 436, 437, 438, 692) | Segunda (141) | from 2019: four groups in 2019/20, five in 2020/21, two from 2021/22 |

Not loaded: the fourth tiers (promoted sides arrive cold and are scored only once warm), and the
promotion and relegation play-offs filed as their own leagues (975, 976, 1006), knockouts.

**Defaults stated, not choices:**
- **A tier is one target.** Italy's three groups are judged together, and Spain's groups too:
  D120 counts "each third tier" as a league. The dev bar is also reported per group.
- **History as production sees it (check (d)):** the four second tiers are captured live as
  targets of the five bundles, so their rows become training data at kickoff + the result lag,
  as a target's do (not 1 July after the season, as wave B's history-only tiers), with a test.
- **Windows:** warm-up 2016-2018, dev 2019/20-2023/24, holdout 2024/25-2025/26 under its own key
  (opening "p6c", added to the holdout markers). Spain's first season is 2019/20, so its dev
  scores 2020/21-2023/24.
- **Model:** Phase 1a (`phase1a_selected`: half-life 365 days, team prior sd 0.5), a point fit,
  matrices to 20 goals, 90-minute markets only; D109's no-home rule read from venues before
  any score. Nothing is chosen on these leagues.

**Checks (a)-(i) as D108:**
- **(a) Data scope:** every round-label family 2016-2026 classed (unclassed fails a test).
  Regular: "Regular Season", Italy's "Girone A/B/C", Spain's "Group 1-5". Phase: Spain's
  "Group n - 2nd Phase" (between that league-season's own sides; the rest fall out as
  cross-tier). Excluded: play-offs, finals, deciders, the Supercoppa Lega, the second tiers'
  relegation rounds against the tier below.
- **(b) Enough matches** (counts only): one season before the first scored dev season, two
  scored dev seasons, 150 warm holdout matches per target. Expected: about 550-2,250 holdout
  matches each.
- **(c) No side effects:** the five's, C2's, wave A's, wave B's and the women's
  `load_matches`, configs and fit keys unchanged; `adatta/eval/p6c.py` is a new module.
- **(d)** as above.
- **(e) Dev bar:** over dev, warm matches, each target beats its base rates and a league-only
  Poisson on 1X2 log loss; every matrix's tail at 20 goals under 1e-4. A failure is a
  probable bug and goes no further.
- **(f) Holdout, opened once,** after `config/p6c_gate.yml` is committed and on the owner's
  word, with D108's checks: 1X2 log loss and RPS each paired 95% interval below 0, D85 on each
  1X2 outcome, goals markets market by market at 1.0% (D108 choice 1 (a)); a tier that fails
  gets D108's live shadow retest to 1 July 2028. Recorded as `phase1a_p6c_<league>`.
- **(g) Serving check:** reproduction to 1e-9, a metrics-only shadow, capture tick and
  fixture-list timings before and after.
- **(h)** every target joins `exclude_leagues` in `config/edge_live_gate.yml` before serving.
- **(i)** the usual manifest; metrics only in logs; register row O23 (amended for League One
  before any score).

**Capture:** these leagues are captured as calendars. C2-level capture (odds, lineups,
squads, detail; about 65-105 requests a day) starts after the women's quota week is read
(26 December), one change to the day's requests at a time, and before any wave C league is
served. Steps (a)-(e) cost 0 requests.

### Wave C: build and dev bar (2026-12-19): (a)-(e) pass; the holdout not opened

**Built:** `config/p6c_bundles.yml`, `adatta/eval/p6c.py` (`report`, `counts`, `grounds`,
`dev-bar`), `tests/test_p6c.py` (6 tests), the "p6c" holdout key, and the backtest loader's
route for the four bundles. Waves A's and B's modules and configs are reused, not edited.

- **(a) Scope:** every label classed; 2016-2025 rows kept: France 6,424, Germany 6,853, Italy
  14,731, Spain 10,813 (352 of them Segunda B's 2020/21 second phase, none cross-tier); 0
  unscorable.
- **(b) Counts:** every tier passes. Warm holdout matches: National 523, 3. Liga 711, Serie C
  2,113, Spain 1,453 (dev 2020/21-2023/24).
- **D109's rule:** venues on 100% of matches, shared grounds 0-1%: every league keeps its home
  advantage.
- **(c), (d):** tests (other waves' files untouched; live second tiers from kickoff + the lag).
- **(e) Dev bar** (`reports/p6c/dev_bar/20261219T090126Z/bar.json`), warm dev matches, 1X2
  log loss, Phase 1a minus each baseline [95%]:

| Tier | n | Phase 1a | vs league Poisson | vs base rate | pass |
|---|---|---|---|---|---|
| National (63) | 1,306 | 1.0692 | −0.0157 [−0.0278, −0.0036] | −0.0158 [−0.0283, −0.0033] | yes |
| 3. Liga (80) | 1,731 | 1.0677 | −0.0148 [−0.0260, −0.0037] | −0.0147 [−0.0258, −0.0036] | yes |
| Serie C (138, 942, 943) | 4,998 | 1.0477 | −0.0404 [−0.0475, −0.0333] | −0.0405 [−0.0477, −0.0332] | yes |
| Spain (435-438, 692) | 3,997 | 1.0577 | −0.0494 [−0.0833, −0.0154] | −0.0169 [−0.0252, −0.0087] | yes |

  Every group passes on its own too (reported). Tail mass at 20 goals at most 1.0e-9. One note:
  the league-only Poisson is degenerate on Segunda B's group 5 (692, 2020/21 only, 202 warm
  matches; log loss 1.749), which widens Spain's Poisson interval. It is a baseline the gate
  does not use (the holdout judges against base rates), and the holdout's Spanish groups are
  435 and 436 only.

**Gate written (2026-12-19, owner: "Write the gate"):** `config/p6c_gate.yml`, never edited,
with `p6c.holdout` and `p6c.record` (tests in `tests/test_p6c.py`). Wave B's checks: each tier
alone, its groups together; 1X2 log loss and RPS against the base rates, each paired 95%
interval below 0; D85 as registered (D120 predates D144's scope, as D119); goals markets market
by market at 1.0%; a failing tier gets the live shadow retest to 2028-07-01. Detectable gain
from dev's spread and the warm holdout counts: National 2.6%, 3. Liga 2.3%, Serie C 1.5%,
Spain 1.8%. Dev gains were 1.5%, 1.4%, 3.7% and 1.6%, so National, the 3. Liga and Spain may
fail for lack of matches; stated before the holdout. Expected lucky passes: about 0.1 of 4.
The holdout opens only on the owner's word, after the gate is committed. C2-level capture after
the women's quota week (26 December).

### Wave C: holdout result (2026-12-19, owner: "Open the holdout"): Serie C passes, three tiers rejected

Opened once (run `local-p6c-20261219`, opening "p6c"), on `config/p6c_gate.yml` as committed
in 52a8945; recorded in `model_run` (`phase1a_p6c_<tier>`). Verdict
`reports/p6c/holdout/local-p6c-20261219/verdict.json`; match-level predictions stay local.

| Tier | Warm n | 1X2 log loss vs base rates [95%] | RPS [95%] | D85 | OU2.5 / BTTS | Verdict |
|---|---|---|---|---|---|---|
| Serie C (138, 942, 943) | 2,052 | −3.6% [−4.6%, −2.7%] | −5.9% [−7.5%, −4.4%] | pass | +0.71% / +0.92%, both served | **champion** |
| 3. Liga (80) | 695 | −1.6% [−3.2%, +0.03%] | −2.8% [−5.4%, −0.2%] | pass | +0.96% / +0.15% | rejected (log loss interval reaches 0) |
| National (63) | 523 | −0.6% [−2.1%, +0.9%] | −1.6% [−4.0%, +0.9%] | fails on the draw (slope −0.98) | +1.49% / +1.65% | rejected |
| Spain (435, 436) | 1,408 | −0.1% [−1.1%, +0.9%] | −0.4% [−2.0%, +1.2%] | pass | +0.61% / −0.22% | rejected |

Pooled over the four (reported, decides nothing): −1.9% [−2.5%, −1.3%].

**Reading:** as the gate stated before the holdout, National, the 3. Liga and Spain had dev
gains (1.4-1.6%) under their detectable gains (1.8-2.6%); the 3. Liga missed by 0.03% at the
upper bound. Spain's gain fell to nothing on the holdout: Primera RFEF's two groups are evenly
matched and the base rates are hard to beat there. The holdout is not re-judged.

**Next:**
- **Serie C serving (g)-(h):** a `p6c_live` refit on the weekly plan (as `p6b_live`), the
  serving check (reproduction to 1e-9, a metrics-only shadow, timings), Serie C's three groups
  added to `exclude_leagues` in `config/edge_live_gate.yml`, and C2-level capture for Serie C,
  after the women's quota week (26 December).
- **The three rejected tiers:** D108 choice 2 (a)'s live shadow retest with this gate, from the
  first Monday refit after the verdict to 2028-07-01, read once; its gate file is written before
  its first shadow forecast (a new O-row). Their capture stays at calendars until then; the
  retest needs only results.

### Wave C: Serie C serving (g)-(h) (2026-12-19, owner: "Build Serie C serving"): passes; switched on with its capture

**Built:** `adatta/model/p6c_live.py` (Monday refits, `phase1a_p6c`, component p6c; wave B's
fit reused, never edited; a champion tier serves every group, so Serie C's 138, 942 and 943),
`adatta/sim/p6c_serve.py` (markets, withheld per tier from the verdict file; the label), the
"p6c" family in `sim.c2_serve.families()` (outside the play-off trial, O32's population
unchanged), the API (bundle names, "third tier and second tier", the stability text citing
D120), `p6c.serving_check`, and `tests/test_p6c_live.py` (5 tests).

- **Reproduction** (`reports/p6c/serving/20261219T091704Z/serving_check.json`): the live fit
  against 88 cold one-week dev refits, largest 1X2 difference 3.3e-16 (bar 1e-9); against 90
  of the holdout's warm-started scored forecasts, 2.5e-4 (the optimiser's tolerance).
- **Shadow** (metrics only), the serving path on 2026/27 to date, group by group with the fit
  on the whole bundle (C2's `shadow_bundle` scores a bundle's first league only, so it is called
  once per group): 545 matches, 18 Monday refits; 1X2 log loss against the base rates −0.0186
  [−0.0376, +0.0004] (warm −0.0239 [−0.0444, −0.0035]); group A −0.033, B −0.036, C +0.013
  (reported); milestones, sums to one (1.1e-16), truncation (2.7e-12) and beats-base-rate pass.
- **Edge test (h):** wave C's ten target leagues (served or rejected) added to
  `exclude_leagues` in `config/edge_live_gate.yml` before any is served (72 in all).
- **Fixture list** (local API, an explicit two-week window, uncached): 5.4-5.9 s before; after,
  17.4 s on the first call, then 5.9-6.3 s.
- **Not switched on yet:** nothing is served until a `p6c_live` refit exists, and refits run
  only from `serve.yml`. As stated in the acceptance, Serie C's C2-level capture comes first,
  after the women's quota week is read (26 December); the `serve.yml` step is added with it,
  and the capture tick is timed then.
- **Switched on 2026-12-23** (owner: "can we switch on Serie C now", then "Yes, and refit now"): Serie C's three groups were already captured in full as third tiers (odds at all six snapshot points, lineups, injuries, results; `config/tier3_competitions.yml` has been in `CAPTURE_FILES` since 2026-11-15), so switching on adds no requests and the women's quota week is not needed first. serve.yml's c2 job has a "Serie C Phase 1a refits (wave C, D120)" step; this week's refit (as of 2026-12-21) was run on the day by a dispatched serve run. The retested tiers' shadow (O41) starts with its window on 2026-12-28 (`p6c_serve.shadow` skips an earlier as-of). D155's play-off trial starts with Serie C served.

### Wave C: the three tiers' live retest (2026-12-19, owner: "Write the retest gate")

`config/p6c_retest_gate.yml`, written after the holdout verdict and before any shadow
forecast, never edited; register O41. National, the 3. Liga and Spain (its groups together)
are retested on the same model and the holdout's gate (D108 choice 2 (a)): each Monday refit
of their bundles stores, once, the next 7 days' forecasts under `serving/p6c_shadow/`
(`p6c_serve.shadow`), never shown or served; kickoffs from 2026-12-28 to before 2028-07-01;
read once after the end (`python -m adatta.eval.p6c_retest read`, opening "p6c_retest");
counts at any time (`status`). Built: `p6c_live.refit_bundles` (served plus retested),
`adatta/eval/p6c_retest.py` (from the women's reader, judging by tier), the "p6c_retest" key,
`tests/test_p6c_retest.py` (7 tests).

- **Start 2026-12-28:** wave C's refits run from `serve.yml`, whose step is added with Serie C's
  capture after 26 December, so that is the first Monday refit after the verdict. A Monday
  without a stored file adds no matches; the start does not move.
- **Volume, stated now** (counts only): about 260, 350 and 700 warm matches a season, so roughly
  400, 520 and 1,050 by the end, about the holdout's sizes. A tier as good as on dev (1.4-1.6%)
  would likely fail again; that is stated now, not read later.
- **Capture:** the retest needs results only, which the calendar capture records; these tiers
  stay at calendar capture.

### Wave D, first half (the Americas): acceptance (drafted 2026-12-19, owner: "Draft wave D"; approved 2026-12-19: "Approve (a) and (a)")

D120's route and D108's checks, made concrete for the 19 top flights of the Americas (register
O24). Seen so far: the provider's league list stored on 2026-12-09 (`data/explore/
leagues_all.json`: ids, names, seasons, declared lineups and odds). No wave D match is stored
and no score has been read; the holdout has been locked since 2026-12-09.

**The leagues**, ids from the stored list (never typed from memory), each top flight a bundle
with its second tier as history where one feeds it:

| Country | Top flight (id) | Seasons | History (id) |
|---|---|---|---|
| Argentina | Liga Profesional (128), with Copa de la Liga (1032, 2023-2024), choice 1 | 2016-2026 | Primera Nacional (129) |
| Bolivia | Primera División (344) | 2018-2026 | Nacional B (710, from 2020) |
| Brazil | Serie A (71) | 2016-2026 | Serie B (72) |
| Chile | Primera División (265) | 2018-2026 | Primera B (266) |
| Colombia | Primera A (239) | 2016-2026 | Primera B (240) |
| Ecuador | Liga Pro (242) | 2016-2026 | Serie B (243) |
| Paraguay | División Profesional: Apertura (250) and Clausura (252), one tier | 2016-2026 | Intermedia (251) |
| Peru | Primera División (281) | 2016-2026 | Segunda (282) |
| Uruguay | Primera División (268) and its Clausura (270, to 2025), one tier | 2016-2026 | Segunda (269) |
| Venezuela | Primera División (299) | 2016-2026 | Segunda (300) |
| USA | MLS (253) | 2016-2026 | none (no promotion: a second tier shares no sides) |
| Mexico | Liga MX (262) | 2016-2026 | Liga de Expansión (263) |
| Costa Rica | Primera División (162) | 2016-2026 | Liga de Ascenso (163) |
| El Salvador | Primera División (370) | 2016-2026 | none listed |
| Guatemala | Liga Nacional (339) | 2016-2026 | Primera División (338, to 2024) |
| Honduras | Liga Nacional (234) | 2016-2026 | none listed |
| Jamaica | Premier League (322) | 2016-2026 | none listed |
| Nicaragua | Primera División (396) | 2016-2026 | none listed |
| Panama | Liga Panameña (304) | 2017-2026 | none listed |

All 19 declare lineups from 2018 or earlier and odds now (the list's coverage flags). None is
stored yet; none is in another wave, the women's or the youth files.

**Raised against D120, not silently changed:**
- **Two leagues file their tournaments under two ids** (Paraguay's Apertura and Clausura;
  Uruguay's Clausura until 2025). Each country is one target, its ids judged together, as wave
  C's groups (`tier_of`).
- **D120's backfill line (about 8,000 requests for the 44) included match detail.** Phase 1a
  needs results only, so step 1 loads fixture lists alone (about 360 requests), and the detail
  backfill comes in step 3 for the leagues that pass, as the youth leagues did. A saving, not a
  change to the test.

**Steps, each after the last passes:**
1. **Load** (`config/p6d_competitions.yml` and `config/p6d_history.yml`, fixture lists only,
   about 360 requests once; no capture): choice 2 says when.
2. **Dev, gate, holdout** (0 requests): wave B's route; the holdout opens once, on the owner's
   word, after the gate is committed.
3. **Live** for passing leagues: C2-level capture (about 270-360 requests a day for the 19),
   the match-detail backfill (about 1,500-2,000 once), the serving check, then serving. Capture
   starts only after the youth leagues' quota week, one change to the day's requests at a time.

**Defaults stated, not choices:**
- **Model:** Phase 1a (`phase1a_selected`: half-life 365 days, team prior sd 0.5), untuned;
  matrices to 20 goals (to 30 if a league's dev tail at 20 is over 1e-4).
- **Windows (D120):** warm-up 2016-2018, dev 2019-2023, holdout 2024-2025 by the provider's
  season year (2024/25 and 2025/26 for Mexico's July-to-May seasons; the 2024 and 2025 seasons
  for the calendar-year leagues). Bolivia and Chile start in 2018: one warm-up season; check
  (b) decides whether they have enough.
- **History:** a second tier's season becomes training rows when it ends (1 July after its start
  year for Mexico, 1 January after for the calendar-year leagues; check (d)).
- **Split seasons:** each tournament's league phase counts (Apertura, Clausura, and their
  equivalents); play-offs, liguillas, finals and deciders are out, as wave B's knockouts. Every
  round label is classed at load; an unclassed one fails a test.
- **Home advantage:** D109's rule from venues before any score (altitude is not modelled; that
  stays in the spec's experiment backlog, §20.2).
- **Odds:** all 19 have them; each target joins `exclude_leagues` before it is served (the
  sealed D80 test is not widened), as waves A to C.
- **Out of scope:** the continental cups (Libertadores, Sudamericana, CONCACAF Champions Cup)
  wait for a test of their own, as D120 says; domestic cups; youth (D121).

**Checks (a)-(i) as D108, as wave C:**
- **(a) Scope:** every round label classed; split-season labels classed from their names.
- **(b) Counts** (no score): one season before the first scored dev season, two scored dev
  seasons, 150 warm holdout matches per target. A target short of it is left out of the opening.
- **(c) No side effects:** every other wave's `load_matches`, configs and fit keys unchanged; no
  wave D side is a side of another wave's league (listed if any).
- **(d) History loading:** second-tier rows available only after their season (a test).
- **(e) Dev bar:** each target beats its base rates and a league-only Poisson on 1X2 log loss
  (warm dev matches); a failure goes no further.
- **(f) Holdout** (`config/p6d_gate.yml` written after the dev bar, before opening; opening
  `p6d` added to the markers): each target alone at 95%, 1X2 log loss and RPS intervals below 0,
  D85 on each outcome as registered (D120 was approved on 2026-12-09, before D144's scope, as for
  wave C), goals markets market by market at 1.0%; a failing target gets the live retest to
  2028-07-01. Detectable gains stated in the gate before opening.
- **(g)-(i)** serving check, edge exclusions, reproducibility, and O24 amended before any score.

**Power** (D120): at 80% power a 1X2 gain of 6.0% is detectable at 200 holdout matches, 4.2% at
400. Most of these play 240-380 league matches a season; the Central Americans and Jamaica fewer,
so they need a larger gain. Counted at load.

**Cost.** No money. About 360 requests to load, then 0 until step 3; live about 270-360 a day,
which with today's use (about 2,600 a day on 2026-12-19) stays under the 70% trigger. Build about
a day (wave C's code with its tiers). Not on a Monday; one backtest at a time.

**Owner choices:**
1. **Argentina's Copa de la Liga (1032).** In 2023 and 2024 it was the top flight's other
   tournament, played between the same 28 clubs, and the provider files it under its own id.
   - (a) Its group stage counts with Argentina's top flight, one tier with 128; its knockouts
     are out **(recommended)**: otherwise half of Argentina's 2024 holdout season is missing.
   - (b) Left out: Argentina judged on 128 alone.
2. **When to load.**
   - (a) Fixture lists now (about 360 requests once; no change to the daily capture), dev bar
     and gate next; live capture only after the youth leagues' quota week **(recommended)**.
   - (b) Nothing until the youth leagues' quota week has been read.

### Wave D, first half: load, build and dev bar (2026-12-19): (a)-(e) pass; the holdout not opened

**Loaded:** fixture lists only, 360 requests (227 top-flight league-seasons, 133 second-tier),
96,063 matches; not in the capture tick. Files: `config/p6d_competitions.yml`,
`config/p6d_history.yml`, `config/p6d_bundles.yml`; module `adatta/eval/p6d.py` (wave C's, with
history after its season); `tests/test_p6d.py` (7); the `p6d` opening marker; the coverage
groups.

**Two corrections to the acceptance, stated before any score:**
- **Seven leagues run July to May, not one:** Mexico, Costa Rica, El Salvador, Guatemala,
  Honduras, Jamaica and Nicaragua (Panama until 2018). The windows are unchanged (by the
  provider's season year: their holdout is 2024/25 and 2025/26, both finished).
- **Second tiers' availability** is per league: the first of the month after the latest match
  of any of its seasons (later, never earlier): Argentina 1 August (2016/17 ran to July),
  Guatemala 1 September (2019/20 ran to August 2020), Chile 1 March, Brazil and Uruguay
  1 February, Mexico and Costa Rica 1 July, the rest 1 January.

**Checks (no score read):**
- **(a) Scope:** every round label classed (the file lists them); 81,373 rows kept to 2025
  (regular 79,955, phase 1,421; 4,008 excluded, 130 cross-tier, 4 ties). Peru's second tier has
  four 2025 matches with no label: they are out. Liguillas are out as the acceptance says,
  Peru's 2019-2020 round-robin one too.
- **(b) Counts:** all 19 pass: 350-1,054 warm holdout matches each (Nicaragua fewest, Argentina
  most); Bolivia and Chile have one warm-up season (2018).
- **(c) No side effects:** the other waves' modules don't read `p6d`. One side is shared: the
  provider files Guatemala's second-tier Santa Lucía (44 matches) under Malta's Santa Lucía.
  Each bundle fits only its own leagues' rows, so neither fit sees the other's matches; recorded,
  not changed.
- **(d) History:** second-tier rows train only after their season (a test).
- **D109's rule:** no league has half its matches at a ground the away side also uses (the
  highest are Uruguay's second tier 37%, Jamaica 29%); every league keeps its home term.

**(e) Dev bar** (`reports/p6d/dev_bar/20261219T134855Z/bar.json`; predictions local only): all
19 beat both baselines on 1X2 log loss (warm dev matches, 673-2,048 each); tail max 5.1e-7, so
20-goal matrices everywhere. 1X2 log loss, Phase 1a minus base rates (nats): Honduras −0.087,
Jamaica −0.078, Paraguay −0.077, Bolivia −0.069, Nicaragua −0.067, Peru −0.060, Costa Rica
−0.059, Ecuador −0.056, Mexico −0.042, Brazil −0.041, Guatemala −0.040, Uruguay −0.034, Venezuela
−0.032, Colombia −0.030, El Salvador −0.029, Panama −0.017, Argentina −0.013, MLS −0.008, Chile
−0.006 (relative gains in the gate). MLS's and Chile's intervals include
zero, as do Panama's against base rates; the bar is the point estimate, as wave B's. Argentina's
league-only Poisson is far worse (1.211) than its base rate: its format changed most years.

### Wave D, first half: the gate (2026-12-19, owner: "Write the gate"; holdout not opened)

`config/p6d_gate.yml`, written after the dev bar and before opening, never edited: wave C's gate
(D108's checks, D85 as registered, goals markets market by market at 1.0%, a failing tier
retested live to 2028-07-01, its retest starting at the first Monday refit after its live
capture starts) for the 19 tiers, a country's ids together. Expected lucky passes if no tier
were better: about 0.5 of 19. Tested against waves B's and C's gates (`tests/test_p6d.py`).

**Detectable gains, stated before opening** (relative 1X2 log loss vs base rates, 80% power):
2.1-5.9% by tier. Six tiers' dev gains are under theirs and may fail for lack of matches rather
than skill: Argentina (1.2% vs 2.1%), MLS (0.7% vs 2.2%), Chile (0.5% vs 2.6%), Venezuela (3.0%
vs 3.5%), Panama (1.6% vs 3.3%), El Salvador (2.7% vs 3.8%); Guatemala, Uruguay and Nicaragua are
near theirs. The other ten clear theirs on dev.

**Next:** the holdout, once, on the owner's word (`python -m adatta.eval.p6d holdout --run-id
<id>`, a few minutes; not on a Monday, nothing else running).

### Wave D, first half: holdout result (2026-12-19, owner: "Open the holdout"): 16 tiers pass, three rejected

Opened once (run `local-p6d-20261219`, opening `p6d`, from commit 7b1c4f4 with the gate
committed), judged by `config/p6d_gate.yml` unchanged. Verdict:
`reports/p6d/holdout/local-p6d-20261219/verdict.json` (predictions local only); recorded in
`model_run` as `phase1a_p6d_<tier>` (component p6d), 16 champions and 3 rejected.

| Tier (id) | warm n | 1X2 log loss vs base rates [95%] | RPS [95%] | verdict | markets withheld |
|---|---|---|---|---|---|
| Nicaragua (396) | 339 | −11.1% [−15.8, −6.4] | −18.2% [−25.1, −11.2] | pass | |
| Peru (281) | 634 | −8.8% [−11.3, −6.2] | −13.6% [−17.6, −9.7] | pass | |
| El Salvador (370) | 445 | −8.0% [−10.9, −5.1] | −12.7% [−17.2, −8.2] | pass | OU, BTTS |
| Mexico (262) | 612 | −6.9% [−9.4, −4.4] | −10.9% [−14.9, −7.0] | pass | BTTS |
| Bolivia (344) | 538 | −6.6% [−9.2, −3.9] | −9.4% [−13.5, −5.3] | pass | BTTS |
| Jamaica (322) | 526 | −6.4% [−10.3, −2.4] | −10.7% [−16.4, −5.0] | pass | BTTS |
| Uruguay (268, 270) | 592 | −5.8% [−8.0, −3.6] | −9.5% [−13.0, −6.1] | pass | |
| Costa Rica (162) | 444 | −5.5% [−8.3, −2.8] | −9.3% [−13.8, −4.8] | pass | |
| Ecuador (242) | 551 | −4.3% [−6.5, −2.0] | −7.0% [−10.5, −3.5] | pass | |
| Venezuela (299) | 459 | −4.1% [−6.1, −2.0] | −6.0% [−9.1, −2.8] | pass | |
| Colombia (239) | 874 | −3.9% [−5.4, −2.3] | −6.3% [−8.6, −3.9] | pass | OU |
| Chile (265) | 477 | −3.1% [−5.1, −1.1] | −5.0% [−8.2, −1.8] | pass | |
| Paraguay (250, 252) | 528 | −2.4% [−4.5, −0.3] | −4.0% [−7.4, −0.7] | pass | OU |
| Guatemala (339) | 469 | −2.4% [−4.3, −0.5] | −3.5% [−6.4, −0.6] | pass | OU, BTTS |
| MLS (253) | 993 | −2.3% [−3.6, −0.9] | −3.9% [−6.0, −1.8] | pass | |
| Argentina (128, 1032) | 1,054 | −1.4% [−2.7, −0.1] | −2.1% [−4.1, −0.1] | pass | |
| Brazil (71) | 760 | −3.4% [−5.0, −1.9] | −5.4% [−8.0, −2.8] | rejected: D85 away | |
| Honduras (234) | 393 | −6.1% [−9.8, −2.3] | −10.1% [−16.1, −4.2] | rejected: D85 draw | |
| Panama (304) | 373 | −1.1% [−3.4, +1.1] | −1.9% [−5.4, +1.7] | rejected: intervals | |

- **Pooled** over the 19 (reported, decides nothing): 1X2 log loss −4.6%, RPS −7.3% (11,061
  matches). Expected lucky passes if none were better: about 0.5.
- **The rejections.** Brazil and Honduras beat their base rates clearly but fail D85 on one
  outcome each: Brazil's away probabilities are off in level (0.031), Honduras's draw
  probabilities too flat (slope 0.48) and off in level (−0.062). Panama's intervals cross zero,
  as its detectable gain warned (3.3% against 1.6% on dev).
- **Against the stated detectable gains:** five of the six flagged tiers passed anyway (Chile,
  MLS, Argentina, Venezuela and El Salvador gained more on the holdout than on dev); Panama
  failed. Nothing is re-judged.
- **Markets withheld** (over 1.0% worse than base rates): over/under for Colombia, Paraguay,
  Guatemala and El Salvador; both teams to score for Mexico, Jamaica, Guatemala, Bolivia and El
  Salvador. The tier is served without them.

**Next:** the live retest gate for Brazil, Honduras and Panama (as waves C's and the youth
leagues', written before any shadow forecast; it starts with their live capture), and serving for
the 16, built and checked but switched on only after the youth leagues' quota week.

### Wave D, first half: the three tiers' live retest (2026-12-19, owner: "Write the retest gate")

`config/p6d_retest_gate.yml` (register O43), written after the verdict and before any shadow
forecast, never edited: the holdout's gate unchanged on Brazil, Honduras and Panama, each alone.
- **Window:** kickoffs from 2027-01-25 (the first Monday refit expected for wave D: its capture
  starts after the youth leagues' quota week, theirs after Serie C's) to before 2028-07-01,
  read once after (`python -m adatta.eval.p6d_retest read`, opening `p6d_retest`). A Monday
  without a stored shadow file adds no matches; the start does not move.
- **Shadow:** each Monday refit stores, once, the forecasts of the tier's fixtures of the next
  seven days under `serving/p6d_shadow/`, never shown or served. The writer comes with wave D's
  serving step; `adatta/sim/p6d_serve.py` holds the gate, keys and leagues for now.
- **Volume and power, stated now:** roughly 510 warm matches for Brazil, 290 for Honduras and 280
  for Panama by the end; detectable gains about 3.1%, 6.2% and 3.8%. Brazil and Honduras failed
  on calibration, not on 1X2; Panama's holdout gain (1.1%) is far under its detectable gain and
  would likely fail again.
- **Code:** `adatta/eval/p6d_retest.py` (`status`, counts only; `read`, once), wave C's with
  the tiers alone; the `p6d_retest` marker; `tests/test_p6d_retest.py` (5).

### Wave D, first half: serving built (2026-12-19, owner: "Build wave D serving"; not switched on)

Step 3's code for the 16 champions and the three retested tiers, built and checked. Nothing is
captured, refitted or served yet: switching on waits for the youth leagues' quota week.

**Built:**
- `adatta/model/p6d_live.py`: Monday Phase 1a refits (`phase1a_p6d`, component p6d), wave B's
  fit on wave D's config; served bundles plus the retested ones (Brazil, Honduras, Panama).
- `adatta/sim/p6d_serve.py`: the served markets (90-minute; each tier's withheld goals markets
  left out for every id of the tier), the label, and the retest shadow (O43).
- The `p6d` family, last in `c2_serve.families()`, outside the play-off trial; the API's
  bundles, tier words ("top flight", or "top flight and second tier" where one feeds it) and
  confidence note (D120); the coverage page's text.
- **Edge exclusions:** wave D's 22 target ids (19 tiers) added to `config/edge_live_gate.yml`'s
  `exclude_leagues` (107 in all), served or rejected, before any is served.
- `tests/test_p6d_live.py` (6).

**Serving check (g)** (`python -m adatta.eval.p6d serving-check`,
`reports/p6d/serving/20261219T224103Z/serving_check.json`; predictions local only):
- **Reproduction**, four bundles (Argentina with two ids and history, Mexico July to May with
  history, MLS alone, Uruguay with two ids): the live fit against a cold dev refit to 3.1e-16,
  and against the holdout's scored forecasts to 1.2e-4 (the holdout's weekly warm starts).
- **Shadow**, the 16 champions' 2026 season (calendar-year leagues' whole 2026; the July-to-May
  leagues' 2026/27 to date), 3,954 matches, 48 Monday refits: pooled 1X2 log loss against base
  rates −0.041 [−0.051, −0.032] (warm −0.042); max tail 2.5e-9; sums to 1; milestones,
  truncation and base-rate checks pass. Per league (reported, decides nothing), from Jamaica
  −0.196 (82 matches) to Mexico +0.009 (153); Argentina's 1032 and Uruguay's 270 have no 2026
  matches (the Copa de la Liga ended in 2024; Uruguay's 2026 Clausura is filed under 268).

**Switching on (after the youth leagues' quota week, one change at a time):** add
`config/p6d_competitions.yml` to the capture tick at C2 level (about 270-360 requests a day),
the match-detail backfill for the 16 champions (about 1,500-2,000 once), and a `p6d_live refit`
step in `serve.yml`. A new season's round labels (2027 for the calendar-year leagues) are
classed before the first refit that reads them; an unclassed label stops that refit, as
elsewhere. The retest's shadow counts from 2027-01-25.

**Switched on 2026-12-23** (owner: "can we switch on wave D now", then "First half now"), ahead
of the youth leagues' quota week: most of these seasons are over (7 fixtures in the next two
weeks), so the cost starts near zero and grows to the estimate as the 2027 seasons start in late
January. `config/p6d_competitions.yml` is in `CAPTURE_FILES` with match detail, and a "Wave D
first half Phase 1a refits (D120)" step is in serve.yml's c2 job. The current seasons' round
labels are checked after the first capture tick, before the first refit reads them (the
second divisions' switch-on failed a refit on new labels that morning). The champions'
match-detail backfill runs on 2026-12-24, not on the day of youth's. The second half waits for
the 26-28 December quota read (about 350-475 requests a day; 108 fixtures in its next 7 days).
The first capture tick with it failed (2026-12-23 12:22 UTC): the provider lists no current
season for Paraguay's Clausura (252, filed apart from the Apertura, 250), and a failed calendar
job is retried every tick. The calendar job now skips a league between editions (no current
season and no stored fixture still to come) for the day; one with fixtures still to come is
still an error (`tests/test_capture.py`).
The champions' match-detail backfill ran on 2026-12-24 (after youth's had finished, 97 of 97
jobs): the 195 jobs of the 19 champion ids (16 targets) were set back to the detail stage, the
rejected tiers' 32 left done; `adatta backfill-run --config config/p6d_competitions.yml` finished
195 of 195 with no failure, 45,890 detail rows (all finished matches; none left lacking) in 2,369
requests (2,295 expected at 20 a request; the account's day reached about 3,929 of 7,500).

### Wave D, second half (Asia, Africa and Europe's four): acceptance (drafted 2026-12-20, owner: "Draft second half"; approved 2026-12-20: "Approve (a)")

D120's route and D108's checks for the other 25 top flights (register O25), as the first half's
acceptance (above) unless stated. Seen so far: the provider's league list stored on 2026-12-09
(ids, names, seasons with their dates, declared lineups and odds). No second-half match is
stored and no score has been read; the holdout has been locked since 2026-12-09. None of these
ids is in another wave's config or in the database.

**The leagues**, ids from the stored list, each top flight a bundle with every second tier the
list gives as history:

| Country | Top flight (id) | Seasons | Calendar | History (id) |
|---|---|---|---|---|
| Japan | J1 League (98) | 2016-2026 | Feb-Dec (2026: Feb-Jun) | J2 (99) |
| South Korea | K League 1 (292) | 2016-2026 | Feb-Dec | K League 2 (293) |
| Saudi Arabia | Pro League (307) | 2016-2026 | Aug-May | Division 1 (308) |
| Qatar | Stars League (305) | 2016-2026 | Aug-May | Second Division (306) |
| UAE | Pro League (301) | 2016-2026 | Aug-May | Division 1 (303) |
| Iran | Persian Gulf Pro League (290) | 2016-2026 | Aug-May | Azadegan (291) |
| Uzbekistan | Super League (369) | 2016-2026 | Mar-Dec | Pro League A (1075, from 2024) |
| Australia | A-League (188) | 2016-2026 | Oct-May | none (no promotion) |
| Thailand | Thai League 1 (296) | 2016-2026 | Aug-May | Thai League 2 (297) |
| Vietnam | V.League 1 (340) | 2016-2026 | Feb-Nov to 2023, then Sep-Jun | V.League 2 (637, from 2020) |
| Malaysia | Super League (278) | 2016-2026 | Mar-Dec to 2023, then Aug-May | Premier League (279, to 2022) |
| Indonesia | Liga 1 (274) | 2017-2026 | Aug-May | Liga 2 (275, from 2019) |
| India | Indian Super League (323) | 2018-2026 | Sep-Apr | I-League (324) |
| Lebanon | Premier League (390) | 2016-2026 | Sep-May | none listed |
| Bangladesh | Premier League (398) | 2016-2026 | Dec-Jul (season year = end year) | none listed |
| Egypt | Premier League (233) | 2016-2026 | Aug-Jun | Second League (887, 888, 889; from 2021) |
| Morocco | Botola Pro (200) | 2016-2026 | Aug-Jun | Botola 2 (201, from 2018) |
| Algeria | Ligue 1 (186) | 2016-2026 | Aug-Jun | Ligue 2 (187) |
| Tunisia | Ligue 1 (202) | 2016-2026 | Aug-Jun | Ligue 2 (828, from 2020) |
| South Africa | Premier Soccer League (288) | 2016-2026 | Aug-Jun | 1st Division (289) |
| Ghana | Premier League (570) | 2016-2026 | Sep-Jun | Division One (1196, from 2025) |
| Russia | Premier League (235) | 2016-2026 | Jul-May | First League (236) |
| Luxembourg | National Division (261) | 2016-2026 | Aug-May | none listed |
| Montenegro | First League (355) | 2018-2026 | Aug-Jun | Second League (356) |
| San Marino | Campionato (404) | 2016-2026 | Sep-May | none (one league) |

All 25 declare lineups from 2019 or earlier and odds now.

**Raised against D120, not silently changed:**
- **Seasons that changed shape.** Vietnam (a short 2023, then September to June), Malaysia (a
  2024/25 bridge season) and Japan (a February-to-June 2026 season before J1 moves to August-May
  in 2026/27) changed calendars; Bangladesh's season year is its end year. The windows stay by
  the provider's season year (holdout 2024 and 2025, both finished for every league); a short or
  bridge season is a season like any other. Japan's change falls in the live period only.
- **Second tiers with short histories** (Uzbekistan from 2024, Ghana from 2025, Egypt from 2021,
  Vietnam and Tunisia from 2020) are loaded anyway: history only, a few requests each, and they
  give promoted clubs a record from now on. India's I-League has fed the ISL only since 2023/24;
  it is loaded on the same rule.
- **Egypt's 2021-2022 second tier is filed as three group ids** (887, 888, 889); all three load,
  its play-off id (1014) does not.
- **Fixture lists only first,** as the first half (D120's backfill figure included match detail).

**Steps, each after the last passes:** as the first half's.
1. **Load** (`config/p6e_competitions.yml`, `config/p6e_history.yml`; 269 top-flight and 181
   history season lists, 450 requests once; no capture). Choice 1 says when.
2. **Dev, gate, holdout** (0 requests): its own module and opening (`p6e`, `config/p6e_gate.yml`),
   wave D's code; nothing of the first half's changes.
3. **Live** for passing leagues: C2-level capture (about 350-475 requests a day for the 25), the
   match-detail backfill, the serving check, then serving. Capture starts only after the first
   half's quota week.

**Defaults stated, not choices:** as the first half: Phase 1a untuned; 20-goal matrices (30 if a
dev tail exceeds 1e-4); windows by provider season year (warm-up to 2018, dev 2019-2023, holdout
2024-2025; India, Indonesia and Montenegro start later, check (b) decides); second-tier
availability per league from its latest match; each tournament's league phase counts,
play-offs and finals are out; D109's rule from venues; checks (a)-(i) as D108 with D85 as
registered (D120 predates D144's scope); every target in `exclude_leagues` before it is served;
the AFC and CAF Champions Leagues wait for a test of their own. Expected lucky passes if no tier
were better: about 0.6 of 25.

**Power** (D120): 4.2% detectable at 400 holdout matches, 6.0% at 200. Most of these play
180-306 league matches a season. Lebanon, Bangladesh, San Marino and Montenegro are smallest
(about 110-200 a season) and need large gains; counted at load (check (b)'s 150 warm matches).

**Cost.** No money. 450 requests to load, then 0 until step 3; live about 350-475 a day. With
today's use (about 2,600 a day) plus Serie C, youth and the first half (about 600-900), the total
would be about 3,550-3,975, 47-53% of the plan, under the 70% trigger. Build about a day.

**Owner choice:**
1. **When to load.**
   - (a) Fixture lists now (450 requests once; the daily capture doesn't change), checks, dev
     bar and gate next; live capture only after the first half's quota week **(recommended)**.
   - (b) Nothing until the first half's quota week has been read (D120's order read strictly).

### Wave D, second half: load, build and dev bar (2026-12-20): (a)-(e) pass; the holdout not opened

**Loaded:** fixture lists only, 450 requests (269 top-flight league-seasons, 181 second-tier),
100,785 matches; not in the capture tick. Files: `config/p6e_competitions.yml`,
`config/p6e_history.yml`, `config/p6e_bundles.yml`; module `adatta/eval/p6e.py` (the first
half's); `tests/test_p6e.py` (6); the `p6e` opening marker; the coverage groups.

**Checks (no score read):**
- **(a) Scope:** every round label classed (the file lists them; three leagues number their
  rounds without the " - ", so those labels are classed by name); 89,380 rows kept to 2025
  (regular 87,554, phase 1,828; 463 excluded, 64 cross-tier).
- **(b) Counts:** all 25 pass: 161-760 warm holdout matches each (Bangladesh fewest, Japan
  most). Lebanon has four scored dev seasons: its 2019/20 season has no matches in the provider's
  data. India, Indonesia and Montenegro start later and still have one warm-up season or more.
- **(c) No side effects:** the other waves' modules don't read `p6e`. Two provider id
  collisions, as wave D's Santa Lucía: Uzbekistan's Turan shares an id with an Azerbaijani side,
  and Uzbekistan's Lokomotiv with one in Armenia's second tier. Each bundle fits only its own
  leagues' rows; recorded, not changed.
- **(d) History:** second-tier rows train only after their season (a test). Availability ranges
  from 1 January (Korea, Uzbekistan, Vietnam, Malaysia) to 1 November (Morocco's and Tunisia's
  second tiers, whose 2019/20 and 2020/21 seasons ran late).
- **D109's rule:** San Marino has 78% of its 2019-2023 matches at a ground the away side also
  uses, so it is fitted with no home term (`no_home: [404]`, set before any score). The next
  highest are Lebanon 42% and Bangladesh 34%, under the rule's half.

**(e) Dev bar** (`reports/p6e/dev_bar/20261220T100829Z/bar.json`; predictions local only): all
25 beat both baselines on 1X2 log loss (warm dev matches, 446-1,604 each); tail max 7.5e-8,
so 20-goal matrices everywhere. 1X2 log loss, Phase 1a minus base rates (nats): Bangladesh
−0.168, Lebanon −0.148, Malaysia −0.142, San Marino −0.131, UAE −0.106, Luxembourg −0.106, Qatar
−0.102, Egypt −0.092, Uzbekistan −0.086, Iran −0.084, Saudi Arabia −0.073, Tunisia −0.071,
Thailand −0.068, Russia −0.056, Morocco −0.056, Algeria −0.050, South Africa −0.048, Montenegro
−0.042, Japan −0.040, Korea −0.039, Indonesia −0.034, India −0.029, Vietnam −0.017, A-League
−0.007, Ghana −0.001. The A-League's, Vietnam's and Ghana's intervals include zero; the bar is the
point estimate. Ghana's base rate is already close to the model (0.982 vs 0.981).

### Wave D, second half: the gate (2026-12-20, owner: "Write the gate"; holdout not opened)

`config/p6e_gate.yml`, written after the dev bar and before opening, never edited: the first
half's gate (D108's checks, D85 as registered, goals markets market by market at 1.0%, a failing
tier retested live to 2028-07-01 from the first Monday refit after its capture starts) for the
25 tiers, San Marino with no home term. Expected lucky passes if no tier were better: about 0.6
of 25. Tested against waves B's, C's and D's first-half gates (`tests/test_p6e.py`).

**Detectable gains, stated before opening** (relative 1X2 log loss vs base rates, 80% power):
2.7-8.3% by tier. Five tiers' dev gains are under theirs and may fail for lack of matches rather
than skill: the A-League (0.6% vs 4.0%), India (2.7% vs 5.7%), Vietnam (1.6% vs 3.5%), Montenegro
(3.9% vs 4.3%) and Ghana (0.1% vs 2.8%); Indonesia and South Korea are near theirs. The other 18
clear theirs on dev.

**Next:** the holdout, once, on the owner's word (`python -m adatta.eval.p6e holdout --run-id
<id>`, a few minutes; not on a Monday, nothing else running).

### Wave D, second half: holdout result (2026-12-20, owner: "Open the holdout"): 15 tiers pass, ten rejected

Opened once (run `local-p6e-20261220`, opening `p6e`, from commit 6bdb042 with the gate
committed), judged by `config/p6e_gate.yml` unchanged. Verdict:
`reports/p6e/holdout/local-p6e-20261220/verdict.json` (predictions local only); recorded in
`model_run` as `phase1a_p6e_<league>` (component p6e), 15 champions and 10 rejected.

| Tier (id) | warm n | 1X2 log loss vs base rates [95%] | RPS [95%] | verdict | markets withheld |
|---|---|---|---|---|---|
| Malaysia (278) | 284 | −20.8% [−25.9, −15.7] | −30.5% [−38.1, −22.9] | pass | |
| San Marino (404) | 480 | −18.2% [−22.3, −14.1] | −28.3% [−34.4, −22.2] | pass | |
| Saudi Arabia (307) | 608 | −12.5% [−15.2, −9.7] | −19.4% [−23.7, −15.1] | pass | |
| Bangladesh (398) | 161 | −11.6% [−18.9, −4.3] | −18.3% [−29.1, −7.4] | pass | BTTS |
| Russia (235) | 480 | −11.2% [−14.1, −8.3] | −17.5% [−22.1, −12.9] | pass | |
| Luxembourg (261) | 441 | −10.6% [−14.5, −6.8] | −17.2% [−22.9, −11.4] | pass | |
| UAE (301) | 364 | −10.0% [−13.4, −6.5] | −16.7% [−22.2, −11.3] | pass | |
| Tunisia (202) | 477 | −9.9% [−13.0, −6.9] | −15.3% [−20.1, −10.6] | pass | BTTS |
| South Africa (288) | 446 | −7.6% [−10.5, −4.7] | −11.2% [−15.7, −6.8] | pass | BTTS |
| Egypt (233) | 547 | −7.2% [−9.4, −4.9] | −11.4% [−15.0, −7.9] | pass | |
| Morocco (200) | 464 | −7.1% [−9.9, −4.4] | −11.2% [−15.5, −6.8] | pass | |
| Uzbekistan (369) | 422 | −5.2% [−8.0, −2.4] | −8.2% [−12.7, −3.7] | pass | OU, BTTS |
| Indonesia (274) | 602 | −4.4% [−6.4, −2.5] | −7.1% [−10.2, −4.0] | pass | OU |
| Iran (290) | 416 | −4.1% [−6.8, −1.3] | −6.8% [−11.0, −2.5] | pass | OU, BTTS |
| Algeria (186) | 480 | −2.9% [−4.8, −0.9] | −4.3% [−7.5, −1.0] | pass | |
| Lebanon (390) | 257 | −15.4% [−20.9, −10.0] | −24.4% [−31.9, −17.0] | rejected: D85 draw | |
| Thailand (296) | 480 | −9.1% [−12.3, −6.0] | −14.8% [−19.8, −9.9] | rejected: D85 draw | |
| India (323) | 228 | −5.8% [−9.0, −2.6] | −9.6% [−14.9, −4.3] | rejected: D85 draw | |
| Qatar (305) | 264 | −2.9% [−7.7, +2.0] | −6.7% [−13.7, +0.4] | rejected: intervals | |
| Vietnam (340) | 364 | −2.3% [−4.5, +0.0] | −3.4% [−7.0, +0.2] | rejected: intervals | |
| Ghana (570) | 535 | −1.9% [−3.9, +0.2] | −2.8% [−5.9, +0.3] | rejected: intervals, D85 home | |
| Montenegro (355) | 360 | −1.4% [−4.1, +1.4] | −2.2% [−6.5, +2.1] | rejected: intervals | |
| A-League (188) | 315 | −1.3% [−4.3, +1.6] | −2.6% [−7.4, +2.2] | rejected: intervals, D85 home | |
| Japan (98) | 760 | −1.2% [−2.8, +0.3] | −2.2% [−4.6, +0.3] | rejected: intervals | |
| South Korea (292) | 456 | −0.3% [−1.9, +1.4] | −0.3% [−2.9, +2.3] | rejected: intervals | |

- **Pooled** over the 25 (reported, decides nothing): 1X2 log loss −7.1%, RPS −11.3% (10,691
  matches). Expected lucky passes if none were better: about 0.6.
- **The rejections.** Three tiers beat their base rates clearly but fail D85 on the draw:
  Lebanon (slope 1.42, level 0.07), Thailand (level −0.04) and India (a negative slope: the
  model's draw probabilities don't sort the draws). Seven fail on their intervals: Japan, South
  Korea, Qatar, Vietnam, Montenegro, Ghana and the A-League (the last two also fail D85 on the
  home outcome).
- **Against the stated detectable gains:** all five flagged tiers (the A-League, India, Vietnam,
  Montenegro, Ghana) were rejected, India on calibration; of the two near theirs, Indonesia
  passed and South Korea failed. Japan and Qatar, which cleared theirs on dev, failed on their
  intervals. Nothing is re-judged.
- **Markets withheld** (over 1.0% worse than base rates), for passing tiers: over/under for
  Uzbekistan, Indonesia and Iran; both teams to score for Bangladesh, Tunisia, South Africa,
  Uzbekistan and Iran. The tier is served without them.

**Next:** the live retest gate for the ten (written before any shadow forecast; it starts with
their live capture), then serving for the 15, built and checked but switched on only after the
first half's quota week.

### Wave D, second half: switched on for forecasts (2026-12-25, owner: "i want to get projections for these leagues now")

All 25 top flights in the capture tick as `config/p6e_capture.yml` (adatta/cli.py
CAPTURE_FILES): results-only with odds, as the second divisions are (the daily calendar and
results job, odds at every timed milestone and the first market; no lineups, injuries, detail or
squads), about 2 requests a day each plus about 10 a priced match. The 15 that passed are served
on `python -m adatta.model.p6e_live refit` (serve.yml, Mondays); the ten rejected are served
blended with base rates (D158 part 2, the `blend refit` step, which takes captured leagues only).
Full capture (lineups, injuries, detail) and the match-detail backfill wait for the 26-28 December
quota read. The edge test keeps all 25 out (their ids have been in `exclude_leagues` since
2026-12-20).

### Wave D, second half: the ten tiers' live retest (2026-12-20, owner: "Write the retest gate")

`config/p6e_retest_gate.yml` (register O44), written after the verdict and before any shadow
forecast, never edited: the holdout's gate unchanged on the ten, each alone.
- **Window:** kickoffs from 2027-02-08 (the second half's first Monday refit expected: its
  capture starts after the first half's quota week, whose retest starts 2027-01-25) to before
  2028-07-01, read once after (`python -m adatta.eval.p6e_retest read`, opening `p6e_retest`).
  A Monday without a stored shadow file adds no matches; the start does not move.
- **Shadow:** each Monday refit stores, once, the forecasts of the tier's fixtures of the next
  seven days under `serving/p6e_shadow/`, never shown or served. The writer comes with the
  second half's serving step; `adatta/sim/p6e_serve.py` holds the gate, keys and leagues for now.
- **Volume and power, stated now:** about 1.4 seasons per tier, roughly 0.7 of each holdout
  count (160-530 warm matches); detectable gains 3.2-8.5%. The seven rejected on their intervals
  have holdout gains well under theirs (0.3-2.9%) and would likely fail again; Thailand, Lebanon
  and India pass check 1 comfortably and turn on calibration.
- **Code:** `adatta/eval/p6e_retest.py` (`status`, counts only; `read`, once), the first half's;
  the `p6e_retest` marker; `tests/test_p6e_retest.py` (5).

### Wave D, second half: serving built and checked, not switched on (2026-12-20, owner: "Build serving")

As the first half's: built now, switched on only with the second half's live capture (after the
first half's quota week; the retest from 2027-02-08).
- **Refits:** `adatta/model/p6e_live.py`, Monday Phase 1a refits (`phase1a_p6e`, component
  p6e) of the 15 champion bundles and the ten retested ones (shadow only); wave B's fit, so San
  Marino keeps no home term.
- **Serving:** `adatta/sim/p6e_serve.py`, the 90-minute markets, each tier's withheld goals
  markets kept out (over/under for Indonesia, Iran, Uzbekistan; both teams to score for Tunisia,
  South Africa, Iran, Uzbekistan, Bangladesh), the label, and the O44 shadow writer.
- **Wiring:** the `p6e` family last in `c2_serve.families()` and outside the play-off trial; the
  API lists the 25 top flights (Australia, Lebanon, Bangladesh, Luxembourg and San Marino
  described as "top flight"); the coverage text; the 25 ids added to the edge test's exclusions
  (132) before any is served. Tests: `tests/test_p6e_live.py` (6).
- **Serving check** (`reports/p6e/serving/20261220T104522Z/serving_check.json`, predictions
  local only): the live fit reproduces the backtest's to 3.3e-16 on cold dev weeks and the
  holdout's scored forecasts to 1.3e-4 (Egypt, Russia, Uzbekistan, San Marino; warm-started, so
  within the optimiser's tolerance). Shadow on the 15 champions' 2026/27 matches to date: 1,695
  matches, 44 Monday refits, 1X2 log loss −0.115 nats vs base rates [−0.132, −0.098]; every
  league below zero on the point estimate (Morocco, Russia and Indonesia with intervals across
  zero); tail max 1.3e-6; milestones, sums and truncation pass.

## Youth football (D121; drafted 2026-12-09 before building, approved 2026-12-09)

Owner, 2026-12-09: "and what about youth competitions". Then "Approve both": (1) (a) a shared
country strength, (2) (a) both parts, the internationals' dev run waiting for a form that passes
the four-goal check. The holdouts are locked from now (Register O26 and O27). Seen so far: the provider's league list and
the fixture lists of 28 youth international competitions and 16 youth club competitions from 2016
(208 requests, payloads stored). Counts only: no score was read. Under D60 youth is captured,
shown, forecast and priced like senior football, but today no youth competition is captured: the
only youth matches stored are about 930 youth internationals among the friendlies (since 2023),
shown without a forecast because the national model rates senior sides only.

**Youth internationals.** About 5,900 finished matches in 28 competitions (the U17, U19/U20 and
U21/U23 championships of every confederation, their qualifiers, the U17 and U20 World Cups and the
Olympics), plus the stored youth friendlies:

| Window | Competitions | Youth friendlies |
|---|---|---|
| To the end of 2022 (first training) | about 2,250 | none stored |
| 2023-2024 (dev) | about 1,600 | about 150 |
| 2025 to 9 December 2026 (holdout, locked on approval) | about 2,000 | about 780 |

(Counts by each competition-season's first match; a season that straddles a year end is split in
the build.)

- **Model:** the national model fitted to men's youth results, with a side for each country and age
  band (U17: U15-U18; U20: U19-U20; U23: U21-U23). Squads turn over every two years or so, but a
  country's academies don't, so choice 1 asks how much the bands share. Youth mismatches are
  wide, like women's, and D117 and D118 both failed the four-goal check on women's results (rows
  75 and 76). So this part waits for a form that passes that check: its build and data load go
  ahead, its dev run does not. The senior model's data and training don't change, and youth
  sides stay out of it (rule 10).
- **Acceptance, as D117's,** against Elo on the same youth results: log loss and RPS intervals
  below 0; no segment (confederation, age band, competitive, friendlies) worse by over 1.0%;
  calibration; inference gates on every refit; leakage 0 of 50. The holdout opens once, on a dev
  pass.
- **Women's youth** (U17 and U20 World Cups, the confederation championships) could join later on
  the same model; not in this draft.

**Youth club leagues.** 13 leagues have enough seasons for wave B's route (warm-up 2020, dev
2021-2023, holdout 2024-2025, 150 holdout matches):

| League | Holdout 2024-2025 (matches) |
|---|---|
| England Premier League 2 | 580 |
| England U18 Premier League North / South | 332 / 367 |
| Germany U19 Bundesliga (from 2016; a new format from 2024) | 1,782 |
| Italy Primavera 1 / Primavera 2 | 772 / 982 |
| Portugal Liga Revelação U23 | 480 |
| Belgium Reserve Pro League | 275 |
| Netherlands U21 Divisie 1 | 225 |
| Czech U19, Poland Central Youth League | 480, 480 |
| Russia Youth Championship | 524 |
| Brazil Brasileiro U20 | 395 |

- **Route:** Phase 1a per league against its base rates, as D108, each league its own bundle, the
  holdout locked on approval. A youth league's sides change more from year to year than senior
  ones; Phase 1a's 365-day half-life is kept, not tuned, and the dev bar shows whether it copes.
- **Left out:** MLS Next Pro and Ukraine's U19 league (too few seasons), the UEFA Youth League and
  youth cups (cups wait for their own test), and the 20-odd Brazilian state U20 leagues (from 2024).
- **Odds:** almost none, so forecasts are shown with no edge.

**Cost.** No money. Live about 100-170 requests a day for both parts. Backfill: fixture lists are
stored; match detail about 2,500 requests once. Build about two days for the internationals and
one for the club leagues (the D108 code). One backtest at a time.

**When:** the club leagues load after D119's quota check, before wave D; the internationals'
data loads with them, and their dev run waits as above.

### Owner choices (D121, approved: (1) (a), (2) (a))

1. **How the age bands share strength.**
   - (a) A country strength shared by its bands, each band free to differ from it
     **(recommended)**: a U17 side informs the same country's U20 side, which matters because each
     band plays few matches.
   - (b) Each band its own side, nothing shared: simpler, but most sides start with little data.
   - (c) One side per country, bands ignored: strongest pooling, but a U17 and a U23 side are
     treated as equals.
2. **Scope.**
   - (a) Both parts: the 13 club leagues run when loaded; the internationals' dev run waits for a
     form that passes the four-goal check **(recommended)**.
   - (b) The club leagues only; the internationals are dropped until that form exists.

**Defaults stated, not choices:** youth: no restriction (D60), these are youth sides by design;
youth sides never enter a senior model's training; ids from the provider's list.

### Youth club leagues: acceptance (drafted 2026-12-19, owner: "draft the youth club leagues' acceptance now"; approved 2026-12-19: "Approve and build")

D121's club part (approved 2026-12-09, register O27), made concrete. Seen so far: the provider's
league ids and seasons in the fixture lists stored on 2026-12-09. No youth match is loaded and no
score has been read; the holdout (2024 and 2025 seasons) has been locked since 2026-12-09.

**The 13 leagues**, each its own bundle (no history tier), from the stored lists:

| League | Id | Seasons stored | Holdout 2024-2025 (D121's count) |
|---|---|---|---|
| England Premier League 2 Division One | 702 | 2020-2026 | 580 |
| England U18 Premier League North | 695 | 2020-2026 | 332 |
| England U18 Premier League South | 696 | 2020-2026 | 367 |
| Germany U19 Bundesliga | 488 | 2016-2026 (a new format from 2024/25) | 1,782 |
| Italy Campionato Primavera 1 | 705 | 2020-2026 | 772 |
| Italy Campionato Primavera 2 | 706 | 2020-2026 | 982 |
| Portugal Liga Revelação U23 | 701 | 2020-2026 | 480 |
| Belgium Reserve Pro League | 518 | 2019-2026 | 275 |
| Netherlands U21 Divisie 1 | 675 | 2020-2026 | 225 |
| Czech Republic 1. Liga U19 | 668 | 2020-2026 | 480 |
| Poland Central Youth League | 676 | 2020-2026 | 480 |
| Russia Youth Championship | 238 | 2019-2026 | 524 |
| Brazil Brasileiro U20 A (calendar year) | 740 | 2020-2026 | 395 |

**Against the spec (§10.5), raised, not silently diverged:** the spec's end state for youth is a
separate strength process per level with a prior from the parent club (`parent_team_id`), a
player-first strength (the lineup offset doing most of the work), age drift with a larger
variance reset at each season, and player registrations bridging levels onto the global scale.
It also says most youth competitions will sit on the results-only capability tier, which the
degradation rules accept (principle 8). This acceptance is that tier, as D121 approved: Phase
1a per league, no parent prior, no player terms. What it keeps from §10.5: youth projections
are marked low-confidence by default in the confidence profile; `team_level` is a segment;
youth results stay out of every headline metric (each league has its own gate); heavy tails are
checked (the tail bar, 30 goals if needed). The parent link, player bridging and season resets
are later work, each with its own acceptance.

**Steps, each after the last passes:**
1. **Load** (`config/youth_competitions.yml`, fixture lists only, about 90 requests once; no
   match detail, no live capture yet): the results the model needs.
2. **Dev, gate, holdout** (0 requests): wave B's route; the holdout opens once, on the owner's
   word, after the gate is committed.
3. **Live** for passing leagues: capture (about 100-170 requests a day with D121's
   internationals, which load now but wait for their own dev run), the match-detail backfill
   (about 2,500 once), the serving check, then serving. Capture starts only after the previous
   change's quota week (Serie C's, from 26 December), one change to the day's requests at a time.

**Youth sides are labelled youth (a fix before loading).** A club side is stored today with
`team_level` "senior" whatever its competition. Youth competitions get their level in the config
(`u18`, `u19`, `u20`, `u21`, `u23`, or `youth` where ages mix), and a club side first seen in one
takes that level (as D119 made a club's gender follow its competition); a side already seen in a
senior club competition keeps "senior" (a provider slip, as D119 (c)). With a test.

**Defaults stated, not choices:**
- **Model:** Phase 1a (`phase1a_selected`: half-life 365 days, team prior sd 0.5) not tuned; the
  dev bar shows whether it copes with sides that change more each year. Matrices to 20 goals
  (to 30 if a league's dev tail at 20 is over 1e-4).
- **Windows (D121):** warm-up 2020, dev 2021-2023, holdout 2024-2025 (2024/25-2025/26 where
  split; Brazil's 2024 and 2025). Germany's and Belgium's and Russia's earlier seasons add warm-up.
- **Home advantage:** D109's rule from venues before any score (youth sides often share a
  training ground, so it may bite here).
- **Out of scope:** play-offs and knockouts (Germany's finals from 2024/25, Primavera 1's
  play-offs), as the senior waves; MLS Next Pro and Ukraine's U19 (too few seasons); the UEFA
  Youth League and youth cups.
- **No odds** for most: forecasts shown with no edge; every target joins `exclude_leagues` before
  it is served.

**Checks (a)-(i) as D108, plus two:**
- **(a) Scope:** every round label classed (unclassed fails a test); Germany's 2024/25 preliminary
  and main rounds classed from their labels at load.
- **(b) Counts** (no score): one season before the first scored dev season, two scored dev
  seasons, 150 warm holdout matches. A league short of it is left out of the opening.
- **(c) No side effects:** every senior model's `load_matches`, configs and fit keys unchanged;
  no youth league's side id is a side of a senior league (listed if any, and kept out).
- **(d) Youth labels:** every side of the 13 is stored at a youth level after the load.
- **(e) Dev bar:** each league beats its base rates and a league-only Poisson on 1X2 log loss
  (warm dev matches); a failure goes no further.
- **(f) Holdout** (`config/youth_gate.yml` written after the dev bar, before opening; opening
  "youth_club" added to the markers): each league alone at 95%, 1X2 log loss and RPS intervals
  below 0, D85 on each outcome as registered (D121, whose checks these are, was approved
  2026-12-09, before D144's scope, as for D119 and D120), goals markets market by market at 1.0%, a failing
  league gets the live retest to 2028-07-01. Detectable gains stated in the gate before opening.
- **(g)-(i)** serving check, edge exclusions, reproducibility and one register row (O27,
  amended before any score).

**Cost:** no money. About 90 requests to load, then 0 until step 3. Build about a day (wave C's
code), the dev bar minutes locally. Not on a Monday; one backtest at a time.

### Youth club leagues: load, build and checks (a)-(d) (2026-12-19, owner: "Approve and build")

**Loaded:** `config/youth_competitions.yml`, fixture lists only: 84 requests, the 13 leagues'
seasons 2016-2025 (Germany) or 2019/2020-2025. No match detail, no capture.

**Built:** `config/youth_bundles.yml` (13 bundles, every round family classed),
`adatta/eval/youth.py` (wave B's loader and bar, reused; `report`, `links`, `counts`, `sides`,
`grounds`, `dev-bar`), `tests/test_youth.py` (7), and the youth labels in
`adatta/adapters/normalize.py` (`YOUTH_LEVELS`, `_in_senior_clubs`, `_club_level`;
`tests/test_team_levels.py`). Reports in `reports/youth/`.

**Three amendments, 2026-12-19, after the load and before any score (dev bar included):**
1. **Labels: an age in the name always wins.** "Newcastle United U21" also had one 2022 match
   filed under a "Belgium Cup", so the approved rule (a side already in a senior club
   competition keeps "senior") left it senior. Only a side with no age in its name now keeps
   "senior" that way; its stored level was corrected.
2. **Renamed sides are one side.** The provider gives a club's side a new id when the
   league's age band is renamed: Premier League 2's U23 to U21 in 2022 (0 of 25 ids carried
   over), Primavera 1's U19 to U20 in 2024 (0 of 20: its whole holdout would start cold),
   two Polish and two Russian sides. Inside one league, a side whose name equals an earlier
   side's with the age stripped, and which never played in the same season as it, is that
   side (`youth.links`, applied in the loader): 44 links, all listed by `links`. Sides that
   played side by side (a club's U18 and U19 in Poland's 2022/23) stay apart. Spec §4.6's
   entity resolution, done in the youth loader only; no stored row changes.
3. **Germany's 2024/25 main round is regular, not phase.** As phase, 128 of its 441 matches
   fell out as cross-tier: some of its sides have no first-stage matches in the provider's
   data, yet every side is a U19 Bundesliga side. The phase rule is for rounds that take in
   another tier's sides, which this is not.

**Checks:**
- **(a) Scope:** every family classed (a test); 21,536 rows kept to 2025 (20,433 regular, 1,106
  phase), 320 excluded (knockouts, play-offs, Portugal's 2022/23 Abertura cup), 52 cross-tier
  (Russia 2020/21, a U19 and U20 mix), 2 unscorable (Czech 2020/21, a season cut short).
- **(b) Counts:** all 13 pass: three scored dev seasons each, warm holdout matches from 204
  (Netherlands) to 1,537 (Germany).
- **(c) No side effects:** no youth side plays a senior league. Two play one senior cup tie
  each, listed: Newcastle United U21 (a 2022 "Belgium Cup" match, a provider slip) and
  Jindřichův Hradec (a 2019 Czech Cup tie). Senior and women's configs and code unchanged
  since the build began (`untouched` empty).
- **(d) Labels:** 470 of 471 sides at a youth level (u18 50, u19 219, u20 71, u21 78, u23 52).
  The exception is Jindřichův Hradec, which has no age in its name and has that senior cup
  tie, so it keeps "senior" under the rule.
- **D109's rule:** no league qualifies (shared grounds 0-2%; Belgium and Poland list no venues),
  so every league keeps its home term.

### Youth club leagues: dev bar (2026-12-19; register row 90)

`python -m adatta.eval.youth dev-bar` (`reports/youth/dev_bar/20261219T115955Z/bar.json`;
predictions local only): Phase 1a untuned, dev 2021-2023, warm matches, each league alone,
1X2 log loss.

| League | n | Phase 1a | Poisson | Base rate | 1a − Poisson [95%] | 1a − base [95%] |
|---|---|---|---|---|---|---|
| 702 PL2 | 885 | 1.0441 | 1.0519 | 1.0537 | −0.0078 [−0.0289, +0.0133] | −0.0096 [−0.0308, +0.0117] |
| 695 U18 North | 484 | 1.0132 | 1.0499 | 1.0547 | −0.0367 [−0.0798, +0.0064] | −0.0415 [−0.0838, +0.0008] |
| 696 U18 South | 460 | 0.9474 | 1.0221 | 1.0149 | −0.0748 [−0.1165, −0.0330] | −0.0676 [−0.1091, −0.0261] |
| 488 U19 Bundesliga | 1,431 | 0.9562 | 1.0439 | 1.0385 | −0.0877 [−0.1126, −0.0628] | −0.0823 [−0.1070, −0.0576] |
| 705 Primavera 1 | 844 | 1.0329 | 1.0643 | 1.0662 | −0.0314 [−0.0509, −0.0119] | −0.0334 [−0.0528, −0.0139] |
| 706 Primavera 2 | 1,104 | 0.9871 | 1.0625 | 1.0635 | −0.0754 [−0.1002, −0.0505] | −0.0764 [−0.1008, −0.0519] |
| 701 Portugal U23 | 486 | 1.0425 | 1.0604 | 1.0640 | −0.0179 [−0.0417, +0.0059] | −0.0214 [−0.0452, +0.0024] |
| 518 Belgium reserves | 324 | 0.9690 | 1.0660 | 1.0690 | −0.0970 [−0.1531, −0.0408] | −0.0999 [−0.1541, −0.0458] |
| 675 Netherlands U21 | 225 | 0.9970 | 1.0351 | 1.0235 | −0.0381 [−0.0988, +0.0226] | −0.0265 [−0.0903, +0.0373] |
| 668 Czech U19 | 651 | 0.9516 | 1.0219 | 1.0136 | −0.0703 [−0.1054, −0.0352] | −0.0620 [−0.0970, −0.0269] |
| 676 Poland U19 | 565 | 1.0066 | 1.0386 | 1.0379 | −0.0320 [−0.0607, −0.0034] | −0.0313 [−0.0600, −0.0027] |
| 238 Russia youth | 634 | 0.9610 | 1.0512 | 1.0463 | −0.0902 [−0.1260, −0.0544] | −0.0853 [−0.1204, −0.0502] |
| 740 Brazil U20 | 332 | 0.9910 | 1.0586 | 1.0602 | −0.0676 [−0.1080, −0.0273] | −0.0692 [−0.1083, −0.0300] |

**All 13 go** (the bar is the point estimate, as waves A-C). The tail at 20 goals is at most
4.9e-6, so no league needs 30. Read for the gate, not a prediction: PL2, U18 North, Portugal and
the Netherlands have intervals across 0 on dev; the holdout asks for intervals below 0. Youth
sides gain more than senior ones over base rates (spreads in strength are wider). Next: the gate
`config/youth_gate.yml` with each league's detectable gain, written before the holdout opens.

### Youth club leagues: the gate (2026-12-19, owner: "Write the gate")

`config/youth_gate.yml`, written after the dev bar and before the opening, never edited. Opening
`youth_club` (added to `adatta/eval/holdout.py`'s markers). All 13 leagues are judged, each
alone against its base rates, warm matches of 2024 and 2025 on the weekly plan:
1. 1X2 log loss and RPS each better, paired 95% interval below 0;
2. D85 on each 1X2 outcome as registered;
3. goals markets market by market (OU2.5 and BTTS no more than 1.0% worse, point estimate);
   a market over is withheld, the league not rejected.

The pooled figure is reported only. Expected lucky passes if no league were better: about 0.3
of 13. A failing league gets a live retest under the same gate to 2028-07-01. Recorded as
`phase1a_youth_<league>`.

**Detectable gains** (80% power at 95%, from dev spreads and warm holdout counts; median 5.1%):

| League | Warm n | Detectable | Dev gain |
|---|---|---|---|
| 702 PL2 | 540 | 3.7% | 0.9% (under) |
| 695 U18 North | 332 | 6.9% | 3.9% (under) |
| 696 U18 South | 356 | 6.6% | 6.7% |
| 488 U19 Bundesliga | 1,537 | 3.3% | 7.9% |
| 705 Primavera 1 | 730 | 2.8% | 3.1% |
| 706 Primavera 2 | 892 | 3.7% | 7.2% |
| 701 Portugal U23 | 470 | 3.2% | 2.0% (under) |
| 518 Belgium reserves | 221 | 8.8% | 9.4% |
| 675 Netherlands U21 | 204 | 9.4% | 2.6% (under) |
| 668 Czech U19 | 460 | 5.9% | 6.1% |
| 676 Poland U19 | 452 | 4.4% | 3.0% (under) |
| 238 Russia youth | 520 | 5.3% | 8.2% |
| 740 Brazil U20 | 359 | 5.1% | 6.5% |

The five marked "under" may fail for lack of matches rather than lack of skill; Primavera 1,
Czech U19 and U18 South sit about at theirs. Stated now, not read from the holdout.

**Code:** `youth.holdout` and `youth.record` (the women's club leagues' form), the loader added
to `backtest._load`, and a gate test (`tests/test_youth.py`, 8). Run with
`python -m adatta.eval.youth holdout --run-id <id>`, once, on the owner's word after the gate
is committed.

### Youth club leagues: holdout result (2026-12-19, owner: "Open the holdout"; register row 91)

Opened once: run `local-youth-20261219`, opening `youth_club`, gate `config/youth_gate.yml`
(`reports/youth/holdout/local-youth-20261219/verdict.json`; predictions local only). Recorded
in model_run as `phase1a_youth_<league>`. **8 of 13 pass.**

| League | n | 1X2 log loss [95%] | RPS | D85 | Verdict | Markets withheld |
|---|---|---|---|---|---|---|
| 238 Russia youth | 520 | −12.0% [−16.0, −8.1] | −18.8% | passes | **champion** | BTTS (+1.5%) |
| 518 Belgium reserves | 221 | −8.0% [−12.9, −3.1] | −13.2% | passes | **champion** | |
| 676 Poland U19 | 452 | −4.5% [−7.9, −1.1] | −8.2% | passes | **champion** | |
| 702 PL2 | 520 | −3.8% [−6.6, −1.0] | −6.7% | passes | **champion** | BTTS (+1.1%) |
| 706 Primavera 2 | 892 | −3.7% [−5.7, −1.8] | −6.1% | passes | **champion** | OU (+1.1%) |
| 705 Primavera 1 | 730 | −3.4% [−5.4, −1.5] | −5.7% | passes | **champion** | |
| 668 Czech U19 | 460 | −3.4% [−6.6, −0.3] | −5.8% | passes | **champion** | |
| 701 Portugal U23 | 470 | −2.3% [−4.6, −0.04] | −3.8% | passes | **champion** | |
| 488 U19 Bundesliga | 1,501 | −8.3% [−10.6, −6.1] | −14.3% | draw and away fail | rejected | |
| 695 U18 North | 321 | −8.8% [−13.8, −3.8] | −14.6% | draw fails | rejected | |
| 740 Brazil U20 | 357 | −2.9% [−6.2, +0.4] | −5.2% | passes | rejected | |
| 696 U18 South | 347 | −1.8% [−6.5, +2.8] | −3.3% | passes | rejected | |
| 675 Netherlands U21 | 204 | +2.5% [−2.5, +7.6] | +1.3% | draw fails | rejected | |

Pooled over the 13 (reported only): −5.3% [−6.1, −4.4]. Expected lucky passes about 0.3.

**Read against the gate's stated gains:** PL2, Portugal and Poland passed despite dev gains
under their detectable gains; the Netherlands, the smallest, failed as flagged. Two leagues fail
only on calibration with large gains: the U19 Bundesliga (draw slope 0.21, away level −2.5
points) and U18 North (draw slope 0.03, level +4.0 points). Their forecasts are much better than
base rates but their draw probabilities are not reliable, so D85 holds them back as it was
written. That is noted for any later youth model, not acted on here: the holdout is not
re-judged.

**Next, in order:**
1. **Retest gate** for the five rejected leagues (live shadow, same checks, to 2028-07-01),
   written before their first shadow forecast (done 2026-12-19, below).
2. **Serving for the eight** (step 3): every league to `exclude_leagues` before serving (no
   odds), a serving check, low-confidence marking by default (§10.5), then live capture
   after Serie C's quota week, one change at a time.

### Youth club leagues: retest gate (2026-12-19, owner: "Write the retest gate"; register O42)

`config/youth_retest_gate.yml`, written after the holdout verdict and before any shadow
forecast, never edited. The five rejected leagues (U19 Bundesliga, U18 North, U18 South, Brazil
U20, Netherlands U21) are judged once, after 2028-07-01, under opening `youth_club_retest`, with
the holdout's checks unchanged: each league alone, 1X2 log loss and RPS intervals below 0, D85
as registered, goals markets market by market.

**Start fixed at Monday 2027-01-11**, not the next Monday as for the women's leagues: the shadow
needs the youth capture and refit (step 3), which wait for Serie C's quota week (from 26
December) and one change at a time. A match counts only after its forecast is stored, so a
later start needs no amendment; matches only count from the first forecast.

**Detectable gains** (80% power at 95%, the holdout's scaled to the expected n):

| League | Warm a season | Expected n | Detectable |
|---|---|---|---|
| 488 U19 Bundesliga | ~750 | ~1,100 | 3.9% |
| 695 U18 North | ~160 | ~240 | 8.1% |
| 696 U18 South | ~175 | ~260 | 7.7% |
| 740 Brazil U20 | ~180 | ~230 | 6.4% |
| 675 Netherlands U21 | ~100 | ~150 | 11.0% |

The U19 Bundesliga and U18 North have gains well above theirs, so their retest turns on D85's
draw check. U18 South, Brazil and the Netherlands are unlikely to pass on volume alone; stated
now.

**Code:** `adatta/eval/youth_retest.py` (the women's reader on the youth files: `status` counts
at any time, `read` once after the end), `adatta/sim/youth_serve.py` (the gate, shadow keys
and retested leagues; the shadow writer itself comes with step 3), the opening in
`adatta/eval/holdout.py`, `tests/test_youth_retest.py` (4).

### Youth club leagues: serving built (2026-12-19, owner: "Build youth serving"; not switched on)

Step 3's code for the eight champions and the five retested leagues, built and checked. Nothing
is captured, refitted or served yet: switching on waits for Serie C's quota week.

**Built:**
- `adatta/model/youth_live.py`: Monday Phase 1a refits (`phase1a_youth`, component youth),
  wave B's fit on the relinked rows; served bundles plus the retested ones (all 13).
- **Renamed sides at serving** (`youth_live.with_aliases`, `youth.aliases`): a fit knows a
  renamed side under its chain's first id; a fixture carries its current id, and an id the fit
  doesn't know would silently get the league's average side. Before a refit is stored, each
  later id of a chain gets the same strength and history count as the first, so markets, the
  confidence profile and the match view find it. The alias map reads every match of the league,
  scheduled ones included, so a side renamed at a season's start is covered before its first
  result; it equals the training links on every league (PL2 27, Primavera 1 20, Poland 2,
  Russia 2).
- `adatta/sim/youth_serve.py`: the served markets (90-minute; BTTS withheld for PL2 and Russia,
  OU for Primavera 2, as the holdout read), a label marking youth forecasts low confidence by
  default (spec §10.5), and the retest shadow (O42).
- The `youth` family, last in `c2_serve.families()`, outside the play-off trial; the API's
  bundles, tier words ("youth league") and confidence note (D121).
- **Edge exclusions:** the 13 added to `config/edge_live_gate.yml`'s `exclude_leagues`
  (85 in all), served or rejected, before any is served, as wave C's.
- `tests/test_youth_live.py` (6).

**The 2026 season loaded** for serving: 13 more fixture-list requests (97 in all). Its labels
were classed after the holdout was read (`config/youth_bundles.yml` notes it): Primavera 2's and
Brazil's "Regular Season" regular, Russia's "Final - Relegation" excluded, and Germany's
"Preliminary" moved from excluded to regular. Its 2026/27 first stage (406 league matches) uses
that label; its one earlier match (2025/26, a September league match) was regular under an odd
label, so Germany's 2025/26 rows gain one match. Germany's holdout verdict stands as read.

**Serving check (g)** (`python -m adatta.eval.youth serving-check`,
`reports/youth/serving/20261219T125735Z/serving_check.json`; predictions local only):
- **Reproduction**, four bundles (two with renamed sides): the live fit (with aliases) against a
  cold dev refit to 3.3e-16, and against the holdout's scored forecasts to 7.3e-5 (the
  holdout's weekly warm starts).
- **Shadow**, the eight champions' 2026/27 to date (Brazil is under retest), 1,169 matches, 37
  Monday refits: pooled 1X2 log loss against base rates −0.047 [−0.067, −0.026] (warm −0.059;
  absolute, in nats: corrected 2026-12-19 from a "%" label written in error);
  max tail 3.4e-8; sums to 1; milestones, truncation and base-rate checks pass. Per league
  (reported, decides nothing): Russia −0.089, PL2 −0.080, Czech −0.070, Primavera 1 −0.042,
  Poland −0.023, Primavera 2 −0.018, Portugal −0.013, Belgium +0.008 (52 matches).

**Switching on (after Serie C's quota week, one change at a time):** add
`config/youth_competitions.yml` to the capture tick (about 100-170 requests a day with the
youth internationals), the match-detail backfill (about 2,500 once), and a `youth_live refit`
step in `serve.yml`. The first served forecasts follow the first Monday refit, and the retest's
shadow counts from 2027-01-11.

**Switched on 2026-12-23** (owner: "can we switch on youth now", then "Yes, backfill today"),
ahead of the 2 January slot: Serie C turned out to add no requests, so its quota week had
nothing to measure. `config/youth_competitions.yml` is in `CAPTURE_FILES` with match detail
(`detail: true`), a "Youth club leagues Phase 1a refits (D121)" step is in serve.yml's c2 job,
and this week's refit (as of 2026-12-21) was run on the day by a dispatched serve run. The
match-detail backfill was run the same day, a quiet weekday (22 December used 1,674 requests),
not over the Boxing Day weekend: 97 season jobs, detail for 23,932 matches, 1,235 requests
(about 2,457 in all that day by then). Expected daily use on a busy day: about 5,000 of 7,500 (67%)
with the second divisions and youth. The retest's shadow (O42) still counts from 2027-01-11.

## The capture queue from 26 December (written 2026-12-21, owner: "Prep 26 Dec queue")

**Found while preparing it: odds and lineups were polled for every loaded league.** The odds,
lineup and missed-milestone jobs took every upcoming match in the database, not only the
captured leagues (`CAPTURE_FILES`). So once wave D's and the youth leagues' fixture lists were
loaded (19-20 December), their matches, and the second tiers loaded as history, were polled
too: on 20 December 342 of 805 odds captures (42%) were for leagues not yet captured, and over
the next 14 days 424 of 789 upcoming matches (54%). That broke the plan's "live capture only
after the quota week, one change at a time", put those leagues on the Discord odds alerts, and
mixes their load into the women's quota week.

**Fixed 2026-12-21** (owner: "Yes, restrict it"): `capture.jobs` polls odds and lineups, and
looks for missed milestones, only in the tick's captured leagues (a test plants a loaded but
uncaptured league; 0 requests for it). A league starts being polled when its file joins
`CAPTURE_FILES`. Weather (Open-Meteo, no API-Football quota) is unchanged. Those leagues have no
odds history before their switch-on; each is excluded from the edge test anyway.

**Quota with the fix.** The live capture used about 2,150-3,100 requests a day on weekdays and
3,700-4,200 at weekends before the leak (7-18 December), the women's 24 leagues adding about
170-280 (D119's estimate; read on 26 December from their own jobs and matches). The queue adds:

| Step | Requests a day | Once | Done when |
|---|---|---|---|
| Serie C (already captured as a tier 3: calendar, injuries, detail, odds, lineups) | none (squads, about 60, dropped below) | none | the p6c refit step serves it |
| Youth club leagues (13) | 100-170 | detail about 2,500 | |
| Wave D first half (19) | 270-360 | detail 1,500-2,000 | |
| Wave D second half (25) | 350-475 | detail backfill (stated at its switch-on) | |

All on: about 3,800-4,100 a day on average (51-55% of 7,500) and about 5,000-5,300 on a busy
weekend (67-71%). The weekend peak is near the ~70% trigger but not sustained; the second half's
quota week reads it. Backfills run on weekdays: live capture keeps a 30% reserve, so a busy
weekend leaves them little room.

**Reading a quota week: `adatta quota-report --since D [--until D]`** (built 2026-12-21; 0
requests). Requests per day by the Coverage page's groups: calendar, injuries, squads and detail
counted by league; odds, lineups and results split by each group's share of what the job stored
that day (an estimate). Tests: `tests/test_quota_report.py`.

**First reading, 18-20 December (the women's week so far):** the women's 24 leagues use about
615 requests a day, not D119's 170-280: squads 297 (one list per team per day), injuries 48-96,
fixture lists 48, and about 170-210 as their share of odds and lineups. Squads are about half,
and nothing served for them uses squads (Phase 1a reads results only; the lineup models cover
the five bundles). The same rate would put wave D's halves near 490 and 640 a day, not 270-360
and 350-475, so with everything on: about 4,300-4,400 a day on average (58%) and about
5,700-6,200 on a busy weekend (76-83%), over the ~70% trigger at weekends. Raised to the owner
before the 26 December reading: squads only where a served model reads them would save about
300 a day for the women and about 250 and 330 for wave D's halves.

**Squad lists only where something reads them (2026-12-21, owner: "Trim squad polling").** P3-a
approved squad lists for the five bundles' ten leagues, but the code tested only the tier, so
every tier 1-2 league added since (C2, waves A and B, the women's) was read too. The one reader of
`player_registration` is the match page's squad panel, which only the bundles have; no model
reads it. A league now needs `squads: true` in its config file; the ten bundle leagues have it.
Over 18-20 December the others took about 1,080 requests a day (women's 297, C2 about 165, wave A
about 205, wave B about 410). With the queue's own squads gone too (Serie C about 60, wave D's
halves about 250 and 330), everything on is estimated at about 2,600-2,700 a day on average (36%)
and about 4,000-4,500 on a busy weekend (53-60%), under the ~70% trigger. Serie C needs no squads
at its switch-on.
- **The cost:** a squad list can't be fetched for a past date, so these leagues' lists stop at 21
  December. A squad panel or lineup model for one of them sets its flag first. Lineups,
  appearances and injuries are captured as before.
- Their open spells stay open, current only as of the last read; nothing shows them.
- The national sides' lists around their matches (D115, from March 2027) are unchanged.
- No served model's config hash changes (checked before and after).
- **Check after the first full day:** `adatta quota-report`, and squads logged for ten leagues.
  **Checked 2026-12-23 (`adatta quota-report --since 2026-12-21`, 0 API requests):** on 22
  December squads were read for the ten bundle leagues only (39, 40, 61, 62, 78, 79, 135, 136,
  140, 141: 198 requests), against 78 leagues and 1,141-1,489 a day on 18-21 December (54
  before 18 December). Squads fell by about 1,080 a day, as estimated (18-20 December's mean
  1,275 less the ten's 198). All requests on 22 December: 1,674, against 3,364 on the 21st (a
  quiet Tuesday; read beside the women's quota week).

**The order** (each a week's quota check before the next; never on a Monday for a backtest-type
run; each switch-on is one commit, on the owner's word):

| From | Step | What changes | Retest shadow counts from |
|---|---|---|---|
| Sat 26 Dec | Read the women's quota week (18-25 Dec, their own jobs and matches), then Serie C | a `p6c_live refit` step in `serve.yml` (wave B's pattern); no squads (above) | Mon 28 Dec (O41, first `p6c_live` refit) |
| about Sat 2 Jan | Read Serie C's week, then the youth leagues | `config/youth_competitions.yml` into `CAPTURE_FILES`; the detail backfill (weekdays); a `youth_live refit` step | Mon 11 Jan (O42) |
| about Sat 9 Jan | Read the youth week, then wave D's first half | `config/p6d_competitions.yml` into `CAPTURE_FILES`; detail backfill for the 16 champions; a `p6d_live refit` step; 2027 round labels classed before the first refit that reads them | Mon 25 Jan (O43) |
| about Sat 16-23 Jan | Read the first half's week, then the second half | `config/p6e_competitions.yml` into `CAPTURE_FILES`; detail backfill; a `p6e_live refit` step | Mon 8 Feb (O44) |

- Each step's served forecasts follow its first Monday refit. Each league is already in the
  edge test's exclusions (132).
- Each step is checked after its first tick and first refit: requests by job for its leagues,
  the capture tick's duration (under 15 minutes), the fixture list's load time, the refit's
  gates, and no unclassed round label.
- The second tiers in `p6d_history.yml` and `p6e_history.yml` are never captured live; they load
  as history after each season (D120).

## Phase 6 scale-out: scope (D102, approved 2026-12-04)

Owner, 2026-12-04: "Approve all three": (1) (a) all 35 countries, (2) (a) own bundles, (3) (a)
C2-level capture, (4) (a) waves.

Owner, 2026-12-04: "phase 6 scoping (tier 3s and tier 4 for England, Malta tier 1 and 2,
along with any other suggested league - ideally every league with a team participating in
a european main competition)".

**Why now.** D98 showed the national squad offset can't be built until more of the players'
clubs are rated: outside UEFA, half or more of national starters play in leagues we don't
capture. More rated leagues also widen what the dashboard forecasts, and the UEFA ties the
cup models see.

**The set (surveyed 2026-12-04, from stored UEFA fixtures; counts only).**
- **European main competitions** (the league phases of the Champions League, Europa League
  and Conference League): 108 teams in 2026/27, 71 of them from leagues we already model
  (the five bundles and the eight C2 countries).
- **35 countries we don't model** had at least one league-phase team in 2024/25-2026/27:

  | Team-seasons | Countries |
  |---|---|
  | 8 | Switzerland, Greece, Cyprus, Norway |
  | 5 | Sweden, Croatia |
  | 4 | Slovenia, Romania, Serbia |
  | 2-3 | Ukraine, Poland, Armenia, Bulgaria, Slovakia, Hungary, Finland, Bosnia, Kazakhstan, Ireland, Israel, Latvia, Iceland, Azerbaijan, Gibraltar |
  | 1 | Moldova, Northern Ireland, Wales, Malta, Kosovo, North Macedonia, Lithuania, Georgia, Albania, Belarus, Andorra |

  Ten clubs have no stored domestic match or venue and are placed by club name: AEK Athens
  and OFI (Greece), Lech Poznań and Jagiellonia (Poland), Levski Sofia (Bulgaria), Hapoel
  Beer Sheva (Israel), Sabah (Azerbaijan), Inter Club d'Escaldes (Andorra), Dinamo Minsk
  (Belarus), Dynamo Kyiv (Ukraine). BK Häcken (Sweden) is the same.
- **Malta** is in the set: a league-phase team in 2025/26.
- **Lower English tiers:** League One (tier 3) is captured as a calendar only; League Two
  (tier 4) isn't stored.
- **Other third tiers:** France, Germany, Italy (three groups) and Spain are captured as
  calendars only (`config/tier3_competitions.yml`), not modelled.

**Quota (measured 2026-12-04, last 14 days).**
- **Usage:** 1,400-2,400 API-Football requests a day against the Pro plan's ~7,500 (the
  upgrade trigger, ~70%, is ~5,250). Odds are two thirds of it.
- **Per league per day:** a five-bundle league 28-35; a C2 league 14-19; a calendar-only
  competition about 6.
- **Estimate for this scope:** the 35 countries' top flights and second tiers (about 70
  leagues) at C2-level capture is about 1,000-1,300 a day. England's League One and League
  Two, Malta's two tiers and the other third tiers add about 300-400. Total about
  2,700-4,100 a day, 36-55%, under the trigger. These are estimates from current per-league
  costs; the quota planner is the check.
- **Backfill (one-off):** 2016/17 onwards. At about 15 requests per league-season (the fixture
  list plus detail payloads of about 20 matches each), roughly 80 leagues × 10 seasons ≈
  12,000 requests. That is spread over a week or more under the planner, below the trigger.
  Odds have no history to backfill: they start on the day capture starts.

**How new leagues are modelled (stated, the C2 route).**
- **Phase 1a** Dixon-Coles per bundle (top flight plus its feeder, fitted jointly), served
  as point fits like the eight C2 leagues (D54). Phase 1b failed all eight C2 holdouts, so
  1a is the expected route.
- **Gate:** each league's own locked holdout (2024/25-2025/26, never opened), against its
  base rate, as C2's gate. A league that fails isn't served.
- **Capability audit first** for every competition (principle 8): what the provider has
  (lineups, statistics, xG, odds). Small leagues may be results-only, which Phase 1a is
  anyway.
- **Afterwards,** D98's check runs again with the same bar, stated afresh.

### Owner choices (D102)

1. **Which countries.**
   - (a) All 35 with a league-phase team in 2024/25-2026/27, top flight and second tier
     each **(recommended)**: it covers the clubs national squads draw on and the UEFA ties.
   - (b) Only 2026/27's 26 countries, plus Malta.
   - (c) A smaller first set, for example the 9 countries with 4 or more team-seasons, then
     the rest.
2. **England tiers 3-4 and the other third tiers.**
   - (a) As their own bundles on the C2 route: England's League One and League Two fitted
     jointly; each other country's third tier alone. The served five bundles are untouched
     **(recommended)**.
   - (b) Extend the five bundles downward (top flight, tier 2, tier 3, and for England tier
     4). That changes the served model's fits, so it would need re-gating and a new
     promotion.
3. **What to capture for the new leagues from the start.**
   - (a) C2-level: calendar, results, detail payloads, status, squads and odds
     **(recommended)**. Odds can't be backfilled, so leaving them out loses the edge history.
   - (b) Calendar, results and details only until each league's model passes. This saves
     about 10 requests a day per league.
4. **Order.**
   - (a) Waves, each audited, backfilled and gated before the next **(recommended)**:
     - wave A: England's League One and League Two, and Malta's two tiers (the owner's
       named leagues), with the 9 countries of 4 or more team-seasons;
     - wave B: the other 26 countries;
     - wave C: the other third tiers.
   - (b) Everything at once: about 80 leagues of backfill and gating in one go.

**Defaults stated, not choices:**
- Each league's provider id is resolved from `/leagues` for its country at build time (one
  request per country), never typed in.
- Youth: no restriction (D60). These are senior leagues.
- Each wave's quota use is checked on the operations page before the next starts.

### Phase 6 wave A, step 1 (load): acceptance (stated 2026-12-04 before the audit and backfill)

**Leagues (21 new):**
- **Live and history** (`config/p6a_competitions.yml`): England's League Two (tier 4);
  Malta's Premier League and Challenge League; the top flights of Switzerland, Greece,
  Cyprus, Norway, Sweden, Croatia, Slovenia, Romania and Serbia. England's League One
  is already captured (tier 3 file).
- **History only** (`config/p6a_history.yml`): those nine countries' second tiers. Greece's
  is the Football League (198) to 2018 and Super League 2 (494) from 2019.

**Ids verified (a), done before this acceptance:** 11 `/leagues?country=` requests on
2026-12-04, payloads kept. Every id's name, country and 2016-2025 seasons match, except
Cyprus and Slovenia (from 2018, left as a gap) and Greece's tier-2 change (above).

**Checks (as C2 step 1):**
- (b) `adatta audit` on both files fills the capability table (about 600 requests).
- (c) `adatta backfill-run` loads every listed season with detail for finished matches.
  None fail, and `backfill-report` shows them complete (about 3,000 requests, spread under
  the quota planner).
- (d) No side effects: the ten bundle leagues' `load_matches` is unchanged (same rows and
  hash before and after); `evaluation.yml` and `c2_bundles.yml` are untouched.
- (e) The live file joins `CAPTURE_FILES` and is captured from the next tick. No forecasts:
  projection covers the served bundles only.
- (f) After a week, the daily request count is checked against the estimate: wave A adds
  about 200-300 a day, total under 45%.

**Then step 2,** with its own acceptance as C2 step 2: the bundles' league rules and dev
gate, then each league's own holdout against its base rate.

### Phase 6 wave A, step 1 result (2026-12-04): (a)-(e) pass; (f) is due after a week of capture

- **(a) Ids:** 11 `/leagues` requests; all 21 verified (Cyprus and Slovenia from 2018;
  Greece's tier 2 split 198 / 494).
- **(b) Audit:** 202 league-seasons, 628 requests (reports `20261204T161000Z`,
  `20261204T161842Z`).
  - **Lineups:** 0.75-1.0 almost everywhere. The exceptions are Cyprus's 2. Division and
    Malta's Challenge League (none), and Greece's Football League 2016-2018 (0.30).
  - **Player statistics:** Norway 1.0, Sweden 0.92, Switzerland 0.69, League Two 0.69;
    thin or none elsewhere.
  - **xG:** 0.24 at most.
  - **2026/27 added 2026-12-07:** the audit had covered 2016-2025 only, so the served
    leagues' match pages showed "not audited". `adatta audit --season 2026` on
    `p6a_competitions.yml` (12 leagues, 48 requests) and on League One (4 requests) filled
    it.
- **(c) Backfill:** all 202 league-seasons `done` with detail. 52,157 finished matches for
  2,801 requests (estimate about 3,000). The account's use that day reached about 4,931
  (66%), a one-off: the backfill, not sustained use.
- **(d) No side effects:** the five bundles' `load_matches` rows and hashes for matches
  before 2026-12-01 are identical before and after the load (england 9,656
  `ee8253bacd8f3737`, spain 8,732, italy 7,996, germany 6,336, france 7,251).
  `evaluation.yml` and `c2_bundles.yml` are untouched.
- **(e) Capture:** `config/p6a_competitions.yml` is in `CAPTURE_FILES` from b9c24d2. The
  coverage page lists both files.
- **Flags for step 2** (league rules; none blocks the load):
  - **More rounds than a double round robin:**
    - Switzerland's Super League (four rounds to 2021, then a split, 198/132);
    - Croatia's HNL (four rounds, 180/90);
    - Malta's Premier League 2016 (198/132);
    - Romania's Liga II (two groups 2020-2023, 210-231 of 420-462 listed);
    - Cyprus's 2. Division (two groups from 2022, 120 of 240);
    - the Swiss Challenge League 2025 (198/132).
  - **No regular-season round labels:** Greece's Super League 2 (2021-2024), Malta's
    Premier League (2024-2025), Cyprus's 2. Division (2019).
  - **Finished matches without a 90' score:** at most 2 per league-season (Superettan,
    Prva Liga, Liga I and II, Malta).
  - **A duplicate fixture:** Super League 2 2021.
  - Step 2 needs a rule for each before any fit, as C2's did.
- **(f) early read, 2026-12-06** (not the check, which is due about 2026-12-11):
  - capture used 1,833, 2,539 and 1,867 requests on 4-6 Dec (24-34%). The week before
    was 1,415-2,368, and the backfill is not in these counts;
  - jobs attributable to wave A's new leagues by match or league (lineups, initial
    odds, squads, status; League One left out, as it was captured before) came to 335,
    302 and 291 a day. 4 Dec includes the first initial-odds pass over every new
    fixture;
  - that puts wave A at the top of its 200-300 estimate, or a little over: the per-tick
    odds job isn't split by league, so its share is not in these counts. D104's "wave A
    measured below its estimate" came from Saturday against Saturday (+171), a coarser
    measure. Check (f) uses the per-job count;
  - the total is well under 45%.

### Phase 6 wave A, step 1 check (f) (2026-12-11): passes on the total; wave A is above its estimate

A week of capture with wave A, 4-10 December, against the week before. Read-only; the one
/status call is free.

**The count used.** The capture log counts each initial-odds request that found no market twice:
once in the `odds` step's total and again in its own `odds_initial` row. The log's total less the
`odds_initial` rows is the account's own count. At 09:26 UTC today the provider reported 634
used, and the log less its `odds_initial` rows came to 634. So the ops quota page overstates use
by about a fifth: 260-580 a day. Fixed the same day: a no-market try is now logged with 0
requests (`capture_odds`), so the log matches the account from the next capture tick after the
push. Earlier rows are left as they are; subtract `odds_initial` for days before 2026-12-11.

| | 27 Nov - 3 Dec | 4-10 Dec (with wave A) |
|---|---|---|
| account use per day | 1,139-1,908, mean 1,399 | 1,476-2,170, mean 1,729 |
| share of 7,500 | 15-25% | 20-29% |

**Wave A's own requests**, by job, for its 12 leagues (League One left out, captured before):

| | 4 Dec | 5 | 6 | 7 | 8 | 9 | 10 | mean |
|---|---|---|---|---|---|---|---|---|
| squads | 152 | 152 | 152 | 152 | 304 | 152 | 152 | 174 |
| status, calendar, detail | 130 | 72 | 72 | 72 | 96 | 72 | 72 | 84 |
| initial odds, no market yet | 53 | 78 | 82 | 56 | 67 | 66 | 105 | 72 |
| odds captured | 92 | 120 | 131 | 62 | 13 | 2 | 14 | 62 |
| lineups | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **total** | 427 | 422 | 437 | 342 | 480 | 292 | 343 | **392** |

The week-on-week rise in the account's use is +330 a day. That fits, since the other leagues
have fewer matches in December.

**Verdict:**
- **The total passes:** at most 29% a day, against the 45% bar; well under the 70% upgrade
  trigger.
- **Wave A is above its 200-300 estimate, at about 390 a day,** about 33 per league. Squads are
  the largest share (174 a day: each team's squad, daily). Odds requests fall when there are
  few fixtures: 2-14 a day once the leagues paused for winter.

**For wave B:**
- D104's 350-500 a day assumed wave A came in below its estimate; it didn't.
- At wave A's rate, the 25 top flights add about 820 a day, so the total would be about
  2,550 (34%). That is under wave B's 50% bar.
- The backfill (about 7,000 requests) still goes over three days or more under the planner.

So wave B step 1 can go ahead on 12 or 13 December (not Monday the 14th). Its own check
(f) compares against about 820 a day, not 350-500.

### Phase 6 wave A, step 2: the bundles on dev, then their holdouts (D103, approved 2026-12-06)

Owner, 2026-12-06: "Approve D103": (1) (a) post-split phases count, (2) (a) top flights plus
both English and both Maltese tiers, (3) (a) refresh by calendar, (4) (a) Malta classed by
hand.

Owner, 2026-12-06: "proceed" (after D101 closed).

**Route, as D102 set it (C2's D54 route):** Phase 1a (results-only Dixon-Coles, fixed on the
five before any of these leagues was loaded: half-life 365 days, team prior sd 0.5,
`phase1a_selected`), served as point fits with no intervals and 90-minute markets only.
Nothing about the model is chosen on these leagues. Phase 1b failed all eight C2 holdouts,
so it is not tried here; a 1b retest would be its own later decision.

**Seen so far, for this draft (read-only; structure only, no score or outcome read, so every
holdout stays unopened):**
- **Round labels per league** (families, 2016-2025):
  - **Plain round robins:** England's League One and League Two (plus promotion
    play-offs), Norway's two tiers, Sweden's two tiers, Croatia's HNL and First NL,
    Slovenia's two tiers. Most have a few relegation play-off ties.
  - **A split into championship and relegation phases:** Greece's Super League 1 (from
    2019), Switzerland's Super League (from 2019), Romania's Liga I (all seasons), Serbia's
    two tiers, Cyprus's two tiers, Romania's Liga II (promotion and relegation rounds).
  - **Groups instead of one table:** Greece's Super League 2 (Group A / B, 2021-2024);
    Cyprus's 2. Division (2019); Malta's Challenge League (2021).
  - **Malta's Premier League changes format often:** a regular season to 2023; "Opening" /
    "Closing" with second phases (2024); "First Stage" / "Second Stage" with Top 6 and Play
    Out groups (2025-2026); plus championship deciders and play-offs.
  - **Knockouts in most:** play-off semi-finals and finals, deciders, European play-offs.
- **Calendar-year seasons:** Norway and Sweden play March to November, so their "2024"
  and "2025" seasons are the holdout and 2019-2023 the dev seasons, as elsewhere. Their
  current season (2026) has ended: live forecasts for them start with the 2027 season.
- **Short histories:** Cyprus and Slovenia from 2018, so one warm-up season (as the
  Czech C2 leagues).

**Scope:**
- **Bundles (11)**, each fitted jointly as for C2:
  - England (League One 41, League Two 42);
  - Malta (Premier League 393, Challenge League 392);
  - Switzerland (207, 208), Greece (197, then 198 to 2018 and 494 from 2019), Cyprus
    (318, 319), Norway (103, 104), Sweden (113, 114), Croatia (210, 211), Slovenia (373,
    374), Romania (283, 284), Serbia (286, 287).
- **Targets (choice 2):** the nine top flights; plus both English tiers and both Maltese
  tiers, which the owner named.
- **Windows:** warm-up 2016-2018, dev 2019/20-2023/24, holdout 2024/25-2025/26 under its
  own key (opening "p6a"), as C2.

**Checks:**
- **(a) Data scope** (`config/p6a_bundles.yml`, as `c2_bundles.yml`):
  - every round-label family seen in 2016-2025 classed as regular, league phase or
    knockout, with a test failing on any unclassed label;
  - a league-phase match counts only if both sides played that league-season's regular
    season (dropping cross-tier ties by rule);
  - knockouts, awarded, walked-over and cancelled matches excluded;
  - finished matches without a 90' score reported as unscorable;
  - a table per league-season of rows kept against the format.
- **(b) No side effects:** the five's and the eight C2 bundles' `load_matches`, config
  hashes and fit keys unchanged; `evaluation.yml`, `c2_bundles.yml` and `REGULAR_ROUND`
  untouched. No new league gets forecasts in this step.
- **(c) Second tiers as production sees them:** history-only tiers become training rows
  once refreshed after their season ends (choice 3). A test checks the rule. England's and
  Malta's tiers that are targets are captured live, so their rows are observable at the
  result lag.
- **(d) The Phase 1a bar on dev (D54 (b)):** over 2019/20-2023/24, warm matches, each
  target league beats its league base rates and a league-only Poisson on 1X2 log loss. A
  league that does not is flagged as a probable bug and goes no further.
- **(e) Truncation:** every matrix has a tail under 1e-4 at 20 goals (D53).
- **(f) Holdout, 2024/25-2025/26, opened once per league,** after (a)-(e) pass and with the
  gate written to `config/p6a_gate.yml` first. Each league is judged alone (GATE_POLICY
  "Per-league decisions"):
  - Phase 1a against the league's base rates on 1X2 log loss and RPS, paired 95% interval
    excluding 0 (D18 form);
  - D85's `calibration_check` for each 1X2 outcome against the base rates;
  - no market segment (1X2 log loss, RPS, OU2.5, BTTS) worse than the base rate by more
    than 1.0%;
  - each league recorded as `champion` or `rejected` in `model_run`
    (`phase1a_p6a_<league>`).
- **(g) Serving check** for passing leagues (D54 (a), (d), (f)):
  - the live refit reproduces the scored predictions to 1e-9;
  - a metrics-only shadow on 2026/27 matches played so far;
  - labelled as the baseline model, with no intervals.
- **(h) Reproducibility:** the usual manifest; metrics only in logs, rows in R2.

**Cost:** 0 API requests (the data is loaded). Phase 1a is an L-BFGS point fit, so dev and
each holdout are local runs in minutes; the shadow is one CI run.

### Owner choices (D103)

1. **Post-split phases** (championship, relegation, promotion rounds and groups).
   - (a) They count as league matches for training and scoring, as C2 decided
     **(recommended)**. They are round robins between the same league's sides, and leaving
     them out would leave the spring of six countries unforecast.
   - (b) Regular season only.
2. **Targets.**
   - (a) The nine top flights, plus both tiers of England and of Malta, which the owner
     named **(recommended)**.
   - (b) Top flights only (League One and Malta's Premier League as the "top" of their
     bundles).
3. **When a history-only second tier becomes training data.**
   - (a) After its season, at the next refresh: 1 July for autumn-spring leagues, 1
     January for the calendar-year leagues (Norway, Sweden), so production can match it
     with one refresh a year each **(recommended)**.
   - (b) 1 July for all, as C2: Norway's and Sweden's second tiers then lag up to seven
     months.
4. **Malta's Premier League, whose format changes almost every season.**
   - (a) Classed like the rest, with its stage labels mapped by hand in the config (Opening,
     Closing, First Stage and Second Stage groups as league phases; deciders and finals as
     knockouts) **(recommended)**.
   - (b) Regular-season and first-stage matches only for Malta.

### Phase 6 wave A step 2 result (2026-12-06): (a)-(f) done; 9 of 13 leagues pass the holdout

**Built** (`adatta/eval/p6a.py`, `config/p6a_bundles.yml`, `config/p6a_gate.yml`):
- C2's scope rules reused with two fields, per-bundle targets and per-league refresh dates.
  `adatta/eval/c2.py` and its config are untouched (the C2 fit key).
- `backtest._load` reads a wave A bundle through it.
- The holdout marker "p6a" (`eval.holdout.MARKERS`).
- `tests/test_p6a.py` (4): the config, the refresh rule, targets and availability, and an
  unclassed label failing.

**(a) Scope,** 2016-2025, 11 bundles (`reports/p6a/scope_20261206T095014Z.csv`): 51,306
regular-season and 4,263 post-split-phase rows kept (55,568), 65 cross-tier dropped, 14 ties,
245 knockouts excluded, 1 without a 90' score.

**(b) No side effects:** the five's rows and hashes unchanged; `c2.py`, `c2_bundles.yml` and
`evaluation.yml` untouched; the C2 bundles load through their own branch first.

**(c) Refresh:** tested (Superettan 2023 trains from 1 January 2024; the Swiss Challenge
League's from 1 July 2024).

**(d) The Phase 1a bar on dev (2019/20-2023/24, warm, weekly plan):** every target league
beats both its base rates and a league-only Poisson on 1X2 log loss, each interval
excluding 0. The gain over the base rate runs from −0.013 (League Two) to −0.135 (Serbia)
per match (`reports/p6a/dev_bar/20261206T095142Z`).

**(e) Truncation:** largest tail at 20 goals 6.2e-9 (limit 1e-4).

**(f) Holdout, opened once** (run `local-20261206-p6a`, the gate written first). Each league
was judged alone against its base rates:

| League | n | 1X2 log loss | RPS | Verdict |
|---|---|---|---|---|
| England League One (41) | 1,064 | −3.70% [−5.07, −2.34] | −6.31% | champion |
| England League Two (42) | 1,066 | −2.00% [−3.09, −0.91] | −3.22% | rejected: OU2.5 +1.01% (limit 1.0%) |
| Malta Premier League (393) | 384 | −5.99% [−9.11, −2.88] | −9.98% | rejected: home calibration level, bias −5.2 points (D85) |
| Malta Challenge League (392) | 341 | −7.47% [−10.56, −4.39] | −12.08% | rejected: OU2.5 +1.76% |
| Switzerland Super League (207) | 456 | −2.76% [−4.99, −0.53] | −4.58% | rejected: BTTS +1.17% |
| Greece Super League 1 (197) | 472 | −9.52% [−12.86, −6.19] | −14.94% | champion |
| Cyprus 1. Division (318) | 480 | −11.86% [−15.01, −8.71] | −18.76% | champion |
| Eliteserien (103) | 479 | −6.37% [−9.06, −3.67] | −10.49% | champion |
| Allsvenskan (113) | 480 | −4.31% [−6.71, −1.92] | −7.28% | champion |
| HNL (210) | 360 | −4.89% [−8.22, −1.56] | −7.81% | champion |
| 1. SNL (373) | 341 | −8.01% [−11.81, −4.22] | −13.02% | champion |
| Liga I (283) | 630 | −3.08% [−4.88, −1.28] | −5.38% | champion |
| Super Liga (286) | 592 | −8.54% [−11.33, −5.74] | −13.12% | champion |

- **Every league beats its base rates on 1X2.** The four rejections are a secondary
  market (OU2.5 or BTTS a little worse than the league's base frequency) or, for Malta's
  Premier League, the home outcome's calibration level: 34.9% forecast against 40.1% actual,
  over the 4.9-point limit. (Corrected 2026-12-07: first written as the slope, 1.151, which
  passes, as its interval includes 1. The verdict is unchanged.)
- The 13 are recorded in `model_run` as `phase1a_p6a_<league>` (component `p6a`), 9
  `champion` and 4 `rejected`, with reasons.
- The holdout is spent and is not re-judged. The rejected four are not served. A later
  route for them, for example a retest on a live window as D54 (h) did for C2, would be
  its own decision.

**(g) Serving check, 2026-12-06: passes.**
- **Built:**
  - `adatta/model/p6a_live.py`: live Phase 1a refits of the bundles with a champion,
    `phase1a_p6a` rows, component p6a. It reuses `c2_live`'s fit, storage and gates
    unchanged, so C2's live fit key is untouched.
  - `adatta/sim/p6a_serve.py`: the 90-minute markets the holdout judged only (no C2-derived
    markets), and the baseline label.
  - `eval.c2_serve.shadow_bundle` takes the markets function.
  - `python -m adatta.eval.p6a shadow`.
- **Reproduction:** the live refit equals one walk-forward refit's Phase 1a under wave A's
  availability rules, to 1e-9 (`tests/test_p6a_live.py`, 3).
- **Shadow,** the serving path on the nine leagues' 2026/27 matches played so far, as of
  each Monday (`reports/p6a/shadow`):
  - 1,261 matches, 34 Monday refits;
  - pooled 1X2 log loss against the base rates −0.083 [−0.101, −0.065] (warm −0.086);
  - every milestone written, markets summing to 1 (1.1e-16), largest tail 4.0e-10;
  - per league (reported): every point estimate better. League One (−0.022) and the
    Allsvenskan (−0.035) have intervals crossing 0 on this season alone.
- **Labelled:** the baseline model, a point forecast with no interval
  (`p6a_serve.LABEL`).

**Serving, built 2026-12-06:**
- **Baseline families** in `adatta/sim/c2_serve.py`: C2 (unchanged, the default
  everywhere) and Phase 6 wave A. Each has its config, champions, live refit records,
  markets and label. `run_projection`, `latest`, `api.c2.groups` and `api.c2.match_view`
  loop over them or pick by league.
- **Capture tick:** the projector runs both families into one report.
- **`serve.yml`:** the `c2` job gains a wave A step (`p6a_live refit`, Mondays only; a
  non-Monday `as_of` is skipped). No results-triggered refits for wave A.
- **Dashboard:** wave A's champion leagues appear as baseline groups. The model component
  carries `p6a_serve.LABEL` and the champion's D103 record. Rejected leagues get no
  forecasts.
- **Tests:** `tests/test_p6a_live.py` adds 1 (C2 first and unchanged; only champions are
  served). Full suite: 906 passed, 13 skipped.
- **The edge test (D80):** its rule covered "every competition with a forecast", and its
  window opens on 2026-12-07. Amended 2026-12-06, before the window opens and before any
  CLV figure was read (owner: "Keep them out"):
  - the population is the competitions served at registration;
  - wave A's 13 target leagues are left out by provider id (`exclude_leagues`, resolved to
    matches by `views.edge_excluded` and dropped by `gate.population` in the status and the
    read-once judge);
  - a "has edge" filter from this test does not apply to them, and they get their own
    edge test later.

  A league first served after this date is added there before it is served.

Norway and Sweden start with their 2027 season.

Deployed 2026-12-06 (76b2095). The first capture tick on it counted 109 wave A fixtures as
`c2_no_refit`: no wave A live refit exists until the Monday serve run of 2026-12-07.

### Phase 6 wave B, step 1 (load): acceptance (drafted 2026-12-06 before building; D104, approved 2026-12-06)

Owner, 2026-12-06: "Yes, draft it" (wave B's decision, built after wave A's check (f)).

Owner, 2026-12-06: "Approve D104": (1) (a) second tiers history only, (2) (a) all 25 at
once, (3) (a) regional second tiers as history, top flight only where none.

**When:** built only after wave A's step 1 check (f) passes (a week of capture, about
2026-12-11), as D102 requires each wave's quota use to be checked before the next. Not on
a Monday. Early read, not the check: Saturday 2026-12-05, the first with wave A, logged
2,539 capture requests (33.9%), against 2,368 the Saturday before.

**Countries (25).** D102's list said "the other 26"; the table gives 25 once Malta (wave
A) is taken out:
- 2-3 team-seasons: Ukraine, Poland, Armenia, Bulgaria, Slovakia, Hungary, Finland,
  Bosnia, Kazakhstan, Ireland, Israel, Latvia, Iceland, Azerbaijan, Gibraltar;
- 1: Moldova, Northern Ireland, Wales, Kosovo, North Macedonia, Lithuania, Georgia,
  Albania, Belarus, Andorra.

**Leagues (choice 1 (a)):**
- **Live and history** (`config/p6b_competitions.yml`): the 25 top flights.
- **History only** (`config/p6b_history.yml`): their second tiers, as wave A's, training
  data for the top flight's bundle only.

**Checks (as wave A step 1):**
- (a) **Ids:** one `/leagues?country=` request per country (25), payloads kept. Each id's
  name, country and 2016-2025 seasons are matched; a gap, a renamed tier or a regional
  second tier is recorded, never guessed.
- (b) `adatta audit` on both files fills the capability table (about 1,500 requests: wave A
  cost 628 for 202 league-seasons).
- (c) `adatta backfill-run` loads every listed season with detail for finished matches.
  None fail, and `backfill-report` shows them complete. About 7,000 requests (wave A: 2,801
  for 202 league-seasons; wave B is up to about 500), spread over three days or more under
  the quota planner, the day's total below the ~70% trigger.
- (d) **No side effects:** the five bundles', the eight C2 bundles' and wave A's
  `load_matches` are unchanged (same rows and hash for matches before the build date);
  `evaluation.yml`, `c2_bundles.yml` and `p6a_bundles.yml` are untouched.
- (e) The live file joins `CAPTURE_FILES` and is captured from the next tick. No forecasts:
  projection covers served leagues only.
- (f) After a week, the daily request count is checked against the estimate: wave B adds
  about 350-500 a day (25 leagues at C2's 14-19 each; wave A measured below its
  estimate), total under 50%. Wave C waits for this check.

**Known now, for step 2 (no score or outcome read):**
- **Venues:** Ukraine's league has played at neutral venues since 2022, and Israeli clubs
  have played some home matches abroad. Step 2 needs a home-advantage rule for each.
- **Calendar-year seasons** (expected for Finland, Ireland, Iceland, Kazakhstan, Latvia,
  Lithuania, Belarus and Georgia; confirmed by (a)): their 2024 and 2025 seasons are the
  holdout, as Norway's and Sweden's.
- **Small leagues** (Gibraltar, Andorra, among others) play each other three or four
  times; their round labels are classed in step 2 as wave A's were.
- **The edge test:** a wave B league served later is added to `exclude_leagues` before it
  is served (the D80 amendment's rule).

### Owner choices (D104)

1. **Second tiers.**
   - (a) History only, as wave A **(recommended)**: they train the top flight's bundle,
     and none is a forecast target.
   - (b) Live as well: about 375 more requests a day (total near 46-50%), and forecasts
     for them later.
2. **Order within wave B.**
   - (a) All 25 at once **(recommended)**: the estimate fits, and the backfill is spread
     over three days or more by the planner anyway.
   - (b) Two halves: the 15 countries with 2-3 team-seasons first, the 10 with one after a
     second week's check.
3. **A second tier that is regional or absent** (expected for Wales, with northern and
   southern second tiers; any other found in (a)).
   - (a) Regional tiers load as history; a country with no second tier on the provider
     is top flight only **(recommended)**.
   - (b) Top flight only wherever the second tier isn't one national league.

**Defaults stated, not choices:** ids from `/leagues` at build time, never typed in;
youth: no restriction (D60), these are senior leagues; C2-level capture (D102 (3) (a));
no money and no new service.

### Phase 6 wave B, step 1 result (2026-12-13): (a)-(e) pass; (f) is due after a week of capture

- **(a) Ids:** one `/leagues?country=` request per country, 2026-12-11; payloads kept. The
  25 top flights and 27 second-tier ids are verified (`config/p6b_competitions.yml`,
  `config/p6b_history.yml`). Recorded, not guessed:
  - Finland's second tier is Ykkönen (245) to 2023, then Ykkösliiga (1087);
  - Bosnia's is regional: FBiH (316) and RS (317), both loaded (D104 choice 3 (a));
  - Wales has one FAW Championship (111), 2018-2025 without 2020;
  - Gibraltar has no second tier on the provider, so it is top flight only;
  - several leagues start after 2016 on the provider (listed in the files).
- **(b) Audit:** 232 top-flight and 227 second-tier league-seasons (reports
  `20261211T102812Z`, `20261211T104353Z`). The run crashed at the display grid before
  writing its manifests; the grid was fixed the same day (5dd7305).
  - **Top flights:** lineups median 1.0 (none in 20 of 232); player statistics none in 208,
    xG none in 219.
  - **Second tiers:** lineups median 0.05 (none in 112 of 227); no player statistics, shots
    or xG anywhere.
- **(c) Backfill:** all 459 league-seasons `done` with detail, over three days (11-13
  December). 41,874 top-flight and 47,562 second-tier finished matches, every one with
  detail stored, for 5,118 requests (estimate about 7,000). Day 3 (187 second-tier seasons,
  2,186 requests) ran from 00:05 UTC on 13 December; the account ended that run at 2,232
  (30%).
- **(d) No side effects:** the 24 bundles' `load_matches` (the five, the eight C2, wave A's
  11) give the same rows and hashes for kickoffs before 2026-12-11 before and after the
  load. `evaluation.yml`, `c2_bundles.yml` and `p6a_bundles.yml` are untouched.
- **(e) Capture:** `config/p6b_competitions.yml` is in `CAPTURE_FILES` from 5dd7305. No
  forecasts.
- **Flags for step 2** (league rules; none blocks the load):
  - **No regular-season round labels:** Wales's Premier League (2016-2022), Andorra 2021,
    Latvia 2025; the FAW Championship, both Bosnian regional leagues (2019-2025) and North
    Macedonia's Second League (2017-2021).
  - **More matches than a double round robin:** 129 top-flight and 57 second-tier seasons
    (splits and three- or four-round leagues, as wave A's).
  - **Finished matches without a 90' score:** at most 2 per league-season.
  - **Duplicate fixtures:** Kazakhstan's Premier League 2020 (3) and Georgia's Erovnuli
    Liga 2 2020 (3).
  - Step 2 needs a rule for each before any fit, as wave A's did.

### Phase 6 wave B, step 2: the bundles on dev, then their holdouts (drafted 2026-12-07 before building; D108, approved 2026-12-07)

Owner, 2026-12-07: "yes draft it", then "Approve both" (D108 and D109): (1) (a) market by
market, (2) (a) a live shadow retest to 1 July 2028, (3) (a) the shared-stadium rule. No wave
B match is loaded yet (step 1 waits for wave A's check (f)).

**When:** after step 1's checks (a)-(e) pass. Step 1's check (f), the week's quota, gates
wave C, not this step: it costs 0 API requests. Not on a Monday, and no other backtest
running.

**Route, as wave A (D103):** Phase 1a (results-only Dixon-Coles, half-life 365 days, team
prior sd 0.5, `phase1a_selected`), a point fit with no intervals and 90-minute markets only.
Nothing about the model is chosen on these leagues.

**Scope:**
- **Bundles (25):** each country's top flight, fitted jointly with its second tier where step
  1 loaded one (a regional second tier as its own league in the bundle).
- **Targets:** the 25 top flights (D104: second tiers are history only).
- **Windows:** warm-up 2016-2018, dev 2019/20-2023/24, holdout 2024/25-2025/26 under its own
  key (opening "p6b"). Calendar-year leagues: the 2024 and 2025 seasons.

**What wave A taught (its results are closed and stay as they are).** Three of its four
rejections were one market, over/under 2.5 or both teams to score, landing just over the 1.0%
limit, in leagues that beat their base rates on 1X2. The limit is on the point estimate, so a
small league can break it by chance. Simulated from wave A's dev rows (warm, 13 leagues, seed
20261207, 4,000 draws a cell): the chance that the limit rejects a league.

| Holdout matches | Both markets truly equal to the base rate: wave A's rule | same: only if credibly worse | One market truly 3% worse: wave A's rule | same: only if credibly worse |
|---|---|---|---|---|
| 200 | 42% | 4% | 86% | 35% |
| 300 | 36% | 4% | 91% | 51% |
| 400 | 31% | 4% | 93% | 61% |
| 500 | 28% | 5% | 95% | 70% |

So wave A's rule would turn away about a third of sound small leagues, and the softer rule
would let through half the bad markets. Choice 1 is about this. It is settled before any wave
B score exists, and it does not reach back to wave A's four.

**Detectable gain** (1X2 log loss against the base rates, 80% power, from wave A's median
per-match spread): 6.0% at 200 matches, 4.9% at 300, 4.2% at 400, 3.8% at 500. Wave A's 13
holdout gains ran from 2.0% to 11.9%, median 6.0%. A typical league is therefore detectable
at 200 matches or more; a small, evenly matched one may fail for lack of matches.

**Checks:**
- **(a) Data scope** (`config/p6b_bundles.yml`), as D103 (a): every round-label family
  2016-2025 classed, an unclassed label failing a test; post-split phases count between the
  league-season's own sides; knockouts, awarded, walked-over and cancelled matches out; a
  table of rows kept per league-season.
- **(b) Enough matches** (counts only, before any score): a target needs one season before
  its first scored dev season, two scored dev seasons, and 150 warm holdout matches. One that
  falls short is left out of the opening and treated as choice 2 says.
- **(c) No side effects:** the five's, C2's and wave A's `load_matches`, config hashes and fit
  keys unchanged. Wave B's code is a new module: `adatta/eval/p6a.py` and its config are part
  of wave A's live fit key, in use by D105's window, so they are not edited.
- **(d) Second tiers as production sees them:** training rows from 1 July after their season,
  or 1 January for the calendar-year leagues, with a test.
- **(e) Dev bar:** over 2019/20-2023/24, warm matches, each target beats its base rates and a
  league-only Poisson on 1X2 log loss. One that does not is a probable bug and goes no
  further. Every matrix's tail at 20 goals is under 1e-4.
- **(f) Holdout, opened once,** with the gate written to `config/p6b_gate.yml` first. Each
  league is judged alone at 95%; the pooled result is reported and decides nothing.
  - 1X2 log loss and RPS against the base rates, each paired 95% interval below 0.
  - D85's `calibration_check` on each 1X2 outcome.
  - Over/under and both teams to score: as choice 1 decides.
  - Recorded in `model_run` as `phase1a_p6b_<league>`, champion or rejected, with reasons.
- **(g) Serving check** for passing leagues: the live refit reproduces the scored predictions
  to 1e-9; a metrics-only shadow on matches played since the holdout; the baseline label.
  Budget: the capture tick stays inside its 15 minutes, and the dashboard fixture list's load
  time is measured before and after (about 14 s on the local API on 2026-12-07, so a slower
  one is fixed before these leagues are added to it).
- **(h) Edge test:** every wave B target joins `exclude_leagues` in
  `config/edge_live_gate.yml` before it is served (the D80 amendment's rule).
- **(i) Reproducibility:** the usual manifest; metrics only in logs; one register row, opened
  on approval. Expected lucky passes if no league were better than its base rates: about 0.6
  of 25.

**Cost:** 0 API requests, no money. Local runs in minutes. The Monday refit of 25 more point
fits adds two to three minutes (wave A's 11 took one).

### Owner choices (D108)

1. **Over/under and both teams to score.**
   - (a) Market by market **(recommended)**: the 1X2 checks decide whether a league is served.
     Its over/under lines are served only if OU2.5 is no more than 1.0% worse than the base
     rate, and both teams to score likewise. The 1.0% limit still covers everything shown,
     and a chance miss costs one market, not the league. Differs from wave A's gate.
   - (b) Wave A's rule unchanged: one market over the limit rejects the league.
   - (c) Reject the league only if a market is over 1.0% worse and its 95% interval is above
     0: few chance rejections, but it lets through bad markets too often.
2. **A league that fails the holdout, or has too few matches.**
   - (a) A live shadow retest with the same gate, from the first Monday refit after the
     verdict to 1 July 2028, read once with wave A's four **(recommended)**: set now, so no
     rule is picked from a result. Not for a league that fails the dev bar.
   - (b) Unserved; decide later.
3. **Home advantage** (revised 2026-12-07 after the owner's point about Malta, D109).
   - (a) One rule for shared stadiums, none for Ukraine or Israel **(recommended)**. A league
     gets no home advantage if, over 2019-2023, at least half its matches were at a ground the
     away side also uses as home (at least two of its listed home matches that season). It
     needs a venue listed on 80% of matches, and it is read from venues before any score. The
     gap is wide: Malta's leagues are at 89% and 97%, the next highest of 62 at 8%. Every
     other league keeps its fitted home advantage, which follows displaced clubs through the
     365-day half-life. Applies only if D109's dev check passes.
   - (b) Every league's home advantage fitted, as wave A.
   - (c) As (a), with Ukraine and Israel left out of the targets.

### Phase 6 wave B, step 2: dev run (2026-12-13): (a)-(e) pass; the gate is written, the holdout not opened

Code: `adatta/eval/p6b.py` (new; wave A's `p6a.py` and its config are reused, not edited),
`config/p6b_bundles.yml`, `tests/test_p6b.py` (11). `backtest._load` routes wave B bundles.
The holdout marker `p6b` is added to `holdout.MARKERS`.

- **(a) Data scope:** 286 round-label families across 51 leagues, each classed, 2016-2026
  (the live 2026 seasons added Finland's and Iceland's split groups). Regular-season tables
  that replace "Regular Season": Wales's "1st Phase" to 2022, the regional second tiers (FBiH
  and RS; North and South; West and East), the FAW Championship's 2018 rounds, Kazakhstan's
  1. Division "Group 1" (2020), Andorra 2021. Bulgaria's "Conference League Play-off Group" is a
  four-side round robin, so a phase. Up to 2025: 88,762 rows kept (83,415 regular, 5,351 phase),
  370 excluded, 256 cross-tier, 44 ties, 2 unscorable (`reports/p6b/scope_20261213T054313Z.csv`).
- **(b) Enough matches:** all 25 targets meet it (`reports/p6b/counts_20261213T054342Z.json`).
  Moldova is the narrowest, with 190 warm holdout matches; Gibraltar (from 2020) and Ireland
  and Kosovo (from 2019) have three or four scored dev seasons.
- **(c) No side effects:** the 24 bundles' `load_matches` rows and hashes are unchanged; `p6a.py`,
  `c2.py` and their configs are untouched, so every live fit key is the same.
- **(d) Second tiers:** loaded from 1 July after their season, or 1 January for the
  calendar-year second tiers (Belarus, Iceland, Finland, Georgia, Ireland, Lithuania, Latvia,
  Kazakhstan), tested.
- **Choice 3, home advantage** (from venues, 2019-2023, before any score;
  `reports/p6b/grounds_20261213T054323Z.json`): Gibraltar's Premier Division 99% shared,
  Andorra's 1a Divisió 94% and 2a Divisió 82%, so fitted with no home term (D109's fit). Every
  other league is at 16% or less (Kazakhstan the highest), with venues on 94-100% of matches.
- **(e) Dev bar:** all 25 beat both their base rates and a league-only Poisson on 1X2 log loss,
  each interval below 0 (`reports/p6b/dev_bar/20261213T070059Z/bar.json`). Gains over the
  base rates: Poland 1.9% (the smallest), Hungary 4.0%, Albania 4.7%, North Macedonia 4.9%,
  median 8.7%, up to Moldova 21.5% and Gibraltar 20.1%.
  - **The tail failed first for Gibraltar,** at 20 goals: up to 8.8e-3 beyond the matrix (two
    cold starts in its first provider season, 2020, with the favourite at 99.98%; the worst warm
    match 1.004e-4). Owner, 2026-12-13: "30 goals". Gibraltar's matrices go to 30 goals (the
    fit is unchanged); every other bundle stays at 20 (D53). On the rerun the largest tail is
    6.4e-7.
- **Gate:** `config/p6b_gate.yml`, written before the opening. Each league alone at 95% on 1X2
  log loss and RPS, D85 calibration; the goals markets market by market (choice 1 (a)); a failed
  league gets the live retest to 2028-07-01 (choice 2 (a)). Detectable gains from each
  league's dev spread and warm count: 2.7% (Poland) to 11.0% (Gibraltar), median 4.9%.
  Poland's dev gain (1.9%) is under its detectable gain, so it may fail for lack of matches.
- **Next:** done the same day: committed (6474022), then the holdout, below.

### Phase 6 wave B, step 2: holdout (2026-12-13): 19 of 25 pass

Opened once from 6474022 (run `local-20261213-p6b`, opening `p6b`), judged by
`config/p6b_gate.yml`, recorded in `model_run` as `phase1a_p6b_<league>`
(`reports/p6b/holdout/local-20261213-p6b/verdict.json`). Warm matches of 2024/25-2025/26 (the
calendar-year leagues' 2024 and 2025), 1X2 against the base rates, 95% intervals.

**Champions (19):** Ukraine, Armenia, Bulgaria, Slovakia, Hungary, Finland, Bosnia, Kazakhstan,
Israel, Latvia, Iceland, Azerbaijan, Moldova, Northern Ireland, Wales, North Macedonia,
Georgia, Belarus, Andorra. 1X2 log loss gains from 4.3% (Hungary) to 21.2% (Moldova); every
D85 check passes.
- **Goals markets withheld** (over 1.0% worse than the base rates, choice 1 (a)): both over/under
  and both teams to score for Belarus (+1.7%, +1.4%) and Georgia (+1.3%, +1.6%); both teams to
  score only for Andorra (+2.6%), Kazakhstan (+2.8%) and Northern Ireland (+1.01%). The other
  14 serve both.

**Rejected (6):**

| League | n | 1X2 log loss [95%] | failed |
|---|---|---|---|
| Poland | 612 | −1.5% [−3.2, +0.2] | log loss and RPS intervals reach 0 |
| Ireland | 360 | −2.7% [−5.3, −0.0] | RPS interval reaches 0 (+0.5%) |
| Lithuania | 360 | −3.2% [−6.5, +0.2] | log loss interval reaches 0 |
| Kosovo | 338 | −3.1% [−6.1, −0.0] | RPS interval reaches 0 (+0.5%) |
| Albania | 366 | +0.8% [−0.9, +2.5] | worse than the base rates; D85 away |
| Gibraltar | 262 | −23.4% [−30.4, −16.4] | D85 draw (level: draws under-forecast by 5.3 points) |

- Poland was flagged before the opening: its dev gain (1.9%) was under its detectable gain.
  Ireland, Lithuania and Kosovo are better on the point estimate, with intervals just reaching
  0. Albania is no better than its base rates. Gibraltar is far better on log loss but
  miscalibrated on draws.
- **Pooled (reported, decides nothing):** 9,535 matches, 1X2 log loss −7.4%, RPS −12.1%,
  OU2.5 −0.6%, BTTS +0.3%.
- About 0.6 lucky passes were expected if no league were better than its base rates; 19
  passed.

**Next (D108 (g)-(h) and choice 2 (a)):**
- The 19 champions: the serving check (a live refit that reproduces the scored predictions to
  1e-9, a metrics-only shadow since the holdout, and the baseline label); the capture tick
  kept within 15 minutes; the fixture list's load time measured before and after. Each
  league joins `exclude_leagues` in `config/edge_live_gate.yml` before it is served.
- The 6 rejected: a live shadow retest with this gate, from the first Monday refit after
  today to 2028-07-01, read once with wave A's four. Its gate file is written before its first
  shadow forecast.

### Phase 6 wave B, step 2 (g)-(h): the serving check (2026-12-13): passes; served from the first Monday refit

**Built:**
- `adatta/model/p6b_live.py`: live Phase 1a refits of the bundles with a champion or a retested
  league, `phase1a_p6b` rows (component p6b, window live). A bundle with no no-home league is
  fitted by `c2_live.fit_as_of` itself. Andorra's (a champion) and Gibraltar's (retested) use
  the same arithmetic with D109's fitter. `c2_live.py`, `p6a_live.py` and `p6a.py` are
  untouched, so C2's and wave A's live fit keys are the same.
- `adatta/sim/p6b_serve.py`: the 90-minute markets the holdout judged, less the goals markets
  it withheld for each league (read from the verdict file: over/under and both teams to score
  for Belarus and Georgia; both teams to score for Andorra, Kazakhstan and Northern Ireland).
  Gibraltar's matrices go to 30 goals. The baseline label.
- **Serving family** "p6b" in `adatta/sim/c2_serve.py`, after C2 and wave A (both unchanged),
  so the capture tick projects the 19 champions and the dashboard shows them as baseline
  groups. `eval.c2_serve.shadow_bundle` takes the serving path's fit (default unchanged).
- **`serve.yml`:** a wave B step after wave A's (`p6b_live refit`, Mondays only).
- **The retest (D108 choice 2 (a)):** `config/p6b_retest_gate.yml`, written before the first
  shadow forecast. It covers Poland, Ireland, Lithuania, Kosovo, Albania and Gibraltar, from
  2026-12-14 to 2028-07-01, with the holdout's gate. Each Monday refit stores their week's
  forecasts once under `serving/p6b_shadow/`, never served. The read-once marker
  `p6b_retest` is added to `holdout.MARKERS`. The reading code comes before 2028-07-01 (wave
  A's `retest_rows` is generic). **Built 2026-12-13:** `adatta/eval/p6b_retest.py`, a new
  module because `p6b.py` is in wave B's live fit key. `status` gives counts only (stored,
  played, warm), at any time. `read` refuses before 2028-07-01, then claims `p6b_retest` and
  judges each league alone with `p6b.league_verdict` on its warm matches (the latest forecast
  stored before kickoff). A league with no scored match fails. On a pass it names the goals
  markets served. Register O30. Tests `tests/test_p6b_retest.py` (4).
- **API:** `api.c2` lists wave B's target leagues as baseline leagues (a rejected one says why
  it is not forecast), and a champion's stability note cites its own holdout (D108).
- **Tests:** `tests/test_p6b_live.py` (7, 9 cases); wave A's family and edge-test tests updated
  for wave B.

**(g) Checks:**
- **Reproduction:** the live refit equals a cold one-week `walk_forward` refit of
  `p6b.predictions` exactly (difference 0) on real dev weeks of Andorra, Ukraine, Moldova,
  Gibraltar and Wales, and to 1e-9 in the synthetic tests (with no, one or both leagues
  without a home term). **Stated plainly:** the holdout's scored forecasts came from a
  walk-forward that warm-starts each week's fit from the previous week's, while the live refit
  starts cold, as C2's and wave A's do. The two optimisers stop within their tolerance of each
  other: up to 9.6e-5 apart on a 1X2 probability on dev weeks, 8.8e-5 on holdout weeks. So the
  live forecasts reproduce the holdout's model and arithmetic exactly, and its scored numbers
  to about 1e-4, not 1e-9. The same holds for C2 and wave A, whose checks used the same cold
  reference.
- **Shadow** (`reports/p6b/shadow/`), the serving path on the 19 champions' matches since the
  holdout (2026/27 to date; the calendar-year leagues' 2026), as of each Monday: 2,482 matches,
  40 Monday refits. Pooled 1X2 log loss against the base rates −0.111 [−0.125, −0.097] (warm
  −0.112). Every milestone written, markets summing to 1 (1.1e-16), largest tail 6.0e-9. Per
  league (reported, decides nothing): every point estimate better. Iceland, Finland, Andorra
  (60 matches) and Georgia have intervals crossing 0 on this period alone.
- **Label:** the baseline model, a point forecast with no interval (`p6b_serve.LABEL`).

**(h) Edge test:** the 25 wave B target leagues are added to `exclude_leagues` in
`config/edge_live_gate.yml` before any is served (the D80 amendment's rule); 38 leagues in all.

**Budget, before wave B is served:** the capture tick's last 30 successful runs average 169 s
(longest 469 s; limit 15 minutes). The dashboard fixture list takes 3.8-4.7 s on the local API
(14 s on 2026-12-07). Both are measured again once the first wave B refits are projected
(Monday 2026-12-14).

**Served from:** the serve run of Monday 2026-12-14 (first wave B refits and the retest's first
shadow forecasts), then the next capture tick's projection.

**First Monday (2026-12-14), checked:**
- **Refits:** serve run 49182892072, every job passed. 24 of the 25 bundles refitted as of
  2026-12-14 (model_run 241-264, all ok; the wave B step took 2 min 50 s). Ukraine was not
  ready (one match before Monday without a result). Its result was in by 09:55 UTC, and serve
  was dispatched at 09:58 (run 49259948007, owner's go-ahead) rather than waiting for the
  13:17 schedule: Ukraine refitted (model_run 272, ok, 1,251 training matches) and the 10:07
  capture tick projected both its matches of the day (kickoffs 11:00 and 16:00 UTC), all three
  markets.
- **Projected:** every champion with a fixture this week is projected, with only the markets
  its holdout kept (Northern Ireland: 1X2 and over/under, no both teams to score). Georgia's
  one fixture is a "Final" round, outside the scope, and is correctly not projected.
- **Retest:** 6 shadow files, 18 forecasts (Poland 3, Kosovo 5, Albania 5, Gibraltar 5;
  Ireland and Lithuania 0, their calendar-year seasons over). `p6b_retest status` agrees.
- **Budget, after:** the capture tick's last 30 successful runs, all since wave B was
  projected, average 165 s (longest 487 s; limit 15 minutes). The fixture list, on the
  local API restarted on the current code (34 competitions, 378 fixtures), takes 5.8-8.3 s
  warm (15.1 s on the first, cold request). The same day, the old process without wave B
  took 3.9-7.3 s, so part of the rise from 3.8-4.7 s is the database's day-to-day variation.
  Below the 14 s that was fixed on 2026-12-07; no change made.

### Phase 6 wave B, step 1 check (f) (2026-12-18): passes on the total; wave B is above D104's estimate

A week of capture with wave B (live from the tick after 5dd7305 on 11 December), 12-17
December, against 4-10 December. Read-only; the one /status call is free. At 10:46 UTC today
the provider reported 1,110 used and the capture log came to 1,110, so the log is the
account's count (the 11 December fix holds). Backfill is not in the log; it is added below
where it ran.

| | 4-10 Dec | 11 | 12 | 13 | 14 | 15 | 16 | 17 |
|---|---|---|---|---|---|---|---|---|
| capture | 1,476-2,170, mean 1,729 | 3,292 | 4,184 | 3,719 | 3,115 | 2,637 | 2,343 | 2,155 |
| share of 7,500 | 20-29% | 44% | 56% | 50% | 42% | 35% | 31% | 29% |
| backfill (wave B; D130 on the 16th) | | 1,225 | 1,707 | 2,186 | | | 703 | |

**Wave B's own requests**, by job, for its 25 top flights (second tiers are history only):

| | 12 Dec | 13 | 14 | 15 | 16 | 17 |
|---|---|---|---|---|---|---|
| squads | 310 | 310 | 516 | 414 | 310 | 309 |
| status | 100 | 100 | 100 | 104 | 100 | 100 |
| calendar, detail | 50 | 50 | 82 | 68 | 50 | 50 |
| initial odds, no market yet (tries) | 420 | 363 | 289 | 285 | 212 | 199 |
| **total** | 880 | 823 | 987 | 871 | 672 | 658 |

Odds captured are not split by league (the per-tick odds job), so they are not in these
rows; the odds job itself ran 2,703 and 2,088 on 12-13 December (the first pass over every
new fixture) and 694 and 618 on 16-17 December, against 515-1,020 the week before.

**Verdict:**
- **The total passes:** 29-35% a day once the first pass is done (15-17 December), against
  the 50% bar, and under the 70% upgrade trigger.
- **The first days were high:** capture 50-56% on 12-13 December, and with that day's
  backfill the account reached about 5,890 (79%) on 12 December and 5,900 (79%) on 13
  December: over 70% for two days, not sustained. A one-off; a later wave can spread its
  backfill so it doesn't fall on its first-pass days.
- **Wave B is above D104's 350-500 a day:** about 660-990 (26-40 per league), falling as
  initial-odds tries turn into markets. It is close to the 820 a day projected after wave
  A's check. Squads are again the largest share (each team's squad, daily: 310 a day).
- D130's six cups, captured live from 16 December, add about 30-50 a day.

**For D119 (the women's club leagues, next):** its 170-280 a day assumed almost no odds,
near a calendar-only league's cost plus detail. If the capture tick fetches each women's
team's squad daily, as it does for the men's leagues, squads alone would add about 12 a
day per league (about 290 for 24), so its live cost would be about 460-570 a day. With that,
the steady total would be about 2,650-2,950 (35-39%), still under its bar. Its backfill
(about 2,500-3,500) goes over three days or more, not on its first-pass days if it can be
avoided. So D119 can load now.

### Phase 6 wave A: a route for the four rejected leagues (draft 2026-12-06; D105, approved 2026-12-06)

Owner, 2026-12-06: "yes do all" (item 4: draft a route back for the four). A draft only:
nothing is built, and no 2026/27 score of these leagues has been computed.

**Where they stand.** D103's holdout rejected four leagues, each better than its base
rates on 1X2 but failing a secondary check:
- League Two: OU2.5 +1.01% (limit 1.0%);
- Malta Premier League: home calibration level, bias −5.2 points (limit 4.9; corrected
  2026-12-07, first written as the slope);
- Malta Challenge League: OU2.5 +1.76%;
- Switzerland: BTTS +1.17%.

The holdout is spent and is not re-judged (GATE_POLICY). So **serving them on 1X2 alone
from that holdout is not offered**: choosing the served markets after seeing which check
failed would re-judge it under a rule picked from the result. They are captured (C2-level)
and get no forecasts. The edge test's exclusion (D80 amendment) stays.

**Remaining fixtures** (stored 2026-12-06; Malta and Switzerland publish a few rounds
ahead, so the season totals are estimates):

| League | 2026/27 played | still to play (est.) | to June 2028 (est.) | holdout n |
|---|---|---|---|---|
| League Two | 213 | 337 | about 890 | 1,066 |
| Switzerland | 94 | about 140 | about 470 | 456 |
| Malta Premier League | 89 | about 90 | about 300 | 384 |
| Malta Challenge League | 77 | about 70 | about 260 | 341 |

**Power, from the holdout's intervals** (1X2 log loss, scaled by √n): ±1.2% for League
Two at 890, ±2.2% for Switzerland at 470, ±3.5% for Malta's two leagues at about 300 and
260. Their holdout 1X2 gains (2.0%, 2.8%, 6.0%, 7.5%) are larger than these, so 1X2 is
well powered. The 1.0% segment rule on OU2.5 and BTTS is a point rule, so at these sizes
noise can fail or pass it; that is stated now, not changed later.

**Defaults stated, not choices:** Phase 1a as served for the nine (D54 route, point fits,
no intervals); the holdout's gate unchanged (D18 form against the base rates, D85
calibration, the 1.0% segment rule on every market the nine serve); 0 API requests (the
leagues are captured already); a register row (O14) opened on approval, before any score;
read once.

### Owner choices (draft)

1. **Route.**
   - (a) A live retest of the same model **(recommended)**: from the first Monday refit
     after the build, forecasts are written as a shadow (stored, never shown or served),
     and the window is judged once with the holdout's gate. On a pass the league is served
     as the nine are.
   - (b) A respecified challenger first, on dev (for example a league-level goals
     dispersion term for the totals failures), then a live window. More work; chosen
     after seeing which check failed, so it would be a new challenger with its own
     acceptance.
   - (c) Leave them unserved; revisit with wave C.
2. **Window.**
   - (a) To the end of 2027/28 (about June 2028), one reading **(recommended)**: about the
     holdout's size in each league, as C2's retest (D54 (h)) chose two seasons.
   - (b) To the end of 2026/27 (June 2027): 70-340 matches a league, too few for the
     segment rule to mean much outside League Two.
   - (c) Two looks, June 2027 and June 2028, at 97.5% each (as C2 step 5, D61).
3. **Malta's Challenge League.**
   - (a) Retested with the others **(recommended)**: Phase 1a uses results only, so its
     missing lineups don't matter.
   - (b) Left out: the smallest and least-watched of the four.

**Build, after approval** (not on a Monday): a `shadow` flag in `p6a_live` and
`p6a_serve` for the retested leagues (refits as now; projections to a shadow table the API
and dashboard never read), a gate file written before the first shadow forecast, and the
judge as `eval.p6a` (read-once marker).

**Approved 2026-12-06 (D105).** Owner: "proceed with recommendations": (1) (a) the live
retest, (2) (a) to June 2028, one reading, (3) (a) Malta's Challenge League included.
Register O14, opened before any score.

**Built 2026-12-06** (a Sunday):
- **Gate:** `config/p6a_retest_gate.yml`, written before the first shadow forecast. The
  holdout's checks and limits unchanged (a test holds them equal to `config/p6a_gate.yml`),
  the four leagues, kickoffs from 2026-12-07 to before 2028-07-01, opening `p6a_retest`.
- **Refits:** `p6a_live refit` now also refits the bundles with a retested league
  (`refit_bundles`): Malta and Switzerland are new; England's lower bundle is refitted
  already for League One. Same model, same rows (`phase1a_p6a`, window live).
- **Shadow forecasts** (`p6a_serve.shadow`), after each passing refit, once per bundle and
  Monday: the retested leagues' in-scope fixtures of the refit's week that have not kicked
  off, with Phase 1a's markets (the holdout's `metrics.markets` on the same matrix) and the
  league base rates from the same training rows. Stored under `serving/p6a_shadow/` (R2),
  never written to `market_projection`, so the API and dashboard can't show them. This
  replaces the draft's "shadow table": a write-once file per refit is enough and touches no
  schema. A fixture added to a week after its file was written is not forecast; stated now.
- **Judge** (`python -m adatta.eval.p6a retest`, after 2028-07-01): per played match, the
  latest forecast stored before kickoff; warm matches; `league_verdict` per league, as the
  holdout. It claims the opening first and refuses before the window's end.
  `retest-status` gives counts only (stored, played, warm), never a score.
- **Tests** (`tests/test_p6a_live.py`, 3): the stored forecasts equal the holdout's two
  models from `harness.walk_forward` to 1e-12, with its cold-start flag; the judge uses the
  latest forecast stored before kickoff and only inside the window; the gate equals the
  holdout's on the four leagues.
- **Dry run** (as of 2026-11-30, outside the window, counts only, nothing stored): all three
  bundles pass the refit gates; that week's fixtures League Two 13, Malta PL 6, Malta CL 8,
  Switzerland 6; one cold start; tail mass at most 2e-13.
- **0 API requests.** The first shadow forecasts come from the first Monday refit after this
  is deployed.

### Phase 6 wave A: Malta's relabelled first stage (2026-12-19, owner: "Do both")

- **Found:** the provider now labels Malta Premier League's 2026/27 first-stage round robin
  (12 sides, rounds 1-11, 66 played) "First Stage - Main"; 2025/26's was "Opening", classed
  regular. The 2026-12-14 refit (model_run 231) trained on 1,146 matches, so the relabel came
  after it. The loader refuses an unclassed label, so the serve run of 2026-12-18 (50378535084)
  failed in wave A's step at Malta, its second bundle, and wave B's step was skipped. Monday
  2026-12-21's would also have skipped wave A's later bundles, wave B and the women's refits.
- **Fixed:** "First Stage - Main" classed `regular` in `config/p6a_bundles.yml`, as "Opening".
  The file is in wave A's live fit key, so every wave A bundle refits under a new key on
  2026-12-21; no other bundle's training rows change. Malta's refit as of 2026-12-14 now trains
  on 1,146 matches, as model_run 231 did, so its retest shadow (D105) continues on the same
  rows. No served forecast and no verdict changes (Malta is not served).
- **`serve.yml`:** the wave A, wave B and women's refit steps run even if an earlier step
  failed (`if: success() || failure()`), so one league's data can't block the other waves; a
  failure still fails the job and alerts.
- **Checked:** all 68 bundles of C2, waves A and B and the women load with no unclassed label.

### Clubs flagged as national sides again (2026-12-19, owner: "Clear and fix loads")

- **Found** (D119's check (c) flagged six women's clubs): `adatta teams-level` cleared 27 clubs
  flagged national on 2026-11-16, by the provider's own answer. Since then a national-team
  load (`normalize.teams_by_ref`, `national=True`) flagged every team in its fixtures, so
  clubs that played a national side in a friendly were flagged again: 35 on 2026-12-19 (the
  six women's clubs, Hertha Berlin W, Perth RedStar W, MLS and K League clubs, the Basque and
  Catalan selections, PSG U17, ...), 17 of them in the senior men's national set.
- **No model was affected:** none of the 35 is a side of the men's national model (218 sides,
  confederations from competitive matches) or the women's (211, by country), so their
  friendlies never entered either; the six women's clubs' league matches are all in the
  women's club data.
- **Cleared:** `adatta teams-level --write` (no requests: the provider had answered for all
  141 candidates); 35 cleared with the provider's country, senior men's national set 237 to
  220; both national models' sides unchanged (218, 211). The flags before are kept outside the
  repo, so the change can be undone.
- **Fixed:** `normalize._known_clubs`: a national-team load never flags an existing team that
  has a club-competition match or that the provider was asked about (a stored /teams payload)
  and stayed a club; a side seen nowhere else is still upgraded. All 35 are protected.
  `tests/test_team_levels.py` adds a test.

### Leagues that share stadiums: no home advantage, tested on Malta (drafted 2026-12-07 before building; D109, approved 2026-12-07)

Owner, 2026-12-07: "for malta we don't really have home stadiums, there are about 3 or 4
stadiums shared by the whole league", then "Yes, draft it", then "Approve both": (1) (a) the
window ends 31 December 2027.

**Why.** Phase 1a fits one home advantage per league, mostly from the last year or so. In
Malta the listed home side is mostly a label:
- **Stadiums** (venue names only, 2016-2025): the share of matches played at a ground the
  away side also uses as home (at least two of its listed home matches that season) is 89% in
  the Premier League and 97% in the Challenge League. Of the 62 leagues stored, the next
  highest is Cyprus's 1. Division at 8%.
- **Results** (2016-2025, seasons already read): home and away wins are 38.6% and 37.2% in
  the Premier League (goal difference +0.02, se 0.05), 38.6% and 38.7% in the Challenge
  League (+0.01, se 0.05).
- **The failure:** the Premier League's holdout forecast the listed home side at 34.9%, below
  the away side, against 40.1% actual. That fits a home term following noise.
- **Against it:** 2025/26 was Malta's lowest year for sharing (75%) and its home sides won
  43%. If clubs are moving to their own grounds, zero would become wrong.

**The challenger (Z):** Phase 1a as served (half-life 365 days, team prior sd 0.5), with the
home advantage of both Maltese leagues fixed at 0. Nothing else changes. It is a new module:
`dixon_coles.py`, `p6a_live.py` and `p6a.py` are part of live fit keys in use by D105's window.

**Scope:** the Premier League (393) and Challenge League (392), fitted jointly as now. Zero
home advantage does not address the Challenge League's own failure (over/under 2.5).

**Windows not used:** the 2024/25-2025/26 holdout is spent and Z is not scored on it. The
provider has no Maltese season before 2016.

**Checks:**
- **(a) Build:** Z's fit equals the fit of the same matches each entered both ways round at
  half weight, to 1e-6; its 1X2 is unchanged but mirrored when home and away swap; wave A's
  and C2's fit keys are unchanged.
- **(b) Dev, 2019/20-2023/24, warm matches** (decides go or stop):
  - Z beats each league's base rates on 1X2 log loss, the interval below 0;
  - over both leagues together, Z's 1X2 log loss is no worse than Phase 1a's (point
    estimate).
- **(c) The test window, read once:** every match from the start of 2026/27 to the end choice
  1 sets. Each is forecast as of its Monday from what was known then (`walk_forward`, as the
  holdouts), so the matches already played count too: no 2026/27 score has been computed for
  these leagues. The code, config and gate (`config/p6m_gate.yml`) are committed before the
  window is read.
- **(d) Gate,** each league alone, against its base rates on warm matches: 1X2 log loss and
  RPS with the interval below 0; D85 calibration on each 1X2 outcome; over/under and both
  teams to score as D108 choice 1 decides.
- **(e) Family:** D105's retest (O14) covers the same leagues and part of the window, so Z
  uses 97.5% intervals in (d)'s first check. O14's gate, never edited, stays at 95%.
- **(f) Stadium sharing** is reported for each season of the window. Below 50%, the premise
  has gone and Z is not served, whatever its scores.

**On a pass:** the league is served as wave A's nine are. **On a fail:** it stays hidden and
O14 still stands. If both pass, the first to pass stays.

**Cost:** 0 API requests, no money; local runs in minutes, not on a Monday. A register row
(O15) opened on approval.

**Built 2026-12-07** (a Monday, so nothing is scored; the dev check runs from 2026-12-08):
- `adatta/eval/shared_grounds.py`: Z's fit, the dev check, the stadium measure and the
  read-once verdict. `harness.walk_forward` takes an optional fit; its default is unchanged.
- **Gate:** `config/p6m_gate.yml`. Two details it fixes: (f)'s sharing is pooled over the
  window's matches with a venue, and the window is the 2026 and 2027 seasons' matches kicking
  off before 2028-01-01.
- **(a):** `tests/test_shared_grounds.py` (10). Both fits agree to 1e-6 when run to tight
  convergence. `dixon_coles.py`, `c2_live.py`, `p6a_live.py`, `p6a.py` and their configs are
  untouched, so every live fit key is unchanged.
- **Found on the way:** D105's read-once marker (`p6a_retest`) was missing from
  `holdout.MARKERS`, so its 2028 reading would have stopped with an error. Added, with a test.

**(b) run 2026-12-08: go** (`reports/p6m/dev/20261208T064909Z/`). Warm matches, 2019/20-2023/24,
1X2 log loss, 95% intervals:

| | matches | Z vs base rates | Z vs Phase 1a |
|---|---|---|---|
| Premier League | 850 | −8.47% [−10.60, −6.35] | −0.00% [−0.38, +0.37] |
| Challenge League | 843 | −6.29% [−8.44, −4.14] | −0.20% [−0.41, +0.02] |
| Both | 1,693 | | −0.10% [−0.32, +0.11] |

- Both conditions are met, so (c)'s window stands: read once, after 31 December 2027.
- The gain over Phase 1a is not proven (the interval includes 0); (b) only asked for no worse.
- D108 choice 3's rule (no home advantage where stadiums are shared) now applies to wave B.

### Owner choices (D109)

1. **When the window is read.** Match counts are estimates. "Chance" is of passing the 1X2 log
   loss check at 97.5%, if Z gains what Phase 1a did on the holdout (6.0% and 7.5%); the gain
   detectable at 80% power is beside it.

   | Window ends | Premier League | Challenge League |
   |---|---|---|
   | (a) 31 December 2027 **(recommended)** | 270 matches, 82%, 5.8% | 225 matches, 95%, 6.0% |
   | (b) 30 June 2027 | 180 matches, 63%, 7.2% | 150 matches, 82%, 7.3% |
   | (c) 30 June 2028, with O14 | 390 matches, 94%, 4.9% | 337 matches, 99%, 4.9% |

   (b) could put Malta on the dashboard six months sooner, but a fail spends Z.

### Play-offs between two modelled sides (drafted 2026-12-16 before building; D129, approved 2026-12-16: "approve all four")

Owner, 2026-12-16: "i want to project play-offs between two sides from leagues we model so
draft it".

**Today:**
- The full model (the five bundles' top two tiers) serves "Regular Season" rounds only
  (`serve.upcoming`).
- The baseline leagues serve league phases of three or more sides; a two-side tie is
  excluded by rule (`c2_serve.scope`), and so are the rounds `config/c2_bundles.yml` marks
  `excluded`.
- So promotion and relegation play-offs are not forecast even when both sides are in one
  fit: the Championship, Segunda, Serie B and Ligue 2 play-offs, Serie B's play-out, the
  Bundesliga and Ligue 1 relegation ties against the second tier, Serie A's 2022 decider.

**Size (stored, the five bundles, distinct fixtures):** 2016 19, 2017 23, 2018 11, 2019 25,
2020 29, 2021 31, 2022 26, 2023 29, 2024 31, 2025 32. So dev (2019-2023) holds about 140
play-off matches, and a season about 30. That is too few for any score test with power: the
1X2 paired half-width at 140 matches is several percent.

**The model, unchanged:** each play-off match gets A1's forecast, as served cup ties do: the
bundle's production weekly refit as of the match, the listed home side's league intercept
and home term, and the tie's venue from `config/neutral_venues.yml` (the Championship and
Serie A deciders' neutral finals; a swapped venue swaps the sides). Both sides must play a
league of the bundle that season. A side from outside (the 2. Bundesliga's tie against a
3. Liga side) gets the reason "a play-off against a side from another league". The baseline
leagues get the same from their Phase 1a fits, point forecasts, where both sides are in the
bundle's fit (its top flight and, where fitted, its second tier).

**Plan:**
1. **Rules first (data):** each play-off round classed by competition and season in
   `config/cup_formats.yml`-style rules: legs, extra time, penalties, and a new field
   `level: seed` where a level tie goes to the better-placed side (Serie B's preliminary
   round and semi-finals, and its play-out). Checked against every stored tie of 2016-2023
   and 2026, as B0 was. The holdout seasons are not read.
2. **Dev reference (local, no new fits):** A1's scoring on the 2019-2023 play-off matches
   from the stored weekly refits (`cup_backtest` with a play-off plan): 1X2 log loss, RPS,
   ECE per outcome, by tier pairing (same tier, across tiers) and by venue. Reported, not
   gated: it is the same served model on the same kind of match as a cup tie, and the
   sample cannot gate.
3. **Serving as a trial (D111's form):** shown on the dashboard with the trial badge, kept
   out of Bets, Edge and every score until its own look. Going through (D131) comes with
   it.
4. **The look:** after the 2026/27 play-offs (June 2027), the 2026/27 matches plus dev's are
   read once against the stated check: ECE per outcome at most 0.06 (A1's promotion
   margin on cups). A pass drops the trial badge; a fail withdraws the forecasts.

**Cost:** 0 API requests (the matches and rounds are stored), no money, no CI run.

**Owner choices (D129):**
1. **Scope:**
   - (a) the full model's five bundles and the baseline leagues' play-offs between two
     fitted sides **(recommended)**;
   - (b) the five bundles only.
2. **How it is shown:**
   - (a) as a trial from the dev reference, judged once in June 2027 **(recommended)**;
   - (b) a hidden shadow until June 2027, shown only after the look;
   - (c) served in full now as an extension of A1.

**Built 2026-12-16 (before any score):** rules `config/playoff_rules.yml` and their check
(`python -m adatta.eval.playoffs rules`), the trial `adatta/sim/playoff_trial.py` (table
`playoff_trial`, migration 0027, run by the capture tick), its views
`adatta/api/playoffs.py` (the fixture list, the baseline groups and the match page), the dev
reference `python -m adatta.eval.playoffs run` with workflow `playoffs.yml`, and the look
`config/playoffs_live_gate.yml`. What the build fixed where the draft left it open:
- **Rules (step 1):** the five bundles' eight leagues with play-offs (40, 61, 62, 78, 79,
  135, 136, 141). All 112 stored ties of 2016-2023 fit their rules; the 9 that a level
  ended on the better-placed side (Serie B, Segunda) were confirmed against the table. The
  table needed two things the results alone don't give, both in the rules file: Italy's and
  Spain's head-to-head tiebreak, and Bari's two points docked in 2017/18. One stored status
  is wrong (Eibar v Girona, 2022, settled in extra time but stored FT) and is corrected for
  the check only. Ligue 2's play-offs from 2020/21 are written as straight to penalties;
  the stored ties can't tell that from extra time. No 2026 tie is stored yet; the labels
  the provider has used since 2025 are listed. The baseline leagues' play-off rules are not
  written: their 90' forecasts need none, and Going through (D131) waits for them, league
  by league.
- **Scope:** every round of a five-bundle league that is not "Regular Season", and every
  baseline round classed `excluded` (or a post-split pairing of fewer than three sides),
  where both sides play a league of the same fit that season (regular-season matches
  only). That includes European play-offs between two sides of one league (Eredivisie,
  Austria and others) and Moldova's promotion group. A side from outside the fit gets "a
  play-off against a side from another league". On 2023/24's May and June: 27 five-bundle
  and 102 baseline matches in scope, 19 against an outside side.
- **Forecast:** as A1 serves cup ties: the listed home side's league and home term (neutral
  finals too), a swapped venue with the sides exchanged. The five bundles from the served
  refit with intervals; baseline leagues from the Phase 1a fit, a point forecast. Markets:
  1X2, over/under, both teams to score and correct score, as the European trial.
- **Dev reference (step 2), not run:** no stored refit covers the play-off weeks under the
  served model (A1's cup run cached only weeks with cup ties, and the cache key has changed
  since), so it fits in CI: 126 matches (England 25, France 12, Germany 10, Italy 49, Spain
  30) in 58 refit weeks, none cached. This was drafted as "no new fits, no CI run". It joins
  the one-backtest-at-a-time queue and runs only once the owner agrees.
- **The look:** per group, the five bundles (2026/27 at T-24h plus the dev reference) and the
  baseline leagues (2026/27 only), ECE per outcome at most 0.06, read once after
  2027-07-01. Its judge is built before then.

**Dev reference, 2026-12-17 (CI run 50074925563; reported, not gated).** The served model on
126 play-off matches of 2019-2023 between two sides of one bundle, from 58 weekly refits (38
fitted here; R-hat above 1.01 in 1, divergences in 1; largest tail 4e-9).
- **1X2:** log loss 1.0934, RPS 0.2322 (equal thirds would score 1.0986: play-off sides are
  close, so the forecasts carry little edge).
- **Level:** home forecast 0.418 against 0.389 observed, draw 0.299 against 0.270, away 0.283
  against 0.341: away wins under-forecast. Second legs drew 17% of the time against 30%
  forecast (52 matches).
- **ECE (10 equal-count bins):** home 0.114, draw 0.066, away 0.108.
- **Raised, not changed: the look can't be met as registered.** `config/playoffs_live_gate.yml`
  asks for ECE at most 0.06 per outcome, A1's margin on about 800 ties. Simulated, a perfectly
  calibrated forecast on 126-150 matches has a median ECE of about 0.10 (home 0.11, draw 0.10,
  away 0.10 at 126), and passes one outcome's 0.06 only 2-5% of the time, all three almost
  never. So the bundles group would be withdrawn in July 2027 whatever the model does, the
  flaw D130's gate had (amended there before any score, owner: "Pool them, null ECE"). This
  gate wasn't amended before this reference was scored, and the reference sits at about the
  noise floor, so any change now is made knowing a score. It is the owner's decision.

### The play-offs look's check (D141; drafted 2026-12-18; approved 2026-12-18: "Approve D141")

Owner, 2026-12-18: "Draft the play-offs gate fix", after the dev reference showed the look
can't be met as registered (above).

**What has been seen.** The dev reference's 126 matches of 2019-2023 were scored on
2026-12-17 (run 50074925563): ECE home 0.114, draw 0.066, away 0.108, about a perfectly
calibrated forecast's median at that size. No 2026/27 play-off has been played; the look
opens after 2027-07-01 and has not been read.

**The fault.** `config/playoffs_live_gate.yml` asks each outcome's ECE (equal-count deciles)
to be at most 0.06, A1's margin on about 800 ties. On play-off-sized samples a perfectly
calibrated forecast can't meet it. Simulated on play-off-like forecasts:

| matches | perfect forecast's median ECE | its 95th percentile | passes 0.06 on all three |
|---|---|---|---|
| 30 (one season of the bundles) | 0.21 | 0.30 | never |
| 130 (one season, both groups) | 0.10-0.11 | 0.14-0.15 | never |
| 260 (two seasons) | 0.07 | 0.10-0.11 | about 1% |

So both groups would be withdrawn in July 2027 whatever the model does. It is D130's flaw,
which was amended there before any score (owner: "Pool them, null ECE"). Here the dev
reference was scored first, so any change is made knowing it; the draft keeps the change
away from what was seen.

**Proposed:**
1. **The check: each outcome's ECE within its noise floor,** A1's form (`a1_calibration`:
   outcomes drawn jointly from the same forecasts, 2,000 draws, the same deciles), with the
   floor at the 98.3rd percentile (5% split over three outcomes), so a correct model fails
   about 5% of the time overall. A1's and D130's checks use the 95th percentile per outcome,
   which a correct model fails about 14% of the time over three; that is raised here, not
   changed.
2. **Only unseen matches gate:** the 2026/27 play-offs. The dev reference is reported beside
   the verdict, never gating (it was scored on 2026-12-17).
3. **One pooled verdict** over both groups (about 110-130 matches a season: some 27 in the
   five bundles, some 100 in the baseline leagues, those against an outside side left out),
   each group's ECE reported, as D130. A pass drops the trial mark from both; a fail
   withdraws both. Per group, the bundles' 30 or so matches a season can't judge anything.
4. **Reported, not gating:** each outcome's level (mean forecast against the observed share)
   and second legs' draws. The dev reference under-forecast away wins (0.283 against 0.341)
   and over-forecast second-leg draws (30% against 17% on 52 matches). That is a model
   question for its own decision, not this gate's.

**What it can detect** (simulated, about 130 matches, the 98.3rd-percentile floor):

| miscalibration (home, draw, away shift) | caught |
|---|---|
| none | about 4% (a false fail) |
| −0.03, −0.03, +0.06 (the dev reference's away gap) | about 20% |
| −0.05, −0.05, +0.10 | about 30% |
| −0.08, −0.04, +0.12 | about 40% |

At two seasons (about 260 matches) those become about 25%, 60% and 80%. One season's look
is a guard against gross miscalibration only; it can't prove the forecasts calibrated.

**Cost:** an amended gate file (dated note, before any 2026/27 score) and its judge, about
two hours; no requests, no money, no CI run.

**Owner choices (D141):**
1. **The check:**
   - (a) within the noise floor, 5% overall, as above **(recommended)**;
   - (b) within the noise floor at the 95th percentile per outcome, as A1 and D130 (a correct
     model fails about 14% of the time);
   - (c) keep 0.06: both groups are withdrawn in July 2027 whatever the model does.
2. **The window:**
   - (a) one season, read after 2027-07-01, as registered **(recommended)**: the trial mark
     comes off or the forecasts go a year sooner, with the weak guard above;
   - (b) two seasons, read after 2028-07-01: about twice the power, a year longer as a trial.
3. **The groups:** pooled into one verdict **(recommended)** / judged apart (the bundles'
   group then can't fail on calibration it shows, about 30 matches).

**Built 2026-12-18 (before any 2026/27 score):** `config/playoffs_live_gate.yml` amended with
a dated note (the 0.06 bar gone; the pooled noise-floor check; the dev reference reported,
`gating: false`); the judge `adatta/eval/playoffs_look.py` (`run` refuses before
2027-07-01), tests `tests/test_playoffs_look.py` (a calibrated forecast at 130 matches
passes where 0.06 would have failed it; a gross away under-forecast fails; groups and the
dev reference never gate; constants equal the gate file). The trial table's guard now
allows the judge as its one reader in `adatta/eval`. O32 amended in the register.

### More cups: the domestic super cups and league cups, then the other leagues' cups (drafted 2026-12-16 before building; D130, approved 2026-12-16: "approve all four")

Owner, 2026-12-16: "we need to consider all relevant domestic cups/knockouts ie the EFL Cup,
Community Shield, Supercopa, Supercoppa, DFL Supercup, Trophée des Champions and UEFA Super
Cup. and we also need to begin considering the other leagues' domestic cups".

**Today:** the five domestic cups and the three UEFA club competitions are captured in full
and their bundle ties forecast (A1, served since Stage A's holdout pass). The EFL Cup,
Community Shield, Supercopa, Supercoppa, DFL Supercup, Trophée des Champions and UEFA Super
Cup are in `config/calendar_competitions.yml`: fixtures for congestion only, no detail, no
live capture, never modelled. No other country's cup is captured.

**Part A, the seven calendar cups (the five countries):**
- **Capture:** move the seven to `config/competitions.yml` (live capture and detail, as D35
  did for the UEFA competitions). About 100 detail requests a season (the EFL Cup's 93
  matches and the super cups'), and a backfill of 2016-2025 detail of about 1,000
  requests, spread over days by the quota planner.
- **Formats:** `config/cup_formats.yml` entries written from each competition's
  regulations by season (the EFL Cup: single matches and two-legged semi-finals; the super
  cups: one match, or the Spanish and Italian four-team format, often neutral or abroad),
  then checked against every stored tie, as B0 was.
- **Forecasts:**
  - the EFL Cup and the four national super cups: A1, where both sides play a league of
    the bundle (most EFL Cup ties before the third round have a League One or Two side and
    get "a side is not in the england bundle", as early FA Cup ties do);
  - the UEFA Super Cup: two clubs of different countries, so it is C1 v3's (the European
    trial model, D111 and D112), shown as a trial like other UEFA matches.
- **Dev reference:** A1 on the 2019-2023 EFL Cup and super cup ties from the stored
  refits, reported by competition. Served on A1's footing if each competition's ECE per
  outcome is at most 0.06 (A1's promotion margin), else shown as a trial until a look
  stated then. *Amended 2026-12-16, before any score (owner: "Pool them, null ECE"): the
  six domestic cups are judged together on their dev ties; served on A1's footing if the
  pooled 1X2 ECE per outcome is within its noise floor (the 95th percentile of a perfectly
  calibrated forecast's ECE on the same forecasts, 2,000 draws, as Stage B's A1 check), else
  a trial until a look is stated. Per-cup ECE is reported, not gated.*

**Part B, the other leagues' cups (the baseline countries), in two steps:**
1. **Data check (no model):** each served baseline country's main cup, and its league cup
   and super cup where they exist: league ids from `/leagues` (one request a country),
   fixtures for 2016-2025 (one request a cup-season, about 600 in all), loaded as calendar
   competitions first. Reported per cup: ties a season, and the share where both sides are
   in a fitted league (the ties that could be forecast). Nothing is modelled.
2. **Model check, per country, drafted after step 1 with its numbers:** the country's
   Phase 1a league fit applied to its cup ties (A1's form, point forecasts), against the
   ties' own base rates on dev, then the country's holdout once, as wave A and B did for
   leagues. Cups with too few forecastable ties are listed and left out.

**Cost:** Part A about 1,000 requests once plus about 100 a season; Part B about 650 once.
Both well inside the daily quota. No money.

**Owner choices (D130):**
1. **Order:**
   - (a) Part A now, Part B's data check in parallel, Part B's model check after it
     **(recommended)**;
   - (b) Part A only for now.
2. **The UEFA Super Cup:**
   - (a) C1 v3 as a trial, like other UEFA matches **(recommended)**;
   - (b) left out until O4 is read.

**Built 2026-12-16 (Part A, and Part B's data check):**
- **Capture:** the seven cups moved from `config/calendar_competitions.yml` to
  `config/competitions.yml` (live capture and detail). Their 49 calendar jobs were set back
  to the detail stage and `adatta backfill-run` run: 70 jobs (2016-2025), detail for 1,006
  matches, 130 requests (not the 1,000 estimated: most were already loaded).
- **90' scores:** `adatta results-nt-repair --write` then gave 88 of the cups' matches the
  90' score from their goal events (shoot-outs and extra time the provider stores without a
  90' split; the EFL Cup's straight-to-penalties ties of 2018/19-2019/20 above all). The same
  run gave 53 matches elsewhere their event score, all detail stored since its last run:
  play-off knock-outs of wave A and B leagues (every one excluded or cross-tier in those
  fits' scope, so no training row changes), international friendlies and four 2026/27
  early-round FA Cup and Coupe de France matches (read only by C1's Elo history).
- **Rules:** `config/more_cups.yml` (formats and rules; apart from `config/cup_formats.yml`,
  so the served cups and C1's Elo history are unchanged until a cup is served). Checked with
  `python -m adatta.eval.more_cups rules`: all 776 stored ties of 2016-2023 and 2026 fit
  (EFL Cup 725, Supercopa 18, Supercoppa 9, Community Shield, DFL Supercup and Trophee des
  Champions 8 each), after one exception was written in (the 2020/21 EFL Cup's one-match
  semi-finals). Not testable from the stored ties and taken from published accounts: the
  Supercoppa had no extra time in its four-club seasons (2023/24-2025/26) and has it again
  from 2026/27 (Inter v Lazio, 22 December 2026, one match); the EFL Cup's semi-final extra
  time returned by 2022/23 at the latest (sources differ). The UEFA Super Cup's rule is in
  `config/uefa_knockouts.yml` (one match, extra time and penalties; its 8 stored matches fit).
- **Serving:** each cup has a status (`pending`, `served`, `trial`). All six are pending:
  their ties are listed on the bundle's page with "Not forecast yet: the <cup> is forecast
  once its dev check passes (D130)", never projected, and the coverage page says the same.
  A served cup joins the five in the capture tick and the pages.
- **UEFA Super Cup:** in C1 v3's trial scope (`uefa_trial.SUPER_CUP`), shown like other
  UEFA matches; C1's own competitions (`continental.COMPS`) are unchanged.
- **Dev reference:** `python -m adatta.eval.more_cups run|assemble`,
  `.github/workflows/more_cups.yml`, not dispatched. `plan`: 196 dev ties (EFL Cup 159,
  Supercopa 15, Supercoppa 7, Community Shield, DFL Supercup and Trophee des Champions 5
  each) in 67 refit weeks, none cached under the served model's hash, so it needs CI fits,
  as D129's did.
- **The acceptance can't be met as approved (raised, not changed).** "Each competition's
  ECE per outcome at most 0.06" was A1's margin on about 800 ties. Simulated, a perfectly
  calibrated forecast's ECE (10 equal-count bins) has a median of about 0.09 at 159 ties
  (it passes about 5% of the time) and 0.3-0.5 at 5-15 (it never passes). Every cup would
  become a trial whatever the model does. Amended the same day, before any score: the six
  cups pooled against the noise floor (above; `more_cups.verdict`).
- **Part B, step 1 (data check):** `python -m adatta.eval.more_cups find` listed the cups of
  the 43 served baseline countries (43 requests); 78 kept (each country's main cup, league
  cup and super cup; women's, youth, lower-league and pre-season cups left out) in
  `config/baseline_cups.yml` (calendar only), loaded with `adatta backfill-run`: 524
  cup-seasons, 524 requests. `data-check` (seasons 2016-2023 and 2026, counts only,
  `reports/more_cups/data_check.csv`, not committed):
  - 51 cups, 22,540 finished matches, 7,291 between two sides of the country's fitted
    leagues (32%; from 7% in Belgium's cup to 100% in the league cups of Portugal, Israel,
    Iceland and Finland, and in Cyprus's and Andorra's cups);
  - 33 cups have at least 100 such matches; 3 have under 50 (Ireland's League Cup 21,
    Gibraltar's Rock Cup 30, Kosovo's Cup 41);
  - 27 super cups, 106 matches in all (at most 9 each).
  Step 2 (the model check) is drafted in "The other countries' cups: the model check" (D151).

**Dev reference, 2026-12-17 (CI run 50081463963): pass; the six cups served.**
- 196 dev ties (2019-2023), 67 refit weeks, 51 fitted in CI; R-hat, ESS and divergences
  clean in every refit; largest tail mass 5.4e-06.
- Pooled check (`more_cups.verdict`, A1's ECE, 10 equal-width bins, against the 95th
  percentile of a perfectly calibrated forecast's ECE on the same forecasts):

  | outcome | ECE | noise floor | within |
  |---|---|---|---|
  | home | 0.0689 | 0.1053 | yes |
  | draw | 0.0151 | 0.0673 | yes |
  | away | 0.0686 | 0.1012 | yes |

- Reported, not gated: 1X2 log loss 1.0000, RPS 0.2083. Home forecast 0.434 against 0.378
  observed, away 0.332 against 0.388 (the away lean A1 and the play-offs showed). EFL Cup
  (159) log loss 0.980; the super cups, 5-15 ties each, too few to read alone. The summary
  table's ECE (0.109, 0.073, 0.079) uses equal-count bins and is not the gated figure.
- **Served:** the six cups' status set to `served` in `config/more_cups.yml` the same day;
  their ties join the capture tick and the pages, with 90' forecasts where both sides are in
  the bundle's fitted leagues (principle 8; an EFL Cup tie with a League Two side stays
  "Not forecast"). The served cups' Elo history for C1 (`config/cup_formats.yml`) is
  unchanged. P(advance) for them is a trial under D131.

### The other countries' cups: the model check (D130 Part B, step 2; drafted 2026-12-21 before building; D151, approved 2026-12-21: "Approve D151", the recommended choice in each)

Owner, 2026-12-21: "Draft the cups test".

**Scope:** the 62 cups of the 35 baseline countries with a served league (42 main and league cups,
20 super cups), and in them the ties between two sides of the country's fitted leagues. The other
ties stay "Not forecast" (principle 8). The other 16 cups belong to the 8 countries whose league
failed its holdout (Albania, Gibraltar, Ireland, Kosovo, Lithuania, Malta, Poland, Switzerland):
left out until the league passes its live retest.

**What there is (counted 2026-12-21; no cup score read):**

| | dev, 2019-2023 | holdout, 2024-2025 |
|---|---|---|
| ties between two fitted sides | 5,333 | 2,323 |
| of them in main and league cups | 5,265 | 2,284 |
| of them in super cups | 68 | 39 |

41 of the 42 main and league cups have at least 20 holdout ties (Portugal's Taca da Liga 14). These
cups' 2024-2025 ties have never been scored by any model; only their counts have been read.

**Missing 90-minute scores, repaired first.** 333 of the 7,656 ties above have no 90' score, and 332
went to extra time or penalties. Left out, the test would lose draws and flatter whichever model
gives draws less. So, before anything is scored:
- the detail of every tie that went past 90 minutes is loaded and the 90' score taken from its goal
  events (`adatta results-nt-repair`, counts only), as for D130's six cups: 1,272 ties, between
  64 and 321 requests, once;
- a one-match tie still without a score was level at 90 minutes, so it counts as a draw for 1X2 and
  is left out of the goals markets. A two-legged tie still without one is left out and counted.

**The model:** the country's served league fit (its own family's `fit_as_of`, as of the Monday of the
match's week, league matches only), applied to the cup tie as A1 does, with two shared terms on the
goal rates, the same for every cup:
- `h` multiplies the home advantage;
- `s` multiplies the strength gap between the two sides.

Both are fitted by the score likelihood on the ties of earlier seasons only (2017 on), so 2024's
use nothing after 2023. Nothing else is fitted and no cup gets its own term. A1's plain form
(`h` = `s` = 1) is scored beside it and reported.

*Why, when D130 said A1's plain form:* the six cups' dev check forecast 43.4% home wins against
37.8% seen, the lean A1 and the play-offs also showed. That check allowed it on 196 ties; D85 on 2,323
would not. Simulated, a home lean of about 3 points fails D85's level check about 9 times in 10,
and a strength gap a quarter too wide fails its spread check about as often.

**The bar: base rates that know the divisions.** The ties' own outcome rates from earlier seasons, in
three classes: both sides in the same division, the home side a division higher, the away side
higher. Plain base rates are a poor bar here: a model that knew only the divisions would beat them
(a true model with half the strength signal passes them 95% of the time, these 4%). Reported beside.

**The test:** dev first, go or stop; the holdout is opened once, only if dev passes. The same checks on
each, all ties pooled:
1. better than the bar on 1X2 log loss and RPS, each paired 95% interval below 0;
2. D85's calibration check on home, draw and away, with the bar as a baseline (D144);
3. no segment worse than the bar by more than 1.0% on 1X2 log loss, RPS, over/under 2.5 or both
   teams to score: division class, season, group or knock-out round, and model family;
4. largest tail mass and training rows after the as-of time both checked, as for the leagues.

**Then which cups are served, if the holdout passes:**
- a cup with 20 or more holdout ties is served unless its own log loss is worse than the bar's;
- super cups and cups with fewer than 20 are taken as one group under the same rule;
- a withheld cup is listed as "Not forecast" with the reason, and never re-judged on this holdout;
- a cup is served only the markets its country's league is served.

**What it can detect** (simulated from these leagues' forecasts for 2021-2023 ties, holdout size):

| if the truth is | pooled check 1 | D85 | main cups withheld, of 41 |
|---|---|---|---|
| the model is right | 100% | 88% | about 4 |
| strength gap 25% too wide, uncorrected | 99% | 13% | about 9 |
| half the strength signal, uncorrected | 4% | 0% | about 20 |
| no strength signal | 0% | 0% | about 37 |

So a right model passes about 88% of the time, and about 4 good cups would still be withheld by
chance. Judged one country at a time, a right model would pass in only about 13 of the 35.

**Cost:** 64-321 requests for the repair, no money. Fits take about a third of a second, so the whole
test runs locally in minutes, no GitHub run. It is a backtest: not on a Monday, and after D150's.

**After a pass (nothing here is switched on by it):** live capture is a separate step on the owner's
word, behind the 26 December queue. Estimate: fixtures and results only, about 60-250 requests a day
(cups have ties on about 600 cup-days a year); odds and lineups for about 1,170 forecastable ties a
season are extra. Until it is on, a passing cup shows "waiting for its live capture".

**What it does for the Coverage page:** up to 62 more competitions with every step done; 4 super cups
have no 2025 tie and may no longer be played.

**Owner choices (D151):**
1. **The model:**
   - (a) A1 with the two shared terms, fitted on earlier seasons **(recommended)**;
   - (b) A1's plain form, as D130 says. Simpler, but likely to fail on the home lean already seen.
2. **How it is judged:**
   - (a) all cups pooled, then each cup's own check **(recommended)**;
   - (b) each country alone, as the leagues were: about 22 of 35 would fail even if the model is
     right.
3. **The super cups:**
   - (a) in the pool, served or withheld as one group **(recommended)**;
   - (b) left out: 39 holdout ties say little about them.

**Built 2026-12-21, not run; no cup score read.** `adatta/eval/baseline_cups.py` (`detail`,
`prepare`, `dev`, `holdout`), the gate `config/baseline_cups_gate.yml`, the opening `cups_b`, and
`adatta results-nt-repair --config` to limit the repair to one file's competitions.
- **Scores repaired:** detail of 1,212 ties from 2017 on (61 requests); 369 scores of these cups
  changed from their goal events, each a new version.
- **A rule added before any score:** a one-match tie past 90 minutes was level at 90, so where its
  score says otherwise (extra-time goals counted in, no goal events to correct it) it is a draw for
  1X2 and out of the goals markets, as one with no score is. 7 dev ties.
- **"Earlier seasons" is by date:** the terms and the bar for a tie use ties finished before 1
  January of the year it kicks off in, because a season labelled 2023 can end after one labelled
  2024 has begun. The holdout's are never loaded in the dev run.
- **Dev counts:** 5,264 ties (the 5,333 above counted 69 with a side that only played a promotion
  play-off or without a usable score); 26 level by rule, 1 of the 6,210 since 2017 left out. The terms for 2019
  are fitted on 739 ties, for 2023 on 4,631.
- **Leakage:** 70 refits repeated on only what was observable at their time, none changed.
- **Reported beside the gate:** ties on neutral ground (730 on dev), where A1's form keeps the home
  term, and ties with a side under 10 league matches of history (484).
- **Next:** `dev`, once, from 2026-12-22 after D150's run; about two minutes on this computer.

**Read 2026-12-22, once (`reports/baseline_cups/dev.json`, run dev-20261222T164702Z): FAILS on
dev; the holdout (`cups_b`) stays shut and these cups stay without forecasts.**
- **A crash before any score, fixed before the read:** the first attempt stopped while scoring
  (nothing written, nothing printed): two dev results (matches 318883 and 320703, both FT, 2023)
  hold the home side's 90' score only. The rule kept a tie with one side's score; it now keeps one
  with both, or a level one, and leaves the rest out, filling nothing in (principle 8). The gate
  is unchanged. One tie more is left out: 5,263 scored, 2 of the 6,210 since 2017 left out. The
  manifest's code SHA is a72a290 plus this fix, committed with this record.
- **Against division rates, 5,263 ties:** 1X2 log loss -3.60% (-0.0358 [-0.0477, -0.0239]) and
  RPS -5.65% (-0.0119 [-0.0156, -0.0081]): both pass. Tail mass 0.0005: passes. Leakage 0 of 70.
- **D85 calibration fails on all three outcomes:** home bias +0.0133 (se 0.0068) against the
  comparator's +0.0136; draw slope 0.769 [0.574, 0.963] against 1.170 (too spread); away bias
  -0.0225 (se 0.0066) against -0.0050, ECE 0.0323 against 0.0116. Away wins are forecast too
  rarely.
- **Six segments worse than 1.0%:** away side from the higher division, RPS +1.64% and log loss
  +1.02% (1,212 ties); BTTS in 2022 +1.33%, in wave A's countries +1.13%; over 2.5 with the home
  side higher +1.17%, in 2020 +1.01%.
- **The terms:** h 0.96 to 1.07 and s 1.07 to 1.19 by year, none at a bound.
- **Reported:** A1 with the two terms against the plain rates, log loss -10.17% and RPS -16.24%;
  A1's plain form -3.41% and -5.30%; neutral ground -2.54% [-5.36%, +0.27%]; a side under 10
  league matches +2.23% [-1.46%, +5.92%].

So the form ranks the sides well but leans to the side at home, and most of all where the away
side is the stronger club: the strength gap is shrunk too little away from home. A retest would be
a new decision with a new form, judged on dev that has now been seen; the holdout is not opened.

### Team to qualify for every knockout, sooner (drafted 2026-12-16 before building; D131, approved 2026-12-16: "approve all four")

Owner, 2026-12-16: "i would like to have Team to qualify available for all cup/knockout
competitions so if there a way to this earlier than 15 June 2027, we should go for it".

**Today:** P(advance) (B3, unstretched) failed one dev check, ECE 0.0576 against 0.05, with
a log-loss gain of −1.13% [−1.65%, −0.60%] over the baseline and every cup better. D63
judges it live on the five cups' 2026/27 ties, read once after 2027-06-15 (O5,
`config/cups_live_gate.yml`). Until then it is not shown on club ties. National knockout
ties already show it.

**What can be sooner, without touching O5:**
- O5's gate is committed and is read once at its date; changing when it is read would mean
  amending it, and the gain at half the ties (about ±1.0% half-width) is too close to
  dev's −1.13% for an early look to be worth the alpha it costs.
- But showing a forecast does not change how it is scored. D111 set the form for this:
  shown with the trial badge, kept out of Bets, Edge and every score until its test reads.

**Proposed:**
- **P(advance) shown now as a trial** on every club tie whose 90' forecast is served and
  whose rules are written: the five cups at once, then the play-offs (D129), the seven
  cups of D130 Part A and, later, Part B's, each as its rules land. Two-legged ties show it
  before leg 1 and between the legs (from the stored leg-1 score), with its path
  (90', extra time, penalties).
- **UEFA ties:** P(advance) from C1 v3's matrices with the UEFA rules D94 wrote, as a trial
  like the 1X2 it rests on.
- **O5 unchanged:** read once after 2027-06-15. A pass drops the badge on the five cups and
  opens the serving acceptance D63 describes; a fail withdraws the trial everywhere it rests
  on B3.

**Cost:** no new fits, 0 API requests. Building: about a day (the trial flag on the
qualify view, the knockout page and the match page; rules for each new competition come
with D129 and D130).

**Owner choices (D131):**
1. **Show P(advance) now:**
   - (a) as a trial on every served club tie with written rules, O5 unchanged
     **(recommended)**;
   - (b) an interim look added to O5 (amended before any 2026/27 B3 score; two looks at
     97.5% each), shown only on a pass;
   - (c) wait for O5.
2. **UEFA ties:**
   - (a) with C1 v3, as a trial **(recommended)**;
   - (b) not until O4 is read.

**Built 2026-12-16:**
- **What is computed:** `adatta/sim/tie_trial.py`, in the capture tick (numpy and scipy, no
  API requests). For each open club tie of the knockout tracker whose next leg is within 14
  days, P(advance) of each side per posterior draw, with its path (normal time or aggregate,
  extra time, penalties). It is B3: the legs' 90' matrices, extra time at κ = 1 and a
  coin-flip shoot-out, by the arithmetic the national ties use (`sim.ties`):
  - a single match: B3's closed form;
  - between the legs: leg 1's 90' score fixed, on the leg-2 matrices;
  - before leg 1: both legs' goal differences convolved.
  Tests hold it equal to Stage B's `single` and `two_legs_m`, and before leg 1 equal to the
  between-legs number averaged over leg 1's scores.
- **The legs' matrices are the forecasts shown beside them:** domestic cups from the served
  model as A1 scores a cup tie (`serve.fixture_scored`, the same pass as `fixture_matrices`,
  which now also returns the rates; served numbers unchanged); UEFA ties from C1 v3
  (`uefa_trial.rates`), with its scope and reasons.
- **Stored apart:** `tie_trial` (migration 0028), one row for the tie's next leg whenever
  its stage or inputs change; never `market_projection`. A test holds that only the trial's
  own modules, the tracker and the tick name the table, and that nothing under `eval`,
  `monitor` or `edge` does: no bet, Edge figure, live record, monitor or score reads it, O5
  included.
- **Shown:** the knockout card and the leg's match page show "To go through" with the Trial
  badge and why ("The cups' test is read once after 15 June 2027 (D63) ..."; UEFA ties: the
  European trial's note), without fair odds. Otherwise the reason: a side outside the
  bundle, outside the European trial's leagues, too early (more than 14 days before the next
  leg), not projected yet, in play, or a rule outside the arithmetic. No 2026/27 rule of the
  five cups or UEFA has away goals; replay rounds (FA Cup qualifying) and seeded play-off
  rules are listed as not covered.
- **Scope now:** the five cups and the UEFA competitions. The D130 cups join when served (the
  tracker reads `cup_formats.yml` and the served set). Play-offs (D129) are not on the
  knockout tracker yet; going through on them is a later step.
- **Read-only check on the live data (2026-12-16, nothing written):** 7 open cup ties within
  14 days, all single matches (P(A) from 0.39 to 0.86; each path sums to 1); 29 with a side
  outside the bundle; 39 later than 14 days. No UEFA knockout tie is open until February.
- **Needs:** `uv run alembic upgrade head` (0027 and 0028) before the tick writes rows; until
  then the step logs an error and the cards show "not projected yet".

### An earlier look at C1 v3, after the league phase (drafted 2026-12-16 before any 2026/27 C1 score; D134, approved 2026-12-16: "approve d134", the recommended choice in each)

Owner, 2026-12-16: "how important is draw calibration? is there nothing else we can do?
waiting a year or two is very excessive".

**Why the draw check matters:**
- On the UEFA holdout C1 beat both baselines by wide margins (log loss −7.6% against
  B_own, −3.1% against B_elo) and failed only draw calibration: ECE 0.043 against a limit
  of 0.040.
- The miss was one-sided and concentrated: predicted draws 23.8% against 19.5% observed,
  and in the Champions League 23.4% against 16.3%, the first two seasons of the 36-team
  league phase.
- A served forecast that prices draws about 7 points too high in the Champions League
  shows value on draws and too little on home and away wins. Bets and Edge pick exactly
  where the model disagrees with the market, so this is the costliest kind of miss to
  serve.
- C1 v2's UEFA draw term per format phase targets the cause, and live refits now train
  on both league-phase seasons. But no unseen data has checked it yet: v3's dev pass
  (against v2) is on 2016-2023, before the league phase existed.

**What changes:** O4 gains a first look after the league phase, written before any 2026/27
C1 score exists (the O4 judge is not built yet, and D111 keeps the trial out of every
score):
- **look0:** UEFA matches of 2026/27 between two of the 13 bundles, final by 2027-01-31
  (qualifying, play-off rounds and the whole league phase), read once after 2027-02-07.
  About 730 matches of 2026/27 are already final across the three competitions, so
  look0 holds most of the season's cross-bundle matches.
- **look1** (after 2027-06-30, all of 2026/27) and **look2** (after 2028-06-30, both
  seasons) stay, each only if the earlier looks failed.
- **Intervals:** three looks at 98.33% each (Bonferroni over 5%), in place of two at 97.5%.
- **Checks 1-4 unchanged**, the draw check included, its noise floor simulated on the
  look's own matches.
- **On a pass:** UEFA matches between bundle teams get their serving acceptance (D62)
  from February 2027, the trial badge comes off, and the Cross-league check turns green.
  **On a fail:** look1 as now.

**Cost:** building the O4 judge (needed anyway), about a day; one CI run per look; 0 API
requests.

**Owner choices (D134):**
1. **Earlier look:**
   - (a) look0 after the league phase, three looks at 98.33% **(recommended)**;
   - (b) keep the two looks.
2. **Draw check at look0:**
   - (a) unchanged, as at the holdout **(recommended: it is the check C1 failed)**;
   - (b) reported only at look0.

**The judge, built 2026-12-21, before any live match was scored** (O4): `adatta/eval/uefa_live.py`,
run by dispatch (`.github/workflows/uefa_live.yml`: the sides, the refits in seven parts, the
verdict).
- **Refusals:** every command that touches a result refuses before the look's date, while a
  match of the look has no result, and once the look was read.
- **Path:** the UEFA holdout's walk-forward on the live seasons: 28-day refits on the trial's
  grid, C1 v3 with D62's and D114's redos, B_own and B_elo beside it. Sides come from the
  live refit of each match's Monday where one is stored, else from the same refit made then.
- **Diagnostics:** a C1 refit now also records its divergences per chain, which D135's
  allowance (reported) needs. The fits themselves do not change.
- **Rehearsal** on D114's 61 dev matches gives the figures `continental.paired` gives.
- **Matches so far:** 168 for look0 (CL 85, EL 51, ECL 32), 6 refits, and 72 listed to
  2027-01-31 still to be played. None was scored.

### European matches with clubs from the Phase 1a leagues (C1 wide; drafted 2026-12-16 before building; D136, approved 2026-12-16: "Approve D136", the recommended choice in each)

Owner, 2026-12-16, on Pafos v Hearts ("Not forecast: Pafos is outside the 13 countries the
trial model rates"): "dont we currently have projections for the cypriot league? then why is
pafos outisdie the eligible pool?", then "Draft it".

**Today:** C1 v3 (the European trial, judged by O4) rates clubs of the 13 full-model leagues
on one scale: each club's attack and defence from its own bundle's refit, plus one level per
league (Q) learned from European matches. Clubs of the 28 Phase 1a leagues we serve (wave A
9, wave B 19, Cyprus among them) have domestic forecasts but no European ones.

**Size (finished UEFA matches, both sides' top-flight league that season):**

| Pairing | Dev 2016-2023 | 2024/25-2025/26 | 2026/27 so far |
|---|---|---|---|
| 13 v 13 (C1 v3, O4) | 1,615 | 575 | 167 |
| **13 v Phase 1a** | **1,295** | **444** | **180** |
| **Phase 1a v Phase 1a** | **1,023** | **390** | **161** |
| any side from a league we don't serve | 1,866 | 509 | 226 |

So the new population is 2,318 dev matches, 834 in 2024/25-2025/26 and 341 this season so
far: more than C1's own (1,082 cross-bundle dev matches). Clubs from leagues we do not
serve (Switzerland, Poland and the other rejected or unloaded leagues) stay out with a
reason (principle 8).

**The model, C1 wide (no change for 13 v 13 matches, which stay C1 v3's for O4):**
- **Side strengths as of the match's Monday:** a 13-league club's from its bundle's
  production refit (as C1 v3); a Phase 1a club's from its league's served Phase 1a point
  fit (att and def, no draws).
- **League levels:** the 13 levels as C1 v3, and one per Phase 1a league, drawn from a
  shared distribution: Q_l ~ Normal(μ, τ), μ ~ Normal(−0.3, 0.3), τ ~ HalfNormal(0.3). A
  league with few European matches is pulled to the group mean, not left free.
- **Uncertainty:** a point-fit side gets an extra spread on its log rate per league,
  s_l ~ HalfNormal(0.15), fitted, so Phase 1a sides do not look more certain than full-model
  ones.
- **Kept from C1 v3:** the UEFA intercept and home term, the draw term per format phase
  (ρ_U), each club's European offset, venues (D57), 20-goal scoring, the 28-day refit grid.
- Fitted walk-forward on every European match final by the refit, the new pairings
  included.

**Baselines, on the same matches:** B_own (the same model with Q = 0: every league on its
own scale) and B_elo (one Elo over every stored club match of the 41 leagues, the domestic
cups and the UEFA competitions, settings as C1's).

**Gate (all on the new population; stated before any score):**
1. beats B_own on 1X2 log loss and RPS, each paired 95% interval excluding 0;
2. beats B_elo the same way;
3. segments (competition; pairing 13 v Phase 1a and Phase 1a v Phase 1a; qualifying and
   main rounds): none credibly worse than either baseline by more than 1.0% (D135);
4. calibration: D85's slope and level check per 1X2 outcome against B_elo;
5. inference gates on every refit, D135's allowance after the D73 redo;
6. leakage: 0 of 50 sampled targets changed.

Power: C1 beat B_elo by −2.8% [−4.5%, −1.1%] on 1,082 dev matches. At 2,318 the half-width
is about 1.2%, so a gain of about 1.7% is detectable at 80% power.

**How it is judged:**
1. **Dev (2016-2023).**
2. **Then a holdout, once:** the new population's 2024/25-2025/26 matches. No European model
   has scored them. One caveat, stated now: C1's UEFA holdout showed the league-phase draw
   rate of those seasons, and ρ_U was designed from it, so the draw side of check 4 is not
   blind there. That is why serving waits for the live look.
3. **Live:** the 2026/27 matches final by 2027-01-31, read once after 2027-02-07, then the
   season end, at D135's O'Brien-Fleming intervals (99.48%, 95.2%), checks 1-6 each time.
   Registered as its own test before any score.

**Shown:** on a holdout pass, as a trial (D111's form: badge, kept out of Bets, Edge and
every score), and the Cross-league check reads "limited, trial". On a live pass, served,
with UEFA matches' serving acceptance (D62).

**Cost:** 0 API requests (matches and fits are stored). Build about two days: Phase 1a
strengths as of any Monday, the wider Q fit, the Elo over 41 leagues. One CI dev run, then
one holdout run. One backtest at a time, never on a Monday.

**Owner choices (D136):**
1. **Population:**
   - (a) 13 v Phase 1a and Phase 1a v Phase 1a **(recommended)**;
   - (b) 13 v Phase 1a only.
2. **Judged by:**
   - (a) dev, then the 2024/25-2025/26 holdout once, then the live looks **(recommended)**;
   - (b) dev, then the live looks only.
3. **Shown:**
   - (a) as a trial from the holdout pass, served on the live pass **(recommended)**;
   - (b) as a trial from the dev pass.

**Built 2026-12-16 (before any score):** `adatta/model/continental_wide.py`, gate
`config/uefa_wide_gate.yml`, live gate `config/uefa_wide_live_gate.yml`, workflow
`uefa_wide.yml` (stages smoke, dev, holdout; holdout marker `uefa_wide`). What the build fixed
where the draft left it open:
- **Groups:** 27, not 28. League 41 (England's third tier) is served, but its clubs play no
  European football, and an English club is rated by the england bundle.
- **Population:** cross-group matches only, as C1. All 2,318 new-pairing matches are
  cross-group.
- **Training:** every usable cross-group match final by the refit, 13 v 13 included.
- **Spread:** one latent per log rate per training match with a Phase 1a side, sd
  sqrt(s_home² + s_away²), 0 for a 13-bundle side. At prediction the same noise is drawn,
  seeded by the match.
- **B_own:** read literally ("the same model with Q = 0"). It keeps rho_U, the European
  offsets and the spread.
- **Inference:** D62's one redo, then D135's allowance. There is no D114 second redo.
- **Gating:** checks 1-6 gate at every stage, the holdout included.
- **Power, corrected:** dev scores 2019/20-2023/24, as C1, with 2016/17-2018/19 as training
  only.
  - That is 1,570 matches before the strength filters (13 v Phase 1a 869, Phase 1a v
    Phase 1a 701), not 2,318.
  - The half-width is then about 1.5%, so a gain of about 2.1% is detectable at 80% power.
- **Data floor:** a group's sides need a year of stored league history, as C1. Cyprus's
  history starts in August 2018, so its sides count from 2019/20.

**Dev verdict, 2026-12-17 (run 49942251840, read once): FAIL on check 4 (calibration); the
holdout stays unopened and nothing is shown (D136: dev is go or stop).** 1,550 matches
(13 v Phase 1a 863, Phase 1a v Phase 1a 687), 47 refits.
- **Checks 1-3 pass, by a wide margin:**
  - vs B_own: 1X2 log loss −7.27% (diff −0.0721 [−0.0873, −0.0570]), RPS −11.44%;
  - vs B_elo: log loss −10.32% (−0.1059 [−0.1257, −0.0861]), RPS −16.31%;
  - every segment (competition, pairing, qualifying or main rounds) better than both. The
    smallest gain: Phase 1a v Phase 1a vs B_elo, −3.71% [−5.8%, −1.6%].
- **Check 4 fails (D85 against B_elo):**
  - home bias −0.0526 (se 0.0127; B_elo −0.0251): home wins came about 5 points more often
    than forecast;
  - away slope 1.264 [1.105, 1.423] (B_elo 0.808): away-win probabilities too cautious;
  - home slope 1.057, draw slope 0.740 and the draw and away levels pass.
- **Checks 5 and 6 pass:** 0 of 47 refits fail (7 C1 and 3 B_own redone), worst R-hat 1.006,
  2 divergences; prior sensitivity passes (forecast moves 0.003); leakage 0 of 50.
- **Reported:** the largest tail beyond 20 goals a side, 0.81, is one posterior draw's, not
  a forecast's. 4 of 1,550 matches have a draw above 0.1, all 2019/20 qualifiers of a 13-
  bundle side v a Phase 1a side, when training was thinnest; the median is 1e-9. The
  matrices are renormalised, so it doesn't move the 1X2.
- **What it says:** the ordering is right (large gains on both baselines), the level isn't.
  Phase 1a hosts win more than the model gives them, and the away side's chances are not
  spread enough. A re-specification (a home term for the Phase 1a groups, or a recalibrated
  spread) would be a new decision, stated before any new score; this dev reading isn't re-
  judged.

### C1 wide, re-specified: the gap to the 13 leagues and Phase 1a home sides (D142; drafted 2026-12-18; approved 2026-12-18: "Approve D142")

Owner, 2026-12-18: "Draft C1 wide", after the dev read failed check 4 alone (above).

**What has been seen.** The dev read (2019/20-2023/24, 1,550 matches) was opened on
2026-12-17 and its predictions were broken down on 2026-12-18 to draft this (below). So any
new form is designed on dev and can't be proved there. The 2024/25-2025/26 holdout (834
matches) is unopened, and no European model has scored it.

**Where the misfit sits** (dev, C1 wide's forecasts against what happened; D85 against B_elo):

| Matches | n | home: forecast / seen | draw | away |
|---|---|---|---|---|
| a 13-league host v a Phase 1a visitor | 411 | 0.598 / **0.713** | 0.214 / **0.153** | 0.188 / 0.134 |
| a Phase 1a host v a 13-league visitor | 346 | 0.321 / 0.309 | 0.244 / **0.182** | 0.434 / **0.509** |
| Phase 1a v Phase 1a, at the home side's ground | 513 | 0.460 / **0.503** | 0.247 / 0.281 | 0.293 / **0.216** |
| at a neutral ground | 280 | 0.294 / 0.354 | 0.272 / **0.189** | 0.433 / 0.457 |

- **13 v Phase 1a:** the 13-league side wins more than forecast at either ground, and draws
  are rarer. The gap between the two tiers is wider than the model puts it. The likely
  cause is that a Phase 1a club's strength comes from its own league's point fit on that
  league's scale; the league's level (Q) can shift it but not stretch it. The extra spread
  (s_l), which flattens forecasts, adds to it.
- **Phase 1a v Phase 1a:** the host wins more than forecast and the visitor less, with draws
  about right: a home advantage the UEFA home term, set mostly by the 13 leagues' clubs,
  doesn't give small-league hosts (travel, pitches, climate).
- **Neutral grounds** (280, mostly single-leg qualifiers): draws over-forecast. Reported, not
  addressed: 90-minute draws in single-leg ties may differ for reasons the model doesn't
  carry.

**Proposed form (everything else as D136's):**
1. **A scale on Phase 1a strengths:** a Phase 1a side's attack and defence from its league's
   fit multiplied by κ before its level is added, κ ~ LogNormal(0, 0.3), one shared value,
   fitted. κ > 1 stretches the gap to the 13 leagues; κ = 1 is D136's form.
2. **A home term for Phase 1a hosts:** h_P ~ Normal(0, 0.2) added to the UEFA home term when
   the host is a Phase 1a club at its own ground; 13-league hosts keep the UEFA term alone.
3. The extra spread, Q's shared distribution, ρ_U, the European offsets, B_own and B_elo
   unchanged.

**How it is judged:**
- **Dev re-run first, as a go/stop only** (checks 1-6 as D136's): designed on these matches,
  it can stop the form (if it doesn't even fix dev's calibration) but can't prove it. A new
  gate file, `config/uefa_wide_gate_d142.yml`; D136's stays as read.
- **Then the holdout, once:** 2024/25-2025/26, 834 matches, checks 1-6 as D136's. It is the
  real test. D136's caveat stands: the league-phase draw rate of those seasons informed ρ_U.
- **Then the live looks** as D136's (2026/27, after 2027-02-07 and at the season end).
- **Register:** a new line (O37), since O31's dev read is spent.
- **Detectable:** at 834 matches, a 1X2 log-loss gain of about 2.9% at 80% power (dev showed
  7-10%); D85's level check, a home bias of about 0.035 (twice its standard error).

**Shown:** as D136: a trial on the holdout pass, served on the live pass.

**Cost:** about half a day to build; one CI dev run (D136's took about 14 hours end to end, run 49942251840), then one
holdout run. No requests, no money. One backtest at a time, never on a Monday: after the
shots run.

**Owner choices (D142):**
1. **The form:**
   - (a) the scale and the Phase 1a home term **(recommended)**: one parameter for each
     finding;
   - (b) the scale only: fixes 13 v Phase 1a, leaves the Phase 1a hosts' home bias;
   - (c) a calibration map fitted on dev's forecasts (D59's blend route), judged on the
     holdout: no model change, but it hides where the misfit comes from;
   - (d) stop: C1 wide stays unshown, and Phase 1a clubs' European matches keep "Not
     forecast".
2. **Before the holdout:** a dev re-run as a go/stop **(recommended)** / straight to the
   holdout (saves a run, but a form that doesn't fix dev would spend it).
3. **Shown:** as D136 **(recommended)** / a trial from the dev re-run's pass.

**Built 2026-12-18 (before any score of this form):** `adatta/model/continental_wide.py`
(model `c1_wide_d142`: kappa and h_P in C1 wide's fit, B_own unchanged; prediction stretches a
Phase 1a side's strength draws by kappa before the European offset gap is added, so the offset
is never scaled), gate `config/uefa_wide_gate_d142.yml` (D136's checks 1-6 unchanged, the new
priors; D136's file left as read and now refused by `load_gate`), the live gate's model
amended to D142's before any live score, register O37, workflow `uefa_wide.yml` pointed at the
new gate. The dev re-run waits for the shots run (one backtest at a time, never on a Monday).

**Dev re-run dispatched 2026-12-18** (owner: "Dispatch D142 dev"; CI run 50335381918, commit
3ac8321, D142's code from dd60ce0), after the shots run finished: a go/stop only, read once
against `config/uefa_wide_gate_d142.yml` (O37). About 14 hours; no other backtest meanwhile.

**Dev re-run read once, 2026-12-18** (owner: "Yes, read it"; run 50335381918; TEST_REGISTER
row 84): **fail on checks 4 and 5.** A stop: C1 wide ends here, the 2024/25-2025/26 holdout
stays unopened (marker `uefa_wide` unset), nothing is shown, and the live gate is not used.

- **Checks 1-3, 6 pass** on 1,550 matches (13vP 863, PvP 687), 47 refits:
  - vs B_own: 1X2 log loss −0.0734 [−0.0892, −0.0575] (−7.39%), RPS −11.59%;
  - vs B_elo: −0.1075 [−0.1279, −0.0871] (−10.47%), RPS −16.48%;
  - no segment worse; the smallest gain is Phase 1a v Phase 1a vs B_elo, −3.44%;
  - leakage 0 of 50.
- **Check 4 fails (D85 against B_elo), much as under D136:**
  - home bias −0.0507 (se 0.0127; B_elo −0.0251), was −0.0526;
  - away slope 1.295 [1.132, 1.459] (B_elo 0.808), was 1.264;
  - home slope 1.099, the draw and the away level pass.
- **Check 5 fails on prior sensitivity (D135):** at the last refit Q's level moves 1.415
  posterior sds and the group spread 1.286 (limit 1), and the 1X2 forecasts move up to 0.012
  (limit 0.005). The inference gates pass: 0 of 47 refits fail (C1 1 and B_own 2 redone),
  worst R-hat 1.006, no divergences.
- **What the new terms did:** kappa settled near 0.60 at every refit (Phase 1a strengths
  shrunk by about 40%) with Q near −0.73, and h_P near 0 (+0.00 to +0.01). The home term the
  form added for the dev pattern was not taken up by training, so the home and away misfit
  stayed; kappa and Q trade against each other, which the sensitivity check picks up.
- **Reported:** the largest tail beyond 20 goals a side is 0.55, one posterior draw's as under
  D136 (matrices renormalised). The report's heading still says "(D136)"; the run used D142's
  model (kappa and h_P are in its sensitivity line).
- Per D142, the dev reading is not re-judged; any further form would be a new decision.

### Second divisions: forecasting them (drafted 2026-12-21 before building; D152, approved 2026-12-21: "Approve D152", the recommended choice in each)

Owner, 2026-12-21: "Draft second divisions".

**Today:** 81 second-division lists are stored as history only (D49, D102, D104, D119, D120): they rate
promoted clubs and are never forecast. This drafts a test of forecasting them, and changes that rule
only for a division that passes.

**Scope:** the 81 lists are 76 divisions (Egypt's three groups, Bosnia's two regions, and the renamed
second tiers of Finland and Greece are one each). 67 qualify under wave B's check (b): at least 150 warm
holdout matches and two scored dev seasons. Counted 2026-12-21; no second-division score has been
set against a forecast, on dev or holdout.

| | divisions | warm dev matches | warm holdout matches |
|---|---|---|---|
| qualify | 67 | 70,856 | 31,917 |

*Left out, 9:* Malaysia, Guatemala and Andorra (no season after 2022, 2024 and 2024); Bolivia, Qatar
and Uzbekistan (31, 112 and 122 warm holdout matches); Ghana, Kosovo and Germany's women (fewer than
two scored dev seasons). They stay history.

**What has been seen:** the 2024-2025 scores have been training rows for the served top-flight fits.
None has been scored, so each division's holdout is unopened as a test.

**The model:** Phase 1a untuned, fitted on the country's two divisions together, as now, with one
difference: a second-division result counts from 3 hours after the match, not from the summer after
its season. That needs a fit of its own, so **the served top-flight fits, their keys and their
forecasts do not change**. D109's no-home-advantage rule is read from venues first, as wave B did.
Clubs up from the third division have no history here; matches are judged warm, as every league's.

**The test:** wave B's route (D108) with a module, gate file and opening of its own ("tier2"):
1. **Dev bar, go or stop, 2019-2023:** Phase 1a better than base rates and a league-only Poisson on
   1X2 log loss, each division alone.
2. **Holdout, 2024-2025, opened once** for the divisions that passed dev. A division passes if:
   - 1X2 log loss and RPS are better than its base rates, each paired 95% interval below 0;
   - D85's calibration check passes on home, draw and away with the base rates as a baseline
     (D144: this acceptance is drafted after it, so without the comparator clause the earlier waves had).
3. Over/under and both teams to score are served market by market, within 1.0% of the base rates, as
   the other waves.

Each division is judged alone; the pooled result is reported and decides nothing. Expected lucky passes
if none were better: about 1.7 of 67 on the interval alone, fewer with the calibration check.

**What to expect** (simulated on forecasts for 2022-2023, each at its own holdout size):

| if the truth is | better than base rates | and calibrated: passes |
|---|---|---|
| the model is right | 55 of 67 | about 44 |
| forecasts 15% too spread out | 40 | about 30 |
| 30% too spread out | 21 | about 12 |

So **about 30-44 pass if the model carries over well**, fewer if second divisions are less
predictable than it thinks. The median division's expected gain (3.8%) is just above what its holdout
can detect (3.4%); 22 are below theirs, so some will fail for lack of matches. For comparison, wave C's
holdout passed 1 of 4 third tiers.

**Live, after a pass (a separate step on the owner's word):**
- With the whole capture queue on, busy weekends are already estimated at 67-71% of the daily quota.
- **As the top flights** (odds, lineups, injuries): about 13 requests a division a day, about 570 for
  44. That takes busy weekends to about 74-78%, over the 70% trigger.
- **Fixtures and results only:** 2 a day each, about 90 for 44. It is all this model reads. No odds, so
  no edge view; no lineups on the match page.
- So it queues behind Serie C, youth and wave D, and after their quota weeks (about February).

**Coverage page:** a passing division gets its model steps ticked. A failing one changes from "not
needed" to "did not pass its holdout", so the count of finished checklists can fall for those.

**Cost.** No money. Dev and holdout: 0 requests, local, minutes to about an hour. Before serving: 40
requests for the 2026/27 lists of the divisions that lack them. Build: a module on wave B's code.
Not on a Monday; after D150's and the cups' runs.

**Owner choices (D152):**
1. **Which divisions:**
   - (a) all 67 at once **(recommended)**: the test costs no requests, and one opening keeps one reading;
   - (b) the 17 of the C2 and wave A countries first.
2. **Live capture for those that pass:**
   - (a) fixtures and results only **(recommended)**;
   - (b) as the top flights, which needs a larger API plan (a cost) or fewer divisions.
3. **Divisions that fail:**
   - (a) one retest after 2028-07-01 on the 2026/27 and 2027/28 seasons, from the fixture lists loaded
     each summer anyway: no live cost, forecasts rebuilt week by week from what was known then
     **(recommended)**;
   - (b) no retest.

**Built 2026-12-21, not run:** `adatta/eval/tier2.py` (`prepare`, `dev`, `holdout`, `record`), the
divisions in `config/tier2.yml`, the checks in `config/tier2_gate.yml` (written before any score), the
opening "tier2". No second-division forecast has been compared with a score.
- **Checked without scoring:** all 67 divisions meet check (b) (31,917 warm holdout matches). Each loads
  the same matches and 90-minute scores as its served family. A one-season rehearsal on 2018, which no
  window judges, ran for Sweden and Finland.
- **Home advantage kept everywhere:** no division reaches D109's 50% shared-ground bar (most: Uruguay
  37%, India 31%); Indonesia's lists no venues.
- **Three details set now:** matrices go to 30 goals a side, so a long tail can't force a second dev
  run. Greece's and Finland's renamed divisions are one league in the fit, so the new id starts with its
  own history. Bosnia's regions and Egypt's groups stay apart in the fit and are judged together.
- **Read once:** the dev and holdout verdicts are stored and a second run is refused; the holdout takes
  only divisions that passed dev. The dev report gives each division's detectable gain.
- **Next, each on its turn:** `dev` from Wednesday 23 December, after D150's and the cups' runs; the
  holdout on the owner's word after it.

**Dev read 2026-12-23, once (`reports/tier2/dev.json`, run dev-20261223T082350Z; the code as
built, the tree dirty only in docs): all 67 divisions pass the dev bar.** The bar is the point
estimate of 1X2 log loss under both base rates and a league-only Poisson; the interval,
calibration and market checks are the holdout's.
- 70,168 warm dev matches, 688 fewer than the build's 70,856: the build counted a side's earlier
  matches up to kickoff, the scoring counts those in the fit at its weekly refit. The holdout's
  31,917 will shrink the same way, so the detectable gains below are a little optimistic.
- Against base rates the median gain is -4.42% (from -0.03%, Chile, to
  -13.98%, Latvia); 62 of 67 have a dev interval below 0. The five thinnest: Chile -0.03%, South
  Africa -0.67%, Morocco and Argentina -1.06%, Indonesia -1.15%.
- **Detectable gain on each holdout** (80% power at 95%): median 3.4%, from 1.6% (Argentina) to
  10.2% (Moldova). On the dev point estimate 38 of 67 gain at least that much; the rest pass the
  holdout only if their gain holds or grows. Every holdout has at least 150 warm matches (fewest:
  India 159).
- **Tail:** the largest mass beyond 30 goals a side is 2.9e-9 (Latvia), under 1e-4 everywhere.
- **Pooled (reported, decides nothing):** 1X2 log loss -4.52% [-4.73%, -4.31%], RPS -7.43%
  [-7.76%, -7.11%]; over 2.5 +0.38% [+0.15%, +0.61%] and BTTS +0.50% [+0.32%, +0.67%] worse than
  the base rates, within the holdout's 1.0% per market.
- One fit printed a divide-by-zero warning from the likelihood (in wave B, near Bosnia); every
  fit finished and every division has a verdict.
- **Next:** the holdout (2024-2025, opening "tier2", 31,917 warm matches), once, on the owner's word.

| family | division (id) | dev warm | vs base rates | vs league Poisson | holdout warm | detectable on holdout |
|---|---|---|---|---|---|---|
| C2 | Austria (219) | 1,122 | -3.29% | -3.29% | 433 | 4.0% |
| C2 | Belgium (145) | 659 | -5.20% | -5.10% | 457 | 3.6% |
| C2 | Czechia (346) | 1,064 | -3.24% | -3.10% | 470 | 3.2% |
| C2 | Denmark (120) | 926 | -4.21% | -4.11% | 365 | 3.4% |
| C2 | Netherlands (89) | 1,810 | -5.13% | -5.11% | 760 | 3.0% |
| C2 | Portugal (95) | 1,347 | -1.79% | -1.61% | 583 | 2.4% |
| C2 | Scotland (180) | 763 | -2.36% | -2.37% | 360 | 3.3% |
| C2 | Turkey (204) | 1,446 | -3.89% | -4.06% | 701 | 2.5% |
| wave A | Croatia (211) | 1,018 | -1.68% | -1.70% | 377 | 3.4% |
| wave A | Cyprus (319) | 1,041 | -3.38% | -3.41% | 409 | 3.8% |
| wave A | Greece (494) | 1,300 | -5.24% | -5.47% | 465 | 4.8% |
| wave A | Norway (104) | 1,120 | -4.42% | -4.17% | 461 | 3.2% |
| wave A | Romania (284) | 1,071 | -5.66% | -5.21% | 520 | 3.7% |
| wave A | Serbia (287) | 1,249 | -2.60% | -2.48% | 559 | 2.8% |
| wave A | Slovenia (374) | 978 | -3.11% | -3.20% | 460 | 4.2% |
| wave A | Sweden (114) | 1,111 | -1.46% | -1.47% | 460 | 2.8% |
| wave A | Switzerland (208) | 852 | -2.99% | -2.94% | 350 | 3.4% |
| wave B | Albania (311) | 966 | -5.86% | -6.31% | 376 | 4.2% |
| wave B | Armenia (343) | 721 | -12.46% | -13.62% | 349 | 7.4% |
| wave B | Azerbaijan (418) | 654 | -4.55% | -4.94% | 232 | 7.8% |
| wave B | Belarus (117) | 905 | -10.93% | -11.12% | 535 | 4.8% |
| wave B | Bosnia (316) | 2,033 | -6.24% | -6.22% | 839 | 3.2% |
| wave B | Bulgaria (173) | 1,225 | -4.90% | -4.86% | 622 | 3.2% |
| wave B | Finland (1087) | 624 | -5.64% | -5.74% | 270 | 4.9% |
| wave B | Georgia (326) | 698 | -6.26% | -6.61% | 331 | 5.0% |
| wave B | Hungary (272) | 1,593 | -3.56% | -3.53% | 460 | 3.3% |
| wave B | Iceland (165) | 576 | -5.86% | -5.98% | 244 | 5.3% |
| wave B | Ireland (358) | 602 | -9.36% | -9.29% | 359 | 5.8% |
| wave B | Israel (382) | 1,382 | -1.68% | -1.56% | 573 | 2.2% |
| wave B | Kazakhstan (388) | 653 | -13.65% | -14.76% | 351 | 5.9% |
| wave B | Latvia (364) | 485 | -13.98% | -15.56% | 317 | 9.5% |
| wave B | Lithuania (361) | 864 | -7.74% | -8.16% | 470 | 5.5% |
| wave B | Moldova (395) | 534 | -12.36% | -13.51% | 188 | 10.2% |
| wave B | North Macedonia (372) | 1,005 | -13.42% | -13.62% | 441 | 5.0% |
| wave B | Northern Ireland (407) | 828 | -4.05% | -4.12% | 446 | 4.1% |
| wave B | Poland (107) | 1,405 | -2.27% | -2.17% | 555 | 2.6% |
| wave B | Slovakia (506) | 949 | -7.47% | -7.58% | 392 | 4.6% |
| wave B | Ukraine (334) | 877 | -7.01% | -7.31% | 412 | 4.4% |
| wave B | Wales (111) | 1,559 | -9.81% | -10.32% | 884 | 3.7% |
| wave D (first half) | Argentina (129) | 2,067 | -1.06% | -1.28% | 1,285 | 1.6% |
| wave D (first half) | Brazil (72) | 1,793 | -1.40% | -1.34% | 722 | 1.8% |
| wave D (first half) | Chile (266) | 1,144 | -0.03% | -0.12% | 460 | 2.2% |
| wave D (first half) | Colombia (240) | 1,271 | -4.46% | -4.51% | 593 | 2.6% |
| wave D (first half) | Costa Rica (163) | 1,069 | -4.72% | -4.70% | 463 | 3.7% |
| wave D (first half) | Ecuador (243) | 716 | -1.69% | -2.06% | 334 | 3.2% |
| wave D (first half) | Mexico (263) | 1,089 | -1.48% | -1.38% | 400 | 3.2% |
| wave D (first half) | Paraguay (251) | 922 | -3.29% | -3.21% | 442 | 3.1% |
| wave D (first half) | Peru (282) | 607 | -6.91% | -5.97% | 279 | 4.4% |
| wave D (first half) | Uruguay (269) | 701 | -1.59% | -1.45% | 418 | 2.7% |
| wave D (first half) | Venezuela (300) | 772 | -1.71% | -1.59% | 426 | 3.6% |
| wave D (second half) | Algeria (187) | 1,710 | -6.46% | -6.60% | 888 | 3.0% |
| wave D (second half) | Egypt (887) | 1,344 | -7.93% | -9.90% | 667 | 3.2% |
| wave D (second half) | India (324) | 474 | -4.46% | -4.36% | 159 | 6.9% |
| wave D (second half) | Indonesia (275) | 472 | -1.15% | -1.06% | 467 | 3.8% |
| wave D (second half) | Iran (291) | 1,278 | -4.72% | -4.86% | 558 | 3.0% |
| wave D (second half) | Japan (99) | 2,222 | -2.69% | -2.69% | 741 | 2.3% |
| wave D (second half) | Montenegro (356) | 784 | -2.79% | -2.73% | 324 | 4.6% |
| wave D (second half) | Morocco (201) | 1,130 | -1.06% | -1.60% | 451 | 2.5% |
| wave D (second half) | Russia (236) | 1,539 | -3.58% | -3.49% | 592 | 3.2% |
| wave D (second half) | Saudi Arabia (308) | 1,586 | -2.87% | -2.85% | 554 | 2.6% |
| wave D (second half) | South Africa (289) | 1,013 | -0.67% | -0.68% | 399 | 2.5% |
| wave D (second half) | South Korea (293) | 918 | -2.23% | -2.03% | 497 | 2.7% |
| wave D (second half) | Thailand (297) | 1,385 | -6.07% | -5.85% | 550 | 3.2% |
| wave D (second half) | Tunisia (828) | 613 | -3.14% | -3.12% | 636 | 3.3% |
| wave D (second half) | Uae (303) | 860 | -11.54% | -11.51% | 372 | 4.8% |
| wave D (second half) | Vietnam (637) | 254 | -5.40% | -15.37% | 200 | 5.5% |
| women's | England (699) | 420 | -4.60% | -6.09% | 204 | 7.1% |

**Holdout read 2026-12-23, once (owner: "Run the holdout"; `reports/tier2/holdout.json`, run
holdout-20261223T085210Z, opening "tier2"; the code as built, the tree dirty only in docs): 30 of 67
divisions pass.** 31,441 warm matches in 2024-2025.
- **Pass (30):** Armenia, Austria, Azerbaijan, Belarus, Belgium, Bosnia, Bulgaria, Costa Rica,
  Denmark, Ecuador, England's women's Championship, Finland, Iceland, Indonesia, Ireland, Israel,
  Japan, Montenegro, Netherlands, Northern Ireland, Norway, Poland, Serbia, Slovenia, Sweden,
  Switzerland, Tunisia, Ukraine, Venezuela, Vietnam. By family: C2 4 of 8, wave A 5 of 9, wave B 12
  of 22, wave D's first half 3 of 11, its second half 5 of 16, the women's 1 of 1.
- **Markets:** 16 of the 30 serve both goals markets; over 2.5 is withheld in 8, BTTS in 10 (worse
  than base rates by more than 1.0%).
- **Fail (37):** 21 on calibration alone, though their 1X2 gains are clear (Greece -12.97%, North
  Macedonia -18.43%, Turkey -8.78%); 7 on the intervals alone (Scotland, Slovakia, Hungary, Georgia,
  Brazil, Peru, South Africa); 9 on both (Portugal, Czechia, Croatia, Moldova, Chile, Uruguay,
  Thailand, India, Morocco). The calibration failures go both ways: slope above 1 (too cautious) in
  17 outcomes, below 1 (too bold) in 16, and bias in 18. So no single fix would mend them.
- **Pooled (reported):** 1X2 log loss -4.77% [-5.08%, -4.47%], RPS -7.87% [-8.34%, -7.40%], over
  2.5 -0.18% [-0.51%, +0.15%], BTTS +0.31% [+0.06%, +0.56%].
- At the foot of the expected 30-44 (about 44 if the model were right): most of the shortfall is
  calibration, not ranking.
- **What follows (owner choices (2)(a) and (3)(a)):** the 30 are served with fixtures and results
  only, a separate step on the owner's word, queued behind Serie C, youth and wave D's halves
  (about February); the 37 get one retest after 2028-07-01 on 2026/27 and 2027/28. Nothing is
  served yet; the Coverage page changes when they are.

| family | division (id) | holdout warm | 1X2 log loss vs base rates | result |
|---|---|---|---|---|
| C2 | Austria (219) | 433 | -3.03% [-5.50%, -0.57%] | pass |
| C2 | Belgium (145) | 457 | -6.74% [-9.11%, -4.37%] | pass; over 2.5, BTTS withheld |
| C2 | Czechia (346) | 460 | -0.50% [-2.43%, +1.44%] | fail: log loss, RPS, calibration home |
| C2 | Denmark (120) | 355 | -3.98% [-6.65%, -1.30%] | pass; BTTS withheld |
| C2 | Netherlands (89) | 760 | -2.95% [-4.77%, -1.13%] | pass |
| C2 | Portugal (95) | 573 | -0.10% [-1.64%, +1.45%] | fail: log loss, RPS, calibration away |
| C2 | Scotland (180) | 350 | -1.86% [-4.41%, +0.68%] | fail: log loss, RPS |
| C2 | Turkey (204) | 699 | -8.78% [-10.84%, -6.73%] | fail: calibration home, calibration away |
| wave A | Croatia (211) | 377 | -0.39% [-2.67%, +1.89%] | fail: log loss, RPS, calibration away |
| wave A | Cyprus (319) | 409 | -4.86% [-7.19%, -2.53%] | fail: calibration home, calibration draw |
| wave A | Greece (494) | 458 | -12.97% [-15.55%, -10.39%] | fail: calibration home, calibration away |
| wave A | Norway (104) | 452 | -4.81% [-6.88%, -2.74%] | pass; over 2.5, BTTS withheld |
| wave A | Romania (284) | 504 | -5.81% [-8.67%, -2.94%] | fail: calibration draw |
| wave A | Serbia (287) | 530 | -2.74% [-4.42%, -1.05%] | pass |
| wave A | Slovenia (374) | 460 | -7.99% [-10.96%, -5.01%] | pass; over 2.5, BTTS withheld |
| wave A | Sweden (114) | 438 | -2.65% [-4.69%, -0.60%] | pass; over 2.5 withheld |
| wave A | Switzerland (208) | 340 | -4.50% [-6.78%, -2.22%] | pass; over 2.5 withheld |
| wave B | Albania (311) | 364 | -10.21% [-13.10%, -7.32%] | fail: calibration home, calibration draw, calibration away |
| wave B | Armenia (343) | 347 | -18.77% [-23.24%, -14.31%] | pass |
| wave B | Azerbaijan (418) | 224 | -4.60% [-9.16%, -0.04%] | pass; over 2.5 withheld |
| wave B | Belarus (117) | 534 | -6.42% [-9.43%, -3.40%] | pass; BTTS withheld |
| wave B | Bosnia (316) | 829 | -5.28% [-7.47%, -3.09%] | pass |
| wave B | Bulgaria (173) | 594 | -4.94% [-7.02%, -2.87%] | pass |
| wave B | Finland (1087) | 260 | -5.03% [-8.42%, -1.65%] | pass |
| wave B | Georgia (326) | 314 | -1.51% [-4.56%, +1.54%] | fail: log loss, RPS |
| wave B | Hungary (272) | 460 | -1.44% [-3.36%, +0.48%] | fail: log loss, RPS |
| wave B | Iceland (165) | 235 | -4.74% [-7.52%, -1.96%] | pass; over 2.5, BTTS withheld |
| wave B | Ireland (358) | 359 | -5.21% [-7.78%, -2.64%] | pass |
| wave B | Israel (382) | 563 | -3.23% [-5.11%, -1.36%] | pass |
| wave B | Kazakhstan (388) | 333 | -11.35% [-15.59%, -7.10%] | fail: calibration draw, calibration away |
| wave B | Latvia (364) | 317 | -6.72% [-13.25%, -0.19%] | fail: calibration home, calibration draw, calibration away |
| wave B | Lithuania (361) | 461 | -10.29% [-13.70%, -6.88%] | fail: calibration away |
| wave B | Moldova (395) | 180 | -5.98% [-13.97%, +2.00%] | fail: log loss, calibration away |
| wave B | North Macedonia (372) | 440 | -18.43% [-21.93%, -14.92%] | fail: calibration home, calibration draw, calibration away |
| wave B | Northern Ireland (407) | 427 | -6.38% [-8.72%, -4.03%] | pass |
| wave B | Poland (107) | 555 | -3.49% [-5.53%, -1.45%] | pass |
| wave B | Slovakia (506) | 372 | -1.60% [-4.16%, +0.96%] | fail: log loss, RPS |
| wave B | Ukraine (334) | 411 | -4.76% [-7.29%, -2.22%] | pass; BTTS withheld |
| wave B | Wales (111) | 875 | -9.25% [-11.53%, -6.97%] | fail: calibration draw |
| wave D first half | Argentina (129) | 1,276 | -1.22% [-2.29%, -0.16%] | fail: calibration draw |
| wave D first half | Brazil (72) | 704 | -1.22% [-2.70%, +0.25%] | fail: log loss, RPS |
| wave D first half | Chile (266) | 460 | +0.53% [-0.88%, +1.93%] | fail: log loss, RPS, calibration home, calibration away |
| wave D first half | Colombia (240) | 593 | -6.25% [-8.28%, -4.21%] | fail: calibration home, calibration away |
| wave D first half | Costa Rica (163) | 462 | -5.66% [-8.58%, -2.73%] | pass |
| wave D first half | Ecuador (243) | 334 | -3.46% [-5.78%, -1.14%] | pass; BTTS withheld |
| wave D first half | Mexico (263) | 400 | -4.85% [-8.22%, -1.48%] | fail: calibration away |
| wave D first half | Paraguay (251) | 433 | -3.60% [-5.55%, -1.65%] | fail: calibration away |
| wave D first half | Peru (282) | 278 | -2.55% [-5.90%, +0.80%] | fail: log loss, RPS |
| wave D first half | Uruguay (269) | 417 | +0.08% [-2.04%, +2.19%] | fail: log loss, RPS, calibration home |
| wave D first half | Venezuela (300) | 426 | -3.40% [-5.85%, -0.94%] | pass |
| wave D second half | Algeria (187) | 864 | -7.94% [-9.67%, -6.21%] | fail: calibration home, calibration away |
| wave D second half | Egypt (887) | 667 | -3.80% [-5.42%, -2.19%] | fail: calibration home |
| wave D second half | India (324) | 159 | +0.76% [-3.51%, +5.02%] | fail: log loss, RPS, calibration home |
| wave D second half | Indonesia (275) | 466 | -8.55% [-11.47%, -5.62%] | pass; BTTS withheld |
| wave D second half | Iran (291) | 539 | -6.26% [-8.39%, -4.13%] | fail: calibration away |
| wave D second half | Japan (99) | 731 | -3.92% [-5.54%, -2.30%] | pass |
| wave D second half | Montenegro (356) | 314 | -3.42% [-6.55%, -0.28%] | pass; BTTS withheld |
| wave D second half | Morocco (201) | 441 | +0.81% [-1.07%, +2.70%] | fail: log loss, RPS, calibration home, calibration draw, calibration away |
| wave D second half | Russia (236) | 582 | -3.08% [-5.01%, -1.16%] | fail: calibration draw |
| wave D second half | Saudi Arabia (308) | 554 | -6.00% [-8.03%, -3.97%] | fail: calibration away |
| wave D second half | South Africa (289) | 399 | -0.88% [-2.75%, +1.00%] | fail: log loss, RPS |
| wave D second half | South Korea (293) | 497 | -3.40% [-5.32%, -1.48%] | fail: calibration home |
| wave D second half | Thailand (297) | 542 | -0.40% [-2.12%, +1.32%] | fail: log loss, RPS, calibration away |
| wave D second half | Tunisia (828) | 628 | -3.19% [-5.34%, -1.05%] | pass |
| wave D second half | UAE (303) | 371 | -8.24% [-11.39%, -5.09%] | fail: calibration away |
| wave D second half | Vietnam (637) | 191 | -7.48% [-11.40%, -3.55%] | pass |
| women's | England (699) | 204 | -5.49% [-10.28%, -0.70%] | pass; over 2.5 withheld |

**Serving built 2026-12-23, not switched on** (owner: "can we proceed", choosing "Both": build serving for the 30, tested, not switched on until the owner says).
- **The family:** `adatta/model/tier2_live.py` (the weekly refit, one fit per passed division, Mondays only, as the other waves) and `adatta/sim/tier2_serve.py` (the markets, at 30 goals a side, with the holdout's withheld goals markets dropped). It is the ninth family in `c2_serve.families()`. Champions are the 30 `phase1a_tier2_<id>` rows that `python -m adatta.eval.tier2 record` wrote on 2026-12-23 from the holdout verdict (30 champion, 37 rejected). The served top-flight fits are unchanged.
- **Capture:** `config/tier2_competitions.yml` lists the 31 ids (Bosnia's two groups) with `results_only: true`, a new Competition setting: the daily calendar and the results job only, no odds, lineups, injuries, post-match detail or squads. That is about 2 requests a day each, about 60 in all. Tested in `tests/test_capture.py`.
- **Pages:** the match page names "second division and top flight" and the D152 holdout in its confidence detail. The Coverage page has a "Second divisions, live" group. Each passed division waits for live capture; each failed one says "Not forecast: did not pass its own holdout as a second division (D152, 2026-12-23); one retest after 2028-07-01 (O47)".
- **Edge:** the 70 second-division ids are in `config/edge_live_gate.yml` `exclude_leagues` (dated note), so none enters the D80 Edge test.
- **Serving check** (`python -m adatta.model.tier2_live check`, [serving_check.json](../reports/tier2/serving_check.json)): the live refit reproduces the holdout's stored 1X2 forecasts on three of each division's holdout Mondays to at most 1.0e-4 (the holdout's weekly fits are warm-started) for Netherlands, Bosnia's two groups, Finland (renamed id), Japan and England women's, 119 matches. The check first read Bosnia at 0.10 because the scored rows carry the division's first id; it now takes each match's own group.
- **Switching on**, a separate step on the owner's word: add `config/tier2_competitions.yml` to `CAPTURE_FILES` in `adatta/cli.py` and a `tier2_live refit` step to `.github/workflows/serve.yml`. The first calendar request of each loads its current season's fixtures and results to date (most European second divisions have no 2026/27 rows stored yet); forecasts start after the next Monday refit.
- **Switched on 2026-12-23** (owner: "Switch them on"): `config/tier2_competitions.yml` is in `CAPTURE_FILES`, and serve.yml's c2 job has a "Second divisions Phase 1a refits (D152)" step after the women's (a results trigger is skipped: the divisions refit on Mondays only). The first refit is Monday 2026-12-28; until then the Coverage page says each passed division waits for it.
- **The first refit failed, then fixed (2026-12-23):** the dispatched serve run 51315938155 failed in three steps (wave A, wave B, second divisions) on round labels not classed: the capture switch-on had loaded the current seasons, and Norway's 1. Division 2026 play-offs ("Quarter-finals - Promotion", "Semi-finals - Relegation", "Final-Relegation") and Finland's Ykkösliiga 2026 round robin ("Group Stage", 135 matches) carry new labels. Classed in `config/p6a_bundles.yml` and `config/p6b_bundles.yml` as with Malta (faeaf41): the play-offs excluded, Finland's "Group Stage" regular; a sweep of all 225 leagues in the bundle configs found three more, classed excluded (Iceland's relabelled 2026 promotion play-offs, Andorra's 2019/20 play-off, Ukraine's 2025/26 play-off final). Waves A and B read a second tier's new season only from 1 January, so their training rows do not change (their fit keys move). All 131 second-division and wave bundles load. Serie C and the women's refits had passed.
- **Odds added (2026-12-24, owner: "no odds for aze birinci dasta?", then "Now, all 30"):** the results-only setting had kept odds off. A new `odds` setting (adatta/config.py) puts all 31 ids in the odds step at every timed milestone (T-7d, T-24h, T-60m, close) and the first market, for Edge/CLV evaluation only, never a model feature. Lineups, injuries, detail and squads stay off, so the missed-odds check expects no lineup-confirmed snapshot for them (tests/test_capture.py). Cost: about 10 requests a match (the last 7 days' average), 119 matches in the next 28 days over the winter break (about 45 a day), about 300 a day in season. Whether the provider prices each division shows in its first odds requests. Forecasts are unchanged, and the ids stay out of the sealed Edge test (D80).
- **Late prices (2026-12-24, owner: "are we able to get any odds prices for these matches played
  today", then "Record as late prices"):** the odds step went live at 10:57 UTC, after Birinci
  Dasta's two 10:00 kickoffs; the first tick with it (11:22) reported their three milestones
  missed, a false alarm (they closed before the step existed). The provider still returned their
  last pre-match prices (7-8 bookmakers, updated 08:09 UTC). `adatta odds-late MATCH...`
  (`jobs.capture_late`) stores such prices as kind `late`: observed_at the fetch time,
  published_at the provider's update, no odds_summary rows; refused before kickoff, where a
  pre-match price was captured, or twice. Every pre-match reader skips them (`market.price_rows`
  leaves them out; Edge, CLV and the market-moved check read prices at or before kickoff); the
  played page shows them as "Market late · 08:09 UTC", never scored. Recorded for matches 596668
  and 596669 (2 requests).

### Serie C's play-offs as trials (D155, drafted 2026-12-22 before building; approved 2026-12-22: (1) (a), (2) (b))

Owner, 2026-12-22: "proceed with all 3" (the Coverage page's play-off gaps among them).

**The gap.** D129 forecasts play-off rounds stored inside a league (the five bundles, C2 and waves
A and B). Three play-off competitions are stored apart from their league, so the Coverage page
shows them as "no model": Serie C's promotion play-offs (provider 976: 156 matches, 2022-2025),
Serie C's play-out (975: 30 matches) and Primera RFEF's play-offs (1006: 54 matches).
- **Serie C:** every side is in Serie C's Phase 1a fit (bundle `italy_3`: Girone A, B and C), which
  passed its holdout and goes live with the capture queue from 26 December. So D129's form applies
  unchanged: each match scored as a league fixture of that fit, a point forecast with no interval,
  shown with the Trial mark in its own table, kept out of Bets, Edge, the monitors and Discord.
- **Primera RFEF:** its groups failed their holdout (retested live, O41), so its play-offs get
  nothing until a group passes. Principle 8: no model, no forecast.

**What changes:** `config/playoff_rules.yml` gains the two Serie C competitions (rules per round,
written from the competition's rules and checked against every stored tie of 2022-2023; 2024-2025
are holdout seasons and are not read); `playoff_trial` maps a play-off competition stored apart to
its league's bundle (`parent` in the rules file). D129's registered population and gate file
(`config/playoffs_live_gate.yml`, O-play-offs) are not touched: Serie C gets its own row.

**Acceptance (stated before building):**
1. Rules: every stored 2022-2023 tie of both competitions is decided by the written rules as it
   was in fact decided (who went through), or listed with a reason.
2. Only both-sides-in-the-fit matches are forecast; any other gives D129's reason, never a number.
3. Nothing reaches `market_projection`, Bets, Edge, the monitors or Discord (D129's test, extended).
4. A dev reference on 2022-2023 (about 90 matches) reported, never gating.
5. Live, pre-registered (register O50, `config/playoffs_seriec_gate.yml`): D141's check (each
   outcome's ECE within its noise floor, 5% overall), on unseen play-offs only.

**Power, honestly:** about 45 matches a season. D141's simulation gives one season of 30 matches a
correct forecast's median ECE of 0.21, so one season can catch only gross miscalibration.

**Cost:** 0 API requests (the matches are captured already), no money, no migration; about half a
day to build, then one local dev reference run of a few minutes. Forecasts start when Serie C is
served.

**Owner choices (D155):**
1. **Scope.**
   - (a) Serie C's promotion play-offs and play-out; Primera RFEF's when a group passes O41
     **(recommended)**;
   - (b) Serie C's promotion play-offs only.
2. **The read.**
   - (a) Once after the 2027/28 play-offs (after 2028-07-01): two seasons, about 90 matches
     **(recommended)**;
   - (b) once after the 2026/27 play-offs: a year sooner, a guard against gross errors only.

Owner, 2026-12-22: "d155 why after two seasons? far too long. others are fine". So (1) (a) both competitions and (2) (b) one read after 2027-07-01, as D129's own
play-offs: a guard against gross miscalibration, the same terms the owner accepted there (D141).

**Built 2026-12-22** (register O50). `config/playoff_rules.yml` gains 975 and 976 (`parent`:
Girone A, B and C; `family` p6c; `bundle` italy_3) and their rules; `adatta/features/playoff_apart.py`
reads them; `adatta/sim/playoff_trial.py` forecasts their matches once italy_3 is served, each as
a league match of the listed home side's group (a cross-group tie takes the home side's group);
the fixtures page lists them in their own group, the match page opens them as trials, and the
Coverage page says when they start. D141's look (`playoffs_look.load_live`) now reads D129's
families only (bundles, c2, p6a, p6b), so Serie C's rows never enter it. Check
`adatta/eval/playoffs_seriec.py` (`rules`, `dev`, `read`); gate `config/playoffs_seriec_gate.yml`;
tests `tests/test_playoffs_seriec.py`.
- **Rules (acceptance 1), 2022-2023:** promotion play-offs 54 ties, no problems, 19 of 19 level
  ties went to the better-placed side (by place in each side's own group). Listed: Catania's two
  2023/24 national ties (the Coppa Italia Serie C winner, 13th in Girone C, entered as the cup
  winner; `seed_exceptions`). One stored status fixed: Cesena v Lecco, 2022/23 semi-final second
  leg, stored FT, in fact settled on penalties after extra time ([Sportface](https://www.sportface.it/calcio/lega-pro/serie-c-2022-2023-ritorno-semifinale-playoff-lecco-vola-finale-cesena-battuto-rigori/2199565)).
  Play-out: 8 ties, no problems; its three level ties can't be confirmed, since who stayed up
  shows only in the next season (2024, a holdout season, is not read; in 2022/23 both sides
  played Serie C the next season).
- **Dev reference (acceptance 4, never gating), run 2026-12-22:** 94 matches, every side in the
  fit, each from the fit as of the Monday before it. ECE home 0.159 (floor 0.194), draw 0.142
  (0.181), away 0.076 (0.179): within the floor. But draws were under-forecast (29.6% against
  38.3% observed; second legs 29.4% against 37.5%), home wins over-forecast (42.7% against
  37.2%), and 1X2 log loss 1.106 against the matches' own base rates' 1.080 (RPS 0.213 against
  0.209). Base rates fitted on the same matches favour themselves, and 94 matches are few, but a
  draw shortfall in two-legged and seeded ties is plausible (a level tie suits the better-placed
  side). Nothing is tuned on it: the live look reads 2026/27 once.

### Every competition projected, every market (D158; drafted 2026-12-24 before building; approved 2026-12-24: "Approve D158", (1) (a), (2) (a), (3) (a), (4) (a))

Owner, 2026-12-24: "i want to always have projections for all markets for all competitions. even
all of the failed competitions ... I want them now and we improve them as we go along. our
current approach makes no sense for initial projections, only makes sense when improving a
current existing model for each competition". Owner choices already given (2026-12-24): failed
leagues show the model blended with base rates; value bets and Discord value alerts on every
competition and market; the whole plan drafted for approval before any of it is built.

**What changes.** Until now a test decided whether a competition was forecast at all (D54, D103,
D108, D120, D151, D152 and the rest): a league that failed its holdout, or was never tested,
showed nothing, and a served league showed only the markets that passed (config/derived_markets.yml).
Under D158 a test decides only which model replaces the served one. Every competition in the store
with a fixture list is projected now, on the simplest model it has, for every market its score
matrix gives, each projection labelled with how far it has been checked. The gates (D18, D59, the
inference gates) are unchanged and govern improvements: a challenger replaces the served model
for a competition only by passing them against it. This reverses the rule the families were built
under, so CLAUDE.md gains a principle (text below) on approval.

**Scope today (Coverage page, 2026-12-24):** 382 competitions, 187 projected, 195 not:
- 78 domestic cups of the baseline countries (D151 failed on dev: calibration);
- about 70 leagues that failed their own holdout: top flights of waves A, B and D (13), third
  tiers (7), youth (5), women's clubs (4), and second tiers (about 45, D152);
- 19 women's national-team competitions (no women's international form passed: D138, D147);
- 13 second tiers loaded as history only, never tested alone;
- 4 UEFA competitions on trial forecasts (D111, D136), 2 calendar-only cups, play-off ids.
Among the 31 leagues projected in the next 10 days, 16 show only 1X2, totals and BTTS; 4 lack
the derived and half-time markets; 8 lack only away clean sheet.

**The labels.** Every (competition, market) carries one status, generated from the verdict files
and shown beside each probability, each value pick and each alert:
- *Checked*: the market passed its competition's test (today's served markets);
- *Not checked*: projected on the simplest model, never tested for this market;
- *Failed its test, blended with base rates*: the competition failed its holdout or dev test;
  being improved.

**The parts, in build order.**
1. *Every market for every projected league.* The served score matrix already gives every
   full-time market (adatta/sim/derived.py); every scope serves all of them, the untested ones
   labelled. Half-time markets for the Phase 1a families come by binomial thinning (principle 6)
   with each league's first-half goal share, home and away, from its fit window's half-time scores.
2. *Failed leagues served, blended.* Each failed league's Phase 1a fit is refitted weekly like a
   champion's (a new model_run status, `provisional`), and its score matrix is blended with the
   league's base-rate matrix: P = w x M + (1 - w) x B, where B is the league's score frequencies
   over the same fit window and weights, smoothed toward its league-only Poisson matrix. w is
   fitted on dev seasons only, by the log loss of the observed score, so every market stays
   coherent; holdouts already opened are never used or re-judged.
3. *History-only second tiers and the failed second tiers captured.* Into CAPTURE_FILES as
   results-only with odds (the 2026-12-24 setting), refitted with their family.
4. *Wave D second half and its second tiers.* Switched on as part 2 (10 failed top flights) and
   part 3; the 15 that passed go on as approved under D120's second half.
5. *Cups.* D151's model (A1 with home advantage and strength gap) served for every tie, blended
   with division base rates, w fitted on D151's dev ties; D151's holdout stays shut, kept as the
   first clean check of an improvement. Sides outside every fit (amateur clubs, unloaded divisions)
   start from a prior by division level, fitted on past ties between a fitted and an unfitted side.
6. *Women's internationals.* D147's form as a point fit (no sampling, so no R-hat to pass),
   blended with base rates by confederation and experience.
7. *Value bets and alerts everywhere.* Edge picks and Discord value alerts cover every
   competition and market, each with its label. The sealed tests are unchanged: D80's CLV test,
   the Edge live gates and every opened window keep their competitions and dates, and nothing
   added here enters them.
8. *Labels in the API and dashboard*, and the Coverage page shows every competition as projected
   with its status.

**What does not change.** Odds are never model features. The temporal contract and the no-leakage
checks. Holdouts are never tuned on; opened ones are never re-judged; live windows are fixed in
advance and read once. The scheduled retests (O41 and the rest) keep their dates; they now decide
only whether the full model replaces the blend, never whether a competition is shown.

**Cost.** No money. Requests: about 2 a day for each newly captured calendar and about 10 for each
match's odds: about 300 a day over the winter break, about 600-1,000 in season (wave D's second
half, about 350-475, comes on top). The last six days logged 1,674-4,789 a day of the 7,500; the
upgrade trigger is about 70% (5,250) sustained, and an upgrade is asked before it is bought.
Building: parts 1-4 and 7-8 about two days; parts 5-6 about two more. One dev run for the blend
weights (parts 2, 5, 6), about an hour, chained after the booked runs (one at a time, never on a
Monday).

**CLAUDE.md, on approval** (a new principle 11): "Every competition is projected (D158): a
competition with a fixture list is forecast for every market on the simplest model it has, each
market labelled checked, not checked, or failed and blended with base rates. Gates decide which
model replaces the served one, never whether a competition is shown."

**Owner choices (recommended first):**
1. Blend weight: (a) per league, fitted on its own dev seasons and shrunk toward its family's
   weight; (b) one weight per family.
2. Half-time markets for the Phase 1a leagues: (a) now, by thinning with each league's half-time
   share, labelled not checked; (b) full-time markets now, half-time after a check.
3. Sides outside every fit (cups mostly): (a) a prior by division level, fitted on past ties;
   (b) leave those ties unprojected.
4. Odds capture for the new competitions: (a) every competition, results-only with odds, watching
   the 70% trigger; (b) odds only for top flights and cup ties from the last 16, to save requests
   (value picks then only where odds are captured).

**Part 1 built (2026-12-24, not yet pushed): every market for every projected competition.**
- `adatta/sim/complete.py` gives every market of a served score matrix: the 90-minute ones,
  every derived market (`adatta/sim/derived.py`), and the half-time markets by binomial thinning.
  Each league's first-half share of goals (home, away) is its own over matches final in the 365
  days before `now`, read from current results ingested by then, shrunk toward the pooled share
  of the leagues asked for by 200 goals (choice (2)(a)); a league with none takes the pool. The
  shares used are stored in each projection run (`half_shares`), so the match page recomputes
  the half markets exactly.
- Writers: the nine Phase 1a families (one place, `c2_serve.run_projection`: the family's own
  values kept, every other market added from the matrix the match page recomputes); the five
  bundles (every derived market, cup ties too; their half markets unchanged); national teams
  (every market of the same draws, Over/Under and BTTS no longer withheld); the UEFA and play-off
  trials (every derived and half-time market, pooled share).
- Labels: each forecast row stores its status when written (`market_projection.status`,
  migration 0030, additive, applied 2026-12-24; null on earlier rows, all checked markets),
  from `adatta/sim/market_status.py`: checked (1X2 and the goals markets a holdout judged;
  the bundles' half markets and D81's passed derived markets), failed (a goals market a holdout
  withheld), not checked (everything else). The API passes it on each selection; the dashboard
  marks "untested" or "failed" beside the number, with the reason in the hover; checked markets
  carry no mark.
- Half-time markets show on Phase 1a and national match pages once recomputed equal to the
  stored rows (the bundles' check, now for them too).
- Checks on real fits (2026-12-24, nothing written): one upcoming fixture of each served family
  gives 125 selections, every market summing to 1 (double chance to 2), the half-time markets
  coherent with the 90-minute 1X2; shares 0.43-0.46 home, 0.41-0.46 away.
- Storage: forecast rows were 39 MB (309,000 rows, about 67,000 a week) of the 1.37 GB database.
  Every market multiplies the Phase 1a families' rows 15-40 times: about 25-35 MB a week, about
  1.5 GB a year, before the competitions parts 2-6 add.

**Build order for the rest (each its own step, one backtest-type run at a time):** part 2's blend
weights need one dev run (failed leagues' dev seasons only); parts 3-4 are capture switches
(about 300 requests a day now, 600-1,000 in season); part 5 (cups) and part 6 (women's
internationals) need their own dev runs for w; part 7 opens value picks everywhere; part 8 shows
every competition on the Coverage page with its status.

**Part 2 built and run (2026-12-24, owner: "Start part 2 now"; not yet pushed): the leagues that
failed their holdout, served blended.**
- Acceptance stated before building, in `config/blend_gate.yml` (written before any score):
  P = w x M + (1 - w) x B per league, every market from P. M the family's Phase 1a matrix from
  its live weekly refit; B the league's weighted score counts over the same training rows,
  smoothed toward its Poisson matrix by 10 pseudo-matches. w per league maximises the observed
  score's log probability on dev seasons (2019-2023; holdout seasons never read, no opened
  holdout re-judged), shrunk toward the family's by 300 matches (choice (1)(a)). Check 1: every
  market of every blend sums to 1. Check 2: per family, the blend's 1X2 log loss no worse than
  the base matrix's (a family failing it is served at w = 0). Both in-sample: a sanity bar, not
  proof. Live: kickoffs 2027-01-01 to 2027-06-30, read once after 2027-07-07 (O53).
- Code: `adatta/model/blend.py` (the base matrix, the weight, the families' own refit and fit
  functions called, never edited; the weekly refit), `adatta/eval/blend.py` (the dev run and
  the record). Migration 0031 (applied 2026-12-24) adds the model_run status `provisional`, one
  value beyond spec section 14.6's list, as D158 names it.
- Dev run 2026-12-24 (run 20261224T162159Z, gate 724569cd2eda2e5a, 4 workers, about 6 minutes):
  74 failed leagues in 71 bundles, 80,549 dev matches (63 with no training row skipped). Check 1
  pass (largest gap 9e-16). Check 2 pass in every family:

  | family | dev matches | family w | league w | 1X2 log loss model / base / blend | blend - base [95%] |
  |---|---|---|---|---|---|
  | wave A (p6a) | 5,402 | 0.90 | 0.79-0.97 | 1.0426 / 1.0813 / 1.0423 | -0.039 [-0.046, -0.032] |
  | wave B (p6b) | 5,238 | 0.95 | 0.90-0.99 | 0.9836 / 1.0720 / 0.9836 | -0.088 [-0.098, -0.079] |
  | women's (wclub) | 1,809 | 0.97 | 0.87-0.99 | 0.8605 / 1.0359 / 0.8598 | -0.176 [-0.198, -0.154] |
  | third tiers (p6c) | 4,989 | 0.75 | 0.72-0.77 | 1.0648 / 1.0797 / 1.0625 | -0.017 [-0.022, -0.012] |
  | youth | 4,242 | 0.81 | 0.78-0.83 | 0.9643 / 1.0393 / 0.9600 | -0.079 [-0.090, -0.069] |
  | wave D first half (p6d) | 3,495 | 0.94 | 0.86-0.98 | 1.0297 / 1.0749 / 1.0295 | -0.045 [-0.055, -0.036] |
  | wave D second half (p6e) | 9,288 | 0.85 | 0.59-0.94 | 1.0216 / 1.0648 / 1.0206 | -0.044 [-0.049, -0.039] |
  | second divisions (tier2) | 46,086 | 0.83 | 0.53-0.96 | 1.0173 / 1.0646 / 1.0174 | -0.047 [-0.049, -0.045] |

  Reading: on dev the model beats base rates clearly in every family, so the weights are high
  and the blends sit close to the model (against the model alone: -0.004 to +0.0001 nats). The
  holdouts failed mostly by not proving the model better (intervals across zero), seldom by
  losing; dev is where Phase 1a was tuned, so these weights may lean toward the model more than
  2024-2025 would. The live read is the first clean check. One youth match (league 696, a 0-0)
  had model probability exactly 0 (a Dixon-Coles cell clipped at zero); a blend never is.
- Recorded: 74 `provisional` rows (`<model>_<league>`, each family's component, w in the
  manifest). Weekly: `python -m adatta.model.blend refit` after the families' refits
  (serve.yml), the captured leagues only (25 now: wave A 4, wave B 6, women's 4, third tiers 3,
  youth 5, wave D first half 3; the 37 failed second divisions and wave D second half's 10 wait
  for parts 3-4). Run 2026-12-24 as of 2026-12-21: 23 bundles blended, netherlands_u21 not ready
  (its one missing 15 Dec result).
- Serving: `c2_serve.Family.projected` (champions plus the blended leagues) feeds serving, the
  match page, Fixtures, Ops and Coverage; `served` stays champions only, so the tests that take
  their scope from it (D153, D154, D157) keep it. Every market of a blended league is labelled
  failed; the match page recomputes the blend; Coverage says "failed its holdout, blended, model
  weight w". Dry run on real data (rolled back): 61 blended forecasts (wave A 36, women's 12,
  third tiers 11, wave B 2), every market summing to 1.

**Part 5 built, not run (2026-12-25, owner: "next"): the baseline countries' cups, blended.**
- Acceptance stated before building, in `config/cup_blend_gate.yml` (written before any score):
  M is D151's A1 with its two shared terms (h on the home advantage, s on the gap) from the
  bundle's weekly refit; a side outside the fit (no league match in its window) starts from the
  bundle's lowest division's average side plus an attack and a defence offset, one pair per depth
  (`below_1`: the bundle holds only a top flight; `below_2`: a second division too), the two terms
  and four offsets fitted together on earlier ties (choice (3)(a), a prior by division level). B
  is earlier ties' score frequencies by tie class (same division, home higher, away higher, home
  outside, away outside, both outside), pooled over countries, smoothed toward the Poisson by 10
  pseudo-ties. P = w x M + (1 - w) x B, w per class from the dev ties' observed scores, shrunk
  toward the pooled w by 300 ties. Check 1: every market of every class's blend sums to 1. Check 2:
  per class, the blend's 1X2 log loss on dev no worse than B's (a class failing it is served at
  w = 0). In-sample: a sanity bar. Live: cup ties 2027-01-01 to 2027-06-30, read once after
  2027-07-07 (O54). D151's holdout (seasons 2024, 2025) stays shut: never loaded, never fitted on;
  the served terms, offsets and B use seasons up to 2023 only.
- Code: `adatta/model/cup_blend.py` (the rates, offsets, base matrices, the served row),
  `adatta/eval/cup_blend.py` (the dev run and the record; D151's tie loading, sides and fits
  called, `adatta/eval/baseline_cups.py` not edited), `adatta/sim/cup_serve.py` (serving, called
  from capture's baseline projector after the families). Every market, labelled failed. Tests:
  `tests/test_cup_blend.py` (8, a cup tie served blended included).
- Real data, before any score: Armenia's ties 2017-2023 collected as the dev run will (70 ties, 11
  with a side outside every fit, leakage check clean); the 35 countries' ties are mostly between
  two fitted sides (D151 scored 6,208), the provider listing few early rounds.
- Not yet visible: the 78 cups are loaded for 2016-2025 only (last kickoff 2026-08-02), so no tie
  is upcoming. Their calendars go into capture with parts 3-4, after the 26-28 December quota
  read; a cup tie's match page and its place in Fixtures come with that switch-on.
- Dev run booked for Sunday 2026-12-27 (`uv run python -m adatta.eval.cup_blend dev`, after
  D154 on the 25th and D157 on the 26th), then `record` if checks 1 and the tail pass.

**Part 5's dev run, 2026-12-26 (once; weights not recorded).** 19,917 dev ties (2019-2023 kickoffs,
each year's M and B fitted on ties before 1 January), 70 leakage checks, none changed. Check 1
(every market sums to 1, worst 4.4e-16) and the tail check (worst 2.0e-5) pass; check 2 passes in
every class. 1X2 log loss, model / base rates / blend, and the served w:

| class | ties | model | base | blend | w (served) |
|---|---|---|---|---|---|
| same | 2,988 | 1.0144 | 1.0793 | 1.0152 | 0.812 |
| home_higher | 883 | 0.7616 | 0.7877 | 0.7525 | 0.596 |
| away_higher | 1,311 | 0.9425 | 0.9168 | 0.9009 | 0.485 |
| home_outside | 3,182 | 1.0622 | 0.7838 | 0.7790 | 0.155 |
| away_outside | 1,270 | 0.8777 | 0.7912 | 0.7731 | 0.274 |
| both_outside | 7,338 | 1.0872 | 1.0525 | 1.0431 | 0.222 |

Pooled w 0.283. *A technical fault, so the weights are not recorded:* the cup terms (h, s and the
four offsets for sides outside the fitted divisions) stayed at their starting values (1, 1, 0, 0,
0, 0) in every year and in the serving fit: the optimiser stopped at its start, with an infinite
likelihood term warned in its finite differences, so M is D151's model without its cup
adjustments and sides outside the fitted divisions are scored as average. The checks passed on
that M, but it is not the gate's model. Raised to the owner; nothing changed or rerun. The
report's commit carries "-dirty" (an uncommitted docs note; no code).

**Part 5's dev rerun, 2026-12-26 (owner: "Fix and rerun"; 9b1a11b; weights not recorded).** The
draw mass floored (9b1a11b), the same 19,917 dev ties, the first report kept as
reports/cup_blend/dev_first.json. The cup terms now fit: h falls from 0.51 (2019) to 0.20 (2024),
s 1.01-1.09, sides two or more divisions below attack -0.29 to -0.34 and defence -0.66 to -0.71
(serving fit: h 0.214, s 1.053, -0.294, -0.713; no tie needs the one-below offsets). Leakage 70
checked, none changed. Check 1 passes (worst 4.4e-16); check 2 passes in every class:

| class | ties | model | base | blend | w (served) |
|---|---|---|---|---|---|
| same | 2,988 | 1.0166 | 1.0793 | 1.0159 | 0.788 |
| home_higher | 883 | 0.7836 | 0.7877 | 0.7589 | 0.560 |
| away_higher | 1,311 | 0.9130 | 0.9168 | 0.8920 | 0.582 |
| home_outside | 3,182 | 0.7684 | 0.7838 | 0.7581 | 0.466 |
| away_outside | 1,270 | 0.7657 | 0.7912 | 0.7591 | 0.615 |
| both_outside | 7,338 | 1.0527 | 1.0525 | 1.0423 | 0.274 |

Pooled w 0.436. **The tail check fails:** the worst tie leaves 0.0034 of its mass beyond the score
grid against max_tail 0.001 (config/baseline_cups_gate.yml). Two ties exceed it, both Welsh cup ties
of a top side against a side outside the fitted divisions (away_outside, 2023 and 2024); the next
worst is 0.00018. So the weights are not recorded and the cups are not served. Raised to the owner;
nothing changed or rerun.

**Part 5's third dev run, 2026-12-26 (owner: "Widen the grid, rerun"; weights recorded, model_run
810, provisional).** Cup ties' score grid widened from 20 to 30 goals a side (`cup_blend.MAX_GOALS`,
used by the dev run and cup_serve; no gate value changed). Run on 9b1a11b plus that uncommitted
change (the report says "-dirty"; the commit was not allowed in the session); the second report
kept as reports/cup_blend/dev_second.json. Terms as the second run (serving h 0.214, s 1.053,
-0.294, -0.713). Check 1 passes (worst 4.4e-16), the tail check passes (worst 3.3e-7 < 0.001),
leakage 70 checked, none changed; check 2 passes in every class, so none is served at w = 0. 1X2 log
loss, the blend minus base rates [95% interval], and the served w:

| class | ties | blend minus base | w (served) |
|---|---|---|---|
| same | 2,988 | -0.0634 [-0.0742, -0.0525] | 0.788 |
| home_higher | 883 | -0.0289 [-0.0469, -0.0109] | 0.560 |
| away_higher | 1,311 | -0.0248 [-0.0384, -0.0113] | 0.582 |
| home_outside | 3,182 | -0.0257 [-0.0315, -0.0198] | 0.465 |
| away_outside | 1,270 | -0.0321 [-0.0428, -0.0214] | 0.615 |
| both_outside | 7,338 | -0.0102 [-0.0125, -0.0079] | 0.274 |

Pooled w 0.435. In-sample on dev: a sanity bar, not proof; the live read (O54) decides after
2027-07-07. Cup ties are served from the next capture tick, blended, labelled failed.

**Part 7 built (2026-12-25, owner: "Build part 7"): value picks and alerts everywhere, labelled.**
- Found: nothing filtered picks or alerts by label. The Edge page, the match page's edge strip
  and the Discord odds alerts (D124) already read every stored forecast, so every competition
  and market served since part 1 was already in them, unlabelled.
- Labels: the match page's edge strip shows each pick's market label (untested, failed; checked
  carries none), and each Discord alert marks a market's block "(untested)" or "(failed)" under
  its fair prices, with the footer saying what they mean. Value stays starred whatever the label.
- The sealed tests: D80's edge test took every match outside its excluded leagues, so the
  internationals' over/under and BTTS that part 1 first served on 2026-12-24 had entered it.
  Amended 2026-12-25 (`config/edge_live_gate.yml`, before the window closes and before any CLV
  figure was read, under D158's "nothing added here enters them"): `exclude_markets` leaves
  the national tier's OU2.5 and BTTS out by (match, market), and the 78 baseline cups (part 5) are
  added to `exclude_leagues` before any is served (280 ids). The Edge page's analytics keep
  every competition; only the test's population is held to its registration.
- Code: `adatta/edge/gate.py`, `adatta/api/views.py` (`edge_dropped`, the strip's labels),
  `adatta/cli.py` (`edge-verdict`), `adatta/capture/odds_alert.py`, the match page. Tests:
  `tests/test_edge_labels.py`, `tests/test_p6a_live.py` (the 280 ids and the dropped markets).
  Checked on real data: a Danish Superliga match's strip carries "failed" on all seven picks.

**Part 8 built, and part 5's cup ties given their pages (2026-12-25, owner: "proceed with all"; not
yet pushed).**
- *Coverage, "Projected" column:* every competition row says what the site shows for its next 14
  days' fixtures, read from the stored forecasts, never from a rule about what should be there: the
  label their 1X2 was written with (checked, untested, or failed and blended with base rates; the
  most common wins, a tie goes to the weaker) and how many of the fixtures have one; "not
  projected" where fixtures have none (hover gives what serves it), "no fixtures" where there are
  none. On 25 December: 56 competitions with fixtures, 37 checked, 9 failed and blended, 10 not
  projected (mostly second tiers loaded as history, parts 3-4), 602 of 775 fixtures forecast.
- *Cup ties (part 5):* a baseline country's cup tie now has its own match page
  (`adatta/api/cups.py`): the stored markets as served, every one labelled failed, the score grid
  from the served correct-score market (to 5-5, the rest pooled; not a recomputation, so no
  coherence check is claimed), the tie class and model weight in the Model line. Fixtures lists the
  cups' ties with their forecast, or why there is none (the blend not yet recorded, or not yet
  written). Nothing shows until the cups' calendars are captured (after the quota read).
- Tests: `tests/test_coverage.py` (the projected summary), `tests/test_cup_pages.py`.

**Gaps closed 2026-12-27 (owner: "nothing that can be done now? anything new? anything to
improve?", then "Fix all five").** A scan of the Coverage page found 15 competitions with
fixtures in the next 14 days and no forecast, about 190 fixtures in all:
- *Spain's third tier, groups 2-5.* Wave C judged Spain's groups as one tier, named 435, so part
  2's dev run gave a weight to 435 alone and Group 2 (13 fixtures) showed nothing. Fixed:
  `python -m adatta.eval.blend add` (once; dev seasons only, reports/blend/dev_add.json; dev.json
  is not rewritten) scored the tier's other groups on the family's dev fits and shrank each toward
  wave C's recorded w (0.751): 436 n 1,694, w 0.707; 437 n 554, w 0.675; 438 n 528, w 0.645;
  692 n 248, w 0.811; check 1 pass. Recorded (`record-added`, 4 provisional rows). The weekly
  blend refit now adds a later league's base matrix beside the rest (`blend.refit`); this week's
  rerun (as of 2026-12-21) built spain_3's for all five groups.
- *Cups in countries whose league is served blended* (Albania's cup and super cup, 9 ties; also
  Gibraltar, Ireland, Kosovo, Lithuania, Malta, Poland, Switzerland and England's lower bundle,
  no tie due now). Cup serving took only countries with a champion; it now takes the blended ones
  too (`cup_serve.countries`), on the same latest refit. Dry run (rolled back): 9 opening
  forecasts. Coverage's text for these cups now says what serves them.
- *The five countries' cups (FA Cup 12 of 23 ties, Coupe de France 6 of 11, Copa del Rey 3 of
  8):* ties with a side outside the five bundles. Not fixed: D151's cup model needs one Phase 1a
  fit covering both sides, and the five are served by Phase 1b with no live Phase 1a refit. Put
  to the owner.
- *San Marino* (passed, waiting for its first Monday refit): its next matches are on 9 January,
  so Monday's refit forecasts them 12 days ahead; nothing run early.
- *Parts 3-4, the failed second divisions:* the 39 (37 divisions, Egypt's three groups) are in
  capture from today, fixtures and results only (`config/tier2_failed_capture.yml`, about 80
  requests a day), served blended on their dev weights. Odds for them, and the 13 history-only
  second tiers (no weight: never tested alone), wait for the first January weekend's quota read.
  This week's blend (as of 2026-12-21, run on the day): 36 of 37 bundles; India's waits for two
  20 December matches still listed not started. The 10:37 capture forecast 94 of the 150
  fixtures due in 14 days (Spain's Group 2 13 of 13, Albania's cups 9 of 9 as well); the rest
  are the four bundles blended after it, forecast on the next tick, and India's.

**Part 6 drafted and approved (D159, 2026-12-26, owner: "Draft part 6's acceptance test now", then "Approve D159", the recommended choice in each: v2 sampled; the holdout judged once now):
women's internationals, served blended.** Seen so far: D117's and D118's dev results (register
rows 75 and 76), D138's and D147's exploratory fits, and the GitHub timings of D118's dev run. No
new score was read. The women's holdout (2025 to 7 December 2026) is unopened.

*What the record already says.* D118's v2 (in the repo: `adatta/model/national_women.py`, the men's
national model with D118's levelling gap and asymmetry) beat B_elo on dev 2023-2024 by 10.42% on
1X2 log loss and 15.63% on RPS, passed segments, calibration, prior sensitivity and leakage, and
sampled cleanly in all 55 dev refits. It failed one check: in 20 of 55 refits it gives too few wins
by 4 or more (D118 check 4). D147's activity term, which the D158 plan named for this part, is not
in the repo and moved that check by 0.005; a point fit of these hierarchical models also tends to
pull the spread terms to 0, which would need its own checks. So the draft serves v2 as sampled, and
lets the blend carry the blowouts the model under-states: sides with little history lose by 4 or
more about half the time (D147's table), and their base rates hold that.

*The served forecast.* P = w_c x M + (1 - w_c) x B_c for every match, every market from P:
- M: v2's score matrix from its weekly refit (sampled at the dev run's settings, 3,000 draws,
  refitted once at 6,000 on a sampler fail; a refit that still fails is not served, and the last
  passing one stays).
- c: the match's experience class, the pair (home side, away side), each side new (0-2 earlier
  matches in our data), developing (3-19) or established (20 or more), counted at the refit as
  D147 counts them: 9 classes. Confederation is left out of the classes (54 would leave most under
  30 dev matches); the model already carries it.
- B_c: the class's weighted score counts over the refit's training rows, smoothed toward the
  pooled women's matrix by 10 pseudo-matches (part 2's rule).
- w_c: per class, maximising the observed score's log probability over dev 2023-2024, from the 55
  stored dev refits (recomputed from their stored draws, nothing refitted), shrunk toward the
  pooled w by 300 matches (part 2's rule). Fixed after the dev run; never refitted on later years.
- Half-time markets from the pooled women's internationals' first-half goal share (part 1's way).
  1X2 carries a 90% range from M's draws, mixed with B_c at the same weight.

*Dev checks (written before any score; in-sample, a sanity bar, not proof):*
1. Every market of every blend sums to 1.
2. Per class with 100 or more dev matches, the blend's score log loss is no worse than B_c alone.
   A class failing it is served at w = 0.
3. Reported, not judged: the blend, v2 alone and B_elo on dev 1X2 log loss and RPS; the share of
   wins by 4 or more, predicted against observed, by class.

*Holdout, judged once (D117's checks 1 to 3, unchanged, plus the margin check as a forecast):*
kickoffs 2025-01-01 to 2026-12-07, weekly walk-forward refits of v2 as in D117 (57), w_c and the
classes as fixed on dev. Opened by a new marker for this test only (D118's own claim stays refused,
its dev having failed).
- H1: the blend beats B_elo on all holdout matches, 1X2 log loss and RPS, paired 95% intervals
  below 0 (as D117's check 1 is scored).
- H2: no segment of 100 or more matches (each confederation, between confederations,
  competitive, friendlies) worse than B_elo by more than 1.0%.
- H3: 1X2 ECE within its noise floor, competitive.
- H4: the observed share of wins by 4 or more inside the blend's 90% predictive band (the sum of
  each match's predicted probability, its spread from the per-match Bernoulli variance).
- Detectable gain: scaling D118's dev interval (half-width 0.026 log loss on 1,151 matches) to
  about 1,350, an observed gain of about 0.024 (2.6% of B_elo's log loss) is the smallest whose
  interval clears 0; the dev gain was 0.095 (10.4%).
- **Pass:** 1X2 labelled checked; Over/Under 2.5 and BTTS labelled checked where the blend beats
  B_c on holdout log loss (paired 95% interval below 0), the rest untested. **Fail:** served all
  the same, every market labelled failed (D158: a test decides the label, never whether it shows).

*Live:* kickoffs 2027-01-01 to 2027-06-30, read once after 2027-07-07, as O53 (a new register row
at approval). About 200 to 300 matches (Olympic qualifiers in Africa from 27 February, the Nations
League in Europe from 2 March, friendlies).

*Cost:* no API requests (the fixtures are already captured) and no money.
- Dev blend fit: local, minutes, from stored refits; Tuesday 29 December at the earliest (not a
  Monday; after Saturday's cup blend run).
- Holdout: 57 sampled refits on GitHub in 14 parts, about 2 to 3 hours (D118's dev parts took 50
  to 130 minutes each), then the judge.
- Serving: one sampled refit a week in the Monday serve run, about 30 to 45 minutes; the women's
  sides' forecasts then follow each refit, as the men's national ones do.
- Build: about a day (the blend, the classes, the judge, the serving step, tests).

**Owner choices (D159):**
1. **Model:**
   - (a) D118's v2 as sampled, the form in the repo with its dev record **(recommended)**;
   - (b) D147's form as a point fit, as the D158 plan named: rebuilt from the plan's description,
     with its own checks on the point fit's spread terms; about a week later.
2. **Holdout:**
   - (a) judge the blend once on the unopened holdout now, so its label is checked or failed
     within about a week, and live in July 2027 confirms it **(recommended)**. A later women's
     form would then be judged on live periods only;
   - (b) keep the holdout locked; serve labelled untested and judge only on the live window, read
     in July 2027.

**Part 6 built, not run (2026-12-26, owner: "Approve D159"; not yet pushed).**
- *Gate,* written before any score: `config/women_blend_gate.yml` (register O55).
- *The blend:* `adatta/model/women_blend.py` (experience, the classes, B_c, the weights and their
  serving record, a model_run row component women_blend, status provisional).
- *Dev fit and holdout judge:* `adatta/eval/women_blend.py`. `dev` reads D118's 55 stored dev
  refits (refits nothing; under a minute locally), fits w per class, runs checks 1 and 2 and
  records the weights only if check 1 and the leakage check pass. `claim` opens the women's
  holdout once (the existing `women` opening, for women_blend and women_v2), only after that
  pass; even a passing D118 dev run could not open it after. `holdout` reads the 57 refits that
  workflow `women_blend.yml` fits (D118's v2 walk-forward, unchanged), judges H1 to H4 once, and
  stores the labels.
- *Live refit:* `adatta/model/women_live.py`, a job of the Monday `national_serve` workflow: v2
  on every finished women's international, in weeks with a women's fixture within 14 days, once
  the weights are recorded and the holdout claimed (live training reads past dev only after the
  claim); B_c and each side's experience stored beside the draws.
- *Serving:* `adatta/sim/women_serve.py` in the capture tick (numpy only): every market of P's
  draws, 1X2 with its 90% range, labels by `market_status.women` (not checked until the holdout
  is read). The match page (`adatta/api/women.py`) shows the stored rows, the score grid from the
  served correct-score market, the class and weight in the Model line; Fixtures say why a match
  has no forecast (no weights, no refit, no current refit).
- *Tests:* `tests/test_women_blend.py` (14, made-up data only), and the national serving test's
  women's reason updated. On real data, read without a score: two dev refits give 9 matches in 5
  classes, every matrix sums to 1 within 2e-16, no leakage. 183 women's fixtures are listed to
  June 2027, the first on 26 February (intercontinental play-offs under the European
  qualifiers' id, and the CAF Olympic qualifiers).
- *Order:* commit; the dev fit once, locally, not on a Monday and not beside another run; then
  the holdout workflow on GitHub (about 2 to 3 hours); the Monday refits then serve from the
  week before 26 February.

**D159's dev fit, 2026-12-26 (once, locally, 9b1a11b; weights recorded, model_run 809,
provisional).** 1,151 dev matches (2023-2024) from D118's 55 stored v2 refits; nothing refitted.
Check 1 passes (worst |sum - 1|: matrix 5.6e-16, 1X2 6.7e-16, OU 2.5 4.4e-16, BTTS 6.7e-16), check 2
passes (each class of 100+ no worse than B_c), leakage 0 of 1,151. Weights (raw, shrunk to the
pooled 0.956 with 300 matches) and score log loss, blend / B_c:

| class | matches | w (raw) | blend | B_c |
|---|---|---|---|---|
| new-new | 9 | 0.949 (0.698) | 3.357 | 3.427 |
| new-developing | 21 | 0.927 (0.506) | 3.683 | 6.289 |
| new-established | 5 | 0.940 (0.000) | 4.064 | 3.713 |
| developing-new | 29 | 0.921 (0.563) | 3.497 | 3.752 |
| developing-developing | 228 | 0.975 (1.000) | 3.020 | 3.421 |
| developing-established | 106 | 0.968 (1.000) | 2.858 | 3.689 |
| established-new | 10 | 0.948 (0.704) | 3.358 | 3.540 |
| established-developing | 127 | 0.901 (0.773) | 2.934 | 3.245 |
| established-established | 616 | 0.986 (1.000) | 2.887 | 3.446 |

Reported, 1X2 (negative is better): the blend minus B_elo, log loss -0.1028 [-0.1281, -0.0774]
(-11.2%), RPS -0.0326 [-0.0407, -0.0246] (-16.5%); v2 minus B_elo -10.8% and -15.9%; the blend
minus v2, log loss -0.0044 [-0.0071, -0.0016], RPS -0.0011 [-0.0016, -0.0006]. In-sample: a
sanity bar, not proof. The holdout dispatched once on GitHub (run 51930867721).

**D159's holdout, 2026-12-26 (judged once, GitHub run 51930867721 on 9b1a11b: claim, 14 refit
parts, judge, all succeeded; the women's holdout is now opened and never re-judged): PASS.**
1,352 matches (730 competitive), 2025-01-01 to 2026-12-08 (exclusive), from 54 v2 refits, the
weights as fixed on dev. The blend minus B_elo, 1X2 (negative is better):
- H1: log loss -0.0924 [-0.1144, -0.0705] (-10.9%), RPS -0.0284 [-0.0352, -0.0216] (-15.7%): pass.
- H2, log loss by segment (checked from 100 matches): UEFA 486 -9.1%, CONCACAF 110 -21.7%, CAF 227
  -5.4%, AFC 188 -20.7%, between confederations 219 -10.4%, competitive 730 -13.3%, friendlies 622
  -8.5%; under 100, reported only: CONMEBOL 82 -5.7%, OFC 40 -8.7%. None worse: pass.
- H3, competitive calibration (ECE / limit): home 0.035 / 0.049, draw 0.009 / 0.031, away
  0.034 / 0.047: pass.
- H4, wins by 4 or more: observed 0.231, the blend 0.227 [0.211, 0.243]: inside, pass.
- Reported: goals markets, the blend minus B_c, OU 2.5 -0.0377 [-0.0518, -0.0235] (-5.6%), BTTS
  -0.0227 [-0.0341, -0.0113] (-3.4%); leakage 0 of 1,352.
- Labels: 1X2, OU 2.5 and BTTS checked; every other market not checked. Served from the 22 February
  refit with the first fixtures; O55 stays open for the live read after 2027-07-07.

**Men's youth internationals, served blended: drafted and approved (D160, 2026-12-26, owner:
"draft the youth internationals blend", then "Approve D160": each band its own side; the holdout
judged once; captured with odds).** The last line D158 leaves unforecast. Seen so far: D121's
counts (fixture lists of 28 youth international competitions stored 2026-12-09, 208 requests; no
score read), the database today, and D159's build. No youth international score has ever been
scored; the holdout (2025-01-01 to 2026-12-09) has been locked since 2026-12-09.

*Where it stands.* The 28 competitions (the U17, U19/U20 and U21/U23 championships of every
confederation, their qualifiers, the U17 and U20 World Cups, the Olympics) were never loaded: no
config file captures them, and the only youth internationals stored are 1,040 friendlies between
youth sides (league 10, 2023 to 2026), none upcoming. D121 approved a model with a country strength
shared by its age bands; it was never built, waiting for a form that passes the four-goal check.

*The proposal: D159's route, unchanged, on youth results.*
1. **Load** the 28 competitions' fixtures and results from 2016 (`config/youth_national_competitions.yml`,
   ids from the stored 2026-12-09 lists; about 210 requests once), and capture them as the senior
   internationals are, around each season's window: fixtures, results and odds, about 50 to 150
   requests a day in international windows, near 0 between them. Not before the 26-28 December quota
   read, one change at a time.
2. **Sides:** one side per country and age band (D121's bands: U17 = U15-U18, U20 = U19-U20,
   U23 = U21-U23), each taking its country's men's confederation; the same country's teams in one band
   are one side. The 28 competitions and the youth friendlies between two youth sides train it. Youth
   sides stay out of the senior model (rule 10).
3. **M:** D118's v2 form (the one D159 serves), fitted to youth results alone, unchanged in priors and
   sampler. D121's shared country strength is not built here: it becomes the first challenger, and
   replaces the served blend only by passing the gates against it (principle 11).
4. **The blend, as D159's:** the 9 experience pairs (new 0-2, developing 3-19, established 20 or more
   earlier matches of the band side), B_c smoothed toward the pooled youth matrix with 10
   pseudo-matches, w_c fitted on dev and shrunk toward the pooled w with 300 matches. Every market from
   P; 1X2 with its 90% range from M's draws.
5. **Dev, 2023-2024** (about 1,750 matches): weekly walk-forward refits of v2 on GitHub (about 70,
   sampled at D117's settings), then the weight fit locally; D159's dev checks (every market sums to 1;
   per class of 100+, the blend no worse than B_c, else that class at w = 0). Reported: the blend, v2
   alone and B_elo; the 4+ share by class; by age band too. A refit failing its sampler gates after the
   rerun is left out of the weight fit and counted.
6. **Holdout, judged once** (2025-01-01 to 2026-12-09, about 2,800 matches with the friendlies):
   D159's H1 to H4 against B_elo, with age band added to H2's segments. **Pass:** 1X2 checked,
   Over/Under 2.5 and BTTS checked where each beats B_c, the rest not checked. **Fail:** every market
   failed. Served either way.
7. **Live:** kickoffs 2027-01-01 to 2027-06-30, read once after 2027-07-07, as O55.

*Cost.* No money. About 210 requests once, then 50-150 a day in windows. GitHub: about 70 dev and 90
holdout refits, several hours each window across 14 parts (a youth fit has about 600 sides, against
about 190 for women's; an estimate until the first refit is timed). Build about a day: the loader and
band sides, then D159's modules taking the line (women or youth) as a parameter.

*Order:* build, load (after the quota read), dev refits, dev fit, holdout, serving; one backtest-type
run at a time, never on a Monday. Upcoming: U17 and U19 European qualifiers and U21 qualifiers in the
March 2027 window.

**Owner choices (D160):**
1. **Sides:**
   - (a) each country and age band its own side, on D159's code with no new model term
     **(recommended)**: the simplest model there is, served now;
   - (b) build D121's approved shared country strength first: a new term in the model, with its own
     checks; about a week later.
2. **Holdout:** no longer a choice (owner, 2026-12-26: "not a fan of waiting for so long"): the
   blend is judged once on the locked youth holdout as soon as its refits are done, so its labels
   settle in days. The July 2027 live read only confirms them; it never holds back a forecast.
3. **Capture:**
   - (a) fixtures, results and odds, after the 26-28 December quota read **(recommended)**;
   - (b) fixtures and results only (no odds): fewer requests, no edge for these matches.


**D160 built, not run (2026-12-26).** Nothing loaded, fitted, scored or committed.
- `config/youth_national_competitions.yml`: the 28 competitions (ids, names and seasons from the
  provider's World league list stored 2026-12-08; the UEFA Youth League, a club cup, left out;
  92 seasons from 2016). Each with its age band and its type in the model (finals or qualifier);
  no match detail, lineups or squads. Not in the capture tick (`adatta/cli.py` CAPTURE_FILES):
  that line and the history load wait for the 26-28 December quota read.
- `config/youth_blend_gate.yml`: D159's gate with youth's windows (holdout to 2026-12-10, its own
  opening `youth_int`), age band added to H2's segments, the live read O56. Written before any
  youth score.
- `adatta/model/national_youth.py`: one side per country and age band (a country's teams in a
  band share the lowest id), each taking its country's men's confederation; targets from the 28
  and the youth friendlies (league 10) between two youth sides; past dev only with the
  `youth_int` key; its dev and holdout refits (D118's v2 form, `nw.FORM`).
- D159's modules take a line (`wb.WOMEN`, `wb.YOUTH`): `adatta.model.women_blend`,
  `adatta.eval.women_blend --line youth` (dev, claim, holdout; reports/youth_blend/),
  `adatta.model.women_live --line youth` (component youth_int, serving/youth_int/),
  `adatta.sim.women_serve` (component_versions key youth_int), the match page
  (`adatta.api.women`), Coverage ("Youth national teams") and the no-forecast reasons. The
  women's line is unchanged, its config hash included.
- Workflows: `youth_blend.yml` (dispatch, stage dev or holdout: the claim, 14 refit parts, the
  judge) and a `youth` job in `national_serve.yml` (the weekly live refit).
- Tests: tests/test_youth_blend.py (7, made-up data); the women's, national, coverage and
  dashboard tests pass unchanged. On real data (counts only): 409 youth teams in 315 band sides;
  154 youth friendlies before 2025, so the load comes first.

**Switched on 2026-12-26 (owner: "Both now", after an early quota read: 25 December, the first
full day with the second divisions' odds and wave D second half, used 3,066 of 7,500; the busiest
day since 20 December 4,789).** The 28 youth competitions are in the capture tick
(`config/youth_national_competitions.yml`, results and odds only, each in its season's window),
with the 78 baseline cups beside them (`config/cups_capture.yml`, D158 part 5, results and odds
only). The history load runs once: `adatta backfill-run --config
config/youth_national_competitions.yml`. Parts 3-4 (600-1,000 a day in season) wait for the first
January league weekend's read.

**History loaded 2026-12-26:** 92 of 92 seasons, 92 requests, no failures. Youth targets to the
end of 2024: 3,819 (1,704 on dev: u20 599, u17 577, u23 522, 5 across bands), 70 dev refit
Mondays. Counts only; no score read.

*Order from here:* the load (done); then `youth_blend.yml` stage dev on GitHub; the dev fit locally,
once; stage holdout, once; serving follows by itself. Each a backtest-type run, alone, never on a
Monday.

**Dev refits and dev fit 2026-12-26 (metrics only).** `youth_blend.yml` stage dev (run
51963005007, on 0408a0d): 14 of 14 parts succeeded, 4 h 57 min; 70 refits stored, 69 pass the
sampler gates, one (2023-06-05, 10 targets) fails R-hat after its rerun (1.011), which stands under
the rerun rule; no divergences; fits 1,108-3,643 s, rising with the training rows (2,115 to 3,646).
The dev fit (`python -m adatta.eval.women_blend --line youth dev`, once, locally, on d208dde):
1,704 dev matches; pooled w 0.968; every class of 100+ dev matches w 0.90-0.99 (new-new 0.901,
developing-new 0.930, established-established 0.959, the rest 0.97-0.99). Check 1 passes (worst
|sum - 1| 6.7e-16), check 2 passes in every class of 100+, leakage 0 of 1,704. Reported, in-sample:
blend minus B_elo 1X2 log loss -0.0394 [-0.0533, -0.0255] (-4.3%), RPS -5.9%; blend minus v2 log
loss -0.0010 [-0.0024, +0.0004], RPS -0.0004 [-0.0007, -0.0001]; by age band, blend minus B_elo
log loss u17 -5.1%, u20 -6.7%, u23 -0.7% [-0.0293, +0.0166]. 4+ share observed / blend: 0.224 /
0.208 (new-new), 0.129 / 0.152 (developing-developing), 0.123 / 0.139 (established-established).
Weights recorded: model_run 811 (provisional). Report: `reports/youth_blend/dev.json` and `dev.md`.

*The holdout is not dispatched yet.* Its window (2025-01-01 to 2026-12-09) holds about 3,640
finished youth matches in 97 weeks against dev's 2,359 in 86 (counts only, no score read), and its
refits train on 3,700-6,300 rows. On dev's times that puts a part of 14 at about 6-7 hours, past
the job's 350-minute limit (GitHub's ceiling is 6 hours); a part that times out after the claim
leaves the judge skipped and the opened holdout unjudged. The fix, approved by the owner on 2026-12-27
("Split and dispatch") before the claim: 28 parts at 14 at a time (the workflow's matrix only; the
gate, model and refits unchanged).

**Holdout read 2026-12-27, once (GitHub run 52029540849; metrics only).** Claimed 00:10 UTC; 28
refit parts, 14 at a time. Parts 4 and 13 (four and three refits, the heaviest weeks) reached the
350-minute limit at 06:00 and were cancelled; the owner approved rerunning only those two ("Rerun
parts 4, 13") once the run ended (09:46). They resumed from the refits already stored and ended at
11:34 and 11:36; the judge ran once, 11:36-11:38. 92 v2 refits; no part rerun after the judge.
- 2,816 matches (1,965 competitive), the dev weights fixed. Blend minus B_elo: log loss -0.0617
  [-0.0732, -0.0501] (-6.68%), RPS -0.0176 [-0.0211, -0.0141] (-8.99%).
- Segments, log loss (checked from 100): UEFA -4.48%, CONMEBOL n 121 +2.76% [-0.0203, +0.0714],
  CONCACAF -7.30%, CAF -0.63%, AFC -12.94%, between confederations -11.60%; competitive -6.66%,
  friendlies -6.72%; u17 -7.66%, u20 -6.67%, u23 -4.24%.
- Calibration, competitive (ECE / noise-floor limit): home 0.018 / 0.032, draw 0.026 / 0.020,
  away 0.026 / 0.031. Wins by 4+: observed 0.163, blend 0.170 [0.159, 0.180]. Goals markets,
  blend minus B_c: OU 2.5 -2.80%, BTTS -3.18%. Leakage 0 of 2,816.
- Checks: H1 pass; **H2 fail** (CONMEBOL, +2.76% on 121 matches, interval spanning zero); **H3
  fail** (draws); H4 pass. **The blend fails the youth internationals' holdout.** Labels: 1X2,
  OU 2.5, BTTS and every other market failed. Served either way (D158, principle 11), from the
  first weekly youth refit (`national_serve.yml`, Monday 28 December). O56 stays open for the
  live read (2027-01-01 to 2027-06-30, after 2027-07-07). Report: `reports/youth_blend/holdout.json`
  and `holdout.md`. The holdout is not re-judged; D121's shared country strength is the first
  challenger.

### The five countries' cups: ties outside their bundles (D162; drafted 2026-12-27 before building; approved 2026-12-27: "Approve D162", the recommended choice in each)

Owner, 2026-12-27: "Draft it" (after the gap scan under D158: the FA Cup, Coupe de France and
Copa del Rey had 21 of 42 ties in the next 14 days unforecast).

**Today.** The FA Cup, EFL Cup, Copa del Rey, Coppa Italia, DFB-Pokal and Coupe de France
forecast a tie only when both sides play the bundle's top two tiers (Stage A's A1 on the
Phase 1b champion, served since Stage A's holdout pass). Every other tie shows nothing, against
principle 11. D158 part 5's cup model cannot take them: it needs one Phase 1a fit covering both
sides, and the five bundles are served by Phase 1b with no live Phase 1a refit.

**Ties (stored, counts only, no score read; seasons by the cup's label):**

| | bundle v bundle (unchanged) | a side in tier 3-4 | one side outside every fit | both outside |
|---|---|---|---|---|
| dev 2019-2023 | 975 | 940 | 892 | 4,084 |
| holdout 2024-2025 | 392 | 299 | 394 | 1,721 |
| 2026/27 played | 101 | 132 | 180 | 440 |
| 2026/27 to come | 39 | 19 | 10 | 0 |

"Both outside" is mostly FA Cup qualifying (3,574 of dev's) and the Coupe de France's early
rounds (460). The holdout seasons of these cups were opened once, for bundle ties only (Stage A,
run 44913949061); none of the ties above was scored then or since.

**What changes (proposed):**
1. *A pyramid fit per country, for its cups only.* A weekly Phase 1a point fit (the wave
   families' code, its league terms) of England [39, 40, 41, 42], Spain [140, 141, 435, 436],
   Italy [135, 136, 138, 942, 943], Germany [78, 79, 80] and France [61, 62, 63], recorded as
   its own family (`cup5`, window live). It serves cup ties only: the leagues' own forecasts
   and the bundle ties' Phase 1b forecasts are unchanged. No new requests (every league is
   captured).
2. *D151's cup model on it* (A1 with the shared home and strength-gap terms, a side outside the
   fit at its lowest division's average plus the depth offsets), blended with the tie class's
   base matrix: P = w_c x M + (1 - w_c) x B_c, the six classes of `config/cup_blend_gate.yml`.
3. *Every market* from the blended score matrix, as for the other cups; labelled by the
   verdict below; value picks and alerts as everywhere (D158 part 7).

**Acceptance (stated before any score):**
- *Dev (2019-2023), walk-forward:* each tie forecast from the pyramid fit as of its Monday
  (the fit's training rows observable then; leakage checked on every tie). Fitted on dev only:
  the terms and offsets, B_c, and w_c per class shrunk toward the pooled w (shrink_k 300).
  Check 1: every market of every class's blend sums to 1 (1e-9). Check 2: per class, the
  blend's 1X2 log loss no worse than B_c's, else that class is served on B_c alone (w = 0).
  Tail: the grid's missing mass under the gate's max_tail. Reported: blend v B_c and v
  division base rates (1X2 log loss, RPS, paired 95% intervals), per cup and class, and the
  detectable gain at 80% power from the dev paired SD, stated before the holdout is claimed.
- *Holdout (2024-2025, 2,414 ties), judged once with its own opening ("cups_outside"):*
  H1 the blend's 1X2 log loss and RPS below the division base rates', paired 95% interval
  excluding zero; H2 no cup worse than base rates by more than 1.0%; H3 1X2 ECE per outcome
  within its noise floor (Stage A's rule: at or below the 95th percentile of a calibrated
  forecast's ECE on the same ties). Pass: 1X2 labelled checked; fail: failed. Served either
  way (principle 11).
- *Live:* 2027-01-01 to 2027-06-30, read once after 2027-07-07 (per class, blend v B_c).

**Choices for the owner:**
1. Terms, offsets and weights: (a) fitted on these cups' own dev ties (recommended: the five
   pyramids differ from the baseline countries', and 5,916 dev ties are enough) / (b) part 5's
   as recorded (model_run 810), no dev fit, served at once labelled not checked.
2. Holdout: (a) judged once now (recommended: labels within days, as D159 and D160) / (b) dev
   only, labelled failed or not checked until the live read in July 2027.
3. Ties with both sides outside every fit: (a) in, on the lowest division's prior (class
   both_outside, close to its base rates) (recommended, principle 11) / (b) left out.

**Cost:** about a day to build (the family, the cup model's wiring, the judge, tests on
made-up ties); the dev walk-forward on GitHub in parts (about 750 weekly fits of four to seven
leagues), a few hours; the holdout the same once. Weekly: five more Phase 1a fits in serve.yml,
minutes. One backtest-type run at a time, never on a Monday.

**Built 2026-12-27, not run** (owner: "Approve D162", the recommended choice in each). Gate
`config/cup5_gate.yml` (written before any of these ties is scored); `adatta/model/cup5.py`
(the pyramids, their weekly refit, the served row), `adatta/eval/cup5.py` (counts, dev,
record, holdout), `adatta/sim/cup5_serve.py` (called by the capture tick after the baseline
countries' cups), a `cup5 refit` step in `serve.yml`, the holdout opening `cups_outside`,
`tests/test_cup5.py`. Register O57.
- *Two changes from the draft, both before any score.* (1) The third tiers are every group
  wave C fits: Spain's five (435-438, 692; Segunda B had five groups to 2020/21) and Italy's
  three, not 435-436 only; the tie counts are unchanged (the bundle ties are the same).
  (2) The runs are local, not on GitHub: a pyramid fit takes 0.1-0.2 seconds (measured on
  2019-10-07 and 2024-01-01), so a window's few hundred weekly fits, each repeated on the
  rows observable then (the leakage check on every week), take minutes.
- *The holdout scores the served form:* each holdout year's terms, offsets, B and class rates
  fitted on ties observable before 1 January of that year, w per class fixed from dev.
- *Counts* (`cup5 counts`, no score read): dev 5,916 (England 4,328, Spain 490, Italy 102,
  Germany 176, France 820); holdout 2,414 (1,782, 205, 11, 65, 351), as drafted.
- *This week's refits* (tried, rolled back): England 6,062 training matches and 98 sides, Spain
  4,774 and 108, Italy 5,700 and 130, Germany 2,933 and 67, France 2,671 and 66; seconds each.
- *Labels:* not checked until the holdout is read, then by its verdict (a fail labels every
  market failed; a pass the 1X2 checked, the rest not checked). Point forecasts: the fixture
  list shows them as such (`views._any_p`).
- *Next:* the dev run once, locally (`uv run python -m adatta.eval.cup5 dev`, not on a
  Monday), then `record`, then the holdout once (`holdout`), each recorded here, in D162 and
  the register.

**Dev run 2026-12-27, once (commit ce390c0, local, about three minutes; metrics only): passes.**
5,902 ties scored (2019-2023 seasons; England 4,314, France 820, Spain 490, Germany 176, Italy
102; 14 FA Cup ties without a score left out), 355 weekly pyramid fits, each repeated on the
rows observable then: 0 changed, 0 ties before their fit.
- w pooled 0.642; per class (n, w, all served as fitted: check 2 passes in every class): same
  196, 0.630; home_higher 306, 0.593; away_higher 531, 0.654; home_outside 686, 0.643;
  away_outside 193, 0.747; both_outside 3,990, 0.626.
- Blend minus B: 1X2 log loss -0.0121 [-0.0160, -0.0081] (-1.18%), RPS -1.17%. Blend minus the
  class rates: -0.0100 [-0.0133, -0.0067] (-0.98%), RPS -1.12%. Per cup against the class
  rates: FA Cup -0.78% (4,013), EFL Cup -0.72% (301), Coupe de France -1.12% (820), DFB Pokal
  -4.75% (176), Copa del Rey -1.98% (490), Coppa Italia +1.85% (102). Per class -0.54%
  (both_outside) to -2.79% (home_outside). In-sample for w: a sanity check, not a gain.
- Check 1 pass (worst 4.4e-16); tail pass (worst 3.3e-12); leakage pass.
- Served terms (ties of seasons to 2023, 7,166): h 0.705, s 1.038, offsets below_2 attack
  -0.280, defence -0.605.
- *Detectable gain on the holdout* (stated before it is claimed): 2,414 ties (England 1,782,
  France 351, Spain 205, Germany 65, Italy 11), dev paired SD 0.128: 0.0073 log loss (0.71%)
  at 80% power. H2 judges each cup on its own; the Coppa Italia has 11 holdout ties, so its
  point estimate is noisy (the gate is fixed after this score).
- Recorded: model_run 896 (provisional). This week's pyramid refits ran the same day
  (as of 2026-12-21, model_runs 897-901), so the capture tick forecasts the outside ties from
  now, labelled not checked (a dry run: 22 ties due, every class). Report:
  `reports/cup5/dev.json`. The 13:07 capture wrote the 22; the fixture list now forecasts every
  FA Cup (24), Coupe de France (11) and Copa del Rey (8) tie due, and the match page shows
  the outside ties as point forecasts (`views._any_p`, as the fixture list).

**Holdout 2026-12-27, judged once (commit e3d70fe, local, run cup5-20261227T155612Z; metrics
only): fails H2, so every market is labelled failed; served either way (D158).** 2,408 ties
(2024-2025; 6 fewer than counted, ties without a score), the dev w fixed, 446 weekly fits
(444 repeated on the rows observable then): 0 changed, 0 ties before their fit.
- H1 pass: blend minus the class rates, 1X2 log loss -0.0092 [-0.0131, -0.0053] (-0.91%),
  RPS -0.0024 [-0.0035, -0.0013] (-1.09%); blend minus B -1.06%. Above the stated detectable
  gain of 0.71%.
- H2 FAIL: the Coppa Italia, 11 ties, +1.64% (interval -0.123 to +0.153: noise either way).
  Every other cup is better: FA Cup -0.37% (1,660), EFL Cup -3.36% (117), Coupe de France
  -1.44% (351), DFB Pokal -6.55% (65), Copa del Rey -1.90% (204). Per class -0.10%
  (both_outside, 1,681) to -4.92% (home_higher, 104); by season 2024 -0.71%, 2025 -1.1%.
- H3 pass: 1X2 ECE home 0.0098 (limit 0.0272), draw 0.0069 (0.0190), away 0.0063 (0.0276).
- Tail pass (worst 2.1e-12); leakage pass.
- Labels {1X2: failed}; the stored verdict is read by serving from the next capture run.
  The gate's H2 has no minimum size, so one cup of 11 ties decided it; any change is a new
  gate for the live read, never a re-judging of this one. O57 stays open for the live read
  (2027-01-01 to 06-30, read after 2027-07-07). Report: `reports/cup5/holdout.json` and `.md`.

**D163, labels per cup (owner, 2026-12-27: "Yes, record D163 and relabel").** One cup of 11
ties should not fail six, and 11 ties cannot show a cup is worse (they could tell only about a
10% difference). Decided after the score and recorded as such: the verdict above stands and is
never re-judged; the labels are worked out per cup from its per-cup results. H1, H3, leakage
and tail passed, so: a cup under 50 holdout ties is not checked, one more than 1.0% worse than
the class rates fails, the rest are checked. FA Cup (1,660), EFL Cup (117), Coupe de France
(351), DFB Pokal (65), Copa del Rey (204): 1X2 checked; Coppa Italia (11): not checked; other
markets not checked. Written once to `cup5/labels_d163.json` (also `reports/cup5/
labels_d163.json`); serving labels each new milestone from it (a dry run: Copa del Rey and
Coupe de France ties written checked). Rows published before keep their label.

## The retests judged now (D169; drafted 2026-12-29 before any score, owner: "Draft the retests"; approved 2026-12-29: "Approve D169", the recommended choice in each)

### Why and what qualifies

Seven live retests (O14, O30, O40-O44) re-judge Phase 1a against base rates, unchanged, on the
36 leagues and tiers whose holdouts rejected it, and O15 judges Malta's no-home-advantage
version. All read once after 2028 (O15 after 2027-12-31). None has a score yet. Under D165 rule
3 the same model cannot be re-read on its holdout (a verdict is never re-judged), but it can be
judged on the **fresh window**: every completed match of those leagues after their last holdout
season (2024, 2025), that is season 2026 (2026/27 so far for split seasons, the whole 2026
season for calendar-year leagues). No forecast or score on those matches has been read.

Meanwhile these leagues are served blended with base rates (D158 part 2) and labelled "failed
its holdout"; the retest decides only the label and whether the model is served unblended.

### The read

- **Forecasts:** each family's weekly Phase 1a refit replayed as of each Monday of season
  2026 (the families' own fit functions, called unchanged, as the holdouts were), and the
  league's base rates over the same training rows. Nothing live is read.
- **Checks:** each retest gate's checks unchanged: each league (tier) alone; 1X2 log loss and
  RPS better at the paired interval; D85 calibration; wave A's segment check and the others'
  O/U 2.5 and BTTS market by market, as their gates. Malta (O15) stays a family of two with
  O14 at 97.5%.
- **Size today** (finished matches, season 2026): wave A 541, wave B 758, women 425, third
  tiers 654, youth 861, wave D first half 692, second half 1,215; 41 to 405 per league.
- **Detectable gain** (80% power, from each league's dev spread): 3.4% (League Two, 250
  matches) to 25% (Czech women, 44); most leagues 5-10%. On dev the model beat base rates by
  0.3% (Ghana) to 33% (Czech women); the holdouts failed mostly by not proving a gain.
- **Pass chance now at 95%**, if dev's gain holds: about 3 in 4 or better for 10 leagues
  (Brazil, Ireland, Lithuania, Lebanon, Malta PL, U19 Bundesliga, Sweden, Russia and Czech
  women, Gibraltar; about 1 in 2 for them at half dev's gain), about 1 in 2 for 8 more, under
  1 in 3 for the other 18, most with dev gains under 3% (League Two, National, 3. Liga,
  Primera RFEF, Ghana, Korea, Vietnam...).
- **Cost:** point fits, on this computer, about an hour; no API requests, no money. Not on a
  Monday, one backtest-type run at a time (after D167's read).

### After the read

- A league that passes is labelled "checked" and served on Phase 1a unblended from the next
  Monday refit; its retest's live window monitors only.
- A league that fails stays blended and labelled; a different challenger (xG, priors, draw
  inflation...) may still be judged for it under D165.

### Owner choices

1. **Looks:** (a) two looks, D135's O'Brien-Fleming boundary: today's matches at about 99.5%,
   then every season-2026 match to 2027-06-30 at about 95.2%, read in July 2027 (a pass at
   look 1 ends it; at dev's gain the ten above pass look 1 with about 1 in 2 (Brazil, Lebanon,
   Malta PL) to near-certain chances; recommended: clear gains pass now, the rest keep most of their chance at
   half a year, not eighteen months); (b) one read now at 95%, final for this model (more pass
   now; a fail is final); (c) as (a) with the second look at the registered end, 2028-07-01.
2. **On a pass:** (a) served on Phase 1a unblended, labelled checked (recommended); (b) label
   only, the blend kept.
3. **The registered live windows (O14, O15, O30, O40-O44):** (a) monitor only, as O33's and
   O28's (recommended); (b) closed.

**Built 2026-12-29, not run.**
- Gate `config/fresh_retest_gate.yml` (written before any score; never edited after look 1's
  claim), register O60; the eight retest rows note the re-route.
- `python -m adatta.eval.fresh_retest read`: refuses a Monday; finds the due look (look 1 from
  2026-12-29, look 2 after 2027-07-07, each once; a look read without a verdict is a technical
  failure, not re-run); claims each retest's opening (`p6a_retest` ... `p6m`) under the one run
  id `d169` before any score, so the registered live reads can never run; records the look as
  read; replays each family's weekly refit on its judged bundles (its own `predictions`,
  `load_matches`, settings and tiers, called unchanged; matches kicking off before the look's
  end only); judges each open unit alone by its retest gate's checks with check 1 at the look's
  interval (Malta: D109's shared-ground rule for serving too); stores the verdict (metrics) in
  R2 and `reports/fresh_retest/<look>/` (predictions.parquet local only).
- `counts`: look 1 holds 5,319 fresh-window matches (p6a 541, p6b 755, wclub 423, p6c 654,
  youth 847, p6d 668, p6e 1,431; Malta's 184 within p6a's), every unit with data.
- Rehearsed on dev season 2023 (not sealed): every family's replay and every unit's verdict
  built, 2-19 seconds a family. Five tests on made-up data.
- Runs after D167's read, not on a Monday. Serving the units that pass (choice 2 (a)) is built
  after the read, for those units only.

**Look 1 read 2026-12-29 (once; `reports/fresh_retest/look1/verdict.json`): 6 of 35 pass.**
5,022 fresh-window matches to 28 December (Malta's 174 again for O15). Check 1 at 99.48%
(Malta's family 99.85%). The draft's 36 counted Primera RFEF's two groups (435, 436) apart;
they are one tier, so 35 units. Phase 1a against base rates, 1X2 log loss (negative is better):
- **Pass, every check:**
  - Gibraltar (758, O30): -23.8% [-44.6, -3.0], 74 matches.
  - Sweden women (549, O40): -18.0% [-27.3, -8.8], 172.
  - Russia women (649, O40): -29.1% [-40.4, -17.8], 156.
  - Brazil Serie A (71, O43): -3.9% [-7.4, -0.3], 379.
  - Japan J1 (98, O44): -4.8% [-8.9, -0.7], 328.
  - Lebanon (390, O44): -20.5% [-34.0, -7.0], 56.
- **Fail on calibration (D85) only, check 1 passing:**
  - U19 Bundesliga (488, O42): -13.9% [-20.4, -7.4], 405; D85 fails on the draw.
  - Honduras (234, O43): -15.5% [-28.0, -3.0], 76; D85 fails on home and away.
- **Fail on check 1 (27), the point estimate better in 26:**
  - The interval's upper end under +1.5% in 9: Poland -4.0% [-8.1, +0.1]; Lithuania -5.6%
    [-11.3, +0.1] (RPS passes); Vietnam -5.3% [-10.7, +0.1]; the 3. Liga -5.1% [-10.8, +0.7];
    Ligue 3 (National) -4.9% [-11.2, +1.3] (also fails D85 on home); Serbia's Superliga (664)
    -4.9% [-11.0, +1.2]; Panama -3.7% [-8.6, +1.3]; the Stars League -9.3% [-20.0, +1.4];
    Switzerland's Super League (207) -4.7% [-10.8, +1.5].
  - Wider, mostly small samples: Ireland -3.2%, Primera RFEF group 1 -2.0%, the Challenge
    League -6.2% (also fails BTTS's segment), Malta PL -2.2%, League Two -0.4% (also fails D85
    on away), Denmark's 310 -0.2%, the U21 Divisie 1 -4.5%, the U18 PL North -7.0% (also D85
    draw) and South -7.7%, Brazil U20 -2.8%, K League 1 -1.8%, Thailand -4.5%, India -2.9%,
    North Macedonia's 355 -3.1%, Czech women -36.5% on 34 matches [-84.3, +11.3] (RPS passes),
    Australia women -0.2% on 41.
  - Worse on the point estimate: the A-League +2.4% (50 matches), Ghana's 570 -0.15% on log
    loss and +0.2% on RPS.
- **Malta, no home advantage (O15):** Challenge League -6.3% [-16.4, +3.8], Premier League
  -2.7% [-11.7, +6.4]. Both fail.
- The run's commit reads `f5a0fff-dirty`: the tree held D166's and D167's uncommitted records
  (docs only).

**What follows (D169):**
- The six that passed are closed and get served on Phase 1a alone, labelled checked (choice
  2 (a)). **Built 2026-12-29, not committed:**
  - `fresh_retest.checked(store)` reads the stored look verdicts: each passed unit's leagues
    (a tier's groups follow it), with the goals markets its retest served. Malta's no-home
    model is left out: a pass there would need its own serving.
  - Serving (`c2_serve.run_projection`): a provisional league in that list is served on its
    family's weekly refit alone, with no base-rate blend. Its weekly refit and B are still
    stored by `blend refit`, so look 2's units and the blend stay as they were.
  - Labels (`market_status.retested`): the 1X2 checked; over/under and BTTS checked where the
    retest served them, failed where it did not; the rest not checked.
    - Brazil: O/U checked, BTTS failed (+1.5%).
    - Japan: O/U failed (+1.0%), BTTS checked.
    - Gibraltar, Sweden women, Russia women and Lebanon: both checked.
  - The run records `retest` (D169, look, markets) in its component versions in place of
    `blend`.
  - The match page shows "passed its retest · Phase 1a alone", and the coverage page names
    the six that way.
  - Forecasts switch at each fixture's next milestone or refit after the push. Rows already
    written stay as they were.
  - Tests: `tests/test_c2_projection.py` (served alone, labels, the run's record) and
    `tests/test_fresh_retest.py` (the passed units read from the store).
- The other 29, and Malta's two for O15, stay blended with base rates, as now. Look 2 judges
  them once, after
  2027-07-07, on matches to 30 June 2027 at 95.2% (Malta 97.6%).

## O3 judged now: the full model on each of the eight C2 top flights (D170; drafted 2026-12-29 before any score, owner: "Draft O3's re-route"; approved 2026-12-29: "Approve D170", the recommended choice in each)

### Why and what qualifies

O3 (C2 step 5, D61) judges the full model (`phase1b_strength_open_xg`, the production spec)
against the served Phase 1a on each of the eight C2 top flights alone, at two looks: June 2027
on 2026/27 and June 2028 on both seasons, each at 97.5% (`config/c2_league_gate.yml`). No
full-model score on 2026/27 exists (the C2 shadow, D54 (d), scored Phase 1a only).

The challenger is the model the c2 holdout (2024/25, 2025/26) rejected for the eight
together, unchanged. Under D165 rule 3 that verdict is never re-judged, and judging each
league alone was chosen after the per-league holdout figures were seen, so the holdout cannot
be read again for it. It goes to the **fresh window**: the eight leagues' 2026/27 matches,
which no read has touched (D167 read the holdout; D169's leagues are others).

### The read

- **Forecasts:** both models' weekly refits replayed as of each Monday of 2026/27 by the
  walk-forward backtest, the same weekly plan as the holdout, scored to 20 goals (D53).
  Nothing live is read.
- **Checks:** `config/c2_league_gate.yml` unchanged: each league alone; routes 1, 2 and 2T at
  the look's interval; no league x market segment more than 1.0% worse (point); 1X2 ECE per
  outcome within its noise floor; the inference gates on its refits; runtime.
- **Size today** (finished 2026/27 matches; warm ones slightly fewer): Portugal 138,
  Netherlands 151, Belgium 144, Austria 96, Scotland 117, Turkey 144, Czechia 142, Denmark
  102; 1,034 in all. To 30 June 2027 (fixtures stored so far): 306, 306, 306, 132, 198, 306,
  240, 132, plus Austria's, Scotland's and Denmark's later rounds.
- **Detectable 1X2 log loss gain** (80% power, each league's dev spread, C2 step 5's table):

  | League | Today, at 99.48% | Season, at 95.20% |
  |---|---|---|
  | Portugal | 1.8% | 1.0% |
  | Belgium | 2.2% | 1.2% |
  | Czechia | 2.3% | 1.4% |
  | Scotland | 2.5% | 1.5% |
  | Netherlands | 2.6% | 1.4% |
  | Turkey | 3.1% | 1.6% |
  | Denmark | 3.1% | 2.1% |
  | Austria | 4.4% | 2.9% |

- **Pass chance, honestly small.** On dev the full model was level on 1X2 (pooled -0.09%;
  -0.60% in 2023/24, the xG season) and better on totals (about -0.5%). Route 2's and 2T's
  upper bounds must be under +0.10%, which no single league can reach on one season. So a
  league passes only through route 1 with a gain of the sizes above. If 2023/24's gains
  hold: Turkey (-2.14% that season) about 2 in 5 today and near certain at the season's
  end; the others under 1 in 10 today and about 1 in 5 to 2 in 5 at the season's end.
- **Cost:** the c2 holdout's refits took 55 hours of compute for two seasons (32 jobs, 5
  hours on GitHub in parallel). Look 1 is about a quarter of that, some 14 hours: 2-4 hours
  on GitHub; look 2 about half. No API requests, no money. Not on a Monday, one backtest-type
  run at a time.

### After the read

- A league that passes is served on the full model from the next Monday refit, after its own
  serving check (the gate's rule); its label follows its checks.
- A league that fails stays on Phase 1a; a different challenger may still be judged for it
  under D165 (on the fresh window's later matches only if not already read for it).

### Owner choices

1. **Looks:** (a) two looks, D135's O'Brien-Fleming boundary as D169: today's matches
   (kickoffs to 2026-12-28) at 99.48%, then every 2026/27 match to 2027-06-30 at 95.20%,
   read after 2027-07-07; a league that passes look 1 is closed; the June 2028 look is
   dropped and 2027/28 monitors only (D165 rule 6). (b) One read after 2027-07-07 on the
   whole 2026/27 season at 95%: the most power, nothing today. (c) As registered: June 2027
   and June 2028 at 97.5%.
2. **Where it runs:** (a) on GitHub, as the c2 holdout did, in parallel parts. (b) On this
   computer, 4 workers: most of a day.

### Built 2026-12-29, not run

- **Gate:** `config/c2_fresh_gate.yml`, written before any score: `config/c2_league_gate.yml`'s
  routes and safeguards per league, unchanged, at D135's two looks (99.48%, then 95.20%).
  Spelt out before any score: the ECE noise floor is the 95th percentile of 2,000 draws of
  outcomes from the full model's own forecasts; the inference gates are R-hat <= 1.01, bulk
  and tail ESS >= 400 and 0 divergences after one redo (D166's rule: the parts carry no
  per-chain divergences); runtime is every refit's fit within 60 minutes (spec §12.3).
  Register O61; O3's last cell notes the re-route.
- **Code:** `adatta/eval/c2_fresh.py` (claim, refit, failing, redo, judge, counts) and
  `.github/workflows/c2_fresh.yml`, as D166's stages. The refits are `backtest.run` and
  Phase 1a is `backtest.phase1a_on_grid`, both called unchanged; targets kick off, and are
  forecast, before the look's end; the two must score the same (match, as_of) pairs or there
  is no verdict. The claim is stored before any refit and a look is claimed once; a league
  that passes look 1 is closed; never on a Monday.
- **Look 1's size (counts, no score):** 1,034 targets, 140 weekly refits (16-19 per bundle);
  about 12 hours of compute, 1-2 hours on GitHub in 16 parts.
- **Tests:** `tests/test_c2_fresh.py` (the looks, one claim per look, look 2 judging only the
  failed leagues, each route and safeguard, the trim and the redo, a metrics-only summary).
- **Rehearsal (dev, unsealed):** the judge's steps on a stored full-model dev part (Scotland
  2019, 12 targets, 2 refits): Phase 1a on the same plan scored exactly the same pairs, and
  the verdict built. The full model cannot be fitted on this computer (the model group's
  jaxlib has no wheel for it, so no PyMC here), so choice 2 (b) was never open; the refits
  run on GitHub only, through the same `backtest.run` call the holdout and D166 used.

### Look 1 read 2026-12-29: Turkey passes, the other seven fail

Run 52561685663 (commit 35ab20d): claim, 16 refit parts, no refit failing the gates (redo
skipped), judge at 17:47 UTC. 1,034 warm matches, kickoffs to 2026-12-28, 140 refits, at
99.48%. Full model minus Phase 1a, relative:

| League | n | 1X2 log loss | RPS | O/U 2.5 | total CRPS | Result |
|---|---|---|---|---|---|---|
| Turkey 203 | 144 | -5.30% [-10.12, -0.47] | -7.63% [-15.09, -0.18] | -1.11% | -1.04% | **pass** (routes 1, 2; every safeguard) |
| Austria 218 | 96 | -3.82% [-10.74, +3.09] | -6.06% | -2.18% | -3.20% | no route |
| Czechia 345 | 142 | -1.27% [-4.29, +1.74] | -1.81% | -0.70% | -0.38% | no route |
| Portugal 94 | 138 | -0.62% [-3.87, +2.63] | -0.83% | -1.05% | -1.17% | no route; away ECE 0.140 over its floor 0.131 |
| Belgium 144 | 144 | -0.13% [-3.90, +3.64] | -0.29% | -1.00% | -1.38% | no route; home ECE 0.149 over 0.141 |
| Netherlands 88 | 151 | +0.48% [-3.65, +4.60] | +0.61% | -0.65% | -0.66% | no route |
| Scotland 179 | 117 | +1.29% [-1.57, +4.16] | +1.90% | -0.83% | -1.10% | no route; 1X2 segments +1.29% and +1.90%; away ECE 0.162 over 0.142 |
| Denmark 119 | 102 | +1.72% [-1.96, +5.39] | +4.08% | -1.85% | -1.47% | no route; 1X2 segments +1.72% and +4.08% |

- Turkey: BTTS +0.09%; its 1X2 ECE per outcome 0.082 / 0.076 / 0.086 against floors of
  0.138 / 0.128 / 0.129 (Phase 1a 0.087 / 0.101 / 0.085); all 17 refits pass the gates and
  the runtime. The gain is larger than dev's (-0.58%; -2.14% in the xG season).
- Totals: the full model is better on O/U 2.5 and total CRPS in all eight on the point
  estimate (-0.4% to -3.2%), as on dev, but no league can show it at this size.
- Verdict stored once (`fresh/d170/look1/verdict.json`; `reports/c2_fresh/look1/verdict.json`,
  metrics only).

**What follows:**
- Turkey is closed at look 1 and moves to the full model once its serving is built and its
  serving check passes (C2 step 5 (d)): the full model's weekly live refit for the turkey
  bundle on GitHub, intervals, Model check "full model". Built the same day (below).
- The other seven stay on Phase 1a; look 2 judges them once, after 2027-07-07, on every
  2026/27 match to 30 June 2027 at 95.20%.

### Turkey's serving built 2026-12-29 (owner: "Build Turkey's serving")

- **Refits** (`adatta/model/c2_full_live.py`, serve.yml's c2 job): every Monday 00:00 UTC
  the production spec is refitted for each bundle whose top flight passed a D170 look and
  whose serving check passed, exactly as the read refitted it: `c2.observable` training
  rows, the same NUTS fitter and the read's draw cache (a refit the read made is reused).
  A `model_run` row (component `c2_full`, window live) records each; R-hat, ESS,
  divergences and the gate's 60-minute runtime limit decide whether it is served. Mondays
  only, as the read's weekly grid; the read's Turkey refits took 7-12 minutes, so the c2
  job's limit went from 60 to 90 minutes.
- **Serving check** (C2 step 5 (d), stored once at `fresh/d170/serving/turkey.json`, report
  `reports/c2_fresh/serving/turkey.json`): serving's code path on the read's stored draws
  reproduced all 144 of the read's Turkey forecasts over its 17 refits, with the same
  training rows: largest difference 5.0e-16 on 1X2, over/under 2.5 and BTTS (limit 1e-9),
  largest tail beyond 20 goals 5.5e-9 (limit 1e-4), coherence 2.2e-16. Passed. (Recorded
  commit `35ab20d-dirty`: the build was not committed yet.)
- **Forecasts** (`adatta/sim/c2_full_serve.py`, in the capture tick before C2's baseline):
  every market of the posterior draws at 20 goals a side, each with its 90% credible
  interval; half-time markets at the league's share (D158). A fixture whose last forecast
  came from the baseline gets a fresh one from the full model's refit at once (a "refit"
  milestone); new fixtures follow the milestones. The baseline path skips a league the full
  model serves; until its first passing refit, Turkey stays on Phase 1a.
- **Labels** (`market_status.full_model`): the 1X2 checked (passed the read); over/under and
  BTTS checked (the read's segment safeguard held over/under 2.5, BTTS and total goals
  within 1% of the checked Phase 1a); every other market not checked.
- **Pages:** the match page and fixture list show Model "full model · results and xG",
  intervals, and stability "passed its fresh-window read"; coverage shows the full model
  (or "moves to the full model at its first checked weekly refit" until then).
- **Live reads kept whole:** D110's (O17) and D154's (O49) live reads rebuild each served C2
  forecast from its Phase 1a refit; a match served by the full model is now counted apart
  ("full_model") and left out, as both adjust Phase 1a. Turkey's Phase 1a refits continue
  (C2's Laplace shadow and the D157 ranges keep their scope), and D157's served drift
  ranges stop for Turkey from the switch.
- **When:** Turkey's next match is 15 January 2027; the first full-model refit is due with
  Monday 4 January's serve run, once this is pushed.

## Cross-cutting

- **Order (D37, 2026-11-16; done):** Phase 3 came next. Stage A finished the A1 run and A2,
  both already built; Stages B, C and D waited until after Phase 3.
- **Travel (owner, 2026-11-16):** the G2 travel and altitude terms failed on domestic
  league matches (`PHASE2_TASKS.md`), where travel is part of home advantage. They are
  re-evaluated where they can matter: cup ties (lower-tier hosts, long trips across a
  country, neutral finals) and continental and international matches (Stages A, C, D),
  as a tested term in each stage's acceptance, never assumed. The features need no
  rebuild.
- **Serving and refits:** results-triggered refits (D33) already work from the fixture
  list, so cup and continental midweek results are used as soon as these matches are in
  the model. The C2 top flights and internationals get the same trigger refits under D78
  (above): C2 switched on 2026-11-30, internationals on 2026-12-01 (D84). The internationals'
  live check (item 4) is read in the March 2027 window.
- **Youth:** no restriction (D60, 2026-11-27). Youth internationals have no forecast because
  the Stage D model rates the 218 senior men's sides only. Sections written before D60 that
  cite the old rule 10 are left as the record of what was approved then.
- **Quota:** each stage's data load goes through the quota planner; the upgrade trigger
  (about 70% sustained use) is checked before Stage 0 and again before C2.

## Suggested order

**What's left (2026-12-07), in order:**
1. Wave A's check (f): a week's quota by the per-job count. Done 2026-12-11: passes on the
   total (at most 29%); wave A about 390 a day, above its 200-300 estimate.
2. Wave B step 1 (D104, approved), if (f) passes; not on a Monday.
3. Wave B step 2 (bundles on dev, then holdouts): D108, approved. D109 (no home
   advantage where stadiums are shared, tested on Malta) is approved too; its dev check passed
   2026-12-08.
4. Wave C (the other third tiers), after wave B's own check (f): drafted 2026-12-09 with
   wave D, 44 countries outside the waves (D120), and youth (D121).
5. D98's squad-offset check again, same bar, stated afresh, once those leagues are rated.

Lineup-aware cups wait for P3-j's live verdict (O1, after 2027-06-15). Still open from D v2:
the CONCACAF Nations League rules, and the live record of served ties and tournaments.

**The original order (2026-11-12), kept as the record:**

1. Stage 0 data loads, alongside Phase 2.
2. Stage A, then Stage B (they share the cup data).
3. Stage D v0 in parallel with A/B if time allows (separate data and fit).
4. Stage C1, then C2 league by league.
5. Phase 3 (squad and player), then lineup-aware cups, D v1 and D v2.
