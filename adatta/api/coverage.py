"""Competition coverage (spec §16.7, the §16.6 view; D92): per competition the onboarding
checklist, the capability grid from `competition_source_capability` (§3.4), what is stored,
the serving model and its refit, and Q_league status with the bridge count. All 79 stored
competitions, grouped by the config file that loads them. Read-only; 0 API-Football
requests (an audit is a command, shown, never run from here)."""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from adatta.adapters.normalize import FINISHED
from adatta.api import schemas as sc
from adatta.api import views
from adatta.config import Competition, load_competitions
from adatta.db import models

REFRESH_S = 3600
CAPS = ("has_lineups", "has_player_match_stats", "has_shot_stats", "has_xg", "has_corners_data",
        "has_cards_data", "has_half_split_stats", "has_referee_history",
        "has_substitution_timestamps")  # fmt: skip
CAP_LABEL = {"has_lineups": "Lineups", "has_player_match_stats": "Player stats",
             "has_shot_stats": "Shots", "has_xg": "xG", "has_corners_data": "Corners",
             "has_cards_data": "Cards", "has_half_split_stats": "Half split",
             "has_referee_history": "Referee",
             "has_substitution_timestamps": "Sub times"}  # fmt: skip
NEVER = ("has_attendance_data", "has_event_coordinates", "has_physical_load_data")
UEFA_REFS = ("2", "3", "848")  # Champions League, Europa League, Conference League
BRIDGE_SEASONS = 3
BRIDGED_MIN = 30  # matches against other leagues' clubs over BRIDGE_SEASONS: "bridged"
Q_LEAGUE = ("Not in the production model: C1 (strength across leagues) has not passed its "
            "holdout; its European forecasts are shown as trials (D111). The bridge count is the "
            "data such a term learns from.")  # fmt: skip
# the config files that load competitions, with the group each one is (in display order)
GROUPS: tuple[tuple[str, str, str], ...] = (
    ("config/competitions.yml", "Five bundles", "the five leagues' top two divisions"),
    ("config/competitions.yml", "Domestic cups", "the five countries' cups"),
    ("config/competitions.yml", "UEFA", "UEFA club competitions"),
    ("config/c2_competitions.yml", "C2 top flights", "eight further top flights"),
    ("config/c2_history.yml", "C2 second tiers", "history for the C2 bundles"),
    ("config/tier3_competitions.yml", "Third tiers", "history for cup ties"),
    (
        "config/p6a_competitions.yml",
        "Phase 6 wave A",
        "League Two, Malta's two tiers and nine further top flights (D102)",
    ),
    ("config/p6a_history.yml", "Phase 6 wave A second tiers", "history for wave A's bundles"),
    (
        "config/p6b_competitions.yml",
        "Phase 6 wave B",
        "the 25 remaining European top flights (D104)",
    ),
    ("config/p6b_history.yml", "Phase 6 wave B second tiers", "history for wave B's bundles"),
    ("config/national_competitions.yml", "National teams", "senior national-team competitions"),
    (
        "config/women_competitions.yml",
        "Women's national teams",
        "women's national-team competitions",
    ),
    (
        "config/youth_national_competitions.yml",
        "Youth national teams",
        "28 men's youth national-team competitions (D160)",
    ),
    (
        "config/wclub_competitions.yml",
        "Women's club leagues",
        "24 women's top flights (D119)",
    ),
    (
        "config/wclub_history.yml",
        "Women's club second tiers",
        "history for two women's leagues (D119)",
    ),
    (
        "config/youth_competitions.yml",
        "Youth club leagues",
        "13 youth and reserve leagues (D121)",
    ),
    (
        "config/p6d_competitions.yml",
        "Phase 6 wave D",
        "19 top flights of the Americas (D120)",
    ),
    ("config/p6d_history.yml", "Phase 6 wave D second tiers", "history for wave D's bundles"),
    (
        "config/p6e_competitions.yml",
        "Phase 6 wave D, second half",
        "25 top flights of Asia, Africa and Europe (D120)",
    ),
    (
        "config/p6e_history.yml",
        "Phase 6 wave D, second half second tiers",
        "history for the second half's bundles",
    ),
    (  # D152: live capture of 30 history leagues above, so each keeps its history group here
        "config/tier2_competitions.yml",
        "Second divisions, live",
        "30 second divisions that passed their own holdout, fixtures and results only (D152)",
    ),
    (  # D158 parts 3-4: the 39 that failed, captured live the same way (served blended)
        "config/tier2_failed_capture.yml",
        "Second divisions, live (blended)",
        "39 second divisions that failed their own holdout, fixtures and results only (D158)",
    ),
    ("config/regional_cups.yml", "Regional cups", "senior men's regional cups (D116)"),
    ("config/calendar_competitions.yml", "Calendar only", "fixture calendars for congestion"),
    ("config/baseline_cups.yml", "Baseline countries' cups", "the data check of D130 Part B"),
)
NOT_SERVED = {
    "C2 second tiers": "Not forecast: history in its C2 bundle, so a promoted club arrives "
                       "with its record (D49).",
    "UEFA": "Trial forecasts only, between clubs of the 13 leagues (C1 v3, D111): not proven, "
            "and judged live by O4.",
    "Women's national teams": "Not forecast: no women's model has passed its checks yet "
                              "(D117, D118, D138, D147).",
    "Women's club leagues": "Not forecast: did not pass its holdout; retested live (O40).",
    "Women's club second tiers": "Not forecast: history for its league (D119).",
    "Youth club leagues": "Not forecast: did not pass its holdout; retested live from "
                          "2027-01-11 (O42).",
    "Phase 6 wave D": "Not forecast: did not pass its holdout; retested live from 2027-01-25 "
                      "(O43).",
    "Phase 6 wave D second tiers": "Not forecast: history for its league (D120).",
    "Phase 6 wave D, second half": "Not forecast: did not pass its holdout; retested live from "
                                   "2027-02-08 (O44).",
    "Phase 6 wave D, second half second tiers": "Not forecast: history for its league (D120).",
    "Third tiers": "Not forecast: did not pass its holdout; retested live (O41).",
    "Calendar only": "Never modelled: loaded for the fixture calendar only (congestion, §6.2).",
    "Baseline countries' cups": "D151's cup model on its league's latest refit, blended with "
                                "the tie class's base rates (D158 part 5); every market "
                                "labelled failed, being improved.",
    "Not in a config": "Not modelled, and no config file loads it now.",
}  # fmt: skip
BLENDED = ("Failed its holdout: Phase 1a blended with the league's base rates (model weight "
           "{w:.2f}, fitted on dev seasons), every market labelled failed (D158); being "
           "improved.")  # fmt: skip
FULL = ("The full model (Phase 1b's production spec, results and xG), with intervals: passed "
        "its fresh-window read against Phase 1a (D170).")  # fmt: skip
FULL_WAITING = ("Passed its fresh-window read (D170): moves to the full model at its first "
                "checked weekly refit; Phase 1a point fits until then.")  # fmt: skip
RETESTED = ("Failed its holdout, then passed its retest on the matches after it (D169): "
            "Phase 1a alone, no base-rate blend; the 1X2 checked, each goals market as its "
            "retest judged it.")  # fmt: skip
WAITING = ("{model} passed its holdout against base rates. Forecasts start when its live capture "
           "is switched on (docs/BEYOND_LEAGUES_PLAN.md).")  # fmt: skip
LIVE_WAITING = ("{model} passed its holdout against base rates. Captured live; forecasts start "
                "after its first Monday refit.")  # fmt: skip
PLAY_OFFS = "Not forecast: play-offs, stored apart from the league the model covers."
TIER2_FAILED = ("Not forecast: did not pass its own holdout as a second division (D152, "
                "2026-12-23); one retest after 2028-07-01 (O47).")  # fmt: skip
TIER2_UNRECORDED = "Passed its own holdout (D152); its champion row is not recorded yet."
APART = (
    "Trial forecasts (D155): play-offs between two sides of its league's Phase 1a fit, "
    "marked as trials and kept out of Bets and Edge; read once after 2027-07-01 (O50)."
)
TIER2_WAITING = ("{model} passed its own holdout (D152). Captured for fixtures and results since "
                 "2026-12-23; forecasts start after its first Monday refit.")  # fmt: skip
APART_WAITING = ("Trial forecasts (D155) start when its league's Phase 1a fit is served; "
                 "read once after 2027-07-01 (O50).")  # fmt: skip
HISTORY = "Not forecast: history for the leagues it feeds."
# stored as history or for the calendar only: no model of its own, so no prior or refit
NO_MODEL = ("C2 second tiers", "Phase 6 wave A second tiers", "Phase 6 wave B second tiers",
            "Women's club second tiers", "Phase 6 wave D second tiers",
            "Phase 6 wave D, second half second tiers", "Calendar only")  # fmt: skip


def group_of(c: Competition, file: str) -> str:
    if file == "config/competitions.yml":
        if c.country == "Europe":
            return "UEFA"
        return "Domestic cups" if str(c.tier) == "cup" else "Five bundles"
    return next(g for f, g, _ in GROUPS if f == file)


def configs(root: Path = Path(".")) -> dict[str, tuple[str, str, Competition]]:
    """Provider league id -> (group, config file, its row), from the files capture and
    backfill load. The first file that lists an id wins (GROUPS order)."""
    out: dict[str, tuple[str, str, Competition]] = {}
    for file in dict.fromkeys(f for f, _, _ in GROUPS):
        p = root / file
        if not p.exists():
            continue
        for c in load_competitions(p):
            out.setdefault(str(c.league_id), (group_of(c, file), file, c))
    return out


# ------------------------------------------------------------------------------- queries


def capability_rows(session: Session) -> list[tuple[int, int, str, str, float | None, datetime]]:
    """Open rows only (valid_to NULL): (competition_id, season year, capability, status,
    ratio, last audited)."""
    K, S = models.CompetitionSourceCapability, models.Season
    return [(int(c), int(y), str(cap), str(st), r, a) for c, y, cap, st, r, a in session.execute(
        select(K.competition_id, S.year, K.capability, K.status, K.coverage_ratio,
               K.last_audited_at)
        .join(S, S.season_id == K.season_id).where(K.valid_to.is_(None))).all()]  # fmt: skip


def stored_counts(session: Session) -> dict[tuple[int, int], dict[str, int]]:
    """(competition_id, season year) -> counts of stored rows."""
    M, S, R = models.Match, models.Season, models.MatchResult
    T, F = models.TeamMatchStat, models.FixtureSnapshot
    out: dict[tuple[int, int], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    base = select(S.competition_id, S.year).join(M, M.season_id == S.season_id)
    for c, y, n, fin in session.execute(
        base.add_columns(func.count(M.match_id),
                         func.count(M.match_id).filter(M.status.in_(FINISHED)))
        .group_by(S.competition_id, S.year)):  # fmt: skip
        out[(c, y)]["matches"], out[(c, y)]["finished"] = int(n), int(fin)
    queries = {
        "results": select(R.match_id).where(R.superseded_at.is_(None)),
        "team_stats": select(T.match_id).where(T.superseded_at.is_(None)),
        "xg": select(T.match_id).where(T.superseded_at.is_(None), T.xg.is_not(None)),
        "referee": select(F.match_id).where(F.referee.is_not(None)),
        "lineups": select(models.LineupSnapshot.match_id),
    }
    for key, q in queries.items():
        ids = q.distinct().subquery()
        for c, y, n in session.execute(
            select(S.competition_id, S.year, func.count(ids.c.match_id))
            .join(M, M.season_id == S.season_id).join(ids, ids.c.match_id == M.match_id)
            .group_by(S.competition_id, S.year)):  # fmt: skip
            out[(c, y)][key] = int(n)
    for cs, n in views.market_counts(session).items():  # counts only, read in market.py
        out[cs]["odds"] = n
    return {k: dict(v) for k, v in out.items()}


def bridges(session: Session) -> tuple[dict[int, int], list[int]]:
    """competition_id -> UEFA matches its clubs played against clubs of another league in
    the last BRIDGE_SEASONS seasons with UEFA matches. A club's league in a season is the
    domestic league (tier 1-3) where it played most matches."""
    M, S, C = models.Match, models.Season, models.Competition
    league = (select(S.year, S.competition_id, M.home_team_id, M.away_team_id)
              .join(M, M.season_id == S.season_id).join(C, C.competition_id == S.competition_id)
              .where(C.tier.in_(("1", "2", "3")), C.is_national.is_(False)))  # fmt: skip
    n: Counter[tuple[int, int, int]] = Counter()
    for y, comp, h, a in session.execute(league):
        n[(int(y), int(h), int(comp))] += 1
        n[(int(y), int(a), int(comp))] += 1
    home: dict[tuple[int, int], tuple[int, int]] = {}
    for (y, t, comp), k in n.items():
        if k > home.get((y, t), (0, 0))[0]:
            home[(y, t)] = (k, comp)
    uefa = session.execute(
        select(S.year, M.home_team_id, M.away_team_id).join(M, M.season_id == S.season_id)
        .join(C, C.competition_id == S.competition_id).where(C.source_ref.in_(UEFA_REFS))
    ).all()  # fmt: skip
    years = sorted({int(y) for y, _, _ in uefa})[-BRIDGE_SEASONS:]
    out: Counter[int] = Counter()
    for y, h, a in uefa:
        if int(y) not in years:
            continue
        lh, la = home.get((int(y), int(h))), home.get((int(y), int(a)))
        if lh and la and lh[1] != la[1]:
            out[lh[1]] += 1
            out[la[1]] += 1
    return dict(out), years


# ------------------------------------------------------------------------------- the view


@dataclass(frozen=True)
class Comp:
    """A competition row as plain values (cached across requests and sessions)."""

    competition_id: int
    source_ref: str
    name: str
    country: str
    tier: str
    level: str
    is_national: bool


@dataclass
class Coverage:
    ctx: views.Context
    root: Path = Path(".")
    _at: float = 0.0
    _data: dict[str, Any] = field(default_factory=dict)

    def data(self, session: Session, now: datetime) -> dict[str, Any]:
        if not self._data or time.monotonic() - self._at > REFRESH_S:
            self._data = _gather(session, self, now)
            self._at = time.monotonic()
        return self._data


def _gather(session: Session, cov: Coverage, now: datetime) -> dict[str, Any]:
    from adatta.api import ops
    from adatta.eval import c2
    from adatta.sim import player_profile as pp

    C = models.Competition
    comps = [Comp(*r) for r in session.execute(
        select(C.competition_id, C.source_ref, C.name, C.country, C.tier, C.level, C.is_national)
        .order_by(C.country, C.tier, C.name)).all()]  # fmt: skip
    caps: dict[tuple[int, int], dict[str, tuple[str, float | None, datetime]]] = defaultdict(dict)
    for c, y, cap, st, r, a in capability_rows(session):
        caps[(c, y)][cap] = (st, r, a)
    champs = {(r.area, r.bundle): r for r in ops.champions(session, cov.ctx, now)}
    from adatta.model import blend
    from adatta.sim import c2_serve

    # every Phase 1a family after C2: league -> (bundle, champion row), and every league of
    # its bundles, history included, -> bundle
    waves: dict[int, tuple[str, sc.OpsChampion]] = {}
    members: dict[int, str] = {}
    blended: dict[int, tuple[str, float]] = {}  # D158 part 2: league -> (bundle, model weight)
    for fam in c2_serve.families()[1:]:
        conf, bundle_of, champions = fam.served(session)
        bf = blend.families().get(fam.name)  # every recorded weight, captured or not
        for lg, prow in (blend.provisional(session, bf) if bf else {}).items():
            if lg not in bundle_of:
                blended[int(lg)] = (prow.manifest["bundle"], float(prow.manifest["w"]))
        live = ops._latest_live(session, fam.component, fam.model)
        for b, ids in conf.bundles.items():
            for lg in ids:
                members.setdefault(int(lg), b)
        for lg, b in bundle_of.items():
            run = champions[lg]
            row = ops._row(fam.name, b, run.model_name, run.created_at, live.get(b), now)
            waves[int(lg)] = (b, row)
    try:
        appearances = set(pp.groups(cov.ctx.store))
    except Exception:  # a store without a listing: say unknown rather than fail the page
        appearances = set()
    br, years = bridges(session)
    return {
        "comps": comps,
        "caps": caps,
        "stored": stored_counts(session),
        "configs": configs(cov.root),
        "champs": champs,
        "waves": waves,
        "blended": blended,
        "retested": _retested(cov.ctx.store),
        "full": _full(session, cov.ctx.store),
        "members": members,
        "c2": c2.load_config().bundles,
        "tier2": tier2_leagues(),
        "captured": captured_leagues(cov.root),
        "appearances": appearances,
        "bridges": br,
        "bridge_years": years,
        "projections": projections(session, now),
    }


PROJECTION_DAYS = 14
NOT_STARTED = ("NS", "TBD")


def projections(session: Session, now: datetime, days: int = PROJECTION_DAYS
                ) -> dict[int, sc.CoverageProjection]:  # fmt: skip
    """Per competition with a not-started match in the next `days`: how many have a stored
    forecast, and the label their 1X2 rows were written with (a null label is a checked
    market written before D158). The most common label wins; a tie goes to the weaker."""
    from datetime import timedelta

    M, S, MP = models.Match, models.Season, models.MarketProjection
    end = now + timedelta(days=days)
    fixtures: dict[int, set[int]] = defaultdict(set)
    for cid, mid in session.execute(
        select(S.competition_id, M.match_id).join(S, S.season_id == M.season_id)
        .where(M.kickoff_time >= now, M.kickoff_time < end, M.status.in_(NOT_STARTED))
    ):  # fmt: skip
        fixtures[int(cid)].add(int(mid))
    ids = [m for ms in fixtures.values() for m in ms]
    label: dict[int, str] = {}
    for i in range(0, len(ids), 1000):
        for mid, st in session.execute(
            select(MP.match_id, MP.status).distinct()
            .where(MP.match_id.in_(ids[i : i + 1000]), MP.market_type == "1X2")
        ):  # fmt: skip
            st = st or "checked"
            if WEAKER.index(st) > WEAKER.index(label.get(int(mid), "checked")):
                label[int(mid)] = st
            else:
                label.setdefault(int(mid), st)
    out: dict[int, sc.CoverageProjection] = {}
    for cid, ms in fixtures.items():
        tags = Counter(label[m] for m in ms if m in label)
        top = max(tags.items(), key=lambda x: (x[1], WEAKER.index(x[0])))[0] if tags else "none"
        out[cid] = sc.CoverageProjection(status=top, fixtures=len(ms),
                                         forecast=sum(tags.values()), days=days)  # fmt: skip
    return out


WEAKER = ("checked", "not_checked", "failed")  # order: a weaker label wins a tie


def captured_leagues(root: Path = Path(".")) -> frozenset[str]:
    """Provider league ids the live capture loads (the files of adatta.cli.CAPTURE_FILES)."""
    from adatta.cli import CAPTURE_FILES

    return frozenset(str(c.league_id) for f in CAPTURE_FILES if (root / f).exists()
                     for c in load_competitions(root / f))  # fmt: skip


def tier2_leagues() -> dict[int, bool]:
    """D152's judged second divisions, every regional group: league -> passed its holdout."""
    from adatta.model import tier2_live

    passed = tier2_live.passed_leagues()
    every = {lg for d in tier2_live.load_config().division_of.values() for lg in d.second}
    return {lg: lg in passed for lg in every}


def _retested(store: Any) -> dict[int, dict[str, Any]]:
    """D169's passed leagues; none when the store has no ledger."""
    from adatta.eval import fresh_retest

    try:
        return fresh_retest.checked(store)
    except Exception:  # a store without the ledger: the page still shows
        return {}


def _full(session: Session, store: Any) -> dict[int, bool]:
    """D170's passed C2 top flights -> whether the full model serves them yet."""
    from datetime import UTC, datetime

    from adatta.model import c2_full_live
    from adatta.sim import c2_full_serve

    try:
        on = c2_full_serve.active(session, store, datetime.now(UTC))
        return {lg: lg in on for lg in c2_full_live.passed(store)}
    except Exception:  # a store without the ledger: the page still shows
        return {}


def _serving(c: Comp, group: str, d: dict[str, Any], bundles: dict[str, list[int]],
             ) -> tuple[str | None, sc.OpsChampion | None, str]:  # fmt: skip
    """(bundle, the champion row, what serves it)."""
    from adatta.model import national

    ref = int(c.source_ref) if c.source_ref.isdigit() else -1
    if ref in d.get("blended", {}) and ref in d.get("retested", {}):  # D169
        b, _ = d["blended"][ref]
        return b, None, RETESTED
    if ref in d.get("blended", {}):  # D158 part 2
        b, w = d["blended"][ref]
        live = c.source_ref in (d.get("captured") or captured_leagues())
        return b, None, BLENDED.format(w=w) + (
            " Forecast once its weekly refit runs." if live else
            " Forecast once it is captured live (D158 parts 3-4).")  # fmt: skip
    for b, ids in bundles.items():
        if ref in ids:
            ch = d["champs"].get(("five", b))
            return b, ch, f"The champion ({ch.model if ch else 'none'}), Phase 1b, with intervals."
    tier2 = d.get("tier2", {})
    if ref in tier2:  # D152: a second division judged as its own league
        if ref in d.get("waves", {}):
            b, ch = d["waves"][ref]
            if ch.refit_as_of is None:
                return b, ch, TIER2_WAITING.format(model=ch.model)
            return b, ch, (f"Phase 1a point fits ({ch.model}): passed its holdout against base "
                           "rates, fitted with its top flight.")  # fmt: skip
        member = d.get("members", {}).get(ref)
        return member, None, TIER2_UNRECORDED if tier2[ref] else TIER2_FAILED
    for b, ids in d["c2"].items():
        if ref in [int(x) for x in ids[1:]]:
            return b, None, NOT_SERVED["C2 second tiers"]
        if ref == int(ids[0]) and ref in d.get("full", {}):  # D170
            ch = d["champs"].get(("C2", b))
            return b, ch, (FULL if d["full"][ref] else FULL_WAITING)
        if ref == int(ids[0]):
            ch = d["champs"].get(("C2", b))
            return b, ch, (f"Phase 1a point fits ({ch.model}): the full model was not proven "
                           "better here (D54)." if ch and ch.model != "not served"
                           else "Not served yet.")  # fmt: skip
    if ref in d.get("waves", {}):
        b, ch = d["waves"][ref]
        if ch.refit_as_of is None:
            live = c.source_ref in (d.get("captured") or captured_leagues())
            return b, ch, (LIVE_WAITING if live else WAITING).format(model=ch.model)
        return b, ch, (f"Phase 1a point fits ({ch.model}): passed its holdout against base "
                       "rates.")  # fmt: skip
    member = d.get("members", {}).get(ref)
    if group in ("Phase 6 wave A", "Phase 6 wave B"):
        return member, None, ("Not served: did not pass its holdout against base rates; "
                              "retested live (O14, O30).")  # fmt: skip
    if group == "National teams" or (group == "Regional cups" and national.regional_served()):
        ch = d["champs"].get(("national", "national"))
        return "national", ch, f"The national model ({ch.model if ch else 'none'})."
    if group == "Domestic cups":
        from adatta.eval import more_cups

        why = more_cups.pending_reason(ref)  # D130: captured, not served yet
        if why is not None:
            return more_cups.cups().get(ref), None, why
        tops = {comp.country: b for b, ids in bundles.items() for comp in d["comps"]
                if comp.source_ref == str(ids[0])}  # fmt: skip
        cup = tops.get(c.country)
        if cup:
            ch = d["champs"].get(("five", cup))
            return cup, ch, (f"The {cup.title()} champion, for ties between two of the bundle's "
                             "teams; other ties are not forecast.")  # fmt: skip
    from adatta.features.playoff_apart import apart

    if ref in apart():  # D155: no model of its own; its league's fit forecasts trials
        a = apart()[ref]
        ch = d.get("waves", {}).get(a.parent[0], (None, None))[1]
        return a.bundle, None, APART if ch is not None and ch.refit_as_of else APART_WAITING
    if group == "Third tiers" and member is None:
        return None, None, PLAY_OFFS
    fallback = HISTORY if group in NO_MODEL else "Not modelled."
    return member, None, NOT_SERVED.get(group, fallback)


def _utc(t: datetime) -> datetime:
    return t.astimezone(UTC) if t.tzinfo else t.replace(tzinfo=UTC)


def _cell(v: tuple[str, float | None, datetime] | None) -> sc.CoverageCell:
    if v is None:
        return sc.CoverageCell(status="not audited", ratio=None, audited_at=None)
    st, r, a = v
    return sc.CoverageCell(status=st, ratio=r, audited_at=_utc(a))


def _bridge(c: Comp, d: dict[str, Any]) -> sc.CoverageBridge | None:
    if c.is_national or c.tier not in ("1", "2", "3"):
        return None
    n = int(d["bridges"].get(c.competition_id, 0))
    label = "bridged" if n >= BRIDGED_MIN else "thin" if n else "none"
    return sc.CoverageBridge(matches=n, seasons=d["bridge_years"], label=label, q_league=Q_LEAGUE)


def _row(c: Comp, d: dict[str, Any], bundles: dict[str, list[int]]
         ) -> sc.CoverageRow:  # fmt: skip
    conf = d["configs"].get(c.source_ref)
    group = conf[0] if conf else "Not in a config"
    bundle, ch, serves = _serving(c, group, d, bundles)
    years = sorted({y for (cid, y) in d["stored"] if cid == c.competition_id})
    audited = sorted({y for (cid, y) in d["caps"] if cid == c.competition_id})
    last = audited[-1] if audited else None
    latest = d["caps"].get((c.competition_id, last), {}) if last is not None else {}
    when = [v[2] for (cid, _), xs in d["caps"].items() if cid == c.competition_id
            for v in xs.values()]  # fmt: skip
    st = [d["stored"].get((c.competition_id, y), {}) for y in years]
    return sc.CoverageRow(
        competition_id=c.competition_id, league_id=c.source_ref, name=c.name, country=c.country,
        tier=c.tier, level=c.level, is_national=c.is_national, group=group,
        config=conf[1] if conf else None, seasons=years, audited_seasons=audited,
        last_audited=_utc(max(when)) if when else None,
        latest_audited_season=last, latest=[_cap(k, latest.get(k)) for k in CAPS],
        matches=sum(x.get("matches", 0) for x in st),
        finished=sum(x.get("finished", 0) for x in st),
        bundle=bundle, serves=serves, champion=ch, bridge=_bridge(c, d),
        projection=d.get("projections", {}).get(c.competition_id) or sc.CoverageProjection(
            status="no_fixtures", fixtures=0, forecast=0, days=PROJECTION_DAYS),
    )  # fmt: skip


def _cap(k: str, v: tuple[str, float | None, datetime] | None) -> sc.CoverageCap:
    return sc.CoverageCap(capability=k, label=CAP_LABEL[k], cell=_cell(v))


def overview(session: Session, cov: Coverage, now: datetime) -> sc.CoverageList:
    d = cov.data(session, now)
    rows = [_row(c, d, cov.ctx.bundles) for c in d["comps"]]
    order = {g: i for i, (_, g, _) in enumerate(GROUPS)}
    rows.sort(key=lambda r: (order.get(r.group, 99), r.country, str(r.tier), r.name))
    return sc.CoverageList(
        generated_at=now, rows=rows,
        groups=[sc.CoverageGroup(name=g, about=a) for _, g, a in GROUPS],
        capabilities=[CAP_LABEL[k] for k in CAPS],
        never=[k.removeprefix("has_").replace("_", " ") for k in NEVER],
        bridged_min=BRIDGED_MIN,
    )  # fmt: skip


def detail(session: Session, cov: Coverage, now: datetime,
           competition_id: int) -> sc.CoverageDetail | None:  # fmt: skip
    d = cov.data(session, now)
    c = next((x for x in d["comps"] if x.competition_id == competition_id), None)
    if c is None:
        return None
    row = _row(c, d, cov.ctx.bundles)
    years = sorted(set(row.seasons) | set(row.audited_seasons), reverse=True)
    seasons = []
    for y in years:
        s = d["stored"].get((competition_id, y), {})
        seasons.append(sc.CoverageSeason(
            year=y, cells=[_cap(k, d["caps"].get((competition_id, y), {}).get(k)) for k in CAPS],
            matches=s.get("matches", 0), finished=s.get("finished", 0),
            results=s.get("results", 0), team_stats=s.get("team_stats", 0), xg=s.get("xg", 0),
            odds=s.get("odds", 0), referee=s.get("referee", 0), lineups=s.get("lineups", 0),
            appearances=(c.source_ref, y) in d["appearances"],
        ))  # fmt: skip
    return sc.CoverageDetail(row=row, seasons=seasons, checklist=_checklist(row))


def _checklist(r: sc.CoverageRow) -> list[sc.CoverageStep]:
    cfg = r.config or "no config file"
    stored = set(r.seasons)
    extra = len(set(r.audited_seasons) - stored)  # audited seasons with no stored matches
    audit = (f"{len(stored & set(r.audited_seasons))} of {len(stored)} stored seasons audited"
             + (f" (and {extra} more with none stored)" if extra else "")
             + f", last on {r.last_audited:%Y-%m-%d}" if r.last_audited
             else "Never audited")  # fmt: skip
    ch = r.champion if r.champion is not None and r.champion.model != "not served" else None
    refit = ch is not None and ch.refit_as_of is not None
    judged = r.league_id.isdigit() and int(r.league_id) in tier2_leagues()  # D152
    needed = r.group not in NO_MODEL or judged
    live = r.league_id in captured_leagues()
    none = ("not needed: no model of its own" if not needed
            else "none: did not pass its holdout (D152)" if judged
            else "none: no model has passed")  # fmt: skip
    return [
        sc.CoverageStep(step="Adapter configuration", done=r.config is not None,
                        state=f"{cfg}, provider league {r.league_id}",
                        how=f"edit {cfg}" if r.config else "add a row to a config file"),
        sc.CoverageStep(step="Capability audit", done=bool(r.audited_seasons), state=audit,
                        how=f"uv run adatta audit --config {cfg} (about 4 requests per "
                            "competition-season)"),
        sc.CoverageStep(step="Capability flags", done=bool(r.audited_seasons),
                        state="as detected by the audit (above); declared flags only seed it",
                        how="a different status comes from a new audit, never an edit"),
        sc.CoverageStep(step="Initial prior", done=ch is not None, needed=needed,
                        state=f"the serving model's ({ch.model})" if ch else none,
                        how="set in the model's spec"),
        sc.CoverageStep(step="Refit tier", done=refit, needed=needed,
                        state="weekly (D11)" if refit
                        else "waiting for its first Monday refit" if ch and live
                        else "waiting for its live capture" if ch else none,
                        how="config/evaluation.yml and the serve workflows"),
        sc.CoverageStep(step="Bundle", done=r.bundle is not None, state=r.bundle or "none",
                        needed=r.group != "Calendar only",
                        how="config/evaluation.yml (five), config/*_bundles.yml (the rest)"),
    ]  # fmt: skip
