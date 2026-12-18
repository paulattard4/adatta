"""Fixture congestion calendar (spec §16.13, the §16.14 view; D97, docs/DASHBOARD_TASKS.md
"Fixture congestion calendar"). Read-only; no odds, no model; 0 API requests.

Rows are the teams of the leagues the served models forecast (D97 choice 1 (a)): the five
bundles' top flights and second tiers, and the eight C2 top flights, one league at a time.
Each team's fixtures in the next WINDOW from every stored competition (one provider team id
across them), with the days since its previous match and to its next, read across
competitions; the previous match may fall up to LOOKBACK before now.

The heavy list (D97 choice 2 (a)) is a stated density rule over the window's counted
matches, not a forecast: MIN_MATCHES or more within WITHIN, or two matches less than MIN_GAP
apart (kickoff to kickoff). No served forecast uses congestion: the Phase 2 context terms
were not promoted (D37), and the lineup offset failed on dev (D40).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from adatta.api import schemas as sc
from adatta.api import views
from adatta.db import models
from adatta.sim import serve

WINDOW = timedelta(days=14)
LOOKBACK = timedelta(days=14)  # the previous match, for the first fixture's rest
AFTER = timedelta(days=7)  # the next match after the window, for the last fixture's rest
MIN_MATCHES, WITHIN = 3, timedelta(days=8)
MIN_GAP = timedelta(hours=72)
RULE = (f"{MIN_MATCHES} or more matches within {WITHIN.days} days, or two matches less than "
        f"{MIN_GAP / timedelta(hours=1):.0f} hours apart (kickoff to kickoff), among the next "
        f"{WINDOW.days} days' matches")  # fmt: skip
SOURCE_ID = "api_football"
NOT_AVAILABLE = [
    sc.Unavailable(panel="Effect on the forecasts", reason="None: no served forecast uses "
                   "congestion. The Phase 2 context terms were not promoted (D37) and the "
                   "lineup offset failed on dev (D40). This page describes the fixture list."),
    sc.Unavailable(panel="International duty", reason="National-team call-ups of club players "
                   "are not captured, so no club row shows them."),
    sc.Unavailable(panel="Domestic cups outside the five C1 countries", reason="Not captured: "
                   "a row marked so may look emptier than the team's real schedule."),
]  # fmt: skip


def _utc(t: datetime) -> datetime:
    return t if t.tzinfo else t.replace(tzinfo=UTC)


def kind(tier: str, country: str, national: bool) -> str:
    if national:
        return "national team"
    if tier.isdigit():
        return "league"
    if tier == "cup":
        return "UEFA" if country == "Europe" else "other" if country == "World" else "domestic cup"
    return "other"


def served_leagues(ctx: views.Context) -> list[int]:
    """Provider ids of the leagues the fixtures page forecasts: the five bundles' leagues,
    the C2 top flights (each C2 bundle's first league) and Phase 6 waves A's and B's target
    leagues (`adatta.api.c2.leagues`)."""
    from adatta.api import c2 as c2v

    five = [lg for ls in ctx.bundles.values() for lg in ls]
    return five + [int(lg) for lg in c2v.leagues() if lg not in five]


@dataclass(frozen=True)
class Row:
    match_id: int
    kickoff: datetime
    status: str
    competition_id: int
    competition: str
    league_id: int
    kind: str
    home_id: int
    away_id: int
    home: str
    away: str


def _rows(session: Session, teams: set[int], since: datetime, until: datetime) -> list[Row]:
    M, S, C, T = models.Match, models.Season, models.Competition, models.Team
    H, A = T.__table__.alias("h"), T.__table__.alias("a")
    q = (select(M.match_id, M.kickoff_time, M.status, C.competition_id, C.name, C.source_ref,
                C.tier, C.country, C.is_national, M.home_team_id, M.away_team_id, H.c.name,
                A.c.name)
         .join(S, S.season_id == M.season_id).join(C, C.competition_id == S.competition_id)
         .join(H, H.c.team_id == M.home_team_id).join(A, A.c.team_id == M.away_team_id)
         .where(C.source_id == SOURCE_ID, M.kickoff_time >= since, M.kickoff_time <= until,
                or_(M.home_team_id.in_(teams), M.away_team_id.in_(teams)))
         .order_by(M.kickoff_time, M.match_id))  # fmt: skip
    return [Row(match_id=r[0], kickoff=_utc(r[1]), status=r[2], competition_id=r[3],
                competition=r[4], league_id=int(r[5]) if str(r[5]).isdigit() else -1,
                kind=kind(r[6], r[7], r[8]), home_id=r[9], away_id=r[10], home=r[11],
                away=r[12]) for r in session.execute(q)]  # fmt: skip


def _league_teams(session: Session, leagues: list[int]
                  ) -> tuple[list[tuple[int, str, str, str]], dict[int, set[int]]]:  # fmt: skip
    """The served leagues' competitions (id, name, country, tier), in the dashboard's order,
    and each one's teams: the sides of its latest season's matches."""
    C, S, M = models.Competition, models.Season, models.Match
    comps = session.execute(
        select(C.competition_id, C.name, C.country, C.tier, C.source_ref)
        .where(C.source_id == SOURCE_ID, C.source_ref.in_([str(x) for x in leagues]))
    ).all()  # fmt: skip
    if not comps:
        return [], {}
    ids = [c[0] for c in comps]
    latest = dict(session.execute(select(S.competition_id, func.max(S.year))
                                  .where(S.competition_id.in_(ids))
                                  .group_by(S.competition_id)).all())  # fmt: skip
    seasons = {sid: cid for sid, cid, year in session.execute(
        select(S.season_id, S.competition_id, S.year).where(S.competition_id.in_(ids)))
        if latest.get(cid) == year}  # fmt: skip
    teams: dict[int, set[int]] = defaultdict(set)
    for sid, h, a in session.execute(select(M.season_id, M.home_team_id, M.away_team_id)
                                     .where(M.season_id.in_(seasons))):  # fmt: skip
        teams[seasons[sid]] |= {h, a}
    order = sorted(((c[0], c[1], c[2], c[3]) for c in comps),
                   key=lambda c: views.competition_order(c[2], c[3], c[1]))  # fmt: skip
    return order, teams


def _counted(r: Row) -> bool:
    return r.status not in serve.NO_MATCH


def _fixtures(team: int, rows: list[Row], now: datetime, end: datetime,
              overridable: set[int]) -> list[sc.CongestionFixture]:  # fmt: skip
    mine = [r for r in rows if team in (r.home_id, r.away_id)]
    counted = [r for r in mine if _counted(r)]
    out = []
    for r in mine:
        if not now < r.kickoff <= end:
            continue
        before = [x for x in counted if x.kickoff < r.kickoff and x.match_id != r.match_id]
        after = [x for x in counted if x.kickoff > r.kickoff and x.match_id != r.match_id]
        ok = _counted(r)
        home = r.home_id == team
        out.append(sc.CongestionFixture(
            match_id=r.match_id, kickoff=r.kickoff, competition_id=r.competition_id,
            competition=r.competition, kind=r.kind, home=home,
            opponent=r.away if home else r.home, status=r.status, counted=ok,
            rest_before_days=round((r.kickoff - before[-1].kickoff) / timedelta(days=1), 2)
            if ok and before else None,
            rest_after_days=round((after[0].kickoff - r.kickoff) / timedelta(days=1), 2)
            if ok and after else None,
            overridable=r.league_id in overridable,
        ))  # fmt: skip
    return out


def heavy(fixtures: list[sc.CongestionFixture]
          ) -> tuple[str, float, list[sc.CongestionFixture]] | None:  # fmt: skip
    """The density rule on one team's window: the tightest MIN_MATCHES-match span within
    WITHIN, else the shortest gap under MIN_GAP; None when neither holds."""
    xs = [f for f in fixtures if f.counted]
    k = MIN_MATCHES
    spans = [(xs[i + k - 1].kickoff - xs[i].kickoff, i) for i in range(len(xs) - k + 1)]
    best = min(spans, default=None)
    if best is not None and best[0] <= WITHIN:
        return "3 in 8 days", best[0] / timedelta(hours=1), xs[best[1] : best[1] + k]
    gaps = [(xs[i + 1].kickoff - xs[i].kickoff, i) for i in range(len(xs) - 1)]
    g = min(gaps, default=None)
    if g is not None and g[0] < MIN_GAP:
        return "under 72 h", g[0] / timedelta(hours=1), xs[g[1] : g[1] + 2]
    return None


def congestion_view(session: Session, ctx: views.Context, now: datetime,
                    competition_id: int | None = None,
                    team_id: int | None = None) -> sc.CongestionView:  # fmt: skip
    end = now + WINDOW
    comps, teams = _league_teams(session, served_leagues(ctx))
    every = set().union(*teams.values()) if teams else set()
    rows = _rows(session, every, now - LOOKBACK, end + AFTER)
    T = models.Team
    q = select(T.team_id, T.name, T.country).where(T.team_id.in_(every))
    info = {t: (n, c) for t, n, c in session.execute(q)} if every else {}
    cup_countries = {c for c, in session.execute(
        select(models.Competition.country).where(models.Competition.tier == "cup",
                                                 models.Competition.country.not_in(
                                                     ("Europe", "World"))).distinct())}  # fmt: skip
    overridable = set(ctx.league_bundle) - set(ctx.pending_cups)  # D130: never forecast
    fx = {t: _fixtures(t, rows, now, end, overridable) for t in every}
    picked = {t: h for t in every if (h := heavy(fx[t])) is not None}
    leagues = []
    for cid, name, country, tier in comps:
        n = len({f.match_id for t in teams[cid] for f in fx[t]})
        leagues.append(sc.CongestionLeague(
            competition_id=cid, name=name, country=country, tier=tier,
            teams=len(teams[cid]), fixtures=n))  # fmt: skip
    shown = competition_id
    if team_id is not None and shown is None:
        shown = next((c for c, *_ in comps if team_id in teams[c]), None)
    if shown is None:
        shown = next((x.competition_id for x in leagues if x.fixtures), None)
    home_league: dict[int, int] = {}
    for cid, *_ in comps:  # a team is listed under its first served league in page order
        for t in teams[cid]:
            home_league.setdefault(t, cid)
    names = {c[0]: c[1] for c in comps}
    rows_out = []
    if shown is not None and shown in teams:
        for t in sorted(teams[shown], key=lambda t: info.get(t, ("", ""))[0]):
            name, country = info.get(t, (str(t), ""))
            rows_out.append(sc.CongestionTeam(team_id=t, name=name, country=country,
                                              cups_captured=country in cup_countries,
                                              fixtures=fx[t], heavy=t in picked))  # fmt: skip
    heavy_out = [
        sc.CongestionHeavy(team_id=t, team=info.get(t, (str(t), ""))[0],
                           competition_id=home_league[t], competition=names[home_league[t]],
                           rule=h[0], hours=round(h[1], 1), fixtures=h[2])
        for t, h in picked.items()
    ]  # fmt: skip
    heavy_out.sort(key=lambda h: (h.fixtures[0].kickoff, h.hours, h.team))
    return sc.CongestionView(
        generated_at=now, start=now, end=end, rule=RULE, leagues=leagues, competition_id=shown,
        focus_team_id=team_id, teams=rows_out, heavy=heavy_out, not_available=NOT_AVAILABLE,
    )  # fmt: skip
