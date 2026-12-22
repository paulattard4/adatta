"""D129 views: trial forecasts of play-offs between two modelled sides
(docs/BEYOND_LEAGUES_PLAN.md "Play-offs between two modelled sides"), from `playoff_trial`:
the fixture list's play-off rows (in their league's group) and the match view. Every one is
marked as a trial; bookmakers' prices may stand beside it with no gap marked; no edge, hit or
score is computed from it."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy.orm import Session

from adatta.api import schemas as sc
from adatta.api import views as v
from adatta.db import models
from adatta.features.playoff_apart import apart
from adatta.sim import playoff_trial as pt
from adatta.sim import serve
from adatta.sim.overrides import NOT_C1

UNAVAILABLE = [
    sc.Unavailable(panel="Edge", reason="A trial forecast is kept out of the edge analysis, "
                   "the bets and every score until its test is read (D129)."),
    sc.Unavailable(panel="Going through and half-time markets",
                   reason="Going through comes with D131; half-time markets are forecast for "
                          "league matches only."),
    sc.Unavailable(panel="Decomposition", reason="Not built for trial forecasts."),
    sc.Unavailable(panel="Squad", reason="Not shown for trial forecasts."),
    sc.Unavailable(panel="Override", reason=NOT_C1),
]  # fmt: skip


def _p(x: list[Any]) -> sc.Prob:
    if x[1] is None:
        return sc.Prob(p=x[0], point=True)
    return sc.Prob(p=x[0], lo=x[1], hi=x[2])


def selections(row: models.PlayoffTrial) -> list[sc.Selection]:
    return [sc.Selection(market=s[0], line=s[1], selection=s[2], prob=_p(s[3:]))
            for s in row.selections]  # fmt: skip


def headline(row: models.PlayoffTrial) -> sc.Headline:
    by = {(s.market, s.line, s.selection): s.prob for s in selections(row)}
    x = {s: by[("1X2", None, s)] for s in serve.RESULTS}
    return sc.Headline(milestone=row.milestone, home=x["home"], draw=x["draw"], away=x["away"],
                       over25=by.get(("OU", 2.5, "over")),
                       btts=by.get(("BTTS", None, "yes")))  # fmt: skip


def group_rows(session: Session, ids: list[int], group: str) -> dict[int, list[sc.Selection]]:
    """Per match, its latest trial forecast's selections of a switcher group."""
    out = {}
    for mid, rows in pt.stored(session, ids).items():
        mine = [s for s in selections(rows[-1]) if s.market in v.MARKET_GROUPS[group]
                and s.selection != "other"]  # fmt: skip
        if group == "score":
            mine.sort(key=lambda s: -s.prob.p)
        else:
            mine.sort(key=lambda s: s.line or 0.0)
        out[mid] = mine
    return out


def _runs(session: Session, ctx: v.Context, now: datetime) -> dict[str, dict[str, Any]]:
    from adatta.sim import c2_serve as cs

    out: dict[str, dict[str, Any]] = {pt.FIVE: serve.latest_refits(session, now,
                                                                   ctx.model_name)[0]}  # fmt: skip
    for fam in cs.families():
        out[fam.name] = cs.latest(session, now, fam)[0]
    return out


def confidence(family: str | None, run: models.ModelRun | None, fresh: sc.Freshness,
               caps: list[models.CompetitionSourceCapability]) -> list[sc.Component]:  # fmt: skip
    five = family == pt.FIVE
    point = family is not None and not five
    none = run is None
    return v.checklist([
        sc.Component(key="model", label="Model", status="limited", value="trial · play-off",
                     detail=pt.NOTE + (" The served model, applied to the play-off as to a cup "
                                       "tie: the listed home side's league and home term."
                                       if five else
                                       " The baseline model (Phase 1a, results only), a point "
                                       "forecast with no interval." if point else "")),
        sc.Component(key="history", label="Historical data strength",
                     status="missing" if none else "ok",
                     value="no refit" if none else "both sides in one fit",
                     detail=pt.NO_REFIT if none else
                     "Both sides play a league of the same fit this season."),
        v.capability_component(caps),
        sc.Component(key="lineup", label="Lineup certainty", status="not_modelled",
                     value="team-level", detail="Trial forecasts do not use lineups."),
        sc.Component(key="cross_league", label="Cross-league prior dependence", status="limited",
                     value="two tiers on one scale" if five else "one fit",
                     detail="Where the sides play different tiers, the gap between the tiers "
                            "is the fit's own league terms."),
        sc.Component(key="stability", label="Model stability", status="limited",
                     value="not judged on play-offs",
                     detail="The refit shown passes its gates; play-offs are judged once after "
                            "the 2026/27 play-offs (D129)."),
        sc.Component(key="freshness", label="Data freshness",
                     status="missing" if none else "stale" if fresh.stale else "ok",
                     value="no refit" if none else f"refit {fresh.age_days:.1f} d old",
                     detail=pt.NO_REFIT if fresh.refit_as_of is None else
                     f"Refit as of {fresh.refit_as_of:%Y-%m-%d}."),
    ])  # fmt: skip


def fixture_rows(session: Session, ctx: v.Context, rows: list[v.MatchRow], now: datetime
                 ) -> dict[int, sc.FixtureRow]:  # fmt: skip
    """The fixture list's row of each play-off match of `rows` in a trial's scope: its latest
    trial forecast, or why there is none. Matches outside the scope are left out."""
    if not rows:
        return {}
    M = models.Match
    ids = [r.match_id for r in rows]
    scoped = pt.scope(session, dict(ctx.bundles), [M.match_id.in_(ids)])
    if not scoped:
        return {}
    have = pt.stored(session, list(scoped))
    runs = _runs(session, ctx, now)
    caps = v._capabilities(session, {r.season_id for r in rows})
    out: dict[int, sc.FixtureRow] = {}
    for r in rows:
        s = scoped.get(r.match_id)
        if s is None:
            continue
        mine = have.get(r.match_id)
        fam = s.fixture.family if s.fixture else None
        run = None
        if mine:
            run = session.get(models.ModelRun, mine[-1].model_run_id)
            fam = mine[-1].family
        elif s.fixture is not None:
            run = runs.get(s.fixture.family, {}).get(s.fixture.bundle)
        fresh = v._freshness(s.fixture.bundle if s.fixture else "", run, now)
        out[r.match_id] = sc.FixtureRow(
            match_id=r.match_id, kickoff=r.kickoff, round=r.round, home=r.home, away=r.away,
            team_level=r.team_level, headline=headline(mine[-1]) if mine else None,
            no_projection_reason=None if mine else pt.reason(s, r.kickoff, run is not None, now),
            confidence=confidence(fam, run, fresh, caps[r.season_id]), trial=pt.NOTE,
        )  # fmt: skip
    return out


def apart_groups(session: Session, ctx: v.Context, now: datetime, start: datetime,
                 end: datetime, competition_id: int | None, team_level: str | None
                 ) -> list[sc.CompetitionGroup]:  # fmt: skip
    """D155: the fixture list's groups of the play-off competitions stored apart from their
    league, each match's trial row; nothing before its bundle is served."""
    M, C = models.Match, models.Competition
    where: list[Any] = [M.kickoff_time >= start, M.kickoff_time <= end]
    if competition_id is not None:
        where.append(C.competition_id == competition_id)
    rows = [r for r in v._matches(session, ctx, where, leagues=list(apart()))
            if r.status not in serve.NO_MATCH
            and (team_level is None or r.team_level == team_level)]  # fmt: skip
    got = fixture_rows(session, ctx, rows, now)
    if not got:
        return []
    caps = v._capabilities(session, {r.season_id for r in rows})
    runs = _runs(session, ctx, now)
    out: dict[int, sc.CompetitionGroup] = {}
    for r in rows:
        if r.match_id not in got:
            continue
        g = out.get(r.competition_id)
        if g is None:
            a = apart()[r.league_id]
            g = out[r.competition_id] = sc.CompetitionGroup(
                competition_id=r.competition_id, name=r.competition, country=r.country,
                level=r.level, tier=r.tier, capabilities=v._cap_view(caps[r.season_id]),
                freshness=v._freshness(a.bundle, runs.get(a.family, {}).get(a.bundle), now),
                fixtures=[],
            )  # fmt: skip
        g.fixtures.append(got[r.match_id])
    return list(out.values())


def match_view(session: Session, ctx: v.Context, m: v.MatchRow, header: sc.Header,
               now: datetime) -> sc.MatchView:  # fmt: skip
    rows = pt.stored(session, [m.match_id]).get(m.match_id, [])
    milestones = [sc.Milestone(
        milestone=r.milestone, generated_at=pt._utc(r.generated_at), projection_run_id=None,
        model_run_id=r.model_run_id, refit_as_of=pt._utc(r.fit_as_of),
        selections=selections(r)) for r in rows]  # fmt: skip
    scoped = pt.scope(session, dict(ctx.bundles), [models.Match.match_id == m.match_id])
    s = scoped.get(m.match_id)
    fam = rows[-1].family if rows else s.fixture.family if s and s.fixture else None
    run = None
    if rows:
        run = session.get(models.ModelRun, rows[-1].model_run_id)
    elif s is not None and s.fixture is not None:
        run = _runs(session, ctx, now).get(s.fixture.family, {}).get(s.fixture.bundle)
    bundle = rows[-1].bundle if rows else s.fixture.bundle if s and s.fixture else ""
    fresh = v._freshness(bundle, run, now)
    matrix, why = None, None
    if rows:
        x = rows[-1].matrix
        matrix = sc.ScoreMatrix(
            max_shown=pt.SHOWN_GOALS, cells=[[_p(c) for c in line] for line in x["cells"]],
            rest=_p(x["rest"]), tail_mass=0.0, max_goals=ctx.max_goals)  # fmt: skip
    else:
        why = pt.reason(s, m.kickoff, run is not None, now)
    return sc.MatchView(
        generated_at=now, header=header, freshness=fresh,
        confidence=confidence(fam, run, fresh,
                              v._capabilities(session, {m.season_id})[m.season_id]),
        milestones=milestones, matrix=matrix, decomposition=[], coherence=None,
        no_projection_reason=why, squad=None, unavailable=UNAVAILABLE, trial=pt.NOTE,
    )  # fmt: skip


def is_playoff(session: Session, ctx: v.Context, m: v.MatchRow) -> bool:
    """Whether a match is a play-off of a modelled league (in a trial's scope)."""
    if m.tier in ("cup", "national") or (m.round or "").startswith("Regular Season"):
        return False
    return m.match_id in pt.scope(session, dict(ctx.bundles), [models.Match.match_id == m.match_id])
