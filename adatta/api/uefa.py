"""D111 views: trial forecasts of UEFA club matches (docs/BEYOND_LEAGUES_PLAN.md "Trial European
forecasts on the dashboard"): the fixture list's UEFA groups, the match view and the knockout
tracker's leg forecasts, from `uefa_trial`. Every one is marked as a trial; bookmakers' prices
may stand beside it with no gap marked; no edge, hit or score is computed from it."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.api import schemas as sc
from adatta.api import views as v
from adatta.db import models
from adatta.model import continental as ct
from adatta.model import continental_live as cl
from adatta.sim import serve
from adatta.sim import uefa_trial as ut
from adatta.sim.overrides import NOT_C1

TIER, BUNDLE = "28-day", "uefa"
UNAVAILABLE = [
    sc.Unavailable(panel="Edge", reason="A trial forecast is kept out of the edge analysis, "
                   "the bets and every score until its test is read (D111)."),
    sc.Unavailable(panel="Going through and half-time markets",
                   reason="Not built for the trial model."),
    sc.Unavailable(panel="Decomposition", reason="Not built for the trial model."),
    sc.Unavailable(panel="Squad", reason="The trial model does not use lineups."),
    sc.Unavailable(panel="Override", reason=NOT_C1),
]  # fmt: skip


def _p(x: list[float]) -> sc.Prob:
    return sc.Prob(p=x[0], lo=x[1], hi=x[2])


def selections(row: models.UefaTrial) -> list[sc.Selection]:
    return [sc.Selection(market=s[0], line=s[1], selection=s[2], prob=_p(s[3:]))
            for s in row.selections]  # fmt: skip


def headline(row: models.UefaTrial) -> sc.Headline:
    by = {(s.market, s.line, s.selection): s.prob for s in selections(row)}
    x = {s: by[("1X2", None, s)] for s in serve.RESULTS}
    return sc.Headline(milestone=row.milestone, home=x["home"], draw=x["draw"], away=x["away"],
                       over25=by.get(("OU", 2.5, "over")),
                       btts=by.get(("BTTS", None, "yes")))  # fmt: skip


def group_rows(session: Session, ids: list[int], group: str) -> dict[int, list[sc.Selection]]:
    """Per match, its latest trial forecast's selections of a switcher group (goal lines and
    correct score; the others have none)."""
    out = {}
    for mid, rows in ut.stored(session, ids).items():
        mine = [s for s in selections(rows[-1]) if s.market in v.MARKET_GROUPS[group]
                and s.selection != "other"]  # fmt: skip
        if group == "score":
            mine.sort(key=lambda s: -s.prob.p)
        else:
            mine.sort(key=lambda s: s.line or 0.0)
        out[mid] = mine
    return out


def leg_headlines(session: Session, ids: list[int]) -> dict[int, sc.Headline]:
    """The knockout tracker's legs: each match's latest trial forecast."""
    return {mid: headline(rows[-1]) for mid, rows in ut.stored(session, ids).items()}


def leg_reasons(session: Session, ids: list[int], now: datetime) -> dict[int, str | None]:
    """Why these matches have no trial forecast."""
    if not ids:
        return {}
    M = models.Match
    scoped = ut.scope(session, [M.match_id.in_(ids)])
    fit, _ = cl.latest(session, now)
    kick = {int(i): ct._utc(k) for i, k in session.execute(
        select(M.match_id, M.kickoff_time).where(M.match_id.in_(ids)))}  # fmt: skip
    return {i: ut.reason(scoped.get(i), kick[i], fit, now) for i in kick}


def freshness(fit: models.ModelRun | None, now: datetime) -> sc.Freshness:
    if fit is None or fit.as_of is None:
        return sc.Freshness(tier=TIER, bundle=BUNDLE, model_run_id=None, refit_as_of=None,
                            age_days=None, gates_pass=None, stale=True)  # fmt: skip
    as_of = ct._utc(fit.as_of)
    return sc.Freshness(tier=TIER, bundle=BUNDLE, model_run_id=fit.model_run_id,
                        refit_as_of=as_of, age_days=round((now - as_of) / timedelta(days=1), 2),
                        gates_pass=fit.status == "ok",
                        stale=now - as_of > timedelta(days=ct.REFIT_DAYS + 7))  # fmt: skip


def confidence(fit: models.ModelRun | None, fresh: sc.Freshness,
               caps: list[models.CompetitionSourceCapability]) -> list[sc.Component]:  # fmt: skip
    none = fit is None
    n = fit.manifest.get("n_train", "?") if fit is not None else None
    return v.checklist([
        sc.Component(key="model", label="Model", status="limited", value="trial · not proven",
                     detail=ut.NOTE + " This version is judged after the season (D111, D112); "
                            "until then it is not bet on, scored or compared."),
        sc.Component(key="history", label="Historical data strength",
                     status="missing" if none else "ok",
                     value="no fit" if none else f"{n} European matches",
                     detail=ut.NO_FIT if none else
                     "Finished matches between clubs of the 13 countries rated, since 2017."),
        v.capability_component(caps),
        sc.Component(key="lineup", label="Lineup certainty", status="not_modelled",
                     value="team-level", detail="The trial model does not use lineups."),
        sc.Component(key="cross_league", label="Cross-league prior dependence", status="limited",
                     value="13 leagues on one scale",
                     detail="Each club is rated in its own league; the gap between leagues is "
                            "estimated from past European matches"
                            + (", and so is how each club does in Europe."
                               if fit is not None and fit.model_name == cl.MODEL else ".")),
        sc.Component(key="stability", label="Model stability", status="limited",
                     value="not promoted",
                     detail="This model is not promoted; the fit shown passes R-hat, ESS and "
                            "divergence gates." if not none else "Nothing is fitted yet."),
        sc.Component(key="freshness", label="Data freshness",
                     status="missing" if none else "stale" if fresh.stale else "ok",
                     value="no fit" if none else f"fit {fresh.age_days:.1f} d old",
                     detail=ut.NO_FIT if fresh.refit_as_of is None else
                     f"European fit as of {fresh.refit_as_of:%Y-%m-%d}, every 28 days; each "
                     "club's strength is its league's latest refit."),
    ])  # fmt: skip


def groups(session: Session, ctx: v.Context, now: datetime, start: datetime, end: datetime,
           competition_id: int | None, team_level: str | None
           ) -> list[sc.CompetitionGroup]:  # fmt: skip
    M, C = models.Match, models.Competition
    where: list[Any] = [M.kickoff_time >= start, M.kickoff_time <= end]
    if competition_id is not None:
        where.append(C.competition_id == competition_id)
    rows = [r for r in v._matches(session, ctx, where, leagues=list(ut.LEAGUES))
            if r.status not in serve.NO_MATCH
            and (team_level is None or r.team_level == team_level)]  # fmt: skip
    if not rows:
        return []
    ids = [r.match_id for r in rows]
    have = ut.stored(session, ids)
    without = [i for i in ids if i not in have]
    scoped = ut.scope(session, [M.match_id.in_(without)]) if without else {}
    caps = v._capabilities(session, {r.season_id for r in rows})
    fit, _ = cl.latest(session, now)
    fresh = freshness(fit, now)
    out: dict[int, sc.CompetitionGroup] = {}
    for r in rows:
        g = out.get(r.competition_id)
        if g is None:
            g = out[r.competition_id] = sc.CompetitionGroup(
                competition_id=r.competition_id, name=r.competition, country=r.country,
                level=r.level, tier=r.tier, capabilities=v._cap_view(caps[r.season_id]),
                freshness=fresh, fixtures=[],
            )  # fmt: skip
        mine = have.get(r.match_id)
        g.fixtures.append(sc.FixtureRow(
            match_id=r.match_id, kickoff=r.kickoff, round=r.round, home=r.home, away=r.away,
            team_level=r.team_level, headline=headline(mine[-1]) if mine else None,
            no_projection_reason=None if mine else ut.reason(scoped.get(r.match_id), r.kickoff,
                                                             fit, now),
            confidence=confidence(fit, fresh, caps[r.season_id]), trial=ut.NOTE,
        ))  # fmt: skip
    return list(out.values())


def match_view(session: Session, ctx: v.Context, m: v.MatchRow, header: sc.Header,
               now: datetime) -> sc.MatchView:  # fmt: skip
    rows = ut.stored(session, [m.match_id]).get(m.match_id, [])
    milestones = [sc.Milestone(
        milestone=r.milestone, generated_at=ct._utc(r.generated_at), projection_run_id=None,
        model_run_id=r.model_run_id, refit_as_of=ct._utc(r.fit_as_of),
        selections=selections(r)) for r in rows]  # fmt: skip
    fit, _ = cl.latest(session, now)
    if rows:
        fit = session.get(models.ModelRun, rows[-1].model_run_id) or fit
    fresh = freshness(fit, now)
    matrix, why = None, None
    if rows:
        x = rows[-1].matrix
        matrix = sc.ScoreMatrix(
            max_shown=ut.SHOWN_GOALS, cells=[[_p(c) for c in line] for line in x["cells"]],
            rest=_p(x["rest"]), tail_mass=0.0, max_goals=ct.MAX_GOALS)  # fmt: skip
    else:
        scoped = ut.scope(session, [models.Match.match_id == m.match_id])
        why = ut.reason(scoped.get(m.match_id), m.kickoff, fit, now)
    return sc.MatchView(
        generated_at=now, header=header, freshness=fresh,
        confidence=confidence(fit, fresh, v._capabilities(session, {m.season_id})[m.season_id]),
        milestones=milestones, matrix=matrix, decomposition=[], coherence=None,
        no_projection_reason=why, squad=None, unavailable=UNAVAILABLE, trial=ut.NOTE,
    )  # fmt: skip
