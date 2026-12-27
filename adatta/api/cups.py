"""D158 part 5's cup ties on the site: the baseline countries' cups (`adatta.sim.cup_serve`),
listed in Fixtures and shown on the match page.

Every forecast is D151's A1 blended with its tie class's base rates, every market labelled
failed (D151 failed on dev). The page shows the stored rows as written: the score grid is the
served correct-score market (to 5-5, the rest pooled), not a recomputation, so no coherence
check is claimed. A tie the run could not forecast says why.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy.orm import Session

from adatta.api import schemas as sc
from adatta.api import views as v
from adatta.db import models
from adatta.model import cup_blend as cb
from adatta.sim import cup_serve, derived, serve

NO_REFIT = "No passing weekly refit for this country's league bundle yet."
NOT_YET = "Not projected yet: the next capture tick writes it."
MODEL = (
    "D151's cup model blended with its tie class's base rates (D158 part 5): it failed "
    "its dev test, so every market is labelled failed and is being improved."
)
UNAVAILABLE = [
    sc.Unavailable(panel="Decomposition", reason="The cup blend has no layer decomposition."),
    sc.Unavailable(panel="Squad", reason="The cup blend uses results only."),
    sc.Unavailable(panel="Half markets", reason="Shown in the market list, from the served "
                                                "rows; not recomputed here."),
]  # fmt: skip


def leagues(session: Session) -> dict[int, str]:
    """Cup league id -> its country, for the countries whose league is served (a champion,
    or blended under D158)."""
    from adatta.eval import baseline_cups as bc

    return {lg: c for lg, (c, _) in bc.cups(list(cup_serve.countries(session))).items()}


def _tie(pr: models.ProjectionRun | None, match_id: int) -> tuple[str | None, dict[str, Any]]:
    """(the bundle whose refit served the tie, its entry {cls, w, swapped} with the run id)."""
    cv = (pr.component_versions or {}).get(cup_serve.KEY, {}) if pr is not None else {}
    for b, used in (cv.get("bundles") or {}).items():
        tie = (used.get("ties") or {}).get(str(match_id))
        if tie is not None:
            return b, {**tie, "model_run_id": used.get("model_run_id")}
    return None, {}


def _model(tie: dict[str, Any]) -> sc.Component:
    what = f"tie class {tie['cls']}, model weight {float(tie['w']):.2f}" if tie else "none yet"
    return sc.Component(
        key="model",
        label="Model",
        status="limited",
        value="cup blend (failed)",
        detail=f"{MODEL} This tie: {what}.",
    )


def _matrix(rows: list[models.MarketProjection]) -> sc.ScoreMatrix | None:
    cells = {r.selection: float(r.probability) for r in rows if r.market_type == "SCORE"}
    if not cells:
        return None
    k = min(v.SHOWN_GOALS, derived.SCORE_TOP) + 1
    grid = [[sc.Prob(p=cells.get(f"{i}-{j}", 0.0), point=True) for j in range(k)]
            for i in range(k)]  # fmt: skip
    shown = sum(c.p for row in grid for c in row)
    return sc.ScoreMatrix(max_shown=k - 1, cells=grid, rest=sc.Prob(p=max(0.0, 1.0 - shown),
                          point=True), tail_mass=0.0, max_goals=k - 1)  # fmt: skip


def match_view(session: Session, ctx: v.Context, m: v.MatchRow, header: sc.Header,
               now: datetime) -> sc.MatchView:  # fmt: skip
    by_ms = v._projections(session, [m.match_id]).get(m.match_id, {})
    milestones: list[sc.Milestone] = []
    bundle: str | None = None
    tie: dict[str, Any] = {}
    run: models.ModelRun | None = None
    for ms in v._published_order(by_ms):
        pr = session.get(models.ProjectionRun, by_ms[ms][0].projection_run_id)
        b, t = _tie(pr, m.match_id)
        bundle, tie = b or bundle, t or tie
        rid = t.get("model_run_id")
        run = session.get(models.ModelRun, int(rid)) if rid is not None else run
        milestones.append(sc.Milestone(
            milestone=ms, generated_at=v._utc(pr.generated_at) if pr else now,
            projection_run_id=by_ms[ms][0].projection_run_id, model_run_id=rid,
            refit_as_of=v._utc(run.as_of) if run is not None and run.as_of else None,
            selections=[sc.Selection(market=r.market_type, line=r.line, selection=r.selection,
                                     prob=v._any_p(r), status=r.status) for r in by_ms[ms]],
        ))  # fmt: skip
    caps = v._capabilities(session, {m.season_id})[m.season_id]
    last = by_ms[milestones[-1].milestone] if milestones else []
    return sc.MatchView(
        generated_at=now, header=header, freshness=v._freshness(bundle or "cups", run, now),
        confidence=[_model(tie), v.capability_component(caps)],
        milestones=milestones, matrix=_matrix(last), decomposition=[], coherence=None,
        no_projection_reason=None if milestones else (
            NOT_YET if m.kickoff > now else "This tie was not forecast."),
        squad=None, unavailable=UNAVAILABLE, half_coherence=None,
        half_reason="The cup blend's half markets are in the market list, from the served rows.",
    )  # fmt: skip


def groups(
    session: Session,
    ctx: v.Context,
    now: datetime,
    start: datetime,
    end: datetime,
    competition_id: int | None,
    team_level: str | None,
) -> list[sc.CompetitionGroup]:
    """The cups' ties in the window, each with its stored forecast or why there is none."""
    cups = leagues(session)
    if not cups:
        return []
    M, C = models.Match, models.Competition
    where: list[Any] = [M.kickoff_time >= start, M.kickoff_time <= end]
    if competition_id is not None:
        where.append(C.competition_id == competition_id)
    rows = [r for r in v._matches(session, ctx, where, leagues=sorted(cups))
            if r.status not in serve.NO_MATCH
            and (team_level is None or r.team_level == team_level)]  # fmt: skip
    if not rows:
        return []
    proj = v._projections(session, [r.match_id for r in rows], v.HEADLINE_MARKETS)
    caps = v._capabilities(session, {r.season_id for r in rows})
    served = cb.provisional(session) is not None
    out: dict[int, sc.CompetitionGroup] = {}
    for r in rows:
        g = out.get(r.competition_id)
        if g is None:
            g = out[r.competition_id] = sc.CompetitionGroup(
                competition_id=r.competition_id, name=r.competition, country=r.country,
                level=r.level, tier=r.tier, capabilities=v._cap_view(caps[r.season_id]),
                freshness=v._freshness("cups", None, now), fixtures=[],
            )  # fmt: skip
        by_ms = proj.get(r.match_id)
        why = (
            None
            if by_ms
            else (NOT_YET if served else "The cup blend has not passed its dev checks yet.")
        )
        g.fixtures.append(sc.FixtureRow(
            match_id=r.match_id, kickoff=r.kickoff, round=r.round, home=r.home, away=r.away,
            team_level=r.team_level,
            headline=(v._headline(ms := v._latest_milestone(by_ms), by_ms[ms], v._any_p)
                      if by_ms else None),  # point forecasts: no range
            no_projection_reason=why, confidence=[_model({})],
        ))  # fmt: skip
    return list(out.values())
