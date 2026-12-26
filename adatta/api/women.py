"""D159's women's internationals on the site (`adatta.sim.women_serve`): the match page shows
the stored markets as served (D118's v2 blended with the experience class's base rates), the
score grid from the served correct-score market (to 5-5, the rest pooled), not a
recomputation, so no coherence check is claimed. Fixtures show the served headline or why
there is none (national.groups). D160's men's youth internationals use the same page
(`line=wb.YOUTH`) once they have a served forecast.
"""

from __future__ import annotations

from datetime import datetime
from functools import cache
from typing import Any

from sqlalchemy.orm import Session

from adatta.api import cups
from adatta.api import schemas as sc
from adatta.api import views as v
from adatta.db import models
from adatta.model import women_blend as wb
from adatta.model import women_live as wl
from adatta.sim import women_serve as ws

MODEL = (
    "D118's women's model blended with base rates by how much history each side has (D159, "
    "D158 part 6). Labels: not checked until its one holdout read, then checked or failed."
)
MODEL_YOUTH = (
    "D118's model form fitted to youth results (one side per country and age band), blended "
    "with base rates by how much history each side has (D160). Labels: not checked until its "
    "one holdout read, then checked or failed."
)
UNAVAILABLE = [
    sc.Unavailable(panel="Decomposition", reason="The women's blend has no layer decomposition."),
    sc.Unavailable(panel="Squad", reason="The women's model uses results only."),
    sc.Unavailable(panel="Half markets", reason="Shown in the market list, from the served "
                                                "rows; not recomputed here."),
]  # fmt: skip


@cache
def leagues() -> frozenset[int]:
    return frozenset(int(x) for x in wl.comps() if x.isdigit())


def is_women(m: v.MatchRow) -> bool:
    return int(m.league_id) in leagues()


def youth_served(session: Session, m: v.MatchRow) -> bool:
    """A men's youth international with a forecast served by D160's blend."""
    by_ms = v._projections(session, [m.match_id]).get(m.match_id, {})
    for rows in by_ms.values():
        pr = session.get(models.ProjectionRun, rows[0].projection_run_id)
        if pr is not None and ws.YOUTH_KEY in (pr.component_versions or {}):
            return True
    return False


def _used(pr: models.ProjectionRun | None, match_id: int, line: wb.Line = wb.WOMEN
          ) -> dict[str, Any]:  # fmt: skip
    cv = (pr.component_versions or {}).get(ws.key(line), {}) if pr is not None else {}
    got = (cv.get("matches") or {}).get(str(match_id))
    return {} if got is None else {**got, "model_run_id": cv.get("model_run_id"),
                                   "holdout": cv.get("holdout")}  # fmt: skip


def model_component(used: dict[str, Any], line: wb.Line = wb.WOMEN) -> sc.Component:
    what = (f"experience class {used['cls']}, model weight {float(used['w']):.2f}"
            if used else "none yet")  # fmt: skip
    state = {"passed": "passed its holdout", "failed": "failed its holdout"}.get(
        str(used.get("holdout")), "holdout not read yet"
    )
    return sc.Component(
        key="model",
        label="Model",
        status="limited",
        value=f"{'women' if line is wb.WOMEN else 'youth'}'s blend ({state})",
        detail=f"{MODEL if line is wb.WOMEN else MODEL_YOUTH} This match: {what}.",
    )


def match_view(session: Session, ctx: v.Context, m: v.MatchRow, header: sc.Header,
               now: datetime, line: wb.Line = wb.WOMEN) -> sc.MatchView:  # fmt: skip
    by_ms = v._projections(session, [m.match_id]).get(m.match_id, {})
    milestones: list[sc.Milestone] = []
    used: dict[str, Any] = {}
    run: models.ModelRun | None = None
    for ms in v._published_order(by_ms):
        pr = session.get(models.ProjectionRun, by_ms[ms][0].projection_run_id)
        u = _used(pr, m.match_id, line)
        used = u or used
        rid = u.get("model_run_id")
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
    why = None
    if not milestones:
        why = (ws.reason(session, ctx.store, m.match_id, m.kickoff, now, line)
               if m.kickoff > now
               else "This match was not forecast.")  # fmt: skip
    return sc.MatchView(
        generated_at=now, header=header, freshness=v._freshness(ws.key(line), run, now),
        confidence=[model_component(used, line), v.capability_component(caps)],
        milestones=milestones, matrix=cups._matrix(last), decomposition=[], coherence=None,
        no_projection_reason=why, squad=None, unavailable=UNAVAILABLE, half_coherence=None,
        half_reason="The blend's half markets are in the market list, from the served rows.",
    )  # fmt: skip
