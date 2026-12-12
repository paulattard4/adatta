"""D125 live: the Laplace draws' T-24h shadow forecasts beside the point fit's, for the eight C2
top flights, in the capture tick (register O28, config/c2_laplace_gate.yml).

For every in-scope top-flight fixture of an eight bundle (the C2 round classes, as
`adatta.sim.c2_serve` serves them) kicking off in the gate's [opens, closes), once, inside the
T-24h window (24 to 20 hours before kickoff): the bundle's latest passing live refit (the one
served) projects the fixture twice, from its draws (`adatta.model.c2_laplace_live`, 1X2 kept)
and as the point fit. A fixture whose refit has no passing draws gets no pair and is counted.
Rows go to `c2_laplace_shadow`, append-only; nothing is shown before the reading. Numpy and
scipy only; no odds (principle 1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore
from adatta.capture import snapshots
from adatta.db import models
from adatta.eval import c2
from adatta.model import c2_laplace_live as cl
from adatta.model import c2_live
from adatta.sim import c2_serve

MILESTONE = "T-24h"
OPEN, CLOSE = snapshots.TIMED[MILESTONE]


@dataclass
class Report:
    written: dict[str, int] = field(default_factory=dict)  # milestone -> fixtures
    no_pair: int = 0
    problems: list[str] = field(default_factory=list)


def _utc(t: datetime) -> datetime:
    return (t if t.tzinfo else t.replace(tzinfo=UTC)).astimezone(UTC)


def goals(m: Any) -> dict[str, float]:
    """1X2, over 2.5 and both teams to score from one score matrix."""
    i, j = np.indices(m.shape)
    return {"p_home": float(m[i > j].sum()), "p_draw": float(m[i == j].sum()),
            "p_away": float(m[i < j].sum()), "p_over25": float(m[i + j >= 3].sum()),
            "p_btts": float(m[(i >= 1) & (j >= 1)].sum())}  # fmt: skip


def run(session: Session, store: RawStore, now: datetime | None = None,
        conf: c2.C2Config | None = None) -> Report:  # fmt: skip
    """Write the due pairs (idempotent: a fixture already written is never written again)."""
    now = now or datetime.now(UTC)
    report = Report()
    start, end = cl.opens(), cl.closes()
    if now + OPEN < start or now >= end:
        return report
    bundle_of = {lgs[0]: b for b, lgs in cl.eight().items()}
    conf = conf or c2.load_config()
    fixtures, _ = c2_serve.upcoming(session, sorted(bundle_of), now, conf)
    fixtures = [f for f in fixtures if start <= f.kickoff < end
                and f.kickoff - OPEN <= now < f.kickoff - CLOSE]  # fmt: skip
    if not fixtures:
        return report
    S = models.C2LaplaceShadow
    done = set(session.scalars(
        select(S.match_id).where(S.match_id.in_([f.match_id for f in fixtures]),
                                 S.milestone == MILESTONE)
    ))  # fmt: skip
    fixtures = [f for f in fixtures if f.match_id not in done]
    if not fixtures:
        return report
    cfg = c2_live.scoring_config()
    h = cl.config_hash(cfg)
    runs, _ = c2_serve.latest(session, now)
    loaded: dict[str, tuple[models.ModelRun, models.ModelRun, Any]] = {}
    rows = []
    for f in fixtures:
        b = bundle_of[f.league_id]
        served = runs.get(b)
        lap_row = None if served is None else cl.recorded(session, served.model_run_id, h)
        if served is None or lap_row is None or lap_row.status != "ok":
            report.no_pair += 1
            continue
        if b not in loaded:
            lap = cl.load(store, lap_row, served)
            if lap.fit.as_of > now:
                raise ValueError(f"refit {served.model_run_id} is from the future")  # never leak
            loaded[b] = (served, lap_row, lap)
        served, lap_row, lap = loaded[b]
        point, _ = lap.fit.matrix(f.home, f.away, f.league_id, cfg.max_goals)
        mine = lap.matrix(f.home, f.away, f.league_id, cfg.max_goals)
        warm = min(lap.fit.n_prior(f.home), lap.fit.n_prior(f.away)) >= cfg.min_warmup_matches
        as_of = _utc(lap.fit.as_of)
        for arm, run_id, m in (("laplace", lap_row.model_run_id, mine),
                               ("point", served.model_run_id, point)):  # fmt: skip
            rows.append(models.C2LaplaceShadow(
                match_id=f.match_id, milestone=MILESTONE, arm=arm, league_id=f.league_id,
                model_run_id=run_id, refit_as_of=as_of, generated_at=now, warm=warm,
                matrix=[float(v) for v in np.asarray(m).ravel()], **goals(np.asarray(m)),
            ))  # fmt: skip
        report.written[MILESTONE] = report.written.get(MILESTONE, 0) + 1
    session.add_all(rows)
    session.flush()
    return report
