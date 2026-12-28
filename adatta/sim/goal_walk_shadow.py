"""D137 live: W2's T-24h shadow forecasts beside the served ones, for the five bundles, in the
capture tick (register O33, config/goal_walk_gate.yml).

For every regular-season league fixture of the five bundles kicking off in the gate's
[opens, closes), once, inside the T-24h window (24 to 20 hours before kickoff): the served
side is the bundle's latest passing live refit of P, projected as serving projects it at
T-24h (`serve.latest_refits`, `serve.fixture_matrices` with the same walk); W2's side is W2's
live refit of that same as-of time (`adatta.model.goal_walk_live`). A fixture whose served
refit has no passing W2 refit gets no pair and is counted, never imputed. If the served model
changes inside the window, each pair still compares W2 with what was served at its T-24h.
Rows go to `goal_walk_shadow`, append-only; nothing is shown before a look is read. Numpy
only; no odds (principle 1).

D110's level (D123 (2)(a)): if O17 passes for the five and D110's level is served at T-24h,
the served side must carry it too. Serving does not apply it today; when it does, this
module must take the served matrix from the same code (docs/PHASE1B_TASKS.md section 11).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore
from adatta.capture import snapshots
from adatta.db import models
from adatta.model import horizon as hz
from adatta.sim import serve

MILESTONE = "T-24h"
OPEN, CLOSE = snapshots.TIMED[MILESTONE]
COMPONENT, WINDOW = "d123a", "shadow"  # adatta.model.goal_walk_live's (it needs the model group)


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


def w2_refit(session: Session, model: str, bundle: str, as_of: datetime) -> models.ModelRun | None:
    """W2's passing live refit of the bundle at exactly `as_of`, if any."""
    MR = models.ModelRun
    for r in session.scalars(
        select(MR).where(MR.component == COMPONENT, MR.window == WINDOW, MR.model_name == model,
                         MR.status == "ok", MR.as_of == as_of)
        .order_by(MR.model_run_id.desc())
    ):  # fmt: skip
        if r.manifest.get("bundle") == bundle:
            return r
    return None


def warm(fd: Any, home: int, away: int, min_warmup: int) -> bool:
    """Both sides with at least `min_warmup` training matches in the refit (as the backtest)."""
    counts = np.bincount(np.concatenate([fd.home, fd.away]), minlength=len(fd.team_ids))
    n = {int(t): int(counts[k]) for k, t in enumerate(fd.team_ids)}
    return min(n.get(int(home), 0), n.get(int(away), 0)) >= min_warmup


def run(session: Session, store: RawStore, gate: dict[str, Any], bundles: dict[str, list[int]],
        p_model: str, w_model: str, max_goals: int, min_warmup: int, now: datetime | None = None,
        walk: hz.Walk | None = None,
        loader: Callable[[RawStore, models.ModelRun], serve.Refit] = serve.load_refit,
        ) -> Report:  # fmt: skip
    """Write the due pairs (idempotent: a fixture already written is never written again)."""
    now = now or datetime.now(UTC)
    report = Report()
    start = datetime.fromisoformat(str(gate["opens"])).replace(tzinfo=UTC)
    end = datetime.fromisoformat(str(gate["closes"])).replace(tzinfo=UTC)
    if now + OPEN < start or now >= end:
        return report
    league_bundle = {lid: b for b in gate["bundles"] for lid in bundles[b]}
    fixtures = [
        f
        for f in serve.upcoming(session, league_bundle, now)
        if start <= f.kickoff < end and f.kickoff - OPEN <= now < f.kickoff - CLOSE
    ]
    if not fixtures:
        return report
    S = models.GoalWalkShadow
    done = set(session.scalars(
        select(S.match_id).where(S.match_id.in_([f.match_id for f in fixtures]),
                                 S.milestone == MILESTONE)
    ))  # fmt: skip
    fixtures = [f for f in fixtures if f.match_id not in done]
    if not fixtures:
        return report
    runs, _ = serve.latest_refits(session, now, p_model)  # what serving projects from now
    loaded: dict[str, tuple[serve.Refit, serve.Refit] | None] = {}
    rows = []
    for f in fixtures:
        b = league_bundle[f.league_id]
        if b not in loaded:
            served = runs.get(b)
            w2 = (None if served is None or served.as_of is None
                  else w2_refit(session, w_model, b, served.as_of))  # fmt: skip
            if served is None or w2 is None:
                loaded[b] = None
            else:
                pr, wr = loader(store, served), loader(store, w2)
                if pr.as_of > now or wr.as_of > now:
                    raise ValueError(f"refit of {b} is from the future")  # never leak
                if pr.as_of != wr.as_of:
                    raise ValueError(f"{b}: W2's refit is not of the served refit's as-of")
                loaded[b] = (wr, pr)
        pair = loaded[b]
        if pair is None:
            report.no_pair += 1
            continue
        wr, pr = pair
        is_warm = warm(pr.fd, f.home, f.away, min_warmup)
        for arm, r in (("W2", wr), ("served", pr)):
            m = np.asarray(serve.fixture_matrices(r.draws, r.fd, [f], max_goals, walk)[0])
            mm = m.mean(axis=0)
            rows.append(S(
                match_id=f.match_id, milestone=MILESTONE, arm=arm, league_id=f.league_id,
                model_run_id=r.model_run_id, refit_as_of=r.as_of, generated_at=now,
                warm=is_warm, matrix=[float(v) for v in mm.ravel()], **goals(mm),
            ))  # fmt: skip
        report.written[MILESTONE] = report.written.get(MILESTONE, 0) + 1
    session.add_all(rows)
    session.flush()
    return report
