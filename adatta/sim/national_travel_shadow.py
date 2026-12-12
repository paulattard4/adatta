"""D126 live: the travel arm's T-24h shadow forecasts beside the served model's, in the capture
tick (register O29, config/national_travel_gate.yml).

For every servable national match kicking off from the gate's `opens`, once, inside the T-24h
window (24 to 20 hours before kickoff): the latest as-of time at which both the served model's
live refit and the travel refit (`adatta.model.national_travel_live`) passed, a refit of the
match's week or the week before, projects the match twice from the stored draws, the travel
arm with the match's x and the served arm without. x comes from the placed grounds and each
side's base from the matches final by the match's Monday, as on dev. Rows go to
`national_shadow`, append-only; nothing is shown before the gate's looks. A match without a
pair is counted, never imputed. Numpy and polars only; no odds (principle 1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import polars as pl
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore
from adatta.capture import snapshots
from adatta.db import models
from adatta.features import national_travel as tv
from adatta.model import continental as ct
from adatta.model import national as nt
from adatta.model import national_live as nl
from adatta.model import national_travel_live as tl
from adatta.sim import national_serve as ns

CHALLENGER = "travel"
HORIZON = "T-24h"
SERVED = "served"
OPEN, CLOSE = snapshots.TIMED[HORIZON]


@dataclass
class Report:
    written: dict[str, int] = field(default_factory=dict)  # horizon -> matches
    no_pair: int = 0
    problems: list[str] = field(default_factory=list)


def _utc(t: datetime) -> datetime:
    return (t if t.tzinfo else t.replace(tzinfo=UTC)).astimezone(UTC)


def in_window(kickoff: datetime, now: datetime) -> bool:
    return kickoff - OPEN <= now < kickoff - CLOSE


def pairs(session: Session, now: datetime) -> list[tuple[models.ModelRun, models.ModelRun]]:
    """(travel, served) refits that both passed at the same as-of time, newest first."""
    MR = models.ModelRun
    travel = session.scalars(
        select(MR).where(MR.component == tl.COMPONENT, MR.window == tl.WINDOW,
                         MR.config_hash == tl.config_hash(), MR.status == "ok", MR.as_of <= now)
        .order_by(MR.as_of.desc(), MR.model_run_id.desc())
    ).all()  # fmt: skip
    out = []
    for t in travel:
        s = nl.recorded(session, _utc(t.as_of))  # type: ignore[arg-type]
        if s is not None and s.status == "ok" and s.model_run_id == t.manifest["served_run"]:
            out.append((t, s))
    return out


def history(session: Session, store: RawStore, now: datetime) -> pl.DataFrame:
    """The training competitions' matches final by now: where the bases come from."""

    def keep(m: Any, g: tuple[int | None, int | None]) -> bool:
        k = ct._utc(m.kickoff_time)
        return (m.status in nt.FINISHED and k >= nt.WARM_FROM and k + nt.LAG <= now
                and g[0] is not None and g[1] is not None)  # fmt: skip

    return nt.national_frame(session, store, keep)


def with_trips(hist: pl.DataFrame, todo: pl.DataFrame, where: dict[int, tv.Point]
               ) -> pl.DataFrame:  # fmt: skip
    """The matches to forecast with their trips and x (bases from `hist`, final by each
    match's Monday)."""
    frame = pl.concat([hist.filter(~pl.col("match_id").is_in(todo["match_id"].implode())), todo])
    t = tv.trips(frame, where)
    return todo.join(t, on="match_id", how="left")


def shadow_row(match_id: int, arm: str, run: models.ModelRun, now: datetime,
               cov: dict[str, Any], m: Any, challenger: str = CHALLENGER,
               horizon: str = HORIZON) -> models.NationalShadow:  # fmt: skip
    """One `national_shadow` row from a posterior-mean score matrix."""
    p = nt.one_x_two(m[None])[0]
    return models.NationalShadow(
        match_id=match_id, challenger=challenger, horizon=horizon, arm=arm,
        model_run_id=run.model_run_id, refit_as_of=_utc(run.as_of),  # type: ignore[arg-type]
        generated_at=now, covariates=cov, matrix=[float(v) for v in m.ravel()],
        p_home=float(p[0]), p_draw=float(p[1]), p_away=float(p[2]),
    )  # fmt: skip


def run(session: Session, store: RawStore, now: datetime | None = None,
        loader: Any = None) -> Report:  # fmt: skip
    """Write the due pairs (idempotent: a match already written is never written again)."""
    now = now or datetime.now(UTC)
    report = Report()
    start = tl.opens()
    if now + OPEN < start:
        return report
    fx = nl.upcoming(session, store, now, OPEN)
    if fx.is_empty():
        return report
    fx = fx.filter(pl.col("kickoff") >= start)
    inside = [in_window(k, now) for k in fx["kickoff"].to_list()]
    fx = fx.filter(pl.Series(inside, dtype=pl.Boolean))
    if fx.is_empty():
        return report
    S = models.NationalShadow
    done = set(session.scalars(
        select(S.match_id).where(S.match_id.in_(fx["match_id"].to_list()),
                                 S.challenger == CHALLENGER, S.horizon == HORIZON)
    ))  # fmt: skip
    todo = fx.filter(~pl.col("match_id").is_in(list(done)))
    if todo.is_empty():
        return report
    found = pairs(session, now)
    hist = history(session, store, now)
    where = tv.match_grounds(session, [*hist["match_id"].to_list(), *todo["match_id"].to_list()])
    todo = with_trips(hist, todo, where)
    load = loader or (lambda r: nl.load(store, r))
    cache: dict[int, dict[str, Any]] = {}
    rows = []
    for r in todo.iter_rows(named=True):
        pair = next(((t, s) for t, s in found if ns.current(t, r["kickoff"])), None)
        if pair is None:
            report.no_pair += 1
            continue
        t, s = pair
        for run_ in (t, s):
            if run_.model_run_id not in cache:
                cache[run_.model_run_id] = load(run_)
        as_of = _utc(t.as_of)  # type: ignore[arg-type]
        if as_of > now:
            raise ValueError(f"refit {t.model_run_id} is from the future")  # never leak
        cov = {k: r[k] for k in ("trip_home", "trip_away", "travel", "has_trip")}
        m_t = ns.matrix(cache[t.model_run_id], r, as_of, int(t.manifest["n_months"]))
        plain = {**r, "travel": None}
        m_s = ns.matrix(cache[s.model_run_id], plain, as_of, int(s.manifest["n_months"]))
        rows += [shadow_row(r["match_id"], CHALLENGER, t, now, cov, m_t),
                 shadow_row(r["match_id"], SERVED, s, now, cov, m_s)]  # fmt: skip
        report.written[HORIZON] = report.written.get(HORIZON, 0) + 1
    session.add_all(rows)
    session.flush()
    return report
