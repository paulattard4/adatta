"""The backtest explorer's API (spec §16.11; D88): the reports of `adatta.eval.explorer`,
sliced on request. Rows are read from R2 once per process; the naive baseline and the
segment columns are computed once per report. Read-only; 0 API-Football requests."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import polars as pl
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore
from adatta.api import schemas as sc
from adatta.db import models
from adatta.eval import c2, harness
from adatta.eval import explorer as ex


@dataclass
class Explorer:
    store: RawStore
    cfg: harness.EvalConfig = field(default_factory=harness.load_config)
    _st: ex.Store | None = None
    _frames: dict[str, pl.DataFrame] | None = None
    _rows: dict[str, pl.DataFrame] = field(default_factory=dict)

    def st(self) -> ex.Store:
        if self._st is None:
            every = list(self.leagues())
            self._st = ex.Store(self.store, self.cfg, every, shown=every)  # D143: C2's too
        return self._st

    def leagues(self) -> dict[str, list[int]]:
        """Each sliceable bundle's leagues: the five's and, by D143, C2's."""
        return {**{b: list(v) for b, v in self.cfg.bundles.items()},
                **{b: list(v) for b, v in c2.load_config().bundles.items()}}  # fmt: skip

    def rows(self, session: Session, stamp: str) -> pl.DataFrame:
        if stamp not in self._rows:
            pred = self.st().rows(stamp)
            if self._frames is None:
                self._frames = ex.frames(session, self.cfg, self.leagues())
            naive = ex.naive_rows(pred, self._frames, self.cfg, self.leagues())
            both = pl.concat([pred, naive], how="diagonal_relaxed")
            self._rows[stamp] = ex.attach(both, *_segments(session, both))
        return self._rows[stamp]


def _segments(session: Session, pred: pl.DataFrame) -> tuple[dict[int, str | None],
                                                             dict[int, str]]:  # fmt: skip
    leagues = [int(x) for x in pred["league_id"].unique().to_list()]
    teams = [int(x) for x in pred["home"].drop_nulls().unique().to_list()]
    C, T = models.Competition, models.Team
    country: dict[int, str | None] = {
        int(r[0]): r[1]
        for r in session.execute(
            select(C.source_ref, C.country).where(C.source_ref.in_([str(x) for x in leagues]))
        )
    }
    level = {int(r[0]): str(r[1]) for r in session.execute(
        select(T.team_id, T.team_level).where(T.team_id.in_(teams)))}  # fmt: skip
    return country, level


def _report(r: ex.Report) -> sc.BtReport:
    return sc.BtReport(stamp=r.stamp, run=r.run, label=r.label, span=r.span,
                       models=r.models, bundles=r.bundles, seasons=r.seasons,
                       reference=r.reference, verdict=r.verdict, holdout_run=r.holdout_run,
                       refit_every_days=r.refit_every_days)  # fmt: skip


def listing(e: Explorer) -> sc.BtList:
    st = e.st()
    return sc.BtList(
        reports=[_report(r) for r in sorted(st.reports().values(), key=lambda r: r.stamp,
                                            reverse=True)],
        not_shown=st.skipped(), experiments=[sc.BtRegisterRow(**r) for r in ex.register()],
        open_tests=[sc.BtOpenRow(**r) for r in ex.open_register()],
        metrics=list(ex.METRICS), segments=list(ex.SEGMENTS), holdout_label=ex.HOLDOUT_LABEL,
    )  # fmt: skip


def view(session: Session, e: Explorer, stamp: str, model: str | None, reference: str,
         metric: str, by: str, leagues: list[int], bundles: list[str], seasons: list[int],
         start: datetime | None, end: datetime | None, team_levels: list[str],
         confederations: list[str], outcome: str | None) -> sc.BtView:  # fmt: skip
    rep = e.st().reports()[stamp]
    pred = e.rows(session, stamp)
    challengers = [m for m in rep.models if m != ex.REFERENCE]
    q = ex.Query(model=model or challengers[-1], reference=reference, metric=metric,
                 leagues=leagues, bundles=bundles, seasons=seasons, start=start, end=end, by=by,
                 team_levels=team_levels, confederations=confederations)  # fmt: skip
    out: dict[str, Any] = ex.explore(pred, q, outcome)
    fac = {k: [str(x) for x in v] for k, v in ex.facets(pred).items()}
    C = models.Competition
    names = {str(r[0]): str(r[1]) for r in session.execute(
        select(C.source_ref, C.name).where(C.source_ref.in_(fac["league_id"])))}  # fmt: skip
    return sc.BtView(report=_report(rep), model=q.model, reference=q.reference, metric=metric,
                     by=by, facets=fac, league_names=names, **out)  # fmt: skip
