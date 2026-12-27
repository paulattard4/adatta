"""D162: the five countries' cup ties outside their bundles, forecast (`adatta.model.cup5`).

Every upcoming tie of the six cups that Stage A does not forecast (a side outside the
country's Phase 1b bundle that season): the country's latest passing pyramid refit, D151's A1
with the recorded terms and offsets, blended with the tie class's base matrix. Every market;
labelled not checked until the holdout is read, then by its verdict (`market_status.women`),
per cup once D163's labels are recorded (`cup5.cup_verdict`).
Idempotent, as `serve.run_projection`; nothing is written until the dev weights are recorded
and a pyramid refit exists.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from datetime import UTC, datetime
from typing import Any

import numpy as np
import polars as pl
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore
from adatta.db import models
from adatta.eval import harness
from adatta.model import c2_live, cup5
from adatta.model import cup_blend as cb
from adatta.sim import c2_serve, complete, cup_serve, market_status, serve

KEY = "cup5"


def outside(session: Session, rows: list[Any]) -> list[Any]:
    """The ties Stage A leaves unforecast (a side outside the bundle that season)."""
    from adatta.eval import more_cups
    from adatta.features import cup_ties

    cups = cup_ties.cup_bundles() | more_cups.served()
    ids = [m.match_id for m, _, _ in rows]
    ties = serve.cup_ties(session, cups, harness.load_config().bundles, match_ids=ids)
    keep = {t.match_id for t in ties if t.fixture is None}
    return [r for r in rows if r[0].match_id in keep]


def run_projection(session: Session, store: RawStore, manifest: dict[str, Any],
                   now: datetime | None = None) -> c2_serve.Report:  # fmt: skip
    from adatta.features import neutral

    now = now or datetime.now(UTC)
    report = c2_serve.Report()
    row = cup5.provisional(session)
    if row is None:
        return report
    pyr = cup5.pyramids()
    country_of = cup5.cup_country()
    rows = cup_serve._fixtures(session, [str(c) for c in country_of], now)
    if not rows:
        return report
    done = serve._done(session, [m.match_id for m, _, _ in rows])
    due = {m.match_id: serve.due_milestones(m.kickoff_time.astimezone(UTC), now, done[m.match_id])
           for m, _, _ in rows}  # fmt: skip
    rows = [r for r in rows if due[r[0].match_id]]
    rows = outside(session, rows) if rows else rows
    if not rows:
        return report
    runs = cup5.latest(session, now)
    vd = cup5.verdict(store)
    by_cup = cup5.labels(store)
    goals = int(cup5.gate()["max_goals"])
    results: dict[int, dict[tuple[str, float | None, str], float]] = {}
    used: dict[str, dict[str, Any]] = {}
    fits: dict[str, tuple[models.ModelRun, c2_live.Fit]] = {}
    by_country: dict[str, list[Any]] = {}
    cup_of = {m.match_id: int(ref) for m, ref, _ in rows}
    for m, ref, y in rows:
        by_country.setdefault(country_of[int(ref)], []).append((m, int(ref), int(y)))
    classes: Counter[str] = Counter()
    for name, todo in sorted(by_country.items()):
        p = pyr[name]
        if name not in runs:
            report.no_refit += len(todo)
            continue
        fit = c2_live.load(store, runs[name])
        if fit.as_of > now:
            raise ValueError(f"refit {runs[name].model_run_id} is from the future")
        fits[name] = (runs[name], fit)
        low = cup5.low_of(fit, p)
        teams = {t for m, _, _ in todo for t in (m.home_team_id, m.away_team_id)}
        side = cup_serve._sides(session, tuple(p.leagues), teams, {y for _, _, y in todo},
                                p.tiers)  # fmt: skip
        league_ids = list(session.scalars(select(models.Competition.competition_id).where(
            models.Competition.source_ref.in_([str(x) for x in p.leagues]))))  # fmt: skip
        roles = neutral.venue_roles(session, [m for m, _, _ in todo], league_ids,
                                    neutral.load_rules(),
                                    {m.season_id: c for m, c, _ in todo})  # fmt: skip
        role = dict(zip(roles["match_id"].to_list(), roles["role"].to_list(), strict=True))
        shares, pooled = complete.shares(session, p.leagues, now)
        for m, _, y in todo:
            swapped = role.get(m.match_id) == "swapped"
            h, a = (m.away_team_id, m.home_team_id) if swapped else (m.home_team_id, m.away_team_id)
            (lh, _), (la, _) = side.get((h, y), (None, None)), side.get((a, y), (None, None))
            q = cb.parts(fit, h, a, lh, la, low)
            dh, da = cup5.division(p, fit, lh, q["out_h"]), cup5.division(p, fit, la, q["out_a"])
            cls = cb.tie_class(q["out_h"], q["out_a"], dh, da)
            d = pl.DataFrame([{**q, "depth": "below_2", "cls": cls}])
            mat, tail, w = cup5.matrix(row, d, goals)
            if tail >= c2_live.TAIL_MAX:
                report.problems.append(f"cup5 serving: match {m.match_id} tail {tail:.1e} "
                                       "beyond its matrix")  # fmt: skip
                continue
            share = shares.get(lh if lh is not None else low, pooled)
            if swapped:  # back to the listed orientation (rows = the listed home side's goals)
                mat, share = np.ascontiguousarray(mat.T), (share[1], share[0])
            results[m.match_id] = complete.point(mat, share)
            classes[cls] += 1
            used.setdefault(name, {"model_run_id": runs[name].model_run_id,
                                   "as_of": fit.as_of.isoformat(), "ties": {}})  # fmt: skip
            used[name]["ties"][str(m.match_id)] = {"cls": cls, "w": w, "swapped": swapped}
    if not results:
        return report
    pr = models.ProjectionRun(
        generated_at=now, as_of=now, git_commit=manifest["git_commit"],
        lockfile_hash=manifest["lockfile_hash"], config_hash=row.config_hash,
        component_versions={KEY: {"model_run_id": row.model_run_id, "decision": "D162",
                                  "markets": "all (D158)", "countries": used,
                                  "verdict": None if vd is None else vd.get("run"),
                                  "labels": None if by_cup is None else "D163"}},
        training_snapshot_hash=hashlib.sha256(
            "".join(f"{n}:{fit.training_hash}" for n, (_, fit) in sorted(fits.items())).encode()
        ).hexdigest(),
        source_snapshot_ids={}, override_set_hash=serve.NO_OVERRIDES, seed=cup5.SEED,
    )  # fmt: skip
    session.add(pr)
    session.flush()
    out = []
    for m, _, _ in rows:
        if m.match_id not in results:
            continue
        cvd = cup5.cup_verdict(vd, by_cup, cup_of[m.match_id])
        for ms in due[m.match_id]:
            report.written[ms] = report.written.get(ms, 0) + 1
            for (market, line, sel), pv in results[m.match_id].items():
                out.append(models.MarketProjection(
                    projection_run_id=pr.projection_run_id, match_id=m.match_id, milestone=ms,
                    market_type=market, line=line, selection=sel, probability=pv,
                    interval_lo=None, interval_hi=None,
                    status=market_status.women(market, line, cvd)))  # fmt: skip
    session.add_all(out)
    session.flush()
    report.projection_run_id = pr.projection_run_id
    return report
