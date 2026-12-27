"""D158 part 5: the baseline countries' cup ties, forecast (`adatta.model.cup_blend`).

Every upcoming tie of a cup in `config/baseline_cups.yml` whose country has a served baseline
bundle: the bundle's latest passing weekly refit, D151's A1 with the served terms and offsets,
blended with the tie class's base matrix. Every market, labelled failed (D151 failed on dev).
Idempotent, as `serve.run_projection`; a cup with no fixtures captured writes nothing.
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

from adatta.adapters.normalize import SOURCE_ID
from adatta.adapters.storage import RawStore
from adatta.db import models
from adatta.eval import baseline_cups as bc
from adatta.model import c2_live
from adatta.model import cup_blend as cb
from adatta.sim import c2_serve, complete, market_status, serve

KEY = "cup_blend"
OPEN = ("NS", "TBD", "PST")


def _fixtures(session: Session, cups: list[str], now: datetime) -> list[Any]:
    M, S, C = models.Match, models.Season, models.Competition
    return list(session.execute(
        select(M, C.source_ref, S.year)
        .join(S, S.season_id == M.season_id).join(C, C.competition_id == S.competition_id)
        .where(C.source_id == SOURCE_ID, C.source_ref.in_(cups),
               M.kickoff_time > now, M.kickoff_time <= now + serve.HORIZON,
               M.status.in_(OPEN))
        .order_by(M.kickoff_time, M.match_id)
    ).all())  # fmt: skip


def _sides(session: Session, leagues: tuple[int, ...], teams: set[int], years: set[int],
           tier: dict[int, int]) -> dict[tuple[int, int], tuple[int, int]]:  # fmt: skip
    """(team, cup season) -> (its bundle league, division): the league season of the same label,
    else the one before (a calendar league that has not started)."""
    M, S, C = models.Match, models.Season, models.Competition
    want = sorted(years | {y - 1 for y in years})
    rows = session.execute(
        select(S.year, C.source_ref, M.home_team_id, M.away_team_id)
        .join(S, S.season_id == M.season_id).join(C, C.competition_id == S.competition_id)
        .where(C.source_ref.in_([str(x) for x in leagues]), S.year.in_(want),
               (M.home_team_id.in_(teams)) | (M.away_team_id.in_(teams)))
    ).all()  # fmt: skip
    if not rows:
        return {}
    df = pl.DataFrame([{"season": y, "league_id": int(r), "home": h, "away": a}
                       for y, r, h, a in rows])  # fmt: skip
    side = bc.sides(df, tier)
    got = {(t, y): (lg, dv) for t, y, lg, dv in side.iter_rows()}
    out: dict[tuple[int, int], tuple[int, int]] = {}
    for t in teams:
        for y in years:
            v = got.get((t, y)) or got.get((t, y - 1))
            if v is not None:
                out[(t, y)] = v
    return out


def countries(session: Session) -> dict[str, bc.Country]:
    """`bc.countries` (a bundle with a champion) and, under D158 (every competition projected),
    the countries whose league is served blended: their cups take the same latest refit."""
    from adatta.config import load_competitions
    from adatta.eval.more_cups import BASELINE_FILES

    out = dict(bc.countries(session))
    of = {c.league_id: c.country for f in BASELINE_FILES for c in load_competitions(f)}
    for fam in c2_serve.families():
        if fam.name not in ("c2", "p6a", "p6b"):
            continue
        conf, bundle_of, _ = fam.projected(session)
        for lg, b in sorted(bundle_of.items()):
            if lg in of and of[lg] not in out:
                out[of[lg]] = bc.Country(of[lg], fam.name, b,
                                         tuple(int(x) for x in conf.bundles[b]))  # fmt: skip
    return out


def run_projection(session: Session, store: RawStore, manifest: dict[str, Any],
                   now: datetime | None = None) -> c2_serve.Report:  # fmt: skip
    from adatta.features import neutral

    now = now or datetime.now(UTC)
    report = c2_serve.Report()
    row = cb.provisional(session)
    if row is None:
        return report
    known = countries(session)
    cups = bc.cups(list(known))
    rows = _fixtures(session, [str(c) for c in cups], now)
    if not rows:
        return report
    done = serve._done(session, [m.match_id for m, _, _ in rows])
    due = {m.match_id: serve.due_milestones(m.kickoff_time.astimezone(UTC), now, done[m.match_id])
           for m, _, _ in rows}  # fmt: skip
    rows = [r for r in rows if due[r[0].match_id]]
    if not rows:
        return report
    fams = {f.name: f for f in c2_serve.families()}
    tier = bc.tiers()
    runs: dict[str, dict[str, models.ModelRun]] = {}
    fits: dict[str, tuple[models.ModelRun, c2_live.Fit]] = {}
    results: dict[int, dict[tuple[str, float | None, str], float]] = {}
    used: dict[str, dict[str, Any]] = {}
    by_country: dict[str, list[Any]] = {}
    for m, ref, y in rows:
        by_country.setdefault(cups[int(ref)][0], []).append((m, int(ref), int(y)))
    classes: Counter[str] = Counter()
    for name, todo in sorted(by_country.items()):
        country = known[name]
        fam = fams[country.family]
        if fam.name not in runs:
            runs[fam.name], problems = c2_serve.latest(session, now, fam)
            report.problems += problems
        b = country.bundle
        if b not in runs[fam.name]:
            report.no_refit += len(todo)
            continue
        if b not in fits:
            fit = c2_live.load(store, runs[fam.name][b])
            if fit.as_of > now:
                raise ValueError(f"refit {runs[fam.name][b].model_run_id} is from the future")
            fits[b] = (runs[fam.name][b], fit)
        fit = fits[b][1]
        conf = fam.config()
        goals = (max(cb.MAX_GOALS, conf.max_goals(b)) if hasattr(conf, "max_goals")
                 else cb.MAX_GOALS)  # fmt: skip
        low, depth = cb.lowest(list(country.leagues), tier)
        teams = {t for m, _, _ in todo for t in (m.home_team_id, m.away_team_id)}
        side = _sides(session, country.leagues, teams, {y for _, _, y in todo}, tier)
        league_ids = list(session.scalars(select(models.Competition.competition_id).where(
            models.Competition.source_ref.in_([str(x) for x in country.leagues]))))  # fmt: skip
        roles = neutral.venue_roles(session, [m for m, _, _ in todo], league_ids,
                                    neutral.load_rules(),
                                    {m.season_id: c for m, c, _ in todo})  # fmt: skip
        role = dict(zip(roles["match_id"].to_list(), roles["role"].to_list(), strict=True))
        shares, pooled = complete.shares(session, list(country.leagues), now)
        for m, _, y in todo:
            swapped = role.get(m.match_id) == "swapped"
            h, a = (m.away_team_id, m.home_team_id) if swapped else (m.home_team_id, m.away_team_id)
            (lh, dh), (la, da) = side.get((h, y), (None, None)), side.get((a, y), (None, None))
            p = cb.parts(fit, h, a, lh, la, low)
            div_h = None if p["out_h"] else (dh if dh is not None else tier.get(low, 1) + 1)
            div_a = None if p["out_a"] else (da if da is not None else tier.get(low, 1) + 1)
            cls = cb.tie_class(p["out_h"], p["out_a"], div_h, div_a)
            d = pl.DataFrame([{**p, "depth": depth, "cls": cls}])
            mat, tail, w = cb.matrix(row, d, goals)
            if tail >= c2_live.TAIL_MAX:
                report.problems.append(f"cup serving: match {m.match_id} tail {tail:.1e} "
                                       "beyond its matrix")  # fmt: skip
                continue
            share = shares.get(lh if lh is not None else low, pooled)
            if swapped:  # back to the listed orientation (rows = the listed home side's goals)
                mat, share = np.ascontiguousarray(mat.T), (share[1], share[0])
            results[m.match_id] = complete.point(mat, share)
            classes[cls] += 1
            used.setdefault(b, {"model_run_id": fits[b][0].model_run_id, "ties": {}})
            used[b]["ties"][str(m.match_id)] = {"cls": cls, "w": w, "swapped": swapped}
    if not results:
        return report
    pr = models.ProjectionRun(
        generated_at=now, as_of=now, git_commit=manifest["git_commit"],
        lockfile_hash=manifest["lockfile_hash"], config_hash=row.config_hash,
        component_versions={KEY: {"model_run_id": row.model_run_id, "markets": "all (D158)",
                                  "bundles": used}},
        training_snapshot_hash=hashlib.sha256(
            "".join(f"{b}:{fit.training_hash}" for b, (_, fit) in sorted(fits.items())).encode()
        ).hexdigest(),
        source_snapshot_ids={}, override_set_hash=serve.NO_OVERRIDES, seed=bc.SEED,
    )  # fmt: skip
    session.add(pr)
    session.flush()
    out = []
    for m, _, _ in rows:
        if m.match_id not in results:
            continue
        for ms in due[m.match_id]:
            report.written[ms] = report.written.get(ms, 0) + 1
            for (market, line, sel), pv in results[m.match_id].items():
                out.append(models.MarketProjection(
                    projection_run_id=pr.projection_run_id, match_id=m.match_id, milestone=ms,
                    market_type=market, line=line, selection=sel, probability=pv,
                    interval_lo=None, interval_hi=None, status=market_status.FAILED))  # fmt: skip
    session.add_all(out)
    session.flush()
    report.projection_run_id = pr.projection_run_id
    return report
