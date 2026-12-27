"""D162: the five countries' cup ties outside their bundles, on a pyramid fit per country.

Stage A forecasts an FA Cup, EFL Cup, Copa del Rey, Coppa Italia, DFB Pokal or Coupe de France
tie only when both sides play the country's Phase 1b bundle (its top two tiers). Every other
tie of those cups is forecast here: a weekly Phase 1a point fit of the country's top three
tiers (England's four), the wave families' fit code on each league's own frame, recorded as
its own family (component cup5, window live) and read by cup ties only; D151's A1 with D158
part 5's depth offsets on it, blended with the tie class's base matrix. The gate is
`config/cup5_gate.yml`; the dev and holdout runs are `adatta.eval.cup5`; serving is
`adatta.sim.cup5_serve`. The leagues' own forecasts and the bundle ties' are unchanged.

    python -m adatta.model.cup5 refit                    # this Monday's five pyramid fits
    python -m adatta.model.cup5 refit --as-of 2026-12-28 --country england
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml
from scipy.optimize import minimize
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore, try_get
from adatta.db import models
from adatta.eval import baseline_cups as bc
from adatta.eval import harness
from adatta.model import c2_live
from adatta.model import cup_blend as cb
from adatta.model import dixon_coles as dc

GATE = "config/cup5_gate.yml"
COMPONENT = "cup5"
MODEL = "phase1a_cup5"  # the weekly pyramid refits' model_name (window live)
BLEND = "cup5_blend"  # the provisional served row: terms, offsets, B stats and w per class
WINDOW = "live"
PROVISIONAL = "provisional"
PREFIX = "serving/cup5_phase1a"
VERDICT_KEY = f"{COMPONENT}/holdout.json"  # the holdout verdict, read by serving's labels
LABELS_KEY = f"{COMPONENT}/labels_d163.json"  # D163: per-cup labels from that verdict
MIN_TIES = 50  # D163: a cup with fewer holdout ties is labelled not checked, whatever its result
SEED = c2_live.SEED
CODE = ("adatta/model/cup5.py", *c2_live.CODE)
NotReady = c2_live.NotReady


@cache
def gate(path: str = GATE) -> dict[str, Any]:
    out: dict[str, Any] = yaml.safe_load(Path(path).read_text())["cup5_gate"]
    return out


def digest(path: str = GATE) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


@dataclass(frozen=True)
class Pyramid:
    name: str
    bundle: str  # the Phase 1b bundle whose ties stay with Stage A
    cups: tuple[int, ...]
    tiers: dict[int, int]  # league -> division, top first
    sources: tuple[tuple[int, ...], ...]  # the frames the leagues load from

    @property
    def leagues(self) -> list[int]:
        return list(self.tiers)


def pyramids(g: dict[str, Any] | None = None) -> dict[str, Pyramid]:
    g = g or gate()
    return {k: Pyramid(k, str(v["bundle"]), tuple(int(c) for c in v["cups"]),
                       {int(lg): int(t) for lg, t in v["tiers"].items()},
                       tuple(tuple(int(x) for x in s) for s in v["sources"]))
            for k, v in g["pyramids"].items()}  # fmt: skip


def cup_country(g: dict[str, Any] | None = None) -> dict[int, str]:
    return {c: p.name for p in pyramids(g).values() for c in p.cups}


COLS = ("match_id", "league_id", "season", "kickoff", "home", "away", "hg", "ag", "available_at")


def frame(p: Pyramid, lag_hours: float) -> pl.DataFrame:
    """The pyramid's league matches with a known 90' score, each league from its own family's
    loader (rounds in scope, `available_at`); a frame without it is observable at kickoff +
    the lag. A match two frames share is kept once."""
    from adatta.model import backtest as bt

    parts = []
    for src in p.sources:
        df = bt._load(list(src))
        if "available_at" not in df.columns:
            df = df.with_columns(available_at=pl.col("kickoff") + pl.duration(hours=lag_hours))
        parts.append(df.filter(pl.col("league_id").is_in(p.leagues)).select(COLS))
    return (pl.concat(parts).unique("match_id", keep="first", maintain_order=True)
            .sort("kickoff", "match_id"))  # fmt: skip


def fit_as_of(df: pl.DataFrame, p: Pyramid, cfg: harness.EvalConfig, as_of: datetime
              ) -> c2_live.Fit:  # fmt: skip
    """Phase 1a as of `as_of` on the pyramid's frame (C2's fit, started cold)."""
    return c2_live.fit_as_of(df, p.leagues, cfg, as_of, p.name)


def low_of(fit: c2_live.Fit, p: Pyramid) -> int:
    """The division an outside side starts from: the deepest tier with sides in the fit (the
    first listed of its leagues with any); a league with none has its averages at zero."""
    has = {lg for i, lg in enumerate(fit.leagues)
           if fit.league_att[i] != 0.0 or fit.league_def[i] != 0.0}  # fmt: skip
    for t in sorted(set(p.tiers.values()), reverse=True):
        got = [lg for lg, tt in p.tiers.items() if tt == t and lg in has]
        if got:
            return got[0]
    return p.leagues[0]


def division(p: Pyramid, fit: c2_live.Fit, league: int | None, out: bool) -> int | None:
    """A side's division for its tie class: None outside the fit; one below the deepest when
    in the fit but in none of the pyramid's leagues this season."""
    if out:
        return None
    return p.tiers[league] if league is not None else max(p.tiers.values()) + 1


# ------------------------------------------------------------------------ the cup terms and B


def fit_params(train: pl.DataFrame) -> cb.Arr:
    """(h, s, the four offsets) by the ties' score likelihood (D158 part 5's)."""
    lo, hi = gate()["offset_bounds"]
    scored, level = train.filter(~pl.col("level")), train.filter(pl.col("level"))
    res = minimize(cb._nll, cb.START.copy(), args=(scored, level), method="L-BFGS-B",
                   bounds=[bc.BOUNDS, bc.BOUNDS] + [(lo, hi)] * 4)  # fmt: skip
    if not res.success:
        raise RuntimeError(f"cup5 terms: {res.message}")
    return np.asarray(res.x, dtype=float)


def base_at(stats: dict[str, Any], goals: int) -> cb.Arr:
    return cb.base_at(stats, goals, float(gate()["smoothing_a"]))


def class_rates(train: pl.DataFrame) -> dict[str, cb.Arr]:
    """The comparator: earlier ties' 1X2 rates per class (one added to each count); a class
    with no ties takes the pooled rates."""
    pooled = bc.outcome_rates(train)["1X2"]
    return {c: (bc.outcome_rates(train.filter(pl.col("cls") == c))["1X2"]
                if train.filter(pl.col("cls") == c).height else pooled)
            for c in cb.CLASSES}  # fmt: skip


def matrix(row: models.ModelRun, d: pl.DataFrame, goals: int) -> tuple[cb.Arr, float, float]:
    """(P, the model's tail beyond `goals`, w) of one oriented tie frame row."""
    man = row.manifest
    x = np.array([man["params"][k] for k in cb.PARAMS], dtype=float)
    lam, mu = cb.rates(d, x)
    m, tail = dc.score_matrix(float(lam[0]), float(mu[0]), float(d["rho"][0]), goals)
    cls = str(d["cls"][0])
    w = float(man["w"][cls])
    out: cb.Arr = w * m + (1.0 - w) * base_at(man["stats"][cls], goals)
    return out, float(tail), w


def provisional(session: Session) -> models.ModelRun | None:
    """The recorded cup5 blend (terms, offsets, B stats and w per class), or None."""
    MR = models.ModelRun
    return session.scalars(
        select(MR).where(MR.component == COMPONENT, MR.model_name == BLEND,
                         MR.window == WINDOW, MR.status == PROVISIONAL)
        .order_by(MR.created_at.desc(), MR.model_run_id.desc())
    ).first()  # fmt: skip


def verdict(store: RawStore) -> dict[str, Any] | None:
    raw = try_get(store, VERDICT_KEY)
    return None if raw is None else json.loads(raw)


def cup_labels(vd: dict[str, Any], max_worse: float, min_ties: int = MIN_TIES) -> dict[str, str]:
    """D163 (owner, 2026-12-27): each cup labelled on its own from the holdout's per-cup results.
    The checks that are not per cup (H1, H3, leakage, tail) must pass, or every cup fails. Then
    a cup with fewer than `min_ties` holdout ties is not checked (too few to show either way),
    one worse than the class rates by more than `max_worse` fails, the rest are checked."""
    others = [ok for name, ok in vd["checks"].items() if not name.startswith("H2 ")]
    out: dict[str, str] = {}
    for cup, v in vd["per_cup_v_rates"].items():
        if not all(others):
            out[str(cup)] = "failed"
        elif int(v["n"]) < min_ties:
            out[str(cup)] = "not_checked"
        else:
            out[str(cup)] = "failed" if float(v["1X2:log_loss"]["rel"]) > max_worse else "checked"
    return out


def labels(store: RawStore) -> dict[str, str] | None:
    raw = try_get(store, LABELS_KEY)
    return None if raw is None else dict(json.loads(raw)["labels"])


def cup_verdict(vd: dict[str, Any] | None, by_cup: dict[str, str] | None,
                cup: int) -> dict[str, Any] | None:  # fmt: skip
    """The verdict `market_status.women` reads for one cup's ties: D163's label where recorded
    (not checked as no verdict), else the holdout's own."""
    if by_cup is None or str(cup) not in by_cup:
        return vd
    got = by_cup[str(cup)]
    if got == "not_checked":
        return None
    return {"passed": got == "checked", "labels": {"1X2": got}}


# ------------------------------------------------------------------------ weekly refits


def config_hash(cfg: harness.EvalConfig) -> str:
    sel = cfg.phase1a_selected
    h = hashlib.sha256(json.dumps({
        "model": MODEL, "half_life_days": sel.half_life_days, "prior_sd": sel.team_prior_sd,
        "max_goals": cfg.max_goals, "lookback_days": cfg.lookback_days,
        "lag_hours": cfg.result_available_after_hours,
        "pyramids": {k: [p.leagues, [list(s) for s in p.sources]]
                     for k, p in pyramids().items()},
    }, sort_keys=True).encode())  # fmt: skip
    for f in CODE:
        h.update(Path(f).read_bytes())
    return h.hexdigest()[:16]


def key(h: str, country: str, as_of: datetime) -> str:
    return f"{PREFIX}/{h}/{country}/{harness.stamp(as_of)}.npz"


def pending(session: Session, p: Pyramid, as_of: datetime, lag_hours: float) -> int:
    """The pyramid's league matches due final by as_of (within the results lookback) that
    are not: the calendar job hasn't picked their result up."""
    from adatta.adapters.api_football_capture import NO_MATCH
    from adatta.adapters.normalize import FINISHED, SOURCE_ID
    from adatta.model.live import RESULT_LOOKBACK

    M, S, C = models.Match, models.Season, models.Competition
    rows = session.execute(
        select(M.status).join(S, S.season_id == M.season_id)
        .join(C, C.competition_id == S.competition_id)
        .where(C.source_id == SOURCE_ID, C.source_ref.in_([str(x) for x in p.leagues]),
               M.kickoff_time >= as_of - RESULT_LOOKBACK,
               M.kickoff_time <= as_of - timedelta(hours=lag_hours))
    ).all()  # fmt: skip
    return sum(1 for (s,) in rows if s not in FINISHED and s not in NO_MATCH)


def refit(
    session: Session,
    store: RawStore,
    cfg: harness.EvalConfig,
    p: Pyramid,
    as_of: datetime,
    df: pl.DataFrame,
    git_commit: str = "unknown",
) -> models.ModelRun:
    """Fit one pyramid as of `as_of` (or reuse its stored fit) and record it; an existing
    passing row for the same refit is returned unchanged."""
    from adatta.model.backtest import _file_hash

    h = config_hash(cfg)
    MR = models.ModelRun
    for row in session.scalars(
        select(MR).where(MR.component == COMPONENT, MR.window == WINDOW, MR.model_name == MODEL,
                         MR.config_hash == h, MR.as_of == as_of, MR.status == "ok")
    ):  # fmt: skip
        if row.manifest.get("country") == p.name:
            return row
    n = pending(session, p, as_of, cfg.result_available_after_hours)
    if n:
        raise NotReady(f"{p.name}: {n} matches before {as_of:%Y-%m-%d} have no result yet")
    session.commit()  # end the read transaction before the fit (Neon idle limit)
    k = key(h, p.name, as_of)
    cached = try_get(store, k)
    if cached is not None:
        fit, _ = c2_live.decode(cached)
    else:
        fit = fit_as_of(df, p, cfg, as_of)
        store.put(k, c2_live.encode(fit, {"model": MODEL, "config_hash": h}))
    failures = c2_live.gate_failures(fit)
    row = MR(
        model_name=MODEL, component=COMPONENT, status="failed" if failures else "ok",
        created_at=datetime.now(UTC), as_of=as_of, window=WINDOW, git_commit=git_commit,
        config_hash=h, lockfile_hash=_file_hash("uv.lock"),
        data_snapshot_hash=fit.training_hash, seed=SEED, trace_path=k,
        manifest={"country": p.name, "bundle": p.bundle, "leagues": p.leagues,
                  "cups": list(p.cups), "n_train": fit.n_train, "n_teams": len(fit.team_ids),
                  "gate_failures": failures, "rho": fit.params.rho, "decision": "D162"},
    )  # fmt: skip
    session.add(row)
    session.flush()
    return row


def latest(session: Session, now: datetime) -> dict[str, models.ModelRun]:
    """Country -> its newest passing pyramid refit at or before now."""
    MR = models.ModelRun
    rows = session.scalars(
        select(MR).where(MR.component == COMPONENT, MR.window == WINDOW, MR.model_name == MODEL,
                         MR.status == "ok", MR.as_of <= now)
        .order_by(MR.as_of.desc(), MR.model_run_id.desc())
    ).all()  # fmt: skip
    out: dict[str, models.ModelRun] = {}
    for r in rows:
        out.setdefault(str(r.manifest["country"]), r)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m adatta.model.cup5")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("refit", help="this Monday's pyramid fit of every country")
    r.add_argument("--country", action="append", default=None)
    r.add_argument("--as-of", default=None, help="a Monday YYYY-MM-DD (default: this week's)")
    r.add_argument("--cache", default="data/cache", help="local store root (if not R2)")
    args = ap.parse_args(None if argv is None else list(argv))

    from adatta.db.session import get_session
    from adatta.eval.baseline import _git_sha
    from adatta.model import backtest as bt

    if args.as_of and datetime.strptime(args.as_of, "%Y-%m-%d").weekday() != 0:
        print(f"--as-of {args.as_of} is not a Monday: the pyramids refit on Mondays only")
        return
    as_of = (c2_live._parse_as_of(args.as_of) if args.as_of
             else harness.week_start(datetime.now(UTC)))  # fmt: skip
    cfg = c2_live.scoring_config()
    store = bt._store(args.cache)
    failed, not_ready = [], []
    with get_session() as s:
        for name, p in pyramids().items():
            if args.country and name not in args.country:
                continue
            df = frame(p, cfg.result_available_after_hours)
            try:
                row = refit(s, store, cfg, p, as_of, df, git_commit=_git_sha())
            except NotReady as exc:
                print(f"not ready: {exc}")
                not_ready.append(name)
                s.rollback()
                continue
            s.commit()
            print(f"{name} as of {as_of:%Y-%m-%d}: model_run {row.model_run_id} {row.status}; "
                  f"{row.manifest['n_train']} training matches")  # fmt: skip
            if row.status != "ok":
                failed.append(f"{name}: {row.manifest['gate_failures']}")
    if failed:
        raise SystemExit(f"cup5 pyramid refits failed: {failed}")
    if not_ready and args.as_of:
        raise SystemExit(f"not ready: {not_ready}")


if __name__ == "__main__":
    main()
