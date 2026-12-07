"""Phase 6 wave A (D103 (g)): live Phase 1a refits of the wave A bundles.

The same model and arithmetic as the C2 leagues' (`adatta.model.c2_live`: `fit_as_of`, the
stored fit, the gates), reused without changing it, so C2's live fit key is untouched. What
differs is the scope (`adatta.eval.p6a`, `config/p6a_bundles.yml`) and the records: refits
are `phase1a_p6a` rows (component p6a, window live), and only the leagues recorded as
champion at the holdout (`phase1a_p6a_<league>`, D103 (f)) are projected
(`adatta.sim.p6a_serve`). A deterministic point fit: no draws, no intervals. The bundles of
the four leagues under D105's live retest are refitted too, for their shadow forecasts
(`p6a_serve.shadow`), which are stored and never served.

    python -m adatta.model.p6a_live refit                       # every bundle, this Monday
    python -m adatta.model.p6a_live refit --as-of 2026-11-30 --bundle croatia
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore, try_get
from adatta.db import models
from adatta.eval import harness, p6a
from adatta.model import c2_live

MODEL = "phase1a_p6a"  # the live refits' model_name; champions are MODEL_<league>
COMPONENT = p6a.COMPONENT
WINDOW = "live"
PREFIX = "serving/p6a_phase1a"
SEED = c2_live.SEED
TAIL_MAX = c2_live.TAIL_MAX
CODE = ("adatta/model/p6a_live.py", *c2_live.CODE)
NotReady = c2_live.NotReady


def scoring_config() -> harness.EvalConfig:
    return harness.load_config().model_copy(update={"max_goals": p6a.MAX_GOALS})


def config_hash(cfg: harness.EvalConfig) -> str:
    """Changes with the Phase 1a settings, the cap, the window, the wave A scope and this
    code (with the C2 fit code it reuses)."""
    sel = cfg.phase1a_selected
    h = hashlib.sha256(json.dumps({
        "model": MODEL, "half_life_days": sel.half_life_days, "prior_sd": sel.team_prior_sd,
        "max_goals": cfg.max_goals, "lookback_days": cfg.lookback_days,
        "lag_hours": cfg.result_available_after_hours, "p6a": p6a.digest(),
    }, sort_keys=True).encode())  # fmt: skip
    for f in CODE:
        h.update(Path(f).read_bytes())
    return h.hexdigest()[:16]


def key(h: str, bundle: str, as_of: datetime) -> str:
    return f"{PREFIX}/{h}/{bundle}/{harness.stamp(as_of)}.npz"


def champions(session: Session) -> dict[int, models.ModelRun]:
    """League -> its `phase1a_p6a_<league>` champion row; only these are served."""
    MR = models.ModelRun
    rows = session.scalars(
        select(MR).where(MR.component == COMPONENT,
                         MR.model_name.like(f"{MODEL}\\_%", escape="\\"),
                         MR.status == "champion").order_by(MR.model_run_id)
    ).all()  # fmt: skip
    return {int(r.manifest["league_id"]): r for r in rows}


def refit(session: Session, store: RawStore, cfg: harness.EvalConfig, bundle: str,
          as_of: datetime, df: pl.DataFrame, conf: p6a.P6aConfig,
          git_commit: str = "unknown") -> models.ModelRun:  # fmt: skip
    """Fit one bundle as of `as_of` (or reuse its stored fit) and record it, as
    `c2_live.refit`. An existing passing row for the same refit is returned unchanged."""
    from adatta.model.backtest import _file_hash

    h = config_hash(cfg)
    MR = models.ModelRun
    for row in session.scalars(
        select(MR).where(MR.component == COMPONENT, MR.window == WINDOW, MR.model_name == MODEL,
                         MR.config_hash == h, MR.as_of == as_of, MR.status == "ok")
    ):  # fmt: skip
        if row.manifest.get("bundle") == bundle:
            return row
    leagues = conf.bundles[bundle]
    lag = cfg.result_available_after_hours
    n = sum(c2_live.pending_results(session, lg, as_of, lag, conf)
            for lg in conf.targets_of(bundle))  # fmt: skip
    if n:
        raise NotReady(f"{bundle}: {n} matches before {as_of:%Y-%m-%d} have no result yet")
    session.commit()  # end the read transaction before the fit (Neon idle limit)
    k = key(h, bundle, as_of)
    cached = try_get(store, k)
    if cached is not None:
        fit, _ = c2_live.decode(cached)
    else:
        fit = c2_live.fit_as_of(df, leagues, cfg, as_of, bundle)
        store.put(k, c2_live.encode(fit, {"model": MODEL, "config_hash": h}))
    failures = c2_live.gate_failures(fit)
    row = MR(
        model_name=MODEL, component=COMPONENT, status="failed" if failures else "ok",
        created_at=datetime.now(UTC), as_of=as_of, window=WINDOW, git_commit=git_commit,
        config_hash=h, lockfile_hash=_file_hash("uv.lock"),
        data_snapshot_hash=fit.training_hash, seed=SEED, trace_path=k,
        manifest={"bundle": bundle, "leagues": leagues, "n_train": fit.n_train,
                  "n_teams": len(fit.team_ids), "gate_failures": failures,
                  "half_life_days": cfg.phase1a_selected.half_life_days,
                  "team_prior_sd": cfg.phase1a_selected.team_prior_sd,
                  "max_goals": cfg.max_goals, "rho": fit.params.rho},
    )  # fmt: skip
    session.add(row)
    session.flush()
    return row


def served_bundles(session: Session, conf: p6a.P6aConfig) -> list[str]:
    """Bundles with at least one champion league (the only ones refitted)."""
    champs = champions(session)
    return [b for b in conf.bundles if any(lg in champs for lg in conf.targets_of(b))]


def refit_bundles(session: Session, conf: p6a.P6aConfig) -> list[str]:
    """The served bundles, and those with a league under D105's live retest (refitted for its
    shadow forecasts, never served), in the config's order."""
    from adatta.sim import p6a_serve

    gate = p6a_serve.retest_gate()
    served = set(served_bundles(session, conf))
    return [b for b in conf.bundles
            if b in served or p6a_serve.retest_leagues(conf, b, gate)]  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m adatta.model.p6a_live")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("refit", help="this Monday's Phase 1a refit of every served bundle")
    r.add_argument("--bundle", action="append", default=None)
    r.add_argument("--as-of", default=None, help="a Monday YYYY-MM-DD (default: this week's)")
    r.add_argument("--cache", default="data/cache", help="local store root (if not R2)")
    args = ap.parse_args()

    from adatta.db.session import get_session
    from adatta.eval.baseline import _git_sha
    from adatta.model import backtest as bt

    cfg, conf = scoring_config(), p6a.load_config()
    if args.as_of and datetime.strptime(args.as_of, "%Y-%m-%d").weekday() != 0:
        print(f"--as-of {args.as_of} is not a Monday: wave A refits on Mondays only; skipped")
        return
    as_of = (c2_live._parse_as_of(args.as_of) if args.as_of
             else harness.week_start(datetime.now(UTC)))  # fmt: skip
    store = bt._store(args.cache)
    failed, not_ready = [], []
    from adatta.sim import p6a_serve

    with get_session() as s:
        for bundle in args.bundle or refit_bundles(s, conf):
            df = bt._load(conf.bundles[bundle])
            try:
                row = refit(s, store, cfg, bundle, as_of, df, conf, git_commit=_git_sha())
            except NotReady as exc:
                print(f"not ready: {exc}")
                not_ready.append(bundle)
                s.rollback()
                continue
            s.commit()
            print(f"{bundle} as of {as_of:%Y-%m-%d}: model_run {row.model_run_id} {row.status}; "
                  f"{row.manifest['n_train']} training matches")  # fmt: skip
            if row.status != "ok":
                failed.append(f"{bundle}: {row.manifest['gate_failures']}")
                continue
            try:  # D105: the retested leagues' shadow forecasts, stored once
                n = p6a_serve.shadow(s, store, cfg, conf, bundle, row, df)
            except Exception as exc:  # a shadow failure never stops the other bundles
                s.rollback()
                failed.append(f"{bundle} shadow: {type(exc).__name__}: {exc}")
                continue
            s.rollback()
            if n is not None:
                print(f"{bundle} shadow (D105): {n} forecasts stored")
    if failed:
        raise SystemExit(f"wave A Phase 1a refits failed: {failed}")
    if not_ready and args.as_of:
        raise SystemExit(f"not ready: {not_ready}")


if __name__ == "__main__":
    main()
