"""Youth club leagues (D121 step 3): live Phase 1a refits of the youth bundles.

Wave B's route (`adatta.model.p6b_live`), reused and never edited, as the holdout scored it:
each league fitted alone with `phase1a_selected` and 20-goal matrices, renamed sides linked
(`youth.load_matches`). No youth league is without a home term, so every bundle is fitted by
`c2_live.fit_as_of` through `p6b_live.fit_as_of`.

One addition for serving only: a fit knows a renamed side under the first id of its chain (the
training rows are relinked), while a fixture carries the side's current id. `with_aliases`
gives every later id of a chain the same strength and history count as its first id before
the fit is stored, so every reader of the fit (markets, the confidence profile, the match
view) finds the side. The training rows, parameters and fit are unchanged.

Refits are `phase1a_youth` rows (component youth, window live). Only leagues recorded as
champion at their holdout (`phase1a_youth_<league>`) are projected (`adatta.sim.youth_serve`).
The bundles of the leagues under the live retest (O42) are refitted too, for their shadow
forecasts, which are stored and never served.

    python -m adatta.model.youth_live refit                       # every served bundle, this Monday
    python -m adatta.model.youth_live refit --as-of 2027-01-11 --bundle russia_youth
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore, try_get
from adatta.db import models
from adatta.eval import harness, youth
from adatta.model import c2_live, p6b_live

MODEL = youth.MODEL_NAME  # the live refits' model_name; champions are MODEL_<league>
COMPONENT = youth.COMPONENT
WINDOW = "live"
PREFIX = "serving/youth_phase1a"
SEED = c2_live.SEED
TAIL_MAX = c2_live.TAIL_MAX
CODE = ("adatta/model/youth_live.py", *p6b_live.CODE)
NotReady = c2_live.NotReady


def scoring_config(bundle: str, conf: youth.YouthConfig | None = None) -> harness.EvalConfig:
    """Phase 1a's selected settings and the bundle's matrix size (20 goals)."""
    conf = conf or youth.load_config()
    return harness.load_config().model_copy(update={"max_goals": conf.max_goals(bundle)})


def config_hash(cfg: harness.EvalConfig) -> str:
    """Changes with the Phase 1a settings, the cap, the window, the youth scope (with the
    rename rule) and this code (with the fit code it reuses)."""
    sel = cfg.phase1a_selected
    h = hashlib.sha256(json.dumps({
        "model": MODEL, "half_life_days": sel.half_life_days, "prior_sd": sel.team_prior_sd,
        "max_goals": cfg.max_goals, "lookback_days": cfg.lookback_days,
        "lag_hours": cfg.result_available_after_hours, "youth": youth.digest(),
    }, sort_keys=True).encode())  # fmt: skip
    for f in CODE:
        h.update(Path(f).read_bytes())
    return h.hexdigest()[:16]


def key(h: str, bundle: str, as_of: datetime) -> str:
    return f"{PREFIX}/{h}/{bundle}/{harness.stamp(as_of)}.npz"


def fit_as_of(df: pl.DataFrame, leagues: list[int], cfg: harness.EvalConfig, as_of: datetime,
              bundle: str, conf: youth.YouthConfig | None = None) -> c2_live.Fit:  # fmt: skip
    """Phase 1a as of `as_of`: one cold `walk_forward` refit of `p6b.predictions` at that time
    (wave B's `fit_as_of`), on the relinked rows."""
    return p6b_live.fit_as_of(df, leagues, cfg, as_of, bundle, conf or youth.load_config())


def with_aliases(fit: c2_live.Fit, alias: dict[int, int]) -> c2_live.Fit:
    """`fit` with every renamed id (`alias`: later id -> first id of its chain) whose first id
    the fit knows added as a copy of it: same attack, defence and training count. Ids the fit
    already has are left alone."""
    known = {int(t): i for i, t in enumerate(fit.team_ids)}
    extra = sorted((int(t), known[int(c)]) for t, c in alias.items()
                   if int(c) in known and int(t) not in known)  # fmt: skip
    if not extra:
        return fit
    ids = np.array([t for t, _ in extra], dtype=fit.team_ids.dtype)
    src = np.array([i for _, i in extra], dtype=np.int64)
    p = fit.params
    params = replace(p, attack=np.concatenate([p.attack, p.attack[src]]),
                     defence=np.concatenate([p.defence, p.defence[src]]))  # fmt: skip
    return replace(fit, team_ids=np.concatenate([fit.team_ids, ids]),
                   counts=np.concatenate([fit.counts, fit.counts[src]]), params=params)  # fmt: skip


def champions(session: Session) -> dict[int, models.ModelRun]:
    """League -> its `phase1a_youth_<league>` champion row; only these are served."""
    MR = models.ModelRun
    rows = session.scalars(
        select(MR).where(MR.component == COMPONENT,
                         MR.model_name.like(f"{MODEL}\\_%", escape="\\"),
                         MR.status == "champion").order_by(MR.model_run_id)
    ).all()  # fmt: skip
    return {int(r.manifest["league_id"]): r for r in rows}


def refit(session: Session, store: RawStore, bundle: str, as_of: datetime, df: pl.DataFrame,
          conf: youth.YouthConfig, git_commit: str = "unknown") -> models.ModelRun:  # fmt: skip
    """Fit one bundle as of `as_of` (or reuse its stored fit) and record it, as
    `p6b_live.refit`, with the bundle's renamed ids added (`with_aliases`). An existing passing
    row for the same refit is returned unchanged."""
    from adatta.model.backtest import _file_hash

    cfg = scoring_config(bundle, conf)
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
    alias = youth.aliases(session, leagues)
    session.commit()  # end the read transaction before the fit (Neon idle limit)
    k = key(h, bundle, as_of)
    cached = try_get(store, k)
    if cached is not None:
        fit, _ = c2_live.decode(cached)
    else:
        fit = with_aliases(fit_as_of(df, leagues, cfg, as_of, bundle, conf), alias)
        store.put(k, c2_live.encode(fit, {"model": MODEL, "config_hash": h}))
    failures = c2_live.gate_failures(fit)
    row = MR(
        model_name=MODEL, component=COMPONENT, status="failed" if failures else "ok",
        created_at=datetime.now(UTC), as_of=as_of, window=WINDOW, git_commit=git_commit,
        config_hash=h, lockfile_hash=_file_hash("uv.lock"),
        data_snapshot_hash=fit.training_hash, seed=SEED, trace_path=k,
        manifest={"bundle": bundle, "leagues": leagues, "n_train": fit.n_train,
                  "n_teams": len(fit.team_ids), "aliases": len(alias),
                  "gate_failures": failures,
                  "half_life_days": cfg.phase1a_selected.half_life_days,
                  "team_prior_sd": cfg.phase1a_selected.team_prior_sd,
                  "max_goals": cfg.max_goals, "rho": fit.params.rho, "no_home": []},
    )  # fmt: skip
    session.add(row)
    session.flush()
    return row


def served_bundles(session: Session, conf: youth.YouthConfig) -> list[str]:
    """Bundles with a champion league."""
    champs = champions(session)
    return [b for b in conf.bundles if any(lg in champs for lg in conf.targets_of(b))]


def refit_bundles(session: Session, conf: youth.YouthConfig) -> list[str]:
    """The served bundles, and those with a league under the live retest (refitted for its
    shadow forecasts, never served), in the config's order."""
    from adatta.sim import youth_serve

    gate = youth_serve.retest_gate()
    served = set(served_bundles(session, conf))
    return [b for b in conf.bundles
            if b in served or youth_serve.retest_leagues(conf, b, gate)]  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m adatta.model.youth_live")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("refit", help="this Monday's Phase 1a refit of every youth bundle")
    r.add_argument("--bundle", action="append", default=None)
    r.add_argument("--as-of", default=None, help="a Monday YYYY-MM-DD (default: this week's)")
    r.add_argument("--cache", default="data/cache", help="local store root (if not R2)")
    args = ap.parse_args()

    from adatta.db.session import get_session
    from adatta.eval.baseline import _git_sha
    from adatta.model import backtest as bt
    from adatta.sim import youth_serve

    conf = youth.load_config()
    if args.as_of and datetime.strptime(args.as_of, "%Y-%m-%d").weekday() != 0:
        print(f"--as-of {args.as_of} is not a Monday: youth refits on Mondays only; skipped")
        return
    as_of = (c2_live._parse_as_of(args.as_of) if args.as_of
             else harness.week_start(datetime.now(UTC)))  # fmt: skip
    store = bt._store(args.cache)
    failed, not_ready = [], []
    with get_session() as s:
        for bundle in args.bundle or refit_bundles(s, conf):
            df = bt._load(conf.bundles[bundle])
            try:
                row = refit(s, store, bundle, as_of, df, conf, git_commit=_git_sha())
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
            try:  # O42: the retested leagues' shadow forecasts, stored once
                n = youth_serve.shadow(s, store, conf, bundle, row, df)
            except Exception as exc:  # a shadow failure never stops the other bundles
                s.rollback()
                failed.append(f"{bundle} shadow: {type(exc).__name__}: {exc}")
                continue
            s.rollback()
            if n is not None:
                print(f"{bundle} shadow (O42 retest): {n} forecasts stored")
    if failed:
        raise SystemExit(f"youth Phase 1a refits failed: {failed}")
    if not_ready and args.as_of:
        raise SystemExit(f"not ready: {not_ready}")


if __name__ == "__main__":
    main()
