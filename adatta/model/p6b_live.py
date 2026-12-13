"""Phase 6 wave B (D108 (g)): live Phase 1a refits of the wave B bundles.

Wave A's route (`adatta.model.p6a_live`) with two differences the holdout scored:
- the leagues in `no_home` (Gibraltar's and Andorra's, D108 choice 3 (a)) are fitted with
  their home term fixed at 0 (`adatta.eval.shared_grounds.without_home`, D109's fit);
- Gibraltar's matrices go to 30 goals (`max_goals_by_bundle`), the rest to 20.
`c2_live` (C2's live fit key) and `p6a_live` (wave A's) are reused, never edited: a bundle
with no `no_home` league is fitted by `c2_live.fit_as_of` itself; one with is fitted by
`fit_as_of` below, the same arithmetic with D109's fitter.

Refits are `phase1a_p6b` rows (component p6b, window live). Only leagues recorded as champion
at the holdout (`phase1a_p6b_<league>`, D108 (f)) are projected (`adatta.sim.p6b_serve`). The
bundles of the leagues under the live retest (D108 choice 2 (a)) are refitted too, for their
shadow forecasts, which are stored and never served.

    python -m adatta.model.p6b_live refit                       # every bundle, this Monday
    python -m adatta.model.p6b_live refit --as-of 2026-12-14 --bundle ukraine
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore, try_get
from adatta.db import models
from adatta.eval import harness, p6b
from adatta.model import c2_live
from adatta.model import dixon_coles as dc

MODEL = "phase1a_p6b"  # the live refits' model_name; champions are MODEL_<league>
COMPONENT = p6b.COMPONENT
WINDOW = "live"
PREFIX = "serving/p6b_phase1a"
SEED = c2_live.SEED
TAIL_MAX = c2_live.TAIL_MAX
CODE = ("adatta/model/p6b_live.py", "adatta/eval/shared_grounds.py", *c2_live.CODE)
NotReady = c2_live.NotReady


def scoring_config() -> harness.EvalConfig:
    """D53's 20 goals; a bundle with more (`max_goals_by_bundle`) gets them in its markets."""
    return harness.load_config().model_copy(update={"max_goals": p6b.MAX_GOALS})


def config_hash(cfg: harness.EvalConfig) -> str:
    """Changes with the Phase 1a settings, the cap, the window, the wave B scope (with
    `no_home` and the matrix sizes) and this code (with the fit code it reuses)."""
    sel = cfg.phase1a_selected
    h = hashlib.sha256(json.dumps({
        "model": MODEL, "half_life_days": sel.half_life_days, "prior_sd": sel.team_prior_sd,
        "max_goals": cfg.max_goals, "lookback_days": cfg.lookback_days,
        "lag_hours": cfg.result_available_after_hours, "p6b": p6b.digest(),
    }, sort_keys=True).encode())  # fmt: skip
    for f in CODE:
        h.update(Path(f).read_bytes())
    return h.hexdigest()[:16]


def key(h: str, bundle: str, as_of: datetime) -> str:
    return f"{PREFIX}/{h}/{bundle}/{harness.stamp(as_of)}.npz"


def fit_as_of(df: pl.DataFrame, leagues: list[int], cfg: harness.EvalConfig, as_of: datetime,
              bundle: str, conf: p6b.P6bConfig) -> c2_live.Fit:  # fmt: skip
    """Phase 1a as of `as_of`, as one `harness.walk_forward` refit of `p6b.predictions` at that
    time: `c2_live.fit_as_of` when the bundle has no `no_home` league; otherwise the same
    training rows and arithmetic with D109's fitter."""
    fitter = p6b.fitter(leagues, conf)
    if fitter is None:
        return c2_live.fit_as_of(df, leagues, cfg, as_of, bundle)
    sel = cfg.phase1a_selected
    day = c2_live.DAY
    secs = np.array([round(t.timestamp()) for t in df["kickoff"].to_list()], dtype=np.int64)
    lag = round(cfg.result_available_after_hours * 3600)
    avail = np.array([round(t.timestamp()) for t in df["available_at"].to_list()],
                     dtype=np.int64)  # fmt: skip
    asof_s = round(as_of.timestamp())
    train = np.flatnonzero((avail <= asof_s) & (secs + lag <= asof_s)
                           & (secs >= asof_s - cfg.lookback_days * int(day)))  # fmt: skip
    if not len(train):
        raise ValueError(f"{bundle}: no training match observable as of {as_of:%Y-%m-%d}")
    kick = np.array([t.timestamp() for t in df["kickoff"].to_list()]) / day
    league_idx = {lid: i for i, lid in enumerate(leagues)}
    home_all, away_all = df["home"].to_numpy(), df["away"].to_numpy()
    lg_all = np.array([league_idx[x] for x in df["league_id"].to_list()], dtype=np.int64)
    teams = np.unique(np.concatenate([home_all[train], away_all[train]]))
    tix = {int(t): i for i, t in enumerate(teams)}
    home = np.array([tix[int(t)] for t in home_all[train]], dtype=np.int64)
    away = np.array([tix[int(t)] for t in away_all[train]], dtype=np.int64)
    league = lg_all[train]
    hg, ag = df["hg"].to_numpy()[train], df["ag"].to_numpy()[train]
    age = as_of.timestamp() / day - kick[train]
    weights = (np.ones_like(age) if sel.half_life_days is None
               else np.exp(-np.log(2) * age / sel.half_life_days))  # fmt: skip
    data = dc.MatchData(home=home, away=away, league=league, hg=hg, ag=ag, weight=weights,
                        n_teams=len(teams), n_leagues=len(leagues),
                        ridge=dc.ridge_for(sel.team_prior_sd), open_ridge=0.0,
                        mover_home=None, mover_away=None, shift_ridge=0.0)  # fmt: skip
    params, _ = fitter(data, None)
    league_att, league_def = np.zeros(len(leagues)), np.zeros(len(leagues))
    for li in range(len(leagues)):
        members = np.unique(np.concatenate([home[league == li], away[league == li]]))
        if len(members):
            league_att[li] = params.attack[members].mean()
            league_def[li] = params.defence[members].mean()
    h = hashlib.sha256()
    for a in (teams, home, away, league, hg, ag, weights):
        h.update(np.ascontiguousarray(a).tobytes())
    return c2_live.Fit(bundle=bundle, as_of=as_of, leagues=list(leagues), team_ids=teams,
                       counts=np.bincount(np.concatenate([home, away]), minlength=len(teams)),
                       params=params, league_att=league_att, league_def=league_def,
                       n_train=len(train), training_hash=h.hexdigest())  # fmt: skip


def champions(session: Session) -> dict[int, models.ModelRun]:
    """League -> its `phase1a_p6b_<league>` champion row; only these are served."""
    MR = models.ModelRun
    rows = session.scalars(
        select(MR).where(MR.component == COMPONENT,
                         MR.model_name.like(f"{MODEL}\\_%", escape="\\"),
                         MR.status == "champion").order_by(MR.model_run_id)
    ).all()  # fmt: skip
    return {int(r.manifest["league_id"]): r for r in rows}


def refit(session: Session, store: RawStore, cfg: harness.EvalConfig, bundle: str,
          as_of: datetime, df: pl.DataFrame, conf: p6b.P6bConfig,
          git_commit: str = "unknown") -> models.ModelRun:  # fmt: skip
    """Fit one bundle as of `as_of` (or reuse its stored fit) and record it, as
    `p6a_live.refit`. An existing passing row for the same refit is returned unchanged."""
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
        fit = fit_as_of(df, leagues, cfg, as_of, bundle, conf)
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
                  "max_goals": conf.max_goals(bundle), "rho": fit.params.rho,
                  "no_home": [lg for lg in leagues if lg in conf.no_home]},
    )  # fmt: skip
    session.add(row)
    session.flush()
    return row


def served_bundles(session: Session, conf: p6b.P6bConfig) -> list[str]:
    """Bundles with at least one champion league."""
    champs = champions(session)
    return [b for b in conf.bundles if any(lg in champs for lg in conf.targets_of(b))]


def refit_bundles(session: Session, conf: p6b.P6bConfig) -> list[str]:
    """The served bundles, and those with a league under the live retest (refitted for its
    shadow forecasts, never served), in the config's order."""
    from adatta.sim import p6b_serve

    gate = p6b_serve.retest_gate()
    served = set(served_bundles(session, conf))
    return [b for b in conf.bundles
            if b in served or p6b_serve.retest_leagues(conf, b, gate)]  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m adatta.model.p6b_live")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("refit", help="this Monday's Phase 1a refit of every wave B bundle")
    r.add_argument("--bundle", action="append", default=None)
    r.add_argument("--as-of", default=None, help="a Monday YYYY-MM-DD (default: this week's)")
    r.add_argument("--cache", default="data/cache", help="local store root (if not R2)")
    args = ap.parse_args()

    from adatta.db.session import get_session
    from adatta.eval.baseline import _git_sha
    from adatta.model import backtest as bt
    from adatta.sim import p6b_serve

    cfg, conf = scoring_config(), p6b.load_config()
    if args.as_of and datetime.strptime(args.as_of, "%Y-%m-%d").weekday() != 0:
        print(f"--as-of {args.as_of} is not a Monday: wave B refits on Mondays only; skipped")
        return
    as_of = (c2_live._parse_as_of(args.as_of) if args.as_of
             else harness.week_start(datetime.now(UTC)))  # fmt: skip
    store = bt._store(args.cache)
    failed, not_ready = [], []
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
            try:  # D108 choice 2 (a): the retested leagues' shadow forecasts, stored once
                n = p6b_serve.shadow(s, store, cfg, conf, bundle, row, df)
            except Exception as exc:  # a shadow failure never stops the other bundles
                s.rollback()
                failed.append(f"{bundle} shadow: {type(exc).__name__}: {exc}")
                continue
            s.rollback()
            if n is not None:
                print(f"{bundle} shadow (D108 retest): {n} forecasts stored")
    if failed:
        raise SystemExit(f"wave B Phase 1a refits failed: {failed}")
    if not_ready and args.as_of:
        raise SystemExit(f"not ready: {not_ready}")


if __name__ == "__main__":
    main()
