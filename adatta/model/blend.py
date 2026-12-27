"""D158 part 2: the leagues that failed their holdout, served blended with base rates.

Owner, 2026-12-24 ("Approve D158", then "Start part 2 now"; choice (1)(a)). Each failed league
is served P = w * M + (1 - w) * B (`config/blend_gate.yml`): M its family's Phase 1a score
matrix from the live weekly refit, B its base matrix from the same training rows, w fitted on
dev seasons (`adatta.eval.blend`) and recorded as a `provisional` row (`<model>_<league>`, the
family's component). The families' modules are called, never edited, so the served fits, their
keys and the champions' forecasts do not change.

Weekly (Mondays, after the families' own refits): each provisional league's bundle is refitted
by its family's `refit` (reused when already done) and its B stored beside it (a `blend` row,
window live, trace in the store). Serving (`adatta.sim.c2_serve`) blends the two.

    python -m adatta.model.blend refit                      # this Monday
    python -m adatta.model.blend refit --as-of 2026-12-21
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar
from scipy.stats import poisson
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore, try_get
from adatta.db import models
from adatta.eval import harness
from adatta.model import c2_live

Arr = NDArray[np.float64]
GATE = "config/blend_gate.yml"
CODE = ("adatta/model/blend.py", GATE)
COMPONENT = MODEL = "blend"
WINDOW = "live"
PREFIX = "serving/blend"
PROVISIONAL = "provisional"
DAY = 86400


@cache
def gate(path: str = GATE) -> dict[str, Any]:
    out: dict[str, Any] = yaml.safe_load(Path(path).read_text())
    return out


def digest(files: tuple[str, ...] = CODE) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update(Path(f).read_bytes())
    return h.hexdigest()[:16]


# ------------------------------------------------------------------------------- the math


def window(df: pl.DataFrame, as_of: datetime, cfg: harness.EvalConfig) -> NDArray[np.int64]:
    """The fit's training rows as of `as_of` (`c2_live.fit_as_of`'s selection)."""
    secs = np.array([round(t.timestamp()) for t in df["kickoff"].to_list()], dtype=np.int64)
    lag = round(cfg.result_available_after_hours * 3600)
    avail = (np.array([round(t.timestamp()) for t in df["available_at"].to_list()],
                      dtype=np.int64) if "available_at" in df.columns else secs + lag)  # fmt: skip
    s = round(as_of.timestamp())
    return np.flatnonzero((avail <= s) & (secs + lag <= s)
                          & (secs >= s - cfg.lookback_days * DAY))  # fmt: skip


def base_matrix(df: pl.DataFrame, league: int, as_of: datetime, cfg: harness.EvalConfig,
                goals: int, a: float | None = None) -> Arr:  # fmt: skip
    """B: the league's weighted score counts over the fit's window, smoothed toward the
    independent Poisson matrix at its weighted mean goals (the bundle's when it has none)."""
    a = float(gate()["smoothing_a"]) if a is None else a
    idx = window(df, as_of, cfg)
    if not len(idx):
        raise ValueError(f"league {league}: no training match observable as of {as_of:%Y-%m-%d}")
    kick = np.array([t.timestamp() for t in df["kickoff"].to_list()])[idx] / DAY
    hl = cfg.phase1a_selected.half_life_days
    age = as_of.timestamp() / DAY - kick
    wt = np.ones_like(age) if hl is None else np.exp(-np.log(2) * age / hl)
    hg, ag = df["hg"].to_numpy()[idx], df["ag"].to_numpy()[idx]
    own = df["league_id"].to_numpy()[idx] == league
    r = own if own.any() else np.ones_like(own)
    lam = float((wt[r] * hg[r]).sum() / wt[r].sum())
    mu = float((wt[r] * ag[r]).sum() / wt[r].sum())
    g = np.arange(goals + 1)
    p0 = np.outer(poisson.pmf(g, lam), poisson.pmf(g, mu))
    p0 /= p0.sum()
    c = np.zeros((goals + 1, goals + 1))
    np.add.at(c, (np.minimum(hg[own], goals), np.minimum(ag[own], goals)), wt[own])
    b = (c + a * p0) / (float(wt[own].sum()) + a)
    out: Arr = b / b.sum()
    return out


def mix(m: Arr, b: Arr, w: float) -> Arr:
    out: Arr = w * m + (1.0 - w) * b
    return out


def best_w(m_obs: Arr, b_obs: Arr) -> float:
    """The w in [0, 1] maximising the summed log probability of the observed scores (the
    log likelihood is concave in w, so the bounds are checked by its slope)."""
    if not len(m_obs):
        return 0.0
    if float(((m_obs - b_obs) / b_obs).sum()) <= 0:
        return 0.0
    if float(((m_obs - b_obs) / m_obs).sum()) >= 0:
        return 1.0
    res = minimize_scalar(lambda w: -float(np.log(w * m_obs + (1 - w) * b_obs).sum()),
                          bounds=(0.0, 1.0), method="bounded",
                          options={"xatol": 1e-6})  # fmt: skip
    return float(res.x)


def shrink(w_league: float, n: int, w_family: float, k: float | None = None) -> float:
    k = float(gate()["weight"]["shrink_k"]) if k is None else k
    return (n * w_league + k * w_family) / (n + k)


# --------------------------------------------------------------------------- the families


@dataclass(frozen=True)
class Fam:
    """One family as the blend uses it: its own modules' functions, never edited."""

    name: str
    component: str
    model: str
    conf: Callable[[], Any]
    cfg: Callable[[str, Any], harness.EvalConfig]  # (bundle, conf) -> the fit's settings
    load: Callable[[Session, str, harness.EvalConfig, Any], pl.DataFrame]
    fit: Callable[..., c2_live.Fit]  # (df, leagues, cfg, as_of, bundle, conf)
    refit: Callable[..., models.ModelRun]  # (session, store, cfg, bundle, as_of, df, conf, git)
    failed: Callable[[Any], dict[int, str]]  # (conf) -> failed league -> bundle


def _bt_load(session: Session, bundle: str, cfg: harness.EvalConfig, conf: Any) -> pl.DataFrame:
    from adatta.model import backtest as bt

    return bt._load(conf.bundles[bundle])


def _rejected(name: str) -> Callable[[Any], dict[int, str]]:
    def failed(conf: Any) -> dict[int, str]:
        ids = {int(x) for x in json.loads(Path(gate()["families"][name]).read_text())["rejected"]}
        return {lg: b for b in conf.bundles for lg in conf.targets_of(b) if lg in ids}

    return failed


def _tier2_failed(conf: Any) -> dict[int, str]:
    ids = {int(x) for x in json.loads(Path(gate()["families"]["tier2"]).read_text())["failed"]}
    return {int(lg): b for b, d in conf.division_of.items() if d.id in ids for lg in d.second}


@cache
def families() -> dict[str, Fam]:
    from adatta.eval import p6a, p6b, p6c, p6d, p6e, wclub, youth
    from adatta.model import (
        p6a_live,
        p6b_live,
        p6c_live,
        p6d_live,
        p6e_live,
        tier2_live,
        wclub_live,
        youth_live,
    )

    def plain(live: Any) -> Callable[[str, Any], harness.EvalConfig]:
        return lambda b, conf: live.scoring_config()

    def per_bundle(live: Any) -> Callable[[str, Any], harness.EvalConfig]:
        return lambda b, conf: live.scoring_config(b, conf)

    def with_cfg(live: Any) -> Callable[..., models.ModelRun]:
        return lambda s, st, cfg, b, t, df, conf, git: live.refit(s, st, cfg, b, t, df, conf,
                                                                  git_commit=git)  # fmt: skip

    def no_cfg(live: Any) -> Callable[..., models.ModelRun]:
        return lambda s, st, cfg, b, t, df, conf, git: live.refit(s, st, b, t, df, conf,
                                                                  git_commit=git)  # fmt: skip

    def own_fit(live: Any) -> Callable[..., c2_live.Fit]:
        return lambda df, lgs, cfg, t, b, conf: live.fit_as_of(df, lgs, cfg, t, b, conf)

    def c2_fit(df: pl.DataFrame, lgs: list[int], cfg: harness.EvalConfig, t: datetime, b: str,
               conf: Any) -> c2_live.Fit:  # fmt: skip
        return c2_live.fit_as_of(df, lgs, cfg, t, b)

    out = [
        Fam("p6a", p6a_live.COMPONENT, p6a_live.MODEL, p6a.load_config, plain(p6a_live), _bt_load,
            c2_fit, with_cfg(p6a_live), _rejected("p6a")),
        Fam("p6b", p6b_live.COMPONENT, p6b_live.MODEL, p6b.load_config, plain(p6b_live), _bt_load,
            own_fit(p6b_live), with_cfg(p6b_live), _rejected("p6b")),
        Fam("wclub", wclub_live.COMPONENT, wclub_live.MODEL, wclub.load_config,
            per_bundle(wclub_live), _bt_load, own_fit(wclub_live), no_cfg(wclub_live),
            _rejected("wclub")),
        Fam("p6c", p6c_live.COMPONENT, p6c_live.MODEL, p6c.load_config, per_bundle(p6c_live),
            _bt_load, own_fit(p6c_live), no_cfg(p6c_live), _rejected("p6c")),
        Fam("youth", youth_live.COMPONENT, youth_live.MODEL, youth.load_config,
            per_bundle(youth_live), _bt_load, own_fit(youth_live), no_cfg(youth_live),
            _rejected("youth")),
        Fam("p6d", p6d_live.COMPONENT, p6d_live.MODEL, p6d.load_config, per_bundle(p6d_live),
            _bt_load, own_fit(p6d_live), no_cfg(p6d_live), _rejected("p6d")),
        Fam("p6e", p6e_live.COMPONENT, p6e_live.MODEL, p6e.load_config, per_bundle(p6e_live),
            _bt_load, own_fit(p6e_live), no_cfg(p6e_live), _rejected("p6e")),
        Fam("tier2", tier2_live.COMPONENT, tier2_live.MODEL, tier2_live.load_config,
            plain(tier2_live), lambda s, b, cfg, conf: tier2_live.load(s, b, cfg, conf),
            own_fit(tier2_live), no_cfg(tier2_live), _tier2_failed),
    ]  # fmt: skip
    return {f.name: f for f in out}


def goals_for(conf: Any, bundle: str) -> int:
    """The matrix size serving computes every market at (`c2_serve.run_projection`)."""
    goals = c2_live.scoring_config().max_goals
    if hasattr(conf, "max_goals"):
        goals = max(goals, conf.max_goals(bundle))
    return int(goals)


@cache
def captured() -> frozenset[int]:
    """The leagues the live capture loads: only these are refitted and served blended (the
    rest have no fresh results; D158 parts 3-4 capture them)."""
    from adatta.api.coverage import captured_leagues

    return frozenset(int(x) for x in captured_leagues())


def provisional(session: Session, fam: Fam, live: bool = False) -> dict[int, models.ModelRun]:
    """League -> its latest `provisional` row (the dev run's weight), for one family; with
    `live`, the captured leagues only."""
    MR = models.ModelRun
    rows = session.scalars(
        select(MR).where(MR.component == fam.component,
                         MR.model_name.like(f"{fam.model}\\_%", escape="\\"),
                         MR.status == PROVISIONAL).order_by(MR.model_run_id)
    ).all()  # fmt: skip
    out = {int(r.manifest["league_id"]): r for r in rows}
    return {lg: r for lg, r in out.items() if lg in captured()} if live else out


# ----------------------------------------------------------------------------- the store


def encode(bs: dict[int, Arr]) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, **{str(lg): b for lg, b in bs.items()})  # type: ignore[arg-type]
    return buf.getvalue()


def decode(raw: bytes) -> dict[int, Arr]:
    with np.load(io.BytesIO(raw)) as z:
        return {int(k): np.asarray(z[k], dtype=np.float64) for k in z.files}


def key(fam: str, bundle: str, as_of: datetime) -> str:
    return f"{PREFIX}/{digest()}/{fam}/{bundle}/{harness.stamp(as_of)}.npz"


def latest(session: Session, now: datetime) -> dict[int, models.ModelRun]:
    """Family refit id -> the blend row built beside it (as_of <= now)."""
    MR = models.ModelRun
    rows = session.scalars(
        select(MR).where(MR.component == COMPONENT, MR.window == WINDOW, MR.status == "ok",
                         MR.as_of <= now).order_by(MR.model_run_id)
    ).all()  # fmt: skip
    return {int(r.manifest["refit"]): r for r in rows}


# ------------------------------------------------------------------------- weekly refits


def refit(session: Session, store: RawStore, fam: Fam, bundle: str, as_of: datetime,
          leagues: list[int], git_commit: str = "unknown") -> models.ModelRun | None:  # fmt: skip
    """The family's own refit of `bundle` as of `as_of` (reused when done), then the B of
    each provisional league beside it. None when the family's refit did not pass."""
    from adatta.model.backtest import _file_hash

    conf = fam.conf()
    cfg = fam.cfg(bundle, conf)
    df = fam.load(session, bundle, cfg, conf)
    session.rollback()
    row = fam.refit(session, store, cfg, bundle, as_of, df, conf, git_commit)
    session.commit()
    if row.status != "ok":
        return None
    MR = models.ModelRun
    for have in session.scalars(
        select(MR).where(MR.component == COMPONENT, MR.window == WINDOW, MR.as_of == as_of,
                         MR.config_hash == digest(), MR.status == "ok")
    ):  # fmt: skip
        if have.manifest.get("refit") == row.model_run_id and set(leagues) <= set(
                have.manifest.get("leagues", [])):  # fmt: skip
            return have
    goals = goals_for(conf, bundle)
    k = key(fam.name, bundle, as_of)
    raw = try_get(store, k)
    bs = decode(raw) if raw is not None else {}
    new = {lg: base_matrix(df, lg, as_of, cfg, goals) for lg in sorted(leagues) if lg not in bs}
    if new:  # a league blended later (a failed tier's other groups) adds its B beside the rest
        bs.update(new)
        store.put(k, encode(bs))
    out = MR(
        model_name=MODEL, component=COMPONENT, status="ok", created_at=datetime.now(UTC),
        as_of=as_of, window=WINDOW, git_commit=git_commit, config_hash=digest(),
        lockfile_hash=_file_hash("uv.lock"), data_snapshot_hash=row.data_snapshot_hash,
        seed=0, trace_path=k,
        manifest={"family": fam.name, "bundle": bundle, "refit": row.model_run_id,
                  "leagues": sorted(bs), "goals": goals, "a": gate()["smoothing_a"]},
    )  # fmt: skip
    session.add(out)
    session.flush()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m adatta.model.blend")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("refit", help="this Monday's refit and base matrices of every "
                                     "provisional league")  # fmt: skip
    r.add_argument("--as-of", default=None, help="a Monday YYYY-MM-DD (default: this week's)")
    r.add_argument("--family", action="append", default=None)
    r.add_argument("--cache", default="data/cache", help="local store root (if not R2)")
    args = ap.parse_args()

    from adatta.db.session import get_session
    from adatta.eval.baseline import _git_sha
    from adatta.model import backtest as bt

    if args.as_of and (len(args.as_of) != 10
                       or datetime.strptime(args.as_of, "%Y-%m-%d").weekday() != 0):  # fmt: skip
        print(f"--as-of {args.as_of} is not a Monday: the blends refit on Mondays only; skipped")
        return
    as_of = (c2_live._parse_as_of(args.as_of) if args.as_of
             else harness.week_start(datetime.now(UTC)))  # fmt: skip
    store = bt._store(args.cache)
    failed, not_ready, done = [], [], 0
    with get_session() as s:
        for fam in families().values():
            if args.family and fam.name not in args.family:
                continue
            prov = provisional(s, fam, live=True)  # no fresh results to refit on otherwise
            by_bundle: dict[str, list[int]] = {}
            for lg, row in prov.items():
                by_bundle.setdefault(row.manifest["bundle"], []).append(lg)
            for bundle, leagues in sorted(by_bundle.items()):
                try:
                    got = refit(s, store, fam, bundle, as_of, leagues, git_commit=_git_sha())
                except c2_live.NotReady as exc:
                    print(f"not ready: {exc}")
                    not_ready.append(bundle)
                    s.rollback()
                    continue
                except ValueError as exc:  # no training row: a league new to the store
                    print(f"{fam.name} {bundle}: {exc}")
                    failed.append(f"{fam.name} {bundle}: {exc}")
                    s.rollback()
                    continue
                s.commit()
                if got is None:
                    failed.append(f"{fam.name} {bundle}: its refit did not pass")
                    continue
                done += 1
                print(
                    f"{fam.name} {bundle} as of {as_of:%Y-%m-%d}: blend {got.model_run_id} "
                    f"(refit {got.manifest['refit']}), leagues {got.manifest['leagues']}"
                )
    print(f"{done} bundles blended; not ready {len(not_ready)}; failed {len(failed)}")
    if failed:
        raise SystemExit("blend refit failed: " + "; ".join(failed))


if __name__ == "__main__":
    main()
