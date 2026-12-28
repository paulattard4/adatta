"""D137 (register O33, config/goal_walk_gate.yml): W2's live refits, in shadow.

W2 is P with the monthly league goal level (`adatta.model.goal_walk`, sigma_level's scale
doubled: model phase1b_strength_open_xg_gw_w2). It is fitted per bundle of the five at the
as-of time of every passing live refit of P (`adatta.model.live`: Mondays and the results
triggers), on P's own training rows, so each T-24h pair (`adatta.sim.goal_walk_shadow`)
compares W2 with the refit served then. A refit failing R-hat, ESS or divergences is redone
once at the gate's redo settings (D128); after the redo D135's divergence allowance applies
(`looks.divergences_ok`). A refit still failing is recorded and not used. Refits start
REFITS_LEAD before the window opens (the refit the first T-24h window reads) and stop at its
close. The draws go to the store under PREFIX; a `model_run` row (component COMPONENT,
window WINDOW) records each refit. Nothing here is served.

    python -m adatta.model.goal_walk_live refit --bundle england     # every W2 refit due
    python -m adatta.model.goal_walk_live rehearse --bundle england  # one fit, nothing written

`rehearse` fits W2 at the bundle's latest passing P refit and prints its diagnostics only:
no draws stored, no row written, so it never reaches the test.

CI: serve.yml, after P's refits (the `goal_walk` job). The repo is public: the log carries
metrics only.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore, try_get
from adatta.db import models
from adatta.eval import goal_walk as egw
from adatta.eval import harness, looks
from adatta.model import backtest as bt
from adatta.model import live
from adatta.model import team_strength as ts
from adatta.sim import serve

COMPONENT = "d123a"
WINDOW = "shadow"
PREFIX = "serving/goal_walk"
# the refit the window's first T-24h pairs read: kickoffs from `opens` are forecast from the
# day before, by the refit of that week's Monday at the latest
REFITS_LEAD = timedelta(days=7)
CONV = ("rhat_max", "ess_bulk_min", "ess_tail_min")


def spec(cfg: harness.EvalConfig, gate: dict[str, Any] | None = None) -> bt.RunSpec:
    """W2: P's production spec with the walk at the gate's scale; its name is the gate's."""
    gate = gate or egw.load_live_gate()
    s = replace(bt.production_spec(cfg), goal_walk=True, walk_scale=float(gate["walk_scale"]))
    if s.model_name != gate["model"]:
        raise ValueError(f"W2's spec is {s.model_name}, the gate's model {gate['model']}")
    return s


def opens(gate: dict[str, Any]) -> datetime:
    return datetime.fromisoformat(str(gate["opens"])).replace(tzinfo=UTC)


def closes(gate: dict[str, Any]) -> datetime:
    return datetime.fromisoformat(str(gate["closes"])).replace(tzinfo=UTC)


def refits_from(gate: dict[str, Any]) -> datetime:
    return opens(gate) - REFITS_LEAD


def refit_key(h: str, bundle: str, as_of: datetime) -> str:
    return f"{PREFIX}/{h}/{bundle}/{as_of:%Y%m%dT%H%M}.npz"


def tries(s: bt.RunSpec, gate: dict[str, Any]) -> list[bt.RunSpec]:
    """The first fit at P's settings, then D128's redo."""
    return [s, replace(s, target_accept=float(gate["redo_target_accept"]),
                       draws=int(gate["redo_draws"]))]  # fmt: skip


def fitter(s: bt.RunSpec) -> bt.Fitter:
    """NUTS on W2 as the backtest's fitter fits it (`bt.nuts_fitter`, its walk branch), with
    each chain's divergences and the transitions kept for D135's allowance."""

    def fit(fd: ts.FitData, seed: int) -> tuple[bt.Draws, bt.Diag]:
        from adatta.model import diagnostics as dg
        from adatta.model import goal_walk as gw

        t0 = time.time()
        gw.check_spec(s)
        idata = gw.sample(fd, seed, prior_scale=s.prior_scale, walk_scale=s.walk_scale,
                          draws=s.draws, chains=s.chains, target_accept=s.target_accept,
                          tune=s.tune)  # fmt: skip
        conv = {c.name: c.value for c in dg.convergence(idata)}
        per = idata.sample_stats["diverging"].sum("draw").values.astype(int).tolist()
        diag: dict[str, float] = {
            "rhat_max": conv["rhat"], "ess_bulk_min": conv["ess_bulk"],
            "ess_tail_min": conv["ess_tail"], "divergences": conv["divergences"],
            "transitions": float(s.draws * s.chains), "fit_s": float(round(time.time() - t0)),
            **{f"div_chain_{k}": float(v) for k, v in enumerate(per)},
        }  # fmt: skip
        diag |= gw.diag(idata, fd)
        out = ts.slim(idata, s.max_pred_draws), diag
        del idata
        bt._release_memory()
        return out

    return fit


def failures(diag: dict[str, Any], redone: bool) -> list[str]:
    """The gates a refit fails: P's live gates on the first fit; after the redo, D135's
    divergence allowance in place of none."""
    out = live.gate_failures(diag)
    if not redone:
        return out
    out = [f for f in out if not f.startswith("divergences")]
    per = [int(v) for k, v in sorted(diag.items()) if k.startswith("div_chain_")]
    if not looks.divergences_ok(per, int(diag.get("transitions", 0))):
        out.append(f"divergences {diag.get('divergences', float('nan')):g} over D135's allowance")
    return out


def _rows(session: Session, component: str, window: str, model_name: str, bundle: str
          ) -> list[models.ModelRun]:  # fmt: skip
    MR = models.ModelRun
    rows = session.scalars(
        select(MR).where(MR.component == component, MR.window == window,
                         MR.model_name == model_name).order_by(MR.as_of, MR.model_run_id)
    ).all()  # fmt: skip
    return [r for r in rows if r.manifest.get("bundle") == bundle and r.as_of is not None]


def todo(session: Session, p_model: str, w_model: str, bundle: str, gate: dict[str, Any]
         ) -> list[models.ModelRun]:  # fmt: skip
    """P's passing live refits of the bundle inside the window's refit range that W2 has not
    tried yet (a failed W2 refit is not retried)."""
    lo, hi = refits_from(gate), closes(gate)
    done = {serve._utc(r.as_of) for r in _rows(session, COMPONENT, WINDOW, w_model, bundle)
            if r.as_of is not None}  # fmt: skip
    return [r for r in _rows(session, serve.COMPONENT, serve.WINDOW, p_model, bundle)
            if r.status == "ok" and r.as_of is not None
            and lo <= serve._utc(r.as_of) < hi and serve._utc(r.as_of) not in done]  # fmt: skip


def training(df: Any, cfg: harness.EvalConfig, bundle: str, as_of: datetime) -> ts.FitData:
    """P's training rows as of `as_of`, prepared as `live.refit` prepares them."""
    return ts.prepare(df, cfg.bundles[bundle], as_of, cfg.lookback_days,
                      cfg.result_available_after_hours)  # fmt: skip


def refit(session: Session, store: RawStore, cfg: harness.EvalConfig, bundle: str,
          p_row: models.ModelRun, df: Any, gate: dict[str, Any], git_commit: str = "unknown",
          fit: Any = None) -> models.ModelRun:  # fmt: skip
    """W2 fitted at P's refit's as-of time (or its stored draws reused) and recorded."""
    w = spec(cfg, gate)
    assert p_row.as_of is not None
    as_of = serve._utc(p_row.as_of).astimezone(UTC)  # the database's tz is named GMT
    fd = training(df, cfg, bundle, as_of)
    session.commit()  # no idle transaction during the fit (as live.refit)
    diag: dict[str, Any] = {}
    key, h, redone = "", "", False
    for k, s in enumerate(tries(w, gate)):
        h = bt.config_hash(s)
        key = refit_key(h, bundle, as_of)
        redone = k > 0
        cached = try_get(store, key)
        if cached is not None:
            _, _, meta = serve.decode_refit(cached)
            diag = meta["diag"]
        else:
            draws, diag = (fit or fitter)(s)(fd, s.seed)
            meta = {"bundle": bundle, "as_of": as_of.isoformat(), "model": w.model_name,
                    "config_hash": h, "diag": diag, "p_run": p_row.model_run_id}  # fmt: skip
            store.put(key, serve.encode_refit(draws, fd, meta))
        if not failures(diag, redone):
            break
    bad = failures(diag, redone)
    row = models.ModelRun(
        model_name=w.model_name, component=COMPONENT, status="failed" if bad else "ok",
        created_at=datetime.now(UTC), as_of=as_of, window=WINDOW, git_commit=git_commit,
        config_hash=h, lockfile_hash=bt._file_hash("uv.lock"),
        data_snapshot_hash=live.training_hash(fd), seed=w.seed, trace_path=key,
        manifest={"bundle": bundle, "leagues": cfg.bundles[bundle], "p_run": p_row.model_run_id,
                  "spec": asdict(w), "register": gate["register"], "n_train": int(fd.hg.size),
                  "diag": diag, "gate_failures": bad, "redone": redone,
                  "same_training_as_p": live.training_hash(fd) == p_row.data_snapshot_hash},
    )  # fmt: skip
    session.add(row)
    session.flush()
    return row


def _line(bundle: str, as_of: datetime, d: dict[str, Any]) -> str:
    return (f"{bundle} W2 as of {as_of:%Y-%m-%d %H:%M}: "
            f"R-hat {d.get('rhat_max', float('nan')):.3f}, "
            f"ESS {d.get('ess_bulk_min', 0):.0f}, div {d.get('divergences', 0):.0f}, "
            f"|corr| {d.get('ident_corr_max', float('nan')):.3f}, "
            f"fit {d.get('fit_s', 0):.0f} s")  # fmt: skip


def main() -> None:
    ap_ = argparse.ArgumentParser(prog="python -m adatta.model.goal_walk_live")
    sub = ap_.add_subparsers(dest="cmd", required=True)
    for name, text in (
        ("refit", "W2's live refits of one bundle (shadow)"),
        ("rehearse", "one W2 fit at the latest passing P refit; nothing written"),
    ):
        p = sub.add_parser(name, help=text)
        p.add_argument("--bundle", required=True)
        p.add_argument("--cache", default="data/cache", help="local store root (if not R2)")
    args = ap_.parse_args()

    from adatta.db.session import get_session
    from adatta.eval.baseline import _git_sha

    cfg = harness.load_config()
    gate = egw.load_live_gate()
    if args.bundle not in gate["bundles"]:
        raise SystemExit(f"{args.bundle} is not one of O33's bundles")
    P, w = bt.production_spec(cfg), spec(cfg, gate)
    store = bt._store(args.cache)
    now = datetime.now(UTC)
    with get_session() as s:
        if args.cmd == "rehearse":
            p_rows = [r for r in _rows(s, serve.COMPONENT, serve.WINDOW, P.model_name, args.bundle)
                      if r.status == "ok"]  # fmt: skip
            s.rollback()
            if not p_rows:
                raise SystemExit(f"{args.bundle}: no passing P refit")
            p_row = p_rows[-1]
            assert p_row.as_of is not None
            as_of = serve._utc(p_row.as_of)
            fd = training(bt._load(cfg.bundles[args.bundle], P.xg, P.manager), cfg, args.bundle,
                          as_of)  # fmt: skip
            same = live.training_hash(fd) == p_row.data_snapshot_hash
            for k, t in enumerate(tries(w, gate)):
                _, d = fitter(t)(fd, t.seed)
                bad = failures(d, k > 0)
                print(_line(args.bundle, as_of, d) + f"; redo {k > 0}; same training as P "
                      f"{same}; gates {bad if bad else 'pass'}")  # fmt: skip
                if not bad:
                    break
            return
        if now < refits_from(gate) - timedelta(days=1):
            print(f"{args.bundle}: no W2 refit before {refits_from(gate):%Y-%m-%d} (O33)")
            return
        due = todo(s, P.model_name, w.model_name, args.bundle, gate)
        s.rollback()
        if not due:
            print(f"{args.bundle}: no W2 refit due")
            return
        df = bt._load(cfg.bundles[args.bundle], P.xg, P.manager)
        failed = []
        for p_row in due:
            row = refit(s, store, cfg, args.bundle, p_row, df, gate, git_commit=_git_sha())
            s.commit()
            assert row.as_of is not None
            print(_line(args.bundle, row.as_of, row.manifest["diag"]) + f"; model_run "
                  f"{row.model_run_id} {row.status}; redone {row.manifest['redone']}; same "
                  f"training as P {row.manifest['same_training_as_p']}")  # fmt: skip
            if row.status != "ok":
                failed.append(f"{row.as_of:%Y-%m-%d %H:%M}: {row.manifest['gate_failures']}")
        if failed:
            raise SystemExit(f"W2 inference gates failed: {failed}")


if __name__ == "__main__":
    main()
