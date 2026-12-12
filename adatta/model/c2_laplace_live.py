"""D125 live: Laplace draws beside each served Phase 1a refit of the eight C2 bundles (register
O28, config/c2_laplace_gate.yml).

For every passing live refit of an eight bundle (`adatta.model.c2_live`, component c2, window
live) from the week before the gate's `opens`, the refit is repeated from the same rows with its
draws (`adatta.model.laplace.laplace`: half the inverse Hessian, 200 draws, seeded per bundle
and as-of). The draws go to R2 under serving/c2_laplace/; a model_run row (component c2_laplace,
window shadow) records them with the served refit's id. If the repeated refit's training data
or parameters differ from the served one's, or the Hessian cannot be made positive definite, the
row is recorded as failed and never paired. `adatta.sim.c2_laplace_shadow` writes the T-24h
pairs; nothing here is served. Numpy and scipy only (no PyMC).

    python -m adatta.model.c2_laplace_live draws            # everything due
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore
from adatta.db import models
from adatta.eval import harness
from adatta.model import c2_live, laplace

GATE = Path("config/c2_laplace_gate.yml")
COMPONENT = "c2_laplace"
WINDOW = "shadow"
MODEL = "phase1a_c2_laplace"
PREFIX = "serving/c2_laplace"
LEAD = timedelta(days=7)  # a refit serves its own week: start the week before `opens`
PARAM_TOL = 1e-8


@lru_cache(maxsize=1)
def gate() -> dict[str, Any]:
    return dict(yaml.safe_load(GATE.read_text())["c2_laplace_gate"])


def opens() -> datetime:
    return datetime.fromisoformat(gate()["opens"]).replace(tzinfo=UTC)


def closes() -> datetime:
    return datetime.fromisoformat(gate()["closes"]).replace(tzinfo=UTC)


def config_hash(cfg: harness.EvalConfig) -> str:
    """The served refit's definition plus the draws'."""
    d = {"served": c2_live.config_hash(cfg), "scale": laplace.SCALE, "draws": laplace.DRAWS,
         "seed": laplace.SEED, "step": laplace.STEP, "max_jitter": laplace.MAX_JITTER}  # fmt: skip
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


def key(h: str, bundle: str, as_of: datetime) -> str:
    return f"{PREFIX}/{h[:12]}/{bundle}/{harness.stamp(as_of)}.npz"


def encode(lap: laplace.Laplace) -> bytes:
    sizes = np.array([len(m) for m in lap.members], dtype=np.int64)
    flat = np.concatenate(lap.members) if lap.members else np.zeros(0, dtype=np.int64)
    buf = io.BytesIO()
    np.savez_compressed(buf, xs=lap.xs, jitter=np.array([lap.jitter]), sizes=sizes,
                        members=flat)  # fmt: skip
    return buf.getvalue()


def decode(data: bytes, fit: c2_live.Fit) -> laplace.Laplace:
    with np.load(io.BytesIO(data)) as z:
        xs, jitter, sizes, flat = z["xs"], float(z["jitter"][0]), z["sizes"], z["members"]
    members = np.split(flat.astype(np.int64), np.cumsum(sizes)[:-1]) if len(sizes) else []
    return laplace.Laplace(fit, np.asarray(xs, dtype=np.float64), jitter, list(members))


def load(store: RawStore, run: models.ModelRun, served: models.ModelRun) -> laplace.Laplace:
    if run.trace_path is None:
        raise ValueError(f"model_run {run.model_run_id} has no stored draws")
    return decode(store.get(run.trace_path), c2_live.load(store, served))


def eight() -> dict[str, list[int]]:
    from adatta.eval import c2

    conf = c2.load_config()
    tops = set(gate()["top_flights"])
    return {b: list(lgs) for b, lgs in conf.bundles.items() if lgs[0] in tops}


def recorded(session: Session, served_id: int, h: str) -> models.ModelRun | None:
    MR = models.ModelRun
    for r in session.scalars(
        select(MR).where(MR.component == COMPONENT, MR.window == WINDOW, MR.config_hash == h,
                         MR.status.in_(("ok", "failed")))
    ):  # fmt: skip
        if r.manifest.get("served_run") == served_id:
            return r
    return None


def due(session: Session, cfg: harness.EvalConfig, now: datetime) -> list[models.ModelRun]:
    """The eight's passing live refits from the week before `opens` up to now (and before
    `closes`) with no draws recorded yet, oldest first."""
    MR = models.ModelRun
    h = config_hash(cfg)
    bundles = set(eight())
    rows = session.scalars(
        select(MR).where(MR.component == c2_live.COMPONENT, MR.window == c2_live.WINDOW,
                         MR.model_name == c2_live.MODEL, MR.config_hash == c2_live.config_hash(cfg),
                         MR.status == "ok", MR.as_of >= opens() - LEAD, MR.as_of <= now,
                         MR.as_of < closes())
        .order_by(MR.as_of, MR.model_run_id)
    ).all()  # fmt: skip
    return [r for r in rows if r.manifest.get("bundle") in bundles
            and recorded(session, r.model_run_id, h) is None]  # fmt: skip


def same_fit(a: c2_live.Fit, b: c2_live.Fit) -> bool:
    """The same rows and the same optimum: teams, per-team counts and the number of rows equal,
    and every parameter within PARAM_TOL. (Not the training hash: it hashes raw array bytes,
    whose integer widths can differ between the machine that served the refit and this one.)"""
    return (a.n_train == b.n_train and np.array_equal(a.team_ids, b.team_ids)
            and np.array_equal(a.counts, b.counts)
            and np.allclose(laplace.pack(a.params), laplace.pack(b.params), rtol=0,
                            atol=PARAM_TOL))  # fmt: skip


def draws(session: Session, store: RawStore, cfg: harness.EvalConfig, served: models.ModelRun,
          df: pl.DataFrame, git_commit: str = "unknown") -> models.ModelRun:  # fmt: skip
    """The draws beside one served refit, recorded in model_run (an existing row is
    returned)."""
    h = config_hash(cfg)
    have = recorded(session, served.model_run_id, h)
    if have is not None:
        return have
    bundle = served.manifest["bundle"]
    if served.as_of is None:
        raise ValueError(f"model_run {served.model_run_id} has no as-of")
    as_of = served.as_of if served.as_of.tzinfo else served.as_of.replace(tzinfo=UTC)
    leagues = list(served.manifest["leagues"])
    session.commit()  # end the read transaction before the work (Neon idle limit)
    point = c2_live.load(store, served)
    failures: list[str] = []
    k = key(h, bundle, as_of)
    jitter = None
    try:
        lap = laplace.laplace(df, leagues, cfg, as_of, bundle)
        if not same_fit(lap.fit, point):
            failures.append("the repeated refit differs from the served one")
        else:
            store.put(k, encode(laplace.Laplace(point, lap.xs, lap.jitter, lap.members)))
        jitter = lap.jitter
    except ValueError as exc:  # no training rows, or the Hessian is not positive definite
        failures.append(str(exc))
    row = models.ModelRun(
        model_name=MODEL, component=COMPONENT, status="failed" if failures else "ok",
        created_at=datetime.now(UTC), as_of=as_of, window=WINDOW, git_commit=git_commit,
        config_hash=h, lockfile_hash="", data_snapshot_hash=point.training_hash,
        seed=laplace.SEED, trace_path=None if failures else k,
        manifest={"bundle": bundle, "leagues": leagues, "served_run": served.model_run_id,
                  "draws": laplace.DRAWS, "scale": laplace.SCALE, "jitter": jitter,
                  "gate_failures": failures},
    )  # fmt: skip
    session.add(row)
    session.flush()
    return row


def main() -> None:
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.db.session import get_session
    from adatta.eval.baseline import _git_sha
    from adatta.model import backtest as bt

    ap = argparse.ArgumentParser(prog="adatta.model.c2_laplace_live")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("draws")
    ap.parse_args()
    store = make_store(get_settings())
    cfg = c2_live.scoring_config()
    now = datetime.now(UTC)
    with get_session() as s:
        todo = due(s, cfg, now)
        s.rollback()
        if not todo:
            print(f"C2 Laplace: nothing due ({now:%Y-%m-%d %H:%M})")
            return
        frames: dict[str, pl.DataFrame] = {}
        for served in todo:
            b = served.manifest["bundle"]
            df = frames.setdefault(b, bt._load(list(served.manifest["leagues"])))
            row = draws(s, store, cfg, served, df, _git_sha())
            s.commit()
            print(f"{b} as of {row.as_of:%Y-%m-%d %H:%M}: model_run {row.model_run_id} "
                  f"{row.status} (served {served.model_run_id}); jitter "
                  f"{row.manifest['jitter']}; failures "
                  f"{', '.join(row.manifest['gate_failures']) or 'none'}")  # fmt: skip


if __name__ == "__main__":
    main()
