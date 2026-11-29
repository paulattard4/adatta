"""P3b-6 / D74 revised: the cards model refitted live, in shadow (docs/PHASE3B_TASKS.md).

Per bundle, every GRID_DAYS (28, the dev grid) as of Monday 00:00 UTC, on the bundle's
league matches with a named referee final by then within WINDOW_DAYS, from the cards table
rebuilt at refit time (`features.cards.load`, not stored as the dev table's `latest`).
C2 is fitted; a fit failing (c) is redone once at REDO_TARGET_ACCEPT and REDO_DRAWS (D73);
a C2 still failing gives way to C1, then C0, each with its one redo, as on dev. The draws,
the training index and B_clim's distributions are stored under PREFIX with a `model_run`
row (component COMPONENT, window live). Nothing here is shown: `adatta.sim.cards_shadow`
projects from it into `cards_shadow`, read once by `eval.cards_live` after the season.

    python -m adatta.model.cards_live refit --bundle england     # when due
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore
from adatta.db import models
from adatta.eval import harness
from adatta.model import cards as mc

PREFIX = "serving/cards"
COMPONENT = "cards"
WINDOW = "live"
MODEL_NAME = "P3b-3 cards"
GRID_DAYS = mc.GRID_DAYS
SENS = mc.SENS_SCALES

Arr = np.ndarray


def runs(session: Session, bundle: str) -> list[models.ModelRun]:
    MR = models.ModelRun
    rows = session.scalars(
        select(MR).where(MR.component == COMPONENT, MR.window == WINDOW,
                         MR.model_name == MODEL_NAME)
        .order_by(MR.as_of, MR.model_run_id)
    ).all()  # fmt: skip
    return [r for r in rows if r.manifest.get("bundle") == bundle and r.as_of is not None]


def due(session: Session, bundle: str, now: datetime) -> datetime | None:
    """This Monday's as-of when the bundle has no refit, or its newest is GRID_DAYS old."""
    monday = harness.week_start(now)
    rows = runs(session, bundle)
    if not rows:
        return monday
    last = max(r.as_of for r in rows if r.as_of is not None)
    last = last if last.tzinfo else last.replace(tzinfo=UTC)
    return monday if monday - last.astimezone(UTC) >= timedelta(days=GRID_DAYS) else None


def training(table: pl.DataFrame, bundle: str, as_of: datetime) -> pl.DataFrame:
    """The bundle's rows with a named referee, final by the as-of (kickoff + LAG), within
    WINDOW_DAYS (as `cards.plan` trains)."""
    b = table.filter(pl.col("bundle") == bundle)
    return b.filter((pl.col("kickoff") + mc.LAG <= as_of)
                    & (pl.col("kickoff") > as_of - timedelta(days=mc.WINDOW_DAYS))
                    & pl.col("referee").is_not_null())  # fmt: skip


def fit_checked(d: mc.Design, v: str, fit: Any = None) -> tuple[dict[str, Arr], dict[str, Any]]:
    """One variant with (c): fitted, redone once if it fails (D73)."""
    fit = fit or mc.fit
    for k, kw in enumerate(({}, {"draws": mc.REDO_DRAWS, "target_accept": mc.REDO_TARGET_ACCEPT})):
        post, diag = fit(d, v, **kw)
        pp = mc.ppc(post, d)
        diag |= {"ppc": pp, "ppc_ok": pp["pass"], "redone": k == 1, "variant": v}
        if v == "C2":
            sens = mc.sensitivity(post, {str(s): fit(d, v, s)[0] for s in SENS})
            diag |= {"sens": sens, "sens_ok": sens["pass"]}
        diag["ok"] = bool(diag["gates_ok"] and diag["ppc_ok"] and diag.get("sens_ok", True))
        if diag["ok"]:
            break
    return post, diag


def encode(post: dict[str, Arr], ix: mc.Index, clim: dict[tuple[int, bool], Arr],
           meta: dict[str, Any]) -> bytes:  # fmt: skip
    arrays: dict[str, Any] = {f"post__{k}": np.asarray(v) for k, v in post.items()}
    arrays |= {f"clim__{lg}_{int(h)}": p for (lg, h), p in clim.items()}
    info = {**meta, "index": {"leagues": list(ix.leagues), "ls": [list(x) for x in ix.ls],
                              "teams": list(ix.teams), "refs": list(ix.refs)}}  # fmt: skip
    arrays["meta"] = np.frombuffer(json.dumps(info, default=str).encode(), dtype=np.uint8)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def decode(data: bytes) -> tuple[dict[str, Arr], mc.Index, dict[tuple[int, bool], Arr],
                                 dict[str, Any]]:  # fmt: skip
    z = np.load(io.BytesIO(data), allow_pickle=False)
    meta = json.loads(bytes(z["meta"]).decode())
    post = {k[6:]: z[k] for k in z.files if k.startswith("post__")}
    clim = {(int(k[6:].split("_")[0]), k.endswith("_1")): z[k] for k in z.files
            if k.startswith("clim__")}  # fmt: skip
    i = meta["index"]
    ix = mc.Index(tuple(i["leagues"]), tuple(tuple(x) for x in i["ls"]), tuple(i["teams"]),
                  tuple(i["refs"]))  # fmt: skip
    return post, ix, clim, meta


def refit(session: Session, store: RawStore, table: pl.DataFrame, bundle: str, as_of: datetime,
          git_commit: str = "unknown", fit: Any = None) -> models.ModelRun:  # fmt: skip
    """C2 (else C1, else C0) at as_of, each with its one redo; stored and recorded."""
    train = training(table, bundle, as_of)
    if train.is_empty():
        raise SystemExit(f"{bundle}: no training rows as of {as_of:%Y-%m-%d}")
    d = mc.design(train)
    session.commit()  # no idle transaction during the fits
    tried: list[dict[str, Any]] = []
    post: dict[str, Arr] = {}
    for v in ("C2", "C1", "C0"):
        post, diag = fit_checked(d, v, fit)
        keep = ("variant", "ok", "redone", "rhat", "ess_bulk", "ess_tail", "divergences", "fit_s")
        tried.append({k: diag[k] for k in keep if k in diag})
        if diag["ok"]:
            break
    ok = tried[-1]["ok"]
    variant = tried[-1]["variant"]
    key = f"{PREFIX}/{bundle}/{as_of:%Y%m%d}.npz"
    meta = {"bundle": bundle, "as_of": as_of.isoformat(), "variant": variant, "tried": tried,
            "n_train": int(len(d.y))}  # fmt: skip
    store.put(key, encode(post, d.index, mc.climatology(train), meta))
    from adatta.model import backtest as bt

    row = models.ModelRun(
        model_name=MODEL_NAME, component=COMPONENT, status="ok" if ok else "failed",
        created_at=datetime.now(UTC), as_of=as_of, window=WINDOW, git_commit=git_commit,
        config_hash=f"cards-{mc.DRAWS}-{mc.K_Z}", lockfile_hash=bt._file_hash("uv.lock"),
        data_snapshot_hash=hashlib.sha256(
            np.ascontiguousarray(np.sort(train["match_id"].to_numpy())).tobytes()).hexdigest(),
        seed=mc.SEED, trace_path=key,
        manifest={**meta, "leagues": list(d.index.leagues), "consts": {
            "draws": mc.DRAWS, "redo": [mc.REDO_TARGET_ACCEPT, mc.REDO_DRAWS],
            "window_days": mc.WINDOW_DAYS, "grid_days": GRID_DAYS}},
    )  # fmt: skip
    session.add(row)
    session.flush()
    return row


def main() -> None:
    ap = argparse.ArgumentParser(prog="adatta.model.cards_live")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("refit", help="the bundle's cards refit when due (shadow)")
    r.add_argument("--bundle", required=True)
    r.add_argument("--as-of", default="", help="YYYY-MM-DD (a Monday); default: when due")
    args = ap.parse_args()
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.db.session import get_session
    from adatta.eval.baseline import _git_sha
    from adatta.features import cards as fc

    store = make_store(get_settings())
    now = datetime.now(UTC)
    with get_session() as s:
        as_of = (datetime.strptime(args.as_of, "%Y-%m-%d").replace(tzinfo=UTC) if args.as_of
                 else due(s, args.bundle, now))  # fmt: skip
        if as_of is None:
            print(f"{args.bundle}: no cards refit due")
            return
        table, _ = fc.load(s, store)
        s.rollback()
        row = refit(s, store, table, args.bundle, as_of, _git_sha())
        s.commit()
        t = row.manifest["tried"]
        print(f"{args.bundle} cards as of {as_of:%Y-%m-%d}: model_run {row.model_run_id} "
              f"{row.status}, {row.manifest['variant']}; "
              + "; ".join(f"{x['variant']} {'ok' if x['ok'] else 'fail'}"
                          f"{' (redone)' if x['redone'] else ''} rhat {x.get('rhat', 0):.3f}"
                          for x in t))  # fmt: skip
        if row.status != "ok":
            raise SystemExit("cards refit failed (c) in every variant")


if __name__ == "__main__":
    main()
