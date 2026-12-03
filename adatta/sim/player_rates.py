"""The player profile's rates (D91; docs/DASHBOARD_TASKS.md "Player profile"; spec §16.9).

A current fit of the P3-d0 model (Layer 5, `adatta.model.rates`), line-only, on the ten bundle
leagues' appearances final by the as-of time, within its 730-day training window. For each
player with history in that window and each statistic, the rate per 90 is the model's own
prediction (`ev.predict`) for a hypothetical next appearance: a 90-minute start in the
player's usual line and latest league, no ramp, the day after the as-of. Beside it:
- the cold-start prior: the same cell's rate at θ = 1, with θ ~ Gamma(k, k);
- the data weight Λ / (k + Λ): 0 is the prior, near 1 the player's own record (the
  posterior mean of θ is 1 - w + w Y / Λ);
- 90% intervals (serve.INTERVAL) of both, as quantiles of the mixture over hyperparameter
  draws, found by bisection on the Gamma CDF.
Goalkeepers have no player term except for yellow cards (`ev.fixed`): their rate is the
cell's, weight 0.

Validated on dev (P3-d0, run 44289602612), not judged live. The repo is public: CI logs
carry metrics only; the rows go to R2 (`players/rates/v1/<stamp>/`).

    uv run --group model python -m adatta.sim.player_rates fit --table DIGEST [--as-of ...]
"""

from __future__ import annotations

import io
import json
import time
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy import special

from adatta.adapters.storage import RawStore, try_get
from adatta.eval import rates as ev
from adatta.features import rates as fr
from adatta.model import rates as mr
from adatta.sim import serve

Arr = NDArray[np.float64]
PREFIX = "players/rates/v1"
DRAWS = 2000  # P3-d0's passing run (amendment 2): 2,000 draws after 2,000 tuning steps
POST_DRAWS = 100  # hyperparameter draws kept for the summaries
REFIT_DAYS = mr.REFIT_DAYS  # P3-d0's own grid: a new fit is due after 28 days
BISECT = 60


def next_rows(train: pl.DataFrame, as_of: datetime) -> pl.DataFrame:
    """One hypothetical next appearance per player with history: a 90-minute start in the
    player's modal line (ties: the lower line index, as the model's kline) and latest
    league, no ramp, at as_of + 24 h, so its history is what is final by the as-of."""
    line = (train.group_by("player_id", "line").agg(pl.len().alias("c"), pl.col("li").first())
            .sort("player_id", "c", "li", descending=[False, True, False])
            .group_by("player_id", maintain_order=True).agg(pl.col("line").first()))  # fmt: skip
    last = (train.sort("kickoff", "match_id").group_by("player_id")
            .agg(pl.col("league_ref").last(), pl.col("team_id").last()))  # fmt: skip
    rows = line.join(last, on="player_id").with_columns(
        match_id=pl.lit(-1, pl.Int64), kickoff=pl.lit(as_of + fr.HORIZON),
        sub=pl.lit(False), new_club=pl.lit(False), ret=pl.lit(False), e=pl.lit(1.0),
        slot=pl.lit(None, pl.Utf8), season=pl.lit(as_of.year),
        **{f"y_{s}": pl.lit(0, pl.Int32) for s in fr.STATS},
    )  # fmt: skip
    return rows.sort("player_id")


def _mix_quantiles(scale: Arr, a: Arr, rate: Arr, qs: Sequence[float]) -> list[Arr]:
    """Per row (axis 0): quantiles of the mixture over draws (axis 1) of scale * Gamma(a,
    rate). Bisection on the mixture CDF, mean over draws of P(a, rate x / scale)."""
    hi = np.max(scale * (a + 10.0 * np.sqrt(a) + 10.0) / rate, axis=1)
    out = []
    for q in qs:
        lo_, hi_ = np.zeros_like(hi), hi.copy()
        for _ in range(BISECT):
            mid = (lo_ + hi_) / 2
            cdf = special.gammainc(a, rate * mid[:, None] / scale).mean(axis=1)
            below = cdf < q
            lo_, hi_ = np.where(below, mid, lo_), np.where(below, hi_, mid)
        out.append((lo_ + hi_) / 2)
    return out


def summarise(post: dict[str, Arr], d: ev.Design, b: ev.Block, stat: str) -> pl.DataFrame:
    """One row per block row: the posterior and prior rate per 90 and the data weight."""
    L = ev.log_rates(post, d, b.used)
    lam_cell = np.exp(L)  # (D, used)
    Lam = np.asarray(b.H @ lam_cell.T)  # (n, D)
    col = np.searchsorted(b.used, b.cell)
    lam = b.e[:, None] * lam_cell[:, col].T  # (n, D), e = 1: per 90
    k = np.exp(post["log_k"][:, b.kline]).T
    a, rate = k + b.Y[:, None], k + Lam
    fx = ev.fixed(stat, b.kline)
    mean = np.where(fx[:, None], lam, lam * a / rate).mean(axis=1)
    weight = np.where(fx[:, None], 0.0, Lam / (k + Lam)).mean(axis=1)
    qs = serve.INTERVAL
    plo, phi_ = _mix_quantiles(lam, a, rate, qs)
    rlo, rhi = _mix_quantiles(lam, k, k, qs)
    fixed_q = np.quantile(lam, qs, axis=1)
    return pl.DataFrame({
        "player_id": b.rows["player_id"], "stat": stat, "line": b.rows["line"],
        "league_ref": b.rows["league_ref"], "team_id": b.rows["team_id"],
        "fixed": fx, "Y": b.Y, "E90": b.E90, "n": b.rows["n"],
        "rate": mean, "rate_lo": np.where(fx, fixed_q[0], plo),
        "rate_hi": np.where(fx, fixed_q[1], phi_),
        "prior": lam.mean(axis=1), "prior_lo": np.where(fx, fixed_q[0], rlo),
        "prior_hi": np.where(fx, fixed_q[1], rhi), "weight": weight,
    })  # fmt: skip


def fit_now(table: pl.DataFrame, leagues: Sequence[str], as_of: datetime, draws: int = DRAWS,
            stats: Sequence[str] = fr.STATS) -> tuple[pl.DataFrame, dict[str, Any]]:  # fmt: skip
    """The current line-only fit and its per-player summaries, with the fits' gates."""
    from adatta.model import diagnostics as dg

    d = ev.Design(tuple(leagues))
    rows = mr._frame(table, d)
    train = mr._window(rows, as_of)
    nxt = d.frame(next_rows(train, as_of))
    out, fits = [], []
    for stat in stats:
        tr = mr.train_arrays(train, stat)
        t0 = time.monotonic()
        idata = mr.fit(tr, d, draws)
        checks = dg.convergence(idata)
        post = mr.posterior(idata, POST_DRAWS)
        b = ev.block_arrays(rows, nxt, stat)
        out.append(summarise(post, d, b, stat))
        fits.append({"stat": stat, "fit_s": time.monotonic() - t0, "players": len(tr.Y),
                     "train_rows": len(tr.row_y), **{c.name: c.value for c in checks},
                     "gates_ok": all(c.passed for c in checks if c.blocking)})  # fmt: skip
        print(f"{stat}: fit {fits[-1]['fit_s']:.0f} s, {len(tr.Y)} players, gates "
              f"{'ok' if fits[-1]['gates_ok'] else 'FAIL'}", flush=True)  # fmt: skip
    meta = {
        "as_of": as_of.isoformat(),
        "variant": "line",
        "draws": draws,
        "train_days": mr.TRAIN_DAYS,
        "leagues": list(leagues),
        "fits": fits,
        "gates_ok": all(f["gates_ok"] for f in fits),
        "interval": list(serve.INTERVAL),
    }
    return pl.concat(out), meta


# ----------------------------------------------------------------------------- storage


def stamp(as_of: datetime) -> str:
    return as_of.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")


def save(store: RawStore, rates: pl.DataFrame, meta: dict[str, Any]) -> str:
    """Stored under its as-of; `latest.json` moves only to a fit whose gates all pass."""
    s = stamp(datetime.fromisoformat(meta["as_of"]))
    buf = io.BytesIO()
    rates.write_parquet(buf, compression="zstd")
    store.put(f"{PREFIX}/{s}/rates.parquet", buf.getvalue())
    store.put(f"{PREFIX}/{s}/meta.json", json.dumps(meta).encode())
    if meta["gates_ok"]:
        store.put(f"{PREFIX}/latest.json", json.dumps({"stamp": s}).encode())
    return s


def load(store: RawStore) -> tuple[pl.DataFrame, dict[str, Any]] | None:
    raw = try_get(store, f"{PREFIX}/latest.json")
    if raw is None:
        return None
    s = json.loads(raw)["stamp"]
    rates = pl.read_parquet(io.BytesIO(store.get(f"{PREFIX}/{s}/rates.parquet")))
    return rates, json.loads(store.get(f"{PREFIX}/{s}/meta.json"))


def due(store: RawStore, now: datetime) -> bool:
    got = try_get(store, f"{PREFIX}/latest.json")
    if got is None:
        return True
    last = datetime.strptime(json.loads(got)["stamp"], "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
    return now - last >= timedelta(days=REFIT_DAYS)


def main(argv: Sequence[str] | None = None) -> None:
    import argparse

    from adatta.adapters.storage import make_store
    from adatta.config import get_settings

    p = argparse.ArgumentParser(prog="adatta.sim.player_rates")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--table", required=True, help="a live counts table digest")
    f.add_argument("--as-of", default=None, help="UTC; default now")
    f.add_argument("--draws", type=int, default=DRAWS)
    sub.add_parser("due")
    args = p.parse_args(argv)
    store = make_store(get_settings())
    now = datetime.now(UTC).replace(microsecond=0)
    if args.cmd == "due":
        print(f"due={int(due(store, now))}")
        return
    as_of = datetime.fromisoformat(args.as_of).astimezone(UTC) if args.as_of else now
    table, meta, digest = fr.load(store, args.table)
    rates, m = fit_now(table, meta["leagues"], as_of, args.draws)
    m["table"] = digest
    s = save(store, rates, m)
    print(json.dumps({"stamp": s, "players": rates["player_id"].n_unique(),
                      "gates_ok": m["gates_ok"]}))  # fmt: skip


if __name__ == "__main__":
    main()
