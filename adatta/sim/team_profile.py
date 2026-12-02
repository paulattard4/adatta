"""Team profile history (spec §16.9; D89): the champion's belief about each team, refit by
refit, with no hindsight. A refit stores each team's posterior at its last step only, so
the trajectory is the sequence of refits, each fitted on results observable at its as-of.

Sources:
  - the cached refits of the champion's spec (`backtest/<fit hash>/<bundle>/<date>.npz`,
    2016 on), whose team order is rebuilt from the training window (`team_strength.prepare`,
    the code that built them: the order is the sorted ids of the window's teams). A refit
    whose rebuilt order does not have one id per row of its draws is dropped and counted;
  - the live refits (`model_run`, component `serve.COMPONENT`), which store their order.
    Where both exist for an as-of, the live one is kept (it is what was served), and the
    two orders must be equal (acceptance 2).

Quantities are those of the match page's decomposition (`api.views.decompose`): attack and
defence are `attack_last` / `defence_last` (log-rate terms around the league baseline;
higher defence concedes less), home advantage is `h_league` of the team's league plus
`h_team * sigma_home`. Intervals are `serve.INTERVAL` of the draws.

The summary table lives in R2 (`teams/history/v1/history.parquet`); the repo is public.
0 API requests."""

from __future__ import annotations

import argparse
import dataclasses
import io
import json
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from adatta.adapters.storage import RawStore
from adatta.eval import harness
from adatta.model import team_strength as ts
from adatta.sim import serve

Arr = NDArray[np.float64]
KEY = "teams/history/v1/history.parquet"
CHECK_KEY = "teams/history/v1/check.json"
PRIOR_DOMINATED = 10  # the harness's cold-start rule (min_warmup_matches)
RECENT_STEPS = 52  # a league's members: teams with a match in the last 52 weeks (as served)
TERMS = ("attack", "defence", "home", "strength")


def _q(x: Arr) -> tuple[float, float, float]:
    lo, hi = np.quantile(x, serve.INTERVAL)
    return float(x.mean()), float(lo), float(hi)


def summarise(draws: Mapping[str, Arr], fd: ts.FitData, bundle: str, as_of: datetime,
              source: str, model_run_id: int | None = None) -> pl.DataFrame:  # fmt: skip
    """One row per team in the refit: its league (that of its last training match), the
    number of training matches, each term's mean and interval, and its rank in its league
    among the teams with a match in the last 52 weeks."""
    att, dfn = np.asarray(draws["attack_last"]), np.asarray(draws["defence_last"])
    if att.shape[0] != len(fd.team_ids):
        raise ValueError(f"{len(fd.team_ids)} teams in the window, {att.shape[0]} in the draws")
    h_t = np.asarray(draws["h_team"]) * np.asarray(draws["sigma_home"])
    h_l = np.asarray(draws["h_league"])
    n_team = len(fd.team_ids)
    counts = np.bincount(np.concatenate([fd.home, fd.away]), minlength=n_team)
    last_league = np.full(n_team, -1)
    last_step = np.full(n_team, -1)
    for side in (fd.home, fd.away):
        for i, (t, lg, st) in enumerate(zip(side, fd.league, fd.step, strict=True)):
            if st >= last_step[t]:  # rows are in kickoff order: the latest wins
                last_step[t], last_league[t] = st, lg
            del i
    recent = last_step > fd.step.max() - RECENT_STEPS
    rows: list[dict[str, Any]] = []
    for t in range(n_team):
        lg = int(last_league[t])
        terms = {"attack": att[t], "defence": dfn[t], "home": h_l[lg] + h_t[t],
                 "strength": att[t] + dfn[t]}  # fmt: skip
        row: dict[str, Any] = {
            "bundle": bundle, "as_of": as_of, "source": source, "model_run_id": model_run_id,
            "team_id": int(fd.team_ids[t]), "league_id": int(fd.leagues[lg]),
            "n_train": int(counts[t]), "active": bool(recent[t]),
        }  # fmt: skip
        for k, x in terms.items():
            row[k], row[f"{k}_lo"], row[f"{k}_hi"] = _q(np.asarray(x))
        rows.append(row)
    out = pl.DataFrame(rows)
    ranked = []
    for (_,), g in out.filter(pl.col("active")).group_by(["league_id"]):
        ranked.append(g.select(
            "team_id",
            rank_attack=pl.col("attack").rank("ordinal", descending=True).cast(pl.Int32),
            rank_defence=pl.col("defence").rank("ordinal", descending=True).cast(pl.Int32),
            rank_strength=pl.col("strength").rank("ordinal", descending=True).cast(pl.Int32),
            n_league=pl.lit(g.height, pl.Int32),
        ))  # fmt: skip
    rk = pl.concat(ranked) if ranked else pl.DataFrame(
        schema={"team_id": pl.Int64, "rank_attack": pl.Int32, "rank_defence": pl.Int32,
                "rank_strength": pl.Int32, "n_league": pl.Int32})  # fmt: skip
    return out.join(rk, on="team_id", how="left")


# ----------------------------------------------------------------------------- the cache


def cached(store: RawStore, fit_hash: str, bundle: str) -> list[tuple[datetime, str]]:
    """The champion spec's cached refits of a bundle: (as_of, key), oldest first."""
    client = getattr(store, "_client", None)
    prefix = f"{CACHE}/{fit_hash}/{bundle}/"
    names: list[str] = []
    if client is None:
        root = getattr(store, "root", None)
        if root is not None and (root / prefix).exists():
            names = [p.name for p in (root / prefix).iterdir()]
    else:
        pages = client.get_paginator("list_objects_v2").paginate(
            Bucket=store._bucket, Prefix=prefix)  # type: ignore[attr-defined]  # fmt: skip
        names = [o["Key"].split("/")[-1] for p in pages for o in p.get("Contents", [])]
    out = []
    for n in names:
        if not n.endswith(".npz"):
            continue
        stem = n[:-4]
        fmt = "%Y%m%dT%H%M%S" if "T" in stem else "%Y%m%d"
        out.append((datetime.strptime(stem, fmt).replace(tzinfo=UTC), prefix + n))
    return sorted(out)


CACHE = "backtest"


def from_cache(store: RawStore, df: pl.DataFrame, leagues: list[int], bundle: str,
               fit_hash: str, cfg: harness.EvalConfig,
               log: Callable[[str], None] = print) -> tuple[pl.DataFrame, list[str]]:  # fmt: skip
    """Every cached refit of a bundle summarised, the team order rebuilt from `df`; and the
    refits dropped, with the reason."""
    from adatta.model import backtest as bt

    keys = cached(store, fit_hash, bundle)
    dropped: list[str] = []
    parts: list[pl.DataFrame] = []

    def one(item: tuple[datetime, str]) -> tuple[datetime, pl.DataFrame | None, str]:
        as_of, key = item
        try:
            fd = ts.prepare(df, leagues, as_of, cfg.lookback_days,
                            cfg.result_available_after_hours)  # fmt: skip
            draws, _ = bt.decode(store.get(key))
            return as_of, summarise(draws, fd, bundle, as_of, "cache"), ""
        except ValueError as exc:
            return as_of, None, str(exc)

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=16) as pool:
        for as_of, part, why in pool.map(one, keys):
            if part is None:
                dropped.append(f"{bundle} {as_of:%Y-%m-%d}: {why}")
            else:
                parts.append(part)
    log(f"{bundle}: {len(parts)} cached refits summarised, {len(dropped)} dropped, "
        f"{time.monotonic() - t0:.0f} s")  # fmt: skip
    return (pl.concat(parts) if parts else pl.DataFrame()), dropped


def order_check(live: Sequence[serve.Refit], df_of: Mapping[str, pl.DataFrame],
                leagues_of: Mapping[str, list[int]], cfg: harness.EvalConfig,
                cached_as_of: Mapping[str, set[datetime]]) -> dict[str, Any]:  # fmt: skip
    """Acceptance 2: at every as-of with both a cached and a live refit, the rebuilt team
    order equals the live refit's stored one."""
    checked, mismatched = 0, []
    for r in live:
        if r.as_of not in cached_as_of.get(r.bundle, set()):
            continue
        fd = ts.prepare(df_of[r.bundle], leagues_of[r.bundle], r.as_of, cfg.lookback_days,
                        cfg.result_available_after_hours)  # fmt: skip
        checked += 1
        if not np.array_equal(fd.team_ids, r.fd.team_ids):
            mismatched.append(f"{r.bundle} {r.as_of:%Y-%m-%d}")
    return {"checked": checked, "mismatched": mismatched}


def merge(cache_rows: pl.DataFrame, live_rows: pl.DataFrame) -> pl.DataFrame:
    """Cached and live summaries; where both have a (bundle, as_of), the live one."""
    if live_rows.height == 0:
        return cache_rows.sort("bundle", "as_of", "team_id")
    if cache_rows.height == 0:
        return live_rows.sort("bundle", "as_of", "team_id")
    live_keys = live_rows.select("bundle", "as_of").unique()
    kept = cache_rows.join(live_keys, on=["bundle", "as_of"], how="anti")
    return pl.concat([kept, live_rows], how="diagonal_relaxed").sort("bundle", "as_of",
                                                                      "team_id")  # fmt: skip


def live_refits(session: Any, store: RawStore, model_name: str,
                newer_than: Mapping[str, datetime] | None = None) -> list[serve.Refit]:  # fmt: skip
    """Every passing live refit of the champion with stored draws, oldest first; with
    `newer_than`, only those after each bundle's given as-of (the draws of the others are
    not loaded)."""
    from sqlalchemy import select

    from adatta.db import models

    MR = models.ModelRun
    runs = session.scalars(
        select(MR).where(MR.component == serve.COMPONENT, MR.window == serve.WINDOW,
                         MR.model_name == model_name, MR.status == "ok",
                         MR.as_of.is_not(None), MR.trace_path.is_not(None))
        .order_by(MR.as_of, MR.model_run_id)).all()  # fmt: skip
    out = []
    for r in runs:  # the driver's UTC zone object differs from datetime.UTC: normalise it
        cut = (newer_than or {}).get(str(r.manifest.get("bundle")))
        if cut is not None and r.as_of is not None and _as_utc(r.as_of) <= cut:
            continue
        ref = serve.load_refit(store, r)
        out.append(dataclasses.replace(ref, as_of=ref.as_of.astimezone(UTC)))
    return out


def _as_utc(t: datetime) -> datetime:
    return t.replace(tzinfo=UTC) if t.tzinfo is None else t.astimezone(UTC)


def live_rows(refits: Sequence[serve.Refit]) -> pl.DataFrame:
    parts = [summarise(r.draws, r.fd, r.bundle, r.as_of, "live", r.model_run_id)
             for r in refits]  # fmt: skip
    if not parts:
        return pl.DataFrame()
    out = pl.concat(parts)
    # a results-triggered refit and the Monday one can share nothing but the bundle; keep
    # the last per (bundle, as_of) if a refit was rerun
    return out.unique(["bundle", "as_of", "team_id"], keep="last")


def main(argv: Sequence[str] | None = None) -> None:
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.db.session import get_session
    from adatta.model import backtest as bt

    ap = argparse.ArgumentParser(prog="python -m adatta.sim.team_profile")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    ap.parse_args(argv)
    cfg = harness.load_config()
    store = make_store(get_settings())
    spec = bt.production_spec(cfg)
    fh = bt.fit_hash(spec)
    frames = {b: bt._load(leagues, spec.xg, spec.manager) for b, leagues in cfg.bundles.items()}
    rows, dropped = [], []
    for b, leagues in cfg.bundles.items():
        r, d = from_cache(store, frames[b], leagues, b, bt.bundle_hash(fh, b), cfg)
        rows.append(r)
        dropped += d
    cache_rows = pl.concat(rows, how="diagonal_relaxed")
    with get_session() as s:
        live = live_refits(s, store, spec.model_name)
        s.rollback()
    have = {b: set(g["as_of"].to_list()) for (b,), g in cache_rows.group_by(["bundle"])}
    check = order_check(live, frames, cfg.bundles, cfg, have)
    if check["mismatched"]:
        raise SystemExit(f"team order differs from the live refits at {check['mismatched']}")
    table = merge(cache_rows, live_rows(live))
    buf = io.BytesIO()
    table.write_parquet(buf)
    store.put(KEY, buf.getvalue())
    summary = {"built_at": datetime.now(UTC).isoformat(timespec="seconds"),
               "refits": table.select("bundle", "as_of").unique().height,
               "rows": table.height, "teams": table["team_id"].n_unique(),
               "first": str(table["as_of"].min()), "last": str(table["as_of"].max()),
               "dropped": dropped, "order_check": check,
               "live_refits": len(live)}  # fmt: skip
    store.put(CHECK_KEY, json.dumps(summary, indent=2).encode())
    print(json.dumps({k: v for k, v in summary.items() if k != "dropped"}
                     | {"dropped": len(dropped)}))  # fmt: skip
    for why in dropped[:20]:
        print("dropped", why)


if __name__ == "__main__":
    main()
