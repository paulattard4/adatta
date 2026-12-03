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


# ----------------------------------------------------------------- C2 and national (D93)

C2_KEY = "teams/history/v1/c2.parquet"
NATIONAL_KEY = "teams/history/v1/national.parquet"
C2_CHECK_KEY = "teams/history/v1/c2_check.json"
C2_FIRST = datetime(2016, 8, 15, tzinfo=UTC)  # the five's first refit Monday
NATIONAL_CACHE = "national/refits/v1c/w1_s1"  # the promoted v1 (friendlies at 1.0)


def team_leagues(df: pl.DataFrame, as_of: datetime, lag_hours: float
                 ) -> dict[int, tuple[int, datetime]]:  # fmt: skip
    """team -> (league of its last match final by as_of, that kickoff), from a bundle frame."""
    from datetime import timedelta

    seen = df.filter(pl.col("kickoff") + timedelta(hours=lag_hours) <= as_of)
    sides = pl.concat(
        [
            seen.select(team="home", league="league_id", kickoff="kickoff"),
            seen.select(team="away", league="league_id", kickoff="kickoff"),
        ]
    )
    last = sides.sort("kickoff").group_by("team").agg(pl.col("league", "kickoff").last())
    return {int(t): (int(lg), k) for t, lg, k in last.iter_rows()}


def summarise_c2(fit: Any, leagues_of: Mapping[int, tuple[int, datetime]], source: str,
                 model_run_id: int | None = None) -> pl.DataFrame:  # fmt: skip
    """One row per team of a Phase 1a point fit: the terms the fit projects with (attack,
    defence: higher concedes less; home: the league's), no interval (D54)."""
    from datetime import timedelta

    p, rows = fit.params, []
    for i, t in enumerate(fit.team_ids):
        lg, last = leagues_of.get(int(t), (int(fit.leagues[0]), fit.as_of))
        li = fit.leagues.index(lg)
        att, dfn = float(p.attack[i]), float(p.defence[i])
        terms = {"attack": att, "defence": dfn, "home": float(p.home_league[li]),
                 "strength": att + dfn}  # fmt: skip
        row: dict[str, Any] = {
            "bundle": fit.bundle, "as_of": fit.as_of, "source": source,
            "model_run_id": model_run_id, "team_id": int(t), "league_id": int(lg),
            "n_train": int(fit.counts[i]),
            "active": bool(fit.as_of - last <= timedelta(weeks=RECENT_STEPS)),
        }  # fmt: skip
        for k, x in terms.items():
            row[k], row[f"{k}_lo"], row[f"{k}_hi"] = x, None, None
        rows.append(row)
    return _ranked(pl.DataFrame(rows, schema_overrides={f"{k}_{e}": pl.Float64 for k in TERMS
                                                         for e in ("lo", "hi")}))  # fmt: skip


def _ranked(out: pl.DataFrame) -> pl.DataFrame:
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


def c2_history(df: pl.DataFrame, leagues: list[int], bundle: str, cfg: harness.EvalConfig,
               until: datetime) -> pl.DataFrame:  # fmt: skip
    """The weekly Phase 1a refits of a C2 bundle recomputed with the live code
    (`c2_live.fit_as_of`), each Monday from C2_FIRST to `until`."""
    from datetime import timedelta

    from adatta.model import c2_live

    out, t = [], C2_FIRST
    while t <= until:
        try:
            fit = c2_live.fit_as_of(df, leagues, cfg, t, bundle)
        except ValueError:  # no observable match yet
            t += timedelta(days=7)
            continue
        out.append(summarise_c2(fit, team_leagues(df, t, cfg.result_available_after_hours),
                                "cache"))  # fmt: skip
        t += timedelta(days=7)
    return pl.concat(out) if out else pl.DataFrame()


def c2_check(df: pl.DataFrame, leagues: list[int], bundle: str, cfg: harness.EvalConfig,
             live: Sequence[Any]) -> dict[str, Any]:  # fmt: skip
    """Acceptance 2: the recomputed fit equals each stored live refit (params to 1e-9)."""
    from adatta.model import c2_live

    checked, mismatched = 0, []
    for f in live:
        g = c2_live.fit_as_of(df, leagues, cfg, f.as_of, bundle)
        checked += 1
        same = (
            np.array_equal(g.team_ids, f.team_ids)
            and np.allclose(g.params.attack, f.params.attack, atol=1e-9, rtol=0)
            and np.allclose(g.params.defence, f.params.defence, atol=1e-9, rtol=0)
            and np.allclose(g.params.home_league, f.params.home_league, atol=1e-9, rtol=0)
        )
        if not same:
            mismatched.append(f"{bundle} {f.as_of:%Y-%m-%d %H:%M}")
    return {"checked": checked, "mismatched": mismatched}


def summarise_national(post: Mapping[str, Arr], as_of: datetime, source: str,
                       model_run_id: int | None = None) -> pl.DataFrame:  # fmt: skip
    """One row per national team of a refit: strength s (the attack-defence margin, log
    scale) and openness o with intervals; ranks within its confederation and overall."""
    from adatta.model import national as nt

    s, o = np.asarray(post["s_last"]), np.asarray(post["o_last"])
    teams, conf = np.asarray(post["teams"]), np.asarray(post["team_conf"])
    rows = []
    for i, t in enumerate(teams):
        row: dict[str, Any] = {
            "as_of": as_of,
            "source": source,
            "model_run_id": model_run_id,
            "team_id": int(t),
            "confederation": nt.CONFS[int(conf[i])],
        }
        row["strength"], row["strength_lo"], row["strength_hi"] = _q(s[:, i])
        row["openness"], row["openness_lo"], row["openness_hi"] = _q(o[:, i])
        rows.append(row)
    out = pl.DataFrame(rows)
    return out.with_columns(
        rank_world=pl.col("strength").rank("ordinal", descending=True).cast(pl.Int32),
        n_world=pl.lit(out.height, pl.Int32),
        rank_conf=pl.col("strength").rank("ordinal", descending=True).over("confederation")
        .cast(pl.Int32),
        n_conf=pl.len().over("confederation").cast(pl.Int32),
    )  # fmt: skip


def national_cached(store: RawStore) -> list[tuple[datetime, str]]:
    client = getattr(store, "_client", None)
    names: list[str] = []
    if client is None:
        root = getattr(store, "root", None)
        if root is not None and (root / NATIONAL_CACHE).exists():
            names = [p.name for p in (root / NATIONAL_CACHE).iterdir()]
    else:
        bucket = getattr(store, "_bucket")  # noqa: B009
        pages = client.get_paginator("list_objects_v2").paginate(
            Bucket=bucket, Prefix=NATIONAL_CACHE + "/"
        )
        names = [o["Key"].split("/")[-1] for p in pages for o in p.get("Contents", [])]
    out = []
    for n in names:
        if n.endswith(".npz") and "_first" not in n:
            stem = n[:-4]
            fmt = "%Y%m%dT%H%M%S" if "T" in stem else "%Y%m%d"  # harness.stamp
            out.append((datetime.strptime(stem, fmt).replace(tzinfo=UTC), f"{NATIONAL_CACHE}/{n}"))
    return sorted(out)


def national_history(store: RawStore) -> pl.DataFrame:
    def one(item: tuple[datetime, str]) -> pl.DataFrame:
        z = np.load(io.BytesIO(store.get(item[1])))
        return summarise_national({k: np.asarray(z[k]) for k in z.files}, item[0], "cache")

    with ThreadPoolExecutor(max_workers=16) as pool:
        parts = list(pool.map(one, national_cached(store)))
    return pl.concat(parts) if parts else pl.DataFrame()


def merge_on(cache_rows: pl.DataFrame, live_rows: pl.DataFrame,
             keys: Sequence[str]) -> pl.DataFrame:  # fmt: skip
    """`merge` on other keys: where both have a refit, the live one."""
    if live_rows.height == 0:
        return cache_rows.sort(*keys, "team_id")
    if cache_rows.height == 0:
        return live_rows.sort(*keys, "team_id")
    kept = cache_rows.join(live_rows.select(*keys).unique(), on=list(keys), how="anti")
    return pl.concat([kept, live_rows], how="diagonal_relaxed").sort(*keys, "team_id")


def _put(store: RawStore, key: str, df: pl.DataFrame) -> None:
    buf = io.BytesIO()
    df.write_parquet(buf)
    store.put(key, buf.getvalue())


def build_c2(store: RawStore) -> dict[str, Any]:
    from sqlalchemy import select

    from adatta.db import models
    from adatta.db.session import get_session
    from adatta.eval import c2
    from adatta.model import backtest as bt
    from adatta.model import c2_live

    cfg, conf = c2_live.scoring_config(), c2.load_config()
    with get_session() as s:
        MR = models.ModelRun
        runs = s.scalars(select(MR).where(MR.component == c2_live.COMPONENT,
                                          MR.window == c2_live.WINDOW, MR.status == "ok",
                                          MR.trace_path.is_not(None))
                         .order_by(MR.as_of, MR.model_run_id)).all()  # fmt: skip
        live = [(r.model_run_id, c2_live.load(store, r)) for r in runs]
        s.rollback()
    rows, live_parts, checks = [], [], {}
    until = datetime.now(UTC)
    for bundle, leagues in conf.bundles.items():
        df = bt._load(leagues)
        rows.append(c2_history(df, leagues, bundle, cfg, until))
        mine = [(rid, f) for rid, f in live if f.bundle == bundle]
        checks[bundle] = c2_check(df, leagues, bundle, cfg, [f for _, f in mine])
        for rid, f in mine:
            live_parts.append(summarise_c2(f, team_leagues(df, f.as_of,
                                                           cfg.result_available_after_hours),
                                           "live", rid))  # fmt: skip
    # acceptance 2: where a recomputed fit differs from the stored live refit, the live one
    # (what was served) is kept and the recomputed one dropped (`merge_on`); counted here
    bad = [m for c in checks.values() for m in c["mismatched"]]
    table = merge_on(pl.concat(rows, how="diagonal_relaxed"),
                     pl.concat(live_parts, how="diagonal_relaxed") if live_parts
                     else pl.DataFrame(), ["bundle", "as_of"])  # fmt: skip
    _put(store, C2_KEY, table)
    summary = {"refits": table.select("bundle", "as_of").unique().height, "rows": table.height,
               "teams": table["team_id"].n_unique(), "first": str(table["as_of"].min()),
               "last": str(table["as_of"].max()), "live_refits": len(live),
               "check": {"checked": sum(c["checked"] for c in checks.values()),
                         "mismatched": bad}}  # fmt: skip
    store.put(C2_CHECK_KEY, json.dumps(summary, indent=2).encode())
    return summary


def build_national(store: RawStore) -> dict[str, Any]:
    from sqlalchemy import select

    from adatta.db import models
    from adatta.db.session import get_session
    from adatta.model import national as nt
    from adatta.model import national_live

    cache_rows = national_history(store)
    with get_session() as s:
        MR = models.ModelRun
        runs = s.scalars(select(MR).where(MR.component == nt.COMPONENT,
                                          MR.window == national_live.WINDOW,
                                          MR.status == "ok", MR.trace_path.is_not(None))
                         .order_by(MR.as_of, MR.model_run_id)).all()  # fmt: skip
        live = [
            summarise_national(
                national_live.load(store, r), _as_utc(r.as_of), "live", r.model_run_id
            )
            for r in runs
            if r.as_of is not None
        ]
        s.rollback()
    table = merge_on(cache_rows, pl.concat(live) if live else pl.DataFrame(), ["as_of"])
    _put(store, NATIONAL_KEY, table)
    return {
        "refits": table["as_of"].n_unique(),
        "rows": table.height,
        "teams": table["team_id"].n_unique(),
        "first": str(table["as_of"].min()),
        "last": str(table["as_of"].max()),
        "live_refits": len(live),
    }


def main(argv: Sequence[str] | None = None) -> None:
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.db.session import get_session
    from adatta.model import backtest as bt

    ap = argparse.ArgumentParser(prog="python -m adatta.sim.team_profile")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    sub.add_parser("build-c2")
    sub.add_parser("build-national")
    args = ap.parse_args(argv)
    store = make_store(get_settings())
    if args.cmd == "build-c2":
        print(json.dumps(build_c2(store)))
        return
    if args.cmd == "build-national":
        print(json.dumps(build_national(store)))
        return
    cfg = harness.load_config()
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
