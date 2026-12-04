"""P3-e2: player shots on target allocated from the team's (docs/PHASE3_TASKS.md P3-e2, D99).

CLI (CI, model group; one backtest-type run at a time, never on a Monday):
  table    --quality Q --export REPORT [--rates latest]
           the player table (P3-e's, with shots on target and r_sot) and its leakage check,
           to R2 under features/shots/v1 (the scorers' tables are untouched). Q is a
           `lineup quality --stat shots_on` run
  assemble --pmf RUN --bundles ... --seasons ... [--table latest]
           D99's checks 1-6; metrics only to stdout, scored rows to R2. RUN is P3-e's pmf
           run: P's team goal distributions, read with no refit
Holdout seasons are refused. The repo is public: logs carry metrics, never data.
"""

from __future__ import annotations

import argparse
import io
import json
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import polars as pl

from adatta.adapters.storage import RawStore, make_store, try_get
from adatta.config import get_settings
from adatta.eval import rates as er
from adatta.eval import shots as eh
from adatta.eval.selection import DEV, HoldoutRefused
from adatta.features import rates as fr
from adatta.features import scorers as fs
from adatta.features.referees import RESULT_LAG
from adatta.model import scorers as ms

PREFIX = "shots"
TABLE_PREFIX = "features/shots/v1"
STAT = eh.STAT
LEAK_COLS = ("e_lk", "e24_start", "e24_bench", "r_sot", f"r0_{STAT}", f"r1_{STAT}",
             f"q_{STAT}_start", f"q_{STAT}_sub")  # fmt: skip
COUNTS = ["minutes", "goals", "own_goals", "assists", "pen_scored", "shots_on", "shots_total"]


def build(app: pl.DataFrame, hist: pl.DataFrame, posts: dict[str, dict[datetime, Any]],
          leagues: tuple[str, ...], export: pl.DataFrame, targets: pl.DataFrame,
          birth: pl.DataFrame | None = None) -> pl.DataFrame:  # fmt: skip
    """P3-e's player table for shots on target, with the league's shots on target per goal."""
    table = fs.build(app, hist, posts, leagues, export, targets, birth)
    tk = table.select(*fs.KEY, "kickoff", "league_ref").unique(fs.KEY)
    return table.join(fs.sot_per_goal(app, tk), on=fs.KEY, how="left")


def leakage_check(app: pl.DataFrame, hist: pl.DataFrame, export: pl.DataFrame,
                  posts: dict[str, dict[datetime, Any]], table: pl.DataFrame,
                  n: int = ms.LEAKAGE_N) -> dict[str, Any]:  # fmt: skip
    """As P3-e's (`model.scorers.leakage_check`), with every count (shots included) removed
    from matches after the as-of time, and r_sot among the inputs that may not change."""
    leagues = tuple(er.leagues())
    dev = table.filter(pl.col("season").is_in(DEV) & pl.col("in_squad"))
    sample = dev.sample(min(n, dev.height), seed=ms.SEED)
    changed = 0
    for r in sample.iter_rows(named=True):
        cut = r["kickoff"] - fr.HORIZON - RESULT_LAG
        late = (pl.col("kickoff") > cut) & (pl.col("kickoff") <= r["kickoff"])
        a = pl.concat([
            app.filter(pl.col("kickoff") <= cut),
            app.filter(late).with_columns([pl.lit(None, app.schema[c]).alias(c)
                                           for c in COUNTS if c in app.columns]),
        ])  # fmt: skip
        h = hist.filter(pl.col("kickoff") <= cut)
        ex = export.join(
            app.filter(pl.col("kickoff") <= r["kickoff"]).select(fs.KEY).unique(), on=fs.KEY
        )  # fmt: skip
        key = pl.DataFrame({"match_id": [r["match_id"]], "team_id": [r["team_id"]]})
        re_ = build(a, h, posts, leagues, ex, key).filter(pl.col("player_id") == r["player_id"])
        if re_.is_empty():
            changed += 1
            continue
        x = re_.row(0, named=True)
        same = all(abs((x[c] if x[c] is not None else -1.0) - (r[c] if r[c] is not None else -1.0))
                   < 1e-9 for c in LEAK_COLS)  # fmt: skip
        changed += 0 if same else 1
    return {"leakage_sampled": sample.height, "leakage_changed": changed,
            "leakage_ok": changed == 0}  # fmt: skip


def build_table(store: RawStore, quality_run: str, export_ref: str, rates_ref: str) -> None:
    from adatta.model import lineup as ml
    from adatta.model import rates as mr

    app, hist, export, rates_digest = ml.load_inputs(store, rates_ref, export_ref)
    leagues = tuple(er.leagues())
    times = ml.quality_times(mr._frame(hist, er.Design(leagues)))
    posts = {STAT: ml.load_posts(store, quality_run, times)}
    t0 = time.monotonic()
    tg = ms.targets_of(app)
    birth = ms.birth_dates(app["player_id"].unique().to_list())
    table = build(app, hist, posts, leagues, export, tg, birth)
    print(f"player table: {table.height} rows, {tg.height} team-matches in "
          f"{time.monotonic() - t0:.0f} s", flush=True)  # fmt: skip
    leak = leakage_check(app, hist, export, posts, table)
    print(f"leakage: {leak['leakage_changed']} of {leak['leakage_sampled']} changed", flush=True)
    cov = coverage(table)
    meta = {"rates": rates_digest, "quality_shots_on": quality_run, "export": export_ref,
            "coverage": cov, **leak, "built_at": datetime.now(UTC).isoformat()}  # fmt: skip
    h = fs.save(store, table, meta, prefix=TABLE_PREFIX)
    print(f"stored player table {h}")
    for c in cov:
        print(f"  {c['league_ref']}: squad rows {c['squad']}, lk fallback {c['fallback']:.3f}, "
              f"zero e_lk {c['zero_lk']:.3f}, r_sot {c['r_sot']:.3f}, "
              f"shots collected {c['collected']:.3f}")  # fmt: skip


def coverage(table: pl.DataFrame) -> list[dict[str, Any]]:
    sq = table.filter(pl.col("in_squad"))
    return sq.group_by("league_ref").agg(
        pl.len().alias("squad"),
        pl.col("lk_fallback").mean().alias("fallback"),
        (pl.col("e_lk") <= 0).mean().alias("zero_lk"),
        pl.col("r_sot").mean(),
        pl.col(f"y_{STAT}").is_not_null().mean().alias("collected"),
    ).sort("league_ref").to_dicts()  # fmt: skip


def assemble(store: RawStore, pmf_run: str, bundles: list[str], seasons: list[int],
             table_ref: str) -> str:  # fmt: skip
    if any(s not in DEV for s in seasons):
        raise HoldoutRefused(f"seasons {seasons}: dev seasons only")
    table, meta, digest = fs.load(store, table_ref, prefix=TABLE_PREFIX)
    parts = []
    for b in bundles:
        for s in seasons:
            data = try_get(store, ms.pmf_key(pmf_run, b, s))
            if data is None:
                raise SystemExit(f"missing pmf part {b} {s} of run {pmf_run}")
            parts.append(pl.read_parquet(io.BytesIO(data)))
    pmfs = pl.concat(parts).select(*fs.KEY, "pmf")
    table = table.filter(pl.col("season").is_in(seasons))
    scored = pl.concat([eh.score(table, pmfs, h) for h in eh.HORIZONS])
    gap = eh.consistency(table, pmfs)
    v = eh.verdict(scored, gap, bool(meta.get("leakage_ok")))
    left = eh.unallocatable(table, "lk").join(pmfs.select(fs.KEY), on=fs.KEY)
    y = table.join(left, on=fs.KEY).filter(pl.col("in_squad"))[f"y_{STAT}"].fill_null(0).sum()
    meta["unallocatable"] = f"{left.height} team-matches (realised {int(y)})"
    squad = table.filter(pl.col("in_squad")).select(fs.KEY).unique()
    covered = squad.join(pmfs.select(fs.KEY).unique(), on=fs.KEY).height
    meta["pmf_matches"] = f"{covered} of {squad.height} squad team-matches have P's distribution"
    out = eh.markdown(scored, v, {**meta, "table": digest})
    store.put(f"{PREFIX}/reports/{digest}/scored.parquet", ms._parquet(scored))
    body = json.dumps({"passed": v.passed, "checks": v.checks}, default=str).encode()
    store.put(f"{PREFIX}/reports/{digest}/verdict.json", body)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m adatta.model.shots")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("--quality", required=True, help="lineup quality run (--stat shots_on)")
    t.add_argument("--export", required=True, help="selection report id with the P3-d export")
    t.add_argument("--rates", default="latest")
    a = sub.add_parser("assemble")
    a.add_argument("--pmf", required=True)
    a.add_argument("--bundles", required=True)
    a.add_argument("--seasons", required=True)
    a.add_argument("--table", default="latest")
    args = p.parse_args(argv)
    store = make_store(get_settings())
    if args.cmd == "table":
        build_table(store, args.quality, args.export, args.rates)
    else:
        print(assemble(store, args.pmf, args.bundles.split(","),
                       [int(x) for x in args.seasons.split(",")], args.table))  # fmt: skip


if __name__ == "__main__":
    main()
