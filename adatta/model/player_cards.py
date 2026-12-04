"""P3b-9: player cards allocated from the team's card count (docs/PHASE3B_TASKS.md P3b-9, D100).

CLI (CI, model group; one backtest-type run at a time, never on a Monday):
  table    --quality Q --export REPORT [--rates latest]
           P3-e's player table for the yellow-card rate (a `lineup quality --stat yellow`
           run), the outcome "carded" (yellow plus red, provider player statistics) and the
           leakage check, to R2 under features/player_cards/v1
  assemble --cards RUN [--table latest]
           D100's checks 1-6 over the team card distributions of the cards rerun RUN
           (`model.cards_dep`, C2 at T-60m for lineups-known and T-24h for the pool)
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

from adatta.adapters.storage import RawStore, make_store
from adatta.config import get_settings
from adatta.eval import player_cards as ep
from adatta.eval import rates as er
from adatta.eval.selection import DEV
from adatta.features import rates as fr
from adatta.features import scorers as fs
from adatta.features.referees import RESULT_LAG
from adatta.model import scorers as ms

PREFIX = "player_cards"
TABLE_PREFIX = "features/player_cards/v1"
STAT = ep.STAT
LEAK_COLS = ("e_lk", "e24_start", "e24_bench", f"r0_{STAT}", f"r1_{STAT}",
             f"q_{STAT}_start", f"q_{STAT}_sub")  # fmt: skip
COUNTS = ["minutes", "goals", "own_goals", "assists", "pen_scored", "yellow", "red",
          "minutes_provider"]  # fmt: skip


def carded(rows: pl.DataFrame, app: pl.DataFrame) -> pl.DataFrame:
    """y_card: a played row's yellow plus red cards (null counting as 0 where the team-match
    has a statistics block, as P3-d0's yellow rule); 0 for a squad row that did not play in
    such a team-match; null where the team-match has no statistics block."""
    p = app.select(*fs.PKEY, _c=pl.col("yellow").fill_null(0) + pl.col("red").fill_null(0))
    ok = app.group_by(fs.KEY).agg(pl.col("minutes_provider").is_not_null().any().alias("_ok"))
    return rows.join(p, on=fs.PKEY, how="left").join(ok, on=fs.KEY, how="left").with_columns(
        y_card=pl.when(~pl.col("_ok").fill_null(False)).then(None)
        .when(pl.col("played")).then(pl.col("_c").fill_null(0))
        .otherwise(0).cast(pl.Int32),
    ).drop("_c", "_ok")  # fmt: skip


def build(app: pl.DataFrame, hist: pl.DataFrame, posts: dict[str, dict[datetime, Any]],
          leagues: tuple[str, ...], export: pl.DataFrame, targets: pl.DataFrame,
          birth: pl.DataFrame | None = None) -> pl.DataFrame:  # fmt: skip
    return carded(fs.build(app, hist, posts, leagues, export, targets, birth), app)


def leakage_check(app: pl.DataFrame, hist: pl.DataFrame, export: pl.DataFrame,
                  posts: dict[str, dict[datetime, Any]], table: pl.DataFrame,
                  n: int = ms.LEAKAGE_N) -> dict[str, Any]:  # fmt: skip
    """As P3-e's, with every count (cards included) removed after the as-of time."""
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
    yc = table.filter(pl.col("in_squad"))["y_card"]
    meta = {"rates": rates_digest, "quality_yellow": quality_run, "export": export_ref, **leak,
            "carded_share": float((yc.fill_null(0).to_numpy() >= 1).mean()),
            "collected": float(yc.is_not_null().to_numpy().mean()),
            "built_at": datetime.now(UTC).isoformat()}  # fmt: skip
    h = fs.save(store, table, meta, prefix=TABLE_PREFIX)
    print(f"stored player table {h}; squad rows carded {meta['carded_share']:.3f}, "
          f"collected {meta['collected']:.3f}")  # fmt: skip


def assemble(store: RawStore, cards_run: str, table_ref: str) -> str:
    table, meta, digest = fs.load(store, table_ref, prefix=TABLE_PREFIX)
    table = table.filter(pl.col("season").is_in(DEV))
    sides = pl.read_parquet(io.BytesIO(store.get(f"cards_dep/reports/{cards_run}/sides.parquet")))
    scored = []
    for h, hz in (("lk", "60"), ("24", "24")):
        pm = sides.filter(pl.col("horizon") == hz).select(*fs.KEY, "pmf").unique(fs.KEY)
        scored.append(ep.score(table, pm, h))
        if h == "lk":
            gap = ep.consistency(table, pm)
    s = pl.concat(scored)
    v = ep.verdict(s, gap, bool(meta.get("leakage_ok")))
    out = ep.markdown(s, v, {**meta, "table": digest})
    store.put(f"{PREFIX}/reports/{digest}/scored.parquet", ms._parquet(s))
    body = json.dumps({"passed": v.passed, "checks": v.checks}, default=str).encode()
    store.put(f"{PREFIX}/reports/{digest}/verdict.json", body)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m adatta.model.player_cards")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("--quality", required=True, help="lineup quality run (--stat yellow)")
    t.add_argument("--export", required=True, help="selection report id with the P3-d export")
    t.add_argument("--rates", default="latest")
    a = sub.add_parser("assemble")
    a.add_argument("--cards", required=True, help="the cards_dep run id")
    a.add_argument("--table", default="latest")
    args = p.parse_args(argv)
    store = make_store(get_settings())
    if args.cmd == "table":
        build_table(store, args.quality, args.export, args.rates)
    else:
        print(assemble(store, args.cards, args.table))


if __name__ == "__main__":
    main()
