"""D132 (docs/PHASE3B_TASKS.md "P3b-10") stats table: one row per team per league match of
the ten bundle leagues, with the team's counts of every stat the ladder models (shots, shots
on target, fouls, offsides, goalkeeper saves, corners).

Rule 8: a league-season enters only where both teams' statistics are stored for at least
BAR of its finished matches (step 0's bar, `eval.stat_coverage`); a match enters only with
both teams' rows. A count the provider leaves null inside a stored block is 0 (the
provider omits zeros, as `TeamMatchStat` stores them); no row is imputed.

Built locally (it reads the database) and stored with a manifest; CI reads it by digest.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Mapping
from typing import Any

import polars as pl

PREFIX = "features/stats/v1"
BAR = 0.95
STATS = ("shots", "sot", "fouls", "offsides", "saves", "corners")
_TYPES: dict[str, Any] = {
    "match_id": pl.Int64,
    "team_id": pl.Int64,
    "opp_id": pl.Int64,
    "is_home": pl.Boolean,
    "league_id": pl.Int64,
    "season": pl.Int64,
    "kickoff": pl.Datetime("us", "UTC"),
    "bundle": pl.Utf8,
    **{s: pl.Int64 for s in STATS},
}
SCHEMA = pl.Schema(_TYPES)


def rows(matches: pl.DataFrame, stats: pl.DataFrame, bundle_of: Mapping[int, str],
         bar: float = BAR) -> pl.DataFrame:  # fmt: skip
    """Both sides of every finished match (a 90' score) with both teams' rows, in league-
    seasons at the bar. `stats`: match_id, team_id and the STATS columns (null inside a
    stored block is 0)."""
    st = stats.with_columns(*(pl.col(s).fill_null(0) for s in STATS))
    two = st.group_by("match_id").agg(n=pl.len()).filter(pl.col("n") == 2).select("match_id")
    done = matches.filter(pl.col("hg").is_not_null() & pl.col("ag").is_not_null())
    share = (done.join(two.with_columns(ok=pl.lit(True)), on="match_id", how="left")
             .group_by("league_id", "season")
             .agg(share=pl.col("ok").fill_null(False).mean()))  # fmt: skip
    keep = share.filter(pl.col("share") >= bar).select("league_id", "season")
    m = done.join(keep, on=["league_id", "season"]).join(two, on="match_id")
    cols = ["match_id", "league_id", "season", "kickoff"]
    sides = pl.concat([
        m.select(*cols, team_id="home", opp_id="away", is_home=pl.lit(True)),
        m.select(*cols, team_id="away", opp_id="home", is_home=pl.lit(False)),
    ])  # fmt: skip
    out = sides.join(st.select("match_id", "team_id", *STATS), on=["match_id", "team_id"])
    out = out.with_columns(
        bundle=pl.col("league_id").replace_strict(dict(bundle_of), return_dtype=pl.Utf8)
    )
    return out.select(list(SCHEMA)).cast(SCHEMA).sort("kickoff", "match_id", "is_home",
                                                      descending=[False, False, True])  # fmt: skip


def load(session: Any) -> tuple[pl.DataFrame, dict[str, Any]]:
    """The table from the database."""
    from sqlalchemy import select

    from adatta.db import models
    from adatta.eval import harness

    cfg = harness.load_config()
    bundle_of = {int(x): b for b, ids in cfg.bundles.items() for x in ids}
    matches, _ = harness.load_matches(session, list(bundle_of))
    T = models.TeamMatchStat
    q = (select(T.match_id, T.team_id, T.shots_total, T.shots_on_target, T.fouls, T.corners,
                T.stats)
         .where(T.superseded_at.is_(None),
                T.match_id.in_(matches["match_id"].to_list())))  # fmt: skip

    def count(raw: dict[str, Any] | None, key: str) -> int | None:
        v = (raw or {}).get(key)
        return int(v) if isinstance(v, int | float) else None

    stats = pl.DataFrame(
        [{"match_id": a, "team_id": b, "shots": c, "sot": d, "fouls": e, "corners": f,
          "offsides": count(g, "Offsides"), "saves": count(g, "Goalkeeper Saves")}
         for a, b, c, d, e, f, g in session.execute(q)],
        schema={"match_id": pl.Int64, "team_id": pl.Int64, "shots": pl.Int64, "sot": pl.Int64,
                "fouls": pl.Int64, "corners": pl.Int64, "offsides": pl.Int64,
                "saves": pl.Int64},
    )  # fmt: skip
    table = rows(matches, stats, bundle_of)
    seasons = table.group_by("league_id").agg(pl.col("season").unique().sort())
    meta = {"n": table.height, "bar": BAR,
            "league_seasons": {str(lg): s for lg, s in seasons.iter_rows()}}  # fmt: skip
    return table, meta


def digest(table: pl.DataFrame) -> str:
    buf = io.BytesIO()
    table.write_ipc(buf)
    return hashlib.sha256(buf.getvalue()).hexdigest()[:16]


def save(store: Any, table: pl.DataFrame, meta: dict[str, Any]) -> str:
    h = digest(table)
    buf = io.BytesIO()
    table.write_parquet(buf, compression="zstd")
    store.put(f"{PREFIX}/{h}/table.parquet", buf.getvalue())
    store.put(f"{PREFIX}/{h}/meta.json", json.dumps({**meta, "digest": h}, default=str).encode())
    store.put(f"{PREFIX}/latest", h.encode())
    return h


def load_table(store: Any, ref: str = "latest") -> tuple[pl.DataFrame, dict[str, Any], str]:
    h = store.get(f"{PREFIX}/latest").decode() if ref == "latest" else ref
    table = pl.read_parquet(io.BytesIO(store.get(f"{PREFIX}/{h}/table.parquet")))
    return table, json.loads(store.get(f"{PREFIX}/{h}/meta.json")), h


def main() -> None:
    import subprocess

    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.db.session import get_session

    store = make_store(get_settings())
    with get_session() as session:
        table, meta = load(session)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                         text=True).stdout.strip()  # fmt: skip
    h = save(store, table, {**meta, "code_sha": sha, "polars": pl.__version__})
    by = table.group_by("league_id").agg(rows=pl.len(), seasons=pl.col("season").n_unique())
    print(f"stats table {h} ({PREFIX}), code {sha[:7]}: {table.height} team-matches; "
          + ", ".join(f"{a} {b} ({c} seasons)"
                      for a, b, c in by.sort("league_id").iter_rows()))  # fmt: skip


if __name__ == "__main__":
    main()
