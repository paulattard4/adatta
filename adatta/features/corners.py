"""P3b-4 corners table (docs/PHASE3B_TASKS.md P3b-4, D77): one row per regular-season league
match of the ten bundle leagues with both teams' corners and the 90' score.

Rule 8: a league-season without `has_corners_data` (available or partial) has no rows; a
match without both teams' corners has none. The 90' score is kept for game state (K2's
training only: a forecast reads P's score matrix, never the result).

Built locally or in CI (it reads the database) and stored with a manifest; CI reads it by
digest.

    python -m adatta.features.corners
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Mapping
from typing import Any

import polars as pl

PREFIX = "features/corners/v1"
_TYPES: dict[str, Any] = {
    "match_id": pl.Int64, "league_id": pl.Int64, "season": pl.Int64,
    "kickoff": pl.Datetime("us", "UTC"), "bundle": pl.Utf8, "home": pl.Int64, "away": pl.Int64,
    "ch": pl.Int64, "ca": pl.Int64, "hg": pl.Int64, "ag": pl.Int64,
}  # fmt: skip
SCHEMA = pl.Schema(_TYPES)


def rows(matches: pl.DataFrame, stats: pl.DataFrame, bundle_of: Mapping[int, str],
         ok: set[tuple[int, int]]) -> pl.DataFrame:  # fmt: skip
    """Matches of league-seasons in `ok` with both teams' corners. `stats`: match_id,
    team_id, corners (null when not collected)."""
    st = stats.filter(pl.col("corners").is_not_null())
    keep = pl.struct("league_id", "season").map_elements(
        lambda x: (int(x["league_id"]), int(x["season"])) in ok, return_dtype=pl.Boolean
    )
    m = matches.filter(keep & pl.col("hg").is_not_null() & pl.col("ag").is_not_null())
    m = m.join(st.select("match_id", home="team_id", ch="corners"), on=["match_id", "home"])
    m = m.join(st.select("match_id", away="team_id", ca="corners"), on=["match_id", "away"])
    bundle = pl.col("league_id").replace_strict(dict(bundle_of), return_dtype=pl.Utf8)
    m = m.with_columns(bundle=bundle)
    return m.select(list(SCHEMA)).cast(SCHEMA).sort("kickoff", "match_id")


def load(session: Any) -> tuple[pl.DataFrame, dict[str, Any]]:
    """The table from the database."""
    from sqlalchemy import select

    from adatta.db import models
    from adatta.eval import harness

    cfg = harness.load_config()
    bundle_of = {int(x): b for b, ids in cfg.bundles.items() for x in ids}
    matches, _ = harness.load_matches(session, list(bundle_of))
    T = models.TeamMatchStat
    stats = pl.DataFrame(
        [(a, b, c) for a, b, c in session.execute(
            select(T.match_id, T.team_id, T.corners)
            .where(T.superseded_at.is_(None), T.match_id.in_(matches["match_id"].to_list())))],
        schema={"match_id": pl.Int64, "team_id": pl.Int64, "corners": pl.Int64}, orient="row",
    )  # fmt: skip
    S, C, K = models.Season, models.Competition, models.CompetitionSourceCapability
    ok = {(int(ref), int(year)) for ref, year in session.execute(
        select(C.source_ref, S.year).join(S, S.competition_id == C.competition_id)
        .join(K, (K.competition_id == C.competition_id) & (K.season_id == S.season_id))
        .where(K.capability == "has_corners_data", K.status.in_(("available", "partial")),
               K.valid_to.is_(None)))
        if str(ref).isdigit() and int(ref) in bundle_of}  # fmt: skip
    table = rows(matches, stats, bundle_of, ok)
    return table, {"ok": sorted(ok), "n": table.height}


def digest(table: pl.DataFrame) -> str:
    buf = io.BytesIO()
    table.write_ipc(buf)
    return hashlib.sha256(buf.getvalue()).hexdigest()[:16]


def save(store: Any, table: pl.DataFrame, meta: dict[str, Any], latest: bool = True) -> str:
    h = digest(table)
    buf = io.BytesIO()
    table.write_parquet(buf, compression="zstd")
    store.put(f"{PREFIX}/{h}/table.parquet", buf.getvalue())
    store.put(f"{PREFIX}/{h}/meta.json", json.dumps({**meta, "digest": h}, default=str).encode())
    if latest:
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
    by = table.group_by("league_id").agg(n=pl.len(), total=(pl.col("ch") + pl.col("ca")).mean())
    print(f"corners table {h} ({PREFIX}), code {sha[:7]}: {table.height} matches; "
          + ", ".join(f"{a} {b} ({c:.2f})"
                      for a, b, c in by.sort("league_id").iter_rows()))  # fmt: skip


if __name__ == "__main__":
    main()
