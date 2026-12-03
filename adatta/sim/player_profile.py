"""The player profile's summaries (D91; docs/DASHBOARD_TASKS.md "Player profile"; §16.9).

Built from the stored appearances (`players/appearances/v1`, every competition, 0 requests),
into R2 (`players/profile/v1/<stamp>/`), daily in CI:
- seasons: per player, season, team and competition: appearances, starts, bench, minutes
  (90' scale), goals, assists, cards, and the line counts (G/D/M/F);
- slots: per player and season, slot-code counts by P3-c's code (`features.lineups.build`):
  a positional code where the league-season passes its grid test, else the line;
- recent: each player's last 10 matchday squads;
- ramps: for players of the ten bundle leagues with an appearance in the last 365 days, the
  ramp of their next appearance at their current club, by the P3-d0 table's own functions
  (`features.rates._new_club`, `_returns`): a hypothetical next match is appended and its
  flags read.
As-of: only appearances stored at build time (post-match facts); the stamp is shown.
The repo is public: logs carry counts only.
"""

from __future__ import annotations

import io
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import polars as pl

from adatta.adapters.storage import RawStore, try_get
from adatta.features import appearances as ap
from adatta.features import lineups as lu
from adatta.features import rates as fr

PREFIX = "players/profile/v1"
TABLES = ("seasons", "slots", "recent", "ramps")
RECENT = 10
RAMP_ACTIVE = timedelta(days=365)
COLS = ["match_id", "team_id", "player_id", "league_ref", "season", "kickoff", "started",
        "pos", "grid", "minutes", "minutes_nt", "minutes_provider", "goals", "own_goals",
        "assists", "shots_total", "shots_on", "key_passes", "tackles", "yellow", "red",
        "storage_key", "source_id", "observed_at"]  # fmt: skip


def groups(store: RawStore) -> list[tuple[str, int]]:
    client = getattr(store, "_client", None)
    if client is None:  # a local store: walk its folder
        root = getattr(store, "root")  # noqa: B009
        return sorted((p.parent.name, int(p.stem))
                      for p in (root / ap.PREFIX).glob("*/*.parquet"))  # fmt: skip
    out = []
    bucket = getattr(store, "_bucket")  # noqa: B009
    pages = client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=f"{ap.PREFIX}/")
    for page in pages:
        for o in page.get("Contents", []):
            lg, name = o["Key"].split("/")[-2:]
            if name.endswith(".parquet"):
                out.append((lg, int(name.removesuffix(".parquet"))))
    return sorted(out)


def load_all(store: RawStore) -> pl.DataFrame:
    def one(g: tuple[str, int]) -> pl.DataFrame:
        df = ap.load(store, [g])
        return df.select([c for c in COLS if c in df.columns])

    with ThreadPoolExecutor(16) as pool:
        frames = [f for f in pool.map(one, groups(store)) if f.height]
    return pl.concat(frames, how="diagonal_relaxed")


def seasons(app: pl.DataFrame) -> pl.DataFrame:
    played = pl.col("minutes") > 0
    return (app.group_by("player_id", "season", "team_id", "league_ref").agg(
        apps=played.sum().cast(pl.Int32), starts=pl.col("started").sum().cast(pl.Int32),
        bench=(~pl.col("started") & ~played).sum().cast(pl.Int32),
        minutes=pl.col("minutes_nt").sum().cast(pl.Int32),
        goals=pl.col("goals").sum().cast(pl.Int32),
        assists=pl.col("assists").sum().cast(pl.Int32),
        yellow=pl.col("yellow").sum().cast(pl.Int32), red=pl.col("red").sum().cast(pl.Int32),
        first=pl.col("kickoff").min(), last=pl.col("kickoff").max(),
        **{f"n_{x}": (played & (pl.col("pos") == x)).sum().cast(pl.Int32) for x in fr.LINES},
    ).sort("player_id", "first"))  # fmt: skip


def slots(app: pl.DataFrame) -> pl.DataFrame:
    lineups, _, _ = lu.build(app.filter(pl.col("started")))
    return (lineups.group_by("player_id", "season", "slot", "positional")
            .agg(n=pl.len().cast(pl.Int32)).sort("player_id", "season", "n",
                                                  descending=[False, False, True]))  # fmt: skip


def recent(app: pl.DataFrame) -> pl.DataFrame:
    return (app.sort("kickoff", descending=True)
            .group_by("player_id", maintain_order=True).head(RECENT)
            .select("player_id", "match_id", "team_id", "league_ref", "kickoff", "started",
                    "minutes", "pos", "goals", "assists", "yellow", "red"))  # fmt: skip


def ramps(app: pl.DataFrame, leagues: list[str], now: datetime,
          data_start: datetime | None = None) -> pl.DataFrame:  # fmt: skip
    """The ramp of each active ten-league player's next appearance at their current club."""
    ten = app.filter(pl.col("league_ref").is_in(leagues))
    if ten.is_empty():
        return pl.DataFrame(schema={"player_id": pl.Int64, "team_id": pl.Int64,
                                    "new_club": pl.Boolean, "new_n": pl.Int32,
                                    "ret": pl.Boolean, "ret_n": pl.Int32})  # fmt: skip
    start = data_start or cast(datetime, ten["kickoff"].min())
    last = (ten.filter(pl.col("minutes") > 0).sort("kickoff", "match_id")
            .group_by("player_id").agg(pl.col("team_id").last(), pl.col("kickoff").last())
            .filter(pl.col("kickoff") > now - RAMP_ACTIVE))  # fmt: skip
    nxt = last.select("player_id", "team_id").with_columns(
        match_id=-pl.col("team_id"), kickoff=pl.lit(now), minutes=pl.lit(1, pl.Int32),
        started=pl.lit(True), league_ref=pl.lit(leagues[0]),
    )  # fmt: skip
    keep = ["match_id", "team_id", "player_id", "kickoff", "minutes", "started", "league_ref"]
    squad = pl.concat([ten.select(keep), nxt.select(keep)], how="vertical_relaxed")
    played = fr._new_club(squad.filter(pl.col("minutes") > 0), start)
    rank = pl.int_range(1, pl.len() + 1).over("player_id", "team_id", "_s")
    stint = (played.sort("player_id", "team_id", "kickoff", "match_id").with_columns(
        _s=(pl.col("kickoff") - pl.col("kickoff").shift(1).over("player_id", "team_id")
            > fr.NEW_CLUB_GAP).fill_null(True).cast(pl.Int32).cum_sum().over("player_id",
                                                                             "team_id"))
             .with_columns(new_n=rank.cast(pl.Int32)))  # fmt: skip
    ret = fr._returns(squad)
    got = (stint.filter(pl.col("match_id") < 0)
           .select("player_id", "team_id", "new_club", "new_n")
           .join(ret.filter(pl.col("match_id") < 0).select("player_id", "ret"),
                 on="player_id", how="left"))  # fmt: skip
    # the next appearance's place in a return ramp: 1 + played appearances since the gap
    return got.with_columns(pl.col("ret").fill_null(False),
                            ret_n=pl.lit(None, pl.Int32)).pipe(_ret_n, squad)  # fmt: skip


def _ret_n(got: pl.DataFrame, squad: pl.DataFrame) -> pl.DataFrame:
    """For players in a return ramp: which of the RETURN_N appearances the next one is."""
    on = got.filter(pl.col("ret"))
    if on.is_empty():
        return got
    tm = squad.select("team_id", "match_id", "kickoff").unique(["team_id", "match_id"])
    tm = tm.sort("team_id", "kickoff", "match_id").with_columns(
        tidx=pl.int_range(pl.len()).over("team_id")
    )
    s = (squad.join(on.select("player_id", "team_id"), on=["player_id", "team_id"])
         .join(tm.select("team_id", "match_id", "tidx"), on=["team_id", "match_id"])
         .sort("player_id", "tidx"))  # fmt: skip
    gap = pl.col("tidx") - pl.col("tidx").shift(1).over("player_id") - 1
    s = s.with_columns(_ev=(gap >= fr.RETURN_GAP).fill_null(False))
    s = s.with_columns(_st=pl.col("_ev").cast(pl.Int32).cum_sum().over("player_id"))
    s = s.filter(pl.col("_st") == pl.col("_st").max().over("player_id"))
    n = s.group_by("player_id").agg(ret_n=(pl.col("minutes") > 0).sum().cast(pl.Int32))
    return got.drop("ret_n").join(n, on="player_id", how="left")


# ----------------------------------------------------------------------------- storage


@dataclass(frozen=True)
class Profile:
    stamp: str
    built_at: datetime
    tables: dict[str, pl.DataFrame]


def build(store: RawStore, leagues: list[str], now: datetime) -> Profile:
    app = load_all(store)
    data_start = app.filter(pl.col("minutes") > 0)["kickoff"].min()
    out = {"seasons": seasons(app), "slots": slots(app), "recent": recent(app),
           "ramps": ramps(app, leagues, now, data_start)}  # type: ignore[arg-type]  # fmt: skip
    return Profile(now.strftime("%Y%m%dT%H%M%SZ"), now, out)


def save(store: RawStore, p: Profile) -> None:
    for name, df in p.tables.items():
        buf = io.BytesIO()
        df.write_parquet(buf, compression="zstd")
        store.put(f"{PREFIX}/{p.stamp}/{name}.parquet", buf.getvalue())
    store.put(
        f"{PREFIX}/latest.json",
        json.dumps({"stamp": p.stamp, "built_at": p.built_at.isoformat()}).encode(),
    )


def load(store: RawStore) -> Profile | None:
    raw = try_get(store, f"{PREFIX}/latest.json")
    if raw is None:
        return None
    meta: dict[str, Any] = json.loads(raw)
    s = meta["stamp"]
    tables = {n: pl.read_parquet(io.BytesIO(store.get(f"{PREFIX}/{s}/{n}.parquet")))
              for n in TABLES}  # fmt: skip
    return Profile(s, datetime.fromisoformat(meta["built_at"]), tables)


def main() -> None:
    import argparse

    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.eval import rates as ev

    p = argparse.ArgumentParser(prog="adatta.sim.player_profile")
    p.add_argument("cmd", choices=["build"])
    p.parse_args()
    store = make_store(get_settings())
    now = datetime.now(UTC).replace(microsecond=0)
    prof = build(store, ev.leagues(), now)
    save(store, prof)
    print(json.dumps({"stamp": prof.stamp, **{k: v.height for k, v in prof.tables.items()}}))


if __name__ == "__main__":
    main()
