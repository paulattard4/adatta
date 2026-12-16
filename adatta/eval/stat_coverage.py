"""D132 step 0: which team and player statistics the provider fills in, per competition and
season, before any stat market is modelled (docs/PHASE3B_TASKS.md "P3b-10").

    python -m adatta.eval.stat_coverage [--out reports/stat_coverage]

Team stats: the share of finished matches whose two `team_match_stat` rows both carry the
statistic (the provider omits zero counts as null, so a key present with a null value counts;
a key absent does not). Counts only; no match is named.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
from sqlalchemy import text

from adatta.db.session import get_engine

TEAM_STATS = ("Total Shots", "Shots on Goal", "Shots off Goal", "Blocked Shots",
              "Shots insidebox", "Shots outsidebox", "Corner Kicks", "Fouls", "Offsides",
              "Goalkeeper Saves", "Yellow Cards", "Red Cards", "Ball Possession",
              "Total passes", "Passes accurate", "expected_goals")  # fmt: skip
FINISHED = ("FT", "AET", "PEN")
BAR = 0.95  # D132: a stat is in a league-season's scope when at least this share is filled


def team_coverage() -> pl.DataFrame:
    """One row per competition-season: finished matches, matches with both teams' stat rows,
    and per statistic the share of finished matches where both rows carry it."""
    present = ", ".join(
        f"bool_and(s.stats::jsonb ? '{k}') filter (where s.stats is not null) as \"{k}\""
        for k in TEAM_STATS
    )
    sql = f"""
        with per_match as (
            select c.name as competition, c.country, c.tier, se.year as season, m.match_id,
                   count(s.stat_id) as rows, {present}
            from match m
            join season se on se.season_id = m.season_id
            join competition c on c.competition_id = se.competition_id
            left join team_match_stat s on s.match_id = m.match_id and s.superseded_at is null
            where m.status in {FINISHED}
            group by 1, 2, 3, 4, 5
        )
        select competition, country, tier, season, count(*) as finished,
               count(*) filter (where rows >= 2) as with_stats,
               {
        ", ".join(
            f'avg(case when rows >= 2 and "{k}" then 1.0 else 0.0 end) as "{k}"' for k in TEAM_STATS
        )
    }
        from per_match group by 1, 2, 3, 4 order by 2, 3, 1, 4
    """  # noqa: S608 - fixed column names only
    with get_engine().connect() as c:
        rows = c.execute(text(sql)).mappings().all()
    return pl.DataFrame([dict(r) for r in rows], infer_schema_length=None)


def summary(cov: pl.DataFrame, since: int = 2019) -> pl.DataFrame:
    """Per statistic: competition-seasons (from `since`) at or above BAR, out of those with
    any finished match."""
    recent = cov.filter(pl.col("season") >= since)
    return pl.DataFrame({
        "stat": list(TEAM_STATS),
        "seasons_at_bar": [int((recent[k].cast(pl.Float64) >= BAR).sum()) for k in TEAM_STATS],
        "seasons": [recent.height] * len(TEAM_STATS),
    })  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m adatta.eval.stat_coverage")
    ap.add_argument("--out", default="reports/stat_coverage")
    args = ap.parse_args()
    cov = team_coverage()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    cov.write_csv(out / f"{stamp}_team.csv")
    s = summary(cov)
    (out / f"{stamp}_team.manifest.json").write_text(json.dumps(
        {"bar": BAR, "stats": list(TEAM_STATS), "competition_seasons": cov.height,
         "summary_since_2019": s.to_dicts()}, indent=1))  # fmt: skip
    with pl.Config(tbl_rows=-1):
        print(s)


if __name__ == "__main__":
    main()
