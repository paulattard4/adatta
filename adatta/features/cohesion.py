"""P3-l lineup cohesion (docs/PHASE3_TASKS.md P3-l, D101; §20.2 backlog B.2).

Per league match of the ten bundle leagues and side: the share of the side's announced
starters who also started its previous league match (D101 choice 2 (a)). It is known once
the lineups are announced, about an hour before kickoff, so it is read only at the close
milestone (the backtest's headline horizon, kickoff - 1 h). At an earlier horizon it is null.

Rules:
- the previous match is the side's latest earlier league match in the stored appearances
  (any of the ten leagues, so a promoted side's last second-tier match counts);
- a side with no earlier league match, or with no announced XI in either match, is null:
  the term then adds 0 (principle 8, never imputed);
- only lineups are read, never a result or a count.
The dev rows use each match's final record of the announced XI, as P3-d and P3-e did at
lineups-known.
"""

from __future__ import annotations

from typing import Any

import polars as pl

STARTERS = 11


def per_team_match(app: pl.DataFrame) -> pl.DataFrame:
    """(match_id, team_id, kickoff, cohesion): from appearances with `started`."""
    xi = (app.filter(pl.col("started"))
          .group_by("match_id", "team_id")
          .agg(pl.col("kickoff").first(), pl.col("player_id").unique().alias("xi"))
          .sort("team_id", "kickoff", "match_id"))  # fmt: skip
    xi = xi.with_columns(prev=pl.col("xi").shift(1).over("team_id"))
    return xi.with_columns(
        cohesion=pl.when(pl.col("prev").is_null() | (pl.col("xi").list.len() == 0)).then(None)
        .otherwise(pl.col("xi").list.set_intersection(pl.col("prev")).list.len()
                   / pl.col("xi").list.len()),
    ).select("match_id", "team_id", "kickoff", "cohesion")  # fmt: skip


def table(app: pl.DataFrame, matches: pl.DataFrame) -> pl.DataFrame:
    """(match_id, home_cohesion, away_cohesion) for the backtest frame's matches
    (match_id, home, away)."""
    c = per_team_match(app).select("match_id", "team_id", "cohesion")
    m = matches.select("match_id", "home", "away")
    m = m.join(c.rename({"team_id": "home", "cohesion": "home_cohesion"}),
               on=["match_id", "home"], how="left")  # fmt: skip
    m = m.join(c.rename({"team_id": "away", "cohesion": "away_cohesion"}),
               on=["match_id", "away"], how="left")  # fmt: skip
    return m.select("match_id", "home_cohesion", "away_cohesion")


def load(store: Any, leagues: list[int], seasons: range) -> pl.DataFrame:
    """The stored appearances of the bundle leagues (P3-0), league matches only."""
    from adatta.features import appearances as ap

    return ap.load(store, [(str(lg), y) for lg in leagues for y in seasons]).select(
        "match_id", "team_id", "player_id", "kickoff", "started"
    )
