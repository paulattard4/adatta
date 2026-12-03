"""Player profile summaries (D91): the ramps are the P3-d0 table's own, season counts add up,
slot codes by P3-c's code, the last ten squads."""

from __future__ import annotations

from datetime import timedelta

import polars as pl
from test_rates import NO_LINEUPS, T0, app_row, frame, season

from adatta.features import rates as fr
from adatta.sim import player_profile as pp

START = T0 - timedelta(days=800)  # stints starting in the data are known


def full(rows: list[dict[str, object]]) -> pl.DataFrame:
    """The test appearances with the columns the profile reads beyond the rate table's."""
    return frame(rows).with_columns(minutes_nt=pl.col("minutes"), red=pl.lit(0, pl.Int32))


def test_ramps_are_the_tables_own_flags() -> None:
    weeks = [0, 1, 2, 3, 4, 5, 6, 10, 11, 12, 13]
    rows = season({7: weeks})
    table = fr.build(frame(rows), NO_LINEUPS, data_start=START)
    p7 = table.filter(pl.col("player_id") == 7).sort("kickoff")
    for i, w in enumerate(weeks):
        earlier = [r for r in rows if r["kickoff"] < T0 + timedelta(weeks=w)]
        if not any(r["player_id"] == 7 for r in earlier):
            continue  # no earlier appearance: not an active player yet
        before = full(earlier)
        now = T0 + timedelta(weeks=w, hours=-2)
        got = (
            pp.ramps(before, ["39"], now, START).filter(pl.col("player_id") == 7).row(0, named=True)
        )
        assert got["new_club"] == p7["new_club"][i], w
        assert got["ret"] == p7["ret"][i], w
        if got["new_club"]:
            assert got["new_n"] == i + 1
        if got["ret"]:
            assert got["ret_n"] == i - 6  # weeks 10, 11, 12 are the 1st, 2nd, 3rd back


def test_seasons_add_up_and_the_last_ten() -> None:
    rows = season({7: [0, 1, 2]}, weeks=12)
    rows.append(app_row(1003, 1, 7, 3, 0, started=False))  # an unused substitute
    rows.append(app_row(1004, 1, 7, 4, 30, started=False, goals=1, pos="M"))
    app = full(rows)
    s = pp.seasons(app).filter(pl.col("player_id") == 7).row(0, named=True)
    assert (s["apps"], s["starts"], s["bench"]) == (4, 3, 1)
    assert s["minutes"] == 300 and s["goals"] == 1
    assert (s["n_F"], s["n_M"]) == (3, 1)
    r = pp.recent(app)
    assert r.filter(pl.col("player_id") == 99).height == pp.RECENT
    assert r.filter(pl.col("player_id") == 7)["kickoff"].is_sorted(descending=True)
