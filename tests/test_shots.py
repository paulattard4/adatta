"""P3-e2 (D99): the league's shots on target per goal as of kickoff - 24 h, the Poisson
allocation of the team's shots on target (player means sum to T exactly), the baselines,
and the holdout refusal."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest
from scipy.stats import poisson

from adatta.eval import shots as eh
from adatta.eval.selection import HoldoutRefused
from adatta.features import scorers as fs
from adatta.model import shots as mh

T0 = datetime(2020, 9, 5, 15, tzinfo=UTC)


def _app() -> pl.DataFrame:
    """League 39: match m (a week apart) between teams 1 and 2. Team 1's player 10 has 3
    shots on target and scores 1; team 2's player 20 has 1 on target, scores 0, and team 2's
    defender 21 scores an own goal in match 0. Match 3's shots are not collected."""
    rows = []
    for m in range(5):
        k = T0 + timedelta(days=7 * m)
        collected = m != 3
        for team, pid, sot, g, og in ((1, 10, 3, 1, 0), (2, 20, 1, 0, 0),
                                      (2, 21, 0, 0, int(m == 0))):  # fmt: skip
            rows.append({"match_id": 100 + m, "team_id": team, "player_id": pid,
                         "league_ref": "39", "kickoff": k, "goals": g, "own_goals": og,
                         "shots_on": sot if collected else None,
                         "shots_total": sot + 1 if collected else None})  # fmt: skip
    ints = {c: pl.Int32 for c in ("goals", "own_goals", "shots_on", "shots_total")}
    return pl.DataFrame(rows, schema_overrides=ints)


def test_shots_on_target_per_goal_as_of_the_forecast() -> None:
    app = _app()
    k4 = T0 + timedelta(days=28)
    tg = pl.DataFrame({"match_id": [104, 100], "team_id": [1, 1], "kickoff": [k4, T0],
                       "league_ref": ["39", "39"]})  # fmt: skip
    r = fs.sot_per_goal(app, tg).sort("match_id")
    # before match 4: matches 0-2 counted (3 is uncollected, 4 is the target itself).
    # Team 1: 3 on target and 1 goal per match, plus the own goal in match 0 credited to it;
    # team 2: 1 on target and no goal. So (3 + 1) * 3 shots over 3 + 1 goals.
    assert r.filter(pl.col("match_id") == 104)["r_sot"][0] == pytest.approx(12 / 4)
    # nothing is final before the first match: no ratio (never imputed)
    assert r.filter(pl.col("match_id") == 100)["r_sot"][0] is None
    # matches 0 and 1 only: match 2 kicks off inside the 24 h (plus the result lag) before
    # this forecast. 8 on target over 3 goals (team 1's two and the own goal in match 0)
    late = pl.DataFrame({"match_id": [104], "team_id": [1], "league_ref": ["39"],
                         "kickoff": [T0 + timedelta(days=14, hours=20)]})  # fmt: skip
    assert fs.sot_per_goal(app, late)["r_sot"][0] == pytest.approx(8 / 3)


def _table() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Two team-matches; team-match (1, 1) has three squad players, one an unused sub, and
    one pool-only player; team-match (1, 2) has every lineups-known weight zero (no shares
    exist there)."""

    def row(m: int, t: int, p: int, **kw: object) -> dict[str, object]:
        base = {"match_id": m, "team_id": t, "player_id": p, "league_ref": "39",
                "season": 2020, "line": "F", "u18": False, "in_squad": True, "in_pool": True,
                "started": True, "e_lk": 1.0, "e24_start": 0.8, "e24_bench": 0.1,
                "q_shots_on_start": 0.6, "q_shots_on_sub": 0.9, "r0_shots_on": 0.5,
                "r1_shots_on": 0.55, "y_shots_on": 1, "r_sot": 3.0}  # fmt: skip
        return {**base, **kw}

    rows = [
        row(1, 1, 1),
        row(1, 1, 2, e_lk=0.5, q_shots_on_start=0.3, r1_shots_on=0.25, y_shots_on=0),
        row(1, 1, 3, started=False, e_lk=0.0, y_shots_on=0),
        row(1, 1, 4, in_squad=False, e_lk=0.0, y_shots_on=0),
        row(1, 2, 5, e_lk=0.0, y_shots_on=0),
    ]  # fmt: skip
    pmfs = pl.DataFrame({"match_id": [1, 1], "team_id": [1, 2],
                         "pmf": [[0.3, 0.4, 0.2, 0.1], [0.5, 0.5]]})  # fmt: skip
    return pl.DataFrame(rows), pmfs


def test_allocation_sums_to_the_team_and_models_differ_only_in_weights() -> None:
    table, pmfs = _table()
    s = eh.score(table, pmfs, "lk")
    en = 0.4 + 2 * 0.2 + 3 * 0.1
    t = en * 3.0  # P's expected goals x shots on target per goal
    m2 = s.filter(pl.col("model") == "M2").sort("player_id")
    assert m2["player_id"].to_list() == [1, 2, 3]  # the all-zero team-match is left out
    w = np.array([1.0 * 0.6, 0.5 * 0.3, 0.0])
    np.testing.assert_allclose(m2["mean"].to_numpy(), w / w.sum() * t, atol=1e-12)
    np.testing.assert_allclose(m2["p1"].to_numpy()[:2], 1 - poisson.pmf(0, w[:2] / w.sum() * t),
                               atol=1e-12)  # fmt: skip
    assert eh.consistency(table, pmfs) < 1e-12
    b0 = s.filter(pl.col("model") == "B0").sort("player_id")
    np.testing.assert_allclose(b0["mean"].to_numpy(), w, atol=1e-12)  # no team context
    r1 = s.filter(pl.col("model") == "B_R1").sort("player_id")
    w1 = np.array([0.55, 0.5 * 0.25, 0.0])
    np.testing.assert_allclose(r1["mean"].to_numpy(), w1 / w1.sum() * t, atol=1e-12)
    # T-24h: the pool's start and bench probabilities, the pool-only player included
    s24 = eh.score(table, pmfs, "24").filter(pl.col("model") == "M2")
    one = s24.filter(pl.col("team_id") == 1)
    assert 4 in one["player_id"].to_list() and one["mean"].sum() == pytest.approx(t)
    # team-match (1, 2) has pool weights at T-24h, so it is scored there: 0.5 goals x 3
    assert s24.filter(pl.col("team_id") == 2)["mean"].sum() == pytest.approx(1.5)


def _big(n: int = 40) -> tuple[pl.DataFrame, pl.DataFrame]:
    """`_table()` repeated over n team-matches, with outcomes that vary across them (so a
    recalibration fit is identified)."""
    table, pmfs = _table()
    big = pl.concat([table.with_columns(
        match_id=pl.lit(i),
        y_shots_on=pl.when(pl.col("player_id") == 1).then(pl.lit(i % 2))
        .when(pl.col("player_id") == 2).then(pl.lit(int(i % 3 == 0)))
        .when(pl.col("player_id") == 3).then(pl.lit(int(i % 5 == 0)))
        .otherwise(pl.col("y_shots_on")),
        e_lk=pl.when((pl.col("player_id") == 3) & (pl.col("team_id") == 1))
        .then(pl.lit(0.1 + 0.01 * i)).otherwise(pl.col("e_lk")),
    ) for i in range(1, n)])  # fmt: skip
    pm = pl.concat([pmfs.with_columns(match_id=pl.lit(i)) for i in range(1, n)])
    return big, pm


def test_verdict_names_every_check() -> None:
    table, pmfs = _table()
    big = pl.concat([table.with_columns(match_id=pl.lit(i)) for i in range(1, 40)])
    pm = pl.concat([pmfs.with_columns(match_id=pl.lit(i)) for i in range(1, 40)])
    s = eh.score(big, pm, "lk")
    v = eh.verdict(s, eh.consistency(big, pm), leakage_ok=True)
    names = [c["check"] for c in v.checks]
    assert names[:3] == ["1 M2 vs B0, P(1 or more) log loss",
                         "2 M2 vs B_line, P(1 or more) log loss",
                         "3 M2 vs B_R1 (at most +1.0%)"]  # fmt: skip
    assert {"4 E/O", "4 ECE of P(1 or more)", "5 consistency, largest gap", "6 leakage"} <= set(
        names)  # fmt: skip
    assert next(c for c in v.checks if c["check"] == "5 consistency, largest gap")["pass"]


def test_holdout_seasons_are_refused() -> None:
    with pytest.raises(HoldoutRefused):
        mh.assemble(None, "run", ["england"], [2024], "latest")  # type: ignore[arg-type]


def test_live_reads_shots_only_once_and_judges_checks_1_to_4(tmp_path: object) -> None:
    from pathlib import Path

    from adatta.adapters.storage import LocalStore
    from adatta.model import scorers_live as sl

    table, _ = _table()
    big, pm = _big()
    big = big.with_columns(
        q_goals_start=pl.col("q_shots_on_start") / 4, q_goals_sub=pl.col("q_shots_on_sub") / 4,
        q_assists_start=pl.col("q_shots_on_start") / 6,
        q_assists_sub=pl.col("q_shots_on_sub") / 6,
        r0_goals=pl.col("r0_shots_on") / 4, r1_goals=pl.col("r1_shots_on") / 4,
        r0_assists=pl.col("r0_shots_on") / 6, r1_assists=pl.col("r1_shots_on") / 6,
        y_goals=pl.lit(0), y_assists=pl.lit(0), y_pen=pl.lit(0), o=pl.lit(0.03),
        alpha=pl.lit(0.7), kickoff=pl.lit(T0),
    )  # fmt: skip
    store = LocalStore(Path(str(tmp_path)) / "s")
    h = fs.save(store, big, {"leakage_ok": True}, latest=False)
    store.put(f"{sl.PREFIX}/{h}/pmfs.parquet", sl._parquet(pm))
    md = sl.assemble(store, h, final=False)
    assert "not scored in an interim run" in md and "P3-e2 shots on target — live" not in md
    assert not (Path(str(tmp_path)) / "s" / sl.PREFIX / "reports" / h /
                "verdict_shots.json").exists()  # fmt: skip
    md = sl.assemble(store, h, final=True)
    assert "P3-e2 shots on target — live, FINAL live verdict" in md
    assert "P3-e2 live verdict (checks 1-4):" in md
    # the live rule reads checks 1-4 only
    v = eh.Verdict(False, [{"check": "1 a", "pass": True}, {"check": "4 b", "pass": True},
                           {"check": "5 c", "pass": False}])  # fmt: skip
    assert eh.live_passed(v)
    v.checks.append({"check": "3 d", "pass": False})
    assert not eh.live_passed(v)


def test_the_live_verdict_judges_calibration_by_d85() -> None:
    big, pm = _big()
    s = eh.score(big, pm, "lk")
    v = eh.verdict(s, eh.consistency(big, pm), leakage_ok=True, d85=True)
    names = [c["check"] for c in v.checks]
    assert "4 calibration (D85) vs B_R1: slope" in names
    # E/O and ECE are reported only: they never decide the live verdict
    assert {"r E/O", "r ECE of P(1 or more)"} <= set(names)
    assert all(c["pass"] for c in v.checks if c["check"].startswith("r "))
    assert not any(c["check"].startswith("4 E/O") for c in v.checks)
