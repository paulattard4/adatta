"""P3b-9 (D100): "carded" from the provider's player statistics, the binomial-thinning
allocation of the team's cards (player means sum to E[N]), the baselines, and check 4 by
D85."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from scipy.stats import binom

from adatta.eval import player_cards as ep
from adatta.model import player_cards as mp

PMF = [0.05, 0.15, 0.3, 0.3, 0.2]  # a side's card count 0-4


def test_carded_counts_yellow_and_red_and_never_imputes() -> None:
    rows = pl.DataFrame({"match_id": [1, 1, 1, 2], "team_id": [1, 1, 1, 1],
                         "player_id": [10, 11, 12, 10],
                         "played": [True, True, False, True]})  # fmt: skip
    app = pl.DataFrame({
        "match_id": [1, 1, 2], "team_id": [1, 1, 1], "player_id": [10, 11, 10],
        "yellow": [1, None, 1], "red": [1, None, None], "minutes_provider": [90, 90, None],
    })  # fmt: skip
    y = mp.carded(rows, app).sort("match_id", "player_id")["y_card"].to_list()
    # 10: yellow + red = 2; 11: null cards with a block = 0; 12 did not play = 0;
    # match 2 has no statistics block: null, never filled
    assert y == [2, 0, 0, None]


def _table(n: int = 30) -> tuple[pl.DataFrame, pl.DataFrame]:
    out = []
    for i in range(1, n):
        for p, e, q, r1, y in ((1, 1.0, 0.25, 0.2, i % 3 == 0), (2, 0.8, 0.15, 0.18, i % 4 == 0),
                               (3, 0.3, 0.1, 0.12, i % 7 == 0)):  # fmt: skip
            out.append({"match_id": i, "team_id": 1, "player_id": p, "league_ref": "39",
                        "season": 2020, "line": "M", "u18": False, "in_squad": True,
                        "in_pool": True, "started": True, "e_lk": e, "e24_start": e,
                        "e24_bench": 0.0, "q_yellow_start": q, "q_yellow_sub": q,
                        "r0_yellow": 0.15, "r1_yellow": r1, "y_card": int(y)})  # fmt: skip
    pm = pl.DataFrame({"match_id": list(range(1, n)), "team_id": [1] * (n - 1),
                       "pmf": [PMF] * (n - 1)})  # fmt: skip
    return pl.DataFrame(out), pm


def test_thinning_splits_the_team_count() -> None:
    table, pm = _table()
    s = ep.score(table, pm, "lk")
    m3 = s.filter((pl.col("model") == "M3") & (pl.col("match_id") == 1)).sort("player_id")
    w = np.array([1.0 * 0.25, 0.8 * 0.15, 0.3 * 0.1])
    share = w / w.sum()
    en = float(np.dot(np.arange(len(PMF)), PMF))
    np.testing.assert_allclose(m3["mean"].to_numpy(), share * en, atol=1e-12)
    p0 = np.array([sum(PMF[k] * binom.pmf(0, k, sh) for k in range(len(PMF))) for sh in share])
    np.testing.assert_allclose(m3["p1"].to_numpy(), 1 - p0, atol=1e-12)
    assert ep.consistency(table, pm) < 1e-12
    b0 = s.filter((pl.col("model") == "B0") & (pl.col("match_id") == 1)).sort("player_id")
    np.testing.assert_allclose(b0["mean"].to_numpy(), w, atol=1e-12)


def test_check_4_is_d85_and_ece_only_reports() -> None:
    table, pm = _table()
    s = pl.concat([ep.score(table, pm, "lk"), ep.score(table, pm, "24")])
    v = ep.verdict(s, ep.consistency(table, pm), leakage_ok=True)
    names = [c["check"] for c in v.checks]
    assert names[:3] == ["1 M3 vs B0, P(carded) log loss", "2 M3 vs B_line, P(carded) log loss",
                         "3 M3 vs B_R1 (at most +1.0%)"]  # fmt: skip
    assert "4 calibration (D85) vs B_R1: slope" in names
    assert all(c["pass"] for c in v.checks if c["check"].startswith("r "))
    assert next(c for c in v.checks if c["check"].startswith("5"))["value"] == pytest.approx(0)


def test_d164_cards_check_3_judges_a_league_alone() -> None:
    """D164: the live read's per-league check 3 drops only a credibly worse league."""
    from adatta.model import player_cards_live as pcl

    assert pcl.load_gate()["league_rule"] == "credible_alone"
    rng = np.random.default_rng(3)
    n, frames = 4000, []
    truth = rng.uniform(0.05, 0.3, n)
    y = (rng.uniform(size=n) < truth).astype(np.int64)
    league = np.where(np.arange(n) % 2 == 0, "39", "61")
    off = {
        "M3": np.where(league == "61", 0.3, 0.0),
        "B0": np.full(n, 0.05),
        "B_line": np.full(n, 0.05),
        "B_R1": np.full(n, 0.03),
    }  # league 61's M3 is far off
    for m, o in off.items():
        p1 = np.clip(truth + o, 0.01, 0.99)
        frames.append(pl.DataFrame({
            "match_id": np.arange(n) // 20, "team_id": np.arange(n) % 2,
            "player_id": np.arange(n), "league_ref": league, "season": 2026, "line": 0.0,
            "started": True, "u18": False, "model": m, "horizon": "lk", "y": y, "p1": p1,
            "mean": p1, "log_loss": -np.where(y >= 1, np.log(p1), np.log(1 - p1)),
            "count_log_loss": -np.where(y >= 1, np.log(p1), np.log(1 - p1))}))  # fmt: skip
    s = pl.concat(frames)
    v = ep.verdict_alone(s, 0.0, True, z=pcl.z_of(0.975))
    assert v.dropped_leagues == ["61"]
    per = {c["check"]: c["pass"] for c in v.checks if c["check"].startswith("3 league")}
    assert per == {"3 league 39 vs B_R1 (credibly over +1.0%)": True,
                   "3 league 61 vs B_R1 (credibly over +1.0%)": False}  # fmt: skip
    pooled = next(c for c in v.checks if c["check"] == "3 M3 vs B_R1 (at most +1.0%)")
    assert pooled["pass"]  # judged on league 39 alone
