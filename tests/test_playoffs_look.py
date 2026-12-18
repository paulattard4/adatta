"""D129's play-off look with D141's check: the judge's arithmetic, its gate file, and that it
can't be read before it opens."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from adatta.eval import playoffs_look as pl_look

ROOT = Path(__file__).resolve().parents[1]
T0 = datetime(2027, 5, 1, tzinfo=UTC)


def _frame(n: int, seed: int, shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
           group: str = "baseline") -> pl.DataFrame:  # fmt: skip
    """n play-off-like matches whose outcomes come from the forecasts plus `shift`."""
    rng = np.random.default_rng(seed)
    ph = np.clip(0.42 + rng.normal(0, 0.08, n), 0.15, 0.7)
    pd = np.clip(0.29 + rng.normal(0, 0.03, n), 0.2, 0.36)
    p = np.c_[ph, pd, 1 - ph - pd]
    q = np.clip(p + np.array(shift), 0.01, None)
    q /= q.sum(axis=1, keepdims=True)
    y = (rng.random(n)[:, None] > q.cumsum(axis=1)).sum(axis=1)
    return pl.DataFrame({
        "match_id": np.arange(n), "group": [group] * n, "season": [2026] * n,
        "round": ["Play-offs - Final"] * n, "home": np.arange(n), "away": np.arange(n) + 1000,
        "kickoff": [T0 + timedelta(days=int(i)) for i in range(n)],
        "hg": (y == 0).astype(int), "ag": (y == 2).astype(int),
        "p_home": p[:, 0], "p_draw": p[:, 1], "p_away": p[:, 2],
    })  # fmt: skip


def test_constants_match_the_gate_file() -> None:
    g = yaml.safe_load((ROOT / "config/playoffs_live_gate.yml").read_text())["playoffs_live_gate"]
    assert tuple(g["seasons"]) == pl_look.SEASONS and g["milestone"] == pl_look.MILESTONE
    assert tuple(g["groups"]) == pl_look.GROUPS and g["pooled"] is True
    assert (g["ece_bins"], g["floor_quantile"], g["n_sims"], g["seed"]) == (
        pl_look.ECE_BINS, pl_look.FLOOR_QUANTILE, pl_look.N_SIMS, pl_look.SEED)  # fmt: skip
    assert g["floor_quantile"] == pytest.approx(1 - 0.05 / 3, abs=1e-5)
    d = g["dev_reference"]
    assert d["run"] == pl_look.DEV_RUN and tuple(d["seasons"]) == pl_look.DEV_SEASONS
    assert d["gating"] is False
    assert datetime.fromisoformat(g["opens_after"]).replace(tzinfo=UTC) == pl_look.OPENS_AFTER
    assert "ece_max" not in g  # D141: the 0.06 a perfect forecast can't meet is gone


def test_a_calibrated_forecast_passes_where_the_old_bar_failed_it() -> None:
    live = _frame(130, seed=3)
    v = pl_look.verdict(live, None)
    assert v["passed"] and v["pooled"]["n"] == 130
    eces = [v["pooled"][o]["ece"] for o in pl_look.OUTCOMES]
    assert max(eces) > 0.06  # D129's registered 0.06 would have withdrawn it


def test_a_gross_miscalibration_fails() -> None:
    v = pl_look.verdict(_frame(400, seed=4, shift=(-0.15, -0.05, 0.20)), None)
    assert not v["passed"] and not v["pooled"]["away"]["pass"]
    assert v["pooled"]["away"]["observed"] > v["pooled"]["away"]["forecast"] + 0.1


def test_groups_and_the_dev_reference_are_reported_never_gating() -> None:
    live = pl.concat([_frame(30, seed=5, group="bundles"),
                      _frame(100, seed=6).with_columns(pl.col("match_id") + 1000)])  # fmt: skip
    bad_dev = _frame(300, seed=7, shift=(-0.15, -0.05, 0.20)).drop("group")
    v = pl_look.verdict(live, bad_dev, left_out=2)
    assert v["passed"] and not v["dev_reference"]["pass"]  # the dev reference can't gate
    assert v["groups"]["bundles"]["n"] == 30 and v["groups"]["baseline"]["n"] == 100
    assert v["left_out"] == 2
    md = pl_look.markdown(v)
    assert "PASS" in md and "never gating" in md


def test_second_legs_are_the_later_meeting_of_two_sides_in_a_round() -> None:
    df = pl.DataFrame({
        "season": [2026] * 3, "round": ["Semi-finals"] * 3, "home": [1, 2, 5], "away": [2, 1, 6],
        "kickoff": [T0, T0 + timedelta(days=4), T0], "hg": [1, 0, 2], "ag": [1, 0, 0],
        "p_home": [0.4] * 3, "p_draw": [0.3] * 3, "p_away": [0.3] * 3,
    })  # fmt: skip
    assert pl_look.legs(df)["leg"].to_list() == [1, 2, 0]
    s = pl_look.second_legs(df)
    assert s["n"] == 1 and s["draw_observed"] == 1.0 and s["draw_forecast"] == pytest.approx(0.3)


def test_scores_against_the_base_rates() -> None:
    s = pl_look.scores(_frame(200, seed=8))
    assert all(np.isfinite(x) and x > 0 for x in s.values())
    # a forecast that is the base rates itself scores the same as them
    df = _frame(200, seed=8)
    y = pl_look.outcome(df)
    base = np.bincount(y, minlength=3) / len(y)
    same = pl_look.scores(df.with_columns(p_home=pl.lit(base[0]), p_draw=pl.lit(base[1]),
                                          p_away=pl.lit(base[2])))  # fmt: skip
    assert same["log_loss"] == pytest.approx(same["log_loss_base"])
    assert same["rps"] == pytest.approx(same["rps_base"])


def test_the_look_refuses_before_it_opens() -> None:
    with pytest.raises(SystemExit, match="opens after 2027-07-01"):
        pl_look.main(["run"], now=datetime(2026, 12, 18, tzinfo=UTC))
    with pytest.raises(SystemExit):
        pl_look.main(["run"], now=pl_look.OPENS_AFTER)
