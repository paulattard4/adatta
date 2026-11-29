"""P3b-4 (D77): corners as a total and a territory split. The joint's margins, the split's
negative link, game state mixed over P's score matrix, the scores, climatology, the
training window, the fallback and the gate's variant choice. No PyMC (the model:
tests/test_corners_model.py)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
import pytest
from scipy.stats import nbinom

from adatta.eval import corners as ek
from adatta.features import corners as fk
from adatta.model import corners as mk

K0 = datetime(2019, 8, 5, 15, tzinfo=UTC)


def _post(nd: int = 50, gamma: float | None = None) -> dict[str, Any]:
    p: dict[str, Any] = {"c_league": np.full((1, nd), np.log(9.7)),
                         "c_ls": np.full((1, nd), np.log(9.7)), "s_league": np.full((1, nd), 0.18),
                         "phi": np.full(nd, 30.0), "omega": np.full(nd, 20.0)}  # fmt: skip
    if gamma is not None:
        p["gamma"] = np.full(nd, gamma)
    return p


def test_the_joint_has_the_nb_total_and_a_negative_link() -> None:
    post = _post()
    j = mk.match_joint(np.full(50, np.log(9.7)), np.full(50, 0.18), post)
    tot = j.sum(axis=1)
    assert np.allclose(tot, nbinom.pmf(np.arange(41), 30.0, 30.0 / 39.7), atol=1e-9)
    t, h = np.indices(j.shape)
    a = t - h
    eh, ea = (j * h).sum(), (j * np.where(h <= t, a, 0)).sum()
    cov = (j * h * np.where(h <= t, a, 0)).sum() - eh * ea
    assert cov < 0  # territory: one side's corners at the other's expense
    assert eh / (eh + ea) == pytest.approx(1 / (1 + np.exp(-0.18)), abs=1e-3)
    s = mk.score(j, 6, 4)
    assert s["p_h"] + s["p_d"] + s["p_a"] == pytest.approx(1.0)
    assert s["p_over_8.5"] > s["p_over_9.5"] > s["p_over_10.5"] and s["tail"] < 1e-6


def test_game_state_mixes_over_ps_margin() -> None:
    lm, lp = np.full(50, np.log(9.7)), np.full(50, 0.18)
    m = np.zeros((11, 11))
    m[3, 0], m[0, 0] = 0.7, 0.3  # home 3-0 (clipped to +2) or 0-0
    w = mk.margin_dist(list(m.ravel()))
    assert w.tolist() == pytest.approx([0, 0, 0.3, 0, 0.7])
    leading = mk.match_joint(lm, lp, _post(gamma=-0.2), w)
    level = mk.match_joint(lm, lp, _post(gamma=-0.2), mk.margin_dist([1.0] + [0.0] * 120))
    t, h = np.indices(leading.shape)
    assert (leading * h).sum() < (level * h).sum()  # a leading home side takes fewer
    assert np.allclose(leading.sum(axis=1), level.sum(axis=1))  # the total is unchanged


def _table(n: int = 120) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    rows = [
        {
            "match_id": i,
            "league_id": 39,
            "season": 2019 if i < 80 else 2020,
            "kickoff": K0 + timedelta(days=7 * i),
            "bundle": "england",
            "home": 1 + i % 4,
            "away": 1 + (i + 1) % 4,
            "ch": int(rng.poisson(5.3)),
            "ca": int(rng.poisson(4.4)),
            "hg": int(rng.poisson(1.4)),
            "ag": int(rng.poisson(1.1)),
        }
        for i in range(n)
    ]
    return pl.DataFrame(rows).cast(fk.SCHEMA).select(list(fk.SCHEMA))


def test_training_is_final_by_the_as_of_within_the_window() -> None:
    t = _table()
    plans = mk.plan(t, "england", 2020)
    assert plans
    for as_of, tgt, train in plans:
        assert (train["kickoff"] + mk.LAG <= as_of).all()
        assert (train["kickoff"] > as_of - timedelta(days=mk.WINDOW_DAYS)).all()
        assert (tgt["kickoff"] >= as_of).all()
    with pytest.raises(ValueError):
        mk.run_part(t, None, [39], "england", 2024, None)  # holdout refused


def test_climatology_and_its_joint() -> None:
    c = mk.climatology(_table())
    pt, share = c[39]
    assert pt.sum() == pytest.approx(1.0) and 0.4 < share < 0.7
    j = mk.clim_joint(pt, share)
    assert j.sum() == pytest.approx(1.0) and np.allclose(j.sum(axis=1), pt)


def _pred(gain: dict[str, float], n: int = 400) -> tuple[pl.DataFrame, list[dict[str, Any]]]:
    rng = np.random.default_rng(4)
    rows, diags = [], []
    asof = datetime(2020, 1, 6, tzinfo=UTC)
    for i in range(n):
        ch, ca = int(rng.poisson(5)), int(rng.poisson(4))
        base = float(rng.uniform(1.0, 2.0))
        for model in ("B_clim", *ek.VARIANTS):
            g = gain.get(model, 0.0)
            p = float(rng.uniform(0.3, 0.7))
            rows.append({"match_id": i, "league_id": 39 if i % 2 else 140, "as_of": asof,
                         "model": model, "ch": ch, "ca": ca, "rps_total": base * (1 - g),
                         "logs_total": 2.0, "ll_over_9.5": 0.69 * (1 - g), "ll_1x2": 1.0,
                         "ll_team_4.5": 0.6, "tail": 0.0,
                         **{f"p_over_{x}": p for x in ek.LINES}})  # fmt: skip
    for v in ek.VARIANTS:
        diags.append(
            {
                "variant": v,
                "as_of": asof.isoformat(),
                "ok": True,
                "phi": 30.0,
                "omega": 20.0,
                "ppc": {"disp_total": {"q": 0.5}, "corr": {"q": 0.5}},
            }
        )
    return pl.DataFrame(rows), diags


def test_the_variant_steps_and_the_fallback() -> None:
    pred, diags = _pred({"K0": 0.02, "K1": 0.04, "K2": 0.06})
    g = ek.gate(pred, diags)
    assert g["chosen"] == "K2" and g["c3"]["passes"]
    pred, diags = _pred({"K0": 0.02, "K1": 0.04, "K2": 0.04})
    assert ek.gate(pred, diags)["chosen"] == "K1"
    pred, diags = _pred({"K0": 0.02, "K1": 0.04, "K2": 0.06})
    diags = [{**g, "ok": g["variant"] != "K2"} for g in diags]
    eff = ek.effective(pred, diags, "K2")
    k1 = pred.filter(pl.col("model") == "K1")
    assert sorted(eff["rps_total"].to_list()) == sorted(k1["rps_total"].to_list())
    assert mk.parse_only("K2@2020-01-06T00:00:00+00:00") == {"2020-01-06T00:00:00+00:00": {"K2"}}
