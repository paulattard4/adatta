"""D158 part 5: the cup blend. D151's rates when no side is outside, the offsets recovered on
made-up ties, the base matrices, the tie classes, w per class and check 2, coherent markets,
and a cup tie served blended and labelled failed."""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from test_c2_projection import CONF, MANIFEST, K, World, a_fit

from adatta.db import models
from adatta.eval import baseline_cups as bc
from adatta.eval import cup_blend as ecb
from adatta.model import cup_blend as cb
from adatta.model import dixon_coles as dc
from adatta.sim import c2_serve as cs
from adatta.sim import complete, cup_serve
from adatta.sim import market_status as ms


def frame(n: int, out_h: Any = False, out_a: Any = False, depth: str = "below_2",
          seed: int = 0) -> pl.DataFrame:  # fmt: skip
    rng = np.random.default_rng(seed)
    return pl.DataFrame({
        "base": np.full(n, 0.1), "home_term": np.full(n, 0.25),
        "ha": rng.normal(0, 0.3, n), "hd": rng.normal(0, 0.3, n),
        "aa": rng.normal(0, 0.3, n), "ad": rng.normal(0, 0.3, n), "rho": np.full(n, -0.05),
        "out_h": np.broadcast_to(out_h, n), "out_a": np.broadcast_to(out_a, n),
        "depth": [depth] * n,
    })  # fmt: skip


def test_with_no_side_outside_the_rates_are_d151s() -> None:
    d = frame(50).with_columns(
        both=(pl.col("ha") - pl.col("ad") + pl.col("aa") - pl.col("hd")) / 2,
        gap=(pl.col("ha") - pl.col("ad") - pl.col("aa") + pl.col("hd")) / 2,
    )
    x = np.array([0.9, 1.1, 0.4, -0.3, 0.7, 0.2])  # offsets ignored: nobody is outside
    lam, mu = cb.rates(d, x)
    lam0, mu0 = bc.rates(d, 0.9, 1.1)
    assert lam == pytest.approx(lam0) and mu == pytest.approx(mu0)


def test_the_offsets_are_recovered_on_made_up_ties() -> None:
    n = 6000
    rng = np.random.default_rng(3)
    out_h = rng.random(n) < 0.3
    out_a = ~out_h & (rng.random(n) < 0.4)
    depth = np.where(rng.random(n) < 0.5, "below_1", "below_2")
    d = frame(n, out_h, out_a, seed=4).with_columns(depth=pl.Series(depth))
    truth = np.array([1.1, 0.9, -0.5, 0.3, -0.8, 0.5])
    lam, mu = cb.rates(d, truth)
    d = d.with_columns(hg=pl.Series(rng.poisson(lam)), ag=pl.Series(rng.poisson(mu)),
                       level=pl.lit(False), rho=pl.lit(0.0))  # fmt: skip
    x = cb.fit_params(d)
    assert x == pytest.approx(truth, abs=0.15)


def test_level_ties_cannot_stall_the_fit_at_its_start() -> None:
    """2026-12-26: a trial step drove a level tie's draw mass to 0, the likelihood went
    infinite and the fit stopped at START in every year. Floored, it is finite there and the
    offsets are recovered with ties known only to be level among them."""
    n = 6000
    rng = np.random.default_rng(7)
    out_h = rng.random(n) < 0.3
    out_a = ~out_h & (rng.random(n) < 0.4)
    d = frame(n, out_h, out_a, seed=8)
    truth = np.array([0.5, 1.0, 0.0, 0.0, -0.4, -0.7])
    lam, mu = cb.rates(d, truth)
    hg, ag = rng.poisson(lam), rng.poisson(mu)
    level = (hg == ag) & (rng.random(n) < 0.4)  # decided on penalties: only "level" is known
    d = d.with_columns(hg=pl.Series(hg), ag=pl.Series(ag), level=pl.Series(level),
                       rho=pl.lit(0.0))  # fmt: skip
    sc, lv = d.filter(~pl.col("level")), d.filter(pl.col("level"))
    far = np.array([2.0, 2.0, 3.0, 3.0, 3.0, -3.0])
    assert np.isfinite(cb._nll(far * 40, sc, lv))  # out of range, still finite
    x = cb.fit_params(d)
    assert not np.allclose(x, cb.START)
    assert x[[0, 1, 4, 5]] == pytest.approx(truth[[0, 1, 4, 5]], abs=0.15)


def test_a_base_matrix_sums_to_one_and_is_poisson_with_no_ties() -> None:
    st = {"n": 0, "lam": 1.4, "mu": 1.0, "counts": []}
    b = cb.base_at(st, 20)
    assert b.sum() == pytest.approx(1.0)
    p, _ = dc.score_matrix(1.4, 1.0, 0.0, 20)
    assert b == pytest.approx(p, abs=1e-12)
    st = {"n": 4, "lam": 1.0, "mu": 1.0, "counts": [[1, 0, 3], [30, 0, 1]]}  # 30 is clipped
    b = cb.base_at(st, 10, a=0.0)
    assert b[1, 0] == pytest.approx(0.75) and b[10, 0] == pytest.approx(0.25)


def test_tie_classes_and_the_lowest_division() -> None:
    assert cb.tie_class(True, True, None, None) == cb.OUT_BOTH
    assert cb.tie_class(True, False, None, 1) == cb.OUT_H
    assert cb.tie_class(False, True, 2, None) == cb.OUT_A
    assert cb.tie_class(False, False, 1, 2) == bc.HOME_UP
    assert cb.tie_class(False, False, 2, 1) == bc.AWAY_UP
    assert cb.tie_class(False, False, 2, 2) == bc.SAME
    assert cb.lowest((94, 95), {94: 1, 95: 2}) == (95, "below_2")
    assert cb.lowest((94,), {94: 1}) == (94, "below_1")


def test_w_per_class_and_a_class_that_fails_check_2_is_served_at_zero() -> None:
    rng = np.random.default_rng(1)
    rows = []
    for c, good in ((bc.SAME, True), (cb.OUT_H, False)):
        for _ in range(400):
            y = int(rng.integers(3))
            pm = np.full(3, 0.1)
            pm[y if good else (y + 1) % 3] = 0.8
            rows.append({"cls": c, "outcome": y, "m_obs": float(pm[y]), "b_obs": 1 / 3,
                         "pm_h": pm[0], "pm_d": pm[1], "pm_a": pm[2],
                         "pb_h": 1 / 3, "pb_d": 1 / 3, "pb_a": 1 / 3})  # fmt: skip
    res = ecb.weights(pl.DataFrame(rows))
    good, bad = res["classes"][bc.SAME], res["classes"][cb.OUT_H]
    assert good["check2_pass"] and good["served_w"] > 0.5
    assert bad["w_class"] == 0.0 and bad["served_w"] == 0.0
    assert res["classes"][cb.OUT_BOTH]["n"] == 0


def test_every_class_blend_gives_coherent_markets() -> None:
    st = {"n": 0, "lam": 1.3, "mu": 1.1, "counts": []}
    worst = ecb.coherence(dict.fromkeys(cb.CLASSES, st), cb.START, dict.fromkeys(cb.CLASSES, 0.6))
    assert worst < 1e-9


def test_a_cup_tie_is_served_blended_and_labelled_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from adatta.features import neutral

    w = World(tmp_path)
    w.refit(a_fit())
    cup = models.Competition(source_id="api_football", source_ref="999", name="Cup",
                             country="Portugal", tier="cup")  # fmt: skip
    w.s.add(cup)
    w.s.flush()
    se = models.Season(competition_id=cup.competition_id, year=2026)
    w.s.add(se)
    w.s.flush()
    m = models.Match(source_id="api_football", source_ref="9999", season_id=se.season_id,
                     home_team_id=9, away_team_id=3, kickoff_time=K, status="NS",
                     round="3rd Round")  # fmt: skip
    w.s.add(m)
    st = {"n": 0, "lam": 1.3, "mu": 1.1, "counts": []}
    w.s.add(models.ModelRun(
        model_name=cb.MODEL, component=cb.COMPONENT, status=cb.PROVISIONAL,
        created_at=K - timedelta(days=20), as_of=None, window=cb.WINDOW, git_commit="x",
        config_hash="g", lockfile_hash="x", data_snapshot_hash="r", seed=0,
        manifest={"params": dict(zip(cb.PARAMS, [1.0, 1.0, -0.6, 0.4, -0.6, 0.4], strict=True)),
                  "w": dict.fromkeys(cb.CLASSES, 0.7),
                  "stats": dict.fromkeys(cb.CLASSES, st)}))  # fmt: skip
    w.s.flush()
    country = bc.Country("Portugal", "c2", "portugal", (94, 95))
    monkeypatch.setattr(bc, "countries", lambda s: {"Portugal": country})
    monkeypatch.setattr(bc, "cups", lambda known: {999: ("Portugal", "Cup")})
    monkeypatch.setattr(bc, "tiers", lambda: {94: 1, 95: 2})
    monkeypatch.setattr(cs, "families", lambda: [dataclasses.replace(cs.C2, config=lambda: CONF)])
    monkeypatch.setattr(neutral, "load_rules", lambda: None)
    monkeypatch.setattr(neutral, "venue_roles", lambda s, ms_, lg, r, of: pl.DataFrame(
        {"match_id": [x.match_id for x in ms_], "role": ["home"] * len(ms_)}))  # fmt: skip
    rep = cup_serve.run_projection(w.s, w.store, MANIFEST, now=K - timedelta(days=3))
    assert rep.written == {"initial": 1}
    p = cb.parts(a_fit(), 9, 3, None, 94, 95)
    assert p["out_h"] and not p["out_a"]
    d = pl.DataFrame([{**p, "depth": "below_2", "cls": cb.OUT_H}])
    row = cb.provisional(w.s)
    assert row is not None
    mat, _, wt = cb.matrix(row, d, 20)
    assert wt == 0.7
    want = complete.point(mat, complete.DEFAULT)
    rows = w.rows(m.match_id)
    got = {(r.market_type, r.line, r.selection): r.probability for r in rows}
    assert got == pytest.approx(want, abs=1e-12) and cs.sums_to_one(got) < 1e-12
    assert {r.status for r in rows} == {ms.FAILED}
    again = cup_serve.run_projection(w.s, w.store, MANIFEST, now=K - timedelta(days=3))
    assert again.written == {}  # idempotent


def test_the_dev_run_never_loads_the_holdout() -> None:
    g, base = cb.gate(), bc.gate(cb.gate()["base_gate"])
    assert int(g["serve_fit_seasons_to"]) < min(int(y) for y in base["holdout_seasons"])
    assert max(int(y) for y in base["dev_seasons"]) < min(int(y) for y in base["holdout_seasons"])
    assert datetime(2027, 1, 1, tzinfo=UTC).date() == g["live"]["from"]


def test_the_cup_grid_holds_a_mismatch_within_the_tail_limit() -> None:
    """2026-12-26: a top side against a club outside the fitted divisions, about 11 goals
    expected, left 0.34% beyond a 20-goal grid; the cup grid keeps it under max_tail."""
    limit = float(bc.gate()["max_tail"])
    _, tail20 = dc.score_matrix(11.5, 0.4, -0.05, 20)
    _, tail = dc.score_matrix(11.5, 0.4, -0.05, cb.MAX_GOALS)
    assert tail20 > limit > tail
