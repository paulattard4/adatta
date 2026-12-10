"""D125: Laplace draws around Phase 1a's point fits (adatta.model.laplace) and their dev check
(adatta.eval.c2_laplace)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from test_c2 import C2L, c2_matches, config

from adatta.eval import c2_laplace, harness, metrics
from adatta.model import c2_live, laplace
from adatta.model import dixon_coles as dc


def _week(n: int = 0) -> tuple[pl.DataFrame, harness.EvalConfig, datetime]:
    df, cfg = c2_matches(), config().model_copy(update={"max_goals": 12})
    plan = harness.refit_plan(df, cfg, [2019], 7)
    return df, cfg, plan[n][0]


def test_the_training_rows_are_fit_as_ofs() -> None:
    df, cfg, as_of = _week(5)
    fit = c2_live.fit_as_of(df, C2L, cfg, as_of, "portugal")
    d = laplace.training(df, C2L, cfg, as_of)
    again, x = dc.fit(d)
    assert np.allclose(laplace.pack(fit.params), x, atol=1e-9)
    assert len(d.home) == fit.n_train
    # at the optimum the gradient is ~0, and the Hessian is symmetric and positive definite
    h = laplace.hessian(x, d)
    assert np.allclose(h, h.T) and np.linalg.eigvalsh(h).min() > 0


def test_draws_are_reproducible_centred_and_scaled() -> None:
    x = np.array([0.2, -0.1, 0.05])
    h = np.diag([400.0, 100.0, 2500.0])
    a, ja = laplace.draws(x, h, np.random.default_rng(1), n=20000)
    b, _ = laplace.draws(x, h, np.random.default_rng(1), n=20000)
    assert np.array_equal(a, b) and ja == 0.0
    assert np.allclose(a.mean(axis=0), x, atol=3e-3)
    assert np.allclose(a.var(axis=0), laplace.SCALE / np.diag(h), rtol=0.05)
    assert np.abs(a[:, -1]).max() <= dc.RHO_BOUND
    _, jitter = laplace.draws(x, np.diag([400.0, 0.0, 1.0]), np.random.default_rng(1), n=5)
    assert jitter > 0  # a singular Hessian is made positive definite and reported
    with pytest.raises(ValueError):
        laplace.draws(x, np.diag([1.0, -5.0, 1.0]), np.random.default_rng(1), n=5)


def test_the_served_matrix_keeps_the_point_fits_1x2_and_moves_the_goals() -> None:
    df, cfg, as_of = _week(10)
    lap = laplace.laplace(df, C2L, cfg, as_of, "portugal")
    same = laplace.laplace(df, C2L, cfg, as_of, "portugal")
    assert np.array_equal(lap.xs, same.xs)  # the same refit gets the same draws
    teams = [int(t) for t in lap.fit.team_ids[:4]]
    for home, away in ((teams[0], teams[1]), (teams[2], -12345)):  # -12345: no history
        point, _ = lap.fit.matrix(home, away, C2L[0], cfg.max_goals)
        m = lap.matrix(home, away, C2L[0], cfg.max_goals)
        assert m.sum() == pytest.approx(1.0)
        a, b = metrics.markets(m), metrics.markets(point)
        assert np.allclose(a["1X2"], b["1X2"], atol=1e-12)
        assert not np.allclose(a["OU2.5"], b["OU2.5"], atol=1e-6)  # the goals do move


def test_keep_1x2_rescales_each_result_block() -> None:
    rng = np.random.default_rng(0)
    m, point = rng.random((5, 5)), rng.random((5, 5))
    m, point = m / m.sum(), point / point.sum()
    out = laplace.keep_1x2(m, point)
    i, j = np.indices(m.shape)
    for mask in (i > j, i == j, i < j):
        assert out[mask].sum() == pytest.approx(point[mask].sum())
        assert np.allclose(out[mask] / out[mask].sum(), m[mask] / m[mask].sum())


def test_the_draws_ignore_scores_not_final_by_the_as_of() -> None:
    df, cfg, as_of = _week(8)
    lap = laplace.laplace(df, C2L, cfg, as_of, "portugal")
    assert not c2_laplace.leaks(lap, df, "portugal", C2L)
    early = df.with_columns(  # a score final by the as-of does move them
        hg=pl.when(pl.col("kickoff") < as_of - timedelta(days=30))
        .then(pl.col("hg") + 3).otherwise(pl.col("hg"))
    )  # fmt: skip
    moved = laplace.laplace(early, C2L, cfg, as_of, "portugal")
    assert not np.array_equal(lap.xs, moved.xs)


def test_judge_applies_route_2t_the_league_limit_and_d85() -> None:
    rng = np.random.default_rng(3)
    n = 400
    hg, ag = rng.poisson(1.5, n), rng.poisson(1.2, n)
    p_over, p_btts = rng.uniform(0.35, 0.7, n), rng.uniform(0.35, 0.7, n)
    rows = []
    for k in range(n):
        for model, shift in (("point", 0.0), ("laplace", -0.002)):
            rows.append({"match_id": k, "league_id": 94 if k % 2 else 88, "season": 2022,
                         "model": model, "hg": int(hg[k]), "ag": int(ag[k]),
                         "p_home": 0.45, "p_draw": 0.27, "p_over": float(p_over[k]),
                         "p_btts": float(p_btts[k]), "1X2:log_loss": 1.0, "1X2:rps": 0.2,
                         "OU2.5:log_loss": 0.69 + shift + 0.001 * rng.standard_normal(),
                         "BTTS:log_loss": 0.69, "total:crps": 0.9 + shift})  # fmt: skip
    v = c2_laplace.judge(pl.DataFrame(rows))
    got = {c["check"]: c["pass"] for c in v["checks"]}
    assert got["1 OU2.5:log_loss"] and got["1 total:crps"] and got["1 1X2 identical"]
    assert got["2 league 94 OU2.5:log_loss"] and "3 D85 over" in got
    worse = pl.DataFrame(rows).with_columns(
        pl.when(pl.col("model") == "laplace").then(pl.col("total:crps") + 0.01)
        .otherwise(pl.col("total:crps")).alias("total:crps")
    )  # fmt: skip
    bad = {c["check"]: c["pass"] for c in c2_laplace.judge(worse)["checks"]}
    assert not bad["1 total:crps"]
    moved = pl.DataFrame(rows).with_columns(
        pl.when(pl.col("model") == "laplace").then(pl.col("p_home") + 1e-6)
        .otherwise(pl.col("p_home")).alias("p_home")
    )  # fmt: skip
    assert not {c["check"]: c["pass"] for c in c2_laplace.judge(moved)["checks"]}["1 1X2 identical"]


def test_dev_refuses_holdout_seasons_and_mondays(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        next(c2_laplace.steps("portugal", C2L, c2_matches(), [2024]))
    with pytest.raises(SystemExit, match="Monday"):
        c2_laplace.dev(tmp_path, now=datetime(2026, 12, 14, tzinfo=UTC))
