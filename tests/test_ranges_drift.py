"""D157: ranges with drift beside the Phase 1a numbers (adatta.model.ranges_drift) and their
checks (adatta.eval.ranges_drift). Synthetic data only."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml
from test_c2 import C2L, c2_matches, config

from adatta.eval import harness
from adatta.eval import ranges as r1
from adatta.eval import ranges_drift as ev
from adatta.model import c2_live, laplace, ranges
from adatta.model import ranges_drift as rd

GATE = ev.load_gate()


def _fit() -> tuple[Any, Any, datetime, Any]:
    df, cfg = c2_matches(), config().model_copy(update={"max_goals": 12})
    as_of = harness.refit_plan(df, cfg, [2019], 7)[10][0]
    fit = c2_live.fit_as_of(df, C2L, cfg, as_of, "portugal")
    return df, cfg, as_of, fit


def test_the_lag_is_the_weighted_pairs_minimum_age() -> None:
    assert rd.lagged(np.array([2.0]), np.array([1.0])) == pytest.approx(2.0)
    assert rd.lagged(np.array([]), np.array([])) == 0.0
    rng = np.random.default_rng(1)
    a, w = rng.uniform(0, 3, 40), rng.uniform(0.1, 1, 40)
    v = w / w.sum()
    brute = float((v[:, None] * v[None, :] * np.minimum(a[:, None], a[None, :])).sum())
    assert rd.lagged(a, w) == pytest.approx(brute)
    # a year's half-life: a side's fit lags the present by well under its oldest match
    ages = np.arange(0, 3, 1 / 26)
    lag = rd.lagged(ages, 2.0**-ages)
    assert 0.2 < lag < 1.0


def test_the_walk_starts_at_the_lag_and_widens_week_by_week() -> None:
    lag = np.array([0.5, 0.5, 0.5, 0.5])
    path = rd.walk(lag, 0.3, 20000, np.random.default_rng(2))
    assert path.shape == (20000, rd.WEEKS + 1, 2, 4)
    assert np.allclose(path.mean(axis=3), 0.0)  # centred over the teams
    v0, v26 = path[:, 0].var(axis=0).mean(), path[:, -1].var(axis=0).mean()
    centred = 3 / 4  # centring four independent sides leaves 3/4 of each one's variance
    assert v0 == pytest.approx(0.09 * 0.5 * centred, rel=0.05)
    assert v26 - v0 == pytest.approx(0.09 * 26 * 7 / 365.25 * centred, rel=0.1)
    assert np.all(rd.walk(lag, 0.0, 10, np.random.default_rng(3)) == 0)


def test_weeks_count_from_the_refit_and_stop_at_the_horizon() -> None:
    at = datetime(2026, 1, 5, tzinfo=UTC)
    assert rd.week_of(at, at - timedelta(days=1)) == 0
    assert rd.week_of(at, at + timedelta(days=6)) == 0
    assert rd.week_of(at, at + timedelta(days=15)) == 2
    assert rd.week_of(at, at + timedelta(days=400)) == rd.WEEKS


def test_the_fits_own_noise_is_the_sandwich_narrower_than_the_inverse_hessian() -> None:
    df, cfg, as_of, fit = _fit()
    d = laplace.training(df, C2L, cfg, as_of)
    x = laplace.pack(fit.params)
    xs = rd.noise(x, d, np.random.default_rng(5), 40000)
    assert xs is not None
    free = np.flatnonzero(ranges.estimated(d))[:-1]  # rho is clipped
    h = laplace.hessian(x, d)
    j = laplace.hessian(x, replace(d, weight=d.weight**2)) - laplace.hessian(
        x, replace(d, weight=np.zeros_like(d.weight)))  # fmt: skip
    hi = np.linalg.inv(h[np.ix_(*[np.flatnonzero(ranges.estimated(d))] * 2)])
    want = (hi @ j[np.ix_(*[np.flatnonzero(ranges.estimated(d))] * 2)] @ hi)[:-1, :-1]
    got = np.cov(xs[:, free].T)
    assert np.allclose(np.diag(got), np.diag(want), rtol=0.05)
    assert (np.diag(want) < np.diag(hi)[:-1]).all()  # weights below 1: narrower than H^-1


def test_no_drift_is_the_fits_own_noise_alone_and_drift_only_widens() -> None:
    df, cfg, as_of, fit = _fit()
    flat = rd.spread(df, C2L, cfg, as_of, "portugal", fit, 0.0)
    wide = rd.spread(df, C2L, cfg, as_of, "portugal", fit, 0.3)
    assert flat is not None and wide is not None
    h, a = (int(t) for t in fit.team_ids[:2])
    assert np.array_equal(flat.base.xs, wide.base.xs) and not flat.path.any()
    m, _ = fit.matrix(h, a, C2L[0], 12)
    served = np.array([np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()])
    lo0, hi0 = flat.interval(h, a, C2L[0], 0, served, 12)
    lo, hi = wide.interval(h, a, C2L[0], 0, served, 12)
    far_lo, far_hi = wide.interval(h, a, C2L[0], 20, served, 12)
    assert (hi - lo > hi0 - lo0).all() and (far_hi - far_lo > hi - lo).all()
    assert (lo <= served).all() and (served <= hi).all()
    again = rd.spread(df, C2L, cfg, as_of, "portugal", fit, 0.3)
    assert again is not None and np.array_equal(wide.path, again.path)  # seeded
    alone = rd.spread(df, C2L, cfg, as_of, "portugal", fit, 0.3, curvature=False)
    assert alone is not None and np.ptp(alone.base.xs, axis=0).max() == 0.0


def test_tau_solves_seen_as_curvature_plus_drift() -> None:
    rng = np.random.default_rng(4)
    n = 400
    c, u = rng.uniform(0.5, 1.5, n), rng.uniform(5, 15, n)
    runs = pl.DataFrame({"league": rng.integers(0, 20, n), "season": rng.integers(2019, 2022, n),
                         "seen": c + 0.04 * u, "drawn_c": c, "drawn_u": u})  # fmt: skip
    t = ev.tau_of(runs, 200)
    assert t["tau"] == pytest.approx(0.2) and t["lo"] <= 0.2 <= t["hi"]
    assert ev.tau_of(runs.with_columns(seen=pl.col("drawn_c") * 0.5), 50)["tau"] == 0.0


def test_runs_from_the_fit_seasons_carry_both_parts_and_from_the_check_the_full_range() -> None:
    df = c2_matches()
    item = r1.League("c2", "eight", "portugal", C2L[0])
    g = GATE | {"draws": 40}
    pick = pl.col("season") == 2019
    fit_runs, note = ev.runs_of(item, lambda d: d.filter(pick), None, g, df=df)
    assert fit_runs.height and note["refits"] and fit_runs["drawn"].is_nan().all()
    assert (fit_runs["drawn_u"] > 0).all()
    check, _ = ev.runs_of(item, lambda d: d.filter(pick), {"men": 0.2, "women": 0.4}, g, df=df)
    assert check.height == fit_runs.height and check["drawn_c"].is_nan().all()
    # the full range's drawn is about the curvature's plus tau^2 times the drift's
    want = float(fit_runs["drawn_c"].sum()) + 0.04 * float(fit_runs["drawn_u"].sum())
    assert check["drawn"].sum() == pytest.approx(want, rel=0.25)


def test_the_gate_covers_every_served_family() -> None:
    from adatta.sim import c2_serve

    assert {f.name for f in c2_serve.families()} <= set(GATE["groups"])
    assert set(GATE["women"]) <= set(GATE["groups"].values())
    assert ev.sex("women", GATE) == "women" and ev.sex("second", GATE) == "men"


def test_a_holdout_season_in_the_gate_is_refused(tmp_path: Path) -> None:
    raw = yaml.safe_load(Path(ev.GATE_FILE).read_text())
    raw["ranges_drift_gate"]["check_seasons"] = [2024]
    p = tmp_path / "gate.yml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="dev season"):
        ev.load_gate(str(p))
