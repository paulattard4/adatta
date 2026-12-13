"""D123 A with the model: the walk's build is P's exactly when the walk is off, the walk
adds only its own priors, `mu_league` is the as-of month's level, and the backtest fitter
runs it. Needs PyMC (model group, Linux / Docker, D13); skipped elsewhere."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest

pytest.importorskip("pymc")

from test_backtest import LEAGUES, matches  # noqa: E402

from adatta.eval import harness  # noqa: E402
from adatta.model import backtest as bt  # noqa: E402
from adatta.model import goal_walk as gw  # noqa: E402
from adatta.model import team_strength as ts  # noqa: E402


def _fd() -> ts.FitData:
    df = matches()
    rng = np.random.default_rng(5)
    df = df.with_columns(xg_home=pl.Series(rng.gamma(4, 0.35, df.height)),
                         xg_away=pl.Series(rng.gamma(4, 0.3, df.height)))  # fmt: skip
    return ts.prepare(df, LEAGUES, datetime(2019, 3, 4, tzinfo=UTC), 1095, 3.0)


def _point(model: object, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    ip = model.initial_point()  # type: ignore[attr-defined]
    return {k: np.asarray(v + rng.normal(0, 0.1, np.shape(v))) for k, v in ip.items()}


def test_without_the_walk_it_is_p() -> None:
    fd = _fd()
    p = ts.build(fd, structure="strength_open", xg=True)
    w = gw.build(fd, walk=False)
    assert {v.name for v in w.free_RVs} == {v.name for v in p.free_RVs}
    for seed in (1, 2):
        pt_ = _point(p, seed)
        assert w.compile_logp()(pt_) == pytest.approx(p.compile_logp()(pt_), rel=1e-12)


def test_the_walk_adds_only_its_priors_and_mu_league_is_the_last_month() -> None:
    fd = _fd()
    _, n_months = gw.month_index(fd)
    p = ts.build(fd, structure="strength_open", xg=True)
    w = gw.build(fd)
    names = {v.name for v in w.free_RVs}
    assert names == {v.name for v in p.free_RVs} - {"mu_league"} | {
        "mu_league_start",
        "sigma_level",
        "level_z",
    }
    pt_w = _point(w, 3)
    pt_w["level_z"] = np.zeros((len(fd.leagues), n_months - 1))
    pt_p = {k: v for k, v in pt_w.items()
            if not k.startswith(("mu_league_start", "sigma_level", "level_z"))}  # fmt: skip
    pt_p["mu_league"] = pt_w["mu_league_start"]
    extra = w.compile_logp(vars=[w["sigma_level"], w["level_z"]])(pt_w)
    assert w.compile_logp()(pt_w) == pytest.approx(p.compile_logp()(pt_p) + extra, rel=1e-10)
    # with steps, mu_league is the start plus every step to the as-of's month
    pt_w["level_z"] = np.random.default_rng(4).normal(size=(len(fd.leagues), n_months - 1))
    out = w.replace_rvs_by_values([w["mu_league"]])[0]
    got = w.compile_fn(out, inputs=w.value_vars, on_unused_input="ignore")(pt_w)
    sigma = np.exp(pt_w["sigma_level_log__"])
    want = pt_w["mu_league_start"] + (sigma[:, None] * pt_w["level_z"]).sum(axis=1)
    assert np.allclose(got, want)


def test_the_backtest_fitter_runs_the_walk() -> None:
    cfg = harness.load_config()
    spec = replace(bt.production_spec(cfg), goal_walk=True, draws=60, chains=2)
    draws, diag = bt.nuts_fitter(spec)(_fd(), 7)
    assert draws["mu_league"].shape == (len(LEAGUES), 120)  # 2 chains x 60
    assert {"ident_corr_max", "sigma_level_max", "rhat_max"} <= set(diag)
    assert 0 <= diag["ident_corr_max"] <= 1
