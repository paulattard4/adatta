"""Player profile rates (D91): the shown rate is the model's own prediction, the interval is
the posterior's, the data weight is Λ/(k+Λ), no hindsight, goalkeepers keep the cell's rate.
The NumPyro fit itself runs in CI (adatta.sim.player_rates fit)."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import polars as pl
import pytest
from scipy import stats
from test_rates import LEAGUES, T0, post_for, rate_table

from adatta.eval import rates as ev
from adatta.model import rates as mr
from adatta.sim import player_rates as pr

AS_OF = T0 + timedelta(weeks=30, days=3)


def world(n_draws: int = 6, log_k: float = np.log(4.0)):  # type: ignore[no-untyped-def]
    d = ev.Design(LEAGUES)
    rows = mr._frame(rate_table(), d)
    post = post_for(d, n_draws, log_k)
    rng = np.random.default_rng(1)  # draws that differ, so the mixture is a mixture
    post["log_mu"] = post["log_mu"] + rng.normal(0, 0.1, post["log_mu"].shape)
    post["log_k"] = post["log_k"] + rng.normal(0, 0.2, post["log_k"].shape)
    nxt = d.frame(pr.next_rows(mr._window(rows, AS_OF), AS_OF))
    return d, rows, post, nxt


def test_the_rate_is_the_models_prediction() -> None:
    d, rows, post, nxt = world()
    for stat in ("goals", "shots_on"):
        b = ev.block_arrays(rows, nxt, stat)
        got = pr.summarise(post, d, b, stat)
        assert got["rate"].to_numpy() == pytest.approx(ev.predict(post, d, b, stat).mean,
                                                      abs=1e-12)  # fmt: skip
        assert (got["E90"] > 0).all() and got.height == nxt.height


def test_weight_and_the_posterior_mean_of_theta() -> None:
    d, rows, post, nxt = world(n_draws=1)
    b = ev.block_arrays(rows, nxt, "shots_on")
    got = pr.summarise(post, d, b, "shots_on")
    lam = np.exp(ev.log_rates(post, d, b.used))[0]
    Lam = np.asarray(b.H @ lam)
    k = np.exp(post["log_k"][0, b.kline])
    w = Lam / (k + Lam)
    assert got["weight"].to_numpy() == pytest.approx(w, abs=1e-12)
    theta = got["rate"].to_numpy() / got["prior"].to_numpy()
    assert theta == pytest.approx(1 - w + w * b.Y / Lam, abs=1e-12)


def test_the_interval_is_the_posteriors() -> None:
    d, rows, post, nxt = world(n_draws=1)
    b = ev.block_arrays(rows, nxt, "goals")
    got = pr.summarise(post, d, b, "goals")
    lam_cell = np.exp(ev.log_rates(post, d, b.used))[0]
    lam = lam_cell[np.searchsorted(b.used, b.cell)]
    Lam = np.asarray(b.H @ lam_cell)
    k = np.exp(post["log_k"][0, b.kline])
    g = stats.gamma(k + b.Y, scale=lam / (k + Lam))
    assert got["rate_lo"].to_numpy() == pytest.approx(g.ppf(0.05), rel=1e-9)
    assert got["rate_hi"].to_numpy() == pytest.approx(g.ppf(0.95), rel=1e-9)
    p = stats.gamma(k, scale=lam / k)
    assert got["prior_hi"].to_numpy() == pytest.approx(p.ppf(0.95), rel=1e-9)
    # a mixture over draws: against a large sample
    d, rows, post, nxt = world(n_draws=6)
    b = ev.block_arrays(rows, nxt, "goals")
    one = pr.summarise(post, d, b, "goals").row(0, named=True)
    lam_cell = np.exp(ev.log_rates(post, d, b.used))
    lam0 = lam_cell[:, np.searchsorted(b.used, b.cell[0])]
    Lam0 = lam_cell @ b.H[0].toarray()[0]
    k0 = np.exp(post["log_k"][:, b.kline[0]])
    rng = np.random.default_rng(0)
    x = np.concatenate([lam0[i] * rng.gamma(k0[i] + b.Y[0], 1 / (k0[i] + Lam0[i]), 200_000)
                        for i in range(6)])  # fmt: skip
    assert one["rate_lo"] == pytest.approx(np.quantile(x, 0.05), rel=0.01)
    assert one["rate_hi"] == pytest.approx(np.quantile(x, 0.95), rel=0.01)


def test_no_hindsight() -> None:
    d, rows, post, nxt = world()
    late = rows.with_columns(
        y_goals=pl.when(pl.col("final_at") > AS_OF).then(9).otherwise(pl.col("y_goals"))
    )
    nxt2 = d.frame(pr.next_rows(mr._window(late, AS_OF), AS_OF))
    a = pr.summarise(post, d, ev.block_arrays(rows, nxt, "goals"), "goals")
    b = pr.summarise(post, d, ev.block_arrays(late, nxt2, "goals"), "goals")
    assert rows.filter(pl.col("final_at") > AS_OF).height > 0
    assert a.equals(b)


def test_goalkeepers_keep_the_cells_rate() -> None:
    d, rows, post, nxt = world()
    b = ev.block_arrays(rows, nxt, "goals")
    gk = ev.Block(**{**b.__dict__, "kline": np.full_like(b.kline, ev.FIXED_LINE)})
    got = pr.summarise(post, d, gk, "goals")
    assert (got["weight"] == 0).all() and got["fixed"].all()
    assert got["rate"].to_numpy() == pytest.approx(got["prior"].to_numpy(), abs=1e-15)
    assert (got["rate_lo"] <= got["rate"]).all() and (got["rate"] <= got["rate_hi"]).all()
