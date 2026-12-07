"""D110: a goal level that follows the season (docs/PHASE1B_TASKS.md section 10).

A step after the model, with no refit. For one league at one refit, G is the goals of its
matches of the last W days final by the refit's as-of and E the goals the refit's own current
rates expect for those matches. The level f has prior Gamma(K, K), so its posterior is
Gamma(K + G, K + E): one f per posterior draw (seed fixed), or its mean for a point fit.

Each score matrix m becomes m'(i, j) proportional to m(i, j) f^(i + j), then its home wins,
draws and away wins are each rescaled to the total they had: 1X2 is unchanged draw by draw,
and only goals move. Pure numpy; odds are never read (principle 1).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.special import ive

Arr = NDArray[np.float64]
SEED = 20261207


def recent(df: pl.DataFrame, league: int, as_of: datetime, days: int, lag_hours: float
           ) -> pl.DataFrame:  # fmt: skip
    """The league's matches of the last `days` days that are final by `as_of` (kickoff + lag,
    the rule every refit's training rows follow). The database may give `as_of` in another
    zone: the arithmetic is in UTC."""
    as_of = as_of.astimezone(UTC)
    return df.filter(
        (pl.col("league_id") == league)
        & (pl.col("kickoff") >= as_of - timedelta(days=days))
        & (pl.col("kickoff") <= as_of - timedelta(hours=lag_hours))
    )


def expected_total(lam: Arr, mu_: Arr, rho: Arr, kappa: Arr) -> Arr:
    """Expected goals of `serve.score_matrices`' distribution, elementwise: Poisson rates with
    the Dixon-Coles tau (which leaves the mean at lam + mu) and the draws weighted by
    exp(kappa) (D22)."""
    s = np.sqrt(lam * mu_)
    scale = np.exp(2 * s - lam - mu_)
    tau = 2 * rho * lam * mu_ * np.exp(-lam - mu_)
    draws = ive(0, 2 * s) * scale - tau  # P(level score)
    goals = 2 * s * ive(1, 2 * s) * scale - tau  # sum of total goals over the level scores
    c = np.expm1(kappa)
    return np.asarray((lam + mu_ + c * goals) / (1 + c * draws))


def level(goals: float, expected: Arr, k: float, league: int, as_of: datetime,
          point: bool) -> Arr:  # fmt: skip
    """f per posterior draw from Gamma(K + G, K + E), E that draw's own expected goals; for a
    point fit, the posterior mean. The same (league, as_of) always gives the same f."""
    e = np.asarray(expected, dtype=np.float64)
    if point:
        return np.asarray((k + goals) / (k + e))
    rng = np.random.default_rng([SEED, league, int(as_of.timestamp())])
    return np.asarray(rng.standard_gamma(k + goals, size=e.shape) / (k + e))


def adjust(m: Arr, f: Arr) -> Arr:
    """(draws, n, n) score matrices at level f (draws,), each draw's 1X2 kept."""
    n = m.shape[1]
    i, j = np.indices((n, n))
    out = m * (np.asarray(f)[:, None] ** np.arange(2 * n - 1))[:, i + j]
    for mask in (i > j, i == j, i < j):
        before, after = m[:, mask].sum(axis=1), out[:, mask].sum(axis=1)
        out[:, mask] *= (before / np.where(after > 0, after, 1.0))[:, None]
    return np.asarray(out)


def block_totals(m: Arr) -> Arr:
    """(draws, 3, 2n - 1): P(result, total goals), all `total_pmf` needs of the matrices."""
    n = m.shape[1]
    i, j = np.indices((n, n))
    out = np.zeros((m.shape[0], 3, 2 * n - 1))
    for r, mask in enumerate((i > j, i == j, i < j)):
        for t in range(2 * n - 1):
            out[:, r, t] = m[:, mask & (i + j == t)].sum(axis=1)
    return out


def total_pmf(blocks: Arr, f: Arr) -> Arr:
    """The total-goals pmf of `adjust(m, f)`, averaged over draws, from `block_totals(m)`."""
    out = blocks * (np.asarray(f)[:, None] ** np.arange(blocks.shape[2]))[:, None, :]
    after = out.sum(axis=2, keepdims=True)
    out *= blocks.sum(axis=2, keepdims=True) / np.where(after > 0, after, 1.0)
    return np.asarray(out.sum(axis=1).mean(axis=0))
