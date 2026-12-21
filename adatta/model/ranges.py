"""D153: a 90% range beside the 1X2 numbers of the Phase 1a leagues (docs/PHASE1B_TASKS.md section
11, "Ranges for the leagues that show a single number").

D125's draws (`adatta.model.laplace`) around a point refit, at a width fitted on dev in place of its
half. The refit and its probabilities are never changed: the draws only say how far each number
could be off. A parameter the refit did not estimate (a `no_home` league's home term, a league with
no match in the window) is held at its value. Where the Hessian is not positive definite, or a side
has too little history, there is no range (principle 8). Odds are never read (principle 1).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.stats import poisson

from adatta.eval import harness
from adatta.model import c2_live, laplace
from adatta.model import dixon_coles as dc

Arr = NDArray[np.float64]


def fit_as_of(df: pl.DataFrame, leagues: list[int], cfg: harness.EvalConfig, as_of: datetime,
              bundle: str, conf: Any) -> c2_live.Fit:  # fmt: skip
    """The family's own served refit: `c2_live.fit_as_of`, or wave B's where a league has no
    home term."""
    from adatta.model import p6b_live

    if any(lg in getattr(conf, "no_home", ()) for lg in leagues):
        return p6b_live.fit_as_of(df, leagues, cfg, as_of, bundle, conf)
    return c2_live.fit_as_of(df, leagues, cfg, as_of, bundle)


def estimated(d: dc.MatchData, no_home: Sequence[int] = ()) -> NDArray[np.bool_]:
    """Which parameters the refit estimated: not a `no_home` league's home term, nor the level
    and home term of a league with no match in the window."""
    lay = dc._layout(d.n_teams, d.n_leagues)
    free = np.ones(lay["rho"].stop, dtype=bool)
    seen = np.isin(np.arange(d.n_leagues), d.league)
    free[lay["home_league"]] = seen & ~np.isin(np.arange(d.n_leagues), list(no_home))
    free[lay["mu_league"]] = seen[1:]
    return free


@dataclass(frozen=True)
class Spread:
    """One refit's draws. `rates` and `chances` are per draw."""

    fit: c2_live.Fit
    xs: Arr  # (draws, parameters)

    def rates(self, home: int, away: int, league: int) -> tuple[Arr, Arr]:
        """The two sides' goal rates in each draw. Both must have played in the window."""
        lay = dc._layout(len(self.fit.team_ids), len(self.fit.leagues))
        ix = {int(t): i for i, t in enumerate(self.fit.team_ids)}
        h, a, lg = ix[home], ix[away], self.fit.leagues.index(league)
        base = self.xs[:, lay["mu"].start].copy()
        if lg:
            base += self.xs[:, lay["mu_league"].start + lg - 1]
        att, dfn = self.xs[:, lay["attack"]], self.xs[:, lay["defence"]]
        lam = np.exp(base + self.xs[:, lay["home_league"].start + lg] + att[:, h] - dfn[:, a])
        return lam, np.exp(base + att[:, a] - dfn[:, h])

    def chances(self, home: int, away: int, league: int, max_goals: int) -> Arr:
        """(draws, 3): home win, draw, away win."""
        lam, mu = self.rates(home, away, league)
        return one_x_two(lam, mu, self.xs[:, -1], max_goals)

    def interval(self, home: int, away: int, league: int, point: Arr, max_goals: int,
                 at: tuple[float, float] = (0.05, 0.95)) -> tuple[Arr, Arr]:  # fmt: skip
        """The range of each 1X2 number, widened to hold the number itself."""
        lo, hi = np.quantile(self.chances(home, away, league, max_goals), at, axis=0)
        return np.minimum(lo, point), np.maximum(hi, point)


def one_x_two(lam: Arr, mu: Arr, rho: Arr, max_goals: int) -> Arr:
    """Dixon-Coles 1X2 for each row of rates, as `dixon_coles.score_matrix` gives it."""
    k = np.arange(max_goals + 1)
    ph = np.asarray(poisson.pmf(k[None, :], lam[:, None]), dtype=np.float64)
    pa = np.asarray(poisson.pmf(k[None, :], mu[:, None]), dtype=np.float64)
    m = ph[:, :, None] * pa[:, None, :]
    m[:, 0, 0] *= 1 - lam * mu * rho
    m[:, 0, 1] *= 1 + lam * rho
    m[:, 1, 0] *= 1 + mu * rho
    m[:, 1, 1] *= 1 - rho
    m = np.maximum(m, 0.0)
    m /= m.sum(axis=(1, 2), keepdims=True)
    home, draw = np.tril(m, -1).sum(axis=(1, 2)), np.trace(m, axis1=1, axis2=2)
    return np.stack([home, draw, 1 - home - draw], axis=1)


def draws(x: Arr, d: dc.MatchData, rng: np.random.Generator, scale: float, n: int,
          no_home: Sequence[int] = ()) -> Arr | None:  # fmt: skip
    """(n, len(x)) draws at `scale` times the inverse Hessian over the estimated parameters;
    None when it is not positive definite."""
    free = np.flatnonzero(estimated(d, no_home))
    try:
        chol = np.linalg.cholesky(laplace.hessian(x, d)[np.ix_(free, free)])
    except np.linalg.LinAlgError:
        return None
    z = rng.standard_normal((n, len(free)))
    xs = np.repeat(x[None, :], n, axis=0)
    xs[:, free] += np.sqrt(scale) * np.linalg.solve(chol.T, z.T).T
    xs[:, -1] = np.clip(xs[:, -1], -dc.RHO_BOUND, dc.RHO_BOUND)
    return xs


def spread(df: pl.DataFrame, leagues: list[int], cfg: harness.EvalConfig, as_of: datetime,
           bundle: str, fit: c2_live.Fit, scale: float, n: int = laplace.DRAWS,
           no_home: Sequence[int] = ()) -> Spread | None:  # fmt: skip
    """The refit's draws from its own training rows (`no_home`: provider league ids)."""
    d = laplace.training(df, leagues, cfg, as_of)
    held = [i for i, lg in enumerate(leagues) if lg in no_home]
    xs = draws(laplace.pack(fit.params), d, laplace.rng_for(bundle, as_of), scale, n, held)
    return None if xs is None else Spread(fit, xs)
