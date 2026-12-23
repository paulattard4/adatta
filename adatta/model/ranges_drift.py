"""D157: ranges beside the 1X2 numbers of the Phase 1a leagues, a second form (docs/PHASE1B_TASKS.md
section 11, "Ranges, a second form").

Two sources of spread around each point refit, the refit itself never changed:
- the fit's own noise: the sandwich H^-1 J H^-1 at the optimum (H the penalised weighted
  objective's Hessian, J the likelihood's with each match's weight squared). For a fit whose
  weights fall with age, H^-1 alone overstates that noise (about twice, D153's made-up scores at
  no drift); the down-weighting is there for drift, which the second part carries. Corrected
  before any score (2026-12-23); the draft said the inverse Hessian at width 1;
- drift: each side's attack and defence wander as a random walk with yearly sd `tau`. A refit is
  roughly a weighted average of a side's past (each match's weight halves in `half_life` days), so
  it lags the present by a spread worked out from those weights; from the refit to the kickoff the
  walk goes on, week by week, so a match further off gets a wider range.

The drift is centred over the teams in each draw: a shift common to every side is the goal level
(D110, D154), not strength. Odds are never read (principle 1); no history, no range (principle 8).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import replace as _replace
from datetime import datetime, timedelta

import numpy as np
import polars as pl
from numpy.typing import NDArray

from adatta.eval import harness
from adatta.model import c2_live, laplace, ranges
from adatta.model import dixon_coles as dc

Arr = NDArray[np.float64]
WEEKS = 26  # the walk's horizon from the refit; a match further off gets this week's spread
WEEK = timedelta(days=7)


def lagged(ages: Arr, weights: Arr) -> float:
    """Var(now - weighted average of the past) for a unit random walk, in years: the sum over
    pairs of matches of w_i w_j min(a_i, a_j), the weights normalised (ages in years)."""
    if not len(ages):
        return 0.0
    order = np.argsort(ages)
    a, w = ages[order], weights[order] / weights.sum()
    later = np.cumsum(w[::-1])[::-1] - w  # weight of the matches older than each
    return float(np.sum(a * (w**2 + 2 * w * later)))


def lags(d: dc.MatchData, half_life: float) -> Arr:
    """Each side's lag (years) from its own training matches."""
    ages = -np.log2(d.weight) * half_life / 365
    out = np.zeros(d.n_teams)
    for t in range(d.n_teams):
        at = (d.home == t) | (d.away == t)
        out[t] = lagged(ages[at], d.weight[at])
    return out


def walk(lag: Arr, tau: float, n: int, rng: np.random.Generator, weeks: int = WEEKS) -> Arr:
    """(n, weeks + 1, 2, teams): attack and defence drift at each week after the refit, centred
    over the teams in each draw."""
    k = len(lag)
    start = rng.standard_normal((n, 1, 2, k)) * tau * np.sqrt(lag)[None, None, None, :]
    steps = rng.standard_normal((n, weeks, 2, k)) * tau * np.sqrt(7 / 365.25)
    path = np.concatenate([start, start + np.cumsum(steps, axis=1)], axis=1)
    out: Arr = path - path.mean(axis=3, keepdims=True)
    return out


def week_of(as_of: datetime, kickoff: datetime, weeks: int = WEEKS) -> int:
    return int(min(max((kickoff - as_of) // WEEK, 0), weeks))


@dataclass(frozen=True)
class DriftSpread:
    """One refit's draws: its own noise (`base.xs`) plus the drift path (`path`), one path per
    draw. `rates` and `chances` are per draw, at a week after the refit."""

    base: ranges.Spread
    path: Arr  # (draws, weeks + 1, 2, teams), in fit.team_ids order

    @property
    def fit(self) -> c2_live.Fit:
        return self.base.fit

    def rates(self, home: int, away: int, league: int, week: int) -> tuple[Arr, Arr]:
        lam, mu = self.base.rates(home, away, league)
        ix = {int(t): i for i, t in enumerate(self.fit.team_ids)}
        h, a = ix[home], ix[away]
        p = self.path[:, min(week, self.path.shape[1] - 1)]
        return lam * np.exp(p[:, 0, h] - p[:, 1, a]), mu * np.exp(p[:, 0, a] - p[:, 1, h])

    def chances(self, home: int, away: int, league: int, week: int, max_goals: int) -> Arr:
        lam, mu = self.rates(home, away, league, week)
        return ranges.one_x_two(lam, mu, self.base.xs[:, -1], max_goals)

    def interval(self, home: int, away: int, league: int, week: int, point: Arr, max_goals: int,
                 at: tuple[float, float] = (0.05, 0.95)) -> tuple[Arr, Arr]:  # fmt: skip
        """The range of each 1X2 number, widened to hold the number itself."""
        x = self.chances(home, away, league, week, max_goals)
        lo, hi = np.quantile(x, at, axis=0)
        return np.minimum(lo, point), np.maximum(hi, point)


def rng_for(bundle: str, as_of: datetime) -> np.random.Generator:
    """The drift's own stream, apart from the curvature draws' (`laplace.rng_for`)."""
    return np.random.default_rng([laplace.SEED, 157, *bundle.encode(), round(as_of.timestamp())])


def noise(x: Arr, d: dc.MatchData, rng: np.random.Generator, n: int,
          held: Sequence[int] = ()) -> Arr | None:  # fmt: skip
    """(n, len(x)) draws at the sandwich H^-1 J H^-1 over the estimated parameters; None when H
    is not positive definite."""
    free = np.flatnonzero(ranges.estimated(d, held))
    sub = np.ix_(free, free)
    h = laplace.hessian(x, d)[sub]
    try:
        chol = np.linalg.cholesky(h)
    except np.linalg.LinAlgError:
        return None
    j = laplace.hessian(x, _replace(d, weight=d.weight**2)) - laplace.hessian(
        x, _replace(d, weight=np.zeros_like(d.weight)))  # fmt: skip
    vals, vecs = np.linalg.eigh(j[sub])
    z = rng.standard_normal((n, len(free))) * np.sqrt(np.maximum(vals, 0.0))[None, :]
    root = z @ vecs.T  # rows ~ N(0, J)
    step = np.linalg.solve(chol.T, np.linalg.solve(chol, root.T)).T  # H^-1 root
    xs = np.repeat(x[None, :], n, axis=0)
    xs[:, free] += step
    xs[:, -1] = np.clip(xs[:, -1], -dc.RHO_BOUND, dc.RHO_BOUND)
    return xs


def of_data(d: dc.MatchData, fit: c2_live.Fit, half_life: float, tau: float, n: int,
            curvature_rng: np.random.Generator, drift_rng: np.random.Generator,
            held: Sequence[int] = (), *, curvature: bool = True) -> DriftSpread | None:  # fmt: skip
    """Draws from a refit's own training rows `d` (`held`: indices of leagues with no home term)."""
    x = laplace.pack(fit.params)
    if curvature:
        got = noise(x, d, curvature_rng, n, held)
        if got is None:
            return None
        xs = got
    else:
        xs = np.repeat(x[None, :], n, axis=0)
    return DriftSpread(ranges.Spread(fit, xs), walk(lags(d, half_life), tau, n, drift_rng))


def spread(df: pl.DataFrame, leagues: list[int], cfg: harness.EvalConfig, as_of: datetime,
           bundle: str, fit: c2_live.Fit, tau: float, n: int = laplace.DRAWS,
           no_home: Sequence[int] = (), *,
           curvature: bool = True) -> DriftSpread | None:  # fmt: skip
    """The refit's draws: its own noise, the sandwich (or none, `curvature=False`: the drift alone),
    plus drift at yearly sd `tau`. None where the Hessian is not positive definite."""
    half_life = cfg.phase1a_selected.half_life_days
    if half_life is None:
        raise ValueError(f"{bundle}: drift needs the fit's half-life")
    d = laplace.training(df, leagues, cfg, as_of)
    held = [i for i, lg in enumerate(leagues) if lg in no_home]
    return of_data(d, fit, half_life, tau, n, laplace.rng_for(bundle, as_of),
                   rng_for(bundle, as_of), held, curvature=curvature)  # fmt: skip
