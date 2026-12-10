"""D125: parameter uncertainty for the Phase 1a leagues (docs/PHASE1B_TASKS.md section 11,
"B's acceptance").

Phase 1a's refits (`adatta.model.c2_live`) are point fits with no uncertainty, so their score
matrices have tails that are too sharp. Here each refit gets a Laplace approximation: draws from
a normal at the optimum with SCALE times the inverse Hessian of the fit's own penalised,
weighted objective (`dixon_coles.neg_loglik`). A fixture's matrix is the mean of the draws'
matrices, and its home wins, draws and away wins are then rescaled to the point fit's totals,
as D110 does: 1X2 is exactly the point fit's, and only the goals within each result move.

The point fit itself is untouched: c2_live and dixon_coles are not edited, so the served fits
and their config hashes stay as they are. Odds are never read (principle 1).
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.stats import poisson

from adatta.eval import harness
from adatta.model import c2_live
from adatta.model import dixon_coles as dc

Arr = NDArray[np.float64]
IntArr = NDArray[np.int64]

SCALE = 0.5  # D125 (1) (a): half the inverse Hessian
DRAWS = 200
SEED = 20261210
STEP = 1e-5  # central differences of the analytic gradient, relative to max(1, |x|)
MAX_JITTER = 1e-2


def training(df: pl.DataFrame, leagues: list[int], cfg: harness.EvalConfig, as_of: datetime
             ) -> dc.MatchData:  # fmt: skip
    """The training rows and weights of `c2_live.fit_as_of` at `as_of` (same selection, same
    team order), for the Hessian. A test checks that fitting them gives fit_as_of's fit."""
    sel = cfg.phase1a_selected
    day = c2_live.DAY
    secs = np.array([round(t.timestamp()) for t in df["kickoff"].to_list()], dtype=np.int64)
    lag = round(cfg.result_available_after_hours * 3600)
    avail = (np.array([round(t.timestamp()) for t in df["available_at"].to_list()],
                      dtype=np.int64) if "available_at" in df.columns else secs + lag)  # fmt: skip
    asof_s = round(as_of.timestamp())
    train = np.flatnonzero((avail <= asof_s) & (secs + lag <= asof_s)
                           & (secs >= asof_s - cfg.lookback_days * int(day)))  # fmt: skip
    kick = np.array([t.timestamp() for t in df["kickoff"].to_list()]) / day
    league_idx = {lid: i for i, lid in enumerate(leagues)}
    home_all, away_all = df["home"].to_numpy(), df["away"].to_numpy()
    lg_all = np.array([league_idx[x] for x in df["league_id"].to_list()], dtype=np.int64)
    teams = np.unique(np.concatenate([home_all[train], away_all[train]]))
    tix = {int(t): i for i, t in enumerate(teams)}
    age = as_of.timestamp() / day - kick[train]
    weights = (np.ones_like(age) if sel.half_life_days is None
               else np.exp(-np.log(2) * age / sel.half_life_days))  # fmt: skip
    return dc.MatchData(
        home=np.array([tix[int(t)] for t in home_all[train]], dtype=np.int64),
        away=np.array([tix[int(t)] for t in away_all[train]], dtype=np.int64),
        league=lg_all[train], hg=df["hg"].to_numpy()[train], ag=df["ag"].to_numpy()[train],
        weight=weights, n_teams=len(teams), n_leagues=len(leagues),
        ridge=dc.ridge_for(sel.team_prior_sd), open_ridge=0.0, mover_home=None,
        mover_away=None, shift_ridge=0.0,
    )  # fmt: skip


def pack(p: dc.Params) -> Arr:
    """The parameter vector of `dixon_coles._layout` (no D16 shifts) for these params."""
    return np.concatenate([[p.mu], p.mu_league[1:], p.home_league, p.attack, p.defence, [p.rho]])


def hessian(x: Arr, d: dc.MatchData) -> Arr:
    """The Hessian of the penalised weighted objective at x, by central differences of its
    analytic gradient, symmetrised."""
    n = x.shape[0]
    h = np.zeros((n, n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = STEP * max(1.0, abs(float(x[j])))
        h[:, j] = (dc.neg_loglik(x + e, d)[1] - dc.neg_loglik(x - e, d)[1]) / (2 * e[j])
    return (h + h.T) / 2


def rng_for(bundle: str, as_of: datetime) -> np.random.Generator:
    """The same refit always gets the same draws."""
    return np.random.default_rng([SEED, zlib.crc32(bundle.encode()), int(as_of.timestamp())])


def draws(x: Arr, h: Arr, rng: np.random.Generator, n: int = DRAWS, scale: float = SCALE
          ) -> tuple[Arr, float]:  # fmt: skip
    """(n, len(x)) draws from N(x, scale * h^-1), ρ clipped to its bounds; and the jitter
    added to h's diagonal to make it positive definite (0 when it already is)."""
    jitter = 0.0
    while True:
        try:
            chol = np.linalg.cholesky(h + jitter * np.eye(len(x)))
            break
        except np.linalg.LinAlgError:
            jitter = 1e-8 if jitter == 0 else jitter * 10
            if jitter > MAX_JITTER:
                raise ValueError("Hessian not positive definite") from None
    z = rng.standard_normal((n, len(x)))
    xs = x + np.sqrt(scale) * np.linalg.solve(chol.T, z.T).T  # cov = scale (L L^T)^-1
    xs[:, -1] = np.clip(xs[:, -1], -dc.RHO_BOUND, dc.RHO_BOUND)
    return xs, jitter


def mean_matrix(lam: Arr, mu_: Arr, rho: Arr, max_goals: int) -> Arr:
    """The mean over draws of the Dixon-Coles matrices (each renormalised, as score_matrix)."""
    k = np.arange(max_goals + 1)
    ph = np.asarray(poisson.pmf(k[None, :], lam[:, None]), dtype=np.float64)
    pa = np.asarray(poisson.pmf(k[None, :], mu_[:, None]), dtype=np.float64)
    m = ph[:, :, None] * pa[:, None, :]
    m[:, 0, 0] *= 1 - lam * mu_ * rho
    m[:, 0, 1] *= 1 + lam * rho
    m[:, 1, 0] *= 1 + mu_ * rho
    m[:, 1, 1] *= 1 - rho
    m = np.maximum(m, 0.0)
    m /= m.sum(axis=(1, 2), keepdims=True)
    return np.asarray(m.mean(axis=0))


def keep_1x2(m: Arr, point: Arr) -> Arr:
    """m with its home wins, draws and away wins each rescaled to point's totals (D110)."""
    out = m.copy()
    i, j = np.indices(m.shape)
    for mask in (i > j, i == j, i < j):
        got = out[mask].sum()
        out[mask] *= point[mask].sum() / got if got > 0 else 0.0
    return out


@dataclass(frozen=True)
class Laplace:
    """One refit's draws: what a fixture's matrix needs."""

    fit: c2_live.Fit
    xs: Arr  # (draws, parameters)
    jitter: float
    members: list[IntArr]  # per league, the teams that played in it in the window

    def matrix(self, home: int, away: int, league: int, max_goals: int) -> Arr:
        """The served matrix: the draws' mean with the point fit's 1X2 (`Fit.matrix`). A team
        with no history in the window gets its league's average side, draw by draw."""
        f = self.fit
        point, _ = f.matrix(home, away, league, max_goals)
        lay = dc._layout(len(f.team_ids), len(f.leagues))
        tix = {int(t): i for i, t in enumerate(f.team_ids)}
        lg = f.leagues.index(league)
        xs = self.xs
        att, dfn = xs[:, lay["attack"]], xs[:, lay["defence"]]
        members = self.members[lg]

        def side(v: Arr, team: int) -> Arr:
            i = tix.get(team, -1)
            return v[:, i] if i >= 0 else v[:, members].mean(axis=1)

        mu_league = np.concatenate([np.zeros((len(xs), 1)), xs[:, lay["mu_league"]]], axis=1)
        base = xs[:, lay["mu"]][:, 0] + mu_league[:, lg]
        lam = np.exp(base + xs[:, lay["home_league"]][:, lg] + side(att, home) - side(dfn, away))
        mu_ = np.exp(base + side(att, away) - side(dfn, home))
        return keep_1x2(mean_matrix(lam, mu_, xs[:, -1], max_goals), point)


def laplace(df: pl.DataFrame, leagues: list[int], cfg: harness.EvalConfig, as_of: datetime,
            bundle: str, fit: c2_live.Fit | None = None) -> Laplace:  # fmt: skip
    """The point refit (`c2_live.fit_as_of`, unless given) and its draws."""
    fit = fit or c2_live.fit_as_of(df, leagues, cfg, as_of, bundle)
    d = training(df, leagues, cfg, as_of)
    xs, jitter = draws(pack(fit.params), hessian(pack(fit.params), d), rng_for(bundle, as_of))
    members = [np.unique(np.concatenate([d.home[d.league == i], d.away[d.league == i]]))
               for i in range(len(leagues))]  # fmt: skip
    return Laplace(fit, xs, jitter, members)
