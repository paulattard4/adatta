"""D132 step 1 (docs/PHASE3B_TASKS.md "P3b-10"), in D140's form ("P3b-10b", after D139's
"P3b-10a"): team and match counts of a stat (shots, shots on target), one model per stat at
team level, the match total their sum.

For team j against opponent o in match i (league l, season s), side sign q_ij (+1 home,
-1 away):

    y_ij | z_i ~ Poisson(exp(eta_ij + sigma_s zs_i + q_ij sigma_d zd_i))
    eta_ij = c[l, s] + h home_ij + a[j] + b[o] + gamma x_ij,   zs_i, zd_i ~ Normal(0, 1)

a is the side's own rate, b what its opponent concedes (both shrunk to the league, non-
centred, sigma ~ HalfNormal(0.3 x scale)). The match term has a part shared by the two sides
(sigma_s) and a part of opposite sign (sigma_d), so the sides' terms have covariance
sigma_s^2 - sigma_d^2: within a match shots pull apart (D132's shots dev read: -0.25), which
D132's shared term alone (the cards form, D69) could not fit. D140: the base is Poisson, so
the two parts carry all the extra spread (a bivariate log-normal per match: the sides'
variance from sigma_s^2 + sigma_d^2, their covariance from sigma_s^2 - sigma_d^2); D139's
negative binomial added a spread of each side's own, independent of the other's, which
widened the total and diluted the sides' pull apart. c[l, s] = c_l + delta,
delta ~ Normal(0, SEASON_SD) fixed (as cards);
x_ij = log of P's expected goals for the side, centred on the training rows: the share of
the game the side is expected to have (the plan's "times the match's expected goals").
D145 ("P3b-10c"): a and b are built from a strength s and an openness o per team, a = o + s,
b = o - s, each with its own scale (sigma_str, sigma_open ~ HalfNormal(0.3 x scale)), so the
correlation of a side's shots for and against, (sigma_open^2 - sigma_str^2) / (their sum), is
learned and openness (what the total leans on) is shrunk on its own scale. D140's independent
a and b (sigma_a, sigma_b) stay as form "d140" for D145's local check only.
Variants, nested: S0 (c, h), S1 (+ a, b), S2 (+ gamma x). P's expected goals come from
P3-e's pmf run (P's weekly refits, no refit here), so S2 trains on rows that have them and
is fitted only where there are at least S2_MIN_ROWS; elsewhere it falls back to S1. A
target's expected goals are P's from its own weekly as-of before the match (the platform's
weekly forecast), so S2's forecast is as of that Monday, the counts' fit as of the 28-day
as-of before it.

Baselines (the plan's): B_clim, each league's team counts at home and away over the
window (0.5 pseudo per value); B_team, the team-average line: the side's average for and
its opponent's average against (each shrunk with TEAM_PSEUDO matches at the league's
average), scaled to the league's home or away mean, negative binomial with the league's
moment dispersion. Both B's treat the two sides as independent.

Prediction at T-24h: the 28-day as-of grid (cards' D14 grid), the match term's two parts
integrated by Gauss-Hermite quadrature (GH_NODES x GH_NODES); the total is the joint's
anti-diagonals. A team, league-season or expected-goals value without training data gets 0,
a draw of delta, or S1's rows.

CLI (CI, model group; one backtest-type run at a time, never on a Monday):
  run      --stat S --bundle B --season Y --upload RUN [--part i/n] [--table D] [--pmf RUN]
  assemble --stat S --fetch RUN [--parts n] [--table D] [--pmf RUN]   the dev gate, once
  local    --stat S [--table D]   D145's local check on LOCAL_SEASON (no dev row scored)
The repo is public: logs carry metrics only; per-match rows go to R2 (stats/...).
"""

from __future__ import annotations

import argparse
import io
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

Arr = NDArray[np.float64]
IntArr = NDArray[np.int64]

PREFIX = "stats"
VARIANTS = ("S0", "S1", "S2")
WINDOW_DAYS = 730
GRID_DAYS = 28
LAG = timedelta(hours=3)
DRAWS, CHAINS, TARGET_ACCEPT, PRED_DRAWS = 2500, 4, 0.95, 400  # D140: tune = draws
SEED = 20261217
SEASON_SD, SIGMA_SD, H_SD, C_SD = 0.1, 0.3, 0.2, 0.5
GAMMA_SD = 1.0
GH_NODES = 9  # per part of the match term: GH_NODES ** 2 nodes
PPC_BAND = (0.025, 0.975)  # the total's dispersion and the sides' correlation (D139, D140)
S2_MIN_ROWS = 1500  # team-rows with P's expected goals before S2 is fitted
TEAM_PSEUDO = 5.0
SENS_SCALES = (0.5, 2.0)
DEV = (2019, 2020, 2021, 2022, 2023)
HOLDOUT = (2024, 2025)
PMF_RUN = "44688838616"  # P3-e's pmf run: P's team goal distributions on dev, no refit
FORMS = ("d140", "d145")
FORM = "d145"  # D145: strength and openness; "d140" for the local check's comparison only
LOCAL_SEASON = 2018  # D145's local check: before the dev seasons, read by no gate
LOCAL_MONTHS = (10, 12, 2, 4)
LOCAL_SLOPE_MIN = 0.85
LOCAL_MEDIAN_Q = (0.1, 0.9)
TEAM_SCALES = {"d140": ("sigma_a", "sigma_b"), "d145": ("sigma_str", "sigma_open")}


@dataclass(frozen=True)
class Stat:
    name: str
    column: str
    label: str
    cap: int  # team counts 0..cap; the total 0..2 cap
    total_lines: tuple[float, ...]
    team_lines: tuple[float, ...]
    main_total: float
    main_team: float


STATS: dict[str, Stat] = {
    "shots": Stat("shots", "shots", "shots", 60, (21.5, 24.5, 27.5), (9.5, 12.5, 15.5),
                  24.5, 12.5),
    "sot": Stat("sot", "sot", "shots on target", 30, (6.5, 8.5, 10.5), (2.5, 4.5, 6.5),
                8.5, 4.5),
}  # fmt: skip


# ------------------------------------------------------------------------------ design


@dataclass(frozen=True)
class Index:
    leagues: tuple[int, ...]
    ls: tuple[tuple[int, int], ...]
    teams: tuple[int, ...]
    x_mean: float  # the training rows' mean log expected goals (S2's centre)


@dataclass(frozen=True)
class Design:
    y: IntArr
    home: Arr
    ls: IntArr
    ls_league: IntArr
    team: IntArr
    opp: IntArr
    x: Arr  # centred log expected goals; 0 where absent (S2 trains only where present)
    match: IntArr
    index: Index


def design(train: pl.DataFrame, stat: Stat) -> Design:
    """The training rows as indices. `train` may carry `xg` (P's expected goals)."""
    leagues = tuple(sorted({int(x) for x in train["league_id"]}))
    ls = tuple(sorted({(int(a), int(b)) for a, b in zip(train["league_id"], train["season"],
                                                         strict=True)}))  # fmt: skip
    teams = tuple(sorted({int(x) for x in train["team_id"]} | {int(x) for x in train["opp_id"]}))
    li, lsi = {x: i for i, x in enumerate(leagues)}, {x: i for i, x in enumerate(ls)}
    ti = {x: i for i, x in enumerate(teams)}
    mi: dict[int, int] = {}
    match = np.array([mi.setdefault(int(m), len(mi)) for m in train["match_id"]], dtype=np.int64)
    if "xg" in train.columns and train["xg"].is_not_null().any():
        lx = np.log(np.maximum(train["xg"].to_numpy().astype(np.float64), 1e-3))
        x_mean = float(np.nanmean(lx))
        x = np.nan_to_num(lx - x_mean)
    else:
        x_mean, x = 0.0, np.zeros(train.height)
    return Design(
        y=train[stat.column].to_numpy().astype(np.int64),
        home=train["is_home"].to_numpy().astype(np.float64),
        ls=np.array([lsi[(int(a), int(b))] for a, b in zip(train["league_id"], train["season"],
                                                           strict=True)], dtype=np.int64),
        ls_league=np.array([li[a] for a, _ in ls], dtype=np.int64),
        team=np.array([ti[int(v)] for v in train["team_id"]], dtype=np.int64),
        opp=np.array([ti[int(v)] for v in train["opp_id"]], dtype=np.int64),
        x=x, match=match, index=Index(leagues, ls, teams, x_mean),
    )  # fmt: skip


# ------------------------------------------------------------------------------- model


def build(d: Design, variant: str, c_mean: float, prior_scale: float = 1.0,
          form: str = FORM) -> Any:  # fmt: skip
    import pymc as pm
    import pytensor.tensor as pt

    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    if form not in FORMS:
        raise ValueError(f"form must be one of {FORMS}")
    k = prior_scale
    ix = d.index
    with pm.Model() as model:
        c_l = pm.Normal("c_league", c_mean, C_SD, shape=len(ix.leagues))
        delta = pm.Normal("delta_ls", 0.0, SEASON_SD, shape=len(ix.ls))
        c_ls = pm.Deterministic("c_ls", c_l[d.ls_league] + delta)
        h = pm.Normal("h", 0.0, H_SD)
        eta = c_ls[d.ls] + h * d.home
        if variant in ("S1", "S2") and form == "d145":
            s_str = pm.HalfNormal("sigma_str", SIGMA_SD * k)
            s_open = pm.HalfNormal("sigma_open", SIGMA_SD * k)
            z_str = pm.Normal("z_str", 0.0, 1.0, shape=len(ix.teams))
            z_open = pm.Normal("z_open", 0.0, 1.0, shape=len(ix.teams))
            eta = (eta + s_open * (z_open[d.team] + z_open[d.opp])
                   + s_str * (z_str[d.team] - z_str[d.opp]))  # fmt: skip
        elif variant in ("S1", "S2"):
            s_a = pm.HalfNormal("sigma_a", SIGMA_SD * k)
            s_b = pm.HalfNormal("sigma_b", SIGMA_SD * k)
            z_a = pm.Normal("z_a", 0.0, 1.0, shape=len(ix.teams))
            z_b = pm.Normal("z_b", 0.0, 1.0, shape=len(ix.teams))
            eta = eta + s_a * z_a[d.team] + s_b * z_b[d.opp]
        if variant == "S2":
            eta = eta + pm.Normal("gamma", 0.0, GAMMA_SD * k) * d.x
        nm = int(d.match.max()) + 1
        s_s = pm.HalfNormal("sigma_s", SIGMA_SD * k)
        s_d = pm.HalfNormal("sigma_d", SIGMA_SD * k)
        z_s = pm.Normal("z_s", 0.0, 1.0, shape=nm)
        z_d = pm.Normal("z_d", 0.0, 1.0, shape=nm)
        e = s_s * z_s[d.match] + (2.0 * d.home - 1.0) * s_d * z_d[d.match]
        pm.Poisson("y", mu=pt.exp(eta + e), observed=d.y)
    return model


def post_draws(idata: Any, variant: str, n: int = PRED_DRAWS, form: str = FORM
               ) -> dict[str, Arr]:  # fmt: skip
    """The thinned posterior: c_league (L, D), c_ls (LS, D), h, sigma_s, sigma_d (D);
    S1+: a, b (T, D) and their scales (d145: sigma_str, sigma_open; d140: sigma_a,
    sigma_b); S2: gamma (D)."""
    post = idata["posterior"]
    flat = {v: np.asarray(post[v].values).reshape(-1, *post[v].shape[2:])
            for v in post.data_vars}  # fmt: skip
    take = np.linspace(0, len(flat["h"]) - 1, min(n, len(flat["h"]))).astype(np.int64)
    f = {k: v[take] for k, v in flat.items()}
    out: dict[str, Arr] = {"c_league": f["c_league"].T, "c_ls": f["c_ls"].T, "h": f["h"],
                           "sigma_s": f["sigma_s"], "sigma_d": f["sigma_d"]}  # fmt: skip
    if variant in ("S1", "S2") and form == "d145":
        o = f["z_open"] * f["sigma_open"][:, None]
        st = f["z_str"] * f["sigma_str"][:, None]
        out |= {"a": (o + st).T, "b": (o - st).T,
                "sigma_str": f["sigma_str"], "sigma_open": f["sigma_open"]}  # fmt: skip
    elif variant in ("S1", "S2"):
        out |= {"a": (f["z_a"] * f["sigma_a"][:, None]).T,
                "b": (f["z_b"] * f["sigma_b"][:, None]).T,
                "sigma_a": f["sigma_a"], "sigma_b": f["sigma_b"]}  # fmt: skip
    if variant == "S2":
        out["gamma"] = f["gamma"]
    return out


def fit(d: Design, variant: str, c_mean: float, prior_scale: float = 1.0, seed: int = SEED,
        draws: int = DRAWS, chains: int = CHAINS, target_accept: float = TARGET_ACCEPT,
        form: str = FORM) -> tuple[dict[str, Arr], dict[str, Any]]:  # fmt: skip
    import pymc as pm

    from adatta.eval import looks
    from adatta.model import diagnostics as dg

    t0 = time.time()
    with build(d, variant, c_mean, prior_scale, form):
        idata = pm.sample(draws=draws, tune=draws, chains=chains, nuts_sampler="numpyro",
                          random_seed=seed, target_accept=target_accept,
                          progressbar=False)  # fmt: skip
    conv = {c.name: c.value for c in dg.convergence(idata)}
    per_chain = [int(x) for x in idata.sample_stats["diverging"].sum(axis=1).values]
    diag: dict[str, Any] = {"rhat": conv["rhat"], "ess_bulk": conv["ess_bulk"],
                            "ess_tail": conv["ess_tail"], "divergences": conv["divergences"],
                            "div_per_chain": per_chain,
                            "fit_s": round(time.time() - t0)}  # fmt: skip
    diag["gates_ok"] = bool(diag["rhat"] <= dg.RHAT_MAX and diag["ess_bulk"] >= dg.ESS_MIN
                            and diag["ess_tail"] >= dg.ESS_MIN
                            and looks.divergences_ok(per_chain, draws * chains))  # fmt: skip
    return post_draws(idata, variant, form=form), diag


# ---------------------------------------------------------------------- distributions


def nb_pmf(mu: Arr, alpha: Arr, cap: int) -> Arr:
    """(..., cap + 1) negative binomial probabilities of 0..cap with mean mu and dispersion
    alpha (variance mu + mu^2 / alpha); the mass beyond cap kept out."""
    from scipy.special import gammaln

    kk = np.arange(cap + 1, dtype=np.float64)
    m, a = np.asarray(mu, float)[..., None], np.asarray(alpha, float)[..., None]
    lp = (gammaln(kk + a) - gammaln(a) - gammaln(kk + 1) + a * np.log(a / (a + m))
          + kk * np.log(m / (a + m)))  # fmt: skip
    return np.asarray(np.exp(lp))


def poisson_pmf(mu: Arr, cap: int) -> Arr:
    """(..., cap + 1) Poisson probabilities of 0..cap with mean mu; the mass beyond cap kept
    out."""
    from scipy.special import gammaln

    kk = np.arange(cap + 1, dtype=np.float64)
    m = np.asarray(mu, float)[..., None]
    return np.asarray(np.exp(kk * np.log(m) - m - gammaln(kk + 1)))


def match_pmfs(eta_h: Arr, eta_a: Arr, sigma_s: Arr, sigma_d: Arr, cap: int
               ) -> tuple[Arr, Arr, Arr]:  # fmt: skip
    """Per draw (D,): the joint (D, K, K) of the two sides' counts with the match term's two
    parts integrated out (Gauss-Hermite on a GH_NODES x GH_NODES grid), and each side's own
    (D, K)."""
    x, w = np.polynomial.hermite.hermgauss(GH_NODES)
    xs, xd = (np.sqrt(2.0) * g.ravel() for g in np.meshgrid(x, x, indexing="ij"))
    wq = np.outer(w, w).ravel() / np.pi
    shared = sigma_s[:, None] * xs[None, :]
    apart = sigma_d[:, None] * xd[None, :]
    eh, ea = shared + apart, shared - apart
    ph = poisson_pmf(np.exp(eta_h[:, None] + eh), cap)
    pa = poisson_pmf(np.exp(eta_a[:, None] + ea), cap)
    joint = np.einsum("dqi,dqj,q->dij", ph, pa, wq)
    return joint, np.einsum("dqi,q->di", ph, wq), np.einsum("dqi,q->di", pa, wq)


def joint_total(joint: Arr) -> Arr:
    """(D, 2K - 1) the total within each draw: the joint's anti-diagonals."""
    n = joint.shape[1]
    out = np.zeros((joint.shape[0], 2 * n - 1))
    for i in range(n):
        out[:, i : i + n] += joint[:, i, :]
    return out


def total_pmf(ph: Arr, pa: Arr) -> Arr:
    """(2K - 1,) the total of two independent sides' (K,) pmfs."""
    return np.convolve(ph, pa)


def coherent(joint: Arr, ph: Arr, pa: Arr, tol: float = 1e-9) -> None:
    """The ladder (D132): each side's joint margin is at most its own distribution, and the
    joint loses at most the two sides' tails beyond the cap."""
    for marg, own in ((joint.sum(axis=2), ph), (joint.sum(axis=1), pa)):
        if np.any(marg > own + tol):
            raise AssertionError("a side's margin of the joint exceeds its own distribution")
    lost = 1.0 - joint.sum(axis=(1, 2))
    if np.any(lost < -tol) or np.any(lost > (1 - ph.sum(axis=1)) + (1 - pa.sum(axis=1)) + tol):
        raise AssertionError("the joint's mass is not 1 less the sides' tails")


def over(p: Arr, line: float) -> float:
    return float(p[int(np.floor(line)) + 1 :].sum())


def _ll(q: float, hit: bool) -> float:
    q = min(max(q, 1e-12), 1 - 1e-12)
    return float(-np.log(q if hit else 1 - q))


def rps(p: Arr, y: int) -> float:
    """Discrete ranked probability score of a count (the cards' rps_total form)."""
    cdf = np.cumsum(p)
    return float(np.sum((cdf - (np.arange(len(p)) >= y)) ** 2))


def score(stat: Stat, total: Arr, th: Arr, ta: Arr, yh: int, ya: int) -> dict[str, float]:
    """One match's scores: the total's RPS and log score, each side's RPS (mean of the two),
    the lines' probabilities and log losses, and the mass beyond the caps."""
    y = yh + ya
    out = {"rps_total": rps(total, y),
           "logs_total": float(-np.log(max(total[y] if y < len(total) else 0.0, 1e-12))),
           "rps_team": 0.5 * (rps(th, yh) + rps(ta, ya)),
           "tail": float(1.0 - total.sum())}  # fmt: skip
    for line in stat.total_lines:
        q = over(total, line)
        out[f"p_over_{line}"] = q
        out[f"ll_over_{line}"] = _ll(q, y > line)
    for line in stat.team_lines:
        qh, qa = over(th, line), over(ta, line)
        out[f"p_team_home_{line}"], out[f"p_team_away_{line}"] = qh, qa
        out[f"ll_team_{line}"] = 0.5 * (_ll(qh, yh > line) + _ll(qa, ya > line))
    return out


# --------------------------------------------------------------------------- baselines


def climatology(train: pl.DataFrame, stat: Stat) -> dict[tuple[int, bool], Arr]:
    """B_clim: per (league, home) the window's team-count frequencies, 0.5 pseudo per value."""
    out = {}
    for (lg, hm), g in train.group_by(["league_id", "is_home"]):
        c = np.bincount(np.clip(g[stat.column].to_numpy(), 0, stat.cap), minlength=stat.cap + 1)
        p = c + 0.5
        out[(int(lg), bool(hm))] = p / p.sum()
    return out


@dataclass(frozen=True)
class TeamLine:
    """B_team's state from one training window."""

    league_mean: dict[tuple[int, bool], float]  # (league, home) -> mean count
    league_avg: dict[int, float]
    for_avg: dict[int, tuple[float, int]]  # team -> (mean for, matches)
    against_avg: dict[int, tuple[float, int]]
    alpha: dict[int, float]


def team_line(train: pl.DataFrame, stat: Stat) -> TeamLine:
    col = stat.column
    lm = {(int(a), bool(b)): float(c) for a, b, c in train.group_by(["league_id", "is_home"])
          .agg(pl.col(col).mean()).iter_rows()}  # fmt: skip
    la = {int(a): float(b) for a, b in train.group_by("league_id").agg(pl.col(col).mean())
          .iter_rows()}  # fmt: skip
    fa = {int(a): (float(b), int(c)) for a, b, c in train.group_by("team_id")
          .agg(pl.col(col).mean(), pl.len()).iter_rows()}  # fmt: skip
    ag = {int(a): (float(b), int(c)) for a, b, c in train.group_by("opp_id")
          .agg(pl.col(col).mean(), pl.len()).iter_rows()}  # fmt: skip
    tl = TeamLine(lm, la, fa, ag, {})
    mu = team_line_means(tl, train)
    alpha: dict[int, float] = {}
    y = train[col].to_numpy().astype(np.float64)
    for lg in la:
        s = train["league_id"].to_numpy() == lg
        num, den = float((mu[s] ** 2).sum()), float((((y[s] - mu[s]) ** 2) - mu[s]).sum())
        alpha[lg] = float(np.clip(num / den, 1.0, 1000.0)) if den > 0 else 1000.0
    return TeamLine(lm, la, fa, ag, alpha)


def team_line_means(tl: TeamLine, rows: pl.DataFrame) -> Arr:
    """Each row's B_team mean: the league's home or away mean x the side's for ratio x the
    opponent's against ratio, each ratio shrunk with TEAM_PSEUDO matches at 1."""
    out = np.empty(rows.height)
    for k, r in enumerate(rows.iter_rows(named=True)):
        lg = int(r["league_id"])
        base = tl.league_mean.get((lg, bool(r["is_home"])), tl.league_avg.get(lg, 1.0))
        avg = max(tl.league_avg.get(lg, base), 1e-6)

        def ratio(d: Mapping[int, tuple[float, int]], team: int, avg: float = avg) -> float:
            m, n = d.get(team, (avg, 0))
            return float((n * m / avg + TEAM_PSEUDO) / (n + TEAM_PSEUDO))

        out[k] = base * ratio(tl.for_avg, int(r["team_id"])) * ratio(tl.against_avg,
                                                                      int(r["opp_id"]))  # fmt: skip
    return out


# ---------------------------------------------------------------------- PPC and checks


def train_eta(post: dict[str, Arr], d: Design) -> Arr:
    """(rows, D) the training rows' linear predictor without the match term."""
    eta = post["c_ls"][d.ls] + post["h"][None, :] * d.home[:, None]
    if "a" in post:
        eta = eta + post["a"][d.team] + post["b"][d.opp]
    if "gamma" in post:
        eta = eta + post["gamma"][None, :] * d.x[:, None]
    return np.asarray(eta)


def ppc(post: dict[str, Arr], d: Design, seed: int = SEED, n: int = 200) -> dict[str, Any]:
    """Dispersion (variance / mean) of team counts and match totals, and the two sides'
    correlation, observed against the posterior predictive (replicates draw each match's two
    terms). The total's dispersion and the sides' correlation gate across refits (D140: the
    share outside the 95% band and the median q; `pass` is this refit's inside both); the
    team dispersion is reported."""
    rng = np.random.default_rng(seed)
    cols = np.linspace(0, len(post["h"]) - 1, min(n, len(post["h"]))).astype(np.int64)
    eta = train_eta(post, d)[:, cols]
    nm = int(d.match.max()) + 1
    zs = rng.standard_normal((nm, len(cols))) * post["sigma_s"][cols][None, :]
    zd = rng.standard_normal((nm, len(cols))) * post["sigma_d"][cols][None, :]
    mu = np.exp(eta + zs[d.match] + (2.0 * d.home - 1.0)[:, None] * zd[d.match])
    rep = rng.poisson(mu).astype(np.float64)
    y = d.y.astype(np.float64)
    two = np.bincount(d.match, minlength=nm) == 2

    def totals(v: NDArray[Any]) -> NDArray[Any]:
        out = np.zeros((nm,) + v.shape[1:])
        np.add.at(out, d.match, v)
        return np.asarray(out[two])

    def disp(v: NDArray[Any]) -> NDArray[Any]:
        return v.var(axis=0) / v.mean(axis=0)

    home = d.home > 0.5
    hm, am = np.zeros(nm, bool), np.zeros(nm, bool)
    hm[d.match[home]], am[d.match[~home]] = True, True
    both = hm & am
    yh, ya = np.zeros(nm), np.zeros(nm)
    yh[d.match[home]], ya[d.match[~home]] = y[home], y[~home]
    rh, ra = np.zeros((nm, rep.shape[1])), np.zeros((nm, rep.shape[1]))
    rh[d.match[home]], ra[d.match[~home]] = rep[home], rep[~home]
    out: dict[str, Any] = {}
    for name, obs, sims in (("team", disp(y), disp(rep)),
                            ("total", disp(totals(y)), disp(totals(rep)))):  # fmt: skip
        q = float((sims <= obs).mean())
        out[f"disp_{name}"] = {"obs": float(obs), "q": q, "pass": PPC_BAND[0] <= q <= PPC_BAND[1]}
    oc = float(np.corrcoef(yh[both], ya[both])[0, 1])
    rc = [float(np.corrcoef(rh[both, j], ra[both, j])[0, 1]) for j in range(rep.shape[1])]
    qc = float(np.mean(np.array(rc) <= oc))
    out["corr"] = {"obs": oc, "rep_mean": float(np.mean(rc)), "q": qc,
                   "pass": PPC_BAND[0] <= qc <= PPC_BAND[1]}  # fmt: skip
    out["pass"] = out["disp_total"]["pass"] and out["corr"]["pass"]
    return out


def sensitivity(base: dict[str, Arr], alt: Mapping[str, dict[str, Arr]]) -> dict[str, Any]:
    """The largest move of a team effect's (and gamma's) posterior mean under the scaled
    priors, in posterior sds at scale 1 (the check: under 1 sd)."""
    from adatta.model import diagnostics as dg

    worst: dict[str, float] = {}
    for s, p in alt.items():
        moves = []
        for v in ("a", "b", "gamma"):
            if v in base:
                m = np.atleast_1d(base[v].mean(axis=-1))
                sd = np.maximum(np.atleast_1d(base[v].std(axis=-1)), 1e-12)
                moves.append(float(np.max(np.abs(np.atleast_1d(p[v].mean(axis=-1)) - m) / sd)))
        worst[s] = max(moves) if moves else 0.0
    return {"worst": worst, "pass": all(v < dg.SENS_SHIFT_SD for v in worst.values())}


# --------------------------------------------------------------------------- prediction


def target_eta(post: dict[str, Arr], ix: Index, t: pl.DataFrame, seed: int = SEED) -> Arr:
    """(rows, D) target rows' linear predictor (without the match term)."""
    rng = np.random.default_rng(seed)
    nd = len(post["h"])
    li, lsi = {x: i for i, x in enumerate(ix.leagues)}, {x: i for i, x in enumerate(ix.ls)}
    ti = {x: i for i, x in enumerate(ix.teams)}
    eta = np.zeros((t.height, nd))
    has_x = "xg" in t.columns
    for k, r in enumerate(t.iter_rows(named=True)):
        key = (int(r["league_id"]), int(r["season"]))
        lvl = (post["c_ls"][lsi[key]] if key in lsi
               else post["c_league"][li[key[0]]] + SEASON_SD * rng.standard_normal(nd))  # fmt: skip
        e = lvl + post["h"] * float(r["is_home"])
        if "a" in post:
            j, o = ti.get(int(r["team_id"])), ti.get(int(r["opp_id"]))
            e = e + (post["a"][j] if j is not None else 0.0) + (post["b"][o] if o is not None
                                                                 else 0.0)  # fmt: skip
        if "gamma" in post:
            if not has_x or r["xg"] is None:
                raise ValueError("S2 needs P's expected goals on every target row")
            e = e + post["gamma"] * (float(np.log(max(r["xg"], 1e-3))) - ix.x_mean)
        eta[k] = e
    return eta


# ---------------------------------------------------------------------------- the run


def with_xg(table: pl.DataFrame, pmfs: pl.DataFrame | None) -> pl.DataFrame:
    """The table with `xg`, P's expected goals for the side (the mean of its goal pmf from
    P's weekly refit before the match; null where P has none)."""
    if pmfs is None or pmfs.is_empty():
        return table.with_columns(
            xg=pl.lit(None, dtype=pl.Float64), xg_as_of=pl.lit(None, dtype=pl.Datetime("us", "UTC"))
        )
    xg = pmfs.select("match_id", "team_id", pl.col("as_of").alias("xg_as_of"),
                     pl.col("pmf").map_elements(
        lambda p: float(np.dot(np.arange(len(p)), np.asarray(p))), return_dtype=pl.Float64
    ).alias("xg"))  # fmt: skip
    return table.join(xg, on=["match_id", "team_id"], how="left")


def plan(table: pl.DataFrame, bundle: str, season: int,
         ) -> list[tuple[datetime, pl.DataFrame, pl.DataFrame]]:  # fmt: skip
    """(as_of, target rows, training rows) on the 28-day Mondays of one bundle-season:
    training is the bundle's rows final by the as-of within WINDOW_DAYS."""
    from adatta.eval import harness

    b = table.filter(pl.col("bundle") == bundle)
    tg = b.filter(pl.col("season") == season)
    if tg.is_empty():
        return []
    times = harness.as_of_times(tg["kickoff"].min(), tg["kickoff"].max(), GRID_DAYS)  # type: ignore[arg-type]
    out = []
    for i, t in enumerate(times):
        nxt = times[i + 1] if i + 1 < len(times) else datetime.max.replace(tzinfo=UTC)
        tgt = tg.filter((pl.col("kickoff") >= t) & (pl.col("kickoff") < nxt))
        train = b.filter((pl.col("kickoff") + LAG <= t)
                         & (pl.col("kickoff") > t - timedelta(days=WINDOW_DAYS)))  # fmt: skip
        if tgt.height and train.height:
            assert (train["kickoff"] + LAG <= t).all()
            out.append((t, tgt, train))
    return out


def _pairs(tgt: pl.DataFrame) -> pl.DataFrame:
    t = tgt.sort("match_id", "is_home", descending=[False, True])
    two = t.group_by("match_id").agg(pl.len()).filter(pl.col("len") == 2).select("match_id")
    return t.join(two, on="match_id").sort("match_id", "is_home", descending=[False, True])


def score_refit(stat: Stat, posts: Mapping[str, tuple[dict[str, Arr], Index]],
                tgt: pl.DataFrame, train: pl.DataFrame, as_of: datetime,
                ) -> list[dict[str, Any]]:  # fmt: skip
    """Every target match scored by B_clim, B_team and each fitted variant."""
    rows: list[dict[str, Any]] = []
    t = _pairs(tgt)
    if t.is_empty():
        return rows
    col = stat.column
    lg = t["league_id"].to_numpy()
    base = [{"match_id": int(t["match_id"][2 * i]), "league_id": int(lg[2 * i]),
             "season": int(t["season"][2 * i]), "kickoff": t["kickoff"][2 * i], "as_of": as_of,
             "y_home": int(t[col][2 * i]), "y_away": int(t[col][2 * i + 1])}
            for i in range(t.height // 2)]  # fmt: skip
    clim = climatology(train, stat)
    for b in base:
        ph, pa = clim[(b["league_id"], True)], clim[(b["league_id"], False)]
        rows.append({**b, "model": "B_clim", **score(stat, total_pmf(ph, pa), ph, pa,
                                                      b["y_home"], b["y_away"])})  # fmt: skip
    tl = team_line(train, stat)
    mu = team_line_means(tl, t)
    for i, b in enumerate(base):
        a = tl.alpha.get(b["league_id"], 1000.0)
        ph = nb_pmf(np.array(mu[2 * i]), np.array(a), stat.cap)
        pa = nb_pmf(np.array(mu[2 * i + 1]), np.array(a), stat.cap)
        rows.append({**b, "model": "B_team", **score(stat, total_pmf(ph, pa), ph, pa,
                                                      b["y_home"], b["y_away"])})  # fmt: skip
    has = (t["xg"].is_not_null().to_numpy() if "xg" in t.columns
           else np.zeros(t.height, dtype=bool))  # fmt: skip
    both = has[0::2] & has[1::2]
    for v, (post, ix) in posts.items():
        keep = both if v == "S2" else np.ones(len(base), dtype=bool)
        if not keep.any():
            continue
        rows_in = np.repeat(keep, 2)
        eta = np.zeros((t.height, len(post["h"])))
        eta[rows_in] = target_eta(post, ix, t.filter(pl.Series(rows_in)))
        for i, b in enumerate(base):
            if not keep[i]:
                continue  # S2 without P's expected goals for both sides: S1's rows stand in
            joint, ph, pa = match_pmfs(eta[2 * i], eta[2 * i + 1], post["sigma_s"],
                                       post["sigma_d"], stat.cap)  # fmt: skip
            coherent(joint, ph, pa)
            rows.append({**b, "model": v, **score(stat, joint_total(joint).mean(axis=0),
                                                  ph.mean(axis=0), pa.mean(axis=0),
                                                  b["y_home"], b["y_away"])})  # fmt: skip
    return rows


def c_mean_of(train: pl.DataFrame, stat: Stat) -> float:
    return float(np.log(max(float(train[stat.column].mean() or 1.0), 0.1)))  # type: ignore[arg-type]


def run_part(table: pl.DataFrame, stat: Stat, bundle: str, season: int,
             part: tuple[int, int] = (0, 1), on_refit: Any = None,
             ) -> tuple[pl.DataFrame, list[dict[str, Any]]]:  # fmt: skip
    """B_clim, B_team, S0, S1 and S2 on one bundle-season's refits (every n-th from the
    i-th); the prior sensitivity of S1 and S2 at the part's last refit. `table` carries xg."""
    if season not in DEV:
        raise ValueError(f"season {season} is not a dev season")
    rows: list[dict[str, Any]] = []
    diags: list[dict[str, Any]] = []
    refits = plan(table, bundle, season)[part[0] :: part[1]]
    for n_refit, (as_of, tgt, train) in enumerate(refits):
        cm = c_mean_of(train, stat)
        d = design(train, stat)
        tx = train.filter(pl.col("xg").is_not_null()) if "xg" in train.columns else train[:0]
        d2 = design(tx, stat) if tx.height >= S2_MIN_ROWS else None
        posts: dict[str, tuple[dict[str, Arr], Index]] = {}
        last = n_refit == len(refits) - 1
        for v in VARIANTS:
            dv = d2 if v == "S2" else d
            info: dict[str, Any] = {"variant": v, "stat": stat.name, "bundle": bundle,
                                    "season": season, "as_of": as_of.isoformat()}  # fmt: skip
            if dv is None:
                diags.append({**info, "fitted": False, "ok": False,
                              "n_train": tx.height, "why": "too few rows with P's xG"})  # fmt: skip
                continue
            post, diag = fit(dv, v, cm)
            pp = ppc(post, dv)
            diag |= {**info, "fitted": True, "ppc": pp, "ppc_ok": pp["pass"],
                     "n_train": len(dv.y), "sigma_s": float(post["sigma_s"].mean()),
                     "sigma_d": float(post["sigma_d"].mean()),
                     "sigma_s_sd": float(post["sigma_s"].std()),
                     "sigma_d_sd": float(post["sigma_d"].std())}  # fmt: skip
            if v != "S0":
                diag |= {k: float(post[k].mean()) for k in TEAM_SCALES[FORM]}
            if v == "S2":
                diag["gamma"] = float(post["gamma"].mean())
            if last and v != "S0":
                alt = {str(s): fit(dv, v, cm, s)[0] for s in SENS_SCALES}
                sens = sensitivity(post, alt)
                diag |= {"sens": sens, "sens_ok": sens["pass"]}
            # D140: a refit passes on the inference gates and the prior sensitivity; the PPCs
            # are judged across refits in the gate (eval.stat_counts)
            diag["ok"] = bool(diag["gates_ok"] and diag.get("sens_ok", True))
            posts[v] = (post, dv.index)
            diags.append(diag)
        rows += score_refit(stat, posts, tgt, train, as_of)
        done = diags[-len(VARIANTS) :]
        print(f"  {as_of:%Y-%m-%d}: {len(d.y)} train rows, {tgt.height // 2} matches; "
              + "; ".join(f"{g['variant']} " + (f"rhat {g['rhat']:.3f} ppc "
                                                f"{'ok' if g['ppc_ok'] else 'FAIL'}"
                                                if g["fitted"] else "not fitted")
                          for g in done), flush=True)  # fmt: skip
        if on_refit is not None:
            on_refit(pl.DataFrame(rows), diags)
    return pl.DataFrame(rows), diags


# ------------------------------------------------------------------- D145's local check


def local_plan(table: pl.DataFrame, bundle: str,
               ) -> list[tuple[datetime, pl.DataFrame, pl.DataFrame]]:  # fmt: skip
    """D145: the first 28-day as-of of each of LOCAL_MONTHS in LOCAL_SEASON (before the dev
    seasons, read by no gate), with its next 28 days' matches and its training rows."""
    if LOCAL_SEASON in DEV or LOCAL_SEASON in HOLDOUT:
        raise ValueError("the local check's season must lie outside dev and the holdout")
    out, seen = [], set()
    for as_of, tgt, train in plan(table, bundle, LOCAL_SEASON):
        if as_of.month in LOCAL_MONTHS and as_of.month not in seen:
            seen.add(as_of.month)
            assert (tgt["season"] == LOCAL_SEASON).all()
            out.append((as_of, tgt, train))
    return out


def mean_totals(post: dict[str, Arr], ix: Index, tgt: pl.DataFrame, stat: Stat) -> pl.DataFrame:
    """Per target match: league, observed total and the forecast's mean total (the posterior
    predictive's, match term integrated)."""
    t = _pairs(tgt)
    if t.is_empty():
        return pl.DataFrame(schema={"league_id": pl.Int64, "obs": pl.Float64,
                                    "mean": pl.Float64})  # fmt: skip
    eta = target_eta(post, ix, t)
    rows = []
    for i in range(t.height // 2):
        joint, _, _ = match_pmfs(eta[2 * i], eta[2 * i + 1], post["sigma_s"], post["sigma_d"],
                                 stat.cap)  # fmt: skip
        tot = joint_total(joint).mean(axis=0)
        rows.append({"league_id": int(t["league_id"][2 * i]),
                     "obs": float(t[stat.column][2 * i] + t[stat.column][2 * i + 1]),
                     "mean": float(np.dot(np.arange(len(tot)), tot))})  # fmt: skip
    return pl.DataFrame(rows)


def within_slope(df: pl.DataFrame) -> float:
    """The slope of the observed total on the forecast's mean, both centred on their league
    (one season): 1 when matches the forecast calls high or low are as high or low."""
    c = df.with_columns((pl.col(k) - pl.col(k).mean().over("league_id")).alias(k)
                        for k in ("obs", "mean"))  # fmt: skip
    m, o = c["mean"].to_numpy(), c["obs"].to_numpy()
    return float(np.dot(m, o) / np.dot(m, m))


def prior_sd(scale: float = 1.0) -> float:
    """The sd of a HalfNormal(SIGMA_SD x scale) prior."""
    return float(SIGMA_SD * scale * np.sqrt(1 - 2 / np.pi))


def local_verdict(fits: list[dict[str, Any]], means: dict[str, pl.DataFrame]) -> dict[str, Any]:
    """D145's rule: for d145, gates at every fit, each PPC's median q within LOCAL_MEDIAN_Q,
    sigma_str and sigma_open identified at every fit, and the within-league slope at least
    LOCAL_SLOPE_MIN and above d140's."""
    new = [f for f in fits if f["form"] == "d145"]
    med = {k: float(np.median([f["ppc"][k]["q"] for f in new])) for k in ("disp_total", "corr")}
    slopes = {form: within_slope(df) for form, df in means.items()}
    out = {
        "fits": len(new),
        "gates": all(f["gates_ok"] for f in new),
        "median_q": med,
        "median_q_ok": all(LOCAL_MEDIAN_Q[0] <= q <= LOCAL_MEDIAN_Q[1] for q in med.values()),
        "identified": all(f["sd_ratio"][k] < 0.5 for f in new for k in TEAM_SCALES["d145"]),
        "slopes": slopes,
        "slope_ok": slopes["d145"] >= LOCAL_SLOPE_MIN and slopes["d145"] > slopes["d140"],
    }
    out["pass"] = bool(out["gates"] and out["median_q_ok"] and out["identified"]
                       and out["slope_ok"])  # fmt: skip
    return out


def local_check(table: pl.DataFrame, stat: Stat, bundles: Sequence[str], store: Any = None,
                ) -> dict[str, Any]:  # fmt: skip
    """D145's local check: S1 in each form on the same training rows at local_plan's as-ofs,
    each forecasting its next 28 days. No dev or holdout row is a target. With a store, each
    fit's record and mean totals are kept, and a rerun reuses them (resume after a stop)."""
    from adatta.adapters.storage import try_get

    fits: list[dict[str, Any]] = []
    parts: dict[str, list[pl.DataFrame]] = {f: [] for f in FORMS}
    for bundle in bundles:
        for as_of, tgt, train in local_plan(table, bundle):
            d = design(train, stat)
            for form in FORMS:
                key = f"{PREFIX}/local/d145/{stat.name}/{bundle}_{as_of:%Y%m%d}_{form}"
                rec = None if store is None else try_get(store, f"{key}.json")
                if rec is not None:
                    fits.append(json.loads(rec))
                    parts[form].append(pl.read_parquet(io.BytesIO(store.get(f"{key}.parquet"))))
                    print(f"  {bundle} {as_of:%Y-%m-%d} {form}: kept", flush=True)
                    continue
                post, diag = fit(d, "S1", c_mean_of(train, stat), form=form)
                pp = ppc(post, d)
                ratio = {k: float(post[k].std() / prior_sd()) for k in TEAM_SCALES[form]}
                parts[form].append(mean_totals(post, d.index, tgt, stat))
                fits.append({"bundle": bundle, "as_of": as_of.isoformat(), "form": form,
                             "gates_ok": diag["gates_ok"], "rhat": diag["rhat"],
                             "ess_bulk": diag["ess_bulk"], "fit_s": diag["fit_s"],
                             "ppc": {k: {"q": pp[k]["q"]} for k in ("disp_total", "corr")},
                             "scales": {k: float(post[k].mean()) for k in TEAM_SCALES[form]},
                             "sd_ratio": ratio, "matches": tgt.height // 2})  # fmt: skip
                print(f"  {bundle} {as_of:%Y-%m-%d} {form}: rhat {diag['rhat']:.4f}, "
                      f"q {pp['disp_total']['q']:.3f} / {pp['corr']['q']:.3f}, "
                      f"{diag['fit_s']} s", flush=True)  # fmt: skip
                if store is not None:
                    store.put(f"{key}.parquet", _parquet(parts[form][-1]))
                    store.put(f"{key}.json", json.dumps(fits[-1], default=str).encode())
    means = {f: pl.concat(v) for f, v in parts.items()}
    return {"fits": fits, "verdict": local_verdict(fits, means),
            "matches": means["d145"].height}  # fmt: skip


# --------------------------------------------------------------------------------- CLI


def _parquet(df: pl.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.write_parquet(buf, compression="zstd")
    return buf.getvalue()


def part_key(stat: str, bundle: str, season: int, part: tuple[int, int]) -> str:
    return f"{stat}/{bundle}_{season}_p{part[0]}of{part[1]}"


def load_pmfs(store: Any, run: str, bundles: Sequence[str], seasons: Sequence[int]
              ) -> pl.DataFrame:  # fmt: skip
    from adatta.adapters.storage import try_get
    from adatta.model import scorers as ms

    frames = []
    for b in bundles:
        for s in seasons:
            raw = try_get(store, ms.pmf_key(run, b, s))
            if raw is None:
                raise SystemExit(f"missing P pmf part {b} {s} of run {run}")
            frames.append(pl.read_parquet(io.BytesIO(raw))
                          .select("match_id", "team_id", "as_of", "pmf"))  # fmt: skip
    return pl.concat(frames)


def _collect(store: Any, run: str, stat: str, bundles: Sequence[str], parts: int,
             ) -> tuple[pl.DataFrame, list[dict[str, Any]]]:  # fmt: skip
    from adatta.adapters.storage import try_get

    preds, diags, missing = [], [], []
    for b in bundles:
        for s in DEV:
            for i in range(parts):
                key = f"{PREFIX}/parts/{run}/{part_key(stat, b, s, (i, parts))}"
                data = try_get(store, f"{key}.parquet")
                if data is None:
                    missing.append(key)
                    continue
                preds.append(pl.read_parquet(io.BytesIO(data)))
                diags += json.loads(store.get(f"{key}.json"))["diags"]
    if missing:
        raise SystemExit(f"missing parts: {len(missing)} (first {missing[0]})")
    return pl.concat([p for p in preds if p.height], how="diagonal"), diags


def main(argv: Sequence[str] | None = None) -> None:
    from adatta.adapters.storage import make_store, try_get
    from adatta.config import get_settings
    from adatta.eval import harness
    from adatta.eval import stat_counts as es
    from adatta.features import stats as fs

    p = argparse.ArgumentParser(prog="python -m adatta.model.stat_counts")
    p.add_argument("cmd", choices=("run", "assemble", "local"))
    p.add_argument("--stat", required=True, choices=sorted(STATS))
    p.add_argument("--bundle", default="")
    p.add_argument("--season", type=int, default=0)
    p.add_argument("--upload", default="")
    p.add_argument("--fetch", default="")
    p.add_argument("--table", default="latest")
    p.add_argument("--pmf", default=PMF_RUN)
    p.add_argument("--part", default="0/1")
    p.add_argument("--parts", type=int, default=1)
    args = p.parse_args(argv)
    stat = STATS[args.stat]
    store = make_store(get_settings())
    table, _, digest = fs.load_table(store, args.table)
    table = table.filter(~pl.col("season").is_in(list(HOLDOUT)))  # the holdout is never read
    bundles = list(harness.load_config().bundles)
    if args.cmd == "local":  # D145: before any CI run, on LOCAL_SEASON only
        out = local_check(table, stat, bundles, store)
        store.put(f"{PREFIX}/local/d145/{stat.name}.json", json.dumps(out, default=str).encode())
        print(json.dumps({"stats_table": digest, **out["verdict"], "matches": out["matches"]},
                         default=str, indent=1))  # fmt: skip
        return
    if args.cmd == "run":
        i, n = (int(x) for x in args.part.split("/"))
        pmfs = load_pmfs(store, args.pmf, [args.bundle], list(DEV))
        tb = with_xg(table, pmfs)
        pk = part_key(stat.name, args.bundle, args.season, (i, n))
        key = f"{PREFIX}/parts/{args.upload}/{pk}"

        def save(rows: pl.DataFrame, diags: list[dict[str, Any]]) -> None:
            store.put(f"{key}.parquet", _parquet(rows))
            meta = {"table": digest, "pmf": args.pmf, "diags": diags}
            store.put(f"{key}.json", json.dumps(meta, default=str).encode())

        rows, diags = run_part(tb, stat, args.bundle, args.season, (i, n), save)
        save(rows, diags)
        print(f"{stat.name} {args.bundle} {args.season} part {args.part}: "
              + ", ".join(f"{v} {sum(g['ok'] for g in diags if g['variant'] == v)}/"
                          f"{sum(g['variant'] == v for g in diags)} ok"
                          for v in VARIANTS))  # fmt: skip
        return
    marker = f"{PREFIX}/reports/{args.fetch}/{stat.name}/gate.json"
    if try_get(store, marker) is not None:
        raise SystemExit(f"{stat.name}'s dev gate for {args.fetch} is already read (once)")
    pred, diags = _collect(store, args.fetch, stat.name, bundles, args.parts)
    tb = with_xg(table, load_pmfs(store, args.pmf, bundles, list(DEV)))
    leak = es.leakage(tb, stat, bundles)
    v = es.gate(stat, pred, diags, leak)
    store.put(f"{PREFIX}/reports/{args.fetch}/{stat.name}/pred.parquet", _parquet(pred))
    store.put(marker, json.dumps(v, default=str).encode())
    print(es.markdown(stat, v, digest))


if __name__ == "__main__":
    main()
