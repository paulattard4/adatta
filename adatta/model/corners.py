"""P3b-4: corners as a total and a territory split (docs/PHASE3B_TASKS.md P3b-4, D77).

Per match i in league l, season s, home h, away a:

    T_i ~ NegBinomial(mu_i, phi),          log mu_i = c[l, s] + p[h] + p[a]
    H_i | T_i ~ BetaBinomial(T_i, pi_i, omega),  logit pi_i = s_l + t[h] - t[a] + g gamma_i

T the match's corners, H the home side's; the away side's is T - H, so the two sides are
negatively linked (territory) and each side's count spreads more than the total. p is a
team's pace (how many corners its matches produce), t its territory (its share of them),
gamma the game state: g_i the 90' margin from the home side, clipped to +-2 (K2's
training only; a forecast mixes over P's score matrix for the match, never the result).
c[l, s] = c_l + delta, delta ~ Normal(0, SEASON_SD) fixed (D67); sigma ~ HalfNormal(0.3 x
scale); c_l ~ Normal(log 9.7, 0.5); s_l ~ Normal(0.18, 0.3) (the dev means); gamma ~
Normal(0, 0.2 x scale); phi ~ Gamma(2, 0.1); omega ~ Gamma(2, 0.05). Variants, nested: K0
(levels), K1 (+ p, t), K2 (+ gamma). Fitted per bundle on the 730 days final by each
28-day dev Monday.

A refit failing (b) is redone once at REDO_TARGET_ACCEPT and REDO_DRAWS (D73's rule);
still failing, the next simpler variant's forecasts are used for that refit.

CLI (CI, model group; one backtest-type run at a time, never on a Monday):
  run      --bundle B --season S --part i/n --upload RUN [--table DIGEST] [--only ...]
  failing  --fetch RUN --parts N
  assemble --fetch RUN --parts N [--override REDO_RUN]
  run --draws ...  D83: K0 and K1 only, no prior sensitivity, each refit's draws kept
                   (corners/parts/RUN/KEY.draws.npz) for adatta.eval.corners_shrink
The repo is public: logs carry metrics only; per-match rows go to R2 (corners/...).
"""

from __future__ import annotations

import argparse
import io
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.special import betaln, gammaln

Arr = NDArray[np.float64]
IntArr = NDArray[np.int64]

PREFIX = "corners"
VARIANTS = ("K0", "K1", "K2")
FALLBACK = {"K2": "K1", "K1": "K0", "K0": "B_clim"}
WINDOW_DAYS = 730
GRID_DAYS = 28
LAG = timedelta(hours=3)
DRAWS, CHAINS, TARGET_ACCEPT, PRED_DRAWS = 1000, 4, 0.95, 200
REDO_TARGET_ACCEPT, REDO_DRAWS = 0.99, 4000
SEED = 20261129
CAP = 40  # match total 0..40
TOTAL_LINES = (8.5, 9.5, 10.5)
TEAM_LINES = (4.5,)
SIGMA_SD, C_MEAN, C_SD, S_MEAN, S_SD, GAMMA_SD = 0.3, float(np.log(9.7)), 0.5, 0.18, 0.3, 0.2
SEASON_SD = 0.1
MARGIN = 2  # game state clipped to +-2
DEV = (2019, 2020, 2021, 2022, 2023)
HOLDOUT = (2024, 2025)
SENS_SCALES = (0.5, 2.0)


@dataclass(frozen=True)
class Index:
    leagues: tuple[int, ...]
    ls: tuple[tuple[int, int], ...]
    teams: tuple[int, ...]


@dataclass(frozen=True)
class Design:
    total: IntArr
    home_c: IntArr
    ls: IntArr
    ls_league: IntArr
    league: IntArr
    home: IntArr
    away: IntArr
    margin: Arr
    index: Index


def design(train: pl.DataFrame) -> Design:
    leagues = tuple(sorted({int(x) for x in train["league_id"]}))
    ls = tuple(sorted({(int(a), int(b)) for a, b in zip(train["league_id"], train["season"],
                                                         strict=True)}))  # fmt: skip
    teams = tuple(sorted({int(x) for x in train["home"]} | {int(x) for x in train["away"]}))
    li, lsi = {x: i for i, x in enumerate(leagues)}, {x: i for i, x in enumerate(ls)}
    ti = {x: i for i, x in enumerate(teams)}
    ch, ca = train["ch"].to_numpy().astype(np.int64), train["ca"].to_numpy().astype(np.int64)
    return Design(
        total=ch + ca, home_c=ch,
        ls=np.array([lsi[(int(a), int(b))] for a, b in zip(train["league_id"], train["season"],
                                                           strict=True)], dtype=np.int64),
        ls_league=np.array([li[a] for a, _ in ls], dtype=np.int64),
        league=np.array([li[int(x)] for x in train["league_id"]], dtype=np.int64),
        home=np.array([ti[int(x)] for x in train["home"]], dtype=np.int64),
        away=np.array([ti[int(x)] for x in train["away"]], dtype=np.int64),
        margin=np.clip((train["hg"] - train["ag"]).to_numpy(), -MARGIN, MARGIN).astype(float),
        index=Index(leagues, ls, teams),
    )  # fmt: skip


def build(d: Design, variant: str, prior_scale: float = 1.0) -> Any:
    import pymc as pm
    import pytensor.tensor as pt

    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    k, ix = prior_scale, d.index
    with pm.Model() as model:
        c_l = pm.Normal("c_league", C_MEAN, C_SD, shape=len(ix.leagues))
        delta = pm.Normal("delta_ls", 0.0, SEASON_SD, shape=len(ix.ls))
        c_ls = pm.Deterministic("c_ls", c_l[d.ls_league] + delta)
        s_l = pm.Normal("s_league", S_MEAN, S_SD, shape=len(ix.leagues))
        log_mu = c_ls[d.ls]
        lp = s_l[d.league]
        if variant in ("K1", "K2"):
            s_p = pm.HalfNormal("sigma_pace", SIGMA_SD * k)
            s_t = pm.HalfNormal("sigma_terr", SIGMA_SD * k)
            z_p = pm.Normal("z_pace", 0.0, 1.0, shape=len(ix.teams))
            z_t = pm.Normal("z_terr", 0.0, 1.0, shape=len(ix.teams))
            log_mu = log_mu + s_p * (z_p[d.home] + z_p[d.away])
            lp = lp + s_t * (z_t[d.home] - z_t[d.away])
        if variant == "K2":
            gamma = pm.Normal("gamma", 0.0, GAMMA_SD * k)
            lp = lp + gamma * d.margin
        phi = pm.Gamma("phi", 2.0, 0.1)
        omega = pm.Gamma("omega", 2.0, 0.05)
        pi = pm.math.sigmoid(lp)
        pm.NegativeBinomial("T", mu=pt.exp(log_mu), alpha=phi, observed=d.total)
        pm.BetaBinomial("H", alpha=pi * omega, beta=(1.0 - pi) * omega, n=d.total,
                        observed=d.home_c)  # fmt: skip
    return model


def post_draws(idata: Any, variant: str, n: int = PRED_DRAWS) -> dict[str, Arr]:
    post = idata["posterior"]
    flat = {v: np.asarray(post[v].values).reshape(-1, *post[v].shape[2:])
            for v in post.data_vars}  # fmt: skip
    take = np.linspace(0, len(flat["phi"]) - 1, min(n, len(flat["phi"]))).astype(np.int64)
    f = {k: v[take] for k, v in flat.items()}
    out: dict[str, Arr] = {"c_league": f["c_league"].T, "c_ls": f["c_ls"].T,
                           "s_league": f["s_league"].T, "phi": f["phi"],
                           "omega": f["omega"]}  # fmt: skip
    if variant in ("K1", "K2"):
        out |= {"p": (f["z_pace"] * f["sigma_pace"][:, None]).T,
                "t": (f["z_terr"] * f["sigma_terr"][:, None]).T,
                "sigma_pace": f["sigma_pace"], "sigma_terr": f["sigma_terr"]}  # fmt: skip
    if variant == "K2":
        out["gamma"] = f["gamma"]
    return out


def fit(d: Design, variant: str, prior_scale: float = 1.0, seed: int = SEED,
        draws: int = DRAWS, chains: int = CHAINS, target_accept: float = TARGET_ACCEPT,
        ) -> tuple[dict[str, Arr], dict[str, Any]]:  # fmt: skip
    import pymc as pm

    from adatta.model import diagnostics as dg

    t0 = time.time()
    with build(d, variant, prior_scale):
        idata = pm.sample(draws=draws, tune=draws, chains=chains, nuts_sampler="numpyro",
                          random_seed=seed, target_accept=target_accept,
                          progressbar=False)  # fmt: skip
    conv = {c.name: c.value for c in dg.convergence(idata)}
    diag: dict[str, Any] = {"rhat": conv["rhat"], "ess_bulk": conv["ess_bulk"],
                            "ess_tail": conv["ess_tail"], "divergences": conv["divergences"],
                            "fit_s": round(time.time() - t0)}  # fmt: skip
    diag["gates_ok"] = bool(diag["rhat"] <= dg.RHAT_MAX and diag["ess_bulk"] >= dg.ESS_MIN
                            and diag["ess_tail"] >= dg.ESS_MIN
                            and diag["divergences"] <= dg.DIVERGENCES_MAX)  # fmt: skip
    return post_draws(idata, variant), diag


# --------------------------------------------------------------------- linear predictors


def train_lin(post: dict[str, Arr], d: Design) -> tuple[Arr, Arr]:
    """(rows, D) log mu and logit pi of the training rows (their own margins)."""
    lm = post["c_ls"][d.ls]
    lp = post["s_league"][d.league]
    if "p" in post:
        lm = lm + post["p"][d.home] + post["p"][d.away]
        lp = lp + post["t"][d.home] - post["t"][d.away]
    if "gamma" in post:
        lp = lp + post["gamma"][None, :] * d.margin[:, None]
    return np.asarray(lm), np.asarray(lp)


@dataclass(frozen=True)
class Parts:
    """(rows, D) parts of target matches' linear predictors: log mu = league + season +
    pace, logit pi = lp. D83 shrinks season and pace at prediction."""

    league: Arr
    season: Arr
    pace: Arr
    lp: Arr


def target_parts(post: dict[str, Arr], ix: Index, t: pl.DataFrame, seed: int = SEED) -> Parts:
    """An unseen team gets 0; an unseen league-season's season part is Normal(0,
    SEASON_SD) per draw (the league level plus the prior's deviation)."""
    rng = np.random.default_rng(seed)
    nd = len(post["phi"])
    li, lsi = {x: i for i, x in enumerate(ix.leagues)}, {x: i for i, x in enumerate(ix.ls)}
    ti = {x: i for i, x in enumerate(ix.teams)}
    lg_, se_, pa_, lp_ = (np.zeros((t.height, nd)) for _ in range(4))
    for k, r in enumerate(t.iter_rows(named=True)):
        key = (int(r["league_id"]), int(r["season"]))
        lg = li[key[0]]
        base = post["c_league"][lg]
        dev = (post["c_ls"][lsi[key]] - base if key in lsi
               else SEASON_SD * rng.standard_normal(nd))  # fmt: skip
        pace, p = 0.0, post["s_league"][lg]
        if "p" in post:
            h, a = ti.get(int(r["home"])), ti.get(int(r["away"]))
            ph = post["p"][h] if h is not None else 0.0
            pa = post["p"][a] if a is not None else 0.0
            th = post["t"][h] if h is not None else 0.0
            ta = post["t"][a] if a is not None else 0.0
            pace, p = ph + pa, p + th - ta
        lg_[k], se_[k], pa_[k], lp_[k] = base, dev, pace, p
    return Parts(lg_, se_, pa_, lp_)


def target_lin(post: dict[str, Arr], ix: Index, t: pl.DataFrame,
               seed: int = SEED) -> tuple[Arr, Arr]:  # fmt: skip
    """(rows, D) log mu and logit pi of target matches before game state."""
    q = target_parts(post, ix, t, seed)
    return q.league + q.season + q.pace, q.lp


# -------------------------------------------------------------------------- the joint


def nb_pmf(mu: Arr, phi: Arr) -> Arr:
    """(D, CAP + 1) NB probabilities of the total."""
    k = np.arange(CAP + 1, dtype=np.float64)
    m, f = mu[:, None], phi[:, None]
    lp = (gammaln(k + f) - gammaln(f) - gammaln(k + 1) + f * np.log(f / (f + m))
          + k * np.log(m / (f + m)))  # fmt: skip
    return np.asarray(np.exp(lp))


def split_pmf(pi: Arr, omega: Arr) -> Arr:
    """(D, CAP + 1, CAP + 1) P(home = h | total = T), BetaBinomial(T, pi, omega); zero for
    h > T."""
    t = np.arange(CAP + 1, dtype=np.float64)[None, :, None]
    h = np.arange(CAP + 1, dtype=np.float64)[None, None, :]
    a, b = (pi * omega)[:, None, None], ((1 - pi) * omega)[:, None, None]
    ok = h <= t
    hh, rest = np.where(ok, h, 0.0), np.where(ok, t - h, 0.0)
    lp = (gammaln(t + 1) - gammaln(hh + 1) - gammaln(rest + 1) + betaln(hh + a, rest + b)
          - betaln(a, b))  # fmt: skip
    return np.asarray(np.where(ok, np.exp(lp), 0.0))


def match_joint(lm: Arr, lp: Arr, post: dict[str, Arr], margin_p: Arr | None = None) -> Arr:
    """(CAP + 1, CAP + 1) posterior-mean P(total = T, home = h) of one match from its (D,)
    linear predictors. K2 (`gamma` in post) mixes over the home margin's distribution
    `margin_p` (5 values, -2..+2, from P's score matrix); without it the margin is 0."""
    tot = nb_pmf(np.exp(lm), post["phi"])  # (D, T)
    if "gamma" not in post:
        sp = split_pmf(1 / (1 + np.exp(-lp)), post["omega"])
        return np.asarray((tot[:, :, None] * sp).mean(axis=0))
    weights = margin_p if margin_p is not None else np.eye(2 * MARGIN + 1)[MARGIN]
    out = np.zeros((CAP + 1, CAP + 1))
    for g, w in zip(range(-MARGIN, MARGIN + 1), weights, strict=True):
        if w <= 0:
            continue
        sp = split_pmf(1 / (1 + np.exp(-(lp + post["gamma"] * g))), post["omega"])
        out += w * (tot[:, :, None] * sp).mean(axis=0)
    return out


def margin_dist(matrix: Sequence[float]) -> Arr:
    """The home margin's distribution, clipped to +-MARGIN, from a row-major score matrix."""
    n = int(round(np.sqrt(len(matrix))))
    m = np.asarray(matrix, dtype=np.float64).reshape(n, n)
    i, j = np.indices(m.shape)
    g = np.clip(i - j, -MARGIN, MARGIN)
    out = np.array([m[g == k].sum() for k in range(-MARGIN, MARGIN + 1)], dtype=np.float64)
    return np.asarray(out / out.sum())


# ---------------------------------------------------------------------------- scoring


def _ll(q: float, hit: bool) -> float:
    q = min(max(q, 1e-12), 1 - 1e-12)
    return float(-np.log(q if hit else 1 - q))


def score(joint: Arr, ch: int, ca: int) -> dict[str, float]:
    """A match's scores from its joint (total, home): total-corners RPS (discrete CRPS over
    0..CAP), log score, O/U total, corners 1X2 and team O/U log losses."""
    tot = joint.sum(axis=1)
    y = ch + ca
    k = np.arange(CAP + 1)
    out = {"rps_total": float(np.sum((np.cumsum(tot) - (k >= y)) ** 2)),
           "logs_total": float(-np.log(max(tot[y] if y <= CAP else 0.0, 1e-12))),
           "tail": float(1.0 - tot.sum())}  # fmt: skip
    for line in TOTAL_LINES:
        q = float(tot[int(np.floor(line)) + 1 :].sum())
        out[f"p_over_{line}"], out[f"ll_over_{line}"] = q, _ll(q, y > line)
    t, h = np.indices(joint.shape)
    a = t - h
    p1x2 = np.array([joint[h > a].sum(), joint[(h == a) & (h <= t)].sum(), joint[h < a].sum()])
    p1x2 = p1x2 / p1x2.sum()
    o = 0 if ch > ca else 1 if ch == ca else 2
    out |= {"p_h": float(p1x2[0]), "p_d": float(p1x2[1]), "p_a": float(p1x2[2]),
            "ll_1x2": float(-np.log(max(p1x2[o], 1e-12)))}  # fmt: skip
    for line in TEAM_LINES:
        ph, pa = float(joint[h > line].sum()), float(joint[(a > line) & (h <= t)].sum())
        out[f"ll_team_{line}"] = 0.5 * (_ll(ph, ch > line) + _ll(pa, ca > line))
        out[f"p_home_{line}"], out[f"p_away_{line}"] = ph, pa
    return out


def climatology(train: pl.DataFrame) -> dict[int, tuple[Arr, float]]:
    """B_clim per league: the training window's total frequencies (0.5 pseudo per value)
    and the home share of corners."""
    out = {}
    for (lg,), g in train.group_by(["league_id"]):
        tot = np.clip((g["ch"] + g["ca"]).to_numpy(), 0, CAP)
        c = np.bincount(tot, minlength=CAP + 1) + 0.5
        hc, ac = float(np.sum(g["ch"].to_numpy())), float(np.sum(g["ca"].to_numpy()))
        share = hc / max(hc + ac, 1.0)
        out[int(lg)] = (c / c.sum(), share)
    return out


def clim_joint(pt: Arr, share: float) -> Arr:
    """B_clim's joint: the empirical total, split Binomial(T, share)."""
    from scipy.stats import binom

    t = np.arange(CAP + 1)[:, None]
    h = np.arange(CAP + 1)[None, :]
    return np.asarray(pt[:, None] * np.where(h <= t, binom.pmf(h, t, share), 0.0))


# ------------------------------------------------------------------------ PPC and checks


def ppc(post: dict[str, Arr], d: Design, seed: int = SEED, n: int = 200) -> dict[str, Any]:
    """Total-corners dispersion and the teams' correlation against the posterior
    predictive (D77 (b): both gating, inside their 95% bands)."""
    rng = np.random.default_rng(seed)
    cols = np.linspace(0, len(post["phi"]) - 1, min(n, len(post["phi"]))).astype(np.int64)
    lm, lp = train_lin(post, d)
    mu, pi = np.exp(lm[:, cols]), 1 / (1 + np.exp(-lp[:, cols]))
    phi, om = post["phi"][cols][None, :], post["omega"][cols][None, :]
    tot = rng.poisson(rng.gamma(phi, mu / phi))
    share = rng.beta(pi * om, (1 - pi) * om)
    hr = rng.binomial(tot, share)
    ar = tot - hr

    def disp(x: NDArray[Any]) -> NDArray[Any]:
        return x.var(axis=0) / x.mean(axis=0)

    y_t = d.total.astype(float)
    obs_d = float(y_t.var() / y_t.mean())
    sims_d = disp(tot.astype(float))
    obs_c = float(np.corrcoef(d.home_c, d.total - d.home_c)[0, 1])
    sims_c = np.array([np.corrcoef(hr[:, j], ar[:, j])[0, 1] for j in range(hr.shape[1])])
    q_d, q_c = float((sims_d <= obs_d).mean()), float((sims_c <= obs_c).mean())
    out: dict[str, Any] = {"disp_total": {"obs": obs_d, "q": q_d, "pass": 0.025 <= q_d <= 0.975},
           "corr": {"obs": obs_c, "rep_mean": float(sims_c.mean()), "q": q_c,
                    "pass": 0.025 <= q_c <= 0.975}}  # fmt: skip
    out["pass"] = out["disp_total"]["pass"] and out["corr"]["pass"]
    return out


def sensitivity(base: dict[str, Arr], alt: dict[str, dict[str, Arr]]) -> dict[str, Any]:
    """The largest move of a team's territory or pace mean under the scaled priors, in
    posterior sds at scale 1 (the check: < 1 sd)."""
    from adatta.model import diagnostics as dg

    worst = {}
    for s, p in alt.items():
        w = 0.0
        for k in ("t", "p"):
            m, sd = base[k].mean(axis=1), np.maximum(base[k].std(axis=1), 1e-12)
            w = max(w, float(np.max(np.abs(p[k].mean(axis=1) - m) / sd)))
        worst[s] = w
    return {"worst": worst, "pass": all(v < dg.SENS_SHIFT_SD for v in worst.values())}


# ---------------------------------------------------------------------------- the run


def plan(table: pl.DataFrame, bundle: str, season: int
         ) -> list[tuple[datetime, pl.DataFrame, pl.DataFrame]]:  # fmt: skip
    """(as_of, target matches, training matches) on the 28-day Mondays of a bundle-season."""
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


Fitted = tuple[dict[str, Arr], dict[str, Any]]


def fit_variant(d: Design, v: str, redo: bool, fitter: Any = None,
                sens: bool = True) -> Fitted:  # fmt: skip
    f = fitter or fit
    kw: dict[str, Any] = {"draws": REDO_DRAWS, "target_accept": REDO_TARGET_ACCEPT} if redo else {}
    post, diag = f(d, v, **kw)
    pp = ppc(post, d)
    diag |= {"ppc": pp, "ppc_ok": pp["pass"], "variant": v, "redone": redo}
    if v != "K0" and sens:
        sv = sensitivity(post, {str(s): f(d, v, s)[0] for s in SENS_SCALES})
        diag |= {"sens": sv, "sens_ok": sv["pass"]}
    diag |= {"phi": float(post["phi"].mean()), "omega": float(post["omega"].mean())}
    if "gamma" in post:
        diag["gamma"] = float(post["gamma"].mean())
    diag["ok"] = bool(diag["gates_ok"] and diag["ppc_ok"] and diag.get("sens_ok", True))
    return post, diag


def margins_from_p(df: pl.DataFrame, leagues: list[int], bundle: str, as_of: datetime,
                   match_ids: list[int], store: Any) -> dict[int, Arr]:  # fmt: skip
    """K2's mixing weights: each target's home-margin distribution from P's refit as of the
    same Monday (its cached weekly dev refit; fitted if missing)."""
    from adatta.adapters.storage import try_get
    from adatta.eval import harness
    from adatta.model import backtest as bt
    from adatta.model import team_strength as ts

    cfg = harness.load_config()
    P = bt.production_spec(cfg)
    h = bt.fit_hash(P)
    fd = ts.prepare(df, leagues, as_of, cfg.lookback_days, cfg.result_available_after_hours)
    raw = try_get(store, bt.cache_key(h, bundle, as_of))
    if raw is not None:
        draws, _ = bt.decode(raw)
    else:
        draws, diag = bt.nuts_fitter(P, train_means=True)(fd, P.seed)
        store.put(bt.cache_key(h, bundle, as_of), bt.encode(draws, diag))
    targets = df.filter(pl.col("match_id").is_in(match_ids))
    scored = bt.score_targets(draws, fd, targets, cfg.max_goals, matrix=True)
    return {int(r["match_id"]): margin_dist(s["matrix"])
            for r, s in zip(targets.iter_rows(named=True), scored, strict=True)}  # fmt: skip


def score_refit(posts: dict[str, dict[str, Arr]], ix: Index, tgt: pl.DataFrame,
                clim: dict[int, tuple[Arr, float]], as_of: datetime,
                margins: dict[int, Arr]) -> list[dict[str, Any]]:  # fmt: skip
    rows: list[dict[str, Any]] = []
    base: list[dict[str, Any]] = [{"match_id": int(r["match_id"]), "league_id": int(r["league_id"]),
             "season": int(r["season"]), "as_of": as_of, "ch": int(r["ch"]), "ca": int(r["ca"])}
            for r in tgt.iter_rows(named=True)]  # fmt: skip
    for b in base:
        pt, share = clim[b["league_id"]]
        rows.append({**b, "model": "B_clim", **score(clim_joint(pt, share), b["ch"], b["ca"])})
    for v, post in posts.items():
        lm, lp = target_lin(post, ix, tgt)
        for i, b in enumerate(base):
            mp = margins.get(b["match_id"]) if v == "K2" else None
            if v == "K2" and mp is None:
                continue  # no P forecast for the match: K2 has no row (rule 8)
            j = match_joint(lm[i], lp[i], post, mp)
            rows.append({**b, "model": v, **score(j, b["ch"], b["ca"])})
    return rows


def run_part(table: pl.DataFrame, df: pl.DataFrame | None, leagues: list[int], bundle: str,
             season: int, store: Any, part: tuple[int, int] = (0, 1),
             only: dict[str, set[str]] | None = None, on_refit: Any = None,
             fitter: Any = None, variants: Sequence[str] = VARIANTS, sens: bool = True,
             on_post: Any = None) -> tuple[pl.DataFrame, list[dict[str, Any]]]:  # fmt: skip
    """B_clim, K0, K1, K2 on one dev bundle-season (every part[1]-th refit from part[0]);
    `only` (as_of isoformat -> variants) redoes just those, once (D73's rule). D83's
    draws stage: `variants` K0 and K1, no prior sensitivity, `on_post(as_of, variant,
    post, index)` keeping each refit's thinned draws."""
    if season in HOLDOUT or season not in DEV:
        raise ValueError(f"season {season} is not a dev season")
    rows: list[dict[str, Any]] = []
    diags: list[dict[str, Any]] = []
    for as_of, tgt, train in plan(table, bundle, season)[part[0] :: part[1]]:
        want = set(variants) if only is None else only.get(as_of.isoformat(), set())
        todo = tuple(v for v in VARIANTS if v in want)
        if not todo:
            continue
        d = design(train)
        posts: dict[str, dict[str, Arr]] = {}
        for v in todo:
            post, diag = fit_variant(d, v, only is not None, fitter, sens)
            if on_post is not None:
                on_post(as_of, v, post, d.index)
            diag |= {"bundle": bundle, "season": season, "as_of": as_of.isoformat(),
                     "n_train": len(d.total)}  # fmt: skip
            posts[v] = post
            diags.append(diag)
        margins = (margins_from_p(df, leagues, bundle, as_of, tgt["match_id"].to_list(), store)
                   if "K2" in posts and df is not None else {})  # fmt: skip
        scored = score_refit(posts, d.index, tgt, climatology(train), as_of, margins)
        rows += scored if only is None else [r for r in scored if r["model"] != "B_clim"]
        print(f"  {as_of:%Y-%m-%d}: {len(d.total)} train, {tgt.height} targets; "
              + "; ".join(f"{g['variant']} rhat {g['rhat']:.3f} div {g['divergences']:.0f} "
                          f"ppc {'ok' if g['ppc_ok'] else 'FAIL'}"
                          f"{' (redone)' if g['redone'] else ''}"
                          for g in diags[-len(todo):]), flush=True)  # fmt: skip
        if on_refit is not None:
            on_refit(pl.DataFrame(rows), diags)
    return pl.DataFrame(rows), diags


# --------------------------------------------------------------------------- the CLI


def _parquet(df: pl.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.write_parquet(buf, compression="zstd")
    return buf.getvalue()


DRAWS_VARIANTS = ("K0", "K1")  # D83: K2 stayed out of P3b-4


def pack_posts(posts: dict[tuple[str, str], dict[str, Arr]],
               index: dict[str, Index]) -> bytes:  # fmt: skip
    """Each refit's thinned draws (D83), keyed (as_of isoformat, variant), with its index."""
    arrays = {f"{a}|{v}|{k}": x for (a, v), post in posts.items() for k, x in post.items()}
    meta = {a: {"leagues": list(ix.leagues), "ls": [list(x) for x in ix.ls],
                "teams": list(ix.teams)} for a, ix in index.items()}  # fmt: skip
    buf = io.BytesIO()
    arrays["__index__"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    np.savez_compressed(buf, **arrays)  # type: ignore[arg-type]
    return buf.getvalue()


def unpack_posts(raw: bytes) -> tuple[dict[tuple[str, str], dict[str, Arr]], dict[str, Index]]:
    z = np.load(io.BytesIO(raw))
    meta = json.loads(bytes(z["__index__"]).decode())
    index = {a: Index(tuple(m["leagues"]), tuple(tuple(x) for x in m["ls"]), tuple(m["teams"]))
             for a, m in meta.items()}  # fmt: skip
    posts: dict[tuple[str, str], dict[str, Arr]] = {}
    for name in z.files:
        if name == "__index__":
            continue
        a, v, k = name.split("|")
        posts.setdefault((a, v), {})[k] = np.asarray(z[name])
    return posts, index


def part_key(bundle: str, season: int, part: tuple[int, int]) -> str:
    return f"{bundle}_{season}_p{part[0]}of{part[1]}"


def part_keys(bundles: Sequence[str], seasons: Sequence[int], n: int) -> list[str]:
    return [part_key(b, s, (i, n)) for b in bundles for s in seasons for i in range(n)]


def failing(store: Any, run: str, bundles: Sequence[str], n: int) -> list[dict[str, Any]]:
    out = []
    for b in bundles:
        for s in DEV:
            for i in range(n):
                diags = json.loads(
                    store.get(f"{PREFIX}/parts/{run}/{part_key(b, s, (i, n))}.json")
                )["diags"]
                bad = sorted(f"{g['variant']}@{g['as_of']}" for g in diags if not g["ok"])
                if bad:
                    out.append(
                        {"bundle": b, "season": s, "part": f"{i}/{n}", "only": ";".join(bad)}
                    )
    return out


def parse_only(text: str) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for item in filter(None, text.split(";")):
        v, t = item.split("@", 1)
        out.setdefault(t, set()).add(v)
    return out


def collect(store: Any, run: str, keys: Sequence[str], override: str = ""
            ) -> tuple[pl.DataFrame, list[dict[str, Any]]]:  # fmt: skip
    """All parts of a run; a redo run's (variant, refit) pairs replace the base's."""
    from adatta.adapters.storage import try_get

    preds, diags = [], []
    for k in keys:
        rows = pl.read_parquet(io.BytesIO(store.get(f"{PREFIX}/parts/{run}/{k}.parquet")))
        dg = json.loads(store.get(f"{PREFIX}/parts/{run}/{k}.json"))["diags"]
        o = try_get(store, f"{PREFIX}/parts/{override}/{k}.json") if override else None
        if o is not None:
            od = json.loads(o)["diags"]
            orows = pl.read_parquet(io.BytesIO(store.get(f"{PREFIX}/parts/{override}/{k}.parquet")))
            redone = {(g["variant"], g["as_of"]) for g in od}
            gone = pl.DataFrame(
                [(v, datetime.fromisoformat(t)) for v, t in redone],
                orient="row",
                schema={"model": pl.Utf8, "as_of": rows.schema["as_of"]},
            )
            rows = (
                pl.concat(
                    [
                        rows.join(gone, on=["model", "as_of"], how="anti"),
                        orows.select(rows.columns),
                    ],
                    how="diagonal",
                )
                if orows.height
                else rows
            )
            dg = [g for g in dg if (g["variant"], g["as_of"]) not in redone] + od
        preds.append(rows)
        diags += dg
    return pl.concat(preds, how="diagonal"), diags


def main(argv: Sequence[str] | None = None) -> None:
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.eval import corners as ek
    from adatta.eval import harness
    from adatta.features import corners as fk

    p = argparse.ArgumentParser(prog="python -m adatta.model.corners")
    p.add_argument("cmd", choices=("run", "failing", "assemble"))
    p.add_argument("--bundle", default="")
    p.add_argument("--season", type=int, default=0)
    p.add_argument("--part", default="0/1")
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--upload", default="")
    p.add_argument("--fetch", default="")
    p.add_argument("--override", default="")
    p.add_argument("--only", default="")
    p.add_argument("--table", default="latest")
    p.add_argument(
        "--draws",
        action="store_true",
        help="D83: K0 and K1 only, no prior sensitivity, each refit's draws kept",
    )
    args = p.parse_args(argv)
    store = make_store(get_settings())
    table, _, digest = fk.load_table(store, args.table)
    cfg = harness.load_config()
    bundles = list(cfg.bundles)
    if args.cmd == "run":
        from adatta.model import backtest as bt

        i, n = (int(x) for x in args.part.split("/"))
        leagues = cfg.bundles[args.bundle]
        df = None if args.draws else bt._load(leagues, xg=True)  # K2's margins only
        key = f"{PREFIX}/parts/{args.upload}/{part_key(args.bundle, args.season, (i, n))}"
        kept: dict[tuple[str, str], dict[str, Arr]] = {}
        index: dict[str, Index] = {}

        def keep(as_of: datetime, v: str, post: dict[str, Arr], ix: Index) -> None:
            kept[(as_of.isoformat(), v)] = post
            index[as_of.isoformat()] = ix

        def save(rows: pl.DataFrame, diags: list[dict[str, Any]]) -> None:
            store.put(f"{key}.parquet", _parquet(rows))
            store.put(f"{key}.json", json.dumps({"table": digest, "diags": diags},
                                                default=str).encode())  # fmt: skip
            if args.draws:
                store.put(f"{key}.draws.npz", pack_posts(kept, index))

        only = parse_only(args.only) if args.only else None
        rows, diags = run_part(
            table, df, leagues, args.bundle, args.season, store, (i, n), only, save,
            variants=DRAWS_VARIANTS if args.draws else VARIANTS, sens=not args.draws,
            on_post=keep if args.draws else None)  # fmt: skip
        save(rows, diags)
        print(
            f"{args.bundle} {args.season} part {args.part}: "
            + ", ".join(
                f"{v} {sum(g['ok'] for g in diags if g['variant'] == v)}"
                f"/{sum(g['variant'] == v for g in diags)}"
                for v in VARIANTS
            )
        )
    elif args.cmd == "failing":
        print(json.dumps(failing(store, args.fetch, bundles, args.parts)))
    else:
        pred, diags = collect(store, args.fetch, part_keys(bundles, DEV, args.parts),
                              args.override)  # fmt: skip
        v = ek.gate(pred, diags)
        report = args.override or args.fetch
        store.put(f"{PREFIX}/reports/{report}/pred.parquet", _parquet(pred))
        store.put(f"{PREFIX}/reports/{report}/gate.json", json.dumps(v, default=str).encode())
        print(ek.markdown(v, digest))


if __name__ == "__main__":
    main()
