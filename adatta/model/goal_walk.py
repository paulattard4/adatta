"""D123 A: the league goal level as a monthly random walk inside the production model
(docs/PHASE1B_TASKS.md section 11, part A; dev acceptance config/goal_walk_dev.yml).

The production model P (`team_strength.build`, strength_open with xG) with one change:
`mu_league[l]` becomes `level[l, m]`, a Gaussian random walk by calendar month per league,

    level[l, 0] = mu_league_start[l] ~ Normal(log 1.35, 0.3)        (today's prior)
    level[l, m] = level[l, m - 1] + sigma_level[l] * z[l, m],  z ~ Normal(0, 1)
    sigma_level[l] ~ HalfNormal(0.03)

and each training match reads its league's level in its month. Everything else is P's:
strength and openness (zero-sum over teams at every step, so the level is identified apart
from them), home terms, rho and kappa per league, the xG likelihood. The deterministic
`mu_league` is the level in the as-of's month, so prediction (`ts.rates_from_draws`), the
backtest's scoring and the fit cache read it exactly as they read P's static level.

A training match's month is its weekly step's: the calendar month of the step's Thursday
(the step's middle day), so the walk follows the same grid as the strength walk. Months with
no matches (summer, winter breaks) drift on the prior.

`team_strength.py` is part of every fit hash, so this module copies P's build instead of
changing it; `build(walk=False)` is P exactly (tests/test_goal_walk_model.py compares the
two log densities). The walk's specs hash this file too (`backtest.config_hash`).
Only `month_index`, `leaks` and `check_spec` work without the model group (D13).
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from adatta.model import dixon_coles as dc
from adatta.model import team_strength as ts

IntArr = NDArray[np.int64]
WALK_SD = 0.03  # sigma_level's HalfNormal scale (D123, fixed before building)
FILE = "adatta/model/goal_walk.py"
HEADLINE = ("mu_league", "sigma_level", "h_league", "sigma_strength", "sigma_open",
            "sigma_walk", "sigma_home", "rho", "kappa")  # fmt: skip


def month_index(fd: ts.FitData) -> tuple[IntArr, int]:
    """Per weekly step, its calendar month counted from the window's first; and the number
    of months (the last step's month is the as-of's)."""
    mids = [fd.start + timedelta(days=7 * s + 3) for s in range(fd.n_steps)]
    ym = np.array([d.year * 12 + d.month - 1 for d in mids], dtype=np.int64)
    idx = ym - ym[0]
    return idx, int(idx[-1]) + 1


def check_spec(spec: Any) -> None:
    """The walk is built on P only: strength_open with xG and nothing else switched on."""
    other = (spec.shifts or spec.form or spec.manager or spec.lineup or spec.cups
             or spec.warm or bool(spec.groups))  # fmt: skip
    if spec.structure != "strength_open" or not spec.xg or other:
        raise ValueError("the goal walk is P (strength_open, xG) plus the walk, nothing else")


def build(fd: ts.FitData, prior_scale: float = 1.0, walk_scale: float = 1.0,
          walk: bool = True) -> Any:  # fmt: skip
    """P with the monthly level walk. `walk_scale` multiplies sigma_level's scale only (the
    acceptance's prior-sensitivity check uses 0.5 and 2); `prior_scale` every prior scale,
    as in P. `walk=False` builds P itself."""
    import pymc as pm
    import pytensor.tensor as pt

    month, n_months = month_index(fd)
    coords = {"team": fd.team_ids.tolist(), "step": list(range(fd.n_steps)),
              "league": fd.leagues, "month": list(range(n_months))}  # fmt: skip
    k = prior_scale
    with pm.Model(coords=coords) as model:
        if walk:
            start = pm.Normal("mu_league_start", ts.LOG_BASE_RATE, 0.3 * k, dims="league")
            sigma_level = pm.HalfNormal("sigma_level", WALK_SD * walk_scale * k, dims="league")
            if n_months > 1:
                z = pm.Normal("level_z", 0.0, 1.0, shape=(len(fd.leagues), n_months - 1))
                steps = pt.cumsum(z * sigma_level[:, None], axis=1)
                level = start[:, None] + pt.concatenate(
                    [pt.zeros((len(fd.leagues), 1)), steps], axis=1
                )
            else:
                level = start[:, None]
            pm.Deterministic("mu_league", level[:, -1], dims="league")
            row_level = level[fd.league, month[fd.step]]
        else:
            mu_league = pm.Normal("mu_league", ts.LOG_BASE_RATE, 0.3 * k, dims="league")
            row_level = mu_league[fd.league]
        # From here on, P's strength_open build with xG (team_strength.build), unchanged.
        sigma_a = pm.HalfNormal("sigma_strength", 0.5 * k)
        sigma_b = pm.HalfNormal("sigma_open", 0.5 * k)
        sigma_walk = pm.HalfNormal("sigma_walk", 0.15 * k)
        sigma_home = pm.HalfNormal("sigma_home", 0.3 * k)
        h_league = pm.Normal("h_league", 0.25, 0.2 * k, dims="league")
        h_team = pm.Normal("h_team", 0.0, 1.0, dims="team")
        rho = pm.Uniform("rho", -0.2, 0.2, dims="league")
        kappa = pm.Normal("kappa", 0.0, 0.5 * k, dims="league")
        reset = pt.where(pt.as_tensor(fd.season_start), pt.sqrt(1.0 + ts.RESET_WEEKS), 1.0)
        z0 = pm.ZeroSumNormal("strength_z0", 1.0, dims="team")
        zs = pm.ZeroSumNormal("strength_z", 1.0, dims=("step", "team"))
        strength = z0[None, :] * sigma_a + pt.cumsum(zs * (sigma_walk * reset)[:, None], axis=0)
        openness = (pm.ZeroSumNormal("open_z0", 1.0, dims="team") * sigma_b)[None, :]
        attack = (strength + openness) / np.sqrt(2.0)
        defence = (strength - openness) / np.sqrt(2.0)
        pm.Deterministic("attack_last", attack[-1], dims="team")
        pm.Deterministic("defence_last", defence[-1], dims="team")
        home = h_league[fd.league] + sigma_home * h_team[fd.home]
        log_lam = (row_level + home + attack[fd.step, fd.home]
                   - defence[fd.step, fd.away])  # fmt: skip
        log_mu = row_level + attack[fd.step, fd.away] - defence[fd.step, fd.home]
        lam, mu_ = pt.exp(log_lam), pt.exp(log_mu)
        pm.Poisson("home_goals", lam, observed=fd.hg)
        pm.Poisson("away_goals", mu_, observed=fd.ag)
        ts.xg_likelihood(fd, lam, mu_, k)
        hg, ag = fd.hg, fd.ag
        rho = rho[fd.league]
        tau = pt.switch(
            (hg == 0) & (ag == 0), 1 - lam * mu_ * rho,
            pt.switch((hg == 0) & (ag == 1), 1 + lam * rho,
                      pt.switch((hg == 1) & (ag == 0), 1 + mu_ * rho,
                                pt.switch((hg == 1) & (ag == 1), 1 - rho, 1.0))),
        )  # fmt: skip
        pm.Potential("dixon_coles", pt.sum(pt.log(pt.maximum(tau, 1e-10))))
        kap = kappa[fd.league]
        p_draw = dc.draw_mass(lam, mu_, rho, pt)
        log_w = kap * (hg == ag) - pt.log1p(pt.expm1(kap) * p_draw)
        pm.Potential("draw_inflation", pt.sum(log_w))
    return model


def sample(fd: ts.FitData, seed: int, *, prior_scale: float = 1.0, walk_scale: float = 1.0,
           draws: int = 1000, chains: int = 4, target_accept: float = 0.95,
           tune: int | None = None) -> Any:  # fmt: skip
    """NUTS via NumPyro with P's settings (`ts.sample`), posterior predictive included."""
    import pymc as pm

    with build(fd, prior_scale, walk_scale):
        idata = pm.sample(
            draws=draws, tune=draws if tune is None else tune, chains=chains,
            nuts_sampler="numpyro", random_seed=seed, target_accept=target_accept,
            progressbar=False,
        )  # fmt: skip
        pm.sample_posterior_predictive(idata, extend_inferencedata=True, random_seed=seed,
                                       progressbar=False)  # fmt: skip
    return idata


def members(fd: ts.FitData, league: int) -> IntArr:
    """A league's teams in the window's last 52 weeks (as `ts.rates_from_draws`)."""
    sel = (fd.league == league) & (fd.step > fd.step.max() - 52)
    return np.unique(np.concatenate([fd.home[sel], fd.away[sel]]))


def identifiability(post: Any, fd: ts.FitData) -> list[float]:
    """Per league: the posterior correlation of its as-of level with its teams' mean attack
    (check 6; |corr| must stay at most 0.9)."""
    from adatta.model import diagnostics as dg

    att, mu_l = post["attack_last"].values, post["mu_league"].values
    return [dg.identifiability(mu_l[li], att[members(fd, li)].mean(0), str(lid)).value
            for li, lid in enumerate(fd.leagues)]  # fmt: skip


def diag(idata: Any, fd: ts.FitData) -> dict[str, float]:
    """Metrics a refit adds to the backtest's diagnostics (no data)."""
    post = ts.stacked(idata)
    corr = identifiability(post, fd)
    sl = post["sigma_level"].values.mean(axis=-1)
    return {"ident_corr_max": float(np.max(np.abs(corr))), "sigma_level_max": float(sl.max()),
            "sigma_level_min": float(sl.min())}  # fmt: skip


def leaks(df: pl.DataFrame, leagues: list[int], as_of: datetime, lookback_days: int,
          lag_hours: float) -> bool:  # fmt: skip
    """Check 7: whether a refit's training data (and so its level path) moves when every
    score and xG not final by the as-of is changed, or its months run past the as-of's."""
    late = pl.col("kickoff") + timedelta(hours=lag_hours) > as_of
    changed = df.with_columns(
        hg=pl.when(late).then(99).otherwise(pl.col("hg")),
        ag=pl.when(late).then(99).otherwise(pl.col("ag")),
        **{c: pl.when(late).then(99.0).otherwise(pl.col(c))
           for c in ("xg_home", "xg_away") if c in df.columns},
    )  # fmt: skip
    a = ts.prepare(df, leagues, as_of, lookback_days, lag_hours)
    b = ts.prepare(changed, leagues, as_of, lookback_days, lag_hours)
    same = all(np.array_equal(getattr(a, f), getattr(b, f))
               for f in ("home", "away", "league", "step", "hg", "ag"))  # fmt: skip
    for f in ("xg_home", "xg_away"):
        x, y = getattr(a, f), getattr(b, f)
        if x is not None and y is not None:
            same = same and np.array_equal(x, y, equal_nan=True)
    month, n_months = month_index(a)
    mid = a.start + timedelta(days=7 * (a.n_steps - 1) + 3)
    last = mid.year * 12 + mid.month - 1
    own = as_of.year * 12 + as_of.month - 1
    # the last month is the as-of's (or, when the as-of week straddles a month, the one
    # its Thursday falls in): never a month that ends after the as-of's following one
    return not same or last - own > 1 or int(month.max()) != n_months - 1


# --------------------------------------------------------------------------- audit refits


AUDIT_PREFIX = "goal_walk/audit"


def ppc_scores(idata: Any, fd: ts.FitData, seed: int, n_draws: int = 1000) -> tuple[Any, Any]:
    """Posterior-predictive scores, Dixon-Coles tau and draw inflation included (as
    `gate.ppc_scores` for P): each match's rates from thinned draws, scores drawn with
    `dg.dixon_coles_sample`."""
    import pymc as pm

    from adatta.model import diagnostics as dg

    model = build(fd)
    with model:
        for obs, name in (("home_goals", "ppc_lam"), ("away_goals", "ppc_mu")):
            node = model[obs].owner
            pm.Deterministic(name, node.op.dist_params(node)[0])
    post = idata.posterior
    step = max(1, post.sizes["chain"] * post.sizes["draw"] // n_draws)
    thin = post.isel(draw=slice(None, None, step))
    rates = pm.compute_deterministics(thin, var_names=["ppc_lam", "ppc_mu"], model=model,
                                      progressbar=False)  # fmt: skip

    def flat(x: Any) -> Any:
        return x.stack(s=("chain", "draw")).transpose("s", ...).values

    rng = np.random.default_rng(seed)
    return dg.dixon_coles_sample(flat(rates["ppc_lam"]), flat(rates["ppc_mu"]),
                                 flat(thin["rho"])[:, fd.league], rng,
                                 flat(thin["kappa"])[:, fd.league])  # fmt: skip


def headline(idata: Any) -> dict[str, tuple[float, float]]:
    """(mean, sd) of each headline parameter's components."""
    post = ts.stacked(idata)
    out: dict[str, tuple[float, float]] = {}
    for name in HEADLINE:
        x = post[name].values
        x = x.reshape(-1, x.shape[-1])
        out |= {f"{name}[{i}]" if len(x) > 1 else name: (float(r.mean()), float(r.std()))
                for i, r in enumerate(x)}  # fmt: skip
    return out


def audit(bundle: str, season: int, draws: int, chains: int,
          walk_scale: float = 1.0) -> dict[str, Any]:  # fmt: skip
    """Check 6 on the audit refit of one dev bundle-season (the first weekly refit on or
    after 1 January, as P's gate): convergence, identifiability and the PPC at the walk's
    prior, then sigma_level's scale halved and doubled (headline shift under 1 posterior sd).
    `walk_scale` is the challenger's own multiplier on WALK_SD (D128's W2: 2); the halving and
    doubling are relative to it. Metrics only."""
    from dataclasses import replace

    from adatta.eval import harness
    from adatta.eval.selection import DEV, HoldoutRefused
    from adatta.model import backtest as bt
    from adatta.model import diagnostics as dg
    from adatta.model import gate

    if season not in DEV:
        raise HoldoutRefused(f"season {season} is not a dev season")
    cfg = harness.load_config()
    spec = replace(bt.production_spec(cfg), goal_walk=True, walk_scale=walk_scale)
    leagues = cfg.bundles[bundle]
    df = bt._load(leagues, xg=True)
    as_of = gate.audit_date(df, cfg, season)
    fd = ts.prepare(df, leagues, as_of, cfg.lookback_days, cfg.result_available_after_hours)
    checks: list[dg.Check] = []
    heads: dict[float, dict[str, tuple[float, float]]] = {}
    fit_s: dict[str, float] = {}
    for scale in (1.0, 0.5, 2.0):
        t0 = datetime.now()
        idata = sample(fd, spec.seed, walk_scale=walk_scale * scale, draws=draws, chains=chains)
        fit_s[f"x{scale:g}"] = (datetime.now() - t0).total_seconds()
        heads[scale] = headline(idata)
        if scale == 1.0:
            # reported only: the weekly refits judge convergence (config/goal_walk_dev.yml)
            checks += [replace(c, blocking=False) for c in dg.convergence(idata)]
            post = ts.stacked(idata)
            corr = identifiability(post, fd)
            checks += [dg.Check(f"identifiability {lid}", abs(c) <= dg.CORR_MAX, c,
                                "posterior corr(level at as-of, mean team attack)")
                       for lid, c in zip(fd.leagues, corr, strict=True)]  # fmt: skip
            sim_h, sim_a = ppc_scores(idata, fd, spec.seed)
            for li, lid in enumerate(fd.leagues):
                sel = fd.league == li
                checks += dg.ppc(fd.hg[sel], fd.ag[sel], sim_h[:, sel], sim_a[:, sel], str(lid))
            del post, sim_h, sim_a
        del idata
    base = heads[1.0]
    for scale in (0.5, 2.0):
        checks.append(dg.sensitivity({n: v[0] for n, v in base.items()},
                                     {n: v[1] for n, v in base.items()},
                                     {n: v[0] for n, v in heads[scale].items()},
                                     f"sigma_level x{scale:g}"))  # fmt: skip
    _, n_months = month_index(fd)
    return {"bundle": bundle, "season": season, "as_of": as_of.isoformat(),
            "n_matches": len(fd.hg), "n_months": n_months, "draws": draws, "chains": chains,
            "walk_scale": walk_scale,
            "fit_s": fit_s,
            "sigma_level": {k: v for k, v in base.items() if k.startswith("sigma_level")},
            "checks": [c.as_dict() for c in checks],
            "pass": all(c.passed for c in checks if c.blocking)}  # fmt: skip


def main() -> None:
    import argparse
    import json

    ap = argparse.ArgumentParser(prog="python -m adatta.model.goal_walk")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit", help="check 6 on one bundle-season's audit refit")
    a.add_argument("--bundle", required=True)
    a.add_argument("--season", type=int, required=True)
    a.add_argument("--draws", type=int, default=2000)
    a.add_argument("--chains", type=int, default=4)
    a.add_argument("--walk-scale", type=float, default=1.0,
                   help="the walk's multiplier on its step-sd prior (D128's W2: 2)")  # fmt: skip
    a.add_argument("--upload", default=None, metavar="RUN_ID",
                   help=f"put the report in the store under {AUDIT_PREFIX}/RUN_ID/")  # fmt: skip
    args = ap.parse_args()
    rep = audit(args.bundle, args.season, args.draws, args.chains, args.walk_scale)
    for c in rep["checks"]:
        if c["blocking"] or not c["passed"]:
            mark = "yes" if c["passed"] else ("NO" if c["blocking"] else "warn")
            print(f"{c['name']}: {mark} {c['value']:.4g} {c['detail']}")
    print(f"{args.bundle} {args.season}: audit {'PASS' if rep['pass'] else 'FAIL'}")
    if args.upload:
        from adatta.adapters.storage import make_store
        from adatta.config import get_settings

        key = f"{AUDIT_PREFIX}/{args.upload}/{args.bundle}_{args.season}.json"
        make_store(get_settings()).put(key, json.dumps(rep, indent=1).encode())


if __name__ == "__main__":
    main()
