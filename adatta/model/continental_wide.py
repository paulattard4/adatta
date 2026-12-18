"""D136, C1 wide (docs/BEYOND_LEAGUES_PLAN.md "European matches with clubs from the Phase 1a
leagues"), in D142's form ("C1 wide, re-specified"): C1 v3 extended to the clubs of the served
Phase 1a top flights.

    log lambda_home = c + (h + h_P P_home) (1 - neutral) + k_home att_home - k_away def_away
                      + Q[home] - Q[away] + (u_home - u_away) + e_home
    log lambda_away = c + k_away att_away - k_home def_home - Q[home] + Q[away]
                      - (u_home - u_away) + e_away

D142: k = kappa for a Phase 1a side (its league fit's att / def stretched onto the European
scale), 1 for a 13-bundle side, kappa ~ LogNormal(0, 0.3); h_P ~ Normal(0, 0.2) the extra
home term of a Phase 1a host (P_home 1) at its own ground. Both are C1 wide's alone: B_own
stays D136's (Q = 0, kappa = 1, h_P = 0).

A 13-bundle club's att / def come from its bundle's refit as of the match's Monday and its
level Q from C1 v3's 13 (England 0); a Phase 1a club's att / def from its league's served
Phase 1a point fit, its level Q_l ~ Normal(mu, tau), mu ~ Normal(-0.3, 0.3), tau ~
HalfNormal(0.3). A match with a Phase 1a side has e ~ Normal(0, sqrt(s_home^2 + s_away^2)) on
each log rate, s_l ~ HalfNormal(0.15) per Phase 1a league (0 for a 13-bundle side), so a
point-fit side is not more certain than a full-model one. Kept from C1 v3: the intercept and
home term, rho_U per format phase, each club's European offset u, the venue rule, 20 goals,
the 28-day grid. B_own is the same model with Q = 0; B_elo C1's Elo over every group's
leagues too. Judged on the 13 v Phase 1a and Phase 1a v Phase 1a matches alone, by
config/uefa_wide_gate.yml.

    strengths --group G --part i/n --upload RUN [--holdout RUN]
    claim     --run RUN --commit SHA                 # the "uefa_wide" opening, once
    fit       --fetch RUN --parts n --part i/k [--holdout RUN]   # RUN: the strengths run
    sens      --fetch RUN --parts n [--holdout RUN]
    judge     --fetch RUN --parts n --fit-parts k [--holdout RUN]   # read once
    smoke                                                   # synthetic matches, no data
The repo is public: logs carry metrics, never data; rows go to R2 (continental/wide/...).
"""

from __future__ import annotations

import argparse
import io
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from functools import cache
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from adatta.adapters.storage import RawStore, make_store, try_get
from adatta.config import get_settings
from adatta.eval.harness import HoldoutKey, HoldoutLocked
from adatta.model import continental as ct
from adatta.model import continental_v3 as v3

Arr = NDArray[np.float64]
PREFIX = f"{ct.PREFIX}/wide"
OPENING = "uefa_wide"
MODEL_NAME = "c1_wide_d142"  # D136's form was "c1_wide" (its dev read: run 49942251840)
GATE_FILE = "config/uefa_wide_gate_d142.yml"  # D136's, config/uefa_wide_gate.yml, was read
SEED = ct.SEED
Q_MU_PRIOR = (-0.3, 0.3)
Q_TAU_PRIOR = 0.3
SPREAD_PRIOR = 0.15
KAPPA_PRIOR = (0.0, 0.3)  # D142: log kappa ~ Normal
HOME_P_PRIOR = (0.0, 0.2)  # D142: h_P ~ Normal
NEW = ("13vP", "PvP")  # the scored pairings; 13v13 matches only train
SEGMENT_MAX = 0.01
OUTCOMES = ("home", "draw", "away")
BASELINES = ("own", "elo")
SCHEMA = ct.TARGET_SCHEMA | {"pairing": pl.Utf8}


# ----------------------------------------------------------------------------- the gate


@cache
def _gate_raw(path: str = GATE_FILE) -> dict[str, Any]:
    from pathlib import Path

    import yaml

    g: dict[str, Any] = yaml.safe_load(Path(path).read_text())["uefa_wide_gate"]
    return g


def groups(path: str = GATE_FILE) -> dict[str, tuple[str, int]]:
    """{group: (wave, its served top flight)}, in the gate file's order."""
    g = _gate_raw(path)["groups"]
    return {name: (wave, int(lg)) for wave in ("a", "b") for name, lg in g[wave].items()}


def order(path: str = GATE_FILE) -> tuple[str, ...]:
    """Q's order: C1 v3's 13 bundles (England 0), then the Phase 1a groups."""
    return (*ct.BUNDLE_ORDER, *groups(path))


def wave_config(wave: str) -> Any:
    from adatta.eval import p6a, p6b

    return p6a.load_config() if wave == "a" else p6b.load_config()


def load_gate(path: str = GATE_FILE) -> dict[str, Any]:
    """The pre-registered gate; refused unless it describes this code and every group is its
    wave's bundle with that league as a target."""
    from adatta.eval import harness

    g = dict(_gate_raw(path))
    want = {"model": MODEL_NAME,
            "priors": {"q_mu": list(Q_MU_PRIOR), "q_tau": Q_TAU_PRIOR, "spread": SPREAD_PRIOR,
                       "kappa": list(KAPPA_PRIOR), "home_p": list(HOME_P_PRIOR)},
            "dev_seasons": list(ct.DEV),
            "holdout_seasons": list(harness.load_config().holdout_seasons),
            "grid_days": ct.REFIT_DAYS, "max_goals": ct.MAX_GOALS, "paired_interval": 0.95,
            "segments": ["comp", "pairing", "rounds"], "max_segment_rel_worse": SEGMENT_MAX,
            "segment_rule": "credible", "calibration": "d85", "calibration_comparator": "elo",
            "inference": "d135", "leakage_n": ct.LEAKAGE_N,
            "checks": [1, 2, 3, 4, 5, 6]}  # fmt: skip
    got = {k: g.get(k) for k in want}
    if got != want:
        raise ValueError(f"{path} does not match the scoring code: {got} != {want}")
    for name, (wave, lg) in groups(path).items():
        conf = wave_config(wave)
        if name not in conf.bundles or lg not in conf.targets_of(name):
            raise ValueError(f"{path}: {name} is not wave {wave}'s bundle with target {lg}")
    if set(groups(path)) & set(ct.BUNDLE_ORDER):
        raise ValueError(f"{path}: a group is one of the 13 bundles")
    return g


def seasons(holdout: HoldoutKey | None = None) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """(loaded, scored): dev without a key; with the "uefa_wide" opening's key every season
    through the holdout, scored on the holdout alone."""
    if holdout is None:
        return ct.SEASONS, ct.DEV
    if holdout.opening != OPENING:
        raise HoldoutLocked(f"C1 wide's holdout needs the {OPENING!r} opening, not "
                            f"{holdout.opening!r}")  # fmt: skip
    from adatta.eval import harness

    ho = tuple(harness.load_config().holdout_seasons)
    return ct.SEASONS + ho, ho


# ------------------------------------------------------------------------------ targets


def leagues_of(group: str) -> list[int]:
    """A group's or bundle's leagues (its fit's), top flight first."""
    if group in ct.BUNDLE_ORDER:
        return ct.bundles()[group]
    return list(wave_config(groups()[group][0]).bundles[group])


def pairing(home: str, away: str) -> str:
    n = (home in ct.BUNDLE_ORDER) + (away in ct.BUNDLE_ORDER)
    return ("PvP", "13vP", "13v13")[n]


def targets(session: Any, holdout: HoldoutKey | None = None) -> pl.DataFrame:
    """Finished UEFA matches of the loaded seasons between two clubs each in a 13-bundle league
    or a group's top flight that season, with the 90' score; a swapped venue swaps the sides
    (as `continental.targets`). `bundle_*` hold the group; `pairing` 13v13, 13vP or PvP."""
    from sqlalchemy import select

    from adatta.db import models
    from adatta.features import neutral
    from adatta.sim import serve

    loaded = seasons(holdout)[0]
    every = ct.bundles()
    grp = groups()
    M, S, C, R = models.Match, models.Season, models.Competition, models.MatchResult
    rows = session.execute(
        select(M, C.source_ref, S.year, R.home_goals_nt, R.away_goals_nt)
        .join(S, S.season_id == M.season_id).join(C, C.competition_id == S.competition_id)
        .join(R, (R.match_id == M.match_id) & R.superseded_at.is_(None))
        .where(C.source_ref.in_(list(ct.COMPS)), S.year.in_(loaded),
               M.status.in_(["FT", "AET", "PEN"]))
    ).all()  # fmt: skip
    rows = [r for r in rows if r[3] is not None and r[4] is not None]
    by_season: dict[int, dict[int, tuple[str, int]]] = {}
    for y in loaded:
        tl: dict[int, tuple[str, int]] = {}
        for name, (_, lg) in grp.items():
            for t, x in serve.team_leagues(session, [lg], y).items():
                tl[t] = (name, x)
        for b, ls in every.items():  # a 13-bundle club is its bundle's
            for t, x in serve.team_leagues(session, ls, y).items():
                tl[t] = (b, x)
        by_season[y] = tl
    grounds = every | {n: leagues_of(n) for n in grp}  # D56 (b): every league's grounds
    league_ids = ct.league_competition_ids(session, grounds)
    roles = neutral.venue_roles(session, [r[0] for r in rows], league_ids, neutral.load_rules(),
                                {r[0].season_id: int(r[1]) for r in rows})  # fmt: skip
    role = dict(zip(roles["match_id"].to_list(), roles["role"].to_list(), strict=True))
    out = []
    for m, comp, y, hg, ag in rows:
        tl = by_season[int(y)]
        h, a = m.home_team_id, m.away_team_id
        if h not in tl or a not in tl:
            continue
        sw = role.get(m.match_id) == "swapped"
        if sw:
            h, a, hg, ag = a, h, ag, hg
        out.append({
            "match_id": m.match_id, "comp": ct.COMPS[str(comp)], "season": int(y),
            "kickoff": ct._utc(m.kickoff_time), "monday": ct.monday(m.kickoff_time), "home": h,
            "away": a, "bundle_home": tl[h][0], "bundle_away": tl[a][0],
            "league_home": tl[h][1], "league_away": tl[a][1], "hg": int(hg), "ag": int(ag),
            "neutral": role.get(m.match_id) == "neutral", "cross": tl[h][0] != tl[a][0],
            "swapped": sw, "phase": ct.phase_of(m.round),
            "pairing": pairing(tl[h][0], tl[a][0]),
        })  # fmt: skip
    return pl.DataFrame(out, schema=SCHEMA).sort("kickoff", "match_id")


# ---------------------------------------------------------------------------- strengths


def p1a_fit(df: pl.DataFrame, leagues: list[int], wave: str, group: str, mon: datetime) -> Any:
    """The group's Phase 1a fit as of `mon`, as its wave serves it (`p6a_live.refit` /
    `p6b_live.refit`)."""
    from adatta.model import c2_live

    if wave == "a":
        from adatta.model import p6a_live

        return c2_live.fit_as_of(df, leagues, p6a_live.scoring_config(), mon, group)
    from adatta.model import p6b_live

    return p6b_live.fit_as_of(df, leagues, p6b_live.scoring_config(), mon, group,
                              wave_config("b"))  # fmt: skip


def p1a_strengths(df: pl.DataFrame, leagues: list[int], group: str, wave: str,
                  sides: pl.DataFrame, mondays: list[datetime], log: Any = print
                  ) -> pl.DataFrame:  # fmt: skip
    """Rows (match, side) of a group's sides from its Phase 1a point fit as of each Monday
    (`continental.c2_side`: constant draws, kappa 0)."""
    from adatta.model import c2_live

    out: list[dict[str, Any]] = []
    log(f"{group}: {len(mondays)} Mondays, Phase 1a wave {wave.upper()} (D136)")
    for mon in mondays:
        fit = p1a_fit(df, leagues, wave, group, mon)
        ok = not c2_live.gate_failures(fit)
        for r in sides.filter(pl.col("monday") == mon).iter_rows(named=True):
            sd = ct.c2_side(fit, int(r["team"]), int(r["league"]))
            out.append({"match_id": r["match_id"], "side": r["side"], "team": r["team"],
                        "bundle": group, "monday": mon, "refit_as_of": mon, "gates_ok": ok,
                        "cached": False, **sd})  # fmt: skip
    return pl.DataFrame(out)


def strengths(
    store: RawStore,
    session: Any,
    group: str,
    part: tuple[int, int],
    holdout: HoldoutKey | None = None,
    log: Any = print,
) -> pl.DataFrame:
    """Rows (match, side) for this group's sides in matches C1 wide trains on or scores (every
    cross-group target): a bundle's as `continental.strengths` with D62's redo, a Phase 1a
    group's from its served point fit."""
    from adatta.eval import c2, harness
    from adatta.model import backtest as bt

    tg = targets(session, holdout).filter(pl.col("cross"))
    session.rollback()
    sides = pl.concat([
        tg.filter(pl.col("bundle_home") == group).select(
            "match_id", "monday", team="home", league="league_home", side=pl.lit("home")),
        tg.filter(pl.col("bundle_away") == group).select(
            "match_id", "monday", team="away", league="league_away", side=pl.lit("away")),
    ])  # fmt: skip
    leagues = leagues_of(group)
    is_bundle, is_c2 = group in ct.BUNDLE_ORDER, c2.is_c2(group)
    if is_bundle and not is_c2:
        spec = bt.production_spec(harness.load_config())
        df = bt._load(leagues, spec.xg, spec.manager)
    else:
        df = bt._load(leagues)
    first = ct._utc(df["kickoff"].min())  # type: ignore[arg-type]
    early = sides.filter(pl.col("monday") < first + ct.MIN_HISTORY)
    if early.height:
        log(f"{group}: {early.height} sides before {first + ct.MIN_HISTORY:%Y-%m-%d} skipped "
            f"(under {ct.MIN_HISTORY.days} days of league history)")  # fmt: skip
    sides = sides.filter(pl.col("monday") >= first + ct.MIN_HISTORY)
    mondays = sorted(set(sides["monday"].to_list()))[part[0] :: part[1]]
    if not is_bundle:
        return p1a_strengths(df, leagues, group, groups()[group][0], sides, mondays, log)
    if is_c2:
        return ct.c2_strengths(df, leagues, group, sides, mondays, log)
    return ct.five_strengths(store, df, leagues, group, sides, mondays, True, log)


def usable(tg: pl.DataFrame, st: pl.DataFrame, log: Any = print) -> pl.DataFrame:
    """The cross-group targets with both sides' strengths, from refits passing their gates
    (D62: after the redo) and with a classed round; what is left out is reported."""
    cross = tg.filter(pl.col("cross"))
    j = ct.join_sides(cross, st)
    ok = j.filter(pl.col("refit_ok_home") & pl.col("refit_ok_away")
                  & pl.col("phase").is_not_null())  # fmt: skip

    def by(x: pl.DataFrame) -> str:
        c = dict(x.group_by("pairing").len().iter_rows())
        return ", ".join(f"{k} {c.get(k, 0)}" for k in ("13v13", *NEW))

    log(f"cross-group targets: {by(cross)}; with both strengths: {by(j)}; used (refits pass, "
        f"round classed): {by(ok)}")  # fmt: skip
    return ok


# -------------------------------------------------------------------------------- model


def _index(train: pl.DataFrame, names: Sequence[str]) -> tuple[NDArray[np.int64], ...]:
    gi = {g: i for i, g in enumerate(names)}
    return (np.array([gi[g] for g in train["bundle_home"]], dtype=np.int64),
            np.array([gi[g] for g in train["bundle_away"]], dtype=np.int64))  # fmt: skip


def fit_wide(train: pl.DataFrame, with_q: bool, prior_scale: float = 1.0, seed: int = SEED,
             target_accept: float = 0.9, draws: int = ct.DRAWS, euro: Any = None
             ) -> tuple[dict[str, Arr], dict[str, Any]]:  # fmt: skip
    """C1 wide (with_q) or B_own on the training matches. Returns thinned draws {c, h, Q (k,
    groups), rho_u (k, 4), spread (k, Phase 1a groups), kappa, h_p (k,)[, u ...]} and
    diagnostics, with D135's divergence counts per chain. B_own has kappa 1 and h_p 0."""
    import pymc as pm
    import pytensor.tensor as pt

    from adatta.eval import looks as lk
    from adatta.model import diagnostics as dg

    names = order()
    n13, n_p = len(ct.BUNDLE_ORDER), len(names) - len(ct.BUNDLE_ORDER)
    gh, ga = _index(train, names)
    rows_p = np.flatnonzero((gh >= n13) | (ga >= n13))
    neu = train["neutral"].cast(pl.Float64).to_numpy()
    p_h, p_a = (gh >= n13).astype(np.float64), (ga >= n13).astype(np.float64)
    att_h, def_h = train["att_home"].to_numpy(), train["def_home"].to_numpy()
    att_a, def_a = train["att_away"].to_numpy(), train["def_away"].to_numpy()
    hg, ag = train["hg"].to_numpy(), train["ag"].to_numpy()
    ps = prior_scale
    with pm.Model():
        c = pm.Normal("c", 0.2, 0.5 * ps)
        hh = pm.Normal("h", 0.25, 0.25 * ps)
        dq: Any = 0.0
        k_h: Any = 1.0
        k_a: Any = 1.0
        home_p: Any = 0.0
        if with_q:
            kappa = pm.LogNormal("kappa", KAPPA_PRIOR[0], KAPPA_PRIOR[1] * ps)
            k_h, k_a = 1.0 + p_h * (kappa - 1.0), 1.0 + p_a * (kappa - 1.0)
            home_p = pm.Normal("h_p", HOME_P_PRIOR[0], HOME_P_PRIOR[1] * ps) * p_h
            q12 = pm.Normal("q", 0.0, 0.5 * ps, shape=n13 - 1)
            mu_q = pm.Normal("q_mu", Q_MU_PRIOR[0], Q_MU_PRIOR[1] * ps)
            tau_q = pm.HalfNormal("q_tau", Q_TAU_PRIOR * ps)
            z_q = pm.Normal("q_z", 0.0, 1.0, shape=n_p)
            q = pt.concatenate([pt.zeros(1), q12, mu_q + tau_q * z_q])
            dq = q[gh] - q[ga]
        if euro is not None:
            dq = dq + euro.term(pm)
        eta_h = c + (hh + home_p) * (1 - neu) + k_h * att_h - k_a * def_a + dq
        eta_a = c + k_a * att_a - k_h * def_h - dq
        if len(rows_p):
            s = pm.HalfNormal("spread", SPREAD_PRIOR * ps, shape=n_p)
            s_all = pt.concatenate([pt.zeros(n13), s])
            sd = pt.sqrt(s_all[gh[rows_p]] ** 2 + s_all[ga[rows_p]] ** 2)
            e_h = pm.Normal("e_h", 0.0, 1.0, shape=len(rows_p))
            e_a = pm.Normal("e_a", 0.0, 1.0, shape=len(rows_p))
            eta_h = pt.inc_subtensor(pt.as_tensor(eta_h)[rows_p], sd * e_h)
            eta_a = pt.inc_subtensor(pt.as_tensor(eta_a)[rows_p], sd * e_a)
        lam_t, mu_t = pm.math.exp(eta_h), pm.math.exp(eta_a)
        pm.Poisson("hg", lam_t, observed=hg)
        pm.Poisson("ag", mu_t, observed=ag)
        ph = np.array([ct.PHASES.index(x) for x in train["phase"]])
        rho0 = float(train["rho_home"].list.mean().mean())  # type: ignore[arg-type]
        r = pm.Normal("rho_u", rho0, ct.RHO_PRIOR_SD * ps, shape=len(ct.PHASES))[ph]
        m00, m01 = (hg == 0) & (ag == 0), (hg == 0) & (ag == 1)
        m10, m11 = (hg == 1) & (ag == 0), (hg == 1) & (ag == 1)
        tau = (m00 * (1 - lam_t * mu_t * r) + m01 * (1 + lam_t * r) + m10 * (1 + mu_t * r)
               + m11 * (1 - r) + ~(m00 | m01 | m10 | m11) * 1.0)  # fmt: skip
        pm.Potential("dixon_coles", pt.log(pt.maximum(tau, 1e-10)).sum())
        idata = pm.sample(draws=draws, tune=draws, chains=ct.CHAINS, nuts_sampler="numpyro",
                          random_seed=seed, target_accept=target_accept,
                          progressbar=False)  # fmt: skip
    checks = dg.convergence(idata)
    per_chain = [int(x) for x in idata.sample_stats["diverging"].sum("draw").values]
    post = idata["posterior"]
    flat = {v: np.asarray(post[v].values).reshape(-1, *post[v].shape[2:]) for v in post.data_vars}
    k = len(flat["c"])
    idx = np.linspace(0, k - 1, ct.SIDE_DRAWS).astype(np.int64)
    if with_q:
        qp = flat["q_mu"][:, None] + flat["q_tau"][:, None] * flat["q_z"]
        q_all = np.concatenate([np.zeros((k, 1)), flat["q"], qp], axis=1)
    else:
        q_all = np.zeros((k, len(names)))
    out: dict[str, Arr] = {"c": flat["c"][idx], "h": flat["h"][idx], "Q": q_all[idx],
                           "rho_u": flat["rho_u"][idx],
                           "spread": (flat["spread"][idx] if "spread" in flat
                                      else np.zeros((len(idx), n_p)))}  # fmt: skip
    if with_q:
        out |= {
            "q_mu": flat["q_mu"][idx],
            "q_tau": flat["q_tau"][idx],
            "kappa": flat["kappa"][idx],
            "h_p": flat["h_p"][idx],
        }
    else:
        out |= {"kappa": np.ones(len(idx)), "h_p": np.zeros(len(idx))}
    if euro is not None:
        out |= euro.offsets(flat, idx)
    by = {c_.name: c_ for c_ in checks}
    strict = all(c_.passed for c_ in checks)
    sampled = all(by[n].passed for n in ("rhat", "ess_bulk", "ess_tail"))
    transitions = ct.CHAINS * draws
    diag: dict[str, Any] = {c_.name: c_.value for c_ in checks}
    diag |= {"gates_strict": strict, "div_per_chain": per_chain, "transitions": transitions,
             "gates_ok": sampled and lk.divergences_ok(per_chain, transitions),
             "ppc_total_obs": float((hg + ag).mean()), "n_train": len(hg),
             "n_point_matches": len(rows_p)}  # fmt: skip
    return out, diag


def fit_redo(train: pl.DataFrame, with_q: bool, euro: Any = None, prior_scale: float = 1.0
             ) -> tuple[dict[str, Arr], dict[str, Any]]:  # fmt: skip
    """D62 / D73: a fit failing its strict gates is redone once at REDO_TARGET_ACCEPT and
    REDO_DRAWS; the redo's diagnostics stand, judged with D135's divergence allowance."""
    post, diag = fit_wide(train, with_q, prior_scale, euro=euro)
    if diag["gates_strict"]:
        return post, {**diag, "redone": False}
    post, diag = fit_wide(train, with_q, prior_scale, target_accept=ct.REDO_TARGET_ACCEPT,
                          draws=ct.REDO_DRAWS, euro=euro)  # fmt: skip
    return post, {**diag, "redone": True}


def rates(post: dict[str, Arr], r: dict[str, Any]) -> tuple[Arr, Arr]:
    """(k,) home and away rates of one target at each kept draw: its groups' Q, both sides'
    att / def draws (a Phase 1a side's stretched by kappa and any European offset already in
    them: `prepare`), a Phase 1a host's extra home term, and the point-fit spread, its noise
    seeded by the match so a forecast never depends on others."""
    names = order()
    n13 = len(ct.BUNDLE_ORDER)
    i, j = names.index(r["bundle_home"]), names.index(r["bundle_away"])
    dq = post["Q"][:, i] - post["Q"][:, j]
    s_h = post["spread"][:, i - n13] if i >= n13 else 0.0
    s_a = post["spread"][:, j - n13] if j >= n13 else 0.0
    sd = np.sqrt(np.asarray(s_h) ** 2 + np.asarray(s_a) ** 2)
    z = np.random.default_rng([SEED, int(r["match_id"])]).normal(size=(2, len(post["c"])))
    h = post["h"] + (post["h_p"] if i >= n13 else 0.0)
    eta_h = (post["c"] + h * (1 - float(r["neutral"])) + np.asarray(r["att_draws_home"])
             - np.asarray(r["def_draws_away"]) + dq)  # fmt: skip
    eta_a = post["c"] + np.asarray(r["att_draws_away"]) - np.asarray(r["def_draws_home"]) - dq
    return np.exp(eta_h + sd * z[0]), np.exp(eta_a + sd * z[1])


def scaled(post: dict[str, Arr], tg: pl.DataFrame) -> pl.DataFrame:
    """The targets with each Phase 1a side's att / def draws multiplied by kappa (D142), draw
    by draw; a 13-bundle side's unchanged."""
    p_groups = set(order()[len(ct.BUNDLE_ORDER) :])
    kappa = np.asarray(post["kappa"])
    cols: dict[str, list[list[float]]] = {}
    for side in ("home", "away"):
        is_p = [g in p_groups for g in tg[f"bundle_{side}"]]
        for v in ("att", "def"):
            col = f"{v}_draws_{side}"
            cols[col] = [(np.asarray(x) * kappa).tolist() if p else list(x)
                         for x, p in zip(tg[col], is_p, strict=True)]  # fmt: skip
    f = pl.List(pl.Float64)
    return tg.with_columns(*(pl.Series(k, v, dtype=f) for k, v in cols.items()))


def prepare(post: dict[str, Arr], tg: pl.DataFrame) -> pl.DataFrame:
    """The targets as `predict` reads them: kappa first (strengths only), then each match's
    European offset gap (`continental_v3.shifted`)."""
    return v3.shifted(post, scaled(post, tg))


def predict(post: dict[str, Arr], tg: pl.DataFrame) -> tuple[Arr, Arr]:
    """(n, 3) 1X2 per target and (n,) its largest mass beyond MAX_GOALS a side (D53)."""
    from scipy.stats import poisson

    from adatta.eval import cup_terms

    out, tail = [], []
    for r in tg.iter_rows(named=True):
        lam, mu = rates(post, r)
        rho = post["rho_u"][:, ct.PHASES.index(r["phase"])]
        m = cup_terms.matrices(lam, mu, rho, np.asarray(r["kappa_home"]), ct.MAX_GOALS)
        ph, pd = np.tril(m, -1).sum(axis=(-2, -1)), np.trace(m, axis1=-2, axis2=-1)
        out.append([ph.mean(), pd.mean(), 1 - ph.mean() - pd.mean()])
        both = poisson.cdf(ct.MAX_GOALS, lam) * poisson.cdf(ct.MAX_GOALS, mu)
        tail.append(float((1 - np.asarray(both)).max()))
    return np.asarray(out), np.asarray(tail)


# ------------------------------------------------------------------------------ B_elo


def elo_history(session: Any, holdout: HoldoutKey | None = None) -> pl.DataFrame:
    """`continental.elo_history` over the 13 bundles' and the groups' leagues, the stored
    domestic cups and the UEFA competitions, through the loaded seasons."""
    from sqlalchemy import select

    from adatta.db import models
    from adatta.features import cup_ties

    M, S, C, R = models.Match, models.Season, models.Competition, models.MatchResult
    every = ct.bundles() | {n: leagues_of(n) for n in groups()}
    leagues = [str(x) for ls in every.values() for x in ls]
    comps = [*leagues, *(str(c) for c in cup_ties.cup_bundles()), *ct.COMPS]
    rows = session.execute(
        select(M.match_id, M.kickoff_time, M.home_team_id, M.away_team_id, C.source_ref,
               S.year, R.home_goals_nt, R.away_goals_nt)
        .join(S, S.season_id == M.season_id).join(C, C.competition_id == S.competition_id)
        .join(R, (R.match_id == M.match_id) & R.superseded_at.is_(None))
        .where(C.source_ref.in_(comps), M.kickoff_time >= ct.ELO_FROM,
               M.status.in_(["FT", "AET", "PEN"]), S.year.in_(seasons(holdout)[0]))
    ).all()  # fmt: skip
    return pl.DataFrame(
        [{"match_id": r[0], "kickoff": ct._utc(r[1]), "home": r[2], "away": r[3],
          "league": r[4] if r[4] in leagues else None, "hg": r[6], "ag": r[7]}
         for r in rows if r[6] is not None and r[7] is not None],
        schema={"match_id": pl.Int64, "kickoff": pl.Datetime("us", "UTC"), "home": pl.Int64,
                "away": pl.Int64, "league": pl.Utf8, "hg": pl.Int64, "ag": pl.Int64},
    ).sort("kickoff", "match_id")  # fmt: skip


def elo_of(hist: pl.DataFrame, tg: pl.DataFrame) -> dict[int, float]:
    neutral = set(tg.filter(pl.col("neutral"))["match_id"].to_list())
    return ct.elo_at(hist, [(r["match_id"], r["monday"], r["home"], r["away"])
                            for r in tg.iter_rows(named=True)], neutral)  # fmt: skip


# ----------------------------------------------------------------------------- refits


def scored_targets(tg: pl.DataFrame, scored: Sequence[int]) -> pl.DataFrame:
    return tg.filter(pl.col("pairing").is_in(list(NEW)) & pl.col("season").is_in(list(scored)))


def grid(tg: pl.DataFrame, scored: Sequence[int]) -> list[tuple[datetime, pl.DataFrame]]:
    """(refit time, its scored targets) on the 28-day grid over the scored seasons."""
    from adatta.eval import harness

    mine = scored_targets(tg, scored)
    times = harness.as_of_times(mine["monday"].min(), mine["monday"].max(), ct.REFIT_DAYS)  # type: ignore[arg-type]
    out = []
    for i, t in enumerate(times):
        nxt = times[i + 1] if i + 1 < len(times) else datetime.max.replace(tzinfo=UTC)
        these = mine.filter((pl.col("monday") >= t) & (pl.col("monday") < nxt))
        if these.height:
            out.append((t, these))
    return out


def training(tg: pl.DataFrame, t: datetime) -> pl.DataFrame:
    """Every usable cross-group match final by t, 13 v 13 included."""
    return tg.filter(pl.col("kickoff") + ct.LAG <= t)


def run_refits(tg: pl.DataFrame, refits: list[tuple[datetime, pl.DataFrame]],
               elo: dict[int, float], fitter: Any = fit_redo, log: Any = print
               ) -> tuple[pl.DataFrame, list[dict[str, Any]]]:  # fmt: skip
    """C1 wide, B_own and B_elo's ordered logit at each refit, forecasting its targets."""
    rows, diags = [], []
    names = order()
    for t, mine in refits:
        train = training(tg, t)
        post_q, dq = fitter(train, True, euro=v3.Euro.of(train))
        post_0, d0 = fitter(train, False, euro=v3.Euro.of(train))
        pq, tail = predict(post_q, prepare(post_q, mine))
        p0, _ = predict(post_0, prepare(post_0, mine))
        x = np.array([elo[m] for m in train["match_id"]]) / 100
        b, c1, c2 = ct.ordered_logit(x, ct.outcome(train["hg"].to_numpy(),
                                                   train["ag"].to_numpy()))  # fmt: skip
        pe = ct.logit_probs(np.array([elo[m] for m in mine["match_id"]]) / 100, b, c1, c2)
        rows.append(mine.select("match_id", "comp", "season", "hg", "ag", "neutral",
                                "bundle_home", "bundle_away", "pairing", "phase").with_columns(
            refit=pl.lit(t), c1_tail=pl.Series(tail),
            **{f"{m}_{o}": pl.Series(p[:, k]) for m, p in (("c1", pq), ("own", p0), ("elo", pe))
               for k, o in enumerate(OUTCOMES)}))  # fmt: skip
        qm, qs = post_q["Q"].mean(axis=0), post_q["Q"].std(axis=0)
        diags.append({
            "as_of": t.isoformat(), "n_train": dq["n_train"], "targets": mine.height,
            "c1": dq, "own": d0, "elo_logit": [b, c1, c2],
            "q": dict(zip(names, qm.tolist(), strict=True)),
            "q_sd": dict(zip(names, qs.tolist(), strict=True)),
            "q_mu": [float(post_q["q_mu"].mean()), float(post_q["q_mu"].std())],
            "q_tau": [float(post_q["q_tau"].mean()), float(post_q["q_tau"].std())],
            "kappa": [float(post_q["kappa"].mean()), float(post_q["kappa"].std())],
            "h_p": [float(post_q["h_p"].mean()), float(post_q["h_p"].std())],
            "spread": dict(zip(names[len(ct.BUNDLE_ORDER):],
                               post_q["spread"].mean(axis=0).tolist(), strict=True)),
        })  # fmt: skip
        log(f"refit {t:%Y-%m-%d}: {train.height} train ({dq['n_point_matches']} with a Phase 1a "
            f"side), {mine.height} targets; C1 wide rhat {dq['rhat']:.3f} div "
            f"{sum(dq['div_per_chain'])}{' (redone)' if dq['redone'] else ''} gates "
            f"{'pass' if dq['gates_ok'] else 'FAIL'}; B_own gates "
            f"{'pass' if d0['gates_ok'] else 'FAIL'}; Q mean {diags[-1]['q_mu'][0]:+.2f} "
            f"tau {diags[-1]['q_tau'][0]:.2f} kappa {diags[-1]['kappa'][0]:.2f} h_P "
            f"{diags[-1]['h_p'][0]:+.2f}", flush=True)  # fmt: skip
    return (pl.concat(rows) if rows else pl.DataFrame()), diags


SENS_VARS = ("q_mu", "q_tau", "sigma_u", "phi_u", "kappa", "h_p")


def sensitivity(tg: pl.DataFrame, scored: Sequence[int], fitter: Any = fit_redo
                ) -> dict[str, Any]:  # fmt: skip
    """At the last refit, every prior's width x0.5, x1, x2: the headline parameters (mean,
    sd), each group's spread and Q (mean, sd), and the forecasts of that refit's targets."""
    t, mine = grid(tg, scored)[-1]
    train = training(tg, t)
    out: dict[str, Any] = {"as_of": t.isoformat()}
    for k in (0.5, 1.0, 2.0):
        post, _ = fitter(train, True, euro=v3.Euro.of(train, k), prior_scale=k)
        p, _ = predict(post, prepare(post, mine))
        out[str(k)] = {
            **{v: [float(post[v].mean()), float(post[v].std())] for v in SENS_VARS},
            "spread": [post["spread"].mean(axis=0).tolist(), post["spread"].std(axis=0).tolist()],
            "Q": [post["Q"].mean(axis=0).tolist(), post["Q"].std(axis=0).tolist()],
            "p": p.tolist(),
        }  # fmt: skip
    return out


def prior_shifts(sens: dict[str, Any]) -> dict[str, float]:
    """The largest move of each headline mean, group spread and level under x0.5 and x2, in
    posterior sds at x1, and the largest move of a 1X2 probability."""
    base = sens["1.0"]

    def moved(a: Any, b: Any, sd: Any) -> float:
        return float(np.max(np.abs(np.asarray(a) - np.asarray(b))
                            / np.maximum(np.asarray(sd), 1e-12)))  # fmt: skip

    out = {v: max(moved(sens[k][v][0], base[v][0], base[v][1]) for k in ("0.5", "2.0"))
           for v in SENS_VARS}  # fmt: skip
    for v in ("spread", "Q"):
        out[v] = max(moved(sens[k][v][0], base[v][0], base[v][1]) for k in ("0.5", "2.0"))
    out["forecast"] = max(float(np.max(np.abs(np.asarray(sens[k]["p"]) - np.asarray(base["p"]))))
                          for k in ("0.5", "2.0"))  # fmt: skip
    return out


def leakage(tg: pl.DataFrame, scored: Sequence[int], hist: pl.DataFrame,
            elo: dict[int, float]) -> dict[str, Any]:  # fmt: skip
    """(6) Sampled targets: the refit is at or before the match's Monday; its training set and
    offset index are the same with every match not final by that Monday removed; the target
    is not trained on; and the Elo from matches final by the Monday alone is the same."""
    flat = [(t, r) for t, mine in grid(tg, scored) for r in mine.iter_rows(named=True)]
    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(flat), min(ct.LEAKAGE_N, len(flat)), replace=False)
    neutral = set(tg.filter(pl.col("neutral"))["match_id"].to_list())
    bad = 0
    for i in pick:
        t, r = flat[int(i)]
        full, cut = training(tg, t), training(training(tg, r["monday"]), t)
        a, b = v3.Euro.of(full), v3.Euro.of(cut)
        same = (full["match_id"].to_list() == cut["match_id"].to_list()
                and a.clubs == b.clubs and a.seasons == b.seasons)  # fmt: skip
        again = ct.elo_at(
            hist.filter(pl.col("kickoff") + ct.LAG <= r["monday"]),
            [(r["match_id"], r["monday"], r["home"], r["away"])],
            neutral,
        )
        bad += not (same and t <= r["monday"] <= r["kickoff"]
                    and r["match_id"] not in set(full["match_id"])
                    and abs(again[r["match_id"]] - elo[r["match_id"]]) <= 1e-9)  # fmt: skip
    return {"n": len(pick), "changed": int(bad), "ok": bad == 0}


# ------------------------------------------------------------------------------ verdict


def segments(scored: pl.DataFrame) -> dict[str, NDArray[np.bool_]]:
    """Check 3's segments: each competition, each pairing, qualifying and main rounds."""
    out: dict[str, NDArray[np.bool_]] = {}
    for c in sorted(set(scored["comp"].to_list())):
        out[f"competition {c}"] = (scored["comp"] == c).to_numpy()
    for p in NEW:
        out[f"pairing {p}"] = (scored["pairing"] == p).to_numpy()
    q = (scored["phase"] == "qualifying").to_numpy()
    out["qualifying rounds"], out["main rounds"] = q, ~q
    return out


def judge(
    scored: pl.DataFrame,
    diags: list[dict[str, Any]],
    sens: dict[str, Any],
    leak: dict[str, Any],
    label: str = "dev",
) -> tuple[str, dict[str, Any]]:
    """Checks 1-6 (config/uefa_wide_gate.yml), all gating."""
    from adatta.eval import calibration as ec
    from adatta.eval import looks as lk

    y = ct.outcome(scored["hg"].to_numpy(), scored["ag"].to_numpy())
    p = {m: scored.select(*[f"{m}_{o}" for o in OUTCOMES]).to_numpy()
         for m in ("c1", *BASELINES)}  # fmt: skip
    ll = {m: ct.log_loss(v, y) for m, v in p.items()}
    rp = {m: ct.rps(v, y) for m, v in p.items()}
    cmp = {b: {"log loss": ct.paired(ll["c1"], ll[b]), "RPS": ct.paired(rp["c1"], rp[b])}
           for b in BASELINES}  # fmt: skip
    seg: dict[str, dict[str, Any]] = {}
    for name, sel in segments(scored).items():
        if sel.sum() < 2:
            seg[name] = {"n": int(sel.sum())}
            continue
        seg[name] = {"n": int(sel.sum())}
        for b in BASELINES:
            d = ct.paired(ll["c1"][sel], ll[b][sel])
            seg[name][b] = d | {"fails": lk.segment_fails(d["rel"], d["lo"], SEGMENT_MAX)}
    cal = ec.check_1x2(p["c1"], p["elo"], y)
    moved = prior_shifts(sens)
    sd_shift = max(v for k, v in moved.items() if k != "forecast")
    failing = [d["as_of"] for d in diags if not (d["c1"]["gates_ok"] and d["own"]["gates_ok"])]
    prior = lk.prior_ok(sd_shift, moved["forecast"])
    checks = {
        "1 beats B_own (log loss and RPS, intervals below 0)":
            all(v["hi"] < 0 for v in cmp["own"].values()),
        "2 beats B_elo (log loss and RPS, intervals below 0)":
            all(v["hi"] < 0 for v in cmp["elo"].values()),
        "3 no segment credibly worse than either by > 1.0%":
            not any(v.get(b, {}).get("fails", False) for v in seg.values() for b in BASELINES),
        "4 calibration (D85) against B_elo": all(c.passed for c in cal.values()),
        "5 inference gates (D135) and prior sensitivity": not failing and prior,
        "6 leakage": bool(leak["ok"]),
    }  # fmt: skip
    passed = all(checks.values())

    def show(d: dict[str, float]) -> str:
        return f"{d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}] ({d['rel']:+.2%})"

    mll = {m: float(v.mean()) for m, v in ll.items()}
    mrp = {m: float(v.mean()) for m, v in rp.items()}
    last = max(diags, key=lambda d: d["as_of"])
    by_pair = dict(scored.group_by("pairing").len().iter_rows())
    lines = [
        f"# C1 wide on {label}: European matches with a Phase 1a club (D136)", "",
        f"{scored.height} matches ({', '.join(f'{k} {by_pair.get(k, 0)}' for k in NEW)}), "
        f"{len(diags)} refits.", "",
        "| model | 1X2 log loss | RPS |", "|---|---|---|",
        *[f"| {m} | {mll[m]:.4f} | {mrp[m]:.4f} |" for m in ("c1", *BASELINES)], "",
        *[f"C1 wide vs {b}: log loss {show(cmp[b]['log loss'])}; RPS {show(cmp[b]['RPS'])}"
          for b in BASELINES],
        "Segments, log loss (C1 wide minus each): " + "; ".join(
            f"{k} n {v['n']}" + "".join(f", vs {b} {show(v[b])}{' FAILS' if v[b]['fails'] else ''}"
                                        for b in BASELINES if b in v)
            for k, v in seg.items()),
        *[f"Calibration, {o}: {ec.line(c)}" for o, c in cal.items()],
        f"Inference: {len(failing)} of {len(diags)} refits fail (C1 wide or B_own, D135); "
        f"redone C1 {sum(bool(d['c1']['redone']) for d in diags)}, B_own "
        f"{sum(bool(d['own']['redone']) for d in diags)}; worst R-hat "
        f"{max(d['c1']['rhat'] for d in diags):.3f}; divergences "
        f"{sum(sum(d['c1']['div_per_chain']) for d in diags)}.",
        "Prior sensitivity (largest shift in posterior sds; forecasts in probability): "
        + ", ".join(f"{k} {v:.3f}" for k, v in moved.items())
        + f": {'pass' if prior else 'FAIL'}",
        f"Leakage: {leak['changed']} of {leak['n']} changed.",
        f"At the last refit: Q mean {last['q_mu'][0]:+.3f} (sd {last['q_mu'][1]:.3f}), tau "
        f"{last['q_tau'][0]:.3f}; group levels " + ", ".join(
            f"{g} {last['q'][g]:+.2f}" for g in order()[len(ct.BUNDLE_ORDER):]),
        "Spread at the last refit: " + ", ".join(f"{g} {v:.3f}"
                                                  for g, v in last["spread"].items()),
        f"Largest C1 wide tail beyond {ct.MAX_GOALS} goals a side: "
        f"{float(scored['c1_tail'].max()):.1e}.", "",  # type: ignore[arg-type]
        "Checks: " + "; ".join(f"{k}: {'pass' if v else 'FAIL'}" for k, v in checks.items()),
        f"**C1 wide {'PASSES' if passed else 'FAILS'} on {label}.**",
    ]  # fmt: skip
    rep = {"passed": passed, "checks": checks, "cmp": cmp, "segments": seg,
           "calibration": {o: c.as_dict() for o, c in cal.items()}, "prior": moved,
           "failing_refits": failing, "leakage": leak, "n": scored.height}  # fmt: skip
    return "\n".join(lines) + "\n", rep


# --------------------------------------------------------------------------------- smoke


def synthetic(n: int = 600, seed: int = 1) -> pl.DataFrame:
    """Cross-group training rows with made-up strengths and scores (no data): the smoke
    stage's input, and the tests'."""
    rng = np.random.default_rng(seed)
    names = order()
    gh = rng.integers(0, len(names), n)
    ga = (gh + rng.integers(1, len(names), n)) % len(names)
    k = ct.SIDE_DRAWS
    rows = []
    for i in range(n):
        a1, d1, a2, d2 = (float(x) for x in rng.normal(0.3, 0.2, 4))
        rows.append({
            "match_id": i, "home": int(rng.integers(0, 200)), "away": int(rng.integers(200, 400)),
            "season": int(rng.integers(2019, 2022)), "bundle_home": names[gh[i]],
            "bundle_away": names[ga[i]], "pairing": pairing(names[gh[i]], names[ga[i]]),
            "neutral": False, "phase": ct.PHASES[i % 4], "comp": ("CL", "EL", "ECL")[i % 3],
            "hg": int(rng.poisson(1.4)), "ag": int(rng.poisson(1.1)),
            "att_home": a1, "def_home": d1, "att_away": a2, "def_away": d2,
            "att_draws_home": [a1] * k, "def_draws_home": [d1] * k,
            "att_draws_away": [a2] * k, "def_draws_away": [d2] * k,
            "rho_home": [-0.05] * k, "kappa_home": [0.0] * k,
        })  # fmt: skip
    return pl.DataFrame(rows)


def smoke() -> None:
    """The model compiles, samples and predicts (CI only: PyMC's numpyro backend)."""
    train = synthetic()
    for with_q in (True, False):
        post, d = fit_wide(train, with_q, draws=300, euro=v3.Euro.of(train))
        p, tail = predict(post, prepare(post, train.head(20)))
        print(
            f"{'C1 wide' if with_q else 'B_own'}: rhat {d['rhat']:.3f}, ess {d['ess_bulk']:.0f}"
            f", divergences {d['div_per_chain']}, gates {d['gates_ok']}; Q sd "
            f"{post['Q'].std():.3f}; spread {post['spread'].mean():.3f}; kappa "
            f"{post['kappa'].mean():.2f}; h_P {post['h_p'].mean():+.2f}; 1X2 rows sum to 1: "
            f"{bool(np.allclose(p.sum(axis=1), 1))}; largest tail {tail.max():.1e}"
        )


# ----------------------------------------------------------------------------------- CLI


def _fetch_strengths(store: RawStore, run: str, parts: int) -> pl.DataFrame:
    frames = []
    for g in order():
        for i in range(parts):
            raw = try_get(store, f"{PREFIX}/strengths/{run}/{g}_{i}of{parts}.parquet")
            if raw is None:
                raise SystemExit(f"missing strengths {g} {i}/{parts}")
            frames.append(pl.read_parquet(io.BytesIO(raw)))
    return pl.concat([f for f in frames if f.height], how="diagonal_relaxed")


def _put(store: RawStore, key: str, frame: pl.DataFrame) -> None:
    buf = io.BytesIO()
    frame.write_parquet(buf, compression="zstd")
    store.put(key, buf.getvalue())


def main(argv: Sequence[str] | None = None) -> None:
    from adatta.db.session import get_session

    ap = argparse.ArgumentParser(prog="adatta.model.continental_wide")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("strengths")
    s1.add_argument("--group", required=True)
    s1.add_argument("--part", default="0/1")
    s1.add_argument("--upload", required=True)
    s0 = sub.add_parser("claim", help="open C1 wide's holdout once (marker uefa_wide)")
    s0.add_argument("--run", required=True)
    s0.add_argument("--commit", required=True)
    s2 = sub.add_parser("fit")
    s2.add_argument("--part", default="0/1")
    s3 = sub.add_parser("sens")
    s4 = sub.add_parser("judge")
    s4.add_argument("--fit-parts", type=int, required=True)
    for sp in (s2, s3, s4):
        sp.add_argument("--fetch", required=True, metavar="RUN_ID", help="the strengths run")
        sp.add_argument("--parts", type=int, required=True, help="strengths parts per group")
    for sp in (s1, s2, s3, s4):
        sp.add_argument("--holdout", default=None, metavar="RUN_ID",
                        help="the run that made the uefa_wide opening")  # fmt: skip
    sub.add_parser("smoke", help="fit synthetic matches: the model compiles and samples")
    args = ap.parse_args(argv)
    gate = load_gate()
    if args.cmd == "smoke":
        smoke()
        return
    store = make_store(get_settings())
    if args.cmd == "claim":
        from adatta.eval import holdout as ho

        m = ho.claim(store, args.run, MODEL_NAME, args.commit, OPENING)
        print(f"C1 wide's holdout opened by run {m['run_id']} at {m['opened_at']}")
        return
    key = None
    if args.holdout:
        from adatta.eval import holdout as ho

        key = ho.unlock(store, args.holdout, MODEL_NAME, OPENING)
    label = "holdout" if key else "dev"
    scored_seasons = seasons(key)[1]
    if args.cmd == "strengths":
        i, n = (int(x) for x in args.part.split("/"))
        with get_session() as s:
            rows = strengths(store, s, args.group, (i, n), key)
        _put(store, f"{PREFIX}/strengths/{args.upload}/{args.group}_{i}of{n}.parquet", rows)
        print(f"{args.group} {i}/{n}: {rows.height} side rows")
        return
    with get_session() as s:
        tg0 = targets(s, key)
        hist = elo_history(s, key) if args.cmd in ("fit", "judge") else None
        s.rollback()
    tg = usable(tg0, _fetch_strengths(store, args.fetch, args.parts))
    root = f"{PREFIX}/{label}/{args.fetch}"
    if args.cmd == "fit":
        assert hist is not None
        i, n = (int(x) for x in args.part.split("/"))
        rows, diags = run_refits(tg, grid(tg, scored_seasons)[i::n], elo_of(hist, tg))
        _put(store, f"{root}/scored_{i}of{n}.parquet", rows)
        store.put(f"{root}/diags_{i}of{n}.json", json.dumps(diags, default=str).encode())
        return
    if args.cmd == "sens":
        store.put(f"{root}/sens.json", json.dumps(sensitivity(tg, scored_seasons)).encode())
        return
    assert hist is not None
    if try_get(store, f"{root}/verdict.json") is not None:
        raise SystemExit(f"C1 wide's {label} verdict for {args.fetch} is already read (once)")
    k = args.fit_parts
    frames = [pl.read_parquet(io.BytesIO(store.get(f"{root}/scored_{i}of{k}.parquet")))
              for i in range(k)]  # fmt: skip
    scored = pl.concat([f for f in frames if f.height])
    diags = [d for i in range(k) for d in json.loads(store.get(f"{root}/diags_{i}of{k}.json"))]
    leak = leakage(tg, scored_seasons, hist, elo_of(hist, tg))
    text, rep = judge(scored, diags, json.loads(store.get(f"{root}/sens.json")), leak, label)
    store.put(f"{root}/verdict.json", json.dumps(rep | {"gate": gate}, default=str).encode())
    print(text)


if __name__ == "__main__":
    main()
