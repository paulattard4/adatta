"""Phase 1b walk-forward backtest (PHASE1B_TASKS task 4; spec §5.3, §14.1–14.4).

The 1b model is refitted on the same refit plan as the Phase 1a harness
(`harness.refit_plan`), so both models predict exactly the same (match, as_of) pairs. Each
refit's prediction draws are cached under (config hash, bundle, as_of) in the store (R2 on
CI, data/cache locally), so a rerun or a resumed CI job only fits what is missing.

    # one bundle x season (a CI matrix job); fitting needs the model group (Docker, D13)
    scripts/model.sh uv run --frozen --group model python -m adatta.model.backtest run \\
        --bundle england --season 2019 --out reports/phase1b/backtest/parts
    # combine parts, score 1a on the same grid, compare (no model group needed)
    uv run python -m adatta.model.backtest assemble --parts reports/phase1b/backtest/parts

Output is metrics only (CI logs are public).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from adatta.adapters.storage import LocalStore, RawStore, make_store, try_get
from adatta.eval import c2, harness, metrics, phase2
from adatta.eval import cadence as refit_cadence
from adatta.eval import holdout as ho
from adatta.features import context_table
from adatta.model import covariates as cv
from adatta.model import dixon_coles as dc
from adatta.model import horizon as hz
from adatta.model import team_strength as ts

Draws = dict[str, NDArray[np.float64]]
Diag = dict[str, float]
Fitter = Callable[[ts.FitData, int], tuple[Draws, Diag]]
CACHE_PREFIX = "backtest"
XG_MIN_MATCHES = 50  # xG matches a league needs in the window for a target to count as informed
HASHED_FILES = ("adatta/model/team_strength.py", "adatta/model/covariates.py",
                "config/evaluation.yml", "uv.lock")  # fmt: skip
CUP_MODEL_FILE = "adatta/model/cup_strength.py"  # hashed for A3 specs only
WARM_FILE = "adatta/model/warm.py"  # hashed for warm specs only (D68)
GOAL_WALK_FILE = "adatta/model/goal_walk.py"  # hashed for goal-walk specs only (D123 A)


@dataclass(frozen=True)
class RunSpec:
    """Everything that determines a refit's draws (plus the cadence of the grid)."""

    structure: str = "strength_open"
    prior_scale: float = 1.0
    draws: int = 2000  # 1,000 left 160 of 266 dev refits over R-hat 1.01 (2026-11-06)
    chains: int = 4
    tune: int | None = None
    target_accept: float = 0.95
    seed: int = 20261105
    every_days: int = 28
    max_pred_draws: int = 400
    shifts: bool = False  # D16 promotion / relegation shift
    form: bool = False  # AR(1) short-term form (§5.2)
    xg: bool = True  # xG auxiliary likelihood (§5.2); production since 2026-11-07
    manager: bool = False  # manager-change widening (§5.2, D12)
    # Phase 2 context groups (covariates.GROUPS, canonical order); () is the 1b model
    groups: tuple[str, ...] = ()
    # digest of the context snapshot the groups were fitted on (features.context_table)
    context: str = ""
    # refit times: "weekly" (Mondays) or "results" (Mondays + results triggers, D33)
    grid: str = "weekly"
    # strength drift for matches ahead of the last refit step (D34)
    widen: bool = False
    # P3-d: historical lineup offset inside the likelihood (§7.5), and the digest of the
    # offset table its training rows read (features.lineup_offset)
    lineup: bool = False
    lineup_table: str = ""
    # Stage A, A3: cup ties in the likelihood (model.cup_strength), the digest of the cup
    # rows the bundle's refits may read, and delta_cup's prior sd (0.25; 0.1 and 0.5 for
    # the prior-sensitivity report)
    cups: bool = False
    cup_table: str = ""
    cup_prior_sd: float = 0.25
    # D68: each refit starts from the previous refit of its job (adatta.model.warm); a
    # sampler change, so the same model under its own hash; parts are contiguous blocks
    warm: bool = False
    # D123 A: the league goal level as a monthly random walk (adatta.model.goal_walk), and
    # the multiplier on its step sd's prior scale (0.5 and 2 for the prior-sensitivity check)
    goal_walk: bool = False
    walk_scale: float = 1.0

    @property
    def model_name(self) -> str:
        k = "" if self.prior_scale == 1.0 else f"_k{self.prior_scale:g}"
        tags = ("_d16" if self.shifts else "") + ("_ar1" if self.form else "")
        tags += "_xg" if self.xg else ""
        tags += "_mgr" if self.manager else ""
        tags += f"_ctx-{'-'.join(self.groups)}" if self.groups else ""
        tags += "_hz" if self.widen else ""
        tags += "_rd" if self.grid == "results" else ""
        tags += "_lu" if self.lineup else ""
        tags += "_cup" if self.cups else ""
        tags += "_warm" if self.warm else ""
        tags += "_gw" if self.goal_walk else ""
        tags += f"_w{self.walk_scale:g}" if self.goal_walk and self.walk_scale != 1.0 else ""
        return f"phase1b_{self.structure}{tags}{k}"


def production_spec(cfg: harness.EvalConfig) -> RunSpec:
    """The pre-registered production model at the weekly cadence: the only spec the holdout
    may score (D18)."""
    return replace(RunSpec(), every_days=cfg.refit_every_days)


def promotion_spec(cfg: harness.EvalConfig) -> RunSpec | None:
    """The Phase 2 challenger pinned in config/phase2_promotion.yml (the production spec plus
    its context groups), or None while it is not set. With the production spec, the only
    specs the second holdout opening may score (D30)."""
    if not cfg.promotion.is_set:
        return None
    return replace(production_spec(cfg), groups=cv.resolve(cfg.promotion.groups))


def holdout_specs(cfg: harness.EvalConfig, key: harness.HoldoutKey) -> list[RunSpec]:
    """The specs a holdout opening may score (their `context` digest aside)."""
    promo = promotion_spec(cfg) if key.opening == "phase2" else None
    return [production_spec(cfg)] + ([promo] if promo is not None else [])


def _mean(s: pl.Series) -> float:
    return float(s.cast(pl.Float64).to_numpy().mean()) if len(s) else float("nan")


def _file_hash(path: str) -> str:
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "missing"


def config_hash(spec: RunSpec) -> str:
    """Changes whenever the model code, sampler settings, evaluation config or locked
    libraries change, so stale cached draws are never reused."""
    fields = asdict(spec)
    for name in ("groups", "context"):  # a spec without context hashes as it did before
        if not fields[name]:
            del fields[name]
    if fields["grid"] == "weekly":  # so does a weekly spec
        del fields["grid"]
    if not fields["widen"]:  # and one without D34
        del fields["widen"]
    for name in ("lineup", "lineup_table"):  # and one without the P3-d offset
        if not fields[name]:
            del fields[name]
    files = {f: _file_hash(f) for f in HASHED_FILES}
    if fields["cups"]:  # A3: its own model file joins the hash
        files[CUP_MODEL_FILE] = _file_hash(CUP_MODEL_FILE)
    else:  # and one without cups (P keeps its cached refits)
        for name in ("cups", "cup_table", "cup_prior_sd"):
            del fields[name]
    if fields["warm"]:  # D68: its own file joins the hash
        files[WARM_FILE] = _file_hash(WARM_FILE)
    else:  # and a cold spec hashes as before (P keeps its cached refits)
        del fields["warm"]
    if fields["goal_walk"]:  # D123 A: its own file joins the hash
        files[GOAL_WALK_FILE] = _file_hash(GOAL_WALK_FILE)
    else:  # and a spec without it hashes as before
        del fields["goal_walk"], fields["walk_scale"]
    blob = json.dumps({"spec": fields, "files": files}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def fit_hash(spec: RunSpec) -> str:
    """The hash a refit's draws are cached under: the draws depend on neither the grid nor
    prediction-time widening, so a results-grid run (D33) or a widened run (D34) shares its
    fits with the plain weekly run."""
    return config_hash(replace(spec, grid="weekly", widen=False))


C2_MAX_GOALS = 20  # D53: C2 score matrices to 20 goals a side (the five keep evaluation.yml)


def scoring_config(cfg: harness.EvalConfig, bundle: str) -> harness.EvalConfig:
    """The evaluation config a bundle is scored with: the five as configured, a C2 bundle
    with its score matrices to C2_MAX_GOALS a side (D53). The cap is prediction-time only:
    the fitted draw mass is exact (D22), so fits and their cache are shared."""
    if not c2.is_c2(bundle):
        return cfg
    return cfg.model_copy(update={"max_goals": C2_MAX_GOALS})


def bundle_hash(h: str, bundle: str, max_goals: int | None = None) -> str:
    """A C2 bundle's hash adds its data scope (config/c2_bundles.yml, adatta/eval/c2.py), so
    a change there refits the C2 bundles and never the five (whose hash is `h` as before).
    `max_goals`: a scored part's hash also carries the C2 scoring cap (D53), so parts
    scored to different caps never mix; the fit cache key is taken without it."""
    if not c2.is_c2(bundle):
        return h
    cap = "" if max_goals is None else f":max_goals={max_goals}"
    return hashlib.sha256(f"{h}:{c2.digest()}{cap}".encode()).hexdigest()[:16]


def cache_key(h: str, bundle: str, as_of: datetime) -> str:
    return f"{CACHE_PREFIX}/{h}/{bundle}/{harness.stamp(as_of)}.npz"


def encode(draws: Draws, diag: Diag) -> bytes:
    buf = io.BytesIO()
    arrays = {f"draw__{k}": v for k, v in draws.items()}
    arrays |= {f"diag__{k}": np.array(v, dtype=np.float64) for k, v in diag.items()}
    np.savez_compressed(buf, **arrays)  # type: ignore[arg-type]
    return buf.getvalue()


def decode(data: bytes) -> tuple[Draws, Diag]:
    with np.load(io.BytesIO(data)) as z:
        draws = {k[6:]: z[k] for k in z.files if k.startswith("draw__")}
        diag = {k[6:]: float(z[k]) for k in z.files if k.startswith("diag__")}
    return draws, diag


def nuts_fitter(spec: RunSpec, train_means: bool = False) -> Fitter:
    """The production fitter: NUTS via NumPyro, then the §14.5 convergence numbers.
    `train_means` (P3-d serving-only variant) also keeps each training match's posterior
    mean goal rates (`train_lam_home`, `train_lam_away`, from the posterior predictive)."""

    def fit(fd: ts.FitData, seed: int) -> tuple[Draws, Diag]:
        from adatta.model import diagnostics as dg

        t0 = time.time()
        if spec.goal_walk:  # D123 A: P with the monthly level walk
            from adatta.model import goal_walk as gw

            gw.check_spec(spec)
            idata = gw.sample(fd, seed, prior_scale=spec.prior_scale,
                              walk_scale=spec.walk_scale, draws=spec.draws, chains=spec.chains,
                              target_accept=spec.target_accept, tune=spec.tune)  # fmt: skip
        else:
            idata = ts.sample(fd, seed, prior_scale=spec.prior_scale, draws=spec.draws,
                              chains=spec.chains, target_accept=spec.target_accept,
                              structure=spec.structure, tune=spec.tune,
                              shifts=spec.shifts, form=spec.form, xg=spec.xg,
                              manager=spec.manager, lineup=spec.lineup)  # fmt: skip
        checks = dg.convergence(idata)
        conv = {c.name: c.value for c in checks}
        # parameter names only (metrics, no data): which parameter is slowest to mix
        print("    " + "; ".join(f"{c.name} {c.value:.3f} {c.detail}" for c in checks[:2]),
              flush=True)  # fmt: skip
        diag = {"rhat_max": conv["rhat"], "ess_bulk_min": conv["ess_bulk"],
                "ess_tail_min": conv["ess_tail"], "divergences": conv["divergences"],
                "fit_s": round(time.time() - t0)}  # fmt: skip
        if spec.goal_walk:
            diag |= gw.diag(idata, fd)
        out = ts.slim(idata, spec.max_pred_draws), diag
        if train_means:
            pp = ts.stacked(idata, "posterior_predictive")
            for side, var in (("home", "home_goals"), ("away", "away_goals")):
                out[0][f"train_lam_{side}"] = np.asarray(pp[var].mean("sample").values,
                                                         dtype=np.float64)  # fmt: skip
        # A 7-day job runs ~36 refits in one process; without this, memory grows until the
        # runner is shut down (run 42385535603 lost every job two-thirds through).
        del idata
        _release_memory()
        return out

    return fit


def _release_memory() -> None:
    """Free the last fit: Python garbage, then JAX's compiled-function caches (each refit has
    new shapes, so cached compilations are never reused)."""
    import gc
    import sys

    gc.collect()
    if "jax" in sys.modules:
        sys.modules["jax"].clear_caches()


def coefficient_summary(draws: Draws, groups: Sequence[str]) -> dict[str, float]:
    """Posterior mean and sd of each context coefficient of a refit, as
    coef__<group>__<column>__mean / __sd (Phase 2 acceptance item 5)."""
    out: dict[str, float] = {}
    for name in cv.resolve(groups):
        g = cv.GROUPS[name]
        beta = np.asarray(draws[cv.beta_name(g)]).reshape(len(g.columns), -1)
        for j, col in enumerate(g.columns):
            out[f"coef__{name}__{col}__mean"] = float(beta[j].mean())
            out[f"coef__{name}__{col}__sd"] = float(beta[j].std())
    return out


def score_targets(draws: Draws, fd: ts.FitData, targets: pl.DataFrame, max_goals: int,
                  groups: Sequence[str] = (), horizon_ctx: timedelta = cv.HEADLINE_HORIZON,
                  walk: hz.Walk | None = None, exact: bool = False,
                  extra_offset: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
                  pmf: bool = False, matrix: bool = False) -> list[dict[str, Any]]:  # fmt: skip
    """Per target: markets from the posterior-mean score matrix, their scores, tail mass.
    Prediction time (Phase 2, M1): the refit's draws (fitted as of the plan date) with each
    target's own context row, observed by kickoff - horizon_ctx (the headline T - 1 h);
    `groups` () scores the 1b model unchanged. `walk` (D34) adds the strength drift for
    matches ahead of the last refit step; None scores them from the last step as is.
    `exact` adds the 90' score's log loss, -log P(hg, ag), and each draw's rates, rho and
    kappa (`draws_*`), so a later term can rescore the target (Stage A, A1 and A2).
    `extra_offset` (P3-d): per (match, draw) terms on log lambda_home and log lambda_away,
    added to the others (the lineup offset times its coefficient).
    `pmf` (P3-e) adds each side's goal distribution, the margins of the posterior-mean
    score matrix (`pmf_home`, `pmf_away`).
    `matrix` (P3b-1) adds the posterior-mean score matrix itself (`matrix`, row-major), built
    with the vectorised `serve.score_matrices` (equal to the per-draw loop to rounding); the
    tail mass is then not computed (NaN)."""
    tix = {int(t): i for i, t in enumerate(fd.team_ids)}
    lix = {lid: i for i, lid in enumerate(fd.leagues)}
    home = np.array([tix.get(int(t), -1) for t in targets["home"]], dtype=np.int64)
    away = np.array([tix.get(int(t), -1) for t in targets["away"]], dtype=np.int64)
    league = np.array([lix[int(x)] for x in targets["league_id"]], dtype=np.int64)
    pending: list[NDArray[np.int64] | None] = [None, None]
    if "mover_home" in targets.columns and "delta" in draws:
        # a move whose season has no training match yet is applied at prediction (D16)
        for j, side in enumerate(("home", "away")):
            pending[j] = np.array([
                int(c) if (int(t), int(s)) not in fd.team_seasons else 0
                for t, s, c in zip(targets[side], targets["season"], targets[f"mover_{side}"],
                                   strict=True)
            ], dtype=np.int64)  # fmt: skip
    # weeks from the last training step to each match (AR(1) form fades as phi^h)
    horizon = np.array([(k - fd.start).days // 7 - (fd.n_steps - 1) for k in targets["kickoff"]],
                       dtype=np.int64)  # fmt: skip
    offset = None
    flags: dict[str, NDArray[np.bool_]] = {}
    if groups:
        cv.check_as_of(targets, horizon_ctx)
        blocks = cv.design(targets, groups)
        offset = cv.offsets(draws, blocks)
        flags = cv.active(blocks)
    if walk is not None:
        weeks = hz.weeks_ahead(horizon, hz.new_season(fd, targets["season"].to_numpy()))
        offset = hz.combine(offset, hz.offsets(draws, fd, home, away, weeks, walk))
    if extra_offset is not None:
        offset = hz.combine(offset, extra_offset)
    lam, mu_ = ts.rates_from_draws(draws, fd, home, away, league, pending[0], pending[1],
                                   horizon, offset)  # fmt: skip
    rho = np.asarray(draws["rho"])
    rho = rho[league] if rho.ndim == 2 else np.broadcast_to(rho, lam.shape)  # per league (D21)
    kappa = np.asarray(draws["kappa"])[league] if "kappa" in draws else np.zeros_like(lam)  # D22
    out = []
    for k, (hg, ag) in enumerate(zip(targets["hg"], targets["ag"], strict=True)):
        if matrix:
            from adatta.sim import serve

            m = serve.score_matrices(lam[k], mu_[k], np.asarray(rho[k], dtype=np.float64),
                                     np.asarray(kappa[k], dtype=np.float64),
                                     max_goals).mean(axis=0)  # fmt: skip
            tail = float("nan")
        else:
            mats = [dc.score_matrix(float(lam[k, d]), float(mu_[k, d]), float(rho[k, d]),
                                    max_goals, float(kappa[k, d]))
                    for d in range(lam.shape[1])]  # fmt: skip
            m = np.mean([x[0] for x in mats], axis=0)
            tail = float(np.mean([x[1] for x in mats]))
        mk = metrics.markets(m)
        out.append({
            "tail_mass": tail,
            "exp_total": float(np.mean(lam[k] + mu_[k])),
            "p_home": mk["1X2"][0], "p_draw": mk["1X2"][1], "p_away": mk["1X2"][2],
            "p_over25": mk["OU2.5"][0], "p_btts": mk["BTTS"][0],
            **{f"active__{g}": bool(f[k]) for g, f in flags.items()},
            **metrics.score_markets(mk, int(hg), int(ag)),
            **({"score:log_loss": _exact_log_loss(m, int(hg), int(ag)),
                "draws_lam": lam[k].tolist(), "draws_mu": mu_[k].tolist(),
                "draws_rho": np.asarray(rho[k]).tolist(),
                "draws_kappa": np.asarray(kappa[k]).tolist()} if exact else {}),  # fmt: skip
            **({"pmf_home": m.sum(axis=1).tolist(), "pmf_away": m.sum(axis=0).tolist()}
               if pmf else {}),  # fmt: skip
            **({"matrix": m.ravel().tolist()} if matrix else {}),
        })  # fmt: skip
    return out


def _exact_log_loss(m: NDArray[np.float64], hg: int, ag: int) -> float:
    """-log P(hg, ag) from a score matrix; a score beyond the truncation gets the floor."""
    p = float(m[hg, ag]) if hg < m.shape[0] and ag < m.shape[1] else 0.0
    return -float(np.log(max(p, 1e-12)))


def run(df: pl.DataFrame, leagues: list[int], bundle: str, cfg: harness.EvalConfig,
        seasons: list[int], spec: RunSpec, store: RawStore, fitter: Fitter | None = None,
        log: Callable[[str], None] = print, limit: int | None = None,
        holdout: harness.HoldoutKey | None = None,
        target_context: pl.DataFrame | None = None,
        target_horizon: timedelta = cv.HEADLINE_HORIZON,
        part: tuple[int, int] = (0, 1), cache_hash: str | None = None,
        only: frozenset[str] | None = None,
        ) -> pl.DataFrame:  # fmt: skip
    """Score `seasons` of one bundle on the shared refit plan. Holdout seasons raise
    HoldoutLocked (inside refit_plan) unless `holdout` is given, and then only for the
    production spec. Returns one row per target match. `limit` keeps only the first N
    refits (smoke tests). With context groups, training rows use df's context (kickoff -
    1 h); targets use `target_context` instead when given (the T - 48 h report), checked
    against `target_horizon`. `part` = (k, n) keeps every n-th refit from the k-th, so n
    jobs together score the plan (the refits are independent; a weekly bundle-season can
    outlast one 6-hour job). A warm spec (D68) takes the k-th of n contiguous blocks
    instead, each refit starting from the one before it, and stores its warm state next to
    its cached draws. `only` keeps the refits whose as-of date (YYYY-MM-DD) is listed, every
    one of them required (a redo, D128)."""
    k_part, n_part = part
    if not 0 <= k_part < n_part:
        raise ValueError(f"part {k_part}/{n_part}: need 0 <= k < n")
    allowed = holdout is not None and (
        replace(spec, context="") in holdout_specs(cfg, holdout)
        or spec.model_name in holdout.models
    )  # D165
    if holdout is not None and (not allowed or limit is not None):
        raise harness.HoldoutLocked(
            f"the holdout's {holdout.opening} opening does not score {spec}"
        )
    if holdout is not None and c2.is_c2(bundle) != (holdout.opening == "c2"):
        raise harness.HoldoutLocked(f"bundle {bundle} is not scored by the {holdout.opening} "
                                    "opening")  # fmt: skip
    chain = None
    if fitter is None and spec.warm:
        from adatta.model import warm as wm

        chain = wm.Chain(spec)
        fitter = chain.fit
    fitter = fitter or nuts_fitter(spec)
    walk = hz.Walk(spec.seed, spec.structure) if spec.widen else None
    cfg = scoring_config(cfg, bundle)  # C2: score matrices to 20 a side (D53)
    plan = harness.refit_plan(df, cfg, seasons, spec.every_days, holdout, spec.grid)[:limit]
    if only is not None:
        if spec.warm:
            raise ValueError("a warm chain cannot refit a subset of its refits")
        plan = [x for x in plan if x[0].date().isoformat() in only]
        if len(plan) != len(only):
            have = {x[0].date().isoformat() for x in plan}
            raise SystemExit(f"refits not in the plan: {sorted(only - have)}")
    if spec.warm:
        from adatta.model import warm as wm

        plan = wm.blocks(plan, k_part, n_part)
    else:
        plan = plan[k_part::n_part]
    h = bundle_hash(config_hash(spec), bundle, cfg.max_goals)
    log(
        f"{bundle} seasons {seasons}"
        + (f" part {k_part}/{n_part}" if n_part > 1 else "")
        + f": {len(plan)} refits, model {spec.model_name}, config {h}"
    )
    lag = cfg.result_available_after_hours
    mh, ma = harness.mover_codes(df, leagues)  # leak-free: season s and s - 1 only
    base_cols = [c for c in df.columns if target_context is None or c == "match_id"
                 or c not in target_context.columns] + ["mover_home", "mover_away"]  # fmt: skip
    df = df.with_columns(mover_home=pl.Series(mh), mover_away=pl.Series(ma))
    rows: list[dict[str, Any]] = []
    for i, (as_of, tgt, train) in enumerate(plan):
        # C2: second-tier rows only once loaded (available_at); the five: df unchanged
        fd = ts.prepare(c2.observable(df, as_of), leagues, as_of, cfg.lookback_days, lag,
                        spec.groups)  # fmt: skip
        # the 1b window is the plan's training set: same rows, all observable at as_of
        assert len(fd.hg) == len(train), "1b training window differs from the refit plan"
        key = cache_key(bundle_hash(cache_hash or fit_hash(spec), bundle), bundle, as_of)
        cached = try_get(store, key)
        if cache_hash is not None and cached is None:  # a named cache is read, never refitted
            raise SystemExit(f"{bundle} {as_of:%Y-%m-%d} is not cached under {cache_hash}")
        if cached is not None:
            draws, diag = decode(cached)
            if chain is not None:  # the next refit starts from this one's stored state
                chain.load(try_get(store, key + wm.SUFFIX))
        else:
            draws, diag = fitter(fd, spec.seed)
            store.put(key, encode(draws, diag))
            if chain is not None:
                store.put(key + wm.SUFFIX, chain.state_bytes())
        coefs = coefficient_summary(draws, spec.groups)
        targets = df[tgt]
        weeks = iter(hz.weeks_ahead(
            np.array([(k - fd.start).days // 7 - (fd.n_steps - 1) for k in targets["kickoff"]]),
            hz.new_season(fd, targets["season"].to_numpy()),
        ).tolist())  # fmt: skip
        if target_context is not None:
            targets = context_table.attach(targets.select(base_cols), target_context)
        counts = np.bincount(np.concatenate([fd.home, fd.away]), minlength=len(fd.team_ids))
        n_of = {int(t): int(counts[j]) for j, t in enumerate(fd.team_ids)}
        n_xg = np.bincount(fd.league[fd.xg_rows], minlength=len(fd.leagues))
        lix = {lid: j for j, lid in enumerate(fd.leagues)}
        # teams with a coach change in the last window before as_of (manager segment)
        recent = set() if fd.mgr is None else {
            int(t) for j, t in enumerate(fd.team_ids) if fd.mgr[-1, j] > 0
        }  # fmt: skip

        for r, s in zip(targets.iter_rows(named=True),
                        score_targets(draws, fd, targets, cfg.max_goals, spec.groups,
                                      target_horizon, walk), strict=True):  # fmt: skip
            n_h, n_a = n_of.get(int(r["home"]), 0), n_of.get(int(r["away"]), 0)
            rows.append({
                "match_id": int(r["match_id"]), "league_id": int(r["league_id"]),
                "season": int(r["season"]), "kickoff": r["kickoff"], "as_of": as_of,
                "hg": int(r["hg"]), "ag": int(r["ag"]), "n_train": len(train),
                "home": int(r["home"]), "away": int(r["away"]),
                "mover_home": int(r["mover_home"]), "mover_away": int(r["mover_away"]),
                "n_prior_home": n_h, "n_prior_away": n_a,
                "n_xg_league": int(n_xg[lix[int(r["league_id"])]]),
                **({"mgr_recent": int(r["home"]) in recent or int(r["away"]) in recent}
                   if fd.mgr is not None else {}),
                "cold_start": min(n_h, n_a) < cfg.min_warmup_matches,
                "model": spec.model_name, "bundle": bundle, "config_hash": h,
                "part": f"{k_part}/{n_part}",
                **({"ctx_horizon_h": target_horizon.total_seconds() / 3600,
                    "context": spec.context} if spec.groups else {}),
                **({"walk_weeks": next(weeks)} if spec.widen else {}),
                "cached": cached is not None, **{f"refit_{k}": v for k, v in diag.items()},
                **coefs, **s,
            })  # fmt: skip
        log(f"  refit {i + 1}/{len(plan)} as of {as_of:%Y-%m-%d %H:%M}: {len(tgt)} targets, "
            f"{'cached' if cached is not None else f'fitted in {diag.get("fit_s", 0):.0f} s'}, "
            f"R-hat {diag.get('rhat_max', float('nan')):.3f}, "
            f"ESS {diag.get('ess_bulk_min', float('nan')):.0f}, "
            f"div {diag.get('divergences', float('nan')):.0f}")  # fmt: skip
    return pl.DataFrame(rows)


# --------------------------------------------------------------------------- assembly


def phase1a_on_grid(df: pl.DataFrame, leagues: list[int], cfg: harness.EvalConfig,
                    seasons: list[int], every_days: int,
                    holdout: harness.HoldoutKey | None = None) -> pl.DataFrame:  # fmt: skip
    """The Phase 1a benchmark (dev-tuned half-life and prior sd) on the same refit plan."""
    sel = cfg.phase1a_selected
    c = cfg.model_copy(update={"refit_every_days": every_days})
    return harness.walk_forward(df, leagues, c, sel.half_life_days, seasons, ("dixon_coles",),
                                sel.team_prior_sd, holdout=holdout)  # fmt: skip


def compare(pred: pl.DataFrame, challenger: str, base: str = "dixon_coles",
            horizons: bool = False) -> pl.DataFrame:  # fmt: skip
    """Paired challenger vs base per metric, overall (warm) and per bundle and league, plus
    the cold-start segment. rel = relative change (negative = challenger better)."""
    out = []
    warm, cold = pred.filter(~pl.col("cold_start")), pred.filter(pl.col("cold_start"))
    segs: list[tuple[str, str, pl.DataFrame]] = [("all", "all", warm), ("cold_start", "all", cold)]
    for col in ("bundle", "league_id"):
        for (v,), g in warm.group_by([col]):
            segs.append((col, str(v), g))
    if horizons and "horizon_week" in warm.columns:  # weeks after the refit (AR(1) form)
        for (v,), g in warm.group_by(["horizon_week"]):
            segs.append(("horizon", str(v), g))
    if horizons and "xg_informed" in warm.columns:
        segs.append(("xg", "informed", warm.filter(pl.col("xg_informed"))))
        segs.append(("xg", "control", warm.filter(~pl.col("xg_informed"))))
    if horizons and "mgr_recent" in warm.columns:
        segs.append(("manager", "recent", warm.filter(pl.col("mgr_recent"))))
        segs.append(("manager", "other", warm.filter(~pl.col("mgr_recent"))))
    if "mover_home" in warm.columns:  # D16 segments: a promoted / relegated team plays
        for code, name in ((1, "promoted"), (2, "relegated")):
            g = warm.filter((pl.col("mover_home") == code) | (pl.col("mover_away") == code))
            segs.append(("mover", name, g))
    for seg_type, seg, g in segs:
        if g.filter(pl.col("model") == challenger).height == 0:
            continue
        for m in harness.METRICS:
            p = harness.paired(g, m, challenger, base)
            b = _mean(g.filter(pl.col("model") == base)[m])
            out.append(
                {
                    "segment_type": seg_type,
                    "seg": seg,
                    "metric": m,
                    "n": int(p["n"]),
                    "base": b,
                    "challenger": b + p["mean_diff"],
                    "rel": p["mean_diff"] / b,
                    "rel_lo": p["lo"] / b,
                    "rel_hi": p["hi"] / b,
                }
            )
    return pl.DataFrame(out).sort("segment_type", "seg", "metric")


def mover_bias(pred: pl.DataFrame) -> pl.DataFrame:
    """D16: actual minus expected points per team-match, by model, status (promoted /
    relegated into this tier this season, or other) and phase (team's matches 1-10, 11+),
    warm matches, with a 95% interval half-width."""
    warm = pred.filter(~pl.col("cold_start"))
    sides = []
    for side, w in (("home", "p_home"), ("away", "p_away")):
        won = (pl.col("hg") > pl.col("ag")) if side == "home" else (pl.col("ag") > pl.col("hg"))
        sides.append(warm.select(
            "model", "season", "kickoff", team=pl.col(side), code=pl.col(f"mover_{side}"),
            gap=pl.when(won).then(3).when(pl.col("hg") == pl.col("ag")).then(1).otherwise(0)
            - 3 * pl.col(w) - pl.col("p_draw"),
        ))  # fmt: skip
    tm = pl.concat(sides).with_columns(
        n=pl.col("kickoff").rank("ordinal").over("model", "team", "season"),
        status=pl.col("code").replace_strict({0: "other", 1: "promoted", 2: "relegated"},
                                             return_dtype=pl.Utf8),
    )  # fmt: skip
    tm = tm.with_columns(phase=pl.when(pl.col("n") <= 10).then(pl.lit("1-10"))
                         .otherwise(pl.lit("11+")))  # fmt: skip
    return (tm.group_by("model", "status", "phase")
            .agg(pl.len().alias("n"), pl.col("gap").mean().alias("gap"),
                 (1.96 * pl.col("gap").std() / pl.len().sqrt()).alias("ci95"))
            .sort("status", "phase", "model"))  # fmt: skip


def predictive_sensitivity(pred: pl.DataFrame) -> list[dict[str, Any]]:
    """Dev 1X2 log-loss change of each x0.5 / x2 prior-scale run vs its x1 run (§14.5:
    < 0.2% relative), on the matches both scored."""
    out = []
    names = set(pred["model"].unique())
    for n in sorted(names):
        for k in ("0.5", "2"):
            if n.endswith(f"_k{k}") and n[: -len(f"_k{k}")] in names:
                base = n[: -len(f"_k{k}")]
                p = harness.paired(pred.filter(~pl.col("cold_start")), "1X2:log_loss", n, base)
                b = _mean(pred.filter((pl.col("model") == base) & ~pl.col("cold_start"))
                          ["1X2:log_loss"])  # fmt: skip
                rel = abs(p["mean_diff"]) / b
                out.append({"model": base, "scale": k, "n": int(p["n"]), "rel": rel,
                            "passed": rel < 0.002})  # fmt: skip
    return out


def part_suffix(part: tuple[int, int]) -> str:
    """File-name suffix of a part: none for a whole bundle-season, else _s{k}of{n}."""
    return "" if part[1] == 1 else f"_s{part[0]}of{part[1]}"


def fetch_part(store: RawStore, ref: str, max_parts: int = 8) -> list[tuple[str, bytes]]:
    """A run's part RUN_ID/NAME.parquet from the store, or, if the run split it, all its
    pieces NAME_s{k}of{n}.parquet (a missing piece is left out; assemble then refuses)."""
    data = try_get(store, f"{CACHE_PREFIX}/parts/{ref}")
    name = ref.split("/")[-1]
    if data is not None:
        return [(name, data)]
    stem = ref.removesuffix(".parquet")
    for n in range(2, max_parts + 1):
        first = try_get(store, f"{CACHE_PREFIX}/parts/{stem}{part_suffix((0, n))}.parquet")
        if first is None:
            continue
        got = [(name.removesuffix(".parquet") + part_suffix((0, n)) + ".parquet", first)]
        for k in range(1, n):
            piece = f"{stem}{part_suffix((k, n))}.parquet"
            d = try_get(store, f"{CACHE_PREFIX}/parts/{piece}")
            if d is None:
                print(f"missing part {piece} (skipped)")
            else:
                got.append((piece.split("/")[-1], d))
        return got
    return []


def check_parts(b1: pl.DataFrame) -> None:
    """Every split bundle-season has all its pieces, once (SystemExit otherwise)."""
    if "part" not in b1.columns:
        return
    plan = "plan_seasons" if "plan_seasons" in b1.columns else "season"
    keys = (b1.with_columns(pl.col("part").fill_null("0/1"))
            .group_by("model", "bundle", plan).agg(pl.col("part").unique()))  # fmt: skip
    for r in keys.iter_rows(named=True):
        have = set(r["part"])
        ns = {p.split("/")[1] for p in have}
        want = {f"{k}/{n}" for n in ns for k in range(int(n))}
        if len(ns) != 1 or have != want:
            raise SystemExit(f"parts of {r['model']} {r['bundle']} {r[plan]} incomplete or "
                             f"mixed: have {sorted(have)}")  # fmt: skip
    dup = b1.select("model", "bundle", "match_id", "as_of").is_duplicated().sum()
    if dup:
        raise SystemExit(f"{dup} predictions appear in more than one part")


def assemble(parts_dir: Path, out_root: Path, cfg: harness.EvalConfig,
             load: Callable[[list[int]], pl.DataFrame], reference: str | None = None,
             holdout: harness.HoldoutKey | None = None) -> Path:  # fmt: skip
    """Combine 1b parts, score 1a on the same grid, write the comparison report.
    `reference`: a 1b model among the parts (e.g. from an earlier run) that every other 1b
    model is also compared against, with segments by weeks after the refit; it is not
    recorded again. `holdout`: the parts are the holdout run's; the pre-registered gate
    (D18, D28) is applied and its verdict written to the report."""
    parts = sorted(parts_dir.glob("*.parquet"))
    if not parts:
        raise SystemExit(f"no parts in {parts_dir}")
    b1 = pl.concat([pl.read_parquet(p) for p in parts], how="diagonal_relaxed")
    check_parts(b1)
    prod = production_spec(cfg).model_name
    phase2_challenger: str | None = None
    if holdout is not None:
        allowed = {sp.model_name for sp in holdout_specs(cfg, holdout)}
        if holdout.opening == "phase2":  # D30: challenger against the 1b spec rescored
            if len(allowed) != 2 or reference is not None:
                raise harness.HoldoutLocked("the phase2 opening needs the pinned promotion "
                                            "spec and takes no other reference")  # fmt: skip
            phase2_challenger = next(m for m in allowed if m != prod)
            reference = prod
        elif reference is not None:
            raise harness.HoldoutLocked(f"a holdout report holds {prod} only, with no reference")
        if set(b1["model"].unique()) != allowed:
            raise harness.HoldoutLocked(f"a {holdout.opening} holdout report holds exactly "
                                        f"{sorted(allowed)}")  # fmt: skip
        # the gate is applied to the whole holdout or not at all, every model on every part;
        # the c2 opening is the eight C2 bundles' holdout, every other the five's
        bundles = holdout_bundles(cfg, holdout)
        want = {(b, s) for b in bundles for s in cfg.holdout_seasons}
        for (m,), g in b1.group_by("model"):
            have = set(zip(g["bundle"].to_list(), g["season"].to_list(), strict=True))
            if have != want:
                raise SystemExit(f"holdout parts incomplete for {m}: missing "
                                 f"{sorted(want - have)}")  # fmt: skip
    every = {int(x) for x in b1["refit_every_days"].unique()} if "refit_every_days" in b1.columns \
        else set()  # fmt: skip
    if len(every) > 1:
        raise SystemExit(f"parts mix refit cadences {sorted(every)}")
    cadence = every.pop() if every else 28
    frames, grid_ok = [b1], True
    for bundle, g in b1.group_by("bundle"):
        leagues = c2.leagues_of(str(bundle[0]), cfg.bundles)
        # 1a must use the same refit plans as the parts: a plan's 28-day grid starts at its
        # first target, so a part planned for one season has a different phase from a plan
        # over several. Each part records its plan's seasons (older parts: one per season).
        if "plan_seasons" in g.columns:
            plans = sorted(set(g["plan_seasons"].to_list()))
        else:
            plans = [str(int(s)) for s in sorted(g["season"].unique())]
        df_b = load(leagues)
        a = pl.concat([
            phase1a_on_grid(df_b, leagues, scoring_config(cfg, str(bundle[0])),
                            [int(x) for x in plan.split("-")], cadence, holdout)
            for plan in plans
        ], how="diagonal_relaxed").with_columns(bundle=pl.lit(str(bundle[0])))  # fmt: skip
        for name, gm in g.group_by("model"):
            mine = set(zip(gm["match_id"], gm["as_of"], strict=True))
            theirs = set(zip(a["match_id"], a["as_of"], strict=True))
            if mine != theirs:
                grid_ok = False
                print(f"grid mismatch {bundle[0]} {name[0]}: {len(mine ^ theirs)} pairs differ")
        frames.append(a)
    if holdout is not None and not grid_ok:
        raise SystemExit("holdout grid differs from Phase 1a's: no verdict")
    pred = pl.concat(frames, how="diagonal_relaxed").with_columns(
        horizon_week=(pl.col("kickoff") - pl.col("as_of")).dt.total_days() // 7
    )
    if "n_xg_league" in pred.columns:  # per match, so the reference gets the same segments
        informed = pred.filter(pl.col("n_xg_league") >= XG_MIN_MATCHES)["match_id"].unique()
        pred = pred.with_columns(xg_informed=pl.col("match_id").is_in(informed.to_list()))
    if "mgr_recent" in pred.columns:  # per match, so the reference gets the same segments
        recent = pred.filter(pl.col("mgr_recent").fill_null(False))["match_id"].unique()
        pred = pred.with_columns(mgr_recent=pl.col("match_id").is_in(recent.to_list()))
    if reference is not None and reference not in set(pred["model"].unique()):
        raise SystemExit(f"reference model {reference} is not among the parts")
    challengers = sorted(m for m in pred["model"].unique() if m != "dixon_coles")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = out_root / stamp
    out.mkdir(parents=True, exist_ok=True)
    pred.write_parquet(out / "predictions.parquet")
    comps = {c: compare(pred, c) for c in challengers}
    for c, t in comps.items():
        t.write_csv(out / f"compare_{c}.csv")
    vs = {c: compare(pred, c, reference, horizons=True) for c in challengers
          if reference is not None and c != reference}  # fmt: skip
    for c, t in vs.items():
        t.write_csv(out / f"vs_{c}__{reference}.csv")
    sens = predictive_sensitivity(pred)
    gate: dict[str, Any] | None = None
    if holdout is not None and phase2_challenger is not None:
        cg = phase2.combined_report(pred, vs[phase2_challenger], phase2_challenger, prod,
                                    cfg.phase2_gate)  # fmt: skip
        checks = [{**c, "route": r["route"]} for r in cg["routes"] for c in r["checks"]]
        gate = {"model": phase2_challenger, "reference": prod, "opening": "phase2",
                "verdict": "champion" if cg["verdict"] == "pass" else "rejected",
                "routes": cg["passed_routes"], "checks": checks, "segments": cg["segments"],
                "failed": [f"{c['route']}: {c['name']}" for c in checks if not c["passed"]]
                + [sg["name"] for sg in cg["segments"] if not sg["passed"]],
                "gate": cfg.phase2_gate.model_dump(), "holdout_run": holdout.run_id}  # fmt: skip
        (out / "gate.json").write_text(json.dumps(gate, indent=2))
        rel = ho.reliability(pred)
        rel.write_csv(out / "reliability.csv")
    elif holdout is not None and holdout.opening == "c2":
        gate = c2_holdout_gate(pred, comps[prod], prod, holdout)
        (out / "gate.json").write_text(json.dumps(gate, indent=2))
        rel = ho.reliability(pred)
        rel.write_csv(out / "reliability.csv")
    elif holdout is not None:
        status, checks = ho.verdict(comps[prod], cfg.phase1b_gate)
        gate = {"model": prod, "verdict": status, "checks": checks,
                "failed": [c["name"] for c in checks if not c["passed"]],
                "gate": cfg.phase1b_gate.model_dump(), "holdout_run": holdout.run_id}  # fmt: skip
        (out / "gate.json").write_text(json.dumps(gate, indent=2))
        rel = ho.reliability(pred)
        rel.write_csv(out / "reliability.csv")
    refits = (pred.filter(pl.col("model") != "dixon_coles")
              .unique(["model", "bundle", "as_of"]))  # fmt: skip
    diag = (
        refits.group_by("model")
        .agg(
            pl.len().alias("refits"),
            (pl.col("refit_rhat_max") > 1.01).sum().alias("rhat_over"),
            (pl.col("refit_ess_bulk_min") < 400).sum().alias("ess_under"),
            (pl.col("refit_divergences") > 0).sum().alias("with_divergences"),
            pl.col("refit_rhat_max").max().alias("worst_rhat"),
        )
        .sort("model")
    )
    title = ("locked holdout, Phase 2 opening (D30)" if phase2_challenger is not None
             else "locked holdout" if holdout is not None else "dev backtest")  # fmt: skip
    lines = [f"# Phase {'2' if phase2_challenger else '1b'} {title} — {stamp}", "",
             f"Refit every {cadence} days on the shared plan; grid identical to 1a: "
             f"**{'yes' if grid_ok else 'NO'}**. Matches with either team < "
             f"{cfg.min_warmup_matches} prior matches are cold start, reported apart.", "",
             "## Refit diagnostics", "", "| model | refits | R-hat > 1.01 | ESS < 400 | "
             "with divergences | worst R-hat |", "|---|---|---|---|---|---|"]  # fmt: skip
    lines += [f"| {r['model']} | {r['refits']} | {r['rhat_over']} | {r['ess_under']} | "
              f"{r['with_divergences']} | {r['worst_rhat']:.3f} |"
              for r in diag.iter_rows(named=True)]  # fmt: skip
    for c, t in comps.items():
        lines += ["", f"## {c} vs Phase 1a (relative change; negative = 1b better)", "",
                  "| segment | metric | n | 1a | 1b | rel | 95% interval |",
                  "|---|---|---|---|---|---|---|"]  # fmt: skip
        for r in t.filter(pl.col("segment_type").is_in(["all", "bundle", "mover", "cold_start"])
                          ).iter_rows(named=True):  # fmt: skip
            lines.append(
                f"| {r['segment_type']} {r['seg']} | {r['metric']} | {r['n']} | "
                f"{r['base']:.4f} | {r['challenger']:.4f} | {100 * r['rel']:+.2f}% | "
                f"[{100 * r['rel_lo']:+.2f}%, {100 * r['rel_hi']:+.2f}%] |"
            )
    for c, t in vs.items():
        lines += ["", f"## {c} vs {reference} (relative change; negative = {c} better)", "",
                  "| segment | metric | n | reference | challenger | rel | 95% interval |",
                  "|---|---|---|---|---|---|---|"]  # fmt: skip
        shown = ["all", "bundle", "xg", "manager", "horizon", "mover", "cold_start"]
        for r in t.filter(pl.col("segment_type").is_in(shown)).iter_rows(named=True):
            lines.append(
                f"| {r['segment_type']} {r['seg']} | {r['metric']} | {r['n']} | "
                f"{r['base']:.4f} | {r['challenger']:.4f} | {100 * r['rel']:+.2f}% | "
                f"[{100 * r['rel_lo']:+.2f}%, {100 * r['rel_hi']:+.2f}%] |"
            )
    for c in challengers:  # Phase 2: each context-group model against the 1b reference
        if reference is None or "_ctx-" not in c:
            continue
        if len(phase2.groups_of(c)) == 1:  # the per-group acceptance test
            p2 = phase2.group_report(pred, c, reference)
            (out / f"phase2_{c}.json").write_text(json.dumps(p2, indent=2, default=str))
            lines += [""] + phase2.markdown(p2)
        # the combined-model gate (D36) for any context model, a single kept group included
        cg = phase2.combined_report(pred, vs[c], c, reference, cfg.phase2_gate)
        (out / f"phase2_gate_{c}.json").write_text(json.dumps(cg, indent=2, default=str))
        lines += [""] + phase2.combined_markdown(cg)
        fe = phase2.feasibility(pred, c, reference)  # item 4: refit time against the reference
        (out / f"feasibility_{c}.json").write_text(json.dumps(fe, indent=2, default=str))
        lines += [""] + phase2.feasibility_markdown(fe)
    for c in challengers:  # D34: strength drift ahead of the refit against the plain model
        if reference is None or "_hz" not in c or c.replace("_hz", "") != reference:
            continue
        hr = refit_cadence.horizon_report(pred, c, reference)
        (out / f"horizon_{c}.json").write_text(json.dumps(hr, indent=2, default=str))
        lines += [""] + refit_cadence.horizon_markdown(hr)
    for c in challengers:  # D33: the results grid against the weekly reference
        if reference is None or not c.endswith("_rd"):
            continue
        rd = refit_cadence.report(pred, c, reference)
        (out / f"cadence_{c}.json").write_text(json.dumps(rd, indent=2, default=str))
        lines += [""] + refit_cadence.markdown(rd)
    if "mover_home" in pred.columns and pred["mover_home"].null_count() == 0:
        mb = mover_bias(pred)
        mb.write_csv(out / "mover_bias.csv")
        lines += [
            "",
            "## Promoted / relegated teams: actual − expected points per team-match",
            "",
            "| status | matches | model | n | gap | 95% ± |",
            "|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {r['status']} | {r['phase']} | {r['model']} | {r['n']} | "
            f"{r['gap']:+.3f} | {r['ci95']:.3f} |"
            for r in mb.iter_rows(named=True)
        ]
    if sens:
        lines += [
            "",
            "## Dev predictive prior sensitivity (§14.5: < 0.2%)",
            "",
            "| model | scale | n | 1X2 log-loss change | pass |",
            "|---|---|---|---|---|",
        ]
        lines += [f"| {s['model']} | x{s['scale']} | {s['n']} | {100 * s['rel']:.3f}% | "
                  f"{'yes' if s['passed'] else '**no**'} |" for s in sens]  # fmt: skip
    if gate is not None and phase2_challenger is not None:
        via = f" via route {', '.join(gate['routes'])}" if gate["routes"] else ""
        lines += ["", f"## Phase 2 promotion (D30, D36): {phase2_challenger} — "
                  f"**{gate['verdict']}**{via}", "",
                  f"Against {prod} rescored on this run's code; the gate's checks are in the "
                  "combined-model section above."]  # fmt: skip
    if gate is not None:
        if gate.get("opening") == "c2":
            lines += c2_gate_lines(gate)
        elif phase2_challenger is None:
            lines += ["", f"## Pre-registered gate (D18, D28): **{gate['verdict']}**", "",
                      "| check | value | limit | pass |", "|---|---|---|---|"]  # fmt: skip
            lines += [f"| {c['name']} | {100 * c['value']:+.2f}% | {100 * c['limit']:+.2f}% "
                      f"| {'yes' if c['passed'] else '**no**'} |"
                      for c in gate["checks"]]  # fmt: skip
        lines += [
            "",
            "## 1X2 reliability (warm matches)",
            "",
            "| model | outcome | bin | n | predicted | observed |",
            "|---|---|---|---|---|---|",
        ]
        lines += [f"| {r['model']} | {r['outcome']} | {int(r['bin'])} | {r['n']} | "
                  f"{r['predicted']:.3f} | {r['observed']:.3f} |"
                  for r in rel.iter_rows(named=True)]  # fmt: skip
    lines += c2_dev_section(pred, comps, cfg, out, holdout)
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    manifest = {
        "run": ("phase2_holdout" if phase2_challenger is not None else "c2_holdout"
                if holdout is not None and holdout.opening == "c2" else "phase1b_holdout"
                if holdout is not None else "phase1b_dev_backtest"),
        "opening": holdout.opening if holdout else None,
        "created_at": stamp, "parts": [p.name for p in parts],
        "config_hashes": sorted(b1["config_hash"].unique().to_list()),
        "evaluation_config_hash": _file_hash("config/evaluation.yml"),
        "lockfile_hash": _file_hash("uv.lock"), "refit_every_days": cadence,
        "grid_identical_to_1a": grid_ok, "predictive_sensitivity": sens,
        "reference": reference, "holdout_run": holdout.run_id if holdout else None,
        "verdict": gate["verdict"] if gate else None,
        "gate_failed": gate["failed"] if gate else None,
        **({"c2_model": gate["model"], "c2_leagues": gate["leagues"]}
           if gate and gate.get("opening") == "c2" else {}),
    }  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print("\n".join(lines))
    return out


def holdout_bundles(cfg: harness.EvalConfig, key: harness.HoldoutKey) -> list[str]:
    """The bundles a holdout opening scores: the eight C2 bundles for "c2" (D52), else the
    five."""
    return list(c2.load_config().bundles) if key.opening == "c2" else list(cfg.bundles)


def c2_model_name(model: str, league: int) -> str:
    """A C2 top flight's model_run name. Not the model's own name: serving finds its champion
    by model name alone (live.champion), which must stay the five's row (D52)."""
    return f"{model}_c2_{league}"


def c2_holdout_gate(pred: pl.DataFrame, cmp: pl.DataFrame, prod: str,
                    holdout: harness.HoldoutKey) -> dict[str, Any]:  # fmt: skip
    """C2 step 2 (g): the pre-registered D52 gate (config/c2_gate.yml), per top flight."""
    g = ho.load_c2_gate()
    top = {int(lg) for b in c2.load_config().bundles.values() for lg in b[:1]}
    if top != set(g.top_flights):
        raise SystemExit(f"c2_gate.yml top flights {sorted(g.top_flights)} are not the C2 "
                         f"bundles' {sorted(top)}")  # fmt: skip
    res = ho.c2_verdict(
        cmp, lambda lids: compare(pred.filter(pl.col("league_id").is_in(lids)), prod), g
    )
    return {"model": prod, "opening": "c2", **res,
            "leagues": {str(k): v for k, v in res["leagues"].items()},
            "gate": g.model_dump(), "holdout_run": holdout.run_id}  # fmt: skip


def c2_gate_lines(gate: dict[str, Any]) -> list[str]:
    lines = ["", f"## Pre-registered C2 gate (D52; D18, D28 per top flight): "
             f"**{gate['verdict']}**", "",
             f"Pooled over: {', '.join(str(x) for x in gate['pooled_over']) or 'none'}.", "",
             "| top flight | status | reasons |", "|---|---|---|"]  # fmt: skip
    lines += [f"| {lg} | **{v['status']}** | {'; '.join(v['reasons']) or '-'} |"
              for lg, v in gate["leagues"].items()]  # fmt: skip
    lines += ["", "| check | value | limit | pass |", "|---|---|---|---|"]
    lines += [f"| {c['name']} | {100 * c['value']:+.2f}% | {100 * c['limit']:+.2f}% "
              f"| {'yes' if c['passed'] else '**no**'} |" for c in gate["checks"]]  # fmt: skip
    return lines


C2_XG_SEASON = 2023  # the one dev season with xG in the C2 top flights (reported apart)


def c2_dev_section(pred: pl.DataFrame, comps: dict[str, pl.DataFrame], cfg: harness.EvalConfig,
                   out: Path, holdout: harness.HoldoutKey | None) -> list[str]:  # fmt: skip
    """C2 step 2 (e), D52: on a dev run of C2 bundles only, the no-harm verdict per model
    (no top flight worse than Phase 1a by more than the segment limit on any D28 metric),
    the 2023/24 xG season apart, and 1X2 reliability. Nothing for the five or a holdout."""
    bundles = pred["bundle"].unique().to_list()
    if holdout is not None or not bundles or not all(c2.is_c2(str(b)) for b in bundles):
        return []
    lines: list[str] = []
    verdicts = {}
    for c, t in comps.items():
        v = c2.dev_verdict(t, cfg.phase1b_gate)
        verdicts[c] = v
        xs = compare(pred.filter(pl.col("season") == C2_XG_SEASON), c)
        xs.write_csv(out / f"compare_{c}_{C2_XG_SEASON}.csv")
        lines += ["", f"## C2 dev, no harm (D52): {c} — **{v['verdict']}**", "",
                  f"No top flight worse than Phase 1a by more than "
                  f"{100 * cfg.phase1b_gate.max_segment_rel_worse:.1f}% on any D28 metric "
                  "(warm matches). The gain is the holdout's to decide.", "",
                  "| check | value | limit | pass |", "|---|---|---|---|"]  # fmt: skip
        lines += [f"| {k['name']} | {100 * k['value']:+.2f}% | {100 * k['limit']:+.2f}% | "
                  f"{'yes' if k['passed'] else '**no**'} |" for k in v["checks"]]  # fmt: skip
        lines += ["", f"### {c} vs Phase 1a, {C2_XG_SEASON}/{C2_XG_SEASON + 1 - 2000} only "
                  "(the xG season; reported)", "",
                  "| segment | metric | n | rel | 95% interval |",
                  "|---|---|---|---|---|"]  # fmt: skip
        for r in xs.filter(pl.col("segment_type").is_in(["all", "league_id"])
                           & pl.col("metric").is_in(["1X2:log_loss", "1X2:rps"])
                           ).iter_rows(named=True):  # fmt: skip
            lines.append(f"| {r['segment_type']} {r['seg']} | {r['metric']} | {r['n']} | "
                         f"{100 * r['rel']:+.2f}% | [{100 * r['rel_lo']:+.2f}%, "
                         f"{100 * r['rel_hi']:+.2f}%] |")  # fmt: skip
    (out / "c2_dev.json").write_text(json.dumps(verdicts, indent=2))
    rel = ho.reliability(pred)
    rel.write_csv(out / "reliability.csv")
    lines += [
        "",
        "## 1X2 reliability (warm matches)",
        "",
        "| model | outcome | bin | n | predicted | observed |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {r['model']} | {r['outcome']} | {int(r['bin'])} | {r['n']} | "
        f"{r['predicted']:.3f} | {r['observed']:.3f} |"
        for r in rel.iter_rows(named=True)
    ]
    return lines


def record(out: Path, session: Any, seed: int = RunSpec.seed) -> int:
    """One model_run row (§14.8) per 1b model in an assembled report; status "ok" for a dev
    backtest (evidence, not a promotion), the gate's verdict for the holdout run."""
    from adatta.db import models
    from adatta.eval.baseline import _git_sha

    manifest = json.loads((out / "manifest.json").read_text())
    pred = pl.read_parquet(out / "predictions.parquet")
    snap = pred.select("match_id", "hg", "ag").unique().sort("match_id")
    snap_hash = hashlib.sha256(snap.write_csv().encode()).hexdigest()
    hashes = ",".join(manifest["config_hashes"])
    if len(hashes) > 64:
        hashes = hashlib.sha256(hashes.encode()).hexdigest()
    n = 0
    s = session
    ref = manifest.get("reference")
    created = datetime.strptime(manifest["created_at"], "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
    if manifest.get("opening") == "c2":  # D52: one row per top flight, with its reasons
        model = manifest["c2_model"]
        cmp = pl.read_csv(out / f"compare_{model}.csv", schema_overrides={"seg": pl.String})
        for lg, v in manifest["c2_leagues"].items():
            c = cmp.filter((pl.col("segment_type") == "league_id") & (pl.col("seg") == lg))
            keys = ("n", "base", "challenger", "rel", "rel_lo", "rel_hi")
            s.add(models.ModelRun(
                model_name=c2_model_name(model, int(lg)), component="c2",
                status=v["status"], created_at=created, window="holdout",
                git_commit=_git_sha(), config_hash=hashes,
                lockfile_hash=manifest["lockfile_hash"], data_snapshot_hash=snap_hash,
                seed=seed, report_path=str(out),
                backtest_scores={r["metric"]: {k: r[k] for k in keys}
                                 for r in c.iter_rows(named=True)},
                manifest={**manifest, "league_id": int(lg), "reasons": v["reasons"]},
            ))  # fmt: skip
            n += 1
        s.flush()
        return n
    for f in sorted(out.glob("compare_*.csv")):
        if ref is not None and f.stem == f"compare_{ref}":
            continue  # recorded by its own run
        c = pl.read_csv(f).filter(pl.col("segment_type") == "all")
        keys = ("n", "base", "challenger", "rel", "rel_lo", "rel_hi")
        scores = {r["metric"]: {k: r[k] for k in keys} for r in c.iter_rows(named=True)}
        s.add(models.ModelRun(
            model_name=f.stem.removeprefix("compare_"),
            component="phase2" if "_ctx-" in f.stem else "phase1b",
            status=manifest.get("verdict") or "ok", created_at=created,
            window="holdout" if manifest.get("holdout_run") else "dev", git_commit=_git_sha(),
            config_hash=hashes, lockfile_hash=manifest["lockfile_hash"],
            data_snapshot_hash=snap_hash, seed=seed, report_path=str(out),
            backtest_scores=scores, manifest=manifest,
        ))  # fmt: skip
        n += 1
    s.flush()
    return n


# --------------------------------------------------------------------------- CLI


def _store(local_root: str) -> RawStore:
    from adatta.config import Settings

    s = Settings()
    return make_store(s) if s.storage_backend == "r2" else LocalStore(local_root)


def _load(leagues: list[int], xg: bool = False, manager: bool = False) -> pl.DataFrame:
    from adatta.db.session import get_session

    with get_session() as s:
        lag = harness.load_config().result_available_after_hours
        from adatta.eval import p6a, p6b, p6c, p6d, p6e, wclub, youth

        if c2.bundle_for(leagues) is not None:  # C2 scope: rounds, targets, availability
            df, _ = c2.load_matches(s, leagues, lag)
        elif p6a.bundle_for(leagues) is not None:  # Phase 6 wave A (D103), on C2's rules
            df, _ = p6a.load_matches(s, leagues, lag)
        elif p6b.bundle_for(leagues) is not None:  # Phase 6 wave B (D108), as wave A
            df, _ = p6b.load_matches(s, leagues, lag)
        elif wclub.bundle_for(leagues) is not None:  # women's club leagues (D119), as wave B
            df, _ = wclub.load_matches(s, leagues, lag)
        elif p6c.bundle_for(leagues) is not None:  # Phase 6 wave C (D120), as wave B
            df, _ = p6c.load_matches(s, leagues, lag)
        elif p6d.bundle_for(leagues) is not None:  # Phase 6 wave D (D120), as wave B
            df, _ = p6d.load_matches(s, leagues, lag)
        elif p6e.bundle_for(leagues) is not None:  # Phase 6 wave D second half (D120)
            df, _ = p6e.load_matches(s, leagues, lag)
        elif youth.bundle_for(leagues) is not None:  # youth club leagues (D121), as wave B
            df, _ = youth.load_matches(s, leagues, lag)
        else:
            df, _ = harness.load_matches(s, leagues)
        if xg:
            df = df.join(harness.load_xg(s, leagues), on="match_id", how="left")
        if manager:
            df = df.join(harness.load_coaches(s, leagues), on="match_id", how="left")
        s.rollback()
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--bundle", required=True)
    r.add_argument("--season", type=int, action="append", required=True)
    r.add_argument("--structure", default="strength_open", choices=ts.STRUCTURES)
    r.add_argument("--prior-scale", type=float, default=1.0)
    r.add_argument("--shifts", action="store_true", help="D16 promotion/relegation shift")
    r.add_argument("--form", action="store_true", help="AR(1) short-term form (§5.2)")
    r.add_argument(
        "--xg",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="xG auxiliary likelihood (§5.2); default on for strength_open",
    )
    r.add_argument("--manager", action="store_true", help="manager-change widening (§5.2)")
    r.add_argument("--widen", action="store_true", help="strength drift ahead of the refit (D34)")
    r.add_argument(
        "--warm",
        action="store_true",
        help="each refit from the previous one, parts as contiguous blocks (D68)",
    )
    r.add_argument("--goal-walk", action="store_true",
                   help="D123 A: the league goal level as a monthly random walk")  # fmt: skip
    r.add_argument("--walk-scale", type=float, default=1.0,
                   help="D123 A: multiplier on the walk's step-sd prior scale")  # fmt: skip
    r.add_argument(
        "--group",
        action="append",
        default=[],
        help="Phase 2 context group (G1-G8 or its name); repeatable",
    )
    r.add_argument(
        "--fit-hash",
        default="",
        help="read the served model's cached dev fits under this hash, never refit (P3-l)",
    )
    r.add_argument(
        "--context",
        default="latest",
        help="context snapshot digest (with --group), default the latest",
    )
    r.add_argument("--target-horizon-hours", type=float, default=1.0,
                   help="score targets with context at kickoff - this (1 or 48)")  # fmt: skip
    r.add_argument("--every-days", type=int, default=None, help="default: D14 dev cadence")
    r.add_argument(
        "--grid",
        default="weekly",
        choices=harness.GRIDS,
        help="results = Mondays plus results-triggered refits (D33, 7 days)",
    )
    r.add_argument("--draws", type=int, default=2000)
    r.add_argument("--chains", type=int, default=4)
    r.add_argument("--target-accept", type=float, default=RunSpec.target_accept)
    r.add_argument("--only", default="", metavar="DATE,...",
                   help="refit only these as-of dates, YYYY-MM-DD (a redo, D128)")  # fmt: skip
    r.add_argument("--only-tag", default="", metavar="TAG",
                   help="with --only: the part's file-name tag, so a redo's chunks never "
                        "overwrite each other")  # fmt: skip
    r.add_argument("--limit", type=int, default=None, help="first N refits only (smoke test)")
    r.add_argument(
        "--part",
        default="0/1",
        metavar="K/N",
        help="every N-th refit from the K-th (N jobs per bundle-season)",
    )
    r.add_argument("--out", default="reports/phase1b/backtest/parts")
    r.add_argument("--cache", default="data/cache", help="local cache root (if not R2)")
    r.add_argument("--holdout", default=None, metavar="RUN_ID",
                   help="score the locked holdout for the run that claimed it (production "
                        "spec, weekly cadence, holdout seasons only)")  # fmt: skip
    r.add_argument("--opening", default="phase1b", choices=sorted(ho.MARKERS),
                   help="which holdout opening --holdout belongs to (D30)")  # fmt: skip
    r.add_argument(
        "--reread",
        action="store_true",
        help="--holdout is a D165 read of an opened holdout (holdout.claim_reread)",
    )
    r.add_argument("--promotion", action="store_true",
                   help="score the Phase 2 promotion spec pinned in "
                        "config/phase2_promotion.yml (groups and snapshot)")  # fmt: skip
    r.add_argument("--upload", default=None, metavar="RUN_ID",
                   help="also put the part in the store under backtest/parts/RUN_ID/ (CI: "
                        "match-level data stays out of public artifacts)")  # fmt: skip
    a = sub.add_parser("assemble")
    a.add_argument("--parts", default="reports/phase1b/backtest/parts")
    a.add_argument("--out", default="reports/phase1b/backtest")
    a.add_argument(
        "--fetch",
        nargs="*",
        default=[],
        metavar="RUN_ID/NAME",
        help="first fetch these parts from the store's backtest/parts/ (several runs may be "
        "combined, e.g. x1 with x0.5 and x2, or strength_open with independent)",
    )
    a.add_argument("--cache", default="data/cache")
    a.add_argument("--opening", default="phase1b", choices=sorted(ho.MARKERS),
                   help="which holdout opening --holdout belongs to (D30)")  # fmt: skip
    a.add_argument("--record", action="store_true", help="write model_run rows to the DB")
    a.add_argument(
        "--vs",
        default=None,
        metavar="MODEL",
        help="also compare every other 1b model with this one (fetched with it)",
    )
    a.add_argument(
        "--upload-report",
        action="store_true",
        help="put the report in the store under backtest/reports/",
    )
    a.add_argument(
        "--holdout",
        default=None,
        metavar="RUN_ID",
        help="the parts are this holdout run's: apply the pre-registered gate",
    )
    c = sub.add_parser("claim-holdout", help="open the locked holdout for one run, once")
    c.add_argument("--run-id", required=True)
    c.add_argument("--opening", default="phase1b", choices=sorted(ho.MARKERS))
    c.add_argument("--cache", default="data/cache")
    args = ap.parse_args()

    cfg = harness.load_config()
    prod = production_spec(cfg).model_name
    if args.cmd == "claim-holdout":
        from adatta.eval.baseline import _git_sha

        if args.opening == "phase2":
            promo = promotion_spec(cfg)
            if promo is None:
                raise SystemExit("config/phase2_promotion.yml is not set: nothing to open for")
            marker = ho.claim(_store(args.cache), args.run_id, promo.model_name, _git_sha(),
                              "phase2", [promo.model_name, prod])  # fmt: skip
        else:
            marker = ho.claim(_store(args.cache), args.run_id, prod, _git_sha(), args.opening)
        print(f"holdout {args.opening} opening made by run {marker['run_id']} for "
              f"{', '.join(marker.get('models') or [marker['model']])} "
              f"at {marker['opened_at']}")  # fmt: skip
        return
    if args.cmd == "assemble":
        parts = Path(args.parts)
        store = _store(args.cache)
        parts.mkdir(parents=True, exist_ok=True)
        for ref in args.fetch:
            got = fetch_part(store, ref)
            if not got:  # its refit job failed: report what exists, say what is missing
                print(f"missing part {ref} (skipped)")
            for name, data in got:
                (parts / name).write_bytes(data)
        key = ho.unlock(store, args.holdout, prod, args.opening) if args.holdout else None
        out = assemble(parts, Path(args.out), cfg, _load, args.vs, key)
        if args.record:
            from adatta.db.session import get_session

            with get_session() as s:
                n = record(out, s)
                s.commit()
            print(f"recorded {n} model_run rows")
        if args.upload_report:
            for f in out.iterdir():
                store.put(f"{CACHE_PREFIX}/reports/{out.name}/{f.name}", f.read_bytes())
        return
    if args.promotion:  # the pinned challenger: its groups and its snapshot, nothing else
        promo = promotion_spec(cfg)
        if promo is None:
            raise SystemExit("config/phase2_promotion.yml is not set")
        if args.group or args.context not in ("latest", cfg.promotion.context):
            raise SystemExit("--promotion takes its groups and snapshot from the config")
        args.group, args.context = list(promo.groups), cfg.promotion.context
    every = args.every_days or cfg.dev_iteration_refit_every_days
    spec = RunSpec(structure=args.structure, prior_scale=args.prior_scale, draws=args.draws,
                   chains=args.chains, target_accept=args.target_accept,
                   every_days=every, shifts=args.shifts,
                   form=args.form,
                   xg=args.structure == "strength_open" if args.xg is None else args.xg,
                   manager=args.manager, groups=cv.resolve(args.group),
                   grid=args.grid, widen=args.widen, warm=args.warm,
                   goal_walk=args.goal_walk, walk_scale=args.walk_scale)  # fmt: skip
    if spec.goal_walk:
        from adatta.model import goal_walk as gw

        gw.check_spec(spec)
    elif spec.walk_scale != 1.0:
        raise SystemExit("--walk-scale needs --goal-walk")
    leagues = c2.leagues_of(args.bundle, cfg.bundles)
    df = _load(leagues, spec.xg, spec.manager)
    target_ctx, target_h = None, timedelta(hours=args.target_horizon_hours)
    if spec.groups:  # training rows at kickoff - 1 h; targets at the chosen horizon
        ctx, snapshot = context_table.load(_store(args.cache), cv.HEADLINE_HORIZON, args.context)
        df = context_table.attach(df, ctx)
        if "cohesion" in spec.groups:  # P3-l (D101): close milestone only; null elsewhere
            from adatta.features import cohesion as ch

            app = ch.load(_store(args.cache), leagues, range(2016, max(args.season) + 1))
            df = df.join(ch.table(app, df), on="match_id", how="left")
        # the draws are keyed by the columns the groups read, over the seasons the plan uses,
        # so a rebuilt snapshot that changes nothing they read reuses the fitted draws
        used = df.filter(pl.col("season") <= max(args.season)).select(cv.input_columns(spec.groups))
        digest = context_table.digest(used)
        spec = replace(spec, context=digest)
        print(f"context snapshot {snapshot}, group digest {digest}")
        if target_h != cv.HEADLINE_HORIZON:
            target_ctx, _ = context_table.load(_store(args.cache), target_h)
    k_part, n_part = (int(x) for x in args.part.split("/"))
    part = (k_part, n_part)
    only = frozenset(filter(None, args.only.split(","))) or None
    if bool(only) != bool(args.only_tag):
        raise SystemExit("--only and --only-tag go together")
    t0 = time.time()
    if args.holdout and spec.groups and args.context != cfg.promotion.context:
        raise SystemExit("a holdout run reads the pinned snapshot only")
    unlock = ho.unlock_reread if args.reread else ho.unlock
    key = (unlock(_store(args.cache), args.holdout, spec.model_name, args.opening)
           if args.holdout else None)  # fmt: skip
    served = production_spec(cfg)
    if args.fit_hash and (spec.groups or replace(spec, every_days=served.every_days) != served):
        # the served model on any refit interval: its weekly cache holds every Monday
        raise SystemExit("--fit-hash reads the served model's cached dev fits only")
    pred = run(df, leagues, args.bundle, cfg, args.season, spec, _store(args.cache),
               cache_hash=args.fit_hash or None,
               limit=args.limit, holdout=key, target_context=target_ctx,
               target_horizon=target_h, part=part, only=only)  # fmt: skip
    pred = pred.with_columns(
        refit_every_days=pl.lit(every),
        plan_seasons=pl.lit("-".join(str(s) for s in sorted(args.season))),
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seasons = "-".join(str(s) for s in args.season)
    tag = f"_{args.only_tag}" if only else ""
    path = out / f"{spec.model_name}_{args.bundle}_{seasons}{part_suffix(part)}{tag}.parquet"
    pred.write_parquet(path)
    if args.upload:
        _store(args.cache).put(f"{CACHE_PREFIX}/parts/{args.upload}/{path.name}",
                               path.read_bytes())  # fmt: skip
    warm = pred.filter(~pl.col("cold_start"))
    print(
        f"{len(pred)} predictions ({warm.height} warm) in {time.time() - t0:.0f} s; "
        f"warm 1X2 log loss {_mean(warm['1X2:log_loss']):.4f}, "
        f"OU2.5 log loss {_mean(warm['OU2.5:log_loss']):.4f} -> {path}"
    )


if __name__ == "__main__":
    main()
