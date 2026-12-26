"""D158 part 5: the baseline countries' cups, served on D151's model blended with base rates.

Every tie of a cup in `config/baseline_cups.yml` whose country has a served baseline bundle (C2,
waves A and B) is forecast from the bundle's weekly refit as D151's A1 scores it (the home
side's league, a swapped venue with the sides exchanged, `h` on the home term and `s` on the gap).
A side outside the fit starts from the bundle's lowest division's average side plus an offset
pair by depth. The matrix is blended with the tie class's base matrix: P = w x M + (1 - w) x B.
The gate is `config/cup_blend_gate.yml`; the dev run is `adatta.eval.cup_blend`.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.stats import poisson
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.db import models
from adatta.eval import baseline_cups as bc
from adatta.model import dixon_coles as dc

Arr = NDArray[np.float64]

GATE = "config/cup_blend_gate.yml"
COMPONENT = MODEL = "cup_blend"
WINDOW = "live"
PROVISIONAL = "provisional"
OUT_H, OUT_A, OUT_BOTH = "home_outside", "away_outside", "both_outside"
CLASSES = (bc.SAME, bc.HOME_UP, bc.AWAY_UP, OUT_H, OUT_A, OUT_BOTH)
DEPTHS = ("below_1", "below_2")
PARAMS = ("h", "s", "oa_below_1", "od_below_1", "oa_below_2", "od_below_2")
START = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
SIDE = ("base", "home_term", "ha", "hd", "aa", "ad", "rho")


@cache
def gate(path: str = GATE) -> dict[str, Any]:
    out: dict[str, Any] = yaml.safe_load(Path(path).read_text())["cup_blend_gate"]
    return out


def lowest(leagues: Sequence[int], tier: dict[int, int]) -> tuple[int, str]:
    """The bundle's lowest division (the last of the lowest tier) and its depth class."""
    deepest = max(tier.get(lg, 1) for lg in leagues)
    low = [lg for lg in leagues if tier.get(lg, 1) == deepest][-1]
    return low, ("below_1" if deepest <= 1 else "below_2")


def tie_class(out_h: bool, out_a: bool, div_h: int | None, div_a: int | None) -> str:
    if out_h and out_a:
        return OUT_BOTH
    if out_h:
        return OUT_H
    if out_a:
        return OUT_A
    if div_h is None or div_a is None or div_h == div_a:
        return bc.SAME
    return bc.HOME_UP if div_h < div_a else bc.AWAY_UP


def parts(fit: Any, home: int, away: int, league_h: int | None, league_a: int | None,
          low: int) -> dict[str, Any]:  # fmt: skip
    """One tie's pieces, oriented (rows = the side at home): the tie's league is the home side's
    (the away side's when the home side is outside every bundle league, else the lowest
    division); a side with no match in the fit's window is `out` and takes the lowest
    division's average side, the offsets added later (`rates`)."""
    ix = {int(t): i for i, t in enumerate(fit.team_ids)}
    p = fit.params
    tie = next(lg for lg in (league_h, league_a, low) if lg is not None and lg in fit.leagues)
    li, lo = fit.leagues.index(tie), fit.leagues.index(low)

    def strength(team: int) -> tuple[float, float, bool]:
        i = ix.get(team)
        if i is None:
            return float(fit.league_att[lo]), float(fit.league_def[lo]), True
        return float(p.attack[i]), float(p.defence[i]), False

    (ha, hd, oh), (aa, ad, oa) = strength(home), strength(away)
    return {"base": float(p.mu + p.mu_league[li]), "home_term": float(p.home_league[li]),
            "ha": ha, "hd": hd, "aa": aa, "ad": ad, "rho": float(p.rho),
            "out_h": oh, "out_a": oa}  # fmt: skip


def rates(d: pl.DataFrame, x: Arr) -> tuple[Arr, Arr]:
    """(lam, mu) of every tie under x = (h, s, the four offsets)."""
    base, home, ha, hd, aa, ad = (d[c].to_numpy() for c in ("base", "home_term", "ha", "hd",
                                                          "aa", "ad"))  # fmt: skip
    deep = (d["depth"] == "below_2").to_numpy()
    oa, od = np.where(deep, x[4], x[2]), np.where(deep, x[5], x[3])
    o_h, o_a = d["out_h"].to_numpy().astype(float), d["out_a"].to_numpy().astype(float)
    ha, hd, aa, ad = ha + oa * o_h, hd + od * o_h, aa + oa * o_a, ad + od * o_a
    both, gap = (ha - ad + aa - hd) / 2, (ha - ad - aa + hd) / 2
    return (np.exp(base + x[0] * home + both + x[1] * gap), np.exp(base + both - x[1] * gap))


def _nll(x: Arr, scored: pl.DataFrame, level: pl.DataFrame) -> float:
    lam, mu = rates(scored, x)
    hg, ag, rho = (scored[c].to_numpy() for c in ("hg", "ag", "rho"))
    tau = np.select(
        [(hg == 0) & (ag == 0), (hg == 0) & (ag == 1), (hg == 1) & (ag == 0),
         (hg == 1) & (ag == 1)],
        [1 - lam * mu * rho, 1 + lam * rho, 1 + mu * rho, 1 - rho], 1.0)  # fmt: skip
    ll = poisson.logpmf(hg, lam) + poisson.logpmf(ag, mu) + np.log(np.maximum(tau, dc.TAU_FLOOR))
    total = float(ll.sum())
    if level.height:
        lam, mu = rates(level, x)
        # floored as tau is: a trial step of the optimiser can drive a draw's mass to 0, and an
        # infinite likelihood stopped the 2026-12-26 dev run's fit at its start (plan, part 5)
        dm = np.maximum(dc.draw_mass(lam, mu, level["rho"].to_numpy()), DRAW_FLOOR)
        total += float(np.log(dm).sum())
    return -total if np.isfinite(total) else BIG


# goals per side in a cup tie's score grid (owner, 2026-12-26: "Widen the grid, rerun"): 20 left
# 0.34% of two Welsh mismatches' mass beyond it (a top side against a club outside the fitted
# divisions, about 11 goals expected); at 30 that mass is under 1e-5
MAX_GOALS = 30
DRAW_FLOOR = 1e-300
BIG = 1e300  # a non-finite likelihood at a trial point: rejected by the line search


def fit_params(train: pl.DataFrame) -> Arr:
    """x by the ties' score likelihood (a tie only known to be level gives its draw's)."""
    lo, hi = gate()["offset_bounds"]
    scored, level = train.filter(~pl.col("level")), train.filter(pl.col("level"))
    res = minimize(_nll, START.copy(), args=(scored, level), method="L-BFGS-B",
                   bounds=[bc.BOUNDS, bc.BOUNDS] + [(lo, hi)] * 4)  # fmt: skip
    if not res.success:
        raise RuntimeError(f"cup terms: {res.message}")
    return np.asarray(res.x, dtype=float)


# ------------------------------------------------------------------------ base rates


def class_stats(train: pl.DataFrame) -> dict[str, dict[str, Any]]:
    """Per class: its scored ties' (home, away, count) triples and mean goals (the pooled
    means where a class has none)."""
    g = train.filter(~pl.col("level"))
    pooled = (float(g["hg"].to_numpy().mean()), float(g["ag"].to_numpy().mean())) if g.height else (
        1.3, 1.1)  # fmt: skip
    out: dict[str, dict[str, Any]] = {}
    for c in CLASSES:
        k = g.filter(pl.col("cls") == c)
        cnt = k.group_by("hg", "ag").len().sort("hg", "ag")
        out[c] = {"n": k.height,
                  "lam": float(k["hg"].to_numpy().mean()) if k.height else pooled[0],
                  "mu": float(k["ag"].to_numpy().mean()) if k.height else pooled[1],
                  "counts": [[int(a), int(b), int(n)] for a, b, n in cnt.iter_rows()]}  # fmt: skip
    return out


def base_at(stats: dict[str, Any], goals: int, a: float | None = None) -> Arr:
    """B of one class on a (goals + 1)^2 grid: its counts (clipped at the edge) smoothed toward
    the independent Poisson at its mean goals with `a` pseudo-ties."""
    a = float(gate()["smoothing_a"]) if a is None else a
    g = np.arange(goals + 1)
    p0 = np.outer(poisson.pmf(g, stats["lam"]), poisson.pmf(g, stats["mu"]))
    p0 /= p0.sum()
    c = np.zeros((goals + 1, goals + 1))
    for h, w, n in stats["counts"]:
        c[min(h, goals), min(w, goals)] += n
    b = (c + a * p0) / (float(stats["n"]) + a)
    out: Arr = b / b.sum()
    return out


# ------------------------------------------------------------------------ serving rows


def provisional(session: Session) -> models.ModelRun | None:
    """The latest recorded cup blend (terms, offsets, base stats and w per class)."""
    MR = models.ModelRun
    return session.scalars(
        select(MR).where(MR.component == COMPONENT, MR.model_name == MODEL,
                         MR.window == WINDOW, MR.status == PROVISIONAL)
        .order_by(MR.created_at.desc(), MR.model_run_id.desc())
    ).first()  # fmt: skip


def matrix(row: models.ModelRun, d: pl.DataFrame, goals: int) -> tuple[Arr, float, float]:
    """(P, the model's tail beyond `goals`, w) of one oriented tie frame row."""
    man = row.manifest
    x = np.array([man["params"][k] for k in PARAMS], dtype=float)
    lam, mu = rates(d, x)
    m, tail = dc.score_matrix(float(lam[0]), float(mu[0]), float(d["rho"][0]), goals)
    cls = str(d["cls"][0])
    w = float(man["w"][cls])
    b = base_at(man["stats"][cls], goals)
    out: Arr = w * m + (1.0 - w) * b
    return out, float(tail), w
