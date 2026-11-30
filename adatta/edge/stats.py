"""Intervals clustered by match, the calibration cross-check (§15.4) and segment summaries
for the edge analytics view (D80). A match's selections are not independent (one result
settles all of them), so every interval treats the match as the unit."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from adatta.edge.clv import Selection

Arr = NDArray[np.float64]
Z = 1.959963984540054
THIN_SELECTIONS, THIN_MATCHES = 200, 100  # below either, a segment is thin (no headline)
ECE_BINS = 10
# 0.99 per outcome: the five calibrated outcomes share 0.95, as in the edge test (D80, amended
# 2026-11-30), so a segment is labelled by the test's own rule
ECE_SIMS, ECE_QUANTILE, ECE_SEED = 200, 0.99, 20261130
# the outcomes whose ECE the cross-check reads: a two-way market's other side has the same
CALIBRATED = (("1X2", "home"), ("1X2", "draw"), ("1X2", "away"), ("OU2.5", "over"),
              ("BTTS", "yes"))  # fmt: skip

Interval = tuple[float, float | None, float | None]  # mean, lo, hi


def clustered(x: Arr, cluster: NDArray[np.int64]) -> Interval:
    """The mean with a 95% interval clustered by `cluster` (the CR1 sandwich: residuals summed
    within each cluster, scaled by C / (C - 1)). None bounds with fewer than two clusters."""
    n = len(x)
    if n == 0:
        return float("nan"), None, None
    m = float(x.mean())
    ids, inv = np.unique(cluster, return_inverse=True)
    c = len(ids)
    if c < 2:
        return m, None, None
    r = np.bincount(inv, weights=x - m)
    se = float(np.sqrt(c / (c - 1) * (r**2).sum()) / n)
    return m, m - Z * se, m + Z * se


def boot_clustered(x: Arr, cluster: NDArray[np.int64], n_boot: int, seed: int,
                   level: float = 0.95) -> tuple[float, float]:  # fmt: skip
    """A percentile bootstrap interval of the pooled mean, resampling clusters (matches)."""
    ids, inv = np.unique(cluster, return_inverse=True)
    sums = np.bincount(inv, weights=x)
    counts = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    means = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def ece(p: Arr, hit: Arr, bins: int = ECE_BINS) -> float:
    """Expected calibration error over equal-count bins (as `eval.phase2.ece`)."""
    if len(p) == 0:
        return float("nan")
    order = np.argsort(p, kind="stable")
    return float(sum(len(ch) * abs(float(p[ch].mean()) - float(hit[ch].mean()))
                     for ch in np.array_split(order, bins) if len(ch)) / len(p))  # fmt: skip


@dataclass(frozen=True)
class EceCheck:
    market: str
    selection: str
    n: int
    ece: float
    limit: float  # the noise floor: the ECE_QUANTILE of ECE when outcomes follow our forecast
    passed: bool


def ece_check(market: str, selection: str, p: Arr, hit: Arr, n_sims: int = ECE_SIMS,
              seed: int = ECE_SEED, q: float = ECE_QUANTILE) -> EceCheck:  # fmt: skip
    """Our ECE against its noise floor: outcomes drawn from our own forecasts (each outcome's
    hit is Bernoulli(p) at its margin, which is all a one-outcome ECE reads)."""
    e = ece(p, hit)
    order = np.argsort(p, kind="stable")
    chunks = [ch for ch in np.array_split(order, ECE_BINS) if len(ch)]
    rng = np.random.default_rng(seed)
    sims = rng.random((n_sims, len(p))) < p  # (n_sims, n)
    tot = np.zeros(n_sims)
    for ch in chunks:
        tot += len(ch) * np.abs(p[ch].mean() - sims[:, ch].mean(axis=1))
    lim = float(np.quantile(tot / len(p), q)) if len(p) else float("nan")
    return EceCheck(market, selection, len(p), e, lim, bool(e <= lim))


# (market, selection, our p, came in) for one match's forecast at the segment's milestone
FcRow = tuple[int, str, str, float, bool]  # match, market, selection, p, hit


@dataclass(frozen=True)
class Summary:
    n: int
    matches: int
    clv: Interval
    roi: Interval
    ev: float
    edge: float
    hit_rate: float
    ours: float
    hit_minus_ours: Interval
    calibration: list[EceCheck]
    thin: bool
    label: str  # "edge" / "calibration not validated" / "no edge shown" / "thin"


def summarize(sels: Sequence[Selection], fc: Sequence[FcRow],
              n_sims: int = ECE_SIMS) -> Summary | None:  # fmt: skip
    """A segment's selections (settled, with a close), and the forecasts of its matches at
    its milestone for the calibration cross-check (§15.4: edge and calibration are always
    read together). An edge is labelled only when the CLV interval excludes 0 from above, the
    segment is not thin, and both cross-checks pass:
    (a) every calibrated outcome's ECE on these matches within its noise floor;
    (b) the selections' hit rate minus our mean probability has an interval reaching 0."""
    s = [x for x in sels if x.clv is not None and x.won is not None]
    if not s:
        return None
    cl = np.array([x.match_id for x in s], dtype=np.int64)
    clv = np.array([x.clv for x in s], dtype=float)
    profit = np.array([x.profit for x in s], dtype=float)
    won = np.array([x.won for x in s], dtype=float)
    ours = np.array([x.ours for x in s])
    hm = clustered(won - ours, cl)
    mids = set(cl.tolist())
    checks = []
    for mk, sel in CALIBRATED:
        rows = [r for r in fc if r[0] in mids and r[1] == mk and r[2] == sel]
        if len({r[0] for r in rows}) >= 2:
            p = np.array([r[3] for r in rows])
            hit = np.array([r[4] for r in rows], dtype=float)
            checks.append(ece_check(mk, sel, p, hit, n_sims))
    c = clustered(clv, cl)
    thin = len(s) < THIN_SELECTIONS or len(mids) < THIN_MATCHES
    guard = all(k.passed for k in checks) and (hm[2] is None or hm[2] >= 0)
    if thin:
        label = "thin"
    elif c[1] is not None and c[1] > 0:
        label = "edge" if guard else "calibration not validated"
    else:
        label = "no edge shown"
    return Summary(
        n=len(s), matches=len(mids), clv=c, roi=clustered(profit, cl),
        ev=float(np.mean([x.ev for x in s])), edge=float(np.mean([x.edge for x in s])),
        hit_rate=float(won.mean()), ours=float(ours.mean()), hit_minus_ours=hm,
        calibration=checks, thin=thin, label=label,
    )  # fmt: skip
