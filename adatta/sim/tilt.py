"""D82's dispersion tilt on a 90-minute score matrix (docs/PHASE1B_TASKS.md section 9).

m'(i, j) ∝ m(i, j) · w_h(i) · w_a(j), w(k) = exp(β·k) · (k!)^(−δ): the Conway-Maxwell-Poisson
shape, which tightens a side's goal count for δ > 0 (δ = 0 leaves m unchanged). β_h and β_a
are solved per matrix so each side's expected goals is unchanged: the tilt moves spread, not
strength. Dixon-Coles' low-score dependence and the draw term stay in m.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.special import gammaln

Arr = NDArray[np.float64]
SWEEPS, NEWTON = 4, 3  # alternating sides x Newton steps per side; converges to ~1e-12


def tilt(m: Arr, delta_home: float, delta_away: float) -> Arr:
    """The tilted matrix (or per-draw matrices, (draws, n, n)), renormalised, each side's
    mean goals equal to m's."""
    m = np.asarray(m, dtype=np.float64)
    one = m.ndim == 2
    if one:
        m = m[None]
    if delta_home == 0 and delta_away == 0:
        out = m / m.sum(axis=(1, 2), keepdims=True)
        return out[0] if one else out
    n = m.shape[1]
    k = np.arange(n, dtype=np.float64)
    lf = gammaln(k + 1)
    m = m / m.sum(axis=(1, 2), keepdims=True)
    target = (np.einsum("dij,i->d", m, k), np.einsum("dij,j->d", m, k))
    base = (-delta_home * lf, -delta_away * lf)
    beta = [np.zeros(len(m)), np.zeros(len(m))]

    def weighted() -> Arr:
        lw_h = base[0][None, :] + beta[0][:, None] * k[None, :]
        lw_a = base[1][None, :] + beta[1][:, None] * k[None, :]
        lw_h -= lw_h.max(axis=1, keepdims=True)
        lw_a -= lw_a.max(axis=1, keepdims=True)
        w = m * np.exp(lw_h)[:, :, None] * np.exp(lw_a)[:, None, :]
        return w / w.sum(axis=(1, 2), keepdims=True)

    for _ in range(SWEEPS):
        # both sides are solved even when one delta is 0: the other side's tilt moves its
        # marginal through the matrix's dependence
        for side, axis in ((0, 2), (1, 1)):
            for _ in range(NEWTON):
                p = weighted().sum(axis=axis)  # this side's goal distribution
                mean = p @ k
                var = p @ (k**2) - mean**2
                beta[side] = beta[side] - (mean - target[side]) / np.maximum(var, 1e-12)
    out = weighted()
    return out[0] if one else out


def log_likelihood(mats: Arr, hg: NDArray[np.int64], ag: NDArray[np.int64],
                   delta_home: float, delta_away: float) -> float:  # fmt: skip
    """Sum of log P(observed score) under the tilted matrices (N, n, n); a score beyond the
    matrix counts at the truncation's floor."""
    t = tilt(mats, delta_home, delta_away)
    n = t.shape[1]
    inside = (hg < n) & (ag < n)
    p = np.full(len(hg), 1e-12)
    p[inside] = t[np.flatnonzero(inside), hg[inside], ag[inside]]
    return float(np.log(np.clip(p, 1e-12, 1.0)).sum())
