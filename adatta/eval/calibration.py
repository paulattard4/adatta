"""D85: the noise-aware calibration safeguard (docs/GATE_POLICY.md, "D85").

For one binary outcome (a 1X2 outcome, or an over / yes side of a named market line) on a
judging window, the challenger passes if both hold:

1. **Spread.** The slope b of a logistic recalibration of the outcome on logit p (unbinned)
   lies in [0.85, 1.15], or its 95% interval includes 1, or |b - 1| is no more than the
   comparator's |b - 1| + 0.05.
2. **Level.** The bias, mean p minus the observed rate, is within max(0.005, 1.96 x the
   binomial se of the observed rate), or within the comparator's |bias| + 0.005.

The binned ECE (10 equal-count bins) is reported beside them, with the comparator's, and
decides nothing. The comparator is the served model, or the baseline an acceptance names
where nothing is served. Used by acceptances drafted after 2026-12-01; windows registered
before keep their own checks.

D144 (2026-12-18): where the comparator is a baseline (nothing served), an acceptance drafted
after its approval passes `baseline=True`, which drops both comparator branches: the slope must
lie in the band or its interval include 1, and the bias be within max(0.005, 1.96 se). The
comparator's values stay reported. Default off, so every earlier gate reads as before.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from adatta.eval.phase2 import ece

Arr = NDArray[np.float64]

SLOPE_BAND = (0.85, 1.15)
SLOPE_MARGIN = 0.05
LEVEL = 0.005
Z95 = 1.959963984540054
_P_CLIP = 1e-6


@dataclass(frozen=True)
class Recal:
    intercept: float
    slope: float
    slope_se: float


def recalibration(p: Arr, y: Arr, iters: int = 50) -> Recal:
    """Logistic regression of y on logit p by Newton's method; the slope's se from the
    observed information."""
    q = np.clip(np.asarray(p, float), _P_CLIP, 1 - _P_CLIP)
    yy = np.asarray(y, float)
    x = np.log(q / (1 - q))
    beta = np.array([0.0, 1.0])
    info = np.eye(2)
    for _ in range(iters):
        m = 1 / (1 + np.exp(-(beta[0] + beta[1] * x)))
        w = m * (1 - m)
        info = np.array([[w.sum(), (w * x).sum()], [(w * x).sum(), (w * x * x).sum()]])
        grad = np.array([(yy - m).sum(), ((yy - m) * x).sum()])
        step = np.linalg.solve(info, grad)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    se = float(np.sqrt(np.linalg.inv(info)[1, 1]))
    return Recal(float(beta[0]), float(beta[1]), se)


def level(p: Arr, y: Arr) -> tuple[float, float]:
    """Mean p minus the observed rate, and the binomial se of that rate."""
    rate = float(np.mean(y))
    return float(np.mean(p)) - rate, float(np.sqrt(rate * (1 - rate) / len(y)))


@dataclass(frozen=True)
class Check:
    n: int
    slope: float
    slope_lo: float
    slope_hi: float
    slope_comparator: float
    bias: float
    bias_se: float
    bias_comparator: float
    ece: float
    ece_comparator: float
    spread_ok: bool
    level_ok: bool

    @property
    def passed(self) -> bool:
        return self.spread_ok and self.level_ok

    def as_dict(self) -> dict[str, Any]:
        return asdict(self) | {"passed": self.passed}


def calibration_check(p: Arr, p_comparator: Arr, y: Arr, baseline: bool = False) -> Check:
    """D85's check for one binary outcome: `p` the challenger's probabilities, `p_comparator`
    the comparator's on the same rows, `y` 1 where the outcome happened. `baseline` (D144):
    the comparator is a baseline, so neither check passes on the comparator branch."""
    p, pc, yy = (np.asarray(a, float) for a in (p, p_comparator, y))
    if not (len(p) == len(pc) == len(yy)) or len(yy) < 2:
        raise ValueError("p, p_comparator and y need the same length, at least 2")
    r = recalibration(p, yy)
    try:
        rc = recalibration(pc, yy)
    except np.linalg.LinAlgError:  # a comparator with one value (a climatology): no slope,
        rc = Recal(float("nan"), float("nan"), float("nan"))  # so the band or interval decide
    lo, hi = r.slope - Z95 * r.slope_se, r.slope + Z95 * r.slope_se
    spread_ok = (
        SLOPE_BAND[0] <= r.slope <= SLOPE_BAND[1]
        or lo <= 1.0 <= hi
        or (not baseline and abs(r.slope - 1) <= abs(rc.slope - 1) + SLOPE_MARGIN)
    )  # the comparator branch is False when rc has no slope
    bias, se = level(p, yy)
    bias_c, _ = level(pc, yy)
    level_ok = abs(bias) <= max(LEVEL, Z95 * se) or (
        not baseline and abs(bias) <= abs(bias_c) + LEVEL
    )
    return Check(
        n=len(yy), slope=r.slope, slope_lo=lo, slope_hi=hi, slope_comparator=rc.slope,
        bias=bias, bias_se=se, bias_comparator=bias_c, ece=ece(p, yy),
        ece_comparator=ece(pc, yy), spread_ok=bool(spread_ok), level_ok=bool(level_ok),
    )  # fmt: skip


def check_1x2(p: Arr, p_comparator: Arr, outcome: NDArray[np.int64],
              baseline: bool = False) -> dict[str, Check]:  # fmt: skip
    """The check on each 1X2 outcome; `p` and `p_comparator` are (n, 3) home / draw / away,
    `outcome` 0 / 1 / 2; `baseline` as in `calibration_check` (D144)."""
    return {name: calibration_check(p[:, j], p_comparator[:, j], (outcome == j).astype(float),
                                    baseline)
            for j, name in enumerate(("home", "draw", "away"))}  # fmt: skip


def line(c: Check) -> str:
    """One report line: the two checks, then ECE (reported only)."""
    return (f"slope {c.slope:.3f} [{c.slope_lo:.3f}, {c.slope_hi:.3f}] (comparator "
            f"{c.slope_comparator:.3f}): {'pass' if c.spread_ok else 'FAIL'}; bias "
            f"{c.bias:+.4f} (se {c.bias_se:.4f}, comparator {c.bias_comparator:+.4f}): "
            f"{'pass' if c.level_ok else 'FAIL'}; ECE {c.ece:.4f} (comparator "
            f"{c.ece_comparator:.4f}, reported)")  # fmt: skip
