"""D85: the noise-aware calibration safeguard, on synthetic forecasts with known faults."""

from __future__ import annotations

import numpy as np
import pytest

from adatta.eval import calibration as cal


def _world(n: int, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    p = rng.beta(4, 12, n)  # draw-like probabilities, mean 0.25
    return p, (rng.random(n) < p).astype(float)


def _stretch(p: np.ndarray, k: float) -> np.ndarray:
    x = np.log(p / (1 - p))
    c = x.mean()
    return np.asarray(1 / (1 + np.exp(-(c + (x - c) * k))), float)


def test_a_known_slope_and_intercept_are_recovered() -> None:
    rng = np.random.default_rng(2)
    p = rng.uniform(0.05, 0.6, 200_000)
    x = np.log(p / (1 - p))
    y = (rng.random(len(p)) < 1 / (1 + np.exp(-(0.3 + 0.7 * x)))).astype(float)
    r = cal.recalibration(p, y)
    assert r.slope == pytest.approx(0.7, abs=0.02) and r.intercept == pytest.approx(0.3, abs=0.03)
    assert 0 < r.slope_se < 0.02


def test_a_calibrated_challenger_passes() -> None:
    p, y = _world(20_000)
    c = cal.calibration_check(p, p, y)
    assert c.passed and abs(c.slope - 1) < 0.1 and abs(c.bias) < 2 * c.bias_se + 1e-9


def test_an_over_spread_challenger_fails_on_spread() -> None:
    p, y = _world(20_000)
    c = cal.calibration_check(_stretch(p, 1 / 0.7), p, y)  # recalibration slope about 0.7
    assert not c.spread_ok and c.slope < 0.8 and not c.passed


def test_a_biased_challenger_fails_on_level() -> None:
    p, y = _world(20_000)
    c = cal.calibration_check(np.clip(p + 0.03, 0, 1), p, y)
    assert not c.level_ok and c.bias > 0.02 and c.spread_ok


def test_no_worse_than_the_comparator_passes() -> None:
    """Outside the band, a challenger as far from 1 as the comparator (+0.05) passes."""
    p, y = _world(50_000)
    comp = _stretch(p, 1 / 0.75)
    chal = _stretch(p, 1 / 0.74)
    c = cal.calibration_check(chal, comp, y)
    assert c.slope < cal.SLOPE_BAND[0] and c.slope_hi < 1 and c.spread_ok


def test_a_small_window_reads_the_slope_interval() -> None:
    """On few matches a slope outside the band still passes when its interval holds 1."""
    seen = 0
    for seed in range(40):
        p, y = _world(300, seed=seed)
        c = cal.calibration_check(_stretch(p, 1 / 0.8), p, y)
        if c.slope_lo <= 1 <= c.slope_hi:
            assert c.spread_ok
            seen += not (cal.SLOPE_BAND[0] <= c.slope <= cal.SLOPE_BAND[1])
    assert seen > 0


def test_the_1x2_form_checks_each_outcome() -> None:
    rng = np.random.default_rng(3)
    p = rng.dirichlet([4, 2.5, 3], 10_000)
    o = np.array([rng.choice(3, p=row) for row in p])
    out = cal.check_1x2(p, p, o)
    assert set(out) == {"home", "draw", "away"} and all(c.passed for c in out.values())
    assert "slope" in cal.line(out["draw"]) and out["draw"].as_dict()["passed"] is True
    with pytest.raises(ValueError):
        cal.calibration_check(p[:, 0], p[:5, 0], o == 0)
