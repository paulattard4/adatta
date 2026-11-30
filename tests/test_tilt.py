"""D82's dispersion tilt (docs/PHASE1B_TASKS.md section 9): it keeps each side's expected
goals, tightens the goal counts for delta > 0, is the identity at 0, and works per draw."""

from __future__ import annotations

import numpy as np
import pytest

from adatta.model import dixon_coles as dc
from adatta.sim import derived, tilt


def _m(lam: float, mu: float, rho: float = -0.08) -> np.ndarray:
    m, _ = dc.score_matrix(lam, mu, rho, 15)
    return np.asarray(m / m.sum())


def _moments(m: np.ndarray) -> tuple[float, float, float, float]:
    k = np.arange(m.shape[0])
    ph, pa = m.sum(axis=1), m.sum(axis=0)
    eh, ea = ph @ k, pa @ k
    return float(eh), float(ea), float(ph @ k**2 - eh**2), float(pa @ k**2 - ea**2)


def test_the_tilt_keeps_expected_goals_and_tightens_the_counts() -> None:
    m = _m(1.6, 1.1)
    t = tilt.tilt(m, 0.15, 0.05)
    eh, ea, vh, va = _moments(m)
    eh2, ea2, vh2, va2 = _moments(t)
    assert t.sum() == pytest.approx(1.0, abs=1e-12)
    assert eh2 == pytest.approx(eh, abs=1e-9) and ea2 == pytest.approx(ea, abs=1e-9)
    assert vh2 < vh and va2 < va and vh2 / eh2 < 1.0  # home under-dispersed after the tilt
    # the tails lose mass to the middle, as D82 needs
    p0, p1 = derived.probs(m), derived.probs(t)
    assert p1[("CLEANA", None, "yes")] < p0[("CLEANA", None, "yes")]  # home scores 0
    assert p1[("MARGIN", None, "H1")] > p0[("MARGIN", None, "H1")]


def test_zero_is_the_identity_and_draws_are_tilted_one_by_one() -> None:
    m = _m(1.3, 1.2)
    assert np.allclose(tilt.tilt(m, 0.0, 0.0), m, atol=1e-15)
    ms = np.stack([_m(1.0, 0.9), _m(2.2, 0.7)])
    t = tilt.tilt(ms, 0.1, 0.1)
    assert np.allclose(t[1], tilt.tilt(ms[1], 0.1, 0.1), atol=1e-12)
    for d in range(2):
        assert _moments(t[d])[0] == pytest.approx(_moments(ms[d])[0], abs=1e-9)


def test_the_likelihood_prefers_the_true_dispersion() -> None:
    rng = np.random.default_rng(5)
    lam = rng.uniform(0.9, 2.1, 3000)
    base = np.stack([_m(x, 1.1) for x in lam])
    truth = tilt.tilt(base, 0.2, 0.0)  # data drawn from a tighter home count
    flat = truth.reshape(len(truth), -1)
    cells = np.array([rng.choice(flat.shape[1], p=f / f.sum()) for f in flat])
    hg, ag = cells // base.shape[1], cells % base.shape[1]
    ll = {d: tilt.log_likelihood(base, hg, ag, d, 0.0) for d in (0.0, 0.1, 0.2, 0.4)}
    assert max(ll, key=ll.__getitem__) in (0.1, 0.2)
    assert ll[0.2] > ll[0.0]
