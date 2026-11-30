"""D81 Part 1, acceptance 1 (coherence) and the outcome rules of the derived markets
(docs/DASHBOARD_TASKS.md "More markets"). Synthetic matrices only."""

from __future__ import annotations

import numpy as np
import pytest

from adatta.model import dixon_coles as dc
from adatta.sim import derived, serve


def _matrix(lam: float = 1.6, mu: float = 1.1, rho: float = -0.05) -> np.ndarray:
    m, _ = dc.score_matrix(lam, mu, rho, 15)
    return np.asarray(m / m.sum())


def test_every_market_sums_to_one_and_agrees_with_the_served_markets() -> None:
    m = _matrix()
    p = derived.probs(m)
    for (mk, line), sels in derived.MARKETS.items():
        total = sum(p[(mk, line, s)] for s in sels)
        want = 2.0 if mk in derived.OVERLAPPING else 1.0  # double chance counts each result twice
        assert total == pytest.approx(want, abs=1e-12), (mk, line)
    served = {k: float(v[0]) for k, v in serve.market_draws(m[None]).items()}
    home, draw, away = (served[("1X2", None, s)] for s in ("home", "draw", "away"))
    assert p[("DC", None, "1X")] == pytest.approx(home + draw, abs=1e-12)
    assert p[("AH", -0.5, "home")] == pytest.approx(home, abs=1e-12)
    assert p[("AH", 0.5, "home")] == pytest.approx(home + draw, abs=1e-12)
    assert p[("EH", -1.0, "draw")] == pytest.approx(p[("MARGIN", None, "H1")], abs=1e-12)
    assert p[("DNB", None, "home")] == pytest.approx(home / (home + away), abs=1e-12)
    assert p[("MARGIN", None, "D")] == pytest.approx(draw, abs=1e-12)
    # the exact totals and the served lines are the same distribution
    assert 1 - sum(p[("TG", None, str(k))] for k in range(3)) == pytest.approx(
        served[("OU", 2.5, "over")], abs=1e-12)  # fmt: skip
    assert p[("OU", 0.5, "under")] == pytest.approx(m[0, 0], abs=1e-12)
    assert p[("CLEANH", None, "yes")] == pytest.approx(m[:, 0].sum(), abs=1e-12)
    assert p[("WTN", None, "home")] == pytest.approx(m[1:, 0].sum(), abs=1e-12)
    assert p[("SCORE", None, "2-1")] == pytest.approx(m[2, 1], abs=1e-12)


def test_per_draw_matrices_give_per_draw_probabilities() -> None:
    ms = np.stack([_matrix(1.2, 1.0), _matrix(2.0, 0.8)])
    p = derived.probs(ms)
    assert p[("DC", None, "12")].shape == (2,)
    assert p[("DC", None, "12")][1] == pytest.approx(derived.probs(ms[1])[("DC", None, "12")])


@pytest.mark.parametrize("score", [(0, 0), (1, 0), (2, 2), (0, 3), (4, 1), (6, 0), (3, 3)])
def test_exactly_one_selection_of_each_market_comes_in(score: tuple[int, int]) -> None:
    hg, ag = score
    won = derived.outcome(hg, ag)
    for (mk, line), sels in derived.MARKETS.items():
        got = [won[(mk, line, s)] for s in sels]
        if mk == "DNB" and hg == ag:
            assert got == [None, None]  # a draw voids draw no bet
            continue
        want = 2 if mk in derived.OVERLAPPING else 1
        assert sum(bool(g) for g in got) == want, (mk, line, score)
    assert won[("EH", -1.0, "draw")] == (hg - ag == 1)
    assert won[("AH", 1.5, "home")] == (hg - ag >= -1)
    assert won[("SCORE", None, "other")] == (hg > 5 or ag > 5)


# ------------------------------------------------------------------ the dev and window check

from datetime import UTC, datetime, timedelta  # noqa: E402

import polars as pl  # noqa: E402

from adatta.eval import derived_markets as dm  # noqa: E402


def test_correct_score_is_judged_on_its_implied_table() -> None:
    ms = np.stack([_matrix(1.2, 1.0), _matrix(2.0, 0.8)])
    j = dm.joint_probs(ms)
    assert j.shape == (2, 18) and np.allclose(j.sum(axis=1), 1.0)
    draw_odd = [dm.JOINT.index(f"D{t}") for t in (1, 3)]
    assert np.allclose(j[:, draw_odd], 0.0)  # a draw never has an odd total
    assert dm.JOINT[dm.joint_outcome(2, 1)] == "H3" and dm.JOINT[dm.joint_outcome(3, 3)] == "D+"


def test_base_rates_use_only_matches_final_by_the_as_of() -> None:
    t0 = datetime(2020, 1, 6, tzinfo=UTC)
    hist = pl.DataFrame({
        "league_id": [1, 1, 1, 2], "hg": [3, 0, 5, 1], "ag": [0, 0, 5, 1],
        "kickoff": [t0 - timedelta(days=10), t0 - timedelta(hours=2), t0 + timedelta(days=1),
                    t0 - timedelta(days=3)],
    })  # fmt: skip
    tg = pl.DataFrame({"league_id": [1], "as_of": [t0]})
    c = dm.climatology(tg, hist)
    # only the 3-0 counts: the 0-0 ended under 3 h before, the 5-5 is later, league 2 apart
    over = c[("OU", 0.5)][0]
    assert over[0] == pytest.approx((1 + 0.5) / (1 + 1.0))


def test_a_calibrated_market_passes_and_an_overconfident_one_fails() -> None:
    rng = np.random.default_rng(3)
    n = 4000
    lam = rng.uniform(0.8, 2.2, n)
    mats = np.stack([_matrix(x, 1.1) for x in lam])
    scores = [np.unravel_index(rng.choice(mats[k].size, p=mats[k].ravel()), mats[k].shape)
              for k in range(n)]  # fmt: skip
    hg = [int(s[0]) for s in scores]
    ag = [int(s[1]) for s in scores]
    P, Y = dm.probabilities(mats), dm.indicators(hg, ag)
    base = np.repeat(Y[("OU", 0.5)].mean(axis=0, keepdims=True), n, axis=0)
    ok = dm.judge(P[("OU", 0.5)], Y[("OU", 0.5)], base, ("OU", 0.5), rng)
    assert ok["cal_pass"]
    bad = np.clip(P[("OU", 0.5)] + np.array([0.1, -0.1]), 0.01, 0.99)
    assert not dm.judge(bad, Y[("OU", 0.5)], base, ("OU", 0.5), rng)["cal_pass"]
    dnb = dm.judge(P[("DNB", None)], Y[("DNB", None)],
                   np.full((n, 2), 0.5), ("DNB", None), rng)  # fmt: skip
    assert dnb["n"] == n - sum(h == a for h, a in zip(hg, ag, strict=True))  # draws void
