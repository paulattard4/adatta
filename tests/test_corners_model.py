"""P3b-4 (D77): the corners model's variants and recovery of team territory. Needs PyMC
(model group, Linux / Docker, D13); skipped elsewhere."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

pytest.importorskip("pymc")

from adatta.model import corners as mk  # noqa: E402


def _data(seed: int = 0, n_weeks: int = 120) -> tuple[pl.DataFrame, np.ndarray]:
    """Eight teams with territory -0.3..+0.3, totals NB(9.7, 30), the home share
    BetaBinomial with concentration 20."""
    rng = np.random.default_rng(seed)
    terr = np.linspace(-0.3, 0.3, 8)
    rows, mid = [], 0
    k0 = datetime(2019, 8, 5, 15, tzinfo=UTC)
    for w in range(n_weeks):
        teams = rng.permutation(8)
        for i in range(0, 8, 2):
            mid += 1
            h, a = int(teams[i]), int(teams[i + 1])
            tot = int(rng.negative_binomial(30, 30 / (30 + 9.7)))
            pi = 1 / (1 + np.exp(-(0.18 + terr[h] - terr[a])))
            ch = int(rng.binomial(tot, rng.beta(pi * 20, (1 - pi) * 20)))
            rows.append({"match_id": mid, "league_id": 39, "season": 2019 + w // 52,
                         "kickoff": k0 + timedelta(days=7 * w), "bundle": "england",
                         "home": h + 1, "away": a + 1, "ch": ch, "ca": tot - ch,
                         "hg": int(rng.poisson(1.4)), "ag": int(rng.poisson(1.1))})  # fmt: skip
    return pl.DataFrame(rows), terr


def test_each_variant_adds_its_terms() -> None:
    t, _ = _data(n_weeks=10)
    d = mk.design(t)
    names = {v: {x.name for x in mk.build(d, v).free_RVs} for v in mk.VARIANTS}
    assert names["K1"] - names["K0"] == {"sigma_pace", "sigma_terr", "z_pace", "z_terr"}
    assert names["K2"] - names["K1"] == {"gamma"}
    for v in mk.VARIANTS:
        m = mk.build(d, v)
        assert np.isfinite(m.compile_logp()(m.initial_point()))


def test_territory_is_recovered_and_the_ppcs_pass() -> None:
    t, terr = _data()
    d = mk.design(t)
    post, diag = mk.fit(d, "K1", draws=500, chains=2)
    est = post["t"].mean(axis=1)
    order = [d.index.teams.index(i + 1) for i in range(8)]
    assert np.corrcoef(est[order], terr)[0, 1] > 0.9
    assert diag["divergences"] == 0
    pp = mk.ppc(post, d)
    assert pp["pass"], pp
