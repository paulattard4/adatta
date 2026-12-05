"""P3-l lineup cohesion (D101): the share of starters who started the previous league match,
null without one (never imputed), never reading a later match, and coded as G8 with the
own and opponent terms on each side's own rate."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from adatta.features import cohesion as ch
from adatta.model import covariates as cv

T0 = datetime(2020, 9, 12, 15, tzinfo=UTC)


def _app() -> pl.DataFrame:
    """Team 1: match 1 XI 1-11; match 2 changes 3 starters (9-11 out, 21-23 in); match 3
    changes all 11. Team 2 plays only match 2."""
    xi = {1: list(range(1, 12)), 2: [*range(1, 9), 21, 22, 23], 3: list(range(31, 42))}
    rows = []
    for m, players in xi.items():
        for p in players:
            rows.append({"match_id": m, "team_id": 1, "player_id": p, "started": True,
                         "kickoff": T0 + timedelta(days=7 * m)})  # fmt: skip
        rows.append({"match_id": m, "team_id": 1, "player_id": 99, "started": False,
                     "kickoff": T0 + timedelta(days=7 * m)})  # fmt: skip
    for p in range(50, 61):
        rows.append({"match_id": 2, "team_id": 2, "player_id": p, "started": True,
                     "kickoff": T0 + timedelta(days=14)})  # fmt: skip
    return pl.DataFrame(rows)


def test_cohesion_is_the_share_of_the_previous_xi() -> None:
    c = ch.per_team_match(_app()).sort("team_id", "match_id")
    assert c["cohesion"].to_list()[:3] == [None, pytest.approx(8 / 11), 0.0]
    assert c.filter(pl.col("team_id") == 2)["cohesion"].to_list() == [None]
    # nothing later is read: dropping match 3 leaves matches 1-2 unchanged
    early = ch.per_team_match(_app().filter(pl.col("match_id") < 3)).sort("team_id", "match_id")
    assert early["cohesion"].to_list() == c.filter(pl.col("match_id") < 3)["cohesion"].to_list()


def test_g8_codes_own_and_opponent_and_zero_when_unknown() -> None:
    m = pl.DataFrame({"match_id": [2, 3], "home": [1, 1], "away": [2, 3]})
    t = ch.table(_app(), m).sort("match_id")
    assert t["home_cohesion"].to_list() == [pytest.approx(8 / 11), 0.0]
    assert t["away_cohesion"].to_list() == [None, None]
    (b,) = cv.design(t, ["G8"])
    c0 = cv.COHESION_CENTRE
    np.testing.assert_allclose(b.x_home, [[8 / 11 - c0, 0.0], [0.0 - c0, 0.0]])
    # the away side's own term is unknown (0); the home XI acts on its conceding rate
    np.testing.assert_allclose(b.x_away, [[0.0, 8 / 11 - c0], [0.0, 0.0 - c0]])
    assert cv.input_columns(["G8"]) == ["match_id", "ctx_as_of", "home_cohesion",
                                        "away_cohesion"]  # fmt: skip


def test_the_gate_reads_d18_and_d85() -> None:
    from adatta.eval import cohesion as ec

    rng = np.random.default_rng(0)
    n = 600
    hg, ag = rng.poisson(1.5, n), rng.poisson(1.1, n)
    out = (hg > ag).astype(int) * 0 + (hg == ag) * 1 + (hg < ag) * 2
    rows = []
    base = rng.dirichlet([9.0, 5.0, 5.0], n)  # varied forecasts, so a recalibration fits
    for model, sharp in (("ref", 0.0), ("g8", 0.15)):
        p = base + sharp * (np.eye(3)[out] - base)  # the challenger leans to what happened
        for i in range(n):
            rows.append({"model": model, "match_id": i, "league_id": 39 + i % 2,
                         "bundle": "england", "as_of": i // 50, "cold_start": False,
                         "hg": int(hg[i]), "ag": int(ag[i]),
                         "p_home": p[i, 0], "p_draw": p[i, 1], "p_away": p[i, 2],
                         "1X2:log_loss": -np.log(p[i, out[i]]),
                         "1X2:rps": float((1 - p[i, out[i]]) ** 2),
                         "refit_rhat_max": 1.0, "refit_ess_bulk_min": 900.0,
                         "refit_divergences": 0})  # fmt: skip
    v = ec.gate(pl.DataFrame(rows), "g8", "ref")
    names = [c["check"] for c in v["checks"]]
    assert names[:2] == ["1 1X2:log_loss", "1 1X2:rps"] and v["same_grid"]
    assert {"4 calibration (D85) home", "4 calibration (D85) draw",
            "4 calibration (D85) away"} <= set(names)  # fmt: skip
    assert v["checks"][0]["pass"] and v["checks"][0]["hi"] < 0
    assert "Verdict" in ec.markdown(v)
