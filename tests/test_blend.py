"""D158 part 2: the blend of a failed league's model with its base matrix."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from adatta.eval import harness
from adatta.model import blend

T = datetime(2023, 3, 6, tzinfo=UTC)


def frame(n: int = 200, league: int = 7, other: int = 8) -> pl.DataFrame:
    rng = np.random.default_rng(1)
    kick = [T - timedelta(days=int(d)) for d in rng.integers(1, 900, n)]
    return pl.DataFrame({
        "match_id": list(range(n)), "kickoff": kick,
        "available_at": [k + timedelta(hours=3) for k in kick],
        "league_id": [league if i % 3 else other for i in range(n)],
        "home": rng.integers(1, 20, n), "away": rng.integers(21, 40, n),
        "hg": rng.poisson(1.5, n), "ag": rng.poisson(1.1, n), "season": [2022] * n,
    })  # fmt: skip


def test_the_base_matrix_is_a_distribution_from_observable_rows_only() -> None:
    cfg = harness.load_config()
    df = frame()
    b = blend.base_matrix(df, 7, T, cfg, 10)
    assert b.shape == (11, 11) and b.sum() == pytest.approx(1.0) and b.min() > 0
    later = pl.concat([df, df.head(1).with_columns(
        kickoff=pl.lit(T + timedelta(days=1)), available_at=pl.lit(T + timedelta(days=1)),
        hg=pl.lit(9, pl.Int64), ag=pl.lit(9, pl.Int64))])  # fmt: skip
    assert np.allclose(blend.base_matrix(later, 7, T, cfg, 10), b)  # a result not known yet
    unseen = blend.base_matrix(df, 99, T, cfg, 10)  # no match of its own: the bundle's rates
    assert unseen.sum() == pytest.approx(1.0)
    assert np.allclose(unseen, np.outer(unseen.sum(1), unseen.sum(0)))  # independent Poisson


def test_the_weight_maximises_the_observed_scores_probability() -> None:
    m, b = np.array([0.2, 0.1, 0.3]), np.array([0.1, 0.05, 0.1])
    assert blend.best_w(m, b) == 1.0
    assert blend.best_w(b, m) == 0.0
    m, b = np.array([0.30, 0.02, 0.25, 0.04]), np.array([0.10, 0.10, 0.10, 0.10])
    grid = np.linspace(0, 1, 100001)
    ll = [np.log(w * m + (1 - w) * b).sum() for w in grid]
    assert blend.best_w(m, b) == pytest.approx(grid[int(np.argmax(ll))], abs=1e-4)
    assert blend.shrink(0.9, 100, 0.5, 300) == pytest.approx((90 + 150) / 400)


def test_every_failed_league_is_blended_once() -> None:
    g = blend.gate()
    want = 0
    for name, path in g["families"].items():
        d = json.loads(Path(path).read_text())
        want += len(d["failed" if name == "tier2" else "rejected"])
    got = {name: fam.failed(fam.conf()) for name, fam in blend.families().items()}
    tier2 = blend.families()["tier2"].conf()
    divisions = {d.id for b, d in tier2.division_of.items() if any(
        lg in got["tier2"] for lg in d.second)}  # fmt: skip
    assert sum(len(v) for k, v in got.items() if k != "tier2") + len(divisions) == want


def test_the_store_round_trips_the_base_matrices() -> None:
    bs = {7: np.full((3, 3), 1 / 9), 8: np.eye(3) / 3}
    back = blend.decode(blend.encode(bs))
    assert set(back) == {7, 8} and all(np.allclose(back[k], bs[k]) for k in bs)
    assert blend.mix(bs[7], bs[8], 0.25).sum() == pytest.approx(1.0)


def test_a_failed_tiers_other_groups_are_found_for_their_own_weight() -> None:
    """Wave C judged Spain's groups as one tier, named 435: groups 436-438 and 692 have no
    dev weight, and are the only leagues `missing` returns (Italy's tier passed)."""
    from adatta.eval import blend as eb

    res: dict[str, Any] = {"families": {"p6c": {"leagues": {"63": {}, "80": {}, "435": {}}}}}
    got = {lg for _, _, lgs in eb.missing(res) for lg in lgs}
    assert got == {436, 437, 438, 692}
