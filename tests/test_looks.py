"""D135's shared rules: O'Brien-Fleming looks, per-look markers, segments, inference."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from adatta.adapters.storage import LocalStore
from adatta.eval import looks as lk


def test_obf_intervals_match_the_policy_table() -> None:
    want = {1: [95.0], 2: [99.48, 95.2], 3: [99.95, 98.59, 95.49],
            4: [99.995, 99.58, 98.06, 95.7]}  # fmt: skip
    for n, ivs in want.items():
        got = [100 * lk.interval_of(lk.obf_z(k, n)) for k in range(1, n + 1)]
        assert all(abs(g - w) < 0.01 for g, w in zip(got, ivs, strict=True)), (n, got)
    with pytest.raises(ValueError):
        lk.obf_z(1, 5)


def test_looks_are_read_in_order_once_and_a_pass_closes_the_window(tmp_path: Path) -> None:
    gate = {"looks": [{"name": "look0", "final_by": "2027-01-31", "opens_after": "2027-02-07"},
                      {"name": "look1", "opens_after": "2027-06-15"}]}  # fmt: skip
    looks = lk.load_looks(gate)
    assert [x.k for x in looks] == [1, 2] and looks[0].final_by == datetime(2027, 2, 1, tzinfo=UTC)
    store, m = LocalStore(tmp_path), "x/verdict"
    with pytest.raises(SystemExit, match="after 2027-02-07"):
        lk.due(looks, store, m, datetime(2027, 2, 1, tzinfo=UTC))
    first = lk.due(looks, store, m, datetime(2027, 2, 8, tzinfo=UTC))
    assert first.name == "look0"
    lk.record(store, m, first, False, datetime(2027, 2, 8, tzinfo=UTC))
    with pytest.raises(SystemExit, match="after 2027-06-15"):
        lk.due(looks, store, m, datetime(2027, 3, 1, tzinfo=UTC))
    second = lk.due(looks, store, m, datetime(2027, 6, 16, tzinfo=UTC))
    lk.record(store, m, second, False, datetime(2027, 6, 16, tzinfo=UTC))
    with pytest.raises(SystemExit, match="every look"):
        lk.due(looks, store, m, datetime(2027, 7, 1, tzinfo=UTC))
    store2 = LocalStore(tmp_path / "b")
    lk.record(store2, m, first, True, datetime(2027, 2, 8, tzinfo=UTC))
    with pytest.raises(SystemExit, match="passed at look look0"):
        lk.due(looks, store2, m, datetime(2027, 6, 16, tzinfo=UTC))


def test_a_gate_without_looks_is_one_look_at_95() -> None:
    (only,) = lk.load_looks({"opens_after": "2027-06-15", "min_matches": 1500})
    assert only.last and abs(only.interval - 0.95) < 1e-9 and only.min_matches == 1500


def test_segments_fail_only_when_credibly_worse() -> None:
    assert not lk.segment_fails(0.043, -0.01, 0.010)  # Conference League on 11 matches
    assert lk.segment_fails(0.020, 0.004, 0.010)
    assert not lk.segment_fails(0.008, 0.002, 0.010)


def test_divergence_allowance_and_prior_check() -> None:
    assert lk.divergences_ok([0, 0, 0, 0], 16000)
    assert lk.divergences_ok([1, 0, 0, 0], 16000)  # C1 v3's two refits
    assert lk.divergences_ok([3, 3, 4, 2], 16000)
    assert not lk.divergences_ok([9, 0, 0, 0], 16000)  # all in one chain
    assert not lk.divergences_ok([5, 5, 5, 5], 16000)  # over 0.1%
    assert lk.prior_ok(0.8, None) and lk.prior_ok(1.4, 0.003) and not lk.prior_ok(1.4, 0.01)


def test_a_looks_own_interval_wins() -> None:
    gate = {
        "looks": [
            {"name": "look0", "opens_after": "2027-02-07", "interval": 0.98334},
            {"name": "look1", "opens_after": "2027-06-30", "interval": 0.98334},
        ]
    }
    assert all(abs(x.interval - 0.98334) < 1e-9 for x in lk.load_looks(gate))


def test_d85_tolerates_a_comparator_with_one_value() -> None:
    """A climatology comparator has no recalibration slope; the challenger is then judged by
    the band and its own interval (D135, for O6's B_clim)."""
    import numpy as np

    from adatta.eval import calibration as cal

    rng = np.random.default_rng(1)
    p = rng.uniform(0.2, 0.8, 3000)
    y = (rng.random(3000) < p).astype(float)
    c = cal.calibration_check(p, np.full(3000, 0.5), y)
    assert c.passed and np.isnan(c.slope_comparator)
