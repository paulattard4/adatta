"""Phase 6 wave A step 2 (D103): the bundle config loads, every round label is classed (an
unclassed one fails), targets follow choice 2, and a history-only league becomes training
data only after its refresh (choice 3: 1 January for Norway's and Sweden's second tiers)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from adatta.eval import c2, harness, p6a


def test_config_bundles_and_targets() -> None:
    conf = p6a.load_config()
    assert len(conf.bundles) == 11
    assert conf.targets_of("england_lower") == [41, 42] and conf.targets_of("malta") == [393, 392]
    assert conf.targets_of("norway") == [103] and conf.bundles["greece"] == [197, 198, 494]
    assert p6a.bundle_for([207, 208], conf) == "switzerland" and p6a.bundle_for([39, 40]) is None
    for bundle, leagues in conf.bundles.items():  # every league has its labels listed
        assert all(lg in conf.rounds for lg in leagues), bundle
    # no wave A league is also a C2 or five-bundle league
    five = harness.load_config().bundles
    seen = {lg for ls in [*c2.load_config().bundles.values(), *five.values()] for lg in ls}
    assert not seen & {lg for ls in conf.bundles.values() for lg in ls}


def test_refresh_dates_by_calendar() -> None:
    conf = p6a.load_config()
    assert conf.loaded(114, 2023) == datetime(2024, 1, 1, tzinfo=UTC)  # Superettan
    assert conf.loaded(208, 2023) == datetime(2024, 7, 1, tzinfo=UTC)  # Swiss Challenge League


def test_targets_train_at_the_lag_and_history_after_its_refresh() -> None:
    conf = p6a.load_config()
    k = datetime(2023, 10, 1, 15, tzinfo=UTC)
    df = pl.DataFrame({"league_id": [113, 114, 41, 42], "season": [2023] * 4, "kickoff": [k] * 4})
    sw = p6a.annotate(df.filter(pl.col("league_id") > 100), "sweden", conf, 3.0)
    by = {r["league_id"]: r for r in sw.iter_rows(named=True)}
    assert by[113]["target"] and by[113]["available_at"] == k + timedelta(hours=3)
    assert not by[114]["target"] and by[114]["available_at"] == datetime(2024, 1, 1, tzinfo=UTC)
    en = p6a.annotate(df.filter(pl.col("league_id") < 100), "england_lower", conf, 3.0)
    assert en["target"].to_list() == [True, True]  # both English tiers are targets
    assert (en["available_at"] == k + timedelta(hours=3)).all()


def test_an_unclassed_label_fails() -> None:
    conf = p6a.load_config()
    df = pl.DataFrame({"league_id": [207, 207], "round": ["Regular Season - 3", "Mystery Cup"]})
    with pytest.raises(c2.UnclassedRound):
        c2.classify(df, conf.rounds)
    ok = c2.classify(df.head(1), conf.rounds)
    assert ok["klass"].to_list() == ["regular"]
