"""Phase 6 wave D, second half (D120, docs/BEYOND_LEAGUES_PLAN.md "Wave D, second half (Asia,
Africa and Europe's four): acceptance"): the bundle config loads, every round label is classed
(an unclassed one fails), targets are the 25 top flights, the second tiers are training data
only after their season (check (d)), and no other wave's files change. Synthetic data only."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from adatta.config import load_competitions
from adatta.eval import c2, harness, p6a, p6b, p6c, p6d, p6e, wclub, youth


def test_config_bundles_and_targets() -> None:
    conf = p6e.load_config()
    assert len(conf.bundles) == 25
    assert all(conf.targets_of(b) == ls[:1] for b, ls in conf.bundles.items())
    assert conf.bundles["egypt"] == [233, 887, 888, 889] and conf.bundles["australia"] == [188]
    assert conf.tier_of(235) == 235
    with pytest.raises(ValueError):
        conf.tier_of(236)  # history, not a target
    for bundle, leagues in conf.bundles.items():
        assert all(lg in conf.rounds for lg in leagues), bundle
    others = [*c2.load_config().bundles.values(), *harness.load_config().bundles.values(),
              *p6a.load_config().bundles.values(), *p6b.load_config().bundles.values(),
              *p6c.load_config().bundles.values(), *p6d.load_config().bundles.values(),
              *wclub.load_config().bundles.values(),
              *youth.load_config().bundles.values()]  # fmt: skip
    seen = {lg for ls in others for lg in ls}
    assert not seen & {lg for ls in conf.bundles.values() for lg in ls}


def test_the_load_files_match_the_bundles() -> None:
    from adatta.cli import CAPTURE_FILES

    conf = p6e.load_config()
    tops = {c.league_id for c in load_competitions("config/p6e_competitions.yml")}
    hist = {c.league_id for c in load_competitions("config/p6e_history.yml")}
    targets = {lg for b in conf.bundles for lg in conf.targets_of(b)}
    assert tops == targets
    assert hist == {lg for ls in conf.bundles.values() for lg in ls} - targets
    assert set(conf.second_tier_by_league) == hist
    comps = [*load_competitions("config/p6e_competitions.yml"),
             *load_competitions("config/p6e_history.yml")]  # fmt: skip
    assert not any(c.detail for c in comps)
    assert not {"config/p6e_competitions.yml", "config/p6e_history.yml"} & set(CAPTURE_FILES)


def test_other_waves_files_are_untouched() -> None:
    """(c): the second half has its own module and file; the other digests read only theirs."""
    assert p6e.FILE not in (p6a.FILE, p6b.FILE, p6c.FILE, p6d.FILE, c2.FILE)
    for code in (p6a.CODE, p6b.CODE, p6c.CODE, p6d.CODE, c2.CODE, wclub.CODE):
        assert "p6e" not in Path(code).read_text()


def test_second_tiers_are_training_data_only_after_their_season() -> None:
    """(d): a target row at kickoff + the lag; a second-tier row no earlier than its league's
    month-day in the year after its start year (Saudi Arabia's 2019/20 ran to September 2020)."""
    conf = p6e.load_config()
    k = datetime(2020, 9, 2, 15, tzinfo=UTC)
    df = pl.DataFrame({"league_id": [307, 308], "season": [2019] * 2, "kickoff": [k] * 2})
    by = {r["league_id"]: r
          for r in p6a.annotate(df, "saudi_arabia", conf, 3.0).iter_rows(named=True)}  # fmt: skip
    assert by[307]["target"] and by[307]["available_at"] == k + timedelta(hours=3)
    assert not by[308]["target"]
    assert by[308]["available_at"] == datetime(2020, 10, 1, tzinfo=UTC)
    assert conf.loaded(293, 2024) == datetime(2025, 1, 1, tzinfo=UTC)  # calendar-year
    assert conf.loaded(236, 2024) == datetime(2025, 7, 1, tzinfo=UTC)  # July to May


def test_an_unclassed_label_fails() -> None:
    conf = p6e.load_config()
    df = pl.DataFrame({"league_id": [98, 98], "round": ["Regular Season - 3", "Mystery Cup"]})
    with pytest.raises(c2.UnclassedRound):
        c2.classify(df, conf.rounds)
    got = c2.classify(pl.DataFrame({
        "league_id": [274, 292, 288, 404, 570, 235],
        "round": ["Liga 1 - Round 12", "Championship Round - 2", "Playoffs - 1", "2nd Stage - 3",
                  "2020 - 5", "Final"],
    }), conf.rounds)  # fmt: skip
    assert got["klass"].to_list() == ["regular", "phase", "excluded", "phase", "regular",
                                      "excluded"]  # fmt: skip


def test_the_p6e_opening_is_known() -> None:
    from adatta.eval import holdout as ho

    assert ho._marker(p6e.OPENING).endswith("opened_p6e.json")


def test_the_gate_file_matches_d108s_checks() -> None:
    gate, cfg, conf = p6e.load_gate(), harness.load_config(), p6e.load_config()
    assert gate["opening"] == p6e.OPENING and gate["decision"] == "D120"
    assert gate["seasons"] == cfg.holdout_seasons and gate["paired_interval"] == 0.95
    assert gate["metrics"] == ["1X2:log_loss", "1X2:rps"] and gate["calibration"] == "d85"
    assert gate["tiers"] == {conf.targets_of(b)[0]: conf.targets_of(b) for b in conf.bundles}
    same = ("model", "comparator", "seasons", "paired_interval", "metrics", "calibration",
            "market_metrics", "max_market_rel_worse", "retest_end")  # fmt: skip
    for other in (p6b.load_gate(), p6c.load_gate(), p6d.load_gate()):
        assert all(gate[k] == other[k] for k in same)
    assert conf.no_home == [404]  # San Marino (D109), set before any score
