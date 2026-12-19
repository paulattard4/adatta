"""Phase 6 wave C (D120, docs/BEYOND_LEAGUES_PLAN.md "Wave C: acceptance"): the bundle config
loads, every round label is classed (an unclassed one fails), targets are the third tiers with
groups as one tier, the live-captured second tiers are training data from kickoff + the lag
(check (d)), and no other wave's files change. Synthetic data only."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from adatta.eval import c2, harness, p6a, p6b, p6c, wclub


def test_config_bundles_targets_and_tiers() -> None:
    conf = p6c.load_config()
    assert conf.bundles == {"france_3": [63, 62], "germany_3": [80, 79],
                            "italy_3": [138, 942, 943, 136],
                            "spain_3": [435, 436, 437, 438, 692, 141]}  # fmt: skip
    assert all(conf.targets_of(b) == ls[:-1] for b, ls in conf.bundles.items())
    assert [conf.tier_of(g) for g in (942, 943, 692, 80)] == [138, 138, 435, 80]
    with pytest.raises(ValueError):
        conf.tier_of(136)  # history, not a target
    for bundle, leagues in conf.bundles.items():
        assert all(lg in conf.rounds for lg in leagues), bundle
    # no target is any other wave's league (League One stays wave A's); the history is the
    # five bundles' live second tiers
    five = harness.load_config().bundles
    others = [*c2.load_config().bundles.values(), *five.values(),
              *p6a.load_config().bundles.values(), *p6b.load_config().bundles.values(),
              *wclub.load_config().bundles.values()]  # fmt: skip
    seen = {lg for ls in others for lg in ls}
    targets = {lg for b in conf.bundles for lg in conf.targets_of(b)}
    assert not seen & targets and 41 not in targets
    assert set(conf.live_history) == {ls[-1] for ls in conf.bundles.values()}
    assert set(conf.live_history) <= {lg for ls in five.values() for lg in ls}


def test_other_waves_files_are_untouched_by_wave_c() -> None:
    """(c): wave C has its own module and file; the other digests read only theirs."""
    assert p6c.FILE not in (p6a.FILE, p6b.FILE, c2.FILE) and p6c.CODE not in (p6a.CODE, p6b.CODE)
    for code in (p6a.CODE, p6b.CODE, c2.CODE, wclub.CODE):
        assert "p6c" not in Path(code).read_text()


def test_live_second_tiers_are_training_data_from_kickoff() -> None:
    """(d): a live-captured second tier is available at kickoff + the lag, as a target."""
    conf = p6c.load_config()
    k = datetime(2023, 10, 1, 15, tzinfo=UTC)
    df = pl.DataFrame({"league_id": [80, 79], "season": [2023] * 2, "kickoff": [k] * 2})
    by = {r["league_id"]: r for r in p6a.annotate(df, "germany_3", conf, 3.0).iter_rows(named=True)}
    assert by[80]["target"] and by[80]["available_at"] == k + timedelta(hours=3)
    assert not by[79]["target"] and by[79]["available_at"] == k + timedelta(hours=3)
    assert conf.loaded(1, 2023) == datetime(2024, 7, 1, tzinfo=UTC)  # any other: as wave A


def test_an_unclassed_label_fails() -> None:
    conf = p6c.load_config()
    df = pl.DataFrame({"league_id": [80, 80], "round": ["Regular Season - 3", "Mystery Cup"]})
    with pytest.raises(c2.UnclassedRound):
        c2.classify(df, conf.rounds)
    got = c2.classify(pl.DataFrame({
        "league_id": [942, 435, 435, 138, 62],
        "round": ["Girone B - 12", "Group 1 - 7", "Group 1 - 2nd Phase - 2",
                  "Promotion Play-offs - 1st Round", "Relegation Round"],
    }), conf.rounds)  # fmt: skip
    assert got["klass"].to_list() == ["regular", "regular", "phase", "excluded", "excluded"]


def test_groups_count_as_their_tier() -> None:
    conf = p6c.load_config()
    pred = pl.DataFrame({"league_id": [138, 942, 943, 136]})
    assert p6c.with_tier(pred, conf)["tier"].to_list() == [138, 138, 138, None]


def test_the_p6c_opening_is_known() -> None:
    from adatta.eval import holdout as ho

    assert ho._marker(p6c.OPENING).endswith("opened_p6c.json")


def test_the_gate_file_matches_d108s_checks() -> None:
    gate, cfg, conf = p6c.load_gate(), harness.load_config(), p6c.load_config()
    assert gate["opening"] == p6c.OPENING and gate["decision"] == "D120"
    assert gate["seasons"] == cfg.holdout_seasons and gate["paired_interval"] == 0.95
    assert gate["metrics"] == ["1X2:log_loss", "1X2:rps"] and gate["calibration"] == "d85"
    assert gate["comparator"] == "base_rate" and gate["max_market_rel_worse"] == 0.010
    assert gate["market_metrics"] == ["OU2.5:log_loss", "BTTS:log_loss"]
    assert gate["tiers"] == {conf.targets_of(b)[0]: conf.targets_of(b) for b in conf.bundles}
    # the same checks as wave B's gate, bar the decision and opening
    b = p6b.load_gate()
    same = ("model", "comparator", "seasons", "paired_interval", "metrics", "calibration",
            "market_metrics", "max_market_rel_worse", "retest_end")  # fmt: skip
    assert all(gate[k] == b[k] for k in same)


def test_a_tier_is_judged_on_its_groups_together(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[set[int]] = []

    def judge(g: pl.DataFrame, gate: dict[str, object]) -> dict[str, object]:
        seen.append(set(g["league_id"].to_list()))
        return {"pass": True, "n": g.height}

    monkeypatch.setattr(p6b, "league_verdict", judge)
    conf = p6c.load_config()
    pred = p6c.with_tier(pl.DataFrame({"league_id": [138, 942, 943, 136],
                                       "cold_start": [False] * 4}), conf)  # fmt: skip
    warm = pred.filter(~pl.col("cold_start"))
    p6b.league_verdict(warm.filter(pl.col("tier") == 138), p6c.load_gate())
    assert seen == [{138, 942, 943}]
