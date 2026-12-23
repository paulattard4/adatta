"""Phase 6 wave D, first half (D120, docs/BEYOND_LEAGUES_PLAN.md "Wave D, first half (the
Americas): acceptance"): the bundle config loads, every round label is classed (an unclassed one
fails), targets are the top flights with a country's ids as one tier, the second tiers are
training data only after their season (check (d)), and no other wave's files change. Synthetic
data only."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from adatta.config import load_competitions
from adatta.eval import c2, harness, p6a, p6b, p6c, p6d, wclub, youth


def test_config_bundles_targets_and_tiers() -> None:
    conf = p6d.load_config()
    assert len(conf.bundles) == 19
    assert conf.targets_of("argentina") == [128, 1032]
    assert conf.targets_of("paraguay") == [250, 252]
    assert conf.targets_of("uruguay") == [268, 270]
    assert conf.targets_of("brazil") == [71] and conf.targets_of("usa") == [253]
    assert [conf.tier_of(g) for g in (1032, 252, 270, 262)] == [128, 250, 268, 262]
    with pytest.raises(ValueError):
        conf.tier_of(72)  # history, not a target
    for bundle, leagues in conf.bundles.items():
        assert all(lg in conf.rounds for lg in leagues), bundle
    # no league is any other wave's
    others = [*c2.load_config().bundles.values(), *harness.load_config().bundles.values(),
              *p6a.load_config().bundles.values(), *p6b.load_config().bundles.values(),
              *p6c.load_config().bundles.values(), *wclub.load_config().bundles.values(),
              *youth.load_config().bundles.values()]  # fmt: skip
    seen = {lg for ls in others for lg in ls}
    assert not seen & {lg for ls in conf.bundles.values() for lg in ls}


def test_the_load_files_match_the_bundles() -> None:
    """Targets in config/p6d_competitions.yml (captured live from 2026-12-23), second tiers in
    config/p6d_history.yml (history only)."""
    from adatta.cli import CAPTURE_FILES

    conf = p6d.load_config()
    tops = {c.league_id for c in load_competitions("config/p6d_competitions.yml")}
    hist = {c.league_id for c in load_competitions("config/p6d_history.yml")}
    targets = {lg for b in conf.bundles for lg in conf.targets_of(b)}
    assert tops == targets
    assert hist == {lg for ls in conf.bundles.values() for lg in ls} - targets
    assert set(conf.second_tier_by_league) == hist
    # step 3, switched on 2026-12-23: the targets live with match detail, second tiers history
    assert all(c.detail for c in load_competitions("config/p6d_competitions.yml"))
    assert not any(c.detail for c in load_competitions("config/p6d_history.yml"))
    assert "config/p6d_competitions.yml" in CAPTURE_FILES
    assert "config/p6d_history.yml" not in CAPTURE_FILES


def test_other_waves_files_are_untouched_by_wave_d() -> None:
    """(c): wave D has its own module and file; the other digests read only theirs."""
    assert p6d.FILE not in (p6a.FILE, p6b.FILE, p6c.FILE, c2.FILE)
    for code in (p6a.CODE, p6b.CODE, p6c.CODE, c2.CODE, wclub.CODE):
        assert "p6d" not in Path(code).read_text()


def test_second_tiers_are_training_data_only_after_their_season() -> None:
    """(d): a target row at kickoff + the lag; a second-tier row no earlier than its league's
    month-day in the year after its start year (Guatemala's 2019/20 ran to August 2020)."""
    conf = p6d.load_config()
    k = datetime(2020, 8, 2, 15, tzinfo=UTC)  # 2019/20's last weeks
    df = pl.DataFrame({"league_id": [339, 338], "season": [2019] * 2, "kickoff": [k] * 2})
    by = {r["league_id"]: r for r in p6a.annotate(df, "guatemala", conf, 3.0).iter_rows(named=True)}
    assert by[339]["target"] and by[339]["available_at"] == k + timedelta(hours=3)
    assert not by[338]["target"]
    assert by[338]["available_at"] == datetime(2020, 9, 1, tzinfo=UTC)
    assert conf.loaded(72, 2020) == datetime(2021, 2, 1, tzinfo=UTC)  # Serie B 2020 ran to Jan
    assert conf.loaded(240, 2024) == datetime(2025, 1, 1, tzinfo=UTC)  # calendar-year
    assert conf.loaded(263, 2024) == datetime(2025, 7, 1, tzinfo=UTC)  # July to May


def test_an_unclassed_label_fails() -> None:
    conf = p6d.load_config()
    df = pl.DataFrame({"league_id": [262, 262], "round": ["Apertura - 3", "Mystery Cup"]})
    with pytest.raises(c2.UnclassedRound):
        c2.classify(df, conf.rounds)
    got = c2.classify(pl.DataFrame({
        "league_id": [262, 262, 239, 253, 253, 1032, 304],
        "round": ["Clausura - 17", "Apertura - Reclasificación", "Clausura - Quadrangular - 2",
                  "Regular Season - 30", "Group Stage - 2", "Round - 1",
                  "Clausura - Quarter-finals\t"],
    }), conf.rounds)  # fmt: skip
    assert got["klass"].to_list() == ["regular", "excluded", "phase", "regular", "excluded",
                                      "regular", "excluded"]  # fmt: skip


def test_a_countrys_ids_count_as_its_tier() -> None:
    conf = p6d.load_config()
    pred = pl.DataFrame({"league_id": [250, 252, 251, 128, 1032, 129]})
    assert p6d.with_tier(pred, conf)["tier"].to_list() == [250, 250, None, 128, 128, None]


def test_the_p6d_opening_is_known() -> None:
    from adatta.eval import holdout as ho

    assert ho._marker(p6d.OPENING).endswith("opened_p6d.json")


def test_the_gate_file_matches_d108s_checks() -> None:
    gate, cfg, conf = p6d.load_gate(), harness.load_config(), p6d.load_config()
    assert gate["opening"] == p6d.OPENING and gate["decision"] == "D120"
    assert gate["seasons"] == cfg.holdout_seasons and gate["paired_interval"] == 0.95
    assert gate["metrics"] == ["1X2:log_loss", "1X2:rps"] and gate["calibration"] == "d85"
    assert gate["comparator"] == "base_rate" and gate["max_market_rel_worse"] == 0.010
    assert gate["market_metrics"] == ["OU2.5:log_loss", "BTTS:log_loss"]
    assert gate["tiers"] == {conf.targets_of(b)[0]: conf.targets_of(b) for b in conf.bundles}
    # the same checks as waves B's and C's gates, bar the decision and opening
    same = ("model", "comparator", "seasons", "paired_interval", "metrics", "calibration",
            "market_metrics", "max_market_rel_worse", "retest_end")  # fmt: skip
    for other in (p6b.load_gate(), p6c.load_gate()):
        assert all(gate[k] == other[k] for k in same)


def test_a_tier_is_judged_on_its_ids_together(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[set[int]] = []

    def judge(g: pl.DataFrame, gate: dict[str, object]) -> dict[str, object]:
        seen.append(set(g["league_id"].to_list()))
        return {"pass": True, "n": g.height}

    monkeypatch.setattr(p6b, "league_verdict", judge)
    conf = p6d.load_config()
    pred = p6d.with_tier(pl.DataFrame({"league_id": [128, 1032, 129, 250, 252],
                                       "cold_start": [False] * 5}), conf)  # fmt: skip
    for tier in (128, 250):
        p6b.league_verdict(pred.filter(pl.col("tier") == tier), p6d.load_gate())
    assert seen == [{128, 1032}, {250, 252}]
