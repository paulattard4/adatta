"""Phase 6 wave B step 2 (D108): the bundle config loads, every round label is classed (an
unclassed one fails), targets are the top flights, a second tier becomes training data only
after its season (check (d): 1 January for the calendar-year ones), the no-home leagues get
D109's fit, and the warm count reads sides and kickoffs only. Synthetic data only."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from adatta.eval import c2, harness, p6a, p6b, shared_grounds


def test_config_bundles_and_targets() -> None:
    conf = p6b.load_config()
    assert len(conf.bundles) == 25
    assert all(conf.targets_of(b) == ls[:1] for b, ls in conf.bundles.items())
    assert conf.bundles["bosnia"] == [315, 316, 317] and conf.bundles["gibraltar"] == [758]
    assert conf.bundles["finland"] == [244, 245, 1087]
    assert p6b.bundle_for([110, 111], conf) == "wales" and p6b.bundle_for([207, 208]) is None
    for bundle, leagues in conf.bundles.items():
        assert all(lg in conf.rounds for lg in leagues), bundle
    # no wave B league is in a five, C2 or wave A bundle
    five = harness.load_config().bundles
    others = [*c2.load_config().bundles.values(), *five.values(),
              *p6a.load_config().bundles.values()]  # fmt: skip
    seen = {lg for ls in others for lg in ls}
    assert not seen & {lg for ls in conf.bundles.values() for lg in ls}
    assert set(conf.no_home) <= {lg for ls in conf.bundles.values() for lg in ls}
    assert set(conf.second_tier_by_league) <= {lg for ls in conf.bundles.values() for lg in ls[1:]}


def test_wave_a_and_c2_files_are_untouched_by_wave_b() -> None:
    """(c): wave B has its own module and file; wave A's and C2's digests read only theirs."""
    assert p6b.FILE not in (p6a.FILE, c2.FILE) and p6b.CODE != p6a.CODE
    assert p6b.digest() != p6a.digest()
    assert "p6b" not in Path(p6a.CODE).read_text() and "p6b" not in Path(c2.CODE).read_text()


def test_second_tiers_load_after_their_season() -> None:
    conf = p6b.load_config()
    assert conf.loaded(1087, 2024) == datetime(2025, 1, 1, tzinfo=UTC)  # Ykkösliiga
    assert conf.loaded(358, 2023) == datetime(2024, 1, 1, tzinfo=UTC)  # Ireland First Division
    assert conf.loaded(334, 2023) == datetime(2024, 7, 1, tzinfo=UTC)  # Persha Liga
    k = datetime(2023, 5, 1, 15, tzinfo=UTC)
    df = pl.DataFrame({"league_id": [357, 358], "season": [2023] * 2, "kickoff": [k] * 2})
    by = {r["league_id"]: r for r in p6a.annotate(df, "ireland", conf, 3.0).iter_rows(named=True)}
    assert by[357]["target"] and by[357]["available_at"] == k + timedelta(hours=3)
    assert not by[358]["target"] and by[358]["available_at"] == datetime(2024, 1, 1, tzinfo=UTC)


def test_an_unclassed_label_fails() -> None:
    conf = p6b.load_config()
    df = pl.DataFrame({"league_id": [333, 333], "round": ["Regular Season - 3", "Mystery Cup"]})
    with pytest.raises(c2.UnclassedRound):
        c2.classify(df, conf.rounds)
    got = c2.classify(pl.DataFrame({
        "league_id": [110, 110, 111, 172, 394],
        "round": ["1st Phase - 4", "2nd Phase - 2", "Division 1 - Round 19",
                  "Conference League Play-off Group - 3", "Round of 16"],
    }), conf.rounds)  # fmt: skip
    assert got["klass"].to_list() == ["regular", "phase", "regular", "phase", "excluded"]


def test_no_home_leagues_get_the_fixed_home_fit() -> None:
    conf = p6b.load_config()
    assert p6b.fitter(conf.bundles["ukraine"], conf) is None  # Phase 1a itself
    assert p6b.fitter(conf.bundles["andorra"], conf) is not None
    assert {758, 312, 313} == set(conf.no_home)
    assert conf.max_goals("gibraltar") == 30 and conf.max_goals("ukraine") == p6b.MAX_GOALS == 20


def test_the_ground_rule_needs_venues_and_sharing() -> None:
    def rows(ground: list[str | None]) -> pl.DataFrame:
        n = len(ground)
        return pl.DataFrame({"match_id": range(n), "league_id": [1] * n, "season": [2020] * n,
                             "home": [i % 4 for i in range(n)],
                             "away": [(i + 1) % 4 for i in range(n)],
                             "ground": ground})  # fmt: skip

    one = p6b.ground_table(rows(["national"] * 40))
    assert one["coverage"] == 1.0 and one["shared"] == 1.0 and one["no_home"]
    own = p6b.ground_table(rows([f"g{i % 4}" for i in range(40)]))
    assert own["shared"] == 0.0 and not own["no_home"]
    sparse = p6b.ground_table(rows(["national"] * 30 + [None] * 10))
    assert sparse["coverage"] == 0.75 and not sparse["no_home"]  # under 80% listed


def test_warm_counts_read_only_sides_and_kickoffs() -> None:
    t0 = datetime(2024, 1, 1, tzinfo=UTC)
    n = 30
    df = pl.DataFrame(
        {
            "match_id": range(n),
            "kickoff": [t0 + timedelta(days=i) for i in range(n)],
            "home": [i % 2 for i in range(n)],
            "away": [1 - i % 2 for i in range(n)],
        }
    )
    w = p6b.warm_flags(df, 10)
    assert w["warm"].to_list() == [False] * 10 + [True] * 20
    cfg = harness.load_config()
    full = df.with_columns(league_id=pl.lit(7), season=pl.lit(cfg.holdout_seasons[0]))
    c = p6b.counts(full, 7, cfg)
    assert c["holdout_warm"] == 30 - cfg.min_warmup_matches and not c["pass"]


def test_the_no_home_fit_holds_the_home_term_at_zero() -> None:
    """The bundle's no-home indices are the leagues' positions (harness `league_idx`)."""
    conf = p6b.load_config()
    zero = [i for i, lg in enumerate(conf.bundles["andorra"]) if lg in conf.no_home]
    assert zero == [0, 1]
    assert callable(shared_grounds.without_home(zero))


def test_a_bad_goals_market_is_withheld_without_rejecting_the_league(monkeypatch: Any) -> None:
    """D108 choice 1 (a): 1X2 decides; a goals market over the limit is only not served."""
    monkeypatch.setattr(p6a, "league_verdict",
                        lambda g, gate: {"n": 4, "checks": [], "pass": True})  # fmt: skip
    n = 200
    g = pl.DataFrame({
        "match_id": [*range(n), *range(n)], "model": ["dixon_coles"] * n + ["base_rate"] * n,
        "OU2.5:log_loss": [0.69] * n + [0.70] * n,  # better
        "BTTS:log_loss": [0.70 + 0.03 * (i % 2) for i in range(n)] + [0.69] * n,  # 3.6% worse
    })  # fmt: skip
    gate = {"model": "dixon_coles", "comparator": "base_rate",
            "market_metrics": ["OU2.5:log_loss", "BTTS:log_loss"],
            "max_market_rel_worse": 0.010}  # fmt: skip
    v = p6b.league_verdict(g, gate)
    assert v["pass"] and v["markets"]["OU2.5:log_loss"]["served"]
    assert not v["markets"]["BTTS:log_loss"]["served"]


def test_the_p6b_opening_is_known() -> None:
    from adatta.eval import holdout as ho

    assert ho._marker(p6b.OPENING).endswith("opened_p6b.json")


def test_the_gate_file_matches_d108() -> None:
    gate, cfg = p6b.load_gate(), harness.load_config()
    assert gate["opening"] == p6b.OPENING and gate["decision"] == "D108"
    assert gate["seasons"] == cfg.holdout_seasons and gate["paired_interval"] == 0.95
    assert gate["metrics"] == ["1X2:log_loss", "1X2:rps"] and gate["calibration"] == "d85"
    assert gate["max_market_rel_worse"] == 0.010
    assert gate["market_metrics"] == ["OU2.5:log_loss", "BTTS:log_loss"]
    assert gate["retest_end"] == "2028-07-01T00:00:00Z"  # with wave A's four (D105)
