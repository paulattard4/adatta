"""D119 women's club leagues, checks (a)-(d): the bundle file matches the two competition
files, every round label is classed (an unclassed one fails), targets are the top flights, a
second tier becomes training data only on 1 July after its season (check (d)), and no men's
file or module reads the women's file. Synthetic data only."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
import yaml

from adatta.eval import c2, harness, p6a, p6b, wclub


def _ids(path: str) -> list[int]:
    return [int(c["league_id"]) for c in yaml.safe_load(Path(path).read_text())["competitions"]]


def test_bundles_match_the_competition_files() -> None:
    conf = wclub.load_config()
    tops, second = _ids(wclub.COMPETITION_FILES[0]), _ids(wclub.COMPETITION_FILES[1])
    assert len(conf.bundles) == 24 and len(tops) == 24
    assert sorted(conf.targets_of(b)[0] for b in conf.bundles) == sorted(tops)
    assert all(conf.targets_of(b) == ls[:1] for b, ls in conf.bundles.items())
    assert conf.bundles["england"] == [44, 699] and conf.bundles["germany"] == [82, 1034]
    assert sorted(lg for ls in conf.bundles.values() for lg in ls[1:]) == sorted(second)
    for bundle, leagues in conf.bundles.items():
        assert all(lg in conf.rounds for lg in leagues), bundle
    assert set(conf.rounds) == {lg for ls in conf.bundles.values() for lg in ls}
    assert conf.no_home == []


def test_no_women_league_is_in_a_men_bundle() -> None:
    men = [*harness.load_config().bundles.values(), *c2.load_config().bundles.values(),
           *p6a.load_config().bundles.values(), *p6b.load_config().bundles.values()]  # fmt: skip
    seen = {lg for ls in men for lg in ls}
    assert not seen & {lg for ls in wclub.load_config().bundles.values() for lg in ls}


def test_men_files_do_not_read_the_women_file() -> None:
    """(c): the women's bundles have their own file and module; no men's loader reads them."""
    assert wclub.FILE not in (p6a.FILE, p6b.FILE, c2.FILE)
    for path in wclub.MEN_FILES:
        assert "wclub" not in Path(path).read_text(), path


def test_second_tiers_load_after_their_season() -> None:
    """(d): England's Championship and the 2. Frauen-Bundesliga as production sees them."""
    conf = wclub.load_config()
    assert conf.loaded(699, 2023) == datetime(2024, 7, 1, tzinfo=UTC)
    assert conf.loaded(1034, 2024) == datetime(2025, 7, 1, tzinfo=UTC)
    k = datetime(2024, 3, 10, 13, tzinfo=UTC)
    df = pl.DataFrame({"league_id": [82, 1034], "season": [2023] * 2, "kickoff": [k] * 2})
    by = {r["league_id"]: r for r in p6a.annotate(df, "germany", conf, 3.0).iter_rows(named=True)}
    assert by[82]["target"] and by[82]["available_at"] == k + timedelta(hours=3)
    assert not by[1034]["target"] and by[1034]["available_at"] == datetime(2024, 7, 1, tzinfo=UTC)


def test_an_unclassed_label_fails_and_odd_labels_are_classed() -> None:
    conf = wclub.load_config()
    df = pl.DataFrame({"league_id": [44, 44], "round": ["Regular Season - 3", "Mystery Cup"]})
    with pytest.raises(c2.UnclassedRound):
        c2.classify(df, conf.rounds)
    assert conf.rounds[673]["Apertura -\tQuarter-finals"] == "excluded"
    assert conf.rounds[190]["R65813"] == "excluded" and conf.rounds[712]["Group Stage"] == "regular"
    assert conf.rounds[91]["Placement Group - Round 27"] == "regular"
    assert conf.rounds[146]["Championship P.Off Round - Round 1"] == "phase"
    assert all(k in ("regular", "phase", "excluded") for r in conf.rounds.values()
               for k in r.values())  # fmt: skip


def test_load_matches_refuses_a_men_bundle() -> None:
    with pytest.raises(ValueError):
        wclub.load_matches(None, [39], 3.0)  # type: ignore[arg-type]


def test_the_gate_file_matches_d119() -> None:
    """(f): written after the dev bar and before the opening; targets are the dev bar's
    passes, the seasons the holdout's, the checks wave B's."""
    import json

    from adatta.eval import holdout

    gate = wclub.load_gate()
    bar = json.loads(Path("reports/wclub/dev_bar/20261219T070108Z/bar.json").read_text())
    assert sorted(gate["targets"]) == sorted(int(x) for x in bar["passed"])
    assert set(gate["not_judged"]) == {int(x) for x in bar["failed"]} == {254}
    assert gate["seasons"] == harness.load_config().holdout_seasons == [2024, 2025]
    assert gate["opening"] == wclub.OPENING and wclub.OPENING in holdout.MARKERS
    assert gate["metrics"] == ["1X2:log_loss", "1X2:rps"] and gate["calibration"] == "d85"
    assert gate["market_metrics"] == ["OU2.5:log_loss", "BTTS:log_loss"]
    assert gate["max_market_rel_worse"] == 0.010 and gate["paired_interval"] == 0.95
    assert gate["comparator"] == "base_rate" and gate["model"] == "dixon_coles"
    assert bar["tail_ok"] and all(wclub.load_config().max_goals(b) == 30
                                  for b in wclub.load_config().bundles)  # fmt: skip


def test_d146_nwsl_has_its_own_settings_and_the_rest_keep_phase1a() -> None:
    import json

    conf, cfg = wclub.load_config(), harness.load_config()
    grid = json.loads(Path("reports/wclub/grid/usa_20261219T071640Z/grid.json").read_text())
    assert len(grid["grid"]) == len(cfg.half_life_grid_days) * len(cfg.team_prior_sd_grid) == 25
    best = min(grid["grid"], key=lambda r: r["log_loss"])
    own = wclub.settings_for(cfg, conf, "usa").phase1a_selected
    chosen = (best["half_life_days"], best["team_prior_sd"])
    assert (own.half_life_days, own.team_prior_sd) == chosen == (180, 0.2)
    assert set(conf.phase1a_by_bundle) == {"usa"}
    for b in conf.bundles:
        if b != "usa":
            assert wclub.settings_for(cfg, conf, b) is cfg


def test_d146_nwsl_gate_is_the_23s_checks_under_its_own_opening() -> None:
    import json

    from adatta.eval import holdout

    g23, gn = wclub.load_gate(), wclub.load_gate("config/wclub_nwsl_gate.yml")
    assert gn["targets"] == [254] and 254 not in g23["targets"]
    assert gn["opening"] == "wclub_nwsl" != g23["opening"] and gn["opening"] in holdout.MARKERS
    assert gn["decision"] == "D146"
    same = ("model", "comparator", "seasons", "paired_interval", "metrics", "calibration",
            "market_metrics", "max_market_rel_worse", "retest_end")  # fmt: skip
    assert all(gn[k] == g23[k] for k in same)
    bar = json.loads(Path("reports/wclub/dev_bar/20261219T071725Z/bar.json").read_text())
    assert 254 in [int(x) for x in bar["passed"]] and not bar["failed"] and bar["tail_ok"]
