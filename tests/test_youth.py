"""D121 youth club leagues (docs/BEYOND_LEAGUES_PLAN.md "Youth club leagues: acceptance"): the
bundles match the competition file, every round label is classed (an unclassed one fails), no
youth league is in another wave's bundle or file, D121's windows, and renamed sides are linked
within their league only when they never shared a season. Synthetic data only."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from adatta.adapters import normalize
from adatta.config import load_competitions
from adatta.eval import c2, harness, p6a, p6b, p6c, wclub, youth


def test_bundles_match_the_competition_file() -> None:
    conf = youth.load_config()
    comps = load_competitions(youth.COMPETITION_FILE)
    assert sorted(lg for ls in conf.bundles.values() for lg in ls) == sorted(
        c.league_id for c in comps)  # fmt: skip
    assert all(len(ls) == 1 and conf.targets_of(b) == ls for b, ls in conf.bundles.items())
    assert all(lg in conf.rounds for ls in conf.bundles.values() for lg in ls)
    assert {c.level for c in comps} <= normalize.YOUTH_LEVELS
    # match detail from step 3's switch-on (2026-12-23)
    assert all(c.detail and c.tier == "youth" and c.gender == "men" for c in comps)


def test_no_youth_league_is_in_another_wave() -> None:
    others = [*harness.load_config().bundles.values(), *c2.load_config().bundles.values(),
              *p6a.load_config().bundles.values(), *p6b.load_config().bundles.values(),
              *p6c.load_config().bundles.values(),
              *wclub.load_config().bundles.values()]  # fmt: skip
    seen = {lg for ls in others for lg in ls}
    assert not seen & {lg for ls in youth.load_config().bundles.values() for lg in ls}
    for code in (p6a.CODE, p6b.CODE, p6c.CODE, c2.CODE, wclub.CODE, "adatta/eval/harness.py"):
        assert "youth_bundles" not in Path(code).read_text()


def test_an_unclassed_label_fails_and_odd_labels_are_classed() -> None:
    conf = youth.load_config()
    with pytest.raises(c2.UnclassedRound):
        c2.classify(pl.DataFrame({"league_id": [702], "round": ["Mystery Cup"]}), conf.rounds)
    got = c2.classify(pl.DataFrame({
        "league_id": [488, 488, 488, 702, 701, 701, 675, 740],
        "round": ["Süd / Südwest - 4", "2nd Phase Group A - 3", "Championship - Final",
                  "Group 2 - 5", "Championship Round - 2", "Abertura - Group stage - 1",
                  "Spring Season - 9", "1st Phase - 12"],
    }), conf.rounds)  # fmt: skip
    assert got["klass"].to_list() == ["regular", "regular", "excluded", "regular", "phase",
                                      "excluded", "regular", "regular"]  # fmt: skip


def test_d121_windows() -> None:
    cfg = youth.eval_config()
    assert cfg.dev_seasons == [2021, 2022, 2023]
    assert cfg.holdout_seasons == harness.load_config().holdout_seasons == [2024, 2025]


def test_every_row_is_a_target_available_after_kickoff() -> None:
    conf = youth.load_config()
    k = datetime(2023, 10, 1, 11, tzinfo=UTC)
    df = pl.DataFrame({"league_id": [705], "season": [2023], "kickoff": [k]})
    row = p6a.annotate(df, "italy_primavera_1", conf, 3.0).row(0, named=True)
    assert row["target"] and row["available_at"] == k + timedelta(hours=3)


def _rows(spec: list[tuple[int, int, int, int]]) -> pl.DataFrame:
    return pl.DataFrame(spec, schema=["league_id", "season", "home", "away"], orient="row")


def test_renamed_sides_are_linked_within_their_league() -> None:
    names = {1: "Arsenal U23", 2: "Chelsea U23", 3: "Arsenal U21", 4: "Chelsea U21",
             5: "Korona U18", 6: "Korona U19", 7: "Arsenal U21"}  # fmt: skip
    rows = _rows([(702, 2021, 1, 2), (702, 2022, 3, 4),  # a rename between seasons
                  (676, 2021, 5, 9), (676, 2022, 5, 6), (676, 2023, 6, 9),  # side by side
                  (999, 2022, 7, 9)])  # fmt: skip
    got = youth.links(rows, names)
    assert got == {3: 1, 4: 2}  # Korona's U18 and U19 shared 2022; another league stays apart
    assert youth.stem("Arsenal U-21") == "Arsenal" and youth.stem("Bayern II") == "Bayern II"


def test_a_third_name_joins_the_chain_it_does_not_overlap() -> None:
    names = {1: "Roma U19", 2: "Roma U20", 3: "Roma U19"}
    rows = _rows([(705, 2022, 1, 9), (705, 2024, 2, 9), (705, 2025, 3, 9)])
    assert youth.links(rows, names) == {2: 1, 3: 1}
    rows = _rows([(705, 2022, 1, 9), (705, 2024, 2, 9), (705, 2024, 3, 9)])
    assert youth.links(rows, names) == {2: 1}  # 3 shares 2024 with 2's chain: its own side


def test_the_gate_file_matches_d121() -> None:
    """(f): written after the dev bar and before the opening; targets are the dev bar's
    passes, the seasons the holdout's, the checks wave B's."""
    import json

    from adatta.eval import holdout

    gate = youth.load_gate()
    bar = json.loads(Path("reports/youth/dev_bar/20261219T115955Z/bar.json").read_text())
    assert sorted(gate["targets"]) == sorted(int(x) for x in bar["passed"])
    assert not gate["not_judged"] and not bar["failed"]
    assert gate["seasons"] == youth.eval_config().holdout_seasons == [2024, 2025]
    assert gate["opening"] == youth.OPENING and youth.OPENING in holdout.MARKERS
    assert gate["metrics"] == ["1X2:log_loss", "1X2:rps"] and gate["calibration"] == "d85"
    assert gate["market_metrics"] == ["OU2.5:log_loss", "BTTS:log_loss"]
    assert gate["max_market_rel_worse"] == 0.010 and gate["paired_interval"] == 0.95
    assert gate["comparator"] == "base_rate" and gate["model"] == "dixon_coles"
    assert gate["decision"] == "D121" and bar["tail_ok"]
