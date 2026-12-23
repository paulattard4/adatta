"""Second divisions serving (D152): a champion division serves every group of it, the markets its
holdout withheld are dropped, the family is last and outside the play-off trial, only the passed
divisions are listed by the API, and the Coverage page tells passed from failed. Synthetic rows
and the committed holdout verdict only."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from adatta.db import models
from adatta.db.models import Base
from adatta.model import tier2_live
from adatta.sim import tier2_serve


def _row(name: str, status: str, league: int) -> models.ModelRun:
    return models.ModelRun(
        model_name=name, component=tier2_live.COMPONENT, status=status,
        created_at=datetime.now(UTC), as_of=None, window="holdout", git_commit="x",
        config_hash="x", lockfile_hash="x", data_snapshot_hash="", seed=0, backtest_scores={},
        manifest={"league_id": str(league)},
    )  # fmt: skip


def test_the_config_holds_every_judged_division_with_its_top_flight() -> None:
    conf = tier2_live.load_config()
    assert len(conf.bundles) == 67
    assert conf.bundles["netherlands_2"] == [88, 89] and conf.targets_of("netherlands_2") == [89]
    assert conf.bundles["finland_2"] == [244, 1087]  # the renamed division under its new id
    assert conf.targets_of("bosnia_2") == [316, 317]  # regional groups: one division
    assert "england_women_2" in conf.bundles and conf.max_goals("japan_2") == 30
    assert all(lg in conf.rounds for ls in conf.bundles.values() for lg in ls)
    assert conf.no_home == []


def test_a_champion_division_serves_all_its_groups() -> None:
    s = Session(create_engine("sqlite://"))
    Base.metadata.create_all(s.get_bind())
    s.add_all([_row("phase1a_tier2_316", "champion", 316),
               _row("phase1a_tier2_89", "champion", 89),
               _row("phase1a_tier2_95", "rejected", 95),
               _row("phase1a_tier2", "ok", 0)])  # fmt: skip
    s.flush()
    assert set(tier2_live.champions(s)) == {316, 317, 89}
    assert tier2_live.served_bundles(s) == ["netherlands_2", "bosnia_2"]


def test_only_the_divisions_that_passed_are_listed() -> None:
    verdict = json.loads(Path(tier2_live.VERDICT).read_text())
    passed = tier2_live.passed_leagues()
    assert len(verdict["passed"]) == 30 and len(passed) == 31  # Bosnia's two groups
    assert passed[316] == passed[317] == "bosnia_2" and 95 not in passed  # Portugal failed

    from adatta.api import c2 as api

    got = api.leagues()
    assert got[89] == "netherlands_2" and 95 not in got and got[94] == "portugal"
    assert api.tiers("netherlands_2", "tier2") == "second division and top flight"


def test_withheld_markets_follow_the_holdout() -> None:
    tier2_serve.withheld.cache_clear()
    w = tier2_serve.withheld()
    assert w[145] == {"OU", "BTTS"} and w[89] == frozenset()  # Belgium, Netherlands
    assert w[120] == {"BTTS"} and w[208] == {"OU"}  # Denmark, Switzerland
    assert w[316] == w[317]


def test_the_second_divisions_are_the_last_family_outside_the_playoff_trial() -> None:
    from adatta.sim import c2_serve as cs
    from adatta.sim import playoff_trial as pt

    fams = cs.families()
    fam = fams[-1]
    assert len(fams) == 9 and fam.name == "tier2" and fam.label == tier2_serve.LABEL
    assert "tier2" not in pt.TRIAL_FAMILIES
    fake = cs.Family(**{**fam.__dict__, "champions": lambda s: {89: 1, 316: 1, 317: 1}})
    _, bundle_of, _ = fake.served(None)  # type: ignore[arg-type]
    assert bundle_of == {89: "netherlands_2", 316: "bosnia_2", 317: "bosnia_2"}
    assert 88 not in bundle_of  # the top flight is training rows here, served in its own family


def test_coverage_tells_passed_from_failed() -> None:
    from adatta.api import coverage

    t2 = coverage.tier2_leagues()
    assert len(t2) == 70 and sum(t2.values()) == 31
    assert t2[89] and not t2[95] and t2[316] and t2[317]
    assert "2028-07-01" in coverage.TIER2_FAILED


def test_the_live_hash_reads_d152s_scope() -> None:
    cfg = tier2_live.scoring_config()
    assert cfg.max_goals == 30 and len(tier2_live.config_hash(cfg)) == 16
    assert tier2_live.key("h", "netherlands_2", datetime(2027, 1, 4, tzinfo=UTC)).startswith(
        "serving/tier2_phase1a/h/netherlands_2/"
    )
    assert tier2_live.MODEL == "phase1a_tier2" and tier2_live.COMPONENT == "tier2"


def test_a_passed_division_waits_for_its_first_monday_refit() -> None:
    from adatta.api import coverage
    from adatta.api import schemas as sc

    ch = sc.OpsChampion(area="tier2", bundle="netherlands_2", model="phase1a_tier2_89",
                        champion_since=datetime(2026, 12, 23, tzinfo=UTC), refit_as_of=None,
                        refit_status=None, refit_age_days=None)  # fmt: skip
    c = coverage.Comp(1, "89", "Eerste Divisie", "Netherlands", "2", "senior", False)
    d = {"champs": {}, "c2": {}, "tier2": {89: True}, "waves": {89: ("netherlands_2", ch)}}
    b, got, text = coverage._serving(c, "C2 second tiers", d, {})
    assert b == "netherlands_2" and got is ch
    assert text == coverage.TIER2_WAITING.format(model="phase1a_tier2_89")
    assert "first Monday refit" in text


def test_a_trigger_as_of_is_skipped(capsys: pytest.CaptureFixture[str]) -> None:
    import sys

    argv = sys.argv
    sys.argv = ["tier2_live", "refit", "--as-of", "2026-12-21T13:00"]
    try:
        tier2_live.main()
    finally:
        sys.argv = argv
    assert "not a Monday" in capsys.readouterr().out
