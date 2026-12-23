"""Phase 6 wave D second half's serving (D120 (g)-(h)): only champion tiers are served, the
markets each holdout withheld are dropped, the ten retested bundles are refitted but not served,
the family comes last and outside the play-off trial, and the API describes its bundles.
Synthetic data except the configs and the verdict file."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from adatta.db import models
from adatta.db.models import Base
from adatta.eval import p6e
from adatta.model import p6e_live
from adatta.sim import p6e_serve


def _row(name: str, status: str, manifest: dict[str, object]) -> models.ModelRun:
    return models.ModelRun(
        model_name=name, component=p6e.COMPONENT, status=status, created_at=datetime.now(UTC),
        as_of=None, window="holdout", git_commit="x", config_hash="x", lockfile_hash="x",
        data_snapshot_hash="", seed=0, backtest_scores={}, manifest=manifest,
    )  # fmt: skip


def test_only_champion_tiers_are_served() -> None:
    s = Session(create_engine("sqlite://"))
    Base.metadata.create_all(s.get_bind())
    s.add_all([
        _row("phase1a_p6e_233", "champion", {"league_id": "233", "groups": [233]}),
        _row("phase1a_p6e_98", "rejected", {"league_id": "98", "groups": [98]}),
    ])  # fmt: skip
    s.flush()
    assert set(p6e_live.champions(s)) == {233}
    assert p6e_live.served_bundles(s, p6e.load_config()) == ["egypt"]


def test_the_retested_bundles_are_refitted_but_not_served(
        monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    conf = p6e.load_config()
    s: Any = None
    monkeypatch.setattr(p6e_live, "champions", lambda _s: {404: 1})
    assert p6e_live.served_bundles(s, conf) == ["san_marino"]
    assert p6e_live.refit_bundles(s, conf) == [
        "japan", "south_korea", "qatar", "australia", "thailand", "vietnam", "india", "lebanon",
        "ghana", "montenegro", "san_marino"]  # fmt: skip


def test_withheld_markets_follow_the_holdout() -> None:
    p6e_serve.withheld.cache_clear()
    w = p6e_serve.withheld()
    conf = p6e.load_config()
    assert set(w) == {lg for b in conf.bundles for lg in conf.targets_of(b)}
    assert w[290] == w[369] == frozenset({"OU", "BTTS"})  # Iran, Uzbekistan
    assert w[274] == frozenset({"OU"})  # Indonesia
    assert w[202] == w[288] == w[398] == frozenset({"BTTS"})  # Tunisia, South Africa, Bangladesh
    assert w[233] == w[404] == w[278] == frozenset()


def test_the_second_half_is_the_eighth_family_outside_the_playoff_trial() -> None:
    from adatta.sim import c2_serve as cs
    from adatta.sim import playoff_trial as pt

    fams = cs.families()
    fam = fams[7]
    assert fam.name == "p6e" and fam.label == p6e_serve.LABEL and "p6e" not in pt.TRIAL_FAMILIES
    assert fams[6].name == "p6d"
    fake = cs.Family(**{**fam.__dict__, "champions": lambda s: {233: 1, 404: 1}})
    _, bundle_of, _ = fake.served(None)  # type: ignore[arg-type]
    assert bundle_of == {233: "egypt", 404: "san_marino"}  # the second tiers are history


def test_the_api_describes_the_second_halfs_bundles() -> None:
    from adatta.api import c2 as api

    assert api.tiers("egypt", "p6e") == api.tiers("japan", "p6e") == "top flight and second tier"
    assert api.tiers("australia", "p6e") == api.tiers("san_marino", "p6e") == "top flight"
    got = api.leagues()
    assert got[233] == "egypt" and got[404] == "san_marino" and got[188] == "australia"
    assert 887 not in got  # Egypt's second tier failed D152's holdout: history
    assert got[99] == "japan_2"  # J2 passed it (D152, 2026-12-23)


def test_the_live_hash_reads_the_second_halfs_scope() -> None:
    cfg = p6e_live.scoring_config("egypt")
    assert cfg.max_goals == 20 and len(p6e_live.config_hash(cfg)) == 16
    assert p6e_live.key("h", "egypt", datetime(2027, 2, 8, tzinfo=UTC)).startswith(
        "serving/p6e_phase1a/h/egypt/"
    )
    assert p6e_live.MODEL == "phase1a_p6e" and p6e_live.COMPONENT == "p6e"
