"""Phase 6 wave D first half's serving (D120 (g)-(h)): a champion tier serves every id of the
tier, the markets its holdout withheld are dropped, the retested bundles are refitted but not
served, the family comes last and outside the play-off trial, and the API describes its bundles.
Synthetic data except the configs and the verdict file."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from adatta.db import models
from adatta.db.models import Base
from adatta.eval import p6d
from adatta.model import p6d_live
from adatta.sim import p6d_serve


def _row(name: str, status: str, manifest: dict[str, object]) -> models.ModelRun:
    return models.ModelRun(
        model_name=name, component=p6d.COMPONENT, status=status, created_at=datetime.now(UTC),
        as_of=None, window="holdout", git_commit="x", config_hash="x", lockfile_hash="x",
        data_snapshot_hash="", seed=0, backtest_scores={}, manifest=manifest,
    )  # fmt: skip


def test_a_champion_tier_serves_all_its_ids() -> None:
    s = Session(create_engine("sqlite://"))
    Base.metadata.create_all(s.get_bind())
    s.add_all([
        _row("phase1a_p6d_250", "champion", {"league_id": "250", "groups": [250, 252]}),
        _row("phase1a_p6d_71", "rejected", {"league_id": "71", "groups": [71]}),
    ])  # fmt: skip
    s.flush()
    assert set(p6d_live.champions(s)) == {250, 252}
    assert p6d_live.served_bundles(s, p6d.load_config()) == ["paraguay"]


def test_the_retested_bundles_are_refitted_but_not_served(
        monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    conf = p6d.load_config()
    s: Any = None
    monkeypatch.setattr(p6d_live, "champions", lambda _s: {262: 1})
    assert p6d_live.served_bundles(s, conf) == ["mexico"]
    assert p6d_live.refit_bundles(s, conf) == ["brazil", "mexico", "honduras", "panama"]


def test_withheld_markets_follow_the_holdout() -> None:
    p6d_serve.withheld.cache_clear()
    w = p6d_serve.withheld()
    conf = p6d.load_config()
    assert set(w) == {lg for b in conf.bundles for lg in conf.targets_of(b)}
    assert w[250] == w[252] == frozenset({"OU"})  # Paraguay, both ids
    assert w[339] == w[370] == frozenset({"OU", "BTTS"})  # Guatemala, El Salvador
    assert w[262] == w[322] == w[344] == frozenset({"BTTS"})  # Mexico, Jamaica, Bolivia
    assert w[239] == frozenset({"OU"}) and w[128] == w[1032] == w[253] == frozenset()


def test_wave_d_is_the_seventh_family_outside_the_playoff_trial() -> None:
    from adatta.sim import c2_serve as cs
    from adatta.sim import playoff_trial as pt

    fams = cs.families()
    fam = fams[6]
    assert fam.name == "p6d" and fam.label == p6d_serve.LABEL and "p6d" not in pt.TRIAL_FAMILIES
    fake = cs.Family(**{**fam.__dict__, "champions": lambda s: {128: 1, 1032: 1}})
    _, bundle_of, _ = fake.served(None)  # type: ignore[arg-type]
    assert bundle_of == {128: "argentina", 1032: "argentina"}  # Primera Nacional is history


def test_the_api_describes_wave_ds_bundles() -> None:
    from adatta.api import c2 as api

    assert api.tiers("mexico", "p6d") == "top flight and second tier"
    assert api.tiers("usa", "p6d") == api.tiers("panama", "p6d") == "top flight"
    got = api.leagues()
    assert got[1032] == "argentina" and got[252] == "paraguay" and got[253] == "usa"
    assert 72 not in got  # Serie B is history


def test_the_live_hash_reads_wave_ds_scope() -> None:
    cfg = p6d_live.scoring_config("mexico")
    assert cfg.max_goals == 20 and len(p6d_live.config_hash(cfg)) == 16
    assert p6d_live.key("h", "mexico", datetime(2027, 1, 25, tzinfo=UTC)).startswith(
        "serving/p6d_phase1a/h/mexico/"
    )
