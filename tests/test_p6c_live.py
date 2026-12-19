"""Phase 6 wave C serving (D120 (g)-(h)): a champion tier serves every group of the tier, the
markets its holdout withheld are dropped for all of them, the family is outside the play-off
trial, and the API describes its bundles. Synthetic data only."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from adatta.db import models
from adatta.db.models import Base
from adatta.eval import p6c
from adatta.model import p6c_live
from adatta.sim import p6c_serve


def _row(name: str, status: str, manifest: dict[str, object]) -> models.ModelRun:
    return models.ModelRun(
        model_name=name, component=p6c.COMPONENT, status=status, created_at=datetime.now(UTC),
        as_of=None, window="holdout", git_commit="x", config_hash="x", lockfile_hash="x",
        data_snapshot_hash="", seed=0, backtest_scores={}, manifest=manifest,
    )  # fmt: skip


def test_a_champion_tier_serves_all_its_groups() -> None:
    s = Session(create_engine("sqlite://"))
    Base.metadata.create_all(s.get_bind())
    s.add_all([
        _row("phase1a_p6c_138", "champion", {"league_id": "138", "groups": [138, 942, 943]}),
        _row("phase1a_p6c_80", "rejected", {"league_id": "80", "groups": [80]}),
    ])  # fmt: skip
    s.flush()
    champs = p6c_live.champions(s)
    assert set(champs) == {138, 942, 943}
    assert p6c_live.served_bundles(s, p6c.load_config()) == ["italy_3"]


def test_withheld_markets_cover_every_group_of_a_tier() -> None:
    p6c_serve.withheld.cache_clear()
    w = p6c_serve.withheld()
    conf = p6c.load_config()
    assert set(w) == {lg for b in conf.bundles for lg in conf.targets_of(b)}
    assert w[138] == w[942] == w[943] == frozenset()  # Serie C: both goals markets served
    assert w[63] == {"OU", "BTTS"}  # National, rejected anyway


def test_wave_c_is_a_family_outside_the_playoff_trial() -> None:
    from adatta.sim import c2_serve as cs
    from adatta.sim import playoff_trial as pt

    fams = cs.families()
    fam = fams[-1]
    assert fam.name == "p6c" and fam.label == p6c_serve.LABEL and "p6c" not in pt.TRIAL_FAMILIES
    fake = cs.Family(**{**fam.__dict__, "champions": lambda s: {138: 1, 942: 1, 943: 1}})
    _, bundle_of, _ = fake.served(None)  # type: ignore[arg-type]
    assert bundle_of == {138: "italy_3", 942: "italy_3", 943: "italy_3"}  # Serie B is history


def test_the_api_describes_wave_cs_bundles() -> None:
    from adatta.api import c2 as api

    assert api.tiers("italy_3", "p6c") == "third tier and second tier"
    got = api.leagues()
    assert got[942] == "italy_3" and got[80] == "germany_3"
    assert 136 not in got  # Serie B is history here, served in its own bundle


def test_the_live_hash_reads_wave_cs_scope() -> None:
    cfg = p6c_live.scoring_config("italy_3")
    assert cfg.max_goals == 20 and len(p6c_live.config_hash(cfg)) == 16
    assert p6c_live.key("h", "italy_3", datetime(2026, 12, 28, tzinfo=UTC)).startswith(
        "serving/p6c_phase1a/h/italy_3/"
    )
