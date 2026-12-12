"""D125 live (register O28, config/c2_laplace_gate.yml): the gate file matches the dev check,
the draws pair only with the served refit they repeat, and the T-24h pairs are written once,
inside the window, with 1X2 kept and the served refit's own point matrix. Synthetic data only."""

from __future__ import annotations

import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from test_c2 import C2L, c2_matches, config

from adatta.adapters.storage import LocalStore
from adatta.db import models
from adatta.db.models import Base
from adatta.eval import c2_laplace, harness
from adatta.model import c2_laplace_live as cl
from adatta.model import c2_live, laplace
from adatta.sim import c2_laplace_shadow as cls
from adatta.sim import c2_serve, serve

# ------------------------------------------------------------------------------- the gate


def test_the_gate_file_matches_the_dev_check() -> None:
    g = cl.gate()
    assert g["register"] == "O28" and g["milestone"] == cls.MILESTONE == "T-24h"
    assert cl.opens() == datetime(2027, 6, 21, tzinfo=UTC) and cl.opens().weekday() == 0
    assert cl.opens() > datetime(2027, 6, 15, tzinfo=UTC)  # after D110's second look
    assert cl.closes() == datetime(2028, 1, 1, tzinfo=UTC)
    assert datetime.fromisoformat(g["read_on"]).replace(tzinfo=UTC) > cl.closes()
    assert g["interval"] == c2_laplace.INTERVAL and g["max_rel_hi"] == c2_laplace.MAX_REL_HI
    assert g["x12_tol"] == c2_laplace.X12_TOL and g["max_league_rel"] == c2_laplace.MAX_LEAGUE_REL
    assert tuple(g["league_metrics"]) == c2_laplace.LEAGUE_METRICS
    assert g["scale"] == laplace.SCALE and g["draws"] == laplace.DRAWS
    c2_gate = yaml.safe_load(Path("config/c2_gate.yml").read_text())["c2_gate"]
    assert g["top_flights"] == c2_gate["top_flights"]
    level = yaml.safe_load(Path("config/goal_level_gate.yml").read_text())["goal_level_gate"]
    want = {"group": "eight", **level["groups"]["eight"]}
    assert g["level_if_o17_passed"] == want
    assert set(cl.eight()) == {"portugal", "netherlands", "belgium", "austria", "scotland",
                               "turkey", "czechia", "denmark"}  # fmt: skip


# ---------------------------------------------------------------------------- the world


def week(n: int = 10) -> tuple[pl.DataFrame, harness.EvalConfig, datetime]:
    df, cfg = c2_matches(), config().model_copy(update={"max_goals": 12})
    return df, cfg, harness.refit_plan(df, cfg, [2019], 7)[n][0]


class World:
    def __init__(self, tmp_path: Path) -> None:
        self.engine = create_engine("sqlite://")
        Base.metadata.create_all(self.engine)
        self.s = Session(self.engine)
        self.store = LocalStore(tmp_path / "store")
        self.df, self.cfg, self.as_of = week()

    def served(self, as_of: datetime | None = None, bundle: str = "portugal",
               status: str = "ok", df: pl.DataFrame | None = None) -> models.ModelRun:  # fmt: skip
        as_of = as_of or self.as_of
        fit = c2_live.fit_as_of(df if df is not None else self.df, C2L, self.cfg, self.as_of,
                                bundle)  # fmt: skip
        k = f"serving/c2_phase1a/x/{bundle}/{harness.stamp(as_of)}.npz"
        self.store.put(k, c2_live.encode(fit, {}))
        r = models.ModelRun(
            model_name=c2_live.MODEL, component=c2_live.COMPONENT, status=status,
            created_at=as_of, as_of=as_of, window=c2_live.WINDOW, git_commit="x",
            config_hash=c2_live.config_hash(self.cfg), lockfile_hash="",
            data_snapshot_hash=fit.training_hash, seed=0, trace_path=k,
            manifest={"bundle": bundle, "leagues": C2L},
        )  # fmt: skip
        self.s.add(r)
        self.s.flush()
        return r


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path)


# ---------------------------------------------------------------------------- the draws


def test_draws_repeat_the_served_refit_and_round_trip(world: World) -> None:
    w = world
    served = w.served()
    row = cl.draws(w.s, w.store, w.cfg, served, w.df)
    assert row.status == "ok" and row.manifest["served_run"] == served.model_run_id
    assert cl.recorded(w.s, served.model_run_id, cl.config_hash(w.cfg)) is row
    assert cl.draws(w.s, w.store, w.cfg, served, w.df) is row  # recorded once
    lap = cl.load(w.store, row, served)
    want = laplace.laplace(w.df, C2L, w.cfg, w.as_of, "portugal")
    assert np.array_equal(lap.xs, want.xs)
    h, a = (int(t) for t in lap.fit.team_ids[:2])
    np.testing.assert_allclose(lap.matrix(h, a, C2L[0], 12), want.matrix(h, a, C2L[0], 12))


def test_draws_beside_another_fit_are_failed_and_never_stored(world: World) -> None:
    w = world
    other = w.df.with_columns(hg=pl.col("hg") + (pl.col("match_id") % 2))  # different scores
    served = w.served(df=other)
    row = cl.draws(w.s, w.store, w.cfg, served, w.df)
    assert row.status == "failed" and row.trace_path is None
    assert row.manifest["gate_failures"] == ["the repeated refit differs from the served one"]


def test_draws_are_due_for_the_eights_passing_refits_in_the_window(
    world: World, monkeypatch: Any
) -> None:
    w = world
    monkeypatch.setattr(cl, "opens", lambda: w.as_of)
    monkeypatch.setattr(cl, "closes", lambda: w.as_of + timedelta(days=30))
    monkeypatch.setattr(c2_live, "config_hash", lambda cfg: "h")
    early = w.served(w.as_of - timedelta(days=14))
    lead = w.served(w.as_of - timedelta(days=7))
    w.served(w.as_of, status="failed")
    w.served(w.as_of, bundle="not_eight")
    late = w.served(w.as_of + timedelta(days=30))
    for r in (early, lead, late):
        r.config_hash = "h"
    w.s.flush()
    now = w.as_of + timedelta(days=60)
    assert [r.model_run_id for r in cl.due(w.s, w.cfg, now)] == [lead.model_run_id]


# --------------------------------------------------------------------------- the pairs


def fixture(w: World, kickoff: datetime, league: int = C2L[0]) -> serve.Fixture:
    t = [int(x) for x in c2_live.fit_as_of(w.df, C2L, w.cfg, w.as_of).team_ids[:2]]
    return serve.Fixture(1, kickoff, league, t[0], t[1], 2027)


def patched(w: World, monkeypatch: Any, fx: list[serve.Fixture], served: models.ModelRun | None,
            kickoff: datetime) -> None:  # fmt: skip
    m = models.Match(
        match_id=1,
        source_id="api_football",
        source_ref="1",
        season_id=1,
        home_team_id=1,
        away_team_id=2,
        kickoff_time=kickoff,
        status="NS",
    )
    w.s.add(m)
    w.s.flush()
    monkeypatch.setattr(c2_serve, "upcoming", lambda s, lgs, now, conf: (fx, []))
    runs = {} if served is None else {"portugal": served}
    monkeypatch.setattr(c2_serve, "latest", lambda s, now: (runs, []))
    monkeypatch.setattr(cl, "opens", lambda: kickoff - timedelta(days=3))
    monkeypatch.setattr(cl, "closes", lambda: kickoff + timedelta(days=3))
    monkeypatch.setattr(c2_live, "scoring_config", lambda: w.cfg)


def test_a_pair_is_written_once_inside_the_t24h_window(world: World, monkeypatch: Any) -> None:
    w = world
    kickoff = w.as_of + timedelta(days=2)
    served = w.served()
    lap_row = cl.draws(w.s, w.store, w.cfg, served, w.df)
    fx = fixture(w, kickoff)
    patched(w, monkeypatch, [fx], served, kickoff)
    conf = object()
    assert cls.run(w.s, w.store, kickoff - timedelta(hours=30), conf).written == {}  # type: ignore[arg-type]
    rep = cls.run(w.s, w.store, kickoff - timedelta(hours=22), conf)  # type: ignore[arg-type]
    assert rep.written == {"T-24h": 1} and rep.no_pair == 0
    S = models.C2LaplaceShadow
    got = {r.arm: r for r in w.s.scalars(select(S))}
    assert {a: r.model_run_id for a, r in got.items()} == {
        "laplace": lap_row.model_run_id,
        "point": served.model_run_id,
    }
    point, _ = c2_live.load(w.store, served).matrix(fx.home, fx.away, fx.league_id, 12)
    np.testing.assert_allclose(got["point"].matrix, point.ravel())
    for k in ("p_home", "p_draw", "p_away"):  # 1X2 kept
        assert abs(getattr(got["laplace"], k) - getattr(got["point"], k)) < 1e-12
    assert got["laplace"].p_over25 != pytest.approx(got["point"].p_over25, abs=1e-6)
    assert got["laplace"].warm == got["point"].warm
    again = cls.run(w.s, w.store, kickoff - timedelta(hours=21), conf)  # type: ignore[arg-type]
    assert again.written == {}  # once


def test_no_pair_without_passing_draws_or_outside_the_window(
    world: World, monkeypatch: Any
) -> None:
    w = world
    kickoff = w.as_of + timedelta(days=2)
    served = w.served()
    fx = fixture(w, kickoff)
    patched(w, monkeypatch, [fx], served, kickoff)
    now = kickoff - timedelta(hours=22)
    conf: Any = object()
    assert cls.run(w.s, w.store, now, conf).no_pair == 1  # no draws yet
    monkeypatch.setattr(cl, "closes", lambda: kickoff)  # the fixture kicks off at the close
    cl.draws(w.s, w.store, w.cfg, served, w.df)
    assert cls.run(w.s, w.store, now, conf).written == {}
    assert w.s.scalars(select(models.C2LaplaceShadow)).first() is None


def test_the_shadow_runs_without_the_model_group() -> None:
    code = (
        "import sys\n"
        "from adatta.sim import c2_laplace_shadow\n"
        "bad = [m for m in ('pymc', 'pytensor', 'jax', 'numpyro', 'arviz') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).parents[1])


def test_the_api_never_reads_the_laplace_shadow() -> None:
    root = Path(__file__).resolve().parents[1] / "adatta" / "api"
    for f in root.rglob("*.py"):
        src = f.read_text()
        assert "c2_laplace" not in src and "C2LaplaceShadow" not in src, f
