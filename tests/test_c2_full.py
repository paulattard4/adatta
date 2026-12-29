"""D170 / C2 step 5 (d): serving the full model on a C2 top flight that passed O3's read.

The serving check's comparison reproduces the backtest to 1e-9 and catches a difference;
only a passed, checked bundle with a passing refit is active; its forecasts carry intervals
and the D170 labels; a fixture last forecast by the baseline gets a fresh one at once; and
the baseline path then skips the league."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from test_serve import fit_data, lively_draws

from adatta.adapters.storage import LocalStore
from adatta.db import models
from adatta.db.models import Base
from adatta.eval import c2_fresh
from adatta.model import backtest as bt
from adatta.model import c2_full_live as fl
from adatta.model import c2_live
from adatta.model import dixon_coles as dc
from adatta.model import team_strength as ts
from adatta.sim import c2_full_serve as fs
from adatta.sim import c2_serve, market_status, serve

AS_OF = datetime(2027, 1, 4, tzinfo=UTC)  # a Monday
K = AS_OF + timedelta(days=5, hours=17)
MANIFEST = {"git_commit": "abc", "lockfile_hash": "l", "seed": 1}


def _stored(draws: bt.Draws, fd: ts.FitData, targets: pl.DataFrame) -> pl.DataFrame:
    rows = bt.score_targets(draws, fd, targets, 15)
    return pl.DataFrame([{"match_id": int(m), **r} for m, r in
                         zip(targets["match_id"], rows, strict=True)])  # fmt: skip


def test_the_check_reproduces_the_backtest_and_catches_a_difference() -> None:
    df, fd = fit_data()
    draws = lively_draws(fd)
    targets = df.filter(pl.col("kickoff") > datetime(2019, 1, 7, tzinfo=UTC)).head(12)
    stored = _stored(draws, fd, targets)
    got = fl.compare(draws, fd, targets, stored, 15)
    assert got["max_abs_diff"] < 1e-12
    assert got["coherence_max"] < 1e-12
    assert got["tail_max"] < 1e-3
    worse = stored.with_columns(pl.col("p_draw") + 1e-8)
    assert fl.compare(draws, fd, targets, worse, 15)["max_abs_diff"] > fl.TOL


def test_the_tail_is_that_of_the_dixon_coles_grid() -> None:
    for lam, mu_, rho in ((1.4, 1.1, -0.1), (3.2, 2.7, 0.05), (0.6, 0.4, -0.15)):
        _, want = dc.score_matrix(lam, mu_, rho, 6)
        got = fl.tails(np.array([lam]), np.array([mu_]), 6)
        assert abs(got - want) < 1e-12
    assert fl.tails(np.array([1.5]), np.array([1.2]), 20) < 1e-9


def test_labels() -> None:
    f = market_status.full_model
    assert f("1X2", None) == f("OU", 2.5) == f("OU", 3.5) == f("BTTS", None) == "checked"
    assert f("AH", -0.5) == f("HT1X2", None) == f("TG", None) == "not_checked"


# --------------------------------------------------------------------------- database


class World:
    """Turkey's bundle (203, 204), a few teams, the read's verdict and a stored refit."""

    def __init__(self, tmp_path: Path) -> None:
        self.engine = create_engine("sqlite://")
        Base.metadata.create_all(self.engine)
        self.store = LocalStore(tmp_path / "store")
        self.s = s = Session(self.engine)
        s.add(models.Source(source_id="api_football"))
        self.season: dict[int, int] = {}
        for lg in (203, 204):
            c = models.Competition(source_id="api_football", source_ref=str(lg), name=f"L{lg}",
                                   country="Turkey", tier="1")  # fmt: skip
            s.add(c)
            s.flush()
            se = models.Season(competition_id=c.competition_id, year=2026)
            s.add(se)
            s.flush()
            self.season[lg] = se.season_id
        for t in range(1, 7):
            s.add(models.Team(team_id=t, source_id="api_football", source_ref=str(t), name=f"T{t}"))
        s.flush()
        self.n = 0

    def verdict(self, passed: list[int]) -> None:
        body = {"run_id": "r1", "final_by": "2026-12-29T00:00:00+00:00", "passed": passed,
                "leagues": {str(lg): {"redone": 0} for lg in passed}}  # fmt: skip
        self.store.put(f"{c2_fresh.LEDGER}/look1/verdict.json", json.dumps(body).encode())

    def checked(self, ok: bool = True) -> None:
        self.store.put(fl.check_key("turkey"), json.dumps({"passed": ok}).encode())

    def fixture(self, kickoff: datetime, home: int = 1, away: int = 2) -> int:
        self.n += 1
        m = models.Match(source_id="api_football", source_ref=str(1000 + self.n),
                         season_id=self.season[203], home_team_id=home, away_team_id=away,
                         kickoff_time=kickoff, status="NS",
                         round="Regular Season - 18")  # fmt: skip
        self.s.add(m)
        self.s.flush()
        return m.match_id

    def refit(self, as_of: datetime, status: str = "ok") -> int:
        idx = np.array([0, 1, 2, 3, 4, 5])
        fd = ts.FitData(
            home=idx[[0, 2, 4, 1, 3, 5]], away=idx[[1, 3, 5, 0, 2, 4]],
            league=np.array([0, 0, 0, 1, 1, 1]), step=np.array([0, 0, 0, 1, 1, 1]),
            hg=np.zeros(6, np.int64), ag=np.zeros(6, np.int64), season_start=np.zeros(2, bool),
            team_ids=np.arange(1, 7), leagues=[203, 204], start=as_of - timedelta(days=7),
            n_steps=2,
        )  # fmt: skip
        key = serve.refit_key("h", "turkey", as_of)
        self.store.put(key, serve.encode_refit(lively_draws(fd), fd, {"bundle": "turkey"}))
        r = models.ModelRun(model_name="phase1b_strength_open_xg", component=fl.COMPONENT,
                            status=status, created_at=as_of, as_of=as_of, window="live",
                            git_commit="x", config_hash="h", lockfile_hash="x",
                            data_snapshot_hash="d", seed=1, trace_path=key,
                            manifest={"bundle": "turkey"})  # fmt: skip
        self.s.add(r)
        self.s.flush()
        return r.model_run_id

    def rows(self, match_id: int) -> list[models.MarketProjection]:
        MP = models.MarketProjection
        return list(self.s.scalars(select(MP).where(MP.match_id == match_id)))


def test_only_a_passed_checked_bundle_with_a_passing_refit_is_active(tmp_path: Path) -> None:
    w = World(tmp_path)
    now = AS_OF + timedelta(hours=14)
    w.refit(AS_OF)
    assert fs.active(w.s, w.store, now) == {}  # no verdict
    w.verdict([203])
    assert fl.bundles(w.store) == {"turkey": 203}
    assert fs.active(w.s, w.store, now) == {}  # no serving check
    w.checked(False)
    assert fs.active(w.s, w.store, now) == {}  # a failed check
    w2 = World(tmp_path / "b")
    w2.verdict([203])
    w2.checked()
    w2.refit(AS_OF, status="failed")
    assert fs.active(w2.s, w2.store, now) == {}  # no passing refit
    assert fs.active(w2.s, w2.store, AS_OF - timedelta(days=1)) == {}  # nothing before as_of
    w2.refit(AS_OF)
    assert set(fs.active(w2.s, w2.store, now)) == {203}


def test_full_model_forecasts_carry_intervals_and_labels(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.verdict([203])
    w.checked()
    run_id = w.refit(AS_OF)
    m = w.fixture(K)
    rep = fs.run_projection(w.s, w.store, MANIFEST, now=AS_OF + timedelta(hours=14))
    w.s.commit()
    assert rep.written == {"initial": 1}
    rows = w.rows(m)
    assert all(r.interval_lo is not None and r.interval_hi is not None
               and r.interval_lo <= r.probability <= r.interval_hi for r in rows)  # fmt: skip
    by = {(r.market_type, r.line, r.selection): r for r in rows}
    assert by[("1X2", None, "home")].status == "checked"
    assert by[("BTTS", None, "yes")].status == "checked"
    assert by[("AH", -0.5, "home")].status == "not_checked"
    assert any(r.market_type == "HT1X2" for r in rows)  # half markets at the pooled share
    pr = w.s.get(models.ProjectionRun, rows[0].projection_run_id)
    assert pr is not None
    cv = pr.component_versions["turkey"]
    assert cv["model_run_id"] == run_id and cv[fs.KEY]["decision"] == "D170"
    assert cv[fs.KEY]["league"] == 203
    # idempotent: nothing more is due
    again = fs.run_projection(w.s, w.store, MANIFEST, now=AS_OF + timedelta(hours=15))
    assert again.written == {}


def test_a_baseline_forecast_is_replaced_at_once_and_the_baseline_skips_it(tmp_path: Path
                                                                          ) -> None:  # fmt: skip
    w = World(tmp_path)
    m = w.fixture(AS_OF + timedelta(days=12))  # beyond T-7d: only a refit forecast is due
    fresh = w.fixture(AS_OF + timedelta(days=13), home=3, away=4)  # no forecast yet
    # the baseline's opening forecast, from Phase 1a's refit of the same Monday
    pr = models.ProjectionRun(generated_at=AS_OF, as_of=AS_OF, git_commit="x", lockfile_hash="l",
                              config_hash="c", component_versions={"turkey": {
                                  "model_run_id": 1, "as_of": AS_OF.isoformat()}},
                              training_snapshot_hash="t", source_snapshot_ids={},
                              override_set_hash=serve.NO_OVERRIDES, seed=0)  # fmt: skip
    w.s.add(pr)
    w.s.flush()
    w.s.add(models.MarketProjection(projection_run_id=pr.projection_run_id, match_id=m,
                                    milestone="initial", market_type="1X2", selection="home",
                                    probability=0.4, status="checked"))  # fmt: skip
    w.s.add(models.ModelRun(model_name=c2_live.champion_name(203), component=c2_live.COMPONENT,
                            status="champion", created_at=AS_OF, window="holdout",
                            git_commit="x", config_hash="x", lockfile_hash="x",
                            data_snapshot_hash="x", seed=0,
                            manifest={"league_id": 203, "bundle": "turkey"}))  # fmt: skip
    w.s.flush()
    now = AS_OF + timedelta(hours=14)
    base = c2_serve.run_projection(w.s, w.store, MANIFEST, now=now)
    assert base.no_refit == 1  # `fresh`, on the baseline path, waits for its Phase 1a refit
    w.verdict([203])
    w.checked()
    w.refit(AS_OF)
    rep = fs.run_projection(w.s, w.store, MANIFEST, now=now)
    w.s.commit()
    assert rep.written == {serve.refit_label(AS_OF): 1, "initial": 1}
    assert {r.milestone for r in w.rows(m)} == {"initial", serve.refit_label(AS_OF)}
    assert {r.milestone for r in w.rows(fresh)} == {"initial"}
    base = c2_serve.run_projection(w.s, w.store, MANIFEST, now=now)
    assert base.no_refit == 0 and base.written == {}  # the baseline path skips Turkey now
