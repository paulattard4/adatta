"""D133: the lineup model J served at T-60m and close (docs/PHASE3_TASKS.md P3-j "Serving J
now"); T-24h stays P's until its own date, so O8 and O17 read P throughout their windows."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import select
from test_backtest import LEAGUES
from test_serve import AS_OF, PROD, K, World, fit_data, lively_draws

from adatta.api import views
from adatta.db import models
from adatta.sim import lineup_j_shadow as ljs
from adatta.sim import serve

SINCE = K - timedelta(days=3)


class JWorld(World):
    """test_serve's world with a J refit (P's draws and lineup coefficients) and J served at
    T-60m and close from SINCE."""

    def __init__(self, tmp_path: Path, inputs: bool = True) -> None:
        super().__init__(tmp_path)
        self.inputs = inputs
        self.j_run = self.j_refit(AS_OF)

    def j_refit(self, as_of: datetime) -> models.ModelRun:
        p = self.s.get(models.ModelRun, self.refit(as_of, bundle="england"))
        assert p is not None
        draws, fd, meta = serve.decode_refit(self.store.get(p.trace_path or ""))
        draws[serve.BETA] = np.random.default_rng(5).normal(0.1, 0.02, (2, draws["rho"].shape[1]))
        key = f"serving/lineup_j/{as_of:%Y%m%d}.npz"
        self.store.put(key, serve.encode_refit(draws, fd, meta))
        r = models.ModelRun(model_name=ljs.MODEL_NAME, component=ljs.COMPONENT, status="ok",
                            created_at=as_of, as_of=as_of, window=ljs.WINDOW, git_commit="x",
                            config_hash="j", lockfile_hash="x", data_snapshot_hash="d", seed=1,
                            trace_path=key, manifest={"bundle": "england"})  # fmt: skip
        self.s.add(r)
        self.s.flush()
        return r

    def lineup_inputs(self, session: Any, store: Any, fixtures: list[serve.Fixture],
                      now: datetime) -> tuple[dict[int, serve.LineupInput], list[str]]:  # fmt: skip
        if not self.inputs:
            return {}, ["lineup J serving: no signal basis; served by P"]
        return {f.match_id: serve.LineupInput(self.j_run, [1.5, -0.5], [-1.0, 0.0],
                                              {"projected_home": False, "projected_away": True})
                for f in fixtures}, []  # fmt: skip

    def tick(self, now: datetime) -> serve.ProjectReport:
        lineup = serve.LineupServing({"T-60m": SINCE, "close": SINCE}, ljs.MODEL_NAME,
                                     self.lineup_inputs)  # fmt: skip
        rep = serve.run_projection(self.s, self.store, {"england": LEAGUES}, PROD, 10,
                                   {"git_commit": "abc", "lockfile_hash": "l", "seed": 1},
                                   now=now, lineup=lineup)  # fmt: skip
        self.s.commit()
        return rep

    def served(self, match_id: int) -> dict[str, tuple[dict[str, Any], float]]:
        MP, PR = models.MarketProjection, models.ProjectionRun
        out = {}
        for ms, cv, p in self.s.execute(
            select(MP.milestone, PR.component_versions, MP.probability)
            .join(PR, PR.projection_run_id == MP.projection_run_id)
            .where(MP.match_id == match_id, MP.market_type == "1X2", MP.selection == "home")
        ):  # fmt: skip
            out[ms] = (cv["england"], p)
        return out


def run_through(w: JWorld, kickoff: datetime) -> None:
    for now in (kickoff - timedelta(days=10), kickoff - timedelta(hours=21),
                kickoff - timedelta(minutes=45), kickoff - timedelta(minutes=5)):  # fmt: skip
        w.tick(now)


def test_j_serves_t60m_and_close_and_p_the_rest(tmp_path: Path) -> None:
    w = JWorld(tmp_path)
    m = w.fixture(K)
    run_through(w, K)
    got = w.served(m)
    assert sorted(got) == ["T-24h", "T-60m", "close", "initial"]
    for ms in ("T-60m", "close"):
        cv, _ = got[ms]
        assert cv["model"] == ljs.MODEL_NAME and cv["model_run_id"] == w.j_run.model_run_id
        assert cv[serve.LINEUP_KEY][str(m)]["x_home"] == [1.5, -0.5]
    for ms in ("initial", "T-24h"):  # O8 and O17 read P's T-24h
        cv, _ = got[ms]
        assert cv["model"] == PROD and serve.LINEUP_KEY not in cv
    assert got["T-60m"][1] != got["T-24h"][1]  # the lineup moved it


def test_before_its_date_p_serves_every_milestone(tmp_path: Path) -> None:
    w = JWorld(tmp_path)
    early = SINCE - timedelta(days=1)
    m = w.fixture(early)
    run_through(w, early)
    assert all(cv["model"] == PROD for cv, _ in w.served(m).values())


def test_without_j_inputs_p_serves_with_a_note(tmp_path: Path) -> None:
    w = JWorld(tmp_path, inputs=False)
    m = w.fixture(K)
    w.tick(K - timedelta(days=10))
    rep = w.tick(K - timedelta(minutes=45))
    assert w.served(m)["T-60m"][0]["model"] == PROD
    assert any("served by P" in p for p in rep.problems)


def test_a_newer_p_refit_never_replaces_js_forecast(tmp_path: Path) -> None:
    w = JWorld(tmp_path)
    m = w.fixture(K)
    run_through(w, K)
    w.refit(K - timedelta(minutes=10))  # a results-triggered P refit just before kickoff
    w.tick(K - timedelta(minutes=2))
    assert not [ms for ms in w.served(m) if ms.startswith(serve.REFIT_PREFIX)]


def test_the_match_page_recomputes_js_served_forecast() -> None:
    """views.recompute with the recorded offsets gives the served matrix exactly (§11.2),
    and the decomposition shows the lineup term."""
    _, fd = fit_data()
    d = lively_draws(fd)
    d.pop("sigma_walk", None)
    d[serve.BETA] = np.random.default_rng(2).normal(0.1, 0.02, (2, d["rho"].shape[1]))
    h, a, lg = int(fd.team_ids[0]), int(fd.team_ids[1]), int(fd.leagues[0])
    when = fd.start + timedelta(weeks=int(fd.n_steps))
    cv = {serve.LINEUP_KEY: {"7": {"x_home": [1.0, 2.0], "x_away": [0.5, -1.0]}}}
    off = serve.lineup_offset(cv, 7, d)
    assert off is not None and serve.lineup_offset(cv, 8, d) is None
    fx = serve.Fixture(7, when, lg, h, a)
    want = serve.fixture_matrices(d, fd, [fx], 10,
                                  extra_offset=(off[0][None, :], off[1][None, :]))[0]  # fmt: skip
    rc = views.recompute(serve.Refit("england", when, 1, "c", "t", d, fd), fx, ("H", "A"), 10,
                         off)  # fmt: skip
    assert np.allclose(rc.draws, want, atol=1e-14)
    home, _ = rc.decomposition
    assert home.terms[-1].term == "lineup"
    assert np.isclose(home.terms[-1].mean, float(off[0].mean()))


def test_lineup_certainty_reads_modelled_for_js_forecast() -> None:
    assert views.lineup_component(None).status == "not_modelled"
    both = views.lineup_component({"projected_home": False, "projected_away": False})
    assert both.status == "ok" and both.value == "modelled · announced XIs"
    one = views.lineup_component({"projected_home": False, "projected_away": True})
    assert one.status == "limited" and one.value == "modelled · away XI projected"


def test_the_serving_dates_are_the_first_monday_after_the_build_and_no_t24h() -> None:
    dates = ljs.serving_dates()
    monday = datetime(2026, 12, 21, tzinfo=UTC)
    assert dates == {"T-60m": monday, "close": monday} and monday.weekday() == 0
