"""D115 live (register O18, config/national_regulars_gate.yml): the gate file matches the dev
check, the regulars refits pair only with a passing served refit on the same data, the national
appearances stay current, and the lineups-known pairs are written once, from the same as-of
time, with x from the announced XIs against each side's own history. Synthetic data only."""

from __future__ import annotations

import io
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from sqlalchemy import select
from test_national_serve import KICK, MONDAY, World, fake_post

from adatta.db import models
from adatta.features import appearances as ap
from adatta.features import regulars as rg
from adatta.model import national as nt
from adatta.model import national_live as nl
from adatta.model import national_regulars as nr
from adatta.model import national_regulars_live as rl
from adatta.sim import national_regulars_shadow as nrs
from adatta.sim import national_serve as ns

HISTORY = 7  # competitive matches each of sides 1 and 2 played before (P needs 3, x 3 more)


# ------------------------------------------------------------------------------- the gate


def test_the_gate_file_matches_the_dev_check() -> None:
    g = rl.gate()
    assert g["register"] == "O18" and g["horizon"] == nrs.HORIZON == "lk"
    assert timedelta(minutes=g["last_call_minutes"]) == nrs.LAST_CALL
    assert rl.opens() == datetime(2027, 3, 1, tzinfo=UTC) and rl.opens().weekday() == 0
    assert g["level"] == 0.975
    assert g["route2_upper"] == nr.MARGIN and g["max_segment_rel"] == nr.SEGMENT_MAX
    assert g["min_segment"] == nt.MIN_SEGMENT and g["beta_sd"] == nt.BETA_SD
    looks = [(datetime.fromisoformat(x["kickoffs_before"]), datetime.fromisoformat(x["read_on"]))
             for x in g["looks"]]  # fmt: skip
    assert len(looks) == 2 and looks[0][1] < looks[1][0] and all(k < r for k, r in looks)


# ---------------------------------------------------------------------------- the world


def players(team: int) -> list[int]:
    return [team * 100 + i for i in range(20)]


def xi(team: int, rest: int = 0) -> list[int]:
    """The usual 11 with the last `rest` swapped for reserves."""
    p = players(team)
    return p[: 11 - rest] + p[11 : 11 + rest]


class RegWorld(World):
    def __init__(self, tmp_path: Path) -> None:
        super().__init__(tmp_path)
        for team in (1, 2, 3, 4):
            for pid in players(team):
                self.s.add(models.Player(player_id=pid, source_id="api_football",
                                         source_ref=str(pid), name=f"P{pid}"))  # fmt: skip
        self.s.flush()
        self.apps: list[dict[str, Any]] = []
        start = datetime(2026, 9, 1, 18, tzinfo=UTC)
        for i in range(HISTORY):
            k = start + timedelta(days=10 * i)
            for home, away in ((1, 3), (2, 4)):
                m = self.match(k, home, away, status="FT", score=(1, 0))
                self.played(m, home, xi(home, rest=i % 3))
                self.played(m, away, xi(away))
        self.write_apps()

    def played(self, m: int, team: int, starters: list[int]) -> None:
        self.apps += [{"match_id": m, "team_id": team, "player_id": p, "started": True}
                      for p in starters]  # fmt: skip

    def write_apps(self) -> None:
        buf = io.BytesIO()
        pl.DataFrame(self.apps).write_parquet(buf)
        self.store.put(ap.key("5", 2026), buf.getvalue())

    def announce(self, m: int, team: int, starters: list[int], at: datetime) -> None:
        self.s.add(models.LineupSnapshot(
            match_id=m, team_id=team, source_id="api_football", observed_at=at,
            starters=[{"player_ref": str(p)} for p in starters], substitutes=[]))  # fmt: skip
        self.s.flush()


def reg_post(seed: int = 5) -> dict[str, Any]:
    post = fake_post([1, 2, 3, 4], seed)
    post["beta"] = np.full(len(post["c"]), 0.5)
    return post


def add_regulars(w: World, as_of: datetime, served: int, status: str = "ok") -> int:
    buf = io.BytesIO()
    np.savez_compressed(buf, **reg_post())
    key = rl.refit_key(as_of)
    w.store.put(key, buf.getvalue())
    r = models.ModelRun(
        model_name=rl.model_name(), component=rl.COMPONENT, status=status, created_at=as_of,
        as_of=as_of, window=rl.WINDOW, git_commit="x", config_hash=rl.config_hash(),
        lockfile_hash="x", data_snapshot_hash="d", seed=nt.SEED, trace_path=key,
        manifest={"n_months": 150, "served_run": served},
    )  # fmt: skip
    w.s.add(r)
    w.s.flush()
    return r.model_run_id


@pytest.fixture
def world(tmp_path: Path) -> RegWorld:
    return RegWorld(tmp_path)


def shadow(w: World, now: datetime) -> nrs.Report:
    rep = nrs.run(w.s, w.store, now)
    w.s.commit()
    return rep


def rows(w: World, m: int) -> dict[str, models.NationalShadow]:
    S = models.NationalShadow
    return {r.arm: r for r in w.s.scalars(select(S).where(S.match_id == m))}


# --------------------------------------------------------------------------- the pairs


def test_a_pair_waits_for_both_xis_and_is_written_once(world: RegWorld) -> None:
    w = world
    m = w.match(KICK, 1, 2)
    served = w.refit(MONDAY)
    mine = add_regulars(w, MONDAY, served)
    w.announce(m, 1, xi(1, rest=5), KICK - timedelta(minutes=70))
    assert shadow(w, KICK - timedelta(minutes=65)).written == {}  # one XI, before the last call
    w.announce(m, 2, xi(2), KICK - timedelta(minutes=60))
    now = KICK - timedelta(minutes=55)
    assert shadow(w, now).written == {"lk": 1}
    got = rows(w, m)
    assert {a: r.model_run_id for a, r in got.items()} == {"regulars": mine, "served": served}
    assert all(r.challenger == "regulars" and r.horizon == "lk" for r in got.values())
    cov = got["regulars"].covariates
    assert cov["xi_home"] and cov["xi_away"] and cov["has_x"]
    assert cov["regulars_home"] <= 7 and cov["x_home"] < 0  # five regulars rested
    # x is the measure on the same rows: history and the announced XIs
    hist, _ = rg.side_rows(w.s, w.store, [1, 2], now)
    new = [rg.TeamMatch(m, t, KICK, True, frozenset(s)) for t, s in ((1, xi(1, 5)), (2, xi(2)))]
    want = rg.measure([*hist, *new]).filter(pl.col("match_id") == m)
    x = dict(want.select("team_id", "x").iter_rows())
    assert abs(cov["x"] - ((x[1] or 0.0) - (x[2] or 0.0))) < 1e-12
    fx = nl.upcoming(w.s, w.store, now, nrs.LOOKAHEAD).filter(pl.col("match_id") == m)
    r = fx.row(0, named=True)
    run = w.s.get(models.ModelRun, served)
    assert run is not None
    m_s = ns.matrix(nl.load(w.store, run), r, MONDAY, 150)
    m_r = ns.matrix(reg_post(), {**r, "x": cov["x"]}, MONDAY, 150)
    np.testing.assert_allclose(got["served"].matrix, m_s.ravel())
    np.testing.assert_allclose(got["regulars"].matrix, m_r.ravel())
    assert shadow(w, now + timedelta(minutes=15)).written == {}  # once


def test_the_last_call_writes_with_what_is_announced(world: RegWorld) -> None:
    w = world
    m = w.match(KICK, 1, 2)
    add_regulars(w, MONDAY, w.refit(MONDAY))
    assert shadow(w, KICK - timedelta(minutes=25)).written == {}
    assert shadow(w, KICK - timedelta(minutes=15)).written == {"lk": 1}  # no XI at all
    cov = rows(w, m)["regulars"].covariates
    assert not cov["xi_home"] and not cov["xi_away"] and not cov["has_x"] and cov["x"] == 0.0


def test_no_pair_without_a_passing_regulars_refit_of_the_same_served_one(world: RegWorld) -> None:
    w = world
    m = w.match(KICK, 1, 2)
    served = w.refit(MONDAY)
    now = KICK - timedelta(minutes=15)
    assert shadow(w, now).no_pair == 1
    add_regulars(w, MONDAY, served, status="failed")
    assert shadow(w, now).no_pair == 1
    add_regulars(w, MONDAY, served + 99)
    assert shadow(w, now).no_pair == 1 and rows(w, m) == {}


def test_kickoffs_before_the_window_opens_get_no_pair(world: RegWorld, monkeypatch: Any) -> None:
    monkeypatch.setattr(rl, "opens", lambda: KICK + timedelta(days=1))
    w = world
    w.match(KICK, 1, 2)
    add_regulars(w, MONDAY, w.refit(MONDAY))
    assert shadow(w, KICK - timedelta(minutes=15)).written == {}


def test_history_is_final_by_now_and_falls_back_to_announced_xis(world: RegWorld) -> None:
    w = world
    k = KICK - timedelta(days=3)
    late = w.match(k, 1, 4, status="FT", score=(0, 0))  # not rebuilt into appearances yet
    w.announce(late, 1, xi(1), k - timedelta(minutes=50))
    before, n0 = rg.side_rows(w.s, w.store, [1], k + timedelta(hours=1))  # not final yet
    assert late not in {r.match_id for r in before} and n0 == 0
    after, n1 = rg.side_rows(w.s, w.store, [1], KICK)
    assert n1 == 1 and late in {r.match_id for r in after}
    assert {r.team_id for r in after} == {1}
    w.announce(late, 4, xi(4), k + timedelta(minutes=5))  # seen after kickoff: never used
    _, n2 = rg.side_rows(w.s, w.store, [4], KICK)
    assert n2 == 0


def test_an_unregistered_starter_keeps_the_eleven(world: RegWorld) -> None:
    got = rg.announced_starters(world.s, [{"player_ref": str(p)} for p in [*xi(1)[:10], 999]])
    assert len(got) == 11 and -999 in got


def test_the_shadow_runs_without_the_model_group() -> None:
    code = (
        "import sys\n"
        "from adatta.sim import national_regulars_shadow\n"
        "bad = [m for m in ('pymc', 'pytensor', 'jax', 'numpyro', 'arviz') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).parents[1])


def test_the_api_never_reads_the_regulars_shadow() -> None:
    root = Path(__file__).resolve().parents[1] / "adatta" / "api"
    for f in root.rglob("*.py"):
        assert "national_regulars" not in f.read_text(), f


# ------------------------------------------------------------------- refits, appearances


def test_regulars_refits_follow_passing_served_refits_and_their_data(
    world: RegWorld, monkeypatch: Any
) -> None:
    w = world
    w.refit(rl.opens() - timedelta(days=14))  # before the lead: never due
    a = w.refit(MONDAY - timedelta(days=7))
    w.refit(MONDAY, status="failed")
    assert rl.due(w.s, MONDAY + timedelta(days=1)) == [MONDAY - timedelta(days=7)]
    with pytest.raises(SystemExit):
        rl.refit(w.s, w.store, MONDAY, now=MONDAY + timedelta(days=1))  # served failed
    seen: dict[str, Any] = {}

    def fake_fit(store: Any, tg: pl.DataFrame, t: datetime, fw: float, key: str = "",
                 **more: Any) -> tuple[dict[str, Any], dict[str, Any]]:  # fmt: skip
        seen.update(more=more, tg=tg, t=t)
        return reg_post(), {"failed": [], "n_train": 2, "n_teams": 4, "n_months": 150,
                            "train_max_kickoff": "x", "seconds": 1.0, "rhat": 1.0,
                            "divergences": 0}  # fmt: skip

    monkeypatch.setattr(nt, "cached_fit", fake_fit)
    as_of = MONDAY - timedelta(days=7)
    row = rl.refit(w.s, w.store, as_of, now=MONDAY)
    assert seen["more"] == {"beta_sd": nt.BETA_SD} and seen["t"] == as_of
    assert seen["tg"]["has_x"].sum() > 0  # the training matches carry x from the lineups
    assert row.status == "failed" and "data differ from the served refit" in row.manifest[
        "gate_failures"]  # fmt: skip
    assert row.manifest["served_run"] == a and rl.recorded(w.s, as_of) is row
    run = w.s.get(models.ModelRun, a)
    assert run is not None
    run.data_snapshot_hash = nl.training_hash(nt.training(rl.targets(w.s, w.store, as_of), as_of))
    w.s.delete(row)
    w.s.flush()
    assert rl.refit(w.s, w.store, as_of, now=MONDAY).status == "ok"


def test_recent_national_groups_are_rebuilt_whatever_their_season(world: RegWorld) -> None:
    w = world
    late = datetime(2026, 11, 20, tzinfo=UTC)
    assert rl.recent_groups(w.s, late) == [("5", 2026)]  # the last history match, 2026-10-31
    assert rl.recent_groups(w.s, datetime(2027, 2, 1, tzinfo=UTC)) == []
