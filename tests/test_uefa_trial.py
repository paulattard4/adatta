"""D111: trial forecasts of UEFA matches (docs/BEYOND_LEAGUES_PLAN.md "Trial European forecasts
on the dashboard"): the same model as O4's test, forecasts written before kickoff from past
fits only, a reason where there is none, and kept apart from everything that bets or scores.
Synthetic data only."""

from __future__ import annotations

import ast
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from adatta.adapters import normalize
from adatta.adapters.storage import LocalStore
from adatta.api import knockouts, settings, uefa, views
from adatta.db import models
from adatta.db.models import Base
from adatta.model import continental as ct
from adatta.model import continental_live as cl
from adatta.model import continental_v3 as v3
from adatta.sim import serve
from adatta.sim import uefa_trial as ut

NOW = datetime(2026, 12, 8, 9, tzinfo=UTC)
FIT = datetime(2026, 12, 7, tzinfo=UTC)
KICK = datetime(2026, 12, 9, 20, tzinfo=UTC)
D = 40  # draws
ENG, ENG2, FRA, TUR, SWISS = 1, 2, 3, 4, 5
CYP, CYP2 = 8, 9


def fake_post(seed: int = 1) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(ct.BUNDLE_ORDER)
    return {"c": rng.normal(0.1, 0.02, D), "h": rng.normal(0.2, 0.02, D),
            "Q": rng.normal(0, 0.2, (D, n)), "rho_u": rng.normal(-0.05, 0.02, (D, 4))}  # fmt: skip


def fake_v3(seed: int = 1) -> dict[str, Any]:
    """C1 v3's draws: offsets of ENG and FRA in 2024-2026 (no other club has played)."""
    rng = np.random.default_rng(seed + 100)
    return {**fake_post(seed), "sigma_u": np.full(D, 0.1), "phi_u": np.full(D, 0.8),
            "u": rng.normal([[[0.1], [-0.1]]], 0.05, (D, 2, 3)),
            "u_clubs": np.array([ENG, FRA], float), "u_first": np.array([2024.0])}  # fmt: skip


def fake_side(team: int) -> dict[str, Any]:
    rng = np.random.default_rng(team)
    return {"att": rng.normal(0.1, 0.1, D), "def": rng.normal(0.0, 0.1, D),
            "kappa": rng.uniform(0, 0.05, D)}  # fmt: skip


class FakeStrengths:
    """One current refit per bundle of the five worlds' clubs; `missing` has none."""

    missing: set[str] = set()
    as_of = FIT

    def __init__(self, session: Session, store: Any, now: datetime) -> None:
        pass

    def run(self, bundle: str) -> Any:
        if bundle in self.missing:
            return None
        return SimpleNamespace(model_run_id=70, as_of=self.as_of)

    def side(self, s: ut.Side) -> dict[str, Any]:
        return fake_side(s.team)


class World:
    def __init__(self, tmp_path: Path) -> None:
        self.engine = create_engine("sqlite://")
        Base.metadata.create_all(self.engine)
        self.store = LocalStore(tmp_path / "store")
        self.s = s = Session(self.engine)
        normalize.ensure_source(s)
        self.season: dict[str, int] = {}
        for ref, name in (("39", "Premier League"), ("61", "Ligue 1"), ("203", "Super Lig"),
                          ("318", "1. Division"), ("2", "UEFA Champions League")):  # fmt: skip
            c = normalize.ensure_competition(s, league_id=int(ref), name=name, country="X",
                                             level="senior", tier="1")  # fmt: skip
            self.season[ref] = normalize.ensure_season(s, c.competition_id, 2026).season_id
        for t in range(1, 10):
            s.add(models.Team(team_id=t, source_id=normalize.SOURCE_ID, source_ref=str(t),
                              name=f"Club {t}"))  # fmt: skip
        s.flush()
        self.n = 0
        self.match("39", ENG, ENG2, NOW - timedelta(days=60), status="FT")
        self.match("61", FRA, 6, NOW - timedelta(days=60), status="FT")
        self.match("203", TUR, 7, NOW - timedelta(days=60), status="FT")
        self.match("318", CYP, CYP2, NOW - timedelta(days=60), status="FT")  # D136's Cyprus

    def match(self, ref: str, home: int, away: int, kickoff: datetime = KICK,
              round_: str = "League Stage - 6", status: str = "NS") -> int:  # fmt: skip
        self.n += 1
        m = models.Match(season_id=self.season[ref], home_team_id=home, away_team_id=away,
                         kickoff_time=kickoff, status=status, round=round_,
                         source_id=normalize.SOURCE_ID, source_ref=f"m{self.n}")  # fmt: skip
        self.s.add(m)
        self.s.flush()
        return m.match_id

    def fit(self, as_of: datetime = FIT, status: str = "ok") -> models.ModelRun:
        key = cl.fit_key(as_of)
        self.store.put(key, cl.encode(fake_post()))
        run = models.ModelRun(model_name=cl.MODEL, component=cl.COMPONENT, status=status,
                              created_at=as_of, as_of=as_of, window=cl.WINDOW, git_commit="x",
                              config_hash=cl.config_hash(), lockfile_hash="x",
                              data_snapshot_hash="x", seed=1, trace_path=key,
                              manifest={"n_train": 1000})  # fmt: skip
        self.s.add(run)
        self.s.flush()
        return run

    def tick(self, now: datetime = NOW, strengths: Any = FakeStrengths) -> ut.Report:
        return ut.run_projection(self.s, self.store, now, strengths)

    def rows(self) -> list[models.UefaTrial]:
        return list(self.s.scalars(select(models.UefaTrial).order_by(
            models.UefaTrial.uefa_trial_id)))  # fmt: skip


# -------------------------------------------------------------------- 1: the same model


@pytest.mark.parametrize("neutral", [False, True])
@pytest.mark.parametrize("phase", ct.PHASES)
def test_served_1x2_equals_the_tests_prediction(neutral: bool, phase: str) -> None:
    post, h, a = fake_post(), fake_side(1), fake_side(2)
    row = {"bundle_home": "turkey", "bundle_away": "england", "neutral": neutral, "phase": phase,
           **{f"{k}_draws_{s}": x[k].tolist() for s, x in (("home", h), ("away", a))
              for k in ("att", "def")}, "kappa_home": h["kappa"].tolist()}  # fmt: skip
    want = ct.predict(post, pl.DataFrame([row]))[0]
    got = {(s[0], s[1], s[2]): s[3] for s in ut.selections(
        ut.matrices(post, "turkey", "england", neutral, phase, h, a))}  # fmt: skip
    for i, sel in enumerate(serve.RESULTS):
        assert got[("1X2", None, sel)] == pytest.approx(want[i], abs=1e-9)


@pytest.mark.parametrize(
    ("home", "away", "season"),
    [(ENG, FRA, 2025), (FRA, ENG, 2026), (ENG, TUR, 2026), (ENG, FRA, 2027)],
)
def test_served_1x2_has_each_clubs_european_offset_as_the_test_does(
        home: int, away: int, season: int, tmp_path: Path) -> None:  # fmt: skip
    """D112: C1 v3 through its stored draws: a club fitted, one never seen, and next season."""
    store = LocalStore(tmp_path)
    store.put("k", cl.encode(fake_v3()))
    post = cl.load(store, models.ModelRun(trace_path="k"))
    h, a = fake_side(home), fake_side(away)
    row = {"home": home, "away": away, "season": season, "bundle_home": "england",
           "bundle_away": "france", "neutral": False, "phase": "league_phase",
           **{f"{k}_draws_{s}": x[k].tolist() for s, x in (("home", h), ("away", a))
              for k in ("att", "def")}, "kappa_home": h["kappa"].tolist()}  # fmt: skip
    want = ct.predict(post, v3.shifted(post, pl.DataFrame([row])))[0]
    plain = ct.predict(post, pl.DataFrame([row]))[0]
    m = ut.matrices(post, "england", "france", False, "league_phase", h, a,
                    ut.gap(post, home, away, season))  # fmt: skip
    got = {(s[0], s[1], s[2]): s[3] for s in ut.selections(m)}
    for i, sel in enumerate(serve.RESULTS):
        assert got[("1X2", None, sel)] == pytest.approx(want[i], abs=1e-9)
    assert abs(want[0] - plain[0]) > 1e-4  # and it matters
    assert ut.gap(fake_post(), home, away, season) == 0.0  # a C1 v2 fit still serves


def test_the_four_markets_and_the_matrix_agree() -> None:
    m = ut.matrices(fake_post(), "spain", "italy", False, "knockout", fake_side(1), fake_side(2))
    sels = ut.selections(m)
    assert {"1X2", "OU", "BTTS", "SCORE", "AH", "HT1X2", "HTFT"} <= {s[0] for s in sels}  # D158
    for s in sels:
        assert 0 <= s[4] <= s[5] <= 1  # an interval on every one
    x = ut.shown(m)
    assert sum(c[0] for r in x["cells"] for c in r) + x["rest"][0] == pytest.approx(1, abs=1e-9)


# ------------------------------------------------------------------------ 5: degrades


def test_scope_gives_a_reason_for_everything_it_does_not_forecast(tmp_path: Path) -> None:
    w = World(tmp_path)
    ok = w.match("2", ENG, FRA)
    out = w.match("2", ENG, SWISS)
    both = w.match("2", 8, SWISS)
    same = w.match("2", ENG, ENG2)
    odd = w.match("2", ENG, TUR, round_="Mystery stage")
    off = w.match("2", ENG, TUR, status="PST")
    got = ut.scope(w.s, [])
    f = got[ok].fixture
    assert f is not None and (f.home.bundle, f.away.bundle) == ("england", "france")
    assert f.phase == "league_phase" and not f.neutral and got[ok].reason is None
    assert got[out].fixture is None and "Club 5 is outside" in str(got[out].reason)
    assert str(got[both].reason) == "Not forecast: Club 5 is outside the leagues we forecast."
    assert got[same].reason == ut.SAME
    cyp = w.match("2", CYP, ENG)
    got = ut.scope(w.s, [])
    assert got[cyp].fixture is None and "Not forecast yet" in str(got[cyp].reason)
    assert "clubs from Cyprus (D136); Club 8 is forecast once" in str(got[cyp].reason)
    assert got[odd].fixture is None and "Mystery stage" in str(got[odd].reason)
    assert off not in got  # called off
    for mid in (out, both, same, odd):
        assert w.s.scalar(select(func.count()).select_from(models.UefaTrial)) == 0
        assert got[mid].fixture is None


def test_no_fit_an_old_fit_or_a_missing_refit_gives_no_forecast(tmp_path: Path) -> None:
    w = World(tmp_path)
    mid = w.match("2", ENG, FRA)
    assert w.tick().written == {} and w.rows() == []  # no fit
    s = ut.scope(w.s, [])[mid]
    assert ut.reason(s, KICK, None, NOW) == ut.NO_FIT
    old = w.fit(NOW - ut.MAX_AGE - timedelta(days=1))
    assert w.tick().no_refit == 1 and w.rows() == []  # too old
    assert ut.reason(s, KICK, old, NOW) == ut.NO_FIT
    w.fit(FIT)

    class NoFrance(FakeStrengths):
        missing = {"france"}

    assert w.tick(strengths=NoFrance).no_refit == 1 and w.rows() == []
    assert ut.reason(s, KICK, w.fit(FIT), NOW) == ut.NOT_YET
    assert ut.reason(s, NOW - timedelta(hours=1), None, NOW) == ut.MISSED


def test_a_failed_fit_is_never_shown_and_is_reported(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.match("2", ENG, FRA)
    good = w.fit(FIT - timedelta(days=28))
    w.fit(FIT, status="failed")
    rep = w.tick()
    assert [r.model_run_id for r in w.rows()] == [good.model_run_id]
    assert any("failed" in p for p in rep.problems)


# ------------------------------------------------------------------------ 4: temporal


def test_milestones_are_written_once_before_kickoff_with_their_as_ofs(tmp_path: Path) -> None:
    w = World(tmp_path)
    run = w.fit()
    w.match("2", ENG, FRA)
    gone = w.match("2", FRA, TUR, kickoff=NOW - timedelta(hours=1))
    far = w.match("2", TUR, ENG, kickoff=NOW + serve.HORIZON + timedelta(days=1))
    w.tick()
    w.tick()  # idempotent
    rows = w.rows()
    assert {r.match_id for r in rows}.isdisjoint({gone, far})
    assert len({(r.match_id, r.milestone) for r in rows}) == len(rows)
    for r in rows:
        assert ct._utc(r.generated_at) < KICK
        assert ct._utc(r.fit_as_of) == FIT and r.model_run_id == run.model_run_id
        assert set(r.refits) == {"home", "away"}
        assert {x["bundle"] for x in r.refits.values()} == {"england", "france"}


def test_a_newer_refit_gives_one_fresh_forecast(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.fit()
    mid = w.match("2", ENG, FRA, kickoff=NOW + timedelta(days=6))
    w.tick()
    n = len(w.rows())

    class Newer(FakeStrengths):
        as_of = NOW + timedelta(hours=1)

    later = NOW + timedelta(hours=2)
    w.tick(later, Newer)
    w.tick(later + timedelta(minutes=20), Newer)
    fresh = [r.milestone for r in w.rows()][n:]
    assert fresh == [serve.refit_label(Newer.as_of)] and {r.match_id for r in w.rows()} == {mid}


def test_a_new_version_of_the_fit_gives_one_fresh_forecast(tmp_path: Path) -> None:
    """D112: C1 v3's first fit has C1 v2's as-of; matches already forecast get one from it."""
    w = World(tmp_path)
    w.fit()
    w.match("2", ENG, FRA, kickoff=NOW + timedelta(days=6))
    w.tick()
    n = len(w.rows())
    new = w.fit()
    w.store.put(cl.fit_key(FIT), cl.encode(fake_v3()))
    w.tick(NOW + timedelta(hours=1))
    w.tick(NOW + timedelta(hours=2))
    fresh = w.rows()[n:]
    assert [(r.milestone, r.model_run_id) for r in fresh] == [
        (serve.refit_label(FIT), new.model_run_id)]  # fmt: skip
    assert fresh[0].selections != w.rows()[0].selections


def test_a_refit_from_the_future_is_refused(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.fit()
    w.match("2", ENG, FRA)

    class Future(FakeStrengths):
        as_of = NOW + timedelta(hours=1)

    with pytest.raises(ValueError, match="future"):
        w.tick(strengths=Future)
    w.s.rollback()
    w2 = World(tmp_path / "b")
    w2.fit(NOW + timedelta(days=1))  # a future fit is not read at all
    w2.match("2", ENG, FRA)
    w2.tick()
    assert w2.rows() == []


# -------------------------------------------------------------------------- the fit


def _targets() -> pl.DataFrame:
    mon = datetime(2026, 7, 20, tzinfo=UTC)
    row = {"match_id": 1, "season": 2026, "monday": mon, "kickoff": mon + timedelta(days=2),
           "home": ENG, "away": FRA, "league_home": 39, "league_away": 61,
           "bundle_home": "england", "bundle_away": "france", "hg": 1, "ag": 0,
           "neutral": False}  # fmt: skip
    return pl.DataFrame([
        row, {**row, "match_id": 2, "season": 2025},
        {**row, "match_id": 3, "season": 2020},
        {**row, "match_id": 4, "monday": mon + timedelta(days=140),
         "kickoff": mon + timedelta(days=142)},
    ])  # fmt: skip


def test_fits_are_on_o4s_28_day_grid() -> None:
    tg = _targets()
    assert cl.grid_time(tg, NOW) == FIT  # 2026-07-20 + 5 x 28 days
    assert cl.grid_time(tg, FIT - timedelta(minutes=1)) == FIT - timedelta(days=28)
    with pytest.raises(cl.NotReady):
        cl.grid_time(tg.filter(pl.col("season") < 2026), NOW)


def _side(mid: int, side: str, ok: bool = True, redone: bool = False, att: float = 0.1
          ) -> dict[str, Any]:  # fmt: skip
    return {"match_id": mid, "side": side, "att_mean": att, "def_mean": 0.0, "rho_mean": -0.05,
            "gates_ok": ok, "redone": redone}  # fmt: skip


def test_only_the_missing_and_never_redone_sides_are_rated() -> None:
    sides = pl.DataFrame([
        _side(1, "home"), _side(1, "away", ok=False),  # failed, not redone: again
        _side(2, "home", ok=False, redone=True),  # failed twice: settled, left out
        _side(2, "away"),
    ], schema=cl.SIDE_SCHEMA)  # fmt: skip
    got = {(r["match_id"], r["side"]) for r in cl.wanted(_targets(), sides).iter_rows(named=True)}
    assert got == {(1, "away"), (4, "home"), (4, "away")}  # 3 is a dev match, settled by v2
    merged = cl.merge(sides, pl.DataFrame([_side(1, "away", redone=True, att=0.7)],
                                          schema=cl.SIDE_SCHEMA))  # fmt: skip
    assert merged.height == 4
    again = merged.filter((pl.col("match_id") == 1) & (pl.col("side") == "away"))
    assert again["att_mean"].item() == 0.7 and again["gates_ok"].item()


def test_training_uses_matches_final_by_the_as_of_with_two_passing_sides() -> None:
    tg = _targets()
    sides = pl.DataFrame(
        [_side(m, s, ok=not (m == 2 and s == "home")) for m in (1, 2, 4) for s in ("home", "away")],
        schema=cl.SIDE_SCHEMA)  # fmt: skip
    got = cl.training(tg, sides, FIT)
    assert got["match_id"].to_list() == [1]  # 2 has a failing side, 4 is after the as-of


# ----------------------------------------------------------------------- 3: kept apart


def test_trial_forecasts_reach_no_table_that_is_bet_on_or_scored(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.fit()
    w.match("2", ENG, FRA)
    w.tick()
    assert w.rows()
    for table in (models.MarketProjection, models.ProjectionRun):
        assert w.s.scalar(select(func.count()).select_from(table)) == 0


def _py(*dirs: str) -> list[Path]:
    return sorted(p for d in dirs for p in Path(d).rglob("*.py"))


def _mentions(path: Path) -> bool:
    """Whether a module's code names the trial forecasts (comments and docstrings apart)."""
    for n in ast.walk(ast.parse(path.read_text())):
        if isinstance(n, ast.Attribute) and n.attr in ("UefaTrial", "uefa_trial"):
            return True
        if isinstance(n, ast.Name) and n.id in ("UefaTrial", "uefa_trial"):
            return True
        if isinstance(n, ast.Import) and any("uefa_trial" in a.name for a in n.names):
            return True
        if isinstance(n, ast.ImportFrom):
            names = [n.module or "", *(a.name for a in n.names)]
            if any("uefa_trial" in x or x == "UefaTrial" for x in names):
                return True
    return False


ALLOWED = {
    "adatta/db/models.py", "adatta/sim/uefa_trial.py", "adatta/model/continental_live.py",
    "adatta/cli.py", "adatta/capture/jobs.py", "adatta/api/uefa.py", "adatta/api/views.py",
    "adatta/api/knockouts.py",
    "adatta/sim/tie_trial.py",  # D131: UEFA ties' P(advance), itself a trial kept apart
}  # fmt: skip


def test_only_the_trials_own_modules_read_the_table() -> None:
    """Acceptance 3: every page or score that is not in ALLOWED (bets, edge, the live record,
    monitors, digest, Discord, O8's population) can't see a trial forecast."""
    users = {str(p) for p in _py("adatta") if _mentions(p)}
    assert users <= ALLOWED, users - ALLOWED
    assert not [p for p in _py("adatta/eval", "adatta/monitor", "adatta/edge") if _mentions(p)]


def test_the_trial_reads_no_odds_and_no_result() -> None:
    for f in ("adatta/sim/uefa_trial.py", "adatta/model/continental_live.py",
              "adatta/api/uefa.py"):  # fmt: skip
        tree = ast.parse(Path(f).read_text())
        used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        assert not used & {"OddsSnapshot", "OddsSummary", "Odds", "summary_quotes"}, f
        assert not used & {"log_loss", "rps", "paired", "brier"}, f
        if f != "adatta/model/continental_live.py":  # (which trains on results)
            assert not used & {"MatchResult", "home_goals_nt", "hg"}, f


# ------------------------------------------------------------------------- the pages


def _ctx(w: World) -> views.Context:
    return views.Context(bundles={"england": [39, 40], "france": [61, 62]}, model_name="m",
                         max_goals=10, store=w.store)  # fmt: skip


def test_the_fixture_list_marks_trials_and_gives_reasons(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.fit()
    mid, out = w.match("2", ENG, FRA), w.match("2", ENG, SWISS)
    w.tick()
    gs = uefa.groups(w.s, _ctx(w), NOW, NOW, NOW + timedelta(days=7), None, None)
    assert [g.name for g in gs] == ["UEFA Champions League"]
    rows = {f.match_id: f for f in gs[0].fixtures}
    assert all(f.trial == ut.NOTE for f in rows.values())
    h = rows[mid].headline
    assert h is not None and h.over25 is not None and h.btts is not None
    assert h.home.p + h.draw.p + h.away.p == pytest.approx(1)
    assert rows[out].headline is None and "outside" in str(rows[out].no_projection_reason)
    # the checklist names the trial; no row is presented as a proven model's
    model = next(c for c in rows[mid].confidence if c.key == "model")
    assert model.status == "limited" and "not proven" in model.value


def test_the_market_switcher_gives_every_group(tmp_path: Path) -> None:
    """D158: the trial serves every market, so every switcher group has rows."""
    w = World(tmp_path)
    w.fit()
    mid = w.match("2", ENG, FRA)
    w.tick()
    goals = uefa.group_rows(w.s, [mid], "goals")[mid]
    assert goals and {s.market for s in goals} == {"OU"}
    score = uefa.group_rows(w.s, [mid], "score")[mid]
    assert [s.prob.p for s in score] == sorted((s.prob.p for s in score), reverse=True)
    for g in ("half", "result", "team"):
        assert uefa.group_rows(w.s, [mid], g)[mid] != []


def test_the_match_page_shows_the_trial_without_an_edge(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.fit()
    mid, out = w.match("2", ENG, FRA), w.match("2", ENG, SWISS)
    w.tick()
    w.s.commit()
    v = views.match_view(w.s, _ctx(w), mid, NOW)
    assert v.trial == ut.NOTE and v.edge is None and v.matrix is not None
    assert v.milestones and all(m.projection_run_id is None for m in v.milestones)
    none = views.match_view(w.s, _ctx(w), out, NOW)
    assert none.trial == ut.NOTE and none.milestones == [] and none.matrix is None
    assert "outside" in str(none.no_projection_reason)


def test_a_trial_row_is_never_counted_by_the_digest(monkeypatch: pytest.MonkeyPatch) -> None:
    src = Path("adatta/api/settings.py").read_text()
    tree = ast.parse(src)
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "_priced")  # fmt: skip
    assert "trial" in {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)}
    assert settings._priced is not None


def test_knockout_legs_give_the_trial_or_its_reason(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.fit()
    mid = w.match("2", ENG, FRA, round_="Round of 16")
    out = w.match("2", ENG, SWISS, round_="Round of 16")
    w.tick()
    assert set(uefa.leg_headlines(w.s, [mid, out])) == {mid}
    assert "outside" in str(uefa.leg_reasons(w.s, [out], NOW)[out])
    assert "D111" in knockouts.UEFA_NONE and "D131" in knockouts.UEFA_NONE


def test_a_uefa_tie_gets_its_trial_p_advance_from_the_trial_models_legs(tmp_path: Path) -> None:
    """D131: both legs of a UEFA tie scored by C1 v3, as the trial scores each leg."""
    from adatta.features import cup_ties, knockout
    from adatta.sim import tie_trial as tt

    w = World(tmp_path)
    w.fit()
    one = w.match("2", ENG, FRA, round_="Round of 16")
    two = w.match("2", FRA, ENG, KICK + timedelta(days=7), round_="Round of 16")
    legs = [knockout.Played(one, cup_ties.LEG1, ENG, FRA, KICK, "NS", None, (None, None),
                            (None, None)),
            knockout.Played(two, cup_ties.LEG2, FRA, ENG, KICK + timedelta(days=7), "NS", None,
                            (None, None), (None, None))]  # fmt: skip
    got = tt.UefaScorer(w.s, w.store, NOW, FakeStrengths)(w.s, legs)
    assert not isinstance(got, str)
    scored, inputs = got
    assert set(scored) == {one, two} and inputs["fit"] is not None
    m, lam, mu = scored[one]
    assert m.shape[0] == D == len(lam) == len(mu)
    assert np.allclose(m.sum(axis=(1, 2)), 1) and (lam > 0).all() and (mu > 0).all()
    w.tick()
    stored = {r.match_id: r for r in w.rows()}
    home_win = [x for x in stored[one].selections if x[:3] == ["1X2", None, "home"]][0][3]
    assert np.tril(m, -1).sum(axis=(1, 2)).mean() == pytest.approx(home_win)  # the leg's forecast
    rule = knockout.Rule(legs=2, extra_time=True)
    p = tt.tie_prob(tt.Stage(tt.BEFORE, legs[0], tuple(legs)), rule, scored)
    assert ((p.a > 0) & (p.a < 1)).all()
    swiss = w.match("2", ENG, SWISS, round_="Round of 16")
    lone = knockout.Played(swiss, cup_ties.SINGLE, ENG, SWISS, KICK, "NS", None, (None, None),
                           (None, None))  # fmt: skip
    out = tt.UefaScorer(w.s, w.store, NOW, FakeStrengths)(w.s, [lone])
    assert isinstance(out, str) and "outside" in out
