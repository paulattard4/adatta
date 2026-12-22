"""D129: play-offs between two modelled sides. The rules (a level tie can go to the
better-placed side), the trial forecasts (A1's form, in their own table, never
market_projection), and the pages (marked as a trial, no edge)."""

from __future__ import annotations

import ast
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import func, select
from test_backtest import LEAGUES
from test_serve import AS_OF, PROD, K, World

from adatta.api import playoffs as apo
from adatta.api import views
from adatta.db import models
from adatta.eval import playoffs as po
from adatta.features import cup_ties, knockout
from adatta.sim import playoff_trial as pt
from adatta.sim import serve

# --------------------------------------------------------------------------- the rules


def _played(mid: int, kind: str, home: int, away: int, day: int, status: str,
            nt: tuple[int, int], et: tuple[int | None, int | None] = (None, None)
            ) -> knockout.Played:  # fmt: skip
    return knockout.Played(mid, kind, home, away, datetime(2024, 5, day, tzinfo=UTC), status, nt,
                           et, (None, None))  # fmt: skip


def test_a_seed_rule_lets_a_level_tie_end_without_a_shootout() -> None:
    seed = knockout.Rule(legs=2, extra_time=False, level=knockout.SEED)
    pens = knockout.Rule(legs=2, extra_time=False)
    t = knockout.Tie(136, 2023, "Semi-finals", 1, 2, [
        _played(1, cup_ties.LEG1, 1, 2, 1, "FT", (1, 0)),
        _played(2, cup_ties.LEG2, 2, 1, 4, "FT", (1, 0))])  # fmt: skip
    assert knockout.check(t, seed) is None
    assert knockout.check(t, pens) == "level aggregate, leg 2 ended at 90'"
    shoot = knockout.Tie(136, 2023, "Semi-finals", 1, 2, [
        _played(1, cup_ties.LEG1, 1, 2, 1, "FT", (1, 0)),
        _played(2, cup_ties.LEG2, 2, 1, 4, "PEN", (1, 0))])  # fmt: skip
    assert knockout.check(shoot, seed) == "penalties where the better-placed side goes through"
    single = knockout.Rule(extra_time=True, level=knockout.SEED)
    one = knockout.Tie(136, 2023, "Quarter-finals", 1, 2,
                       [_played(3, cup_ties.SINGLE, 1, 2, 1, "AET", (2, 2), (0, 0))])  # fmt: skip
    assert knockout.check(one, single) is None
    assert po._level_at_end(one)


def test_the_rules_file_covers_every_play_off_league_and_knows_its_levels(tmp_path: Path) -> None:
    rules = po.load_rules()
    assert set(rules) == set(po.leagues()) | set(po.apart())  # D155's stored apart
    assert {lg: b for lg, b in po.leagues().items()} == {
        40: "england", 61: "france", 62: "france", 78: "germany", 79: "germany",
        135: "italy", 136: "italy", 141: "spain"}  # fmt: skip
    r = knockout.rule_for(rules, 136, 2022, "Promotion Play-offs - Semi-finals")
    assert r is not None and r.legs == 2 and r.level == knockout.SEED and not r.extra_time
    r = knockout.rule_for(rules, 40, 2026, "Final")  # the provider's label since 2025
    assert r is not None and r.legs == 1 and r.level == knockout.PENALTIES
    bad = tmp_path / "r.yml"
    bad.write_text("rules:\n  1:\n    - {seasons: [2016, 2099], rounds: ['*'], level: coin}\n")
    with pytest.raises(ValueError, match="unknown level"):
        knockout.load_rules(bad)


def test_every_round_but_the_regular_season_is_a_play_off() -> None:
    assert not po.is_playoff("Regular Season - 38")
    assert po.is_playoff("Promotion Play-offs - Final") and po.is_playoff("Relegation Round")


# ------------------------------------------------------------------------- the trial


class PWorld(World):
    """test_serve's world with a season of league matches (teams 1-4 in league 39, 5-6 in
    40) and a refit, so play-offs between its sides can be forecast."""

    def __init__(self, tmp_path: Path) -> None:
        super().__init__(tmp_path)
        self.refit(AS_OF)
        self.s.add(models.Team(team_id=7, source_id="api_football", source_ref="7", name="T7"))
        for h, a, lg in ((1, 2, 39), (3, 4, 39), (5, 6, 40)):
            self.fixture(AS_OF - timedelta(days=3), league=lg, home=h, away=a, status="FT")
        self.s.flush()

    def trial(self, now: datetime) -> pt.Report:
        rep = pt.run_projection(self.s, self.store, {"england": LEAGUES}, PROD, 10, now=now)
        self.s.commit()
        return rep

    def rows(self, mid: int) -> list[models.PlayoffTrial]:
        return pt.stored(self.s, [mid]).get(mid, [])


def test_a_play_off_between_two_modelled_sides_is_a_trial_forecast(tmp_path: Path) -> None:
    w = PWorld(tmp_path)
    cross = w.fixture(K, league=40, home=5, away=1, rnd="Promotion Play-offs - Final")
    outside = w.fixture(K, league=40, home=6, away=7, rnd="Promotion Play-offs - Final")
    regular = w.fixture(K, league=39, home=1, away=3)
    sc = pt.scope(w.s, {"england": LEAGUES}, [models.Match.match_id.in_([cross, outside,
                                                                          regular])])  # fmt: skip
    assert regular not in sc  # a league match is the served model's, not the trial's
    fx = sc[cross].fixture
    assert fx is not None and fx.family == pt.FIVE and fx.bundle == "england"
    assert fx.fx.league_id == 40 and (fx.fx.home, fx.fx.away) == (5, 1)  # the home side's
    assert sc[outside].fixture is None and sc[outside].reason == pt.OTHER_LEAGUE
    rep = w.trial(K - timedelta(days=10))
    assert rep.written == {"initial": 1}
    MP = models.MarketProjection
    assert w.s.scalar(select(func.count()).select_from(MP).where(MP.match_id == cross)) == 0
    row = w.rows(cross)[0]
    assert row.family == pt.FIVE and not row.point and row.league_id == 40
    # the stored forecast is the served model's projection of the home side's league fixture
    run = w.s.scalars(select(models.ModelRun).where(models.ModelRun.window == "live")).one()
    r = serve.load_refit(w.store, run)
    want = serve.project(r.draws, r.fd, [fx.fx], 10)[0]
    got = {(s[0], s[1], s[2]): s[3] for s in row.selections}
    assert all(abs(got[k] - v[0]) < 1e-12 for k, v in want.items())
    assert all(s[4] is not None and s[4] <= s[3] <= s[5] for s in row.selections)
    assert w.trial(K - timedelta(days=10)).written == {}  # idempotent


def test_a_newer_refit_gives_a_fresh_trial_forecast_and_none_before_a_refit(
        tmp_path: Path) -> None:  # fmt: skip
    w = World(tmp_path)
    for h, a, lg in ((1, 2, 39), (5, 6, 40)):
        w.fixture(AS_OF - timedelta(days=3), league=lg, home=h, away=a, status="FT")
    mid = w.fixture(K, league=40, home=5, away=1, rnd="Promotion Play-offs - Final")
    rep = pt.run_projection(w.s, w.store, {"england": LEAGUES}, PROD, 10,
                            now=K - timedelta(days=10))  # fmt: skip
    assert rep.written == {} and rep.no_refit == 1
    w.refit(AS_OF)
    pt.run_projection(w.s, w.store, {"england": LEAGUES}, PROD, 10, now=K - timedelta(days=10))
    w.refit(AS_OF + timedelta(days=7))
    rep = pt.run_projection(w.s, w.store, {"england": LEAGUES}, PROD, 10,
                            now=K - timedelta(days=4))  # fmt: skip
    assert rep.written == {serve.refit_label(AS_OF + timedelta(days=7)): 1}
    assert [r.milestone for r in pt.stored(w.s, [mid])[mid]][0] == "initial"


def test_a_trial_reason_says_why_there_is_no_forecast() -> None:
    now = K - timedelta(days=2)
    assert pt.reason(pt.Scoped(None, pt.OTHER_LEAGUE), K, True, now) == pt.OTHER_LEAGUE
    assert pt.reason(None, K - timedelta(days=3), True, now) == pt.MISSED
    assert pt.reason(None, K + timedelta(days=30), True, now) == pt.EARLY
    assert pt.reason(None, K, False, now) == pt.NO_REFIT
    assert pt.reason(None, K, True, now) == pt.NOT_YET


def test_a_point_forecast_has_no_interval() -> None:
    import numpy as np

    m = np.full((1, 3, 3), 1 / 9)
    sels = pt.selections(m, point=True)
    assert all(s[4] is None and s[5] is None for s in sels)
    one = {(s[0], s[2]): s[3] for s in sels if s[0] == "1X2"}
    assert one[("1X2", "draw")] == pytest.approx(1 / 3)
    assert apo._p(sels[0][3:]).point


# ------------------------------------------------------------------- kept apart, shown


def _py(*dirs: str) -> list[Path]:
    return sorted(p for d in dirs for p in Path(d).rglob("*.py"))


def _mentions(path: Path) -> bool:
    """Whether a module's code names the trial forecasts (comments and docstrings apart)."""
    for n in ast.walk(ast.parse(path.read_text())):
        if isinstance(n, ast.Attribute) and n.attr in ("PlayoffTrial", "playoff_trial"):
            return True
        if isinstance(n, ast.Name) and n.id in ("PlayoffTrial", "playoff_trial"):
            return True
        if isinstance(n, ast.Import) and any("playoff_trial" in a.name for a in n.names):
            return True
        if isinstance(n, ast.ImportFrom):
            names = [n.module or "", *(a.name for a in n.names)]
            if any("playoff_trial" in x or x == "PlayoffTrial" for x in names):
                return True
    return False


ALLOWED = {
    "adatta/db/models.py", "adatta/sim/playoff_trial.py", "adatta/cli.py",
    "adatta/api/playoffs.py", "adatta/api/c2.py",
    "adatta/eval/playoffs_look.py",  # the look itself (D129, D141): refuses before it opens
}  # fmt: skip
LOOK = "adatta/eval/playoffs_look.py"


def test_only_the_trials_own_modules_read_the_table() -> None:
    """Bets, edge, the live record, the monitors, Discord and every score can't see a
    play-off trial forecast; the look's judge alone, and only after it opens."""
    users = {str(p) for p in _py("adatta") if _mentions(p)}
    assert users <= ALLOWED, users - ALLOWED
    assert [str(p) for p in _py("adatta/eval", "adatta/monitor", "adatta/edge")
            if _mentions(p)] == [LOOK]  # fmt: skip


def test_the_trial_reads_no_odds_and_no_result() -> None:
    for f in ("adatta/sim/playoff_trial.py", "adatta/api/playoffs.py"):
        tree = ast.parse(Path(f).read_text())
        used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        assert not used & {"OddsSnapshot", "OddsSummary", "Odds", "summary_quotes"}, f
        assert not used & {"log_loss", "rps", "paired", "brier", "MatchResult", "hg"}, f


def _ctx(w: World) -> views.Context:
    return views.Context(bundles={"england": LEAGUES}, model_name=PROD, max_goals=10,
                         store=w.store)  # fmt: skip


def test_the_pages_show_a_play_off_as_a_trial_without_an_edge(tmp_path: Path) -> None:
    w = PWorld(tmp_path)
    mid = w.fixture(K, league=40, home=5, away=1, rnd="Promotion Play-offs - Final")
    out = w.fixture(K, league=40, home=6, away=7, rnd="Promotion Play-offs - Final")
    now = K - timedelta(days=10)
    w.trial(now)
    fl = views.fixture_list(w.s, _ctx(w), now)
    rows = {f.match_id: f for g in fl.competitions for f in g.fixtures}
    h = rows[mid].headline
    assert rows[mid].trial == pt.NOTE and h is not None
    assert h.home.p + h.draw.p + h.away.p == pytest.approx(1)
    assert rows[out].headline is None and rows[out].no_projection_reason == pt.OTHER_LEAGUE
    model = next(c for c in rows[mid].confidence if c.key == "model")
    assert model.status == "limited" and "trial" in model.value
    v = views.match_view(w.s, _ctx(w), mid, now)
    assert v.trial == pt.NOTE and v.edge is None and v.matrix is not None
    assert v.milestones and all(m.projection_run_id is None for m in v.milestones)
    assert {s.market for s in apo.group_rows(w.s, [mid], "goals")[mid]} == {"OU"}
