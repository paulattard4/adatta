"""P4-b (D86): each data-quality monitor fires on an injected fault and is silent on clean rows."""

from __future__ import annotations

import gzip
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from adatta.adapters.storage import LocalStore
from adatta.db import models
from adatta.db.models import Base
from adatta.monitor import data_quality as dq
from adatta.monitor import drift as dr
from adatta.monitor import shapes as sh
from adatta.monitor import trend as tr

NOW = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)
LEAGUE = 39


class World:
    def __init__(self) -> None:
        self.engine = create_engine("sqlite://")
        Base.metadata.create_all(self.engine)
        self.s = Session(self.engine)
        self.s.add(models.Source(source_id="api_football"))
        comp = models.Competition(source_id="api_football", source_ref=str(LEAGUE), name="L",
                                  country="X")  # fmt: skip
        self.s.add(comp)
        self.s.flush()
        season = models.Season(competition_id=comp.competition_id, year=2026)
        home = models.Team(source_id="api_football", source_ref="1", name="A")
        away = models.Team(source_id="api_football", source_ref="2", name="B")
        self.s.add_all([season, home, away])
        self.s.flush()
        self.season, self.home, self.away = season.season_id, home.team_id, away.team_id
        self.n = 100

    def match(self, kickoff: datetime, status: str = "FT", **score: Any) -> int:
        self.n += 1
        m = models.Match(source_id="api_football", source_ref=str(self.n), season_id=self.season,
                         home_team_id=self.home, away_team_id=self.away, kickoff_time=kickoff,
                         status=status)  # fmt: skip
        self.s.add(m)
        self.s.flush()
        if score:
            self.result(m.match_id, kickoff + timedelta(hours=2), **score)
        return self.n

    def result(self, match_id: int, at: datetime, **score: Any) -> None:
        base = {"home_goals_ht": 0, "away_goals_ht": 0, "home_goals_nt": 1, "away_goals_nt": 0}
        row = models.MatchResult(
            match_id=match_id, source_id="api_football", observed_at=at, ingested_at=at,
            **(base | score),
        )  # fmt: skip
        self.s.add(row)
        self.s.flush()

    def calendar(self, at: datetime, scope: str = str(LEAGUE)) -> None:
        self.s.add(models.CaptureLog(job="calendar", scope=scope, run_at=at, outcome="ok",
                                     requests=1, detail=""))  # fmt: skip
        self.s.flush()


@pytest.fixture
def w() -> World:
    world = World()
    world.calendar(NOW - timedelta(hours=3))
    return world


def _checks(w: World) -> dict[str, tuple[str, ...]]:
    return {f.check: f.refs for f in dq.score_findings(w.s, since=NOW - timedelta(days=30))}


def test_clean_rows_raise_nothing(w: World) -> None:
    w.match(NOW - timedelta(days=1), home_goals_nt=2, away_goals_nt=1)
    w.match(NOW - timedelta(days=2), "AET", home_goals_nt=1, away_goals_nt=1,
            home_goals_et=1, away_goals_et=0)  # fmt: skip
    w.match(NOW - timedelta(days=2), "PEN", home_goals_nt=0, away_goals_nt=0,
            home_goals_et=0, away_goals_et=0, home_pens=4, away_pens=3)  # fmt: skip
    w.match(NOW + timedelta(days=1), "NS")
    w.match(NOW - timedelta(hours=3), "NS")  # not yet overdue
    w.match(NOW - timedelta(days=1), "PST")
    assert dq.problems(w.s, [LEAGUE], NOW) == []


def test_an_overdue_result_is_raised(w: World) -> None:
    ref = w.match(NOW - dq.RESULT_OVERDUE - timedelta(minutes=5), "NS")
    w.match(NOW - dq.OVERDUE_LOOKBACK - timedelta(hours=1), "NS")  # too old: not watched
    w.match(NOW - timedelta(days=1), "2H")
    w.match(NOW - timedelta(days=1), "TBD")  # no fixed kickoff: its date is a placeholder
    found = dq.overdue_results(w.s, [LEAGUE], NOW)
    assert len(found) == 1 and str(ref) in found[0].refs and len(found[0].refs) == 2
    assert dq.overdue_results(w.s, [999], NOW) == []  # another league's matches are not ours


def test_a_stale_or_missing_calendar_is_raised(w: World) -> None:
    assert dq.stale_calendars(w.s, [LEAGUE], NOW) == []
    late = NOW + dq.CALENDAR_STALE
    assert [f.check for f in dq.stale_calendars(w.s, [LEAGUE], late)] == ["fresh calendar"]
    assert [f.check for f in dq.stale_calendars(w.s, [61], NOW)] == ["fresh calendar never"]


@pytest.mark.parametrize(
    ("check", "status", "score"),
    [
        ("sanity negative", "FT", {"home_goals_ht": -1}),
        ("sanity half", "FT", {"home_goals_ht": 2, "home_goals_nt": 1}),
        ("sanity et", "FT", {"home_goals_et": 1, "away_goals_et": 0}),
        (
            "sanity pens",
            "AET",
            {"home_goals_et": 1, "away_goals_et": 0, "home_pens": 4, "away_pens": 3},
        ),  # fmt: skip
        ("sanity aet", "AET", {"home_goals_nt": 1, "away_goals_nt": 1}),
        ("sanity unplayed", "NS", {}),
    ],
)
def test_each_sanity_fault_is_raised(w: World, check: str, status: str,
                                     score: dict[str, int]) -> None:  # fmt: skip
    ref = w.match(NOW - timedelta(days=1), status, **(score or {"home_goals_nt": 1}))
    assert _checks(w) == {check: (str(ref),)}


def test_missing_results_versions_and_unknown_statuses_are_raised(w: World) -> None:
    missing = w.match(NOW - timedelta(days=1), "FT")
    twice = w.match(NOW - timedelta(days=1), "FT", home_goals_nt=1, away_goals_nt=0)
    w.result(twice - 100 + 0, NOW - timedelta(hours=1))  # match_id = ref - 100 here
    w.match(NOW - timedelta(days=1), "XYZ")
    got = _checks(w)
    assert got["sanity missing"] == (str(missing),)
    assert got["sanity versions"] == (str(twice),)
    assert got["sanity status"] == ("XYZ",)


def test_provider_gaps_are_counted_not_raised(w: World) -> None:
    w.match(NOW - timedelta(days=1), "PEN", home_goals_nt=0, away_goals_nt=0,
            home_goals_et=0, away_goals_et=0)  # PEN with "penalty": null  # fmt: skip
    w.match(NOW - timedelta(days=1), "FT", home_goals_nt=None, away_goals_nt=None,
            home_goals_ht=None, away_goals_ht=None)  # no score at all  # fmt: skip
    assert _checks(w) == {}
    assert dq.provider_gaps(w.s) == {"noscore": 1, "nopens": 1}


def test_old_faults_are_left_to_the_replay(w: World) -> None:
    w.match(NOW - timedelta(days=90), "FT", home_goals_ht=-1)
    assert _checks(w) == {}
    assert [f.check for f in dq.score_findings(w.s)] == ["sanity negative"]


def test_the_replays_count_late_results_and_calendar_gaps(w: World) -> None:
    k = NOW - timedelta(days=3)
    ref = w.match(k, "FT")
    w.result(ref - 100, k + dq.RESULT_OVERDUE + timedelta(hours=1))
    w.match(k, "FT", home_goals_nt=1)  # first result 2 h after kickoff: on time
    assert sum(dq.replay_overdue(w.s, [LEAGUE], NOW - timedelta(days=7), NOW).values()) == 1
    w.calendar(NOW - timedelta(days=5))
    w.calendar(NOW - timedelta(days=4, hours=20))
    gaps = dq.replay_calendar(w.s, [LEAGUE], NOW - timedelta(days=7), NOW)
    assert gaps == {str(LEAGUE): 1}  # the 4 days 17 h gap; 4 h is fine


# --------------------------------------------------------------------------- shapes

FIXTURE = {"fixture": {"id": 1, "status": {"short": "FT", "elapsed": 90}},
           "goals": {"home": 1, "away": 0}, "score": {"penalty": {"home": None}}}  # fmt: skip


def _payload(*items: dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"get": "fixtures", "parameters": params or {"league": "39"}, "errors": [],
            "results": len(items), "response": list(items)}  # fmt: skip


def test_a_shape_merges_list_items_and_skips_the_request_echo() -> None:
    s = sh.shape(_payload(FIXTURE, {"fixture": {"id": 2, "venue": {"id": 5}}},
                          params={"ids": "1-2"}))  # fmt: skip
    assert s is not None
    assert "response[].fixture.status.short" in s and "response[].fixture.venue.id" in s
    assert not any("parameters" in p or "ids" in p for p in s)
    assert sh.shape(_payload()) is None  # an empty response has no shape
    assert sh.shape({"latitude": 1.0, "hourly": {"time": []}}) == {"latitude", "hourly",
                                                                    "hourly.time"}  # fmt: skip


def test_a_missing_or_new_key_is_drift() -> None:
    base = sh.build({"/fixtures": [sh.shape(_payload(FIXTURE)) or set()] * sh.MIN_SAMPLES})
    same = sh.shape(_payload(FIXTURE)) or set()
    assert not sh.compare("/fixtures", base["/fixtures"], same).any
    renamed = {**FIXTURE, "goals": {"home": 1, "away": 0}, "fixture": {"id": 1, "state": {}}}
    d = sh.compare("/fixtures", base["/fixtures"], sh.shape(_payload(renamed)) or set())
    assert "response[].fixture.status" in d.missing and "response[].fixture.state" in d.new
    assert d.line().startswith("shape /fixtures: missing ")


def test_a_thin_baseline_only_flags_new_keys() -> None:
    base = sh.build({"/coachs": [{"response[].id", "response[].name"}]})
    d = sh.compare("/coachs", base["/coachs"], {"response[].id", "response[].age"})
    assert d.missing == () and d.new == ("response[].age",)


def test_the_live_check_reads_each_endpoints_newest_payload(tmp_path: Path) -> None:
    w = World()
    store = LocalStore(tmp_path)
    good, bad = _payload(FIXTURE), _payload({"fixture": {"id": 3}})
    for i, (body, at) in enumerate([(good, NOW - timedelta(hours=2)),
                                    (bad, NOW - timedelta(hours=1))]):  # fmt: skip
        key = f"api_football/fixtures/x/{i}.json.gz"
        store.put(key, gzip.compress(json.dumps(body).encode()))
        w.s.add(models.RawPayload(source_id="api_football", endpoint="/fixtures", params={},
                                  storage_key=key, content_hash=str(i), fetched_at=at))  # fmt: skip
    w.s.flush()
    base = sh.build({"/fixtures": [sh.shape(good) or set()] * sh.MIN_SAMPLES})
    got = sh.problems(w.s, store, NOW - timedelta(hours=6), base)
    assert len(got) == 1 and got[0].startswith("shape /fixtures: missing response[].fixture.status")
    assert sh.problems(w.s, store, NOW - timedelta(minutes=30), base) == []  # nothing newer


# --------------------------------------------------------------------------- capture wiring


def test_the_capture_tick_runs_monitors_every_6_hours_and_alerts_only_when_on(
    tmp_path: Path,
) -> None:
    from test_capture import T0, Harness

    from adatta.capture.jobs import MONITOR_EVERY

    calls: list[datetime] = []

    def monitor(now: datetime) -> list[str]:
        calls.append(now)
        return ["fresh overdue: 1 match(es): 7"]

    h = Harness(tmp_path)
    r = h.tick(T0, monitor=monitor)  # off: logged, not alerted, never a failed run
    assert calls == [T0] and r.warnings == [] and r.ok and r.actions["monitor_problems"] == 1
    r = h.tick(T0 + timedelta(minutes=15), monitor=monitor)
    assert len(calls) == 1  # not again until MONITOR_EVERY has passed
    t = T0 + MONITOR_EVERY + timedelta(minutes=1)
    r = h.tick(t, monitor=monitor, monitor_alerts=True)
    assert r.warnings == ["fresh overdue: 1 match(es): 7"] and r.ok
    r = h.tick(t + MONITOR_EVERY + timedelta(minutes=1), monitor=monitor, monitor_alerts=True)
    assert len(calls) == 3 and r.warnings == []  # the same problem alerts once a day


# --------------------------------------------------------------------------- P4-c drift

BUNDLES = {"england": [LEAGUE]}


def _refit(w: World, as_of: datetime, model: str = "m1", config: str = "c1") -> int:
    mr = models.ModelRun(model_name=model, component="phase1b", status="ok", created_at=as_of,
                         as_of=as_of, window="live", git_commit="g", config_hash=config,
                         lockfile_hash="l", data_snapshot_hash="d", seed=1)  # fmt: skip
    w.s.add(mr)
    w.s.flush()
    return mr.model_run_id


def _project(w: World, refit: int, as_of: datetime, at: datetime, match_ids: list[int],
             shift: float = 0.0, over: float = 0.5, jitter: float = 0.0) -> None:  # fmt: skip
    run = models.ProjectionRun(
        generated_at=at, as_of=at, git_commit="g", lockfile_hash="l", config_hash="x",
        component_versions={"england": {"model_run_id": refit, "as_of": as_of.isoformat(),
                                        "model": "m1"}},
        training_snapshot_hash="t", override_set_hash="o", seed=1,
    )  # fmt: skip
    w.s.add(run)
    w.s.flush()
    for k, mid in enumerate(match_ids):
        j = jitter * (1 if k % 2 else -1)  # team news: moves cancel across the league
        probs = {("1X2", None, "home"): 0.45 + shift + j, ("1X2", None, "draw"): 0.27,
                 ("1X2", None, "away"): 0.28 - shift - j, ("OU", 2.5, "over"): over,
                 ("OU", 2.5, "under"): 1 - over}  # fmt: skip
        for (mkt, line, sel), p in probs.items():
            w.s.add(models.MarketProjection(projection_run_id=run.projection_run_id,
                                            match_id=mid, milestone="initial", market_type=mkt,
                                            line=line, selection=sel, probability=p))  # fmt: skip
    w.s.flush()


def _fixtures(w: World, n: int) -> list[int]:
    return [w.match(NOW + timedelta(days=3), "NS") - 100 for _ in range(n)]


def _drift_world(n: int = 6, **new: Any) -> tuple[World, list[dr.Shift]]:
    w = World()
    mids = _fixtures(w, n)
    a0, a1 = NOW - timedelta(days=7), NOW - timedelta(hours=2)
    r0 = _refit(w, a0)
    r1 = _refit(w, a1, model=new.pop("model", "m1"), config=new.pop("config", "c1"))
    _project(w, r0, a0, a0 + timedelta(minutes=20), mids)
    _project(w, r0, a0, a0 + timedelta(days=1), mids, shift=0.2)  # later milestone: ignored
    _project(w, r1, a1, a1 + timedelta(minutes=20), mids, **new)
    pts = dr.load_points(w.s, BUNDLES)
    return w, dr.shifts(pts, dr.causes(w.s, {p.refit for p in pts}))


def test_implied_goals_invert_a_poisson_total() -> None:
    mu = 2.7
    p_over = 1 - math.exp(-mu) * (1 + mu + mu * mu / 2)
    assert dr.implied_mu(p_over) == pytest.approx(mu, abs=1e-6)


def test_team_news_moving_fixtures_both_ways_is_not_drift() -> None:
    _, found = _drift_world(jitter=0.08)
    assert len(found) == 1 and found[0].n == 6 and not found[0].flagged
    assert abs(found[0].d[0]) < 1e-9  # the earliest projection under each refit is used


def test_a_doubled_home_advantage_is_drift() -> None:
    w, found = _drift_world(shift=0.08)
    s = found[0]
    assert s.flagged and s.d[0] == pytest.approx(0.08) and s.line().startswith("drift league 39")
    since = NOW - timedelta(hours=3)
    assert dr.problems(w.s, BUNDLES, since, NOW - timedelta(days=21)) == [s.line()]
    assert dr.problems(w.s, BUNDLES, NOW, NOW - timedelta(days=21)) == []  # already seen


def test_a_dropped_league_term_moving_goals_is_drift() -> None:
    _, found = _drift_world(over=0.7)  # implied goals about +40%
    assert found[0].flagged and found[0].rel_mu is not None and found[0].rel_mu > dr.REL_MU


def test_few_fixtures_or_a_recorded_cause_do_not_alert() -> None:
    assert not _drift_world(n=dr.MIN_FIXTURES - 1, shift=0.1)[1][0].flagged
    promoted = _drift_world(shift=0.1, model="m2")[1][0]
    assert promoted.cause == "model m1 -> m2" and not promoted.flagged
    assert _drift_world(shift=0.1, config="c2")[1][0].cause == "config change"


# --------------------------------------------------------------------------- P4-d trend


def _frame(n: int = 400, seed: int = 4) -> pl.DataFrame:
    """A one-league season of played matches before NOW, ten sides of differing strength."""
    rng = np.random.default_rng(seed)
    strength = np.linspace(-0.4, 0.4, 10)
    rows = []
    for i in range(n):
        h, a = rng.choice(10, 2, replace=False)
        rows.append({"match_id": 5000 + i, "league_id": LEAGUE, "season": 2026,
                     "kickoff": NOW - timedelta(days=360) + timedelta(hours=21 * i),
                     "home": int(h) + 1, "away": int(a) + 1,
                     "hg": int(rng.poisson(np.exp(0.3 + strength[h] - strength[a]))),
                     "ag": int(rng.poisson(np.exp(0.05 + strength[a] - strength[h])))})  # fmt: skip
    return pl.DataFrame(rows)


def _served(df: pl.DataFrame, cfg: Any, as_of: datetime, worse: bool = False) -> list[tr.Served]:
    """Production = Phase 1a itself at `as_of` (or, with `worse`, its 1X2 reversed)."""
    from adatta.eval.metrics import markets
    from adatta.model import c2_live

    fit = c2_live.fit_as_of(df, [LEAGUE], cfg, as_of, "b")
    out = []
    for r in df.filter(pl.col("kickoff") > as_of).iter_rows(named=True):
        m, _ = fit.matrix(r["home"], r["away"], LEAGUE, cfg.max_goals)
        p = markets(m)["1X2"]
        p = p[::-1] if worse else p
        out.append(tr.Served(r["match_id"], "b", as_of, "m", (p[0], p[1], p[2])))
    return out


@pytest.fixture(scope="module")
def trend_cfg() -> Any:
    from adatta.eval import harness

    return harness.load_config().model_copy(update={"min_warmup_matches": 0})


def test_the_watch_is_the_floor_checks_arithmetic() -> None:
    from adatta.eval import harness
    from adatta.model import backtest

    rng = np.random.default_rng(5)
    n = 300
    rows = []
    for model, shift in (("dixon_coles", 0.0), ("challenger", -0.01)):
        for i in range(n):
            rows.append({"match_id": i, "model": model, "cold_start": False, "bundle": "b",
                         "league_id": LEAGUE} | {m: float(rng.gamma(4, 0.25)) + shift
                                                 for m in harness.METRICS})  # fmt: skip
    pred = pl.DataFrame(rows)
    want = backtest.compare(pred, "challenger").filter(pl.col("segment_type") == "all")
    got = tr.rel(pred.with_columns(pl.col("model").replace({"challenger": tr.PROD,
                                                             "dixon_coles": tr.BASE})),
                 "1X2:log_loss")  # fmt: skip
    w = want.filter(pl.col("metric") == "1X2:log_loss").row(0, named=True)
    assert (got["rel"], got["rel_lo"], got["rel_hi"]) == pytest.approx(
        (w["rel"], w["rel_lo"], w["rel_hi"]), rel=1e-12
    )


def test_production_equal_to_its_floor_is_level_and_silent(trend_cfg: Any) -> None:
    df = _frame()
    pts = _served(df, trend_cfg, NOW - timedelta(days=60))
    pred = tr.score(pts, {"b": df}, {"b": [LEAGUE]}, trend_cfg, {"b": "phase1a"})
    assert pred.filter(pl.col("model") == tr.PROD).height == len(pts) > tr.MIN_ALERT_N
    tab = tr.table(pred, NOW)
    row = tab.filter((pl.col("window") == "cumulative") & (pl.col("segment_type") == "group")
                     & (pl.col("metric") == "1X2:log_loss")).row(0, named=True)  # fmt: skip
    assert row["seg"] == "five vs Phase 1a" and abs(row["rel"]) < 1e-9 and tr.flagged(tab) == []


def test_provably_worse_production_alerts_only_on_enough_matches(trend_cfg: Any) -> None:
    df = _frame()
    pts = _served(df, trend_cfg, NOW - timedelta(days=60), worse=True)
    tab = tr.table(tr.score(pts, {"b": df}, {"b": [LEAGUE]}, trend_cfg, {"b": "phase1a"}), NOW)
    assert any(x.startswith("trend group five vs Phase 1a 1X2:log_loss") for x in tr.flagged(tab))
    few = tr.table(tr.score(pts[: tr.MIN_ALERT_N - 1], {"b": df}, {"b": [LEAGUE]}, trend_cfg,
                            {"b": "phase1a"}), NOW)  # fmt: skip
    assert tr.flagged(few) == []


def test_the_floor_sees_nothing_after_the_refit(trend_cfg: Any) -> None:
    """Results after the refit time are rewritten; neither comparator may change."""
    from adatta.model import c2_live

    df = _frame()
    as_of = NOW - timedelta(days=60)
    later = df.with_columns(hg=pl.when(pl.col("kickoff") > as_of).then(9).otherwise(pl.col("hg")))
    assert later.filter(pl.col("kickoff") > as_of).height > 0
    fa = c2_live.fit_as_of(df, [LEAGUE], trend_cfg, as_of, "b")
    fb = c2_live.fit_as_of(later, [LEAGUE], trend_cfg, as_of, "b")
    assert fa.training_hash == fb.training_hash
    assert np.array_equal(fa.params.attack, fb.params.attack)
    assert tr._base_rate(df, LEAGUE, trend_cfg, as_of) == tr._base_rate(later, LEAGUE, trend_cfg,
                                                                         as_of)  # fmt: skip


def test_c2_is_judged_against_the_league_base_rate(trend_cfg: Any) -> None:
    df = _frame()
    pts = _served(df, trend_cfg, NOW - timedelta(days=60))
    pred = tr.score(pts, {"b": df}, {"b": [LEAGUE]}, trend_cfg, {"b": "base_rate"})
    assert set(pred["group"]) == {"C2 vs base rate"}
    tab = tr.table(pred, NOW)
    g = tab.filter((pl.col("segment_type") == "group") & (pl.col("window") == "cumulative"))
    assert g.filter(pl.col("metric") == "1X2:log_loss")["rel"][0] < 0  # strength beats base


def test_the_forecast_scored_is_the_last_before_kickoff() -> None:
    w = World()
    kick = NOW - timedelta(days=1)
    mid = w.match(kick, "FT", home_goals_nt=1, away_goals_nt=0) - 100
    r0, r1 = _refit(w, kick - timedelta(days=5)), _refit(w, kick - timedelta(days=2))
    _project(w, r0, kick - timedelta(days=5), kick - timedelta(days=4), [mid])
    _project(w, r1, kick - timedelta(days=2), kick - timedelta(hours=1), [mid], shift=0.1)
    _project(w, r1, kick - timedelta(days=2), kick + timedelta(hours=1), [mid], shift=0.2)
    got = tr.served(w.s, BUNDLES, NOW - timedelta(days=7), NOW)
    assert len(got) == 1 and got[0].p[0] == pytest.approx(0.55)
    assert got[0].refit_as_of == kick - timedelta(days=2)
