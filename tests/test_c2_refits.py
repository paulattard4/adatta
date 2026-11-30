"""D78, the C2 half (docs/BEYOND_LEAGUES_PLAN.md "Results-triggered refits for
internationals and C2", acceptance items 1-2): D33's trigger rule on each C2 top flight, the
same in the backtest and live, no leakage, Monday refits unchanged, off until switched on."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from test_c2 import C2L, config, matches
from test_serve import AS_OF, World

from adatta.db import models
from adatta.eval import c2, harness
from adatta.model import c2_live, c2_refits

SAT0 = AS_OF - timedelta(days=2)


def at(day: int, hour: int, minute: int = 0) -> datetime:
    """Day 0 = Monday AS_OF."""
    return AS_OF + timedelta(days=day, hours=hour, minutes=minute)


def c2conf(bundles: dict[str, list[int]] | None = None) -> c2.C2Config:
    rounds = {lg: {"Regular Season": "regular", "Championship Round": "phase", "Final": "excluded"}
              for lg in (94, 95, 39, 40)}  # fmt: skip
    return c2.C2Config(second_tier_available="07-01", bundles=bundles or {"portugal": C2L},
                       rounds=rounds)  # fmt: skip


def with_midweek(league: int, weeks: range) -> pl.DataFrame:
    """C2 frame (top flight 94, second tier 95) plus, in some 2019 weeks, one pair of the
    league's sides meeting on Thursday and again on Sunday: a midweek block whose sides play
    before the next Monday."""
    df = matches()
    base = 0 if league == 39 else 10
    start = datetime(2019, 8, 7, 15, tzinfo=UTC)  # a Wednesday
    rows, mid = [], int(df["match_id"].max()) + 1  # type: ignore[arg-type]
    for w in weeks:
        for day in (1, 4):  # Thursday, Sunday
            rows.append({"match_id": mid, "league_id": league, "season": 2019,
                         "kickoff": start + timedelta(days=7 * w + day, hours=4),
                         "home": base + 1000, "away": base + 1001,
                         "round": "Regular Season - 2", "hg": 1, "ag": 0})  # fmt: skip
            mid += 1
    df = pl.concat([df, pl.DataFrame(rows, schema=df.schema)]).sort("kickoff", "match_id")
    df = df.with_columns(league_id=pl.col("league_id").replace_strict({39: 94, 40: 95}))
    return c2.annotate(df, C2L, c2conf(), config().result_available_after_hours)


# --------------------------------------------------------------------------- the grid


def test_second_tier_results_never_trigger_a_c2_refit() -> None:
    df, cfg = with_midweek(40, range(2, 6)), config()
    weekly = harness.refit_plan(df, cfg, [2019], 7)
    results = harness.refit_plan(df, cfg, [2019], 7, grid="results")
    assert [a for a, _, _ in weekly] == [a for a, _, _ in results]


def test_top_flight_midweek_blocks_trigger_without_leakage() -> None:
    df, cfg = with_midweek(39, range(2, 6)), config()
    kick, avail = df["kickoff"].to_list(), df["available_at"].to_list()
    lag = timedelta(hours=cfg.result_available_after_hours)
    weekly = harness.refit_plan(df, cfg, [2019], 7)
    plan = harness.refit_plan(df, cfg, [2019], 7, grid="results")
    triggers = [a for a, _, _ in plan if a != harness.week_start(a)]
    # two a week: the pair also plays the weekly Wednesday round (ends 23:00, so 02:00
    # Thursday), then Thursday night; both before Sunday's T-24h
    assert len(triggers) == 8 and all(t.weekday() == 3 for t in triggers)
    targets = np.concatenate([t for _, t, _ in plan])
    assert len(targets) == len(set(targets.tolist()))  # each target predicted once
    assert set(targets.tolist()) == set(np.concatenate([t for _, t, _ in weekly]).tolist())
    lg = df["league_id"].to_numpy()
    for as_of, tgt, train in plan:
        assert all(kick[j] + lag <= as_of and avail[j] <= as_of for j in train)
        assert (lg[tgt] == 94).all()


def test_walk_forward_takes_the_results_grid() -> None:
    df, cfg = with_midweek(39, range(2, 6)), config().model_copy(update={"refit_every_days": 7})
    w = c2_refits.grid_predictions(df, C2L, cfg, [2019], "weekly")
    r = c2_refits.grid_predictions(df, C2L, cfg, [2019], "results")
    assert r["as_of"].n_unique() > w["as_of"].n_unique()
    assert sorted(r["match_id"].to_list()) == sorted(w["match_id"].to_list())
    v = c2_refits.verdict(w, r)
    assert v["n_affected"] > 0 and {"affected", "all", "ece"} <= v.keys()
    # matches predicted from a Monday refit move only within L-BFGS's tolerance: each
    # walk_forward refit starts from the previous refit's optimum (test_c2_live)
    assert v["unaffected_max_diff"] < 5e-4


def test_verdict_reads_the_rule() -> None:
    mon, thu = datetime(2019, 9, 2, tzinfo=UTC), datetime(2019, 9, 5, 23, tzinfo=UTC)
    rng = np.random.default_rng(1)
    n = 400
    base = pl.DataFrame({
        "match_id": np.arange(n), "cold_start": np.zeros(n, bool),
        "hg": rng.poisson(1.4, n), "ag": rng.poisson(1.1, n),
        "p_home": np.full(n, 0.45), "p_draw": np.full(n, 0.27), "p_away": np.full(n, 0.28),
        "1X2:log_loss": rng.uniform(0.8, 1.2, n), "1X2:rps": rng.uniform(0.1, 0.3, n),
        "as_of": [mon] * n,
    })  # fmt: skip
    hit = pl.col("match_id") < 100
    better = base.with_columns(
        as_of=pl.when(hit).then(pl.lit(thu)).otherwise(pl.col("as_of")),
        **{m: pl.when(hit).then(pl.col(m) - 0.01).otherwise(pl.col(m))
           for m in ("1X2:log_loss", "1X2:rps")},
    )  # fmt: skip
    v = c2_refits.verdict(base, better)
    assert v["n_affected"] == 100 and v["passed"] and v["unaffected_max_diff"] == 0.0
    worse = better.with_columns(pl.when(hit).then(pl.col("1X2:rps") + 0.02)
                                .otherwise(pl.col("1X2:rps")).alias("1X2:rps"))  # fmt: skip
    assert not c2_refits.verdict(base, worse)["passed"]
    assert "match_id" not in c2_refits.markdown({**v, "trigger_refits": {"x": 1},
                                                 "per_bundle": {}})  # fmt: skip


# --------------------------------------------------------------------------- live


def _c2_row(w: World, cfg: harness.EvalConfig, bundle: str, as_of: datetime,
            status: str = "ok") -> None:  # fmt: skip
    w.s.add(models.ModelRun(
        model_name=c2_live.MODEL, component=c2_live.COMPONENT, status=status, created_at=as_of,
        as_of=as_of, window=c2_live.WINDOW, git_commit="x", config_hash=c2_live.config_hash(cfg),
        lockfile_hash="x", data_snapshot_hash="x", seed=0, manifest={"bundle": bundle},
    ))  # fmt: skip
    w.s.flush()


def test_live_refit_times_and_what_is_due(tmp_path: Path) -> None:
    w, cfg = World(tmp_path), c2_live.scoring_config()
    conf = c2conf({"test": [39, 40]})
    w.fixture(SAT0, home=1, away=2, status="FT")
    w.fixture(at(2, 19), home=1, away=3, status="FT")  # Wednesday
    w.fixture(at(3, 19), home=5, away=6, status="PST")  # postponed: not a match day
    w.fixture(at(5, 15), home=1, away=4)  # Saturday
    w.fixture(at(1, 19), league=40, home=5, away=6, status="FT")  # second tier: no trigger
    w.fixture(at(6, 15), league=40, home=5, away=6)
    w.s.commit()
    assert c2_refits.refit_times(w.s, cfg, conf, "test", at(2, 21, 59)) == [AS_OF]
    assert c2_refits.refit_times(w.s, cfg, conf, "test", at(2, 22)) == [AS_OF, at(2, 22)]
    assert c2_refits.due(w.s, cfg, conf, at(3, 9)) == [("test", AS_OF), ("test", at(2, 22))]
    _c2_row(w, cfg, "test", AS_OF)
    assert c2_refits.due(w.s, cfg, conf, at(3, 9)) == [("test", at(2, 22))]
    assert c2_refits.due(w.s, cfg, conf, at(3, 9), triggers=False) == []  # switched off
    _c2_row(w, cfg, "test", at(2, 22), status="failed")  # a failed refit is not retried
    assert c2_refits.due(w.s, cfg, conf, at(3, 9)) == []
    assert c2_refits.on_grid(w.s, cfg, conf, "test", at(2, 22))
    assert c2_refits.on_grid(w.s, cfg, conf, "test", AS_OF)
    assert not c2_refits.on_grid(w.s, cfg, conf, "test", at(2, 21))


def test_an_excluded_round_is_not_a_match_day(tmp_path: Path) -> None:
    w, cfg = World(tmp_path), c2_live.scoring_config()
    conf = c2conf({"test": [39, 40]})
    w.fixture(SAT0, home=1, away=2, status="FT")
    w.fixture(at(2, 19), home=1, away=3, status="FT", rnd="Final")  # excluded class
    w.fixture(at(5, 15), home=1, away=4)
    w.s.commit()
    assert c2_refits.refit_times(w.s, cfg, conf, "test", at(4, 0)) == [AS_OF]


def test_monday_keys_and_hash_are_unchanged() -> None:
    cfg = c2_live.scoring_config()
    assert c2_live.key("h", "portugal", AS_OF).endswith("/portugal/20261109.npz")
    assert c2_live.key("h", "portugal", at(2, 22)).endswith("/portugal/20261111T220000.npz")
    # the trigger code lives outside the hashed files (c2_live.py, dixon_coles.py, c2.py)
    assert "adatta/model/c2_refits.py" not in c2_live.CODE
    assert c2_live.config_hash(cfg) == c2_live.config_hash(c2_live.scoring_config())


def test_c2_trigger_refits_are_off_until_switched_on(monkeypatch: pytest.MonkeyPatch,
                                                     tmp_path: Path) -> None:  # fmt: skip
    from adatta import cli
    from adatta.model import live

    w = World(tmp_path)
    monkeypatch.setattr(live, "due", lambda *a, **k: [])
    monkeypatch.setattr(c2_refits, "due", lambda *a, **k: [("portugal", AS_OF),
                                                           ("portugal", at(2, 22))])  # fmt: skip
    monkeypatch.delenv("RESULTS_REFITS_C2", raising=False)
    assert not c2_refits.triggers_enabled()
    assert cli._refits_due(w.s)(at(3, 0)) == []
    monkeypatch.setenv("RESULTS_REFITS_C2", "on")
    # Mondays run on serve.yml's schedule; only a trigger dispatches
    assert cli._refits_due(w.s)(at(3, 0)) == ["c2 portugal 20261111T220000"]
