"""Phase 6 wave A (D103 (g)): the live Phase 1a refit is the model the holdout scored, under
wave A's availability rules, and only champion leagues count."""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from test_c2 import C2L, c2_matches, config
from test_c2_live import _one_week, _weeks

from adatta.eval import harness, p6a
from adatta.model import c2_live, p6a_live


def _p6a_frame() -> tuple[pl.DataFrame, p6a.P6aConfig]:
    """C2's synthetic two-tier bundle, re-scoped by wave A's rules (the second tier
    refreshed on 1 January, as Norway's and Sweden's)."""
    conf = p6a.P6aConfig(second_tier_available="07-01",
                         second_tier_by_league={C2L[1]: "01-01"},
                         bundles={"x": C2L}, rounds={}, targets={})  # fmt: skip
    df = c2_matches().drop("target", "available_at")
    return p6a.annotate(df, "x", conf, 3.0), conf


def test_live_refit_reproduces_the_scored_phase1a_to_1e9() -> None:
    df, _ = _p6a_frame()
    cfg = config().model_copy(update={"max_goals": 20})
    sel = cfg.phase1a_selected
    for week in _weeks(df, cfg, 3):
        ref = harness.walk_forward(_one_week(df, week), C2L, cfg, sel.half_life_days, [2019],
                                   ("dixon_coles",), sel.team_prior_sd)  # fmt: skip
        fit = c2_live.fit_as_of(df, C2L, cfg, week, "x")
        assert fit.n_train == int(ref["n_train"][0])
        for r in ref.iter_rows(named=True):
            m, _ = fit.matrix(r["home"], r["away"], r["league_id"], cfg.max_goals)
            i, j = np.indices(m.shape)
            got = (m[i > j].sum(), np.trace(m), m[i < j].sum())
            assert np.allclose(got, (r["p_home"], r["p_draw"], r["p_away"]), rtol=0, atol=1e-9)


def test_a_history_only_tier_trains_after_its_refresh() -> None:
    df, conf = _p6a_frame()
    second = df.filter(pl.col("league_id") == C2L[1])
    row = second.row(0, named=True)
    assert not row["target"]
    expect = max(row["kickoff"] + timedelta(hours=3), conf.loaded(C2L[1], row["season"]))
    assert row["available_at"] == expect
    assert conf.loaded(C2L[1], 2019) == datetime(2020, 1, 1, tzinfo=UTC)


def test_markets_are_the_ninety_minute_ones_only() -> None:
    from adatta.sim import p6a_serve, serve

    df, _ = _p6a_frame()
    cfg = config().model_copy(update={"max_goals": 20})
    week = _weeks(df, cfg, 1)[0]
    fit = c2_live.fit_as_of(df, C2L, cfg, week, "x")
    r = df.filter(pl.col("target")).row(0, named=True)
    f = serve.Fixture(r["match_id"], r["kickoff"], r["league_id"], r["home"], r["away"], 2019)
    probs, tail = p6a_serve.markets(fit, f, cfg.max_goals)
    assert {k[0] for k in probs} <= {"1X2", "OU", "BTTS"} and tail < p6a_live.TAIL_MAX
    assert sum(probs[("1X2", None, k)] for k in serve.RESULTS) == pytest.approx(1.0, abs=1e-12)


def test_baseline_families_keep_c2_first_and_serve_wave_a_champions_only() -> None:
    from types import SimpleNamespace

    from adatta.sim import c2_serve as cs

    fams = cs.families()
    assert [f.name for f in fams] == [
        "c2",
        "p6a",
        "p6b",
        "wclub",
        "p6c",
        "youth",
        "p6d",
        "p6e",
        "tier2",
    ]
    assert fams[0] is cs.C2
    assert cs.C2.model == c2_live.MODEL and fams[1].model == p6a_live.MODEL
    conf = p6a.load_config()
    champs = {41: SimpleNamespace(), 197: SimpleNamespace()}  # League Two, Malta: rejected
    fam = cs.Family(**{**fams[1].__dict__, "champions": lambda s: champs})
    _, bundle_of, _ = fam.served(None)  # type: ignore[arg-type]
    assert bundle_of == {41: "england_lower", 197: "greece"}
    assert conf.targets_of("england_lower") == [41, 42]  # 42 is a target, not a champion


def test_the_edge_test_leaves_wave_a_out() -> None:
    from datetime import timedelta as td

    from adatta.edge import clv, gate
    from adatta.eval import p6b, p6c, p6d, p6e, wclub, youth

    g = gate.load()
    wave_a = {lg for ls in p6a.load_config().bundles.values() for lg in ls
              if lg not in (198, 494, 208, 319, 104, 114, 211, 374, 284, 287)}  # fmt: skip
    wave_b = {ls[0] for ls in p6b.load_config().bundles.values()}  # D108 (h)
    women = {ls[0] for ls in wclub.load_config().bundles.values()}  # D119 (g), 2026-12-19
    wave_c = {lg for b in p6c.load_config().bundles for lg in p6c.load_config().targets_of(b)}
    young = {ls[0] for ls in youth.load_config().bundles.values()}  # D121 (h), 2026-12-19
    d = p6d.load_config()
    wave_d = {lg for b in d.bundles for lg in d.targets_of(b)}  # D120 (h), 2026-12-19
    e = p6e.load_config()
    wave_e = {lg for b in e.bundles for lg in e.targets_of(b)}  # D120 (h), 2026-12-20
    from adatta.model import tier2_live

    second = {lg for x in tier2_live.load_config().division_of.values() for lg in x.second}
    assert len(second) == 70  # D152, 2026-12-23: every judged division, every group
    from adatta.config import load_competitions

    cups = {c.league_id for c in load_competitions("config/baseline_cups.yml")}  # D158 part 5
    assert len(cups) == 78
    every = wave_a | wave_b | women | wave_c | young | wave_d | wave_e | second | cups
    assert set(g.exclude_leagues) == every
    assert len(g.exclude_leagues) == 280
    # D158, 2026-12-25: the internationals' over/under and BTTS, served since 2026-12-24
    assert dict(g.exclude_markets) == {"national": ("OU2.5", "BTTS")}
    k = g.window_from + td(days=1)
    sels = [clv.Selection(match_id=m, kickoff=k, milestone=g.milestone, generated_at=k,
                          source=g.close, market="1X2", selection="home", ours=0.5,
                          width=None, decision_p=0.45, odds=2.1, books=5, close_p=None,
                          close_books=0, won=None) for m in (1, 2, 3)]  # fmt: skip
    fc = [(m, "1X2", "home", 0.5, True) for m in (1, 2, 3)]
    keep, keep_fc = gate.population(sels, fc, {2})
    assert [x.match_id for x in keep] == [1, 3] and [r[0] for r in keep_fc] == [1, 3]
    assert gate.progress(keep, g, k)["matches"] == 2
    ou = [dataclasses.replace(x, market="OU2.5", selection="over") for x in sels]
    fc_ou = [(m, "OU2.5", "over", 0.5, True) for m in (1, 2, 3)]
    keep, keep_fc = gate.population(sels + ou, fc + fc_ou, set(), frozenset({(3, "OU2.5")}))
    assert sorted((x.match_id, x.market) for x in keep) == [
        (1, "1X2"),
        (1, "OU2.5"),
        (2, "1X2"),
        (2, "OU2.5"),
        (3, "1X2"),
    ]
    assert (3, "OU2.5", "over", 0.5, True) not in keep_fc and len(keep_fc) == 5


def _shadow_week(n: int = 2) -> tuple[pl.DataFrame, harness.EvalConfig, list[datetime]]:
    df, _ = _p6a_frame()
    return df, config().model_copy(update={"max_goals": 20}), _weeks(df, config(), n)


def _fixtures(df: pl.DataFrame) -> list[Any]:
    from adatta.sim import serve

    return [
        serve.Fixture(
            r["match_id"], r["kickoff"], r["league_id"], r["home"], r["away"], r["season"]
        )
        for r in df.filter(pl.col("target")).iter_rows(named=True)
    ]


def test_shadow_forecasts_are_the_holdouts_two_models_to_1e12() -> None:
    """D105: the stored forecasts are Phase 1a's and the base rates the holdout scored, for
    the retested leagues' fixtures of the refit's week that have not kicked off."""
    from adatta.sim import p6a_serve

    df, cfg, weeks = _shadow_week(3)
    sel = cfg.phase1a_selected
    for week in weeks:
        ref = harness.walk_forward(_one_week(df, week), C2L, cfg, sel.half_life_days, [2019],
                                   ("dixon_coles", "base_rate"), sel.team_prior_sd)  # fmt: skip
        fit = c2_live.fit_as_of(df, C2L, cfg, week, "x")
        rows = p6a_serve.shadow_forecasts(fit, _fixtures(df), df, cfg, [C2L[0]],
                                          week - timedelta(seconds=1))  # fmt: skip
        mine = ref.filter(pl.col("league_id") == C2L[0])
        assert len(rows) == mine.height // 2 > 0
        got = {r["match_id"]: r for r in rows}
        for r in mine.iter_rows(named=True):
            f = got[r["match_id"]]
            assert f["cold_start"] == r["cold_start"]
            p = f[r["model"]]
            assert np.allclose([*p["1X2"], p["OU2.5"][0], p["BTTS"][0]],
                               [r["p_home"], r["p_draw"], r["p_away"], r["p_over25"],
                                r["p_btts"]], rtol=0, atol=1e-12)  # fmt: skip
        later = p6a_serve.shadow_forecasts(
            fit,
            _fixtures(df),
            df,
            cfg,
            [C2L[0]],
            max(datetime.fromisoformat(r["kickoff"]) for r in rows),
        )
        assert later == []  # nothing that has kicked off


def test_the_retest_scores_the_latest_forecast_stored_before_kickoff() -> None:
    """D105's judge: the latest forecast stored before kickoff, inside the window only, and
    the holdout's metrics on it."""
    from adatta.sim import p6a_serve

    df, cfg, (w1, w2) = _shadow_week(2)
    gate: dict[str, Any] = {
        **p6a_serve.retest_gate(),
        "leagues": [C2L[0]],
        "start": w1.isoformat(),
        "end": (w2 + timedelta(days=7)).isoformat(),
    }
    pay: list[dict[str, Any]] = []
    for w in (w1, w2):
        fit = c2_live.fit_as_of(df, C2L, cfg, w, "x")
        now = w - timedelta(seconds=1)
        pay.append({"as_of": w.isoformat(), "written_at": now.isoformat(),
                    "forecasts": p6a_serve.shadow_forecasts(fit, _fixtures(df), df, cfg,
                                                            [C2L[0]], now)})  # fmt: skip
    res = df.select("match_id", "kickoff", "hg", "ag")
    rows = p6a.retest_rows(pay, res, gate)
    n = sum(len(p["forecasts"]) for p in pay)
    assert rows.height == 2 * n and set(rows["model"]) == {"dixon_coles", "base_rate"}
    # a copy of week 2's file stored late: its matches had kicked off, so it changes nothing
    late = {
        **pay[1],
        "as_of": (w2 + timedelta(days=1)).isoformat(),
        "written_at": (w2 + timedelta(days=8)).isoformat(),
    }
    assert p6a.retest_rows([*pay, late], res, gate).equals(rows)
    # a match forecast in both weeks is scored from the later refit
    moved = {**pay[0], "forecasts": pay[0]["forecasts"] + pay[1]["forecasts"][:1]}
    again = p6a.retest_rows([moved, pay[1]], res, gate)
    mid = pay[1]["forecasts"][0]["match_id"]
    assert again.filter(pl.col("match_id") == mid)["as_of"].unique().to_list() == [w2]
    # outside the window: nothing
    shut = {**gate, "end": w1.isoformat()}
    assert p6a.retest_rows(pay, res, shut).height == 0
    for m in ("1X2:log_loss", "1X2:rps", "OU2.5:log_loss", "BTTS:log_loss"):
        assert rows[m].null_count() == 0  # every metric the gate reads


def test_the_retest_gate_is_the_holdouts_on_the_four_leagues() -> None:
    import yaml

    from adatta.sim import p6a_serve

    g = p6a_serve.retest_gate()
    hold = yaml.safe_load(Path(p6a.GATE_FILE).read_text())["p6a_gate"]
    for k in (
        "model",
        "comparator",
        "paired_interval",
        "metrics",
        "segment_metrics",
        "max_segment_rel_worse",
        "calibration",
    ):
        assert g[k] == hold[k]
    assert g["leagues"] == [42, 393, 392, 207] and g["opening"] != hold["opening"]
    assert (g["start"], g["end"]) == ("2026-12-07T00:00:00Z", "2028-07-01T00:00:00Z")
    conf = p6a.load_config()
    retested = [b for b in conf.bundles if p6a_serve.retest_leagues(conf, b, g)]
    assert retested == ["england_lower", "malta", "switzerland"]


def test_the_confidence_panel_names_each_bundles_tiers() -> None:
    """Every baseline bundle is a top flight and its second tier, except England's lower one
    (League One and League Two), which the panel names as the third and fourth tiers."""
    import yaml

    from adatta.api import c2 as c2api
    from adatta.eval import c2

    files = ("config/c2_competitions.yml", "config/p6a_competitions.yml",
             "config/p6a_history.yml", "config/tier3_competitions.yml")  # fmt: skip
    rows = [c for f in files for c in yaml.safe_load(Path(f).read_text())["competitions"]]
    tier = {int(c["league_id"]): int(c["tier"]) for c in rows if c.get("tier")}
    bundles = {**c2.load_config().bundles, **p6a.load_config().bundles}
    for b, leagues in bundles.items():
        top = tier[leagues[0]]
        expect = "third and fourth tiers" if top == 3 else "top flight and second tier"
        assert top in (1, 3) and c2api.tiers(b) == expect, b
