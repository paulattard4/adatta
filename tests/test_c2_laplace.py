"""D125: Laplace draws around Phase 1a's point fits (adatta.model.laplace) and their dev check
(adatta.eval.c2_laplace)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from test_c2 import C2L, c2_matches, config

from adatta.eval import c2_laplace, harness, metrics
from adatta.model import c2_live, laplace
from adatta.model import dixon_coles as dc


def _week(n: int = 0) -> tuple[pl.DataFrame, harness.EvalConfig, datetime]:
    df, cfg = c2_matches(), config().model_copy(update={"max_goals": 12})
    plan = harness.refit_plan(df, cfg, [2019], 7)
    return df, cfg, plan[n][0]


def test_the_training_rows_are_fit_as_ofs() -> None:
    df, cfg, as_of = _week(5)
    fit = c2_live.fit_as_of(df, C2L, cfg, as_of, "portugal")
    d = laplace.training(df, C2L, cfg, as_of)
    again, x = dc.fit(d)
    assert np.allclose(laplace.pack(fit.params), x, atol=1e-9)
    assert len(d.home) == fit.n_train
    # at the optimum the gradient is ~0, and the Hessian is symmetric and positive definite
    h = laplace.hessian(x, d)
    assert np.allclose(h, h.T) and np.linalg.eigvalsh(h).min() > 0


def test_draws_are_reproducible_centred_and_scaled() -> None:
    x = np.array([0.2, -0.1, 0.05])
    h = np.diag([400.0, 100.0, 2500.0])
    a, ja = laplace.draws(x, h, np.random.default_rng(1), n=20000)
    b, _ = laplace.draws(x, h, np.random.default_rng(1), n=20000)
    assert np.array_equal(a, b) and ja == 0.0
    assert np.allclose(a.mean(axis=0), x, atol=3e-3)
    assert np.allclose(a.var(axis=0), laplace.SCALE / np.diag(h), rtol=0.05)
    assert np.abs(a[:, -1]).max() <= dc.RHO_BOUND
    _, jitter = laplace.draws(x, np.diag([400.0, 0.0, 1.0]), np.random.default_rng(1), n=5)
    assert jitter > 0  # a singular Hessian is made positive definite and reported
    with pytest.raises(ValueError):
        laplace.draws(x, np.diag([1.0, -5.0, 1.0]), np.random.default_rng(1), n=5)


def test_the_served_matrix_keeps_the_point_fits_1x2_and_moves_the_goals() -> None:
    df, cfg, as_of = _week(10)
    lap = laplace.laplace(df, C2L, cfg, as_of, "portugal")
    same = laplace.laplace(df, C2L, cfg, as_of, "portugal")
    assert np.array_equal(lap.xs, same.xs)  # the same refit gets the same draws
    teams = [int(t) for t in lap.fit.team_ids[:4]]
    for home, away in ((teams[0], teams[1]), (teams[2], -12345)):  # -12345: no history
        point, _ = lap.fit.matrix(home, away, C2L[0], cfg.max_goals)
        m = lap.matrix(home, away, C2L[0], cfg.max_goals)
        assert m.sum() == pytest.approx(1.0)
        a, b = metrics.markets(m), metrics.markets(point)
        assert np.allclose(a["1X2"], b["1X2"], atol=1e-12)
        assert not np.allclose(a["OU2.5"], b["OU2.5"], atol=1e-6)  # the goals do move


def test_keep_1x2_rescales_each_result_block() -> None:
    rng = np.random.default_rng(0)
    m, point = rng.random((5, 5)), rng.random((5, 5))
    m, point = m / m.sum(), point / point.sum()
    out = laplace.keep_1x2(m, point)
    i, j = np.indices(m.shape)
    for mask in (i > j, i == j, i < j):
        assert out[mask].sum() == pytest.approx(point[mask].sum())
        assert np.allclose(out[mask] / out[mask].sum(), m[mask] / m[mask].sum())


def test_the_draws_ignore_scores_not_final_by_the_as_of() -> None:
    df, cfg, as_of = _week(8)
    lap = laplace.laplace(df, C2L, cfg, as_of, "portugal")
    assert not c2_laplace.leaks(lap, df, "portugal", C2L)
    early = df.with_columns(  # a score final by the as-of does move them
        hg=pl.when(pl.col("kickoff") < as_of - timedelta(days=30))
        .then(pl.col("hg") + 3).otherwise(pl.col("hg"))
    )  # fmt: skip
    moved = laplace.laplace(early, C2L, cfg, as_of, "portugal")
    assert not np.array_equal(lap.xs, moved.xs)


def test_judge_applies_route_2t_the_league_limit_and_d85() -> None:
    rng = np.random.default_rng(3)
    n = 400
    hg, ag = rng.poisson(1.5, n), rng.poisson(1.2, n)
    p_over, p_btts = rng.uniform(0.35, 0.7, n), rng.uniform(0.35, 0.7, n)
    rows = []
    for k in range(n):
        for model, shift in (("point", 0.0), ("laplace", -0.002)):
            rows.append({"match_id": k, "league_id": 94 if k % 2 else 88, "season": 2022,
                         "model": model, "hg": int(hg[k]), "ag": int(ag[k]),
                         "p_home": 0.45, "p_draw": 0.27, "p_over": float(p_over[k]),
                         "p_btts": float(p_btts[k]), "1X2:log_loss": 1.0, "1X2:rps": 0.2,
                         "OU2.5:log_loss": 0.69 + shift + 0.001 * rng.standard_normal(),
                         "BTTS:log_loss": 0.69, "total:crps": 0.9 + shift})  # fmt: skip
    v = c2_laplace.judge(pl.DataFrame(rows))
    got = {c["check"]: c["pass"] for c in v["checks"]}
    assert got["1 OU2.5:log_loss"] and got["1 total:crps"] and got["1 1X2 identical"]
    assert got["2 league 94 OU2.5:log_loss"] and "3 D85 over" in got
    worse = pl.DataFrame(rows).with_columns(
        pl.when(pl.col("model") == "laplace").then(pl.col("total:crps") + 0.01)
        .otherwise(pl.col("total:crps")).alias("total:crps")
    )  # fmt: skip
    bad = {c["check"]: c["pass"] for c in c2_laplace.judge(worse)["checks"]}
    assert not bad["1 total:crps"]
    moved = pl.DataFrame(rows).with_columns(
        pl.when(pl.col("model") == "laplace").then(pl.col("p_home") + 1e-6)
        .otherwise(pl.col("p_home")).alias("p_home")
    )  # fmt: skip
    assert not {c["check"]: c["pass"] for c in c2_laplace.judge(moved)["checks"]}["1 1X2 identical"]


def test_dev_refuses_holdout_seasons_and_mondays(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        next(c2_laplace.steps("portugal", C2L, c2_matches(), [2024]))
    with pytest.raises(SystemExit, match="Monday"):
        c2_laplace.dev(tmp_path, now=datetime(2026, 12, 14, tzinfo=UTC))


def _live_rows(btts: dict[int, tuple[float, float]], n: int = 300) -> pl.DataFrame:
    """Both arms per match; Laplace a little better on O/U 2.5 and CRPS, its BTTS log loss
    moved per league by (mean, sd)."""
    rng = np.random.default_rng(11)
    rows = []
    for lg, (shift, sd) in btts.items():
        for k in range(n):
            hg, ag = int(rng.poisson(1.5)), int(rng.poisson(1.2))
            p_over, p_btts = float(rng.uniform(0.35, 0.7)), float(rng.uniform(0.35, 0.7))
            noise = 0.001 * rng.standard_normal()
            move = shift + sd * rng.standard_normal()
            for model in ("point", "laplace"):
                lap = model == "laplace"
                rows.append({"match_id": lg * 10_000 + k, "league_id": lg, "season": 2027,
                             "model": model, "hg": hg, "ag": ag, "p_home": 0.45,
                             "p_draw": 0.27, "p_over": p_over, "p_btts": p_btts,
                             "1X2:log_loss": 1.0, "1X2:rps": 0.2,
                             "OU2.5:log_loss": 0.69 + (noise - 0.002 if lap else 0.0),
                             "BTTS:log_loss": 0.69 + (move if lap else 0.0),
                             "total:crps": 0.9 - (0.002 if lap else 0.0)})  # fmt: skip
    return pl.DataFrame(rows)


def test_d164_o28_judges_a_league_credibly_worse_alone() -> None:
    from adatta.model import c2_laplace_live as cl

    gate = cl.gate()
    assert gate["league_rule"] == "credible_alone"
    # 88: BTTS 4% worse, every match; 144: 2% worse on average but too noisy to be credible
    pred = _live_rows({94: (0.0, 0.0), 88: (0.03, 0.001), 144: (0.015, 0.5)})
    v = c2_laplace.judge_live(pred, gate)
    assert v["dropped_leagues"] == [88] and v["judged_leagues"] == [94, 144]
    got = {c["check"]: c["pass"] for c in v["checks"]}
    assert not got["2 league 88 BTTS:log_loss"] and got["2 league 144 BTTS:log_loss"]
    assert v["pass"] and v["n"] == 600  # checks 1 and 3 on 94 and 144 only
    old = c2_laplace.judge_live(pred, {**gate, "league_rule": None})  # the gate as first written
    assert not old["pass"] and old["dropped_leagues"] == []


def test_o28_reads_o17s_level_for_the_leagues_it_judged(tmp_path: Path) -> None:
    import json

    from adatta.adapters.storage import LocalStore
    from adatta.model import c2_laplace_live as cl

    gate, store = cl.gate(), LocalStore(tmp_path)
    assert c2_laplace.eight_level(store, gate) == set()
    store.put("goal_level/look1.json", json.dumps(
        {"verdicts": {"eight": {"pass": False}}}).encode())  # fmt: skip
    assert c2_laplace.eight_level(store, gate) == set()
    passed = {"verdicts": {"eight": {"pass": True, "judged_leagues": [94, 88, 1]}}}
    store.put("goal_level/look2.json", json.dumps(passed).encode())
    assert c2_laplace.eight_level(store, gate) == {94, 88}


def test_o28_is_read_once_on_or_after_read_on(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="read once"):
        c2_laplace.read("x", tmp_path, now=datetime(2028, 1, 7, 23, tzinfo=UTC))


def test_d167_steps_score_holdout_seasons_only_with_a_reads_key() -> None:
    df = c2_matches((2022, 2023, 2024))
    with pytest.raises(SystemExit, match="dev seasons only"):
        next(c2_laplace.steps("portugal", C2L, df, [2024]))
    lap, targets, *_ = next(c2_laplace.steps("portugal", C2L, df, [2024],
                                             harness.HoldoutKey("7", "c2")))  # fmt: skip
    assert set(targets["season"].to_list()) == {2024} and lap.fit.as_of.year == 2024


def test_d167_the_holdout_read_is_registered_first_and_read_once(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    import itertools
    from types import SimpleNamespace

    from adatta.adapters.storage import LocalStore
    from adatta.eval import c2
    from adatta.eval import holdout as ho
    from adatta.model import backtest as bt

    store, df, real = LocalStore(tmp_path / "store"), c2_matches(), c2_laplace.steps
    seen: list[tuple[list[int], harness.HoldoutKey | None]] = []

    def fake(bundle: str, leagues: list[int], d: pl.DataFrame, seasons: list[int],
             key: harness.HoldoutKey | None = None) -> object:  # fmt: skip
        seen.append((seasons, key))
        return itertools.islice(real(bundle, leagues, d, [2019]), 8)  # dev rows stand in

    monkeypatch.setattr(c2_laplace, "steps", fake)
    monkeypatch.setattr(c2, "load_config", lambda: SimpleNamespace(bundles={"portugal": None}))
    monkeypatch.setattr(c2, "leagues_of", lambda *a: C2L)
    monkeypatch.setattr(bt, "_load", lambda leagues: df)
    monkeypatch.setattr("adatta.eval.baseline._git_sha", lambda: "abc")
    now, out = datetime(2026, 12, 29, tzinfo=UTC), tmp_path / "out"
    with pytest.raises(harness.HoldoutLocked, match="unopened"):
        c2_laplace.holdout("7", out, now, store)
    ho.claim(store, "p1b", "phase1b_strength_open_xg", "abc")  # D30: Phase 1b's comes first
    ho.claim(store, "first", "phase1b_strength_open_xg", "abc", opening="c2")
    v = c2_laplace.holdout("7", out, now, store)
    assert v["register"] == "O59" and v["read"]["rank"] == 1 and v["read"]["interval"] == 0.95
    assert set(v["read"]["models"]) == {"phase1a_c2", "phase1a_c2_laplace"}
    assert seen[0][0] == [2024, 2025] and seen[0][1] is not None and seen[0][1].opening == "c2"
    names = {str(c["check"]) for c in v["checks"]}
    assert {"4 Hessian", "5 leakage", "1 OU2.5:log_loss", "1 1X2 identical"} <= names
    assert (out / "verdict.json").exists()
    with pytest.raises(SystemExit, match="never re-read"):
        c2_laplace.holdout("7", out, now, store)
    with pytest.raises(SystemExit, match="Monday"):
        c2_laplace.holdout("8", out, datetime(2026, 12, 28, tzinfo=UTC), store)


def test_d167_the_claim_refuses_a_gate_at_the_wrong_interval(tmp_path: Path) -> None:
    from adatta.adapters.storage import LocalStore
    from adatta.eval import holdout as ho

    store = LocalStore(tmp_path)
    ho.claim(store, "p1b", "phase1b_strength_open_xg", "abc")
    ho.claim(store, "first", "phase1b_strength_open_xg", "abc", opening="c2")
    for i in range(3):
        ho.claim_reread(store, "c2", f"c{i}", f"r{i}", f"m{i}", "abc")
    with pytest.raises(SystemExit, match="the gate is wrong"):
        c2_laplace.claim_holdout(store, "9", "abc", c2_laplace.holdout_gate())
