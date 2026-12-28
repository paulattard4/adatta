"""D123 A without PyMC: the walk's months, its spec and hash, the leakage check and the dev
judging (adatta/model/goal_walk.py, adatta/eval/goal_walk.py)."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from test_backtest import LEAGUES, matches

from adatta.adapters.storage import LocalStore
from adatta.eval import goal_walk as egw
from adatta.eval import harness
from adatta.eval import holdout as ho
from adatta.model import backtest as bt
from adatta.model import goal_walk as gw
from adatta.model import team_strength as ts


def _fd(as_of: datetime) -> ts.FitData:
    return ts.prepare(matches(), LEAGUES, as_of, 1095, 3.0)


def test_months_follow_the_steps_thursdays() -> None:
    as_of = datetime(2019, 10, 7, tzinfo=UTC)  # a Monday
    fd = _fd(as_of)
    month, n = gw.month_index(fd)
    assert len(month) == fd.n_steps and month[0] == 0
    assert np.all(np.diff(month) >= 0) and np.all(np.diff(month) <= 1)
    for s in (0, fd.n_steps // 2, fd.n_steps - 1):
        mid = fd.start + timedelta(days=7 * s + 3)
        first = fd.start + timedelta(days=3)
        assert month[s] == (mid.year - first.year) * 12 + mid.month - first.month
    assert n == month[-1] + 1
    # the as-of's step: Monday 7 October, its Thursday in October
    last = fd.start + timedelta(days=7 * (fd.n_steps - 1) + 3)
    assert (last.year, last.month) == (2019, 10)


def test_a_straddling_week_takes_its_thursdays_month() -> None:
    fd = _fd(datetime(2019, 9, 30, tzinfo=UTC))  # Monday 30 September: Thursday 3 October
    month, _ = gw.month_index(fd)
    assert month[-1] == month[-2] + 1


def test_the_walk_is_built_on_p_only() -> None:
    cfg = harness.load_config()
    p = replace(bt.production_spec(cfg), goal_walk=True)
    gw.check_spec(p)
    for bad in (replace(p, shifts=True), replace(p, xg=False), replace(p, groups=("rest",)),
                replace(p, structure="independent"), replace(p, warm=True)):  # fmt: skip
        with pytest.raises(ValueError):
            gw.check_spec(bad)


def test_the_walk_has_its_own_hash_and_p_keeps_its_own() -> None:
    cfg = harness.load_config()
    p = bt.production_spec(cfg)
    w = replace(p, goal_walk=True)
    assert bt.fit_hash(w) != bt.fit_hash(p)
    assert bt.fit_hash(replace(w, walk_scale=2.0)) != bt.fit_hash(w)
    # a spec without the walk ignores walk_scale, so P's cached refits stay valid
    assert bt.config_hash(replace(p, walk_scale=2.0)) == bt.config_hash(p)
    assert w.model_name == "phase1b_strength_open_xg_gw"
    assert replace(w, walk_scale=0.5).model_name == "phase1b_strength_open_xg_gw_w0.5"
    assert egw.load_gate()["model"] == w.model_name
    assert egw.load_gate()["reference_model"] == p.model_name


def test_no_leak_when_late_scores_change() -> None:
    df = matches()
    rng = np.random.default_rng(1)
    df = df.with_columns(xg_home=pl.Series(rng.gamma(4, 0.35, df.height)),
                         xg_away=pl.Series(rng.gamma(4, 0.3, df.height)))  # fmt: skip
    as_of = datetime(2019, 3, 4, tzinfo=UTC)
    assert not gw.leaks(df, LEAGUES, as_of, 1095, 3.0)


def test_a_window_that_reads_a_late_score_is_a_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    df = matches()
    as_of = datetime(2019, 3, 4, tzinfo=UTC)
    real = ts.prepare

    def leaky(d: pl.DataFrame, leagues: list[int], a: datetime, lb: int, lag: float
              ) -> ts.FitData:  # fmt: skip
        return real(d, leagues, a + timedelta(days=7), lb, lag)  # reads a week too far

    monkeypatch.setattr(ts, "prepare", leaky)
    assert gw.leaks(df, LEAGUES, as_of, 1095, 3.0)


def _part(n: int, shift: float, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = datetime(2020, 1, 6, tzinfo=UTC)
    hg, ag = rng.poisson(1.5, n), rng.poisson(1.2, n)
    base = {m: rng.uniform(0.5, 1.5, n) for m in egw.SCORES}
    return pl.DataFrame({
        "match_id": np.arange(n), "as_of": [t0 + timedelta(weeks=int(i) // 10) for i in range(n)],
        "league_id": np.where(np.arange(n) % 2 == 0, 39, 40), "season": 2019,
        "hg": hg, "ag": ag, "cold_start": np.arange(n) % 20 == 0,
        "p_over25": rng.uniform(0.3, 0.7, n), "p_btts": rng.uniform(0.3, 0.7, n),
        **{m: v * (1 + shift) for m, v in base.items()},
        "refit_rhat_max": 1.005, "refit_ess_bulk_min": 900.0, "refit_ess_tail_min": 900.0,
        "refit_divergences": 0.0,
    })  # fmt: skip


def test_the_pairing_refuses_different_targets() -> None:
    w, p = _part(200, 0.0, 3), _part(200, 0.0, 3)
    with pytest.raises(SystemExit):
        egw.pair(w.head(150), p, "england 2019")
    flipped = p.with_columns(cold_start=~pl.col("cold_start"))
    with pytest.raises(SystemExit):
        egw.pair(w, flipped, "england 2019")
    assert egw.pair(w, p, "england 2019").height == 200


def test_a_uniform_gain_passes_checks_1_to_4_and_a_loss_fails() -> None:
    gate = egw.load_gate()
    p = _part(4000, 0.0, 3)
    good = egw.pair(_part(4000, -0.01, 3), p, "x").filter(~pl.col("cold_start"))
    checks = {c["check"]: c for c in egw.judge(good, gate)}
    for name in ("1 total:crps", "1 OU2.5:log_loss", "2 1X2:log_loss", "2 1X2:rps",
                 "3 BTTS:log_loss", "4 league 39 OU2.5:log_loss"):  # fmt: skip
        assert checks[name]["pass"], name
    assert checks["1 OU2.5:log_loss"]["rel"] == pytest.approx(-0.01)
    bad = egw.pair(_part(4000, 0.02, 3), p, "x").filter(~pl.col("cold_start"))
    checks = {c["check"]: c for c in egw.judge(bad, gate)}
    assert not checks["1 OU2.5:log_loss"]["pass"] and not checks["2 1X2:rps"]["pass"]
    assert not checks["4 league 40 1X2:log_loss"]["pass"]


def _audit(bundle: str, season: int, ok: bool = True) -> dict[str, object]:
    return {"bundle": bundle, "season": season, "as_of": "2020-01-06", "sigma_level": {},
            "checks": [
                {"name": "rhat", "passed": False, "value": 1.02, "blocking": True},
                {"name": "identifiability 39", "passed": ok, "value": 0.3, "blocking": True},
                {"name": "ppc 39 total_dispersion", "passed": False, "value": 0.01,
                 "blocking": False},
            ]}  # fmt: skip


def test_check_6_reads_the_refits_and_every_audit() -> None:
    gate = egw.load_gate()
    w = egw.refits(_part(200, 0.0, 3).with_columns(refit_ident_corr_max=0.4), "england")
    p = egw.refits(_part(200, 0.0, 3), "england")
    audits = [_audit(b, s) for b in gate["bundles"] for s in gate["seasons"]]
    out = {c["check"]: c for c in egw.inference(w, p, audits, gate)}
    assert out["6 refits passing the gates"]["pass"]
    assert out["6 identifiability (every refit)"]["pass"]
    a = out["6 audit england 2019"]
    assert a["pass"] and a["warnings"] == ["ppc 39 total_dispersion"]  # R-hat: reported only
    with pytest.raises(SystemExit):
        egw.inference(w, p, audits[1:], gate)
    audits[0] = _audit(gate["bundles"][0], gate["seasons"][0], ok=False)
    out = {c["check"]: c for c in egw.inference(w, p, audits, gate)}
    assert not out[f"6 audit {gate['bundles'][0]} {gate['seasons'][0]}"]["pass"]
    slow = w.with_columns(refit_rhat_max=pl.when(pl.col("as_of") == pl.col("as_of").min())
                          .then(1.2).otherwise(1.005), refit_ident_corr_max=0.95)  # fmt: skip
    out = {c["check"]: c for c in egw.inference(slow, p, audits, gate)}
    assert not out["6 refits passing the gates"]["pass"]  # 1 of 20 refits: 5 points under P
    assert not out["6 identifiability (every refit)"]["pass"]


def test_the_redo_plan_covers_both_sides_in_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """D128: every failing refit of W2's run and of P's reference run, in jobs of at most
    REDO_CHUNK refits, in date order."""
    gate = egw.load_gate("config/goal_walk_dev2.yml")
    assert gate["model"] == "phase1b_strength_open_xg_gw_w2" and gate["walk_scale"] == 2.0
    slow = pl.col("as_of") < datetime(2020, 2, 24, tzinfo=UTC)  # the first 7 weekly refits

    def parts(store: object, run: str, model: str, b: str, s: int) -> pl.DataFrame:
        df = _part(200, 0.0, 3)
        if (run, b, s) == ("w2", "spain", 2022):
            return df.with_columns(refit_rhat_max=pl.when(slow).then(1.02).otherwise(1.005))
        if run == gate["reference_run"] and (b, s) == ("italy", 2019):
            return df.with_columns(refit_divergences=pl.when(slow).then(3.0).otherwise(0.0))
        return df

    monkeypatch.setattr(egw, "_parts", parts)
    plan = egw.redo_plan(None, gate, "w2", chunk=4)  # type: ignore[arg-type]
    assert [(e["side"], e["bundle"], e["season"], e["tag"]) for e in plan] == [
        ("w", "spain", 2022, "redo0"), ("w", "spain", 2022, "redo1"),
        ("p", "italy", 2019, "redo0"), ("p", "italy", 2019, "redo1"),
    ]  # fmt: skip
    assert plan[0]["only"].split(",") == ["2020-01-06", "2020-01-13", "2020-01-20", "2020-01-27"]
    assert plan[1]["only"].split(",") == ["2020-02-03", "2020-02-10", "2020-02-17"]
    assert plan[2]["model"] == gate["reference_model"]
    assert plan[0]["flags"] == "--goal-walk --walk-scale 2.0 --draws 4000 --target-accept 0.99"
    assert plan[2]["flags"] == "--draws 4000 --target-accept 0.99"


def test_the_redo_replaces_the_failing_refits_rows() -> None:
    base = _part(200, 0.0, 3)
    dates = {"2020-01-06", "2020-01-13"}
    day = pl.col("as_of").dt.date().cast(pl.Utf8)
    redo = base.filter(day.is_in(list(dates))).with_columns(
        refit_rhat_max=1.001, **{m: pl.col(m) * 0.5 for m in egw.SCORES}
    )
    out = egw.merge_redo(base, redo, dates, "x")
    assert out.height == base.height and out.select(egw.KEY).sort(egw.KEY).equals(
        base.select(egw.KEY).sort(egw.KEY)
    )
    assert out.filter(pl.col("redone")).height == 20
    assert (out.filter(pl.col("redone"))["refit_rhat_max"] == 1.001).all()
    assert out.filter(~pl.col("redone"))["refit_rhat_max"].to_list() == [1.005] * 180
    with pytest.raises(SystemExit, match="wanted"):
        egw.merge_redo(base, redo, dates | {"2020-01-20"}, "x")
    with pytest.raises(SystemExit, match="other targets"):
        egw.merge_redo(base, redo.head(15), dates, "x")


def test_a_gate_with_a_redo_needs_the_redo_run() -> None:
    with pytest.raises(SystemExit, match="needs --redo"):
        egw.dev("1", None, gate_file="config/goal_walk_dev2.yml")  # type: ignore[arg-type]
    with pytest.raises(SystemExit, match="takes no --redo"):
        egw.dev("1", None, redo="2")  # type: ignore[arg-type]


def test_o33_looks_use_d135s_credible_check_4_and_their_own_interval() -> None:
    gate = egw.load_live_gate()
    p = _part(4000, 0.0, 3)
    j = egw.pair(_part(4000, -0.01, 3), p, "x").filter(~pl.col("cold_start"))
    rng = np.random.default_rng(5)
    on40 = pl.col("league_id") == 40
    noisy = j.with_columns(  # 40: BTTS 1.5% worse on average, far too noisy to be credible
        pl.when(on40).then(pl.col("BTTS:log_loss_p") * 1.015
                           + pl.Series(rng.normal(0, 0.5, j.height)))
        .otherwise(pl.col("BTTS:log_loss")).alias("BTTS:log_loss"),
        kickoff=pl.lit(datetime(2027, 9, 1, tzinfo=UTC)),
    )  # fmt: skip
    point = {c["check"]: c["pass"] for c in egw.judge(noisy, {**gate, "interval": 0.95})}
    assert not point["4 league 40 BTTS:log_loss"]  # the dev rule fails it on the estimate
    refits = egw.refits(_part(200, 0.0, 3).with_columns(refit_ident_corr_max=0.4), "england")
    v = egw.judge_look(noisy, refits, egw.refits(_part(200, 0.0, 3), "england"), gate, "look1")
    got = {c["check"]: c for c in v["checks"]}
    assert got["4 league 40 BTTS:log_loss"]["pass"] and got["6 refits passing the gates"]["pass"]
    assert v["interval"] == pytest.approx(0.9999, abs=5e-5)  # look 1 of 4, O'Brien-Fleming
    btts = pl.when(on40).then(pl.col("BTTS:log_loss_p") * 1.05).otherwise(pl.col("BTTS:log_loss"))
    worse = noisy.with_columns(btts.alias("BTTS:log_loss"))
    bad = egw.judge_look(worse, refits, refits, gate, "look1")
    assert not {c["check"]: c["pass"] for c in bad["checks"]}["4 league 40 BTTS:log_loss"]
    assert not bad["pass"]
    with pytest.raises(SystemExit, match="not read until"):
        egw.judge_look(noisy.head(1000), refits, refits, gate, "look1")
    late = noisy.with_columns(kickoff=pl.lit(datetime(2028, 1, 2, tzinfo=UTC)))
    with pytest.raises(SystemExit, match="final_by"):
        egw.judge_look(late, refits, refits, gate, "look1")


# D166: W2's one read of the five's holdout


def test_the_holdout_gate_refits_p_beside_w2(tmp_path: Path) -> None:
    gate = egw.load_holdout_gate()
    assert (gate["seasons"], gate["opening"], gate["interval"]) == ([2024, 2025], "phase1b", 0.95)
    assert egw.sides(gate, "77")["p"] == ("77", "phase1b_strength_open_xg")
    bad = tmp_path / "g.yml"
    bad.write_text(
        Path(egw.HOLDOUT_GATE_FILE).read_text().replace("reference_run: same", 'reference_run: "1"')
    )
    with pytest.raises(SystemExit, match="same run"):
        egw.load_holdout_gate(str(bad))


def _holdout_pairs() -> pl.DataFrame:
    j = egw.pair(_part(4000, -0.01, 3), _part(4000, 0.0, 3), "x").filter(~pl.col("cold_start"))
    return j.with_columns(season=pl.when(pl.col("match_id") % 2 == 0).then(2024).otherwise(2025))


def test_a_league_credibly_worse_is_dropped_and_the_rest_judged() -> None:
    gate = egw.load_holdout_gate()
    j = _holdout_pairs()
    refits = egw.refits(_part(200, 0.0, 3).with_columns(refit_ident_corr_max=0.4), "england")
    v = egw.judge_holdout(j, refits, refits, gate)
    assert v["pass"] and v["dropped_leagues"] == [] and v["unchecked_leagues"] == []
    on40 = pl.col("league_id") == 40
    worse = j.with_columns(pl.when(on40).then(pl.col("BTTS:log_loss_p") * 1.05)
                           .otherwise(pl.col("BTTS:log_loss")).alias("BTTS:log_loss"))  # fmt: skip
    v = egw.judge_holdout(worse, refits, refits, gate)
    assert v["dropped_leagues"] == [40] and v["pass"]  # 39 alone still passes
    assert not any(c["check"].startswith("4 league 40") for c in v["checks"])
    small = j.filter(~on40 | (pl.col("match_id") < 120))  # league 40 under 100 warm matches
    v = egw.judge_holdout(small, refits, refits, gate)
    assert v["unchecked_leagues"] == [40] and not any(
        c["check"].startswith("4 league 40") for c in v["checks"]
    )


def test_the_holdout_read_is_claimed_first_and_read_once(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    store = LocalStore(tmp_path)
    gate = egw.load_holdout_gate()
    refits = egw.refits(_part(200, 0.0, 3).with_columns(refit_ident_corr_max=0.4), "england")
    monkeypatch.setattr(egw, "frames", lambda *a: (_holdout_pairs(), refits, refits,
                                                    {"w": 0, "p": 0}))  # fmt: skip
    ho.claim(store, "first", "phase1b_strength_open_xg", "abc")
    with pytest.raises(SystemExit, match="claim it first"):
        egw.holdout("9", "9-redo", store)
    e = egw.claim_holdout(store, "9", "abc", gate)
    assert e["rank"] == 1 and set(e["models"]) == {gate["model"], gate["reference_model"]}
    v = egw.holdout("9", "9-redo", store)
    assert v["pass"] and v["register"] == "O58"
    with pytest.raises(SystemExit, match="never re-read"):
        egw.holdout("9", "9-redo", store)
    assert egw.holdout_report(store, tmp_path / "out")["judged_at"] == v["judged_at"]


def test_the_claim_refuses_a_gate_at_the_wrong_interval(tmp_path: Path) -> None:
    store = LocalStore(tmp_path)
    ho.claim(store, "first", "phase1b_strength_open_xg", "abc")
    for i in range(3):
        ho.claim_reread(store, "phase1b", f"c{i}", f"r{i}", f"m{i}", "abc")
    with pytest.raises(SystemExit, match="the gate is wrong"):
        egw.claim_holdout(store, "9", "abc", egw.load_holdout_gate())  # rank 4 reads at 99%
