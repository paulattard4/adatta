"""D132 step 1 in D140's form: the stats table, the count model's arithmetic, the baselines,
the dev gate and its leakage check (the PyMC fit itself runs in CI)."""

from __future__ import annotations

import ast
import importlib.util
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml

from adatta.eval import stat_counts as es
from adatta.features import stats as fs
from adatta.model import stat_counts as sc

ROOT = Path(__file__).resolve().parents[1]
SHOTS = sc.STATS["shots"]
T0 = datetime(2021, 8, 2, tzinfo=UTC)


def _matches(n: int, league: int = 39, season: int = 2021) -> pl.DataFrame:
    return pl.DataFrame({
        "match_id": list(range(1, n + 1)), "league_id": [league] * n, "season": [season] * n,
        "kickoff": [T0 + timedelta(days=3 * i) for i in range(n)],
        "home": [10 + i % 4 for i in range(n)], "away": [20 + i % 4 for i in range(n)],
        "round": ["R"] * n, "hg": [1] * n, "ag": [0] * n,
    })  # fmt: skip


def _stats(m: pl.DataFrame, missing: set[int] = frozenset()) -> pl.DataFrame:  # type: ignore[assignment]
    out = []
    for r in m.iter_rows(named=True):
        if r["match_id"] in missing:
            continue
        for team, sh in ((r["home"], 14), (r["away"], None)):
            out.append({"match_id": r["match_id"], "team_id": team, "shots": sh, "sot": 5,
                        "fouls": 10, "offsides": 2, "saves": 3, "corners": 5})  # fmt: skip
    return pl.DataFrame(out, schema={"match_id": pl.Int64, "team_id": pl.Int64,
                                     **{s: pl.Int64 for s in fs.STATS}})  # fmt: skip


def test_the_table_keeps_league_seasons_at_the_bar_and_both_sides() -> None:
    m = _matches(40)
    full = fs.rows(m, _stats(m), {39: "england"})
    assert full.height == 80 and full["shots"].null_count() == 0
    assert full.filter(~pl.col("is_home"))["shots"].unique().to_list() == [0]  # null -> 0
    one_gone = fs.rows(m, _stats(m, {3}), {39: "england"})  # 39 of 40: 97.5%, at the bar
    assert one_gone.height == 78
    three_gone = fs.rows(m, _stats(m, {1, 2, 3}), {39: "england"})  # 92.5%: out
    assert three_gone.is_empty()


def test_the_count_pmfs_and_the_ladder_add_up() -> None:
    p = sc.nb_pmf(np.array(12.0), np.array(15.0), 200)
    k = np.arange(201)
    assert p.sum() == pytest.approx(1.0, abs=1e-9)
    assert (k * p).sum() == pytest.approx(12.0, rel=1e-6)
    assert (k**2 * p).sum() - 144 == pytest.approx(12 + 144 / 15, rel=1e-4)
    poisson = sc.nb_pmf(np.array(3.0), np.array(1e7), 30)
    assert poisson[2] == pytest.approx(np.exp(-3) * 9 / 2, rel=1e-4)
    assert sc.poisson_pmf(np.array(3.0), 30) == pytest.approx(poisson, abs=1e-6)
    assert sc.poisson_pmf(np.array(12.0), 200).sum() == pytest.approx(1.0, abs=1e-12)
    # no match term: the joint is the product, the total its convolution
    d = 3
    eh, ea = np.log(np.full(d, 12.0)), np.log(np.full(d, 10.0))
    zero = np.zeros(d)
    joint, ph, pa = sc.match_pmfs(eh, ea, zero, zero, 60)
    sc.coherent(joint, ph, pa)
    assert sc.joint_total(joint)[0] == pytest.approx(sc.total_pmf(ph[0], pa[0]), abs=1e-12)
    kk = np.arange(61)

    def cov(j: Any, h: Any, a: Any) -> float:
        return float(np.einsum("i,j,ij->", kk, kk, j[0]) - (kk * h[0]).sum() * (kk * a[0]).sum())

    # the shared part links the two sides; the opposite part pulls them apart (D139)
    shared = sc.match_pmfs(eh, ea, np.full(d, 0.2), zero, 60)
    apart = sc.match_pmfs(eh, ea, zero, np.full(d, 0.2), 60)
    for j, h, a in (shared, apart):
        sc.coherent(j, h, a)
    assert cov(*shared) > 0 > cov(*apart)
    # each side's own count is the same either way: only the link differs
    assert apart[1] == pytest.approx(shared[1], abs=1e-12)
    assert apart[2] == pytest.approx(shared[2], abs=1e-12)
    # the total is narrower when the sides pull apart
    tot = [sc.joint_total(j)[0] for j, _, _ in (shared, apart)]
    k2 = np.arange(len(tot[0]))
    var = [float((k2**2 * t).sum() - (k2 * t).sum() ** 2) for t in tot]
    assert var[1] < var[0]
    # D140: the Poisson base, so each side's extra spread is the match term's alone
    m, v2 = (kk * apart[1][0]).sum(), 0.2**2
    side_var = float((kk**2 * apart[1][0]).sum() - m**2)
    mean = 12 * np.exp(v2 / 2)  # log-normal mean: E[mu] + Var[mu]
    assert side_var == pytest.approx(mean + 144 * np.exp(v2) * (np.exp(v2) - 1), rel=1e-3)


def _ppc_design(n: int, sigma_s: float, sigma_d: float, seed: int = 6) -> sc.Design:
    """n matches, one league-season, home and away rows drawn from the model."""
    rng = np.random.default_rng(seed)
    zs, zd = rng.standard_normal(n) * sigma_s, rng.standard_normal(n) * sigma_d
    home = np.tile([1.0, 0.0], n)
    match = np.repeat(np.arange(n), 2)
    mu = np.exp(np.log(12.0) + zs[match] + (2 * home - 1) * zd[match])
    y = rng.poisson(mu).astype(np.int64)
    ix = sc.Index((1,), ((1, 2021),), (1, 2), 0.0)
    z = np.zeros(2 * n, dtype=np.int64)
    return sc.Design(y=y, home=home, ls=z, ls_league=np.zeros(1, dtype=np.int64), team=z,
                     opp=z, x=np.zeros(2 * n), match=match, index=ix)  # fmt: skip


def test_the_correlation_ppc_gates_and_catches_a_pull_the_model_lacks() -> None:
    d = _ppc_design(3000, 0.0, 0.35)  # the sides pull apart, as shots do
    k = 200

    def post(sigma_s: float, sigma_d: float) -> dict[str, Any]:
        return {"c_ls": np.full((1, k), np.log(12.0)), "h": np.zeros(k),
                "sigma_s": np.full(k, sigma_s),
                "sigma_d": np.full(k, sigma_d)}  # fmt: skip

    right = sc.ppc(post(0.0, 0.35), d)
    assert right["corr"]["obs"] < -0.1 and right["corr"]["pass"] and right["pass"]
    shared_only = sc.ppc(post(0.1, 0.0), d)  # D132's form
    assert not shared_only["corr"]["pass"] and not shared_only["pass"]


def test_scores_and_lines() -> None:
    sure = np.zeros(121)
    sure[24] = 1.0
    th, ta = np.zeros(61), np.zeros(61)
    th[13], ta[11] = 1.0, 1.0
    s = sc.score(SHOTS, sure, th, ta, 13, 11)
    assert s["rps_total"] == 0.0 and s["rps_team"] == 0.0
    assert s["p_over_24.5"] == 0.0 and s["p_over_21.5"] == 1.0
    assert s["p_team_home_12.5"] == 1.0 and s["p_team_away_12.5"] == 0.0


def _table(n_teams: int = 6, weeks: int = 140, seed: int = 1) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    mid = 0
    start = datetime(2018, 8, 6, tzinfo=UTC)
    for w in range(weeks):
        k = start + timedelta(days=7 * w)
        season = k.year if k.month >= 7 else k.year - 1
        for i in range(0, n_teams, 2):
            mid += 1
            h, a = 100 + (i + w) % n_teams, 100 + (i + 1 + 2 * w) % n_teams
            if h == a:
                continue
            for team, opp, home in ((h, a, True), (a, h, False)):
                rows.append({"match_id": mid, "team_id": team, "opp_id": opp, "is_home": home,
                             "league_id": 39, "season": season, "kickoff": k, "bundle": "england",
                             **{s: int(rng.poisson(12 if s == "shots" else 4)) for s in fs.STATS},
                             "xg": 1.4, "xg_as_of": k - timedelta(days=2)})  # fmt: skip
    return pl.DataFrame(rows).with_columns(pl.col("kickoff").dt.cast_time_unit("us"),
                                           pl.col("xg_as_of").dt.cast_time_unit("us"))  # fmt: skip


def test_the_plan_trains_only_on_matches_final_by_the_as_of() -> None:
    t = _table()
    plans = sc.plan(t, "england", 2019)
    assert plans
    for as_of, tgt, train in plans:
        assert (train["kickoff"] + sc.LAG <= as_of).all()
        assert (tgt["kickoff"] >= as_of).all()
        assert (train["kickoff"] > as_of - timedelta(days=sc.WINDOW_DAYS)).all()
    assert es.leakage(t, SHOTS, ["england"], n=10)["violations"] == 0
    late = t.with_columns(xg_as_of=pl.col("kickoff") + timedelta(days=1))
    assert es.leakage(late, SHOTS, ["england"], n=10)["violations"] > 0


def test_the_team_line_shrinks_to_the_league() -> None:
    t = _table()
    tl = sc.team_line(t, SHOTS)
    stranger = pl.DataFrame({"league_id": [39], "is_home": [True], "team_id": [999],
                             "opp_id": [998]})  # fmt: skip
    assert sc.team_line_means(tl, stranger)[0] == pytest.approx(tl.league_mean[(39, True)])
    assert all(1.0 <= a <= 1000.0 for a in tl.alpha.values())


def test_with_xg_takes_the_mean_of_ps_goal_distribution() -> None:
    t = _table().drop("xg", "xg_as_of").head(4)
    pmfs = pl.DataFrame({"match_id": t["match_id"], "team_id": t["team_id"],
                         "as_of": t["kickoff"] - timedelta(days=1),
                         "pmf": [[0.2, 0.5, 0.3]] * 4})  # fmt: skip
    got = sc.with_xg(t, pmfs)
    assert got["xg"].to_list() == pytest.approx([1.1] * 4)
    assert sc.with_xg(t, None)["xg"].null_count() == 4


def _pred(n: int, edge: dict[str, float], seed: int = 3
          ) -> tuple[pl.DataFrame, list[dict[str, Any]]]:  # fmt: skip
    """Fake scored rows: each model's RPS = noise + its edge; probabilities calibrated."""
    rng = np.random.default_rng(seed)
    as_of = datetime(2020, 1, 6, tzinfo=UTC)
    yh, ya = rng.poisson(12, n), rng.poisson(11, n)
    base = rng.uniform(2.0, 3.0, n)
    p_tot = np.clip(rng.uniform(0.3, 0.7, n), 0.01, 0.99)
    y_tot = rng.random(n) < p_tot
    rows = []
    for model, e in edge.items():
        for i in range(n):
            rows.append({"match_id": i, "league_id": 39 + (i % 2), "season": 2020,
                         "kickoff": as_of, "as_of": as_of, "model": model,
                         "y_home": int(yh[i]), "y_away": int(ya[i]),
                         "rps_total": float(base[i] + e + rng.normal(0, 0.01)),
                         "rps_team": float(base[i] / 2 + e + rng.normal(0, 0.01)),
                         "logs_total": 3.0, "tail": 0.0,
                         "p_over_24.5": float(p_tot[i]), "ll_over_24.5": 0.69,
                         "p_team_home_12.5": float(p_tot[i]), "p_team_away_12.5": 0.0,
                         "ll_team_12.5": 0.69})  # fmt: skip
    pred = pl.DataFrame(rows).with_columns(
        y_home=pl.when(pl.Series(np.tile(y_tot, len(edge)))).then(14).otherwise(10),
        y_away=pl.lit(10),
    )  # fmt: skip
    diags = [{"variant": v, "as_of": as_of.isoformat(), "fitted": True, "ok": True,
              "ppc": {"disp_team": {"q": 0.5}, "disp_total": {"q": 0.5},
                      "corr": {"obs": 0.1, "rep_mean": 0.1, "q": 0.5}}}
             for v in sc.VARIANTS]  # fmt: skip
    return pred, diags


def test_the_gate_chooses_nested_and_needs_both_baselines_beaten() -> None:
    pred, diags = _pred(600, {"B_clim": 0.0, "B_team": -0.02, "S0": -0.01, "S1": -0.06,
                              "S2": -0.061})  # fmt: skip
    leak = {"refits": 50, "violations": 0}
    v = es.gate(SHOTS, pred, diags, leak)
    assert v["chosen"] == "S1"  # S2's gain is inside the noise
    assert v["c2"]["passes"] and v["c4"]["passes"]
    worse = es.gate(SHOTS, pred.with_columns(
        rps_total=pl.when(pl.col("model") == "B_team").then(pl.col("rps_total") - 0.2)
        .otherwise(pl.col("rps_total"))), diags, leak)  # fmt: skip
    assert not worse["c2"]["passes"] and not worse["passed"]
    # a failed refit falls back to the simpler variant's rows
    bad = [dict(g, ok=g["variant"] != "S1") for g in diags]
    assert es.effective(pred, bad, "S1")["rps_total"].sum() == pytest.approx(
        pred.filter(pl.col("model") == "S0")["rps_total"].sum()
    )
    assert "D140" in es.markdown(SHOTS, v, "abc")


def _refits(q_total: list[float], q_corr: list[float]) -> list[dict[str, Any]]:
    return [{"ppc": {"disp_total": {"q": a}, "corr": {"q": b}}}
            for a, b in zip(q_total, q_corr, strict=True)]  # fmt: skip


def test_the_ppcs_are_judged_across_refits() -> None:
    rng = np.random.default_rng(1)
    n = 300
    # a correct model: quantiles uniform, about 5% outside each band, so it passes
    # although about a tenth of refits miss one of the two PPCs (D139's bar would fail it)
    right = es.ppc_across(_refits(list(rng.uniform(size=n)), list(rng.uniform(size=n))))
    assert right["pass"]
    assert right["disp_total"]["outside"] <= es.PPC_OUTSIDE_MAX
    # D139's local fits: always low, most inside the band, so a per-refit bar is blind to it
    low = es.ppc_across(_refits(list(rng.uniform(0.02, 0.08, n)), list(rng.uniform(size=n))))
    assert not low["pass"] and not low["disp_total"]["pass"] and low["corr"]["pass"]
    # too many refits outside the band, though centred
    wide = np.where(rng.random(n) < 0.2, 0.01, 0.5)
    assert not es.ppc_across(_refits(list(wide), list(rng.uniform(size=n))))["pass"]
    assert not es.ppc_across([])["pass"]


def test_a_refit_passes_on_the_inference_gates_and_the_ppcs_in_the_gate() -> None:
    pred, diags = _pred(400, {"B_clim": 0.0, "B_team": -0.02, "S0": -0.01, "S1": -0.06,
                              "S2": -0.061})  # fmt: skip
    leak = {"refits": 50, "violations": 0}
    low = [dict(g, ppc={**g["ppc"], "disp_total": {"q": 0.04}}) for g in diags]
    v = es.gate(SHOTS, pred, low, leak)
    assert v["c1"]["refits_ok"]["S1"] == 1.0 and not v["c1"]["ppc"]["pass"]
    assert not v["c1"]["passes"] and not v["passed"]


@pytest.mark.parametrize("name", ["stats_dev_gate", "stats_dev_gate_d139", "stats_dev_gate_d140"])
def test_code_constants_match_the_gate_file(name: str) -> None:
    g = yaml.safe_load((ROOT / f"config/{name}.yml").read_text())[name]
    if name in ("stats_dev_gate_d139", "stats_dev_gate_d140"):
        assert tuple(g["ppc_band"]) == sc.PPC_BAND and g["gh_nodes"] == sc.GH_NODES
        assert g["registers"] == {"shots": "O36", "sot": "O35"}
    if name == "stats_dev_gate_d140":
        assert g["draws"] == sc.DRAWS
        assert g["ppc_outside_max"] == es.PPC_OUTSIDE_MAX
        assert tuple(g["ppc_median"]) == es.PPC_MEDIAN
    assert (g["refit_pass"], g["ece_margin"], g["segment_max"], g["leak_refits"]) == (
        es.REFIT_PASS,
        es.ECE_MARGIN,
        es.SEGMENT_MAX,
        es.LEAK_REFITS,
    )
    assert (g["grid_days"], g["window_days"], g["pmf_run"]) == (sc.GRID_DAYS, sc.WINDOW_DAYS,
                                                                sc.PMF_RUN)  # fmt: skip
    assert tuple(g["seasons"]) == sc.DEV
    for name, lines in g["lines"].items():
        s = sc.STATS[name]
        assert (
            tuple(lines["total"]),
            tuple(lines["team"]),
            lines["main_total"],
            lines["main_team"],
        ) == (s.total_lines, s.team_lines, s.main_total, s.main_team)


def test_no_odds_and_no_holdout_read() -> None:
    for path in (
        "adatta/model/stat_counts.py",
        "adatta/eval/stat_counts.py",
        "adatta/features/stats.py",
    ):
        tree = ast.parse((ROOT / path).read_text())
        names = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom | ast.Import)
                 for a in n.names} | {n.module or "" for n in ast.walk(tree)
                                      if isinstance(n, ast.ImportFrom)}  # fmt: skip
        assert not any("odds" in x for x in names), path
    with pytest.raises(ValueError):
        sc.run_part(_table(), SHOTS, "england", 2024)


@pytest.mark.skipif(importlib.util.find_spec("pymc") is None, reason="model group (Linux)")
def test_the_model_builds_each_variant() -> None:
    t = _table(weeks=60)
    d = sc.design(t, SHOTS)
    for v in sc.VARIANTS:
        m = sc.build(d, v, sc.c_mean_of(t, SHOTS))
        assert "y" in m.named_vars
