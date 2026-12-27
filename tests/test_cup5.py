"""D162: the five countries' cup ties outside their bundles. The gate's pyramids, the outside
side's division, the bundle ties left to Stage A, scoring and w per class on made-up ties, the
holdout's checks, and a tie served blended, not checked before the holdout and by its
verdict after."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from test_c2_projection import MANIFEST, K, World, a_fit

from adatta.config import load_competitions
from adatta.db import models
from adatta.eval import baseline_cups as bc
from adatta.eval import cup5 as ec
from adatta.eval import holdout as ho
from adatta.model import c2_live, cup5
from adatta.model import cup_blend as cb
from adatta.sim import complete, cup5_serve
from adatta.sim import market_status as ms


def test_the_pyramids_hold_the_six_cups_and_every_third_tier_group() -> None:
    py = cup5.pyramids()
    assert sorted(cup5.cup_country()) == [45, 48, 66, 81, 137, 143]
    assert py["england"].tiers == {39: 1, 40: 2, 41: 3, 42: 4}
    assert [lg for lg, t in py["spain"].tiers.items() if t == 3] == [435, 436, 437, 438, 692]
    for p in py.values():  # every league loads from a source; each bundle is its top two
        assert set(p.leagues) == {lg for s in p.sources for lg in s} & set(p.leagues)
        assert sorted(lg for lg, t in p.tiers.items() if t <= 2) == sorted(p.sources[0])
    other = {c.league_id for c in load_competitions(bc.CUPS_FILE)}  # D151's cups: none here
    assert not other & set(cup5.cup_country())
    assert "cups_outside" in ho.MARKERS


def test_the_dev_run_never_loads_the_holdout() -> None:
    g = cup5.gate()
    hold = min(int(y) for y in g["holdout_seasons"])
    assert max(int(y) for y in g["dev_seasons"]) < hold and int(g["serve_fit_seasons_to"]) < hold


def test_an_outside_side_starts_from_the_deepest_tier_with_sides() -> None:
    p = cup5.Pyramid("x", "portugal", (999,), {94: 1, 95: 2}, ((94, 95),))
    fit = a_fit()
    assert cup5.low_of(fit, p) == 94  # 95's averages are zero: no side in the fit
    fit = c2_live.Fit(**{**fit.__dict__, "league_att": np.array([0.1, -0.2])})
    assert cup5.low_of(fit, p) == 95
    assert cup5.division(p, fit, 95, False) == 2
    assert cup5.division(p, fit, None, False) == 3  # in the fit, in no league this season
    assert cup5.division(p, fit, None, True) is None


def test_ties_between_two_bundle_sides_stay_with_stage_a() -> None:
    p = cup5.pyramids()["england"]
    t = pl.DataFrame({"league_home": [39, 39, 41, None], "league_away": [40, 41, 42, 39]})
    assert t.select(ec.in_bundle(p)).to_series().to_list() == [True, False, False, False]


def ties(n: int, seed: int = 0) -> pl.DataFrame:
    """Made-up ties over three seasons, each class, the first two seasons training the third."""
    rng = np.random.default_rng(seed)
    cls = rng.choice(list(cb.CLASSES), n)
    out_h = np.isin(cls, [cb.OUT_H, cb.OUT_BOTH])
    out_a = np.isin(cls, [cb.OUT_A, cb.OUT_BOTH])
    year = rng.choice([2018, 2019, 2020], n)
    d = pl.DataFrame({
        "match_id": np.arange(n), "cup_id": rng.choice([45, 48], n), "country": ["england"] * n,
        "season": year - 1, "year": year, "stage": ["knockout"] * n, "level": [False] * n,
        "kickoff": [datetime(int(y), 3, 1, tzinfo=UTC) for y in year],
        "base": np.full(n, 0.1), "home_term": np.full(n, 0.25),
        "ha": rng.normal(0, 0.4, n), "hd": rng.normal(0, 0.3, n),
        "aa": rng.normal(0, 0.4, n), "ad": rng.normal(0, 0.3, n), "rho": np.full(n, -0.05),
        "out_h": out_h, "out_a": out_a, "depth": ["below_2"] * n, "cls": cls,
        "max_goals": np.full(n, 30),
    })  # fmt: skip
    lam, mu = cb.rates(d, np.array([1.0, 1.0, -0.6, 0.4, -0.6, 0.4]))
    return d.with_columns(hg=pl.Series(rng.poisson(lam)), ag=pl.Series(rng.poisson(mu)))


def test_scoring_weights_and_the_holdout_checks_on_made_up_ties() -> None:
    d = ties(4000)
    pred, years = ec.score(d, [2018, 2019], 2.0)  # seasons; years 2019, 2020
    assert [y["year"] for y in years] == [2019, 2020]
    assert years[0]["trained_on"] == d.filter(pl.col("year") == 2018).height  # earlier only
    assert pred.height == d.filter(pl.col("year") >= 2019).height
    rates = pred.select("pr_h", "pr_d", "pr_a").to_numpy()
    assert rates.sum(axis=1) == pytest.approx(1.0)
    wt = ec.weights(pred)
    assert all(0.0 <= v["served_w"] <= 1.0 for v in wt["classes"].values())
    assert wt["w_pooled"] > 0.5  # the model is the truth here
    w = {c: float(v["served_w"]) for c, v in wt["classes"].items()}
    counts: list[dict[str, Any]] = [{"leaks": 0, "before_as_of": 0}]
    v = ec.verdict(pred, w, cup5.gate(), counts)
    assert v["checks"]["leakage none"] and v["blend_v_rates"]["1X2:log_loss"]["mean"] < 0
    assert v["labels"] == {"1X2": "checked" if v["passed"] else "failed"}
    bad = ec.verdict(pred, w, cup5.gate(), [{"leaks": 1, "before_as_of": 0}])
    assert not bad["passed"] and bad["labels"] == {"1X2": "failed"}


def test_an_outside_tie_is_served_blended_then_labelled_by_the_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from adatta.features import neutral

    w = World(tmp_path)
    fit = a_fit()
    key = cup5.key("cfg", "portugal", fit.as_of)
    w.store.put(key, c2_live.encode(fit, {"model": cup5.MODEL}))
    w.s.add(models.ModelRun(
        model_name=cup5.MODEL, component=cup5.COMPONENT, status="ok", created_at=fit.as_of,
        as_of=fit.as_of, window=cup5.WINDOW, git_commit="x", config_hash="cfg",
        lockfile_hash="x", data_snapshot_hash="t", seed=0, trace_path=key,
        manifest={"country": "portugal", "n_train": 240}))  # fmt: skip
    cup = models.Competition(source_id="api_football", source_ref="999", name="Cup",
                             country="Portugal", tier="cup")  # fmt: skip
    w.s.add(cup)
    w.s.flush()
    se = models.Season(competition_id=cup.competition_id, year=2026)
    w.s.add(se)
    w.s.flush()
    m = models.Match(source_id="api_football", source_ref="9999", season_id=se.season_id,
                     home_team_id=9, away_team_id=3, kickoff_time=K, status="NS",
                     round="3rd Round")  # fmt: skip
    w.s.add(m)
    st = {"n": 0, "lam": 1.3, "mu": 1.1, "counts": []}
    w.s.add(models.ModelRun(
        model_name=cup5.BLEND, component=cup5.COMPONENT, status=cup5.PROVISIONAL,
        created_at=K - timedelta(days=20), as_of=None, window=cup5.WINDOW, git_commit="x",
        config_hash="g", lockfile_hash="x", data_snapshot_hash="r", seed=0,
        manifest={"params": dict(zip(cb.PARAMS, [1.0, 1.0, -0.6, 0.4, -0.6, 0.4], strict=True)),
                  "w": dict.fromkeys(cb.CLASSES, 0.7),
                  "stats": dict.fromkeys(cb.CLASSES, st)}))  # fmt: skip
    w.s.flush()
    p = cup5.Pyramid("portugal", "portugal", (999,), {94: 1, 95: 2}, ((94, 95),))
    monkeypatch.setattr(cup5, "pyramids", lambda g=None: {"portugal": p})
    monkeypatch.setattr(cup5, "cup_country", lambda g=None: {999: "portugal"})
    monkeypatch.setattr(cup5_serve, "outside", lambda s, rows: rows)
    monkeypatch.setattr(neutral, "load_rules", lambda: None)
    monkeypatch.setattr(neutral, "venue_roles", lambda s, ms_, lg, r, of: pl.DataFrame(
        {"match_id": [x.match_id for x in ms_], "role": ["home"] * len(ms_)}))  # fmt: skip
    now = K - timedelta(days=3)
    rep = cup5_serve.run_projection(w.s, w.store, MANIFEST, now=now)
    assert rep.written == {"initial": 1}
    q = cb.parts(fit, 9, 3, None, 94, 94)
    assert q["out_h"] and not q["out_a"]
    row = cup5.provisional(w.s)
    assert row is not None
    d = pl.DataFrame([{**q, "depth": "below_2", "cls": cb.OUT_H}])
    mat, _, wt = cup5.matrix(row, d, 30)
    assert wt == 0.7
    want = complete.point(mat, complete.DEFAULT)
    rows = w.rows(m.match_id)
    got = {(r.market_type, r.line, r.selection): r.probability for r in rows}
    assert got == pytest.approx(want, abs=1e-12)
    assert {r.status for r in rows} == {ms.NOT_CHECKED}  # no holdout read yet
    assert all(r.interval_lo is None for r in rows)
    assert cup5_serve.run_projection(w.s, w.store, MANIFEST, now=now).written == {}
    w.store.put(cup5.VERDICT_KEY, b'{"passed": true, "labels": {"1X2": "checked"}, "run": "r"}')
    later = K - timedelta(hours=23)  # the T-24h milestone, after a passing verdict
    assert cup5_serve.run_projection(w.s, w.store, MANIFEST, now=later).written
    new = [r for r in w.rows(m.match_id) if r.milestone != "initial"]
    assert {r.status for r in new if r.market_type == "1X2"} == {ms.CHECKED}
    assert {r.status for r in new if r.market_type != "1X2"} == {ms.NOT_CHECKED}


def test_the_weekly_refit_and_the_capture_tick_run_it() -> None:
    serve = Path(".github/workflows/serve.yml").read_text()
    assert "python -m adatta.model.cup5 refit" in serve
    assert "cup5_serve.run_projection" in Path("adatta/cli.py").read_text()


def test_d163_labels_each_cup_on_its_own() -> None:
    """D163: a cup under 50 holdout ties is not checked, one worse than 1% fails, the rest
    are checked; a failed check that is not per cup fails every cup."""
    from adatta.model import cup5
    from adatta.sim import market_status

    def cup(n: int, rel: float) -> dict[str, Any]:
        return {"n": n, "1X2:log_loss": {"rel": rel}}

    vd: dict[str, Any] = {
        "checks": {"H1 x": True, "H2 y": False, "H3 z": True, "leakage none": True},
        "per_cup_v_rates": {"45": cup(1660, -0.004), "137": cup(11, 0.016), "81": cup(65, 0.02)},
    }
    got = cup5.cup_labels(vd, 0.010)
    assert got == {"45": "checked", "137": "not_checked", "81": "failed"}
    vd["checks"]["H3 z"] = False
    assert set(cup5.cup_labels(vd, 0.010).values()) == {"failed"}
    status = {c: market_status.women("1X2", None, cup5.cup_verdict({"passed": False}, got, c))
              for c in (45, 137, 81, 48)}  # fmt: skip
    assert status == {45: market_status.CHECKED, 137: market_status.NOT_CHECKED,
                      81: market_status.FAILED, 48: market_status.FAILED}  # fmt: skip
