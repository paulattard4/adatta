"""The Edge/CLV module and its view (spec §15, §16.4; D80, docs/DASHBOARD_TASKS.md "Wave 2"),
build acceptance 1-5: the definitions on synthetic prices, intervals clustered by match, the
calibration cross-check beside every edge, the odds guard, and the edge test's window and
single read. Synthetic data only."""

from __future__ import annotations

import ast
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from test_dashboard_api import ctx
from test_played_view import AFTER, NOW, _odds, played_world
from test_serve import K

from adatta.adapters.storage import LocalStore
from adatta.api import views
from adatta.edge import clv, gate, report, stats
from adatta.eval import phase2

T0 = datetime(2026, 12, 12, 15, tzinfo=UTC)  # a kickoff
GEN = T0 - timedelta(hours=24)  # the T-24h forecast


def q(bk: str, mk: str, prices: dict[str, float], at: datetime) -> list[clv.Quote]:
    return [(bk, mk, s, at, o) for s, o in prices.items()]


FC: clv.Forecast = {("1X2", "home"): (0.55, 0.1), ("1X2", "draw"): (0.25, 0.08),
                    ("1X2", "away"): (0.20, 0.07)}  # fmt: skip


# ------------------------------------------------------------------ 1: the definitions


def test_decision_and_closing_prices_are_picked_as_defined() -> None:
    quotes = (
        q("A", "1X2", {"home": 2.0, "draw": 3.5, "away": 4.0}, GEN - timedelta(hours=7))  # too old
        + q("A", "1X2", {"home": 2.1, "draw": 3.4, "away": 3.9}, GEN - timedelta(hours=2))
        + q("A", "1X2", {"home": 2.2, "draw": 3.3, "away": 3.8}, GEN + timedelta(minutes=20))
        + q("A", "1X2", {"home": 1.5, "draw": 4.0, "away": 7.0}, GEN + timedelta(hours=2))
        + q("B", "1X2", {"home": 2.0, "draw": 3.6}, GEN)  # not a whole market
        + q("A", "1X2", {"home": 1.9, "draw": 3.5, "away": 4.4}, T0 - timedelta(minutes=5))
        + q("A", "1X2", {"home": 9.0, "draw": 9.0, "away": 1.1}, T0 + timedelta(minutes=1))
    )  # fmt: skip
    dec = clv.last_books(quotes, "1X2", ("home", "draw", "away"), GEN - clv.DECISION_BEFORE,
                         GEN + clv.DECISION_AFTER)  # fmt: skip
    assert dec == {"A": {"home": 2.2, "draw": 3.3, "away": 3.8}}  # same tick, not 2 h later
    clo = clv.last_books(quotes, "1X2", ("home", "draw", "away"), None, T0)
    assert clo == {"A": {"home": 1.9, "draw": 3.5, "away": 4.4}}  # never after kickoff
    sels = clv.selections(1, T0, {"T-24h": (GEN, FC)}, quotes, (2, 0), sources=["consensus"])
    home = next(x for x in sels if x.selection == "home")
    fair_dec = clv.fair({"home": 2.2, "draw": 3.3, "away": 3.8}, ("home", "draw", "away"))
    fair_clo = clv.fair({"home": 1.9, "draw": 3.5, "away": 4.4}, ("home", "draw", "away"))
    assert home.odds == 2.2 and home.decision_p == pytest.approx(fair_dec[0])
    assert home.ev == pytest.approx(0.55 * 2.2 - 1)
    assert home.edge == pytest.approx(0.55 - fair_dec[0])
    assert home.clv == pytest.approx(2.2 * fair_clo[0] - 1)
    assert home.won and home.profit == pytest.approx(1.2)
    assert all(x.ev > 0 for x in sels)  # EV > 0 only
    every = clv.selections(1, T0, {"T-24h": (GEN, FC)}, quotes, (2, 0), sources=["consensus"],
                           every=True)  # fmt: skip
    assert len(every) == 3 and {x.selection for x in every} >= {x.selection for x in sels}


def test_demargining_consensus_best_and_sharp() -> None:
    books = {"A": {"yes": 1.8, "no": 2.0}, "Pinnacle": {"yes": 1.95, "no": 1.95}}
    sels = ("yes", "no")
    fa, fp = clv.fair(books["A"], sels), clv.fair(books["Pinnacle"], sels)
    assert fa.sum() == pytest.approx(1) and fa[0] == pytest.approx((1 / 1.8) / (1 / 1.8 + 1 / 2))
    ms = clv.markets(books, sels, clv.SOURCES)
    np.testing.assert_allclose(ms["consensus"].fair, (fa + fp) / 2)
    np.testing.assert_allclose(ms["consensus"].odds, [1.875, 1.975])
    np.testing.assert_allclose(ms["best"].odds, [1.95, 2.0])
    np.testing.assert_allclose(ms["best"].fair, ms["consensus"].fair)
    np.testing.assert_allclose(ms["sharp"].fair, fp)
    assert ms["sharp"].books == 1
    assert "sharp" not in clv.markets({"A": books["A"]}, sels, clv.SOURCES)


def test_a_selection_needs_both_prices_and_a_forecast_before_kickoff() -> None:
    dec = q("A", "1X2", {"home": 2.2, "draw": 3.3, "away": 3.8}, GEN)
    assert clv.selections(1, T0, {"T-24h": (GEN, FC)}, dec, (1, 0)) != []  # its own close
    late = {"T-24h": (T0 + timedelta(minutes=1), FC)}
    assert clv.selections(1, T0, late, dec, (1, 0)) == []
    assert clv.selections(1, T0, {"T-24h": (GEN, FC)}, [], (1, 0)) == []
    # the sharp source needs Pinnacle at decision time and at the close
    assert all(x.source != "sharp" for x in clv.selections(1, T0, {"T-24h": (GEN, FC)}, dec,
                                                             (1, 0)))  # fmt: skip


def test_forecast_rows_and_outcomes() -> None:
    f = clv.forecast([
        ("1X2", None, "home", 0.5, 0.4, 0.6), ("OU", 2.5, "over", 0.6, 0.5, 0.7),
        ("OU", 1.5, "over", 0.8, 0.7, 0.9), ("BTTS", None, "yes", 0.4, None, None),
    ])  # fmt: skip
    assert f[("OU2.5", "under")][0] == pytest.approx(0.4)
    assert f[("OU2.5", "under")][1] == pytest.approx(0.2)
    assert f[("BTTS", "no")][0] == pytest.approx(0.6)
    assert f[("BTTS", "no")][1] is None  # a point forecast: no width
    assert len(f) == 5  # the 1.5 line is not shown
    o = clv.outcomes(1, 1)
    assert o[("1X2", "draw")] and o[("BTTS", "yes")] and o[("OU2.5", "under")]


# --------------------------------------------------------------------- 2: the intervals


def test_clustered_interval_matches_the_bootstrap_over_matches() -> None:
    rng = np.random.default_rng(4)
    matches = 400
    effect = rng.normal(0, 0.05, matches)  # a match's selections move together
    cl = np.repeat(np.arange(matches), 3)
    x = effect[cl] + rng.normal(0, 0.02, len(cl))
    m, lo, hi = stats.clustered(x, cl)
    blo, bhi = stats.boot_clustered(x, cl, 4000, 1)
    assert lo is not None and hi is not None
    assert m == pytest.approx(x.mean())
    assert (hi - lo) == pytest.approx(bhi - blo, rel=0.1)
    naive = 2 * 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    assert hi - lo > 1.3 * naive  # clustering widens it
    assert stats.clustered(np.array([0.1]), np.array([1]))[1:] == (None, None)


def test_ece_and_its_noise_floor() -> None:
    rng = np.random.default_rng(2)
    p = rng.uniform(0.1, 0.9, 3000)
    hit = (rng.random(3000) < p).astype(float)
    assert stats.ece(p, hit) == pytest.approx(phase2.ece(p, hit))
    assert stats.ece_check("1X2", "home", p, hit).passed
    bad = np.clip(p + 0.15, 0, 1)  # overconfident by 15 points
    assert not stats.ece_check("1X2", "home", bad, hit).passed


# -------------------------------------------------------------- 3: the guardrail, labels


def _sels(n_matches: int, clv_shift: float, ours_bias: float,
          seed: int = 0) -> tuple[list[clv.Selection], list[stats.FcRow]]:  # fmt: skip
    """One home selection per match at odds 2.0, calibrated forecasts (`ours_bias` added to
    the selections' probability only), CLV = clv_shift on average."""
    rng = np.random.default_rng(seed)
    out, fc = [], []
    for m in range(n_matches):
        p = float(rng.uniform(0.3, 0.6))
        pd = (1 - p) / 2
        u = rng.random()
        won = bool(u < p)
        close_p = (1 + clv_shift + float(rng.normal(0, 0.05))) / 2  # CLV = 2 close_p - 1
        out.append(clv.Selection(
            match_id=m, kickoff=T0, milestone="T-24h", generated_at=GEN, source="consensus",
            market="1X2", selection="home", ours=min(p + ours_bias, 0.99), width=0.1,
            decision_p=0.45, odds=2.0, books=3, close_p=close_p, close_books=3, won=won,
        ))  # fmt: skip
        fc += [(m, "1X2", "home", p, won), (m, "1X2", "draw", pd, bool(p <= u < p + pd)),
               (m, "1X2", "away", 1 - p - pd, bool(u >= p + pd))]  # fmt: skip
        for mk, sel in (("OU2.5", "over"), ("BTTS", "yes")):
            pp = float(rng.uniform(0.3, 0.7))
            fc.append((m, mk, sel, pp, bool(rng.random() < pp)))
    return out, fc


def test_an_edge_needs_its_calibration_cross_check() -> None:
    good, fc = _sels(600, 0.05, 0.0)
    s = stats.summarize(good, fc)
    assert s is not None and s.clv[1] is not None and s.clv[1] > 0
    assert all(c.passed for c in s.calibration) and s.label == "edge"
    over, _ = _sels(600, 0.05, 0.15)  # we rate the selections 15 points too high
    s2 = stats.summarize(over, fc)
    assert s2 is not None and s2.label == "calibration not validated"
    assert s2.hit_minus_ours[2] is not None and s2.hit_minus_ours[2] < 0
    few, ffc = _sels(50, 0.05, 0.0)
    s3 = stats.summarize(few, ffc)
    assert s3 is not None and s3.thin and s3.label == "thin"
    flat, _ = _sels(600, 0.0, 0.0)
    s4 = stats.summarize(flat, fc)
    assert s4 is not None and s4.label == "no edge shown"


# ----------------------------------------------------------- 5: the edge test, read once


def test_the_edge_test_is_read_once_after_its_window(tmp_path: Path) -> None:
    g = gate.load()
    assert g.milestone == "T-24h" and g.markets == ("1X2", "OU2.5", "BTTS")
    assert g.window_from == datetime(2026, 12, 7, tzinfo=UTC)
    assert g.window_to == datetime(2027, 3, 1, tzinfo=UTC)
    assert g.ece_quantile == 0.99 and stats.ECE_QUANTILE == 0.99  # five outcomes share 0.95
    sels, fc = _sels(300, 0.05, 0.0)
    kick = {x.match_id: x.kickoff for x in sels}
    outside = clv.Selection(**{**sels[0].__dict__, "kickoff": datetime(2026, 12, 1, tzinfo=UTC),
                               "match_id": 9999})  # fmt: skip
    assert gate.progress([*sels, outside], g, g.window_from)["selections"] == 300
    with pytest.raises(gate.TooEarly):
        gate.verdict(sels, fc, kick, g, g.opens_after - timedelta(seconds=1))
    store = LocalStore(tmp_path / "store")
    v = gate.read_once(store, sels, fc, kick, g, g.opens_after)
    assert v["selections"] == 300 and v["window_matches"] == 300 and v["clv"]["pass"]
    assert v["passed"] == (v["clv"]["pass"] and v["hit_minus_ours"]["pass"]
                           and all(c["pass"] for c in v["calibration"]))  # fmt: skip
    assert len(v["calibration"]) == 5  # home, draw, away, over 2.5, BTTS yes
    again = gate.read_once(store, [], [], {}, g, g.opens_after + timedelta(days=30))
    assert again == v  # the stored verdict, never recomputed
    other = gate.Gate(**{**g.__dict__, "digest": "another rule"})
    with pytest.raises(gate.AlreadyRead):
        gate.read_once(store, sels, fc, kick, other, g.opens_after)


# ----------------------------------------------------------------- 4: the odds guard


def test_no_model_code_imports_the_edge_module_and_it_reads_no_odds_table() -> None:
    def imports_edge(f: Path) -> bool:
        for n in ast.walk(ast.parse(f.read_text())):
            if isinstance(n, ast.ImportFrom) and (n.module or "").startswith("adatta.edge"):
                return True
            if isinstance(n, ast.ImportFrom) and n.module == "adatta" and any(
                    a.name == "edge" for a in n.names):  # fmt: skip
                return True
            if isinstance(n, ast.Import) and any(a.name.startswith("adatta.edge")
                                                 for a in n.names):  # fmt: skip
                return True
        return False

    for d in ("adatta/model", "adatta/sim", "adatta/eval", "adatta/features"):
        assert not [f for f in Path(d).rglob("*.py") if imports_edge(f)], d
    for name in ("clv.py", "stats.py", "gate.py", "report.py"):
        tree = ast.parse(Path("adatta/edge", name).read_text())
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        assert not {x for x in names if "Odds" in x}, name


# ------------------------------------------------------------- the view, end to end


def test_edge_view_and_match_strip_from_stored_forecasts_and_odds(tmp_path: Path) -> None:
    w, mid = played_world(tmp_path, result=(2, 1))
    tick = NOW - K + timedelta(minutes=5)  # the forecast's own capture tick
    # two bookmakers price the home side long at decision time; it shortens by the close
    _odds(w, mid, "b1", "1X2", {"home": 6.0, "draw": 4.0, "away": 1.6}, tick)
    _odds(w, mid, "b2", "1X2", {"home": 7.0, "draw": 4.2, "away": 1.5}, tick)
    _odds(w, mid, "b1", "1X2", {"home": 3.0, "draw": 3.4, "away": 2.4}, timedelta(minutes=-10))
    _odds(w, mid, "b2", "1X2", {"home": 3.1, "draw": 3.3, "away": 2.3}, timedelta(minutes=-10))
    _odds(w, mid, "b2", "1X2", {"home": 1.1, "draw": 9.0, "away": 20.0}, timedelta(minutes=5))
    views._EDGE_CACHE.clear()
    v = views.edge(w.s, ctx(w), AFTER, milestone="initial", refresh=True)
    assert v.headline is not None and v.headline.thin and v.headline.verdict == "thin"
    home_clv = 6.5 * np.mean([clv.fair({"home": 3.0, "draw": 3.4, "away": 2.4},
                                       ("home", "draw", "away"))[0],
                              clv.fair({"home": 3.1, "draw": 3.3, "away": 2.3},
                                       ("home", "draw", "away"))[0]]) - 1  # fmt: skip
    sel = next(s for s in v.segments if s.dimension == "selection")
    row = next(r for r in sel.rows if r.key == "1X2 home")
    assert row.n == 1 and row.clv.mean == pytest.approx(home_clv)
    assert {s.dimension for s in v.segments} >= {"source", "milestone", "market", "favourite",
                                                 "confidence", "model", "competition"}  # fmt: skip
    assert v.test.status == "not started" and v.test.selections == 0
    assert all(r.calibration is not None for s in v.segments for r in s.rows)
    md = report.markdown(v)
    assert f"| All selections (thin) | {v.headline.n} | 1 |" in md  # selections, one match
    strip = views.match_view(w.s, ctx(w), mid, AFTER).edge
    assert strip is not None and strip.milestone == "initial"
    got = {r.selection: r for r in strip.rows}
    assert set(got) == {"home", "draw", "away"}  # every selection, not only EV > 0
    assert got["home"].odds == pytest.approx(6.5) and got["home"].won
    assert got["home"].clv == pytest.approx(home_clv)
