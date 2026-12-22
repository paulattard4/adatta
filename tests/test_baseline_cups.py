"""D151: the other countries' cups, the model check (no database, no requests)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
import pytest

from adatta.eval import baseline_cups as bc
from adatta.eval import holdout
from adatta.model import dixon_coles as dc
from adatta.model.c2_live import Fit

AT = datetime(2020, 3, 2, tzinfo=UTC)


def _fit() -> Fit:
    params = dc.Params(mu=0.1, mu_league=np.array([0.0, -0.1]), home_league=np.array([0.25, 0.3]),
                       attack=np.array([0.4, -0.2, 0.0]), defence=np.array([0.3, -0.1, 0.05]),
                       rho=-0.05)  # fmt: skip
    return Fit(bundle="x", as_of=AT, leagues=[10, 20], team_ids=np.array([1, 2, 3]),
               counts=np.array([30, 30, 4]), params=params, league_att=np.array([0.1, -0.3]),
               league_def=np.array([0.05, -0.2]), n_train=60, training_hash="h")  # fmt: skip


def _ties(rows: list[dict[str, Any]]) -> pl.DataFrame:
    base = {"cup_id": 90, "season": 2020, "kickoff": AT, "round": "Round of 16", "status": "FT",
            "hg": 1, "ag": 0, "role": "home", "single": True}  # fmt: skip
    return pl.DataFrame([{"match_id": i, **base, **r} for i, r in enumerate(rows)],
                        infer_schema_length=None)  # fmt: skip


def test_the_gate_matches_the_module() -> None:
    g = bc.gate()
    assert g["model"] in bc.MODELS and g["comparator"] in bc.MODELS
    assert g["opening"] in holdout.MARKERS
    assert set(g["dev_seasons"]).isdisjoint(g["holdout_seasons"])


@pytest.mark.parametrize(("home", "away", "league"), [(1, 2, 10), (3, 1, 20), (1, 99, 10)])
def test_with_both_terms_at_one_it_is_the_served_fit(home: int, away: int, league: int) -> None:
    """Including a side with no history, which gets its league's average side."""
    fit = _fit()
    part = bc.rate_parts(fit, home, away, league)
    lam, mu = bc.rates(pl.DataFrame([part]), 1.0, 1.0)
    got, _ = dc.score_matrix(float(lam[0]), float(mu[0]), part["rho"], 20)
    want, _ = fit.matrix(home, away, league, 20)
    assert np.allclose(got, want, atol=1e-14)


def test_the_terms_move_only_home_advantage_and_the_gap() -> None:
    d = pl.DataFrame([bc.rate_parts(_fit(), 1, 2, 10)])
    lam, mu = bc.rates(d, 1.0, 1.0)
    lam_h, mu_h = bc.rates(d, 0.0, 1.0)
    assert np.log(lam / lam_h) == pytest.approx(0.25) and mu_h == pytest.approx(mu)
    lam_s, mu_s = bc.rates(d, 1.0, 0.5)
    assert np.log(lam_s * mu_s) == pytest.approx(np.log(lam * mu))  # the same total strength
    assert lam_s < lam and mu_s > mu  # side 1 is the stronger


def test_sides_take_the_league_they_play_most_in_then_the_higher_one() -> None:
    df = pl.DataFrame({"season": [2020] * 5, "league_id": [10, 20, 20, 10, 20],
                       "home": [1, 1, 1, 5, 5], "away": [2, 3, 4, 6, 7]})  # fmt: skip
    got = {t: (lg, d) for t, _, lg, d in bc.sides(df, {10: 1, 20: 2}).iter_rows()}
    assert got[1] == (20, 2) and got[5] == (10, 1) and got[2] == (10, 1)


def test_a_swapped_tie_is_turned_round_and_a_side_outside_the_leagues_drops_it() -> None:
    side = pl.DataFrame({"team": [1, 2], "season": [2020, 2020], "league_id": [10, 20],
                         "div": [1, 2]})  # fmt: skip
    t, n = bc.shape(_ties([{"home": 1, "away": 2, "role": "swapped"}, {"home": 1, "away": 2},
                           {"home": 1, "away": 9}]), side)  # fmt: skip
    rows = {r["match_id"]: r for r in t.iter_rows(named=True)}
    assert n["both_fitted"] == 2 and set(rows) == {0, 1}
    assert (rows[0]["home"], rows[0]["hg"], rows[0]["league_id"]) == (2, 0, 20)
    assert rows[0]["division"] == bc.AWAY_UP and rows[1]["division"] == bc.HOME_UP


def test_only_a_one_match_tie_past_90_counts_as_level_without_a_score() -> None:
    side = pl.DataFrame({"team": [1, 2], "season": [2020, 2020], "league_id": [10, 10],
                         "div": [1, 1]})  # fmt: skip
    none = {"home": 1, "away": 2, "hg": None, "ag": None}
    t, n = bc.shape(_ties([{**none, "status": "PEN"}, {**none, "status": "AET", "single": False},
                           {**none, "status": "FT"},
                           {"home": 1, "away": 2, "status": "PEN", "ag": 1},
                           {"home": 1, "away": 2, "round": "Group Stage - 1"}]), side)  # fmt: skip
    level = dict(t.select("match_id", "level").iter_rows())
    assert level == {0: True, 3: False, 4: False} and n["left_out"] == 2
    assert dict(t.select("match_id", "stage").iter_rows())[4] == "group"


def test_a_one_match_tie_past_90_with_a_winner_at_90_is_a_draw_without_a_score() -> None:
    """The provider counted the extra-time goals in; a second leg may well have a winner."""
    side = pl.DataFrame({"team": [1, 2], "season": [2020, 2020], "league_id": [10, 10],
                         "div": [1, 1]})  # fmt: skip
    t, n = bc.shape(_ties([{"home": 1, "away": 2, "status": "AET", "hg": 2, "ag": 1},
                           {"home": 1, "away": 2, "status": "AET", "hg": 2, "ag": 1,
                            "single": False}]), side)  # fmt: skip
    assert t.select("level", "hg").rows() == [(True, None), (False, 2)] and n["corrected"] == 1


def test_a_tie_with_one_sides_score_alone_is_left_out() -> None:
    """The provider has two dev results with the home side's 90' score only, and two-legged
    ties past 90 with one; nothing is filled in (principle 8)."""
    side = pl.DataFrame({"team": [1, 2], "season": [2020, 2020], "league_id": [10, 10],
                         "div": [1, 1]})  # fmt: skip
    t, n = bc.shape(_ties([{"home": 1, "away": 2, "status": "FT", "hg": 2, "ag": None},
                           {"home": 1, "away": 2, "status": "AET", "hg": None, "ag": 0,
                            "single": False},
                           {"home": 1, "away": 2, "status": "AET", "hg": 0, "ag": None},
                           {"home": 1, "away": 2, "status": "FT", "hg": 1, "ag": 1}]),
                    side)  # fmt: skip
    assert t.select("match_id", "level").rows() == [(2, True), (3, False)]
    assert n["left_out"] == 2


def test_a_pair_listed_twice_met_once_and_a_second_leg_makes_two() -> None:
    later = AT + timedelta(days=14)
    met = [
        (90, 2020, 1, 2, AT),
        (90, 2020, 1, 2, AT),
        (90, 2020, 3, 4, AT),
        (90, 2020, 4, 3, later),
    ]
    assert bc.single(met) == [True, True, False, False]


def _world(n: int, h: float, s: float, seed: int = 1, years: range = range(2017, 2024)
           ) -> pl.DataFrame:  # fmt: skip
    """Synthetic ties whose scores follow the model with the terms given."""
    rng = np.random.default_rng(seed)
    div = rng.choice(bc.DIVISIONS, n)
    gap = rng.normal(0, 0.45, n) + np.select([div == bc.HOME_UP, div == bc.AWAY_UP], [0.4, -0.4], 0)
    year = rng.choice(list(years), n)
    d = pl.DataFrame({
        "match_id": np.arange(n), "cup_id": rng.choice([90, 96], n), "country": ["x"] * n,
        "family": rng.choice(["c2", "p6b"], n), "season": year, "year": year,
        "kickoff": [datetime(int(y), 5, 1, tzinfo=UTC) for y in year],
        "as_of": [datetime(int(y), 4, 27, tzinfo=UTC) for y in year],
        "division": div, "stage": rng.choice(["group", "knockout"], n), "role": ["home"] * n,
        "base": np.full(n, 0.1), "home_term": np.full(n, 0.3), "both": rng.normal(0, 0.1, n),
        "gap": gap, "rho": np.zeros(n), "n_prior": np.full(n, 30.0), "max_goals": [20] * n,
    })  # fmt: skip
    lam, mu = bc.rates(d, h, s)
    return d.with_columns(hg=pl.Series(rng.poisson(lam)), ag=pl.Series(rng.poisson(mu)),
                          level=pl.lit(False))  # fmt: skip


def test_the_terms_are_recovered_and_level_ties_carry_information() -> None:
    d = _world(12000, 0.5, 0.8)
    assert bc.fit_terms(d) == pytest.approx((0.5, 0.8), abs=0.08)
    level = d.with_columns(level=pl.col("hg") == pl.col("ag"))
    assert bc.fit_terms(level) == pytest.approx((0.5, 0.8), abs=0.08)


def test_nothing_from_the_same_year_or_later_reaches_the_terms_or_the_rates() -> None:
    d = _world(1500, 0.8, 1.0)
    pred, terms = bc.score(d, [2021], 3.0)
    late = pl.col("year") >= 2021
    other = d.with_columns(hg=pl.when(late).then(9).otherwise("hg"),
                           ag=pl.when(late).then(0).otherwise("ag"))  # fmt: skip
    pred2, terms2 = bc.score(other, [2021], 3.0)
    cols = ["match_id", "model", "p_home", "p_draw", "p_away"]
    assert terms == terms2 and pred.select(cols).equals(pred2.select(cols))


def test_a_label_does_not_let_a_later_tie_in() -> None:
    """Season 2023 can end in May 2024, after a season labelled 2024 has begun."""
    d = pl.DataFrame({"kickoff": [datetime(2023, 12, 31, 12, tzinfo=UTC),
                                  datetime(2023, 12, 31, 23, tzinfo=UTC),
                                  datetime(2024, 5, 1, tzinfo=UTC)]})  # fmt: skip
    assert bc.earlier(d, 2024, 3.0).height == 1


def test_a_right_model_passes_and_a_wrong_one_fails() -> None:
    g = bc.gate()
    good, _ = bc.score(_world(9000, 0.7, 0.9, seed=5), g["dev_seasons"], 3.0)
    v = bc.verdict(good, g)
    assert v["passed"], [c for c in v["checks"] if not c["passed"]]
    d = _world(9000, 0.7, 0.9, seed=5)
    noise = d.with_columns(gap=pl.Series(np.random.default_rng(2).permutation(d["gap"].to_numpy())))
    bad, _ = bc.score(noise, g["dev_seasons"], 3.0)
    assert not bc.verdict(bad, g)["passed"]


def test_level_ties_stay_out_of_the_goals_markets() -> None:
    d = _world(800, 1.0, 1.0).with_columns(level=(pl.col("hg") == pl.col("ag")))
    d = d.with_columns(hg=pl.when("level").then(None).otherwise("hg"),
                       ag=pl.when("level").then(None).otherwise("ag"))  # fmt: skip
    pred, _ = bc.score(d, [2023], 3.0)
    lv = pred.filter(pl.col("level"))
    assert (
        lv.height and (lv["outcome"] == 1).all() and lv["OU2.5:log_loss"].null_count() == lv.height
    )
    assert lv["1X2:log_loss"].null_count() == 0


def test_each_cup_is_judged_alone_or_in_the_group() -> None:
    g = bc.gate()
    rows = [(i, cup, d) for i, (cup, d) in enumerate(
        [(1, -0.1)] * 20 + [(2, 0.1)] * 20 + [(3, -0.2)] * 5 + [(4, -0.1)] * 30)]  # fmt: skip
    pred = pl.DataFrame([{"match_id": i, "cup_id": c, "model": m, "1X2:log_loss": 1.0 + x}
                         for i, c, d in rows
                         for m, x in ((g["model"], d), (g["comparator"], 0.0))])  # fmt: skip
    names = {1: ("a", "Cup"), 2: ("b", "Cup"), 3: ("c", "League Cup"), 4: ("d", "Super Cup"),
             5: ("e", "Shield")}  # fmt: skip
    got = {r["cup_id"]: r for r in bc.per_cup(pred, g, names)}
    assert [got[i]["judged"] for i in range(1, 6)] == ["alone", "alone", "group", "group", "group"]
    assert [got[i]["serve"] for i in range(1, 6)] == [True, False, True, True, True]


class _Store:
    def __init__(self, held: dict[str, bytes]) -> None:
        self.held = held

    def get(self, key: str) -> bytes:
        if key not in self.held:
            raise KeyError(key)
        return self.held[key]

    def put(self, key: str, data: bytes) -> None:
        raise AssertionError(f"nothing may be written: {key}")


@pytest.mark.parametrize("dev", [None, False])
def test_the_holdout_stays_shut_without_a_dev_pass(dev: bool | None, monkeypatch: Any,
                                                   tmp_path: Any) -> None:  # fmt: skip
    held = {} if dev is None else {"cups_b/dev.json": json.dumps({"verdict": {"passed": dev}})}
    monkeypatch.setattr("adatta.adapters.storage.try_get",
                        lambda s, k: held.get(k) and held[k].encode())  # fmt: skip
    with pytest.raises(SystemExit, match="only after a dev pass"):
        bc._run(None, _Store({}), "holdout", "r", tmp_path)


def test_a_window_is_read_once(monkeypatch: Any, tmp_path: Any) -> None:
    monkeypatch.setattr("adatta.adapters.storage.try_get", lambda s, k: b"{}")
    with pytest.raises(SystemExit, match="read once"):
        bc._run(None, _Store({}), "dev", "r", tmp_path)


def test_dev_then_holdout_end_to_end_on_made_up_results(monkeypatch: Any, tmp_path: Any) -> None:
    """The commands themselves: reports are stored, each window once, the holdout after dev."""
    held: dict[str, bytes] = {holdout.MARKER: b"{}"}

    class Store:
        def put(self, key: str, data: bytes) -> None:
            held[key] = data

        def get(self, key: str) -> bytes:
            return held[key]

    world = _world(13000, 0.7, 0.9, seed=5, years=range(2017, 2026))
    asked: list[list[int]] = []

    def gather(_: Any, seasons: Any, checks: int = 0) -> tuple[pl.DataFrame, list[dict[str, Any]]]:
        asked.append(list(seasons))
        part = world.filter(pl.col("season").is_in(list(seasons)))
        return part, [{"country": "x", "checked": checks, "leaks": 0}]

    monkeypatch.setattr("adatta.adapters.storage.try_get", lambda s, k: held.get(k))
    monkeypatch.setattr(holdout, "try_get", lambda s, k: held.get(k))
    monkeypatch.setattr(bc, "gather", gather)
    monkeypatch.setattr(bc, "countries", lambda s: {"Netherlands": None, "Portugal": None})
    dev = bc._run(None, Store(), "dev", "r1", tmp_path)
    assert dev["verdict"]["passed"] and max(asked[0]) == 2023  # the holdout is not even loaded
    assert json.loads(held["cups_b/dev.json"])["verdict"]["passed"] is True
    hold = bc._run(None, Store(), "holdout", "r2", tmp_path)
    assert {t["year"] for t in hold["terms"]} == {2024, 2025}
    assert json.loads(held[holdout.MARKERS["cups_b"]])["run_id"] == "r2"
    if hold["verdict"]["passed"]:
        assert {c["cup_id"] for c in hold["cups"]} >= {90, 96, 97}
    assert all(isinstance(x, str) for x in bc.show(dev) + bc.show(hold))
