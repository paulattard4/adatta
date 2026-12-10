"""The bets page (docs/DASHBOARD_TASKS.md, "Bets above the market"): every selection we rated
above the market before kickoff, 1 unit at the bookmakers' odds as quoted, settled at 90'."""

from datetime import timedelta
from pathlib import Path

import pytest
from test_dashboard_api import ctx
from test_played_view import _odds, played_world
from test_serve import K

from adatta.api import schemas as sc
from adatta.api import views


def _prob(p: float) -> sc.Prob:
    return sc.Prob(p=p, lo=max(p - 0.1, 0.0), hi=min(p + 0.1, 1.0))


def _match(hg: int, ag: int, market: sc.PlayedMarket | None) -> sc.PlayedMatch:
    outcome = "home" if hg > ag else "draw" if hg == ag else "away"
    scores = sc.PlayedScores(log_loss_1x2=1.0, rps_1x2=0.2, brier_1x2=0.6, log_loss_ou25=None,
                             log_loss_btts=None)  # fmt: skip
    return sc.PlayedMatch(
        match_id=7, kickoff=K, competition_id=1, competition="L39", competition_tier="1",
        team_level="senior", home="A", away="B", home_goals=hg, away_goals=ag, outcome=outcome,
        milestone="close", generated_at=K - timedelta(hours=1), home_p=_prob(0.5),
        draw_p=_prob(0.3), away_p=_prob(0.2), over25=_prob(0.6), btts=_prob(0.4), scores=scores,
        market=market,
    )  # fmt: skip


def _market(prices: dict[str, tuple[float, float]]) -> sc.PlayedMarket:
    scores = sc.PlayedScores(log_loss_1x2=1.0, rps_1x2=0.2, brier_1x2=0.6, log_loss_ou25=None,
                             log_loss_btts=None)  # fmt: skip
    return sc.PlayedMarket(
        home=0.4, draw=0.25, away=0.35, over25=0.55, btts=0.5, bookmakers=3, scores=scores,
        prices={k: sc.MarketPrice(mean=a, best=b, bookmakers=3) for k, (a, b) in prices.items()},
    )  # fmt: skip


ALL = {"home": (2.4, 2.5), "draw": (3.8, 4.0), "away": (2.7, 2.8), "over": (1.75, 1.8),
       "under": (2.05, 2.1), "yes": (1.9, 2.0), "no": (1.85, 1.9)}  # fmt: skip


def test_every_selection_above_the_market_is_one_bet_settled_at_90_minutes() -> None:
    # ours 0.50 / 0.30 / 0.20 against 0.40 / 0.25 / 0.35: home and draw are above it (two
    # in a three-way market); over 0.60 against 0.55; BTTS no 0.60 against 0.50.
    bets = views.bet_rows(_match(2, 1, _market(ALL)), "England")
    got = {(b.market, b.selection): b for b in bets}
    assert set(got) == {("1X2", "home"), ("1X2", "draw"), ("OU2.5", "over"), ("BTTS", "no")}
    home = got[("1X2", "home")]
    assert home.won and home.gap == pytest.approx(0.1) and home.market_p == 0.4
    assert (home.odds_mean, home.odds_best, home.bookmakers) == (2.4, 2.5, 3)
    assert home.country == "England" and not home.point
    assert not got[("1X2", "draw")].won
    assert got[("OU2.5", "over")].won  # three goals
    assert not got[("BTTS", "no")].won  # both scored
    assert got[("BTTS", "no")].ours == pytest.approx(0.6)
    # 0-0: under, draw and BTTS no come in
    zero = {(b.market, b.selection): b.won for b in views.bet_rows(_match(0, 0, _market(ALL)), "")}
    assert zero == {("1X2", "home"): False, ("1X2", "draw"): True, ("OU2.5", "over"): False,
                    ("BTTS", "no"): True}  # fmt: skip


def test_no_market_or_no_quoted_price_is_no_bet() -> None:
    assert views.bet_rows(_match(1, 0, None), "") == []
    partial = {k: v for k, v in ALL.items() if k not in ("draw", "over")}
    got = {(b.market, b.selection) for b in views.bet_rows(_match(1, 0, _market(partial)), "")}
    assert got == {("1X2", "home"), ("BTTS", "no")}


def test_bets_endpoint_reads_the_last_quoted_prices_before_kickoff(tmp_path: Path) -> None:
    w, mid = played_world(tmp_path, result=(2, 1))
    # two bookmakers price the home side long, so the market is below ours on it
    _odds(w, mid, "b1", "1X2", {"home": 6.0, "draw": 4.0, "away": 1.6}, timedelta(hours=-3))
    _odds(w, mid, "b2", "1X2", {"home": 7.0, "draw": 4.2, "away": 1.5}, timedelta(hours=-1))
    _odds(w, mid, "b2", "1X2", {"home": 1.1, "draw": 9.0, "away": 20.0}, timedelta(minutes=5))
    out = views.bets(w.s, ctx(w), K + timedelta(days=1))
    rows = [b for b in out.bets if b.match_id == mid]
    home = next(b for b in rows if b.selection == "home")
    assert home.market == "1X2" and home.won  # 2-1
    assert home.odds_mean == pytest.approx(6.5) and (home.odds_best, home.bookmakers) == (7.0, 2)
    assert all(b.gap > 0 and b.ours > b.market_p for b in rows)
    assert home.country == "X"  # the competition's country


def test_the_played_page_takes_the_bets_filters() -> None:
    """views.PlayedFilter (owner, 2026-11-30): match filters by competition, country, level and
    model; selection filters keep a match with a bet that meets them (bet_rows)."""
    m = _match(2, 1, _market(ALL)).model_copy(update={"country": "England"})
    F = views.PlayedFilter
    assert F().keep(m)
    assert F(countries=("England",), competitions=(1,), level="senior", model="full").keep(m)
    assert not F(countries=("Spain",)).keep(m) and not F(competitions=(2,)).keep(m)
    assert not F(model="point").keep(m)
    # bets on this match: home (gap 10, odds 2.4/2.5), draw (5), over (5), BTTS no (10)
    assert F(markets=("1X2",)).keep(m) and F(selections=("no",)).keep(m)
    assert not F(selections=("away", "under", "yes")).keep(m)  # none of them is above the market
    assert F(gap_min=9.5).keep(m) and not F(gap_min=10.5).keep(m)
    assert F(markets=("OU2.5",), gap_max=6).keep(m) and not F(markets=("OU2.5",), gap_min=6).keep(m)
    assert F(selections=("home",), odds_min=2.45, settle="best").keep(m)
    assert not F(selections=("home",), odds_min=2.45).keep(m)  # the average is 2.40
    assert not F(markets=("1X2",)).keep(_match(2, 1, None))  # no market: no bet


def test_decision_at_reads_the_forecast_milestone_and_its_odds(tmp_path: Path) -> None:
    """Decision at (owner, 2026-11-30): a milestone's forecast against the odds when it was
    published (from 6 h before it to 30 min after, D80), not the last before kickoff; a
    milestone the match never had leaves it out."""
    from test_played_view import AFTER, NOW

    w, mid = played_world(tmp_path, result=(2, 1))
    tick = NOW - K + timedelta(minutes=5)  # the initial forecast's own capture tick
    _odds(w, mid, "b1", "1X2", {"home": 6.0, "draw": 4.0, "away": 1.6}, tick)
    _odds(w, mid, "b2", "1X2", {"home": 7.0, "draw": 4.2, "away": 1.5}, tick)
    _odds(w, mid, "b1", "1X2", {"home": 5.0, "draw": 4.0, "away": 1.7}, timedelta(minutes=-10))
    _odds(w, mid, "b2", "1X2", {"home": 5.5, "draw": 4.1, "away": 1.6}, timedelta(minutes=-10))
    last = next(b for b in views.bets(w.s, ctx(w), AFTER).bets if b.selection == "home")
    at = next(b for b in views.bets(w.s, ctx(w), AFTER, "initial").bets if b.selection == "home")
    assert last.odds_mean == pytest.approx(5.25) and at.odds_mean == pytest.approx(6.5)
    assert at.milestone == "initial"
    assert views.bets(w.s, ctx(w), AFTER, "T-24h").bets == []  # never forecast at T-24h
    v = views.played(w.s, ctx(w), AFTER, milestone="initial")
    assert [m.match_id for m in v.matches] == [mid]
    assert v.matches[0].market is not None and v.matches[0].market.prices[
        "home"
    ].mean == pytest.approx(6.5)
    assert views.played(w.s, ctx(w), AFTER, milestone="T-24h").matches == []


def test_opening_reads_the_first_odds_against_the_forecast_then_in_force(tmp_path: Path) -> None:
    """ "initial" as the opening line (owner, 2026-12-10): the bookmakers' first prices, against
    the latest forecast generated at or before them, however long after it they opened; a match
    whose odds opened before any forecast of ours is left out."""
    from test_played_view import AFTER, NOW

    w, mid = played_world(tmp_path, result=(2, 1))
    opened = (NOW - K) / 2  # halfway from our first forecast to kickoff: far outside 6 h / 30 min
    _odds(w, mid, "b1", "1X2", {"home": 6.0, "draw": 4.0, "away": 1.6}, opened)
    _odds(w, mid, "b1", "1X2", {"home": 5.0, "draw": 4.0, "away": 1.7}, timedelta(minutes=-10))
    at = next(b for b in views.bets(w.s, ctx(w), AFTER, "initial").bets if b.selection == "home")
    assert at.odds_mean == pytest.approx(6.0)  # the opening price, not the later 5.0
    v = views.played(w.s, ctx(w), AFTER, milestone="initial")
    assert v.matches[0].generated_at == K + opened
    _odds(
        w, mid, "b2", "1X2", {"home": 6.0, "draw": 4.0, "away": 1.6}, NOW - K - timedelta(hours=1)
    )
    assert views.bets(w.s, ctx(w), AFTER, "initial").bets == []  # opened before our forecast
    assert views.played(w.s, ctx(w), AFTER, milestone="initial").matches == []
