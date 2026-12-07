"""D81: every served market's odds as a compact summary per capture (odds_summary): the
provider's bet types in our market names (the adapter alone knows them), the margin-free
consensus over the bookmakers quoting a market whole, and the capture tick writing the rows.
Synthetic payloads only."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from test_capture import Harness, full_timeline

from adatta.adapters import api_football_capture as afc
from adatta.capture import odds_summary as osm
from adatta.db import models


def _item(books: dict[str, dict[str, list[tuple[str, float]]]]) -> dict[str, object]:
    return {"bookmakers": [{"name": bk, "bets": [
        {"name": bet, "values": [{"value": v, "odd": str(o)} for v, o in vals]}
        for bet, vals in bets.items()]} for bk, bets in books.items()]}  # fmt: skip


def test_provider_bet_types_map_to_our_markets() -> None:
    item = _item({"B": {
        "Goals Over/Under": [("Over 0.5", 1.05), ("Under 0.5", 9.0), ("Over 1.75", 1.6)],
        "Double Chance": [("Home/Draw", 1.3), ("Home/Away", 1.25), ("Draw/Away", 1.9)],
        "Home/Away": [("Home", 1.5), ("Away", 2.6)],
        "Asian Handicap": [("Home -0.5", 2.0), ("Away -0.5", 1.8), ("Away +1.5", 5.0)],
        "Handicap Result": [("Home +1", 1.3), ("Draw +1", 5.0), ("Away +1", 8.0)],
        "Exact Score": [("2:1", 9.0)],
        "First Half Winner": [("Home", 2.9), ("Draw", 2.1), ("Away", 3.9)],
        "HT/FT Double": [("Draw/Home", 5.0)],
        "Total - Home": [("Over 1.5", 2.2), ("Under 1.5", 1.6)],
        "Clean Sheet - Away": [("Yes", 3.5), ("No", 1.25)],
        "Odd/Even": [("Odd", 1.9)],  # not served
    }})  # fmt: skip
    got = {(p.market, p.line, p.selection) for p in afc.parse_extra_odds(item)}
    assert ("OU", 0.5, "over") in got and ("OU", 1.75, "over") not in got  # served lines only
    assert {("DC", None, "1X"), ("DC", None, "12"), ("DC", None, "X2")} <= got
    assert {("DNB", None, "home"), ("DNB", None, "away")} <= got
    # both legs carry the home side's line: "Away -0.5" is the away side of home -0.5
    assert {("AH", -0.5, "home"), ("AH", -0.5, "away"), ("AH", 1.5, "away")} <= got
    assert {("EH", 1.0, "home"), ("EH", 1.0, "draw"), ("EH", 1.0, "away")} <= got
    assert ("SCORE", None, "2-1") in got and ("HTFT", None, "X/1") in got
    assert ("HT1X2", None, "X") in got and ("TTH", 1.5, "under") in got
    assert ("CLEANA", None, "yes") in got
    assert not any(m == "ODDEVEN" for m, _, _ in got)


# The shape of a stored /odds payload (match 139095, Erzurumspor v Kocaelispor, close capture
# of 2026-12-06): Bet365's Asian Handicap ladder as the provider lists it, quarter and whole
# lines included, and its three-way Handicap Result. Each "Home L" / "Away L" pair is one
# market at the home side's line L: their implied probabilities sum to about 1.06.
AH_LADDER = [
    ("Home -1.25", 5.75), ("Away -1.25", 1.14), ("Home -1", 5.00), ("Away -1", 1.17),
    ("Home -0.75", 3.45), ("Away -0.75", 1.30), ("Home -0.5", 2.68), ("Away -0.5", 1.45),
    ("Home -0.25", 2.30), ("Away -0.25", 1.60), ("Home +0", 1.95), ("Away +0", 1.85),
    ("Home +0.25", 1.62), ("Away +0.25", 2.25), ("Home +0.5", 1.48), ("Away +0.5", 2.60),
    ("Home +0.75", 1.32), ("Away +0.75", 3.30), ("Home +1", 1.18), ("Away +1", 4.65),
    ("Home -1.5", 6.00), ("Away -1.5", 1.12), ("Home +1.25", 1.15), ("Away +1.25", 5.50),
    ("Home +1.5", 1.13), ("Away +1.5", 5.90), ("Home -2.5", 15.00), ("Away -2.5", 1.03),
    ("Home +2.5", 1.02), ("Away +2.5", 17.00),
]  # fmt: skip
EH_LADDER = [
    ("Home -1", 6.00), ("Away -1", 1.44), ("Draw -1", 4.33), ("Home +1", 1.44),
    ("Draw +1", 4.33), ("Away +1", 6.00),
]  # fmt: skip


@pytest.mark.parametrize("line", [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5])
def test_asian_handicap_legs_both_carry_the_home_sides_line(line: float) -> None:
    item = _item({"Bet365": {"Asian Handicap": AH_LADDER}})
    got = {(p.line, p.selection): p.decimal_odds for p in afc.parse_extra_odds(item)
           if p.market == "AH"}  # fmt: skip
    raw = dict(AH_LADDER)
    assert got[(line, "home")] == raw[f"Home {line:+g}"]
    assert got[(line, "away")] == raw[f"Away {line:+g}"]  # never "Away" at -line
    # the two legs are one market: a bookmaker's margin, not two long shots
    assert 1.0 < 1 / got[(line, "home")] + 1 / got[(line, "away")] < 1.1


def test_asian_handicap_serves_the_half_lines_only() -> None:
    item = _item({"Bet365": {"Asian Handicap": AH_LADDER}})
    lines = {p.line for p in afc.parse_extra_odds(item) if p.market == "AH"}
    assert lines == {-2.5, -1.5, -0.5, 0.5, 1.5, 2.5}  # no push or quarter lines


def test_the_away_plus_one_and_a_half_on_139095_is_the_short_price() -> None:
    """The reported row: Away +1.5 (home line -1.5) was shown at 5.88 against 49.9% implied.
    It is the provider's "Away -1.5" at 1.12, about 84% after the margin."""
    item = _item({"Bet365": {"Asian Handicap": AH_LADDER}})
    rows = {(r.market, r.line, r.selection): r
            for r in osm.summarise(afc.parse_extra_odds(item))}  # fmt: skip
    away = rows[("AH", -1.5, "away")]
    assert away.odds_mean == 1.12
    assert away.fair_p == pytest.approx((1 / 1.12) / (1 / 6.00 + 1 / 1.12))
    assert rows[("AH", -1.5, "home")].odds_mean == 6.00
    assert rows[("AH", 1.5, "away")].odds_mean == 5.90  # away at -1.5: the long price
    for line in (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5):
        h, a = rows[("AH", line, "home")], rows[("AH", line, "away")]
        assert h.fair_p + a.fair_p == pytest.approx(1.0)
        # the favourite of each pair is the shorter price (no ~50/50 pairs of long shots)
        assert (h.fair_p > 0.5) == (h.odds_mean < a.odds_mean)


def test_european_handicap_keeps_the_home_sides_line_for_all_three() -> None:
    item = _item({"Bet365": {"Handicap Result": EH_LADDER}})
    got = {(p.line, p.selection): p.decimal_odds for p in afc.parse_extra_odds(item)
           if p.market == "EH"}  # fmt: skip
    assert got == {(1.0, "home"): 1.44, (1.0, "draw"): 4.33, (1.0, "away"): 6.00}
    assert 1.0 < sum(1 / o for o in got.values()) < 1.15  # one three-way market


def test_the_summary_is_the_margin_free_consensus_of_whole_markets() -> None:
    P = afc.Price
    prices = [P("A", "AH", -0.5, "home", 2.0), P("A", "AH", -0.5, "away", 1.8),
              P("Pinnacle", "AH", -0.5, "home", 2.1), P("Pinnacle", "AH", -0.5, "away", 1.85),
              P("C", "AH", -0.5, "home", 2.4),  # not whole: left out
              P("A", "DC", None, "1X", 1.3), P("A", "DC", None, "12", 1.25),
              P("A", "DC", None, "X2", 1.9),
              P("A", "SCORE", None, "1-0", 7.0), P("A", "SCORE", None, "2-1", 9.0),
              P("A", "SCORE", None, "6-0", 400.0)]  # fmt: skip
    rows = {(r.market, r.line, r.selection): r for r in osm.summarise(prices)}
    home = rows[("AH", -0.5, "home")]
    fa = (1 / 2.0) / (1 / 2.0 + 1 / 1.8)
    fp = (1 / 2.1) / (1 / 2.1 + 1 / 1.85)
    assert home.books == 2 and home.fair_p == pytest.approx((fa + fp) / 2)
    assert home.odds_mean == pytest.approx(2.05) and home.odds_best == 2.1
    assert home.sharp_odds == 2.1 and home.sharp_p == pytest.approx(fp)
    dc = [rows[("DC", None, s)].fair_p for s in ("1X", "12", "X2")]
    assert sum(dc) == pytest.approx(2.0)  # each result counted twice
    assert rows[("DC", None, "1X")].sharp_p is None
    sc = rows[("SCORE", None, "1-0")]
    six = (1 / 400.0) / (1 / 7.0 + 1 / 9.0 + 1 / 400.0)  # de-margined with the rest, not stored
    assert sc.fair_p + rows[("SCORE", None, "2-1")].fair_p == pytest.approx(1.0 - six)
    assert ("SCORE", None, "6-0") not in rows


def test_the_capture_tick_writes_the_summary(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    for t in full_timeline():
        h.tick(t)
    with Session(h.engine) as s:
        rows = s.scalars(select(models.OddsSummary)).all()
        caps = {c.capture_id for c in s.scalars(select(models.OddsCapture))}
    assert rows and {r.capture_id for r in rows} <= caps
    got = {(r.market, r.line, r.selection) for r in rows}
    assert ("SCORE", None, "1-0") in got  # its one quoted score
    assert ("OU", 3.5, "over") not in got  # over 3.5 without its under: not whole
    sc = next(r for r in rows if r.market == "SCORE")
    assert sc.books == 1 and sc.sharp_odds == 8.0 and sc.fair_p == pytest.approx(1.0)


def test_the_group_selections_carry_the_market_before_kickoff(tmp_path: Path) -> None:
    from test_dashboard_api import ctx
    from test_played_view import AFTER, played_world
    from test_serve import K

    from adatta.adapters.normalize import SOURCE_ID
    from adatta.api import views

    w, mid = played_world(tmp_path, (2, 1))
    for kind, at, p in (("T-60m", K - timedelta(hours=2), 0.55),
                        ("close", K + timedelta(minutes=5), 0.10)):  # fmt: skip
        cap = models.OddsCapture(match_id=mid, source_id=SOURCE_ID, snapshot_kind=kind,
                                 status="captured", observed_at=at, n_bookmakers=3)  # fmt: skip
        w.s.add(cap)
        w.s.flush()
        w.s.add(models.OddsSummary(
            match_id=mid, source_id=SOURCE_ID, capture_id=cap.capture_id, snapshot_kind=kind,
            observed_at=at, market="DC", line=None, selection="1X", books=3, fair_p=p,
            odds_mean=1.7, odds_best=1.8))  # fmt: skip
    w.s.commit()
    from adatta.api import market

    market._HAS_SUMMARY.clear()
    sels = views.played(w.s, ctx(w), AFTER, group="result").matches[0].extra
    dc = next(s for s in sels if s.market == "DC" and s.selection == "1X")
    assert dc.mkt is not None and dc.mkt.p == 0.55 and dc.mkt.best == 1.8  # not the in-play row
    assert next(s for s in sels if s.market == "DC" and s.selection == "X2").mkt is None


def test_every_served_market_settles_and_is_named() -> None:
    from adatta.sim import derived

    ci = derived.came_in
    assert ci("HT1X2", None, "X", 2, 1, (0, 0)) is True
    assert (
        ci("HTFT", None, "X/1", 2, 1, (1, 1)) is True
        and ci("HTFT", None, "1/1", 2, 1, (1, 1)) is False
    )
    assert ci("HTOU", 0.5, "over", 2, 1, (1, 0)) is True
    assert ci("OU", 1.5, "over", 2, 1) is True and ci("OU", 3.5, "under", 2, 1) is True
    assert ci("DNB", None, "home", 1, 1) is None  # void
    assert ci("AH", -1.5, "home", 2, 1) is False and ci("EH", -1.0, "draw", 2, 1) is True
    assert ci("SCORE", None, "2-1", 2, 1) is True and ci("TTA", 0.5, "over", 2, 1) is True
    with pytest.raises(ValueError):
        ci("HT1X2", None, "1", 2, 1)  # needs the half-time score
    names = [derived.market_name(*k) for k in (("OU", 1.5), ("AH", -0.5), ("EH", 1.0),
                                               ("HT1X2", None))]  # fmt: skip
    assert names == ["OU1.5", "AH-0.5", "EH+1", "HT1X2"]
    assert derived.selection_label("AH", -0.5, "away") == "Away +0.5"
    assert derived.selection_label("HTFT", None, "X/1") == "HT/FT D/H"
    assert derived.market_label("EH", -1.0) == "European handicap (home −1)"


def test_edge_selections_from_the_summary() -> None:
    from datetime import UTC, datetime, timedelta

    from adatta.edge import clv

    k = datetime(2026, 11, 28, 15, tzinfo=UTC)
    gen = k - timedelta(hours=24)
    fc: clv.Forecast = {("OU1.5", "over"): (0.80, 0.1), ("OU1.5", "under"): (0.20, 0.1)}
    q: list[clv.SumQuote] = [
        ("OU1.5", "over", gen - timedelta(hours=7), 0.70, 1.40, 1.45, 5, 1.42, 0.71),  # too early
        ("OU1.5", "over", gen + timedelta(minutes=5), 0.72, 1.36, 1.40, 5, 1.38, 0.73),
        ("OU1.5", "under", gen + timedelta(minutes=5), 0.28, 3.4, 3.6, 5, 3.5, 0.27),
        ("OU1.5", "over", k - timedelta(minutes=1), 0.76, 1.30, 1.33, 5, 1.31, 0.77),
        ("OU1.5", "over", k + timedelta(minutes=5), 0.99, 1.01, 1.01, 5, 1.01, 0.99),
    ]  # in play
    sels = clv.summary_selections(1, k, {"T-24h": (gen, fc)}, q, {("OU1.5", "over"): True},
                                  sources=("consensus", "best", "sharp"))  # fmt: skip
    by = {x.source: x for x in sels}
    assert set(by) == {"consensus", "best", "sharp"}  # under: EV 0.2 x 3.4 - 1 < 0
    c = by["consensus"]
    assert (c.odds, c.decision_p, c.close_p, c.won) == (1.36, 0.72, 0.76, True)
    assert c.clv == pytest.approx(1.36 * 0.76 - 1)
    assert by["best"].odds == 1.40 and by["sharp"].close_p == 0.77


def test_the_bets_page_takes_a_groups_markets(tmp_path: Path) -> None:
    from test_dashboard_api import ctx
    from test_played_view import AFTER, played_world
    from test_serve import K

    from adatta.adapters.normalize import SOURCE_ID
    from adatta.api import market, views

    w, mid = played_world(tmp_path, (2, 1))
    cap = models.OddsCapture(match_id=mid, source_id=SOURCE_ID, snapshot_kind="T-60m",
                             status="captured", observed_at=K - timedelta(hours=2),
                             n_bookmakers=3)  # fmt: skip
    w.s.add(cap)
    w.s.flush()
    for sel, p, o in (("1X", 0.05, 1.7), ("X2", 0.99, 1.01)):
        w.s.add(models.OddsSummary(
            match_id=mid, source_id=SOURCE_ID, capture_id=cap.capture_id, snapshot_kind="T-60m",
            observed_at=cap.observed_at, market="DC", line=None, selection=sel, books=3,
            fair_p=p, odds_mean=o, odds_best=o + 0.1))  # fmt: skip
    w.s.commit()
    market._HAS_SUMMARY.clear()
    bets = views.bets(w.s, ctx(w), AFTER, group="result").bets
    dc = [b for b in bets if b.market == "DC"]
    assert [(b.selection, b.won, b.odds_mean, b.label) for b in dc] == [
        ("1X", True, 1.7, "Home or draw")
    ]
    assert dc[0].market_label == "Double chance" and dc[0].gap == pytest.approx(dc[0].ours - 0.05)
    assert all(b.market == "DC" for b in bets)  # only priced selections are bets


def test_an_upcoming_match_shows_the_score_furthest_above_the_market(tmp_path: Path) -> None:
    from test_dashboard_api import NOW, ctx
    from test_serve import AS_OF, K, World

    from adatta.adapters.normalize import SOURCE_ID
    from adatta.api import market, schemas, views

    w = World(tmp_path)
    w.refit(AS_OF)
    mid = w.fixture(K)
    w.tick(NOW)
    market._HAS_SUMMARY.clear()

    def head(group: str = "score") -> schemas.Headline:
        fl = views.fixture_list(w.s, ctx(w), NOW, end=K + timedelta(days=1), group=group)
        row = next(f for g in fl.competitions for f in g.fixtures if f.match_id == mid)
        assert row.headline is not None
        return row.headline

    assert head().pick is None  # no price yet
    likeliest = [s.selection for s in head().extra]
    ours = {r.selection: r.probability for r in w.s.scalars(select(models.MarketProjection).where(
        models.MarketProjection.match_id == mid, models.MarketProjection.market_type == "SCORE"))
        if r.selection != "other"}  # fmt: skip
    far = min(ours, key=lambda k: ours[k])  # nowhere near the three likeliest
    assert len(likeliest) == 3 and far not in likeliest

    def price(kind: str, at: timedelta, gaps: dict[str, float]) -> None:
        cap = models.OddsCapture(match_id=mid, source_id=SOURCE_ID, snapshot_kind=kind,
                                 status="captured", observed_at=NOW - at,
                                 n_bookmakers=3)  # fmt: skip
        w.s.add(cap)
        w.s.flush()
        for sel, g in gaps.items():
            w.s.add(models.OddsSummary(
                match_id=mid, source_id=SOURCE_ID, capture_id=cap.capture_id,
                snapshot_kind=kind, observed_at=cap.observed_at, market="SCORE", line=None,
                selection=sel, books=3, fair_p=ours[sel] - g, odds_mean=9.0,
                odds_best=9.5))  # fmt: skip
        w.s.commit()

    price("T-7d", timedelta(hours=1), {k: -0.01 for k in ours})
    assert head().pick is None  # none above the market
    price("T-24h", timedelta(minutes=30), {likeliest[0]: ours[far] / 4, far: ours[far] / 2})
    h = head()
    assert h.pick is not None and h.pick.mkt is not None
    assert h.pick.selection == far and h.pick.mkt.best == 9.5
    assert [s.selection for s in h.extra] == likeliest  # the row's own three are unchanged
    assert head("goals").pick is None  # correct score only


def test_the_rebuild_replaces_one_markets_rows_from_the_raw_payloads(tmp_path: Path) -> None:
    """The 2026-12-06 repair: AH rows written with the old away-leg sign are replaced from the
    stored payloads; the other markets' rows are untouched; a second run changes nothing."""
    import gzip
    import json

    from adatta.adapters.storage import LocalStore

    h = Harness(tmp_path)
    for t in full_timeline():
        h.tick(t)
    store = LocalStore(tmp_path)
    item = _item({"Bet365": {"Asian Handicap": AH_LADDER}})
    with Session(h.engine) as s:
        caps = s.scalars(select(models.OddsCapture).where(
            models.OddsCapture.storage_key.is_not(None))).all()  # fmt: skip
        assert caps
        for key in {c.storage_key for c in caps}:
            assert key is not None
            store.put(key, gzip.compress(json.dumps({"response": [item]}).encode()))
        c = caps[0]
        s.add(models.OddsSummary(  # as the old mapping wrote it: Away +1.5 at the long price
            match_id=c.match_id, source_id=c.source_id, capture_id=c.capture_id,
            snapshot_kind=c.snapshot_kind, observed_at=c.observed_at, market="AH", line=-1.5,
            selection="away", books=1, fair_p=0.4958, odds_mean=5.90, odds_best=5.90))  # fmt: skip
        s.commit()
        others = s.scalar(select(func.count()).select_from(models.OddsSummary)
                          .where(models.OddsSummary.market != "AH"))  # fmt: skip

        n = osm.rebuild_market(s, store, "AH")
        assert n["deleted"] == 1 and n["missing"] == 0
        assert n["written"] == 12 * len(caps)  # six half lines, two sides, every capture
        OS = models.OddsSummary
        row = s.scalars(select(OS).where(
            OS.capture_id == c.capture_id, OS.market == "AH", OS.line == -1.5,
            OS.selection == "away")).one()  # fmt: skip
        assert row.odds_mean == 1.12 and row.fair_p > 0.8
        assert s.scalar(select(func.count()).select_from(models.OddsSummary)
                        .where(models.OddsSummary.market != "AH")) == others  # fmt: skip

        again = osm.rebuild_market(s, store, "AH")
        assert again["deleted"] == again["written"] == n["written"]
