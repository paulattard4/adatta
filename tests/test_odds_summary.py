"""D81: every served market's odds as a compact summary per capture (odds_summary): the
provider's bet types in our market names (the adapter alone knows them), the margin-free
consensus over the bookmakers quoting a market whole, and the capture tick writing the rows.
Synthetic payloads only."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import select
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
        "Asian Handicap": [("Home -0.5", 2.0), ("Away +0.5", 1.8), ("Away -1.5", 5.0)],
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
    # "Away +0.5" is the home side at -0.5; "Away -1.5" the home side at +1.5
    assert {("AH", -0.5, "home"), ("AH", -0.5, "away"), ("AH", 1.5, "away")} <= got
    assert {("EH", 1.0, "home"), ("EH", 1.0, "draw"), ("EH", 1.0, "away")} <= got
    assert ("SCORE", None, "2-1") in got and ("HTFT", None, "X/1") in got
    assert ("HT1X2", None, "X") in got and ("TTH", 1.5, "under") in got
    assert ("CLEANA", None, "yes") in got
    assert not any(m == "ODDEVEN" for m, _, _ in got)


def test_the_summary_is_the_margin_free_consensus_of_whole_markets() -> None:
    P = afc.Price
    prices = [P("A", "AH", -0.5, "home", 2.0), P("A", "AH", -0.5, "away", 1.8),
              P("Pinnacle", "AH", -0.5, "home", 2.1), P("Pinnacle", "AH", -0.5, "away", 1.85),
              P("C", "AH", -0.5, "home", 2.4),  # not whole: left out
              P("A", "DC", None, "1X", 1.3), P("A", "DC", None, "12", 1.25),
              P("A", "DC", None, "X2", 1.9),
              P("A", "SCORE", None, "1-0", 7.0), P("A", "SCORE", None, "2-1", 9.0)]  # fmt: skip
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
    assert sc.fair_p + rows[("SCORE", None, "2-1")].fair_p == pytest.approx(1.0)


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
    from datetime import timedelta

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
