"""D158 part 7: value picks and alerts on every competition and market, each with its label;
the sealed edge test keeps the markets D158 added out (the 2026-12-25 amendment)."""

from __future__ import annotations

from adatta.api import views
from adatta.capture import odds_alert
from adatta.db import models


def _price(market: str, sel: str, odds: float, line: float | None = None) -> models.OddsSnapshot:
    return models.OddsSnapshot(market=market, selection=sel, line=line, decimal_odds=odds,
                               bookmaker="Pinnacle")  # fmt: skip


def test_an_alert_marks_untested_and_failed_markets_only() -> None:
    prices = [_price("1X2", "Home", 2.4), _price("1X2", "Draw", 3.4), _price("1X2", "Away", 3.1),
              _price("OU", "Over", 1.9, 2.5), _price("OU", "Under", 1.95, 2.5),
              _price("BTTS", "Yes", 1.8), _price("BTTS", "No", 2.0)]  # fmt: skip
    probs = {("1X2", None, "home"): 0.45, ("1X2", None, "draw"): 0.27, ("1X2", None, "away"): 0.28,
             ("OU", 2.5, "over"): 0.5, ("OU", 2.5, "under"): 0.5,
             ("BTTS", None, "yes"): 0.52, ("BTTS", None, "no"): 0.48}  # fmt: skip
    labels = {("1X2", None): "checked", ("OU", 2.5): "not_checked", ("BTTS", None): "failed"}
    lines = odds_alert.table(prices, probs, labels).split("\n")
    assert lines.count("      (untested)") == 1 and lines.count("      (failed)") == 1
    ou = lines.index(next(x for x in lines if x.startswith("O/U2.5")))
    assert lines[ou + 4] == "      (untested)"  # under its own market
    assert "(" not in odds_alert.table(prices, probs, {}) and "untested" in odds_alert.FOOTER
    assert "2.40*" in lines[1]  # value is still starred: every market, whatever its label


def test_the_edge_test_drops_the_markets_d158_added_by_tier() -> None:
    meta = {1: views.EdgeMeta(1, "Friendlies", "World", "national", "senior", "team-only"),
            2: views.EdgeMeta(2, "Liga", "Spain", "1", "senior", "full")}  # fmt: skip
    inp = views.EdgeInputs([], {}, meta, None, {}, {}, {})
    got = views.edge_dropped(inp, (("national", ("OU2.5", "BTTS")),))
    assert got == frozenset({(1, "OU2.5"), (1, "BTTS")})
    assert views.edge_dropped(inp, ()) == frozenset()
