"""The bets results channel (D168): one embed per league in the odds alerts' style, each bet
posted once, the bets page's totals."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from adatta.adapters.storage import LocalStore
from adatta.api import bets_post as bp
from adatta.api import schemas as sc

T0 = datetime(2026, 12, 28, 19, tzinfo=UTC)


def bet(mid: int, market: str, sel: str, won: bool | None, odds: float = 2.5,
        country: str = "Spain", comp: str = "La Liga", tier: str = "1",
        home: str = "Home FC") -> sc.Bet:  # fmt: skip
    return sc.Bet(match_id=mid, kickoff=T0 + timedelta(minutes=mid), competition_id=1,
                  competition=comp, country=country, tier=tier, team_level="senior",
                  home=home, away="Away FC", home_goals=1, away_goals=1, market=market,
                  selection=sel, ours=0.42, market_p=0.38, gap=0.04, odds_mean=odds,
                  odds_best=odds + 0.1, bookmakers=10, won=won, point=False,
                  milestone="close")  # fmt: skip


def test_profit_and_totals_follow_the_bets_page() -> None:
    assert bp.pl(bet(1, "1X2", "draw", True, 3.4)) == pytest.approx(2.4)
    assert bp.pl(bet(1, "1X2", "home", False)) == -1.0
    assert bp.pl(bet(1, "1X2", "home", None)) == 0.0  # a void returns the stake
    t = bp.totals([bet(1, "1X2", "draw", True, 3.0), bet(2, "1X2", "home", False)])
    assert t["n"] == 2 and t["won"] == 1 and t["pl"] == pytest.approx(1.0)
    assert t["roi"] == pytest.approx(0.5) and t["lo"] is not None and t["lo"] < 0.5 < t["hi"]


def test_a_league_is_one_embed_with_its_flag_and_a_table_per_match() -> None:
    bets = [bet(2, "BTTS", "yes", False), bet(2, "1X2", "draw", True, 3.4),
            bet(1, "OU2.5", "over", None), bet(5, "1X2", "home", True, 1.5, "England",
                                                "Premier League")]  # fmt: skip
    items = bp.embeds(bets, "UTC")
    (eng, eng_keys), (esp, esp_keys) = items  # countries alphabetical, as the odds alerts
    assert eng["title"].startswith("\U0001f3f4") and "England · Premier League" in eng["title"]
    assert esp["title"] == "🇪🇸  Spain · La Liga" and esp["color"] == bp.GREEN
    assert esp["description"] == "**Tier 1** · 3 bets, 1 won · **+1.40** units"
    void, two = esp["fields"]  # kickoff order; a match's bets in market order
    assert two["name"] == "Home FC 1–1 Away FC · +1.40"
    rows = two["value"].split("```")[1].strip().split("\n")
    assert rows[0] == bp.HEAD and rows[1].startswith("Draw") and "✓" in rows[1]
    assert rows[2].startswith("BTTS Yes") and "✗" in rows[2] and "-1.00" in rows[2]
    assert "–" in void["value"] and set(esp_keys) == {"1:OU2.5:over", "2:1X2:draw", "2:BTTS:yes"}
    assert len({len(r) for r in rows}) == 1  # the table lines up
    msgs = bp.payloads(items)
    assert len(msgs) == 1 and msgs[0][0]["embeds"][-1]["footer"]["text"] == bp.FOOTER
    assert bp.colour(0.0) == bp.GREY and bp.colour(-1.0) == bp.RED


def test_settled_posts_each_bet_once(tmp_path: Path) -> None:
    store, sent = LocalStore(tmp_path), list[dict[str, Any]]()
    bets = [bet(1, "BTTS", "yes", True), bet(2, "OU2.5", "over", False)]
    c = bp.settled(bets, store, T0 + timedelta(hours=2), "UTC", sent.append)
    assert c == {"bets": 2, "matches": 2, "posts": 1} and len(sent) == 1
    again = bp.settled([*bets, bet(3, "1X2", "away", None)], store, T0 + timedelta(hours=3),
                       "UTC", sent.append)  # fmt: skip
    assert again == {"bets": 1, "matches": 1, "posts": 1}
    assert len(sent[1]["embeds"][0]["fields"]) == 1
    bp.settled([], store, T0 + bp.KEEP + timedelta(days=1), "UTC", sent.append)
    assert json.loads(store.get(bp.POSTED))["keys"] == {}  # a week of keys is kept


def test_a_failed_post_keeps_what_was_sent(tmp_path: Path) -> None:
    store, sent = LocalStore(tmp_path), list[dict[str, Any]]()
    many = [bet(i, "1X2", "draw", True, country=f"Land{i:02d}") for i in range(14)]  # 2 posts

    def send(p: dict[str, Any]) -> None:
        if len(sent) == 1:
            raise RuntimeError("webhook down")
        sent.append(p)

    with pytest.raises(RuntimeError):
        bp.settled(many, store, T0, "UTC", send)
    posted = set(json.loads(store.get(bp.POSTED))["keys"])
    assert len(posted) == 10  # the first message's ten leagues
    rest = list[dict[str, Any]]()
    bp.settled(many, store, T0, "UTC", rest.append)
    assert sum(len(p["embeds"]) for p in sent + rest) == 14  # each posted exactly once


def test_daily_has_yesterday_best_worst_and_to_date() -> None:
    y = [bet(1, "1X2", "draw", True, 3.0), bet(2, "BTTS", "no", False, country="Italy",
                                               comp="Serie A")]  # fmt: skip
    p = bp.daily(y, [*y, bet(9, "OU2.5", "over", True, 2.0)], date(2026, 12, 28),
                 datetime(2026, 11, 11, tzinfo=UTC), True)  # fmt: skip
    e = p["embeds"][0]
    assert e["title"] == "📊  Bets · Mon 28 Dec 2026" and e["color"] == bp.GREEN
    assert (
        e["description"].startswith("2 bets · 1 won · **+1.00** units") and "⚠️" in e["description"]
    )
    names = [f["name"] for f in e["fields"]]
    assert names == ["Yesterday", "Best and worst", "🎯 Draws", "To date (since 11 Nov 2026)"]
    assert "▲ 🇪🇸 La Liga +2.00" in e["fields"][1]["value"]
    assert "95% interval" in e["fields"][3]["value"]
    quiet = bp.daily([], [], date(2026, 12, 28), None, False)["embeds"][0]
    assert quiet["fields"][0]["value"] == "No settled bets." and quiet["color"] == bp.GREY


def test_the_day_is_the_readers() -> None:
    lo, hi = bp.day_range(date(2026, 7, 1), "Europe/Malta")
    assert lo == datetime(2026, 6, 30, 22, tzinfo=UTC) and hi - lo == timedelta(days=1)


def test_draws_have_their_own_block_by_gap() -> None:
    wide = bet(1, "1X2", "draw", True, 3.0).model_copy(update={"gap": 0.06})
    narrow = bet(2, "1X2", "draw", False).model_copy(update={"gap": 0.01})
    other = bet(3, "1X2", "home", True)
    f = bp.draws([wide], [wide, narrow, other])
    rows = f["value"].split("```")[1].strip().split("\n")
    assert f["name"] == "🎯 Draws" and rows[1].split()[:3] == ["Yesterday", "1", "1"]
    assert rows[2].split()[2:4] == ["2", "1"]  # to date: the two draws, not the home win
    assert rows[3].split()[3] == "1" and rows[5].split()[2] == "1"  # under 2 points; 5 and over
    assert "95% interval" in f["value"] and "won 50.0%" in f["value"]
    names = [x["name"] for x in bp.daily([wide], [wide, narrow], date(2026, 12, 28), None,
                                         False)["embeds"][0]["fields"]]  # fmt: skip
    assert names == ["Yesterday", "🎯 Draws", "To date"]
