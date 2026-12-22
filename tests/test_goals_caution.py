"""The bets page's goals mark (2026-12-22): draws, under 2.5 and BTTS no on club matches are
marked while the goal level's live test (D110, O17) is unread; display only."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from adatta.adapters.storage import LocalStore
from adatta.api import schemas as sc
from adatta.api import views
from adatta.eval import goal_level


def bet(market: str, selection: str, tier: str = "1") -> sc.Bet:
    return sc.Bet(match_id=1, kickoff=datetime(2026, 12, 20, tzinfo=UTC), competition_id=1,
                  competition="L", country="C", tier=tier, team_level="senior", home="A",
                  away="B", home_goals=1, away_goals=1, market=market, selection=selection,
                  ours=0.3, market_p=0.25, gap=0.05, odds_mean=3.8, odds_best=4.0, bookmakers=5,
                  won=True, point=False, milestone="T-60m")  # fmt: skip


def test_marked_while_o17_is_unread_and_gone_once_read(tmp_path: Path) -> None:
    store = LocalStore(tmp_path)
    bs = [bet("1X2", "draw"), bet("OU2.5", "under"), bet("BTTS", "no"), bet("1X2", "home"),
          bet("OU2.5", "over"), bet("BTTS", "yes"), bet("1X2", "draw", "cup"),
          bet("1X2", "draw", "national"), bet("OU1.5", "under")]  # fmt: skip
    assert views.goals_caution(store, bs)
    assert [b.goals_caution for b in bs] == [True] * 3 + [False] * 3 + [True, False, False]
    store.put(goal_level.VERDICT.format(1), b'{"passed": false}')
    assert not views.goals_caution(store, bs) and not any(b.goals_caution for b in bs)
    assert not views.goals_caution(None, bs)


def test_the_mark_reads_o17s_own_first_look() -> None:
    assert goal_level.VERDICT.format(1) == views.GOALS_READ
