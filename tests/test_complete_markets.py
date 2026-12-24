"""D158 part 1: every market of a served matrix (adatta.sim.complete) and each one's status
(adatta.sim.market_status). Synthetic data only."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from adatta.db import models
from adatta.db.models import Base
from adatta.sim import complete, derived, serve
from adatta.sim import half_serve as hsv
from adatta.sim import market_status as ms

NOW = datetime(2026, 12, 24, tzinfo=UTC)


def a_matrix(lam: float = 1.5, mu: float = 1.1, n: int = 21) -> np.ndarray:
    k = np.arange(n)
    ph = np.exp(-lam) * lam**k / np.array([float(np.prod(range(1, i + 1))) for i in k])
    pa = np.exp(-mu) * mu**k / np.array([float(np.prod(range(1, i + 1))) for i in k])
    m = np.outer(ph, pa)
    return np.asarray(m / m.sum(), dtype=np.float64)


def test_every_market_is_given_and_coherent() -> None:
    m = a_matrix()
    got = complete.point(m, (0.44, 0.42))
    for (mk, line), sels in derived.MARKETS.items():
        assert all((mk, line, s) in got for s in sels), (mk, line)
    assert {("HT1X2", None, "1"), ("HTFT", None, "X/2"), ("HTOU", 1.5, "over")} <= set(got)
    sums: dict[tuple[str, float | None], float] = {}
    for (mk, line, _), p in got.items():
        sums[(mk, line)] = sums.get((mk, line), 0.0) + p
    for k, v in sums.items():
        assert v == pytest.approx(2.0 if k[0] == "DC" else 1.0, abs=1e-9), k
    half = {k: (v, v, v) for k, v in got.items() if k[0] in hsv.MARKETS}
    ft = (got[("1X2", None, "home")], got[("1X2", None, "draw")], got[("1X2", None, "away")])
    assert hsv.coherence(half, ft) == []
    assert not any(k[0] in hsv.MARKETS for k in complete.point(m, None))  # no share, no halves


def test_draws_give_an_interval_on_every_market() -> None:
    m = np.stack([a_matrix(1.3), a_matrix(1.7)])
    got = complete.summarise(m, complete.DEFAULT)
    assert set(got) == set(complete.point(a_matrix(), complete.DEFAULT))
    assert all(lo <= p <= hi for p, lo, hi in got.values())
    assert got[("1X2", None, "home")][1] < got[("1X2", None, "home")][2]


class World:
    def __init__(self) -> None:
        self.s = s = Session(create_engine("sqlite://"))
        Base.metadata.create_all(s.get_bind())
        s.add(models.Source(source_id="api_football"))
        for t in (1, 2):
            s.add(models.Team(team_id=t, source_id="api_football", source_ref=str(t), name=f"T{t}"))
        self.season: dict[int, int] = {}
        for lg in (10, 20, 30):
            c = models.Competition(source_id="api_football", source_ref=str(lg), name=f"L{lg}",
                                   country="X", tier="1")  # fmt: skip
            s.add(c)
            s.flush()
            se = models.Season(competition_id=c.competition_id, year=2026)
            s.add(se)
            s.flush()
            self.season[lg] = se.season_id
        self.n = 0

    def played(self, lg: int, kickoff: datetime, ht: tuple[int, int], ft: tuple[int, int],
               ingested: datetime | None = None) -> None:  # fmt: skip
        self.n += 1
        m = models.Match(source_id="api_football", source_ref=str(self.n),
                         season_id=self.season[lg], home_team_id=1, away_team_id=2,
                         kickoff_time=kickoff, status="FT", round="Regular Season - 1")  # fmt: skip
        self.s.add(m)
        self.s.flush()
        self.s.add(models.MatchResult(
            match_id=m.match_id, source_id="api_football", observed_at=kickoff,
            ingested_at=ingested or kickoff + timedelta(hours=3),
            home_goals_ht=ht[0], away_goals_ht=ht[1], home_goals_nt=ft[0], away_goals_nt=ft[1],
        ))  # fmt: skip
        self.s.flush()


def test_shares_are_each_leagues_own_shrunk_to_the_pool() -> None:
    w = World()
    for i in range(100):  # league 10: every home goal in the first half
        w.played(10, NOW - timedelta(days=10 + i), (2, 0), (2, 1))
    for i in range(100):  # league 20: none in the first half
        w.played(20, NOW - timedelta(days=10 + i), (0, 0), (2, 1))
    got, pooled = complete.shares(w.s, [10, 20, 30], NOW)
    assert pooled[0] == pytest.approx(0.5) and pooled[1] == pytest.approx(0.0, abs=0.06)
    # 200 home goals of each league's own, shrunk by PRIOR goals toward the pooled 0.5
    assert got[10][0] == pytest.approx((200 + complete.PRIOR * 0.5) / (200 + complete.PRIOR))
    assert got[20][0] == pytest.approx((0 + complete.PRIOR * 0.5) / (200 + complete.PRIOR))
    assert got[30] == pytest.approx(pooled)  # no half-time scores: the pool


def test_shares_never_read_a_result_not_known_by_then() -> None:
    w = World()
    w.played(10, NOW - timedelta(days=3), (3, 0), (3, 0))
    w.played(10, NOW - timedelta(days=2), (0, 0), (3, 0), ingested=NOW + timedelta(hours=1))
    w.played(10, NOW + timedelta(days=1), (0, 0), (3, 0))  # not played by then
    w.played(10, NOW - complete.LOOKBACK - timedelta(days=1), (0, 0), (3, 0))  # too old
    _, pooled = complete.shares(w.s, [10], NOW)
    assert pooled[0] == pytest.approx(0.95)  # only the first, every goal before half time


def test_status_of_each_market() -> None:
    assert (
        ms.bundles("1X2", None) == ms.bundles("OU", 2.5) == ms.bundles("HT1X2", None) == ms.CHECKED
    )
    passed = next(iter(derived.served("bundles")))
    assert ms.bundles(*passed) == ms.CHECKED and ms.bundles(*passed, cup=True) == ms.NOT_CHECKED
    assert ms.bundles("MARGIN", None) == ms.NOT_CHECKED
    assert ms.family("c2", 94, "1X2", None) == ms.family("p6a", 1, "BTTS", None) == ms.CHECKED
    assert ms.family("p6a", 1, "HTFT", None) == ms.family("p6a", 1, "AH", -0.5) == ms.NOT_CHECKED
    assert ms.national("1X2", None) == ms.CHECKED and ms.national("OU", 2.5) == ms.NOT_CHECKED
    for name in (
        "p6b",
        "p6c",
        "p6d",
        "tier2",
        "wclub",
        "youth",
    ):  # a goals market a holdout withheld
        for league, drop in ms._withheld(name).items():
            for market in drop:
                line = 2.5 if market == "OU" else None
                assert ms.family(name, league, market, line) == ms.FAILED
    assert set(ms.LABELS) == {ms.CHECKED, ms.NOT_CHECKED, ms.FAILED}
    assert serve.OU_LINES  # the goals markets every holdout judged
