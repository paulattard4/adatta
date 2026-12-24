"""D158 part 1 (docs/BEYOND_LEAGUES_PLAN.md "Every competition projected, every market"):
every market of a served score matrix, for every competition.

A served 90-minute score matrix gives every full-time market by summing it
(`adatta.sim.derived`, principle 6), and the half-time markets by binomial thinning with a
first-half share of goals (`adatta.sim.half_serve.draw_markets`). Before D158 each scope
served only the markets that passed its own test; now every one is served, labelled by
`adatta.sim.market_status`, and a test decides only which model replaces the served one.

Half-time shares where no share refit covers a league (everything outside the five bundles):
each league's own first-half share of goals, home and away, over its matches final in the
LOOKBACK before `now`, shrunk toward the pooled share of every league asked for by PRIOR goals
(owner choice (2)(a)). A league with no half-time scores takes the pooled share. Numpy and the
database only: it runs inside the capture tick.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
from numpy.typing import NDArray
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from adatta.adapters.normalize import SOURCE_ID
from adatta.db import models
from adatta.sim import derived, serve
from adatta.sim import half_serve as hsv

Arr = NDArray[np.float64]
Key = tuple[str, float | None, str]
Share = tuple[float, float]  # first-half share of the home side's goals, of the away side's

ALL: frozenset[derived.Market] = frozenset(derived.MARKETS)  # every derived full-time market
LOOKBACK = timedelta(days=365)
PRIOR = 200.0  # goals' worth of the pooled share in each league's own
DEFAULT: Share = (0.44, 0.44)  # the half-split prior's centre (adatta.model.half_split S0)
SHARES_KEY = "half_shares"  # component_versions: league -> the shares its half markets used


def shares(
    session: Session, league_ids: list[int], now: datetime
) -> tuple[dict[int, Share], Share]:
    """(league -> its shrunk first-half shares, the pooled share), from matches final before
    `now` with both half-time and 90-minute scores."""
    M, S, C, R = models.Match, models.Season, models.Competition, models.MatchResult
    rows = session.execute(
        select(C.source_ref, func.sum(R.home_goals_ht), func.sum(R.home_goals_nt),
               func.sum(R.away_goals_ht), func.sum(R.away_goals_nt))
        .join(M, M.match_id == R.match_id)
        .join(S, S.season_id == M.season_id).join(C, C.competition_id == S.competition_id)
        .where(C.source_id == SOURCE_ID, C.source_ref.in_([str(x) for x in league_ids]),
               M.kickoff_time < now, M.kickoff_time >= now - LOOKBACK,
               R.superseded_at.is_(None), R.ingested_at <= now,
               R.home_goals_ht.is_not(None), R.away_goals_ht.is_not(None),
               R.home_goals_nt.is_not(None), R.away_goals_nt.is_not(None),
               R.home_goals_ht <= R.home_goals_nt, R.away_goals_ht <= R.away_goals_nt)
        .group_by(C.source_ref)
    ).all()  # fmt: skip
    got = {int(r[0]): tuple(float(v or 0) for v in r[1:]) for r in rows}
    hh, hn = sum(v[0] for v in got.values()), sum(v[1] for v in got.values())
    ah, an = sum(v[2] for v in got.values()), sum(v[3] for v in got.values())
    pooled = (hh / hn if hn else DEFAULT[0], ah / an if an else DEFAULT[1])
    out: dict[int, Share] = {}
    for lg in league_ids:
        x, n, y, k = got.get(lg, (0.0, 0.0, 0.0, 0.0))
        out[lg] = (_clip((x + PRIOR * pooled[0]) / (n + PRIOR)),
                   _clip((y + PRIOR * pooled[1]) / (k + PRIOR)))  # fmt: skip
    return out, (_clip(pooled[0]), _clip(pooled[1]))


def _clip(p: float) -> float:
    return float(min(max(p, 0.05), 0.95))


def half(m: Arr, share: Share) -> dict[Key, Arr]:
    """Per-draw half-time markets of (draws, n, n) matrices at one share for every draw."""
    d = m.shape[0]
    return hsv.draw_markets(m, np.full(d, share[0]), np.full(d, share[1]))


def point(m: Arr, share: Share | None) -> dict[Key, float]:
    """Every selection of one fixture's (n, n) matrix: the 90-minute markets, every derived
    market, and the half-time markets where a share is given."""
    out = {k: float(v[0]) for k, v in serve.market_draws(m[None]).items()}
    out.update(derived.point(m, ALL))
    if share is not None:
        out.update({k: float(v[0]) for k, v in half(m[None], share).items()})
    return out


def summarise(m: Arr, share: Share | None, interval: tuple[float, float] = serve.INTERVAL
              ) -> dict[Key, tuple[float, float, float]]:  # fmt: skip
    """`point` for per-draw matrices (draws, n, n): (mean, lower, upper) per selection."""
    out = serve.summarise(m)
    out.update(derived.summarise(m, ALL, interval))
    if share is not None:
        out.update(hsv.summarise(half(m, share), interval))
    return out
