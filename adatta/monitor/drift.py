"""P4-c (D86; spec §4.5 "prediction drift"): a league's served forecasts moving sharply between
one refit and the next without a cause. Usually a silent pipeline bug. 0 API requests.

The comparison uses the same fixtures, so the alert measures the model moving, not the
fixture list. Each fixture has a stored projection under each refit that served it before
kickoff (any milestone; the earliest under each refit is used). For consecutive refits of the
fixture's bundle, the league's mean change over the fixtures projected under both is:
  - P(home), P(draw), P(away): an alert at an absolute change of ABS_P (5 points) or more;
  - expected total goals, implied by P(over 2.5) under a Poisson total: an alert at a
    relative change of REL_MU (20%) or more,
when at least MIN_FIXTURES fixtures are shared. Fewer than that, and one team's real news
would dominate the mean. A change of model (a promotion) or of the model's config hash
between the two refits is a recorded cause: the shift is logged as muted, not alerted.

Bundles map leagues to the refit that serves them: the five (config/backtest.yml) and the
eight C2 bundles (config/c2.yml), each a key of projection_run.component_versions.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from adatta.db import models

ABS_P = 0.05
REL_MU = 0.20
MIN_FIXTURES = 5
OUTCOMES = ("home", "draw", "away")


def implied_mu(p_over: float) -> float:
    """Expected total goals of a Poisson total with P(total >= 3) = p_over (bisection)."""
    target = 1 - min(max(p_over, 1e-6), 1 - 1e-6)  # P(total <= 2)
    lo, hi = 1e-6, 20.0
    for _ in range(80):
        mu = (lo + hi) / 2
        if math.exp(-mu) * (1 + mu + mu * mu / 2) > target:
            lo = mu
        else:
            hi = mu
    return (lo + hi) / 2


@dataclass(frozen=True)
class Point:
    match_id: int
    league: str
    refit: int  # model_run_id
    refit_as_of: str
    generated_at: datetime
    p: tuple[float, float, float]
    p_over: float | None


@dataclass(frozen=True)
class Shift:
    league: str
    refit: int
    previous: int
    n: int
    d: tuple[float, float, float]  # mean change in P(home), P(draw), P(away)
    rel_mu: float | None  # mean implied goals, new / previous - 1
    first_seen: datetime  # the new refit's first projection of these fixtures
    cause: str | None = None  # a recorded cause mutes the alert

    @property
    def flagged(self) -> bool:
        big = max(abs(x) for x in self.d) >= ABS_P or (
            self.rel_mu is not None and abs(self.rel_mu) >= REL_MU
        )
        return self.n >= MIN_FIXTURES and big and self.cause is None

    def line(self) -> str:
        mu = f", goals {self.rel_mu:+.1%}" if self.rel_mu is not None else ""
        d = ", ".join(f"{o} {x:+.3f}" for o, x in zip(OUTCOMES, self.d, strict=True))
        return (f"drift league {self.league} refit {self.refit}: {self.n} fixtures vs refit "
                f"{self.previous}: {d}{mu}")  # fmt: skip


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def load_points(session: Session, bundles: Mapping[str, list[int]],
                since: datetime | None = None) -> list[Point]:  # fmt: skip
    """The earliest stored 1X2 and P(over 2.5) of each fixture under each refit."""
    MP, PR, M, S, C = (models.MarketProjection, models.ProjectionRun, models.Match,
                       models.Season, models.Competition)  # fmt: skip
    bundle_of = {str(lg): b for b, lgs in bundles.items() for lg in lgs}
    q = (
        select(
            MP.match_id,
            MP.market_type,
            MP.selection,
            MP.probability,
            PR.generated_at,
            PR.component_versions,
            C.source_ref,
        )  # fmt: skip
        .join(PR, PR.projection_run_id == MP.projection_run_id)
        .join(M, M.match_id == MP.match_id)
        .join(S, S.season_id == M.season_id)
        .join(C, C.competition_id == S.competition_id)
        .where(
            C.source_ref.in_(list(bundle_of)),
            or_(MP.market_type == "1X2", (MP.market_type == "OU") & (MP.line == 2.5)),
        )
    )
    if since is not None:
        q = q.where(PR.generated_at >= since)
    acc: dict[tuple[int, int], dict[str, Any]] = {}
    for mid, mkt, sel, prob, gen, cv, league in session.execute(q):
        comp = (cv or {}).get(bundle_of[league])
        if not comp or "model_run_id" not in comp:
            continue
        gen = _aware(gen)
        key = (mid, int(comp["model_run_id"]))
        cur = acc.get(key)
        if cur is None or gen < cur["gen"]:
            cur = acc[key] = {"gen": gen, "league": league, "as_of": str(comp.get("as_of", "")),
                              "probs": {}}  # fmt: skip
        if gen == cur["gen"]:
            cur["probs"][f"{mkt}:{sel}"] = float(prob)
    out = []
    for (mid, refit), v in acc.items():
        pr = v["probs"]
        if not all(f"1X2:{o}" in pr for o in OUTCOMES):
            continue
        p = (pr["1X2:home"], pr["1X2:draw"], pr["1X2:away"])
        out.append(Point(mid, v["league"], refit, v["as_of"], v["gen"], p, pr.get("OU:over")))
    return out


def shifts(points: list[Point], causes: Mapping[tuple[int, int], str] | None = None) -> list[Shift]:
    """Consecutive-refit changes per league, over the fixtures projected under both. `causes`
    maps (previous, new) refit pairs to a recorded cause."""
    by_match: dict[int, list[Point]] = defaultdict(list)
    for pt in points:
        by_match[pt.match_id].append(pt)
    pairs: dict[tuple[str, int, int], list[tuple[Point, Point]]] = defaultdict(list)
    for pts in by_match.values():
        pts.sort(key=lambda x: (x.refit_as_of, x.generated_at))
        for a, b in zip(pts, pts[1:], strict=False):
            if a.refit != b.refit:
                pairs[(b.league, b.refit, a.refit)].append((a, b))
    out = []
    for (league, new, prev), ab in sorted(pairs.items()):
        n = len(ab)
        d = tuple(sum(b.p[i] - a.p[i] for a, b in ab) / n for i in range(3))
        mus = [(implied_mu(a.p_over), implied_mu(b.p_over)) for a, b in ab
               if a.p_over is not None and b.p_over is not None]  # fmt: skip
        rel = (sum(m for _, m in mus) / sum(m for m, _ in mus) - 1) if mus else None
        out.append(Shift(league, new, prev, n, (d[0], d[1], d[2]), rel,
                         min(b.generated_at for _, b in ab),
                         (causes or {}).get((prev, new))))  # fmt: skip
    return out


def causes(session: Session, refits: set[int]) -> dict[tuple[int, int], str]:
    """Recorded causes for every ordered pair of these refits: a different model (a
    promotion) or a different model config hash."""
    MR = models.ModelRun
    q = select(MR.model_run_id, MR.model_name, MR.config_hash).where(MR.model_run_id.in_(refits))
    rows = {r: (m, h) for r, m, h in session.execute(q)}
    out = {}
    for a, (ma, ha) in rows.items():
        for b, (mb, hb) in rows.items():
            if a == b:
                continue
            if ma != mb:
                out[(a, b)] = f"model {ma} -> {mb}"
            elif ha != hb:
                out[(a, b)] = "config change"
    return out


def problems(session: Session, bundles: Mapping[str, list[int]], since: datetime,
             lookback: datetime) -> list[str]:  # fmt: skip
    """The live check: shifts whose new refit first served these fixtures since `since`,
    from projections generated since `lookback` (enough to hold the previous refit's)."""
    pts = load_points(session, bundles, lookback)
    found = shifts(pts, causes(session, {p.refit for p in pts}))
    return [s.line() for s in found if s.flagged and s.first_seen >= since]
