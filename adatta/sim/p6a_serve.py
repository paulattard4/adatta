"""Phase 6 wave A (D103): what the wave A champion leagues are served from Phase 1a.

The baseline model (`adatta.model.p6a_live`), a point fit: every probability has no interval,
and only the 90-minute markets the holdout judged are served (1X2, the over/under lines,
both teams to score: `serve.market_draws`). The derived markets that passed on C2 (D81) were
never judged on these leagues, so none is served here.
"""

from __future__ import annotations

from adatta.model import c2_live
from adatta.sim import serve

LABEL = ("Baseline model (Phase 1a, results-only Dixon-Coles), passed on this league's own "
         "holdout (Phase 6 wave A, 2026-12-06). A point forecast: no interval.")  # fmt: skip

Probs = dict[tuple[str, float | None, str], float]


def markets(fit: c2_live.Fit, f: serve.Fixture, max_goals: int) -> tuple[Probs, float]:
    """Every 90-minute selection of one fixture from its one matrix, and the matrix's tail
    mass beyond max_goals a side."""
    m, tail = fit.matrix(f.home, f.away, f.league_id, max_goals)
    return {k: float(v[0]) for k, v in serve.market_draws(m[None]).items()}, tail
