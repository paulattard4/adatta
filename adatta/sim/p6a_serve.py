"""Phase 6 wave A (D103): what the wave A champion leagues are served from Phase 1a.

The baseline model (`adatta.model.p6a_live`), a point fit: every probability has no interval,
and only the 90-minute markets the holdout judged are served (1X2, the over/under lines,
both teams to score: `serve.market_draws`). The derived markets that passed on C2 (D81) were
never judged on these leagues, so none is served here.

D105: the four leagues the holdout rejected are retested live on the same model. Their
forecasts are a shadow (`shadow`): stored once per Monday refit under SHADOW_PREFIX, never
projected, shown or served, and judged once after the window (`adatta.eval.p6a retest`).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import yaml
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore, try_get
from adatta.db import models
from adatta.eval import harness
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


# --------------------------------------------------------------------------- D105 shadow

SHADOW_PREFIX = "serving/p6a_shadow"  # never read by the API or the dashboard
RETEST_FILE = "config/p6a_retest_gate.yml"
WEEK = timedelta(days=7)


def retest_gate(path: str = RETEST_FILE) -> dict[str, Any]:
    """D105's gate (`config/p6a_retest_gate.yml`), written before the first shadow forecast."""
    gate: dict[str, Any] = yaml.safe_load(Path(path).read_text())["p6a_retest"]
    return gate


def shadow_key(bundle: str, as_of: datetime) -> str:
    return f"{SHADOW_PREFIX}/{bundle}/{harness.stamp(as_of)}.json"


def retest_leagues(conf: Any, bundle: str, gate: dict[str, Any]) -> list[int]:
    """The bundle's target leagues under the D105 retest."""
    return [lg for lg in conf.targets_of(bundle) if lg in gate["leagues"]]


def base_rates(df: pl.DataFrame, league: int, as_of: datetime, cfg: harness.EvalConfig,
               ) -> dict[str, Any]:  # fmt: skip
    """The league's base rates from the refit's training rows (`c2_live.fit_as_of`'s window:
    available, result lag passed, within the lookback), as the holdout's `base_rate`."""
    import numpy as np

    lag = timedelta(hours=cfg.result_available_after_hours)
    since = as_of - timedelta(days=cfg.lookback_days)
    seen = df.filter((pl.col("league_id") == league) & (pl.col("available_at") <= as_of)
                     & (pl.col("kickoff") + lag <= as_of)
                     & (pl.col("kickoff") >= since))  # fmt: skip
    hg, ag = seen["hg"].to_numpy(), seen["ag"].to_numpy()
    zero = np.zeros(len(hg), dtype=np.int64)
    w = harness.Window(home=zero, away=zero, league=zero, hg=hg, ag=ag,
                       age_days=zero.astype(float), team_ids=zero[:0])  # fmt: skip
    return harness._base_rate(w, 0, cfg.max_goals)


def shadow_forecasts(fit: c2_live.Fit, fixtures: list[serve.Fixture], df: pl.DataFrame,
                     cfg: harness.EvalConfig, leagues: list[int], now: datetime,
                     ) -> list[dict[str, Any]]:  # fmt: skip
    """The forecasts of the retested leagues' fixtures of the refit's week that have not
    kicked off: Phase 1a's markets (`metrics.markets` on its matrix, as the holdout scored)
    and the league base rates, with what the judge needs (cold start, tail)."""
    from adatta.eval import metrics

    rates = {lg: base_rates(df, lg, fit.as_of, cfg) for lg in leagues}
    out = []
    for f in fixtures:
        if f.league_id not in rates or not now < f.kickoff < fit.as_of + WEEK:
            continue
        m, tail = fit.matrix(f.home, f.away, f.league_id, cfg.max_goals)
        n_h, n_a = fit.n_prior(f.home), fit.n_prior(f.away)
        out.append({
            "match_id": f.match_id, "league_id": f.league_id, "kickoff": f.kickoff.isoformat(),
            "home": f.home, "away": f.away, "n_prior_home": n_h, "n_prior_away": n_a,
            "cold_start": min(n_h, n_a) < cfg.min_warmup_matches, "tail_mass": tail,
            "dixon_coles": {k: [float(x) for x in v] for k, v in metrics.markets(m).items()},
            "base_rate": {k: [float(x) for x in v] for k, v in rates[f.league_id].items()},
        })  # fmt: skip
    return out


def shadow(session: Session, store: RawStore, cfg: harness.EvalConfig, conf: Any, bundle: str,
           run: models.ModelRun, df: pl.DataFrame, now: datetime | None = None,
           ) -> int | None:  # fmt: skip
    """D105: store, once per bundle and Monday, the shadow forecasts of the bundle's retested
    leagues from a passing refit. None when nothing is due (no retested league, outside the
    window, or already stored); else the number of forecasts stored."""
    from adatta.sim import c2_serve

    gate = retest_gate()
    leagues = retest_leagues(conf, bundle, gate)
    if not leagues or run.status != "ok" or run.as_of is None:
        return None
    as_of = serve._utc(run.as_of)
    start, end = (datetime.fromisoformat(gate[k].replace("Z", "+00:00")) for k in ("start", "end"))
    k = shadow_key(bundle, as_of)
    if not start <= as_of < end or try_get(store, k) is not None:
        return None
    now = now or datetime.now(UTC)
    fit = c2_live.load(store, run)
    fixtures, problems = c2_serve.upcoming(session, leagues, as_of, conf)
    for p in problems:
        print(f"p6a shadow {bundle}: {p}")
    rows = shadow_forecasts(fit, fixtures, df, cfg, leagues, now)
    payload = {"decision": gate["decision"], "bundle": bundle, "as_of": as_of.isoformat(),
               "written_at": now.isoformat(), "model_run_id": run.model_run_id,
               "config_hash": run.config_hash, "leagues": leagues, "forecasts": rows}  # fmt: skip
    store.put(k, json.dumps(payload).encode())
    return len(rows)
