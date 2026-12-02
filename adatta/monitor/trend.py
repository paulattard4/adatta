"""P4-d (D86; spec §16.6; GATE_POLICY.md's floor check): production against Phase 1a on played
matches, as a watch. It decides nothing; it alerts only when production is provably worse.

For each played regular-season league match of a served bundle, production's forecast is
its last stored projection before kickoff. Its refit time R (the projection run's
component_versions) fixes what it could know. The comparator is fitted as of the same R,
from rows observable then, with `c2_live.fit_as_of`: the arithmetic of one walk-forward
refit, started cold.
  - The five bundles: production is the champion; the comparator is Phase 1a (the floor).
  - The eight C2 bundles: production *is* Phase 1a, so the comparator is the league's 1X2
    base rate over the same training window (unweighted), as a naive floor.
Both are scored on the 90' result with 1X2 log loss and RPS. The comparison is
`harness.paired` and the relative change of `backtest.compare`, the floor check's own
arithmetic: `rel` = mean per-match difference / the comparator's mean; negative favours
production. Cold-start matches (a side under `min_warmup_matches` in the comparator's
window) are left out and counted.

Windows: cumulative since serving started, and the last WEEKS weeks. Segments: group (the
five against Phase 1a, C2 against base rate; never pooled across the two), bundle, league.
The alert (D86 (3) (a)): a cumulative 95% interval lying wholly above 0 (production
provably worse) on 1X2 log loss or RPS, in any segment of at least MIN_ALERT_N matches.
0 API requests.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.db import models
from adatta.eval import harness
from adatta.eval.metrics import log_loss, markets, rps
from adatta.model import c2_live

METRICS = ("1X2:log_loss", "1X2:rps")
WEEKS = 8
MIN_ALERT_N = 50  # a normal interval on fewer matches means nothing: shown, never alerted
PROD, BASE = "production", "comparator"
GROUP = {"phase1a": "five vs Phase 1a", "base_rate": "C2 vs base rate"}
OUTCOMES = ("home", "draw", "away")


@dataclass(frozen=True)
class Served:
    match_id: int
    bundle: str
    refit_as_of: datetime
    model: str
    p: tuple[float, float, float]


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def served(session: Session, bundles: Mapping[str, list[int]], since: datetime,
           now: datetime) -> list[Served]:  # fmt: skip
    """Each kicked-off match's last stored 1X2 projection before kickoff, with its refit."""
    MP, PR, M, S, C = (models.MarketProjection, models.ProjectionRun, models.Match,
                       models.Season, models.Competition)  # fmt: skip
    bundle_of = {str(lg): b for b, lgs in bundles.items() for lg in lgs}
    rows = session.execute(
        select(
            MP.match_id,
            MP.selection,
            MP.probability,
            PR.generated_at,
            PR.component_versions,
            C.source_ref,
            M.kickoff_time,
        )  # fmt: skip
        .join(PR, PR.projection_run_id == MP.projection_run_id)
        .join(M, M.match_id == MP.match_id)
        .join(S, S.season_id == M.season_id)
        .join(C, C.competition_id == S.competition_id)
        .where(
            MP.market_type == "1X2",
            C.source_ref.in_(list(bundle_of)),
            M.kickoff_time >= since,
            M.kickoff_time < now,
            PR.generated_at < M.kickoff_time,
        )  # fmt: skip
    ).all()
    best: dict[int, dict[str, Any]] = {}
    for mid, sel, prob, gen, cv, league, _ in rows:
        b = bundle_of[league]
        comp = (cv or {}).get(b)
        if not comp or "as_of" not in comp:
            continue
        gen = _aware(gen)
        cur = best.get(mid)
        if cur is None or gen > cur["gen"]:
            cur = best[mid] = {"gen": gen, "bundle": b, "model": str(comp.get("model", "")),
                               "as_of": datetime.fromisoformat(comp["as_of"]), "p": {}}  # fmt: skip
        if gen == cur["gen"]:
            cur["p"][sel] = float(prob)
    return [Served(mid, v["bundle"], _aware(v["as_of"]), v["model"],
                   (v["p"]["home"], v["p"]["draw"], v["p"]["away"]))
            for mid, v in best.items() if all(o in v["p"] for o in OUTCOMES)]  # fmt: skip


def _base_rate(df: pl.DataFrame, league: int, cfg: harness.EvalConfig,
               as_of: datetime) -> tuple[float, float, float]:  # fmt: skip
    """The league's 1X2 frequencies over the rows observable as of `as_of` in the window."""
    lag = timedelta(hours=cfg.result_available_after_hours)
    w = df.filter((pl.col("league_id") == league) & (pl.col("kickoff") + lag <= as_of)
                  & (pl.col("kickoff") >= as_of - timedelta(days=cfg.lookback_days)))  # fmt: skip
    if w.height == 0:
        return (1 / 3, 1 / 3, 1 / 3)
    hg, ag = w["hg"].to_numpy(), w["ag"].to_numpy()
    n = len(hg)
    return (float((hg > ag).sum() / n), float((hg == ag).sum() / n), float((hg < ag).sum() / n))


def score(points: list[Served], frames: Mapping[str, pl.DataFrame],
          bundles: Mapping[str, list[int]], cfg: harness.EvalConfig,
          comparator: Mapping[str, str]) -> pl.DataFrame:  # fmt: skip
    """Long table (match x model) of 1X2 log loss and RPS, production and its comparator,
    for matches with a known 90' score. `comparator` maps a bundle to "phase1a" or
    "base_rate"."""
    fits: dict[tuple[str, datetime], c2_live.Fit] = {}
    out = []
    for pt in points:
        df = frames[pt.bundle]
        row = df.filter(pl.col("match_id") == pt.match_id)
        if row.height == 0:  # not a regular-season match, or no 90' score yet
            continue
        r = row.row(0, named=True)
        k = 0 if r["hg"] > r["ag"] else 1 if r["hg"] == r["ag"] else 2
        if comparator[pt.bundle] == "phase1a":
            key = (pt.bundle, pt.refit_as_of)
            if key not in fits:
                fits[key] = c2_live.fit_as_of(df, bundles[pt.bundle], cfg, pt.refit_as_of,
                                              pt.bundle)  # fmt: skip
            fit = fits[key]
            m, _ = fit.matrix(r["home"], r["away"], r["league_id"], cfg.max_goals)
            q = markets(m)["1X2"]  # as walk_forward scores it
            cold = min(fit.n_prior(r["home"]), fit.n_prior(r["away"])) < cfg.min_warmup_matches
        else:
            q = np.array(_base_rate(df, r["league_id"], cfg, pt.refit_as_of))
            cold = False
        p = np.array(pt.p)  # as served
        base = {"match_id": pt.match_id, "group": GROUP[comparator[pt.bundle]],
                "bundle": pt.bundle, "league_id": r["league_id"], "kickoff": r["kickoff"],
                "cold_start": cold}  # fmt: skip
        for name, probs in ((PROD, p), (BASE, q)):
            out.append(base | {"model": name, "1X2:log_loss": log_loss(probs, k),
                               "1X2:rps": rps(probs, k)})  # fmt: skip
    if not out:
        return pl.DataFrame()
    return pl.DataFrame(out)


def rel(pred: pl.DataFrame, metric: str) -> dict[str, float]:
    """`backtest.compare`'s arithmetic for one segment: production vs the comparator."""
    p = harness.paired(pred, metric, PROD, BASE)
    b = float(pred.filter(pl.col("model") == BASE)[metric].mean())  # type: ignore[arg-type]
    return {"n": p["n"], "base": b, "rel": p["mean_diff"] / b, "rel_lo": p["lo"] / b,
            "rel_hi": p["hi"] / b}  # fmt: skip


def table(pred: pl.DataFrame, now: datetime, weeks: int = WEEKS) -> pl.DataFrame:
    """Windows x segments x metrics, warm matches only."""
    if pred.height == 0:
        return pl.DataFrame()
    warm = pred.filter(~pl.col("cold_start"))
    recent = warm.filter(pl.col("kickoff") >= now - timedelta(weeks=weeks))
    rows = []
    for window, frame in (("cumulative", warm), (f"last {weeks} weeks", recent)):
        segs: list[tuple[str, str, pl.DataFrame]] = []
        for col in ("group", "bundle", "league_id"):
            for (v,), g in frame.group_by([col]):
                segs.append((col, str(v), g))
        for seg_type, seg, g in segs:
            if g.filter(pl.col("model") == PROD).height < 2:
                continue
            for m in METRICS:
                rows.append({"window": window, "segment_type": seg_type, "seg": seg,
                             "metric": m} | rel(g, m))  # fmt: skip
    return pl.DataFrame(rows).sort("window", "segment_type", "seg", "metric")


def flagged(tab: pl.DataFrame) -> list[str]:
    """Segments where production is provably worse on the cumulative window."""
    if tab.height == 0:
        return []
    bad = tab.filter((pl.col("window") == "cumulative") & (pl.col("rel_lo") > 0)
                     & (pl.col("n") >= MIN_ALERT_N))  # fmt: skip
    return [f"trend {r['segment_type']} {r['seg']} {r['metric']}: production worse by "
            f"{r['rel']:+.2%} [{r['rel_lo']:+.2%}, {r['rel_hi']:+.2%}] over {int(r['n'])} "
            "matches" for r in bad.iter_rows(named=True)]  # fmt: skip


def run(session: Session, five: Mapping[str, list[int]], c2: Mapping[str, list[int]],
        since: datetime, now: datetime,
        cfg: harness.EvalConfig | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:  # fmt: skip
    """(scored rows, table) for the five bundles against Phase 1a and C2 against base rate."""
    cfg = cfg or harness.load_config()
    bundles = dict(five) | dict(c2)
    comparator = {b: "phase1a" for b in five} | {b: "base_rate" for b in c2}
    pts = served(session, bundles, since, now)
    need = {p.bundle for p in pts}
    frames = {b: harness.load_matches(session, bundles[b])[0] for b in need}
    pred = score(pts, frames, bundles, cfg, comparator)
    return pred, table(pred, now)


def markdown(tab: pl.DataFrame, n_cold: int, as_of: datetime) -> str:
    """The report: every segment, metrics only (the repo is public)."""
    lines = [f"# P4-d score trends ({as_of:%Y-%m-%d %H:%M} UTC)", "",
             "Production against its floor on played matches; negative favours production. "
             f"Alerts need a cumulative interval above 0 and n >= {MIN_ALERT_N}. "
             f"Cold-start matches left out: {n_cold}.", ""]  # fmt: skip
    if tab.height == 0:
        return "\n".join([*lines, "No scored matches yet.", ""])
    for window in tab["window"].unique(maintain_order=True).to_list():
        lines += [f"## {window}", "", "| segment | metric | n | rel | 95% interval |",
                  "|---|---|---|---|---|"]  # fmt: skip
        for r in tab.filter(pl.col("window") == window).iter_rows(named=True):
            ci = f"[{r['rel_lo']:+.2%}, {r['rel_hi']:+.2%}]"
            lines.append(f"| {r['segment_type']} {r['seg']} | {r['metric']} | {int(r['n'])} | "
                         f"{r['rel']:+.2%} | {ci} |")  # fmt: skip
        lines.append("")
    return "\n".join(lines)
