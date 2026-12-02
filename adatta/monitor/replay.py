"""P4-b (D86, rule 7): replay the data-quality monitors over stored history and count what
they would have raised, before their alerts are switched on. Counts only (the repo is public);
0 API requests.

    uv run adatta monitor-replay [--since 2026-11-05] [--split 2026-11-18]

Freshness from the first capture (`since`); score sanity over all stored results (and the
30 days the live check watches); payload shapes with a baseline built from payloads fetched
before `split` and checked on those fetched after it.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore
from adatta.db import models
from adatta.monitor import data_quality as dq
from adatta.monitor import drift as dr
from adatta.monitor import shapes as sh


def drift_summary(session: Session, bundles: dict[str, list[int]]) -> dict[str, Any]:
    """P4-c: every consecutive-refit shift in the stored projections, as counts and sizes."""
    pts = dr.load_points(session, bundles)
    found = dr.shifts(pts, dr.causes(session, {p.refit for p in pts}))
    ok = [s for s in found if s.n >= dr.MIN_FIXTURES]
    mus = [abs(s.rel_mu) for s in ok if s.rel_mu is not None]
    return {
        "fixtures_projected": len({p.match_id for p in pts}),
        "refit_pairs": len(found),
        "with_min_fixtures": len(ok),
        "muted": sum(s.cause is not None for s in found),
        "flagged": sum(s.flagged for s in found),
        "max_abs_change": {
            o: round(max((abs(s.d[i]) for s in ok), default=0.0), 4)
            for i, o in enumerate(dr.OUTCOMES)
        },  # fmt: skip
        "max_rel_goals": round(max(mus, default=0.0), 4),
        "leagues": len({s.league for s in found}),
    }


def run(session: Session, store: RawStore, leagues: list[int], since: datetime, split: datetime,
        now: datetime, per_day: int = 3,
        bundles: dict[str, list[int]] | None = None) -> dict[str, Any]:  # fmt: skip
    live = dq.score_findings(session, since=now - dq.SANITY_LOOKBACK)
    history = dq.score_findings(session)
    P = models.RawPayload
    eps = list(session.scalars(select(P.endpoint).where(P.fetched_at >= since).distinct()))
    shapes: dict[str, list[set[str]]] = {}
    for ep, key, _ in sh.sample(session, eps, since, split, per_day):
        p = sh.read(store, key)
        if p is not None and (s := sh.shape(p)) is not None:
            shapes.setdefault(ep, []).append(s)
    base = sh.build(shapes)
    checked, empty = 0, 0
    drift: dict[str, int] = {}
    for ep, key, _ in sh.sample(session, list(base), split, now, per_day):
        p = sh.read(store, key)
        s = sh.shape(p) if p is not None else None
        if s is None:
            empty += 1
            continue
        checked += 1
        if sh.compare(ep, base[ep], s).any:
            drift[ep] = drift.get(ep, 0) + 1
    return {
        "as_of": now.isoformat(timespec="minutes"),
        "captured_leagues": len(leagues),
        "freshness": {
            "since": since.date().isoformat(),
            "overdue_by_week": dq.replay_overdue(session, leagues, since, now),
            "overdue_now": sum(len(f.refs) for f in dq.overdue_results(session, leagues, now)),
            "calendar_gaps_by_league": dq.replay_calendar(session, leagues, since, now),
            "calendar_stale_now": [f.check for f in dq.stale_calendars(session, leagues, now)],
        },
        "sanity": {
            "live_window_days": dq.SANITY_LOOKBACK.days,
            "live_window": {f.check: len(f.refs) for f in live},
            "all_history": {f.check: len(f.refs) for f in history},
            "provider_gaps_all_history": dq.provider_gaps(session),
            "provider_gaps_live_window": dq.provider_gaps(session, now - dq.SANITY_LOOKBACK),
        },
        "drift": drift_summary(session, bundles) if bundles else {},
        "shapes": {
            "baseline_before": split.date().isoformat(),
            "baseline_endpoints": {ep: b["samples"] for ep, b in base.items()},
            "checked": checked,
            "empty_skipped": empty,
            "drift_by_endpoint": drift,
        },
    }


def markdown(r: dict[str, Any]) -> str:
    f, s, sp = r["freshness"], r["sanity"], r["shapes"]
    lines = [
        f"# P4-b monitor replay ({r['as_of']})",
        "",
        f"Captured leagues: {r['captured_leagues']}. Counts only; 0 API requests.",
        "",
        f"## Freshness (since {f['since']})",
        f"- Late first results (> {dq.RESULT_OVERDUE.seconds // 3600} h) by week: "
        f"{f['overdue_by_week'] or 'none'}",
        f"- Overdue now: {f['overdue_now']}",
        f"- Calendar gaps > {int(dq.CALENDAR_STALE.total_seconds() // 3600)} h: "
        f"{f['calendar_gaps_by_league'] or 'none'}; stale now: {f['calendar_stale_now'] or 'none'}",
        "",
        "## Score sanity",
        f"- Live window ({s['live_window_days']} days), what would alert: "
        f"{s['live_window'] or 'nothing'}",
        f"- All history (listed, not fixed): {s['all_history'] or 'nothing'}",
        f"- Provider gaps, never alerted: all history {s['provider_gaps_all_history']}, "
        f"live window {s['provider_gaps_live_window']}",
        "",
        "## Prediction drift (P4-c), consecutive refits, same fixtures",
        f"- {r.get('drift') or 'not run'}",
        "",
        f"## Payload shapes (baseline before {sp['baseline_before']})",
        f"- Baseline samples: {sp['baseline_endpoints']}",
        f"- Checked after: {sp['checked']} non-empty payloads ({sp['empty_skipped']} empty)",
        f"- Drift: {sp['drift_by_endpoint'] or 'none'}",
        "",
    ]
    return "\n".join(lines)


def default_split(now: datetime) -> datetime:
    return now - timedelta(days=14)
