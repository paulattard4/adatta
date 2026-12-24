"""P4-f (D86; spec §16.6, lean first version): the model operations view. Read-only; 0 API
requests. Four parts:

- **Champions:** each served area's promoted model and its latest live refit (as of, gates,
  age): the five bundles (Phase 1b), the C2 top flights (Phase 1a, D54), national teams
  (Stage D) and the half split (P3b-2).
- **Score trends:** P4-d's production-vs-floor table (`adatta.monitor.trend`), recomputed at
  most once an hour per process (it refits Phase 1a as of each served refit: about 10 s).
- **Alerts:** the last ALERT_DAYS of alert rows in `capture_log` (the deduplicated alert jobs,
  missed milestones and errors), newest first, and the problems the latest monitor run found.
- **Quota:** API-Football requests per UTC day from `capture_log`, against the daily limit
  and the ~70% upgrade trigger (CLAUDE.md). Capture only: manual backfills are not logged
  there.
"""

from __future__ import annotations

import ast
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from adatta.api import schemas as sc
from adatta.api.views import Context
from adatta.db import models

ALERT_JOBS = ("monitor_alert", "serve_alert", "national_alert", "c2_alert", "lineup_j_alert",
              "cards_alert")  # fmt: skip
ALERT_DAYS = 14
QUOTA_DAYS = 14
UPGRADE_TRIGGER = 0.70
TREND_SINCE = datetime(2026, 11, 9, tzinfo=UTC)  # the champion's first live refit
_TREND: dict[str, Any] = {}  # hour -> table rows (per process)


def _utc(dt: datetime | None) -> datetime | None:
    return None if dt is None else dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def _latest_live(session: Session, component: str, model: str | None = None,
                 ) -> dict[str, models.ModelRun]:  # fmt: skip
    """The latest live refit per bundle (manifest "bundle") of one component."""
    MR = models.ModelRun
    q = select(MR).where(MR.component == component, MR.window == "live", MR.as_of.is_not(None))
    if model is not None:
        q = q.where(MR.model_name == model)
    out: dict[str, models.ModelRun] = {}
    for r in session.scalars(q.order_by(MR.as_of, MR.model_run_id)):
        out[str((r.manifest or {}).get("bundle", component))] = r
    return out


def _newest(runs: dict[str, models.ModelRun]) -> models.ModelRun | None:
    rs = [r for r in runs.values() if r.as_of is not None]
    return max(rs, key=lambda r: _utc(r.as_of) or datetime.min.replace(tzinfo=UTC), default=None)


def _row(area: str, bundle: str, model: str, since: datetime | None, run: models.ModelRun | None,
         now: datetime) -> sc.OpsChampion:  # fmt: skip
    as_of = _utc(run.as_of) if run is not None else None
    return sc.OpsChampion(
        area=area, bundle=bundle, model=model, champion_since=_utc(since),
        refit_as_of=as_of, refit_status=run.status if run is not None else None,
        refit_age_days=round((now - as_of) / timedelta(days=1), 1) if as_of else None,
    )  # fmt: skip


def champions(session: Session, ctx: Context, now: datetime) -> list[sc.OpsChampion]:
    from adatta.model import c2_live, national_live

    MR = models.ModelRun
    out = []
    champ = session.scalars(select(MR).where(MR.model_name == ctx.model_name,
                                             MR.status == "champion")
                            .order_by(MR.model_run_id.desc())).first()  # fmt: skip
    live = _latest_live(session, "phase1b", ctx.model_name)
    for b in ctx.bundles:
        out.append(_row("five", b, ctx.model_name, champ.created_at if champ else None,
                        live.get(b), now))  # fmt: skip
    c2_champs = c2_live.champions(session)
    c2_runs = _latest_live(session, c2_live.COMPONENT, c2_live.MODEL)
    from adatta.eval import c2

    conf = c2.load_config()
    for b, leagues in conf.bundles.items():
        top = c2_champs.get(int(leagues[0]))
        out.append(_row("C2", b, top.model_name if top else "not served",
                        top.created_at if top else None, c2_runs.get(b), now))  # fmt: skip
    nat = national_live.champion(session)
    nat_run = _newest(_latest_live(session, "national"))
    out.append(_row("national", "national", nat.model_name if nat else "not served",
                    nat.created_at if nat else None, nat_run, now))  # fmt: skip
    share = _newest(_latest_live(session, "half_split"))
    out.append(_row("half split", "five", share.model_name if share else "not served",
                    None, share, now))  # fmt: skip
    return out


FAMILY_NAME = {
    "p6a": "Phase 6 wave A", "p6b": "Phase 6 wave B", "wclub": "Women's club leagues",
    "p6c": "Third tiers (wave C)", "youth": "Youth club leagues",
    "p6d": "Wave D, the Americas", "p6e": "Wave D, second half", "tier2": "Second divisions",
}  # fmt: skip


def families(session: Session, now: datetime) -> list[sc.OpsFamily]:
    """Every Phase 1a family after C2 (C2's bundles are rows of their own): its champion
    leagues, how many the live capture loads, and its bundles' live refits."""
    from adatta.api.coverage import captured_leagues
    from adatta.sim import c2_serve

    captured = captured_leagues()
    out = []
    for fam in c2_serve.families()[1:]:
        _, bundle_of, _ = fam.projected(session)  # D158 part 2: blended leagues counted
        live = _latest_live(session, fam.component, fam.model)
        bundles = sorted(set(bundle_of.values()))
        runs = [r for b in bundles if (r := live.get(b)) is not None and r.as_of is not None]
        ages = [_utc(r.as_of) for r in runs]
        out.append(sc.OpsFamily(
            family=fam.name, name=FAMILY_NAME.get(fam.name, fam.name), leagues=len(bundle_of),
            bundles=len(bundles), captured=sum(str(lg) in captured for lg in bundle_of),
            refitted=len(runs), failed=sum(r.status != "ok" for r in runs),
            latest_refit=max((a for a in ages if a), default=None),
            oldest_age_days=round((now - min(a for a in ages if a)) / timedelta(days=1), 1)
            if any(ages) else None))  # fmt: skip
    return out


def trends(session: Session, ctx: Context, now: datetime) -> list[sc.OpsTrend]:
    from adatta.eval import c2
    from adatta.monitor import trend

    hour = now.strftime("%Y-%m-%dT%H")
    if hour not in _TREND:
        five = {b: list(v) for b, v in ctx.bundles.items()}
        c2b = {b: list(v) for b, v in c2.load_config().bundles.items()}
        _, tab = trend.run(session, five, c2b, TREND_SINCE, now)
        _TREND.clear()
        _TREND[hour] = tab.to_dicts() if tab.height else []
    C = models.Competition
    names = {str(ref): name for ref, name in session.execute(select(C.source_ref, C.name))}

    def seg(r: dict[str, Any]) -> str:
        if r["segment_type"] == "league_id":
            return names.get(str(r["seg"]), str(r["seg"]))
        return str(r["seg"])

    return [sc.OpsTrend(window=r["window"], segment_type=r["segment_type"], seg=seg(r),
                        metric=r["metric"],
                        n=int(r["n"]), rel=r["rel"], rel_lo=r["rel_lo"], rel_hi=r["rel_hi"],
                        alerting=r["window"] == "cumulative" and r["rel_lo"] > 0
                        and r["n"] >= trend.MIN_ALERT_N)
            for r in _TREND[hour]]  # fmt: skip


def alerts(session: Session, now: datetime) -> tuple[list[sc.OpsAlert], list[str], datetime | None]:
    """(the feed, the latest monitor run's problems, that run's time)."""
    L = models.CaptureLog
    since = now - timedelta(days=ALERT_DAYS)
    rows = session.scalars(
        select(L).where(L.run_at >= since, (L.job.in_(ALERT_JOBS)) | L.outcome.in_(
            ("missed", "error"))).order_by(L.run_at.desc()).limit(200)
    ).all()  # fmt: skip
    feed = [sc.OpsAlert(at=_utc(r.run_at) or now, source=r.job, scope=r.scope,
                        kind="error" if r.outcome == "error" else
                        "missed" if r.outcome == "missed" else "alert",
                        text=r.detail or "") for r in rows]  # fmt: skip
    last = session.scalars(select(L).where(L.job == "monitor", L.outcome == "ok")
                           .order_by(L.run_at.desc()).limit(1)).first()  # fmt: skip
    current: list[str] = []
    if last is not None and last.detail:
        try:
            parsed = ast.literal_eval(last.detail)
            current = [str(x) for x in parsed] if isinstance(parsed, list) else [last.detail]
        except (ValueError, SyntaxError):  # a detail cut at 500 characters
            current = [last.detail]
    return feed, current, _utc(last.run_at) if last is not None else None


def quota(session: Session, limit: int, now: datetime) -> list[sc.OpsQuota]:
    L = models.CaptureLog
    day = func.date(L.run_at)
    rows = session.execute(
        select(day, func.sum(L.requests)).where(L.run_at >= now - timedelta(days=QUOTA_DAYS))
        .group_by(day).order_by(day)
    ).all()  # fmt: skip
    return [sc.OpsQuota(day=str(d), requests=int(n or 0), limit=limit,
                        share=round(int(n or 0) / limit, 4)) for d, n in rows]  # fmt: skip


def ops_view(session: Session, ctx: Context, now: datetime, daily_limit: int) -> sc.OpsView:
    feed, current, monitor_at = alerts(session, now)
    return sc.OpsView(
        generated_at=now, champions=champions(session, ctx, now), families=families(session, now),
        trends=trends(session, ctx, now), alerts=feed, open_problems=current,
        monitor_at=monitor_at, quota=quota(session, daily_limit, now),
        upgrade_trigger=UPGRADE_TRIGGER,
    )  # fmt: skip
