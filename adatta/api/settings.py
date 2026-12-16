"""Settings, notifications and audit (spec §16.8, the §16.7 view, wave 1 minimal; D96,
docs/DASHBOARD_TASKS.md "Settings, notifications and audit"). Read-only; 0 API requests.

- **Routing and thresholds:** each alert source, the webhook it goes to (named, never its
  URL), the workflows that send it, its switch and its repeat rule; and the thresholds the
  monitors use, read from the constants themselves so the page cannot drift from the code
  (D96 choice 2 (a): changed in `.env` and the code, not here).
- **Audit log:** override adds and revokes (`override_event`, D95) and promotion decisions
  (`model_run` rows judged champion, rejected or retired), newest first, filterable (D96
  choice 1 (a)). A promotion's time is its run's `created_at`: no separate status history
  is kept.
- **Daily digest:** override activity, confidence downgrades and edge, as of one time, for
  the dashboard Discord channel (D96 choice 3 (a)). Until the edge test is read the edge
  part is counts only (D96 choice 4 (a)); selections are listed only once it has passed.

Odds reach this module only through `views` (the fixture list's market line and the edge
test's status): `adatta/api/market.py` stays imported by `views.py` alone.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from adatta.api import overrides as aov
from adatta.api import schemas as sc
from adatta.api import views
from adatta.db import models
from adatta.sim import overrides as ov
from adatta.sim import serve

FOOTER = "Informational projections, not betting advice."
WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
TEXT_LIMIT = 2000  # Discord's message limit
DAY = timedelta(hours=24)
AHEAD = timedelta(days=7)  # overrides in force and downgrades: matches this far ahead
EDGE_AHEAD = timedelta(hours=24)  # the edge count: the next day's matches
LIST_MAX = 10  # lines per digest section before "and N more"
CAPTURE_ALERT_JOBS = ("serve_alert", "national_alert", "c2_alert", "lineup_j_alert",
                      "cards_alert")  # fmt: skip
PROMOTION = {"champion": "promoted", "rejected": "rejected", "retired": "retired"}
SOURCE_ID = "api_football"


def _utc(t: datetime) -> datetime:
    return t if t.tzinfo else t.replace(tzinfo=UTC)


# --------------------------------------------------------------------------- routing


@dataclass(frozen=True)
class Workflow:
    name: str
    alert: bool  # passes ALERT_WEBHOOK_URL
    dashboard: bool  # passes DASHBOARD_WEBHOOK_URL
    alert_run: bool  # alerts on its own failure (P4-a)
    on_change: bool
    crons: tuple[str, ...]


def workflows(folder: Path = WORKFLOWS) -> list[Workflow]:
    """What each workflow file says about alerts: the webhook secrets it passes, whether it
    alerts on its own failure, and its schedule."""
    out = []
    for f in sorted(folder.glob("*.yml")):
        text = f.read_text()
        run = re.search(r"adatta alert-run \S+([^\n]*)", text)
        out.append(Workflow(
            name=f.stem, alert="secrets.ALERT_WEBHOOK_URL" in text,
            dashboard="secrets.DASHBOARD_WEBHOOK_URL" in text, alert_run=run is not None,
            on_change=bool(run and "--on-change" in run.group(1)),
            crons=tuple(re.findall(r'cron:\s*"([^"]+)"', text)),
        ))  # fmt: skip
    return out


def _last(session: Session, jobs: tuple[str, ...]) -> datetime | None:
    L = models.CaptureLog
    t = session.scalar(select(func.max(L.run_at)).where(L.job.in_(jobs)))
    return _utc(t) if t is not None else None


def routes(session: Session, alert_set: bool, dashboard_set: bool,
           wfs: list[Workflow] | None = None) -> list[sc.AlertRoute]:  # fmt: skip
    from adatta.capture import jobs

    wfs = workflows() if wfs is None else wfs
    by = {w.name: w for w in wfs}
    capture = [w.name for w in wfs if w.name == "capture" and w.alert]
    posts = [w.name for w in wfs if w.dashboard]
    failing = [f"{w.name} (on change)" if w.on_change else w.name
               for w in wfs if w.alert_run and w.alert]  # fmt: skip
    discord = by.get("discord")
    crons = ", ".join(discord.crons) if discord else "none"
    a = {"destination": "alert webhook", "env": "ALERT_WEBHOOK_URL", "set_here": alert_set}
    d = {"destination": "dashboard webhook", "env": "DASHBOARD_WEBHOOK_URL",
         "set_here": dashboard_set}  # fmt: skip
    return [
        sc.AlertRoute(
            source="Capture tick",
            what="Missed milestones, job errors, and problems serving the five bundles, C2, "
                 "national teams and the shadows.",
            workflows=capture, switch="Always on.",
            rule=f"Each tick with a problem fails and alerts. A network failure alerts once "
                 f"it repeats on {jobs.TRANSIENT_TICKS} ticks in a row; a serving problem "
                 "at most once a day per problem.",
            last_sent=_last(session, CAPTURE_ALERT_JOBS), **a,
        ),
        sc.AlertRoute(
            source="Monitors (P4-b to P4-d)",
            what="Data quality and payload shapes, prediction drift, score trends against "
                 "the floor.",
            workflows=capture,
            switch="Actions variables MONITORS, MONITORS_DRIFT and MONITORS_TREND (\"on\").",
            rule=f"Run every {_dur(jobs.MONITOR_EVERY)}; each problem at most once a day.",
            last_sent=_last(session, ("monitor_alert",)), **a,
        ),
        sc.AlertRoute(
            source="Workflow failures (P4-a)",
            what="A scheduled workflow run that failed, with its link; capture also says "
                 "when it recovers.",
            workflows=failing, switch="Always on.",
            rule="Once per failed run; capture only when its outcome changes.", **a,
        ),
        sc.AlertRoute(
            source="Dashboard pages (D90)",
            what="Screenshots of the day's fixtures, and the weekly operations, played and "
                 "edge pages.",
            workflows=posts, switch="Always on.",
            rule=f"Scheduled (cron, UTC): {crons}.", **d,
        ),
        sc.AlertRoute(
            source="Daily digest (D96)",
            what="Override activity, confidence downgrades and the edge test's counts.",
            workflows=posts, switch="Always on.",
            rule="Once a day, in the matchday run, before the day's page images; a quiet "
                 "day still posts, saying so.", **d,
        ),
    ]  # fmt: skip


# --------------------------------------------------------------------------- thresholds

# (area, module, constant, meaning): the page shows the constant's own value
THRESHOLDS = [
    ("Serving", "adatta.sim.serve", "STALE_AFTER",
     "A served refit older than this is reported stale."),
    ("Capture", "adatta.capture.jobs", "TRANSIENT_TICKS",
     "Ticks in a row a network failure must repeat on before it alerts."),
    ("Monitors", "adatta.capture.jobs", "MONITOR_EVERY", "How often the monitors run."),
    ("Data quality", "adatta.monitor.data_quality", "RESULT_OVERDUE",
     "A match still not final this long after kickoff is a problem."),
    ("Data quality", "adatta.monitor.data_quality", "CALENDAR_STALE",
     "A captured league whose calendar has not refreshed for this long."),
    ("Payload shapes", "adatta.monitor.shapes", "REQUIRED_SHARE",
     "A path in at least this share of baseline payloads must stay."),
    ("Payload shapes", "adatta.monitor.shapes", "MIN_SAMPLES",
     "Fewer baseline samples: only new paths alert, not missing ones."),
    ("Prediction drift", "adatta.monitor.drift", "ABS_P",
     "A league's mean change in P(home), P(draw) or P(away) between consecutive refits."),
    ("Prediction drift", "adatta.monitor.drift", "REL_MU",
     "A league's mean relative change in expected total goals between refits."),
    ("Prediction drift", "adatta.monitor.drift", "MIN_FIXTURES",
     "Fewer fixtures shared by both refits are not judged."),
    ("Score trend", "adatta.monitor.trend", "MIN_ALERT_N",
     "Segments with fewer matches are shown, never alerted."),
    ("Score trend", "adatta.monitor.trend", "WEEKS", "The recent window, in weeks."),
    ("Quota", "adatta.api.ops", "UPGRADE_TRIGGER",
     "Share of the daily API-Football limit at which an upgrade is considered."),
]  # fmt: skip


def _dur(t: timedelta) -> str:
    h = t / timedelta(hours=1)
    if h >= 48 and h % 24 == 0:
        return f"{h / 24:g} days"
    return f"{h:g} h"


def _value(x: Any) -> str:
    return _dur(x) if isinstance(x, timedelta) else f"{x:g}" if isinstance(x, float) else str(x)


def thresholds() -> list[sc.Threshold]:
    import importlib

    return [sc.Threshold(area=area, name=f"{mod.rsplit('.', 1)[1]}.{const}",
                         value=_value(getattr(importlib.import_module(mod), const)),
                         meaning=meaning)
            for area, mod, const, meaning in THRESHOLDS]  # fmt: skip


NOTES = [
    sc.Unavailable(panel="Sign-in", reason="None: the site is local-only and the API binds "
                   "127.0.0.1 (owner, 2026-11-11). Sign-in comes with any hosting step "
                   "(§17.1)."),
    sc.Unavailable(panel="Problem-gambling link", reason="§18.1 asks for one if the product "
                   "becomes public; the site is local-only."),
    sc.Unavailable(panel="Webhooks in GitHub Actions", reason="Repository secrets and "
                   "variables cannot be read from here: \"set here\" is this machine's .env."),
    sc.Unavailable(panel="Editing", reason="Routing and thresholds are changed in .env and "
                   "the code, where each threshold was fixed with its monitor (D86, D96)."),
]  # fmt: skip


def settings_view(session: Session, now: datetime, alert_set: bool,
                  dashboard_set: bool) -> sc.SettingsView:  # fmt: skip
    wfs = workflows()
    discord = next((w for w in wfs if w.name == "discord"), None)
    first = discord.crons[0] if discord and discord.crons else "not scheduled"
    return sc.SettingsView(
        generated_at=now, footer=FOOTER, routes=routes(session, alert_set, dashboard_set, wfs),
        thresholds=thresholds(),
        digest=f"Daily on the dashboard webhook, in the matchday run (cron {first}, UTC), "
               "before the day's page images.",
        notes=NOTES,
    )  # fmt: skip


# --------------------------------------------------------------------------- audit log


def _competitions(session: Session) -> dict[str, tuple[int, str]]:
    C = models.Competition
    q = select(C.competition_id, C.source_ref, C.name).where(C.source_id == SOURCE_ID)
    return {ref: (cid, name) for cid, ref, name in session.execute(q)}


def _reasons(m: dict[str, Any]) -> str:
    for k in ("reasons", "gate_failed"):
        v = m.get(k)
        if isinstance(v, list) and v:
            return "Failed: " + "; ".join(str(x) for x in v) + "."
    return ""


def _promotions(session: Session, now: datetime,
                comps: dict[str, tuple[int, str]]) -> list[sc.AuditEntry]:  # fmt: skip
    MR = models.ModelRun
    out = []
    for r in session.scalars(select(MR).where(MR.status.in_(PROMOTION), MR.created_at <= now)):
        m = r.manifest or {}
        decision = m.get("decision")
        gate = "verdict" in m or "holdout_run" in m
        who = "owner" if decision else "holdout gate" if gate else "not recorded"
        why = _reasons(m)
        if not why:
            passed = r.status == "champion" and gate
            why = (f"Owner decision {decision}." if decision else
                   "Passed its holdout gate." if passed else "")  # fmt: skip
        league = m.get("league_id")
        cid, cname = comps.get(str(league), (None, None)) if league is not None else (None, None)
        if cname is None:
            cname = {"phase1b": "five bundles", "national": "national teams"}.get(r.component)
        ref = decision or m.get("run") or m.get("holdout_run")
        out.append(sc.AuditEntry(
            at=_utc(r.created_at), kind=PROMOTION[r.status], who=who,
            what=f"{r.model_name} ({r.component})", competition_id=cid, competition=cname,
            why=why, ref=str(ref) if ref is not None else None,
        ))  # fmt: skip
    return out


def _override_entries(session: Session, now: datetime, since: datetime | None = None
                      ) -> list[tuple[models.OverrideEvent, sc.AuditEntry]]:  # fmt: skip
    E = models.OverrideEvent
    q = select(E).where(E.at <= now)
    if since is not None:
        q = q.where(E.at > since)
    events = list(session.scalars(q))
    if not events:
        return []
    P, S = models.OverrideParametric, models.OverrideStructural
    ps = {o.override_id: o for o in session.scalars(
        select(P).where(P.override_id.in_([e.override_id for e in events
                                            if e.kind == ov.PARAMETRIC])))}  # fmt: skip
    ss = {o.override_id: o for o in session.scalars(
        select(S).where(S.override_id.in_([e.override_id for e in events
                                            if e.kind == ov.STRUCTURAL])))}  # fmt: skip
    rows = _match_info(session, {e.match_id for e in events})
    T = models.Team
    names = dict(session.execute(select(T.team_id, T.name)).all())
    out = []
    for e in events:
        o: Any = (ps if e.kind == ov.PARAMETRIC else ss).get(e.override_id)
        info = rows.get(e.match_id)
        match = f"{info[0]} v {info[1]}" if info else f"match {e.match_id}"
        what = f"{match}: {aov.describe(o, names) if o is not None else 'override'}"
        why = e.why or ("" if o is None else (o.note if e.kind == ov.PARAMETRIC else o.why))
        out.append((e, sc.AuditEntry(
            at=_utc(e.at), kind="override added" if e.action == "add" else "override revoked",
            who=e.who, what=what, competition_id=info[2] if info else None,
            competition=info[3] if info else None, why=why, match_id=e.match_id,
        )))  # fmt: skip
    return out


def _match_info(session: Session, ids: set[int]
                ) -> dict[int, tuple[str, str, int, str, datetime]]:  # fmt: skip
    """{match: (home, away, competition id, competition, kickoff)}."""
    if not ids:
        return {}
    M, S, C, T = models.Match, models.Season, models.Competition, models.Team
    H, A = T.__table__.alias("h"), T.__table__.alias("a")
    q = (select(M.match_id, H.c.name, A.c.name, C.competition_id, C.name, M.kickoff_time)
         .join(S, S.season_id == M.season_id).join(C, C.competition_id == S.competition_id)
         .join(H, H.c.team_id == M.home_team_id).join(A, A.c.team_id == M.away_team_id)
         .where(M.match_id.in_(ids)))  # fmt: skip
    return {r[0]: (r[1], r[2], r[3], r[4], _utc(r[5])) for r in session.execute(q)}


def audit(session: Session, now: datetime, kind: str | None = None,
          competition_id: int | None = None, who: str | None = None,
          start: datetime | None = None, end: datetime | None = None) -> sc.AuditLog:  # fmt: skip
    """Every override add and revoke and every promotion decision, newest first; the
    filters narrow the entries, never the options."""
    every = [e for _, e in _override_entries(session, now)]
    every += _promotions(session, now, _competitions(session))
    every.sort(key=lambda e: (e.at, e.kind, e.what), reverse=True)
    kept = [e for e in every
            if (kind is None or e.kind == kind)
            and (competition_id is None or e.competition_id == competition_id)
            and (who is None or e.who == who)
            and (start is None or e.at >= _utc(start))
            and (end is None or e.at <= _utc(end))]  # fmt: skip
    comps = sorted({(e.competition_id, e.competition or "") for e in every
                    if e.competition_id is not None}, key=lambda x: x[1])  # fmt: skip
    return sc.AuditLog(
        generated_at=now, entries=kept, total=len(every),
        kinds=[k for k in ("override added", "override revoked", *PROMOTION.values())
               if any(e.kind == k for e in every)],
        competitions=[sc.AuditOption(value=str(c), label=n) for c, n in comps],
        whos=sorted({e.who for e in every}),
    )  # fmt: skip


# --------------------------------------------------------------------------- digest

RANK = {"ok": 0, "limited": 1, "stale": 2, "missing": 3}


@dataclass(frozen=True)
class Area:
    """A served area whose refits decide freshness and stability: a bundle (five or C2) or
    the national teams."""

    label: str
    component: str
    model: str | None
    bundle: str | None
    leagues: frozenset[int] | None  # None: the national-team competitions


def areas(ctx: views.Context) -> list[Area]:
    from adatta.eval import c2
    from adatta.model import c2_live

    lb = {k: b for k, b in ctx.league_bundle.items() if k not in ctx.pending_cups}
    out = [Area(f"{b} bundle", serve.COMPONENT, ctx.model_name, b,
                frozenset(lg for lg, x in lb.items() if x == b)) for b in ctx.bundles]  # fmt: skip
    out += [Area(f"{b} (C2)", c2_live.COMPONENT, c2_live.MODEL, b,
                 frozenset(int(x) for x in leagues))
            for b, leagues in c2.load_config().bundles.items()]  # fmt: skip
    out.append(Area("national teams", "national", None, None, None))
    return out


def area_state(session: Session, a: Area, t: datetime) -> dict[str, tuple[str, str]]:
    """{component: (status, detail)} as of `t`: only refits made (created) and as of by
    then, so the state at a past time is what was known then."""
    MR = models.ModelRun
    q = select(MR).where(MR.component == a.component, MR.window == "live", MR.as_of <= t,
                         MR.created_at <= t)  # fmt: skip
    if a.model is not None:
        q = q.where(MR.model_name == a.model)
    rows = [r for r in session.scalars(q.order_by(MR.as_of, MR.model_run_id))
            if a.bundle is None or (r.manifest or {}).get("bundle") == a.bundle]  # fmt: skip
    passing = [r for r in rows if r.status == "ok"]
    if not passing:
        fresh = ("missing", "no passing refit")
    else:
        as_of = _utc(passing[-1].as_of)  # type: ignore[arg-type]
        age = (t - as_of) / timedelta(days=1)
        fresh = ("stale" if t - as_of > serve.STALE_AFTER else "ok",
                 f"refit as of {as_of:%-d %b}, {age:.0f} days old")  # fmt: skip
    if not rows:
        gates = ("missing", "no refit")
    else:
        last = rows[-1]
        gates = ("ok", "latest refit passed its gates") if last.status == "ok" else (
            "limited", f"latest refit (as of {_utc(last.as_of):%-d %b}) {last.status}")  # type: ignore[arg-type]  # fmt: skip
    return {"freshness": fresh, "stability": gates}


def _upcoming(session: Session, now: datetime, until: datetime
              ) -> list[tuple[int, int, str, int, bool, int]]:  # fmt: skip
    """(match, competition id, competition, provider league id, national, season id)."""
    M, S, C = models.Match, models.Season, models.Competition
    rows = session.execute(
        select(M.match_id, C.competition_id, C.name, C.source_ref, C.is_national, M.season_id)
        .join(S, S.season_id == M.season_id).join(C, C.competition_id == S.competition_id)
        .where(C.source_id == SOURCE_ID, M.kickoff_time > now, M.kickoff_time <= until,
               M.status.not_in(serve.NO_MATCH))
    ).all()  # fmt: skip
    return [(r[0], r[1], r[2], int(r[3]) if str(r[3]).isdigit() else -1, bool(r[4]), r[5])
            for r in rows]  # fmt: skip


def _xg(session: Session, competition_id: int, season_id: int, t: datetime) -> str:
    """The capability component's status as of `t` (views.capability_component's rule)."""
    CSC = models.CompetitionSourceCapability
    rows = session.scalars(select(CSC).where(
        CSC.competition_id == competition_id, CSC.season_id == season_id,
        CSC.valid_from <= t)).all()  # fmt: skip
    rows = [r for r in rows if r.valid_to is None or _utc(r.valid_to) > t]
    if not rows:
        return "missing"
    xg = next((r for r in rows if r.capability == "has_xg"), None)
    return "ok" if xg is not None and xg.status == "available" else "limited"


def downgrades(session: Session, ctx: views.Context, now: datetime) -> list[str]:
    """Confidence components that got worse between `now - DAY` and `now`, where matches in
    the next AHEAD are affected: freshness and stability per area, source capability per
    competition. Each side recomputed as of its own time."""
    t0 = now - DAY
    up = _upcoming(session, now, now + AHEAD)
    out = []
    for a in areas(ctx):
        n = sum(1 for _, _, _, lg, nat, _ in up
                if (nat if a.leagues is None else (not nat and lg in a.leagues)))  # fmt: skip
        if not n:
            continue
        before, after = area_state(session, a, t0), area_state(session, a, now)
        for comp, (status, detail) in after.items():
            old = before[comp][0]
            if RANK[status] > RANK[old]:
                out.append(f"- {a.label}: {comp} {old} → {status} ({detail}); "
                           f"{_n(n)} in the next 7 days.")  # fmt: skip
    every = {lg for a in areas(ctx) if a.leagues for lg in a.leagues}
    seen: dict[tuple[int, int], tuple[str, int]] = {}
    for _, cid, name, lg, nat, season in up:
        if not nat and lg in every:
            k = (cid, season)
            seen[k] = (name, seen.get(k, (name, 0))[1] + 1)
    for (cid, season), (name, n) in sorted(seen.items(), key=lambda x: x[1][0]):
        old, new = _xg(session, cid, season, t0), _xg(session, cid, season, now)
        if RANK[new] > RANK[old]:
            out.append(f"- {name}: source capability {old} → {new}; "
                       f"{_n(n)} in the next 7 days.")  # fmt: skip
    return out


def _n(k: int) -> str:
    return f"{k} match" + ("" if k == 1 else "es")


def _cap(lines: list[str], limit: int = LIST_MAX) -> list[str]:
    return lines if len(lines) <= limit else [*lines[:limit], f"- and {len(lines) - limit} more"]


def _local(t: datetime, z: ZoneInfo) -> str:
    return f"{t.astimezone(z):%a %-d %b %H:%M}"


def _priced(fx: sc.FixtureList) -> list[tuple[str, str, float, float]]:
    """(match, selection, ours, average odds) of every main selection with a price."""
    out = []
    for g in fx.competitions:
        for f in g.fixtures:
            h, mk = f.headline, f.market
            if h is None or mk is None or f.trial is not None:  # D111: trials are never bets
                continue
            ps: dict[str, float] = {"home": h.home.p, "draw": h.draw.p, "away": h.away.p}
            if h.over25 is not None:
                ps |= {"over": h.over25.p, "under": 1 - h.over25.p}
            if h.btts is not None:
                ps |= {"yes": h.btts.p, "no": 1 - h.btts.p}
            for sel, p in ps.items():
                q = mk.prices.get(sel)
                if q is not None:
                    out.append((f"{f.home} v {f.away}", sel, p, q.mean))
    return out


def edge_lines(session: Session, ctx: views.Context, now: datetime, z: ZoneInfo) -> list[str]:
    t = views.edge_test_status(session, ctx, now)
    window = (f"{t.window_from.astimezone(z):%-d %b %Y} to "
              f"{(t.window_to - timedelta(days=1)).astimezone(z):%-d %b %Y}")  # fmt: skip
    priced = _priced(views.fixture_list(session, ctx, now, now, now + EDGE_AHEAD))
    above = [x for x in priced if x[2] * x[3] > 1]
    n_matches = len({x[0] for x in above})
    count = (f"Next 24 h: {len(above)} of {len(priced)} priced selections, on "
             f"{_n(n_matches)}, have EV above 0 at the bookmakers' average odds.")  # fmt: skip
    if t.status == "passed":
        lines = [f"Edge test passed ({window}). {count}"]
        best = sorted(above, key=lambda x: -(x[2] * x[3]))
        lines += _cap([f"- {m}: {sel}, ours {p:.0%}, odds {o:.2f}, EV {p * o - 1:+.0%}"
                       for m, sel, p, o in best])  # fmt: skip
        return lines
    if t.status == "failed":
        return [f"Edge test failed ({window}): no selection is called edge. {count}"]
    return [f"Edge test {t.status} ({window}; read once after "
            f"{t.opens_after.astimezone(z):%-d %b %Y}): {t.selections} selections on "
            f"{_n(t.matches)} so far. {count} A count, not a claim of edge."]  # fmt: skip


def split(lines: list[str], limit: int = TEXT_LIMIT) -> list[str]:
    """Posts of whole lines, each at most `limit` characters (a longer line is cut)."""
    posts: list[str] = []
    cur = ""
    for line in lines:
        line = line[:limit]
        if cur and len(cur) + 1 + len(line) > limit:
            posts.append(cur)
            cur = line
        else:
            cur = f"{cur}\n{line}" if cur else line
    if cur:
        posts.append(cur)
    return posts


def digest(session: Session, ctx: views.Context, now: datetime, tz: str = "UTC") -> sc.Digest:
    """The daily digest as of `now`: the last 24 hours' override activity and confidence
    downgrades, and the edge test's state (counts only until it is read)."""
    z = ZoneInfo(tz)
    since = now - DAY
    lines = [f"**Daily digest, {now.astimezone(z):%A %-d %B}** · as of {_local(now, z)}"]
    events = _override_entries(session, now, since)
    info = _match_info(session, {e.match_id for e, _ in events})
    added = sum(1 for e, _ in events if e.action == "add")
    up = [m for m, *_ in _upcoming(session, now, now + AHEAD)]
    live = ov.matches_with_active(session, up, now)
    quiet = not events and not live
    if not quiet:
        lines.append(f"**Overrides:** {added} added, {len(events) - added} revoked in the last "
                     f"24 h; in force on {_n(len(live))} in the next 7 days.")  # fmt: skip
        lines += _cap([f"- {x.kind.removeprefix('override ')}: {x.what} "
                       f"({x.competition}, {_local(info[e.match_id][4], z)}) by {x.who}"
                       + (f": {x.why}" if x.why else "")
                       for e, x in sorted(events, key=lambda p: p[1].at)
                       if e.match_id in info])  # fmt: skip
    down = downgrades(session, ctx, now)
    if down:
        lines.append(f"**Confidence downgrades** in the last 24 h: {len(down)}.")
        lines += _cap(down)
    if quiet and not down:
        lines.append("Nothing to report on overrides or confidence in the last 24 h.")
    edge = edge_lines(session, ctx, now, z)
    lines += ["**Edge:** " + edge[0], *edge[1:]]
    lines.append(f"_{FOOTER}_")
    posts = split(lines)
    return sc.Digest(generated_at=now, since=since, posts=posts,
                     counts={"overrides": len(events), "in_force": len(live),
                             "downgrades": len(down), "posts": len(posts)})  # fmt: skip
