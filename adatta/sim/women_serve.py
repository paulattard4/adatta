"""D159 serving: women's internationals' forecasts, D118's v2 blended with base rates by
experience class (docs/BEYOND_LEAGUES_PLAN.md "Part 6 drafted and approved";
`config/women_blend_gate.yml`). Numpy only: it runs inside the capture tick.

For each due milestone of an upcoming women's international between two servable sides: the
latest passing live refit of its week or the week before (`adatta.model.women_live`), the
recorded weights (`adatta.model.women_blend.provisional`), P's draws = w_c x M's draws +
(1 - w_c) x B_c, and every market from them, 1X2 with its 90% range. Labels: not checked
until the holdout is read, then as its verdict gives them (`market_status.women`).

D160's men's youth internationals are served by the same code with `line=wb.YOUTH`: their own
refits (component youth_int), weights, verdict and component_versions key.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore, try_get
from adatta.db import models
from adatta.eval.harness import week_start
from adatta.model import national as nt
from adatta.model import national_women as nw
from adatta.model import women_blend as wb
from adatta.model import women_live as wl
from adatta.sim import complete, market_status, serve
from adatta.sim import national_serve as ns

KEY = "women"  # the component_versions key of a women's projection run
NO_WEIGHTS = "No forecast yet: the women's blend weights are not recorded (D159's dev fit)."
NO_REFIT = "No forecast yet: no passing women's refit (D159)."
NO_CURRENT = "No current women's refit: none from this match's week or the week before."
NOT_YET = ns.NOT_YET
NOT_SERVABLE = "No forecast: a side outside the women's model (no servable men's side)."
CURRENT = timedelta(days=7)
HOLDOUT_KEY = f"{wb.PREFIX}/holdout.json"
YOUTH_KEY = "youth_int"
DECISION = {"women": "D159", "youth": "D160"}
MESSAGES = {
    "women": (NO_WEIGHTS, NO_REFIT, NO_CURRENT, NOT_SERVABLE),
    "youth": (
        "No forecast yet: the youth internationals' blend weights are not recorded (D160's dev "
        "fit).",
        "No forecast yet: no passing youth internationals' refit (D160).",
        "No current youth internationals' refit: none from this match's week or the week before.",
        "No forecast: a side outside the youth internationals' model (not a youth band of a "
        "servable men's side).",
    ),
}


def key(line: wb.Line = wb.WOMEN) -> str:
    return KEY if line is wb.WOMEN else YOUTH_KEY


def _utc(t: datetime) -> datetime:
    return t if t.tzinfo else t.replace(tzinfo=UTC)


def latest(session: Session, now: datetime, line: wb.Line = wb.WOMEN
           ) -> tuple[models.ModelRun | None, list[str]]:  # fmt: skip
    MR = models.ModelRun
    rows = session.scalars(
        select(MR).where(MR.component == line.live_component, MR.window == wl.WINDOW,
                         MR.model_name == line.mod().model_name(), MR.as_of <= now)
        .order_by(MR.as_of, MR.model_run_id)
    ).all()  # fmt: skip
    if not rows:
        return None, []
    problems = []
    if rows[-1].status != "ok":
        last = _utc(rows[-1].as_of)  # type: ignore[arg-type]
        problems.append(f"serving {line.live_component}: refit as of {last:%Y-%m-%d} "
                        f"{rows[-1].status}")  # fmt: skip
    passing = [r for r in rows if r.status == "ok"]
    return (passing[-1] if passing else None), problems


def current(run: models.ModelRun | None, kickoff: datetime) -> bool:
    return run is not None and run.as_of is not None and \
        _utc(run.as_of) >= week_start(kickoff) - CURRENT  # fmt: skip


def verdict(store: RawStore, line: wb.Line = wb.WOMEN) -> dict[str, Any] | None:
    import json

    raw = try_get(store, f"{line.component}/holdout.json")
    return None if raw is None else json.loads(raw)


def blend_draws(
    post: dict[str, Any],
    extra: dict[str, Any],
    row: dict[str, Any],
    as_of: datetime,
    months: int,
    w: dict[str, float],
    line: wb.Line = wb.WOMEN,
) -> tuple[Any, str, float]:
    """(P's per-draw matrices, the class, its w) for one TARGET_SCHEMA row."""
    md = ns.matrix_draws(post, row, as_of, months)
    seen = extra["seen"]
    cls = wb.class_of(int(seen.get(int(row["home"]), 0)), int(seen.get(int(row["away"]), 0)),
                      line)  # fmt: skip
    wc = float(w[cls])
    return wc * md + (1.0 - wc) * extra["base"][cls][None], cls, wc


def run_projection(session: Session, store: RawStore, manifest: dict[str, Any],
                   now: datetime | None = None, line: wb.Line = wb.WOMEN
                   ) -> serve.ProjectReport:  # fmt: skip
    """Write the due milestone projections for every upcoming servable international of the
    line. Idempotent: a (match, milestone) already written is never written again."""
    now = now or datetime.now(UTC)
    report = serve.ProjectReport()
    fx = wl.upcoming(session, store, now, line=line)
    if fx.is_empty():
        return report
    done = serve._done(session, fx["match_id"].to_list())
    due = {r["match_id"]: serve.due_milestones(r["kickoff"], now, done[r["match_id"]])
           for r in fx.iter_rows(named=True)}  # fmt: skip
    if not any(due.values()):
        return report
    weights = wb.provisional(session, line)
    run, problems = latest(session, now, line)
    report.problems = problems
    rows = [r for r in fx.iter_rows(named=True) if due[r["match_id"]]]
    servable = [r for r in rows if weights is not None and current(run, r["kickoff"])]
    report.no_refit = len(rows) - len(servable)
    if run is None or weights is None or not servable:
        return report
    as_of = _utc(run.as_of)  # type: ignore[arg-type]
    if as_of > now:
        raise ValueError(f"refit {run.model_run_id} is from the future")
    post, extra = wl.load(store, run, line)
    months = int(run.manifest["n_months"])
    w = {k: float(v) for k, v in weights.manifest["w"].items()}
    vd = verdict(store, line)
    leagues = sorted({int(r["league_id"]) for r in servable if str(r["league_id"]).isdigit()})
    shares, pooled = complete.shares(session, leagues, now)
    used: dict[str, Any] = {}
    pr = models.ProjectionRun(
        generated_at=now, as_of=now, git_commit=manifest["git_commit"],
        lockfile_hash=manifest["lockfile_hash"], config_hash=run.config_hash,
        component_versions={},
        training_snapshot_hash=hashlib.sha256(run.data_snapshot_hash.encode()).hexdigest(),
        source_snapshot_ids={}, override_set_hash=serve.NO_OVERRIDES, seed=nt.SEED,
    )  # fmt: skip
    session.add(pr)
    session.flush()
    out = []
    for r in servable:
        pd_, cls, wc = blend_draws(post, extra, r, as_of, months, w, line)
        lg = int(r["league_id"]) if str(r["league_id"]).isdigit() else None
        share = shares.get(lg, pooled) if lg is not None else pooled
        proj = {**complete.summarise(pd_, share), **ns.project(post, r, as_of, months, pd_)}
        used[str(r["match_id"])] = {"cls": cls, "w": wc}
        for ms in due[r["match_id"]]:
            report.written[ms] = report.written.get(ms, 0) + 1
            for (market, ln, sel), (p, lo, hi) in proj.items():
                out.append(models.MarketProjection(
                    projection_run_id=pr.projection_run_id, match_id=r["match_id"],
                    milestone=ms, market_type=market, line=ln, selection=sel, probability=p,
                    interval_lo=lo, interval_hi=hi,
                    status=market_status.women(market, ln, vd),
                ))  # fmt: skip
    pr.component_versions = {key(line): {
        "decision": DECISION[line.name], "model_run_id": run.model_run_id,
        "model": line.mod().model_name(),
        "as_of": as_of.isoformat(), "blend_run_id": weights.model_run_id,
        "holdout": None if vd is None else ("passed" if vd.get("passed") else "failed"),
        "markets": "all (D158)", "matches": used,
        complete.SHARES_KEY: {str(lg): list(shares.get(lg, pooled)) for lg in leagues},
    }}  # fmt: skip
    session.add_all(out)
    session.flush()
    report.projection_run_id = pr.projection_run_id
    return report


def reason(session: Session, store: RawStore, match_id: int, kickoff: datetime,
           now: datetime, line: wb.Line = wb.WOMEN) -> str:  # fmt: skip
    """Why an international of the line has no forecast."""
    no_weights, no_refit, no_current, not_servable = MESSAGES[line.name]
    conf, _ = nw.sides(session, store) if line is wb.WOMEN else line.mod().sides(session, store)
    m = session.get(models.Match, match_id)
    if m is None or m.home_team_id not in conf or m.away_team_id not in conf:
        return not_servable
    if wb.provisional(session, line) is None:
        return no_weights
    run, _ = latest(session, now, line)
    if run is None:
        return no_refit
    if not current(run, kickoff):
        return no_current
    return NOT_YET
