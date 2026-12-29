"""D170 / C2 step 5 (d): forecasts of the C2 top flights that passed O3's fresh-window read,
from the full model's live refits (`adatta.model.c2_full_live`).

A passed top flight is served here once its serving check has passed and its first live
refit has passed the inference gates; until then it stays on the C2 baseline path
(`c2_serve`, which skips the leagues `active` returns). Every market of the posterior draws'
score matrices, with its 90% credible interval (the five's `serve.INTERVAL`): the 90-minute
markets, every derived market and the half-time markets at the league's share (D158), at
C2's cap of 20 goals a side (D53). A fixture whose last forecast came from the baseline gets
a fresh one from the full model's refit (D41's refit milestone), so the switch is immediate.

Labels (`market_status.full_model`): the 1X2 is checked (it passed the read); over/under and
BTTS are checked (the read's segment safeguard held them, over/under 2.5, BTTS and total
goals, within 1% of the checked Phase 1a); every other market is not checked.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore
from adatta.db import models
from adatta.eval import c2
from adatta.model import backtest as bt
from adatta.model import c2_full_live as fl
from adatta.model import horizon as hz
from adatta.sim import c2_serve, complete, market_status, serve

KEY = "full_model"  # component_versions: the D170 read a bundle's full model passed
LABEL = ("Full model (results and xG, Phase 1b's production spec): passed its fresh-window read "
         "against Phase 1a (D170).")  # fmt: skip
Key = tuple[str, float | None, str]


def markets(m: Any, share: Any) -> dict[Key, tuple[float, float, float]]:
    """Every served selection of one fixture's per-draw matrices: (mean, 5th, 95th)."""
    return complete.summarise(np.asarray(m), share)


def sums_to_one(probs: dict[Key, tuple[float, float, float]]) -> float:
    """C2 step 3 (d)'s coherence on the 90-minute markets (1X2, over/under, BTTS)."""
    core = {k: v[0] for k, v in probs.items() if k[0] in ("1X2", "OU", "BTTS")}
    return c2_serve.sums_to_one(core)


def latest(session: Session, now: datetime) -> tuple[dict[str, models.ModelRun], list[str]]:
    """The latest passing full-model live refit per bundle with as_of <= now, and problems
    (as `serve.latest_refits`)."""
    MR = models.ModelRun
    rows = session.scalars(
        select(MR).where(MR.component == fl.COMPONENT, MR.window == fl.WINDOW, MR.as_of <= now)
        .order_by(MR.as_of, MR.model_run_id)
    ).all()  # fmt: skip
    newest: dict[str, models.ModelRun] = {}
    passing: dict[str, models.ModelRun] = {}
    for r in rows:
        newest[r.manifest["bundle"]] = r
        if r.status == "ok":
            passing[r.manifest["bundle"]] = r
    problems = [f"c2 full model {b}: refit as of {r.as_of:%Y-%m-%d} {r.status}"
                for b, r in sorted(newest.items()) if r.status != "ok"]  # fmt: skip
    for b, r in sorted(passing.items()):
        as_of = serve._utc(r.as_of) if r.as_of else now
        if now - as_of > serve.STALE_AFTER:
            problems.append(
                f"c2 full model {b}: latest passing refit is as of "
                f"{as_of:%Y-%m-%d}, older than {serve.STALE_AFTER.days} days"
            )
    return passing, problems


def active(session: Session, store: RawStore, now: datetime
           ) -> dict[int, tuple[str, models.ModelRun]]:  # fmt: skip
    """Top flight -> (bundle, its serving refit): passed, checked and with a passing refit."""
    runs, _ = latest(session, now)
    out = {}
    for lg, how in fl.passed(store).items():
        b = how["bundle"]
        if b in runs and fl.check_passed(store, b):
            out[lg] = (b, runs[b])
    return out


def _last_full(session: Session, ids: list[int], bundle_of: dict[int, str]) -> dict[int, bool]:
    """Per match: whether its newest forecast came from the full model."""
    MP, PR = models.MarketProjection, models.ProjectionRun
    out: dict[int, tuple[datetime, bool]] = {}
    for i in range(0, len(ids), 500):
        for mid, gen, cv in session.execute(
            select(MP.match_id, PR.generated_at, PR.component_versions)
            .join(PR, PR.projection_run_id == MP.projection_run_id)
            .where(MP.match_id.in_(ids[i : i + 500])).distinct()
        ):  # fmt: skip
            t = serve._utc(gen)
            full = KEY in (cv or {}).get(bundle_of[mid], {})
            if mid not in out or t > out[mid][0]:
                out[mid] = (t, full)
    return {m: v[1] for m, v in out.items()}


def run_projection(session: Session, store: RawStore, manifest: dict[str, Any],
                   now: datetime | None = None) -> c2_serve.Report:  # fmt: skip
    """Write the due milestone forecasts of every upcoming fixture of the active leagues.
    Idempotent, as `serve.run_projection`."""
    now = now or datetime.now(UTC)
    report = c2_serve.Report()
    act = active(session, store, now)
    if not act:
        return report
    bundle_of = {lg: b for lg, (b, _) in act.items()}
    runs = {b: r for b, r in act.values()}
    _, problems = latest(session, now)
    conf = c2.load_config()
    fixtures, report.problems = c2_serve.upcoming(session, sorted(act), now, conf)
    report.problems += problems
    ids = [f.match_id for f in fixtures]
    done = serve._done(session, ids)
    due = {f.match_id: serve.due_milestones(f.kickoff, now, done[f.match_id]) for f in fixtures}
    stale = [f for f in fixtures if not due[f.match_id] and done[f.match_id]]
    used = serve._refits_used(session, [f.match_id for f in stale],
                              {f.match_id: bundle_of[f.league_id] for f in stale})  # fmt: skip
    full = _last_full(session, [f.match_id for f in stale],
                      {f.match_id: bundle_of[f.league_id] for f in stale})  # fmt: skip
    for f in stale:  # D41, and the switch from the baseline: a fresh forecast from this refit
        run = runs[bundle_of[f.league_id]]
        assert run.as_of is not None
        label = serve.refit_label(run.as_of)
        newer = f.match_id in used and serve._utc(run.as_of) > used[f.match_id]
        if (newer or not full.get(f.match_id, False)) and label not in done[f.match_id]:
            due[f.match_id] = [label]
    fixtures = [f for f in fixtures if due[f.match_id]]
    if not fixtures:
        return report
    cfg, spec = fl.setup()
    walk = hz.Walk(spec.seed, spec.structure) if spec.widen else None
    shares, pooled = complete.shares(session, sorted(act), now)
    refits: dict[str, serve.Refit] = {}
    results: dict[int, dict[Key, tuple[float, float, float]]] = {}
    for f in fixtures:
        b = bundle_of[f.league_id]
        if b not in refits:
            refits[b] = serve.load_refit(store, runs[b])
            if refits[b].as_of > now:
                raise ValueError(f"refit {runs[b].model_run_id} is from the future")  # never leak
        rf = refits[b]
        goals = bt.scoring_config(cfg, b).max_goals
        m, lam, mu_ = serve.fixture_scored(rf.draws, rf.fd, [f], goals, walk)[0]
        tail = fl.tails(lam, mu_, goals)
        if tail >= fl.TAIL_MAX:  # never served past the truncation limit
            report.problems.append(f"c2 full model: match {f.match_id} tail {tail:.1e} beyond "
                                   f"{goals} goals")  # fmt: skip
            continue
        got = markets(m, shares.get(f.league_id, pooled))
        bad = sums_to_one(got)
        if bad > fl.TOL:
            report.problems.append(f"c2 full model: match {f.match_id} incoherent ({bad:.1e})")
            continue
        results[f.match_id] = got
    if not results:
        return report
    passed = fl.passed(store)
    pr = models.ProjectionRun(
        generated_at=now, as_of=now, git_commit=manifest["git_commit"],
        lockfile_hash=manifest["lockfile_hash"],
        config_hash=",".join(sorted({r.config_hash for r in refits.values()})),
        component_versions={b: {"model_run_id": r.model_run_id, "model": spec.model_name,
                                "as_of": r.as_of.isoformat(), "markets": "all (D158)",
                                KEY: {"decision": fl.DECISION,
                                      **{k: v for lg, p in passed.items() if p["bundle"] == b
                                         for k, v in (("league", lg), ("look", p["look"]),
                                                      ("read_run_id", p["run_id"]))}},
                                complete.SHARES_KEY: {str(lg): list(shares.get(lg, pooled))
                                                      for lg, bb in bundle_of.items() if bb == b}}
                            for b, r in sorted(refits.items())},
        training_snapshot_hash=hashlib.sha256(
            "".join(f"{b}:{r.training_hash}" for b, r in sorted(refits.items())).encode()
        ).hexdigest(),
        source_snapshot_ids={}, override_set_hash=serve.NO_OVERRIDES, seed=spec.seed,
    )  # fmt: skip
    session.add(pr)
    session.flush()
    rows = []
    for f in fixtures:
        if f.match_id not in results:
            continue
        for ms in due[f.match_id]:
            report.written[ms] = report.written.get(ms, 0) + 1
            for (market, line, sel), (p, lo, hi) in results[f.match_id].items():
                rows.append(models.MarketProjection(
                    projection_run_id=pr.projection_run_id, match_id=f.match_id, milestone=ms,
                    market_type=market, line=line, selection=sel, probability=p,
                    interval_lo=lo, interval_hi=hi,
                    status=market_status.full_model(market, line),
                ))  # fmt: skip
    session.add_all(rows)
    session.flush()
    report.projection_run_id = pr.projection_run_id
    return report
