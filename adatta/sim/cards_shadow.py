"""P3b-6 / D74 revised: the cards model's shadow forecasts in the capture tick.

For every regular-season fixture of the ten bundle leagues, at each milestone of the 90'
markets (`serve.due_milestones`: initial, T-7d, T-24h, T-60m, close, once each, never
late): the latest passing live cards refit of the bundle (`model.cards_live`, at most
MAX_AGE old) projects the total-cards distribution, its over/under 3.5, 4.5 and 5.5 with
the 5-95% interval per draw, and the expected total. The referee is the one named in the
newest fixture snapshot observed by now (its identity across name formats), else a draw
from the league pool, as on dev (`cards.target_mu`); `referee_known` says which. B_clim's
total from the same refit's training window is stored beside it. Rows go to
`cards_shadow`, append-only; nothing is shown before the season-end live window
(config/cards_live_gate.yml). Numpy, polars and scipy only; no odds (principle 1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore
from adatta.db import models
from adatta.model import cards as mc
from adatta.model import cards_live as cl
from adatta.sim import serve

MAX_AGE = timedelta(days=35)  # a refit older than the 28-day grid plus a week is not used
LINES = mc.TOTAL_LINES
INTERVAL = (0.05, 0.95)


@dataclass
class Report:
    written: dict[str, int] = field(default_factory=dict)  # milestone -> fixtures
    no_refit: int = 0
    problems: list[str] = field(default_factory=list)


def _utc(t: datetime) -> datetime:
    return (t if t.tzinfo else t.replace(tzinfo=UTC)).astimezone(UTC)


def latest_runs(session: Session, now: datetime) -> dict[str, models.ModelRun]:
    MR = models.ModelRun
    rows = session.scalars(
        select(MR).where(MR.component == cl.COMPONENT, MR.window == cl.WINDOW,
                         MR.status == "ok", MR.as_of <= now).order_by(MR.as_of, MR.model_run_id)
    ).all()  # fmt: skip
    out = {}
    for r in rows:
        if r.as_of is not None and now - _utc(r.as_of) <= MAX_AGE:
            out[r.manifest["bundle"]] = r
    return out


def referees(session: Session, ids: list[int], now: datetime) -> dict[int, str]:
    """The newest referee name per match in snapshots observed by now."""
    F = models.FixtureSnapshot
    out: dict[int, str] = {}
    for mid, nm in session.execute(
        select(F.match_id, F.referee).where(F.match_id.in_(ids), F.referee.is_not(None),
                                            F.observed_at <= now).order_by(F.observed_at)
    ):  # fmt: skip
        if nm:
            out[mid] = nm
    return out


def match_pmfs(post: dict[str, Any], ix: mc.Index, f: serve.Fixture,
               referee: str | None) -> tuple[Any, Any, Any]:  # fmt: skip
    """Per draw: the joint of the two sides' counts and each side's own distribution
    (`model.cards.match_pmfs`), checked coherent. The player cards live batch (P3b-9)
    rebuilds each side from here, as the shadow row was written."""
    t = pl.DataFrame({"league_id": [f.league_id] * 2, "season": [f.season] * 2,
                      "team_id": [f.home, f.away], "opp_id": [f.away, f.home],
                      "is_home": [True, False], "referee": [referee] * 2},
                     schema={"league_id": pl.Int64, "season": pl.Int64, "team_id": pl.Int64,
                             "opp_id": pl.Int64, "is_home": pl.Boolean,
                             "referee": pl.Utf8})  # fmt: skip
    pool = np.array([referee is None or referee not in ix.refs] * 2)
    mu = mc.target_mu(post, ix, t, pool, seed=mc.SEED + f.match_id)
    eta, nu = np.log(mu), mc.row_nu(post, ix, t["league_id"].to_numpy())
    joint, ph, pa = mc.match_pmfs(eta[0], eta[1], nu[0], nu[1], post["sigma_match"])
    mc.coherent(joint, ph, pa)
    return joint, ph, pa


def forecast(post: dict[str, Any], ix: mc.Index, clim: dict[tuple[int, bool], Any],
             f: serve.Fixture, referee: str | None) -> dict[str, Any]:  # fmt: skip
    """One fixture's total-cards forecast from a refit's draws, and B_clim's."""
    joint, _, _ = match_pmfs(post, ix, f, referee)
    tot = mc.joint_total(joint)  # (draws, 41)
    p_over = {}
    for line in LINES:
        q = tot[:, int(np.floor(line)) + 1 :].sum(axis=1)
        p_over[str(line)] = [float(q.mean()), *(float(x) for x in np.quantile(q, INTERVAL))]
    mean = tot.mean(axis=0)
    ch, ca = clim[(f.league_id, True)], clim[(f.league_id, False)]
    c_tot = mc.total_pmf(ch[None, :], ca[None, :])[0]
    return {"total": [float(x) for x in mean], "p_over": p_over,
            "expected": float(mean @ np.arange(len(mean))),
            "clim_total": [float(x) for x in c_tot]}  # fmt: skip


def run(session: Session, store: RawStore, bundles: dict[str, list[int]], now: datetime,
        loader: Any = None, identify: Any = None) -> Report:  # fmt: skip
    """Write the due shadow rows (idempotent). `identify(league_id, raw) -> identity`
    defaults to the referee history's (loaded only when a row is due)."""
    report = Report()
    league_bundle = {lid: b for b, ls in bundles.items() for lid in ls}
    fixtures = serve.upcoming(session, league_bundle, now)
    if not fixtures:
        return report
    ids = [f.match_id for f in fixtures]
    S = models.CardsShadow
    done: dict[int, set[str]] = {}
    for mid, ms in session.execute(select(S.match_id, S.milestone).where(S.match_id.in_(ids))):
        done.setdefault(mid, set()).add(ms)
    due = {f.match_id: serve.due_milestones(f.kickoff, now, done.get(f.match_id, set()))
           for f in fixtures}  # fmt: skip
    todo = [f for f in fixtures if due[f.match_id]]
    if not todo:
        return report
    runs = latest_runs(session, now)
    names = referees(session, [f.match_id for f in todo], now)
    if identify is None:
        identify = _identifier(session, store)
    loaded: dict[str, Any] = {}
    rows = []
    for f in todo:
        b = league_bundle[f.league_id]
        if b not in runs:
            report.no_refit += 1
            continue
        if b not in loaded:
            loaded[b] = (loader or (lambda r: cl.decode(store.get(r.trace_path))))(runs[b])
        post, ix, clim, meta = loaded[b]
        if f.league_id not in ix.leagues or (f.league_id, True) not in clim:
            report.problems.append(f"cards shadow: league {f.league_id} not in {b}'s refit")
            continue
        raw = names.get(f.match_id)
        ref = identify(f.league_id, raw) if raw else None
        try:
            fc = forecast(post, ix, clim, f, ref)
        except AssertionError as exc:  # check 1 at write time
            report.problems.append(f"cards shadow: match {f.match_id} incoherent: {exc}")
            continue
        run_ = runs[b]
        for ms in due[f.match_id]:
            rows.append(S(match_id=f.match_id, milestone=ms, model_run_id=run_.model_run_id,
                          refit_as_of=run_.as_of, generated_at=now, variant=meta["variant"],
                          referee=ref, referee_known=ref is not None and ref in ix.refs,
                          **fc))  # fmt: skip
            report.written[ms] = report.written.get(ms, 0) + 1
    session.add_all(rows)
    session.flush()
    return report


def _identifier(session: Session, store: RawStore) -> Any:
    """league_id, raw name -> referee identity (`features.referees`), as the cards table."""
    from adatta.adapters.normalize import SOURCE_ID
    from adatta.features import referees as rf

    C = models.Competition
    country = {int(ref): c for ref, c in session.execute(
        select(C.source_ref, C.country).where(C.source_id == SOURCE_ID))
        if str(ref).isdigit()}  # fmt: skip
    hist = rf.RefereeHistory.load(session, store, end_reads=True)  # nothing written yet

    def identify(league_id: int, raw: str) -> str:
        return hist.identify(country.get(league_id, ""), raw, str(league_id))

    return identify
