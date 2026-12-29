"""C2 step 3 views (D54; docs/BEYOND_LEAGUES_PLAN.md "C2 step 3 amendment"): the eight C2
top flights' fixture groups and match view, from the Phase 1a live refits and their published
milestones. Labelled as the baseline model; a point forecast, so every probability is shown
without an interval (choice 1a); 90-minute markets only (choice 2a)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from adatta.api import schemas as sc
from adatta.api import views as v
from adatta.db import models
from adatta.eval import c2, harness
from adatta.model import backtest as bt
from adatta.model import c2_full_live as c2fl
from adatta.model import c2_live
from adatta.model import horizon as hz
from adatta.sim import c2_full_serve as c2fs
from adatta.sim import c2_serve as cs
from adatta.sim import complete, derived, market_status, serve
from adatta.sim import playoff_trial as pt
from adatta.sim.overrides import NOT_C1

HALF_REASON = "No half-time forecast at this milestone: it was written before D158 served them."
NOT_YET = "Not projected yet: the next capture tick writes it."
RANGES = sc.Unavailable(
    panel="Intervals",
    reason="Only home, draw and away carry a range (D157: the fit's own curvature plus drift, "
           "checked on past seasons, live check July 2027); every other market is one number.",
)  # fmt: skip
UNAVAILABLE = [
    sc.Unavailable(panel="Intervals", reason="The baseline model is a point fit: no interval."),
    sc.Unavailable(panel="Half-time markets",
                   reason="Not served for these leagues yet (D54)."),
    sc.Unavailable(panel="Decomposition", reason="Not built for the baseline model."),
    sc.Unavailable(panel="Squad", reason="The baseline model uses results only."),
    sc.Unavailable(panel="Edge", reason=v.NO_EDGE),
    sc.Unavailable(panel="Override", reason=NOT_C1),
]  # fmt: skip


def leagues(conf: c2.C2Config | None = None) -> dict[int, str]:
    """Baseline league -> its bundle: the C2 top flights, Phase 6 waves A's and B's target
    leagues, the women's top flights, wave C's third tiers, the youth club leagues and wave D's
    top flights, both halves (D103, D108, D119, D120, D121; only champions are forecast, the
    rest say why not), and the second divisions that passed their holdout (D152; the others
    stay history, so their matches are not listed)."""
    from adatta.eval import p6a, p6b, p6c, p6d, p6e, wclub, youth
    from adatta.model import tier2_live

    conf = conf or c2.load_config()
    out = {ls[0]: b for b, ls in conf.bundles.items()}
    for pc in (p6a.load_config(), p6b.load_config(), wclub.load_config(), p6c.load_config(),
               youth.load_config(), p6d.load_config(), p6e.load_config()):  # fmt: skip
        out |= {lg: b for b in pc.bundles for lg in pc.targets_of(b)}
    return out | tier2_live.passed_leagues()


def _family(session: Session, league: int) -> tuple[cs.Family, str]:
    got = cs.family_of(session, league)
    if got is not None:
        return got
    from adatta.eval import p6a, p6b, p6c, p6d, p6e, wclub, youth

    for i, pc in ((1, p6a.load_config()), (2, p6b.load_config()), (3, wclub.load_config()),
                  (4, p6c.load_config()), (5, youth.load_config()),
                  (6, p6d.load_config()), (7, p6e.load_config())):  # fmt: skip
        for b in pc.bundles:
            if league in pc.targets_of(b):
                return cs.families()[i], b
    from adatta.model import tier2_live

    if league in tier2_live.passed_leagues():
        return cs.families()[8], tier2_live.passed_leagues()[league]
    return cs.C2, leagues()[league]


def _p(r: models.MarketProjection) -> sc.Prob:
    return sc.Prob(p=r.probability, lo=r.interval_lo, hi=r.interval_hi,
                   point=r.interval_lo is None, drift=r.interval_kind == "drift")  # fmt: skip


def _headline(ms: str, rows: list[models.MarketProjection]) -> sc.Headline:
    return v._headline(ms, rows, _p)  # point forecasts (D54): no interval


# every C2 and wave A bundle is a top flight and its second tier, except England's lower one
TIERS_OTHER = {"england_lower": "third and fourth tiers"}
# wave D's bundles with no second tier (D120: no promotion to MLS; none listed for the others)
P6D_ALONE = frozenset({"usa", "el_salvador", "honduras", "jamaica", "nicaragua", "panama"})
# the second half's bundles with no second tier listed by the provider (D120)
P6E_ALONE = frozenset({"australia", "lebanon", "bangladesh", "luxembourg", "san_marino"})


def tiers(bundle: str, family: str = "") -> str:
    """What a baseline bundle's leagues are, in words. The women's bundles are a top flight
    alone, except England's and Germany's (with their second tier, D119); wave C's are a third
    tier with the second tier above it (D120); the youth bundles a youth league alone (D121);
    wave D's a top flight with its second tier, or alone where none feeds it (D120); the second
    divisions' a second division fitted with its top flight (D152)."""
    if family == "tier2":
        return "second division and top flight"
    if family == "wclub":
        return ("top flight and second tier" if bundle in ("england", "germany")
                else "top flight")  # fmt: skip
    if family == "p6c":
        return "third tier and second tier"
    if family == "youth":
        return "youth league"
    if (family == "p6d" and bundle in P6D_ALONE) or (family == "p6e" and bundle in P6E_ALONE):
        return "top flight"
    return TIERS_OTHER.get(bundle, "top flight and second tier")


def confidence(m: v.MatchRow, run: models.ModelRun | None, fit: c2_live.Fit | None,
               fresh: sc.Freshness, champion: models.ModelRun | None, warmup: int,
               now: datetime, caps: list[models.CompetitionSourceCapability],
               label: str = cs.LABEL, family: str = "",
               retest: dict[str, Any] | None = None) -> list[sc.Component]:  # fmt: skip
    out = [sc.Component(key="model", label="Model", status="limited",
                        value="baseline · results only",
                        detail=label.rstrip(".") + ". It uses results alone, not the "
                               "xG or other data the source has.")]  # fmt: skip
    if fit is None or run is None:
        out.append(
            sc.Component(
                key="history",
                label="Historical data strength",
                status="missing",
                value="no refit",
                detail=cs.NO_REFIT,
            )
        )
    else:
        cold = [n for n, t in ((m.home, m.home_id), (m.away, m.away_id))
                if fit.n_prior(t) < warmup]  # fmt: skip
        out.append(sc.Component(
            key="history", label="Historical data strength",
            status="limited" if cold else "ok",
            value=f"{run.manifest.get('n_train', '?')} matches, {tiers(fresh.bundle, family)}",
            detail=(f"Cold start: {', '.join(cold)} with fewer than {warmup} matches in the "
                    "training window." if cold else
                    "Both sides have a full history in the training window."),
        ))  # fmt: skip
    out.append(v.capability_component(caps))
    out.append(sc.Component(key="lineup", label="Lineup certainty", status="not_modelled",
                            value="results only",
                            detail="The baseline model uses results only."))  # fmt: skip
    # cross_league left out: the baseline serves league matches only, both sides in the
    # match's own league (owner, 2026-12-16)
    if champion is not None and champion.status == "provisional" and retest:  # D169
        goals = [m for m, k in (("over/under", "OU"), ("both teams to score", "BTTS"))
                 if retest.get(k)]  # fmt: skip
        out.append(sc.Component(
            key="stability", label="Model stability", status="ok",
            value="passed its retest · Phase 1a alone",
            detail="Failed its own holdout, then passed its retest on the matches after it "
                   f"(D169, {retest.get('look', 'look1')}): served on Phase 1a alone, no "
                   "base-rate blend; the 1X2 checked"
                   + (f", {' and '.join(goals)} checked" if goals else "")
                   + ", any goals market the retest did not pass labelled failed.",
        ))  # fmt: skip
    elif champion is not None and champion.status == "provisional":  # D158 part 2
        out.append(sc.Component(
            key="stability", label="Model stability", status="limited",
            value=f"failed its holdout · blended, w {float(champion.manifest['w']):.2f}",
            detail="Failed its own holdout: served as the model blended with the league's base "
                   f"rates (model weight {float(champion.manifest['w']):.2f}, fitted on dev "
                   "seasons, D158), every market labelled failed; being improved.",
        ))  # fmt: skip
    elif champion is None:
        out.append(sc.Component(key="stability", label="Model stability", status="missing",
                                value="not served", detail=cs.NOT_SERVED))  # fmt: skip
    else:
        ok = bool(fresh.gates_pass)
        out.append(sc.Component(
            key="stability", label="Model stability", status="ok" if ok else "limited",
            value=f"served {champion.created_at:%Y-%m-%d} · fit {'ok' if ok else 'failed'}",
            detail=f"{champion.model_name}: beats league base rates and a league-only Poisson "
                   "on dev" + (" and its own holdout, fitted with its top flight (D152)."
                               if "tier2" in champion.model_name
                               else " and its own holdout (D103)." if "p6a" in champion.model_name
                               else " and its own holdout (D108)."
                               if "p6b" in champion.model_name
                               else " and its own tier's holdout (D120)."
                               if any(w in champion.model_name for w in ("p6c", "p6d", "p6e"))
                               else " and its own holdout (D121; youth: low confidence by "
                                    "default)."
                               if "youth" in champion.model_name
                               else " and its own holdout (D146)."
                               if champion.model_name == "phase1a_wclub_254"
                               else " and its own holdout (D119)."
                               if "wclub" in champion.model_name else " (D54)."),
        ))  # fmt: skip
    if fresh.refit_as_of is None:
        out.append(sc.Component(key="freshness", label="Data freshness", status="missing",
                                value="no refit", detail=cs.NO_REFIT))  # fmt: skip
    else:
        out.append(sc.Component(
            key="freshness", label="Data freshness", status="stale" if fresh.stale else "ok",
            value=f"refit {fresh.age_days:.1f} d old",
            detail=f"Forecast from the baseline refit as of {fresh.refit_as_of:%Y-%m-%d}.",
        ))  # fmt: skip
    return v.checklist(out)


_RETESTED: dict[int, tuple[float, dict[int, dict[str, Any]]]] = {}


def _retested(ctx: v.Context) -> dict[int, dict[str, Any]]:
    """D169's passed leagues, read from the store at most every ten minutes."""
    import time

    from adatta.eval import fresh_retest

    got = _RETESTED.get(id(ctx.store))
    if got is None or time.monotonic() - got[0] > 600:
        try:
            val = fresh_retest.checked(ctx.store)
        except Exception:  # a store without the ledger: none passed, the page still shows
            val = {}
        got = _RETESTED[id(ctx.store)] = (time.monotonic(), val)
    return got[1]


FULL_UNAVAILABLE = [x for x in UNAVAILABLE if x.panel not in ("Intervals", "Half-time markets",
                                                                 "Squad")]  # fmt: skip


def full_confidence(m: v.MatchRow, run: models.ModelRun | None, refit: serve.Refit | None,
                    fresh: sc.Freshness, warmup: int,
                    caps: list[models.CompetitionSourceCapability],
                    ) -> list[sc.Component]:  # fmt: skip
    """D170: a C2 top flight served on the full model after passing its fresh-window read."""
    out = [sc.Component(key="model", label="Model", status="ok",
                        value="full model · results and xG",
                        detail=c2fs.LABEL.rstrip(".") + ": every probability with its 90% "
                               "credible interval.")]  # fmt: skip
    if refit is None or run is None:
        out.append(
            sc.Component(
                key="history",
                label="Historical data strength",
                status="missing",
                value="no refit",
                detail=cs.NO_REFIT,
            )
        )
    else:
        counts = np.bincount(np.concatenate([refit.fd.home, refit.fd.away]),
                             minlength=len(refit.fd.team_ids))  # fmt: skip
        n_of = {int(t): int(counts[j]) for j, t in enumerate(refit.fd.team_ids)}
        cold = [n for n, t in ((m.home, m.home_id), (m.away, m.away_id))
                if n_of.get(int(t), 0) < warmup]  # fmt: skip
        out.append(sc.Component(
            key="history", label="Historical data strength",
            status="limited" if cold else "ok",
            value=f"{run.manifest.get('n_train', '?')} matches, top flight and second tier",
            detail=(f"Cold start: {', '.join(cold)} with fewer than {warmup} matches in the "
                    "training window." if cold else
                    "Both sides have a full history in the training window."),
        ))  # fmt: skip
    out.append(v.capability_component(caps))
    out.append(sc.Component(key="lineup", label="Lineup certainty", status="not_modelled",
                            value="team level",
                            detail="The full model uses results and xG, not lineups."))  # fmt: skip
    ok = run is not None and run.status == "ok"
    out.append(sc.Component(
        key="stability", label="Model stability", status="ok" if ok else "limited",
        value="passed its fresh-window read · full model",
        detail="The full model passed its read against Phase 1a on this season's matches "
               "(D170): 1X2 log loss and RPS better, calibration, segment and inference "
               "checks held; the 1X2, over/under and BTTS checked, the other markets not.",
    ))  # fmt: skip
    if fresh.refit_as_of is None:
        out.append(sc.Component(key="freshness", label="Data freshness", status="missing",
                                value="no refit", detail=cs.NO_REFIT))  # fmt: skip
    else:
        out.append(sc.Component(
            key="freshness", label="Data freshness", status="stale" if fresh.stale else "ok",
            value=f"refit {fresh.age_days:.1f} d old",
            detail=f"Forecast from the full model's refit as of {fresh.refit_as_of:%Y-%m-%d}.",
        ))  # fmt: skip
    return v.checklist(out)


_REFITS: dict[int, serve.Refit] = {}  # stored refits never change once written


def _refit(ctx: v.Context, run: models.ModelRun | None) -> serve.Refit | None:
    if run is None:
        return None
    if run.model_run_id not in _REFITS:
        _REFITS[run.model_run_id] = serve.load_refit(ctx.store, run)
    return _REFITS[run.model_run_id]


def _fit(ctx: v.Context, run: models.ModelRun | None, cache: dict[int, c2_live.Fit]
         ) -> c2_live.Fit | None:  # fmt: skip
    if run is None:
        return None
    if run.model_run_id not in cache:
        cache[run.model_run_id] = c2_live.load(ctx.store, run)
    return cache[run.model_run_id]


_FITS: dict[int, c2_live.Fit] = {}  # stored fits never change once written


def groups(
    session: Session,
    ctx: v.Context,
    now: datetime,
    start: datetime,
    end: datetime,
    competition_id: int | None,
    team_level: str | None,
) -> list[sc.CompetitionGroup]:
    out: list[sc.CompetitionGroup] = []
    for fam in cs.families():
        out += _groups(session, ctx, now, start, end, competition_id, team_level, fam)
    return out


def _groups(session: Session, ctx: v.Context, now: datetime, start: datetime, end: datetime,
            competition_id: int | None, team_level: str | None,
            fam: cs.Family) -> list[sc.CompetitionGroup]:  # fmt: skip
    conf, tops, champs = fam.projected(session)  # D158 part 2: blended leagues shown too
    if not champs:
        return []  # nothing is shown for these leagues before it is served
    M, C = models.Match, models.Competition
    where: list[Any] = [M.kickoff_time >= start, M.kickoff_time <= end]
    if competition_id is not None:
        where.append(C.competition_id == competition_id)
    rows = [r for r in v._matches(session, ctx, where, leagues=sorted(champs))
            if r.status not in serve.NO_MATCH
            and (team_level is None or r.team_level == team_level)]  # fmt: skip
    if not rows:
        return []
    raw = cs._rows(session, sorted(champs), [M.match_id.in_([r.match_id for r in rows])])
    scoped = cs.scope(session, raw, conf)
    rows = [r for r in rows if r.match_id in scoped]
    proj = v._projections(session, [r.match_id for r in rows], v.HEADLINE_MARKETS)
    caps = v._capabilities(session, {r.season_id for r in rows})
    runs, _ = cs.latest(session, now, fam)
    full = c2fs.active(session, ctx.store, now) if fam.name == "c2" else {}  # D170
    warmup = harness.load_config().min_warmup_matches
    out: dict[int, sc.CompetitionGroup] = {}
    for r in rows:
        if r.league_id not in tops:
            continue
        bundle = tops[r.league_id]
        run = full[r.league_id][1] if r.league_id in full else runs.get(bundle)
        fresh = v._freshness(bundle, run, now)
        g = out.get(r.competition_id)
        if g is None:
            g = out[r.competition_id] = sc.CompetitionGroup(
                competition_id=r.competition_id, name=r.competition, country=r.country,
                level=r.level, tier=r.tier, capabilities=v._cap_view(caps[r.season_id]),
                freshness=fresh, fixtures=[],
            )  # fmt: skip
        by_ms = proj.get(r.match_id)
        why = scoped[r.match_id].reason
        if not by_ms and why is None:
            why = cs.NO_REFIT if run is None else NOT_YET
        g.fixtures.append(sc.FixtureRow(
            match_id=r.match_id, kickoff=r.kickoff, round=r.round, home=r.home, away=r.away,
            team_level=r.team_level,
            headline=_headline(ms := v._latest_milestone(by_ms), by_ms[ms]) if by_ms else None,
            no_projection_reason=None if by_ms else why,
            confidence=(full_confidence(r, run, _refit(ctx, run), fresh, warmup,
                                        caps[r.season_id])
                        if r.league_id in full else
                        confidence(r, run, _fit(ctx, run, _FITS), fresh,
                                   champs.get(r.league_id), warmup, now, caps[r.season_id],
                                   fam.label, fam.name, _retested(ctx).get(r.league_id))),
        ))  # fmt: skip
    trial = [r for r in rows if r.league_id in tops and fam.name in pt.TRIAL_FAMILIES
             and scoped[r.match_id].reason in pt.PLAYOFF_REASONS]  # fmt: skip
    if trial:  # D129: play-offs between two modelled sides, as trial forecasts
        from adatta.api import playoffs

        got = playoffs.fixture_rows(session, ctx, trial, now)
        for g in out.values():
            g.fixtures = [got.get(f.match_id, f) for f in g.fixtures]
    return list(out.values())


def match_view(session: Session, ctx: v.Context, m: v.MatchRow, header: sc.Header,
               now: datetime) -> sc.MatchView:  # fmt: skip
    fam, bundle = _family(session, m.league_id)
    conf = fam.config()
    champ = fam.champions(session).get(m.league_id) or fam.blended(session).get(m.league_id)
    by_ms = v._projections(session, [m.match_id]).get(m.match_id, {})
    milestones: list[sc.Milestone] = []
    for ms in v._published_order(by_ms):
        pr = session.get(models.ProjectionRun, by_ms[ms][0].projection_run_id)
        assert pr is not None
        cv = pr.component_versions.get(bundle, {})
        milestones.append(sc.Milestone(
            milestone=ms, generated_at=v._utc(pr.generated_at),
            projection_run_id=pr.projection_run_id, model_run_id=cv.get("model_run_id"),
            refit_as_of=datetime.fromisoformat(cv["as_of"]) if "as_of" in cv else None,
            selections=[sc.Selection(market=r.market_type, line=r.line, selection=r.selection,
                                     prob=_p(r), status=r.status) for r in by_ms[ms]],
        ))  # fmt: skip
    run = None
    if milestones and milestones[-1].model_run_id is not None:
        run = session.get(models.ModelRun, milestones[-1].model_run_id)
    if run is not None and run.component == c2fl.COMPONENT:  # D170: served on the full model
        return _full_view(session, ctx, m, header, now, bundle, milestones, run)
    runs, _ = cs.latest(session, now, fam)
    serving = runs.get(bundle)
    fresh = v._freshness(bundle, run or serving, now)
    fit = _fit(ctx, run or serving, _FITS)
    matrix, coh, reason = None, None, None
    half_coh: sc.Coherence | None = None
    if run is not None and fit is not None:
        last = milestones[-1]
        last_pr = session.get(models.ProjectionRun, last.projection_run_id)
        last_cv = (last_pr.component_versions or {}).get(bundle, {}) if last_pr is not None else {}
        cfg = c2_live.scoring_config()
        goals = (
            max(cfg.max_goals, conf.max_goals(bundle))
            if hasattr(conf, "max_goals")
            else cfg.max_goals
        )  # the bundle's served matrix size (wave B's and D119's 30 goals)
        mat, tail = fit.matrix(m.home_id, m.away_id, m.league_id, goals)
        mixed = last_cv.get(cs.BLEND_KEY, {}).get(str(m.league_id))
        if mixed is not None:  # D158 part 2: the blended matrix the run served
            from adatta.model import blend

            brow = session.get(models.ModelRun, int(mixed["blend_run_id"]))
            if brow is not None and brow.trace_path:
                base = blend.decode(ctx.store.get(brow.trace_path)).get(m.league_id)
                if base is not None:
                    mat, tail = fit.matrix(m.home_id, m.away_id, m.league_id, base.shape[0] - 1)
                    mat, goals = blend.mix(mat, base, float(mixed["w"])), base.shape[0] - 1
        served = {(s.market, s.line, s.selection): s.prob.p for s in last.selections}
        again = {k: float(x[0]) for k, x in serve.market_draws(mat[None]).items()}
        again.update(derived.probs(mat))  # D81's derived markets are served rows too
        share = last_cv.get(complete.SHARES_KEY, {}).get(str(m.league_id))
        halves = {k: p for k, p in served.items() if k[0] in market_status.HALF}
        if share is not None:  # D158: the half markets, at the share the run used
            half = complete.half(mat[None], (float(share[0]), float(share[1])))
            hdiff = max((abs(float(half[k][0]) - p) for k, p in halves.items()), default=0.0)
            half_coh = sc.Coherence(milestone=last.milestone, coherent=hdiff <= v.COHERENCE_TOL,
                                    max_abs_diff=hdiff) if halves else None  # fmt: skip
        diff = max(abs(again[k] - p) for k, p in served.items() if k not in halves)
        coh = sc.Coherence(milestone=last.milestone, coherent=diff <= v.COHERENCE_TOL,
                           max_abs_diff=diff)  # fmt: skip
        k = v.SHOWN_GOALS + 1
        cells = [[sc.Prob(p=float(mat[i, j]), point=True) for j in range(k)] for i in range(k)]
        matrix = sc.ScoreMatrix(max_shown=v.SHOWN_GOALS, cells=cells,
                                rest=sc.Prob(p=float(1.0 - mat[:k, :k].sum()), point=True),
                                tail_mass=tail, max_goals=goals)  # fmt: skip
    else:
        raw = cs._rows(session, [m.league_id], [models.Match.match_id == m.match_id])
        scoped = cs.scope(session, raw, conf).get(m.match_id)
        reason = (scoped.reason if scoped is not None and scoped.reason else
                  cs.NOT_SERVED if champ is None else
                  cs.NO_REFIT if serving is None else
                  NOT_YET)  # fmt: skip
    warmup = harness.load_config().min_warmup_matches
    return sc.MatchView(
        generated_at=now, header=header, freshness=fresh,
        confidence=confidence(m, run or serving, fit, fresh, champ, warmup, now,
                              v._capabilities(session, {m.season_id})[m.season_id],
                              fam.label, fam.name, _retested(ctx).get(m.league_id)),
        milestones=milestones, matrix=matrix if coh is None or coh.coherent else None,
        decomposition=[], coherence=coh, no_projection_reason=reason, squad=None,
        unavailable=([RANGES, *UNAVAILABLE[1:]]
                     if milestones and any(x.prob.drift for x in milestones[-1].selections)
                     else UNAVAILABLE),
        half_coherence=half_coh,
        half_reason=None if half_coh is not None else HALF_REASON,
    )  # fmt: skip


def _full_view(session: Session, ctx: v.Context, m: v.MatchRow, header: sc.Header,
               now: datetime, bundle: str, milestones: list[sc.Milestone],
               run: models.ModelRun) -> sc.MatchView:  # fmt: skip
    """D170: a match whose latest forecast came from the full model's refit: the posterior-mean
    matrix of its draws, checked against the served rows."""
    refit = _refit(ctx, run)
    assert refit is not None
    cfg, spec = c2fl.setup()
    goals = bt.scoring_config(cfg, bundle).max_goals
    season = session.get(models.Season, m.season_id)
    fx = serve.Fixture(m.match_id, v._utc(m.kickoff), m.league_id, m.home_id, m.away_id,
                       season.year if season is not None else None)  # fmt: skip
    walk = hz.Walk(spec.seed, spec.structure) if spec.widen else None
    draws, lam, mu_ = serve.fixture_scored(refit.draws, refit.fd, [fx], goals, walk)[0]
    mat = draws.mean(axis=0)
    last = milestones[-1]
    served = {(s_.market, s_.line, s_.selection): s_.prob.p for s_ in last.selections}
    again = {k: float(x.mean()) for k, x in serve.market_draws(draws).items()}
    again.update({k: float(p) for k, p in derived.probs(mat).items()})
    pr = session.get(models.ProjectionRun, last.projection_run_id)
    share = ((pr.component_versions or {}).get(bundle, {}).get(complete.SHARES_KEY, {})
             .get(str(m.league_id)) if pr is not None else None)  # fmt: skip
    halves = {k: p for k, p in served.items() if k[0] in market_status.HALF}
    half_coh: sc.Coherence | None = None
    if share is not None and halves:
        half = complete.half(draws, (float(share[0]), float(share[1])))
        hdiff = max(abs(float(half[k].mean()) - p) for k, p in halves.items())
        half_coh = sc.Coherence(milestone=last.milestone, coherent=hdiff <= v.COHERENCE_TOL,
                                max_abs_diff=hdiff)  # fmt: skip
    diff = max((abs(again[k] - p) for k, p in served.items() if k not in halves and k in again),
               default=0.0)  # fmt: skip
    coh = sc.Coherence(milestone=last.milestone, coherent=diff <= v.COHERENCE_TOL,
                       max_abs_diff=diff)  # fmt: skip
    k = v.SHOWN_GOALS + 1
    cells = [[sc.Prob(p=float(mat[i, j]), point=True) for j in range(k)] for i in range(k)]
    matrix = sc.ScoreMatrix(max_shown=v.SHOWN_GOALS, cells=cells,
                            rest=sc.Prob(p=float(1.0 - mat[:k, :k].sum()), point=True),
                            tail_mass=c2fl.tails(lam, mu_, goals), max_goals=goals)  # fmt: skip
    fresh = v._freshness(bundle, run, now)
    warmup = harness.load_config().min_warmup_matches
    return sc.MatchView(
        generated_at=now, header=header, freshness=fresh,
        confidence=full_confidence(m, run, refit, fresh, warmup,
                                   v._capabilities(session, {m.season_id})[m.season_id]),
        milestones=milestones, matrix=matrix if coh.coherent else None,
        decomposition=[], coherence=coh, no_projection_reason=None, squad=None,
        unavailable=FULL_UNAVAILABLE, half_coherence=half_coh,
        half_reason=None if half_coh is not None else HALF_REASON,
    )  # fmt: skip
