"""C2 step 3 (D54): milestone projections of the eight C2 top flights from Phase 1a.

The baseline model (`adatta.model.c2_live`), served where the full model was not proven
(principle 8). A deterministic point fit, so every row has a probability and no interval
(D54 choice 1a), and only the 90-minute markets (choice 2a). Only a top flight recorded as
champion (`phase1a_c2_<league>`, acceptance (g)) is projected. Milestones, their windows and
the D41 refit milestone are those of `adatta.sim.serve`, which this module never changes.

Fixtures in scope are the C2 round classes (`config/c2_bundles.yml`): regular-season rounds,
and post-split phases between two sides of that league-season's regular season (D52 1a); a
phase pairing of fewer than three sides is a play-off tie, not forecast.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.normalize import SOURCE_ID
from adatta.adapters.storage import RawStore, try_get
from adatta.db import models
from adatta.eval import c2
from adatta.model import blend, c2_live, ranges_live
from adatta.sim import complete, derived, market_status, serve

LABEL = ("Baseline model (Phase 1a, results-only Dixon-Coles). The full model was not "
         "proven better in this league (C2 holdout, 2026-11-26), so the simpler one is "
         "served. A point forecast: no interval.")  # fmt: skip
BLEND_KEY = "blend"  # D158 part 2: a bundle's blended leagues in component_versions
RETEST_KEY = "retest"  # D169: a bundle's leagues served alone after passing the fresh window
NO_REFIT = "No passing baseline refit for this league yet."
NOT_SERVED = "This league is not served yet."


@dataclass(frozen=True)
class Scoped:
    fixture: serve.Fixture | None
    reason: str | None  # why it is not forecast (fixture None)


@dataclass(frozen=True)
class Family:
    """A group of leagues served on the baseline model (Phase 1a point fits): C2 (D54) and
    Phase 6 wave A (D103). Each has its scope config, its live refits (component and model
    name), its champions, its markets and its label."""

    name: str
    component: str
    model: str
    config: Any  # () -> a C2Config (or subclass) with bundles and round classes
    champions: Any  # (session) -> {league: champion model_run}
    markets: Any  # (fit, fixture, max_goals) -> (probs, tail)
    label: str
    targets: Any  # (conf, bundle) -> the bundle's served leagues

    def served(self, session: Session) -> tuple[Any, dict[int, str], dict[int, Any]]:
        """(config, champion league -> bundle, champion rows). Champions only: the tests that
        take their scope from here (D153, D154, D157 and the rest) keep it."""
        conf = self.config()
        champs = self.champions(session)
        bundle_of = {lg: b for b in conf.bundles for lg in self.targets(conf, b)
                     if lg in champs}  # fmt: skip
        return conf, bundle_of, champs

    def projected(self, session: Session) -> tuple[Any, dict[int, str], dict[int, Any]]:
        """`served` with the leagues served blended (D158 part 2): (config, league -> bundle,
        league -> its champion or provisional row). Serving and the pages read this."""
        conf, bundle_of, champs = self.served(session)
        rows = dict(champs)
        for lg, row in self.blended(session).items():
            if lg not in bundle_of:
                bundle_of[lg] = row.manifest["bundle"]
                rows[lg] = row
        return conf, bundle_of, rows

    def blended(self, session: Session) -> dict[int, models.ModelRun]:
        """League -> its `provisional` row (D158 part 2: failed its holdout, served as
        w x model + (1 - w) x base matrix, `adatta.model.blend`)."""
        from adatta.model import blend

        fam = blend.families().get(self.name)
        return {} if fam is None else blend.provisional(session, fam, live=True)


def _rows(session: Session, leagues: list[int], where: list[Any]) -> list[Any]:
    M, S, C = models.Match, models.Season, models.Competition
    return list(session.execute(
        select(M.match_id, M.kickoff_time, C.source_ref, M.home_team_id, M.away_team_id,
               M.status, M.round, S.year, M.season_id)
        .join(S, S.season_id == M.season_id)
        .join(C, C.competition_id == S.competition_id)
        .where(C.source_id == SOURCE_ID, C.source_ref.in_([str(x) for x in leagues]), *where)
        .order_by(M.kickoff_time, M.match_id)
    ).all())  # fmt: skip


def scope(session: Session, rows: list[Any], conf: c2.C2Config) -> dict[int, Scoped]:
    """Per match: its fixture if it is a league match in C2 scope, else why not."""
    out: dict[int, Scoped] = {}
    seasons = {int(r[8]) for r in rows}
    if not seasons:
        return out
    M = models.Match
    every = session.execute(
        select(M.season_id, M.home_team_id, M.away_team_id, M.round).where(
            M.season_id.in_(seasons))
    ).all()  # fmt: skip
    league_of = {int(r[8]): int(r[2]) for r in rows}
    members: dict[int, set[int]] = {}
    phase_pairs: dict[tuple[int, str], list[tuple[int, int]]] = {}
    for sid, h, a, rnd in every:
        fam = c2.family(rnd or "")
        klass = conf.rounds.get(league_of[sid], {}).get(fam)
        if klass == "regular":
            members.setdefault(sid, set()).update((h, a))
        elif klass == "phase":
            phase_pairs.setdefault((sid, fam), []).append((h, a))
    for mid, kick, lg, h, a, status, rnd, year, sid in rows:
        if status in serve.NO_MATCH:
            continue
        fam = c2.family(rnd or "")
        klass = conf.rounds.get(int(lg), {}).get(fam)
        fx = serve.Fixture(mid, serve._utc(kick), int(lg), h, a, year)
        if klass == "regular":
            out[mid] = Scoped(fx, None)
        elif klass == "phase":
            inside = members.get(sid, set())
            inner = [(x, y) for x, y in phase_pairs.get((sid, fam), [])
                     if x in inside and y in inside]  # fmt: skip
            comp = next((g for g in c2._components(inner) if h in g), set())
            if h not in inside or a not in inside:
                out[mid] = Scoped(None, "A play-off against a side from another league.")
            elif len(comp) < c2.MIN_GROUP:
                out[mid] = Scoped(None, "A play-off tie, not a league match.")
            else:
                out[mid] = Scoped(fx, None)
        elif klass == "excluded":
            inside = members.get(sid, set())
            if inside and (h not in inside or a not in inside):  # promotion / relegation
                out[mid] = Scoped(None, "A play-off against a side from another league.")
            else:
                out[mid] = Scoped(None, "Not a league match.")
        else:
            out[mid] = Scoped(None, f"Round {fam!r} is not classed for this league.")
    return out


def upcoming(session: Session, leagues: list[int], now: datetime, conf: c2.C2Config
             ) -> tuple[list[serve.Fixture], list[str]]:  # fmt: skip
    """League fixtures of `leagues` kicking off within serve.HORIZON, and problems (an
    unclassed round label)."""
    M = models.Match
    rows = _rows(session, leagues, [M.kickoff_time > now, M.kickoff_time <= now + serve.HORIZON])
    sc = scope(session, rows, conf)
    fixtures = [s.fixture for s in sc.values() if s.fixture is not None]
    problems = sorted({f"c2 serving: {s.reason}" for s in sc.values()
                       if s.reason and "not classed" in s.reason})  # fmt: skip
    return sorted(fixtures, key=lambda f: (f.kickoff, f.match_id)), problems


def latest(session: Session, now: datetime, family: Family | None = None,
           ) -> tuple[dict[str, models.ModelRun], list[str]]:  # fmt: skip
    """The latest passing live refit per bundle of a family (C2 by default) with as_of <= now,
    and problems (as `serve.latest_refits`)."""
    fam = family or C2
    MR = models.ModelRun
    rows = session.scalars(
        select(MR).where(MR.component == fam.component, MR.window == c2_live.WINDOW,
                         MR.model_name == fam.model, MR.as_of <= now)
        .order_by(MR.as_of, MR.model_run_id)
    ).all()  # fmt: skip
    newest: dict[str, models.ModelRun] = {}
    passing: dict[str, models.ModelRun] = {}
    for r in rows:
        newest[r.manifest["bundle"]] = r
        if r.status == "ok":
            passing[r.manifest["bundle"]] = r
    problems = [f"{fam.name} serving {b}: refit as of {r.as_of:%Y-%m-%d} {r.status}"
                for b, r in sorted(newest.items()) if r.status != "ok"]  # fmt: skip
    for b, r in sorted(passing.items()):
        as_of = serve._utc(r.as_of) if r.as_of else now
        if now - as_of > serve.STALE_AFTER:
            problems.append(f"{fam.name} serving {b}: latest passing refit is as of "
                            f"{as_of:%Y-%m-%d}, "
                            f"older than {serve.STALE_AFTER.days} days")  # fmt: skip
    return passing, problems


def markets(fit: c2_live.Fit, f: serve.Fixture, max_goals: int
            ) -> tuple[dict[tuple[str, float | None, str], float], float]:  # fmt: skip
    """Every 90' selection of one fixture (`serve.market_draws` on the one matrix), and the
    matrix's tail mass beyond max_goals a side."""
    m, tail = fit.matrix(f.home, f.away, f.league_id, max_goals)
    out = {k: float(v[0]) for k, v in serve.market_draws(m[None]).items()}
    out.update(derived.point(m, derived.served("c2")))  # D81: the markets that passed on C2
    return out, tail


@dataclass
class Report:
    written: dict[str, int] = field(default_factory=dict)
    no_refit: int = 0
    problems: list[str] = field(default_factory=list)
    projection_run_id: int | None = None


def run_projection(session: Session, store: RawStore, manifest: dict[str, Any],
                   now: datetime | None = None, conf: c2.C2Config | None = None,
                   loader: Any = c2_live.load, family: Family | None = None) -> Report:  # fmt: skip
    """Write the due milestone projections of every upcoming fixture of a family's champion
    leagues (C2 by default). Idempotent, as `serve.run_projection`."""
    fam = family or C2
    now = now or datetime.now(UTC)
    cfg = c2_live.scoring_config()
    report = Report()
    fconf, bundle_of, _ = fam.projected(session)
    conf = conf or fconf
    if fam.name == C2.name:  # D170: a top flight on the full model leaves the baseline path
        from adatta.sim import c2_full_serve

        for lg in c2_full_serve.active(session, store, now):
            bundle_of.pop(lg, None)
    if not bundle_of:
        return report
    fixtures, report.problems = upcoming(session, sorted(bundle_of), now, conf)
    done = serve._done(session, [f.match_id for f in fixtures])
    due = {f.match_id: serve.due_milestones(f.kickoff, now, done[f.match_id]) for f in fixtures}
    runs, problems = latest(session, now, fam)
    report.problems += problems
    stale = [f for f in fixtures if not due[f.match_id] and done[f.match_id]
             and bundle_of[f.league_id] in runs]  # fmt: skip
    used = serve._refits_used(session, [f.match_id for f in stale],
                              {f.match_id: bundle_of[f.league_id] for f in stale})  # fmt: skip
    for f in stale:  # D41: a newer passing refit gives a fresh forecast
        run = runs[bundle_of[f.league_id]]
        if run.as_of is None or f.match_id not in used:
            continue
        label = serve.refit_label(run.as_of)
        if serve._utc(run.as_of) > used[f.match_id] and label not in done[f.match_id]:
            due[f.match_id] = [label]
    fixtures = [f for f in fixtures if due[f.match_id]]
    fits: dict[str, tuple[models.ModelRun, c2_live.Fit]] = {}
    results: dict[int, dict[tuple[str, float | None, str], float]] = {}
    shares, pooled = complete.shares(session, sorted(bundle_of), now)  # D158: half-time shares
    prov = fam.blended(session)  # D158 part 2: failed leagues, blended with base rates
    passed = _retested(store) if prov else {}  # D169: a passed one is served on Phase 1a alone
    blends = blend.latest(session, now) if prov else {}
    bases: dict[int, dict[int, Any]] = {}
    used_blend: dict[str, dict[str, Any]] = {}
    used_retest: dict[str, dict[str, Any]] = {}
    shown = ranges_live.verdict(store) is not None  # D157 served: drift ranges on 1X2
    drifts: dict[int, tuple[ranges_live.Stored, Any] | None] = {}
    spans: dict[int, tuple[Any, Any]] = {}
    used_ranges: set[str] = set()
    for f in fixtures:
        b = bundle_of[f.league_id]
        if b not in runs:
            report.no_refit += 1
            continue
        if b not in fits:
            fit = loader(store, runs[b])
            if fit.as_of > now:
                raise ValueError(f"refit {runs[b].model_run_id} is from the future")
            fits[b] = (runs[b], fit)
        if f.league_id in prov and f.league_id in passed:
            used_retest.setdefault(b, {})[str(f.league_id)] = {
                "decision": "D169", **passed[f.league_id],
                "provisional_id": prov[f.league_id].model_run_id}  # fmt: skip
        elif f.league_id in prov:  # every market from P = w x M + (1 - w) x B
            brow = blends.get(runs[b].model_run_id)
            if brow is None:
                report.no_refit += 1
                continue
            if brow.model_run_id not in bases:
                bases[brow.model_run_id] = blend.decode(store.get(str(brow.trace_path)))
            base = bases[brow.model_run_id].get(f.league_id)
            if base is None:
                report.no_refit += 1
                continue
            m, tail = fits[b][1].matrix(f.home, f.away, f.league_id, int(brow.manifest["goals"]))
            if tail >= c2_live.TAIL_MAX:
                report.problems.append(f"{fam.name} serving: match {f.match_id} tail {tail:.1e} "
                                       "beyond its matrix")  # fmt: skip
                continue
            w = float(prov[f.league_id].manifest["w"])
            results[f.match_id] = complete.point(blend.mix(m, base, w),
                                                 shares.get(f.league_id, pooled))  # fmt: skip
            used_blend.setdefault(b, {})[str(f.league_id)] = {
                "w": w, "blend_run_id": brow.model_run_id,
                "provisional_id": prov[f.league_id].model_run_id}  # fmt: skip
            continue
        probs, tail = fam.markets(fits[b][1], f, cfg.max_goals)
        if tail >= c2_live.TAIL_MAX:  # acceptance (c): never served past the truncation limit
            report.problems.append(f"{fam.name} serving: match {f.match_id} tail {tail:.1e} beyond "
                                   f"{cfg.max_goals} goals")  # fmt: skip
            continue
        # D158: every market of the matrix the match page recomputes (the bundle's size), the
        # family's own values kept where it has them
        goals = cfg.max_goals
        if hasattr(conf, "max_goals"):
            goals = max(goals, conf.max_goals(b))
        m, _ = fits[b][1].matrix(f.home, f.away, f.league_id, goals)
        results[f.match_id] = {**complete.point(m, shares.get(f.league_id, pooled)), **probs}
        if shown:
            rid = runs[b].model_run_id
            if rid not in drifts:
                raw = try_get(store, ranges_live.key(rid))
                got = ranges_live.Stored.decode(raw) if raw is not None else None
                drifts[rid] = (got, got.spread(fits[b][1])) if got is not None else None
            dr = drifts[rid]
            if dr is not None and f.league_id in dr[0].leagues:
                point = [results[f.match_id][("1X2", None, k)] for k in serve.RESULTS]
                span = ranges_live.interval(dr[0], dr[1], fits[b][1], f.home, f.away,
                                            f.league_id, f.kickoff, point, goals)  # fmt: skip
                if span is not None:
                    spans[f.match_id] = span
                    used_ranges.add(b)
    if not results:
        return report
    pr = models.ProjectionRun(
        generated_at=now, as_of=now, git_commit=manifest["git_commit"],
        lockfile_hash=manifest["lockfile_hash"],
        config_hash=",".join(sorted({r.config_hash for r, _ in fits.values()})),
        component_versions={b: {"model_run_id": r.model_run_id, "model": fam.model,
                                "as_of": fit.as_of.isoformat(), "baseline": True,
                                "markets": "all (D158)",
                                complete.SHARES_KEY: {str(lg): list(shares.get(lg, pooled))
                                                      for lg, bb in bundle_of.items() if bb == b},
                                **({BLEND_KEY: used_blend[b]} if b in used_blend else {}),
                                **({RETEST_KEY: used_retest[b]} if b in used_retest else {}),
                                **({ranges_live.KEY: {
                                    "decision": "D157", "label": ranges_live.LABEL,
                                    "draws": ranges_live.key(r.model_run_id)}}
                                   if b in used_ranges else {})}
                            for b, (r, fit) in sorted(fits.items())},
        training_snapshot_hash=hashlib.sha256(
            "".join(f"{b}:{fit.training_hash}" for b, (_, fit) in sorted(fits.items())).encode()
        ).hexdigest(),
        source_snapshot_ids={}, override_set_hash=serve.NO_OVERRIDES, seed=c2_live.SEED,
    )  # fmt: skip
    session.add(pr)
    session.flush()
    rows = []
    for f in fixtures:
        if f.match_id not in results:
            continue
        for ms in due[f.match_id]:
            report.written[ms] = report.written.get(ms, 0) + 1
            span = spans.get(f.match_id)
            for (market, line, sel), p in results[f.match_id].items():
                lo = hi = kind = None
                if span is not None and market == "1X2":
                    i = serve.RESULTS.index(sel)
                    lo, hi, kind = float(span[0][i]), float(span[1][i]), ranges_live.KIND
                rows.append(models.MarketProjection(
                    projection_run_id=pr.projection_run_id, match_id=f.match_id, milestone=ms,
                    market_type=market, line=line, selection=sel, probability=p,
                    interval_lo=lo, interval_hi=hi, interval_kind=kind,
                    status=(market_status.retested(market, line, passed[f.league_id])
                            if f.league_id in prov and f.league_id in passed else
                            market_status.FAILED if f.league_id in prov else
                            market_status.family(fam.name, f.league_id, market, line)),
                ))  # fmt: skip
    session.add_all(rows)
    session.flush()
    report.projection_run_id = pr.projection_run_id
    return report


def _retested(store: RawStore) -> dict[int, dict[str, Any]]:
    """D169's passed leagues (`adatta.eval.fresh_retest.checked`), read from the store."""
    from adatta.eval import fresh_retest

    return fresh_retest.checked(store)


def sums_to_one(probs: dict[tuple[str, float | None, str], float]) -> float:
    """Largest |1 - sum| over the served markets of one fixture ((d)); double chance's three
    overlapping selections sum to 2."""
    groups: dict[tuple[str, float | None], float] = {}
    for (market, line, _), p in probs.items():
        groups[(market, line)] = groups.get((market, line), 0.0) + p
    return max(abs((2.0 if k[0] == "DC" else 1.0) - s) for k, s in groups.items())


def _top(conf: Any, bundle: str) -> list[int]:
    return list(conf.bundles[bundle][:1])


def _p6a_family() -> Family:
    from adatta.eval import p6a
    from adatta.model import p6a_live
    from adatta.sim import p6a_serve

    return Family(name="p6a", component=p6a_live.COMPONENT, model=p6a_live.MODEL,
                  config=p6a.load_config, champions=p6a_live.champions,
                  markets=p6a_serve.markets, label=p6a_serve.LABEL,
                  targets=lambda conf, b: conf.targets_of(b))  # fmt: skip


def _p6b_family() -> Family:
    from adatta.eval import p6b
    from adatta.model import p6b_live
    from adatta.sim import p6b_serve

    return Family(name="p6b", component=p6b_live.COMPONENT, model=p6b_live.MODEL,
                  config=p6b.load_config, champions=p6b_live.champions,
                  markets=p6b_serve.markets, label=p6b_serve.LABEL,
                  targets=lambda conf, b: conf.targets_of(b))  # fmt: skip


def _wclub_family() -> Family:
    from adatta.eval import wclub
    from adatta.model import wclub_live
    from adatta.sim import wclub_serve

    return Family(name="wclub", component=wclub_live.COMPONENT, model=wclub_live.MODEL,
                  config=wclub.load_config, champions=wclub_live.champions,
                  markets=wclub_serve.markets, label=wclub_serve.LABEL,
                  targets=lambda conf, b: conf.targets_of(b))  # fmt: skip


def _p6c_family() -> Family:
    from adatta.eval import p6c
    from adatta.model import p6c_live
    from adatta.sim import p6c_serve

    return Family(name="p6c", component=p6c_live.COMPONENT, model=p6c_live.MODEL,
                  config=p6c.load_config, champions=p6c_live.champions,
                  markets=p6c_serve.markets, label=p6c_serve.LABEL,
                  targets=lambda conf, b: conf.targets_of(b))  # fmt: skip


def _youth_family() -> Family:
    from adatta.eval import youth
    from adatta.model import youth_live
    from adatta.sim import youth_serve

    return Family(name="youth", component=youth_live.COMPONENT, model=youth_live.MODEL,
                  config=youth.load_config, champions=youth_live.champions,
                  markets=youth_serve.markets, label=youth_serve.LABEL,
                  targets=lambda conf, b: conf.targets_of(b))  # fmt: skip


def _p6d_family() -> Family:
    from adatta.eval import p6d
    from adatta.model import p6d_live
    from adatta.sim import p6d_serve

    return Family(name="p6d", component=p6d_live.COMPONENT, model=p6d_live.MODEL,
                  config=p6d.load_config, champions=p6d_live.champions,
                  markets=p6d_serve.markets, label=p6d_serve.LABEL,
                  targets=lambda conf, b: conf.targets_of(b))  # fmt: skip


def _p6e_family() -> Family:
    from adatta.eval import p6e
    from adatta.model import p6e_live
    from adatta.sim import p6e_serve

    return Family(name="p6e", component=p6e_live.COMPONENT, model=p6e_live.MODEL,
                  config=p6e.load_config, champions=p6e_live.champions,
                  markets=p6e_serve.markets, label=p6e_serve.LABEL,
                  targets=lambda conf, b: conf.targets_of(b))  # fmt: skip


def _tier2_family() -> Family:
    from adatta.model import tier2_live
    from adatta.sim import tier2_serve

    return Family(name="tier2", component=tier2_live.COMPONENT, model=tier2_live.MODEL,
                  config=tier2_live.load_config, champions=tier2_live.champions,
                  markets=tier2_serve.markets, label=tier2_serve.LABEL,
                  targets=lambda conf, b: conf.targets_of(b))  # fmt: skip


C2 = Family(name="c2", component=c2_live.COMPONENT, model=c2_live.MODEL, config=c2.load_config,
            champions=c2_live.champions, markets=markets, label=LABEL, targets=_top)  # fmt: skip


def families() -> list[Family]:
    """Every baseline family, C2 first (its behaviour unchanged), then waves A and B, then the
    women's club leagues (D119), then wave C's third tiers (D120), then the youth club leagues
    (D121), then wave D's top flights of the Americas, then its second half's (D120), then the
    second divisions (D152)."""
    return [C2, _p6a_family(), _p6b_family(), _wclub_family(), _p6c_family(), _youth_family(),
            _p6d_family(), _p6e_family(), _tier2_family()]  # fmt: skip


def family_of(session: Session, league: int) -> tuple[Family, str] | None:
    """The family and bundle serving a league, or None."""
    for fam in families():
        _, bundle_of, _ = fam.projected(session)
        if league in bundle_of:
            return fam, bundle_of[league]
    return None
