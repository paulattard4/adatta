"""The override drawer (spec §16.4; D95, docs/DASHBOARD_TASKS.md "Override interface").

Add and revoke overrides on one upcoming C1 bundle match (league fixture or A1 cup tie),
re-simulate it at once from the refit behind its latest stored milestone, and show the
model's forecast and the overridden one side by side. The model's forecast stays the
record: the overridden one goes to `override_projection`, which no evaluation reader
(edge test, played view, bets, monitors, Discord) reads. Every add and revoke writes an
`override_event` row with who, when and why; nothing is deleted.

The writes here are the dashboard's only ones: `app.py` gives these endpoints their own
writable session, refuses them unless they come from this machine with the drawer's
header, and keeps every other endpoint on the read-only engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.api import schemas as sc
from adatta.api import views
from adatta.db import models
from adatta.sim import half_serve as hsv
from adatta.sim import overrides as ov
from adatta.sim import serve

COHERENCE_TOL = views.COHERENCE_TOL
NOT_C1 = ov.NOT_C1
LOCKED = "Overrides lock at kickoff: this match has started."
HALF_NOTE = "Half-time markets are not re-simulated with overrides; they are the model's."


def _utc(t: datetime) -> datetime:
    return t if t.tzinfo else t.replace(tzinfo=UTC)


@dataclass
class Base:
    """The stored milestone an overridden forecast is re-simulated from."""

    m: views.MatchRow
    pr: models.ProjectionRun
    milestone: str
    run: models.ModelRun
    refit: serve.Refit
    fx: serve.Fixture
    stored: dict[ov.Key, models.MarketProjection]
    lineup: tuple[Any, Any] | None = None  # D133: a J-served milestone's lineup offsets


def match_row(session: Session, ctx: views.Context, match_id: int) -> views.MatchRow | None:
    """The match if it is a C1 bundle league fixture or one of their cups' ties."""
    rows = views._matches(session, ctx, [models.Match.match_id == match_id])
    return rows[0] if rows else None


def base(session: Session, ctx: views.Context, m: views.MatchRow) -> Base | None:
    """The latest stored milestone and the refit behind it, or None if not forecast."""
    by_ms = views._projections(session, [m.match_id]).get(m.match_id)
    if not by_ms:
        return None
    ms = views._latest_milestone(by_ms)
    rows = by_ms[ms]
    pr = session.get(models.ProjectionRun, rows[0].projection_run_id)
    bundle = ctx.league_bundle[m.league_id]
    cv = (pr.component_versions or {}).get(bundle, {}) if pr is not None else {}
    run = session.get(models.ModelRun, cv["model_run_id"]) if "model_run_id" in cv else None
    if pr is None or run is None:
        return None
    league, swapped = m.league_id, False
    if m.tier == "cup":  # scored as the home side's league fixture (Stage A), as served
        tie = serve.cup_ties(session, ctx.cups, ctx.bundles, match_ids=[m.match_id])
        if not tie or tie[0].fixture is None:
            return None
        league, swapped = tie[0].fixture.league_id, tie[0].fixture.swapped
    fx = serve.Fixture(m.match_id, views._kickoff_then(session, m, _utc(pr.generated_at)),
                       league, m.home_id, m.away_id, swapped=swapped)  # fmt: skip
    stored = {(r.market_type, r.line, r.selection): r for r in rows
              if r.market_type not in hsv.MARKETS}  # fmt: skip
    refit = ctx.refit(run)
    return Base(m, pr, ms, run, refit, fx, stored,
                serve.lineup_offset(cv, m.match_id, refit.draws))  # fmt: skip


Selections = dict[ov.Key, tuple[float, float, float]]


def resimulate(b: Base, a: ov.Active, max_goals: int
               ) -> tuple[Selections, dict[str, list[float]]]:  # fmt: skip
    """The overridden selections and the override's term per side. Refused if the model's
    own forecast does not recompute from the same draws (§11.2: never show a number that
    does not reproduce)."""
    keys = list(b.stored)
    model = ov.summarise(ov.matrices(b.refit, b.fx, max_goals, b.lineup), keys)
    diff = max((abs(model[k][0] - b.stored[k].probability) for k in keys), default=0.0)
    if diff > COHERENCE_TOL:
        raise ov.Refused(
            f"The model's forecast does not recompute from its refit "
            f"(max difference {diff:.2g}), so no overridden forecast is made."
        )
    off = ov.offsets(a, b.fx, ov.home_advantage(b.refit.draws, b.refit.fd, b.fx))
    both = off if b.lineup is None else (off[0] + b.lineup[0], off[1] + b.lineup[1])
    out = ov.summarise(ov.matrices(b.refit, b.fx, max_goals, both), keys)
    return out, {"home": ov.term_summary(off[0]), "away": ov.term_summary(off[1])}


def refresh(session: Session, ctx: views.Context, match_id: int, now: datetime,
            git_commit: str) -> models.OverrideProjection | None:  # fmt: skip
    """Write the overridden forecast of a match for its active set and latest milestone, if
    not written yet; None when no override is active or the match is not forecast."""
    a = ov.active(session, match_id, now)
    if not a:
        return None
    m = match_row(session, ctx, match_id)
    b = base(session, ctx, m) if m is not None else None
    if b is None:
        return None
    h = ov.set_hash(a)
    OP = models.OverrideProjection
    done = session.scalars(select(OP).where(
        OP.match_id == match_id, OP.base_projection_run_id == b.pr.projection_run_id,
        OP.milestone == b.milestone, OP.override_set_hash == h)).first()  # fmt: skip
    if done is not None:
        return done
    sels, terms = resimulate(b, a, ctx.max_goals)
    row = OP(match_id=match_id, base_projection_run_id=b.pr.projection_run_id,
             milestone=b.milestone, model_run_id=b.run.model_run_id, override_set_hash=h,
             override_ids=a.ids, generated_at=now, git_commit=git_commit, terms=terms,
             markets=[[k[0], k[1], k[2], *v] for k, v in sels.items()])  # fmt: skip
    session.add(row)
    session.flush()
    return row


def refresh_all(session: Session, ctx: views.Context, now: datetime, git_commit: str
                ) -> tuple[int, list[str]]:  # fmt: skip
    """The capture tick's step: carry the active overrides of every upcoming match onto its
    latest milestone. Touches override_projection only when an override is active."""
    written, problems = 0, []
    ids: set[int] = set()
    for T in (models.OverrideParametric, models.OverrideStructural):
        ids |= set(session.scalars(select(T.match_id).where(T.revoked_at.is_(None))).all())
    if not ids:
        return 0, []
    M = models.Match
    upcoming = session.scalars(select(M.match_id).where(M.match_id.in_(ids),
                                                        M.kickoff_time > now)).all()  # fmt: skip
    OP = models.OverrideProjection
    for mid in sorted(upcoming):
        before = session.scalars(select(OP.override_projection_id)
                                 .where(OP.match_id == mid)).all()  # fmt: skip
        try:
            row = refresh(session, ctx, mid, now, git_commit)
        except ov.Refused as e:
            problems.append(f"override: match {mid}: {e}")
            continue
        if row is not None and row.override_projection_id not in before:
            written += 1
    return written, problems


# --------------------------------------------------------------------------- writes


def _writable(session: Session, ctx: views.Context, match_id: int, now: datetime
              ) -> views.MatchRow:  # fmt: skip
    m = match_row(session, ctx, match_id)
    if m is None:
        raise ov.Refused(NOT_C1)
    if now >= m.kickoff:
        raise ov.Refused(LOCKED)
    if base(session, ctx, m) is None:
        raise ov.Refused("This match has no served forecast to override yet.")
    return m


def add(session: Session, ctx: views.Context, match_id: int, body: sc.OverrideIn,
        now: datetime, who: str, git_commit: str) -> int:  # fmt: skip
    """Validate, store, log and re-simulate. Raises `ov.Refused` with the reason."""
    m = _writable(session, ctx, match_id, now)
    if body.kind == ov.PARAMETRIC:
        if body.entity_id is None or body.attribute is None or body.mode is None or \
                isinstance(body.value, bool):  # fmt: skip
            raise ov.Refused("A scale factor needs a team, an attribute, a mode and a number.")
        ov.check_parametric(body.entity_type, body.entity_id, body.attribute, body.mode,
                            float(body.value), (m.home_id, m.away_id))  # fmt: skip
        o: Any = models.OverrideParametric(
            match_id=match_id, entity_type=body.entity_type, entity_id=body.entity_id,
            attribute=body.attribute, mode=body.mode, value=float(body.value),
            applied_at=now, applied_by=who, note=body.why)  # fmt: skip
    else:
        if body.field is None:
            raise ov.Refused("A structural override needs a field.")
        ov.check_structural(body.entity_type, body.field, body.value)
        o = models.OverrideStructural(
            match_id=match_id, entity_type=body.entity_type, entity_id=body.entity_id,
            field=body.field, value=body.value, applied_at=now, applied_by=who, why=body.why,
        )  # fmt: skip
    session.add(o)
    session.flush()
    session.add(models.OverrideEvent(match_id=match_id, kind=body.kind,
                                     override_id=o.override_id, action="add", at=now, who=who,
                                     why=body.why))  # fmt: skip
    refresh(session, ctx, match_id, now, git_commit)
    return int(o.override_id)


def revoke(session: Session, ctx: views.Context, match_id: int, kind: str, override_id: int,
           why: str, now: datetime, who: str, git_commit: str) -> None:  # fmt: skip
    _writable(session, ctx, match_id, now)
    T: Any = models.OverrideParametric if kind == ov.PARAMETRIC else models.OverrideStructural
    o = session.get(T, override_id)
    if o is None or o.match_id != match_id:
        raise KeyError(override_id)
    if o.revoked_at is not None:
        raise ov.Refused("This override is already revoked.")
    o.revoked_at = now
    session.add(models.OverrideEvent(match_id=match_id, kind=kind, override_id=override_id,
                                     action="revoke", at=now, who=who, why=why))  # fmt: skip
    session.flush()
    refresh(session, ctx, match_id, now, git_commit)


# --------------------------------------------------------------------------- the panel


def describe(o: Any, names: dict[int, str]) -> str:
    if isinstance(o, models.OverrideParametric):
        team = names.get(o.entity_id, str(o.entity_id))
        what = {ov.ATTACK: f"{team} goals scored", ov.DEFENCE: f"{team} goals conceded",
                ov.TOTAL: "Total goals (both sides)"}.get(o.attribute, o.attribute)  # fmt: skip
        val = f"×{o.value:g}" if o.mode == ov.MULTIPLICATIVE else f"{o.value:+g} on log λ"
        return f"{what} {val}"
    if (o.entity_type, o.field) == ov.NEUTRAL:
        return "Neutral venue: no home advantage" if o.value is True else "Venue: not neutral"
    return f"{o.entity_type}.{o.field} = {o.value}"


def _items(session: Session, match_id: int, names: dict[int, str]) -> list[sc.OverrideItem]:
    E = models.OverrideEvent
    events = session.scalars(select(E).where(E.match_id == match_id)).all()
    rev = {(e.kind, e.override_id): e for e in events if e.action == "revoke"}
    out = []
    tables: list[tuple[str, Any]] = [(ov.PARAMETRIC, models.OverrideParametric),
                                     (ov.STRUCTURAL, models.OverrideStructural)]  # fmt: skip
    for kind, T in tables:
        for o in session.scalars(select(T).where(T.match_id == match_id)).all():
            r = rev.get((kind, o.override_id))
            out.append(sc.OverrideItem(
                kind=kind, override_id=o.override_id, text=describe(o, names),
                applied_at=_utc(o.applied_at), applied_by=o.applied_by,
                why=o.note if kind == ov.PARAMETRIC else o.why,
                revoked_at=_utc(o.revoked_at) if o.revoked_at else None,
                revoked_by=r.who if r else None, revoke_why=r.why if r else None,
            ))  # fmt: skip
    return sorted(out, key=lambda x: x.applied_at, reverse=True)


def _prob(p: float, lo: float | None, hi: float | None) -> sc.Prob:
    return sc.Prob(p=p, lo=lo, hi=hi)


def panel(session: Session, ctx: views.Context, match_id: int, now: datetime
          ) -> sc.OverridePanel:  # fmt: skip
    """The drawer: what can be overridden, what is in force, the log, and the model's
    forecast beside the overridden one."""
    m = match_row(session, ctx, match_id)
    out = sc.OverridePanel(
        match_id=match_id, available=False, attributes=[
            sc.OverrideOption(key=k, label=k.replace("_", " "), help=v)
            for k, v in ov.ATTRIBUTES.items()],
        fields=[sc.OverrideOption(key=f"{e}.{f}", label="neutral venue", help=v)
                for (e, f), v in ov.FIELDS.items()],
        factor_min=ov.FACTOR_MIN, factor_max=ov.FACTOR_MAX, additive_max=ov.ADDITIVE_MAX,
        not_available=[sc.Unavailable(panel=p, reason=r) for p, r in ov.NOT_AVAILABLE],
    )  # fmt: skip
    if m is None:
        out.reason = NOT_C1
        return out
    out.home, out.away, out.home_id, out.away_id = m.home, m.away, m.home_id, m.away_id
    names = {m.home_id: m.home, m.away_id: m.away}
    out.log = _items(session, match_id, names)
    out.active = [x for x in out.log if x.revoked_at is None]
    b = base(session, ctx, m)
    out.locked = now >= m.kickoff
    if b is None:
        out.reason = "This match has no served forecast to override yet."
        return out
    out.available = not out.locked
    out.reason = LOCKED if out.locked else None
    out.milestone, out.model_run_id = b.milestone, b.run.model_run_id
    out.base_generated_at = _utc(b.pr.generated_at)
    # the overridden forecast in force: the latest one written by now for the set active now
    # (after kickoff: the last one written before it)
    at = min(now, m.kickoff)
    a = ov.active(session, match_id, at)
    if not a:
        return out
    OP = models.OverrideProjection
    row = session.scalars(select(OP).where(OP.match_id == match_id,
                                           OP.override_set_hash == ov.set_hash(a),
                                           OP.generated_at <= at)
                          .order_by(OP.override_projection_id.desc()).limit(1)).first()  # fmt: skip
    if row is None:
        out.note = "The overridden forecast is written at the next capture tick."
        return out
    out.set_hash, out.generated_at = row.override_set_hash, _utc(row.generated_at)
    out.overridden_milestone = row.milestone
    out.terms = [sc.Term(term=f"Override ({side})", mean=v[0], lo=v[1], hi=v[2])
                 for side, v in row.terms.items()]  # fmt: skip
    base_rows = b.stored if row.base_projection_run_id == b.pr.projection_run_id \
        and row.milestone == b.milestone else {}  # fmt: skip
    if not base_rows:  # a newer milestone landed since: compare with the one it was made from
        MP = models.MarketProjection
        base_rows = {(r.market_type, r.line, r.selection): r for r in session.scalars(
            select(MP).where(MP.match_id == match_id, MP.milestone == row.milestone,
                             MP.projection_run_id == row.base_projection_run_id))}  # fmt: skip
    for market, line, sel, p, lo, hi in row.markets:
        r = base_rows.get((market, line, sel))
        if r is None:
            continue
        out.compare.append(sc.OverrideCompare(
            market=market, line=line, selection=sel,
            model=_prob(r.probability, r.interval_lo, r.interval_hi),
            overridden=_prob(p, lo, hi)))  # fmt: skip
    out.note = HALF_NOTE
    return out
