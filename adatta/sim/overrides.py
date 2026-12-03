"""Manual overrides at simulation time (spec §8.5, §16.4; D95, docs/DASHBOARD_TASKS.md
"Override interface").

Two mechanisms, kept apart as §8.5 asks:
- **parametric:** a scale factor on one side's expected goals, entering §8.1's synthesis as
  one more log-space term (`override_home`, `override_away`);
- **structural:** a replaced field. The only structural field the served model reads is
  "neutral venue", which removes the match's home-advantage draws.

Posterior draws and source data are never modified: the overridden forecast is the served
refit's draws with the override's term added through `serve.fixture_matrices(extra_offset=)`,
so with and without are always reconstructable. Nothing under adatta/model, adatta/eval or
adatta/edge imports this module (tests/test_overrides.py checks), so no fit, backtest or
evaluation can see an override.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from adatta.db import models
from adatta.sim import derived, serve

Arr = NDArray[np.float64]
Key = tuple[str, float | None, str]

PARAMETRIC = "parametric"
STRUCTURAL = "structural"
ADDITIVE, MULTIPLICATIVE = "additive", "multiplicative"

# parametric attributes on a team: what they scale (D95 choice 3 (a))
ATTACK, DEFENCE, TOTAL = "attack", "defence", "total_goals"
ATTRIBUTES = {
    ATTACK: "the goals this team scores",
    DEFENCE: "the goals this team concedes (below 1 is a better defence)",
    TOTAL: "the goals both sides score (stored against the home side)",
}
# bounds on the log-space term: additive values as given, multiplicative as log m
ADDITIVE_MAX = 0.5
FACTOR_MIN, FACTOR_MAX = 0.5, 2.0

# structural fields the served model reads (entity_type, field)
NEUTRAL = ("venue", "neutral")
FIELDS = {NEUTRAL: "the match is at a neutral venue: no home advantage"}

NO_LINEUP = ("the served model has no lineup term (the lineup offset failed on dev, D40; "
             "P3-j is a shadow)")  # fmt: skip
NO_CONTEXT = "the served model has no {} term (Phase 2 closed without a promotion, D37)"
NOT_AVAILABLE = [
    ("Player availability", NO_LINEUP),
    ("Predicted formation", NO_LINEUP),
    ("Lineup slots and roles", NO_LINEUP),
    ("Player scale factors (minutes, rates)", "the served model has no player term"),
    ("Referee", NO_CONTEXT.format("referee")),
    ("Weather", NO_CONTEXT.format("weather")),
    ("Venue details beyond neutral", NO_CONTEXT.format("venue")),
    ("Competition eligibility", NO_LINEUP),
    ("Call-up status", "national matches are not overridable yet (D95 choice 4 (a))"),
]


NOT_C1 = ("Overrides are built for the C1 bundle leagues and their cup ties (D95 choice 4 (a)); "
          "C2 and national matches come later.")  # fmt: skip


class Refused(ValueError):
    """An override that cannot be applied: the reason is shown to the operator."""


def _utc(t: datetime) -> datetime:
    return t if t.tzinfo else t.replace(tzinfo=UTC)


# --------------------------------------------------------------------------- validation


def log_term(mode: str, value: float) -> float:
    """The override's log-space term: additive values as given, multiplicative as log m."""
    return value if mode == ADDITIVE else math.log(value)


def check_parametric(entity_type: str, entity_id: int, attribute: str, mode: str, value: float,
                     sides: tuple[int, int]) -> None:  # fmt: skip
    """Refuse a parametric override the served model cannot apply (principle 8)."""
    if entity_type != "team":
        raise Refused("The served model has no player term: only team overrides apply.")
    if entity_id not in sides:
        raise Refused("The team does not play this match.")
    if attribute not in ATTRIBUTES:
        raise Refused(f"Unknown attribute {attribute!r}: one of {', '.join(ATTRIBUTES)}.")
    if attribute == TOTAL and entity_id != sides[0]:
        raise Refused("A total-goals override is stored against the home side.")
    if mode not in (ADDITIVE, MULTIPLICATIVE):
        raise Refused("Mode is additive or multiplicative.")
    if not math.isfinite(value):
        raise Refused("The value must be a number.")
    if mode == MULTIPLICATIVE and not FACTOR_MIN <= value <= FACTOR_MAX:
        raise Refused(f"A factor must be between {FACTOR_MIN} and {FACTOR_MAX}.")
    if mode == ADDITIVE and abs(value) > ADDITIVE_MAX:
        raise Refused(f"An additive term must be within ±{ADDITIVE_MAX} on log λ.")


def check_structural(entity_type: str, field: str, value: Any) -> None:
    if (entity_type, field) not in FIELDS:
        raise Refused("The served model does not read this field: see the list of fields "
                      "not available yet.")  # fmt: skip
    if (entity_type, field) == NEUTRAL and not isinstance(value, bool):
        raise Refused("Neutral venue is true or false.")


# --------------------------------------------------------------------------- the active set


@dataclass(frozen=True)
class Active:
    parametric: list[models.OverrideParametric]
    structural: list[models.OverrideStructural]

    def __bool__(self) -> bool:
        return bool(self.parametric or self.structural)

    @property
    def ids(self) -> dict[str, list[int]]:
        return {PARAMETRIC: sorted(o.override_id for o in self.parametric),
                STRUCTURAL: sorted(o.override_id for o in self.structural)}  # fmt: skip


def active(session: Session, match_id: int, at: datetime) -> Active:
    """The overrides of a match applied by `at` and not revoked by then."""
    P, S = models.OverrideParametric, models.OverrideStructural
    ps = session.scalars(select(P).where(P.match_id == match_id, P.applied_at <= at,
                                         or_(P.revoked_at.is_(None), P.revoked_at > at))
                         .order_by(P.override_id)).all()  # fmt: skip
    ss = session.scalars(select(S).where(S.match_id == match_id, S.applied_at <= at,
                                         or_(S.revoked_at.is_(None), S.revoked_at > at))
                         .order_by(S.override_id)).all()  # fmt: skip
    return Active(list(ps), list(ss))


def matches_with_active(session: Session, match_ids: list[int], at: datetime) -> set[int]:
    """Which of these matches have an override in force at `at` (the fixture list's badge)."""
    out: set[int] = set()
    if not match_ids:
        return out
    for T in (models.OverrideParametric, models.OverrideStructural):
        out |= set(session.scalars(
            select(T.match_id).where(T.match_id.in_(match_ids), T.applied_at <= at,
                                     or_(T.revoked_at.is_(None), T.revoked_at > at))
        ).all())  # fmt: skip
    return out


def set_hash(a: Active) -> str:
    """The active set's hash (§14.8 "override-set version"); `serve.NO_OVERRIDES` if empty."""
    rows: list[Any] = [
        [PARAMETRIC, o.override_id, o.entity_type, o.entity_id, o.attribute, o.mode, o.value]
        for o in a.parametric
    ] + [[STRUCTURAL, o.override_id, o.entity_type, o.entity_id, o.field, o.value]
         for o in a.structural]  # fmt: skip
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


# --------------------------------------------------------------------------- the terms


def home_advantage(draws: serve.Draws, fd: Any, fx: serve.Fixture) -> Arr:
    """Per-draw home advantage on log lambda_home, as `rates_from_draws` adds it: the
    league's plus the team's (none for a cold-start team)."""
    lg = {lid: i for i, lid in enumerate(fd.leagues)}[fx.league_id]
    tix = {int(t): i for i, t in enumerate(fd.team_ids)}
    h = np.asarray(draws["h_league"][lg], dtype=np.float64)
    t = tix.get(fx.home, -1)
    if t >= 0:
        h = h + np.asarray(draws["h_team"][t] * draws["sigma_home"], dtype=np.float64)
    return h


def offsets(a: Active, fx: serve.Fixture, h_adv: Arr) -> tuple[Arr, Arr]:
    """Per-draw terms on (log lambda_home, log lambda_away) for one fixture."""
    n = len(h_adv)
    off_h, off_a = np.zeros(n), np.zeros(n)
    for o in a.parametric:
        x = log_term(o.mode, o.value)
        home = o.entity_id == fx.home
        if o.attribute == ATTACK:
            if home:
                off_h += x
            else:
                off_a += x
        elif o.attribute == DEFENCE:  # the goals this team concedes: the opponent's rate
            if home:
                off_a += x
            else:
                off_h += x
        elif o.attribute == TOTAL:
            off_h += x
            off_a += x
        else:  # validated on entry; an unknown stored attribute is never approximated
            raise Refused(f"Unknown attribute {o.attribute!r} on override {o.override_id}.")
    for s in a.structural:
        if (s.entity_type, s.field) == NEUTRAL:
            if s.value is True:
                off_h -= h_adv
        else:
            raise Refused(f"Unknown field {s.field!r} on override {s.override_id}.")
    return off_h, off_a


def matrices(refit: serve.Refit, fx: serve.Fixture, max_goals: int,
             off: tuple[Arr, Arr] | None = None) -> Arr:  # fmt: skip
    """The fixture's (draws, n, n) score matrices from the refit's draws, with the terms."""
    extra = None if off is None else (off[0][None, :], off[1][None, :])
    return serve.fixture_matrices(refit.draws, refit.fd, [fx], max_goals,
                                  extra_offset=extra)[0]  # fmt: skip


def summarise(m: Arr, keys: list[Key]) -> dict[Key, tuple[float, float, float]]:
    """(mean, 5th, 95th percentile) of each wanted selection, as the stored rows are made."""
    every = {**serve.market_draws(m), **derived.probs(m)}
    out = {}
    for k in keys:
        p = every[k]
        lo, hi = np.quantile(p, serve.INTERVAL)
        out[k] = (float(p.mean()), float(lo), float(hi))
    return out


def term_summary(x: Arr) -> list[float]:
    lo, hi = np.quantile(x, serve.INTERVAL)
    return [float(x.mean()), float(lo), float(hi)]
