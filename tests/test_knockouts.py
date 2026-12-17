"""Knockout and tournament tracker (D94): ties grouped as the cup models group them, the state
explicit and computed from the stored scores under the round's rule, going through only where
served (the national panel is the match page's own), no B3 score for domestic cups before
the D63 window is read, and the UEFA rules readable by Stage B's loader."""

from __future__ import annotations

import ast
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

from adatta.api import knockouts as ko
from adatta.api import views
from adatta.features import cup_ties, knockout

sys.path.insert(0, str(Path(__file__).parent))
from test_national_serve import MONDAY  # noqa: E402
from test_tournament_serve import tie_world  # noqa: E402

T0 = datetime(2026, 12, 1, 20, tzinfo=UTC)
A, B = 10, 20
ONE = knockout.Rule(legs=1, extra_time=True)
REPLAY = knockout.Rule(legs=1, replay=True, extra_time=True)
PENS_ONLY = knockout.Rule(legs=1, extra_time=False)
TWO = knockout.Rule(legs=2, extra_time=True)
TWO_AWAY = knockout.Rule(legs=2, extra_time=True, away_goals=knockout.AFTER_90)
TWO_AWAY_ET = knockout.Rule(legs=2, extra_time=True, away_goals=knockout.ALSO_ET)


def m(i: int, kind: str, home: int, status: str = "NS", nt: tuple[int, int] | None = None,
      et: tuple[int | None, int | None] = (None, None),
      pens: tuple[int | None, int | None] = (None, None)) -> knockout.Played:  # fmt: skip
    away = B if home == A else A
    return knockout.Played(i, kind, home, away, T0 + timedelta(days=7 * i), status, nt, et, pens)


def tie(*ms: knockout.Played) -> knockout.Tie:
    return knockout.Tie(137, 2026, "Semi-finals", A, B, list(ms))


S, L1, L2, R = cup_ties.SINGLE, cup_ties.LEG1, cup_ties.LEG2, cup_ties.REPLAY


def test_single_matches_state_by_state() -> None:
    assert ko.state(tie(m(1, S, A)), ONE).code == "not_started"
    assert ko.state(tie(m(1, S, A, "2H", (1, 1))), ONE).code == "in_play"
    s = ko.state(tie(m(1, S, A, "FT", (0, 2))), ONE)
    assert (s.code, s.winner, s.how) == ("decided", B, "90")
    s = ko.state(tie(m(1, S, A, "AET", (1, 1), (1, 0))), ONE)
    assert (s.winner, s.how) == (A, "extra_time")
    s = ko.state(tie(m(1, S, A, "PEN", (1, 1), (0, 0), (3, 4))), ONE)
    assert (s.winner, s.how, s.pens) == (B, "penalties", (3, 4))
    s = ko.state(tie(m(1, S, A, "PEN", (2, 2), (None, None), (5, 4))), PENS_ONLY)
    assert (s.winner, s.how) == (A, "penalties")
    assert ko.state(tie(m(1, S, A, "FT", (1, 1))), ONE).code == "unclear"  # level, no ET
    assert ko.state(tie(m(1, S, A, "FT", None)), ONE).code == "no_score"
    assert ko.state(tie(m(1, S, A, "PST")), ONE).code == "postponed"
    assert ko.state(tie(m(1, S, A, "AWD")), ONE).code == "awarded"
    assert ko.state(tie(m(1, S, A, "FT", (1, 0))), None).code == "no_rule"


def test_replays() -> None:
    level = m(1, S, A, "FT", (2, 2))
    assert ko.state(tie(level), REPLAY).code == "awaiting_replay"
    assert ko.state(tie(level, m(2, R, B)), REPLAY).code == "awaiting_replay"
    s = ko.state(tie(level, m(2, R, B, "FT", (0, 1))), REPLAY)
    assert (s.winner, s.how) == (A, "replay")  # A won away in the replay
    s = ko.state(tie(level, m(2, R, B, "AET", (1, 1), (1, 0))), REPLAY)
    assert (s.winner, s.how) == (B, "extra_time")


def test_two_legs_state_by_state() -> None:
    assert ko.state(tie(m(1, L1, A), m(2, L2, B)), TWO).code == "not_started"
    s = ko.state(tie(m(1, L1, A, "FT", (2, 1)), m(2, L2, B)), TWO)
    assert (s.code, s.aggregate) == ("leg1", (2, 1))
    s = ko.state(tie(m(1, S, A, "FT", (2, 1))), TWO)  # leg 2 not listed yet
    assert (s.code, s.aggregate) == ("leg1", (2, 1))
    s = ko.state(tie(m(1, L1, A, "FT", (2, 1)), m(2, L2, B, "2H", (0, 0))), TWO)
    assert (s.code, s.aggregate) == ("in_play", (2, 1))
    s = ko.state(tie(m(1, L1, A, "FT", (2, 1)), m(2, L2, B, "FT", (3, 0))), TWO)
    assert (s.code, s.aggregate, s.winner, s.how) == ("decided", (2, 4), B, "aggregate")
    s = ko.state(tie(m(1, L1, A, "FT", (2, 1)), m(2, L2, B, "AET", (1, 0), (0, 1))), TWO)
    assert (s.aggregate, s.winner, s.how) == ((3, 2), A, "extra_time")
    s = ko.state(tie(m(1, L1, A, "FT", (1, 1)), m(2, L2, B, "PEN", (0, 0), (0, 0), (5, 3))), TWO)
    assert (s.winner, s.how, s.pens) == (B, "penalties", (3, 5))
    # away goals: 2-1 then 1-0 is level 2-2; B scored 1 away, A none
    s = ko.state(tie(m(1, L1, A, "FT", (2, 1)), m(2, L2, B, "FT", (1, 0))), TWO_AWAY)
    assert (s.winner, s.how, s.away) == (B, "away_goals", (0, 1))
    assert (
        ko.state(tie(m(1, L1, A, "FT", (2, 1)), m(2, L2, B, "FT", (1, 0))), TWO).code == "unclear"
    )
    # also in extra time: 1-1, 1-1 then 1-1 in extra time; A's extra-time goal is away
    s = ko.state(tie(m(1, L1, A, "FT", (1, 1)), m(2, L2, B, "AET", (1, 1), (1, 1))), TWO_AWAY_ET)
    assert (s.winner, s.how, s.away) == (A, "away_goals", (2, 1))
    assert ko.state(tie(m(1, L1, B), m(2, L2, A)), TWO).code == "irregular"  # A not leg 1's home


def test_describe_names_the_winner_and_the_aggregate() -> None:
    names = {A: "Inter", B: "Milan"}
    s = ko.state(tie(m(1, L1, A, "FT", (2, 1)), m(2, L2, B, "FT", (3, 0))), TWO)
    assert ko.describe(s, "Inter", "Milan", names) == \
        "Milan through on aggregate: Inter 2-4 Milan on aggregate"  # fmt: skip
    s = ko.state(tie(m(1, L1, A, "FT", (2, 1)), m(2, L2, B)), TWO)
    assert ko.describe(s, "Inter", "Milan", names) == "Leg 1 played: Inter 2-1 Milan on aggregate"
    assert ko.rule_text(TWO) == ("Two legs; level on aggregate: extra time, then penalties; "
                                 "away goals not used")  # fmt: skip
    assert ko.rule_text(PENS_ONLY) == "One match; level: straight to penalties"


def row(i: int, home: int, away: int, status: str, kick: datetime, round_: str = "Semi-finals",
        league: int = 137) -> views.MatchRow:  # fmt: skip
    return views.MatchRow(match_id=i, kickoff=kick, status=status, round=round_, league_id=league,
                          competition_id=3, competition="Coppa Italia", country="Italy",
                          level="senior", tier="cup", source_ref=str(i), season_id=7,
                          home_id=home, away_id=away, home=f"T{home}", away=f"T{away}",
                          team_level="senior", venue_id=None)  # fmt: skip


def test_build_groups_unplayed_legs_with_the_cup_rules() -> None:
    from adatta.db import models

    rules = ko.load_rules()
    rows = [row(1, A, B, "FT", T0), row(2, B, A, "NS", T0 + timedelta(days=21)),
            row(3, 30, 40, "NS", T0 + timedelta(days=1), round_="Round of 16")]  # fmt: skip
    res = {1: models.MatchResult(match_id=1, home_goals_nt=2, away_goals_nt=0)}
    found = ko.build(rows, {7: 2026}, res, rules, set())
    by = {f.tie.round: f for f in found}
    semi = by["Semi-finals"]
    assert (semi.tie.a, semi.tie.b, [p.kind for p in semi.tie.matches]) == (A, B, [L1, L2])
    assert semi.rule is not None and semi.rule.legs == 2  # Coppa Italia: two-legged semis
    assert (semi.state.code, semi.state.aggregate) == ("leg1", (2, 0))
    r16 = by["Round of 16"]
    assert r16.rule is not None and r16.rule.legs == 1 and r16.state.code == "not_started"


def test_cups_read_the_stored_trial_and_nothing_computes_b3() -> None:
    from adatta.sim import tie_trial as tt

    rules = ko.load_rules()
    found = ko.build([row(1, A, B, "NS", T0, round_="Round of 16")], {7: 2026}, {}, rules, set())
    q, sides, why = ko._going_through(None, found[0], {}, {}, T0 - timedelta(days=1))  # type: ignore[arg-type]
    assert (q, sides, why) == (None, None, tt.NOT_YET)  # D131: no stored trial row yet
    # no P(advance) model is reached from the tracker: not B3, not the national tie model
    tree = ast.parse(Path("adatta/api/knockouts.py").read_text())
    used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not used & {"b3", "two_legs", "two_legs_m", "tie_prob", "tie_rates", "project",
                       "before_leg1", "between_legs", "et_probs", "judge"}  # fmt: skip


def test_uefa_rules_load_and_cover_the_knockout_rounds() -> None:
    rules = ko.load_rules()
    assert set(rules.uefa) == {2, 3, 848, 531}  # D130: the UEFA Super Cup
    r = rules.rule(ko.UEFA, 2, 2026, "Round of 32")
    assert r == knockout.Rule(legs=2, extra_time=True, away_goals=knockout.NONE)
    assert rules.rule(ko.UEFA, 2, 2019, "Round of 16") == TWO_AWAY_ET
    assert rules.rule(ko.UEFA, 3, 2026, "Final") == ONE
    assert not ko.is_tie_round(ko.UEFA, "League Stage - 6")
    assert ko.is_tie_round(ko.UEFA, "Play-offs")
    assert cup_ties.load_formats(ko.UEFA_PATH) == {2: "leg", 3: "leg", 848: "leg", 531: "none"}


def test_national_card_is_the_match_page_panel(tmp_path: Path) -> None:
    w, l1, l2 = tie_world(tmp_path)
    now = MONDAY + timedelta(hours=6)
    w.tick(now)
    ctx = views.Context(bundles={}, model_name="x", max_goals=10, store=w.store)
    out = ko.overview(w.s, ctx, now)
    (comp,) = [c for c in out.competitions if c.kind == ko.NATIONAL]
    (card,) = comp.rounds[0].items
    assert card.state == "not_started" and [x.kind for x in card.legs] == ["leg 1", "leg 2"]
    page = views.match_view(w.s, ctx, l1, now)  # the next leg to play is leg 1
    assert page.qualify is not None and card.qualify is not None
    assert card.qualify.model_dump() == page.qualify.model_dump()
    assert card.qualify_sides == [page.header.home, page.header.away]
    assert all(x.forecast is not None for x in card.legs)
    strip = views.match_view(w.s, ctx, l2, now).tie
    assert strip is not None and strip.leg == "Leg 2 of 2" and strip.key == card.key
