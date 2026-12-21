"""D149: D98's check with the leagues served since, and a second count on the common scale.
Counts only; the new player tables stay out of the served models' folder."""

from __future__ import annotations

import ast
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from adatta.features import appearances as ap
from adatta.features import squad_coverage as sq
from adatta.features import squad_coverage_again as again

T0 = datetime(2019, 6, 1, 18, 0, tzinfo=UTC)
D = timedelta(days=1)
LS = again.Leagues(d98=frozenset({"A"}), served=frozenset({"A", "B", "C"}),
                   failed=frozenset({"F"}), scale=frozenset({"A", "B"}))  # fmt: skip


def world() -> dict[str, Any]:
    # side 1's last XI is players 1-11: 1-4 play in A (D98's), 5-7 in B (served and on the
    # scale), 8 in C (served, off the scale), 9 in F (failed), 10 in X (never rated), 11 none
    nat = [(1, 1, T0 - 30 * D, p, True) for p in range(1, 12)]
    side_matches, starters = sq.squads(nat)
    k = T0 - 5 * D
    old = [(p, k, 100, "A") for p in range(1, 5)]
    new = [(p, k, 200, "B") for p in (5, 6, 7)] + [(8, k, 300, "C"), (9, k, 400, "F"),
                                                 (10, k, 500, "X")]  # fmt: skip
    fixtures = [(100, k, "A"), (200, k, "B"), (300, k, "C"), (400, k, "F")]
    return {"targets": [sq.Target(3, 1, "UEFA", T0)], "side_matches": side_matches,
            "starters": starters, "old_apps": old, "new_apps": new, "fixtures": fixtures,
            "scale_from": T0 - 100 * D}  # fmt: skip


def test_each_count_uses_its_own_leagues() -> None:
    c = again.check(**world(), ls=LS)
    assert [r[0].rated for r in (c.old, c.rated, c.scale, c.with_failed)] == [4, 8, 7, 9]
    assert c.old[0].no_club == 7 and c.rated[0].no_club == 1
    assert c.unrated_at == {"UEFA": {"F": 1, "X": 1}}


def test_the_scale_starts_with_the_elo_and_both_bars_must_hold() -> None:
    w = world()
    c = again.check(**w, ls=LS)
    assert again.verdict(c)  # 8 rated, 7 on the scale
    w["scale_from"] = T0 - 1 * D  # no club has played since the Elo began
    c = again.check(**w, ls=LS)
    assert c.rated[0].rated == 8 and c.scale[0].rated == 0 and not again.verdict(c)


def test_reproduction_is_within_half_a_point() -> None:
    def rows(good: int) -> list[sq.Row]:
        return [sq.Row(0, 0, "UEFA", 2019, 1, 11, 7 if i < good else 6, 0, 11, 0)
                for i in range(1000)]  # fmt: skip

    assert again.reproduces(rows(515)) == (0.515, True)
    assert again.reproduces(rows(504)) == (0.504, False)


def test_the_league_lists() -> None:
    ls = again.leagues({"phase1a_p6a_103", "phase1a_p6a_41", "phase1a_p6b_333", "phase1a_p6c_138"})
    assert len(ls.d98) == 18 and ls.d98 <= ls.served
    assert ls.served - ls.d98 == {"103", "41", "333", "138", "942", "943"}  # Serie C's groups
    assert {"207", "42", "106", "80"} <= ls.failed and not ls.failed & ls.served
    assert ls.scale == ls.served - {"41", "138", "942", "943"}  # not in the club Elo


def test_parse_uses_the_matchs_own_team_ids() -> None:
    def side(team: int, ids: list[int]) -> dict[str, Any]:
        return {"team": {"id": team}, "startXI": [{"player": {"id": i, "name": "p"}} for i in ids],
                "substitutes": []}  # fmt: skip

    fx = {"fixture": {"id": 9, "status": {"short": "FT"}},
          "teams": {"home": {"id": 71}, "away": {"id": 72}},
          "lineups": [side(71, [1, 2]), side(72, [3])], "events": [], "players": []}  # fmt: skip
    t = SimpleNamespace(match_id=5, fixture_ref="9", home_team_id=701, away_team_id=702, kickoff=T0)
    gone = SimpleNamespace(**{**vars(t), "fixture_ref": "10"})
    frame, c = again.parse({"9": fx}, [t, gone], "103")
    assert sorted(frame.select("team_id", "player_ref").iter_rows()) == [(701, 1), (701, 2),
                                                                         (702, 3)]  # fmt: skip
    assert dict(c) == {"matches": 1, "no_fixture": 1}


def test_counts_only_and_out_of_the_served_folder() -> None:
    assert not again.PREFIX.startswith(ap.PREFIX)  # served lineup models load all of ap.PREFIX
    tree = ast.parse(Path("adatta/features/squad_coverage_again.py").read_text())
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert not {"MatchResult", "home_goals", "away_goals", "hg", "ag", "elo_history", "elo_at",
                "fit", "players_by_ref"} & names  # fmt: skip
