"""Fixture congestion calendar (D97, spec §16.13): every fixture once with its kind, rest days
across competitions, the heavy list exactly the stated rule's, honest about what is not
captured and about the forecasts not using it, and isolated from every model."""

from __future__ import annotations

import ast
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import test_serve
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, or_, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool
from test_dashboard_api import NOW, ctx
from test_serve import World

from adatta.api import congestion as cg
from adatta.api.app import create_app
from adatta.db import models

D = timedelta(days=1)
H = timedelta(hours=1)


def competition(w: World, name: str, ref: str, tier: str, country: str,
                national: bool = False) -> int:  # fmt: skip
    c = models.Competition(source_id="api_football", source_ref=ref, name=name, country=country,
                           tier=tier, is_national=national)  # fmt: skip
    w.s.add(c)
    w.s.flush()
    s = models.Season(competition_id=c.competition_id, year=2026)
    w.s.add(s)
    w.s.flush()
    w.season[int(ref)] = s.season_id
    return c.competition_id


def world(tmp_path: Path) -> tuple[World, dict[str, int]]:
    w = World(tmp_path)
    competition(w, "Cup X", "9001", "cup", "X")
    competition(w, "Champions", "2", "cup", "Europe")
    for t in w.s.scalars(select(models.Team)):
        t.country = "X" if t.team_id != 6 else "Elsewhere"
    ids = {
        # team 1: a played match before the window, a dense run across three competitions,
        # a postponed match, and one after the window (its last fixture's rest after)
        "played": w.fixture(NOW - 3 * D, 39, 1, 2, status="FT"),
        "l1": w.fixture(NOW + D, 39, 1, 2),
        "uefa": w.fixture(NOW + 3 * D, 2, 1, 5),
        "cup": w.fixture(NOW + 5 * D, 9001, 6, 1),
        "pst": w.fixture(NOW + 7 * D, 39, 1, 3, status="PST"),
        "l2": w.fixture(NOW + 10 * D, 39, 4, 1),
        "late": w.fixture(NOW + 16 * D, 39, 1, 3),
        # team 3: two matches 60 hours apart
        "g1": w.fixture(NOW + 2 * D, 39, 3, 4),
        "g2": w.fixture(NOW + 2 * D + 60 * H, 2, 5, 3),
        # team 6: a cup match, then two league matches 72 hours apart each
        "e1": w.fixture(NOW + 8 * D, 39, 6, 5),
        "e2": w.fixture(NOW + 11 * D, 39, 2, 6),
    }
    w.s.commit()
    return w, ids


def test_every_fixture_once_with_rest_across_competitions(tmp_path: Path) -> None:
    w, ids = world(tmp_path)
    v = cg.congestion_view(w.s, ctx(w), NOW)
    lg = w.s.scalar(select(models.Competition.competition_id)
                    .where(models.Competition.source_ref == "39"))  # fmt: skip
    assert v.competition_id == lg  # the first served league with matches in the window
    rows = {t.team_id: t for t in v.teams}
    assert set(rows) == {1, 2, 3, 4, 5, 6}  # the sides of league 39's latest season
    M = models.Match
    for t, row in rows.items():
        want = set(w.s.scalars(select(M.match_id).where(
            or_(M.home_team_id == t, M.away_team_id == t), M.kickoff_time > NOW,
            M.kickoff_time <= NOW + cg.WINDOW)))  # fmt: skip
        got = [f.match_id for f in row.fixtures]
        assert sorted(got) == sorted(want) and len(got) == len(set(got)), t
    one = {f.match_id: f for f in rows[1].fixtures}
    assert ids["played"] not in one and ids["late"] not in one
    assert [one[ids[k]].kind for k in ("l1", "uefa", "cup")] == ["league", "UEFA",
                                                                 "domestic cup"]  # fmt: skip
    assert one[ids["cup"]].home is False and one[ids["cup"]].opponent == "T6"
    # rest, recomputed: counted kickoffs of team 1 at -3, 1, 3, 5, 10, 16 days
    assert one[ids["l1"]].rest_before_days == 4 and one[ids["l1"]].rest_after_days == 2
    assert one[ids["uefa"]].rest_before_days == 2 and one[ids["cup"]].rest_after_days == 5
    assert one[ids["l2"]].rest_before_days == 5 and one[ids["l2"]].rest_after_days == 6
    pst = one[ids["pst"]]
    assert not pst.counted and pst.rest_before_days is None and pst.rest_after_days is None
    # the override drawer applies to the bundle's league matches, not to UEFA (D95)
    assert one[ids["l1"]].overridable and not one[ids["uefa"]].overridable
    assert rows[6].cups_captured is False and rows[1].cups_captured is True


def brute(fixtures: list[datetime]) -> str | None:
    xs = sorted(fixtures)
    for i in range(len(xs)):
        for j in range(i + 2, len(xs)):
            if xs[j] - xs[i] <= timedelta(days=8):
                return "3 in 8 days"
    if any(b - a < timedelta(hours=72) for a, b in zip(xs, xs[1:], strict=False)):
        return "under 72 h"
    return None


def test_the_heavy_list_is_exactly_the_rule(tmp_path: Path) -> None:
    w, ids = world(tmp_path)
    v = cg.congestion_view(w.s, ctx(w), NOW)
    picked = {h.team_id: h for h in v.heavy}
    for t in v.teams:
        rule = brute([f.kickoff for f in t.fixtures if f.counted])
        assert (rule is None) == (t.team_id not in picked), t.name
        if rule:
            assert picked[t.team_id].rule == rule and t.heavy
    one = picked[1]
    assert [f.match_id for f in one.fixtures] == [ids["l1"], ids["uefa"], ids["cup"]]
    assert one.hours == 96.0 and one.competition == "L39"
    three = picked[3]
    assert three.rule == "under 72 h" and three.hours == 60.0
    assert [f.match_id for f in three.fixtures] == [ids["g1"], ids["g2"]]
    six = [f for t in v.teams if t.team_id == 6 for f in t.fixtures if f.counted]
    assert [f.kickoff - NOW for f in six] == [5 * D, 8 * D, 11 * D]
    assert picked[6].rule == "3 in 8 days" and picked[6].hours == 144.0
    # the rule's boundaries, on the real function: a span of exactly 8 days counts and just
    # over it does not; a gap of exactly 72 hours is not under 72 hours
    f0 = six[0]

    def at(*offsets: timedelta) -> list[object]:
        return [f0.model_copy(update={"kickoff": NOW + o}) for o in offsets]

    assert cg.heavy(at(0 * D, 4 * D, 8 * D))[0] == "3 in 8 days"  # type: ignore[arg-type,index]
    assert cg.heavy(at(0 * D, 4 * D, 8 * D + H)) is None  # type: ignore[arg-type]
    assert cg.heavy(at(0 * D, 72 * H)) is None  # type: ignore[arg-type]
    assert cg.heavy(at(0 * D, 72 * H - timedelta(minutes=1)))[0] == "under 72 h"  # type: ignore[arg-type,index]


def test_focus_honesty_and_http(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(test_serve, "create_engine", lambda url: create_engine(
        url, poolclass=StaticPool, connect_args={"check_same_thread": False}))  # fmt: skip
    w, _ = world(tmp_path)
    client = TestClient(create_app(lambda: Session(w.engine), ctx(w), clock=lambda: NOW))
    r = client.get("/api/congestion", params={"team_id": 3})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["focus_team_id"] == 3 and any(t["team_id"] == 3 for t in j["teams"])
    panels = {n["panel"] for n in j["not_available"]}
    assert {"Effect on the forecasts", "International duty"} <= panels
    assert "no served forecast uses congestion" in j["not_available"][0]["reason"]
    assert "3 or more matches within 8 days" in j["rule"]
    assert cg.kind("cup", "World", False) == "other" and cg.kind("national", "World", True) == (
        "national team")  # fmt: skip


def test_isolated_and_reads_no_odds() -> None:
    for d in ("adatta/model", "adatta/eval", "adatta/edge", "adatta/sim", "adatta/monitor",
              "adatta/capture"):  # fmt: skip
        for f in Path(d).rglob("*.py"):
            for n in ast.walk(ast.parse(f.read_text())):
                if isinstance(n, ast.ImportFrom) and n.module:
                    assert n.module != "adatta.api.congestion", f
                    assert not (n.module == "adatta.api"
                                and any(a.name == "congestion" for a in n.names)), f  # fmt: skip
    tree = ast.parse(Path("adatta/api/congestion.py").read_text())
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert not {x for x in names if "Odds" in x or "Projection" in x or "ModelRun" in x}
    mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert "adatta.api.market" not in mods


def test_the_served_leagues_are_the_fixtures_pages_waves_included(tmp_path: Path) -> None:
    from adatta.api import c2 as c2v
    from adatta.eval import p6a, p6b

    w, _ = world(tmp_path)
    got = cg.served_leagues(ctx(w))
    assert len(got) == len(set(got))
    assert set(c2v.leagues()) <= set(got)  # the C2 top flights and both waves' targets
    for pc in (p6a.load_config(), p6b.load_config()):
        assert {lg for b in pc.bundles for lg in pc.targets_of(b)} <= set(got)
