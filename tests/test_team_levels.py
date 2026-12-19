"""Team level and clubs among national sides (docs/BEYOND_LEAGUES_PLAN.md, team level)."""

from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from adatta.adapters import normalize
from adatta.adapters.api_football import ProviderTeam, parse_team
from adatta.adapters.storage import LocalStore, encode_payload
from adatta.db import models
from adatta.db.models import Base
from adatta.features import host
from adatta.features import team_levels as tl


@pytest.mark.parametrize(
    ("name", "gender", "level"),
    [
        ("England", "men", "senior"),
        ("England U21", "men", "u21"),
        ("Brazil U-20", "men", "u20"),
        ("St. Vincent / Gren. U20", "men", "u20"),
        ("Canada W U17", "women", "u17"),
        ("Mexico W", "women", "senior"),
        ("Nigeria U20 W", "women", "u20"),  # the women's friendlies' order
        ("France U17\tW", "women", "u17"),
        ("England B", "men", "b"),
        ("Korea DPR U23", "men", "u23"),
        ("Rangers U17", "men", "u17"),
        ("Netherlands U14", "men", "senior"),  # outside U15-U23: not read as an age
        ("Bosnia & Herzegovina", "men", "senior"),
        ("Los Angeles FC", "men", "senior"),
    ],
)
def test_gender_and_level_from_the_name(name: str, gender: str, level: str) -> None:
    assert normalize.gender_of(name) == gender and normalize.team_level_of(name) == level


def test_parse_team_reads_the_national_flag() -> None:
    p = {"response": [{"team": {"id": 1616, "name": "Los Angeles FC", "national": False,
                                "country": "USA"}}]}  # fmt: skip
    assert parse_team(p) == ProviderTeam("1616", "Los Angeles FC", False, "USA")
    assert parse_team({"response": []}) is None
    assert parse_team({"response": [{"team": {"id": 1, "name": "X"}}]}) is None  # no flag


def test_new_national_sides_get_their_level_at_load() -> None:
    s = _session()
    got = normalize.teams_by_ref(s, {"1": "Spain U19", "2": "Spain", "4": "Spain W U17"},
                                 national=True)  # fmt: skip
    assert got["1"].team_level == "u19" and got["2"].team_level == "senior"
    assert (got["4"].gender, got["4"].team_level) == ("women", "u17")
    assert got["1"].gender == got["2"].gender == "men"
    club = normalize.teams_by_ref(s, {"3": "Barcelona B"}, country="Spain")
    assert (club["3"].gender, club["3"].team_level) == ("men", "senior")  # a club: untouched
    assert not club["3"].is_national


class FakeClient:
    def __init__(self, store: LocalStore, answers: dict[int, dict[str, Any]]) -> None:
        self.store, self.answers = store, answers
        self.asked: list[int] = []

    def team(self, session: Session, team_id: int) -> ProviderTeam | None:
        self.asked.append(team_id)
        payload = {"response": [{"team": self.answers[team_id]}]} if team_id in self.answers \
            else {"response": []}  # fmt: skip
        blob, digest = encode_payload(payload)
        key = f"api_football/teams/{digest}.json.gz"
        self.store.put(key, blob)
        session.add(models.RawPayload(source_id=normalize.SOURCE_ID, endpoint="/teams",
                                      params={"id": team_id}, storage_key=key,
                                      content_hash=digest))  # fmt: skip
        session.flush()
        return parse_team(payload)


def _session() -> Session:
    s = Session(create_engine("sqlite://"))
    Base.metadata.create_all(s.get_bind())
    normalize.ensure_source(s)
    return s


def test_youth_women_b_and_clubs_drop_out_of_the_senior_fit(tmp_path: Path) -> None:
    s, store = _session(), LocalStore(tmp_path)
    names = {"10": "England", "11": "England U21", "12": "Canada W U17", "13": "England B",
             "14": "Los Angeles FC", "15": "Bahamas", "16": "Canada"}  # fmt: skip
    for ref, n in names.items():  # stored before this change: all senior
        s.add(models.Team(source_id=normalize.SOURCE_ID, source_ref=ref, name=n, country=n,
                          is_national=True))  # fmt: skip
    s.flush()
    teams = tl.national_teams(s)
    countries = host.Countries(["England", "Canada", "USA"], {})
    cands = tl.club_candidates(teams, countries)
    assert sorted(t.name for t in cands) == ["Bahamas", "Los Angeles FC"]  # Bahamas: no league
    client = FakeClient(store, {14: {"id": 14, "name": "Los Angeles FC", "national": False,
                                     "country": "USA"}})  # Bahamas: no answer  # fmt: skip
    assert tl.fetch_teams(s, client, cands) == 2
    assert tl.fetch_teams(s, client, cands) == 0 and client.asked == [14, 15]  # resumable
    assert tl.apply_levels(teams) == 3  # U21, women's U17, B
    assert tl.apply_clubs(cands, tl.stored_teams(s, store)) == ["Los Angeles FC"]
    by = {t.name: t for t in teams}
    assert by["Los Angeles FC"].country == "USA" and by["Bahamas"].is_national  # not guessed
    assert (by["Canada W U17"].gender, by["Canada W U17"].team_level) == ("women", "u17")
    senior = {by[n].team_id for n in ("England", "Bahamas", "Canada")}
    assert tl.senior_national_ids(s) == senior  # Canada stays, Canada W U17 drops out
    assert tl.level_counts(teams) == {"men senior": 4, "men u21": 1, "women u17": 1,
                                      "men b": 1}  # fmt: skip


def test_a_nation_the_provider_flags_as_a_club_stays_national() -> None:
    def team(ref: str, name: str) -> models.Team:
        return models.Team(source_id=normalize.SOURCE_ID, source_ref=ref, name=name,
                           country=name, is_national=True)  # fmt: skip

    teams = [team("1", "Montserrat"), team("2", "Puerto Rico U19"),
             team("3", "Sao Tome and Principe"), team("4", "Catalonia Selection"),
             team("5", "Hull City")]  # fmt: skip
    said = {"1": "Montserrat", "2": "Puerto-Rico", "3": "São-Tomé-e-Príncipe",
            "4": "Catalonia", "5": "England"}  # fmt: skip
    provider = {r: ProviderTeam(r, "", False, c) for r, c in said.items()}
    nations = frozenset({"Sao Tome and Principe"})
    assert tl.apply_clubs(teams, provider, nations) == ["Catalonia Selection", "Hull City"]
    assert [t.is_national for t in teams] == [True, True, True, False, False]
    assert tl.load_nations() >= nations  # the hand-checked list in the config


def test_clubs_take_their_competitions_gender() -> None:
    """D119: a club seen in a women's competition is a women's club; a men's competition never
    changes a club, and national sides keep their name-based classing."""
    s = _session()
    men = normalize.teams_by_ref(s, {"42": "Arsenal"}, country="England")
    women = normalize.teams_by_ref(s, {"1859": "Arsenal W", "99": "Old Club"},
                                   country="England", gender="women")  # fmt: skip
    assert men["42"].gender == "men"
    assert women["1859"].gender == "women" and women["1859"].team_level == "senior"
    assert not women["1859"].is_national
    # a club row made by another path (lineups, stats) before its fixtures is classed then
    early = normalize.teams_by_ref(s, {"7": "7"})
    assert early["7"].gender == "men"
    assert normalize.teams_by_ref(s, {"7": "x"}, gender="women")["7"].gender == "women"
    # a men's competition, or a call without a gender, never changes any club
    again = normalize.teams_by_ref(s, {"42": "Arsenal", "1859": "Arsenal W", "7": "x"})
    assert [again[k].gender for k in ("42", "1859", "7")] == ["men", "women", "women"]
    # national sides: unchanged by a gender argument
    nat = normalize.teams_by_ref(s, {"10": "Spain", "11": "Spain W"}, national=True,
                                 gender="women")  # fmt: skip
    assert (nat["10"].gender, nat["11"].gender) == ("men", "women")


def test_fixtures_of_a_womens_competition_make_womens_clubs() -> None:
    from typing import Any

    s = _session()

    def fx(fid: int, home: int, away: int) -> dict[str, Any]:
        return {"fixture": {"id": fid, "date": "2024-09-01T15:00:00+00:00",
                            "status": {"short": "NS"}},
                "league": {"id": 0, "round": "Regular Season - 1"},
                "teams": {"home": {"id": home, "name": f"T{home}"},
                          "away": {"id": away, "name": f"T{away}"}},
                "goals": {"home": None, "away": None},
                "score": {"halftime": {"home": None, "away": None},
                          "fulltime": {"home": None, "away": None}}}  # fmt: skip

    for league, gender, teams in ((39, "men", (1, 2)), (44, "women", (3, 4))):
        comp = normalize.ensure_competition(s, league_id=league, name="x", country="England",
                                            level="senior", tier="1", gender=gender)  # fmt: skip
        season = normalize.ensure_season(s, comp.competition_id, 2024)
        normalize.ingest_fixtures(s, season, [fx(league * 100, *teams)], "England")
    got = normalize.teams_by_ref(s, {str(i): f"T{i}" for i in (1, 2, 3, 4)})
    assert [got[str(i)].gender for i in (1, 2, 3, 4)] == ["men", "men", "women", "women"]


def test_a_men_club_in_a_womens_fixture_keeps_its_class() -> None:
    """D119 (c): a women's fixture that carries a men's club id (the provider's 2018 Serie A
    Women match with men's Sassuolo) does not make that club a women's club."""
    from typing import Any

    s = _session()

    def fx(fid: int, home: int, away: int) -> dict[str, Any]:
        return {"fixture": {"id": fid, "date": "2024-09-01T15:00:00+00:00",
                            "status": {"short": "NS"}},
                "league": {"id": 0, "round": "Regular Season - 1"},
                "teams": {"home": {"id": home, "name": f"T{home}"},
                          "away": {"id": away, "name": f"T{away}"}},
                "goals": {"home": None, "away": None},
                "score": {"halftime": {"home": None, "away": None},
                          "fulltime": {"home": None, "away": None}}}  # fmt: skip

    for league, gender, teams in ((135, "men", (488, 2)), (139, "women", (488, 5))):
        comp = normalize.ensure_competition(s, league_id=league, name="x", country="Italy",
                                            level="senior", tier="1", gender=gender)  # fmt: skip
        season = normalize.ensure_season(s, comp.competition_id, 2018)
        normalize.ingest_fixtures(s, season, [fx(league * 100, *teams)], "Italy")
    got = normalize.teams_by_ref(s, {"488": "T488", "2": "T2", "5": "T5"})
    assert [got[k].gender for k in ("488", "2", "5")] == ["men", "men", "women"]


def test_a_national_load_never_reflags_a_known_club() -> None:
    """2026-12-19: a club that plays a national side in a friendly stays a club when that
    competition loads, if it has a club-competition match or the provider was asked about it
    (`teams-level`) and it stayed a club. A side seen nowhere else is still upgraded."""
    from typing import Any

    s = _session()

    def fx(fid: int, home: int, away: int) -> dict[str, Any]:
        return {"fixture": {"id": fid, "date": "2026-01-30T15:00:00+00:00",
                            "status": {"short": "NS"}},
                "league": {"id": 0, "round": "Friendlies 1"},
                "teams": {"home": {"id": home, "name": f"T{home}"},
                          "away": {"id": away, "name": f"T{away}"}},
                "goals": {"home": None, "away": None},
                "score": {"halftime": {"home": None, "away": None},
                          "fulltime": {"home": None, "away": None}}}  # fmt: skip

    comp = normalize.ensure_competition(s, league_id=649, name="x", country="Russia",
                                        level="senior", tier="1", gender="women")  # fmt: skip
    normalize.ingest_fixtures(s, normalize.ensure_season(s, comp.competition_id, 2025),
                              [fx(1, 4485, 9)], "Russia")  # fmt: skip
    for ref, name in (("23", "DC United"), ("24", "Lone FC")):  # seen first in a club friendly
        s.add(models.Team(source_id=normalize.SOURCE_ID, source_ref=ref, name=name,
                          country="USA", is_national=False))  # fmt: skip
    s.add(models.RawPayload(source_id=normalize.SOURCE_ID, endpoint="/teams",
                            params={"id": 23}, storage_key="k", content_hash="h"))  # fmt: skip
    s.flush()
    got = normalize.teams_by_ref(s, {"4485": "T4485", "23": "DC United", "24": "Lone FC",
                                     "50": "India W"}, national=True)  # fmt: skip
    assert not got["4485"].is_national  # a women's league club
    assert not got["23"].is_national and got["23"].country == "USA"  # asked, stayed a club
    assert got["24"].is_national  # neither: upgraded, as before
    assert got["50"].is_national and got["50"].gender == "women"  # new national side


def test_youth_club_sides_take_their_competitions_level() -> None:
    """Youth club leagues (D121, 2026-12-19): a club side first seen in a youth competition is
    stored at a youth level, from its name ("Arsenal U21") or else the competition's; a side
    with no age in its name already in a senior club competition keeps "senior" (a provider
    slip); a senior competition never changes a club's level."""
    from typing import Any

    s = _session()

    def fx(fid: int, home: int, away: int, names: dict[int, str]) -> dict[str, Any]:
        return {"fixture": {"id": fid, "date": "2024-09-01T15:00:00+00:00",
                            "status": {"short": "NS"}},
                "league": {"id": 0, "round": "Regular Season - 1"},
                "teams": {"home": {"id": home, "name": names[home]},
                          "away": {"id": away, "name": names[away]}},
                "goals": {"home": None, "away": None},
                "score": {"halftime": {"home": None, "away": None},
                          "fulltime": {"home": None, "away": None}}}  # fmt: skip

    names = {1: "Arsenal", 2: "Chelsea", 3: "Arsenal U21", 4: "Bayern II", 5: "Everton U21"}
    for league, level, teams in ((39, "senior", (1, 2)), (46, "senior", (5, 2)),
                                 (702, "u21", (3, 4)), (488, "u19", (4, 1)),
                                 (702, "u21", (5, 3))):  # fmt: skip
        comp = normalize.ensure_competition(s, league_id=league, name="x", country="England",
                                            level=level, tier="1")  # fmt: skip
        season = normalize.ensure_season(s, comp.competition_id, 2024)
        normalize.ingest_fixtures(s, season, [fx(league * 100 + teams[0], *teams, names)],
                                  "England")  # fmt: skip
    got = normalize.teams_by_ref(s, {str(i): n for i, n in names.items()})
    # Everton U21 played a senior cup first: an age in its name still wins
    assert [got[str(i)].team_level for i in (1, 2, 3, 4, 5)] == [
        "senior",
        "senior",
        "u21",
        "u21",
        "u21",
    ]
    # a senior competition never changes a club's level
    comp = normalize.ensure_competition(s, league_id=40, name="x", country="England",
                                        level="senior", tier="2")  # fmt: skip
    normalize.ingest_fixtures(s, normalize.ensure_season(s, comp.competition_id, 2024),
                              [fx(4000, 3, 2, names)], "England")  # fmt: skip
    assert got["3"].team_level == "u21"
