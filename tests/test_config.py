from adatta.config import load_competitions


def test_competitions_load_and_sorted() -> None:
    comps = load_competitions()
    assert len(comps) >= 10
    assert comps == sorted(comps, key=lambda c: (c.priority, c.league_id))
    assert len({c.league_id for c in comps}) == len(comps)


def test_national_competitions_are_senior_and_flagged() -> None:
    comps = load_competitions("config/national_competitions.yml")
    assert comps and all(c.national and c.level == "senior" for c in comps)
    assert len({c.league_id for c in comps}) == len(comps)
    clubs = {c.league_id for c in load_competitions()}
    assert not clubs & {c.league_id for c in comps}  # no league in both lists
    assert not any(c.national for c in load_competitions())


def test_womens_competitions_are_national_and_listed_once() -> None:
    women = load_competitions("config/women_competitions.yml")
    assert len(women) == 19 and all(c.national and c.level == "senior" for c in women)
    men = {c.league_id for c in load_competitions("config/national_competitions.yml")}
    assert not men & {c.league_id for c in women}


def test_ensure_competition_sets_is_national() -> None:
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    from adatta.adapters import normalize
    from adatta.db.models import Base

    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        normalize.ensure_source(s)

        def comp(league_id: int, national: bool = False) -> bool:
            return normalize.ensure_competition(
                s, league_id=league_id, name="x", country="World", level="senior",
                tier="national", is_national=national,
            ).is_national  # fmt: skip

        assert not comp(39)
        assert comp(10, national=True)
        # a row created before the flag existed is upgraded, never downgraded
        assert comp(39, national=True)
        assert comp(39)


# D119's table: league id -> (country, first season), from the provider's list of 2026-12-09
WCLUB = {44: ("England", 2016), 254: ("USA", 2019), 142: ("Spain", 2016),
         82: ("Germany", 2016), 64: ("France", 2016), 139: ("Italy", 2016),
         91: ("Netherlands", 2016), 190: ("Australia", 2016), 74: ("Brazil", 2016),
         146: ("Belgium", 2016), 638: ("Denmark", 2019), 484: ("Austria", 2019),
         549: ("Sweden", 2020), 649: ("Russia", 2020), 671: ("Iceland", 2020),
         712: ("Colombia", 2020), 739: ("Switzerland", 2020), 673: ("Mexico", 2020),
         640: ("Finland", 2020), 725: ("Norway", 2021), 854: ("Japan", 2021),
         728: ("Romania", 2020), 733: ("Slovakia", 2020),
         669: ("Czech-Republic", 2020)}  # fmt: skip


def test_womens_club_leagues_are_d119s_and_listed_once() -> None:
    from pathlib import Path

    from adatta.cli import CAPTURE_FILES

    top = load_competitions("config/wclub_competitions.yml")
    hist = load_competitions("config/wclub_history.yml")
    assert {c.league_id: (c.country, c.seasons[0]) for c in top} == WCLUB
    assert {(c.league_id, c.country, c.seasons[0]) for c in hist} == {
        (699, "England", 2020), (1034, "Germany", 2023)}  # fmt: skip
    women = {c.league_id for c in (*top, *hist)}
    live = [c for c in load_competitions("config/tier2_competitions.yml") if c.league_id in women]
    assert [(c.league_id, c.gender) for c in live] == [(699, "women")]  # D152, results only
    for c in (*top, *hist):
        assert c.gender == "women" and not c.national and c.level == "senior"
        # no holdout gap, none past 2025; NWSL's 2026 added 2026-12-19 (its calendar-year season
        # had ended before the load, when the provider's current season was already 2027)
        last = 2027 if c.league_id == 254 else 2026
        assert c.seasons == list(range(c.seasons[0], last))
    assert {c.tier for c in top} == {1} and {c.tier for c in hist} == {2}
    # live: the top flights only; the second tiers are history (as wave B's)
    assert "config/wclub_competitions.yml" in CAPTURE_FILES
    assert "config/wclub_history.yml" not in CAPTURE_FILES
    # no league in two files, and every other file stays men's or national
    ids = [c.league_id for c in (*top, *hist)]
    for path in sorted(Path("config").glob("*.yml")):
        if path.name.startswith("wclub_") or path.name == "tier2_competitions.yml":
            continue  # D152: live capture of the Women's Championship, history in wclub_history
        try:
            other = load_competitions(path)
        except (KeyError, TypeError):
            continue  # not a competition list
        assert not set(ids) & {c.league_id for c in other}, path
        assert all(c.gender == "men" for c in other), path


def test_ensure_competition_takes_the_gender_and_never_reverts_it() -> None:
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    from adatta.adapters import normalize
    from adatta.db.models import Base

    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        normalize.ensure_source(s)

        def comp(league_id: int, gender: str = "men") -> str:
            return normalize.ensure_competition(
                s, league_id=league_id, name="x", country="England", level="senior", tier="1",
                gender=gender,
            ).gender  # fmt: skip

        assert comp(39) == "men"
        assert comp(44, "women") == "women"
        assert comp(39, "women") == "women"  # a row made before the field is classed
        assert comp(39) == "women"  # and never set back by a call without it
