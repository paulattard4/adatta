"""D113: national grounds placed at their city (adatta.features.national_grounds)."""

from __future__ import annotations

from pathlib import Path

import pytest

from adatta.adapters.open_meteo import Place
from adatta.features import host
from adatta.features import national_grounds as ng

CODES = ng.Codes(
    {"ES": "Spain", "BO": "Bolivia", "MX": "Mexico", "VE": "Venezuela", "CO": "Colombia",
     "DO": "Dominican-Republic"},
    host.Countries(["England", "Scotland"], {}),
)  # fmt: skip


def _p(name: str, cc: str, pop: int | None, admin1: str | None = None,
       elev: float | None = 100.0) -> Place:  # fmt: skip
    return Place(name=name, country_code=cc, latitude=1.0, longitude=2.0, elevation_m=elev,
                 population=pop, feature_code="PPLA", country=cc, admin1=admin1)  # fmt: skip


def test_the_place_is_chosen_inside_the_grounds_country() -> None:
    places = [_p("Valencia", "VE", 1_500_000), _p("Valencia", "ES", 800_000)]
    status, p = ng.pick(places, "Valencia", "Spain", CODES)
    assert status == "auto" and p is not None and p.country_code == "ES"


def test_a_wrong_label_falls_back_to_the_clear_place_elsewhere() -> None:
    places = [_p("Santo Domingo", "DO", 2_200_000), _p("Santo Domingo", "MX", 3_000)]
    status, p = ng.pick(places, "Santo Domingo", "Spain", CODES)
    assert status == "elsewhere" and p is not None and p.country_code == "DO"
    assert ng.pick([], "Nowhere", "Spain", CODES) == ("unresolved", None)


def test_other_names_count_and_prefix_matches_do_not() -> None:
    sevilla = [_p("Seville", "ES", 690_000), _p("Sevilla", "CO", 44_000)]
    status, p = ng.pick(sevilla, "Sevilla", None, CODES)
    assert status == "auto" and p is not None and p.name == "Seville"
    prefix = [_p("La Paz", "BO", 800_000), _p("La Paz Centro", "BO", 5_000_000)]
    status, p = ng.pick(prefix, "La Paz", "Bolivia", CODES)
    assert status == "auto" and p is not None and p.name == "La Paz"


def test_two_towns_of_a_size_are_ambiguous() -> None:
    two = [_p("San Pedro", "MX", 120_000), _p("San Pedro", "MX", 90_000)]
    status, p = ng.pick(two, "San Pedro", "Mexico", CODES)
    assert status == "ambiguous" and p is not None and p.population == 120_000


def test_a_uk_place_takes_its_region() -> None:
    places = [_p("Glasgow", "GB", 600_000, "Scotland")]
    assert ng.pick(places, "Glasgow", "Scotland", CODES)[0] == "auto"
    assert ng.pick(places, "Glasgow", "England", CODES)[0] == "elsewhere"


def test_the_file_round_trips_and_keeps_reviewed_entries(tmp_path: Path) -> None:
    path = tmp_path / "grounds.yml"
    gs = {
        ("Estadio Hernando Siles", "La Paz"): ng.Ground(
            "Estadio Hernando Siles",
            "La Paz",
            "Bolivia",
            "auto",
            "La Paz",
            "Bolivia",
            -16.5,
            -68.15,
            3640.0,
        ),
        ("Unknown Park", "Nowhere"): ng.Ground("Unknown Park", "Nowhere", None, "unresolved"),
    }
    ng.write(gs, path)
    assert ng.load(path) == gs
    assert path.read_text().startswith("# D113")


class FakeOm:
    def __init__(self, places: dict[str, list[Place]]) -> None:
        self.data, self.asked = places, list[str]()

    def places(self, session: object, city: str) -> tuple[str, list[Place]]:
        self.asked.append(city)
        return city, self.data.get(city, [])

    def elevation(self, session: object, latitude: float, longitude: float) -> float | None:
        return 777.0


def test_locate_keeps_known_grounds_skips_the_unknown_and_fills_elevation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ng, "national_grounds", lambda s: [
        ("Hampden Park", "Glasgow", "Scotland", 40), ("Old Ground", "Seville", "Spain", 3),
        ("No Label", "Sevilla", None, 2), ("Wembley Stadium (London)", "", "England", 9),
        ("Kept", "Here", "Spain", 1), ("Parken", "København", None, 5),
        ("Old", "Somewhere", "Spain", 1),
    ])  # fmt: skip
    om = FakeOm({
        "Glasgow": [_p("Glasgow", "GB", 600_000, "Scotland")],
        "Seville": [_p("Seville", "ES", 700_000, elev=None)],
        "Sevilla": [_p("Seville", "ES", 700_000), _p("Sevilla", "CO", 44_000)],
        "København": [],
        "Copenhagen": [_p("Copenhagen", "DK", 1_000_000)],
        "Wembley Stadium (London)": [_p("London", "GB", 9_000_000, "England")],
    })  # fmt: skip
    known = {
        ("Kept", "Here"): ng.Ground("Kept", "Here", "Spain", "reviewed", "Here", "Spain", 1, 2, 3),
        ("Old", "Somewhere"): ng.Ground("Old", "Somewhere", "Spain", "auto", "X", "Spain", 1, 2),
    }
    got, counts = ng.locate(None, om, CODES, known)  # type: ignore[arg-type]
    assert got[("Kept", "Here")].status == "reviewed" and "Here" not in om.asked
    assert got[("Hampden Park", "Glasgow")].status == "auto"
    assert got[("Old Ground", "Seville")].elevation_m == 777.0  # none from the search
    assert got[("Wembley Stadium (London)", "")].place == "London"  # no city: the name's
    assert got[("No Label", "Sevilla")].place == "Seville"  # no label: the clear place
    assert got[("Parken", "København")].place == "Copenhagen"  # a local name, aliased
    assert got[("Old", "Somewhere")].status == "unresolved"  # only reviewed ones are kept
    assert counts["kept"] == 1 and counts["auto"] == 5
