"""D113: where national teams' matches were played, for the national travel test
(docs/BEYOND_LEAGUES_PLAN.md "Travel in Europe").

Each ground of a national match is placed at its city by an Open-Meteo place search (`pick`):
in the provider's country of the ground (venue.provider_country) when it has one, else
anywhere. Not venue.geo_country, our own earlier guess from the same search, which is sometimes
wrong (Sevilla placed in Colombia). The result goes
to config/national_grounds.yml, not the venue table: that table's coordinates also decide club
matches' neutral flags (D57), so filling them in would change C1's and the club models' data. A
`reviewed` entry is kept as it is on every rerun.

    python -m adatta.features.national_grounds locate     # Open-Meteo only, free; resumable

Odds are never read (principle 1); no API-Football request is made.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import yaml
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters import normalize
from adatta.adapters.open_meteo import CITY_MIN, CLEAR_MARGIN, Place, city_query
from adatta.adapters.storage import RawStore
from adatta.db import models
from adatta.features import host

FILE = Path("config/national_grounds.yml")
HEADER = """\
# D113: the grounds of national teams' matches, placed at their city (Open-Meteo place search),
# for the national travel test (docs/BEYOND_LEAGUES_PLAN.md "Travel in Europe"). Written by
# `python -m adatta.features.national_grounds locate`; not the venue table, whose coordinates
# also decide club neutral flags (D57). status: auto | ambiguous (best guess, to review) |
# elsewhere (placed outside the provider's country: its label looks wrong) | unresolved |
# reviewed (set by hand, never overwritten).
"""


# Local names the geocoder does not know (D113's first pass): name -> the geocoder's name
ALIASES: dict[str, str] = {
    "København": "Copenhagen",
    "Warszawa": "Warsaw",
    "Bucureşti": "Bucharest",
    "București": "Bucharest",
    "Marrakech": "Marrakesh",
    "Bangalore": "Bengaluru",
    "Ta'Qali": "Attard",
    "D.F.": "Mexico City",
    "Ciudad de Guatemala": "Guatemala City",
    "Helsingfors": "Helsinki",
    "São João da Venda": "Faro",
}


@dataclass(frozen=True)
class Ground:
    name: str
    city: str
    country: str | None  # the provider's country of the ground (venue.provider_country)
    status: str  # auto | ambiguous | elsewhere | unresolved | reviewed
    place: str | None = None
    place_country: str | None = None  # the country of the place found
    latitude: float | None = None
    longitude: float | None = None
    elevation_m: float | None = None

    @property
    def key(self) -> tuple[str, str]:
        return (self.name, self.city)


class PlaceSource(Protocol):
    def places(self, session: Session, city: str) -> tuple[str, list[Place]]: ...
    def elevation(self, session: Session, latitude: float, longitude: float) -> float | None: ...


class Codes:
    """ISO country code -> provider country name (the provider's /countries list); a UK place
    takes its region (England, Scotland ...) as the provider does."""

    def __init__(self, codes: dict[str, str], countries: host.Countries) -> None:
        self.codes, self.countries = codes, countries

    def of(self, p: Place) -> str | None:
        if p.country_code == "GB":
            return self.countries.of(p.admin1 or "")
        return self.codes.get(p.country_code)


def _ranked(cands: Sequence[Place]) -> tuple[bool, Place] | None:
    """The most populous place, and whether it is clear: alone, CLEAR_MARGIN times the next,
    or (the next's size unknown) at least CITY_MIN."""
    if not cands:
        return None
    cands = sorted(cands, key=lambda p: p.population or 0, reverse=True)
    if len(cands) == 1:
        return True, cands[0]
    pop, runner = cands[0].population or 0, cands[1].population
    return (pop >= CITY_MIN if runner is None else pop >= CLEAR_MARGIN * max(runner, 1)), cands[0]


def pick(places: Sequence[Place], query: str, country: str | None, codes: Codes
         ) -> tuple[str, Place | None]:  # fmt: skip
    """The place of `query`. Prefix matches are dropped (Cesena's search also gives Cesenatico),
    other names kept (Sevilla's gives Seville). With the provider's country: the most populous
    place there, `auto` when clear, else `ambiguous`; none there, the clear place elsewhere
    (`elsewhere`: the label looks wrong, Santo Domingo listed in Spain). With no country: the
    clear place anywhere (`auto`) or the best guess (`ambiguous`). `unresolved`: no place."""
    key = normalize.name_key(query)
    cands = [p for p in places
             if (k := normalize.name_key(p.name)) == key or not k.startswith(key)]  # fmt: skip
    if country is not None:
        got = _ranked([p for p in cands if codes.of(p) == country])
        if got is not None:
            return ("auto" if got[0] else "ambiguous"), got[1]
        got = _ranked(cands)
        return ("elsewhere", got[1]) if got is not None and got[0] else ("unresolved", None)
    got = _ranked(cands)
    if got is None:
        return "unresolved", None
    return ("auto" if got[0] else "ambiguous"), got[1]


def load(path: Path = FILE) -> dict[tuple[str, str], Ground]:
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text()) or {}
    out = {}
    for g in raw.get("grounds") or []:
        x = Ground(**{k: g.get(k) for k in Ground.__dataclass_fields__})
        out[x.key] = x
    return out


def write(grounds: dict[tuple[str, str], Ground], path: Path = FILE) -> None:
    rows: list[dict[str, Any]] = []
    for g in sorted(grounds.values(), key=lambda g: (g.country or "", g.city, g.name)):
        d = {k: v for k, v in asdict(g).items() if v is not None}
        for k in ("latitude", "longitude"):
            if k in d:
                d[k] = round(float(d[k]), 4)
        if "elevation_m" in d:
            d["elevation_m"] = round(float(d["elevation_m"]))
        rows.append(d)
    body = yaml.safe_dump({"grounds": rows}, allow_unicode=True, sort_keys=False, width=200)
    path.write_text(HEADER + body)


def national_grounds(session: Session) -> list[tuple[str, str, str | None, int]]:
    """(name, city, country, matches) of every ground with a national match."""
    rows = host.national_matches(session)
    used = Counter(m.venue_id for m, *_ in rows if m.venue_id is not None)
    V = models.Venue
    out: dict[tuple[str, str], tuple[str | None, int]] = {}
    for part in normalize.chunks(sorted(used)):
        for v in session.scalars(select(V).where(V.venue_id.in_(part))):
            key = (v.name, v.city)
            country = v.provider_country  # geo_country is our own guess (Sevilla: Colombia)
            prev = out.get(key)
            n = used[v.venue_id] + (prev[1] if prev else 0)
            out[key] = (country or (prev[0] if prev else None), n)
    return [(name, city, c, n) for (name, city), (c, n) in out.items()]


def stored_codes(session: Session, store: RawStore) -> Codes:
    """ISO code -> provider name from the newest stored /countries payload."""
    got = host._latest_payloads(session, "/countries")
    rows = host._read(store, got[-1][1]).get("response", []) if got else []
    codes = {str(c["code"]): str(c["name"]) for c in rows if c.get("code") and c.get("name")}
    names = [str(c["name"]) for c in rows if c.get("name")]
    return Codes(codes, host.Countries(names, host.load_aliases()))


Grounds = dict[tuple[str, str], Ground]  # (name, city) -> ground


def locate(session: Session, om: PlaceSource, codes: Codes, known: Grounds
           ) -> tuple[Grounds, Counter[str]]:  # fmt: skip
    """Every national ground placed. A `reviewed` ground in `known` is kept as it is; the rest
    are placed again. Counts by status, and those skipped and why."""
    out = {k: g for k, g in known.items() if g.status == "reviewed"}
    counts: Counter[str] = Counter()
    for name, city, country, _ in national_grounds(session):
        if (name, city) in out:
            counts["kept"] += 1
            continue
        text = city or name
        if not text.strip():
            counts["skipped: no city"] += 1
            continue
        query, places = om.places(session, ALIASES.get(city_query(text), text))
        status, p = pick(places, query, country, codes)
        if p is None and city and re.search(r"\(([^()]+)\)\s*$", name):  # "X (City)"
            query, places = om.places(session, ALIASES.get(city_query(name), name))
            status, p = pick(places, query, country, codes)
        elev = None
        if p is not None:
            elev = p.elevation_m
            if elev is None:
                elev = om.elevation(session, p.latitude, p.longitude)
        out[(name, city)] = (
            Ground(name, city, country, status) if p is None
            else Ground(name, city, country, status, p.name, codes.of(p), p.latitude,
                        p.longitude, elev)
        )  # fmt: skip
        counts[status] += 1
    return out, counts


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m adatta.features.national_grounds")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("locate", help="place every national ground with a known country")
    sub.add_parser("report", help="counts by status, grounds and matches")
    args = ap.parse_args()
    from adatta.adapters.open_meteo import OpenMeteoClient
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.db.session import get_session

    store = make_store(get_settings())
    with get_session() as session:
        if args.cmd == "locate":
            om = OpenMeteoClient(store)
            grounds, counts = locate(session, om, stored_codes(session, store), load())
            session.commit()  # raw payload rows only (principle 4)
            write(grounds)
            print(f"{dict(counts)}; {om.requests_made} Open-Meteo requests; written {FILE}")
        grounds = load()
        matches = Counter[str]()
        for name, city, _, n in national_grounds(session):
            g = grounds.get((name, city))
            matches[g.status if g else "not in the file"] += n
        session.rollback()
    by = Counter(g.status for g in grounds.values())
    print(f"grounds by status {dict(by)}; national matches by status {dict(matches)}")


if __name__ == "__main__":
    main()
