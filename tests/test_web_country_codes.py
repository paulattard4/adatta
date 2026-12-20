"""The dashboard's country codes (web/lib/format.ts) cover every configured country, once each."""

import re
from pathlib import Path

from adatta.config import load_competitions


def _codes() -> dict[str, str]:
    src = Path("web/lib/format.ts").read_text()
    block = src[src.index("const COUNTRY_CODE") : src.index("export const countryCode")]
    return dict(re.findall(r'"?([A-Za-z-]+)"?:\s*"([A-Z]+)"', block))


def test_every_configured_country_has_a_code() -> None:
    files = sorted(Path("config").glob("*competitions.yml")) + sorted(
        Path("config").glob("*history.yml"))  # fmt: skip
    countries = {c.country for f in files for c in load_competitions(str(f))}
    assert countries - set(_codes()) == set()


def test_no_two_countries_share_a_code() -> None:
    codes = list(_codes().values())
    assert sorted({c for c in codes if codes.count(c) > 1}) == []
