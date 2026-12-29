from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    api_football_key: str = ""
    api_football_base_url: str = "https://v3.football.api-sports.io"
    api_football_daily_limit: int = 7500
    api_football_per_minute_limit: int = 300

    database_url: str = "sqlite:///data/dev.sqlite"

    r2_endpoint_url: str = ""
    r2_access_key_id: str = ""
    r2_secret_access_key: str = ""
    r2_bucket: str = "adatta-raw"
    storage_backend: Literal["r2", "local"] = "local"

    alert_webhook_url: str = ""  # Slack-compatible incoming webhook; optional
    # D90: dashboard pages posted to a private Discord channel (incoming webhook), and the
    # time zone their days and kickoffs are shown in (an IANA name, a repository variable)
    dashboard_webhook_url: str = ""
    dashboard_tz: str = "UTC"
    # D124: bookmakers' first odds, posted to a private Discord channel (incoming webhook)
    odds_webhook_url: str = ""
    bets_webhook_url: str = ""  # the bets results channel (owner, 2026-12-29); off when unset
    live_feed: str = "on"  # "off": the API never asks API-Football (the D90 runner)
    monitors: str = ""  # P4-b (D86): "on" sends the data-quality monitors' alerts
    monitors_drift: str = ""  # P4-c (D86): "on" adds the prediction-drift check
    monitors_trend: str = ""  # P4-d (D86): "on" adds the score-trend watch
    adatta_operator: str = "owner"  # D95: who the override log records as applying them
    backup_dir: str = "~/adatta-backups"  # spec §12.4 (docs/RECOVERY.md); outside the repo


@lru_cache
def get_settings() -> Settings:
    return Settings()


class Competition(BaseModel):
    name: str
    country: str
    league_id: int
    level: str
    tier: int | str
    priority: int
    seasons: list[int]
    # False: fixture calendar only (no post-match detail), for competitions loaded as context,
    # e.g. European and League Cup games for congestion (§6.2). Never modelled.
    detail: bool = True
    # National-team competition (spec §10.4, D35 Stage D): its teams are national sides and it
    # is fitted apart from the club model. Sets competition.is_national.
    national: bool = False
    # A knockout id inside a league's pyramid (play-offs, play-outs under their own league id):
    # not a round robin, so the completeness report does not count its rounds.
    knockout: bool = False
    # D119: a women's competition (`women`): the clubs that play in it are women's clubs.
    gender: str = "men"
    # Daily squad lists, one request per team (P3-a): only where something reads them, today the
    # five bundles' leagues (the match page's squad panel; owner, 2026-12-21).
    squads: bool = False
    # D152 (2)(a): fixtures and results only, for a league served from results alone (the second
    # divisions): the daily calendar and the results job, no odds, lineups, injuries, post-match
    # detail or squads, so about 2 requests a day.
    results_only: bool = False
    # With results_only: odds captured too (owner, 2026-12-24, "Now, all 30"), at every timed
    # milestone and the first market, for Edge/CLV evaluation only; still no lineups, so no
    # lineup-confirmed snapshot is expected. About 10 requests a match.
    odds: bool = False


def load_competitions(path: Path | str = "config/competitions.yml") -> list[Competition]:
    raw = yaml.safe_load(Path(path).read_text())
    comps = [Competition(**row) for row in raw["competitions"]]
    return sorted(comps, key=lambda c: (c.priority, c.league_id))
