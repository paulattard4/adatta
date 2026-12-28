"""Minimal schema (spec Phase 0). Every fact row carries source_id and the temporal contract:
event_time, published_at, observed_at, ingested_at, valid_from/valid_to, superseded_at.
Odds live in their own table and are NEVER joined into feature builds.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

BigIntPk = BigInteger().with_variant(Integer, "sqlite")
JsonType = JSON().with_variant(JSONB(), "postgresql")


class Base(DeclarativeBase):
    pass


def _now() -> Any:
    return func.now()


class Temporal:
    """Mixin: temporal data contract columns."""

    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=_now())
    valid_from: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=_now())
    valid_to: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    superseded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Source(Base):
    __tablename__ = "source"
    source_id: Mapped[str] = mapped_column(String(64), primary_key=True)  # e.g. "api_football"
    description: Mapped[str] = mapped_column(String(255), default="")


class Competition(Base):
    __tablename__ = "competition"
    competition_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_id: Mapped[str] = mapped_column(ForeignKey("source.source_id"))
    source_ref: Mapped[str] = mapped_column(String(64))  # provider's league id
    name: Mapped[str] = mapped_column(String(128))
    country: Mapped[str] = mapped_column(String(64))
    level: Mapped[str] = mapped_column(String(32), default="senior")  # senior/u21/u19/reserve...
    is_national: Mapped[bool] = mapped_column(Boolean, default=False)
    tier: Mapped[str] = mapped_column(String(16), default="")
    sport: Mapped[str] = mapped_column(String(32), default="football")
    # D119: its clubs are classed by it (a women's league's clubs are women's clubs)
    gender: Mapped[str] = mapped_column(String(16), default="men", server_default="men")
    __table_args__ = (UniqueConstraint("source_id", "source_ref"),)


class Season(Base):
    __tablename__ = "season"
    season_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    competition_id: Mapped[int] = mapped_column(ForeignKey("competition.competition_id"))
    year: Mapped[int] = mapped_column(Integer)  # season start year
    __table_args__ = (UniqueConstraint("competition_id", "year"),)


class Team(Base):
    __tablename__ = "team"
    team_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_id: Mapped[str] = mapped_column(ForeignKey("source.source_id"))
    source_ref: Mapped[str] = mapped_column(String(64))
    name: Mapped[str] = mapped_column(String(128))
    country: Mapped[str] = mapped_column(String(64), default="")
    team_level: Mapped[str] = mapped_column(String(32), default="senior")  # senior, b, u15-u23
    gender: Mapped[str] = mapped_column(String(16), default="men", server_default="men")
    is_national: Mapped[bool] = mapped_column(Boolean, default=False)
    parent_team_id: Mapped[int | None] = mapped_column(ForeignKey("team.team_id"), nullable=True)
    __table_args__ = (UniqueConstraint("source_id", "source_ref"),)


class Player(Base):
    __tablename__ = "player"
    player_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_id: Mapped[str] = mapped_column(ForeignKey("source.source_id"))
    source_ref: Mapped[str] = mapped_column(String(64))
    name: Mapped[str] = mapped_column(String(128))
    birth_date: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    __table_args__ = (UniqueConstraint("source_id", "source_ref"),)


class Match(Base):
    __tablename__ = "match"
    match_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_id: Mapped[str] = mapped_column(ForeignKey("source.source_id"))
    source_ref: Mapped[str] = mapped_column(String(64))
    season_id: Mapped[int] = mapped_column(ForeignKey("season.season_id"))
    home_team_id: Mapped[int] = mapped_column(ForeignKey("team.team_id"))
    away_team_id: Mapped[int] = mapped_column(ForeignKey("team.team_id"))
    kickoff_time: Mapped[datetime] = mapped_column(DateTime(timezone=True))  # event_time
    neutral: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[str] = mapped_column(String(16), default="scheduled")
    # Provider's stage label ("Regular Season - 12", "Round of 16", "Promotion Play-offs").
    round: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # Venue as last listed by the provider (pre-match, published); changes are in
    # fixture_snapshot. NULL where the provider gives no venue name.
    venue_id: Mapped[int | None] = mapped_column(ForeignKey("venue.venue_id"), nullable=True)
    __table_args__ = (
        UniqueConstraint("source_id", "source_ref"),
        Index("ix_match_kickoff", "kickoff_time"),
    )


class Venue(Temporal, Base):
    """A ground, keyed by the provider's name and city (its venue id is missing on up to 46%
    of 2025/26 fixtures, docs/FEASIBILITY_REGISTER.md 2.8). Coordinates and elevation come
    from Open-Meteo geocoding of the city (static facts, spec §6.2). geocode_status:
    pending (not tried) | auto (one clear match) | ambiguous | unresolved (both need review)
    | reviewed (set from config/venue_overrides.yml). Only auto and reviewed coordinates are
    used for weather."""

    __tablename__ = "venue"
    venue_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_id: Mapped[str] = mapped_column(ForeignKey("source.source_id"))
    source_ref: Mapped[str | None] = mapped_column(String(64), nullable=True)  # provider id
    name: Mapped[str] = mapped_column(String(128))
    city: Mapped[str] = mapped_column(String(128))
    country: Mapped[str] = mapped_column(String(64))  # the competition's country
    # the venue's own country from the provider's /venues (host flag): Cardiff City Stadium
    # is "Wales" here while `country` says "England" (it hosts Championship matches)
    provider_country: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # fallback for the host flag where /venues has no entry: the country of the venue's city
    # from an Open-Meteo place search (adatta/features/host.py); never overrides the above
    geo_country: Mapped[str | None] = mapped_column(String(64), nullable=True)
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    elevation_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    timezone: Mapped[str | None] = mapped_column(String(64), nullable=True)  # IANA name
    geocode_status: Mapped[str] = mapped_column(String(16), default="pending")
    geocode_source: Mapped[str | None] = mapped_column(String(64), nullable=True)
    geocode_match: Mapped[str | None] = mapped_column(String(255), nullable=True)
    geocoded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    __table_args__ = (
        UniqueConstraint("source_id", "name", "city"),
        CheckConstraint(
            "geocode_status IN ('pending', 'auto', 'ambiguous', 'unresolved', 'reviewed')",
            name="ck_venue_geocode_status",
        ),
    )


class TeamHomeVenue(Temporal, Base):
    """A spell at a team's home base (spec Team.home_venue_id, versioned: ground moves and
    shares, docs/FEASIBILITY_REGISTER.md 2.14). Derived from the venues of the team's home
    league fixtures as published by the provider: a run of at least three consecutive home
    fixtures at one venue starts a spell; shorter runs elsewhere are temporary venues and do
    not move the base. valid_from is the spell's first home fixture, valid_to the next
    spell's. A rebuild that changes a team's spells supersedes its old rows (superseded_at)
    rather than deleting them."""

    __tablename__ = "team_home_venue"
    spell_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    team_id: Mapped[int] = mapped_column(ForeignKey("team.team_id"))
    venue_id: Mapped[int] = mapped_column(ForeignKey("venue.venue_id"))
    source_id: Mapped[str] = mapped_column(ForeignKey("source.source_id"))
    n_home_matches: Mapped[int] = mapped_column(Integer)  # league home fixtures in the spell
    __table_args__ = (Index("ix_team_home_venue_team", "team_id", "valid_from"),)


class WeatherSnapshot(Base):
    """An Open-Meteo forecast for one match's venue and kickoff, as issued when captured
    (spec §6.2, §12.2). Pre-match only: a row is usable as of observed_at, and lead_hours
    says how far ahead it was. Summary columns cover the match (kickoff to kickoff + 2 h);
    `hourly` keeps kickoff - 1 h to + 3 h; the full response is in the raw store."""

    __tablename__ = "weather_snapshot"
    snapshot_id: Mapped[int] = mapped_column(BigIntPk, primary_key=True, autoincrement=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("match.match_id"))
    venue_id: Mapped[int] = mapped_column(ForeignKey("venue.venue_id"))
    source_id: Mapped[str] = mapped_column(ForeignKey("source.source_id"))
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=_now())
    kickoff_time: Mapped[datetime] = mapped_column(DateTime(timezone=True))  # as known then
    lead_hours: Mapped[float] = mapped_column(Float)
    latitude: Mapped[float] = mapped_column(Float)
    longitude: Mapped[float] = mapped_column(Float)
    temperature_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    precipitation_mm: Mapped[float | None] = mapped_column(Float, nullable=True)
    wind_speed_kmh: Mapped[float | None] = mapped_column(Float, nullable=True)
    hourly: Mapped[dict[str, Any]] = mapped_column(JsonType)
    storage_key: Mapped[str] = mapped_column(String(255))
    __table_args__ = (Index("ix_weather_snapshot_match", "match_id", "observed_at"),)


class MatchResult(Temporal, Base):
    """Versioned result facts: corrections supersede earlier rows rather than overwrite."""

    __tablename__ = "match_result"
    result_id: Mapped[int] = mapped_column(BigIntPk, primary_key=True, autoincrement=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("match.match_id"))
    source_id: Mapped[str] = mapped_column(ForeignKey("source.source_id"))
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Spec §4.4: normal time, extra time and shootout are separate facts. Layer 2 trains on
    # normal-time goals only; ET goals (ET-only, not cumulative) feed the ET sub-model.
    home_goals_ht: Mapped[int | None] = mapped_column(Integer, nullable=True)
    away_goals_ht: Mapped[int | None] = mapped_column(Integer, nullable=True)
    home_goals_nt: Mapped[int | None] = mapped_column(Integer, nullable=True)
    away_goals_nt: Mapped[int | None] = mapped_column(Integer, nullable=True)
    home_goals_et: Mapped[int | None] = mapped_column(Integer, nullable=True)
    away_goals_et: Mapped[int | None] = mapped_column(Integer, nullable=True)
    home_pens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    away_pens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Where the 90' score came from: "provider" (the fixture's score fields) or "events" (the
    # stored detail's goal events, Stage A A0; adatta/adapters/detail_store.py).
    nt_basis: Mapped[str] = mapped_column(String(16), default="provider", server_default="provider")
    __table_args__ = (Index("ix_match_result_match", "match_id", "superseded_at"),)


class RawPayload(Base):
    """Index of raw provider payloads stored in the object store."""

    __tablename__ = "raw_payload"
    payload_id: Mapped[int] = mapped_column(BigIntPk, primary_key=True, autoincrement=True)
    source_id: Mapped[str] = mapped_column(ForeignKey("source.source_id"))
    endpoint: Mapped[str] = mapped_column(String(128))
    params: Mapped[dict[str, Any]] = mapped_column(JsonType)
    storage_key: Mapped[str] = mapped_column(String(512))
    content_hash: Mapped[str] = mapped_column(String(64))
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=_now())
    __table_args__ = (UniqueConstraint("storage_key"),)


CAPABILITY_STATUSES = ("available", "partial", "absent", "unknown")


class CompetitionSourceCapability(Base):
    """Temporal capability facts (spec §3.4): what a source provides per competition-season.

    A row is open while valid_to is NULL. A re-audit that confirms the same status only bumps
    last_audited_at; a changed status closes the open row and opens a new one (never overwrite).
    coverage_ratio is NULL when status is 'unknown' (nothing observable to measure).
    """

    __tablename__ = "competition_source_capability"
    capability_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    competition_id: Mapped[int] = mapped_column(ForeignKey("competition.competition_id"))
    season_id: Mapped[int] = mapped_column(ForeignKey("season.season_id"))
    source_id: Mapped[str] = mapped_column(ForeignKey("source.source_id"))
    capability: Mapped[str] = mapped_column(String(64))  # has_lineups, has_xg, ...
    coverage_ratio: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(16))  # one of CAPABILITY_STATUSES
    valid_from: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    valid_to: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_audited_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        UniqueConstraint("competition_id", "season_id", "source_id", "capability", "valid_from"),
        CheckConstraint(
            "status IN ('available', 'partial', 'absent', 'unknown')", name="ck_capability_status"
        ),
        Index("ix_capability_lookup", "competition_id", "season_id", "capability", "valid_to"),
    )


class OddsCapture(Base):
    """One row per (match, milestone kind): was the market captured, missed, or not offered?

    Evaluation-only (spec §15). The full provider payload is in the raw store under
    storage_key; odds_snapshot holds the normalised subset. Never joined into feature builds.
    """

    __tablename__ = "odds_capture"
    capture_id: Mapped[int] = mapped_column(BigIntPk, primary_key=True, autoincrement=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("match.match_id"))
    source_id: Mapped[str] = mapped_column(ForeignKey("source.source_id"))
    snapshot_kind: Mapped[str] = mapped_column(String(16))  # see capture.snapshots.KINDS
    # captured / missed (our poller failed) / no_market (provider offered no odds) /
    # not_published (lineup never published, so the lineup-kind capture could not happen)
    status: Mapped[str] = mapped_column(String(16))
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=_now())
    storage_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    n_bookmakers: Mapped[int] = mapped_column(Integer, default=0)
    __table_args__ = (UniqueConstraint("match_id", "snapshot_kind"),)


class OddsSnapshot(Base):
    """Evaluation-only. Never a model feature. Normalised prices for one capture."""

    __tablename__ = "odds_snapshot"
    snapshot_id: Mapped[int] = mapped_column(BigIntPk, primary_key=True, autoincrement=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("match.match_id"))
    source_id: Mapped[str] = mapped_column(ForeignKey("source.source_id"))
    capture_id: Mapped[int | None] = mapped_column(
        ForeignKey("odds_capture.capture_id"), nullable=True
    )
    bookmaker: Mapped[str] = mapped_column(String(64))
    market: Mapped[str] = mapped_column(String(32))  # 1X2, OU, BTTS
    line: Mapped[float | None] = mapped_column(Float, nullable=True)  # 2.5 for OU
    selection: Mapped[str] = mapped_column(String(32))
    decimal_odds: Mapped[float] = mapped_column(Float)
    snapshot_kind: Mapped[str] = mapped_column(String(16))
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=_now())
    __table_args__ = (Index("ix_odds_match_kind", "match_id", "snapshot_kind"),)


class OddsSummary(Base):
    """Evaluation-only (spec §15; D81). Never a model feature. Per capture and selection of
    a served market beyond odds_snapshot's three: the bookmakers quoting the whole market,
    their mean margin-free probability, their mean and best quoted odds, and Pinnacle's
    (the sharp book) where it quotes. Every bookmaker's price stays in the raw payload."""

    __tablename__ = "odds_summary"
    summary_id: Mapped[int] = mapped_column(BigIntPk, primary_key=True, autoincrement=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("match.match_id"))
    source_id: Mapped[str] = mapped_column(ForeignKey("source.source_id"))
    capture_id: Mapped[int] = mapped_column(ForeignKey("odds_capture.capture_id"))
    snapshot_kind: Mapped[str] = mapped_column(String(16))
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=_now())
    market: Mapped[str] = mapped_column(String(16))
    line: Mapped[float | None] = mapped_column(Float, nullable=True)
    selection: Mapped[str] = mapped_column(String(16))
    books: Mapped[int] = mapped_column(Integer)
    fair_p: Mapped[float] = mapped_column(Float)
    odds_mean: Mapped[float] = mapped_column(Float)
    odds_best: Mapped[float] = mapped_column(Float)
    sharp_odds: Mapped[float | None] = mapped_column(Float, nullable=True)
    sharp_p: Mapped[float | None] = mapped_column(Float, nullable=True)
    __table_args__ = (
        UniqueConstraint("capture_id", "market", "line", "selection"),
        Index("ix_odds_summary_match", "match_id"),
    )


class FixtureSnapshot(Base):
    """Fixture-calendar snapshots: appended only when kickoff/status/referee/venue changes."""

    __tablename__ = "fixture_snapshot"
    snapshot_id: Mapped[int] = mapped_column(BigIntPk, primary_key=True, autoincrement=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("match.match_id"))
    source_id: Mapped[str] = mapped_column(ForeignKey("source.source_id"))
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=_now())
    kickoff_time: Mapped[datetime] = mapped_column(DateTime(timezone=True))  # event_time
    status: Mapped[str] = mapped_column(String(16))
    referee: Mapped[str | None] = mapped_column(String(128), nullable=True)
    venue_ref: Mapped[str | None] = mapped_column(String(64), nullable=True)
    round: Mapped[str | None] = mapped_column(String(128), nullable=True)
    __table_args__ = (Index("ix_fixture_snapshot_match", "match_id", "observed_at"),)


class PlayerStatusSnapshot(Temporal, Base):
    """Spec §7.1: per-player availability as of a date. Open while valid_to is NULL; a change
    closes the open row and opens a new one. expected_return stays NULL for API-Football
    (verified unavailable, docs/SOURCE_FEASIBILITY.md)."""

    __tablename__ = "player_status_snapshot"
    status_id: Mapped[int] = mapped_column(BigIntPk, primary_key=True, autoincrement=True)
    player_id: Mapped[int] = mapped_column(ForeignKey("player.player_id"))
    team_id: Mapped[int] = mapped_column(ForeignKey("team.team_id"))
    match_id: Mapped[int | None] = mapped_column(ForeignKey("match.match_id"), nullable=True)
    source_id: Mapped[str] = mapped_column(ForeignKey("source.source_id"))
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    status: Mapped[str] = mapped_column(String(32))  # missing / questionable
    reason: Mapped[str | None] = mapped_column(String(128), nullable=True)
    expected_return: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    competition_eligible: Mapped[bool] = mapped_column(Boolean, default=True)
    __table_args__ = (Index("ix_player_status_open", "player_id", "match_id", "valid_to"),)


class LineupSnapshot(Base):
    """Confirmed lineup as first seen before kickoff (observed_at gives its pre-match timing)."""

    __tablename__ = "lineup_snapshot"
    lineup_id: Mapped[int] = mapped_column(BigIntPk, primary_key=True, autoincrement=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("match.match_id"))
    team_id: Mapped[int] = mapped_column(ForeignKey("team.team_id"))
    source_id: Mapped[str] = mapped_column(ForeignKey("source.source_id"))
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=_now())
    formation: Mapped[str | None] = mapped_column(String(16), nullable=True)
    coach_ref: Mapped[str | None] = mapped_column(String(64), nullable=True)
    coach_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    starters: Mapped[list[dict[str, Any]]] = mapped_column(JsonType)
    substitutes: Mapped[list[dict[str, Any]]] = mapped_column(JsonType)
    __table_args__ = (UniqueConstraint("match_id", "team_id"),)


class CaptureLog(Base):
    """One row per capture job run/scope: proves a feed was polled (so absence = no change),
    records quota use per job (spec §4.2 rule 4), and carries missed-capture events."""

    __tablename__ = "capture_log"
    log_id: Mapped[int] = mapped_column(BigIntPk, primary_key=True, autoincrement=True)
    job: Mapped[str] = mapped_column(String(32))  # calendar / status / odds / lineups
    scope: Mapped[str] = mapped_column(String(64))  # league id or match id
    run_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    outcome: Mapped[str] = mapped_column(String(16))  # ok / missed / error
    requests: Mapped[int] = mapped_column(Integer, default=0)
    detail: Mapped[str] = mapped_column(String(500), default="")
    __table_args__ = (Index("ix_capture_log_job", "job", "scope", "run_at"),)


class BackfillJob(Base):
    """Resumable, idempotent backfill queue: one row per (source, competition ref, season)."""

    __tablename__ = "backfill_job"
    job_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_id: Mapped[str] = mapped_column(ForeignKey("source.source_id"))
    source_ref: Mapped[str] = mapped_column(String(64))
    season_year: Mapped[int] = mapped_column(Integer)
    priority: Mapped[int] = mapped_column(Integer, default=5)
    # pending -> fixtures (calendar + results ingested) -> done (detail stored); or failed
    status: Mapped[str] = mapped_column(String(16), default="pending")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=_now())
    requests: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    n_fixtures: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error: Mapped[str | None] = mapped_column(String(500), nullable=True)
    __table_args__ = (UniqueConstraint("source_id", "source_ref", "season_year"),)


class MatchDetail(Base):
    """Which post-match detail (lineups, events, statistics, player stats) is stored for a
    match. The payload itself stays in the raw store (principle 4); this row says where, and
    which capabilities it carries, so detail can be normalised later without re-fetching."""

    __tablename__ = "match_detail"
    match_id: Mapped[int] = mapped_column(ForeignKey("match.match_id"), primary_key=True)
    source_id: Mapped[str] = mapped_column(ForeignKey("source.source_id"))
    storage_key: Mapped[str] = mapped_column(String(255))
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    flags: Mapped[dict[str, Any]] = mapped_column(JsonType)  # capability -> present


# --------------------------------------------------------------------------- spec §3.5 Phase 0
# Built now because retrofitting them is a redo (§19.2 step 2), even where nothing writes
# them yet: bundles, registrations, overrides, and the run / projection manifest tables.


class CompetitionBundle(Base):
    """A group of competitions onboarded and maintained together (§3.1, §19.1), e.g. a top
    flight and its feeder, fitted jointly so promoted teams carry their strength across."""

    __tablename__ = "competition_bundle"
    bundle_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(64), unique=True)


class CompetitionBundleMember(Base):
    __tablename__ = "competition_bundle_member"
    bundle_id: Mapped[int] = mapped_column(
        ForeignKey("competition_bundle.bundle_id"), primary_key=True
    )
    competition_id: Mapped[int] = mapped_column(
        ForeignKey("competition.competition_id"), primary_key=True
    )
    position: Mapped[int] = mapped_column(Integer)  # 0 = reference league (top flight)


class PlayerRegistration(Temporal, Base):
    """Which team (and so which level) a player is registered with, over time (§3.2).
    A player can hold several registrations in one season at different levels.

    Built from the daily squad list (Phase 3, P3-a): a spell opens when the player is first
    listed (valid_from = the response time) and closes when they are no longer listed
    (valid_to); a changed number or position supersedes the spell. History starts with the
    capture; the provider gives only the current squad."""

    __tablename__ = "player_registration"
    registration_id: Mapped[int] = mapped_column(BigIntPk, primary_key=True, autoincrement=True)
    player_id: Mapped[int] = mapped_column(ForeignKey("player.player_id"))
    team_id: Mapped[int] = mapped_column(ForeignKey("team.team_id"))
    source_id: Mapped[str] = mapped_column(ForeignKey("source.source_id"))
    shirt_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    position: Mapped[str | None] = mapped_column(String(16), nullable=True)
    __table_args__ = (
        Index("ix_registration_player", "player_id", "valid_from"),
        Index("ix_registration_team_open", "team_id", "valid_to"),
    )


class OverrideParametric(Base):
    """Parametric scale factor (§8.5): an extra log-space term applied at simulation time
    only. Stored inference and source data are never modified; revoking sets revoked_at."""

    __tablename__ = "override_parametric"
    override_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("match.match_id"))
    entity_type: Mapped[str] = mapped_column(String(16))  # team / player
    entity_id: Mapped[int] = mapped_column(Integer)
    attribute: Mapped[str] = mapped_column(String(64))  # e.g. attack, defence, minutes
    mode: Mapped[str] = mapped_column(String(16))  # additive / multiplicative
    value: Mapped[float] = mapped_column(Float)
    applied_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    applied_by: Mapped[str] = mapped_column(String(64))
    note: Mapped[str] = mapped_column(String(500), default="")
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    __table_args__ = (
        CheckConstraint("entity_type IN ('team', 'player')", name="ck_override_param_entity"),
        CheckConstraint("mode IN ('additive', 'multiplicative')", name="ck_override_param_mode"),
        Index("ix_override_param_match", "match_id"),
    )


class OverrideStructural(Base):
    """Structural override (§8.5): replaces a scraped or inferred field for an upcoming match
    (availability, formation, lineup slot, referee, weather, venue, competition_eligible,
    call-up status). Read at simulation time with precedence explicit override > inferred
    value; the underlying data is never mutated."""

    __tablename__ = "override_structural"
    override_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("match.match_id"))
    entity_type: Mapped[str] = mapped_column(String(32))  # player / team / referee / venue / ...
    entity_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    field: Mapped[str] = mapped_column(String(64))
    value: Mapped[Any] = mapped_column(JsonType)
    applied_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    applied_by: Mapped[str] = mapped_column(String(64))
    why: Mapped[str] = mapped_column(String(500), default="")
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    __table_args__ = (Index("ix_override_struct_match", "match_id"),)


class OverrideEvent(Base):
    """D95 (§8.5, §16.4): the override audit log. One row per add and per revoke, with who,
    when and why; append-only (the override tables keep only `revoked_at`)."""

    __tablename__ = "override_event"
    override_event_id: Mapped[int] = mapped_column(BigIntPk, primary_key=True,
                                                   autoincrement=True)  # fmt: skip
    match_id: Mapped[int] = mapped_column(ForeignKey("match.match_id"))
    kind: Mapped[str] = mapped_column(String(16))  # parametric / structural
    override_id: Mapped[int] = mapped_column(Integer)
    action: Mapped[str] = mapped_column(String(8))  # add / revoke
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    who: Mapped[str] = mapped_column(String(64))
    why: Mapped[str] = mapped_column(String(500), default="")
    __table_args__ = (
        CheckConstraint("kind IN ('parametric', 'structural')", name="ck_override_event_kind"),
        CheckConstraint("action IN ('add', 'revoke')", name="ck_override_event_action"),
        Index("ix_override_event_match", "match_id"),
    )


class OverrideProjection(Base):
    """D95 (§8.5, §16.4): one match's forecast re-simulated with its active overrides from
    the refit draws behind a stored milestone forecast (`base_projection_run_id`,
    `milestone`). Kept apart from market_projection so no evaluation reader (edge test,
    played view, monitors) can pick it up; append-only. `markets` holds
    [market, line, selection, p, lo, hi] rows; `terms` the override's log-space term per
    side as [mean, lo, hi]."""

    __tablename__ = "override_projection"
    override_projection_id: Mapped[int] = mapped_column(BigIntPk, primary_key=True,
                                                        autoincrement=True)  # fmt: skip
    match_id: Mapped[int] = mapped_column(ForeignKey("match.match_id"))
    base_projection_run_id: Mapped[int] = mapped_column(
        ForeignKey("projection_run.projection_run_id"))  # fmt: skip
    milestone: Mapped[str] = mapped_column(String(16))
    model_run_id: Mapped[int] = mapped_column(Integer)
    override_set_hash: Mapped[str] = mapped_column(String(64))
    override_ids: Mapped[dict[str, Any]] = mapped_column(JsonType)
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    git_commit: Mapped[str] = mapped_column(String(64))
    terms: Mapped[dict[str, Any]] = mapped_column(JsonType)
    markets: Mapped[list[Any]] = mapped_column(JsonType)
    __table_args__ = (
        UniqueConstraint("match_id", "base_projection_run_id", "milestone", "override_set_hash"),
        Index("ix_override_projection_match", "match_id"),
    )


class ModelRun(Base):
    """One fit (or backtest) of one model component, with its reproducibility manifest
    (§14.8). Experiment tracking starts as this Postgres table."""

    __tablename__ = "model_run"
    model_run_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_name: Mapped[str] = mapped_column(String(64))  # e.g. dixon_coles_static
    component: Mapped[str] = mapped_column(String(32))  # phase1a / layer2 / layer5 ...
    status: Mapped[str] = mapped_column(String(16))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    as_of: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    window: Mapped[str] = mapped_column(String(16), default="")  # dev / holdout / live / fit
    git_commit: Mapped[str] = mapped_column(String(64))
    config_hash: Mapped[str] = mapped_column(String(64))
    lockfile_hash: Mapped[str] = mapped_column(String(64))
    data_snapshot_hash: Mapped[str] = mapped_column(String(64))
    seed: Mapped[int] = mapped_column(Integer)
    trace_path: Mapped[str | None] = mapped_column(String(255), nullable=True)
    report_path: Mapped[str | None] = mapped_column(String(255), nullable=True)
    backtest_scores: Mapped[dict[str, Any]] = mapped_column(JsonType, default=dict)
    manifest: Mapped[dict[str, Any]] = mapped_column(JsonType, default=dict)
    __table_args__ = (
        CheckConstraint(
            "status IN ('running', 'ok', 'failed', 'challenger', 'champion', 'rejected', "
            "'retired', 'provisional')",  # provisional: D158 part 2 (migration 0031)
            name="ck_model_run_status",
        ),
    )


class ProjectionRun(Base):
    """One batch of published projections and everything needed to explain them later:
    "why did this projection say 64%" must be answerable months on (§14.8)."""

    __tablename__ = "projection_run"
    projection_run_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    as_of: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    git_commit: Mapped[str] = mapped_column(String(64))
    lockfile_hash: Mapped[str] = mapped_column(String(64))
    config_hash: Mapped[str] = mapped_column(String(64))
    component_versions: Mapped[dict[str, Any]] = mapped_column(JsonType)  # layer -> model_run
    q_league_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    training_snapshot_hash: Mapped[str] = mapped_column(String(64))
    source_snapshot_ids: Mapped[dict[str, Any]] = mapped_column(JsonType, default=dict)
    override_set_hash: Mapped[str] = mapped_column(String(64))
    seed: Mapped[int] = mapped_column(Integer)


class MarketProjection(Base):
    """A model probability for one match x market x selection at one milestone (§3.1, §15).
    Odds live in odds_snapshot and are compared downstream; they never feed this table."""

    __tablename__ = "market_projection"
    projection_id: Mapped[int] = mapped_column(BigIntPk, primary_key=True, autoincrement=True)
    projection_run_id: Mapped[int] = mapped_column(ForeignKey("projection_run.projection_run_id"))
    match_id: Mapped[int] = mapped_column(ForeignKey("match.match_id"))
    milestone: Mapped[str] = mapped_column(String(16))  # initial / T-7d / ... / close
    market_type: Mapped[str] = mapped_column(String(16))  # 1X2 / OU / BTTS ...
    line: Mapped[float | None] = mapped_column(Float, nullable=True)
    selection: Mapped[str] = mapped_column(String(32))
    probability: Mapped[float] = mapped_column(Float)
    interval_lo: Mapped[float | None] = mapped_column(Float, nullable=True)
    interval_hi: Mapped[float | None] = mapped_column(Float, nullable=True)
    # D158: checked / not_checked / failed when written (adatta.sim.market_status); null on
    # rows written before D158, all of them checked markets
    status: Mapped[str | None] = mapped_column(String(16), nullable=True)
    # D157 served: null for posterior draws' ranges, "drift" for a point fit's drift ranges
    # (adatta.model.ranges_live; 1X2 only, checked on past seasons, live check July 2027)
    interval_kind: Mapped[str | None] = mapped_column(String(16), nullable=True)
    __table_args__ = (
        CheckConstraint("probability >= 0 AND probability <= 1", name="ck_projection_prob"),
        Index("ix_projection_match", "match_id", "milestone"),
    )


class LineupProjection(Base):
    """P3-b's projected selection and minutes for one player of an upcoming fixture, as of
    `as_of` (docs/DASHBOARD_TASKS.md, projected lineups). Append-only: a later run adds rows
    and never edits earlier ones, so what was shown can be scored. No odds, no injury input
    (P3-b uses neither); `refit_key` names the serving refit's stored draws."""

    __tablename__ = "lineup_projection"
    lineup_projection_id: Mapped[int] = mapped_column(BigIntPk, primary_key=True,
                                                      autoincrement=True)  # fmt: skip
    match_id: Mapped[int] = mapped_column(ForeignKey("match.match_id"))
    team_id: Mapped[int] = mapped_column(ForeignKey("team.team_id"))
    player_id: Mapped[int] = mapped_column(ForeignKey("player.player_id"))
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    as_of: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    refit_key: Mapped[str] = mapped_column(String(255))
    refit_as_of: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    pos: Mapped[str] = mapped_column(String(4))  # G / D / M / F / U (the player's usual line)
    p_start: Mapped[float] = mapped_column(Float)
    p_bench: Mapped[float] = mapped_column(Float)
    p_out: Mapped[float] = mapped_column(Float)
    emin_start: Mapped[float] = mapped_column(Float)  # expected minutes given a start
    emin_bench: Mapped[float] = mapped_column(Float)  # expected minutes given the bench
    emin: Mapped[float] = mapped_column(Float)  # expected minutes overall
    # P3-f shadow (docs/PHASE3_TASKS.md): the injury feed's status as of `as_of`, the live
    # shares rho as of then, and P3-f's probabilities. Not shown before P3-f passes live.
    status: Mapped[str | None] = mapped_column(String(16), nullable=True)
    rho_missing: Mapped[float | None] = mapped_column(Float, nullable=True)
    rho_questionable: Mapped[float | None] = mapped_column(Float, nullable=True)
    p_start_f: Mapped[float | None] = mapped_column(Float, nullable=True)
    p_bench_f: Mapped[float | None] = mapped_column(Float, nullable=True)
    p_out_f: Mapped[float | None] = mapped_column(Float, nullable=True)
    __table_args__ = (
        CheckConstraint("p_start >= 0 AND p_start <= 1", name="ck_lineup_proj_start"),
        Index("ix_lineup_projection_match", "match_id", "generated_at"),
    )


class FormationProjection(Base):
    """P3-h (docs/PHASE3_TASKS.md): P3-c's formation distribution for one team of an
    upcoming fixture as of `as_of`, and the pitch shown with it: the team's last lineup in
    the pitch formation as of then (history, not a forecast of who starts). Append-only,
    like lineup_projection. P3-c is served with opponent tier unknown (amendment 1); no
    odds."""

    __tablename__ = "formation_projection"
    formation_projection_id: Mapped[int] = mapped_column(BigIntPk, primary_key=True,
                                                         autoincrement=True)  # fmt: skip
    match_id: Mapped[int] = mapped_column(ForeignKey("match.match_id"))
    team_id: Mapped[int] = mapped_column(ForeignKey("team.team_id"))
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    as_of: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    refit_key: Mapped[str] = mapped_column(String(255))
    refit_as_of: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    probs: Mapped[dict[str, Any]] = mapped_column(JsonType)  # formation -> probability
    pitch_formation: Mapped[str] = mapped_column(String(16))  # the most likely named one
    last_match_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    last_kickoff: Mapped[datetime | None] = mapped_column(DateTime(timezone=True),
                                                          nullable=True)  # fmt: skip
    positional: Mapped[bool] = mapped_column(Boolean, default=False)  # full codes vs lines
    slots: Mapped[list[Any] | None] = mapped_column(JsonType, nullable=True)  # [{code, player_id}]
    # P3-h2 (D64), shadow: the pitch with players the feed lists as out replaced
    slots_replaced: Mapped[list[Any] | None] = mapped_column(JsonType, nullable=True)
    replacements: Mapped[int | None] = mapped_column(Integer, nullable=True)
    __table_args__ = (Index("ix_formation_projection_match", "match_id", "generated_at"),)


class LineupJShadow(Base):
    """P3-j step 3 (docs/PHASE3_TASKS.md, D65): J's shadow forecast of one bundle league
    fixture and, beside it, P's from the passing refit of the same as-of time (comparator
    (a)), at lineups known (`lk`, from the announced XIs) and at T-24h (`24`, P3-b's
    projected XIs). Append-only, one row per match x horizon x model; never shown (the API
    does not read it) until the live verdict. `matrix` is the posterior-mean 90' score
    matrix, row-major; no odds."""

    __tablename__ = "lineup_j_shadow"
    lineup_j_shadow_id: Mapped[int] = mapped_column(BigIntPk, primary_key=True,
                                                    autoincrement=True)  # fmt: skip
    match_id: Mapped[int] = mapped_column(ForeignKey("match.match_id"))
    horizon: Mapped[str] = mapped_column(String(4))  # lk / 24
    model: Mapped[str] = mapped_column(String(8))  # J / P
    model_run_id: Mapped[int] = mapped_column(Integer)
    refit_as_of: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    lineup_seen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True),
                                                            nullable=True)  # fmt: skip
    signals: Mapped[dict[str, Any]] = mapped_column(JsonType)
    matrix: Mapped[list[float]] = mapped_column(JsonType)
    p_home: Mapped[float] = mapped_column(Float)
    p_draw: Mapped[float] = mapped_column(Float)
    p_away: Mapped[float] = mapped_column(Float)
    __table_args__ = (UniqueConstraint("match_id", "horizon", "model"),)


class CardsShadow(Base):
    """P3b-6 / D74 revised: the cards model's shadow forecast of one bundle league fixture at
    one milestone (docs/PHASE3B_TASKS.md), from the latest passing live cards refit, with
    B_clim's beside it for the season-end live window (config/cards_live_gate.yml).
    Append-only, once per match x milestone; never shown (the API does not read it); no
    odds."""

    __tablename__ = "cards_shadow"
    cards_shadow_id: Mapped[int] = mapped_column(BigIntPk, primary_key=True, autoincrement=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("match.match_id"))
    milestone: Mapped[str] = mapped_column(String(16))
    model_run_id: Mapped[int] = mapped_column(Integer)
    refit_as_of: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    variant: Mapped[str] = mapped_column(String(4))
    referee: Mapped[str | None] = mapped_column(String(128), nullable=True)
    referee_known: Mapped[bool] = mapped_column(Boolean)
    total: Mapped[list[float]] = mapped_column(JsonType)  # mean P(total = k), k = 0..40
    p_over: Mapped[dict[str, Any]] = mapped_column(JsonType)  # line -> [mean, 5th, 95th]
    expected: Mapped[float] = mapped_column(Float)
    clim_total: Mapped[list[float]] = mapped_column(JsonType)  # B_clim's, the same refit
    __table_args__ = (UniqueConstraint("match_id", "milestone"),)


class NationalShadow(Base):
    """A challenger to the served national model in shadow before its live window (D126 first,
    config/national_travel_gate.yml): for one national match at one horizon, the challenger's
    forecast and, beside it, the served model's from its live refit of the same as-of time.
    Append-only, one row per match x challenger x horizon x arm; never shown (the API does not
    read it) until the live verdict. `covariates` holds what the challenger adds (D126: the
    trips and x); `matrix` is the posterior-mean 90' score matrix, row-major; no odds."""

    __tablename__ = "national_shadow"
    national_shadow_id: Mapped[int] = mapped_column(BigIntPk, primary_key=True,
                                                    autoincrement=True)  # fmt: skip
    match_id: Mapped[int] = mapped_column(ForeignKey("match.match_id"))
    challenger: Mapped[str] = mapped_column(String(16))  # travel
    horizon: Mapped[str] = mapped_column(String(8))  # T-24h
    arm: Mapped[str] = mapped_column(String(16))  # the challenger's name, or served
    model_run_id: Mapped[int] = mapped_column(Integer)
    refit_as_of: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    covariates: Mapped[dict[str, Any]] = mapped_column(JsonType)
    matrix: Mapped[list[float]] = mapped_column(JsonType)
    p_home: Mapped[float] = mapped_column(Float)
    p_draw: Mapped[float] = mapped_column(Float)
    p_away: Mapped[float] = mapped_column(Float)
    __table_args__ = (UniqueConstraint("match_id", "challenger", "horizon", "arm"),)


class C2LaplaceShadow(Base):
    """D125 (config/c2_laplace_gate.yml): for one in-scope fixture of an eight C2 top flight at
    one milestone, the Laplace draws' matrix (arm laplace, 1X2 kept) and, beside it, the point
    fit's (arm point) from the same served Phase 1a refit. Append-only, one row per match x
    milestone x arm; never shown (the API does not read it) until the live reading. `matrix`
    is the 90' score matrix to the C2 cap, row-major; no odds."""

    __tablename__ = "c2_laplace_shadow"
    c2_laplace_shadow_id: Mapped[int] = mapped_column(BigIntPk, primary_key=True,
                                                      autoincrement=True)  # fmt: skip
    match_id: Mapped[int] = mapped_column(ForeignKey("match.match_id"))
    milestone: Mapped[str] = mapped_column(String(16))
    arm: Mapped[str] = mapped_column(String(8))  # laplace / point
    league_id: Mapped[int] = mapped_column(Integer)
    model_run_id: Mapped[int] = mapped_column(Integer)  # the c2 refit, or its draws' row
    refit_as_of: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    warm: Mapped[bool] = mapped_column(Boolean)
    matrix: Mapped[list[float]] = mapped_column(JsonType)
    p_home: Mapped[float] = mapped_column(Float)
    p_draw: Mapped[float] = mapped_column(Float)
    p_away: Mapped[float] = mapped_column(Float)
    p_over25: Mapped[float] = mapped_column(Float)
    p_btts: Mapped[float] = mapped_column(Float)
    __table_args__ = (UniqueConstraint("match_id", "milestone", "arm"),)


class GoalWalkShadow(Base):
    """D137 (register O33, config/goal_walk_gate.yml): for one warm-or-cold league fixture of
    the five bundles at T-24h, W2's matrix (arm W2, from its live refit of the served refit's
    as-of time) and, beside it, the served one (arm served: P's latest passing live refit, as
    serving projects it then). Append-only, one row per match x milestone x arm; never shown
    (the API does not read it) until a look is read. `matrix` is the 90' score matrix,
    row-major; no odds."""

    __tablename__ = "goal_walk_shadow"
    goal_walk_shadow_id: Mapped[int] = mapped_column(BigIntPk, primary_key=True,
                                                     autoincrement=True)  # fmt: skip
    match_id: Mapped[int] = mapped_column(ForeignKey("match.match_id"))
    milestone: Mapped[str] = mapped_column(String(16))
    arm: Mapped[str] = mapped_column(String(8))  # W2 / served
    league_id: Mapped[int] = mapped_column(Integer)
    model_run_id: Mapped[int] = mapped_column(Integer)
    refit_as_of: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    warm: Mapped[bool] = mapped_column(Boolean)
    matrix: Mapped[list[float]] = mapped_column(JsonType)
    p_home: Mapped[float] = mapped_column(Float)
    p_draw: Mapped[float] = mapped_column(Float)
    p_away: Mapped[float] = mapped_column(Float)
    p_over25: Mapped[float] = mapped_column(Float)
    p_btts: Mapped[float] = mapped_column(Float)
    __table_args__ = (UniqueConstraint("match_id", "milestone", "arm"),)


class UefaTrial(Base):
    """D111: a trial forecast of one UEFA match at one milestone, from C1 v2 or v3 (not promoted:
    O4 judges it) and both sides' serving refits. Shown with a "Trial" mark only. Apart from
    market_projection so that Bets, Edge, the live record, the monitors and every score of
    the served forecasts can't see it; nothing that scores forecasts may read it (a test).
    Append-only, once per match x milestone; no odds."""

    __tablename__ = "uefa_trial"
    uefa_trial_id: Mapped[int] = mapped_column(BigIntPk, primary_key=True, autoincrement=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("match.match_id"))
    milestone: Mapped[str] = mapped_column(String(16))
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    model_run_id: Mapped[int] = mapped_column(Integer)  # the fit
    fit_as_of: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    # side -> {bundle, model_run_id, as_of}: the league refit its strength came from
    refits: Mapped[dict[str, Any]] = mapped_column(JsonType)
    # [market, line, selection, mean, 5th, 95th] per selection
    selections: Mapped[list[Any]] = mapped_column(JsonType)
    # {cells: [[[mean, 5th, 95th]]], rest: [...], tail}: the score matrix as the page shows it
    matrix: Mapped[dict[str, Any]] = mapped_column(JsonType)
    __table_args__ = (UniqueConstraint("match_id", "milestone"),)


class TieTrial(Base):
    """D131: a trial P(advance) of one club knockout tie (a domestic cup's, from the served
    model's matrices; a UEFA one's, from C1 v3's), with Stage B's B3 extra time and shoot-out.
    Written for the tie's next leg whenever its stage (single match, before leg 1, between
    legs) or its inputs change. Shown with a "Trial" mark only; apart from market_projection
    so that Bets, Edge, the live record, the monitors and every score of the served forecasts
    can't see it, and nothing that scores forecasts may read it (a test): the cups' test is
    O5, read once after 2027-06-15. Append-only; no odds."""

    __tablename__ = "tie_trial"
    tie_trial_id: Mapped[int] = mapped_column(BigIntPk, primary_key=True, autoincrement=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("match.match_id"))  # the next leg
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    kind: Mapped[str] = mapped_column(String(8))  # cup | uefa
    stage: Mapped[str] = mapped_column(String(16))  # single | before_leg1 | between_legs
    team_a: Mapped[int] = mapped_column(Integer)  # home side of the single match or leg 1
    team_b: Mapped[int] = mapped_column(Integer)
    # the fits the legs' matrices came from: {bundle, model_run_id, as_of} or C1's fit and refits
    inputs: Mapped[dict[str, Any]] = mapped_column(JsonType)
    # {"a": [mean, 5th, 95th], "b": [...], "path": {"a_90": [...], ..., "b_pens": [...]}}
    probs: Mapped[dict[str, Any]] = mapped_column(JsonType)
    __table_args__ = (Index("ix_tie_trial_match_id", "match_id"),)


class PlayoffTrial(Base):
    """D129: a trial forecast of one play-off match between two modelled sides at one
    milestone: the five bundles' served refit (A1's form) or a baseline league's Phase 1a
    point fit. Shown with a "Trial" mark until its look after the 2026/27 play-offs. Apart
    from market_projection so that Bets, Edge, the live record, the monitors and every score
    of the served forecasts can't see it; nothing that scores forecasts may read it (a test).
    Append-only, once per match x milestone; no odds."""

    __tablename__ = "playoff_trial"
    playoff_trial_id: Mapped[int] = mapped_column(BigIntPk, primary_key=True, autoincrement=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("match.match_id"))
    milestone: Mapped[str] = mapped_column(String(16))
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    family: Mapped[str] = mapped_column(String(16))  # bundles (the full model), c2, p6a, p6b
    bundle: Mapped[str] = mapped_column(String(32))
    model_run_id: Mapped[int] = mapped_column(Integer)  # the refit both sides come from
    fit_as_of: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    league_id: Mapped[int] = mapped_column(Integer)  # the league it is scored as (the side at home)
    swapped: Mapped[bool] = mapped_column(Boolean)  # the listed away side at its own ground
    point: Mapped[bool] = mapped_column(Boolean)  # a point forecast (baseline): no interval
    # [market, line, selection, mean, 5th, 95th] per selection (5th and 95th null if point)
    selections: Mapped[list[Any]] = mapped_column(JsonType)
    # {cells: [[[mean, 5th, 95th]]], rest: [...]}: the score matrix as the page shows it
    matrix: Mapped[dict[str, Any]] = mapped_column(JsonType)
    __table_args__ = (UniqueConstraint("match_id", "milestone"),)


class MatchCoach(Temporal, Base):
    """The coach named in a team's lineup for one match (Phase 1b, D12), parsed from the
    stored detail payload. Known from the lineup release, about an hour before kickoff; the
    model reads it only for training matches (kickoff + result lag). A re-fetch naming a
    different coach supersedes the row instead of overwriting it."""

    __tablename__ = "match_coach"
    coach_row_id: Mapped[int] = mapped_column(BigIntPk, primary_key=True, autoincrement=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("match.match_id"))
    team_id: Mapped[int] = mapped_column(ForeignKey("team.team_id"))
    source_id: Mapped[str] = mapped_column(ForeignKey("source.source_id"))
    storage_key: Mapped[str] = mapped_column(String(255))
    coach_ref: Mapped[str] = mapped_column(String(64))
    coach_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    __table_args__ = (Index("ix_match_coach", "match_id", "team_id", "superseded_at"),)


class Manager(Temporal, Base):
    """A coach as a top-level entity (spec §3.2: tendencies travel between clubs; P3-c).
    Built from `match_coach`: one row per provider coach id."""

    __tablename__ = "manager"
    manager_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_id: Mapped[str] = mapped_column(ForeignKey("source.source_id"))
    source_ref: Mapped[str] = mapped_column(String(64))
    name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    __table_args__ = (UniqueConstraint("source_id", "source_ref"),)


class ManagerTenure(Temporal, Base):
    """A run of consecutive team matches under one coach (P3-c (b)): start and end are the
    first and last match in it, exact to the match (the provider's career dates are
    month-only and incomplete, register 3c.5). valid_from is the first kickoff; valid_to is
    the last kickoff once another coach has followed, else open. A forecast reads the
    tenure's length up to its as-of time, never its end. A tenure that grows supersedes its
    earlier row."""

    __tablename__ = "manager_tenure"
    tenure_id: Mapped[int] = mapped_column(BigIntPk, primary_key=True, autoincrement=True)
    manager_id: Mapped[int] = mapped_column(ForeignKey("manager.manager_id"))
    team_id: Mapped[int] = mapped_column(ForeignKey("team.team_id"))
    source_id: Mapped[str] = mapped_column(ForeignKey("source.source_id"))
    first_match_id: Mapped[int] = mapped_column(ForeignKey("match.match_id"))
    last_match_id: Mapped[int] = mapped_column(ForeignKey("match.match_id"))
    n_matches: Mapped[int] = mapped_column(Integer)
    __table_args__ = (
        Index("ix_tenure_team", "team_id", "valid_from"),
        Index("ix_tenure_manager", "manager_id", "valid_from"),
    )


class TeamMatchStat(Temporal, Base):
    """Post-match team statistics for one match x team (Phase 1b, D8), parsed from the stored
    detail payload. Usable for a prediction as of kickoff + result lag, like the result.
    A re-fetch with different values supersedes the row instead of overwriting it.

    Counts the provider sends as null are stored as 0 when the team's statistics block is
    present (the provider omits zero counts); xG null stays null (absent, never imputed)."""

    __tablename__ = "team_match_stat"
    stat_id: Mapped[int] = mapped_column(BigIntPk, primary_key=True, autoincrement=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("match.match_id"))
    team_id: Mapped[int] = mapped_column(ForeignKey("team.team_id"))
    source_id: Mapped[str] = mapped_column(ForeignKey("source.source_id"))
    storage_key: Mapped[str] = mapped_column(String(255))
    xg: Mapped[float | None] = mapped_column(Float, nullable=True)
    shots_total: Mapped[int | None] = mapped_column(Integer, nullable=True)
    shots_on_target: Mapped[int | None] = mapped_column(Integer, nullable=True)
    shots_inside_box: Mapped[int | None] = mapped_column(Integer, nullable=True)
    corners: Mapped[int | None] = mapped_column(Integer, nullable=True)
    fouls: Mapped[int | None] = mapped_column(Integer, nullable=True)
    yellow_cards: Mapped[int | None] = mapped_column(Integer, nullable=True)
    red_cards: Mapped[int | None] = mapped_column(Integer, nullable=True)
    possession: Mapped[float | None] = mapped_column(Float, nullable=True)  # percent
    stats: Mapped[dict[str, Any]] = mapped_column(JsonType)  # every provider type -> value
    __table_args__ = (Index("ix_team_match_stat", "match_id", "team_id", "superseded_at"),)
