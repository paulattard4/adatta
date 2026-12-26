"""Dashboard API: FastAPI over Postgres and the stored refit draws, read-only except the
override drawer's two write endpoints (D95).

    uv run python -m adatta.api            # http://127.0.0.1:8000, local only

Local only for now (owner decision 2026-11-11): it binds to 127.0.0.1 and has no sign-in,
so it must not be exposed until auth (§17.1) is in front of it. Every read uses the
read-only engine; only the override writes get a writable session, and only from this
machine, with the drawer's header and, when the browser sends one, the dashboard's origin
(a page on another site cannot post to it)."""

from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Path, Query, Request
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from adatta.api import schemas as sc
from adatta.api import views
from adatta.api.live import LiveFeed

HOST = "127.0.0.1"
PORT = 8000


def readonly_engine(url: str) -> Engine:
    """Every transaction is READ ONLY on Postgres: the dashboard cannot write."""
    opts = {"postgresql_readonly": True} if url.startswith("postgresql") else {}
    return create_engine(url, pool_pre_ping=True, execution_options=opts)


# D95: who may write overrides: this machine, through the dashboard (Next proxies /api)
LOCAL_CLIENTS = {"127.0.0.1", "::1", "testclient"}
LOCAL_ORIGINS = {"http://127.0.0.1:3000", "http://localhost:3000"}
WRITE_HEADER = "x-adatta-override"

MILESTONE = "^(initial|T-7d|T-24h|T-60m|close)$"  # Decision at (D80)
GROUP = "^(goals|half|score|result|team)$"  # the market switcher's groups (D81)


def create_app(sessions: Callable[[], Session], ctx: views.Context,
               clock: Callable[[], datetime] = lambda: datetime.now(UTC),
               live_feed: LiveFeed | None = None,
               writer: Callable[[], Session] | None = None, operator: str = "owner",
               git_commit: str = "unknown", keep_warm: bool = False) -> FastAPI:  # fmt: skip
    """`writer`: the writable sessions of the override endpoints (D95); `sessions` if None.
    `keep_warm`: the slow default views are kept and rebuilt in the background
    (`adatta.api.warm`), and built once at start-up: fixtures, played and bets; the edge page
    unfiltered; ops, coverage, teams and knockouts. The digest is not kept: it is posted."""
    from adatta.api.warm import TTL, Warm

    app = FastAPI(title="adatta dashboard API", docs_url=None, redoc_url=None)
    kept = Warm(sessions, clock) if keep_warm else None

    def all_fixtures(s: Session) -> sc.FixtureList:
        return views.fixture_list(s, ctx, clock(), None, None, None, None, None)

    def all_played(s: Session) -> sc.PlayedList:
        return views.played(s, ctx, clock(), None, None, None, views.PlayedFilter(), None, None)

    def bets_at(milestone: str | None, markets: str | None) -> Callable[[Session], sc.BetList]:
        return lambda s: views.bets(s, ctx, clock(), milestone, markets)

    def session() -> Iterator[Session]:
        s = sessions()
        try:
            yield s
        finally:
            s.rollback()
            s.close()

    Db = Annotated[Session, Depends(session)]

    @app.get("/api/fixtures", response_model=sc.FixtureList)
    def fixtures(db: Db, start: datetime | None = None, end: datetime | None = None,
                 competition_id: int | None = None,
                 team_level: Annotated[str | None, Query(max_length=32)] = None,
                 markets: Annotated[str | None, Query(pattern=GROUP)] = None,
                 ) -> sc.FixtureList:  # fmt: skip
        if kept is not None and (start, end, competition_id, team_level, markets) == (None,) * 5:
            out: sc.FixtureList = kept.get("fixtures", all_fixtures)  # the dropdown's list
            return out
        return views.fixture_list(db, ctx, clock(), start, end, competition_id, team_level, markets)

    @app.get("/api/matches/{match_id}", response_model=sc.MatchView)
    def match(db: Db, match_id: int) -> sc.MatchView:
        try:
            return views.match_view(db, ctx, match_id, clock())
        except KeyError:
            raise HTTPException(404, "not a projected-bundle match") from None

    def ops_now(s: Session) -> sc.OpsView:
        from adatta.api import ops
        from adatta.config import get_settings

        return ops.ops_view(s, ctx, clock(), get_settings().api_football_daily_limit)

    @app.get("/api/ops", response_model=sc.OpsView)
    def operations(db: Db) -> sc.OpsView:
        if kept is not None:
            out: sc.OpsView = kept.get("ops", ops_now)
            return out
        return ops_now(db)

    @app.get("/api/played", response_model=sc.PlayedList)
    def played(
        db: Db,
        start: datetime | None = None,
        end: datetime | None = None,
        competition_id: Annotated[list[int] | None, Query(max_length=200)] = None,
        country: Annotated[list[str] | None, Query(max_length=100)] = None,
        team_level: Annotated[str | None, Query(max_length=32)] = None,
        model: Annotated[str | None, Query(pattern="^(full|point)$")] = None,
        market: Annotated[list[str] | None, Query(max_length=40)] = None,
        selection: Annotated[list[str] | None, Query(max_length=60)] = None,
        gap_min: float | None = None,
        gap_max: float | None = None,
        odds_min: float | None = None,
        odds_max: float | None = None,
        settle: Annotated[str, Query(pattern="^(mean|best)$")] = "mean",
        milestone: Annotated[str | None, Query(pattern=MILESTONE)] = None,
        markets: Annotated[str | None, Query(pattern=GROUP)] = None,
    ) -> sc.PlayedList:
        """Played matches; the filters are the bets page's (views.PlayedFilter), and every
        list filter repeats its parameter."""
        f = views.PlayedFilter(
            competitions=tuple(competition_id or ()), countries=tuple(country or ()),
            level=team_level, model=model, markets=tuple(market or ()),
            selections=tuple(selection or ()), gap_min=gap_min, gap_max=gap_max,
            odds_min=odds_min, odds_max=odds_max, settle=settle,
        )  # fmt: skip
        if kept is not None and (start, end, milestone, markets) == (None,) * 4 \
                and f == views.PlayedFilter():  # fmt: skip
            out: sc.PlayedList = kept.get("played", all_played)  # the dropdowns' list
            return out
        return views.played(db, ctx, clock(), start, end, None, f, milestone, markets)

    @app.get("/api/bets", response_model=sc.BetList)
    def bets(
        db: Db,
        milestone: Annotated[str | None, Query(pattern=MILESTONE)] = None,
        markets: Annotated[str | None, Query(pattern=GROUP)] = None,
    ) -> sc.BetList:
        """Bets at the last forecast before kickoff, or at `milestone` (Decision at); the
        main markets, or a switcher group's (`markets`)."""
        if kept is not None:
            out: sc.BetList = kept.get(("bets", milestone, markets), bets_at(milestone, markets))
            return out
        return views.bets(db, ctx, clock(), milestone, markets)

    def edge_at(milestone: str, source: str) -> Callable[[Session], sc.EdgeView]:
        return lambda s: views.edge(s, ctx, clock(), milestone, source, None, None, None, None,
                                    None, None, None, None, False, None)  # fmt: skip

    @app.get("/api/edge", response_model=sc.EdgeView)
    def edge(
        db: Db,
        milestone: Annotated[str, Query(pattern=MILESTONE)] = "T-24h",
        source: Annotated[str, Query(pattern="^(consensus|sharp|best)$")] = "consensus",
        market: Annotated[list[str] | None, Query(max_length=40)] = None,
        selection: Annotated[list[str] | None, Query(max_length=60)] = None,
        competition_id: Annotated[list[int] | None, Query(max_length=200)] = None,
        country: Annotated[list[str] | None, Query(max_length=100)] = None,
        team_level: Annotated[str | None, Query(max_length=32)] = None,
        model: Annotated[str | None, Query(pattern="^(full|cup|baseline|team-only)$")] = None,
        start: datetime | None = None,
        end: datetime | None = None,
        refresh: bool = False,
        markets: Annotated[str | None, Query(pattern=GROUP)] = None,
    ) -> sc.EdgeView:
        """Edge analytics (§16.4, D80); every list filter repeats its parameter; `markets`
        a switcher group's markets (D81) instead of the main three."""
        bare = (market, selection, competition_id, country, team_level, model, start, end,
                markets) == (None,) * 9  # fmt: skip
        if kept is not None and bare and not refresh:
            out: sc.EdgeView = kept.get(("edge", milestone, source), edge_at(milestone, source))
            return out
        return views.edge(db, ctx, clock(), milestone, source, market, selection, competition_id,
                          country, team_level, model, start, end, refresh, markets)  # fmt: skip

    @app.get("/api/tournaments", response_model=sc.TournamentList)
    def tournaments(db: Db) -> sc.TournamentList:
        from adatta.sim import tournament_serve as ts

        return sc.TournamentList(tournaments=[sc.TournamentEntry(**x) for x in ts.served(db)])

    @app.get("/api/tournaments/{key}", response_model=sc.TournamentView)
    def tournament(db: Db, key: Annotated[str, Path(max_length=32, pattern="^[a-z0-9]+$")],
                   shadow: bool = False) -> sc.TournamentView:  # fmt: skip
        from adatta.sim import tournament_serve as ts

        body = ts.latest_payload(db, ctx.store, key, shadow)
        if body is None:
            raise HTTPException(404, "no served forecast for this tournament")
        return sc.TournamentView(**body)

    from adatta.api import backtests as bt

    explorer = bt.Explorer(ctx.store)

    @app.get("/api/backtests", response_model=sc.BtList)
    def backtests() -> sc.BtList:
        """The backtest explorer's reports (§16.11, D88), and why the others are not shown."""
        return bt.listing(explorer)

    @app.get("/api/backtests/{stamp}", response_model=sc.BtView)
    def backtest(
        db: Db,
        stamp: Annotated[str, Path(pattern="^[0-9]{8}T[0-9]{6}Z$")],
        model: Annotated[str | None, Query(max_length=80)] = None,
        reference: Annotated[str, Query(max_length=80)] = "dixon_coles",
        metric: Annotated[str, Query(max_length=32)] = "1X2:log_loss",
        by: Annotated[
            str, Query(pattern="^(bundle|league_id|season|team_level|confederation)$")
        ] = "league_id",
        league: Annotated[list[int] | None, Query(max_length=40)] = None,
        bundle: Annotated[list[str] | None, Query(max_length=20)] = None,
        season: Annotated[list[int] | None, Query(max_length=20)] = None,
        start: datetime | None = None,
        end: datetime | None = None,
        team_level: Annotated[list[str] | None, Query(max_length=10)] = None,
        confederation: Annotated[list[str] | None, Query(max_length=10)] = None,
        outcome: Annotated[str | None, Query(pattern="^(home|draw|away|over|yes)$")] = None,
    ) -> sc.BtView:
        """One report sliced: the model against its reference and the naive base rate,
        the per-segment breakdown, the monthly scores and the reliability (D88)."""
        if stamp not in explorer.st().reports():
            raise HTTPException(404, "no such report, or not shown (see /api/backtests)")
        try:
            return bt.view(db, explorer, stamp, model, reference, metric, by, league or [],
                           bundle or [], season or [], start, end, team_level or [],
                           confederation or [], outcome)  # fmt: skip
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    from adatta.api import teams as tm

    team_cache = tm.Teams(ctx.store, ctx.model_name)

    @app.get("/api/teams", response_model=sc.TeamList)
    def teams(db: Db) -> sc.TeamList:
        """The five bundles' teams at the champion's latest refit (D89)."""
        if kept is not None:
            out: sc.TeamList = kept.get("teams", lambda s: tm.listing(s, team_cache))
            return out
        return tm.listing(db, team_cache)

    @app.get("/api/teams/{team_id}", response_model=sc.TeamProfile)
    def team(db: Db, team_id: Annotated[int, Path(ge=1)]) -> sc.TeamProfile:
        """One team's profile: trajectory, current parameters, recent results, manager."""
        out = tm.profile(db, team_cache, team_id)
        if out is None:
            raise HTTPException(404, "no model history for this team")
        out.squad = pl_.squad(db, player_cache, team_id)
        return out

    from adatta.api import players as pl_

    player_cache = pl_.Players(ctx.store)

    @app.get("/api/players", response_model=sc.PlayerList)
    def players(db: Db, q: Annotated[str, Query(max_length=64)] = "") -> sc.PlayerList:
        """Players whose name contains q, most recently active first (D91)."""
        return pl_.search(db, player_cache, q)

    @app.get("/api/players/{player_id}", response_model=sc.PlayerProfile)
    def player(db: Db, player_id: Annotated[int, Path(ge=1)]) -> sc.PlayerProfile:
        """One player's profile: rates against the prior, record, positions, ramps (D91)."""
        out = pl_.profile(db, player_cache, player_id)
        if out is None:
            raise HTTPException(404, "no such player")
        return out

    from adatta.api import coverage as cv

    coverage_cache = cv.Coverage(ctx)

    def all_coverage(s: Session) -> sc.CoverageList:
        return cv.overview(s, coverage_cache, clock())

    @app.get("/api/coverage", response_model=sc.CoverageList)
    def coverage(db: Db) -> sc.CoverageList:
        """Every stored competition: config, capability audit, serving model, bridges (D92)."""
        if kept is not None:
            out: sc.CoverageList = kept.get("coverage", all_coverage)
            return out
        return all_coverage(db)

    @app.get("/api/coverage/{competition_id}", response_model=sc.CoverageDetail)
    def coverage_one(db: Db, competition_id: Annotated[int, Path(ge=1)]) -> sc.CoverageDetail:
        """One competition: checklist, capability grid by season, stored counts (D92)."""
        out = cv.detail(db, coverage_cache, clock(), competition_id)
        if out is None:
            raise HTTPException(404, "no such competition")
        return out

    from adatta.api import knockouts as ko

    ko_cache = ko.Cache()

    def all_knockouts(s: Session) -> sc.KnockoutList:
        now = clock()
        out: sc.KnockoutList = ko_cache.get("all", now, lambda: ko.overview(s, ctx, now))
        return out

    @app.get("/api/knockouts", response_model=sc.KnockoutList)
    def knockouts(db: Db) -> sc.KnockoutList:
        """Every knockout tie of the current cup, UEFA and national rounds (§16.10, D94)."""
        if kept is not None:
            out: sc.KnockoutList = kept.get("knockouts", all_knockouts)
            return out
        return all_knockouts(db)

    @app.get("/api/knockouts/round", response_model=sc.KnockoutRound)
    def knockout_round(
        db: Db, competition_id: Annotated[int, Query(ge=1)],
        season: Annotated[int, Query(ge=1900)], round: Annotated[str, Query(max_length=80)],
    ) -> sc.KnockoutRound:  # fmt: skip
        """One round's cards (a finished round is collapsed in the overview)."""
        now = clock()
        out: sc.KnockoutRound | None = ko_cache.get(
            (competition_id, season, round), now,
            lambda: ko.round_view(db, ctx, now, competition_id, season, round))  # fmt: skip
        if out is None:
            raise HTTPException(404, "no such knockout round")
        return out

    @app.get("/api/live", response_model=sc.LiveList)
    def live(db: Db, markets: Annotated[str | None, Query(pattern=GROUP)] = None) -> sc.LiveList:
        return views.live(db, ctx, clock(), live_feed, markets)

    from adatta.api import overrides as aov
    from adatta.sim import overrides as ov

    @app.get("/api/congestion", response_model=sc.CongestionView)
    def congestion(
        db: Db,
        competition_id: Annotated[int | None, Query(ge=1)] = None,
        team_id: Annotated[int | None, Query(ge=1)] = None,
    ) -> sc.CongestionView:
        """Fixture congestion calendar (§16.13; D97): one served league's teams by the next
        14 days, and the teams the density rule picks across every served league."""
        from adatta.api import congestion as cg

        return cg.congestion_view(db, ctx, clock(), competition_id, team_id)

    @app.get("/api/settings", response_model=sc.SettingsView)
    def settings_page(db: Db) -> sc.SettingsView:
        """Alert routing and thresholds, read-only (§16.8; D96)."""
        from adatta.api import settings as st
        from adatta.config import get_settings

        cfg = get_settings()
        return st.settings_view(db, clock(), bool(cfg.alert_webhook_url),
                                bool(cfg.dashboard_webhook_url))  # fmt: skip

    @app.get("/api/audit", response_model=sc.AuditLog)
    def audit_log(
        db: Db,
        kind: Annotated[str | None, Query(max_length=32)] = None,
        competition_id: Annotated[int | None, Query(ge=1)] = None,
        who: Annotated[str | None, Query(max_length=64)] = None,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> sc.AuditLog:
        """Override adds and revokes and promotion decisions, newest first (D96)."""
        from adatta.api import settings as st

        return st.audit(db, clock(), kind, competition_id, who, start, end)

    @app.get("/api/digest", response_model=sc.Digest)
    def digest(db: Db) -> sc.Digest:
        """The daily digest as of now (D96); posted by `adatta.api.discord digest`."""
        from adatta.api import settings as st
        from adatta.config import get_settings

        return st.digest(db, ctx, clock(), get_settings().dashboard_tz or "UTC")

    def writable() -> Iterator[Session]:
        s = (writer or sessions)()
        try:
            yield s
        finally:
            s.rollback()
            s.close()

    Wdb = Annotated[Session, Depends(writable)]

    def local_write(request: Request,
                    x_adatta_override: Annotated[str | None, Header()] = None) -> None:  # fmt: skip
        host = request.client.host if request.client else None
        origin = request.headers.get("origin")
        if host not in LOCAL_CLIENTS or x_adatta_override != "1" or (
                origin is not None and origin not in LOCAL_ORIGINS):  # fmt: skip
            raise HTTPException(403, "overrides are written from the local dashboard only")

    Local = Annotated[None, Depends(local_write)]

    @app.get("/api/matches/{match_id}/overrides", response_model=sc.OverridePanel)
    def override_panel(db: Db, match_id: int) -> sc.OverridePanel:
        return aov.panel(db, ctx, match_id, clock())

    @app.post("/api/matches/{match_id}/overrides", response_model=sc.OverridePanel)
    def override_add(db: Wdb, _: Local, match_id: int, body: sc.OverrideIn) -> sc.OverridePanel:
        now = clock()
        try:
            aov.add(db, ctx, match_id, body, now, operator, git_commit)
        except ov.Refused as e:
            raise HTTPException(422, str(e)) from None
        db.commit()
        return aov.panel(db, ctx, match_id, now)

    @app.post("/api/matches/{match_id}/overrides/{kind}/{override_id}/revoke",
              response_model=sc.OverridePanel)  # fmt: skip
    def override_revoke(db: Wdb, _: Local, match_id: int,
                        kind: Annotated[str, Path(pattern="^(parametric|structural)$")],
                        override_id: int, body: sc.RevokeIn) -> sc.OverridePanel:  # fmt: skip
        now = clock()
        try:
            aov.revoke(db, ctx, match_id, kind, override_id, body.why, now, operator,
                       git_commit)  # fmt: skip
        except ov.Refused as e:
            raise HTTPException(422, str(e)) from None
        except KeyError:
            raise HTTPException(404, "no such override on this match") from None
        db.commit()
        return aov.panel(db, ctx, match_id, now)

    if kept is not None:  # the pages people open first, then the rest
        kept.warm({"fixtures": all_fixtures, "played": all_played,
                   ("bets", None, None): bets_at(None, None),
                   ("edge", "T-24h", "consensus"): edge_at("T-24h", "consensus"),
                   "ops": ops_now, "coverage": all_coverage, "knockouts": all_knockouts,
                   "teams": lambda s: tm.listing(s, team_cache),
                   "backtests": lambda _: bt.listing(explorer)},
                  every=TTL)  # fmt: skip
    return app


def production_app() -> FastAPI:
    from adatta.adapters.api_football import ApiFootballClient
    from adatta.adapters.quota import QuotaPlanner
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.eval import harness
    from adatta.model.backtest import production_spec

    settings = get_settings()
    cfg = harness.load_config()
    ctx = views.Context(bundles=cfg.bundles, model_name=production_spec(cfg).model_name,
                        max_goals=cfg.max_goals, store=make_store(settings))  # fmt: skip
    factory = sessionmaker(readonly_engine(settings.database_url), expire_on_commit=False)
    quota = QuotaPlanner(settings.api_football_daily_limit, settings.api_football_per_minute_limit)
    client = ApiFootballClient(settings, ctx.store, quota)
    feed = LiveFeed(client.live_fixtures) if settings.live_feed != "off" else None
    from adatta.eval.baseline import _git_sha

    # D95: the override endpoints' writable sessions; every other endpoint stays read-only
    writer = sessionmaker(create_engine(settings.database_url, pool_pre_ping=True),
                          expire_on_commit=False)  # fmt: skip
    return create_app(factory, ctx, live_feed=feed, writer=writer,
                      operator=settings.adatta_operator, git_commit=_git_sha(),
                      keep_warm=True)  # fmt: skip
