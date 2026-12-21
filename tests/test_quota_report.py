"""The quota report: scoped jobs counted per league group, shared jobs split by what each
group stored that day."""

from datetime import UTC, date, datetime

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from adatta.adapters import normalize
from adatta.db import models
from adatta.db.models import Base
from adatta.monitor import quota

D = date(2026, 12, 20)
T = datetime(2026, 12, 20, 12, tzinfo=UTC)


def test_split_is_proportional_and_empty_without_weights() -> None:
    assert quota.split(90, {"a": 2, "b": 1}) == {"a": 60.0, "b": 30.0}
    assert quota.split(10, {}) == {} and quota.split(10, {"a": 0}) == {}


def test_collect_counts_scoped_jobs_and_splits_shared_ones() -> None:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        normalize.ensure_source(s)
        matches = {}
        for lg in (1, 2):
            comp = normalize.ensure_competition(
                s, league_id=lg, name=f"L{lg}", country="X", level="senior", tier="1"
            )
            season = normalize.ensure_season(s, comp.competition_id, 2026)
            for t in (10 * lg, 10 * lg + 1):
                s.add(models.Team(team_id=t, source_id="api_football", source_ref=str(t),
                                  name=f"T{t}"))  # fmt: skip
            m = models.Match(source_id="api_football", source_ref=str(100 + lg),
                             season_id=season.season_id, home_team_id=10 * lg,
                             away_team_id=10 * lg + 1, kickoff_time=T, status="NS")  # fmt: skip
            s.add(m)
            s.flush()
            matches[lg] = m.match_id

        def odds(lg: int, at: datetime, status: str = "captured", kind: str = "T-24h") -> None:
            s.add(models.OddsCapture(match_id=matches[lg], source_id="api_football",
                                     snapshot_kind=kind, status=status, observed_at=at,
                                     n_bookmakers=0))  # fmt: skip

        # league 1: two calls (one storing two kinds), league 2: one call; a "missed" row is
        # written without a request and does not count
        odds(1, T)
        odds(1, T, kind="T-7d")
        odds(1, T.replace(hour=13), kind="T-60m")
        odds(2, T, status="no_market")
        odds(2, T.replace(hour=14), status="missed", kind="T-60m")
        for job, scope, n in (("odds", "all", 30), ("calendar", "1", 2), ("squads", "2", 7),
                              ("results", "all", 4)):  # fmt: skip
            s.add(models.CaptureLog(job=job, scope=scope, run_at=T, outcome="ok", requests=n))
        s.flush()
        [rep] = quota.collect(s, D, D, {"1": "A", "2": "B"})
    assert rep.day == D
    assert rep.exact == {"A": 2, "B": 7}
    assert rep.shared == {"A": 20.0, "B": 10.0}  # odds 30 split 2:1
    assert rep.unattributed == 4  # results logged, none stored that day
    assert rep.all_requests() == 43
    md = quota.markdown([rep])
    assert "| 2026-12-20 | 43 |" in md and "estimate" in md
