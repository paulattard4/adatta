"""O5's judge (config/cups_live_gate.yml: D63, D135) on synthetic ties: the two looks, the
refusals before a date, the live forecasts' refit weeks, before leg 1, and the three checks.
No live tie is read."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from test_backtest import LEAGUES, FakeFitter, config, matches
from test_cup_backtest import spec

from adatta.adapters.storage import LocalStore
from adatta.eval import cups_live as cu
from adatta.eval import harness
from adatta.eval import knockout as ek
from adatta.eval import looks as lk
from adatta.features import knockout
from adatta.model import cup_backtest as cb

GATE = cu.load_gate()
FIRST, LAST = lk.load_looks(GATE)


def forecasts(n: int = 4000, seed: int = 2, noise: float = 0.0, base: float = 0.7
              ) -> pl.DataFrame:  # fmt: skip
    """Ties decided by their true chances; `base` shrinks the baseline's log odds."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.2, 1.2, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-x))).astype(float)
    return pl.DataFrame({
        "cup": np.array(ek.CUPS)[np.arange(n) % 5], "season": 2026, "round": "Round of 16",
        "kind": "single", "pairing": np.array(["1v1", "1v2"])[np.arange(n) % 2],
        "p": 1 / (1 + np.exp(-(x + rng.normal(0, noise, n)))), "base": 1 / (1 + np.exp(-base * x)),
        "y": y,
    })  # fmt: skip


def test_the_looks_and_their_rules() -> None:
    assert (FIRST.name, LAST.name) == ("look0", "look1") and LAST.last
    assert cu.cutoff(FIRST, GATE) == datetime(2027, 3, 1, tzinfo=UTC)
    assert cu.cutoff(LAST, GATE) == datetime(2027, 7, 1, tzinfo=UTC)
    assert FIRST.interval == pytest.approx(0.9948, abs=1e-4)


def test_refused_before_any_result_is_read(monkeypatch: pytest.MonkeyPatch,
                                           tmp_path: Path) -> None:  # fmt: skip
    from adatta.adapters import storage
    from adatta.db import session as ses

    class NoSession:
        def __enter__(self) -> NoSession:
            return self

        def __exit__(self, *a: Any) -> None: ...

        def __getattr__(self, name: str) -> Any:
            raise AssertionError("the database was read before the look opened")

    class Clock(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> Any:
            return datetime(2027, 3, 6, tzinfo=UTC)

    monkeypatch.setattr(storage, "make_store", lambda _: LocalStore(tmp_path))
    monkeypatch.setattr(ses, "get_session", NoSession)
    monkeypatch.setattr(cu, "datetime", Clock)
    for cmd in (["score", "--bundle", "england"], ["judge"]):
        with pytest.raises(SystemExit, match="look0 is read once, after 2027-03-07"):
            cu.main([*cmd, "--run", "1"])


def test_an_edited_gate_is_refused(tmp_path: Path) -> None:
    text = Path(cu.GATE_FILE).read_text()
    p = tmp_path / "g.yml"
    p.write_text(text.replace("stretch: false", "stretch: true"))
    with pytest.raises(ValueError, match="does not match"):
        cu.load_gate(str(p))


def test_the_first_look_needs_a_clear_gain_and_the_last_the_point_estimate() -> None:
    v = cu.verdict(forecasts(), GATE, FIRST)
    assert v["passed"], v["checks"]
    few = forecasts(120, base=0.98)  # nearly the baseline: too little to show at look0
    head = "1 log loss against the coin-flip baseline"
    assert not cu.verdict(few, GATE, FIRST)["checks"][head]
    rel = cu.verdict(few, GATE, LAST)["headline"]["rel"]
    assert cu.verdict(few, GATE, LAST)["checks"][head] == (rel <= 0)
    text = "\n".join(cu.lines(v, "look0"))
    assert "upper bound below 0" in text and "FA Cup" in text


def test_a_cup_fails_only_when_credibly_worse() -> None:
    df = forecasts()
    bad = df.with_columns(p=pl.when(pl.col("cup") == 45).then(0.5).otherwise(pl.col("p")))
    v = cu.verdict(bad, GATE, FIRST)
    assert v["worse"] == [ek.CUP_NAME[45]] and not v["checks"]["3 no cup credibly worse"]


def _ties() -> pl.DataFrame:
    """A single tie, and a two-legged one a week apart, in the live season."""
    wed = datetime(2026, 10, 7, 18, 45, tzinfo=UTC)
    rows = [(1, 1000, 1010, 2, 1, "single", wed, "Round of 32"),
            (2, 1001, 1002, 1, 0, "leg1", wed, "Semi-finals"),
            (3, 1002, 1001, 2, 0, "leg2", wed + timedelta(days=7), "Semi-finals")]  # fmt: skip
    return pl.DataFrame(
        [{"match_id": m, "cup_id": 137, "season": 2026, "kickoff": k, "round": r, "home": h,
          "away": a, "hg": hg, "ag": ag, "role": "home", "kind": kind}
         for m, h, a, hg, ag, kind, k, r in rows], schema=cb.TIE_SCHEMA)  # fmt: skip


def _live(tmp_path: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    df = matches()
    last: datetime = df["kickoff"].to_list()[-1]
    weeks = (datetime(2026, 9, 30, tzinfo=UTC) - last).days // 7
    df = df.with_columns(pl.col("kickoff") + timedelta(weeks=weeks))
    tg = _ties().with_columns(league_id=pl.lit(39), pairing=pl.lit("1v1"), tier_home=pl.lit(1),
                              tier_away=pl.lit(1), gap_home_days=pl.lit(7.0),
                              gap_away_days=pl.lit(7.0))  # fmt: skip
    return cu.score(tg, df, LEAGUES, "england", 2026, spec(), LocalStore(tmp_path),
                    FakeFitter()), tg  # fmt: skip


def test_live_ties_come_from_their_mondays_refit_and_the_locked_seasons_stay_shut(
        tmp_path: Path) -> None:  # fmt: skip
    rows, tg = _live(tmp_path)
    now, early = rows.filter(~pl.col("early")), rows.filter(pl.col("early"))
    assert sorted(now["match_id"]) == [1, 2, 3] and early["match_id"].to_list() == [3]
    for r in now.iter_rows(named=True):
        assert r["as_of"] == harness.week_start(r["kickoff"]) <= r["kickoff"]
    leg1 = now.filter(pl.col("match_id") == 2)["as_of"][0]
    assert early["as_of"][0] == leg1 < now.filter(pl.col("match_id") == 3)["as_of"][0]
    held = config().holdout_seasons[0]
    with pytest.raises(harness.HoldoutLocked):
        cu.score(tg.with_columns(season=pl.lit(held, dtype=pl.Int64)), matches(), LEAGUES,
                 "england", held, spec(), LocalStore(tmp_path), FakeFitter())  # fmt: skip


def test_before_leg_one_uses_both_legs_from_the_first_weeks_refit(tmp_path: Path) -> None:
    rows, tg = _live(tmp_path)
    played = [knockout.Played(int(r["match_id"]), r["kind"], r["home"], r["away"], r["kickoff"],
                              "FT", (r["hg"], r["ag"]), (None, None), (None, None))
              for r in tg.iter_rows(named=True)]  # fmt: skip
    semi = knockout.Tie(137, 2026, "Semi-finals", 1001, 1002, played[1:])
    d = ek.Data([semi], {}, {}, [])
    rules = {137: [knockout.Entry(2026, 2026, ("*",), knockout.Rule(legs=2))]}
    got = cu.before_leg1(rows, d, rules)
    assert got.height == 1 and got["y"][0] == 0.0  # 1-0, then 0-2: the second side goes through
    assert 0 < got["p"][0] < 1
    a1 = rows.filter(~pl.col("early"))
    out, rep = ek.b3(a1, d, rules, [], False, [], False, targets=(2026,))
    assert out.height == 1 and not rep["skipped"]
    assert cu.decided(d, semi.last_kickoff).ties == []  # still open at the look's cutoff


def test_the_workflow_covers_every_bundle() -> None:
    import yaml

    jobs = yaml.safe_load(Path(".github/workflows/cups_live.yml").read_text())["jobs"]
    want = list(harness.load_config().bundles)
    assert jobs["score"]["strategy"]["matrix"]["bundle"] == want
