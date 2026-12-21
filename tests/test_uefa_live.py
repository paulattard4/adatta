"""O4's judge (config/uefa_live_gate.yml: D62, D111, D112, D134, D135) on synthetic matches:
the looks and what each reads, the refusals before a date, the refits' information, and the
four checks. No live match is read."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from adatta.adapters.storage import LocalStore
from adatta.eval import looks as lk
from adatta.eval import uefa_live as ul
from adatta.model import continental as ct
from adatta.model import continental_live as cl
from adatta.model import continental_v3 as v3

MON = datetime(2026, 7, 6, tzinfo=UTC)
D = 20


def probs(rng: np.random.Generator, n: int, spread: float = 0.5) -> np.ndarray:
    z = rng.normal([0.3, 0.0, 0.0], spread, (n, 3))
    e = np.exp(z)
    return np.asarray(e / e.sum(axis=1, keepdims=True))


def scored(n: int = 3000, seed: int = 1, c1_noise: float = 0.0, base_noise: float = 0.6
           ) -> pl.DataFrame:  # fmt: skip
    """Matches whose results come from the true chances; C1 and the baselines blur them."""
    rng = np.random.default_rng(seed)
    true = probs(rng, n)

    def blur(sd: float) -> np.ndarray:
        e = true * np.exp(rng.normal(0, sd, true.shape))
        return np.asarray(e / e.sum(axis=1, keepdims=True))

    y = (rng.random(n)[:, None] > true.cumsum(axis=1)).sum(axis=1)
    p = {"c1": blur(c1_noise), "own": blur(base_noise), "elo": blur(base_noise)}
    return pl.DataFrame({
        "match_id": np.arange(n), "hg": np.where(y == 0, 2, np.where(y == 1, 1, 0)),
        "ag": np.where(y == 2, 2, np.where(y == 1, 1, 0)),
        "comp": np.array(["CL", "EL", "ECL"])[np.arange(n) % 3],
        "phase": np.array(ct.PHASES)[np.arange(n) % 4],
        "bundle_home": np.array(["england", "portugal"])[np.arange(n) % 2],
        "bundle_away": "spain", "neutral": False, "swapped": False, "c1_tail": 1e-9,
        **{f"{m}_{o}": v[:, k] for m, v in p.items() for k, o in enumerate(ul.OUTCOMES)},
    })  # fmt: skip


def target(mid: int, days: int, season: int = 2026, bundles: tuple[str, str] = ("england", "spain")
           ) -> dict[str, Any]:  # fmt: skip
    mon = MON + timedelta(days=days)
    return {"match_id": mid, "comp": "CL", "season": season, "monday": mon,
            "kickoff": mon + timedelta(days=1, hours=20), "home": 1, "away": 2, "league_home": 39,
            "league_away": 140, "bundle_home": bundles[0], "bundle_away": bundles[1], "hg": 1,
            "ag": 0, "neutral": False, "swapped": False, "cross": True,
            "phase": "league_phase"}  # fmt: skip


def side(mid: int, which: str, ok: bool = True) -> dict[str, Any]:
    return {"match_id": mid, "side": which, "att_mean": 0.1, "def_mean": 0.0, "att": [0.1] * D,
            "def": [0.0] * D, "rho": [-0.05] * D, "kappa": [0.0] * D, "cold": False,
            "gates_ok": ok}  # fmt: skip


def test_each_look_reads_its_own_matches() -> None:
    a, b, c = ul.windows()
    assert [w.look.name for w in (a, b, c)] == ["look0", "look1", "look2"]
    assert a.cutoff == datetime(2027, 2, 1, tzinfo=UTC)  # final_by counts its own day
    assert b.cutoff == datetime(2027, 7, 1, tzinfo=UTC) and b.seasons == (2026,)
    assert c.cutoff == datetime(2028, 7, 1, tzinfo=UTC) and c.seasons == (2026, 2027)
    assert all(w.look.interval == pytest.approx(0.98334, abs=1e-6) for w in (a, b, c))
    tg = pl.DataFrame([target(1, -300, 2025), target(2, 0), target(3, 203), target(4, 210),
                       target(5, 400, 2027)])  # fmt: skip
    assert ul.live(tg, a)["match_id"].to_list() == [2, 3]
    assert ul.live(tg, b)["match_id"].to_list() == [2, 3, 4]
    assert ul.live(tg, c)["match_id"].to_list() == [2, 3, 4, 5]


def test_refused_before_its_date_and_after_a_pass(tmp_path: Path) -> None:
    store = LocalStore(tmp_path)
    with pytest.raises(SystemExit, match="after 2027-02-07"):
        ul.due(store, datetime(2027, 2, 6, tzinfo=UTC))
    w = ul.due(store, datetime(2027, 2, 8, tzinfo=UTC))
    assert w.look.name == "look0"
    lk.record(store, ul.MARKER, w.look, False, datetime(2027, 2, 8, tzinfo=UTC))
    with pytest.raises(SystemExit, match="after 2027-06-30"):  # one read, whatever it says
        ul.due(store, datetime(2027, 2, 9, tzinfo=UTC))
    w = ul.due(store, datetime(2027, 7, 1, tzinfo=UTC))
    lk.record(store, ul.MARKER, w.look, True, datetime(2027, 7, 1, tzinfo=UTC))
    with pytest.raises(SystemExit, match="never re-judged"):
        ul.due(store, datetime(2028, 7, 1, tzinfo=UTC))


def test_the_commands_refuse_before_any_result_is_read(monkeypatch: pytest.MonkeyPatch,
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
            return datetime(2026, 12, 22, tzinfo=UTC)

    monkeypatch.setattr(storage, "make_store", lambda _: LocalStore(tmp_path))
    monkeypatch.setattr(ses, "get_session", NoSession)
    monkeypatch.setattr(ul, "datetime", Clock)
    for cmd in (["sides", "--bundle", "england"], ["fit", "--part", "0/4"],
                ["judge", "--parts", "4"]):  # fmt: skip
        with pytest.raises(SystemExit, match="look0 is read once, after 2027-02-07"):
            ul.main([*cmd, "--run", "1"])


def test_a_side_from_a_failing_refit_is_left_out() -> None:
    tg = pl.DataFrame([target(1, 0), target(2, 7), target(3, 14, bundles=("spain", "england"))])
    rows = pl.DataFrame([side(m, s, ok=(m, s) != (2, "away")) for m in (1, 2, 3)
                         for s in ("home", "away")])  # fmt: skip
    got = ul.with_sides(tg, rows)
    assert got["match_id"].to_list() == [1, 3] and len(got["att_draws_home"][0]) == D
    eng = ul.sides_of(tg, "england")
    assert eng.select("match_id", "side").rows() == [(1, "home"), (2, "home"), (3, "away")]
    assert {"match_id", "monday", "team", "league", "side", "bundle"} <= set(eng.columns)


def test_refits_train_on_the_past_and_forecast_once(monkeypatch: pytest.MonkeyPatch) -> None:
    tg = pl.DataFrame([target(i, 7 * i - 140, 2025 if i < 20 else 2026) for i in range(40)])
    rows = pl.DataFrame([side(m, s) for m in range(40) for s in ("home", "away")])
    live = ul.with_sides(tg.filter(pl.col("season") == 2026), rows)
    refits = ul.grid(tg, live)
    assert [t for t, _ in refits] == [MON + timedelta(days=28 * i) for i in range(5)]
    assert sorted(m for _, g in refits for m in g["match_id"]) == list(range(20, 40))
    seen: list[tuple[datetime, int]] = []

    def post(train: pl.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
        seen.append((max(train["kickoff"].to_list()), train.height))
        return ({"c": np.full(D, 0.1), "h": np.full(D, 0.2), "Q": np.zeros((D, 13)),
                 "rho_u": np.full((D, 4), -0.05)},
                {"gates_ok": True, "rho_u": dict.fromkeys(ct.PHASES, -0.05)})  # fmt: skip

    monkeypatch.setattr(v3, "fit", lambda train, q, rho_u: post(train))
    monkeypatch.setattr(ct, "fit_redo", lambda train, q: post(train))
    monkeypatch.setattr(v3, "shifted", lambda p, t: t)
    elo = {i: float(10 * (i % 7)) for i in range(40)}
    out, diags = ul.run_refits(tg, cl.slim(rows), refits, elo)
    assert out["match_id"].to_list() == list(range(20, 40)) and len(diags) == 5
    assert all(last + ct.LAG <= t for (last, _), (t, _) in zip(seen[::2], refits, strict=True))
    assert seen[-1][1] > seen[0][1]  # later refits train on the live matches before them
    for m in ul.MODELS:
        p = out.select([f"{m}_{o}" for o in ul.OUTCOMES]).to_numpy()
        assert np.allclose(p.sum(axis=1), 1)


def test_the_right_model_passes_and_an_equal_one_does_not() -> None:
    w = ul.windows()[0]
    v = ul.verdict(scored(), w.gate, w.look.z)
    assert v["passed"], v["checks"]
    assert v["interval"] == pytest.approx(0.98334, abs=1e-6) and not v["worse"]
    even = ul.verdict(scored(c1_noise=0.6), w.gate, w.look.z)
    assert not even["checks"]["1 beats B_own"] and not even["passed"]
    diag = {"as_of": "2026-07-06T00:00:00", "own": {"gates_ok": True},
            "c1": {"gates_ok": False, "rhat": 1.02, "div_per_chain": [1, 0, 1, 0],
                   "transitions": 16000, "rho_u": dict.fromkeys(ct.PHASES, -0.05)}}  # fmt: skip
    text = "\n".join(ul.lines(v, "look0", [diag]))
    assert text.startswith("# O4, C1 v3 on UEFA matches, look0: PASS")
    assert "divergences 2 (within D135's" in text


def test_a_competition_fails_only_when_credibly_worse() -> None:
    w = ul.windows()[0]
    s = scored()
    bad = s.with_columns([  # in one competition C1 forecasts an even split
        pl.when(pl.col("comp") == "ECL").then(1 / 3).otherwise(pl.col(f"c1_{o}")).alias(f"c1_{o}")
        for o in ul.OUTCOMES
    ]).with_columns([  # and the baselines know that competition's chances exactly
        pl.when(pl.col("comp") == "ECL").then(s[f"c1_{o}"]).otherwise(pl.col(f"{b}_{o}"))
        .alias(f"{b}_{o}") for b in ("own", "elo") for o in ul.OUTCOMES
    ])  # fmt: skip
    v = ul.verdict(bad, w.gate, w.look.z)
    assert v["worse"] == ["ECL vs own", "ECL vs elo"]
    assert not v["checks"]["3 no competition credibly worse"]


def test_the_interval_is_the_looks() -> None:
    rng = np.random.default_rng(3)
    a, b = rng.normal(1.0, 0.2, 400), rng.normal(1.02, 0.2, 400)
    wide, usual = ul.compared(a, b, ul.windows()[0].look.z), ul.compared(a, b, lk.Z95)
    assert wide["rel"] == usual["rel"] and wide["hi"] > usual["hi"]
    old = ct.paired(a, b)
    assert usual["hi"] * b.mean() == pytest.approx(old["hi"], abs=1e-5)


def test_the_workflow_covers_every_bundle_and_part() -> None:
    import yaml

    jobs = yaml.safe_load(Path(".github/workflows/uefa_live.yml").read_text())["jobs"]
    assert jobs["sides"]["strategy"]["matrix"]["bundle"] == list(ct.BUNDLE_ORDER)
    parts = jobs["fit"]["strategy"]["matrix"]["part"]
    n = len(parts)
    assert parts == list(range(n)) and f"}}}}/{n} --run" in jobs["fit"]["steps"][-1]["run"]
    assert f"--parts {n} --run" in jobs["judge"]["steps"][-1]["run"]
