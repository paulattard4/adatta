"""D152: the second divisions as forecasts (no database, no requests)."""

from __future__ import annotations

import io
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from adatta.eval import harness, holdout, tier2
from adatta.eval.metrics import markets, score_markets
from adatta.model import dixon_coles as dc

D = tier2.Division("p6b", "x", (1, 2, 3), (1, 9, 3), (1, 9, 3), (9, 3), ())


class Store:
    def __init__(self) -> None:
        self.data: dict[str, bytes] = {holdout.MARKER: b"{}"}

    def put(self, key: str, data: bytes) -> None:
        self.data[key] = data

    def get(self, key: str) -> bytes:
        if key not in self.data:
            raise FileNotFoundError(key)
        return self.data[key]

    def exists(self, key: str) -> bool:
        return key in self.data


def test_the_divisions_and_the_gate_are_what_was_approved() -> None:
    ds, g, cfg = tier2.divisions(), tier2.gate(), harness.load_config()
    assert len(ds) == 67 and len({d.id for d in ds}) == 67
    assert g["dev_seasons"] == cfg.dev_seasons and g["holdout_seasons"] == cfg.holdout_seasons
    assert g["opening"] in holdout.MARKERS and g["model"] in harness.MODELS
    by = {(d.family, d.bundle): d for d in ds}
    assert by["p6b", "finland"].leagues == (244, 1087)  # Ykkonen is Ykkosliiga's earlier name
    assert by["p6a", "greece"].leagues == (197, 494)
    assert by["p6b", "bosnia"].second == (316, 317)  # regions stay apart in the fit
    assert by["p6d", "argentina"].second == (129,)  # not the top flight's other ids
    for d in ds:
        assert not set(d.second) & set(d.stored[:1])


def _rows(league: list[int]) -> pl.DataFrame:
    at = datetime(2020, 3, 1, tzinfo=UTC)
    days = [at + timedelta(days=i) for i in range(len(league))]
    return pl.DataFrame({"match_id": range(len(league)), "league_id": league, "kickoff": days})


def test_a_second_division_result_counts_three_hours_after_its_match() -> None:
    df = tier2.annotate(_rows([1, 2, 3]), D, 3.0)
    assert df["league_id"].to_list() == [1, 9, 3]  # 2 was renamed 9
    assert df["target"].to_list() == [False, True, True]
    assert ((df["available_at"] - df["kickoff"]) == timedelta(hours=3)).all()
    assert tier2.as_division(df, D)["league_id"].to_list() == [1, 9, 9]


def _season(
    rng: np.random.Generator, season: int, league: int, teams: range
) -> list[dict[str, Any]]:
    start = datetime(season, 3, 2, 15, tzinfo=UTC)
    pairs = [(h, a) for h in teams for a in teams if h != a]
    rng.shuffle(pairs)
    return [{"league_id": league, "season": season, "kickoff": start + timedelta(days=2 * i),
             "home": int(h), "away": int(a), "hg": int(rng.poisson(1.6)),
             "ag": int(rng.poisson(1.1))} for i, (h, a) in enumerate(pairs)]  # fmt: skip


@pytest.fixture(scope="module")
def played() -> pl.DataFrame:
    rng = np.random.default_rng(3)
    rows = [r for s in (2018, 2019, 2024) for lg, t in ((1, range(8)), (9, range(8, 16)))
            for r in _season(rng, s, lg, t)]  # fmt: skip
    df = pl.DataFrame(rows).sort("kickoff").with_row_index("match_id")
    d = tier2.Division("p6b", "x", (1, 9), (1, 9), (1, 9), (9,), ())
    return tier2.annotate(df.with_columns(pl.col("match_id").cast(pl.Int64)), d, 3.0)


PLAIN = tier2.Division("p6b", "x", (1, 9), (1, 9), (1, 9), (9,), ())


def test_only_the_second_division_is_forecast_and_it_learns_in_season(played: pl.DataFrame) -> None:
    cfg = tier2.config(tier2.gate())
    pred = tier2.predictions(played, PLAIN, cfg, [2019])
    assert set(pred["league_id"].to_list()) == {9}
    assert pred.height == 56 * len(harness.MODELS)
    dc_rows = pred.filter(pl.col("model") == "dixon_coles").sort("as_of")
    assert max(dc_rows["n_prior_home"].to_list()) > 14  # last season's 14, and this season's so far
    for r in dc_rows.select("as_of", "n_train").unique().iter_rows(named=True):
        seen = played.filter(pl.col("available_at") <= r["as_of"]).height
        assert r["n_train"] == seen


def test_later_results_change_no_forecast(played: pl.DataFrame) -> None:
    cfg = tier2.config(tier2.gate())
    cut = datetime(2019, 4, 1, tzinfo=UTC)
    later = pl.col("kickoff") >= cut
    other = played.with_columns(hg=pl.when(later).then(9).otherwise(pl.col("hg")))
    cols = ["match_id", "model", "p_home", "p_draw", "p_away"]
    a, b = (tier2.predictions(x, PLAIN, cfg, [2019]).filter(pl.col("as_of") <= cut)
            .select(cols).sort("match_id", "model") for x in (played, other))  # fmt: skip
    assert a.height and a.equals(b)


def test_the_holdout_needs_its_key(played: pl.DataFrame) -> None:
    with pytest.raises(harness.HoldoutLocked):
        tier2.predictions(played, PLAIN, tier2.config(tier2.gate()), [2024])


def _pred(n: int, spread: float, said: float | None = None, seed: int = 1) -> pl.DataFrame:
    """Matches whose true strength gap has sd `spread`; the model says `said` (default: true)."""
    rng = np.random.default_rng(seed)
    gaps = rng.normal(0, spread, n)
    scale = 1.0 if said is None else said / spread
    rows = []
    flat, _ = dc.score_matrix(1.45, 1.15, -0.05, 30)
    base = markets(flat)
    for i, gap in enumerate(gaps):
        true, _ = dc.score_matrix(1.45 * np.exp(gap), 1.15 * np.exp(-gap), -0.05, 30)
        hg, ag = divmod(int(rng.choice(true.size, p=true.ravel() / true.sum())), true.shape[1])
        s = gap * scale
        m, tail = dc.score_matrix(1.45 * np.exp(s), 1.15 * np.exp(-s), -0.05, 30)
        for model, mk in (("dixon_coles", markets(m)), ("base_rate", base),
                          ("league_poisson", base)):  # fmt: skip
            rows.append({"match_id": i, "league_id": 9, "model": model, "cold_start": i % 10 == 0,
                         "hg": hg, "ag": ag, "tail_mass": tail if model == "dixon_coles" else 0.0,
                         "p_home": mk["1X2"][0], "p_draw": mk["1X2"][1], "p_away": mk["1X2"][2],
                         **score_markets(mk, hg, ag)})  # fmt: skip
    return pl.DataFrame(rows)


def test_dev_needs_both_baselines_beaten() -> None:
    g = tier2.gate()
    good = tier2.dev_verdict(_pred(600, 0.4), g, 400)
    assert good["pass"] and good["n"] == 540  # cold starts are left out
    assert 0 < good["detectable_on_holdout"] < 0.2
    assert not tier2.dev_verdict(_pred(600, 0.4, said=-0.4), g, 400)["pass"]


def test_a_right_model_passes_the_holdout_and_an_overconfident_one_does_not() -> None:
    g = tier2.gate()
    # seed 1's sample fails the calibration check by chance (a right model does about 1 in 6)
    right = tier2.holdout_verdict(_pred(900, 0.4, seed=2), g)
    assert right["pass"], right["checks"]
    over = tier2.holdout_verdict(_pred(900, 0.3, said=0.6, seed=2), g)
    assert not over["pass"]
    assert [c["check"] for c in over["checks"] if not c["pass"]]
    assert set(right["markets"]) == set(g["market_metrics"])


def _fake(good: set[int]) -> Any:
    def one(d: tier2.Division) -> dict[str, Any]:
        pred = _pred(500, 0.45, None if d.id in good else -0.45)
        pred = pred.with_columns(pl.col("match_id") + 1000 * d.id)
        return {"division": d, "seconds": 0.0, "data": "x", "counts": {"holdout_warm": 400},
                "pred": pred}  # fmt: skip

    def run(ds: Any, seasons: list[int], key: Any = None) -> list[dict[str, Any]]:
        return [one(d) for d in ds]

    return run


def test_each_window_is_read_once_and_only_dev_passers_go_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ds = tier2.divisions()[:3]
    monkeypatch.setattr(tier2, "divisions", lambda: ds)
    monkeypatch.setattr(tier2, "_all", _fake({ds[0].id, ds[2].id}))
    store = Store()
    with pytest.raises(SystemExit, match="passed dev"):
        tier2._run(store, "holdout", "h1", tmp_path)
    assert holdout.MARKERS["tier2"] not in store.data  # refused before the opening
    dev = tier2._run(store, "dev", "d1", tmp_path)
    assert dev["passed"] == sorted((ds[0].id, ds[2].id)) and dev["failed"] == [ds[1].id]
    with pytest.raises(SystemExit, match="read once"):
        tier2._run(store, "dev", "d2", tmp_path)
    rep = tier2._run(store, "holdout", "h1", tmp_path)
    assert sorted(rep["verdicts"]) == dev["passed"]
    assert json.loads(store.data[holdout.MARKERS["tier2"]])["run_id"] == "h1"
    with pytest.raises(SystemExit, match="read once"):
        tier2._run(store, "holdout", "h2", tmp_path)
    text = "\n".join([*tier2.show(dev), *tier2.show(rep)])
    assert "2 of 3 divisions pass" in text and "pooled (reported)" in text
    assert pl.read_parquet(io.BytesIO(store.data["tier2/h1/holdout.parquet"])).height


class _Session:
    def __init__(self, have: list[str]) -> None:
        self.have, self.rows = have, []  # type: ignore[var-annotated]

    def scalars(self, _query: Any) -> list[str]:
        return self.have

    def add(self, row: Any) -> None:
        self.rows.append(row)

    def flush(self) -> None:
        pass


def test_a_verdict_is_recorded_once_per_division() -> None:
    checks = [{"check": "1X2:log_loss", "pass": False}]
    mk = {"OU2.5:log_loss": {"served": True}, "BTTS:log_loss": {"served": False}}
    rep = {"verdicts": {"89": {"pass": True, "checks": [], "markets": mk},
                        "95": {"pass": False, "checks": checks, "markets": mk},
                        "120": {"pass": True, "checks": [], "markets": mk}},
           "manifest": {"run": "h1", "data": "x"}}  # fmt: skip
    session: Any = _Session(["phase1a_tier2_120"])
    rows = tier2.record(session, rep, {"verdicts": {"89": {"n": 5}}})
    assert [(r.model_name, r.status) for r in rows] == [
        ("phase1a_tier2_89", "champion"), ("phase1a_tier2_95", "rejected")]  # fmt: skip
    assert rows[0].manifest["markets_served"] == ["OU2.5:log_loss"]
    assert rows[1].manifest["reasons"] == ["1X2:log_loss"]
