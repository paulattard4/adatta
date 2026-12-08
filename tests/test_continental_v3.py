"""C1 v3 (D112): each club's own European results. The offsets as of a match, where they enter
the forecast, the walk-forward grid, and the dev verdict. Synthetic data only; the sampler's
recovery test is in test_continental_model.py (CI's model job)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from adatta.model import continental as ct
from adatta.model import continental_v3 as v3

D = 30
MON = datetime(2019, 9, 16, tzinfo=UTC)


def post(u: np.ndarray, clubs: list[int], first: int = 2018, phi: float = 0.8,
         sigma: float = 0.2) -> dict[str, Any]:  # fmt: skip
    """A fit whose every draw has offsets u (clubs, seasons)."""
    return {"c": np.full(D, 0.1), "h": np.full(D, 0.2), "Q": np.zeros((D, 13)),
            "rho_u": np.full((D, 4), -0.05), "sigma_u": np.full(D, sigma),
            "phi_u": np.full(D, phi), "u": np.repeat(u[None], D, axis=0),
            "u_clubs": np.asarray(clubs, float), "u_first": np.array([float(first)])}  # fmt: skip


def target(mid: int, home: int, away: int, season: int = 2019, days: int = 0) -> dict[str, Any]:
    mon = MON + timedelta(days=days)
    return {"match_id": mid, "comp": "CL", "season": season, "monday": mon,
            "kickoff": mon + timedelta(days=1, hours=20), "home": home, "away": away,
            "bundle_home": "england", "bundle_away": "spain", "hg": 1, "ag": 0,
            "neutral": False, "cross": True, "phase": "group_stage",
            "att_draws_home": [0.1] * D, "def_draws_home": [0.0] * D,
            "att_draws_away": [0.1] * D, "def_draws_away": [0.0] * D,
            "rho_home": [0.0] * D, "kappa_home": [0.0] * D}  # fmt: skip


def test_an_offset_is_the_fitted_one_then_fades_then_the_prior() -> None:
    p = post(np.array([[0.1, 0.3], [0.0, -0.2]]), [10, 11])
    assert (v3.offset(p, 10, 2018) == 0.1).all() and (v3.offset(p, 10, 2019) == 0.3).all()
    nxt = v3.offset(post(np.array([[0.1, 0.3]]), [10], sigma=0.0), 10, 2021)  # two seasons on
    assert nxt == pytest.approx(np.full(D, 0.3 * 0.8**2))
    new = v3.offset(p, 99, 2019)  # never seen: its prior, centred on 0
    assert abs(new.mean()) < 0.2 and 0.1 < new.std() < 0.35
    assert (new == v3.offset(p, 99, 2019)).all()  # seeded: no forecast depends on another
    with pytest.raises(ValueError, match="before"):
        v3.offset(p, 10, 2017)


def test_the_gap_enters_both_rates_as_q_does() -> None:
    """A club's offset d moves the forecast exactly as Q moving by d would."""
    p = post(np.array([[0.0, 0.25], [0.0, -0.05]]), [10, 11])
    tg = pl.DataFrame([target(1, 10, 11)])
    got = ct.predict(p, v3.shifted(p, tg))
    q = {**p, "Q": np.zeros((D, 13))}
    q["Q"][:, 0] = 0.30  # england, the home side's bundle
    assert got == pytest.approx(ct.predict(q, tg), abs=1e-12)
    assert got[0, 0] > ct.predict(p, tg)[0, 0]  # better in Europe: likelier to win
    zero = post(np.zeros((2, 2)), [10, 11])
    assert ct.predict(zero, v3.shifted(zero, tg)) == pytest.approx(ct.predict(zero, tg))


def test_the_index_covers_the_training_clubs_and_every_season_between() -> None:
    tr = pl.DataFrame([target(1, 5, 7, 2016), target(2, 7, 9, 2019)])
    e = v3.Euro.of(tr)
    assert e.clubs == [5, 7, 9] and e.seasons == [2016, 2017, 2018, 2019]
    assert e.home.tolist() == [0, 1] and e.away.tolist() == [1, 2]
    assert e.season.tolist() == [0, 3]
    u = np.arange(12, dtype=float).reshape(1, 3, 4)
    assert e.gap(u).tolist() == [[0.0 - 4.0, 7.0 - 11.0]]


def test_the_draws_rebuild_the_walk() -> None:
    e = v3.Euro.of(pl.DataFrame([target(1, 5, 7, 2018), target(2, 7, 5, 2019)]))
    z = np.random.default_rng(1).normal(size=(6, 2, 2))
    flat = {"sigma_u": np.full(6, 0.2), "phi_u": np.full(6, 0.6), "z_u": z}
    out = e.offsets(flat, np.array([0, 5]))
    assert out["u"].shape == (2, 2, 2) and out["u_clubs"].tolist() == [5, 7]
    assert out["u"][1, 0, 0] == pytest.approx(0.2 * z[5, 0, 0])
    assert out["u"][1, 0, 1] == pytest.approx(0.6 * 0.2 * z[5, 0, 0] + 0.2 * 0.8 * z[5, 0, 1])


def test_the_prior_widths_scale_and_keep_their_mean() -> None:
    assert v3.phi_prior() == pytest.approx((8.0, 2.0))
    for s in (0.5, 2.0):
        a, b = v3.phi_prior(s)
        sd = np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
        assert a / (a + b) == pytest.approx(0.8)
        assert sd == pytest.approx(s * np.sqrt(16 / (100 * 11)))


# ------------------------------------------------------------------------- walk-forward


def many() -> pl.DataFrame:
    warm = [target(i, 10, 11, 2018, days=-7 * (40 - i)) for i in range(5)]
    return pl.DataFrame(warm + [target(100 + i, 10, 11, 2019, days=7 * i) for i in range(20)])


def fake_fit(seen: list[Any]) -> Any:
    def fitter(train: pl.DataFrame, with_q: bool, rho_u: bool, euro: v3.Euro) -> Any:
        seen.append((train, euro))
        u = np.zeros((len(euro.clubs), len(euro.seasons)))
        diag = {"gates_ok": True, "rhat": 1.0, "divergences": 0, "redone": False}
        return post(u, euro.clubs, euro.seasons[0]), diag

    return fitter


def test_the_parts_cover_every_dev_match_once_on_past_matches_only() -> None:
    tg, seen = many(), list[Any]()
    parts = [v3.run_part(tg, (i, 3), fake_fit(seen)) for i in range(3)]
    ids = sorted(m for rows, _ in parts for m in rows["match_id"].to_list()) \
        if all(r.height for r, _ in parts) else []  # fmt: skip
    assert ids == list(range(100, 120))
    times = [datetime.fromisoformat(d["as_of"]) for _, ds in parts for d in ds]
    assert len(set(times)) == len(times) and all((t - MON).days % 28 == 0 for t in times)
    for (train, euro), t in zip(seen, times, strict=True):
        assert (train["kickoff"] + ct.LAG <= t).all()
        assert euro.seasons[-1] <= 2019
    assert v3.leakage(tg) == {"n": 20, "changed": 0, "ok": True}


def test_an_empty_part_is_not_an_error() -> None:
    rows, diags = v3.run_part(many(), (9, 10), fake_fit([]))
    assert rows.is_empty() and diags == []


def test_a_second_redo_replaces_only_the_failing_refits() -> None:
    """D114."""
    tg = many()
    rows, diags = v3.run_part(tg, (0, 1), fake_fit([]))
    diags = [{**d, "c1": {**d["c1"], "gates_ok": k != 0}} for k, d in enumerate(diags)]
    again = [g for g in v3.grid(tg) if g[0].isoformat() == diags[0]["as_of"]]
    more, fresh = v3.run_refits(tg, again, fake_fit([]))
    more = more.with_columns(c1_home=pl.lit(0.5))
    out, ds = v3.replaced(rows, diags, more, fresh)
    assert sorted(out["match_id"]) == sorted(rows["match_id"]) and len(ds) == len(diags)
    assert all(d["c1"]["gates_ok"] for d in ds)
    old = rows.filter(~pl.col("match_id").is_in(more["match_id"].to_list())).sort("match_id")
    assert out.filter(pl.col("match_id").is_in(old["match_id"].to_list())).sort(
        "match_id").equals(old)  # fmt: skip
    last = [v3.grid(tg)[-1]]
    with pytest.raises(ValueError, match="failing"):  # a refit that passed is not touched
        v3.replaced(rows, diags, *v3.run_refits(tg, last, fake_fit([])))


# ------------------------------------------------------------------------------ verdict


def scored(n: int = 1200, better: float = 0.15, seed: int = 2) -> tuple[pl.DataFrame, Any, Any]:
    """(v3 rows, v2 rows, diags): the truth is a draw-free-ish 1X2; v2 is it, blurred."""
    rng = np.random.default_rng(seed)
    s = rng.normal(0.2, 0.8, n)
    true = np.stack([np.exp(s), np.full(n, 0.9), np.exp(-s)], axis=1)
    true /= true.sum(axis=1, keepdims=True)
    y = (rng.random(n)[:, None] > true.cumsum(axis=1)).sum(axis=1)
    blur = np.stack([np.exp(s + rng.normal(0, 4 * better, n)), np.full(n, 0.9), np.exp(-s)], 1)
    blur /= blur.sum(axis=1, keepdims=True)
    hg, ag = np.where(y == 0, 2, 1), np.where(y == 2, 2, 1)
    base = {"match_id": np.arange(n)}
    new = pl.DataFrame({**base, "comp": rng.choice(["CL", "EL", "ECL"], n), "hg": hg, "ag": ag,
                        "bundle_home": rng.choice(["england", "turkey"], n),
                        "bundle_away": ["spain"] * n, "c1_tail": np.zeros(n),
                        "prior_matches": rng.integers(0, 60, n),
                        **{f"c1_{o}": true[:, k] for k, o in enumerate(v3.OUTCOMES)}})  # fmt: skip
    old = pl.DataFrame({**base, **{f"c1_{o}": blur[:, k] for k, o in enumerate(v3.OUTCOMES)}})
    d = {"as_of": "2023-01-01T00:00:00+00:00", "c1": {"gates_ok": True, "rhat": 1.001,
         "divergences": 0}, "sigma_u": [0.1, 0.02], "phi_u": [0.8, 0.1],
         "offsets": {"1": 0.1}}  # fmt: skip
    return new, old, [d]


SENS = {k: {"sigma_u": [0.10, 0.02], "phi_u": [0.80, 0.10]} for k in ("0.5", "1.0", "2.0")}
LEAK = {"n": 50, "changed": 0, "ok": True}


def test_a_better_model_passes_and_a_worse_one_fails() -> None:
    new, old, diags = scored()
    text, rep = v3.judge(new, old, diags, SENS, LEAK)
    assert rep["passed"] and rep["proven"] and "PASSES" in text
    # the other way round: v3 is the blurred one
    worse = new.select(pl.exclude("^c1_(home|draw|away)$")).join(old, on="match_id")
    flat = new.select("match_id", "^c1_(home|draw|away)$")
    assert not v3.judge(worse, flat, diags, SENS, LEAK)[1]["passed"]


def test_no_gain_at_all_is_a_fail() -> None:
    new, _, diags = scored()
    same = new.select("match_id", "^c1_(home|draw|away)$")
    rep = v3.judge(new, same, diags, SENS, LEAK)[1]
    assert not rep["checks"]["1 log loss and RPS better, each upper bound under +0.10%"]


def test_each_safeguard_can_fail_the_verdict() -> None:
    new, old, diags = scored()
    bad = [{**diags[0], "c1": {**diags[0]["c1"], "gates_ok": False}}]
    assert not v3.judge(new, old, bad, SENS, LEAK)[1]["passed"]
    moved = {**SENS, "2.0": {"sigma_u": [0.13, 0.02], "phi_u": [0.8, 0.1]}}  # 1.5 sds
    assert not v3.judge(new, old, diags, moved, LEAK)[1]["passed"]
    assert not v3.judge(new, old, diags, SENS, {**LEAK, "ok": False})[1]["passed"]


def test_the_two_models_are_judged_on_the_same_matches() -> None:
    new, old, diags = scored()
    with pytest.raises(ValueError, match="same matches"):
        v3.judge(new, old.head(1000), diags, SENS, LEAK)


def test_dev_loads_no_holdout_or_live_season_and_no_odds() -> None:
    src = Path("adatta/model/continental_v3.py").read_text()
    assert "unlock" not in src and "also=" not in src and "dds_snap" not in src
    assert max(ct.seasons()[0]) == 2023
