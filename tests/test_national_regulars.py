"""D115: missing regulars for national teams. The measure as of a match, where it enters the
national model, and the dev verdict. Synthetic data only; the sampler's recovery test runs where
pymc is installed (CI's model job)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
import pytest

from adatta.features import regulars as rg
from adatta.model import continental as ct
from adatta.model import national as nt
from adatta.model import national_regulars as nr

K = datetime(2019, 3, 21, 19, tzinfo=UTC)
USUAL = frozenset(range(11))


def tm(i: int, days: float, starters: frozenset[int] = USUAL, competitive: bool = True,
       team: int = 1) -> rg.TeamMatch:  # fmt: skip
    return rg.TeamMatch(i, team, K + timedelta(days=days), competitive, starters)


def got(rows: list[rg.TeamMatch], match: int) -> dict[str, Any] | None:
    m = rg.measure(rows).filter(pl.col("match_id") == match)
    return m.row(0, named=True) if m.height else None


def without(n: int) -> frozenset[int]:
    """The usual team with n of its players replaced by newcomers."""
    return frozenset(range(n, 11)) | frozenset(range(100, 100 + n))


def test_x_is_the_share_of_the_usual_team_against_the_sides_own_habit() -> None:
    usual = [tm(i, 30 * i) for i in range(6)]
    assert got(usual, 2) is None  # two earlier matches: too few
    third = got(usual, 3)
    assert third is not None and third["p"] == 1.0 and third["x"] is None  # no habit yet
    r = got([*usual, tm(6, 180, without(3))], 6)
    assert r is not None and r["p"] == pytest.approx(8 / 11) and r["regulars"] == 8
    assert r["x"] is not None and r["x"] == pytest.approx(8 / 11 - 1)
    # a side that always changes three is at its usual strength when it does so again
    rot = [*usual, *[tm(6 + i, 180 + 30 * i, without(3), competitive=False) for i in range(12)]]
    last = got(rot, 17)
    assert last is not None and last["p"] == pytest.approx(8 / 11)
    assert last["x"] == pytest.approx(0.0)


def test_friendlies_and_old_matches_do_not_make_regulars() -> None:
    usual = [tm(i, 30 * i) for i in range(3)]
    friendlies = [tm(10 + i, 100 + i * 10, without(11), competitive=False) for i in range(5)]
    r = got([*usual, *friendlies, tm(20, 200)], 20)
    assert r is not None and r["p"] == 1.0  # the friendlies' newcomers aren't regulars
    assert got([*usual, tm(21, 60 + 731)], 21) is None  # every match over two years old


def test_only_matches_final_by_kickoff_and_full_lineups_count() -> None:
    usual = [tm(i, 30 * i) for i in range(5)]
    r = tm(9, 200, without(4))
    base = got([*usual, r], 9)
    later = [tm(10, 200 + 2 / 24, without(11)), tm(11, 230, without(11))]  # one starts 2 h on
    assert base is not None and got([*usual, r, *later], 9) == base
    during = tm(8, 200 - 2 / 24, without(11))  # 2 h before: not final
    assert got([*usual, during, r], 9) == base
    short = tm(7, 170, frozenset(range(100, 110)))  # 10 known starters
    assert got([*usual, short, r], 9) == base and got([*usual, short], 7) is None


def _targets(n: int = 1, **kw: Any) -> pl.DataFrame:
    rows = []
    for i in range(n):
        k = K + timedelta(days=i)
        rows.append({"match_id": i, "league_id": "32", "type": "qualifier", "comp_conf": "UEFA",
                     "kickoff": k, "monday": ct.monday(k), "home": 1, "away": 2,
                     "conf_home": "UEFA", "conf_away": "UEFA", "role": "home", "hg": 1,
                     "ag": 0, **kw})  # fmt: skip
    return pl.DataFrame(rows, schema=nt.TARGET_SCHEMA)


def test_a_match_without_lineups_counts_as_no_difference() -> None:
    x = pl.DataFrame([{"match_id": 0, "team_id": 2, "p": 0.7, "x": -0.2, "regulars": 8},
                      {"match_id": 1, "team_id": 1, "p": 0.7, "x": None, "regulars": 8}],
                     schema=rg.SCHEMA)  # fmt: skip
    tg = nr.with_x(_targets(3), x)
    assert tg["x"].to_list() == [pytest.approx(0.2), 0.0, 0.0]  # the away side is the weakened
    assert tg["has_x"].to_list() == [True, False, False] and tg["match_id"].to_list() == [0, 1, 2]


def _post(beta: float | None) -> dict[str, Any]:
    k = 40
    out: dict[str, Any] = {
        "c": np.full(k, 0.25), "g": np.zeros((k, 2)), "h": np.full(k, 0.3),
        "h_u": np.full(k, 0.2), "conf": np.zeros((k, 5)), "sigma_w": np.full(k, 0.0),
        "sigma_u": np.full(k, 0.2), "sigma_o": np.full(k, 0.1), "phi": np.full(k, 50.0),
        "rho": np.full(k, -0.03), "s_last": np.zeros((k, 2)), "o_last": np.zeros((k, 2)),
        "teams": np.array([1.0, 2.0]), "team_conf": np.array([0.0, 0.0]),
    }  # fmt: skip
    return out if beta is None else {**out, "beta": np.full(k, beta)}


def test_the_term_moves_a_forecast_as_strength_does() -> None:
    tg = _targets().with_columns(x=pl.lit(-0.4))
    t = ct.monday(K)
    p, xg = nt.predict(_post(0.5), tg, t, 60)
    s = _post(None)
    s["s_last"] = np.tile([-0.2, 0.0], (40, 1))  # home side weaker by beta x
    q, xq = nt.predict(s, tg, t, 60)
    assert p == pytest.approx(q) and xg == pytest.approx(xq)
    plain, _ = nt.predict(_post(None), tg, t, 60)
    assert p[0, 0] < plain[0, 0]
    # no x on the row (or none known): the model without the term
    assert nt.predict(_post(0.5), _targets(), t, 60)[0] == pytest.approx(plain)
    assert nt.design(_targets(), t + timedelta(days=30), 1.0).x is None


# ------------------------------------------------------------------------------ the verdict


def _judged(lean: float, n: int = 600, conf: str = "UEFA", worse: str | None = None
            ) -> tuple[pl.DataFrame, pl.DataFrame]:  # fmt: skip
    """n matches whose outcomes follow the truth; the new forecast is the truth, the baseline is
    `lean` away from it (or the other way round for the matches of confederation `worse`)."""
    rng = np.random.default_rng(1)
    tg = _targets(n, conf_home=conf, conf_away=conf)
    draw, win = rng.uniform(0.2, 0.3, n), rng.uniform(0.2, 0.8, n)
    truth = np.stack([(1 - draw) * win, draw, (1 - draw) * (1 - win)], axis=1)
    out = np.array([rng.choice(3, p=p) for p in truth])
    tg = tg.with_columns(hg=pl.Series(np.where(out == 0, 2, 1), dtype=pl.Int64),
                         ag=pl.Series(np.where(out == 2, 2, 1), dtype=pl.Int64))  # fmt: skip
    flat = truth.mean(axis=0)
    other = truth + lean * (flat - truth)
    new, base = (truth, other) if worse is None else (other, truth)
    b = tg.with_columns(**{f"v0_{o}": pl.Series(base[:, k]) for k, o in enumerate(nr.OUTCOMES)})
    tg = tg.with_columns(
        refit=pl.col("monday"), x=pl.lit(-0.1), has_x=pl.lit(True), x_home=pl.lit(-0.1),
        x_away=pl.lit(None, dtype=pl.Float64), regulars_home=pl.lit(5, dtype=pl.Int64),
        regulars_away=pl.lit(None, dtype=pl.Int64),
        **{f"b_{o}": pl.Series(new[:, k]) for k, o in enumerate(nr.OUTCOMES)})  # fmt: skip
    return tg, b


DIAG = {"as_of": "2019-03-18T00:00:00+00:00", "gates_ok": True, "failed": [], "rhat": 1.0,
        "beta": [0.5, 0.1], "train_max_kickoff": "2019-03-17 00:00:00+00:00"}  # fmt: skip
SENS = {"0.25": [0.45, 0.1], "1": [0.52, 0.1]}
LEAK = {"n": 50, "changed": 0, "ok": True}


def test_a_better_model_passes_and_each_check_can_fail_it() -> None:
    new, base = _judged(0.8)
    text, rep = nr.judge(new, base, [DIAG], SENS, LEAK)
    assert rep["passed"] and rep["proven"] and "PASSES" in text
    assert rep["missing"]["4-6"]["n"] == 600 and rep["segments"]["UEFA"]["n"] == 600
    bad = {**DIAG, "gates_ok": False, "failed": ["divergences"]}
    for kw, check in (({"diags": [bad]}, "4"),
                      ({"sens": {**SENS, "1": [0.61, 0.1]}}, "4"),
                      ({"leak": {"n": 50, "changed": 1, "ok": False}}, "5")):  # fmt: skip
        args: dict[str, Any] = {"diags": [DIAG], "sens": SENS, "leak": LEAK, **kw}
        _, r = nr.judge(new, base, **args)
        assert not r["passed"] and [k[0] for k, v in r["checks"].items() if not v] == [check]


def test_a_worse_model_fails() -> None:
    new, base = _judged(0.8, worse="UEFA")
    text, rep = nr.judge(new, base, [DIAG], SENS, LEAK)
    assert not rep["passed"] and "FAILS" in text
    assert not [v for k, v in rep["checks"].items() if k[0] in "12" and v]


def test_matches_without_an_x_are_not_judged_and_the_matches_must_be_the_same() -> None:
    new, base = _judged(0.8)
    few = new.with_columns(has_x=pl.col("match_id") < 300)
    _, rep = nr.judge(few, base, [DIAG], SENS, LEAK)
    assert rep["scores"]["log loss"]["n"] == 300
    with pytest.raises(ValueError, match="baseline"):
        nr.judge(new, base[1:], [DIAG], SENS, LEAK)
    with pytest.raises(ValueError, match="baseline"):
        nr.judge(new, base.with_columns(hg=pl.lit(7, dtype=pl.Int64)), [DIAG], SENS, LEAK)
    with pytest.raises(ValueError, match="widths"):
        nr.judge(new, base, [DIAG], {"1": [0.5, 0.1]}, LEAK)


def test_leakage_catches_an_x_that_used_a_later_match() -> None:
    rows = [tm(100 + i, 30 * i - 400) for i in range(8)] + [tm(0, 0, without(3))]
    sc = nr.with_x(_targets(), rg.measure(rows)).with_columns(refit=pl.col("monday"))
    end = [{"as_of": ct.monday(K).isoformat(), "train_max_kickoff": "2019-03-17 00:00:00+00:00"}]
    assert sc["x_home"][0] is not None and nr.leakage(sc, rows, end)["ok"]
    assert not nr.leakage(sc.with_columns(x_home=pl.lit(0.3)), rows, end)["ok"]
    late = [{**end[0], "train_max_kickoff": K.isoformat()}]
    assert not nr.leakage(sc, rows, late)["ok"]


def test_the_sampler_recovers_beta() -> None:
    pytest.importorskip("pymc")
    rng = np.random.default_rng(3)
    n, teams = 600, 12
    s = rng.normal(0, 0.5, teams)
    h = rng.integers(0, teams, n)
    a = (h + rng.integers(1, teams, n)) % teams
    x = rng.normal(0, 0.4, n)
    gap = (s[h] - s[a]) / 2 + 0.8 * x / 2
    k = [K + timedelta(days=int(d)) for d in np.sort(rng.integers(0, 700, n))]
    confs = np.array(nt.CONFS)[np.arange(teams) % len(nt.CONFS)]
    tg = pl.DataFrame({
        "match_id": np.arange(n), "league_id": ["32"] * n, "type": rng.choice(nt.TYPES, n),
        "comp_conf": ["UEFA"] * n, "kickoff": k, "monday": [ct.monday(i) for i in k], "home": h,
        "away": a, "conf_home": confs[h], "conf_away": confs[a], "role": ["neutral"] * n,
        "hg": rng.poisson(np.exp(0.2 + gap)), "ag": rng.poisson(np.exp(0.2 - gap)),
    }, schema=nt.TARGET_SCHEMA).with_columns(x=pl.Series(x))  # fmt: skip
    t = ct.monday(K + timedelta(days=720))
    post, diag = nt.fit(nt.training(tg, t), t, draws=300, tune=400, target_accept=0.9)
    b = post["beta"]
    assert abs(b.mean() - 0.8) < 3 * b.std() and b.std() < 0.25 and diag["divergences"] < 20
