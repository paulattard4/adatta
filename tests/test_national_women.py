"""D117: women's internationals. Which sides and matches the model reads, the locked holdout,
and the verdict. Synthetic data only; the model itself is the men's (test_national.py)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from adatta.adapters import normalize
from adatta.adapters.storage import LocalStore
from adatta.db import models
from adatta.db.models import Base
from adatta.eval import holdout as ho
from adatta.eval.harness import HoldoutKey, HoldoutLocked
from adatta.model import continental as ct
from adatta.model import national as nt
from adatta.model import national_women as nw

K = datetime(2023, 4, 6, 18, tzinfo=UTC)


class World:
    """Two men's UEFA sides and one Asian, the women's sides of those countries, and others."""

    def __init__(self) -> None:
        engine = create_engine("sqlite://")
        Base.metadata.create_all(engine)
        self.s = Session(engine)
        normalize.ensure_source(self.s)
        self.ids: dict[str, int] = {}
        self.seasons: dict[str, int] = {}
        for a, b, lg in (("Norway", "Malta", "32"), ("North Korea", "Japan", "30")):
            self.match(a, b, lg, K - timedelta(days=900))

    def team(self, name: str) -> int:
        if name not in self.ids:
            t = models.Team(source_id=normalize.SOURCE_ID, source_ref=str(len(self.ids) + 1),
                            name=name, is_national=True, gender=normalize.gender_of(name),
                            team_level=normalize.team_level_of(name))  # fmt: skip
            self.s.add(t)
            self.s.flush()
            self.ids[name] = t.team_id
        return self.ids[name]

    def match(self, home: str, away: str, lg: str, kickoff: datetime,
              score: tuple[int, int] | None = (1, 0)) -> int:  # fmt: skip
        if lg not in self.seasons:
            c = normalize.ensure_competition(
                self.s, league_id=int(lg), name=lg, country="World", level="senior",
                tier="national", is_national=True,
            )  # fmt: skip
            row = models.Season(competition_id=c.competition_id, year=2023)
            self.s.add(row)
            self.s.flush()
            self.seasons[lg] = row.season_id
        n = self.s.query(models.Match).count()
        m = models.Match(source_id=normalize.SOURCE_ID, source_ref=f"m{n}", kickoff_time=kickoff,
                         season_id=self.seasons[lg], home_team_id=self.team(home),
                         away_team_id=self.team(away), status="FT" if score else "NS")  # fmt: skip
        self.s.add(m)
        self.s.flush()
        if score:
            self.s.add(models.MatchResult(
                match_id=m.match_id, source_id=normalize.SOURCE_ID, observed_at=kickoff,
                home_goals_nt=score[0],
                away_goals_nt=score[1]))  # fmt: skip
            self.s.flush()
        return m.match_id


def test_a_side_takes_its_countrys_confederation_and_other_spellings_are_one_side(
        tmp_path: Path) -> None:  # fmt: skip
    w = World()
    for name in ("Norway W", "Norway U20 W", "North Korea W", "Korea DPR W", "Hertha Berlin W"):
        w.team(name)
    conf, side = nw.sides(w.s, LocalStore(tmp_path))
    assert conf == {w.ids["Norway W"]: "UEFA", w.ids["North Korea W"]: "AFC",
                    w.ids["Korea DPR W"]: "AFC"}  # fmt: skip
    assert side[w.ids["Korea DPR W"]] == side[w.ids["North Korea W"]] == w.ids["North Korea W"]


def test_targets_are_senior_womens_matches_once_each(tmp_path: Path) -> None:
    w = World()
    keep = [w.match("Norway W", "Malta W", "1040", K),
            w.match("Japan W", "Korea DPR W", "666", K + timedelta(days=3))]  # fmt: skip
    w.match("North Korea W", "Japan W", "666", K + timedelta(days=3, hours=1))  # listed twice
    w.match("Norway U20 W", "Malta W", "666", K)  # a youth side
    w.match("Norway W", "Hertha Berlin W", "666", K)  # a club
    w.match("Norway W", "Japan W", "1245", K)  # not one of D117's competitions
    w.match("Norway W", "Malta W", "666", K + timedelta(days=9), None)  # not played
    w.match("Norway", "Malta", "10", K)  # men
    w.match("Norway W", "Malta W", "666", nw.DEV[1])  # the holdout
    tg = nw.targets(w.s, LocalStore(tmp_path))
    assert tg["match_id"].to_list() == keep
    assert tg["away"].to_list() == [w.ids["Malta W"], w.ids["Korea DPR W"]]
    assert tg["type"].to_list() == ["qualifier", "friendly"]
    # and the men's model reads none of them
    men = nt.targets(w.s, LocalStore(tmp_path))
    assert set(men["home"].to_list()) <= {w.ids["Norway"], w.ids["North Korea"]}


def test_euro_2022_qualifiers_are_not_finals(tmp_path: Path) -> None:
    w = World()
    w.match("Norway W", "Malta W", "743", datetime(2020, 9, 1, tzinfo=UTC))
    w.match("Norway W", "Malta W", "743", datetime(2022, 7, 7, tzinfo=UTC))
    tg = nw.targets(w.s, LocalStore(tmp_path))
    assert tg["type"].to_list() == ["qualifier", "finals"]
    assert [nt.elo_k(x) for x in tg["league_id"]] == [40, 50] and nt.elo_k("8") == 60


def test_the_holdout_needs_its_own_marker_and_a_dev_pass(tmp_path: Path) -> None:
    for key in (None, HoldoutKey("r", "international")):
        with pytest.raises(HoldoutLocked):
            nw.check_upto(nw.HOLDOUT[1], key)
    nw.check_upto(nw.HOLDOUT[1], HoldoutKey("r", "women"))
    with pytest.raises(ValueError, match="end with"):
        nw.check_upto(nw.HOLDOUT[1] + timedelta(days=1), HoldoutKey("r", "women"))
    store = LocalStore(tmp_path)
    store.put(ho.MARKER, b"{}")
    store.put("women/dev1/verdict.json", json.dumps({"passed": False}).encode())
    with pytest.raises(HoldoutLocked, match="stays closed"):
        nw.claim(store, "h1", "dev1", "abc")
    store.put("women/dev2/verdict.json", json.dumps({"passed": True}).encode())
    assert nw.claim(store, "h1", "dev2", "abc")["run_id"] == "h1"
    with pytest.raises(HoldoutLocked, match="once"):
        nw.claim(store, "h2", "dev2", "abc")
    assert ho.unlock(store, "h1", nw.model_name(), "women").opening == "women"


def test_the_womens_refits_are_stored_apart_from_the_mens() -> None:
    t = datetime(2023, 4, 3, tzinfo=UTC)
    assert nw.refit_key(t) != nt._cache_key(t, 1.0, 1.0) and nw.refit_key(t).startswith("women/")
    assert nw.refit_key(t, 0.5) != nw.refit_key(t)


# ------------------------------------------------------------------------------ the verdict


def _scored(n: int = 900, confs: tuple[str, str] = ("UEFA", "UEFA")
            ) -> tuple[pl.DataFrame, Any, Any]:  # fmt: skip
    """n matches with outcomes drawn from `truth`, and a duller forecast of them."""
    rng = np.random.default_rng(2)
    draw, win = rng.uniform(0.15, 0.3, n), rng.uniform(0.1, 0.9, n)
    truth = np.stack([(1 - draw) * win, draw, (1 - draw) * (1 - win)], axis=1)
    out = np.array([rng.choice(3, p=p) for p in truth])
    k = [K + timedelta(hours=i) for i in range(n)]
    f = pl.DataFrame({"match_id": np.arange(n), "kickoff": k,
                      "type": ["friendly", "qualifier"] * (n // 2),
                      "conf_home": [confs[0]] * n, "conf_away": [confs[1]] * n,
                      "hg": np.where(out == 0, 2, 1), "ag": np.where(out == 2, 2, 1)})  # fmt: skip
    return f, truth, truth + 0.6 * (truth.mean(axis=0) - truth)


def _with(f: pl.DataFrame, p: Any) -> pl.DataFrame:
    return f.with_columns(**{f"v0_{o}": pl.Series(p[:, j]) for j, o in enumerate(nw.OUTCOMES)})


DIAG = {"as_of": "x", "gates_ok": True, "failed": [], "rhat": 1.0, "seconds": 9.0}
SENS = {k: {"passed": True, "worst": 0.2, "detail": "c0"} for k in ("0.5", "2")}
LEAK = {"n": 50, "changed": 0, "ok": True}


def test_a_model_better_than_elo_passes_and_a_worse_one_fails() -> None:
    f, good, dull = _scored()
    text, rep = nw.judge(_with(f, good), dull, [DIAG], SENS, LEAK, "dev")
    assert rep["passed"] and "PASSES on dev" in text
    assert rep["segments"]["UEFA"]["n"] == 900 and rep["segments"]["friendlies"]["n"] == 450
    _, rep = nw.judge(_with(f, dull), good, [DIAG], SENS, LEAK, "dev")
    assert not rep["passed"] and not [v for k, v in rep["checks"].items() if k[0] in "12" and v]


def test_inference_and_leakage_decide_dev_but_not_the_holdout() -> None:
    f, good, dull = _scored()
    bad = {**DIAG, "gates_ok": False, "failed": ["rhat"]}
    worse = {**SENS, "2": {"passed": False, "worst": 1.4, "detail": "h0"}}
    leak = {"n": 50, "changed": 2, "ok": False}
    for args in (([bad], SENS, LEAK), ([DIAG], worse, LEAK), ([DIAG], SENS, leak)):
        assert not nw.judge(_with(f, good), dull, *args, "dev")[1]["passed"]
    text, rep = nw.judge(_with(f, good), dull, [bad], None, leak, "the holdout")
    assert rep["passed"] and "Checks 1 to 3 decide" in text


def test_matches_between_confederations_are_their_own_segment() -> None:
    f, good, dull = _scored(confs=("UEFA", "AFC"))
    _, rep = nw.judge(_with(f, good), dull, [DIAG], SENS, LEAK, "dev")
    assert rep["segments"]["between confederations"]["n"] == 900
    assert rep["segments"]["UEFA"]["n"] == 0


def test_prior_sensitivity_is_the_worst_move_in_posterior_sds() -> None:
    rng = np.random.default_rng(0)
    post = {k: rng.normal(0.3, 0.1, 4000) for k in
            ("c", "h", "h_u", "sigma_w", "sigma_u", "sigma_o")}  # fmt: skip
    post |= {"g": rng.normal(0, 0.1, (4000, 2)), "conf": rng.normal(0, 0.1, (4000, 5))}
    mean, _ = nt.headline(post)
    got = nw.shifts(post, {"0.5": mean, "2": {**mean, "h0": mean["h0"] + 0.15}})
    assert got["0.5"]["passed"] and not got["2"]["passed"]
    assert got["2"]["worst"] == pytest.approx(1.5, abs=0.1)


def test_outcomes_read_home_draw_away() -> None:
    assert ct.outcome(np.array([2, 1, 1]), np.array([1, 1, 2])).tolist() == [0, 1, 2]


# --------------------------------------------------------------------- v2's form (D118)


def test_without_its_terms_the_form_is_the_served_one() -> None:
    gap = np.linspace(-2.0, 2.0, 9)
    up, down = nt.goal_shift(gap)
    assert up == pytest.approx(gap) and down == pytest.approx(-gap)
    up, down = nt.goal_shift(gap, k=1e-6, b=1.0)
    assert up == pytest.approx(gap) and down == pytest.approx(-gap)


def test_a_gap_levels_off_and_the_weaker_side_falls_faster() -> None:
    gap = np.array([-3.0, -0.5, 0.0, 0.5, 3.0])
    up, down = nt.goal_shift(gap, k=0.33)
    assert np.all(np.abs(up) < np.abs(gap) + 1e-12) and np.abs(up).max() < 1 / 0.33
    assert up[3] == pytest.approx(0.5, abs=0.01) and up[4] == pytest.approx(2.30, abs=0.01)
    up, down = nt.goal_shift(gap, b=1.4)
    assert up.tolist() == pytest.approx([-4.2, -0.7, 0.0, 0.5, 3.0])  # home weaker: falls 1.4x
    assert down.tolist() == pytest.approx([3.0, 0.5, 0.0, -0.7, -4.2])


def _post(**more: Any) -> dict[str, Any]:
    k = 40
    out: dict[str, Any] = {
        "c": np.full(k, 0.25), "g": np.zeros((k, 2)), "h": np.full(k, 0.3),
        "h_u": np.full(k, 0.2), "conf": np.zeros((k, 5)), "sigma_w": np.full(k, 0.0),
        "sigma_u": np.full(k, 0.2), "sigma_o": np.full(k, 0.1), "phi": np.full(k, 50.0),
        "rho": np.full(k, -0.03), "s_last": np.tile([2.4, -0.6], (k, 1)),
        "o_last": np.zeros((k, 2)), "teams": np.array([1.0, 2.0]),
        "team_conf": np.array([0.0, 0.0]),
    }  # fmt: skip
    return out | {name: np.full(k, v) for name, v in more.items()}


def test_forecasts_read_the_terms_from_the_fit() -> None:
    row = {"home": 1, "away": 2, "conf_home": "UEFA", "conf_away": "UEFA", "kickoff": K,
           "type": "friendly", "role": "neutral"}  # fmt: skip
    t = K - timedelta(days=3)

    def big_win(post: dict[str, Any]) -> float:
        m = nt.matrices(post, row, t, 60, np.random.default_rng(0)).mean(axis=0)
        h, a = np.indices(m.shape)
        return float(m[h - a >= 4].sum())

    plain = big_win(_post())
    assert big_win(_post(k=1e-6, log_b=0.0)) == pytest.approx(plain)
    assert big_win(_post(k=0.33)) < plain  # a half-gap of 1.5 counts as 1.39
    assert big_win(_post(log_b=np.log(1.4))) > plain  # the weaker side scores less
    mean, _ = nt.headline(_post(k=0.33, log_b=0.3))
    assert mean["k0"] == pytest.approx(0.33) and mean["log_b0"] == pytest.approx(0.3)
    assert "k0" not in nt.headline(_post())[0]


def test_v2_is_stored_apart_from_v1_and_reports_against_it() -> None:
    t = datetime(2023, 4, 3, tzinfo=UTC)
    assert "/v2/" in nw.refit_key(t) and nw.FORM == {"level": True, "asym": True}
    f, good, dull = _scored()
    line = nw.against_v1(_with(f, good), _with(f, dull))
    assert line.startswith("Reported, v2 minus v1 (D117) on 900 dev matches: log loss -")
    diags = [{nw.MARGIN: q} for q in (0.84, 0.9, 0.97)]
    assert nw.margin_lines(diags)[0].endswith("1 of 3 outside [0.05, 0.95]")
    text, _ = nw.judge(_with(f, good), dull, [{**DIAG, **diags[0]}], SENS, LEAK, "dev")
    assert "v2 PASSES on dev" in text and "by refit: min 0.840" in text
