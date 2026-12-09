"""D116: the regional cups' reading (adatta.model.national_cups) on a small made-up world."""

from __future__ import annotations

import io
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from test_national_serve import fake_post

from adatta.adapters.storage import LocalStore
from adatta.model import continental as ct
from adatta.model import national as nt
from adatta.model import national_cups as nc

MON = datetime(2024, 3, 18, tzinfo=UTC)
TEAMS = [1, 2, 3, 4]


def frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=nt.TARGET_SCHEMA).sort("kickoff", "match_id")


def match(mid: int, kickoff: datetime, h: int, a: int, hg: int, ag: int, lg: str = "5",
          role: str = "home") -> dict[str, Any]:  # fmt: skip
    return {"match_id": mid, "league_id": lg, "type": nt.comp_type(lg), "comp_conf": "UEFA",
            "kickoff": kickoff, "monday": ct.monday(kickoff), "home": h, "away": a,
            "conf_home": "UEFA", "conf_away": "UEFA", "role": role, "hg": hg,
            "ag": ag}  # fmt: skip


def history() -> pl.DataFrame:
    rng = np.random.default_rng(1)
    rows, k = [], MON - timedelta(days=400)
    for i in range(300):
        h, a = rng.choice(TEAMS, 2, replace=False)
        role = ("home", "neutral", "swapped")[i % 3]
        rows.append(match(i + 1, k + timedelta(days=i), int(h), int(a), int(rng.poisson(1.5)),
                          int(rng.poisson(1.0)), role=role))  # fmt: skip
    return frame(rows)


def store_fit(store: LocalStore, t: datetime, train_end: datetime) -> None:
    buf = io.BytesIO()
    np.savez_compressed(buf, **fake_post(TEAMS))
    store.put(nc.fit_key(t), buf.getvalue())
    store.put(
        nc.fit_key(t) + ".json",
        json.dumps({"n_months": 150, "train_max_kickoff": train_end.isoformat()}).encode(),
    )


def test_cups_are_friendlies_and_not_training() -> None:
    assert nt.comp_type("849") == "friendly" and nt.comp_type("24") == "friendly"
    assert not nt.regional_cups() & nt.training_comps()


def test_a_match_takes_its_own_weeks_fit_else_the_week_before(tmp_path: Path) -> None:
    store = LocalStore(tmp_path)
    tg = history()
    end: datetime = tg["kickoff"].max()  # type: ignore[assignment]
    store_fit(store, MON - timedelta(days=7), end)  # only last week's fit is stored
    cups = frame([match(9001, MON + timedelta(days=2), 1, 2, 2, 0, lg="849", role="neutral"),
                  match(9002, MON + timedelta(days=16), 3, 4, 0, 0, lg="849")])  # fmt: skip
    scored, info = nc.score(store, tg, cups)
    assert scored["match_id"].to_list() == [9001] and info["unfit"] == 1
    assert scored["refit"][0] == MON - timedelta(days=7)
    p = scored.select([f"model_{o}" for o in nc.OUTCOMES]).to_numpy()
    assert np.allclose(p.sum(axis=1), 1.0)
    # the base rates are the earlier training matches' rates for the match's host role
    early = tg.filter(pl.col("kickoff") + nt.LAG <= MON - timedelta(days=7))
    neutral = early.filter(pl.col("role") == "neutral")
    y = ct.outcome(neutral["hg"].to_numpy(), neutral["ag"].to_numpy())
    want = np.bincount(y, minlength=3) / len(y)
    assert np.allclose(scored.select([f"base_{o}" for o in nc.OUTCOMES]).row(0), want)


def test_a_cup_result_never_moves_the_ratings(tmp_path: Path) -> None:
    tg = history()
    t = MON
    a = frame([match(9001, t + timedelta(days=1), 1, 2, 9, 0, lg="849")])
    b = frame([match(9001, t + timedelta(days=1), 1, 2, 0, 9, lg="849")])
    assert nc.elo_for(tg, a, t) == nc.elo_for(tg, b, t)
    later = frame([match(9002, t + timedelta(days=30), 1, 2, 1, 1, lg="849")])
    assert nc.elo_for(tg, later, t + timedelta(days=28)) == nc.elo_for(
        tg, later, t + timedelta(days=28))  # fmt: skip


def test_the_verdict_and_leakage(tmp_path: Path) -> None:
    store = LocalStore(tmp_path)
    tg = history()
    end: datetime = tg["kickoff"].max()  # type: ignore[assignment]
    for w in range(12):
        store_fit(store, MON + timedelta(days=7 * w), end)
    rng = np.random.default_rng(5)
    rows = []
    for i in range(60):
        h, a = (int(x) for x in rng.choice(TEAMS, 2, replace=False))
        kick = MON + timedelta(days=7 * (i % 12) + 2)
        rows.append(match(9000 + i, kick, h, a, int(rng.poisson(1.4)), int(rng.poisson(1.1)),
                          lg="849"))  # fmt: skip
    cups = frame(rows)
    scored, info = nc.score(store, tg, cups)
    leak = nc.leakage(store, tg, scored, info["diags"])
    assert leak == {"n": 50, "changed": 0, "ok": True}
    text, rep = nc.judge(scored, info, leak)
    assert set(rep["checks"]) == {
        "1 better than base rates (log loss and RPS, intervals below 0)",
        "2 not overconfident (home and away slopes)", "3 log loss within 1.0% of B_elo",
        "4 leakage"}  # fmt: skip
    assert rep["passed"] == all(rep["checks"].values()) and "Regional cups" in text
    # a fit whose training ran past its time is caught
    bad = {k: dict(v, train_max_kickoff=(MON + timedelta(days=200)).isoformat())
           for k, v in info["diags"].items()}  # fmt: skip
    assert not nc.leakage(store, tg, scored, bad)["ok"]
    # so is a cup match among the training targets
    assert not nc.leakage(store, tg.vstack(cups.head(1)), scored, info["diags"])["ok"]
