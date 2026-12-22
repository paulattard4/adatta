"""D129's play-off look, with D141's check (config/playoffs_live_gate.yml): the 2026/27 play-off
trial forecasts at T-24h, both groups pooled, each 1X2 outcome's ECE within its noise floor
(A1's form, the floor at 1 - 0.05 / 3 so a correct model fails about 5% of the time over the
three outcomes). Read once, after OPENS_AFTER; `run` refuses before then.

Reported beside the verdict, never gating: each group's ECE and floor, each outcome's level,
second legs' draws, 1X2 log loss and RPS against the pooled base rates, and the dev
reference's 2019-2023 matches (scored 2026-12-17, run 50074925563) against their own floor.

  python -m adatta.eval.playoffs_look run [--out reports/playoffs_look]

Metrics only in logs (the repo is public). No odds are read.
"""

from __future__ import annotations

import argparse
import io
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from adatta.eval.phase2 import ece

GATE_PATH = Path("config/playoffs_live_gate.yml")
SEASONS = (2026,)
MILESTONE = "T-24h"
GROUPS = ("bundles", "baseline")
ECE_BINS = 10
FLOOR_QUANTILE = 0.98333  # 1 - 0.05 / 3
N_SIMS = 2000
SEED = 20261218
DEV_RUN = "50074925563"
DEV_SEASONS = (2019, 2020, 2021, 2022, 2023)
OPENS_AFTER = datetime(2027, 7, 1, tzinfo=UTC)
FINISHED = ("FT", "AET", "PEN")
OUTCOMES = ("home", "draw", "away")
OUT_DEFAULT = "reports/playoffs_look"
# D129's registered population: the five bundles' model and the baseline families C2 and
# Phase 6 waves A and B (`playoff_trial.TRIAL_FAMILIES`). Other trial rows (D155's Serie C)
# are their own test and never enter this look.
FAMILIES = ("bundles", "c2", "p6a", "p6b")


def outcome(df: pl.DataFrame) -> np.ndarray:
    """0 home, 1 draw, 2 away, from the 90-minute score."""
    hg, ag = df["hg"].to_numpy(), df["ag"].to_numpy()
    return np.where(hg > ag, 0, np.where(hg == ag, 1, 2))


def probs(df: pl.DataFrame) -> np.ndarray:
    p = df.select("p_home", "p_draw", "p_away").to_numpy().astype(np.float64)
    return np.asarray(p / p.sum(axis=1, keepdims=True))


def floors(p: np.ndarray, q: float = FLOOR_QUANTILE, n_sims: int = N_SIMS, seed: int = SEED,
           bins: int = ECE_BINS) -> list[float]:  # fmt: skip
    """Each outcome's noise floor: the q-quantile of a perfectly calibrated forecast's ECE on
    these forecasts, outcomes drawn jointly from them (A1's `a1_calibration` form)."""
    rng = np.random.default_rng(seed)
    cum = p.cumsum(axis=1)
    sims: list[list[float]] = [[], [], []]
    for _ in range(n_sims):
        ys = (rng.random(len(p))[:, None] > cum).sum(axis=1)
        for k in range(3):
            sims[k].append(ece(p[:, k], (ys == k).astype(float), bins))
    return [float(np.quantile(s, q)) for s in sims]


def calibration(df: pl.DataFrame) -> dict[str, Any]:
    """Each outcome's ECE against its floor, and its level (mean forecast, observed share)."""
    if df.is_empty():
        return {"n": 0, "pass": False}
    p, y = probs(df), outcome(df)
    lim = floors(p)
    out: dict[str, Any] = {"n": df.height}
    for k, name in enumerate(OUTCOMES):
        e = ece(p[:, k], (y == k).astype(float), ECE_BINS)
        out[name] = {"ece": e, "floor": lim[k], "pass": bool(e <= lim[k]),
                     "forecast": float(p[:, k].mean()),
                     "observed": float((y == k).mean())}  # fmt: skip
    out["pass"] = all(out[n]["pass"] for n in OUTCOMES)
    return out


def scores(df: pl.DataFrame) -> dict[str, float]:
    """1X2 log loss and RPS, the forecasts' and the pooled base rates' on the same matches."""
    p, y = probs(df), outcome(df)
    base = np.bincount(y, minlength=3) / len(y)
    onehot = np.eye(3)[y]

    def ll(q: np.ndarray) -> float:
        return float(-np.log(np.clip(q[np.arange(len(y)), y], 1e-12, 1)).mean())

    def rps(q: np.ndarray) -> float:
        c, o = q.cumsum(axis=1)[:, :2], onehot.cumsum(axis=1)[:, :2]
        return float(((c - o) ** 2).sum(axis=1).mean() / 2)

    b = np.broadcast_to(base, p.shape)
    return {"log_loss": ll(p), "log_loss_base": ll(b), "rps": rps(p), "rps_base": rps(b)}


def legs(df: pl.DataFrame) -> pl.DataFrame:
    """`leg`: 1 or 2 where the same two sides meet twice in a season's round, else 0."""
    key = [pl.col("season"), pl.col("round"), pl.min_horizontal("home", "away"),
           pl.max_horizontal("home", "away")]  # fmt: skip
    return df.with_columns(
        leg=pl.when(pl.len().over(key) == 2)
        .then(pl.col("kickoff").rank("ordinal").over(key).cast(pl.Int64))
        .otherwise(0)
    )


def second_legs(df: pl.DataFrame) -> dict[str, float]:
    s = legs(df).filter(pl.col("leg") == 2)
    if s.is_empty():
        return {"n": 0}
    y = outcome(s)
    return {"n": float(s.height), "draw_forecast": float(probs(s)[:, 1].mean()),
            "draw_observed": float((y == 1).mean())}  # fmt: skip


def verdict(live: pl.DataFrame, dev: pl.DataFrame | None, left_out: int = 0) -> dict[str, Any]:
    """The look: the pooled check on the 2026/27 matches gates; the rest is reported."""
    pooled = calibration(live)
    out: dict[str, Any] = {
        "decision": "D129, D141", "milestone": MILESTONE, "left_out": left_out,
        "pooled": pooled, "passed": bool(pooled["pass"]),
        "groups": {g: calibration(live.filter(pl.col("group") == g)) for g in GROUPS},
        "second_legs": second_legs(live) if live.height else {"n": 0},
        "scores": scores(live) if live.height else {},
    }  # fmt: skip
    if dev is not None and dev.height:
        out["dev_reference"] = {"run": DEV_RUN, **calibration(dev), "gating": False,
                                "second_legs": second_legs(dev)}  # fmt: skip
    return out


def markdown(v: dict[str, Any]) -> str:
    ok = {True: "pass", False: "FAIL"}

    def cal(c: dict[str, Any]) -> str:
        if not c.get("n"):
            return "no matches"
        return "; ".join(f"{n} ECE {c[n]['ece']:.3f} (floor {c[n]['floor']:.3f}), level "
                         f"{c[n]['forecast']:.3f} vs {c[n]['observed']:.3f}"
                         for n in OUTCOMES) + f" (n {c['n']})"  # fmt: skip

    lines = ["# D129's play-off look (D141's check), 2026/27 at T-24h", "",
             f"**Verdict: {'PASS' if v['passed'] else 'FAIL'}** (pooled, every outcome within "
             f"its floor; {v['left_out']} finished matches without a T-24h forecast left out)",
             "", f"- pooled: {cal(v['pooled'])}"]  # fmt: skip
    for g, c in v["groups"].items():
        lines.append(f"- {g} (reported): {cal(c)}")
    s = v["second_legs"]
    if s.get("n"):
        lines.append(f"- second legs' draws: forecast {s['draw_forecast']:.3f}, observed "
                     f"{s['draw_observed']:.3f} (n {int(s['n'])})")  # fmt: skip
    if v["scores"]:
        x = v["scores"]
        lines.append(f"- 1X2 log loss {x['log_loss']:.4f} (base rates {x['log_loss_base']:.4f}), "
                     f"RPS {x['rps']:.4f} (base rates {x['rps_base']:.4f})")  # fmt: skip
    if "dev_reference" in v:
        d = v["dev_reference"]
        lines.append(f"- dev reference, run {d['run']} (reported, never gating): {cal(d)}: "
                     f"{ok[bool(d['pass'])]}")  # fmt: skip
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------ loading


def load_live(session: Any, seasons: Sequence[int] = SEASONS,
              families: Sequence[str] = FAMILIES) -> tuple[pl.DataFrame, int]:  # fmt: skip
    """The finished 2026/27 play-off matches' T-24h trial forecasts (90-minute scores) of
    `families` (D129's registered population by default), and how many finished matches
    with a trial forecast have none at T-24h."""
    from sqlalchemy import select

    from adatta.db import models

    P, M, S, R = models.PlayoffTrial, models.Match, models.Season, models.MatchResult
    rows = session.execute(
        select(P.match_id, P.milestone, P.family, P.selections, M.round, M.home_team_id,
               M.away_team_id, M.kickoff_time, S.year, R.home_goals_nt, R.away_goals_nt)
        .join(M, M.match_id == P.match_id).join(S, S.season_id == M.season_id)
        .join(R, (R.match_id == M.match_id) & R.superseded_at.is_(None))
        .where(S.year.in_(list(seasons)), M.status.in_(FINISHED), P.family.in_(list(families)),
               R.home_goals_nt.is_not(None), R.away_goals_nt.is_not(None))
    ).all()  # fmt: skip
    seen = {r.match_id for r in rows}
    out = []
    for r in rows:
        if r.milestone != MILESTONE:
            continue
        p = {s[2]: float(s[3]) for s in r.selections if s[0] == "1X2"}
        out.append({"match_id": r.match_id, "group": "bundles" if r.family == "bundles"
                    else "baseline", "season": int(r.year), "round": r.round or "",
                    "home": r.home_team_id, "away": r.away_team_id, "kickoff": r.kickoff_time,
                    "hg": int(r.home_goals_nt), "ag": int(r.away_goals_nt),
                    "p_home": p["home"], "p_draw": p["draw"], "p_away": p["away"]})  # fmt: skip
    left_out = len(seen - {o["match_id"] for o in out})
    return pl.DataFrame(out), left_out


def load_dev(store: Any) -> pl.DataFrame | None:
    """The dev reference's predictions (eval.playoffs assemble), reported only."""
    from adatta.adapters.storage import try_get
    from adatta.eval.playoffs import PREFIX

    raw = try_get(store, f"{PREFIX}/reports/{DEV_RUN}/predictions.parquet")
    if raw is None:
        return None
    return pl.read_parquet(io.BytesIO(raw)).select(
        "match_id", "season", "round", "home", "away", "kickoff", "hg", "ag",
        "p_home", "p_draw", "p_away",
    )  # fmt: skip


def main(argv: Sequence[str] | None = None, now: datetime | None = None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="the look, once, after OPENS_AFTER")
    r.add_argument("--out", default=OUT_DEFAULT)
    args = ap.parse_args(argv)
    if (now or datetime.now(UTC)) <= OPENS_AFTER:
        raise SystemExit(f"the look opens after {OPENS_AFTER:%Y-%m-%d}; not read")
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.db.session import get_session

    with get_session() as s:
        live, left_out = load_live(s)
        s.rollback()
    v = verdict(live, load_dev(make_store(get_settings())), left_out)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdict.json").write_text(json.dumps(v, indent=1, default=str))
    (out / "verdict.md").write_text(markdown(v))
    print(markdown(v))


if __name__ == "__main__":
    main()
