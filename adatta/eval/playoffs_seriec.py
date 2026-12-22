"""D155: Serie C's play-offs as trials (docs/BEYOND_LEAGUES_PLAN.md "Serie C's play-offs as
trials"; gate config/playoffs_seriec_gate.yml; register O50).

    python -m adatta.eval.playoffs_seriec rules   # every stored 2022-2023 tie against its rule
    python -m adatta.eval.playoffs_seriec dev     # the dev reference, local, never on a Monday
    python -m adatta.eval.playoffs_seriec read    # the look: once, after 2027-07-01

`rules` checks config/playoff_rules.yml's Serie C entries on the dev seasons (the holdout
seasons are not read). `dev` scores the 2022-2023 play-off matches between two sides of
Serie C's Phase 1a fit, each from the fit as of the Monday before it (the live refit's day),
as a league match of the listed home side's group; reported, never gating. `read` is D141's
check on the 2026/27 trial forecasts at T-24h, family p6c only. Metrics only to stdout; no
odds are read.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from adatta.eval import playoffs_look as pl_look
from adatta.eval.selection import DEV, HoldoutRefused

GATE_PATH = Path("config/playoffs_seriec_gate.yml")
COMPETITIONS = (975, 976)
FAMILY, BUNDLE = "p6c", "italy_3"
SEASONS = (2026,)
DEV_SEASONS = (2022, 2023)
OPENS_AFTER = datetime(2027, 7, 1, tzinfo=UTC)
VERDICT = "playoffs_seriec/look.json"  # the look's verdict in the store (metrics only)
OUT = "reports/playoffs_seriec"


def load_gate(path: Path = GATE_PATH) -> dict[str, Any]:
    gate: dict[str, Any] = yaml.safe_load(path.read_text())["playoffs_seriec_gate"]
    return gate


# ------------------------------------------------------------------------------ the rules


def rules(session: Any) -> dict[str, Any]:
    from adatta.eval import playoffs as po

    d = po.load(session, DEV_SEASONS, comps=list(COMPETITIONS))
    parents = {k: list(a.parent) for k, a in po.apart().items()}
    return po.check(session, d, po.load_rules(), {BUNDLE: parents[COMPETITIONS[1]]})


def rule_lines(rep: dict[str, Any]) -> list[str]:
    out = [f"{lg}: {c.get('ties', 0)} ties, {c.get('problems', 0)} problems; level ties seeded "
           f"{c.get('seed_ties', 0)} (confirmed {c.get('seed_ok', 0)}, wrong "
           f"{c.get('seed_wrong', 0)}, unconfirmed {c.get('seed_unconfirmed', 0)}, listed "
           f"{c.get('seed_unknown', 0)})" for lg, c in rep["by_league"].items()]  # fmt: skip
    out += [f"problem: {p}" for p in rep["problems"]]
    out += [f"listed: {x['league']} {x['season']} {x['round']}: {x['why']}"
            for x in rep["seeded"] if x.get("why")]  # fmt: skip
    out += [f"unconfirmed: {x['league']} {x['season']} {x['round']} (who stayed up can't be "
            "read: the next season is a holdout one, or both sides played in it)"
            for x in rep["seeded"] if x["ok"] is None and not x.get("why")]  # fmt: skip
    return out


# ------------------------------------------------------------------------- dev reference


def monday_before(t: datetime) -> datetime:
    """The live weekly refit's as-of for a kickoff: 00:00 UTC of the Monday on or before it."""
    t = t.astimezone(UTC)
    day = (t - timedelta(days=t.weekday())).date()
    return datetime(day.year, day.month, day.day, tzinfo=UTC)


def dev_matches(session: Any, seasons: Sequence[int] = DEV_SEASONS) -> pl.DataFrame:
    """The finished play-off matches of both competitions in `seasons` (dev only), with each
    side's group that season (null where a side played no regular-season match of the fit)."""
    from sqlalchemy import select

    from adatta.db import models
    from adatta.eval import c2
    from adatta.features.playoff_apart import regular_leagues
    from adatta.sim import c2_serve as cs

    if set(seasons) - set(DEV):
        raise HoldoutRefused(f"seasons {list(seasons)} are not all dev seasons")
    M, S, C, R = models.Match, models.Season, models.Competition, models.MatchResult
    rows = session.execute(
        select(M.match_id, M.kickoff_time, M.round, M.home_team_id, M.away_team_id, S.year,
               R.home_goals_nt, R.away_goals_nt)
        .join(S, S.season_id == M.season_id).join(C, C.competition_id == S.competition_id)
        .join(R, (R.match_id == M.match_id) & R.superseded_at.is_(None))
        .where(C.source_ref.in_([str(x) for x in COMPETITIONS]), S.year.in_(list(seasons)),
               M.status.in_(pl_look.FINISHED), R.home_goals_nt.is_not(None))
        .order_by(M.kickoff_time, M.match_id)
    ).all()  # fmt: skip
    conf = next(f for f in cs.families() if f.name == FAMILY).config()
    classes = {int(k): dict(v) for k, v in conf.rounds.items()}

    def regular(lg: int, rnd: str) -> bool:
        return classes.get(lg, {}).get(c2.family(rnd)) == "regular"

    group = {y: regular_leagues(session, list(conf.bundles[BUNDLE]), y, regular)
             for y in {int(r.year) for r in rows}}  # fmt: skip
    return pl.DataFrame([{
        "match_id": r.match_id, "kickoff": r.kickoff_time.astimezone(UTC), "round": r.round,
        "home": r.home_team_id, "away": r.away_team_id, "season": int(r.year),
        "hg": int(r.home_goals_nt), "ag": int(r.away_goals_nt),
        "home_group": group[int(r.year)].get(r.home_team_id),
        "away_group": group[int(r.year)].get(r.away_team_id)} for r in rows],
        schema_overrides={"home_group": pl.Int64, "away_group": pl.Int64})  # fmt: skip


def dev(matches: pl.DataFrame, df: pl.DataFrame | None = None) -> pl.DataFrame:
    """Each match between two sides of the fit, scored as a league match of the home side's
    group from the fit as of the Monday before it: p_home, p_draw, p_away."""
    from adatta.eval import ranges as rg
    from adatta.model import backtest as bt
    from adatta.model import ranges

    conf, lgs, cfg = rg.scope(FAMILY, BUNDLE)
    df = bt._load(lgs) if df is None else df
    both = matches.filter(pl.col("home_group").is_not_null() & pl.col("away_group").is_not_null())
    out, fits = [], {}
    for r in both.iter_rows(named=True):
        as_of = monday_before(r["kickoff"])
        if as_of not in fits:
            fits[as_of] = ranges.fit_as_of(df, lgs, cfg, as_of, BUNDLE, conf)
        m, _ = fits[as_of].matrix(r["home"], r["away"], r["home_group"], cfg.max_goals)
        p = np.array([np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()])
        p = p / p.sum()
        out.append({**r, "as_of": as_of, "p_home": p[0], "p_draw": p[1], "p_away": p[2]})
    return pl.DataFrame(out)


def report(scored: pl.DataFrame, left_out: int) -> dict[str, Any]:
    return {"n": scored.height, "left_out": left_out, "calibration": pl_look.calibration(scored),
            "scores": pl_look.scores(scored),
            "second_legs": pl_look.second_legs(scored)}  # fmt: skip


# ------------------------------------------------------------------------------ the look


def verdict(live: pl.DataFrame, left_out: int) -> dict[str, Any]:
    cal = pl_look.calibration(live)
    return {"decision": "D155", "register": "O50", "n": live.height, "left_out": left_out,
            "calibration": cal, "scores": pl_look.scores(live) if live.height else {},
            "pass": bool(cal["pass"])}  # fmt: skip


def lines(v: dict[str, Any]) -> list[str]:
    c = v["calibration"]
    parts = [f"{k} ECE {c[k]['ece']:.3f} (floor {c[k]['floor']:.3f})" for k in pl_look.OUTCOMES
             if k in c]  # fmt: skip
    return [
        f"n {v['n']} (left out {v['left_out']}): "
        + "; ".join(parts)
        + (f" -> {'PASS' if v.get('pass', c['pass']) else 'FAIL'}")
    ]


def main(argv: Sequence[str] | None = None, now: datetime | None = None) -> None:
    from adatta.adapters.storage import make_store, try_get
    from adatta.config import get_settings
    from adatta.db.session import get_session

    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("rules", help="every stored 2022-2023 tie against its rule")
    d = sub.add_parser("dev", help="the dev reference (local, never on a Monday)")
    d.add_argument("--out", default=OUT)
    r = sub.add_parser("read", help="the look, once, after 2027-07-01")
    r.add_argument("--out", default=OUT)
    args = ap.parse_args(argv)
    now = now or datetime.now(UTC)
    if args.cmd == "rules":
        with get_session() as s:
            rep = rules(s)
            s.rollback()
        print("\n".join(rule_lines(rep)))
        return
    if args.cmd == "dev":
        if now.weekday() == 0:
            raise SystemExit("no backtest on a Monday (the live refits run): try again tomorrow")
        with get_session() as s:
            matches = dev_matches(s)
            s.rollback()
        scored = dev(matches)
        res = report(scored, matches.height - scored.height)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "dev.json").write_text(json.dumps(res, indent=1, default=str))
        print(
            f"dev reference (never gating): {scored.height} matches, "
            f"{res['left_out']} left out (a side not in the fit)"
        )
        print("\n".join(lines({"n": res["n"], "left_out": res["left_out"],
                               "calibration": res["calibration"]})))  # fmt: skip
        return
    if now <= OPENS_AFTER:
        raise SystemExit(f"the look opens after {OPENS_AFTER:%Y-%m-%d}; not read")
    store = make_store(get_settings())
    if try_get(store, VERDICT) is not None:
        raise SystemExit("the look is read once, and it has been")
    with get_session() as s:
        live, left_out = pl_look.load_live(s, SEASONS, families=(FAMILY,))
        s.rollback()
    v = verdict(live, left_out)
    store.put(VERDICT, json.dumps(v, default=str).encode())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "look.json").write_text(json.dumps(v, indent=1, default=str))
    print("\n".join(lines(v)))


if __name__ == "__main__":
    main()
