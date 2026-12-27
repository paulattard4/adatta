"""P3b-9 (D100): the player cards live batch (docs/PHASE3B_TASKS.md "Live batch").

Player cards are judged once, after the 2026/27 season, on O6's matches
(config/player_cards_live_gate.yml). `cards_shadow` stores each match's total, not each
side's count, so each side's distribution is rebuilt from the shadow row's own refit (its
stored draws) and referee by the code the shadow writes with (`sim.cards_shadow.match_pmfs`),
and checked against the stored total; a row off by more than TOL is dropped and counted.
Lineups-known uses the T-60m row, the pool the T-24h row, as on dev.

CLI (one stage per run):
  inputs                     read-only dry run over the window so far: what is stored, in
                             counts. No score, card or player statistic is read
  table  --quality Q --minutes RUN --rates DIGEST
                             the live player table (P3-d0's yellow rate and P3-b minutes
                             continued through the live season by the scorers_live
                             workflow's prep, minutes and quality --stat yellow stages), the
                             side distributions, checks 5 and 6; to R2
  judge  --table DIGEST      checks 1-4 at 97.5%, read once after the gate's date
The repo is public: logs carry counts and metrics, never data.
"""

from __future__ import annotations

import argparse
import io
import json
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from statistics import NormalDist
from typing import Any

import numpy as np
import polars as pl
import yaml
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from adatta.adapters.normalize import FINISHED
from adatta.adapters.storage import RawStore, make_store, try_get
from adatta.config import get_settings
from adatta.db import models
from adatta.eval import player_cards as ep
from adatta.eval import scorers as es

CONFIG = "config/player_cards_live_gate.yml"
PREFIX = "player_cards/live"
MARKER = f"{PREFIX}/verdict/read"
TOL = 1e-9
HORIZON_OF = {"T-60m": "lk", "T-24h": "24"}
KEY = es.KEY


def load_gate(path: str = CONFIG) -> dict[str, Any]:
    with open(path) as f:
        return dict(yaml.safe_load(f)["player_cards_live_gate"])


def z_of(interval: float) -> float:
    """The two-sided normal quantile of a central interval (0.975 -> 2.2414)."""
    return NormalDist().inv_cdf(1 - (1 - interval) / 2)


def _utc(t: datetime) -> datetime:
    return (t if t.tzinfo else t.replace(tzinfo=UTC)).astimezone(UTC)


# ------------------------------------------------------------------------------ window


def shadow_rows(session: Session, gate: dict[str, Any], now: datetime) -> pl.DataFrame:
    """The window's shadow rows at the two milestones, finished matches kicking off by
    `now`: one row per match x milestone with what the rebuild needs. No outcome."""
    S, M, Se, C = models.CardsShadow, models.Match, models.Season, models.Competition
    first = session.scalar(select(func.min(S.generated_at)))
    if first is None:
        return pl.DataFrame()
    rows = session.execute(
        select(S.match_id, S.milestone, S.model_run_id, S.referee, S.total, M.kickoff_time,
               M.home_team_id, M.away_team_id, Se.year, C.source_ref)
        .join(M, M.match_id == S.match_id).join(Se, Se.season_id == M.season_id)
        .join(C, C.competition_id == Se.competition_id)
        .where(S.milestone.in_([gate["o6_milestone"], gate["pool_milestone"]]),
               Se.year == gate["season"], M.kickoff_time >= first, M.kickoff_time <= now,
               M.status.in_(FINISHED))
    ).all()  # fmt: skip
    return pl.DataFrame(
        [{"match_id": r[0], "milestone": r[1], "model_run_id": r[2], "referee": r[3],
          "total": r[4], "kickoff": _utc(r[5]), "home": r[6], "away": r[7], "season": r[8],
          "league_id": int(r[9])} for r in rows],
        schema={"match_id": pl.Int64, "milestone": pl.Utf8, "model_run_id": pl.Int64,
                "referee": pl.Utf8, "total": pl.List(pl.Float64),
                "kickoff": pl.Datetime("us", "UTC"), "home": pl.Int64, "away": pl.Int64,
                "season": pl.Int64, "league_id": pl.Int64},
    )  # fmt: skip


def rebuild_sides(session: Session, store: RawStore, rows: pl.DataFrame,
                  loader: Any = None) -> tuple[pl.DataFrame, dict[str, Any]]:  # fmt: skip
    """Each shadow row's two side distributions (mean over draws), rebuilt from its refit
    and referee, kept only where the rebuilt total matches the stored one within TOL.
    `loader(model_run) -> (post, ix, clim, meta)` defaults to the stored refit."""
    from adatta.model import cards as mc
    from adatta.model import cards_live as cl
    from adatta.sim import cards_shadow as cs
    from adatta.sim import serve

    def default_loader(mr: models.ModelRun) -> Any:
        data = try_get(store, mr.trace_path) if mr.trace_path else None
        return None if data is None else cl.decode(data)

    load = loader or default_loader
    refits: dict[int, Any] = {}
    out: list[dict[str, Any]] = []
    stats: dict[str, Any] = {"rows": rows.height, "coherent": 0, "incoherent": 0,
                             "missing_refit": 0, "max_gap": 0.0}  # fmt: skip
    for r in rows.iter_rows(named=True):
        mrid = r["model_run_id"]
        if mrid not in refits:
            mr = session.get(models.ModelRun, mrid)
            refits[mrid] = load(mr) if mr is not None else None
        refit = refits[mrid]
        if refit is None:
            stats["missing_refit"] += 1
            continue
        post, ix, _, _ = refit
        f = serve.Fixture(r["match_id"], r["kickoff"], r["league_id"], r["home"], r["away"],
                          r["season"])  # fmt: skip
        try:
            joint, ph, pa = cs.match_pmfs(post, ix, f, r["referee"])
        except (AssertionError, KeyError):
            stats["incoherent"] += 1
            continue
        got = mc.joint_total(joint).mean(axis=0)
        want = np.asarray(r["total"], dtype=np.float64)
        n = max(len(got), len(want))
        gap = float(np.max(np.abs(np.pad(got, (0, n - len(got)))
                                  - np.pad(want, (0, n - len(want))))))  # fmt: skip
        stats["max_gap"] = max(stats["max_gap"], gap)
        if gap > TOL:
            stats["incoherent"] += 1
            continue
        stats["coherent"] += 1
        hz = HORIZON_OF[r["milestone"]]
        for team, p in ((r["home"], ph), (r["away"], pa)):
            out.append({"match_id": r["match_id"], "team_id": team, "horizon": hz,
                        "pmf": p.mean(axis=0).tolist()})  # fmt: skip
    sides = pl.DataFrame(out, schema={"match_id": pl.Int64, "team_id": pl.Int64,
                                      "horizon": pl.Utf8, "pmf": pl.List(pl.Float64)})  # fmt: skip
    return sides, stats


# ------------------------------------------------------------------------------ inputs


def inputs(session: Session, store: RawStore, now: datetime,
           gate: dict[str, Any] | None = None, loader: Any = None) -> dict[str, Any]:  # fmt: skip
    """The dry run: what the June batch will have, in counts. Reads the shadow, the refits,
    lineup snapshots and detail flags; never a card, a score or a player statistic."""
    from adatta.eval import harness
    from adatta.model import scorers_live as sl

    gate = gate or load_gate()
    S, M, Se, C = models.CardsShadow, models.Match, models.Season, models.Competition
    L, D = models.LineupSnapshot, models.MatchDetail
    rows = shadow_rows(session, gate, now)
    first = session.scalar(select(func.min(S.generated_at)))
    leagues = [str(x) for ls in harness.load_config().bundles.values() for x in ls]
    fixtures = session.execute(
        select(M.match_id, M.kickoff_time, M.round)
        .join(Se, Se.season_id == M.season_id).join(C, C.competition_id == Se.competition_id)
        .where(C.source_ref.in_(leagues), Se.year == gate["season"],
               M.kickoff_time >= first, M.kickoff_time <= now, M.status.in_(FINISHED))
    ).all() if first is not None else []  # fmt: skip
    window = {m: _utc(k) for m, k, rd in fixtures if (rd or "").startswith("Regular Season")}
    out: dict[str, Any] = {"as_of": now.isoformat(), "finished_regular": len(window)}
    by_ms = {ms: set(rows.filter(pl.col("milestone") == ms)["match_id"].to_list())
             for ms in (gate["o6_milestone"], gate["pool_milestone"])} if rows.height else {
             gate["o6_milestone"]: set(), gate["pool_milestone"]: set()}  # fmt: skip
    for ms, got in by_ms.items():
        out[f"with_{ms}"] = len(got & window.keys())
    _, stats = rebuild_sides(session, store, rows.filter(pl.col("match_id").is_in(list(window)))
                             if rows.height else rows, loader)  # fmt: skip
    out["rebuild"] = stats
    ids = list(window)
    seen: dict[int, list[datetime]] = {}
    for mid, obs in session.execute(select(L.match_id, L.observed_at).where(L.match_id.in_(ids))):
        seen.setdefault(mid, []).append(_utc(obs))
    both = [m for m in ids if len(seen.get(m, [])) == 2 and max(seen[m]) < window[m]]
    out["lineups_before_kickoff"] = len(both)
    out["lineups_t60_too"] = len(set(both) & by_ms[gate["o6_milestone"]])
    _, _, unknown = sl.snapshot_squads(session, both)
    out["snapshot_players_unknown"] = unknown
    flags: dict[int, dict[str, Any]] = {
        m: f or {} for m, f in session.execute(
            select(D.match_id, D.flags).where(D.match_id.in_(ids)))
    }  # fmt: skip
    out["detail_player_stats"] = sum(
        1 for m in ids if flags.get(m, {}).get("has_player_match_stats"))  # fmt: skip
    out["passes"] = stats["missing_refit"] == 0 and stats["incoherent"] == 0
    return out


# ------------------------------------------------------------------------------- table


def build_table(store: RawStore, quality_run: str, minutes_run: str, rates_ref: str) -> str:
    """The live player table on O6's matches with both lineups before kickoff, the rebuilt
    side distributions and checks 5 and 6 (no outcome needed), to R2 under PREFIX."""
    from adatta.db.session import get_session
    from adatta.eval import harness
    from adatta.eval import rates as er
    from adatta.eval.selection import WARMUP
    from adatta.features import appearances as ap
    from adatta.features import rates as fr
    from adatta.features import scorers as fs
    from adatta.model import lineup as ml
    from adatta.model import player_cards as pc
    from adatta.model import rates as mr
    from adatta.model import scorers_live as sl
    from adatta.model.scorers import birth_dates

    gate = load_gate()
    cfg = harness.load_config()
    leagues = tuple(er.leagues())
    hist, _, rates_digest = fr.load(store, rates_ref)
    with get_session() as session:
        rows = shadow_rows(session, gate, datetime.now(UTC))
        o6 = set(rows.filter(pl.col("milestone") == gate["o6_milestone"])["match_id"].to_list())
        targets = sl.live_targets(session, leagues, gate["season"])
        targets = targets.filter(pl.col("match_id").is_in(list(o6)))
        if targets.is_empty():
            raise SystemExit("no window matches with both lineups captured before kickoff")
        ids = targets["match_id"].unique().to_list()
        squad, _, unknown = sl.snapshot_squads(session, ids)
        sides, rstats = rebuild_sides(session, store, rows.filter(pl.col("match_id").is_in(ids)))
    last = int(gate["season"])
    app = ap.load(store, [(lg, y) for lg in leagues for y in range(WARMUP[0], last + 1)])
    export = sl.collect_minutes(store, minutes_run, list(cfg.bundles), last)
    times = ml.quality_times(mr._frame(hist, er.Design(leagues)), live=True)
    posts = {pc.STAT: ml.load_posts(store, quality_run, times)}
    t0 = time.monotonic()
    tg = targets.select(*KEY, "kickoff", "league_ref", "season")
    birth = birth_dates(squad["player_id"].unique().to_list())
    table = pc.carded(fs.build(app, hist, posts, leagues, export, tg, birth, squad), app)
    print(
        f"live player cards table: {table.height} rows, {tg.height} team-matches in "
        f"{time.monotonic() - t0:.0f} s; snapshot players unknown {unknown}",
        flush=True,
    )
    leak = sl.live_leakage(app, hist, export, posts, table, targets, squad, leagues,
                           cols=pc.LEAK_COLS, extra_counts=("yellow", "red"))  # fmt: skip
    lk = sides.filter(pl.col("horizon") == "lk").select(*KEY, "pmf")
    gap = ep.consistency(table, lk)
    print(f"rebuild: {rstats}; leakage {leak['leakage_changed']} of {leak['leakage_sampled']} "
          f"changed; consistency gap {gap:.1e}", flush=True)  # fmt: skip
    meta = {"rates": rates_digest, "quality_yellow": quality_run, "minutes": minutes_run,
            "season": last, "snapshot_unknown": unknown, "rebuild": rstats, **leak,
            "consistency_gap": gap, "built_at": datetime.now(UTC).isoformat()}  # fmt: skip
    h = fs.save(store, table, meta, latest=False, prefix=f"{PREFIX}/tables")
    buf = io.BytesIO()
    sides.write_parquet(buf, compression="zstd")
    store.put(f"{PREFIX}/tables/{h}/sides.parquet", buf.getvalue())
    print(f"stored live player cards table {h}")
    return h


# ------------------------------------------------------------------------------- judge


def refuse(now: datetime, store: RawStore, gate: dict[str, Any], o6_matches: int,
           meta: dict[str, Any]) -> str | None:  # fmt: skip
    """Why the judge must not read the window now, or None."""
    if now < datetime.fromisoformat(gate["opens_after"]).replace(tzinfo=UTC):
        return f"the player cards window is read once, after {gate['opens_after']}"
    if try_get(store, MARKER) is not None:
        return "the player cards window was already read; it is never re-judged"
    if o6_matches < gate["o6_min_matches"]:
        return f"O6 has {o6_matches} matches, under its {gate['o6_min_matches']}"
    if not meta.get("leakage_ok"):
        return "check 6 (leakage) failed on the table: nothing is read"
    if float(meta.get("consistency_gap", 1.0)) > es.CONSISTENCY_TOL:
        return "check 5 (consistency) failed on the table: nothing is read"
    return None


def judge(session: Session, store: RawStore, now: datetime, table_ref: str,
          gate: dict[str, Any] | None = None) -> str:  # fmt: skip
    from adatta.eval import cards_live as ecl
    from adatta.features import scorers as fs

    gate = gate or load_gate()
    table, meta, digest = fs.load(store, table_ref, prefix=f"{PREFIX}/tables")
    o6 = ecl.load(session, ecl.load_gate()).height
    why = refuse(now, store, gate, o6, meta)
    if why:
        raise SystemExit(why)
    sides = pl.read_parquet(io.BytesIO(store.get(f"{PREFIX}/tables/{digest}/sides.parquet")))
    scored = pl.concat([ep.score(table, sides.filter(pl.col("horizon") == h)
                                 .select(*KEY, "pmf"), h) for h in es.HORIZONS])  # fmt: skip
    judge = ep.verdict_alone if gate.get("league_rule") == "credible_alone" else ep.verdict  # D164
    v = judge(scored, float(meta["consistency_gap"]), True, z=z_of(gate["interval"]))
    store.put(MARKER, json.dumps({"read_at": now.isoformat(), "table": digest,
                                  "passed": v.passed, "checks": v.checks,
                                  "dropped_leagues": v.dropped_leagues},
                                 default=str).encode())  # fmt: skip
    md = ep.markdown(scored, v, {**meta, "table": digest})
    return md.replace(
        "# P3b-9 player cards — dev",
        f"# P3b-9 player cards — live, read once ({gate['interval']:.1%})",
        1,
    )


# --------------------------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m adatta.model.player_cards_live")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inputs", help="the read-only dry run, counts only")
    t = sub.add_parser("table")
    t.add_argument("--quality", required=True, help="lineup quality run (--live, yellow)")
    t.add_argument("--minutes", required=True, help="model.selection run (--live)")
    t.add_argument("--rates", required=True, help="counts table digest (scorers_live prep)")
    j = sub.add_parser("judge")
    j.add_argument("--table", required=True)
    args = p.parse_args(argv)
    from adatta.db.session import get_session

    store = make_store(get_settings())
    if args.cmd == "inputs":
        with get_session() as s:
            print(json.dumps(inputs(s, store, datetime.now(UTC)), indent=1, default=str))
    elif args.cmd == "table":
        build_table(store, args.quality, args.minutes, args.rates)
    else:
        with get_session() as s:
            print(judge(s, store, datetime.now(UTC), args.table))


if __name__ == "__main__":
    main()
