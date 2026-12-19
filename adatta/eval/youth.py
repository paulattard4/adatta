"""D121 youth club leagues, step 2 (docs/BEYOND_LEAGUES_PLAN.md "Youth club leagues:
acceptance", approved 2026-12-19): the 13 leagues of `config/youth_bundles.yml`, each its own
bundle, on wave B's route. A new module: `p6a.py`, `p6b.py`, `c2.py` and their configs are parts
of live fit keys, so they are reused, never edited.

    python -m adatta.eval.youth report     # (a): rows kept per league-season
    python -m adatta.eval.youth links      # (a): renamed sides linked within their league
    python -m adatta.eval.youth counts     # (b): enough matches (counts only)
    python -m adatta.eval.youth sides      # (c) and (d): no shared sides, youth labels
    python -m adatta.eval.youth grounds    # D109's rule from venues, 2019-2023 (no score)
    python -m adatta.eval.youth dev-bar    # (e): Phase 1a vs the baselines on dev
    python -m adatta.eval.youth holdout --run-id <id>   # (f): once, after the gate is committed
    python -m adatta.eval.youth record --verdict <json> --bar <json>
    python -m adatta.eval.youth serving-check   # (g): the live path reproduces; shadow since

Windows (D121): warm-up to 2020, dev 2021-2023 (`eval_config`), holdout 2024-2025 (the
harness's). Renamed sides (amended 2026-12-19, before any score): the provider gives a club's
side a new id when the league's age band is renamed (Premier League 2's U23 to U21 in 2022,
Primavera 1's U19 to U20 in 2024). Inside one league, a side whose name is an earlier side's
name with the age stripped, and which never played in the same season as it, is that side
(`links`): one strength walk through the rename. Nothing here reads a score.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
import yaml
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.normalize import YOUTH_LEVELS
from adatta.db import models
from adatta.eval import c2, harness, p6a, p6b

FILE = "config/youth_bundles.yml"
CODE = "adatta/eval/youth.py"
COMPETITION_FILE = "config/youth_competitions.yml"
DEV_SEASONS = [2021, 2022, 2023]  # D121: 2020 and earlier are warm-up
# The senior and women's configs and code that the youth build must leave untouched ((c)).
OTHER_FILES = ("config/evaluation.yml", "config/c2_bundles.yml", "config/p6a_bundles.yml",
               "config/p6b_bundles.yml", "config/p6c_bundles.yml", "config/wclub_bundles.yml",
               "adatta/eval/c2.py", "adatta/eval/p6a.py", "adatta/eval/p6b.py",
               "adatta/eval/p6c.py", "adatta/eval/wclub.py", "adatta/eval/harness.py")  # fmt: skip
BUILD_BASE = "be85a74"  # the commit before the youth build
_AGE = re.compile(r"\s+U-?(1[5-9]|2[0-3])$")


class YouthConfig(p6b.P6bConfig):
    pass


def load_config(path: Path | str = FILE) -> YouthConfig:
    return YouthConfig(**yaml.safe_load(Path(path).read_text()))


def digest(files: tuple[str, ...] = (FILE, CODE)) -> str:
    return p6b.digest(files)


def eval_config(cfg: harness.EvalConfig | None = None) -> harness.EvalConfig:
    """The harness config with D121's dev seasons (the holdout seasons are the harness's)."""
    cfg = cfg or harness.load_config()
    return cfg.model_copy(update={"dev_seasons": DEV_SEASONS})


def bundle_for(leagues: list[int], conf: YouthConfig | None = None) -> str | None:
    conf = conf or load_config()
    return next((b for b, ls in conf.bundles.items() if ls == list(leagues)), None)


# ------------------------------------------------------------------------- renamed sides


def stem(name: str) -> str:
    """A side's name with a final age band stripped ("Arsenal U23" -> "Arsenal")."""
    return _AGE.sub("", name.strip())


def links(rows: pl.DataFrame, names: dict[int, str]) -> dict[int, int]:
    """{later id: earlier id} for renamed sides: in one league, the same `stem` and no season
    in common with the earlier id (or any id already linked to it). Reads sides and seasons
    only."""
    sides = pl.concat([rows.select("league_id", "season", team="home"),
                       rows.select("league_id", "season", team="away")]).unique()  # fmt: skip
    seasons: dict[tuple[int, int], set[int]] = {}
    for lg, s, t in sides.rows():
        seasons.setdefault((int(lg), int(t)), set()).add(int(s))
    groups: dict[tuple[int, str], list[int]] = {}
    for lg, t in seasons:
        groups.setdefault((lg, stem(names.get(t, str(t)))), []).append(t)
    out: dict[int, int] = {}
    for (lg, _), ids in groups.items():
        chains: list[tuple[int, set[int]]] = []
        for t in sorted(ids, key=lambda i: (min(seasons[(lg, i)]), i)):
            own = seasons[(lg, t)]
            chain = next((c for c in chains if not (c[1] & own)), None)
            if chain is None:
                chains.append((t, set(own)))
            else:
                out[t] = chain[0]
                chain[1].update(own)
    return out


def side_names(session: Session, ids: list[int]) -> dict[int, str]:
    T = models.Team
    q = select(T.team_id, T.name).where(T.team_id.in_(ids))
    return {int(t): str(n) for t, n in session.execute(q)}


def relink(session: Session, rows: pl.DataFrame) -> pl.DataFrame:
    """`rows` (from `harness.finished_rows`) with renamed sides under their earlier id."""
    ids = sorted(set(rows["home"].to_list()) | set(rows["away"].to_list()))
    found = links(rows, side_names(session, ids))
    if not found:
        return rows
    return rows.with_columns(home=pl.col("home").replace(found), away=pl.col("away").replace(found))


def all_sides(session: Session, leagues: list[int]) -> pl.DataFrame:
    """Every match of `leagues` in any status (league_id, season, home, away): sides only."""
    M, S, C = models.Match, models.Season, models.Competition
    rows = session.execute(
        select(C.source_ref, S.year, M.home_team_id, M.away_team_id)
        .join(S, S.season_id == M.season_id).join(C, C.competition_id == S.competition_id)
        .where(C.source_ref.in_([str(lg) for lg in leagues]))
    ).all()  # fmt: skip
    return pl.DataFrame([(int(r[0]), int(r[1]), int(r[2]), int(r[3])) for r in rows],
                        schema=["league_id", "season", "home", "away"], orient="row")  # fmt: skip


def aliases(session: Session, leagues: list[int]) -> dict[int, int]:
    """Serving's {renamed side id: the id the fit knows}: `links` over every match of the
    leagues, scheduled ones included, so a side renamed at a season's start is known before
    its first result. Its chains' first ids are those `relink` uses for training (a side
    first seen in a scheduled match is always later than every side with a result)."""
    rows = all_sides(session, leagues)
    if not rows.height:
        return {}
    ids = sorted(set(rows["home"].to_list()) | set(rows["away"].to_list()))
    return links(rows, side_names(session, ids))


def load_matches(session: Session, leagues: list[int], lag_hours: float,
                 conf: YouthConfig | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:  # fmt: skip
    """Wave A's loader with renamed sides linked: rows in scope with a known 90' score (plus
    `target`, `available_at`, `phase`), and the unscorable ones."""
    conf = conf or load_config()
    bundle = bundle_for(leagues, conf)
    if bundle is None:
        raise ValueError(f"no youth bundle with leagues {leagues}")
    kept, _ = c2.scope(relink(session, harness.finished_rows(session, leagues)), conf)
    df, unscorable = harness.split_known(harness.dedupe(kept))
    return p6a.annotate(df, bundle, conf, lag_hours), unscorable


def report(session: Session, conf: YouthConfig, lag_hours: float) -> pl.DataFrame:
    """(a) Rows per league-season by fate, plus kept and unscorable (counts only)."""
    return p6a.report(session, conf, lag_hours)


def link_table(session: Session, conf: YouthConfig) -> list[dict[str, Any]]:
    """(a) Every link `relink` makes, by name."""
    out: list[dict[str, Any]] = []
    for leagues in conf.bundles.values():
        rows = harness.finished_rows(session, leagues)
        ids = sorted(set(rows["home"].to_list()) | set(rows["away"].to_list()))
        names = side_names(session, ids)
        for new, old in sorted(links(rows, names).items(), key=lambda x: names.get(x[0], "")):
            out.append({"league_id": leagues[0], "side": names.get(new), "id": new,
                        "is": names.get(old), "earlier_id": old})  # fmt: skip
    return out


# ------------------------------------------------------------------------------ (c) and (d)


def youth_sides(session: Session, conf: YouthConfig) -> set[int]:
    M, S, C = models.Match, models.Season, models.Competition
    refs = [str(lg) for ls in conf.bundles.values() for lg in ls]
    found: set[int] = set()
    for col in (M.home_team_id, M.away_team_id):
        found |= set(session.scalars(
            select(col).distinct().join(S, S.season_id == M.season_id)
            .join(C, C.competition_id == S.competition_id).where(C.source_ref.in_(refs))
        ))  # fmt: skip
    return found


def sides(session: Session, conf: YouthConfig) -> dict[str, Any]:
    """(c) the youth sides that play any non-youth competition, with where (a senior league
    among them fails), and (d) every youth side's stored level (one not at a youth level is
    listed)."""
    M, S, C, T = models.Match, models.Season, models.Competition, models.Team
    ids = youth_sides(session, conf)
    elsewhere: list[dict[str, Any]] = []
    for col in (M.home_team_id, M.away_team_id):
        q = (select(col, C.name, C.level, C.tier, S.year).join(S, S.season_id == M.season_id)
             .join(C, C.competition_id == S.competition_id)
             .where(col.in_(ids), C.level.not_in(YOUTH_LEVELS)))  # fmt: skip
        for t, name, level, tier, year in session.execute(q):
            elsewhere.append({"team_id": t, "competition": name, "level": level,
                              "tier": tier, "season": year})  # fmt: skip
    senior_leagues = [e for e in elsewhere if str(e["tier"]).isdigit()]
    q2 = select(T.team_id, T.team_level).where(T.team_id.in_(ids))
    levels = {int(t): str(lv) for t, lv in session.execute(q2)}
    names = side_names(session, sorted(ids))
    not_youth = sorted((names[t], lv) for t, lv in levels.items() if lv not in YOUTH_LEVELS)
    return {
        "youth_sides": len(ids),
        "elsewhere": sorted({(names[e["team_id"]], e["competition"], e["season"])
                             for e in elsewhere}),
        "in_a_senior_league": len(senior_leagues),
        "not_at_a_youth_level": not_youth,
        "levels": {lv: list(levels.values()).count(lv) for lv in sorted(set(levels.values()))},
        "untouched": untouched(),
    }  # fmt: skip


def untouched(since: str = BUILD_BASE) -> list[str]:
    """OTHER_FILES changed in the working tree or since `since`: must be empty."""
    import subprocess

    return subprocess.run(["git", "diff", "--name-only", since, "--", *OTHER_FILES],
                          capture_output=True, text=True, check=True).stdout.split()  # fmt: skip


# ------------------------------------------------------------------- D109's rule and (e)


def grounds(session: Session, conf: YouthConfig, lag_hours: float) -> dict[int, dict[str, Any]]:
    """D109's rule per league from venues over wave B's GROUND_SEASONS: no home term if a
    venue is listed on at least 80% of matches and at least half were at a ground the away
    side also used as home. Reads venues only, no score."""
    from adatta.eval import shared_grounds

    lo, hi = p6b.GROUND_SEASONS
    out: dict[int, dict[str, Any]] = {}
    for leagues in conf.bundles.values():
        df, _ = load_matches(session, leagues, lag_hours, conf)
        rows = shared_grounds.with_grounds(session, df.filter(pl.col("season").is_between(lo, hi)))
        for lg in leagues:
            out[lg] = p6b.ground_table(rows.filter(pl.col("league_id") == lg))
    return out


def dev_bar(out: Path) -> dict[str, Any]:
    """(e) on dev (2021-2023), warm matches: Phase 1a (no home term for `no_home`) against
    league base rates and a league-only Poisson on 1X2 log loss in each league (C2's
    `baseline_bar`), and every matrix's tail beyond its bundle's goals under p6a.TAIL_MAX."""
    from adatta.db.session import get_session
    from adatta.eval import c2_serve

    conf, cfg = load_config(), eval_config()
    frames, targets = [], []
    for name, leagues in conf.bundles.items():
        with get_session() as s:
            df, _ = load_matches(s, leagues, cfg.result_available_after_hours, conf)
            s.rollback()
        pred = p6b.predictions(df, leagues, cfg, cfg.dev_seasons, conf)
        frames.append(pred.with_columns(bundle=pl.lit(name)))
        targets += conf.targets_of(name)
        print(f"{name}: {pred.filter(pl.col('model') == 'dixon_coles').height} predictions",
              flush=True)  # fmt: skip
    pred = pl.concat(frames, how="diagonal_relaxed")
    bar = c2_serve.baseline_bar(pred, targets)
    dc = pred.filter(pl.col("model") == "dixon_coles")
    tail = float(dc["tail_mass"].max()) if "tail_mass" in dc.columns else float("nan")  # type: ignore[arg-type]
    bar["tail_max"], bar["tail_ok"] = tail, bool(tail < p6a.TAIL_MAX)
    worst = dc.group_by("league_id").agg(pl.col("tail_mass").max()).rows()
    bar["tail_by_league"] = {str(k): float(v) for k, v in worst}
    bar["no_home"], bar["max_goals_by_bundle"] = conf.no_home, conf.max_goals_by_bundle
    bar["dev_seasons"] = cfg.dev_seasons
    out.mkdir(parents=True, exist_ok=True)
    pred.write_parquet(out / "predictions.parquet")  # match level: local only, not in git
    (out / "bar.json").write_text(json.dumps(bar, indent=2, default=str))
    print("\n".join(c2_serve.lines(bar)))
    print(f"tail max {tail:.2e} ({'ok' if bar['tail_ok'] else 'OVER'}); passed {bar['passed']}; "
          f"failed {bar['failed']}; written {out}")  # fmt: skip
    return bar


# ---------------------------------------------------------------------------- (f) holdout

GATE_FILE = "config/youth_gate.yml"
OPENING = "youth_club"
MODEL_NAME = "phase1a_youth"
COMPONENT = "youth"


def load_gate(path: str = GATE_FILE) -> dict[str, Any]:
    gate: dict[str, Any] = yaml.safe_load(Path(path).read_text())["youth_gate"]
    return gate


def gate_digest() -> str:
    return p6b.digest((FILE, CODE, GATE_FILE))


def holdout(run_id: str, out: Path, gate_file: str = GATE_FILE) -> dict[str, Any]:
    """(f): claims the youth_club opening once (refused if another run made it), scores each
    league's holdout seasons on the weekly plan under its key, and judges each alone with wave
    B's `league_verdict` (config/youth_gate.yml)."""
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.db.session import get_session
    from adatta.eval import holdout as ho
    from adatta.eval.baseline import _git_sha

    gate = load_gate(gate_file)
    opening = gate["opening"]
    targets = {int(t) for t in gate["targets"]}
    conf, cfg = load_config(), eval_config()
    if list(gate["seasons"]) != list(cfg.holdout_seasons):
        raise SystemExit(f"gate seasons {gate['seasons']} != {cfg.holdout_seasons}")
    store = make_store(get_settings())
    ho.claim(store, run_id, MODEL_NAME, _git_sha(), opening=opening)
    key = ho.unlock(store, run_id, MODEL_NAME, opening)
    frames, verdicts = [], {}
    for name, leagues in conf.bundles.items():
        if not targets & set(conf.targets_of(name)):
            continue
        with get_session() as s:
            df, _ = load_matches(s, leagues, cfg.result_available_after_hours, conf)
            s.rollback()
        pred = p6b.predictions(df, leagues, cfg, cfg.holdout_seasons, conf, key)
        frames.append(pred.with_columns(bundle=pl.lit(name)))
        warm = pred.filter(~pl.col("cold_start"))
        for lg in conf.targets_of(name):
            verdicts[lg] = p6b.league_verdict(warm.filter(pl.col("league_id") == lg), gate)
            print(f"{name} {lg}: {'pass' if verdicts[lg]['pass'] else 'FAIL'} "
                  f"(n {verdicts[lg]['n']})", flush=True)  # fmt: skip
    pred = pl.concat(frames, how="diagonal_relaxed")
    pooled = p6b.league_verdict(pred.filter(~pl.col("cold_start")), gate)  # reported only
    out.mkdir(parents=True, exist_ok=True)
    pred.write_parquet(out / "predictions.parquet")  # match level: local only, not in git
    res = {"run_id": run_id, "opening": opening, "gate": gate_file, "decision": gate["decision"],
           "verdicts": verdicts, "pooled (reported)": pooled,
           "passed": sorted(k for k, v in verdicts.items() if v["pass"]),
           "rejected": sorted(k for k, v in verdicts.items() if not v["pass"])}  # fmt: skip
    (out / "verdict.json").write_text(json.dumps(res, indent=2, default=str))
    return res


def record(session: Session, res: dict[str, Any], bar: dict[str, Any],
           git_commit: str = "unknown") -> list[Any]:  # fmt: skip
    """(f): one `phase1a_youth_<league>` row per target, `champion` or `rejected`, with its
    holdout checks, served markets and dev bar. A league already recorded is left as it is."""
    from adatta.model.backtest import _file_hash

    MR = models.ModelRun
    have = set(session.scalars(select(MR.model_name).where(MR.component == COMPONENT)))
    out = []
    for lg, v in sorted(res["verdicts"].items(), key=lambda x: int(x[0])):
        name = f"{MODEL_NAME}_{int(lg)}"
        if name in have:
            continue
        status = "champion" if v["pass"] else "rejected"
        served = [m for m, x in v["markets"].items() if x["served"]] if v["pass"] else []
        row = MR(
            model_name=name, component=COMPONENT, status=status,
            created_at=datetime.now(UTC), as_of=None, window="holdout", git_commit=git_commit,
            config_hash=gate_digest(), lockfile_hash=_file_hash("uv.lock"), data_snapshot_hash="",
            seed=0, backtest_scores={"holdout": v, "dev_bar": bar["leagues"].get(str(int(lg)))},
            manifest={"run": res["run_id"], "opening": res.get("opening", OPENING),
                      "league_id": str(int(lg)), "decision": res.get("decision", "D121"),
                      "verdict": status, "markets_served": served,
                      "reasons": [c["check"] for c in v["checks"] if not c["pass"]]},
        )  # fmt: skip
        session.add(row)
        out.append(row)
    session.flush()
    return out


# ------------------------------------------------------------------------ (g) serving check


def _matrix_1x2(fit: Any, r: dict[str, Any], goals: int) -> Any:
    import numpy as np

    m, _ = fit.matrix(r["home"], r["away"], r["league_id"], goals)
    a, c = np.indices(m.shape)
    got = np.array((m[a > c].sum(), np.trace(m), m[a < c].sum()))
    return np.abs(got - (r["p_home"], r["p_draw"], r["p_away"])).max()


REPRODUCED = ("russia_youth", "italy_primavera_1", "england_pl2", "belgium_reserves")


def reproduce(bundles: tuple[str, ...] = REPRODUCED, weeks: int = 3) -> dict[str, Any]:
    """(g): the live refit (`youth_live.fit_as_of`, with `with_aliases`) against (1) a cold
    one-week `walk_forward` refit of `p6b.predictions` on dev weeks (2023: the same model and
    arithmetic, to 1e-9) and (2) the holdout's scored forecasts on holdout weeks, read from its
    stored predictions (warm-started weekly, so within the optimiser's tolerance). Primavera 1
    and PL2 carry renamed sides. Metrics only."""
    import numpy as np

    from adatta.db.session import get_session
    from adatta.model import backtest as bt
    from adatta.model import youth_live

    conf = load_config()
    scored = pl.read_parquet("reports/youth/holdout/local-youth-20261219/predictions.parquet")
    scored = scored.filter(pl.col("model") == "dixon_coles")
    out: dict[str, Any] = {}
    for b in bundles:
        leagues = conf.bundles[b]
        cfg = youth_live.scoring_config(b, conf)
        df = bt._load(leagues)
        with get_session() as s:
            alias = aliases(s, leagues)
            s.rollback()

        def live(week: datetime, b: str = b, leagues: list[int] = leagues,
                 cfg: harness.EvalConfig = cfg, df: pl.DataFrame = df,
                 alias: dict[int, int] = alias) -> Any:  # fmt: skip
            return youth_live.with_aliases(
                youth_live.fit_as_of(df, leagues, cfg, week, b, conf), alias
            )

        plan = harness.refit_plan(df, cfg, [2023], 7)
        dev = [plan[i][0] for i in np.linspace(0, len(plan) - 1, weeks).astype(int)]
        cold_max, n_cold = 0.0, 0
        for week in dev:
            end = week.timestamp() + 7 * 86400
            k = pl.col("kickoff").dt.epoch("s")
            one = df.with_columns(target=pl.col("target") & (k >= week.timestamp()) & (k < end))
            ref = p6b.predictions(one, leagues, cfg, [2023], conf)
            ref = ref.filter(pl.col("model") == "dixon_coles")
            fit = live(week)
            for r in ref.iter_rows(named=True):
                cold_max = max(cold_max, float(_matrix_1x2(fit, r, cfg.max_goals)))
                n_cold += 1
        mine = scored.filter(pl.col("bundle") == b)
        hw = sorted(mine["as_of"].unique().to_list())
        hw = [hw[i] for i in np.linspace(0, len(hw) - 1, weeks).astype(int)]
        scored_max, n_scored = 0.0, 0
        for week in hw:
            fit = live(week)
            for r in mine.filter(pl.col("as_of") == week).iter_rows(named=True):
                scored_max = max(scored_max, float(_matrix_1x2(fit, r, cfg.max_goals)))
                n_scored += 1
        out[b] = {"dev_weeks": [w.isoformat() for w in dev], "n_cold": n_cold,
                  "vs_cold_refit": cold_max, "holdout_weeks": [w.isoformat() for w in hw],
                  "n_scored": n_scored, "vs_scored": scored_max, "aliases": len(alias)}  # fmt: skip
        print(b, out[b], flush=True)
    return out


def shadow(now: datetime | None = None) -> tuple[pl.DataFrame, dict[str, Any]]:
    """(g): the serving code path (`youth_live`'s fit, `sim.youth_serve.markets`) on the
    champion leagues' matches since the holdout (the 2026 season: 2026/27 to date, Brazil's
    2026), as of each Monday (C2's `shadow_bundle` and `shadow_verdict`). The retested leagues
    are not scored here (O42 reads them once). Metrics only."""
    from functools import partial

    from adatta.db.session import get_session
    from adatta.eval import c2_serve
    from adatta.model import backtest as bt
    from adatta.model import youth_live
    from adatta.sim import youth_serve

    now = now or datetime.now(UTC)
    conf = load_config()
    with get_session() as s:
        champs = set(youth_live.champions(s))
        s.rollback()
    frames = []
    for name, leagues in conf.bundles.items():
        if leagues[0] not in champs:
            continue
        cfg = youth_live.scoring_config(name, conf)
        fit = partial(youth_live.fit_as_of, conf=conf)
        pred = c2_serve.shadow_bundle(bt._load(leagues), leagues, cfg, name, now,
                                      markets=youth_serve.markets, fit_as_of=fit)  # fmt: skip
        frames.append(pred)
        print(f"{name}: {pred.height // 2} matches", flush=True)
    pred = pl.concat([f for f in frames if f.height])
    return pred, c2_serve.shadow_verdict(pred)


def serving_check(out: Path) -> dict[str, Any]:
    from adatta.eval import c2_serve

    rep = reproduce()
    pred, verdict = shadow()
    out.mkdir(parents=True, exist_ok=True)
    pred.write_parquet(out / "predictions.parquet")  # match level: local only, not in git
    res = {"reproduce": rep, "shadow": verdict}
    (out / "serving_check.json").write_text(json.dumps(res, indent=2, default=str))
    print("\n".join(c2_serve.shadow_lines(verdict)))
    print(f"written {out}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m adatta.eval.youth")
    ap.add_argument("cmd", choices=("report", "links", "counts", "sides", "grounds", "dev-bar",
                                    "holdout", "record", "serving-check"))  # fmt: skip
    ap.add_argument("--out", default="reports/youth")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--verdict", default="")
    ap.add_argument("--bar", default="")
    args = ap.parse_args()
    if args.cmd == "holdout":
        if not args.run_id:
            raise SystemExit("holdout needs --run-id")
        got = holdout(args.run_id, Path(args.out) / "holdout" / args.run_id)
        print(f"passed {got['passed']}; rejected {got['rejected']}")
        return
    if args.cmd == "record":
        from adatta.db.session import get_session as _gs
        from adatta.eval.baseline import _git_sha

        verdict = json.loads(Path(args.verdict).read_text())
        bar = json.loads(Path(args.bar).read_text())
        with _gs() as s:
            rows = record(s, verdict, bar, _git_sha())
            s.commit()
            print([(r.model_name, r.status) for r in rows])
        return
    from adatta.db.session import get_session

    cfg, conf = eval_config(), load_config()
    lag = cfg.result_available_after_hours
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    if args.cmd == "dev-bar":
        dev_bar(out / "dev_bar" / stamp)
        return
    if args.cmd == "serving-check":
        serving_check(out / "serving" / stamp)
        return
    with get_session() as s:
        res: Any
        if args.cmd == "grounds":
            res = {str(k): v for k, v in grounds(s, conf, lag).items()}
            for k, v in res.items():
                print(k, f"venue {v['coverage']:.0%} shared {v['shared']:.0%}",
                      "NO HOME" if v["no_home"] else "")  # fmt: skip
        elif args.cmd == "report":
            rep = report(s, conf, lag)
            path = out / f"scope_{stamp}.csv"
            rep.write_csv(path)
            print(rep.filter(pl.col("season") <= 2025).select(
                pl.exclude("bundle", "league_id", "season", "target").sum()))  # fmt: skip
            print(f"written {path}")
            s.rollback()
            return
        elif args.cmd == "links":
            res = link_table(s, conf)
            for r in res:
                print(r["league_id"], f"{r['side']} -> {r['is']}")
        elif args.cmd == "counts":
            res = {}
            for name, leagues in conf.bundles.items():
                df, _ = load_matches(s, leagues, lag, conf)
                for t in conf.targets_of(name):
                    res[str(t)] = {"bundle": name, **p6b.counts(df, t, cfg)}
                    print(name, t, res[str(t)])
        else:
            res = sides(s, conf)
            print(json.dumps(res, indent=1, default=str))
        s.rollback()
    path = out / f"{args.cmd}_{stamp}.json"
    path.write_text(json.dumps(res, indent=1, default=str))
    print(f"written {path}")


if __name__ == "__main__":
    main()
