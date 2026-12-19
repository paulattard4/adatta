"""D119 women's club leagues, checks (a)-(d) on the loaded data (docs/BEYOND_LEAGUES_PLAN.md
"Women's club leagues"): the 24 top flights and two history-only second tiers of
`config/wclub_bundles.yml`, on wave B's route. A new module: `p6a.py`, `p6b.py`, `c2.py` and
their configs are parts of live fit keys, so they are reused, never edited.

    python -m adatta.eval.wclub report     # (a): rows kept per league-season
    python -m adatta.eval.wclub counts     # (b): enough matches (counts only)
    python -m adatta.eval.wclub sides      # (c): no side effects on the men's or national data
    python -m adatta.eval.wclub grounds    # D108 choice 3: shared grounds, 2019-2023 (no score)
    python -m adatta.eval.wclub dev-bar    # (e): Phase 1a vs the baselines on dev
    python -m adatta.eval.wclub grid --bundle usa   # D146: the bundle's own Phase 1a settings
    python -m adatta.eval.wclub holdout --run-id <id>   # (f): once, after the gate is committed
    python -m adatta.eval.wclub holdout --run-id <id> --gate config/wclub_nwsl_gate.yml  # D146
    python -m adatta.eval.wclub record --verdict <json> --bar <json>

(d) is the loader's rule (a second tier's season becomes training rows on 1 July after its
start year), tested in tests/test_wclub.py. Nothing here reads a score.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
import yaml
from sqlalchemy import select
from sqlalchemy.orm import Session, aliased

from adatta.db import models
from adatta.eval import harness, p6a, p6b

FILE = "config/wclub_bundles.yml"
CODE = "adatta/eval/wclub.py"
COMPETITION_FILES = ("config/wclub_competitions.yml", "config/wclub_history.yml")
WOMEN = "women"
# The load began 2026-12-18 (backfill of both files); a men's refit recorded before it is
# reproduced from today's data by `sides`.
LOAD_START = datetime(2026, 12, 18, tzinfo=UTC)
# The men's configs and code that the load must leave untouched (D119 (c)).
MEN_FILES = ("config/evaluation.yml", "config/c2_bundles.yml", "config/p6a_bundles.yml",
             "config/p6b_bundles.yml", "adatta/eval/c2.py", "adatta/eval/p6a.py",
             "adatta/eval/p6b.py", "adatta/eval/harness.py")  # fmt: skip


class WclubConfig(p6b.P6bConfig):
    # D146: a bundle's own Phase 1a settings ({half_life_days, team_prior_sd}), chosen on its
    # dev window from Phase 1a's original grid; every other bundle keeps `phase1a_selected`.
    phase1a_by_bundle: dict[str, harness.Phase1aSelected] = {}


def load_config(path: Path | str = FILE) -> WclubConfig:
    return WclubConfig(**yaml.safe_load(Path(path).read_text()))


def settings_for(cfg: harness.EvalConfig, conf: WclubConfig, bundle: str) -> harness.EvalConfig:
    """`cfg` with the bundle's own Phase 1a settings (D146), if it has them."""
    own = conf.phase1a_by_bundle.get(bundle)
    return cfg if own is None else cfg.model_copy(update={"phase1a_selected": own})


def bundle_for(leagues: list[int], conf: WclubConfig | None = None) -> str | None:
    conf = conf or load_config()
    return next((b for b, ls in conf.bundles.items() if ls == list(leagues)), None)


def load_matches(
    session: Session, leagues: list[int], lag_hours: float, conf: WclubConfig | None = None
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Wave A's loader on this file: rows in scope with a known 90' score (plus `target`,
    `available_at`, `phase`), and the unscorable ones."""
    conf = conf or load_config()
    if bundle_for(leagues, conf) is None:
        raise ValueError(f"no women's club bundle with leagues {leagues}")
    return p6a.load_matches(session, leagues, lag_hours, conf)


def report(session: Session, conf: WclubConfig, lag_hours: float) -> pl.DataFrame:
    """(a) Rows per league-season by fate, plus kept and unscorable (counts only)."""
    return p6a.report(session, conf, lag_hours)


# --------------------------------------------------------------------------------- (c)


def isolation(session: Session) -> dict[str, int]:
    """Teams across the women's clubs and every other competition: each count must be 0."""
    M, S, C, T = models.Match, models.Season, models.Competition, models.Team
    sides: dict[str, set[int]] = {"women_club": set(), "other": set()}
    rows = session.execute(
        select(C.gender, C.is_national, M.home_team_id, M.away_team_id)
        .join(S, S.competition_id == C.competition_id).join(M, M.season_id == S.season_id)
    ).all()  # fmt: skip
    for gender, national, h, a in rows:
        key = "women_club" if gender == WOMEN and not national else "other"
        sides[key] |= {h, a}
    teams = {t: (g, n) for t, g, n in session.execute(select(T.team_id, T.gender, T.is_national))}
    return {
        "women_club_sides_not_women": sum(teams[t][0] != WOMEN for t in sides["women_club"]),
        "women_club_sides_national": sum(bool(teams[t][1]) for t in sides["women_club"]),
        "sides_in_both": len(sides["women_club"] & sides["other"]),
        "women_clubs_elsewhere": sum(
            teams[t][0] == WOMEN and not teams[t][1] for t in sides["other"]
        ),  # fmt: skip
    }


def last_before(session: Session, component: str, window: str, bundle: str, when: datetime,
                config_hash: str | None = None) -> models.ModelRun | None:  # fmt: skip
    """The latest passing refit of `bundle` recorded before `when`."""
    MR = aliased(models.ModelRun)
    q = select(MR).where(MR.component == component, MR.window == window, MR.status == "ok",
                         MR.created_at < when)  # fmt: skip
    if config_hash is not None:
        q = q.where(MR.config_hash == config_hash)
    rows = [r for r in session.scalars(q.order_by(MR.as_of.desc())) if
            r.manifest.get("bundle") == bundle]  # fmt: skip
    return rows[0] if rows else None


FIT_TOL = 1e-9  # largest parameter gap between a stored point fit and its refit


def same_fit(old: Any, new: Any) -> bool:
    """Two Phase 1a point fits on the same rows: same sides, same match counts per side, and
    attack and defence within FIT_TOL. Their stored hashes include half-life weights from
    `np.exp`, whose last bits differ between CI's Linux and other platforms."""
    import numpy as np

    return bool(
        np.array_equal(old.team_ids, new.team_ids) and np.array_equal(old.counts, new.counts)
        and np.max(np.abs(old.params.attack - new.params.attack)) <= FIT_TOL
        and np.max(np.abs(old.params.defence - new.params.defence)) <= FIT_TOL
    )  # fmt: skip


def refit_hashes(session: Session, store: Any, when: datetime = LOAD_START
                 ) -> list[dict[str, Any]]:  # fmt: skip
    """Each served men's bundle's last refit before the load, redone from today's data: the
    five (Phase 1a NUTS) by their training hash; C2's eight and waves A and B (point fits)
    against the stored fit (`same_fit`). A bundle whose loader fails is recorded with why."""
    from adatta.eval import c2
    from adatta.model import backtest as bt
    from adatta.model import c2_live, live, p6a_live, p6b_live
    from adatta.model import team_strength as ts
    from adatta.sim import serve

    out: list[dict[str, Any]] = []
    cfg = harness.load_config()
    spec = bt.production_spec(cfg)
    lag = cfg.result_available_after_hours

    def add(family: str, bundle: str, row: models.ModelRun | None, check: Any) -> None:
        if row is None or row.as_of is None:
            out.append({"family": family, "bundle": bundle, "as_of": None, "same": None})
            return
        try:
            same: bool | None = bool(check(row, row.as_of.astimezone(UTC)))  # DB gives GMT
            why = ""
        except c2.UnclassedRound as exc:
            same, why = None, f"loader fails: {exc}"
        out.append({"family": family, "bundle": bundle, "as_of": str(row.as_of),
                    "same": same, "why": why})  # fmt: skip
        verdict = why if same is None else ("same" if same else "DIFFERENT")
        print(family, bundle, row.as_of, verdict, flush=True)

    session.rollback()
    for bundle, leagues in cfg.bundles.items():
        row = last_before(session, serve.COMPONENT, serve.WINDOW, bundle, when,
                          bt.config_hash(spec))  # fmt: skip
        df = bt._load(leagues, spec.xg, spec.manager)
        add("five", bundle, row, lambda r, t, df=df, lg=leagues: live.training_hash(
            ts.prepare(df, lg, t, cfg.lookback_days, lag)) == r.data_snapshot_hash)  # fmt: skip
    families: list[tuple[str, Any, Any, Any]] = [
        ("c2", c2_live, c2_live.scoring_config(), None),
        ("p6a", p6a_live, p6a_live.scoring_config(), None),
        ("p6b", p6b_live, p6b_live.scoring_config(), p6b.load_config()),
    ]
    confs = {"c2": c2.load_config(), "p6a": p6a.load_config(), "p6b": p6b.load_config()}
    for family, mod, fcfg, conf in families:
        h = mod.config_hash(fcfg)
        for bundle, leagues in confs[family].bundles.items():
            row = last_before(session, mod.COMPONENT, mod.WINDOW, bundle, when, h)

            def check(r: models.ModelRun, t: datetime, lg: list[int] = leagues,
                      b: str = bundle, fcfg: Any = fcfg, conf: Any = conf) -> bool:  # fmt: skip
                df = bt._load(lg)
                new = (p6b_live.fit_as_of(df, lg, fcfg, t, b, conf) if conf is not None
                       else c2_live.fit_as_of(df, lg, fcfg, t, b))  # fmt: skip
                return same_fit(c2_live.load(store, r), new)

            add(family, bundle, row, check)
    return out


def untouched(since: str = "908e316^") -> list[str]:
    """MEN_FILES changed in the working tree or since `since` (the commit before D119's
    build): must be empty."""
    import subprocess

    changed = subprocess.run(["git", "diff", "--name-only", since, "--", *MEN_FILES],
                             capture_output=True, text=True, check=True).stdout.split()  # fmt: skip
    return changed


# ------------------------------------------------------------------- choice 3 and (e)


def grounds(session: Session, conf: WclubConfig, lag_hours: float) -> dict[int, dict[str, Any]]:
    """D108 choice 3 (the D109 rule) per league from venues over wave B's GROUND_SEASONS:
    no home term if a venue is listed on at least 80% of matches and at least half were at a
    ground the away side also used as home. Reads venues only, no score."""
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
    """(e) on dev, warm matches: Phase 1a (no home term for `no_home`) against league base
    rates and a league-only Poisson on 1X2 log loss in each top flight (C2's `baseline_bar`),
    and every matrix's tail beyond 20 goals under p6a.TAIL_MAX. Wave B's `predictions`."""
    from adatta.db.session import get_session
    from adatta.eval import c2_serve

    conf, cfg = load_config(), harness.load_config()
    frames, targets = [], []
    for name, leagues in conf.bundles.items():
        with get_session() as s:
            df, _ = load_matches(s, leagues, cfg.result_available_after_hours, conf)
            s.rollback()
        pred = p6b.predictions(df, leagues, settings_for(cfg, conf, name), cfg.dev_seasons, conf)
        frames.append(pred.with_columns(bundle=pl.lit(name)))
        targets += conf.targets_of(name)
        print(f"{name}: {pred.filter(pl.col('model') == 'dixon_coles').height} predictions",
              flush=True)  # fmt: skip
    pred = pl.concat(frames, how="diagonal_relaxed")
    bar = c2_serve.baseline_bar(pred, targets)
    dc = pred.filter(pl.col("model") == "dixon_coles")
    tail = float(dc["tail_mass"].max()) if "tail_mass" in dc.columns else float("nan")  # type: ignore[arg-type]
    bar["tail_max"], bar["tail_ok"] = tail, bool(tail < p6a.TAIL_MAX)
    bar["no_home"], bar["max_goals_by_bundle"] = conf.no_home, conf.max_goals_by_bundle
    out.mkdir(parents=True, exist_ok=True)
    pred.write_parquet(out / "predictions.parquet")  # match level: local only, not in git
    (out / "bar.json").write_text(json.dumps(bar, indent=2, default=str))
    print("\n".join(c2_serve.lines(bar)))
    print(f"tail max {tail:.2e} ({'ok' if bar['tail_ok'] else 'OVER'}); passed {bar['passed']}; "
          f"failed {bar['failed']}; written {out}")  # fmt: skip
    return bar


def grid(bundle: str, out: Path) -> dict[str, Any]:
    """D146: Phase 1a on the bundle's warm dev matches (top flight, weekly plan, its matrix
    size) for every pair of Phase 1a's original grid (`half_life_grid_days` x
    `team_prior_sd_grid`); the pair with the lowest 1X2 log loss is chosen. Dev only."""
    from adatta.db.session import get_session
    from adatta.eval import c2_serve

    conf, cfg = load_config(), harness.load_config()
    leagues = conf.bundles[bundle]
    target = conf.targets_of(bundle)[0]
    with get_session() as s:
        df, _ = load_matches(s, leagues, cfg.result_available_after_hours, conf)
        s.rollback()
    c = cfg.model_copy(update={"max_goals": conf.max_goals(bundle),
                               "refit_every_days": c2_serve.EVERY_DAYS})  # fmt: skip
    rows: list[dict[str, Any]] = []
    for hl in cfg.half_life_grid_days:
        for sd in cfg.team_prior_sd_grid:
            pred = harness.walk_forward(df, leagues, c, hl, cfg.dev_seasons, ("dixon_coles",),
                                        sd, fit=p6b.fitter(leagues, conf))  # fmt: skip
            w = pred.filter(~pl.col("cold_start") & (pl.col("league_id") == target))
            ll = float(w["1X2:log_loss"].mean())  # type: ignore[arg-type]
            rows.append({"half_life_days": hl, "team_prior_sd": sd, "n": w.height,
                         "log_loss": ll})  # fmt: skip
            print(f"half-life {hl:g} prior sd {sd}: {ll:.4f} (n {w.height})", flush=True)
    best = min(rows, key=lambda r: r["log_loss"])
    res = {"bundle": bundle, "league": target, "grid": rows, "chosen": best,
           "current": cfg.phase1a_selected.model_dump()}  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    (out / "grid.json").write_text(json.dumps(res, indent=1))
    print(f"chosen: half-life {best['half_life_days']:g}, prior sd {best['team_prior_sd']}, "
          f"{best['log_loss']:.4f}; written {out}")  # fmt: skip
    return res


# ---------------------------------------------------------------------------- (f) holdout

GATE_FILE = "config/wclub_gate.yml"
OPENING = "wclub"
MODEL_NAME = "phase1a_wclub"
COMPONENT = "wclub"


def load_gate(path: str = GATE_FILE) -> dict[str, Any]:
    gate: dict[str, Any] = yaml.safe_load(Path(path).read_text())["wclub_gate"]
    return gate


def digest() -> str:
    return p6a.digest((FILE, CODE, GATE_FILE))


def holdout(run_id: str, out: Path, gate_file: str = GATE_FILE) -> dict[str, Any]:
    """(f): claims the wclub opening once (refused if another run made it), scores each
    judged bundle's holdout seasons on the weekly plan under its key, and judges each target
    alone with wave B's `league_verdict` (config/wclub_gate.yml)."""
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.db.session import get_session
    from adatta.eval import holdout as ho
    from adatta.eval.baseline import _git_sha

    gate = load_gate(gate_file)
    opening = gate["opening"]
    targets = {int(t) for t in gate["targets"]}
    conf, cfg = load_config(), harness.load_config()
    if list(gate["seasons"]) != list(cfg.holdout_seasons):
        raise SystemExit(f"gate seasons {gate['seasons']} != {cfg.holdout_seasons}")
    store = make_store(get_settings())
    ho.claim(store, run_id, MODEL_NAME, _git_sha(), opening=opening)
    key = ho.unlock(store, run_id, MODEL_NAME, opening)
    frames, verdicts = [], {}
    for name, leagues in conf.bundles.items():
        if not targets & set(conf.targets_of(name)):
            continue  # not judged (the dev bar)
        with get_session() as s:
            df, _ = load_matches(s, leagues, cfg.result_available_after_hours, conf)
            s.rollback()
        pred = p6b.predictions(df, leagues, settings_for(cfg, conf, name), cfg.holdout_seasons,
                               conf, key)  # fmt: skip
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
    """(f): one `phase1a_wclub_<league>` row per target, `champion` or `rejected`, with its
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
            config_hash=digest(), lockfile_hash=_file_hash("uv.lock"), data_snapshot_hash="",
            seed=0, backtest_scores={"holdout": v, "dev_bar": bar["leagues"].get(str(int(lg)))},
            manifest={"run": res["run_id"], "opening": res.get("opening", OPENING),
                      "league_id": str(int(lg)), "decision": res.get("decision", "D119"),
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


def reproduce(
    bundles: tuple[str, ...] = ("england", "usa", "spain", "czech_republic"), weeks: int = 3
) -> dict[str, Any]:
    """(g): the live refit (`wclub_live.fit_as_of`) against (1) a cold one-week `walk_forward`
    refit of `p6b.predictions` on dev weeks (2023: the same model and arithmetic, to 1e-9) and
    (2) the holdout's scored forecasts on holdout weeks, read from its stored predictions
    (warm-started weekly, so within the optimiser's tolerance). Metrics only."""
    import numpy as np

    from adatta.model import backtest as bt
    from adatta.model import wclub_live

    conf = load_config()
    scored = pl.concat([pl.read_parquet(f"reports/wclub/holdout/{r}/predictions.parquet")
                        for r in ("local-wclub-20261219", "local-wclub-nwsl-20261219")],
                       how="diagonal_relaxed").filter(pl.col("model") == "dixon_coles")  # fmt: skip
    out: dict[str, Any] = {}
    for b in bundles:
        leagues = conf.bundles[b]
        cfg = wclub_live.scoring_config(b, conf)
        df = bt._load(leagues)
        # (1) dev weeks, cold reference
        plan = harness.refit_plan(df, cfg, [2023], 7)
        dev = [plan[i][0] for i in np.linspace(0, len(plan) - 1, weeks).astype(int)]
        cold_max, n_cold = 0.0, 0
        for week in dev:
            end = week.timestamp() + 7 * 86400
            k = pl.col("kickoff").dt.epoch("s")
            one = df.with_columns(target=pl.col("target") & (k >= week.timestamp()) & (k < end))
            ref = p6b.predictions(one, leagues, cfg, [2023], conf)
            ref = ref.filter(pl.col("model") == "dixon_coles")
            fit = wclub_live.fit_as_of(df, leagues, cfg, week, b, conf)
            for r in ref.iter_rows(named=True):
                cold_max = max(cold_max, float(_matrix_1x2(fit, r, cfg.max_goals)))
                n_cold += 1
        # (2) holdout weeks, the scored forecasts
        mine = scored.filter(pl.col("bundle") == b)
        hw = sorted(mine["as_of"].unique().to_list())
        hw = [hw[i] for i in np.linspace(0, len(hw) - 1, weeks).astype(int)]
        scored_max, n_scored = 0.0, 0
        for week in hw:
            fit = wclub_live.fit_as_of(df, leagues, cfg, week, b, conf)
            for r in mine.filter(pl.col("as_of") == week).iter_rows(named=True):
                scored_max = max(scored_max, float(_matrix_1x2(fit, r, cfg.max_goals)))
                n_scored += 1
        out[b] = {"dev_weeks": [w.isoformat() for w in dev], "n_cold": n_cold,
                  "vs_cold_refit": cold_max, "holdout_weeks": [w.isoformat() for w in hw],
                  "n_scored": n_scored, "vs_scored": scored_max,
                  "half_life_days": cfg.phase1a_selected.half_life_days,
                  "team_prior_sd": cfg.phase1a_selected.team_prior_sd}  # fmt: skip
        print(b, out[b], flush=True)
    return out


def shadow(now: datetime | None = None) -> tuple[pl.DataFrame, dict[str, Any]]:
    """(g): the serving code path (`wclub_live`'s fit with each bundle's settings,
    `sim.wclub_serve.markets`) on the champion leagues' matches since the holdout (the 2026
    season: 2026/27 to date, or the calendar-year leagues' 2026), as of each Monday (C2's
    `shadow_bundle` and `shadow_verdict`). Metrics only."""
    from functools import partial

    from adatta.db.session import get_session
    from adatta.eval import c2_serve
    from adatta.model import backtest as bt
    from adatta.model import wclub_live
    from adatta.sim import wclub_serve

    now = now or datetime.now(UTC)
    conf = load_config()
    with get_session() as s:
        champs = set(wclub_live.champions(s))
        s.rollback()
    frames = []
    for name, leagues in conf.bundles.items():
        if leagues[0] not in champs:
            continue
        cfg = wclub_live.scoring_config(name, conf)
        fit = partial(wclub_live.fit_as_of, conf=conf)
        pred = c2_serve.shadow_bundle(bt._load(leagues), leagues, cfg, name, now,
                                      markets=wclub_serve.markets, fit_as_of=fit)  # fmt: skip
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


# --------------------------------------------------------------------------------- CLI


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m adatta.eval.wclub")
    ap.add_argument("cmd", choices=("report", "counts", "sides", "grounds", "dev-bar", "holdout",
                                    "record", "grid", "serving-check"))  # fmt: skip
    ap.add_argument("--bundle", default="usa")
    ap.add_argument("--gate", default=GATE_FILE, help="holdout: the gate file (its opening)")
    ap.add_argument("--out", default="reports/wclub")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--verdict", default="")
    ap.add_argument("--bar", default="")
    args = ap.parse_args()
    if args.cmd == "holdout":
        if not args.run_id:
            raise SystemExit("holdout needs --run-id")
        verdict = holdout(args.run_id, Path(args.out) / "holdout" / args.run_id, args.gate)
        print(f"passed {verdict['passed']}; rejected {verdict['rejected']}")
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

    cfg, conf = harness.load_config(), load_config()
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
    if args.cmd == "grid":
        grid(args.bundle, out / "grid" / f"{args.bundle}_{stamp}")
        return
    with get_session() as s:
        res: Any
        if args.cmd == "grounds":
            res = {str(k): v for k, v in grounds(s, conf, lag).items()}
            path = out / f"grounds_{stamp}.json"
            path.write_text(json.dumps(res, indent=1))
            for k, v in res.items():
                print(k, f"venue {v['coverage']:.0%} shared {v['shared']:.0%}",
                      "NO HOME" if v["no_home"] else "")  # fmt: skip
        elif args.cmd == "report":
            rep = report(s, conf, lag)
            path = out / f"scope_{stamp}.csv"
            rep.write_csv(path)
            print(rep.filter(pl.col("season") <= 2025).select(
                pl.exclude("bundle", "league_id", "season", "target").sum()))  # fmt: skip
        elif args.cmd == "counts":
            res = {}
            for name, leagues in conf.bundles.items():
                df, _ = load_matches(s, leagues, lag, conf)
                for t in conf.targets_of(name):
                    res[str(t)] = {"bundle": name, **p6b.counts(df, t, cfg)}
                    print(name, t, res[str(t)])
            path = out / f"counts_{stamp}.json"
            path.write_text(json.dumps(res, indent=1))
        else:
            res = {"isolation": isolation(s), "untouched": untouched()}
            print(res)
            from adatta.adapters.storage import make_store
            from adatta.config import get_settings

            res["refits"] = refit_hashes(s, make_store(get_settings()))
            path = out / f"sides_{stamp}.json"
            path.write_text(json.dumps(res, indent=1, default=str))
            got = [r["same"] for r in res["refits"]]
            print(f"refits reproduced: {got.count(True)}, different: {got.count(False)}, "
                  f"not checked: {got.count(None)}")  # fmt: skip
        s.rollback()
    print(f"written {path}")


if __name__ == "__main__":
    main()
