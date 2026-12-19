"""D119 women's club leagues, checks (a)-(d) on the loaded data (docs/BEYOND_LEAGUES_PLAN.md
"Women's club leagues"): the 24 top flights and two history-only second tiers of
`config/wclub_bundles.yml`, on wave B's route. A new module: `p6a.py`, `p6b.py`, `c2.py` and
their configs are parts of live fit keys, so they are reused, never edited.

    python -m adatta.eval.wclub report     # (a): rows kept per league-season
    python -m adatta.eval.wclub counts     # (b): enough matches (counts only)
    python -m adatta.eval.wclub sides      # (c): no side effects on the men's or national data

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


def load_config(path: Path | str = FILE) -> p6b.P6bConfig:
    return p6b.P6bConfig(**yaml.safe_load(Path(path).read_text()))


def bundle_for(leagues: list[int], conf: p6b.P6bConfig | None = None) -> str | None:
    conf = conf or load_config()
    return next((b for b, ls in conf.bundles.items() if ls == list(leagues)), None)


def load_matches(
    session: Session, leagues: list[int], lag_hours: float, conf: p6b.P6bConfig | None = None
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Wave A's loader on this file: rows in scope with a known 90' score (plus `target`,
    `available_at`, `phase`), and the unscorable ones."""
    conf = conf or load_config()
    if bundle_for(leagues, conf) is None:
        raise ValueError(f"no women's club bundle with leagues {leagues}")
    return p6a.load_matches(session, leagues, lag_hours, conf)


def report(session: Session, conf: p6b.P6bConfig, lag_hours: float) -> pl.DataFrame:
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


# --------------------------------------------------------------------------------- CLI


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m adatta.eval.wclub")
    ap.add_argument("cmd", choices=("report", "counts", "sides"))
    ap.add_argument("--out", default="reports/wclub")
    args = ap.parse_args()
    from adatta.db.session import get_session

    cfg, conf = harness.load_config(), load_config()
    lag = cfg.result_available_after_hours
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    with get_session() as s:
        res: Any
        if args.cmd == "report":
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
