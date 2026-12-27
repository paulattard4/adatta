"""D158 part 2's dev run: the blend weight of every league that failed its holdout.

`config/blend_gate.yml`, written before any score. Dev seasons only (config/evaluation.yml);
holdout seasons are never read, and no opened holdout is re-judged. Each Monday with a dev
match of a failed league, the family's live fit as of that Monday (`fit_as_of`, what the weekly
refit serves) gives M for the week's matches, and B (`adatta.model.blend.base_matrix`) comes
from the same training rows. Per league, w maximises the log probability of the observed
scores; the family's w is the same pooled; the served w is shrunk toward the family's.

    python -m adatta.eval.blend dev       # once: reports/blend/dev.json
    python -m adatta.eval.blend record    # the provisional rows, from dev.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.db import models
from adatta.eval import harness, metrics
from adatta.model import blend

OUT = Path("reports/blend")
WORKERS = 4


def _x12(m: blend.Arr) -> list[float]:
    a, c = np.indices(m.shape)
    return [float(m[a > c].sum()), float(np.trace(m)), float(m[a < c].sum())]


def score_bundle(job: tuple[str, str, list[int]]) -> dict[str, Any]:
    """Every dev match of the bundle's failed leagues: the observed score's probability under
    M and B, both 1X2 triples, and the matrices' sums (check 1)."""
    from adatta.db.session import get_session

    name, bundle, leagues = job
    fam = blend.families()[name]
    conf = fam.conf()
    cfg = fam.cfg(bundle, conf)
    dev = list(harness.load_config().dev_seasons)
    assert not set(dev) & set(harness.load_config().holdout_seasons)
    with get_session() as s:
        df = fam.load(s, bundle, cfg, conf)
        s.rollback()
    goals = blend.goals_for(conf, bundle)
    tgt = df.filter(pl.col("league_id").is_in(leagues) & pl.col("season").is_in(dev))
    weeks = sorted({harness.week_start(t) for t in tgt["kickoff"].to_list()})
    rows: list[dict[str, Any]] = []
    skipped, worst, markets = 0, 0.0, 0.0
    for t in weeks:
        week = tgt.filter((pl.col("kickoff") >= t) & (pl.col("kickoff") < t + timedelta(days=7)))
        try:
            fit = fam.fit(df, conf.bundles[bundle], cfg, t, bundle, conf)
        except ValueError:
            skipped += week.height
            continue
        bs: dict[int, blend.Arr] = {}
        for r in week.iter_rows(named=True):
            lg = int(r["league_id"])
            if lg not in bs:
                bs[lg] = blend.base_matrix(df, lg, t, cfg, goals)
            m, tail = fit.matrix(int(r["home"]), int(r["away"]), lg, goals)
            b = bs[lg]
            if len(rows) % 50 == 0:  # check 1 on the markets: every market of a real blend
                markets = max(markets, _market_sums(blend.mix(m, b, 0.5)))
            worst = max(worst, abs(float(m.sum()) - 1), abs(float(b.sum()) - 1),
                        float(-min(m.min(), b.min(), 0.0)))  # fmt: skip
            h, a = min(int(r["hg"]), goals), min(int(r["ag"]), goals)
            rows.append({"family": name, "bundle": bundle, "league_id": lg,
                         "match_id": int(r["match_id"]), "season": int(r["season"]),
                         "as_of": t, "hg": int(r["hg"]), "ag": int(r["ag"]),
                         "m_obs": float(m[h, a]), "b_obs": float(b[h, a]), "tail": tail,
                         "m1x2": _x12(m), "b1x2": _x12(b)})  # fmt: skip
    print(f"{name} {bundle}: {len(rows)} dev matches, {len(weeks)} weeks, skipped {skipped}",
          flush=True)  # fmt: skip
    return {"rows": rows, "skipped": skipped, "worst_sum": worst, "worst_markets": markets}


def _market_sums(p: blend.Arr) -> float:
    """The largest gap from 1 (double chance: 2) of any market's selections summed."""
    from adatta.sim import complete

    sums: dict[tuple[str, float | None], float] = {}
    for (mk, line, _), v in complete.point(p, (0.44, 0.44)).items():
        sums[(mk, line)] = sums.get((mk, line), 0.0) + v
    return max(abs(v - (2.0 if mk == "DC" else 1.0)) for (mk, _), v in sums.items())


def jobs() -> list[tuple[str, str, list[int]]]:
    out = []
    for fam in blend.families().values():
        by: dict[str, list[int]] = {}
        for lg, b in fam.failed(fam.conf()).items():
            by.setdefault(b, []).append(lg)
        out += [(fam.name, b, sorted(lgs)) for b, lgs in sorted(by.items())]
    return out


def missing(res: dict[str, Any]) -> list[tuple[str, str, list[int]]]:
    """Failed leagues with no weight in the dev run: the other groups of a tier judged as one
    (wave C's Spain: the verdict names 435 for groups 435-438 and 692). Each is fitted alone on
    its dev matches and shrunk toward its family's recorded w; the dev run is not repeated."""
    out = []
    for fam in blend.families().values():
        fr = res["families"].get(fam.name)
        conf = fam.conf()
        if fr is None or not hasattr(conf, "tier_of"):
            continue
        failed = fam.failed(conf)
        by: dict[str, list[int]] = {}
        for b in conf.bundles:
            for lg in conf.targets_of(b):
                if conf.tier_of(lg) in failed and str(lg) not in fr["leagues"]:
                    by.setdefault(b, []).append(int(lg))
        out += [(fam.name, b, sorted(lgs)) for b, lgs in sorted(by.items())]
    return out


def add(out: Path = OUT) -> dict[str, Any]:
    """`missing` scored on dev seasons; their weights merged into a copy of the dev result
    (reports/blend/dev_add.json; dev.json is never rewritten) for `record`."""
    from adatta.eval.baseline import _git_sha

    res: dict[str, Any] = json.loads((out / "dev.json").read_text())
    todo = missing(res)
    print(f"{len(todo)} bundles, {sum(len(x[2]) for x in todo)} leagues without a weight",
          flush=True)  # fmt: skip
    res["added"] = {"run": datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
                    "git_commit": _git_sha(), "leagues": {}}  # fmt: skip
    for job in todo:
        got = score_bundle(job)
        pred = pl.DataFrame(got["rows"]) if got["rows"] else None
        fr = res["families"][job[0]]
        for lg in job[2]:
            lp = None if pred is None else pred.filter(pl.col("league_id") == lg)
            if lp is None or not lp.height:
                print(f"{job[0]} {lg}: no dev match, no weight")
                continue
            w_l = blend.best_w(lp["m_obs"].to_numpy(), lp["b_obs"].to_numpy())
            w = blend.shrink(w_l, lp.height, fr["w_family"]) if fr["check2_pass"] else 0.0
            fr["leagues"][str(lg)] = {"bundle": job[1], "n": lp.height, "w_league": w_l, "w": w}
            res["added"]["leagues"][str(lg)] = {"family": job[0], "n": lp.height,
                                                "w_league": w_l, "w": w}  # fmt: skip
            print(f"{job[0]} {lg}: n {lp.height}, w_league {w_l:.3f}, served w {w:.3f}")
        res["check1_worst_sum"] = max(res["check1_worst_sum"], got["worst_sum"])
        res["check1_markets_worst"] = max(res["check1_markets_worst"], got["worst_markets"])
    tol = float(blend.gate()["checks"]["coherence_tol"])
    res["check1_pass"] = bool(res["check1_pass"] and res["check1_worst_sum"] <= tol
                              and res["check1_markets_worst"] <= tol)  # fmt: skip
    (out / "dev_add.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(f"check 1 {'pass' if res['check1_pass'] else 'FAIL'}; written {out / 'dev_add.json'}")
    return res


def _paired(d: np.ndarray) -> dict[str, float]:
    n = len(d)
    mean = float(d.mean()) if n else float("nan")
    se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return {"mean": mean, "lo": mean - 1.96 * se, "hi": mean + 1.96 * se, "n": n}


def _ll(p: np.ndarray, k: np.ndarray) -> np.ndarray:
    return np.asarray(-np.log(p[np.arange(len(k)), k]))


def _rps(p: np.ndarray, k: np.ndarray) -> np.ndarray:
    return np.array([metrics.rps(p[i], int(k[i])) for i in range(len(k))])


def outcome(hg: int, ag: int) -> int:
    return 0 if hg > ag else 1 if hg == ag else 2


def summarise(pred: pl.DataFrame, skipped: int, worst: float) -> dict[str, Any]:
    """Weights, the checks and the report, from the scored dev matches."""
    g = blend.gate()
    tol = float(g["checks"]["coherence_tol"])
    out: dict[str, Any] = {"gate": blend.digest(), "skipped": skipped,
                           "check1_worst_sum": worst, "families": {}}  # fmt: skip
    for name in blend.families():
        fp = pred.filter(pl.col("family") == name)
        if not fp.height:
            continue
        w_f = blend.best_w(fp["m_obs"].to_numpy(), fp["b_obs"].to_numpy())
        leagues: dict[str, Any] = {}
        served: dict[int, float] = {}
        for lg in sorted(set(fp["league_id"].to_list())):
            lp = fp.filter(pl.col("league_id") == lg)
            m, b = lp["m_obs"].to_numpy(), lp["b_obs"].to_numpy()
            w_l = blend.best_w(m, b)
            served[lg] = blend.shrink(w_l, lp.height, w_f)
            leagues[str(lg)] = {"bundle": lp["bundle"][0], "n": lp.height, "w_league": w_l,
                                "w": served[lg]}  # fmt: skip
        w = np.array([served[int(x)] for x in fp["league_id"].to_list()])
        m1, b1 = np.array(fp["m1x2"].to_list()), np.array(fp["b1x2"].to_list())
        p1 = w[:, None] * m1 + (1 - w[:, None]) * b1
        k = np.array([outcome(h, a) for h, a in zip(fp["hg"], fp["ag"], strict=True)])

        sc_m = -np.log(fp["m_obs"].to_numpy())
        sc_b = -np.log(fp["b_obs"].to_numpy())
        sc_p = -np.log(w * fp["m_obs"].to_numpy() + (1 - w) * fp["b_obs"].to_numpy())
        ll_m, ll_b, ll_p = _ll(m1, k), _ll(b1, k), _ll(p1, k)
        check2 = _paired(ll_p - ll_b)
        passed = bool(check2["mean"] <= 0)
        out["families"][name] = {
            "n": fp.height, "w_family": w_f, "leagues": leagues,
            "score_log_loss": {"model": float(sc_m.mean()), "base": float(sc_b.mean()),
                               "blend": float(sc_p.mean())},
            "1x2_log_loss": {"model": float(ll_m.mean()), "base": float(ll_b.mean()),
                             "blend": float(ll_p.mean())},
            "1x2_rps": {"model": float(_rps(m1, k).mean()), "base": float(_rps(b1, k).mean()),
                        "blend": float(_rps(p1, k).mean())},
            "check2_blend_minus_base_1x2_ll": check2, "check2_pass": passed,
            "blend_minus_model_1x2_ll": _paired(ll_p - ll_m),
            "served_w": "as fitted" if passed else "0 (check 2 failed: base matrix alone)",
        }  # fmt: skip
        if not passed:
            for v in leagues.values():
                v["w"] = 0.0
    out["check1_pass"] = bool(worst <= tol)
    return out


def dev(out: Path = OUT, workers: int = WORKERS) -> dict[str, Any]:
    from adatta.eval.baseline import _git_sha

    todo = jobs()
    print(f"{len(todo)} bundles, {sum(len(x[2]) for x in todo)} failed leagues", flush=True)
    with Pool(workers) as pool:
        got = pool.map(score_bundle, todo)
    rows = [r for g in got for r in g["rows"]]
    pred = pl.DataFrame(rows)
    res = summarise(pred, sum(g["skipped"] for g in got), max(g["worst_sum"] for g in got))
    res["check1_markets_worst"] = max(g["worst_markets"] for g in got)
    res["check1_pass"] = bool(res["check1_pass"] and res["check1_markets_worst"]
                              <= float(blend.gate()["checks"]["coherence_tol"]))  # fmt: skip
    res["run"] = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    res["git_commit"] = _git_sha()
    res["dev_seasons"] = list(harness.load_config().dev_seasons)
    out.mkdir(parents=True, exist_ok=True)
    pred.write_parquet(out / "predictions.parquet")  # match level: local only, not in git
    (out / "dev.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    for name, fr in res["families"].items():
        print(f"{name}: n {fr['n']}, w_family {fr['w_family']:.3f}; 1X2 log loss model "
              f"{fr['1x2_log_loss']['model']:.4f} base {fr['1x2_log_loss']['base']:.4f} blend "
              f"{fr['1x2_log_loss']['blend']:.4f}; check 2 "
              f"{'pass' if fr['check2_pass'] else 'FAIL'}")  # fmt: skip
    print(f"check 1 {'pass' if res['check1_pass'] else 'FAIL'}; written {out / 'dev.json'}")
    return res


def _finite(x: Any) -> Any:
    """JSON for the database: an infinite score (the model gave an observed score probability
    0: youth 696's 0-0, Dixon-Coles' clipped cell) is stored as null with a note."""
    if isinstance(x, dict):
        out = {k: _finite(v) for k, v in x.items()}
        if any(isinstance(v, float) and not np.isfinite(v) for v in x.values()):
            out["note"] = "infinite: the model gave an observed score probability 0"
        return out
    return None if isinstance(x, float) and not np.isfinite(x) else x


def record(session: Session, res: dict[str, Any], git_commit: str = "unknown") -> list[Any]:
    """One `provisional` row per failed league (`<model>_<league>`, its family's component)
    holding the served w. Idempotent: a league with a row from the same gate is skipped."""
    from adatta.model.backtest import _file_hash

    MR = models.ModelRun
    out = []
    for name, fr in res["families"].items():
        fam = blend.families()[name]
        have = {int(r.manifest["league_id"]) for r in session.scalars(
            select(MR).where(MR.component == fam.component, MR.status == blend.PROVISIONAL,
                             MR.config_hash == res["gate"]))}  # fmt: skip
        for lg, v in sorted(fr["leagues"].items(), key=lambda x: int(x[0])):
            if int(lg) in have:
                continue
            row = MR(
                model_name=f"{fam.model}_{int(lg)}", component=fam.component,
                status=blend.PROVISIONAL, created_at=datetime.now(UTC), as_of=None,
                window="dev", git_commit=git_commit, config_hash=res["gate"],
                lockfile_hash=_file_hash("uv.lock"), data_snapshot_hash=res["run"], seed=0,
                backtest_scores={"dev": _finite({k: fr[k] for k in (
                    "score_log_loss", "1x2_log_loss", "check2_pass")})},  # fmt: skip
                manifest={"league_id": int(lg), "bundle": v["bundle"], "w": v["w"],
                          "w_league": v["w_league"], "w_family": fr["w_family"], "n_dev": v["n"],
                          "run": res["run"], "decision": "D158 part 2"},
            )  # fmt: skip
            session.add(row)
            out.append(row)
    session.flush()
    return out


def main(argv: Iterable[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m adatta.eval.blend")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dev", help="the dev run (once): reports/blend/dev.json")
    d.add_argument("--workers", type=int, default=WORKERS)
    sub.add_parser("record", help="the provisional rows, from reports/blend/dev.json")
    sub.add_parser("add", help="weights for a failed tier's other groups (once): dev_add.json")
    sub.add_parser("record-added", help="their provisional rows, from dev_add.json")
    args = ap.parse_args(None if argv is None else list(argv))
    if args.cmd == "add":
        if (OUT / "dev_add.json").exists():
            raise SystemExit(f"{OUT / 'dev_add.json'} exists: read once")
        add()
        return
    if args.cmd == "dev":
        if (OUT / "dev.json").exists():
            raise SystemExit(f"{OUT / 'dev.json'} exists: the dev run is read once")
        if datetime.now(UTC).weekday() == 0:
            raise SystemExit("not on a Monday (the weekly refits run then)")
        dev(workers=args.workers)
        return
    from adatta.db.session import get_session
    from adatta.eval.baseline import _git_sha

    res = json.loads((OUT / ("dev_add.json" if args.cmd == "record-added" else "dev.json"))
                     .read_text())  # fmt: skip
    if not res.get("check1_pass"):
        raise SystemExit("check 1 failed: nothing recorded")
    with get_session() as s:
        rows = record(s, res, _git_sha())
        s.commit()
    print(f"recorded {len(rows)} provisional rows")


if __name__ == "__main__":
    main()
