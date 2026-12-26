"""D158 part 5: the cup blend's dev run (`config/cup_blend_gate.yml`).

Every finished tie of D151's cups (seasons from `terms_from` to the last dev season), outside
sides included. Each dev year's terms, offsets and base matrices are fitted on ties observable
before 1 January of that year and score that year's ties; w per class is then fitted on those
scores. The served terms, offsets and base matrices are fitted on ties of seasons up to
`serve_fit_seasons_to`. D151's holdout seasons are never loaded.

    uv run python -m adatta.eval.cup_blend dev      # once: reports/cup_blend/dev.json
    uv run python -m adatta.eval.cup_blend record   # the provisional row, from dev.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sqlalchemy.orm import Session

from adatta.db import models
from adatta.eval import baseline_cups as bc
from adatta.model import blend
from adatta.model import cup_blend as cb
from adatta.model import dixon_coles as dc

OUT = Path("reports/cup_blend")
WORKERS = 4


def orient(ties: pl.DataFrame, side: pl.DataFrame) -> tuple[pl.DataFrame, Counter[str]]:
    """D151's `shape` with the sides outside every bundle league kept: oriented to the side at
    home, each side's bundle league and division (null outside), the level flag and stage."""
    swap = pl.col("role") == "swapped"
    t = ties.with_columns(
        home=pl.when(swap).then("away").otherwise("home"),
        away=pl.when(swap).then("home").otherwise("away"),
        hg=pl.when(swap).then("ag").otherwise("hg"),
        ag=pl.when(swap).then("hg").otherwise("ag"),
    )
    home = side.rename({"team": "home", "div": "div_home", "league_id": "league_home"})
    away = side.rename({"team": "away", "div": "div_away", "league_id": "league_away"})
    t = t.join(home, on=["home", "season"], how="left").join(away, on=["away", "season"],
                                                             how="left")  # fmt: skip
    known = pl.col("hg").is_not_null() & pl.col("ag").is_not_null()
    late_one = pl.col("single") & pl.col("status").is_in(bc.LATE)
    wrong = (late_one & known & (pl.col("hg") != pl.col("ag"))).fill_null(False)
    t = t.with_columns(
        level=(late_one & ~known) | wrong,
        stage=pl.when(pl.col("round").str.contains(f"(?i){bc.GROUP.pattern}"))
        .then(pl.lit("group")).otherwise(pl.lit("knockout")),
        year=pl.col("kickoff").dt.year(),
    )  # fmt: skip
    t = t.with_columns(
        [pl.when("level").then(None).otherwise(c).cast(pl.Int64).alias(c) for c in ("hg", "ag")]
    )
    keep = (pl.col("hg").is_not_null() & pl.col("ag").is_not_null()) | pl.col("level")
    n = Counter({"ties": t.height, "level": int(t["level"].sum()),
                 "left_out": t.filter(~keep).height})  # fmt: skip
    return t.filter(keep).sort("kickoff", "match_id"), n


def collect(job: tuple[bc.Country, tuple[int, ...], int]) -> tuple[pl.DataFrame, dict[str, Any]]:
    """One country's ties, each with its pieces from the bundle's fit of the tie's week."""
    from adatta.db.session import get_session

    country, seasons, n_check = job
    ev, live = bc._modules(country.family)
    conf, cfg, leagues = ev.load_config(), live.scoring_config(), list(country.leagues)
    lag = cfg.result_available_after_hours
    with get_session() as session:
        df, _ = ev.load_matches(session, leagues, lag, conf)
        ties = bc.load_ties(session, country, seasons, lag)
        session.rollback()
    tier = bc.tiers()
    low, depth = cb.lowest(leagues, tier)
    t, n = orient(ties, bc.sides(df, tier))
    weeks: dict[datetime, list[dict[str, Any]]] = {}
    for r in t.iter_rows(named=True):
        weeks.setdefault(bc.monday(r["kickoff"]), []).append(r)
    rng = np.random.default_rng(bc.SEED)
    keys = sorted(weeks)
    pick = set(rng.choice(len(keys), min(n_check, len(keys)), replace=False)) if keys else set()
    rows, no_fit, bad = [], 0, 0
    for i, at in enumerate(keys):
        try:
            fit = bc._fit(country.family, live, df, leagues, cfg, at, country.bundle, conf)
        except ValueError:  # no league match observable yet
            no_fit += len(weeks[at])
            continue
        if i in pick:
            seen = df.filter(pl.col("kickoff") + timedelta(hours=lag) <= at)
            if "available_at" in seen.columns:
                seen = seen.filter(pl.col("available_at") <= at)
            again = bc._fit(country.family, live, seen, leagues, cfg, at, country.bundle, conf)
            bad += again.training_hash != fit.training_hash
        for r in weeks[at]:
            p = cb.parts(fit, r["home"], r["away"], r["league_home"], r["league_away"], low)
            div_h = r["div_home"] if not p["out_h"] else None
            div_a = r["div_away"] if not p["out_a"] else None
            if not p["out_h"] and div_h is None:  # fitted, outside the bundle this season
                div_h = tier.get(low, 1) + 1
            if not p["out_a"] and div_a is None:
                div_a = tier.get(low, 1) + 1
            rows.append({"match_id": r["match_id"], "as_of": at, **p,
                         "cls": cb.tie_class(p["out_h"], p["out_a"], div_h, div_a)})  # fmt: skip
    goals = (max(cb.MAX_GOALS, conf.max_goals(country.bundle)) if hasattr(conf, "max_goals")
             else cb.MAX_GOALS)  # fmt: skip
    schema: dict[str, Any] = {"match_id": pl.Int64, "as_of": pl.Datetime("us", "UTC"),
              **dict.fromkeys(cb.SIDE, pl.Float64), "out_h": pl.Boolean, "out_a": pl.Boolean,
              "cls": pl.String}  # fmt: skip
    got = pl.DataFrame(rows, schema=schema)
    keep = ("match_id", "cup_id", "season", "kickoff", "year", "round", "stage", "level", "role",
            "hg", "ag")  # fmt: skip
    out = t.select(keep).join(got, on="match_id", how="inner").with_columns(
        country=pl.lit(country.name), family=pl.lit(country.family), depth=pl.lit(depth),
        max_goals=pl.lit(goals, dtype=pl.Int64))  # fmt: skip
    return out, {"country": country.name, "depth": depth, **n, "no_fit": no_fit,
                 "refits": len(keys), "checked": len(pick), "leaks": int(bad)}  # fmt: skip


def gather(session: Session, seasons: tuple[int, ...], checks: int, workers: int
           ) -> tuple[pl.DataFrame, list[dict[str, Any]]]:  # fmt: skip
    known = bc.countries(session)
    session.rollback()
    each = -(-checks // max(len(known), 1))
    jobs = [(c, seasons, each) for _, c in sorted(known.items())]
    with ProcessPoolExecutor(workers) as ex:
        got = list(ex.map(collect, jobs))
    return pl.concat([g[0] for g in got]).sort("kickoff", "match_id"), [g[1] for g in got]


# ------------------------------------------------------------------------ scoring


def _x12(m: cb.Arr) -> list[float]:
    return [float(np.tril(m, -1).sum()), float(np.trace(m)), float(np.triu(m, 1).sum())]


def observed(m: cb.Arr, r: dict[str, Any]) -> float:
    """The probability of what is known of the tie: its 90' score, or a draw."""
    if r["level"]:
        return float(np.trace(m))
    g = m.shape[0] - 1
    return float(m[min(r["hg"], g), min(r["ag"], g)])


def score(d: pl.DataFrame, dev_seasons: list[int], lag: float
          ) -> tuple[pl.DataFrame, list[dict[str, Any]]]:  # fmt: skip
    """Each dev year's ties under that year's fit: M's and B's observed-score probability and
    1X2 probabilities, and the year's parameters."""
    out: list[dict[str, Any]] = []
    years: list[dict[str, Any]] = []
    target = d.filter(pl.col("season").is_in(dev_seasons))
    for year in sorted(target["year"].unique().to_list()):
        train = bc.earlier(d, year, lag)
        x = cb.fit_params(train)
        stats = cb.class_stats(train)
        now = target.filter(pl.col("year") == year)
        years.append({"year": year, "trained_on": train.height, "scored": now.height,
                      **dict(zip(cb.PARAMS, (float(v) for v in x), strict=True))})  # fmt: skip
        lam, mu = cb.rates(now, x)
        for i, r in enumerate(now.iter_rows(named=True)):
            m, tail = dc.score_matrix(float(lam[i]), float(mu[i]), r["rho"], r["max_goals"])
            b = cb.base_at(stats[r["cls"]], r["max_goals"])
            k = 1 if r["level"] else (0 if r["hg"] > r["ag"] else 1 if r["hg"] == r["ag"] else 2)
            pm, pb = _x12(m), _x12(b)
            out.append({"match_id": r["match_id"], "country": r["country"], "cls": r["cls"],
                        "season": r["season"], "year": year, "stage": r["stage"],
                        "level": r["level"], "tail": float(tail), "outcome": k,
                        "m_obs": observed(m, r), "b_obs": observed(b, r),
                        "pm_h": pm[0], "pm_d": pm[1], "pm_a": pm[2],
                        "pb_h": pb[0], "pb_d": pb[1], "pb_a": pb[2]})  # fmt: skip
    return pl.DataFrame(out), years


def _paired(x: np.ndarray) -> dict[str, float]:
    n = len(x)
    mean = float(x.mean()) if n else float("nan")
    se = float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return {"mean": mean, "lo": mean - 1.96 * se, "hi": mean + 1.96 * se, "n": n}


def _ll(p: np.ndarray, k: np.ndarray) -> np.ndarray:
    return np.asarray(-np.log(np.maximum(p[np.arange(len(k)), k], 1e-300)))


def weights(pred: pl.DataFrame) -> dict[str, Any]:
    """w per class (shrunk toward the pooled w) and check 2 per class."""
    k = float(cb.gate()["shrink_k"])
    w_all = blend.best_w(pred["m_obs"].to_numpy(), pred["b_obs"].to_numpy())
    out: dict[str, Any] = {"w_pooled": w_all, "classes": {}}
    for c in cb.CLASSES:
        g = pred.filter(pl.col("cls") == c)
        if not g.height:
            out["classes"][c] = {"n": 0, "w_class": None, "w": w_all, "check2_pass": None}
            continue
        wc = blend.best_w(g["m_obs"].to_numpy(), g["b_obs"].to_numpy())
        w = (g.height * wc + k * w_all) / (g.height + k)
        pm = g.select("pm_h", "pm_d", "pm_a").to_numpy()
        pb = g.select("pb_h", "pb_d", "pb_a").to_numpy()
        y = g["outcome"].to_numpy()
        ll_m, ll_b, ll_p = _ll(pm, y), _ll(pb, y), _ll(w * pm + (1 - w) * pb, y)
        diff = _paired(ll_p - ll_b)
        out["classes"][c] = {
            "n": g.height, "w_class": wc, "w": w,
            "1x2_log_loss": {"model": float(ll_m.mean()), "base": float(ll_b.mean()),
                             "blend": float(ll_p.mean())},
            "blend_minus_base": diff, "check2_pass": bool(diff["mean"] <= 0),
            "served_w": w if diff["mean"] <= 0 else 0.0,
        }  # fmt: skip
    return out


def coherence(stats: dict[str, Any], x: cb.Arr, w: dict[str, float]) -> float:
    """Check 1: the largest gap from 1 (double chance: 2) of any market's selections, over one
    made-up tie per class (both sides average, one or both outside)."""
    from adatta.sim import complete

    worst = 0.0
    for c in cb.CLASSES:
        d = pl.DataFrame({"base": [0.15], "home_term": [0.25], "ha": [0.1], "hd": [-0.1],
                          "aa": [0.0], "ad": [0.0], "rho": [-0.05],
                          "out_h": [c in (cb.OUT_H, cb.OUT_BOTH)],
                          "out_a": [c in (cb.OUT_A, cb.OUT_BOTH)],
                          "depth": ["below_2"]})  # fmt: skip
        lam, mu = cb.rates(d, x)
        m, _ = dc.score_matrix(float(lam[0]), float(mu[0]), -0.05, 20)
        p = w[c] * m + (1 - w[c]) * cb.base_at(stats[c], 20)
        sums: dict[tuple[str, float | None], float] = {}
        for (mk, line, _), v in complete.point(p, (0.44, 0.44)).items():
            sums[(mk, line)] = sums.get((mk, line), 0.0) + v
        worst = max(worst, *(abs(v - (2.0 if mk == "DC" else 1.0)) for (mk, _), v in sums.items()))
    return worst


def dev(out: Path = OUT, workers: int = WORKERS) -> dict[str, Any]:
    from adatta.db.session import get_session
    from adatta.eval.baseline import _git_sha

    g, base = cb.gate(), bc.gate(cb.gate()["base_gate"])
    dev_seasons = [int(y) for y in base["dev_seasons"]]
    to = int(g["serve_fit_seasons_to"])
    seasons = tuple(range(int(base["terms_from"]), max(dev_seasons) + 1))
    if set(seasons) & {int(y) for y in base["holdout_seasons"]}:
        raise SystemExit("the holdout seasons are never loaded")
    lag = bc._lag()
    with get_session() as session:
        d, counts = gather(session, seasons, int(base["leakage_sample"]), workers)
    print(f"{d.height} ties, {Counter(d['cls'].to_list())}", flush=True)
    pred, years = score(d, dev_seasons, lag)
    res: dict[str, Any] = {"window": "dev", "counts": counts,
                           "leakage": {"checked": sum(c["checked"] for c in counts),
                                       "changed": sum(c["leaks"] for c in counts)},
                           "years": years}  # fmt: skip
    res |= weights(pred)
    res["tail_worst"] = float(pred["tail"].max() or 0.0)  # type: ignore[arg-type]
    res["tail_pass"] = bool(res["tail_worst"] < float(base["max_tail"]))
    serve_on = d.filter(pl.col("season") <= to)
    x = cb.fit_params(serve_on)
    stats = cb.class_stats(serve_on)
    w = {c: float(v.get("served_w", v["w"])) for c, v in res["classes"].items()}
    res["serve"] = {"trained_on": serve_on.height,
                    "params": dict(zip(cb.PARAMS, (float(v) for v in x), strict=True)),
                    "w": w, "stats": stats}  # fmt: skip
    res["check1_markets_worst"] = coherence(stats, x, w)
    res["check1_pass"] = bool(res["check1_markets_worst"] <= float(g["checks"]["coherence_tol"]))
    res["gate"] = hashlib.sha256(Path(cb.GATE).read_bytes()).hexdigest()[:16]
    res["run"] = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    res["git_commit"] = _git_sha()
    res["data"] = hashlib.sha256(d.select("match_id", "hg", "ag", "level").write_csv().encode()
                                 ).hexdigest()  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    pred.write_parquet(out / "predictions.parquet")  # match level: local only, not in git
    (out / "dev.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(f"w pooled {res['w_pooled']:.3f}; served params {res['serve']['params']}")
    for c, v in res["classes"].items():
        if v["n"]:
            ll = v["1x2_log_loss"]
            print(f"{c}: n {v['n']}, w {v['w']:.3f}; 1X2 log loss model {ll['model']:.4f} base "
                  f"{ll['base']:.4f} blend {ll['blend']:.4f}; check 2 "
                  f"{'pass' if v['check2_pass'] else 'FAIL'}")  # fmt: skip
    print(f"check 1 {'pass' if res['check1_pass'] else 'FAIL'}; tail "
          f"{'pass' if res['tail_pass'] else 'FAIL'}; leakage {res['leakage']}; written "
          f"{out / 'dev.json'}")  # fmt: skip
    return res


def record(session: Session, res: dict[str, Any], git_commit: str = "unknown") -> models.ModelRun:
    """The one `provisional` cup blend row: served terms, offsets, base stats and w per class.
    Idempotent per gate and run."""
    from sqlalchemy import select

    from adatta.model.backtest import _file_hash

    MR = models.ModelRun
    have = session.scalars(select(MR).where(
        MR.component == cb.COMPONENT, MR.data_snapshot_hash == res["run"])).first()  # fmt: skip
    if have is not None:
        return have
    row = MR(
        model_name=cb.MODEL, component=cb.COMPONENT, status=cb.PROVISIONAL,
        created_at=datetime.now(UTC), as_of=None, window=cb.WINDOW, git_commit=git_commit,
        config_hash=res["gate"], lockfile_hash=_file_hash("uv.lock"),
        data_snapshot_hash=res["run"], seed=bc.SEED,
        backtest_scores={"dev": {c: {k: v.get(k) for k in ("n", "1x2_log_loss", "check2_pass")}
                                 for c, v in res["classes"].items()}},
        manifest={**res["serve"], "run": res["run"], "decision": "D158 part 5"},
    )  # fmt: skip
    session.add(row)
    session.flush()
    return row


def main(argv: Iterable[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m adatta.eval.cup_blend")
    sub = ap.add_subparsers(dest="cmd", required=True)
    dv = sub.add_parser("dev", help="the dev run (once): reports/cup_blend/dev.json")
    dv.add_argument("--workers", type=int, default=WORKERS)
    sub.add_parser("record", help="the provisional row, from reports/cup_blend/dev.json")
    args = ap.parse_args(None if argv is None else list(argv))
    if args.cmd == "dev":
        if (OUT / "dev.json").exists():
            raise SystemExit(f"{OUT / 'dev.json'} exists: the dev run is read once")
        if datetime.now(UTC).weekday() == 0:
            raise SystemExit("not on a Monday (the weekly refits run then)")
        dev(workers=args.workers)
        return
    from adatta.db.session import get_session
    from adatta.eval.baseline import _git_sha

    res = json.loads((OUT / "dev.json").read_text())
    if not (res.get("check1_pass") and res.get("tail_pass")):
        raise SystemExit("check 1 or the tail failed: nothing recorded")
    with get_session() as s:
        row = record(s, res, _git_sha())
        s.commit()
    print(f"recorded cup blend row {row.model_run_id}")


if __name__ == "__main__":
    main()
