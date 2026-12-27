"""D162: the five countries' cup ties outside their bundles, dev and holdout runs.

The ties of `config/cup5_gate.yml`'s six cups that are not between two sides of the country's
Phase 1b bundle, each with its pieces from the country's pyramid fit as of the tie's Monday
(every weekly fit repeated on only the rows observable then: the leakage check). Each year's
terms, offsets, B and class rates are fitted on ties observable before 1 January of that year
and score that year's ties. Dev fits w per class; the holdout is judged once with those w.

    uv run python -m adatta.eval.cup5 counts     # ties per window, no score read
    uv run python -m adatta.eval.cup5 dev        # once: reports/cup5/dev.json
    uv run python -m adatta.eval.cup5 record     # the provisional row, from dev.json
    uv run python -m adatta.eval.cup5 holdout    # once, after record: opening "cups_outside"
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sqlalchemy.orm import Session

from adatta.db import models
from adatta.eval import baseline_cups as bc
from adatta.eval import cup_blend as cbe
from adatta.eval import harness
from adatta.model import blend, c2_live, cup5
from adatta.model import continental as ct
from adatta.model import cup_blend as cb
from adatta.model import dixon_coles as dc

OUT = Path("reports/cup5")
WORKERS = 5
Z80 = 0.8416  # one-sided 80% power, beside the two-sided 95% interval's 1.96


def load_ties(session: Any, p: cup5.Pyramid, seasons: Sequence[int], goals: bool = True
              ) -> pl.DataFrame:  # fmt: skip
    """The pyramid's cups' finished ties of these seasons, with their venue role (D151's
    loader on the five countries' cups); `goals=False` reads no score (counts only)."""
    from sqlalchemy import select

    from adatta.features import neutral

    M, S, C, R = models.Match, models.Season, models.Competition, models.MatchResult
    cols: list[Any] = [M, C.source_ref, S.year]
    cols += [R.home_goals_nt, R.away_goals_nt] if goals else []
    q = (
        select(*cols)
        .join(S, S.season_id == M.season_id)
        .join(C, C.competition_id == S.competition_id)
        .where(C.source_ref.in_([str(c) for c in p.cups]), S.year.in_(list(seasons)))
    )
    if goals:
        q = q.outerjoin(R, (R.match_id == M.match_id) & R.superseded_at.is_(None))
    rows = [tuple(r) + ((None, None) if not goals else ()) for r in session.execute(q).all()]
    finished = [r for r in rows if r[0].status in bc.FINISHED]
    one = bc.single([(int(c), y, m.home_team_id, m.away_team_id, m.kickoff_time)
                     for m, c, y, _, _ in finished])  # fmt: skip
    done = list(zip(finished, one, strict=True))
    league_ids = list(
        session.scalars(
            select(C.competition_id).where(C.source_ref.in_([str(x) for x in p.leagues]))
        )
    )
    roles = neutral.venue_roles(session, [r[0] for r, _ in done], league_ids,
                                neutral.load_rules(),
                                {r[0].season_id: int(r[1]) for r, _ in done})  # fmt: skip
    role = dict(zip(roles["match_id"].to_list(), roles["role"].to_list(), strict=True))
    df = pl.DataFrame(
        [{"match_id": m.match_id, "cup_id": int(c), "season": y,
          "kickoff": m.kickoff_time.astimezone(UTC), "round": m.round or "", "status": m.status,
          "home": m.home_team_id, "away": m.away_team_id, "hg": hg, "ag": ag,
          "role": role.get(m.match_id, "unknown"), "single": o}
         for (m, c, y, hg, ag), o in done],
        schema={"match_id": pl.Int64, "cup_id": pl.Int64, "season": pl.Int64,
                "kickoff": pl.Datetime("us", "UTC"), "round": pl.String, "status": pl.String,
                "home": pl.Int64, "away": pl.Int64, "hg": pl.Int64, "ag": pl.Int64,
                "role": pl.String, "single": pl.Boolean},
    )  # fmt: skip
    return harness.dedupe(df)


def in_bundle(p: cup5.Pyramid) -> pl.Expr:
    """Both sides in a league of the country's Phase 1b bundle that season (Stage A's)."""
    bl = harness.load_config().bundles[p.bundle]
    return (pl.col("league_home").is_in(bl) & pl.col("league_away").is_in(bl)).fill_null(False)


def collect(job: tuple[str, tuple[int, ...]]) -> tuple[pl.DataFrame, dict[str, Any]]:
    """One country's ties outside its bundle, each with its pieces from the pyramid fit of
    the tie's week; every weekly fit is repeated on the rows observable then."""
    from adatta.db.session import get_session

    name, seasons = job
    p = cup5.pyramids()[name]
    cfg = c2_live.scoring_config()
    lag = cfg.result_available_after_hours
    df = cup5.frame(p, lag)
    with get_session() as session:
        ties = load_ties(session, p, seasons)
        session.rollback()
    t, n = cbe.orient(ties, bc.sides(df, p.tiers))
    inb = t.select(in_bundle(p)).to_series()
    n["bundle_ties"] = int(inb.sum())
    t = t.filter(~inb)
    weeks: dict[datetime, list[dict[str, Any]]] = {}
    for r in t.iter_rows(named=True):
        weeks.setdefault(bc.monday(r["kickoff"]), []).append(r)
    goals = int(cup5.gate()["max_goals"])
    rows, no_fit, bad, early, checked = [], 0, 0, 0, 0
    for at in sorted(weeks):
        try:
            fit = cup5.fit_as_of(df, p, cfg, at)
        except ValueError:  # no league match observable yet
            no_fit += len(weeks[at])
            continue
        seen = df.filter((pl.col("kickoff") + timedelta(hours=lag) <= at)
                         & (pl.col("available_at") <= at))  # fmt: skip
        bad += cup5.fit_as_of(seen, p, cfg, at).training_hash != fit.training_hash
        checked += 1
        low = cup5.low_of(fit, p)
        for r in weeks[at]:
            early += r["kickoff"] < at
            q = cb.parts(fit, r["home"], r["away"], r["league_home"], r["league_away"], low)
            dh = cup5.division(p, fit, r["league_home"], q["out_h"])
            da = cup5.division(p, fit, r["league_away"], q["out_a"])
            rows.append({"match_id": r["match_id"], "as_of": at, **q, "div_h": dh, "div_a": da,
                         "cls": cb.tie_class(q["out_h"], q["out_a"], dh, da)})  # fmt: skip
    schema: dict[str, Any] = {"match_id": pl.Int64, "as_of": pl.Datetime("us", "UTC"),
              **dict.fromkeys(cb.SIDE, pl.Float64), "out_h": pl.Boolean, "out_a": pl.Boolean,
              "div_h": pl.Int64, "div_a": pl.Int64, "cls": pl.String}  # fmt: skip
    got = pl.DataFrame(rows, schema=schema)
    keep = ("match_id", "cup_id", "season", "kickoff", "year", "round", "stage", "level", "role",
            "hg", "ag")  # fmt: skip
    out = (
        t.select(keep)
        .join(got, on="match_id", how="inner")
        .with_columns(
            country=pl.lit(name), depth=pl.lit("below_2"), max_goals=pl.lit(goals, dtype=pl.Int64)
        )
    )
    return out, {"country": name, **n, "no_fit": no_fit, "refits": len(weeks),
                 "checked": checked, "leaks": int(bad),
                 "before_as_of": int(early)}  # fmt: skip


def gather(seasons: tuple[int, ...], workers: int = WORKERS
           ) -> tuple[pl.DataFrame, list[dict[str, Any]]]:  # fmt: skip
    jobs = [(name, seasons) for name in cup5.pyramids()]
    with ProcessPoolExecutor(workers) as ex:
        got = list(ex.map(collect, jobs))
    return pl.concat([g[0] for g in got]).sort("kickoff", "match_id"), [g[1] for g in got]


def outside_count(seasons: Sequence[int]) -> dict[str, int]:
    """Ties outside the bundles per country in these seasons, reading no score."""
    from adatta.db.session import get_session

    cfg = c2_live.scoring_config()
    out: dict[str, int] = {}
    for name, p in cup5.pyramids().items():
        side = bc.sides(cup5.frame(p, cfg.result_available_after_hours), p.tiers)
        with get_session() as session:
            t = load_ties(session, p, seasons, goals=False)
            session.rollback()
        h = side.rename({"team": "home", "league_id": "league_home", "div": "dh"})
        a = side.rename({"team": "away", "league_id": "league_away", "div": "da"})
        t = t.join(h, on=["home", "season"], how="left").join(a, on=["away", "season"],
                                                             how="left")  # fmt: skip
        out[name] = int(t.filter(~in_bundle(p)).height)
    return out


# ------------------------------------------------------------------------ scoring


def score(d: pl.DataFrame, seasons: Sequence[int], lag: float
          ) -> tuple[pl.DataFrame, list[dict[str, Any]]]:  # fmt: skip
    """Each year's ties of `seasons` under that year's fit: M's and B's observed-score
    probability, and M's, B's and the class rates' 1X2."""
    out: list[dict[str, Any]] = []
    years: list[dict[str, Any]] = []
    target = d.filter(pl.col("season").is_in(list(seasons)))
    for year in sorted(target["year"].unique().to_list()):
        train = bc.earlier(d, year, lag)
        x = cup5.fit_params(train)
        stats = cb.class_stats(train)
        cr = cup5.class_rates(train)
        now = target.filter(pl.col("year") == year)
        years.append({"year": year, "trained_on": train.height, "scored": now.height,
                      **dict(zip(cb.PARAMS, (float(v) for v in x), strict=True))})  # fmt: skip
        lam, mu = cb.rates(now, x)
        for i, r in enumerate(now.iter_rows(named=True)):
            m, tail = dc.score_matrix(float(lam[i]), float(mu[i]), r["rho"], r["max_goals"])
            b = cup5.base_at(stats[r["cls"]], r["max_goals"])
            k = 1 if r["level"] else (0 if r["hg"] > r["ag"] else 1 if r["hg"] == r["ag"] else 2)
            pm, pb, pr = cbe._x12(m), cbe._x12(b), [float(v) for v in cr[r["cls"]]]
            out.append({"match_id": r["match_id"], "country": r["country"], "cup_id": r["cup_id"],
                        "cls": r["cls"], "season": r["season"], "year": year,
                        "stage": r["stage"], "level": r["level"], "tail": float(tail),
                        "outcome": k, "m_obs": cbe.observed(m, r), "b_obs": cbe.observed(b, r),
                        "pm_h": pm[0], "pm_d": pm[1], "pm_a": pm[2],
                        "pb_h": pb[0], "pb_d": pb[1], "pb_a": pb[2],
                        "pr_h": pr[0], "pr_d": pr[1], "pr_a": pr[2]})  # fmt: skip
    return pl.DataFrame(out), years


def _p(g: pl.DataFrame, s: str) -> np.ndarray:
    return g.select(f"{s}_h", f"{s}_d", f"{s}_a").to_numpy()


def blended(pred: pl.DataFrame, w: dict[str, float]) -> np.ndarray:
    ww = pred["cls"].replace_strict(w, return_dtype=pl.Float64).to_numpy()[:, None]
    out: np.ndarray = ww * _p(pred, "pm") + (1 - ww) * _p(pred, "pb")
    return out


def compare(pred: pl.DataFrame, p: np.ndarray, ref: str) -> dict[str, Any]:
    """The blend against `ref` ("pb": B, "pr": the class rates): 1X2 log loss and RPS, the
    paired mean difference with its 95% interval and relative to ref."""
    y = pred["outcome"].to_numpy()
    q = _p(pred, ref)
    return {"n": pred.height,
            "1X2:log_loss": ct.paired(ct.log_loss(p, y), ct.log_loss(q, y)),
            "1X2:rps": ct.paired(ct.rps(p, y), ct.rps(q, y))}  # fmt: skip


def by(pred: pl.DataFrame, p: np.ndarray, col: str, ref: str) -> dict[str, Any]:
    out = {}
    for v in sorted(pred[col].unique().to_list()):
        s = (pred[col] == v).to_numpy()
        if s.sum() > 1:
            out[str(v)] = compare(pred.filter(pl.Series(s)), p[s], ref)
    return out


def weights(pred: pl.DataFrame) -> dict[str, Any]:
    """w per class (shrunk toward the pooled w) and check 2 per class."""
    k = float(cup5.gate()["shrink_k"])
    w_all = blend.best_w(pred["m_obs"].to_numpy(), pred["b_obs"].to_numpy())
    out: dict[str, Any] = {"w_pooled": w_all, "classes": {}}
    for c in cb.CLASSES:
        g = pred.filter(pl.col("cls") == c)
        if not g.height:
            out["classes"][c] = {"n": 0, "w_class": None, "w": w_all, "check2_pass": None,
                                 "served_w": w_all}  # fmt: skip
            continue
        wc = blend.best_w(g["m_obs"].to_numpy(), g["b_obs"].to_numpy())
        w = (g.height * wc + k * w_all) / (g.height + k)
        y = g["outcome"].to_numpy()
        pm, pb = _p(g, "pm"), _p(g, "pb")
        diff = ct.paired(ct.log_loss(w * pm + (1 - w) * pb, y), ct.log_loss(pb, y))
        out["classes"][c] = {
            "n": g.height, "w_class": wc, "w": w,
            "1x2_log_loss": {"model": float(ct.log_loss(pm, y).mean()),
                             "base": float(ct.log_loss(pb, y).mean()),
                             "blend": float(ct.log_loss(w * pm + (1 - w) * pb, y).mean())},
            "blend_minus_base": diff, "check2_pass": bool(diff["mean"] <= 0),
            "served_w": w if diff["mean"] <= 0 else 0.0,
        }  # fmt: skip
    return out


def _stamp(res: dict[str, Any], d: pl.DataFrame) -> None:
    from adatta.eval.baseline import _git_sha

    res["gate"] = cup5.digest()
    res["run"] = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    res["git_commit"] = _git_sha()
    res["data"] = hashlib.sha256(d.select("match_id", "hg", "ag", "level").write_csv().encode()
                                 ).hexdigest()  # fmt: skip


def dev(out: Path = OUT, workers: int = WORKERS) -> dict[str, Any]:
    g = cup5.gate()
    dev_seasons = [int(y) for y in g["dev_seasons"]]
    seasons = tuple(range(int(g["terms_from"]), max(dev_seasons) + 1))
    if set(seasons) & {int(y) for y in g["holdout_seasons"]}:
        raise SystemExit("the holdout seasons are never loaded on dev")
    lag = c2_live.scoring_config().result_available_after_hours
    d, counts = gather(seasons, workers)
    print(f"{d.height} ties, {Counter(d['cls'].to_list())}", flush=True)
    pred, years = score(d, dev_seasons, lag)
    res: dict[str, Any] = {
        "window": "dev",
        "counts": counts,
        "years": years,
        "leakage": {
            "weeks_checked": sum(c["checked"] for c in counts),
            "changed": sum(c["leaks"] for c in counts),
            "before_as_of": sum(c["before_as_of"] for c in counts),
        },
    }
    res |= weights(pred)
    w = {c: float(v["served_w"]) for c, v in res["classes"].items()}
    p = blended(pred, w)
    res["blend_v_base"] = compare(pred, p, "pb")
    res["blend_v_rates"] = compare(pred, p, "pr")
    res["per_cup_v_rates"] = by(pred, p, "cup_id", "pr")
    res["per_class_v_rates"] = by(pred, p, "cls", "pr")
    res["per_country_v_rates"] = by(pred, p, "country", "pr")
    y = pred["outcome"].to_numpy()
    sd = float(np.std(ct.log_loss(p, y) - ct.log_loss(_p(pred, "pr"), y), ddof=1))
    n_h = outside_count([int(x) for x in g["holdout_seasons"]])
    mde = (1.96 + Z80) * sd / np.sqrt(sum(n_h.values()))
    ref = float(ct.log_loss(_p(pred, "pr"), y).mean())
    res["detectable"] = {"holdout_ties": n_h, "paired_sd": sd, "log_loss": float(mde),
                         "relative": float(mde / ref)}  # fmt: skip
    res["tail_worst"] = float(pred["tail"].max() or 0.0)  # type: ignore[arg-type]
    res["tail_pass"] = bool(res["tail_worst"] < float(g["max_tail"]))
    to = int(g["serve_fit_seasons_to"])
    serve_on = d.filter(pl.col("season") <= to)
    x = cup5.fit_params(serve_on)
    stats = cb.class_stats(serve_on)
    res["serve"] = {"trained_on": serve_on.height,
                    "params": dict(zip(cb.PARAMS, (float(v) for v in x), strict=True)),
                    "w": w, "stats": stats}  # fmt: skip
    res["check1_markets_worst"] = cbe.coherence(stats, x, w)
    res["check1_pass"] = bool(res["check1_markets_worst"] <= float(g["checks"]["coherence_tol"]))
    lk = res["leakage"]
    res["leakage_pass"] = lk["changed"] == 0 and lk["before_as_of"] == 0
    _stamp(res, d)
    out.mkdir(parents=True, exist_ok=True)
    pred.write_parquet(out / "predictions_dev.parquet")  # match level: local only, not in git
    (out / "dev.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    for line in show_dev(res):
        print(line)
    return res


def show_dev(res: dict[str, Any]) -> list[str]:
    out = [f"w pooled {res['w_pooled']:.3f}"]
    for c, v in res["classes"].items():
        if v["n"]:
            ll = v["1x2_log_loss"]
            out.append(
                f"{c}: n {v['n']}, w {v['w']:.3f}, served {v['served_w']:.3f}; 1X2 log "
                f"loss model {ll['model']:.4f} base {ll['base']:.4f} blend "
                f"{ll['blend']:.4f}; check 2 {'pass' if v['check2_pass'] else 'FAIL'}"
            )
    for k in ("blend_v_base", "blend_v_rates"):
        v = res[k]["1X2:log_loss"]
        out.append(
            f"{k}: 1X2 log loss {v['mean']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] "
            f"({v['rel']:+.2%}); RPS {res[k]['1X2:rps']['rel']:+.2%}"
        )
    dt = res["detectable"]
    out.append(
        f"detectable gain at 80% power on {sum(dt['holdout_ties'].values())} holdout "
        f"ties: {dt['log_loss']:.4f} log loss ({dt['relative']:.2%})"
    )
    out.append(
        f"check 1 {'pass' if res['check1_pass'] else 'FAIL'} "
        f"({res['check1_markets_worst']:.1e}); tail "
        f"{'pass' if res['tail_pass'] else 'FAIL'} ({res['tail_worst']:.1e}); leakage "
        f"{res['leakage']} {'pass' if res['leakage_pass'] else 'FAIL'}"
    )
    return out


def record(session: Session, res: dict[str, Any], git_commit: str = "unknown") -> models.ModelRun:
    """The one provisional cup5 blend row. Idempotent per run."""
    from sqlalchemy import select

    from adatta.model.backtest import _file_hash

    MR = models.ModelRun
    have = session.scalars(select(MR).where(
        MR.component == cup5.COMPONENT, MR.model_name == cup5.BLEND,
        MR.data_snapshot_hash == res["run"])).first()  # fmt: skip
    if have is not None:
        return have
    row = MR(
        model_name=cup5.BLEND, component=cup5.COMPONENT, status=cup5.PROVISIONAL,
        created_at=datetime.now(UTC), as_of=None, window=cup5.WINDOW, git_commit=git_commit,
        config_hash=res["gate"], lockfile_hash=_file_hash("uv.lock"),
        data_snapshot_hash=res["run"], seed=cup5.SEED,
        backtest_scores={"dev": {c: {k: v.get(k) for k in ("n", "1x2_log_loss", "check2_pass")}
                                 for c, v in res["classes"].items()}},
        manifest={**res["serve"], "run": res["run"], "decision": "D162"},
    )  # fmt: skip
    session.add(row)
    session.flush()
    return row


# ------------------------------------------------------------------------ the holdout


def verdict(pred: pl.DataFrame, w: dict[str, float], g: dict[str, Any],
            counts: list[dict[str, Any]]) -> dict[str, Any]:  # fmt: skip
    """H1 to H3 on the holdout, with the leakage and tail checks, and the labels they give."""
    hg = g["holdout"]
    p = blended(pred, w)
    y = pred["outcome"].to_numpy()
    h1 = compare(pred, p, "pr")
    cups = by(pred, p, "cup_id", "pr")
    cal = ct.calibration(p, y)
    leaks = sum(c["leaks"] for c in counts) + sum(c["before_as_of"] for c in counts)
    tail = float(pred["tail"].max() or 0.0)  # type: ignore[arg-type]
    checks = {
        "H1 beats the class rates on 1X2 log loss and RPS, intervals below 0":
            all(h1[m]["hi"] < 0 for m in hg["metrics"]),
        f"H2 no cup worse than the class rates by > {float(hg['max_segment_rel_worse']):.1%}":
            all(v["1X2:log_loss"]["rel"] <= float(hg["max_segment_rel_worse"])
                for v in cups.values()),
        "H3 1X2 ECE within its noise floor": all(cal[o]["pass"] for o in ("home", "draw", "away")),
        "leakage none": leaks == 0,
        f"tail under {float(g['max_tail'])}": tail < float(g["max_tail"]),
    }  # fmt: skip
    passed = all(checks.values())
    return {"n": pred.height, "checks": checks, "passed": passed,
            "labels": {"1X2": "checked" if passed else "failed"},
            "blend_v_rates": h1, "per_cup_v_rates": cups, "calibration": cal,
            "blend_v_base": compare(pred, p, "pb"),
            "per_class_v_rates": by(pred, p, "cls", "pr"),
            "per_country_v_rates": by(pred, p, "country", "pr"),
            "per_season_v_rates": by(pred, p, "season", "pr"),
            "tail_worst": tail, "leaks": leaks}  # fmt: skip


def holdout(store: Any, out: Path = OUT, workers: int = WORKERS) -> dict[str, Any]:
    """Claim the "cups_outside" opening once, score the holdout ties with the dev w, judge."""
    from adatta.eval import holdout as ho
    from adatta.eval.baseline import _git_sha

    g = cup5.gate()
    if cup5.verdict(store) is not None or (out / "holdout.json").exists():
        raise SystemExit("the cup5 holdout is judged once: a verdict exists")
    dv = json.loads((out / "dev.json").read_text())
    if not (dv.get("check1_pass") and dv.get("tail_pass") and dv.get("leakage_pass")):
        raise SystemExit("dev did not pass check 1, the tail and leakage: no holdout")
    run = "cup5-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    ho.claim(store, run, cup5.COMPONENT, _git_sha(), str(g["opening"]))
    hold = [int(y) for y in g["holdout_seasons"]]
    seasons = tuple(range(int(g["terms_from"]), max(hold) + 1))
    lag = c2_live.scoring_config().result_available_after_hours
    d, counts = gather(seasons, workers)
    pred, years = score(d, hold, lag)
    w = {c: float(v) for c, v in dv["serve"]["w"].items()}
    res = {"window": "holdout", "run": run, "counts": counts, "years": years, "w": w,
           **verdict(pred, w, g, counts)}  # fmt: skip
    res["gate"] = cup5.digest()
    res["git_commit"] = _git_sha()
    out.mkdir(parents=True, exist_ok=True)
    pred.write_parquet(out / "predictions_holdout.parquet")  # local only, not in git
    body = json.dumps(res, indent=1, default=str) + "\n"
    (out / "holdout.json").write_text(body)
    store.put(cup5.VERDICT_KEY, body.encode())
    (out / "holdout.md").write_text("\n".join(show_holdout(res)) + "\n")
    for line in show_holdout(res):
        print(line)
    return res


def show_holdout(res: dict[str, Any]) -> list[str]:
    v = res["blend_v_rates"]
    out = [
        f"# D162 holdout ({res['run']}): {res['n']} ties, the dev w fixed",
        f"blend minus class rates: 1X2 log loss {v['1X2:log_loss']['mean']:+.4f} "
        f"[{v['1X2:log_loss']['lo']:+.4f}, {v['1X2:log_loss']['hi']:+.4f}] "
        f"({v['1X2:log_loss']['rel']:+.2%}); RPS {v['1X2:rps']['mean']:+.4f} "
        f"[{v['1X2:rps']['lo']:+.4f}, {v['1X2:rps']['hi']:+.4f}] ({v['1X2:rps']['rel']:+.2%})",
    ]
    for c, x in res["per_cup_v_rates"].items():
        out.append(f"cup {c}: n {x['n']}, log loss {x['1X2:log_loss']['rel']:+.2%}")
    for c, x in res["per_class_v_rates"].items():
        out.append(f"class {c}: n {x['n']}, log loss {x['1X2:log_loss']['rel']:+.2%}")
    for o, x in res["calibration"].items():
        out.append(f"ECE {o} {x['ece']:.4f} (limit {x['limit']:.4f})")
    for k, ok in res["checks"].items():
        out.append(f"{'pass' if ok else 'FAIL'}: {k}")
    out.append(f"labels {res['labels']}; {'PASS' if res['passed'] else 'FAIL'}")
    return out


def relabel(store: Any, out: Path = OUT) -> dict[str, str]:
    """D163: write the per-cup labels once, from the stored verdict; the verdict is unchanged."""
    if cup5.labels(store) is not None or (out / "labels_d163.json").exists():
        raise SystemExit("D163's labels are recorded once: they exist")
    vd = cup5.verdict(store)
    if vd is None:
        raise SystemExit("no cup5 holdout verdict to label from")
    got = cup5.cup_labels(vd, float(cup5.gate()["holdout"]["max_segment_rel_worse"]))
    body = json.dumps({"decision": "D163", "from_run": vd.get("run"), "min_ties": cup5.MIN_TIES,
                       "labels": got,
                       "n": {k: int(v["n"]) for k, v in vd["per_cup_v_rates"].items()},
                       "written_at": datetime.now(UTC).isoformat()}, indent=2)  # fmt: skip
    store.put(cup5.LABELS_KEY, body.encode())
    out.mkdir(parents=True, exist_ok=True)
    (out / "labels_d163.json").write_text(body + "\n")
    print(body)
    return got


def main(argv: Iterable[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m adatta.eval.cup5")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("counts", help="ties outside the bundles per window; no score read")
    dv = sub.add_parser("dev", help="the dev run (once): reports/cup5/dev.json")
    dv.add_argument("--workers", type=int, default=WORKERS)
    sub.add_parser("record", help="the provisional row, from reports/cup5/dev.json")
    hv = sub.add_parser("holdout", help="the holdout, judged once (opening cups_outside)")
    hv.add_argument("--workers", type=int, default=WORKERS)
    sub.add_parser("relabel", help="D163: per-cup labels from the stored verdict (once)")
    args = ap.parse_args(None if argv is None else list(argv))
    g = cup5.gate()
    if args.cmd == "counts":
        for k in ("dev_seasons", "holdout_seasons"):
            print(k, outside_count([int(y) for y in g[k]]))
        return
    if args.cmd in ("dev", "holdout") and datetime.now(UTC).weekday() == 0:
        raise SystemExit("not on a Monday (the weekly refits run then)")
    if args.cmd == "dev":
        if (OUT / "dev.json").exists():
            raise SystemExit(f"{OUT / 'dev.json'} exists: the dev run is read once")
        dev(workers=args.workers)
        return
    from adatta.db.session import get_session
    from adatta.eval.baseline import _git_sha

    if args.cmd == "record":
        res = json.loads((OUT / "dev.json").read_text())
        if not (res.get("check1_pass") and res.get("tail_pass") and res.get("leakage_pass")):
            raise SystemExit("check 1, the tail or leakage failed: nothing recorded")
        with get_session() as s:
            row = record(s, res, _git_sha())
            s.commit()
        print(f"recorded cup5 blend row {row.model_run_id}")
        return
    from adatta.model import backtest as bt

    if args.cmd == "relabel":
        relabel(bt._store("data/cache"))
        return
    with get_session() as s:
        if cup5.provisional(s) is None:
            raise SystemExit("record the dev weights first")
        s.rollback()
    holdout(bt._store("data/cache"), workers=args.workers)


if __name__ == "__main__":
    main()
