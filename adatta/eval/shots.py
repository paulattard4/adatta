"""P3-e2 evaluation (docs/PHASE3_TASKS.md P3-e2, D99): player shots on target allocated from
the team's shots on target, the baselines, metrics and the pass rule.

The team's mean is T = E[N] r: N its goals under P (P3-e's distributions) and r the
league's shots on target per goal over the 730 days final by kickoff - 24 h. Player i's
count is Poisson(s_i T) with shares s_i = w_i / sum_j w_j over the team's population, so
sum_i s_i T = T exactly (check 5). Models (weights as P3-e):
  M2      w = e * q (P3-d0's shots-on-target rate as a starter or substitute)
  B_line  w = e * r0 (line x league rate)
  B_R1    w = e * r1 (own rate shrunk to r0, c = 10)
  B0      no allocation: Poisson(e * q), with no team or opponent context
Dev only: seasons after 2023 are never in the table.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from adatta.eval import scorers as es

Arr = NDArray[np.float64]
STAT = "shots_on"
MODELS = ("M2", "B0", "B_line", "B_R1")
HORIZONS = es.HORIZONS
KEY = es.KEY


def weights(t: pl.DataFrame, horizon: str) -> dict[str, pl.Expr]:
    w = es.weights(t, STAT, horizon)
    return {"M2": w["M"], "B_line": w["B_line"], "B_R1": w["B_R1"]}


def team_mean(rows: pl.DataFrame) -> Arr:
    """T per row: P's expected team goals times r_sot."""
    pmf = es.pmf_matrix(rows["pmf"].to_list())
    en = (pmf * np.arange(pmf.shape[1])[None, :]).sum(axis=1)
    return np.asarray(en * rows["r_sot"].to_numpy(), dtype=np.float64)


def score_rows(rows: pl.DataFrame, mean: Arr, model: str, horizon: str) -> pl.DataFrame:
    y = rows[f"y_{STAT}"].to_numpy().astype(np.int64)
    cats = es.poisson_cats(mean)
    p1 = np.clip(1.0 - cats[:, 0], es.P_FLOOR, 1.0 - es.P_FLOOR)
    hit = y >= 1
    pc = np.clip(cats[np.arange(len(y)), np.minimum(y, es.CATS - 1)], es.P_FLOOR, 1.0)
    return rows.select(
        "match_id", "team_id", "player_id", "league_ref", "season", "line", "started", "u18",
    ).with_columns(
        model=pl.lit(model), stat=pl.lit(STAT), horizon=pl.lit(horizon), y=pl.Series(y),
        p1=pl.Series(p1), p2=pl.Series(cats[:, 2] + cats[:, 3]), mean=pl.Series(mean),
        log_loss=pl.Series(-np.where(hit, np.log(p1), np.log(1.0 - p1))),
        count_log_loss=pl.Series(-np.log(pc)), zero_w=pl.Series(mean <= 0),
    )  # fmt: skip


def unallocatable(table: pl.DataFrame, horizon: str) -> pl.DataFrame:
    w = weights(table, horizon)["M2"].fill_null(0.0)
    tot = es.population(table, horizon).with_columns(w=w).group_by(KEY).agg(pl.col("w").sum())
    return tot.filter(pl.col("w") <= 0).select(KEY)


def score(table: pl.DataFrame, pmfs: pl.DataFrame, horizon: str) -> pl.DataFrame:
    """Every model at one horizon. `pmfs`: (match_id, team_id, pmf)."""
    pop = es.population(table, horizon).join(pmfs, on=KEY, how="inner")
    pop = pop.filter(pl.col("r_sot").is_not_null())
    pop = pop.join(unallocatable(pop, horizon), on=KEY, how="anti")
    w = weights(pop, horizon)
    full = pop.with_columns(**{f"_w_{m}": x.fill_null(0.0) for m, x in w.items()})
    tot = full.group_by(KEY).agg(*[pl.col(f"_w_{m}").sum().alias(f"_tot_{m}") for m in w])
    rows = full.join(tot, on=KEY, how="left").filter(pl.col(f"y_{STAT}").is_not_null())
    t = team_mean(rows)
    out = []
    for m in MODELS:
        if m == "B0":
            mean = rows["_w_M2"].to_numpy()
        else:
            tw = rows[f"_tot_{m}"].to_numpy()
            share = np.where(tw > 0, rows[f"_w_{m}"].to_numpy() / np.where(tw > 0, tw, 1.0), 0.0)
            mean = share * t
        out.append(score_rows(rows, np.asarray(mean, dtype=np.float64), m, horizon))
    return pl.concat(out)


def consistency(table: pl.DataFrame, pmfs: pl.DataFrame) -> float:
    """Check 5 at lineups-known: per team-match, M2's summed player means against T; the
    largest absolute gap (every squad row, scored or not, takes its share)."""
    pop = es.population(table, "lk").join(pmfs, on=KEY, how="inner")
    pop = pop.filter(pl.col("r_sot").is_not_null())
    pop = pop.join(unallocatable(pop, "lk"), on=KEY, how="anti")
    if pop.is_empty():
        return 0.0
    w = weights(pop, "lk")["M2"].fill_null(0.0)
    r = pop.with_columns(w=w).with_columns(share=pl.col("w") / pl.col("w").sum().over(KEY))
    t = team_mean(r)
    g = r.select(KEY).with_columns(m=pl.Series(r["share"].to_numpy() * t), t=pl.Series(t))
    g = g.group_by(KEY).agg(pl.col("m").sum(), pl.col("t").first())
    return float(np.max(np.abs((g["m"] - g["t"]).to_numpy()), initial=0.0))


@dataclass
class Verdict:
    passed: bool
    checks: list[dict[str, Any]]


def verdict(scored: pl.DataFrame, gap: float, leakage_ok: bool, d85: bool = False) -> Verdict:
    """D99's checks 1-6 at lineups-known. With `d85` (the live verdict, amended 2026-12-04,
    owner: "Apply D85"), check 4 is D85's `calibration_check` of P(1 or more) against B_R1;
    E/O and the ECE are then reported ("r ...") and decide nothing."""
    s = scored.filter(pl.col("horizon") == "lk")
    cs: list[dict[str, Any]] = []
    for i, base in ((1, "B0"), (2, "B_line")):
        r = es.paired(s, "M2", base).row(0, named=True)
        cs.append({"check": f"{i} M2 vs {base}, P(1 or more) log loss", "value": r["rel"],
                   "lo": r["lo"] / r["base"], "hi": r["hi"] / r["base"],
                   "pass": r["hi"] < 0})  # fmt: skip
    r = es.paired(s, "M2", "B_R1").row(0, named=True)
    cs.append({"check": "3 M2 vs B_R1 (at most +1.0%)", "value": r["rel"],
               "lo": r["lo"] / r["base"], "hi": r["hi"] / r["base"],
               "pass": r["rel"] <= es.SEGMENT_MAX})  # fmt: skip
    for lg in es.paired(s, "M2", "B_R1", by="league_ref").iter_rows(named=True):
        cs.append({"check": f"3 league {lg['league_ref']} vs B_R1 (at most +1.0%)",
                   "value": lg["rel"], "pass": lg["rel"] <= es.SEGMENT_MAX})  # fmt: skip
    m = s.filter(pl.col("model") == "M2")
    tag = "r" if d85 else "4"
    if d85:
        c = calibration(s)
        cs.append({"check": "4 calibration (D85) vs B_R1: slope", "value": c.slope,
                   "lo": c.slope_lo, "hi": c.slope_hi, "pass": c.spread_ok and c.level_ok,
                   "bias": c.bias, "slope_b_r1": c.slope_comparator})  # fmt: skip
    e = float(es.eo(m)["eo"][0])
    cs.append({"check": f"{tag} E/O", "value": e,
               "pass": d85 or es.EO_BAND[0] <= e <= es.EO_BAND[1]})  # fmt: skip
    ec = float(es.ece(m)["ece"][0])
    cs.append({"check": f"{tag} ECE of P(1 or more)", "value": ec,
               "pass": d85 or ec <= es.ECE_MAX})  # fmt: skip
    worst = es.ece(m, ["league_ref"]).sort("ece", descending=True).row(0, named=True)
    ok = d85 or worst["ece"] <= es.ECE_LEAGUE_MAX
    cs.append({"check": f"{tag} worst league ECE ({worst['league_ref']})",
               "value": worst["ece"], "pass": ok})  # fmt: skip
    cs.append({"check": "5 consistency, largest gap", "value": gap,
               "pass": gap <= es.CONSISTENCY_TOL})  # fmt: skip
    cs.append({"check": "6 leakage", "value": float(leakage_ok), "pass": leakage_ok})
    return Verdict(all(c["pass"] for c in cs), cs)


def calibration(s: pl.DataFrame) -> Any:
    """D85's check of M2's P(1 or more) against B_R1's on the same rows (lineups-known)."""
    from adatta.eval import calibration as cal

    keys = ["match_id", "team_id", "player_id"]
    w = s.filter(pl.col("model").is_in(["M2", "B_R1"])).pivot(
        on="model", index=keys, values="p1"
    ).drop_nulls().join(s.filter(pl.col("model") == "M2").select(*keys, "y"), on=keys)  # fmt: skip
    y = (w["y"].to_numpy() >= 1).astype(np.float64)
    return cal.calibration_check(w["M2"].to_numpy(), w["B_R1"].to_numpy(), y)


def live_passed(v: Verdict) -> bool:
    """D99's live rule: checks 1-4 (consistency and leakage are reported with them)."""
    return all(c["pass"] for c in v.checks if c["check"][0] in "1234")


def markdown(scored: pl.DataFrame, v: Verdict, meta: dict[str, Any]) -> str:
    f = es._f
    lines = [f"# P3-e2 shots on target — dev, player table {meta.get('table', '?')}", "",
             f"**Verdict: {'pass' if v.passed else 'fail'}**", "",
             "| check | value | 95% interval | pass |", "|---|---|---|---|"]  # fmt: skip
    for c in v.checks:
        pct = "log loss" in c["check"] or "B_R1" in c["check"]
        iv = f"[{f(c['lo'], True)}, {f(c['hi'], True)}]" if "lo" in c else ""
        lines.append(f"| {c['check']} | {f(c['value'], pct)} | {iv} | "
                     f"{'yes' if c['pass'] else 'NO'} |")  # fmt: skip
    for h in HORIZONS:
        s = scored.filter(pl.col("horizon") == h)
        if s.is_empty():
            continue
        m = s.filter(pl.col("model") == "M2")
        lines += ["", f"## at {h} (relative P(1 or more) log loss; negative = M2 better)", "",
                  f"Rows {m.height}, realised {int(m['y'].sum())}, under-18 rows "
                  f"{int(m['u18'].sum())}.", "",
                  "| comparison | n | P(>=1) | 95% interval | count log loss |",
                  "|---|---|---|---|---|"]  # fmt: skip
        for b in ("B0", "B_line", "B_R1"):
            r = es.paired(s, "M2", b).row(0, named=True)
            rc = es.paired(s, "M2", b, col="count_log_loss").row(0, named=True)
            lines.append(f"| M2 vs {b} | {r['n']} | {f(r['rel'], True)} | "
                         f"[{f(r['lo'] / r['base'], True)}, {f(r['hi'] / r['base'], True)}] | "
                         f"{f(rc['rel'], True)} |")  # fmt: skip
        ren = s.with_columns(model=pl.col("model").replace({"M2": "M"}))
        for by in ("league_ref", "line", "season", "started"):
            lines += [""] + es._rel_table(ren, by)
        dec = m.with_columns(dec=(pl.col("p1").rank("ordinal") * 10 / pl.len()).floor()
                             .clip(0, 9).cast(pl.Int32))  # fmt: skip
        t = dec.group_by("dec").agg(
            pl.col("p1").mean().alias("pred"), (pl.col("y") >= 1).mean().alias("obs"),
            pl.col("p2").mean().alias("pred2"), (pl.col("y") >= 2).mean().alias("obs2"),
        ).sort("dec")  # fmt: skip
        lines += ["", "| P(>=1) decile | mean P(>=1) | observed | mean P(2+) | observed 2+ |",
                  "|---|---|---|---|---|"]  # fmt: skip
        for r in t.iter_rows(named=True):
            lines.append(f"| {r['dec'] + 1} | {r['pred']:.4f} | {r['obs']:.4f} | "
                         f"{r['pred2']:.4f} | {r['obs2']:.4f} |")  # fmt: skip
    lines += ["", f"Leakage: {meta.get('leakage_changed', '?')} of "
                  f"{meta.get('leakage_sampled', '?')} sampled rows changed."]  # fmt: skip
    for k in ("coverage", "pmf_matches", "unallocatable"):
        if k in meta:
            lines.append(f"{k}: {meta[k]}")
    return "\n".join(lines)
