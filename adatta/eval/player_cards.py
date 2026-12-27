"""P3b-9 evaluation (docs/PHASE3B_TASKS.md P3b-9, D100): player cards allocated from the
team's card count, the baselines, metrics and the pass rule.

Team T's card count N (yellow plus red, as P3b-3 models it) has C2's distribution, from the
cards dev rerun (`model.cards_dep`). Each card goes to player i with share s_i, so
    P(X_i = x) = sum_k pmf_T(k) Binom(x; k, s_i),   sum_i E[X_i] = E[N]   (check 5).
Models (weights w_i, s_i = w_i / sum_j w_j over the team's population, as P3-e):
  M3      w = e * q (P3-d0's yellow-card rate as a starter or substitute)
  B_line  w = e * r0;  B_R1  w = e * r1 (c = 50)
  B0      Poisson(e * q), with no team or referee context
The outcome is "carded": a yellow or red card in the provider's player statistics (D100
choice 1 (a)). Check 4 is D85's calibration check against B_R1 (amended 2026-12-04, before
any build); E/O and ECE are reported. Dev only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from adatta.eval import scorers as es

STAT = "yellow"
MODELS = ("M3", "B0", "B_line", "B_R1")
KEY = es.KEY


def weights(t: pl.DataFrame, horizon: str) -> dict[str, pl.Expr]:
    w = es.weights(t, STAT, horizon)
    return {"M3": w["M"], "B_line": w["B_line"], "B_R1": w["B_R1"]}


def unallocatable(table: pl.DataFrame, horizon: str) -> pl.DataFrame:
    w = weights(table, horizon)["M3"].fill_null(0.0)
    tot = es.population(table, horizon).with_columns(w=w).group_by(KEY).agg(pl.col("w").sum())
    return tot.filter(pl.col("w") <= 0).select(KEY)


def _rows(rows: pl.DataFrame, cats: np.ndarray, mean: np.ndarray, model: str,
          horizon: str) -> pl.DataFrame:  # fmt: skip
    y = rows["y_card"].to_numpy().astype(np.int64)
    p1 = np.clip(1.0 - cats[:, 0], es.P_FLOOR, 1.0 - es.P_FLOOR)
    pc = np.clip(cats[np.arange(len(y)), np.minimum(y, es.CATS - 1)], es.P_FLOOR, 1.0)
    return rows.select("match_id", "team_id", "player_id", "league_ref", "season", "line",
                       "started", "u18").with_columns(
        model=pl.lit(model), horizon=pl.lit(horizon), y=pl.Series(y), p1=pl.Series(p1),
        mean=pl.Series(mean), log_loss=pl.Series(-np.where(y >= 1, np.log(p1), np.log(1 - p1))),
        count_log_loss=pl.Series(-np.log(pc)),
    )  # fmt: skip


def score(table: pl.DataFrame, pmfs: pl.DataFrame, horizon: str) -> pl.DataFrame:
    """Every model at one horizon. `pmfs`: (match_id, team_id, pmf) at that horizon."""
    pop = es.population(table, horizon).join(pmfs, on=KEY, how="inner")
    pop = pop.join(unallocatable(pop, horizon), on=KEY, how="anti")
    w = weights(pop, horizon)
    full = pop.with_columns(**{f"_w_{m}": x.fill_null(0.0) for m, x in w.items()})
    tot = full.group_by(KEY).agg(*[pl.col(f"_w_{m}").sum().alias(f"_tot_{m}") for m in w])
    rows = full.join(tot, on=KEY, how="left").filter(pl.col("y_card").is_not_null())
    pmf = es.pmf_matrix(rows["pmf"].to_list())
    en = (pmf * np.arange(pmf.shape[1])[None, :]).sum(axis=1)
    out = []
    for m in MODELS:
        if m == "B0":
            mu = rows["_w_M3"].to_numpy()
            out.append(_rows(rows, es.poisson_cats(mu), mu, m, horizon))
            continue
        tw = rows[f"_tot_{m}"].to_numpy()
        s = np.where(tw > 0, rows[f"_w_{m}"].to_numpy() / np.where(tw > 0, tw, 1.0), 0.0)
        out.append(_rows(rows, es.thinned(pmf, s), s * en, m, horizon))
    return pl.concat(out)


def consistency(table: pl.DataFrame, pmfs: pl.DataFrame) -> float:
    """Check 5: per team-match, M3's summed player means against E[N]; the largest gap."""
    pop = es.population(table, "lk").join(pmfs, on=KEY, how="inner")
    pop = pop.join(unallocatable(pop, "lk"), on=KEY, how="anti")
    if pop.is_empty():
        return 0.0
    r = pop.with_columns(w=weights(pop, "lk")["M3"].fill_null(0.0)).with_columns(
        share=pl.col("w") / pl.col("w").sum().over(KEY))  # fmt: skip
    pmf = es.pmf_matrix(r["pmf"].to_list())
    en = (pmf * np.arange(pmf.shape[1])[None, :]).sum(axis=1)
    g = r.select(KEY).with_columns(m=pl.Series(r["share"].to_numpy() * en), en=pl.Series(en))
    g = g.group_by(KEY).agg(pl.col("m").sum(), pl.col("en").first())
    return float(np.max(np.abs((g["m"] - g["en"]).to_numpy()), initial=0.0))


def calibration(s: pl.DataFrame) -> Any:
    from adatta.eval import calibration as cal

    keys = ["match_id", "team_id", "player_id"]
    w = s.filter(pl.col("model").is_in(["M3", "B_R1"])).pivot(
        on="model", index=keys, values="p1"
    ).drop_nulls().join(s.filter(pl.col("model") == "M3").select(*keys, "y"), on=keys)  # fmt: skip
    y = (w["y"].to_numpy() >= 1).astype(np.float64)
    return cal.calibration_check(w["M3"].to_numpy(), w["B_R1"].to_numpy(), y)


@dataclass
class Verdict:
    passed: bool
    checks: list[dict[str, Any]]
    dropped_leagues: list[str] = field(default_factory=list)  # D164, judged alone


def verdict_alone(scored: pl.DataFrame, gap: float, leakage_ok: bool, z: float) -> Verdict:
    """D164 (owner, 2026-12-27), the live read: a league fails check 3 only when credibly worse
    than B_R1 (over +1.0% on the point estimate and its paired interval at `z` wholly above 0,
    `looks.segment_fails`); a league that fails is judged alone (not served player cards) and
    every other check is judged on the rest."""
    from adatta.eval import looks

    s = scored.filter(pl.col("horizon") == "lk")
    per: list[dict[str, Any]] = []
    dropped: list[str] = []
    for lg in es.paired(s, "M3", "B_R1", by="league_ref", z=z).iter_rows(named=True):
        lo, hi = lg["lo"] / lg["base"], lg["hi"] / lg["base"]
        fails = looks.segment_fails(lg["rel"], lo, es.SEGMENT_MAX)
        per.append({"check": f"3 league {lg['league_ref']} vs B_R1 (credibly over +1.0%)",
                    "value": lg["rel"], "lo": lo, "hi": hi, "pass": not fails})  # fmt: skip
        dropped += [str(lg["league_ref"])] if fails else []
    rest = scored.filter(~pl.col("league_ref").cast(pl.Utf8).is_in(dropped))
    if rest.filter(pl.col("horizon") == "lk").height == 0:
        return Verdict(False, per, dropped)
    v = verdict(rest, gap, leakage_ok, z=z)
    others = [c for c in v.checks if not str(c["check"]).startswith("3 league ")]
    return Verdict(all(c["pass"] for c in others), others + per, dropped)


def verdict(scored: pl.DataFrame, gap: float, leakage_ok: bool, z: float = 1.96) -> Verdict:
    """D100's checks 1-6 at lineups-known; check 4 is D85's ("r ...": reported only). `z`
    sets checks 1-3's paired interval (the live window's 97.5%, D100 / D70)."""
    s = scored.filter(pl.col("horizon") == "lk")
    cs: list[dict[str, Any]] = []
    for i, base in ((1, "B0"), (2, "B_line")):
        r = es.paired(s, "M3", base, z=z).row(0, named=True)
        cs.append({"check": f"{i} M3 vs {base}, P(carded) log loss", "value": r["rel"],
                   "lo": r["lo"] / r["base"], "hi": r["hi"] / r["base"],
                   "pass": r["hi"] < 0})  # fmt: skip
    r = es.paired(s, "M3", "B_R1", z=z).row(0, named=True)
    cs.append({"check": "3 M3 vs B_R1 (at most +1.0%)", "value": r["rel"],
               "lo": r["lo"] / r["base"], "hi": r["hi"] / r["base"],
               "pass": r["rel"] <= es.SEGMENT_MAX})  # fmt: skip
    for lg in es.paired(s, "M3", "B_R1", by="league_ref").iter_rows(named=True):
        cs.append({"check": f"3 league {lg['league_ref']} vs B_R1 (at most +1.0%)",
                   "value": lg["rel"], "pass": lg["rel"] <= es.SEGMENT_MAX})  # fmt: skip
    c = calibration(s)
    cs.append({"check": "4 calibration (D85) vs B_R1: slope", "value": c.slope,
               "lo": c.slope_lo, "hi": c.slope_hi, "pass": c.spread_ok and c.level_ok,
               "bias": c.bias, "slope_b_r1": c.slope_comparator})  # fmt: skip
    m = s.filter(pl.col("model") == "M3")
    cs.append({"check": "r E/O", "value": float(es.eo(m)["eo"][0]), "pass": True})
    cs.append({"check": "r ECE of P(carded)", "value": float(es.ece(m)["ece"][0]), "pass": True})
    cs.append({"check": "5 consistency, largest gap", "value": gap,
               "pass": gap <= es.CONSISTENCY_TOL})  # fmt: skip
    cs.append({"check": "6 leakage", "value": float(leakage_ok), "pass": leakage_ok})
    return Verdict(all(x["pass"] for x in cs), cs)


def markdown(scored: pl.DataFrame, v: Verdict, meta: dict[str, Any]) -> str:
    f = es._f
    lines = [f"# P3b-9 player cards — dev, table {meta.get('table', '?')}", "",
             f"**Verdict: {'pass' if v.passed else 'fail'}**", "",
             "| check | value | 95% interval | pass |", "|---|---|---|---|"]  # fmt: skip
    for c in v.checks:
        pct = "log loss" in c["check"] or "B_R1 (" in c["check"] or "vs B_R1 (" in c["check"]
        iv = f"[{f(c['lo'], pct)}, {f(c['hi'], pct)}]" if "lo" in c else ""
        lines.append(f"| {c['check']} | {f(c['value'], pct)} | {iv} | "
                     f"{'yes' if c['pass'] else 'NO'} |")  # fmt: skip
    for h in es.HORIZONS:
        s = scored.filter(pl.col("horizon") == h)
        if s.is_empty():
            continue
        m = s.filter(pl.col("model") == "M3")
        lines += ["", f"## at {h} (negative = M3 better)", "",
                  f"Rows {m.height}, carded {int((m['y'] >= 1).sum())}.", ""]  # fmt: skip
        for b in ("B0", "B_line", "B_R1"):
            r = es.paired(s, "M3", b).row(0, named=True)
            lo, hi = f(r["lo"] / r["base"], True), f(r["hi"] / r["base"], True)
            lines.append(f"- M3 vs {b}: {f(r['rel'], True)} [{lo}, {hi}]")
        ren = s.with_columns(model=pl.col("model").replace({"M3": "M"}))
        for by in ("league_ref", "line", "started"):
            lines += [""] + es._rel_table(ren, by)
    lines += ["", f"Leakage: {meta.get('leakage_changed', '?')} of "
                  f"{meta.get('leakage_sampled', '?')} sampled rows changed."]  # fmt: skip
    return "\n".join(lines)
