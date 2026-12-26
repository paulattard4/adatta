"""D159's dev fit and its holdout judge (docs/BEYOND_LEAGUES_PLAN.md "Part 6 drafted and
approved"; `config/women_blend_gate.yml`; register O55), and D160's for men's youth
internationals (`--line youth`, `config/youth_blend_gate.yml`, O56): the same code, its own
gate, refits, records and holdout.

    python -m adatta.eval.women_blend [--line youth] dev           # once, locally: the weights
    python -m adatta.eval.women_blend [--line youth] claim --run R --commit SHA  # the holdout
    python -m adatta.eval.women_blend [--line youth] holdout --run R  # once, after its refits

D160's dev refits are not stored before its own run: `--line youth dev` reads them from
`youth_blend.yml`'s dev job (`adatta.model.national_youth refits`), never refits.

dev reads D118's 55 stored dev refits (nothing is refitted), fits w per class, runs checks 1
and 2 and records the weights for serving. The holdout's refits are D118's v2 walk-forward
(`adatta.model.national_women refits --holdout R`, workflow women_blend.yml); the judge
reads them, never refits, and is read once. One backtest-type run at a time, never on a
Monday. The repo is public: logs and reports carry metrics only.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from adatta.adapters.storage import RawStore, make_store, try_get
from adatta.config import get_settings
from adatta.eval.harness import HoldoutKey, HoldoutLocked
from adatta.model import continental as ct
from adatta.model import national as nt
from adatta.model import women_blend as wb
from adatta.sim import national_serve as ns

Arr = np.ndarray[Any, np.dtype[np.float64]]
REPORTS = Path("reports/women_blend")  # the women's line (D159); a line's own: reports()
DEV_KEY = f"{wb.PREFIX}/dev.json"
HOLDOUT_KEY = f"{wb.PREFIX}/holdout.json"


def reports(line: wb.Line = wb.WOMEN) -> Path:
    return Path("reports") / line.component


def dev_key(line: wb.Line = wb.WOMEN) -> str:
    return f"{line.component}/dev.json"


def holdout_key(line: wb.Line = wb.WOMEN) -> str:
    return f"{line.component}/holdout.json"


OUTCOMES = ("home", "draw", "away")
# per match, under M and under B_c: the observed score's probability, 1X2, Over/Under 2.5,
# BTTS, a margin of 4 or more, and the matrix's sum
PARTS = ("obs", "home", "draw", "away", "over", "under", "btts_yes", "btts_no", "big", "sum")


def gate_hash(line: wb.Line = wb.WOMEN) -> str:
    return hashlib.sha256((wb.ROOT / line.gate).read_bytes()).hexdigest()


def summary(m: Arr, hg: int, ag: int, line: wb.Line = wb.WOMEN) -> dict[str, float]:
    g = m.shape[-1] - 1
    i, j = np.indices(m.shape)
    big = int(gate(line)["holdout"]["checks"]["margin"])
    return {
        "obs": float(m[min(hg, g), min(ag, g)]),
        "home": float(m[i > j].sum()), "draw": float(np.trace(m)), "away": float(m[i < j].sum()),
        "over": float(m[i + j >= 3].sum()), "under": float(m[i + j <= 2].sum()),
        "btts_yes": float(m[1:, 1:].sum()), "btts_no": float(m[0, :].sum() + m[1:, 0].sum()),
        "big": float(m[np.abs(i - j) >= big].sum()), "sum": float(m.sum()),
    }  # fmt: skip


def gate(line: wb.Line = wb.WOMEN) -> dict[str, Any]:
    return wb.gate(line=line)


def collect(store: RawStore, tg: pl.DataFrame, window: nt.Window, line: wb.Line = wb.WOMEN
            ) -> pl.DataFrame:  # fmt: skip
    """Every target of the window from its week's stored v2 refit: M and B_c's summaries, the
    class and the leakage facts. A refit missing from the store stops it (never refitted)."""
    out = []
    for t in nt.refit_times(tg, *window):
        key = line.mod().refit_key(t)
        raw, rawd = try_get(store, key), try_get(store, key + ".json")
        if raw is None or rawd is None:
            raise SystemExit(f"refit {t:%Y-%m-%d} is not stored ({key}); nothing is refitted here")
        z = np.load(io.BytesIO(raw))
        post = {k: np.asarray(z[k]) for k in z.files}
        diag = json.loads(rawd)
        months = int(diag["n_months"])
        train = nt.training(tg, t)
        bs = wb.base(train, line=line)
        seen = wb.side_counts(train)
        end: datetime | None = train["kickoff"].max()  # type: ignore[assignment]
        tgt = tg.filter((pl.col("monday") == t) & nt.in_window(window))
        for r in tgt.iter_rows(named=True):
            m = ns.matrix_draws(post, r, t, months).mean(axis=0)
            nh, na = seen.get(int(r["home"]), 0), seen.get(int(r["away"]), 0)
            cls = wb.class_of(nh, na, line)
            sm = summary(m, r["hg"], r["ag"], line)
            sb = summary(bs[cls], r["hg"], r["ag"], line)
            out.append({
                "match_id": r["match_id"], "kickoff": r["kickoff"], "monday": r["monday"],
                "refit": t, "type": r["type"], "conf_home": r["conf_home"],
                "conf_away": r["conf_away"], "hg": r["hg"], "ag": r["ag"], "cls": cls,
                "n_home": nh, "n_away": na,
                "band_home": r.get("band_home", ""), "band_away": r.get("band_away", ""),
                "leak_ok": bool(end is not None and end + nt.LAG <= t <= r["kickoff"]),
                **{f"m_{k}": v for k, v in sm.items()}, **{f"b_{k}": v for k, v in sb.items()},
            })  # fmt: skip
    return pl.DataFrame(out).sort("kickoff", "match_id")


def blended(rows: pl.DataFrame, w: dict[str, float]) -> pl.DataFrame:
    """P's summaries: every part is linear in the matrix, so P's is w x M's + (1 - w) x B's."""
    wc = rows["cls"].replace_strict(w, return_dtype=pl.Float64)
    return rows.with_columns(**{f"p_{k}": wc * pl.col(f"m_{k}") + (1 - wc) * pl.col(f"b_{k}")
                                for k in PARTS}, w=wc)  # fmt: skip


def one_x_two(rows: pl.DataFrame, who: str) -> Arr:
    return rows.select(*[f"{who}_{o}" for o in OUTCOMES]).to_numpy()


def coherence(rows: pl.DataFrame) -> dict[str, float]:
    """Check 1, on every match: each matrix sums to 1, and so do P's 1X2, Over/Under 2.5 and
    BTTS (each side of a market summed apart from the other)."""
    worst = {
        "matrix": max(float((rows[f"{x}_sum"] - 1).abs().max()) for x in ("m", "b")),  # type: ignore[arg-type]
        "1X2": float((rows["p_home"] + rows["p_draw"] + rows["p_away"] - 1).abs().max()),  # type: ignore[arg-type]
        "OU 2.5": float((rows["p_over"] + rows["p_under"] - 1).abs().max()),  # type: ignore[arg-type]
        "BTTS": float((rows["p_btts_yes"] + rows["p_btts_no"] - 1).abs().max()),  # type: ignore[arg-type]
    }
    return worst


def _b_elo(tg: pl.DataFrame, rows: pl.DataFrame) -> Arr:
    elo = nt.elo_at(tg, [(r["match_id"], r["monday"]) for r in tg.iter_rows(named=True)])
    return nt.elo_probs(tg, rows, elo)


def _show(v: dict[str, float]) -> str:
    if "mean" not in v:
        return f"n {v['n']}"
    return f"n {v['n']} {v['mean']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] ({v['rel']:+.2%})"


def _scores(p: Arr, q: Arr, y: Any) -> dict[str, dict[str, float]]:
    return {"log loss": ct.paired(ct.log_loss(p, y), ct.log_loss(q, y)),
            "RPS": ct.paired(ct.rps(p, y), ct.rps(q, y))}  # fmt: skip


def margins(rows: pl.DataFrame, who: str, line: wb.Line = wb.WOMEN) -> dict[str, Any]:
    """The share of wins by 4 or more: observed, predicted, and the 90% band of the share."""
    p = rows[f"{who}_big"].to_numpy()
    obs = (np.abs(rows["hg"].to_numpy() - rows["ag"].to_numpy())
           >= int(gate(line)["holdout"]["checks"]["margin"]))  # fmt: skip
    n = max(len(p), 1)
    sd = float(np.sqrt((p * (1 - p)).sum()) / n)
    z = float(gate(line)["holdout"]["checks"]["band_z"])
    mean = float(p.mean()) if len(p) else 0.0
    share = float(obs.mean()) if len(p) else 0.0
    return {"n": len(p), "observed": share, "predicted": mean, "lo": mean - z * sd,
            "hi": mean + z * sd,
            "inside": bool(mean - z * sd <= share <= mean + z * sd)}  # fmt: skip


DECISION = {"women": "D159", "youth": "D160"}
REGISTER = {"women": "O55", "youth": "O56"}
TITLE = {"women": "Women's internationals", "youth": "Men's youth internationals"}
BANDS = ("u17", "u20", "u23")


def _bands(out: pl.DataFrame, p: Arr, pe: Arr, y: Any) -> dict[str, dict[str, Any]]:
    """Per age band (both sides in it), the blend minus B_elo on 1X2 log loss: reported for a
    line with bands (youth), empty otherwise."""
    if "band_home" not in out.columns or not (out["band_home"] != "").any():
        return {}
    ll, lle = ct.log_loss(p, y), ct.log_loss(pe, y)
    res: dict[str, dict[str, Any]] = {}
    for b in BANDS:
        s = ((out["band_home"] == b) & (out["band_away"] == b)).to_numpy()
        if s.sum() > 1:
            res[b] = ct.paired(ll[s], lle[s])
    return res


# ------------------------------------------------------------------------------------ dev


def dev(session: Any, store: RawStore, now: datetime, line: wb.Line = wb.WOMEN
        ) -> tuple[str, dict[str, Any]]:  # fmt: skip
    """The weights from the stored dev refits, checks 1 and 2, the reported comparisons."""
    mod = line.mod()
    tg = mod.targets(session, store)
    session.rollback()
    rows = collect(store, tg, mod.DEV, line)
    fit = wb.weights(rows["m_obs"].to_numpy(), rows["b_obs"].to_numpy(),
                     rows["cls"].to_numpy(), line=line)  # fmt: skip
    cks = gate(line)["dev"]["checks"]
    out = blended(rows, fit["w"])
    # check 2: per class from min_class dev matches, the blend's score log loss vs B_c's
    per: dict[str, dict[str, Any]] = {}
    zeroed = []
    for c in wb.classes(line):
        own = out.filter(pl.col("cls") == c)
        if own.is_empty():
            per[c] = {"n": 0}
            continue
        llp = float(-np.log(own["p_obs"].to_numpy()).mean())
        llb = float(-np.log(own["b_obs"].to_numpy()).mean())
        checked = own.height >= int(cks["min_class"])
        ok = llp <= llb
        per[c] = {"n": own.height, "blend": llp, "base": llb, "checked": checked, "passed": ok,
                  "w": fit["w"][c], "raw": fit["raw"][c],
                  "margins_blend": margins(own, "p", line),
                  "margins_model": margins(own, "m", line)}  # fmt: skip
        if checked and not ok:
            zeroed.append(c)
    w = {c: (0.0 if c in zeroed else float(fit["w"][c])) for c in wb.classes(line)}
    out = blended(rows, w)
    worst = coherence(out)
    leak = int((~rows["leak_ok"]).sum())
    checks = {
        "1 every blend matrix and market sums to 1":
            max(worst.values()) <= float(cks["coherence_tol"]),
        f"2 per class of {cks['min_class']}+ dev matches, blend score log loss no worse than "
        "B_c (a fail serves the class at w = 0)": not zeroed,
        "leakage: every refit's training ended before it, at or before the match": leak == 0,
    }  # fmt: skip
    y = ct.outcome(out["hg"].to_numpy(), out["ag"].to_numpy())
    pe = _b_elo(tg, out)
    rep = {
        "blend vs B_elo": _scores(one_x_two(out, "p"), pe, y),
        "v2 vs B_elo": _scores(one_x_two(out, "m"), pe, y),
        "blend vs v2": _scores(one_x_two(out, "p"), one_x_two(out, "m"), y),
    }
    data_hash = hashlib.sha256(rows.select("match_id", "hg", "ag").write_csv().encode()).hexdigest()
    bands = _bands(out, one_x_two(out, "p"), pe, y)
    result = {
        "decision": DECISION[line.name], "period": "dev",
        "at": now.isoformat(timespec="seconds"), "line": line.name,
        "gate_hash": gate_hash(line), "data_hash": data_hash, "matches": out.height,
        "refits": len(set(out["refit"].to_list())),
        "weights": {**fit, "w": w}, "zeroed": zeroed, "classes": per, "coherence": worst,
        "checks": checks, "passed": bool(checks[next(iter(checks))]) and leak == 0,
        "reported": rep,
        "margins": {"blend": margins(out, "p", line), "v2": margins(out, "m", line)},
        "bands": bands,
    }  # fmt: skip
    lines = [
        f"# {TITLE[line.name]} served blended: the dev fit ({DECISION[line.name]})", "",
        f"{out.height} dev matches (2023-2024) from {result['refits']} stored v2 refits. "
        "Weights in-sample: a sanity bar, not proof.", "",
        "| class | dev matches | w (raw) | blend score log loss | B_c's | 4+ share observed / "
        "blend / v2 |", "|---|---|---|---|---|---|",
        *[f"| {c} | {v['n']} | " + (
            f"{w[c]:.3f} ({v['raw']:.3f}) | {v['blend']:.4f} | {v['base']:.4f} | "
            f"{v['margins_blend']['observed']:.3f} / {v['margins_blend']['predicted']:.3f} / "
            f"{v['margins_model']['predicted']:.3f} |" if v["n"] else "- | - | - | - |")
          for c, v in per.items()],
        "", f"Pooled w {fit['pooled']:.3f}, shrunk with {fit['shrink_k']:g} matches.",
        "Reported, 1X2 (negative is better): " + "; ".join(
            f"{k}: log loss {_show(v['log loss'])}, RPS {_show(v['RPS'])}" for k, v in rep.items()),
        "Coherence, worst |sum - 1|: " + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()),
        f"Leakage: {leak} of {rows.height} matches fail.",
        *([("By age band, 1X2 log loss, the blend minus B_elo: " + "; ".join(
            f"{b} {_show(v)}" for b, v in bands.items()))] if bands else []),
        "",
        "Checks: " + "; ".join(f"{k}: {'pass' if v else 'FAIL'}" for k, v in checks.items()),
        f"**The dev fit {'PASSES' if result['passed'] else 'FAILS'} check 1"
        + (f"; classes served at w = 0: {', '.join(zeroed)}" if zeroed else "") + ".**",
    ]  # fmt: skip
    return "\n".join(lines) + "\n", result


# -------------------------------------------------------------------------------- holdout


def claim(store: RawStore, run: str, commit: str, line: wb.Line = wb.WOMEN) -> dict[str, Any]:
    """Open the line's holdout for `run`, once, for the blend and v2's refits; only after
    the dev fit passed check 1. No other test of the line can open it after."""
    from adatta.eval import holdout as ho

    raw = try_get(store, dev_key(line))
    if raw is None or not json.loads(raw).get("passed"):
        raise HoldoutLocked(f"{DECISION[line.name]}'s dev fit has not passed: the "
                            f"{line.label} holdout stays closed")  # fmt: skip
    return ho.claim(store, run, line.component, commit, str(gate(line)["holdout"]["opening"]),
                    models=[line.component, line.mod().model_name()])  # fmt: skip


def unlock(store: RawStore, run: str, line: wb.Line = wb.WOMEN) -> HoldoutKey:
    from adatta.eval import holdout as ho

    return ho.unlock(store, run, line.component, str(gate(line)["holdout"]["opening"]))


def judge(tg: pl.DataFrame, rows: pl.DataFrame, w: dict[str, float], now: datetime,
          line: wb.Line = wb.WOMEN) -> tuple[str, dict[str, Any]]:  # fmt: skip
    """H1 to H4 on the holdout, and the labels they give."""
    cks = gate(line)["holdout"]["checks"]
    out = blended(rows, w)
    y = ct.outcome(out["hg"].to_numpy(), out["ag"].to_numpy())
    p, pe = one_x_two(out, "p"), _b_elo(tg, out)
    scores = _scores(p, pe, y)
    ll, lle = ct.log_loss(p, y), ct.log_loss(pe, y)

    def part(sel: pl.Series) -> dict[str, float]:
        s = sel.to_numpy()
        return ct.paired(ll[s], lle[s]) if s.sum() > 1 else {"n": int(s.sum())}

    h, a, comp = out["conf_home"], out["conf_away"], out["type"] != "friendly"
    segs = {**{c: part((h == c) & (a == c)) for c in nt.CONFS},
            "between confederations": part(h != a), "competitive": part(comp),
            "friendlies": part(~comp)}  # fmt: skip
    if line.name == "youth":  # D160: each age band, both sides in it
        for b in BANDS:
            segs[f"band {b}"] = part((out["band_home"] == b) & (out["band_away"] == b))
    checked = [v for v in segs.values() if v["n"] >= int(cks["min_segment"])]
    c = comp.to_numpy()
    cal = ct.calibration(p[c], y[c])
    mg = margins(out, "p", line)
    checks = {
        "H1 beats B_elo on 1X2 log loss and RPS, intervals below 0":
            all(v["hi"] < 0 for v in scores.values()),
        f"H2 no segment of {cks['min_segment']}+ worse than B_elo by > "
        f"{float(cks['segment_max']):.1%}": all(v["rel"] <= float(cks["segment_max"])
                                                for v in checked),
        "H3 competitive 1X2 ECE within its noise floor": all(cal[o]["pass"] for o in OUTCOMES),
        "H4 the observed 4+ share inside the blend's 90% band": mg["inside"],
    }  # fmt: skip
    leak = int((~rows["leak_ok"]).sum())
    passed = all(checks.values()) and leak == 0

    def binary(yes: str, no: str, hit: Any) -> dict[str, float]:
        def ll2(who: str) -> Arr:
            q = np.clip(out[f"{who}_{yes}"].to_numpy(), 1e-15, 1.0)
            r = np.clip(out[f"{who}_{no}"].to_numpy(), 1e-15, 1.0)
            return np.asarray(-np.where(hit, np.log(q), np.log(r)))

        return ct.paired(ll2("p"), ll2("b"))

    hg, ag = out["hg"].to_numpy(), out["ag"].to_numpy()
    goals = {"OU 2.5": binary("over", "under", hg + ag >= 3),
             "BTTS": binary("btts_yes", "btts_no", (hg > 0) & (ag > 0))}  # fmt: skip
    labels = {"1X2": "checked" if passed else "failed"}
    for k, v in goals.items():
        labels[k] = ("checked" if v["hi"] < 0 else "not_checked") if passed else "failed"
    result = {
        "decision": DECISION[line.name], "period": "holdout", "line": line.name,
        "at": now.isoformat(timespec="seconds"), "gate_hash": gate_hash(line),
        "matches": out.height,
        "refits": len(set(out["refit"].to_list())), "w": w, "scores": scores,
        "segments": segs, "calibration": cal, "margins": mg, "goals_vs_base": goals,
        "leakage_failures": leak, "checks": checks, "passed": passed, "labels": labels,
    }  # fmt: skip
    lines = [
        f"# {TITLE[line.name]} served blended: the holdout ({DECISION[line.name]}, "
        f"{REGISTER[line.name]})", "",
        f"{out.height} matches ({int(c.sum())} competitive), {gate(line)['holdout']['from']} "
        f"to {gate(line)['holdout']['to']} (exclusive), from "
        f"{result['refits']} v2 refits; the weights as fixed on dev. The blend minus B_elo, "
        "negative is better:",
        *[f"- {k}: {_show(v)}" for k, v in scores.items()],
        f"- by segment, log loss (checked from {cks['min_segment']}): "
        + "; ".join(f"{k} {_show(v)}" for k, v in segs.items() if v["n"]),
        "- calibration, competitive (ECE / limit): " + ", ".join(
            f"{o} {cal[o]['ece']:.3f}/{cal[o]['limit']:.3f}" for o in OUTCOMES),
        f"- wins by 4 or more: observed {mg['observed']:.3f}, the blend {mg['predicted']:.3f} "
        f"[{mg['lo']:.3f}, {mg['hi']:.3f}]",
        "- goals markets, the blend minus B_c: " + "; ".join(
            f"{k} {_show(v)}" for k, v in goals.items()),
        f"- leakage: {leak} of {rows.height} fail", "",
        "Checks: " + "; ".join(f"{k}: {'pass' if v else 'FAIL'}" for k, v in checks.items()),
        "Labels: " + ", ".join(f"{k} {v}" for k, v in labels.items())
        + "; every other market " + ("not checked" if passed else "failed") + ".",
        f"**The blend {'PASSES' if passed else 'FAILS'} the {line.label} holdout.**",
    ]  # fmt: skip
    return "\n".join(lines) + "\n", result


def verdict(store: RawStore, line: wb.Line = wb.WOMEN) -> dict[str, Any] | None:
    """The holdout verdict once read (serving's labels), else None."""
    raw = try_get(store, holdout_key(line))
    return None if raw is None else json.loads(raw)


# ----------------------------------------------------------------------------------- CLI


def _write(name: str, text: str, result: dict[str, Any], store: RawStore, key: str,
           line: wb.Line = wb.WOMEN) -> None:  # fmt: skip
    body = json.dumps(result, indent=1, default=str).encode()
    store.put(key, body)
    out = reports(line)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_bytes(body)
    (out / f"{name}.md").write_text(text)


def main(argv: list[str] | None = None) -> None:
    from adatta.db.session import get_session
    from adatta.eval.baseline import _git_sha

    ap = argparse.ArgumentParser(prog="adatta.eval.women_blend")
    ap.add_argument("--line", choices=[x.name for x in wb.LINES], default="women")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("dev")
    c = sub.add_parser("claim")
    c.add_argument("--run", required=True)
    c.add_argument("--commit", required=True)
    h = sub.add_parser("holdout")
    h.add_argument("--run", required=True)
    args = ap.parse_args(argv)
    line = next(x for x in wb.LINES if x.name == args.line)
    mod = line.mod()
    store = make_store(get_settings())
    now = datetime.now(UTC)
    if args.cmd == "claim":
        m = claim(store, args.run, args.commit, line)
        print(f"{line.label} holdout opened by run {m['run_id']} at {m['opened_at']} for "
              f"{', '.join(m['models'])}")  # fmt: skip
        return
    if now.weekday() == 0:
        raise SystemExit("never on a Monday (the weekly refits run)")
    if args.cmd == "dev":
        if try_get(store, dev_key(line)) is not None:
            raise SystemExit(f"{dev_key(line)} exists: the dev fit is run once")
        with get_session() as s:
            text, result = dev(s, store, now, line)
            _write("dev", text, result, store, dev_key(line), line)
            if result["passed"]:
                row = wb.record(s, result, _git_sha(), now, line)
                s.commit()
                text += f"\nWeights recorded: model_run {row.model_run_id} ({row.status}).\n"
        print(text)
        return
    if try_get(store, holdout_key(line)) is not None:
        raise SystemExit(f"{holdout_key(line)} exists: the holdout is read once")
    raw = try_get(store, dev_key(line))
    if raw is None:
        raise SystemExit("no dev fit: run dev first")
    w = {k: float(v) for k, v in json.loads(raw)["weights"]["w"].items()}
    key = unlock(store, args.run, line)
    with get_session() as s:
        tg = mod.targets(s, store, mod.HOLDOUT[1], key)
        s.rollback()
    rows = collect(store, tg, mod.HOLDOUT, line)
    text, result = judge(tg, rows, w, now, line)
    _write("holdout", text, {**result, "run": args.run}, store, holdout_key(line), line)
    print(text)


if __name__ == "__main__":
    main()
