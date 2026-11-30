"""D81 Part 1, acceptance 2-5 (docs/DASHBOARD_TASKS.md "More markets"): each derived
full-time market judged on its own, on dev and then window (i).

For every market (`adatta.sim.derived.MARKETS`):
2. calibration: each selection's ECE within its noise floor, the 1 - 0.05/k quantile of
   ECE when outcomes are drawn from our own forecasts (k selections share 0.95);
3. better than the base rate: log loss below each league's climatology (the frequencies of
   its matches in the three years before the forecast's as-of, Jeffreys pseudo-counts),
   paired 95% upper bound < 0;
4. the same on window (i);
5. a market passes only if dev and window (i) both pass. Per bundle (or league) reported.

Correct score is judged on the table it implies, 1X2 x exact total goals (0..4, 5+): its
cells are too thin to judge one by one. Draw no bet leaves out the draws (void); double
chance's selections overlap, so its log loss is the mean of its three binary ones.

Inputs are score matrices already computed from served-model fits:
- the five bundles: P3b-1's (`half/matrix/<run>/...`: dev from the production weekly run's
  fit cache, window (i) from the walk-forward and live refits, each equal to the served
  1X2 to 1e-9);
- the C2 leagues: Phase 1a's dev and window walk-forward, run here (L-BFGS, as served).

    python -m adatta.eval.derived_markets bundles --dev local-7d419a7 --window local-81f6449
    python -m adatta.eval.derived_markets c2
Metrics only.
"""

from __future__ import annotations

import argparse
import io
import json
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from adatta.eval import phase2
from adatta.sim import derived

Arr = NDArray[np.float64]
CLIM_PRIOR = 0.5  # Jeffreys pseudo-count per outcome
ECE_SIMS, SEED = 1000, 20261130
LAG = timedelta(hours=3)
LOOKBACK = timedelta(days=1095)
WINDOW_END = datetime(2026, 11, 24, tzinfo=UTC)  # window (i)'s stored matrices (P3b-1)
JOINT = tuple(f"{r}{t}" for r in "HDA" for t in (*range(derived.EXACT_TOP), "+"))
OUT = Path("reports/derived_markets")


# --------------------------------------------------------------------------- indicators


def _cells(n: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    i, j = np.indices((n, n))
    return i.ravel(), j.ravel()


def joint_probs(mats: Arr) -> Arr:
    """(N, 18): P(result r and total band t) from (N, n, n) matrices (correct score's
    implied table; the impossible cells, a draw with an odd total, are 0)."""
    n = mats.shape[1]
    i, j = _cells(n)
    flat = mats.reshape(len(mats), -1)
    out = []
    for r in "HDA":
        res = (i > j) if r == "H" else (i == j) if r == "D" else (i < j)
        for t in range(derived.EXACT_TOP + 1):
            tot = (i + j == t) if t < derived.EXACT_TOP else (i + j >= derived.EXACT_TOP)
            out.append(flat[:, res & tot].sum(axis=1))
    return np.stack(out, axis=1)


def joint_outcome(hg: int, ag: int) -> int:
    r = 0 if hg > ag else 1 if hg == ag else 2
    return r * (derived.EXACT_TOP + 1) + min(hg + ag, derived.EXACT_TOP)


def market_list() -> list[tuple[str, float | None, tuple[str, ...]]]:
    out = [(mk, line, sels) for (mk, line), sels in derived.MARKETS.items() if mk != "SCORE"]
    return [*out, ("SCORE", None, JOINT)]


def probabilities(mats: Arr) -> dict[tuple[str, float | None], Arr]:
    """Per market, (N, k) probabilities in its selections' order."""
    p = derived.probs(mats)
    out = {}
    for mk, line, sels in market_list():
        if mk == "SCORE":
            out[(mk, line)] = joint_probs(mats)
        else:
            out[(mk, line)] = np.stack([np.asarray(p[(mk, line, s)]) for s in sels], axis=1)
    return out


def indicators(hg: Iterable[int], ag: Iterable[int]) -> dict[tuple[str, float | None], Arr]:
    """Per market, (N, k) outcomes: 1 came in, 0 not, NaN void (draw no bet on a draw)."""
    rows = [(int(h), int(a)) for h, a in zip(hg, ag, strict=True)]
    cache: dict[tuple[int, int], dict[Any, bool | None]] = {}
    out: dict[tuple[str, float | None], Arr] = {}
    for mk, line, sels in market_list():
        y = np.zeros((len(rows), len(sels)))
        for r, (h, a) in enumerate(rows):
            if mk == "SCORE":
                y[r, joint_outcome(h, a)] = 1.0
                continue
            o = cache.setdefault((h, a), derived.outcome(h, a))
            y[r] = [np.nan if o[(mk, line, s)] is None else float(bool(o[(mk, line, s)]))
                    for s in sels]  # fmt: skip
        out[(mk, line)] = y
    return out


# --------------------------------------------------------------------------- base rates


def climatology(
    targets: pl.DataFrame, history: pl.DataFrame
) -> dict[tuple[str, float | None], Arr]:
    """Per market, (N, k) base rates for each target: its league's frequencies over the
    matches final by its as-of (kickoff + 3 h) within the three years before, with Jeffreys
    pseudo-counts. `history`: league_id, kickoff, hg, ag of every match (targets included:
    only the ones final by each as-of count)."""
    out: dict[tuple[str, float | None], Arr] = {}
    ys = indicators(history["hg"].to_list(), history["ag"].to_list())
    lg_h = history["league_id"].to_numpy()
    kick = np.array([t.timestamp() for t in history["kickoff"].to_list()])
    order = np.lexsort((kick, lg_h))
    lg_s, kick_s = lg_h[order], kick[order]
    tl = targets["league_id"].to_numpy()
    asof = np.array([t.timestamp() for t in targets["as_of"].to_list()])
    for key, y in ys.items():
        ys_ = y[order]
        k = ys_.shape[1]
        valid = ~np.isnan(ys_)
        cum = np.vstack([np.zeros(k), np.cumsum(np.nan_to_num(ys_), axis=0)])
        cnt = np.vstack([np.zeros(k), np.cumsum(valid, axis=0)])
        res = np.zeros((len(targets), k))
        for lg in np.unique(tl):
            span = np.flatnonzero(lg_s == lg)
            rows = np.flatnonzero(tl == lg)
            if not len(span):
                res[rows] = 1.0 / k
                continue
            ks = kick_s[span]
            hi = span[0] + np.searchsorted(ks, asof[rows] - LAG.total_seconds(), side="right")
            lo = span[0] + np.searchsorted(ks, asof[rows] - LOOKBACK.total_seconds(), side="left")
            c, m = cum[hi] - cum[lo], cnt[hi] - cnt[lo]
            if key[0] in derived.OVERLAPPING:  # one binary rate per selection
                res[rows] = (c + CLIM_PRIOR) / (m + 2 * CLIM_PRIOR)
            else:
                res[rows] = (c + CLIM_PRIOR) / (m + k * CLIM_PRIOR)
        out[key] = res
    return out


# --------------------------------------------------------------------------- checks


def _ece_floor(p: Arr, q: float, rng: np.random.Generator) -> float:
    order = np.argsort(p, kind="stable")
    chunks = [c for c in np.array_split(order, 10) if len(c)]
    sims = rng.random((ECE_SIMS, len(p))) < p
    tot = np.zeros(ECE_SIMS)
    for ch in chunks:
        tot += len(ch) * np.abs(p[ch].mean() - sims[:, ch].mean(axis=1))
    return float(np.quantile(tot / len(p), q))


def _log_loss(p: Arr, y: Arr, overlapping: bool) -> Arr:
    """Per row; NaN rows (void) are left out by the caller."""
    p = np.clip(p, 1e-12, 1.0)
    if overlapping:
        return np.asarray(
            -(y * np.log(p) + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1))).mean(axis=1)
        )
    return np.asarray(-np.log((p * y).sum(axis=1)))


def judge(p: Arr, y: Arr, clim: Arr, key: tuple[str, float | None],
          rng: np.random.Generator) -> dict[str, Any]:  # fmt: skip
    """Checks 2 and 3 for one market on one sample."""
    ok = ~np.isnan(y).any(axis=1)
    p, y, clim = p[ok], y[ok], clim[ok]
    k = p.shape[1]
    q = 1 - 0.05 / k
    cal = []
    for s in range(k):
        if y[:, s].sum() == 0 and p[:, s].max() == 0:
            continue  # an impossible cell (a draw with an odd total)
        e = phase2.ece(p[:, s], y[:, s])
        lim = _ece_floor(p[:, s], q, rng)
        cal.append({"selection": s, "ece": e, "limit": lim, "pass": bool(e <= lim)})
    over = key[0] in derived.OVERLAPPING
    d = _log_loss(p, y, over) - _log_loss(clim, y, over)
    mean, half = float(d.mean()), float(1.959963984540054 * d.std(ddof=1) / np.sqrt(len(d)))
    base = float(_log_loss(clim, y, over).mean())
    return {"n": int(len(d)), "calibration": cal, "cal_pass": all(c["pass"] for c in cal),
            "ll_diff": mean, "lo": mean - half, "hi": mean + half, "rel": mean / base,
            "clim_pass": bool(mean + half < 0)}  # fmt: skip


def evaluate(frame: pl.DataFrame, history: pl.DataFrame, segment: str,
             seed: int = SEED) -> dict[str, Any]:  # fmt: skip
    """Every market on one sample (frame: league_id, as_of, hg, ag, matrix, `segment`)."""
    n = int(round(np.sqrt(len(frame["matrix"][0]))))
    mats = np.array(frame["matrix"].to_list(), dtype=np.float64).reshape(-1, n, n)
    mats = mats / mats.sum(axis=(1, 2), keepdims=True)
    P = probabilities(mats)
    Y = indicators(frame["hg"].to_list(), frame["ag"].to_list())
    C = climatology(frame, history)
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {}
    seg = frame[segment].to_numpy()
    for mk, line, _ in market_list():
        key = (mk, line)
        name = f"{mk}" + (
            "" if line is None else f" {line:+g}" if mk in ("AH", "EH") else f" {line:g}"
        )
        res = judge(P[key], Y[key], C[key], key, rng)
        res["segments"] = {}
        for s in np.unique(seg):
            r = seg == s
            j = judge(P[key][r], Y[key][r], C[key][r], key, rng)
            res["segments"][str(s)] = {"n": j["n"], "rel": j["rel"], "cal_pass": j["cal_pass"]}
        res["pass"] = res["cal_pass"] and res["clim_pass"]
        out[name] = res
    return out


# --------------------------------------------------------------------------- inputs


def _read(store: Any, key: str) -> pl.DataFrame | None:
    from adatta.adapters.storage import try_get

    raw = try_get(store, key)
    return None if raw is None else pl.read_parquet(io.BytesIO(raw))


def bundle_frames(dev_run: str, window_run: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """P3b-1's stored matrices: dev (every dev target), window (i) (the live refit's matrix
    where one served the match, else the walk-forward's; kickoff before WINDOW_END)."""
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.eval import half_split as hs
    from adatta.eval import harness

    cfg, store = harness.load_config(), make_store(get_settings())

    def utc(f: pl.DataFrame) -> pl.DataFrame:  # stored files label UTC as UTC or GMT
        return f.with_columns(pl.col("kickoff", "as_of").dt.convert_time_zone("UTC"))

    dev, win = [], []
    cols = ["match_id", "league_id", "season", "kickoff", "as_of", "bundle", "hg", "ag", "matrix"]
    for b in cfg.bundles:
        for s in cfg.dev_seasons:
            f = _read(store, hs.matrix_key(dev_run, b, s))
            if f is None:
                raise SystemExit(f"dev matrices {b} {s} of {dev_run} missing")
            dev.append(utc(f.select(cols)))
        wf, lv = (
            _read(store, hs.matrix_key(window_run, b, 2026)),
            _read(store, hs.live_key(window_run, b)),
        )
        parts = [
            utc(x.select(cols)).with_columns(src=pl.lit(i))
            for i, x in ((0, lv), (1, wf))
            if x is not None
        ]
        w = pl.concat(parts).sort("src").unique("match_id", keep="first").drop("src")
        win.append(w.filter(pl.col("kickoff") < WINDOW_END))
    return pl.concat(dev), pl.concat(win)


def history_frame(leagues: list[int]) -> pl.DataFrame:
    from adatta.model import backtest as bt

    df = bt._load(leagues)
    return df.select("league_id", "kickoff", "hg", "ag")


def c2_frames() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Phase 1a's walk-forward on every C2 bundle (top-flight warm targets): dev seasons, and
    2026/27 to WINDOW_END; with each bundle's history for the base rates."""
    from adatta.eval import c2
    from adatta.model import backtest as bt
    from adatta.model import c2_live

    cfg, conf = c2_live.scoring_config(), c2.load_config()
    sel = cfg.phase1a_selected
    c = cfg.model_copy(update={"refit_every_days": 7})
    dev: list[pl.DataFrame] = []
    win: list[pl.DataFrame] = []
    hist: list[pl.DataFrame] = []
    for bundle, leagues in conf.bundles.items():
        df = bt._load(leagues)
        hist.append(df.select("league_id", "kickoff", "hg", "ag"))
        for seasons, sink in ((cfg.dev_seasons, dev), ([2026], win)):
            from adatta.eval import harness

            p = harness.walk_forward(
                df,
                leagues,
                c,
                sel.half_life_days,
                list(seasons),
                ("dixon_coles",),
                sel.team_prior_sd,
                keep_matrix=True,
            )
            p = p.filter(~pl.col("cold_start") & pl.col("matrix").is_not_null())
            if seasons == [2026]:
                p = p.filter(pl.col("kickoff") < WINDOW_END)
            sink.append(p.select("match_id", "league_id", "kickoff", "as_of", "hg", "ag", "matrix")
                        .with_columns(bundle=pl.lit(bundle)))  # fmt: skip
        print(f"{bundle}: dev {dev[-1].height}, window {win[-1].height}", flush=True)
    return pl.concat(dev), pl.concat(win), pl.concat(hist)


# --------------------------------------------------------------------------- verdict


def verdict(dev: dict[str, Any], window: dict[str, Any]) -> dict[str, Any]:
    return {m: {"dev": dev[m], "window": window[m], "pass": dev[m]["pass"] and window[m]["pass"]}
            for m in dev}  # fmt: skip


def markdown(title: str, v: dict[str, Any], n_dev: int, n_win: int) -> str:
    lines = [f"# D81 Part 1: derived markets, {title}", "",
             f"Dev {n_dev} matches, window (i) {n_win}. Pass = calibrated (each selection's "
             "ECE within its 1 - 0.05/k noise floor) and better than the league base rate "
             "(log loss, paired 95% upper bound < 0), on dev and on window (i).", "",
             "| market | dev log loss vs base | dev calibration | window log loss vs base | "
             "window calibration | verdict |", "|---|---|---|---|---|---|"]  # fmt: skip
    for m, r in v.items():

        def cell(x: dict[str, Any]) -> tuple[str, str]:
            ll = f"{x['rel']:+.2%} [{x['lo']:+.4f}, {x['hi']:+.4f}]"
            bad = [c for c in x["calibration"] if not c["pass"]]
            cal = (
                "pass"
                if not bad
                else "fail: "
                + ", ".join(f"{c['selection']} {c['ece']:.4f}>{c['limit']:.4f}" for c in bad[:3])
            )
            return ll, cal

        d, w = cell(r["dev"]), cell(r["window"])
        lines.append(f"| {m} | {d[0]} | {d[1]} | {w[0]} | {w[1]} | "
                     f"{'PASS' if r['pass'] else 'fail'} |")  # fmt: skip
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(prog="adatta.eval.derived_markets")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bundles")
    b.add_argument("--dev", default="local-7d419a7")
    b.add_argument("--window", default="local-81f6449")
    sub.add_parser("c2")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.cmd == "bundles":
        from adatta.eval import harness

        cfg = harness.load_config()
        dev, win = bundle_frames(args.dev, args.window)
        hist = history_frame(sorted({lg for ls in cfg.bundles.values() for lg in ls}))
        title = "the five bundles"
    else:
        dev, win, hist = c2_frames()
        title = "the C2 leagues"
    print(f"{title}: dev {dev.height}, window {win.height}", flush=True)
    v = verdict(evaluate(dev, hist, "bundle"), evaluate(win, hist, "bundle", SEED + 1))
    (OUT / f"{args.cmd}.json").write_text(json.dumps(v, indent=1, default=str))
    text = markdown(title, v, dev.height, win.height)
    (OUT / f"{args.cmd}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
