"""D116: the regional cups' one reading (docs/BEYOND_LEAGUES_PLAN.md "National teams: regional
cups"). The served national model's stored weekly fits forecast the cups' matches of 2019 to July
2026 as friendlies; nothing is fitted. Each match takes the fit of its own week, else the week
before (as served), and the base rates and B_elo as of that fit. The cups are never training
targets (`national.training_comps`), so this reads no outcome the served model saw.

Checks (stated before building):
1. 1X2 log loss and RPS better than base rates (earlier internationals' home, draw and away
   rates by host role), each paired 95% interval below 0.
2. Not overconfident: on home wins and on away wins, the calibration slope is in D85's band or
   its 95% interval contains 1 (no comparator clause).
3. Log loss no more than 1.0% worse than B_elo's.
4. Leakage: 0 of 50 change when later matches are removed.
On a pass the cups are served (`served: true` in config/regional_cups.yml); on a fail none is.

  python -m adatta.model.national_cups judge [--out DIR]

Logs carry metrics only; the scored rows go to DIR (git-ignored data/).
"""

from __future__ import annotations

import argparse
import io
import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from adatta.adapters.storage import RawStore, try_get
from adatta.eval import calibration as cal
from adatta.model import continental as ct
from adatta.model import national as nt

Arr = NDArray[np.float64]

FROM = datetime(2019, 1, 1, tzinfo=UTC)
UPTO = nt.LIVE_FROM  # July 2026's end: the live period is not read here
WEEK = timedelta(days=7)
ELO_MARGIN = 0.01  # check 3
OUTCOMES = ("home", "draw", "away")


def cup_frame(session: Any, store: RawStore) -> pl.DataFrame:
    """The cups' finished matches between two servable sides, FROM to UPTO, with scores."""

    def keep(m: Any, g: tuple[int | None, int | None]) -> bool:
        k = ct._utc(m.kickoff_time)
        return m.status in nt.FINISHED and FROM <= k < UPTO and None not in g

    return nt.national_frame(session, store, keep, comps=nt.regional_cups())


def fit_key(t: datetime) -> str:
    """The served model's stored Monday fit (the backtest cache, friendlies at 1.0)."""
    return nt._cache_key(t, nt.FRIENDLY_WEIGHT, 1.0)


def load_fit(store: RawStore, t: datetime) -> tuple[dict[str, Arr], dict[str, Any]] | None:
    raw, rawd = try_get(store, fit_key(t)), try_get(store, fit_key(t) + ".json")
    if raw is None or rawd is None:
        return None
    z = np.load(io.BytesIO(raw))
    return {k: np.asarray(z[k]) for k in z.files}, json.loads(rawd)


def assign(cups: pl.DataFrame, have: set[datetime]) -> pl.DataFrame:
    """Each match's fit time: its own Monday if a fit is stored, else the Monday before, else
    none (the match is left out and counted)."""

    def pick(mon: datetime) -> datetime | None:
        return mon if mon in have else mon - WEEK if mon - WEEK in have else None

    return cups.with_columns(
        refit=pl.Series([pick(m) for m in cups["monday"]], dtype=pl.Datetime("us", "UTC"))
    )


def base_rates(tg: pl.DataFrame, t: datetime) -> dict[str, Arr]:
    """Home, draw and away rates of the training matches final by t, by host role."""
    tr = tg.filter(pl.col("kickoff") + nt.LAG <= t)
    y = ct.outcome(tr["hg"].to_numpy(), tr["ag"].to_numpy())
    roles = tr["role"].to_numpy()
    every = np.bincount(y, minlength=3) / len(y)
    out = {}
    for r in ("home", "swapped", "neutral", "unknown"):
        s = roles == r
        out[r] = np.bincount(y[s], minlength=3) / s.sum() if s.sum() else every
    return out


def elo_for(tg: pl.DataFrame, rows: pl.DataFrame, t: datetime) -> dict[int, float]:
    """B_elo's rating gap for cup rows as of t, from the training matches final by t alone
    (a cup's own result never enters the ratings)."""
    hist = tg.filter(pl.col("kickoff") + nt.LAG <= t).vstack(rows.select(tg.columns))
    return nt.elo_at(hist, [(int(m), t) for m in rows["match_id"]])


def elo_probs(tg: pl.DataFrame, elo_tg: dict[int, float], rows: pl.DataFrame,
              elo: dict[int, float], t: datetime) -> Arr:  # fmt: skip
    """B_elo's 1X2: the ordered logit fitted at t on the earlier training matches."""
    tr = tg.filter(pl.col("kickoff") + nt.LAG <= t)
    x = np.array([elo_tg[m] for m in tr["match_id"]]) / 100
    b, c1, c2 = ct.ordered_logit(x, ct.outcome(tr["hg"].to_numpy(), tr["ag"].to_numpy()))
    xs = np.array([elo[int(m)] for m in rows["match_id"]]) / 100
    return ct.logit_probs(xs, b, c1, c2)


def score(store: RawStore, tg: pl.DataFrame, cups: pl.DataFrame
          ) -> tuple[pl.DataFrame, dict[str, Any]]:  # fmt: skip
    """Every cup match with a fit: the model's, the base rates' and B_elo's 1X2."""
    elo_tg = nt.elo_at(tg, [(int(m), t) for m, t in zip(tg["match_id"], tg["monday"],
                                                          strict=True)])  # fmt: skip
    mondays = sorted({m for m in cups["monday"]} | {m - WEEK for m in cups["monday"]})
    fits = {t: f for t in mondays if (f := load_fit(store, t)) is not None}
    cups = assign(cups, set(fits))
    out, diags = [], {}
    for t in sorted({r for r in cups["refit"] if r is not None}):
        rows = cups.filter(pl.col("refit") == t)
        post, diag = fits[t]
        diags[t.isoformat()] = diag
        p, _ = nt.predict(post, rows, t, int(diag["n_months"]))
        rates = base_rates(tg, t)
        base = np.stack([rates[r] for r in rows["role"]])
        elo = elo_for(tg, rows, t)
        pe = elo_probs(tg, elo_tg, rows, elo, t)
        out.append(rows.with_columns(
            elo=pl.Series([elo[int(m)] for m in rows["match_id"]]),
            **{f"{w}_{o}": pl.Series(a[:, j]) for w, a in (("model", p), ("base", base),
                                                            ("elo", pe))
               for j, o in enumerate(OUTCOMES)}))  # fmt: skip
    scored = pl.concat(out) if out else pl.DataFrame()
    return scored, {"diags": diags, "unfit": int(cups["refit"].null_count())}


def leakage(store: RawStore, tg: pl.DataFrame, scored: pl.DataFrame,
            diags: dict[str, Any]) -> dict[str, Any]:  # fmt: skip
    """(4) On 50 sampled matches: the fit is from the match's own week or the one before and
    no later than its kickoff, its training ended by then, no cup match is a training target,
    and the base rates and Elo rebuilt from the matches final by the fit alone are the same."""
    rng = np.random.default_rng(nt.SEED)
    idx = rng.choice(scored.height, min(nt.LEAKAGE_N, scored.height), replace=False)
    bad = int(tg["league_id"].is_in(list(nt.regional_cups())).any())
    for i in idx:
        r = scored.row(int(i), named=True)
        t = r["refit"]
        bad += not (t in (r["monday"], r["monday"] - WEEK) and t <= r["kickoff"])
        end = datetime.fromisoformat(diags[t.isoformat()]["train_max_kickoff"])
        bad += not (end + nt.LAG <= t)
        early = tg.filter(pl.col("kickoff") + nt.LAG <= t)
        one = scored.filter(pl.col("match_id") == r["match_id"])
        again = elo_for(early, one, t)[r["match_id"]]
        bad += abs(again - r["elo"]) > 1e-9
        rate = base_rates(early, t)[r["role"]]
        bad += not np.allclose(rate, [r[f"base_{o}"] for o in OUTCOMES], atol=1e-12)
    return {"n": len(idx), "changed": bad, "ok": bad == 0}


def slope(p: Arr, y: Arr) -> dict[str, float]:
    """D85's recalibration slope of one outcome, with its 95% interval."""
    r = cal.recalibration(p, y)
    return {"slope": r.slope, "lo": r.slope - cal.Z95 * r.slope_se,
            "hi": r.slope + cal.Z95 * r.slope_se}  # fmt: skip


def judge(scored: pl.DataFrame, info: dict[str, Any], leak: dict[str, Any]
          ) -> tuple[str, dict[str, Any]]:  # fmt: skip
    y = ct.outcome(scored["hg"].to_numpy(), scored["ag"].to_numpy())
    p = {w: scored.select([f"{w}_{o}" for o in OUTCOMES]).to_numpy()
         for w in ("model", "base", "elo")}  # fmt: skip
    ll = {w: ct.log_loss(a, y) for w, a in p.items()}
    rp = {w: ct.rps(a, y) for w, a in p.items()}
    vs_base = {"log_loss": ct.paired(ll["model"], ll["base"]),
               "rps": ct.paired(rp["model"], rp["base"])}  # fmt: skip
    vs_elo = ct.paired(ll["model"], ll["elo"])
    slopes = {o: slope(p["model"][:, j], (y == j).astype(float)) for j, o in enumerate(OUTCOMES)}

    def spread(c: dict[str, float]) -> bool:  # D85's band or an interval holding 1, no comparator
        return cal.SLOPE_BAND[0] <= c["slope"] <= cal.SLOPE_BAND[1] or c["lo"] <= 1 <= c["hi"]

    checks = {
        "1 better than base rates (log loss and RPS, intervals below 0)":
            vs_base["log_loss"]["hi"] < 0 and vs_base["rps"]["hi"] < 0,
        "2 not overconfident (home and away slopes)":
            spread(slopes["home"]) and spread(slopes["away"]),
        "3 log loss within 1.0% of B_elo": vs_elo["rel"] <= ELO_MARGIN,
        "4 leakage": bool(leak["ok"]),
    }  # fmt: skip
    by_cup = []
    for lg in scored["league_id"].unique().to_list():
        s = (scored["league_id"] == lg).to_numpy()
        by_cup.append((str(lg), int(s.sum()), float(ll["model"][s].mean()),
                       float(ll["base"][s].mean()), float(ll["elo"][s].mean())))  # fmt: skip

    def pc(c: dict[str, float]) -> str:
        return f"{c['mean']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}] ({c['rel']:+.2%})"

    ok = all(checks.values())
    lines = [
        "# Regional cups, the served national model (D116)", "",
        f"{scored.height} matches of 2019 to July 2026 with a stored fit from their own week or "
        f"the week before; {info['unfit']} without one, left out. Negative is better:",
        f"- vs base rates: log loss {pc(vs_base['log_loss'])}; RPS {pc(vs_base['rps'])}",
        f"- vs B_elo: log loss {pc(vs_elo)}",
        "- calibration slopes (D85 band 0.85-1.15 or an interval holding 1): " + "; ".join(
            f"{o} {c['slope']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}]"
            + ("" if o != "draw" else " (reported)") for o, c in slopes.items()),
        f"- leakage: {leak['changed']} of {leak['n']} changed", "",
        "Reported by cup (too few to judge each), mean log loss model / base / Elo: " + "; ".join(
            f"{lg} n {n} {a:.3f} / {b:.3f} / {e:.3f}" for lg, n, a, b, e in sorted(by_cup)), "",
        "Checks: " + "; ".join(f"{k}: {'pass' if v else 'FAIL'}" for k, v in checks.items()),
        f"**Regional cups {'PASS: serve them' if ok else 'FAIL: none is shown'}.**",
    ]  # fmt: skip
    rep = {"n": scored.height, "unfit": info["unfit"], "vs_base": vs_base, "vs_elo": vs_elo,
           "slopes": slopes, "leakage": leak,
           "checks": checks, "passed": ok}  # fmt: skip
    return "\n".join(lines) + "\n", rep


def main(argv: Sequence[str] | None = None) -> None:
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.db.session import get_session
    from adatta.model import national_live as nl

    ap = argparse.ArgumentParser(prog="adatta.model.national_cups")
    ap.add_argument("cmd", choices=["judge"])
    ap.add_argument("--out", default="data/cups")
    a = ap.parse_args(argv)
    store = make_store(get_settings())
    with get_session() as s:
        tg = nt.live_targets(s, store, UPTO, nl.champion(s))
        cups = cup_frame(s, store)
        s.rollback()
    scored, info = score(store, tg, cups)
    leak = leakage(store, tg, scored, info["diags"])
    text, rep = judge(scored, info, leak)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    scored.write_parquet(out / "scored.parquet")
    (out / "verdict.json").write_text(json.dumps(rep, indent=1, default=str))
    print(text)


if __name__ == "__main__":
    main()
