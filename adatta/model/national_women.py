"""D117: senior women's national teams (docs/BEYOND_LEAGUES_PLAN.md "Women's internationals").
The men's national model (`adatta.model.national`) fitted to women's results alone, against B_elo
on the same results. v1 (D117) kept the men's form and failed dev on the PPC of margins of 4 or
more; v2 (D118, "Women's internationals v2") adds a gap that levels off and a weaker side whose
goals fall faster. Dev is 2023-2024; the holdout, 2025 to
7 December 2026, is loaded only with the "women" opening's key.

A women's side takes its country's confederation (the men's side's). Two provider teams of one
country are one side here, the one with the lower id.

    python -m adatta.model.national_women refits --part i/n --upload RUN [--holdout RUN]
    python -m adatta.model.national_women sens --scale 0.5|2 --upload RUN
    python -m adatta.model.national_women judge --run RUN --parts n [--holdout RUN]
    python -m adatta.model.national_women claim --run RUN --dev RUN --commit SHA
`claim` opens the holdout for RUN, once, if the dev run passed. One backtest-type run at a time,
never on a Monday. The repo is public: logs carry metrics, never data.
"""

from __future__ import annotations

import argparse
import io
import json
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np
import polars as pl

from adatta.adapters.normalize import name_key
from adatta.adapters.storage import RawStore, make_store, try_get
from adatta.config import get_settings, load_competitions
from adatta.eval.harness import HoldoutKey, HoldoutLocked, stamp
from adatta.model import continental as ct
from adatta.model import national as nt
from adatta.model.diagnostics import PPC_BAND

PREFIX = "women"
VERSION = "v2"  # D118; v1 (D117) failed dev in run V1_RUN
V1_RUN = "48095388711"
FORM = {"level": True, "asym": True}  # D118 (1) (a): both terms
OPENING = "women"  # the holdout marker (eval.holdout)
WOMEN = "women"
WARM_FROM = datetime(2015, 6, 1, tzinfo=UTC)
DEV: nt.Window = (datetime(2023, 1, 1, tzinfo=UTC), datetime(2025, 1, 1, tzinfo=UTC))
HOLDOUT: nt.Window = (DEV[1], datetime(2026, 12, 8, tzinfo=UTC))
COMPS_FILE = "config/women_competitions.yml"
# the provider keeps the Euro 2022 qualifiers under the finals' id: all before the finals
EURO, EURO_QUALIFIERS, EURO_FINALS_FROM = "743", "743q", datetime(2022, 7, 1, tzinfo=UTC)
SCALES = (0.5, 2.0)  # prior sensitivity
SEGMENT_MAX = 0.010  # no checked segment worse than B_elo by more than 1.0%
OUTCOMES = ("home", "draw", "away")
MARGIN = "ppc national margin_4plus"
HOLDOUT_CHECKS = ("1", "2", "3")  # what decides the holdout; inference and leakage reported


def model_name() -> str:
    return f"women_{VERSION}"


# --------------------------------------------------------------------------- targets


def same_side(names: dict[int, str], key: Any) -> dict[int, int]:
    """team -> the side's id: the lowest id among the teams of the same country."""
    first: dict[str, int] = {}
    for t in sorted(names):
        first.setdefault(key(names[t]), t)
    return {t: first[key(n)] for t, n in names.items()}


def sides(session: Any, store: RawStore) -> tuple[dict[int, str], dict[int, int]]:
    """(team -> confederation, team -> side) of the senior women's national teams whose country
    has a servable men's side."""
    from sqlalchemy import select

    from adatta.db import models
    from adatta.features import host, team_levels

    T = models.Team
    countries = host.Countries(host.stored_country_names(session, store), host.load_aliases())
    others = host.load_sides()

    def key(name: str) -> str:
        base = host.base_name(name)
        base = others.get(base, base)
        return countries.of(base) or name_key(base)

    men = nt.sides(session)
    conf: dict[str, str] = {}
    for t, name in session.execute(select(T.team_id, T.name).where(T.team_id.in_(list(men)))):
        if conf.setdefault(key(name), men[t]) != men[t]:
            raise ValueError(f"two confederations for {key(name)}")
    rows = session.execute(select(T.team_id, T.name).where(
        T.is_national, T.gender == WOMEN, T.team_level == team_levels.SENIOR)).all()  # fmt: skip
    names = {int(t): str(n) for t, n in rows if key(n) in conf}
    return {t: conf[key(n)] for t, n in names.items()}, same_side(names, key)


def tidy(tg: pl.DataFrame, side: dict[int, int], comps: set[str]) -> pl.DataFrame:
    """The targets between two different sides in D117's competitions: each team as its side,
    the Euro 2022 qualifiers as qualifiers, and a match the provider lists twice (the same two
    sides on the same day) once."""
    quali = (pl.col("league_id") == EURO) & (pl.col("kickoff") < EURO_FINALS_FROM)
    out = tg.filter(pl.col("league_id").is_in(sorted(comps))).with_columns(
        home=pl.col("home").replace_strict(side, return_dtype=pl.Int64),
        away=pl.col("away").replace_strict(side, return_dtype=pl.Int64),
        league_id=pl.when(quali).then(pl.lit(EURO_QUALIFIERS)).otherwise("league_id"),
        type=pl.when(quali).then(pl.lit("qualifier")).otherwise("type"),
    )  # fmt: skip
    return (
        out.filter(pl.col("home") != pl.col("away"))
        .with_columns(
            _a=pl.min_horizontal("home", "away"),
            _b=pl.max_horizontal("home", "away"),
            _d=pl.col("kickoff").dt.date(),
        )
        .sort("match_id")
        .unique(["_a", "_b", "_d"], keep="first", maintain_order=True)
        .drop("_a", "_b", "_d")
        .sort("kickoff", "match_id")
    )


def check_upto(upto: datetime, holdout: HoldoutKey | None) -> None:
    if upto > HOLDOUT[1]:
        raise ValueError("evaluation targets end with the holdout")
    if upto > DEV[1] and (holdout is None or holdout.opening != OPENING):
        raise HoldoutLocked("the women's holdout is opened only by its own marker")


def targets(session: Any, store: RawStore, upto: datetime = DEV[1],
            holdout: HoldoutKey | None = None) -> pl.DataFrame:  # fmt: skip
    """Finished matches between two senior women's national sides, kickoff in
    [WARM_FROM, upto), with the 90' score and the host role."""
    check_upto(upto, holdout)

    def keep(m: Any, g: tuple[int | None, int | None]) -> bool:
        return (m.status in nt.FINISHED and WARM_FROM <= ct._utc(m.kickoff_time) < upto
                and g[0] is not None and g[1] is not None)  # fmt: skip

    conf, side = sides(session, store)
    tg = nt.national_frame(session, store, keep, side=conf)
    out = tidy(tg, side, {str(c.league_id) for c in load_competitions(COMPS_FILE)})
    assert out.is_empty() or out["kickoff"].max() < upto  # type: ignore[operator]
    return out


# ---------------------------------------------------------------------------- refits


def refit_key(t: datetime, scale: float = 1.0) -> str:
    return f"{PREFIX}/refits/{VERSION}/s{scale:g}/{stamp(t)}.npz"


def refit(store: RawStore, tg: pl.DataFrame, t: datetime, scale: float = 1.0
          ) -> tuple[dict[str, Any], dict[str, Any]]:  # fmt: skip
    return nt.cached_fit(store, tg, t, nt.FRIENDLY_WEIGHT, scale, key=refit_key(t, scale), **FORM)


# ------------------------------------------------------------------------------ verdict


def shifts(base: dict[str, Any], alt: dict[str, dict[str, float]]) -> dict[str, dict[str, Any]]:
    """Prior sensitivity: per prior scale, the worst move of a headline mean, in posterior sds."""
    from adatta.model import diagnostics as dg

    mean, sd = nt.headline(base)
    out = {}
    for k, v in alt.items():
        c = dg.sensitivity(mean, sd, v, f"x{k}")
        out[k] = {"passed": bool(c.passed), "worst": c.value, "detail": c.detail}
    return out


def judge(scored: pl.DataFrame, elo_p: Any, diags: list[dict[str, Any]],
          sens: dict[str, dict[str, Any]] | None, leak: dict[str, Any], period: str
          ) -> tuple[str, dict[str, Any]]:  # fmt: skip
    """D117 (a), or (b) without `sens`: the model against B_elo."""
    holdout = sens is None
    y = ct.outcome(scored["hg"].to_numpy(), scored["ag"].to_numpy())
    p = scored.select(*[f"v0_{o}" for o in OUTCOMES]).to_numpy()
    q = np.asarray(elo_p)
    ll, llq, rp, rpq = ct.log_loss(p, y), ct.log_loss(q, y), ct.rps(p, y), ct.rps(q, y)
    scores = {"log loss": ct.paired(ll, llq), "RPS": ct.paired(rp, rpq)}

    def part(sel: pl.Series) -> dict[str, float]:
        s = sel.to_numpy()
        return ct.paired(ll[s], llq[s]) if s.sum() > 1 else {"n": int(s.sum())}

    h, a, comp = scored["conf_home"], scored["conf_away"], scored["type"] != "friendly"
    segs = {**{c: part((h == c) & (a == c)) for c in nt.CONFS},
            "between confederations": part(h != a), "competitive": part(comp),
            "friendlies": part(~comp)}  # fmt: skip
    checked = [v for v in segs.values() if v["n"] >= nt.MIN_SEGMENT]
    c = comp.to_numpy()
    cal = ct.calibration(p[c], y[c])
    failing = [d for d in diags if not d["gates_ok"]]
    checks = {
        "1 beats B_elo on log loss and RPS, intervals below 0":
            all(v["hi"] < 0 for v in scores.values()),
        f"2 no segment of {nt.MIN_SEGMENT} or more worse by > 1.0%":
            all(v["rel"] <= SEGMENT_MAX for v in checked),
        "3 1X2 ECE within its noise floor, competitive": all(cal[o]["pass"] for o in OUTCOMES),
        "4 inference gates and prior sensitivity":
            not failing and all(v["passed"] for v in (sens or {}).values()),
        "5 leakage": bool(leak["ok"]),
    }  # fmt: skip
    ok = all(v for k, v in checks.items() if not holdout or k.split(" ", 1)[0] in HOLDOUT_CHECKS)

    def show(v: dict[str, float]) -> str:
        if "mean" not in v:
            return f"n {v['n']}"
        return f"n {v['n']} {v['mean']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] ({v['rel']:+.2%})"

    failed = Counter(f for d in failing for f in d["failed"])
    lines = [
        f"# Women's internationals {VERSION} on {period} (D117, D118)", "",
        f"{len(y)} matches ({int(c.sum())} competitive), {len(diags)} refits. The model minus "
        "B_elo, negative is better:",
        *[f"- {k}: {show(v)}" for k, v in scores.items()],
        f"- by segment, log loss (checked from {nt.MIN_SEGMENT} matches): "
        + "; ".join(f"{k} {show(v)}" for k, v in segs.items() if v["n"]),
        "- calibration, competitive (ECE / limit): " + ", ".join(
            f"{o} {cal[o]['ece']:.3f}/{cal[o]['limit']:.3f}" for o in OUTCOMES),
        f"- inference: {len(failing)} of {len(diags)} refits fail"
        + (f" ({', '.join(f'{k} {v}' for k, v in failed.most_common())})" if failed else "")
        + f", worst R-hat {max(d['rhat'] for d in diags):.3f}; rerun "
        f"{sum('first_attempt' in d for d in diags)}; slowest "
        f"{max(d['seconds'] for d in diags):.0f} s",
        *([] if sens is None else ["- prior sensitivity, worst move in posterior sds: " + "; ".join(
            f"x{k} {v['worst']:.2f} ({v['detail']})" for k, v in sens.items())]),
        f"- leakage: {leak['changed']} of {leak['n']} changed", "",
        "Checks: " + "; ".join(f"{k}: {'pass' if v else 'FAIL'}" for k, v in checks.items())
        + (". Checks 1 to 3 decide the holdout." if holdout else ""),
        *margin_lines(diags),
        f"**Women's internationals {VERSION} {'PASSES' if ok else 'FAILS'} on {period}.**",
    ]  # fmt: skip
    return "\n".join(lines) + "\n", {"passed": ok, "checks": checks, "scores": scores,
                                     "segments": segs, "calibration": cal,
                                     "sensitivity": sens or {}}  # fmt: skip


def margin_lines(diags: list[dict[str, Any]]) -> list[str]:
    """D118, reported: the PPC of margins of 4 or more, refit by refit."""
    q = np.array([d.get(MARGIN) for d in diags if d.get(MARGIN) is not None], dtype=float)
    if not q.size:
        return []
    out = int(((q < PPC_BAND[0]) | (q > PPC_BAND[1])).sum())
    return [f"Reported, the check of margins of 4 or more by refit: min {q.min():.3f}, median "
            f"{np.median(q):.3f}, max {q.max():.3f}; {out} of {q.size} outside "
            f"[{PPC_BAND[0]}, {PPC_BAND[1]}]"]  # fmt: skip


def against_v1(scored: pl.DataFrame, v1: pl.DataFrame) -> str:
    """D118, reported: v2 minus v1 (D117) on the dev matches both scored."""
    both = scored.join(v1.select("match_id", *[pl.col(f"v0_{o}").alias(f"v1_{o}")
                                               for o in OUTCOMES]), on="match_id")  # fmt: skip
    y = ct.outcome(both["hg"].to_numpy(), both["ag"].to_numpy())
    p = both.select(*[f"v0_{o}" for o in OUTCOMES]).to_numpy()
    q = both.select(*[f"v1_{o}" for o in OUTCOMES]).to_numpy()
    parts = []
    for name, f in (("log loss", ct.log_loss), ("RPS", ct.rps)):
        v = ct.paired(f(p, y), f(q, y))
        parts.append(f"{name} {v['mean']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] ({v['rel']:+.2%})")
    return f"Reported, v2 minus v1 (D117) on {both.height} dev matches: " + "; ".join(parts)


# ----------------------------------------------------------------------------------- CLI


def _json(store: RawStore, key: str) -> Any:
    raw = try_get(store, key)
    if raw is None:
        raise SystemExit(f"missing {key}")
    return json.loads(raw)


def claim(store: RawStore, run: str, dev: str, commit: str) -> dict[str, Any]:
    """Open the holdout for `run`, once, if the dev run `dev` passed."""
    from adatta.eval import holdout as ho

    if not _json(store, f"{PREFIX}/{dev}/verdict.json").get("passed"):
        raise HoldoutLocked(f"dev run {dev} did not pass: the women's holdout stays closed")
    return ho.claim(store, run, model_name(), commit, OPENING)


def main(argv: Sequence[str] | None = None) -> None:
    from adatta.db.session import get_session
    from adatta.eval import holdout as ho

    ap = argparse.ArgumentParser(prog="adatta.model.national_women")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("refits", help="every n-th refit of the window from the i-th")
    f.add_argument("--part", default="0/1")
    f.add_argument("--upload", required=True)
    s = sub.add_parser("sens", help="the last dev refit, every prior's width scaled")
    s.add_argument("--scale", type=float, choices=SCALES, required=True)
    s.add_argument("--upload", required=True)
    v = sub.add_parser("judge")
    v.add_argument("--run", required=True)
    v.add_argument("--parts", type=int, required=True)
    for x in (f, v):
        x.add_argument("--holdout", default="", help="the run that holds the opening")
    k = sub.add_parser("claim")
    k.add_argument("--run", required=True)
    k.add_argument("--dev", required=True, help="the dev run that passed")
    k.add_argument("--commit", required=True)
    args = ap.parse_args(argv)
    store = make_store(get_settings())
    if args.cmd == "claim":
        m = claim(store, args.run, args.dev, args.commit)
        print(f"women's holdout opened by run {m['run_id']} at {m['opened_at']}")
        return
    run = args.run if args.cmd == "judge" else args.upload
    key = None
    if getattr(args, "holdout", ""):
        if args.holdout != run:
            raise HoldoutLocked("the holdout is fitted and judged in its own run")
        key = ho.unlock(store, args.holdout, model_name(), OPENING)
    window, period = (HOLDOUT, "the holdout") if key else (DEV, "dev")
    with get_session() as session:
        tg = targets(session, store, window[1], key)
        session.rollback()
    times = nt.refit_times(tg, *window)
    win = tg.filter(nt.in_window(window))
    print(f"{tg.height} matches, {win.height} on {period} (competitive "
          f"{win.filter(pl.col('type') != 'friendly').height}), sides "
          f"{len(set(tg['home'].to_list()) | set(tg['away'].to_list()))}, refits {len(times)}",
          flush=True)  # fmt: skip
    at = f"{PREFIX}/{run}"
    if args.cmd == "refits":
        i, n = (int(x) for x in args.part.split("/"))
        rows, diags = nt.run_part(store, tg, (i, n), nt.FRIENDLY_WEIGHT, window, refit_key, **FORM)
        buf = io.BytesIO()
        rows.write_parquet(buf, compression="zstd")
        store.put(f"{at}/{i}of{n}.parquet", buf.getvalue())
        store.put(f"{at}/{i}of{n}.json", json.dumps(diags, default=str).encode())
        print(f"part {i}/{n}: {len(diags)} refits, {rows.height} matches")
        return
    if args.cmd == "sens":
        post, d = refit(store, tg, times[-1], args.scale)
        store.put(f"{at}/sens_{args.scale:g}.json", json.dumps(nt.headline(post)[0]).encode())
        print(f"prior x{args.scale:g}: rhat {d['rhat']:.3f}; failed "
              f"{','.join(d['failed']) or 'none'}")  # fmt: skip
        return
    frames, diags = [], []
    for i in range(args.parts):
        diags += _json(store, f"{at}/{i}of{args.parts}.json")
        frames.append(pl.read_parquet(io.BytesIO(store.get(f"{at}/{i}of{args.parts}.parquet"))))
    scored = pl.concat([x for x in frames if x.height]).sort("kickoff", "match_id")
    diags.sort(key=lambda d: d["as_of"])
    if ([d["as_of"] for d in diags] != [t.isoformat() for t in times]
            or scored["match_id"].to_list() != win["match_id"].to_list()):  # fmt: skip
        raise SystemExit(f"incomplete: {len(diags)} of {len(times)} refits, {scored.height} of "
                         f"{win.height} matches")  # fmt: skip
    elo = nt.elo_at(tg, [(r["match_id"], r["monday"]) for r in tg.iter_rows(named=True)])
    pe = nt.elo_probs(tg, scored, elo)
    sens = None
    if key is None:
        base, _ = refit(store, tg, times[-1])
        sens = shifts(base, {f"{x:g}": _json(store, f"{at}/sens_{x:g}.json") for x in SCALES})
    text, rep = judge(scored, pe, diags, sens, nt.leakage(tg, scored, elo, diags), period)
    if key is None:
        text += against_v1(scored, pl.read_parquet(io.BytesIO(
            store.get(f"{PREFIX}/{V1_RUN}/scored.parquet")))) + "\n"  # fmt: skip
    buf = io.BytesIO()
    scored.with_columns(**{f"elo_{o}": pl.Series(pe[:, j]) for j, o in enumerate(OUTCOMES)}
                        ).write_parquet(buf, compression="zstd")  # fmt: skip
    store.put(f"{at}/scored.parquet", buf.getvalue())
    store.put(f"{at}/verdict.json", json.dumps({**rep, "diags": diags}, default=str).encode())
    print(text)


if __name__ == "__main__":
    main()
