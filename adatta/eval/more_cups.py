"""D130 Part A: the five countries' league cup and super cups (docs/BEYOND_LEAGUES_PLAN.md
"More cups"). No API requests.

Step 1, the rules (`config/more_cups.yml`): each cup's rule by season and round, checked
against every stored tie of 2016-2023 and 2026 (the holdout seasons are not read), as B0
checked the five cups.

Step 2, the dev reference: A1 on the 2019-2023 ties between two sides of one bundle's
leagues (`cup_backtest.score_season`: the bundle's production weekly refit as of the match's
Monday, a swapped venue scored with the sides exchanged), reported by cup. The six cups are
judged together (D130 amendment, owner 2026-12-16, before any score): served on A1's footing
if the pooled 1X2 ECE per outcome is within its noise floor (the 95th percentile of a
perfectly calibrated forecast's ECE on the same forecasts, `knockout.a1_calibration`), else a
trial until a look is stated. Per-cup ECE is reported, not gated (5-159 ties a cup is too few
for a per-cup check). A Monday without a cached refit is fitted and cached, so it runs
in CI (`.github/workflows/more_cups.yml`); CI logs carry metrics only.

    uv run python -m adatta.eval.more_cups rules       # the check (local, no requests)
    uv run python -m adatta.eval.more_cups plan        # targets and refit weeks; fits nothing
    uv run --frozen --group model python -m adatta.eval.more_cups run \\
        --bundle england --season 2021 --upload RUN_ID  # one bundle x season (CI)
    uv run python -m adatta.eval.more_cups assemble --fetch RUN_ID

Part B step 1, the data check (no model): `find` lists each served baseline country's cups
(`/leagues?country&type=cup`, one request a country); the chosen ones go to
`config/baseline_cups.yml` (calendar competitions: fixtures only, ~1 request a cup-season,
`adatta backfill-run --config config/baseline_cups.yml`); `data-check` reports per cup the
ties a season and the share between two sides of the country's fitted leagues.

    uv run python -m adatta.eval.more_cups find          # ~45 requests
    uv run python -m adatta.eval.more_cups data-check    # no requests
"""

from __future__ import annotations

import argparse
import io
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from adatta.features import cup_ties, knockout

PATH = Path("config/more_cups.yml")
SEASONS = (*range(2016, 2024), 2026)  # warm-up and dev, and the live season; no holdout
PREFIX = "more_cups"
OUT_DEFAULT = "reports/more_cups"
FINISHED = ("FT", "AET", "PEN")
PENDING, SERVED, TRIAL = "pending", "served", "trial"


def _formats(path: Path | str = PATH) -> dict[int, dict[str, Any]]:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    return {int(k): dict(v) for k, v in (raw.get("formats") or {}).items()}


def cups(path: Path | str = PATH) -> dict[int, str]:
    """Cup -> the bundle whose ties it would forecast."""
    return {k: str(v["bundle"]) for k, v in _formats(path).items()}


def names(path: Path | str = PATH) -> dict[int, str]:
    return {k: str(v["name"]) for k, v in _formats(path).items()}


def status(path: Path | str = PATH) -> dict[int, str]:
    out = {k: str(v.get("status", PENDING)) for k, v in _formats(path).items()}
    bad = {k: v for k, v in out.items() if v not in (PENDING, SERVED, TRIAL)}
    if bad:
        raise ValueError(f"status must be pending, served or trial: {bad}")
    return out


def served(path: Path | str = PATH) -> dict[int, str]:
    """The cups whose A1 forecasts are served (merged into `cup_ties.cup_bundles` where the
    capture tick and the pages read the served cups)."""
    st = status(path)
    return {k: b for k, b in cups(path).items() if st[k] == SERVED}


def pending_reason(cup: int, path: Path | str = PATH) -> str | None:
    """Why a captured cup's ties carry no forecast, or None for a served cup."""
    st = status(path).get(cup)
    if st is None or st == SERVED:
        return None
    name = names(path)[cup]
    if st == TRIAL:
        return f"Not forecast: the {name} failed its dev check; a trial look is not stated yet."
    return f"Not forecast yet: the {name} is forecast once its dev check passes (D130)."


def load_rules(path: Path | str = PATH) -> dict[int, list[knockout.Entry]]:
    return knockout.load_rules(path)


# ---------------------------------------------------------------------------------- rules


def load(session: Any, seasons: Sequence[int] = SEASONS) -> tuple[list[knockout.Tie], list[int]]:
    """Finished matches of the cups in `seasons` (no holdout) as ties, and irregular ones."""
    from sqlalchemy import select

    from adatta.db import models

    M, S, C, R = models.Match, models.Season, models.Competition, models.MatchResult
    formats = cup_ties.load_formats(PATH)
    pairs: list[tuple[cup_ties.CupMatch, knockout.Played]] = []
    for cup in cups():
        rows = session.execute(
            select(M, S.year, R).join(S, S.season_id == M.season_id)
            .join(C, C.competition_id == S.competition_id)
            .outerjoin(R, (R.match_id == M.match_id) & R.superseded_at.is_(None))
            .where(C.source_ref == str(cup), S.year.in_(list(seasons)),
                   M.status.in_(FINISHED))
        ).all()  # fmt: skip
        for m, y, r in rows:
            k = m.kickoff_time.astimezone(UTC)
            nt: tuple[int, int] | None = None
            if r is not None and r.home_goals_nt is not None and r.away_goals_nt is not None:
                nt = (int(r.home_goals_nt), int(r.away_goals_nt))
            played = knockout.Played(
                m.match_id, "", m.home_team_id, m.away_team_id, k, m.status, nt,
                (r.home_goals_et, r.away_goals_et) if r is not None else (None, None),
                (r.home_pens, r.away_pens) if r is not None else (None, None))  # fmt: skip
            cm = cup_ties.CupMatch(m.match_id, cup, int(y), m.round or "", m.home_team_id,
                                   m.away_team_id, k)  # fmt: skip
            pairs.append((cm, played))
    labels, _ = cup_ties.label([c for c, _ in pairs], formats)
    pairs = [(c, knockout.Played(p.match_id, labels[c.match_id].kind, p.home, p.away, p.kickoff,
                                 p.status, p.nt, p.et, p.pens)) for c, p in pairs]  # fmt: skip
    return knockout.group(pairs, formats)


def check(ties: list[knockout.Tie], rules: dict[int, list[knockout.Entry]]) -> dict[str, Any]:
    """Each tie against its rule, by cup."""
    by: dict[int, Counter[str]] = defaultdict(Counter)
    problems: list[str] = []
    for t in ties:
        rule = knockout.rule_for(rules, t.cup, t.season, t.round)
        why = knockout.check(t, rule)
        by[t.cup]["ties"] += 1
        by[t.cup][t.matches[-1].status] += 1
        if why is not None:
            by[t.cup]["problems"] += 1
            problems.append(f"{t.cup} {t.season} {t.round}: {why} "
                            f"(matches {[m.match_id for m in t.matches]})")  # fmt: skip
    return {"by_cup": {k: dict(v) for k, v in sorted(by.items())}, "problems": problems}


def lines(rep: dict[str, Any], irregular: list[int]) -> list[str]:
    nm = names()
    out = ["# D130 Part A: cup rules against the stored ties (2016-2023 and 2026)", "",
           "| cup | ties | decided in 90' | after extra time | on penalties | problems |",
           "|---|---|---|---|---|---|"]  # fmt: skip
    for cup, c in rep["by_cup"].items():
        out.append(f"| {nm.get(int(cup), cup)} | {c.get('ties', 0)} | {c.get('FT', 0)} | "
                   f"{c.get('AET', 0)} | {c.get('PEN', 0)} | {c.get('problems', 0)} |")  # fmt: skip
    out += ["", f"Irregular matches (a pair meeting more often than the rule allows): "
            f"{len(irregular)}"]  # fmt: skip
    if rep["problems"]:
        out += ["", "Problems:", *[f"- {p}" for p in rep["problems"]]]
    return out


# ------------------------------------------------------------------- Part B data check

BASELINE_FILES = ("config/c2_competitions.yml", "config/p6a_competitions.yml",
                  "config/p6b_competitions.yml")  # fmt: skip
BASELINE_CUPS = Path("config/baseline_cups.yml")
FIVE_COUNTRIES = ("England", "Spain", "Italy", "Germany", "France")


def baseline_countries() -> list[str]:
    """Countries of the served baseline leagues (C2, wave A, wave B), the five excluded."""
    from adatta.config import load_competitions

    got = {c.country for f in BASELINE_FILES for c in load_competitions(f)}
    return sorted(got - set(FIVE_COUNTRIES))


def find(session: Any, client: Any, countries: Sequence[str]) -> list[dict[str, Any]]:
    """Each country's cups as the provider lists them (one request a country)."""
    out: list[dict[str, Any]] = []
    for country in countries:
        data = client.fetch(session, "/leagues", {"country": country, "type": "cup"})
        session.commit()
        for item in data.get("response", []):
            years = sorted(int(x["year"]) for x in item.get("seasons", []))
            out.append({"country": country, "league_id": int(item["league"]["id"]),
                        "name": str(item["league"]["name"]),
                        "seasons": [y for y in years if 2016 <= y <= 2025]})  # fmt: skip
    return out


def fitted_leagues() -> dict[str, list[int]]:
    """Country -> the provider ids of its fitted baseline leagues (every tier of its bundle)."""
    from adatta.config import load_competitions
    from adatta.eval import c2, p6a, p6b

    country = {c.league_id: c.country for f in (*BASELINE_FILES, "config/c2_history.yml",
                                                "config/p6b_history.yml")
               for c in load_competitions(f)}  # fmt: skip
    out: dict[str, set[int]] = defaultdict(set)
    for conf in (c2.load_config(), p6a.load_config(), p6b.load_config()):
        for leagues in conf.bundles.values():
            for lg in leagues:
                if int(lg) in country:
                    out[country[int(lg)]].update(int(x) for x in leagues)
    return {k: sorted(v) for k, v in out.items()}


def data_check(session: Any, path: Path | str = BASELINE_CUPS) -> list[dict[str, Any]]:
    """Per loaded cup: seasons, matches a season, and the share of matches (2016-2023) whose
    two sides both play a fitted league of the cup's country that season."""
    from sqlalchemy import select

    from adatta.config import load_competitions
    from adatta.db import models

    M, S, C = models.Match, models.Season, models.Competition
    fitted = fitted_leagues()
    rows: list[dict[str, Any]] = []
    for comp in load_competitions(str(path)):
        leagues = fitted.get(comp.country, [])
        plays: dict[int, set[int]] = defaultdict(set)  # season -> teams in a fitted league
        for h, a, y in session.execute(
            select(M.home_team_id, M.away_team_id, S.year).join(S, S.season_id == M.season_id)
            .join(C, C.competition_id == S.competition_id)
            .where(C.source_ref.in_([str(x) for x in leagues]), S.year.in_(list(SEASONS)))
        ):  # fmt: skip
            plays[int(y)].update((h, a))
        got = session.execute(
            select(M.home_team_id, M.away_team_id, S.year, M.status)
            .join(S, S.season_id == M.season_id).join(C, C.competition_id == S.competition_id)
            .where(C.source_ref == str(comp.league_id), S.year.in_(list(SEASONS)))
        ).all()  # fmt: skip
        seasons = sorted({int(y) for _, _, y, _ in got})
        done = [(h, a, int(y)) for h, a, y, st in got if st in FINISHED]
        both = sum(h in plays[y] and a in plays[y] for h, a, y in done)
        rows.append({"country": comp.country, "cup": comp.name, "league_id": comp.league_id,
                     "seasons": len(seasons), "matches": len(got),
                     "a_season": round(len(got) / len(seasons), 1) if seasons else 0.0,
                     "finished": len(done), "both_fitted": both,
                     "share": round(both / len(done), 3) if done else 0.0,
                     "fitted_leagues": len(leagues)})  # fmt: skip
    return rows


# ------------------------------------------------------------------------ dev reference


def bundle_targets(session: Any, bundle: str, df: pl.DataFrame, bundle_leagues: list[int]
                   ) -> pl.DataFrame:  # fmt: skip
    """A bundle's targets in these cups: both sides in a league of the bundle that season."""
    from adatta.model import cup_backtest as cb

    ties = [cb.load_ties(session, c, PATH) for c, b in cups().items() if b == bundle]
    frame = pl.concat(ties) if ties else pl.DataFrame(schema=cb.TIE_SCHEMA)
    return cb.build_targets(frame, df, bundle_leagues)


def verdict(pred: pl.DataFrame) -> dict[str, Any]:
    """The six cups pooled: A1's 1X2 ECE per outcome against its noise floor (D130 amended)."""
    from adatta.eval import knockout as kb

    cal = kb.a1_calibration(pred.select("p_home", "p_draw", "p_away", "hg", "ag"))
    cal["pass"] = all(cal[o]["pass"] for o in ("home", "draw", "away"))
    return cal


def markdown(rep: dict[str, Any], v: dict[str, Any]) -> str:
    from adatta.model import cup_backtest as cb

    text = cb.markdown(rep).replace(
        "# Stage A, A1: the 1b model applied unchanged to dev cup ties",
        "# D130 dev reference: the served model on 2019-2023 league cup and super cup ties",
        1,
    )
    rows = [
        "",
        f"## D130 check: the six cups pooled, {v['n']} ties",
        "",
        "1X2 ECE per outcome within its noise floor (95th percentile of a perfectly calibrated",
        "forecast's ECE on the same forecasts, 2,000 draws). Per-cup ECE above: reported, not "
        "gated.",
        "",
        "| outcome | ECE | noise floor | within |",
        "|---|---|---|---|",
    ]
    for o in ("home", "draw", "away"):
        rows.append(f"| {o} | {v[o]['ece']:.4f} | {v[o]['limit']:.4f} | "
                    f"{'yes' if v[o]['pass'] else 'no'} |")  # fmt: skip
    rows += ["", f"1X2 log loss {v['log_loss_1x2']:.4f}. Verdict: "
             + ("**pass**, the six cups are served on A1's footing." if v["pass"]
                else "**fail**, the six cups become a trial until a look is stated.")]  # fmt: skip
    return text + "\n".join(rows) + "\n"


def _parquet(df: pl.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.write_parquet(buf)
    return buf.getvalue()


def main(argv: Sequence[str] | None = None) -> None:
    from adatta.adapters.storage import try_get
    from adatta.db.session import get_session
    from adatta.eval import harness
    from adatta.model import backtest as bt

    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("rules", help="check the rules against the stored ties (local)")
    p = sub.add_parser("plan", help="dev targets and refit weeks; fits nothing")
    p.add_argument("--cache", default="data/cache")
    r = sub.add_parser("run")
    r.add_argument("--bundle", required=True)
    r.add_argument("--season", type=int, required=True)
    r.add_argument("--draws", type=int, default=2000)
    r.add_argument("--upload", default=None, metavar="RUN_ID")
    r.add_argument("--cache", default="data/cache")
    a = sub.add_parser("assemble")
    a.add_argument("--fetch", required=True, metavar="RUN_ID")
    a.add_argument("--bundles", default="england,spain,italy,germany,france")
    a.add_argument("--seasons", default="2019,2020,2021,2022,2023")
    a.add_argument("--out", default=OUT_DEFAULT)
    a.add_argument("--cache", default="data/cache")
    sub.add_parser("find", help="Part B: each baseline country's cups (1 request a country)")
    sub.add_parser("data-check", help="Part B: ties a season and the forecastable share")
    args = ap.parse_args(argv)

    if args.cmd == "find":
        from adatta.cli import _client

        with get_session() as s:
            found = find(s, _client(), baseline_countries())
        out = Path(OUT_DEFAULT)
        out.mkdir(parents=True, exist_ok=True)
        (out / "cups_found.json").write_text(json.dumps(found, indent=1))
        for f in found:
            print(f"{f['country']:<16} {f['league_id']:>5}  {f['name']:<40} {len(f['seasons'])}")
        return
    if args.cmd == "data-check":
        with get_session() as s:
            rows = data_check(s)
            s.rollback()
        with pl.Config(tbl_rows=-1, tbl_width_chars=200, fmt_str_lengths=40):
            print(pl.DataFrame(rows))
        return
    cfg = harness.load_config()

    if args.cmd == "rules":
        with get_session() as s:
            ties, irregular = load(s)
            s.rollback()
        rep = check(ties, load_rules())
        print("\n".join(lines(rep, irregular)))
        if rep["problems"]:
            raise SystemExit(1)
        return
    spec = bt.production_spec(cfg)
    if args.cmd in ("plan", "run"):
        from adatta.model import cup_backtest as cb

        store = bt._store(args.cache)
        chosen = [args.bundle] if args.cmd == "run" else sorted(set(cups().values()))
        for b in chosen:
            ls = cfg.bundles[b]
            df = bt._load(ls, spec.xg, spec.manager)
            with get_session() as s:
                targets = bundle_targets(s, b, df, ls)
                s.rollback()
            if args.cmd == "plan":
                dev = targets.filter(pl.col("season").is_in(cfg.dev_seasons))
                per = dict(Counter(names()[int(c)] for c in dev["cup_id"].to_list()))
                weeks = {harness.week_start(k) for k in dev["kickoff"].to_list()}
                h = bt.fit_hash(spec)
                cached = sum(try_get(store, bt.cache_key(h, b, w)) is not None for w in weeks)
                print(f"{b}: {dev.height} dev ties {per}, {len(weeks)} refit weeks, "
                      f"{cached} cached under {h}")  # fmt: skip
                continue
            pred = cb.score_season(df, ls, b, cfg, args.season, replace(spec, draws=args.draws),
                                   store, targets)  # fmt: skip
            if args.upload:
                store.put(f"{PREFIX}/parts/{args.upload}/{b}_{args.season}.parquet",
                          _parquet(pred))  # fmt: skip
            print(f"{b} {args.season}: {pred.height} ties scored")
        return

    from adatta.model import cup_backtest as cb

    store = bt._store(args.cache)
    frames = []
    for b in args.bundles.split(","):
        for season in args.seasons.split(","):
            data = try_get(store, f"{PREFIX}/parts/{args.fetch}/{b}_{season}.parquet")
            if data is None:
                print(f"missing part {b} {season}")
                continue
            part = pl.read_parquet(io.BytesIO(data))
            if part.height:
                frames.append(part)
    if not frames:
        raise SystemExit("no parts")
    pred = pl.concat(frames, how="diagonal_relaxed")
    rep = cb.summarise(pred, names())
    rep["d130"] = v = verdict(pred)
    out = Path(args.out) / args.fetch
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text(markdown(rep, v))
    (out / "summary.json").write_text(json.dumps(rep, indent=1, default=str))
    store.put(f"{PREFIX}/reports/{args.fetch}/predictions.parquet", _parquet(pred))
    print(markdown(rep, v))


if __name__ == "__main__":
    main()
