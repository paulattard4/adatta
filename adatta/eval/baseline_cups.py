"""D151: the other countries' cups, the model check (D130 Part B step 2;
docs/BEYOND_LEAGUES_PLAN.md "The other countries' cups: the model check").

**Ties:** the cups of `config/baseline_cups.yml` whose country has a served baseline league, and
in them the ties between two sides of that bundle's leagues. **Model:** the bundle's own Phase 1a
fit as of the Monday of the tie's week (league matches only), on the tie as A1 scores it (the home
side's league, a swapped venue with the sides exchanged), with two terms shared by every cup:
`h` multiplies the home advantage and `s` the gap between the two sides. **Bar:** earlier ties'
outcome rates by division class. The gate is `config/baseline_cups_gate.yml`.

**Time:** the terms and the rates for a tie are fitted on ties observable before 1 January of the
year it kicks off in. Season labels are not enough: a cup labelled 2023 can end in May 2024, after
one labelled 2024 has begun.

**A tie past 90 minutes:** its 90' score comes from the goal events (`detail`, then `adatta
results-nt-repair --write`). A pair that met once and still has no 90' score, or one that isn't
level (extra-time goals counted in), was level at 90: a draw for 1X2, left out of the goals
markets. Any other tie without a score is left out and counted.

    uv run python -m adatta.eval.baseline_cups detail     # detail of ties past 90' (requests)
    uv run python -m adatta.eval.baseline_cups prepare    # counts and leakage; scores nothing
    uv run python -m adatta.eval.baseline_cups dev        # once; go or stop
    uv run python -m adatta.eval.baseline_cups holdout    # once, and only after dev passed
"""

from __future__ import annotations

import argparse
import io
import json
import re
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.stats import poisson

from adatta.eval import harness, metrics
from adatta.eval.calibration import check_1x2, line
from adatta.model import dixon_coles as dc

Arr = NDArray[np.float64]

CUPS_FILE = "config/baseline_cups.yml"
GATE_FILE = "config/baseline_cups_gate.yml"
PREFIX = "cups_b"
FINISHED = ("FT", "AET", "PEN")
LATE = ("AET", "PEN")
SAME, HOME_UP, AWAY_UP = "same", "home_higher", "away_higher"
DIVISIONS = (SAME, HOME_UP, AWAY_UP)
GROUP = re.compile(r"group|league stage|regular", re.I)
SUPER = re.compile(r"super|shield|president", re.I)
BOUNDS = (0.0, 2.0)  # of both terms; a fit at a bound is reported
WORKERS = 4
SEED = 20261221


def gate(path: Path | str = GATE_FILE) -> dict[str, Any]:
    out: dict[str, Any] = yaml.safe_load(Path(path).read_text())["baseline_cups_gate"]
    return out


# ------------------------------------------------------------------------ the ties


@dataclass(frozen=True)
class Country:
    """A country with a served baseline league: its bundle and the bundle's leagues."""

    name: str
    family: str
    bundle: str
    leagues: tuple[int, ...]


def tiers() -> dict[int, int]:
    """Provider league id -> its division (1 = top), as the config files give it. Two regional
    second divisions are both 2 (Bosnia, Greece to 2020/21)."""
    from adatta.config import load_competitions

    files = (
        "config/c2_competitions.yml",
        "config/c2_history.yml",
        "config/p6a_competitions.yml",
        "config/p6a_history.yml",
        "config/p6b_competitions.yml",
        "config/p6b_history.yml",
    )
    return {c.league_id: int(c.tier) for f in files if Path(f).exists()
            for c in load_competitions(f)}  # fmt: skip


def countries(session: Any) -> dict[str, Country]:
    """The countries whose bundle has a champion now (C2, waves A and B)."""
    from adatta.config import load_competitions
    from adatta.eval.more_cups import BASELINE_FILES
    from adatta.sim import c2_serve

    of = {c.league_id: c.country for f in BASELINE_FILES for c in load_competitions(f)}
    out: dict[str, Country] = {}
    for fam in c2_serve.families():
        if fam.name not in ("c2", "p6a", "p6b"):
            continue
        conf, bundle_of, _ = fam.served(session)
        for lg, b in bundle_of.items():
            if lg in of:
                out[of[lg]] = Country(of[lg], fam.name, b,
                                      tuple(int(x) for x in conf.bundles[b]))  # fmt: skip
    return out


def cups(known: Sequence[str], path: str = CUPS_FILE) -> dict[int, tuple[str, str]]:
    """Cup league id -> (country, name), for the countries given."""
    from adatta.config import load_competitions

    return {c.league_id: (c.country, c.name) for c in load_competitions(path)
            if c.country in known}  # fmt: skip


def sides(df: pl.DataFrame, tier: dict[int, int]) -> pl.DataFrame:
    """(team, season) -> the bundle league it plays most of its matches in that season."""
    long = pl.concat([df.select("season", "league_id", team="home"),
                      df.select("season", "league_id", team="away")])  # fmt: skip
    return (
        long.group_by("team", "season", "league_id").len()
        .with_columns(div=pl.col("league_id").replace_strict(tier, return_dtype=pl.Int64))
        .sort("team", "season", "len", "div", "league_id",
              descending=[False, False, True, False, False])
        .group_by("team", "season", maintain_order=True).first()
        .select("team", "season", "league_id", "div")
    )  # fmt: skip


def shape(ties: pl.DataFrame, side: pl.DataFrame) -> tuple[pl.DataFrame, Counter[str]]:
    """Ties (match_id, cup_id, season, kickoff, round, status, home, away, hg, ag, role, single)
    -> those between two fitted sides, oriented to the side at home, with each division, the
    division class and stage, and `level` (the pair met once and went past 90 minutes, and the 90'
    score is missing or not level: a draw). Also counts what is left out."""
    swap = pl.col("role") == "swapped"
    t = ties.with_columns(
        home=pl.when(swap).then("away").otherwise("home"),
        away=pl.when(swap).then("home").otherwise("away"),
        hg=pl.when(swap).then("ag").otherwise("hg"),
        ag=pl.when(swap).then("hg").otherwise("ag"),
    )
    home = side.rename({"team": "home", "div": "div_home"})
    away = side.rename({"team": "away", "div": "div_away"}).drop("league_id")
    t = t.join(home, on=["home", "season"], how="inner").join(
        away, on=["away", "season"], how="inner")  # fmt: skip
    known = pl.col("hg").is_not_null() & pl.col("ag").is_not_null()
    # A pair that met once and went past 90 minutes was level at 90, whatever the score says.
    late_one = pl.col("single") & pl.col("status").is_in(LATE)
    wrong = (late_one & known & (pl.col("hg") != pl.col("ag"))).fill_null(False)
    t = t.with_columns(
        level=(late_one & ~known) | wrong,
        corrected=wrong,
        division=pl.when(pl.col("div_home") < pl.col("div_away")).then(pl.lit(HOME_UP))
        .when(pl.col("div_home") > pl.col("div_away")).then(pl.lit(AWAY_UP))
        .otherwise(pl.lit(SAME)),
        stage=pl.when(pl.col("round").str.contains(f"(?i){GROUP.pattern}"))
        .then(pl.lit("group")).otherwise(pl.lit("knockout")),
        year=pl.col("kickoff").dt.year(),
    )  # fmt: skip
    t = t.with_columns(
        [pl.when("level").then(None).otherwise(c).cast(pl.Int64).alias(c) for c in ("hg", "ag")]
    )
    # Both 90' scores, or a level pair; one side's score alone is left out (D151, 2026-12-22).
    keep = (pl.col("hg").is_not_null() & pl.col("ag").is_not_null()) | pl.col("level")
    n = Counter({"both_fitted": t.height, "level": int(t["level"].sum()),
                 "corrected": int(t["corrected"].sum()),
                 "left_out": t.filter(~keep).height})  # fmt: skip
    return t.filter(keep).sort("kickoff", "match_id"), n


def single(met: Sequence[tuple[int, int, int, int, datetime]]) -> list[bool]:
    """For each finished (cup, season, home, away, kickoff): whether that pair met once in the
    cup that season (a fixture the provider lists twice counts once)."""
    seen: dict[tuple[int, int, frozenset[int]], set[datetime]] = {}
    for c, y, h, a, k in met:
        seen.setdefault((c, y, frozenset((h, a))), set()).add(k)
    return [len(seen[(c, y, frozenset((h, a)))]) == 1 for c, y, h, a, _ in met]


def load_ties(session: Any, country: Country, seasons: Sequence[int], lag: float) -> pl.DataFrame:
    """The country's finished cup ties of these seasons only, with their venue role."""
    from sqlalchemy import select

    from adatta.db import models
    from adatta.features import neutral

    M, S, C, R = models.Match, models.Season, models.Competition, models.MatchResult
    ids = {str(k) for k, (c, _) in cups([country.name]).items()}
    rows = session.execute(
        select(M, C.source_ref, S.year, R.home_goals_nt, R.away_goals_nt)
        .join(S, S.season_id == M.season_id).join(C, C.competition_id == S.competition_id)
        .outerjoin(R, (R.match_id == M.match_id) & R.superseded_at.is_(None))
        .where(C.source_ref.in_(ids), S.year.in_(list(seasons)))
    ).all()  # fmt: skip
    finished = [r for r in rows if r[0].status in FINISHED]
    one = single([(int(c), y, m.home_team_id, m.away_team_id, m.kickoff_time)
                  for m, c, y, _, _ in finished])  # fmt: skip
    done = list(zip(finished, one, strict=True))
    league_ids = list(session.scalars(
        select(C.competition_id).where(C.source_ref.in_([str(x) for x in country.leagues]))
    ))  # fmt: skip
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


# ------------------------------------------------------------------------ the fits


def monday(t: datetime) -> datetime:
    d = t.astimezone(UTC)
    return (d - timedelta(days=d.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)


def rate_parts(fit: Any, home: int, away: int, league: int) -> dict[str, float]:
    """The tie's log rates in pieces: base, the home term, the two sides' common part and half
    their gap, so lam = exp(base + home + both + gap) and mu = exp(base + both - gap)."""
    ix = {int(t): i for i, t in enumerate(fit.team_ids)}
    li, p = fit.leagues.index(league), fit.params

    def strength(team: int) -> tuple[float, float]:
        i = ix.get(team)
        if i is None:  # no history in the window: its league's average side, as Fit.matrix
            return float(fit.league_att[li]), float(fit.league_def[li])
        return float(p.attack[i]), float(p.defence[i])

    (ha, hd), (aa, ad) = strength(home), strength(away)
    return {
        "base": float(p.mu + p.mu_league[li]),
        "home_term": float(p.home_league[li]),
        "both": (ha - ad + aa - hd) / 2,
        "gap": (ha - ad - aa + hd) / 2,
        "rho": float(p.rho),
        "n_prior": float(min(fit.n_prior(home), fit.n_prior(away))),
    }


def _modules(family: str) -> tuple[Any, Any]:
    from adatta.eval import c2, p6a, p6b
    from adatta.model import c2_live, p6a_live, p6b_live

    return {"c2": (c2, c2_live), "p6a": (p6a, p6a_live), "p6b": (p6b, p6b_live)}[family]


def _fit(family: str, live: Any, df: pl.DataFrame, leagues: list[int], cfg: Any, at: datetime,
         bundle: str, conf: Any) -> Any:  # fmt: skip
    from adatta.model import c2_live

    if family == "p6b":
        return live.fit_as_of(df, leagues, cfg, at, bundle, conf)
    return c2_live.fit_as_of(df, leagues, cfg, at, bundle)


def work(job: tuple[Country, tuple[int, ...], int]) -> tuple[pl.DataFrame, dict[str, Any]]:
    """One country: its ties of these seasons, each with its rate parts. `job[2]` refits are
    also repeated on only the matches observable at their time (the leakage check)."""
    from adatta.db.session import get_session

    country, seasons, n_check = job
    ev, live = _modules(country.family)
    conf, cfg, leagues = ev.load_config(), live.scoring_config(), list(country.leagues)
    lag = cfg.result_available_after_hours
    with get_session() as session:
        df, _ = ev.load_matches(session, leagues, lag, conf)
        ties = load_ties(session, country, seasons, lag)
        session.rollback()
    t, n = shape(ties, sides(df, tiers()))
    weeks: dict[datetime, list[dict[str, Any]]] = {}
    for r in t.select("match_id", "home", "away", "league_id", "kickoff").iter_rows(named=True):
        weeks.setdefault(monday(r["kickoff"]), []).append(r)
    rng = np.random.default_rng(SEED)
    keys = sorted(weeks)
    pick = set(rng.choice(len(keys), min(n_check, len(keys)), replace=False)) if keys else set()
    rows, no_fit, bad = [], 0, 0
    for i, at in enumerate(keys):
        try:
            fit = _fit(country.family, live, df, leagues, cfg, at, country.bundle, conf)
        except ValueError:  # no league match observable yet
            no_fit += len(weeks[at])
            continue
        if i in pick:
            seen = df.filter(pl.col("kickoff") + timedelta(hours=lag) <= at)
            if "available_at" in seen.columns:
                seen = seen.filter(pl.col("available_at") <= at)
            again = _fit(country.family, live, seen, leagues, cfg, at, country.bundle, conf)
            bad += again.training_hash != fit.training_hash
        rows += [{"match_id": r["match_id"], "as_of": at,
                  **rate_parts(fit, r["home"], r["away"], r["league_id"])}
                 for r in weeks[at]]  # fmt: skip
    goals = max(20, conf.max_goals(country.bundle)) if hasattr(conf, "max_goals") else 20
    parts = pl.DataFrame(rows, schema={"match_id": pl.Int64, "as_of": pl.Datetime("us", "UTC"),
                                       **dict.fromkeys(PARTS, pl.Float64)})  # fmt: skip
    out = t.join(parts, on="match_id", how="inner").with_columns(
        country=pl.lit(country.name), family=pl.lit(country.family),
        max_goals=pl.lit(goals, dtype=pl.Int64))  # fmt: skip
    return out, {"country": country.name, **n, "no_fit": no_fit, "refits": len(keys),
                 "checked": len(pick), "leaks": int(bad)}  # fmt: skip


PARTS = ("base", "home_term", "both", "gap", "rho", "n_prior")


def gather(session: Any, seasons: Sequence[int], checks: int = 0
           ) -> tuple[pl.DataFrame, list[dict[str, Any]]]:  # fmt: skip
    known = countries(session)
    session.rollback()
    each = -(-checks // max(len(known), 1))
    jobs = [(c, tuple(seasons), each) for _, c in sorted(known.items())]
    with ProcessPoolExecutor(WORKERS) as ex:
        got = list(ex.map(work, jobs))
    return pl.concat([g[0] for g in got]).sort("kickoff", "match_id"), [g[1] for g in got]


# ------------------------------------------------------------------------ terms and rates


def rates(d: pl.DataFrame, h: float, s: float) -> tuple[Arr, Arr]:
    base, home, both, gap = (d[c].to_numpy() for c in ("base", "home_term", "both", "gap"))
    return (np.exp(base + h * home + both + s * gap), np.exp(base + both - s * gap))


def _nll(x: Arr, scored: pl.DataFrame, level: pl.DataFrame) -> float:
    lam, mu = rates(scored, x[0], x[1])
    hg, ag, rho = (scored[c].to_numpy() for c in ("hg", "ag", "rho"))
    tau = np.select(
        [(hg == 0) & (ag == 0), (hg == 0) & (ag == 1), (hg == 1) & (ag == 0),
         (hg == 1) & (ag == 1)],
        [1 - lam * mu * rho, 1 + lam * rho, 1 + mu * rho, 1 - rho], 1.0)  # fmt: skip
    ll = poisson.logpmf(hg, lam) + poisson.logpmf(ag, mu) + np.log(np.maximum(tau, dc.TAU_FLOOR))
    total = float(ll.sum())
    if level.height:
        lam, mu = rates(level, x[0], x[1])
        total += float(np.log(dc.draw_mass(lam, mu, level["rho"].to_numpy())).sum())
    return -total


def fit_terms(train: pl.DataFrame) -> tuple[float, float]:
    """(h, s) by the ties' score likelihood; a tie only known to be level gives its draw's."""
    scored, level = train.filter(~pl.col("level")), train.filter(pl.col("level"))
    res = minimize(_nll, np.array([1.0, 1.0]), args=(scored, level), method="L-BFGS-B",
                   bounds=[BOUNDS, BOUNDS])  # fmt: skip
    if not res.success:
        raise RuntimeError(f"terms: {res.message}")
    return float(res.x[0]), float(res.x[1])


def outcome(d: pl.DataFrame) -> NDArray[np.int64]:
    hg, ag = d["hg"].fill_null(0).to_numpy(), d["ag"].fill_null(0).to_numpy()
    return np.where(hg > ag, 0, np.where(hg == ag, 1, 2)).astype(np.int64)


def outcome_rates(train: pl.DataFrame) -> dict[str, Arr]:
    """1X2, over 2.5 and both-to-score rates of the ties given, one added to each count."""
    y = np.bincount(outcome(train), minlength=3)
    g = train.filter(~pl.col("level"))
    over = int(((g["hg"] + g["ag"]) > 2).sum())
    both = int(((g["hg"] > 0) & (g["ag"] > 0)).sum())
    o, b = (over + 1) / (g.height + 2), (both + 1) / (g.height + 2)
    return {"1X2": (y + 1) / (train.height + 3), "OU2.5": np.array([o, 1 - o]),
            "BTTS": np.array([b, 1 - b])}  # fmt: skip


def earlier(d: pl.DataFrame, year: int, lag: float) -> pl.DataFrame:
    """The ties whose result was observable before 1 January of `year`."""
    return d.filter(pl.col("kickoff") + timedelta(hours=lag) <= datetime(year, 1, 1, tzinfo=UTC))


MODELS = ("a1_two_terms", "a1_plain", "division_rates", "plain_rates")
KEEP = ("match_id", "cup_id", "country", "family", "season", "division", "stage", "level", "role",
        "kickoff", "as_of", "n_prior")  # fmt: skip


def score(d: pl.DataFrame, seasons: Sequence[int], lag: float
          ) -> tuple[pl.DataFrame, list[dict[str, Any]]]:  # fmt: skip
    """Every model on the ties of `seasons`, one row each, and each year's fitted terms."""
    out: list[dict[str, Any]] = []
    terms: list[dict[str, Any]] = []
    target = d.filter(pl.col("season").is_in(list(seasons)))
    for year in sorted(target["year"].unique().to_list()):
        train = earlier(d, year, lag)
        h, s = fit_terms(train)
        plain = outcome_rates(train)
        by = {c: outcome_rates(train.filter(pl.col("division") == c)) for c in DIVISIONS}
        now = target.filter(pl.col("year") == year)
        terms.append({"year": year, "trained_on": train.height, "scored": now.height, "h": h,
                      "s": s, "at_bound": any(v in BOUNDS for v in (h, s))})  # fmt: skip
        lam, mu = rates(now, h, s)
        lam1, mu1 = rates(now, 1.0, 1.0)
        y = outcome(now)
        for i, r in enumerate(now.iter_rows(named=True)):
            m, tail = dc.score_matrix(lam[i], mu[i], r["rho"], r["max_goals"])
            m1, _ = dc.score_matrix(lam1[i], mu1[i], r["rho"], r["max_goals"])
            for name, mk, t in (("a1_two_terms", metrics.markets(m), tail),
                                ("a1_plain", metrics.markets(m1), 0.0),
                                ("division_rates", by[r["division"]], 0.0),
                                ("plain_rates", plain, 0.0)):  # fmt: skip
                k = {"1X2": int(y[i])}
                if not r["level"]:
                    o = metrics.outcomes(r["hg"], r["ag"])
                    k |= {"OU2.5": o["OU2.5"], "BTTS": o["BTTS"]}
                p = mk["1X2"]
                out.append({
                    **{c: r[c] for c in KEEP}, "model": name, "outcome": k["1X2"], "tail": t,
                    "p_home": float(p[0]), "p_draw": float(p[1]), "p_away": float(p[2]),
                    "1X2:log_loss": metrics.log_loss(p, k["1X2"]),
                    "1X2:rps": metrics.rps(p, k["1X2"]),
                    **{f"{x}:log_loss": metrics.log_loss(mk[x], k[x]) if x in k else None
                       for x in ("OU2.5", "BTTS")},
                })  # fmt: skip
    return pl.DataFrame(out, infer_schema_length=None), terms


# ------------------------------------------------------------------------ the verdict


def _relative(pred: pl.DataFrame, metric: str, a: str, b: str) -> dict[str, float]:
    r = harness.paired(pred, metric, a, b)
    ref = float(pred.filter(pl.col("model") == b)[metric].drop_nulls().mean())  # type: ignore[arg-type]
    return {**r, "rel": r["mean_diff"] / ref, "ref": ref}


def verdict(pred: pl.DataFrame, g: dict[str, Any]) -> dict[str, Any]:
    """The gate's checks on one window, all ties pooled."""
    a, b = g["model"], g["comparator"]
    checks: list[dict[str, Any]] = []
    for metric in g["metrics"]:
        r = _relative(pred, metric, a, b)
        checks.append({"name": f"{metric} better than {b}", **r, "passed": r["hi"] < 0})
    mine, bar = (pred.filter(pl.col("model") == x).sort("match_id") for x in (a, b))
    cols = ["p_home", "p_draw", "p_away"]
    cal = check_1x2(mine.select(cols).to_numpy(), bar.select(cols).to_numpy(),
                    mine["outcome"].to_numpy(), baseline=True)  # fmt: skip
    for o, c in cal.items():
        checks.append({"name": f"D85 {o}", "line": line(c), "passed": c.spread_ok and c.level_ok})
    segs = []
    for col in g["segments"]:
        for (value,), part in pred.group_by(col):
            for metric in g["segment_metrics"]:
                r = _relative(part, metric, a, b)
                segs.append({"segment": f"{col}={value}", "metric": metric, "n": r["n"],
                             "rel": r["rel"]})  # fmt: skip
    worst = max(segs, key=lambda x: x["rel"])
    checks.append({"name": "no segment worse", "worst": worst,
                   "passed": worst["rel"] <= g["max_segment_rel_worse"]})  # fmt: skip
    tail = float(mine["tail"].max())  # type: ignore[arg-type]
    checks.append({"name": "tail mass", "value": tail, "passed": tail <= g["max_tail"]})
    reported = {f"{x} {m}": _relative(pred, m, x, y) for m in g["metrics"]
                for x, y in ((a, "a1_plain"), (a, "plain_rates"), ("a1_plain", b))}  # fmt: skip
    ways = {"neutral ground": pl.col("role") == "neutral", "side under 10 matches":
            pl.col("n_prior") < 10}  # fmt: skip
    for label, where in ways.items():  # reported, never gated
        part = pred.filter(where)
        if part["match_id"].n_unique() > 1:
            reported[f"{label} {g['metrics'][0]}"] = _relative(part, g["metrics"][0], a, b)
    return {"n": mine.height, "checks": checks, "segments": sorted(segs, key=lambda x: -x["rel"]),
            "reported": reported, "passed": all(c["passed"] for c in checks)}  # fmt: skip


def per_cup(pred: pl.DataFrame, g: dict[str, Any], names: dict[int, tuple[str, str]]
            ) -> list[dict[str, Any]]:  # fmt: skip
    """After a holdout pass: each cup with enough ties on its own log loss against the bar; super
    cups and the rest as one group. Every cup of `names` gets a row."""
    a, b, m = g["model"], g["comparator"], "1X2:log_loss"
    wide = pred.pivot(on="model", index=["match_id", "cup_id"], values=m)
    diff = wide.select("cup_id", d=pl.col(a) - pl.col(b))
    n = dict(diff.group_by("cup_id").len().iter_rows())
    big = {c for c, (_, name) in names.items()
           if n.get(c, 0) >= g["cup_min_ties"] and not SUPER.search(name)}  # fmt: skip
    small = diff.filter(~pl.col("cup_id").is_in(list(big)))["d"]
    group = float(small.mean()) if len(small) else float("nan")  # type: ignore[arg-type]
    out = []
    for c, (country, name) in sorted(names.items()):
        own = float(diff.filter(pl.col("cup_id") == c)["d"].mean()) if c in big else None  # type: ignore[arg-type]
        d = group if own is None else own
        out.append({"cup_id": c, "country": country, "cup": name, "ties": n.get(c, 0),
                    "judged": "group" if own is None else "alone", "diff": d,
                    "serve": bool(d <= 0)})  # fmt: skip
    return out


# ------------------------------------------------------------------------ commands


def _fetch_detail(session: Any, client: Any, seasons: Sequence[int], execute: bool) -> None:
    """The detail of the cups' ties past 90 minutes, or without a 90' score, that lack it: 20 a
    request, across cups."""
    from sqlalchemy import select

    from adatta.adapters import backfill
    from adatta.adapters.api_football import IDS_BATCH_MAX
    from adatta.db import models

    M, S, C = models.Match, models.Season, models.Competition
    R, D = models.MatchResult, models.MatchDetail
    known = countries(session)
    ids: dict[int, int] = {}
    for c in known.values():
        ev, live = _modules(c.family)
        df, _ = ev.load_matches(session, list(c.leagues),
                                live.scoring_config().result_available_after_hours,
                                ev.load_config())  # fmt: skip
        fitted = {(t, y) for t, y, _, _ in sides(df, tiers()).iter_rows()}
        rows = session.execute(
            select(M.match_id, M.source_ref, M.home_team_id, M.away_team_id, S.year)
            .join(S, S.season_id == M.season_id).join(C, C.competition_id == S.competition_id)
            .outerjoin(R, (R.match_id == M.match_id) & R.superseded_at.is_(None))
            .outerjoin(D, D.match_id == M.match_id)
            .where(C.source_ref.in_([str(x) for x in cups([c.name])]), S.year.in_(list(seasons)),
                   D.match_id.is_(None),
                   M.status.in_(LATE) | (M.status.in_(FINISHED) & R.home_goals_nt.is_(None)))
        ).all()  # fmt: skip
        ids |= {int(ref): mid for mid, ref, h, a, y in rows
                if (h, y) in fitted and (a, y) in fitted}  # fmt: skip
    refs = sorted(ids)
    print(f"{len(refs)} ties need detail: {-(-len(refs) // IDS_BATCH_MAX)} requests")
    if not execute:
        return
    session.commit()
    got = 0
    for i in range(0, len(refs), IDS_BATCH_MAX):
        batch = refs[i : i + IDS_BATCH_MAX]
        found = {int(fx["fixture"]["id"]): fx for fx in client.fixtures_by_ids(session, batch)}
        now = datetime.now(UTC)
        for ref in batch:
            backfill.record_detail(session, ids[ref], found.get(ref),
                                   client.last_storage_key or "", now)  # fmt: skip
        session.commit()
        got += len(found)
    print(
        f"{got} returned; {client.requests_made} requests; account ~{client.quota_used_today} today"
    )


def _lag() -> float:
    return float(harness.load_config().result_available_after_hours)


def _parquet(df: pl.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.write_parquet(buf)
    return buf.getvalue()


def manifest(run: str, d: pl.DataFrame, seasons: Sequence[int]) -> dict[str, Any]:
    import hashlib
    import platform
    from importlib.metadata import version

    from adatta.eval.baseline import _git_sha

    ids = d.select("match_id", "hg", "ag").sort("match_id").write_csv().encode()
    return {"run": run, "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "code_sha": _git_sha(), "seasons": list(seasons), "seed": SEED, "ties": d.height,
            "data": hashlib.sha256(ids).hexdigest(), "gate": gate(),
            "python": platform.python_version(),
            "versions": {p: version(p) for p in ("numpy", "polars", "scipy")}}  # fmt: skip


def _run(session: Any, store: Any, window: str, run: str, out: Path) -> dict[str, Any]:
    from adatta.adapters.storage import try_get
    from adatta.eval import holdout as ho
    from adatta.eval.baseline import _git_sha

    g = gate()
    key = f"{PREFIX}/{window}.json"
    if try_get(store, key) is not None:
        raise SystemExit(f"{window} has been judged already ({key}); it is read once")
    dev = list(range(g["terms_from"], max(g["dev_seasons"]) + 1))
    if window == "holdout":
        raw = try_get(store, f"{PREFIX}/dev.json")
        if raw is None or not json.loads(raw)["verdict"]["passed"]:
            raise SystemExit("the holdout opens only after a dev pass (D151)")
        ho.claim(store, run, g["model"], _git_sha(), g["opening"])
        ho.unlock(store, run, g["model"], g["opening"])
        seasons, target = [*dev, *g["holdout_seasons"]], g["holdout_seasons"]
    else:
        seasons, target = dev, g["dev_seasons"]
    d, counts = gather(session, seasons, g["leakage_sample"])
    checked, leaks = sum(c["checked"] for c in counts), sum(c["leaks"] for c in counts)
    if leaks or checked < g["leakage_sample"]:
        raise SystemExit(f"leakage check: {leaks} of {checked} refits changed; nothing scored")
    pred, terms = score(d, target, _lag())
    rep = {"window": window, "terms": terms, "counts": counts,
           "leakage": {"checked": checked, "changed": leaks}, "verdict": verdict(pred, g),
           "manifest": manifest(run, d, seasons)}  # fmt: skip
    if window == "holdout" and rep["verdict"]["passed"]:  # type: ignore[index]
        rep["cups"] = per_cup(pred, g, cups(list(countries(session))))
    store.put(f"{PREFIX}/{run}/{window}.parquet", _parquet(pred))
    store.put(key, json.dumps(rep).encode())
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{window}.json").write_text(json.dumps(rep, indent=1))
    return rep


def show(rep: dict[str, Any]) -> list[str]:
    v = rep["verdict"]
    out = [f"{rep['window']}: {'PASS' if v['passed'] else 'FAIL'} on {v['n']} ties"]
    out += [f"  terms {t['year']}: h {t['h']:.3f}, s {t['s']:.3f} from {t['trained_on']} ties"
            f"{' (at a bound)' if t['at_bound'] else ''}" for t in rep["terms"]]  # fmt: skip
    for c in v["checks"]:
        body = c.get("line") or (
            f"{c['rel']:+.2%} ({c['mean_diff']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}])"
            if "rel" in c else f"{c.get('worst', c.get('value'))}")  # fmt: skip
        out.append(f"  {'pass' if c['passed'] else 'FAIL'}  {c['name']}: {body}")
    out += [f"  reported  {k}: {r['rel']:+.2%} [{r['lo'] / r['ref']:+.2%}, "
            f"{r['hi'] / r['ref']:+.2%}]" for k, r in v["reported"].items()]  # fmt: skip
    out += [
        f"  {'serve' if c['serve'] else 'WITHHELD'}  {c['country']} {c['cup']} "
        f"({c['ties']}, {c['judged']}): {c['diff']:+.4f}"
        for c in rep.get("cups", [])
    ]
    return out


def prepare(session: Any) -> None:
    """Counts by window and the leakage check, on dev and earlier seasons. Scores nothing."""
    g = gate()
    d, counts = gather(session, range(g["terms_from"], max(g["dev_seasons"]) + 1),
                       g["leakage_sample"])  # fmt: skip
    dev = d.filter(pl.col("season").is_in(g["dev_seasons"]))
    total: Counter[str] = Counter()
    for c in counts:
        total.update({k: v for k, v in c.items() if k != "country"})
    finite = bool(np.isfinite(d.select(PARTS).to_numpy()).all())
    print(f"{len(counts)} countries; {d.height} ties, {dev.height} on dev; {dict(total)}")
    print(
        f"rate parts finite: {finite}; under 10 league matches of history on dev: "
        f"{dev.filter(pl.col('n_prior') < 10).height}"
    )
    for col in ("division", "stage", "family", "season", "role"):
        print(f"  dev by {col}: {dict(sorted(dev.group_by(col).len().iter_rows()))}")
    late = dev.filter(pl.col("single") & pl.col("status").is_in(LATE))
    print(
        f"  dev one-match ties past 90': {late.height}, {int(late['level'].sum())} level by rule "
        f"({int(late['corrected'].sum())} with a score that wasn't)"
    )
    years = sorted(dev["year"].unique().to_list())
    print("  training ties by year:", {y: earlier(d, y, _lag()).height for y in years})


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m adatta.eval.baseline_cups")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("detail", help="detail of ties past 90 minutes")
    f.add_argument("--execute", action="store_true", help="make the requests")
    sub.add_parser("prepare", help="counts and leakage; scores nothing")
    for w in ("dev", "holdout"):
        r = sub.add_parser(w, help="judge the window, once")
        r.add_argument("--out", default="reports/baseline_cups")
    args = ap.parse_args(argv)

    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.db.session import get_session

    g = gate()
    with get_session() as session:
        if args.cmd == "detail":
            from adatta.cli import _client

            _fetch_detail(
                session,
                _client() if args.execute else None,
                range(g["terms_from"], max(g["holdout_seasons"]) + 1),
                args.execute,
            )
        elif args.cmd == "prepare":
            prepare(session)
        else:
            run = f"{args.cmd}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
            rep = _run(session, make_store(get_settings()), args.cmd, run, Path(args.out))
            print("\n".join(show(rep)))


if __name__ == "__main__":
    main()
