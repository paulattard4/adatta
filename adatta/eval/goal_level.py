"""D110: the goal level (`adatta.sim.goal_level`) checked on dev, then read live
(docs/PHASE1B_TASKS.md section 10; gate config/goal_level_gate.yml).

    python -m adatta.eval.goal_level dev [--group five|eight]      # local, never on a Monday
    python -m adatta.eval.goal_level read --look 1 --run-id <id>   # once per look

Dev: the five bundles from the production weekly run's cached fits (a missing fit is an
error, never a refit), each 1X2 equal to the run's to 1e-9; the eight C2 top flights from
Phase 1a fitted here as served. W and K come from 2019-2021; 2022-2023 is then scored once.
Read: each match's served T-24h forecast rebuilt from the refit that served it (1X2, O/U 2.5
and BTTS equal to the stored rows), against its adjustment. Metrics only to stdout; match
rows stay local.
"""

from __future__ import annotations

import argparse
import io
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import polars as pl
import yaml
from numpy.typing import NDArray
from sqlalchemy import select
from sqlalchemy.orm import Session

from adatta.adapters.storage import RawStore, try_get
from adatta.db import models
from adatta.eval import c2, harness, metrics
from adatta.eval import calibration as cal
from adatta.eval import derived_markets as dm
from adatta.eval.selection import DEV, HoldoutRefused
from adatta.model import c2_live
from adatta.model import dixon_coles as dc
from adatta.model import team_strength as ts
from adatta.sim import derived, serve
from adatta.sim import goal_level as gl

Arr = NDArray[np.float64]
GATE_FILE = "config/goal_level_gate.yml"
GROUPS = {"five": "bundles", "eight": "c2"}  # group -> its scope in config/derived_markets.yml
SCORED = ("total:crps", "OU2.5:log_loss", "BTTS:log_loss", "1X2:log_loss")
VERDICT = "goal_level/look{}.json"  # a look's verdict in the store (metrics only)


def load_gate(path: str = GATE_FILE) -> dict[str, Any]:
    gate: dict[str, Any] = yaml.safe_load(Path(path).read_text())["goal_level_gate"]
    return gate


def _date(x: str) -> datetime:
    return datetime.fromisoformat(x).replace(tzinfo=UTC)


def bundles_of(group: str) -> dict[str, list[int]]:
    return harness.load_config().bundles if group == "five" else c2.load_config().bundles


# --------------------------------------------------------------------------- one refit


@dataclass(frozen=True)
class Refit:
    """What the level needs of a stored fit, whichever model it is."""

    as_of: datetime
    point: bool
    matrices: Callable[[list[serve.Fixture]], list[Arr]]  # per fixture (draws, n, n)
    expected: Callable[[pl.DataFrame], Arr]  # (matches, draws) expected total goals
    n_prior: Callable[[int], int]  # a team's training matches


def from_draws(draws: serve.Draws, fd: ts.FitData, as_of: datetime, max_goals: int) -> Refit:
    """The production model's draws (the dev fit cache, or a live refit)."""
    tix = {int(t): i for i, t in enumerate(fd.team_ids)}
    lix = {lid: i for i, lid in enumerate(fd.leagues)}
    counts = np.bincount(np.concatenate([fd.home, fd.away]), minlength=len(fd.team_ids))

    def expected(rows: pl.DataFrame) -> Arr:
        lg = np.array([lix[int(x)] for x in rows["league_id"]], dtype=np.int64)
        home, away = (np.array([tix.get(int(t), -1) for t in rows[c]], dtype=np.int64)
                      for c in ("home", "away"))  # fmt: skip
        if not len(lg):
            return np.zeros((0, draws["mu_league"].shape[1]))
        lam, mu_ = ts.rates_from_draws(draws, fd, home, away, lg)
        rho = np.asarray(draws["rho"])
        rho = rho[lg] if rho.ndim == 2 else np.broadcast_to(rho, lam.shape)
        kappa = np.asarray(draws["kappa"])[lg] if "kappa" in draws else np.zeros_like(lam)
        return gl.expected_total(lam, mu_, rho, kappa)

    return Refit(
        as_of, False,
        lambda fx: serve.fixture_matrices(draws, fd, fx, max_goals),
        expected,
        lambda t: int(counts[tix[t]]) if t in tix else 0,
    )  # fmt: skip


def from_fit(fit: c2_live.Fit, max_goals: int) -> Refit:
    """A Phase 1a point fit (the eight)."""
    tix = {int(t): i for i, t in enumerate(fit.team_ids)}

    def expected(rows: pl.DataFrame) -> Arr:
        p, out = fit.params, []
        for h, a, league in rows.select("home", "away", "league_id").iter_rows():
            lg = fit.leagues.index(int(league))
            q = dc.Params(p.mu, p.mu_league, p.home_league,
                          np.append(p.attack, fit.league_att[lg]),
                          np.append(p.defence, fit.league_def[lg]), p.rho, p.shift)  # fmt: skip
            lam, mu_ = q.rates(np.array([tix.get(int(h), -1)]), np.array([tix.get(int(a), -1)]),
                               np.array([lg]))  # fmt: skip
            out.append([float(lam[0] + mu_[0])])
        return np.array(out, dtype=np.float64).reshape(-1, 1)

    return Refit(
        fit.as_of, True,
        lambda fx: [fit.matrix(f.home, f.away, f.league_id, max_goals)[0][None] for f in fx],
        expected,
        fit.n_prior,
    )  # fmt: skip


Pair = tuple[int, int]  # (W days, K)


def levels(refit: Refit, df: pl.DataFrame, league: int, pairs: list[Pair], lag_hours: float
           ) -> dict[Pair, Arr]:  # fmt: skip
    """f per posterior draw for one league at one refit, for each (W, K)."""
    rows = gl.recent(df, league, refit.as_of, max(w for w, _ in pairs), lag_hours)
    exp = refit.expected(rows)
    out = {}
    for w, k in pairs:
        inside = gl.recent(rows.with_row_index("_i"), league, refit.as_of, w, lag_hours)
        goals = float((inside["hg"] + inside["ag"]).sum())
        e = exp[inside["_i"].to_numpy()].sum(axis=0)
        out[(w, k)] = gl.level(goals, e, k, league, refit.as_of, refit.point)
    return out


def leaks(refit: Refit, df: pl.DataFrame, league: int, pair: Pair, lag_hours: float) -> bool:
    """Check 6: whether a level moves when every score not final by the as-of is changed, or
    reads a match that is not final by it."""
    late = pl.col("kickoff") + timedelta(hours=lag_hours) > refit.as_of.astimezone(UTC)
    changed = df.with_columns(hg=pl.when(late).then(99).otherwise(pl.col("hg")))
    a = levels(refit, df, league, [pair], lag_hours)[pair]
    b = levels(refit, changed, league, [pair], lag_hours)[pair]
    read = gl.recent(df, league, refit.as_of, pair[0], lag_hours)
    return not np.array_equal(a, b) or read.filter(late).height > 0


# --------------------------------------------------------------------------- dev refits


Step = tuple[Refit, pl.DataFrame, pl.DataFrame]  # refit, its warm targets, the bundle's frame


def _fixtures(rows: pl.DataFrame) -> list[serve.Fixture]:
    cols = ("match_id", "kickoff", "league_id", "home", "away", "season")
    return [serve.Fixture(int(m), t, int(lg), int(h), int(a), int(s))
            for m, t, lg, h, a, s in rows.select(cols).iter_rows()]  # fmt: skip


def _check_dev(seasons: list[int]) -> None:
    if set(seasons) - set(DEV):
        raise HoldoutRefused(f"seasons {seasons} are not all dev seasons")


def five_steps(bundle: str, leagues: list[int], df: pl.DataFrame, seasons: list[int],
               store: RawStore) -> Iterator[Step]:  # fmt: skip
    """Each weekly refit of the production dev run with its warm targets, from that run's fit
    cache (as `half_split.run_matrices`); every target's 1X2 must equal the run's."""
    from adatta.eval import half_split as hs
    from adatta.model import backtest as bt

    _check_dev(seasons)
    cfg = harness.load_config()
    spec = bt.production_spec(cfg)
    for season in seasons:
        got = bt.fetch_part(store, f"{hs.FT_RUN}/{spec.model_name}_{bundle}_{season}.parquet")
        if not got:
            raise SystemExit(f"run {hs.FT_RUN} has no part for {bundle} {season}")
        ref = pl.concat([pl.read_parquet(io.BytesIO(b)) for _, b in got], how="diagonal_relaxed")
        hashes = ref["config_hash"].unique().to_list()
        if len(hashes) != 1:
            raise SystemExit(f"run {hs.FT_RUN} {bundle} {season}: config hashes {hashes}")
        cols = ("match_id", "as_of", "p_home", "p_draw", "cold_start")
        want = {(int(m), t): (float(h), float(d), bool(c))
                for m, t, h, d, c in ref.select(cols).iter_rows()}  # fmt: skip
        for as_of, tgt, _ in harness.refit_plan(
            df, cfg, [season], spec.every_days, None, spec.grid
        ):
            raw = try_get(store, bt.cache_key(str(hashes[0]), bundle, as_of))
            if raw is None:
                raise SystemExit(f"fit {bundle} {as_of:%Y-%m-%d} is not cached (no refits)")
            draws, _ = bt.decode(raw)
            fd = ts.prepare(df, leagues, as_of, cfg.lookback_days, cfg.result_available_after_hours)
            refit = _checked(from_draws(draws, fd, as_of, cfg.max_goals), want, bundle)
            t = df[tgt]
            warm = [not want[(int(m), as_of)][2] for m in t["match_id"]]
            yield refit, t.filter(pl.Series(warm)), df


def _checked(refit: Refit, want: dict[tuple[int, datetime], tuple[float, float, bool]],
             bundle: str) -> Refit:  # fmt: skip
    """`refit` whose matrices are refused unless each 1X2 equals the dev run's to 1e-9."""

    def matrices(fx: list[serve.Fixture]) -> list[Arr]:
        out = refit.matrices(fx)
        for f, m in zip(fx, out, strict=True):
            p = metrics.markets(m.mean(axis=0))["1X2"]
            w = want[(f.match_id, refit.as_of)]
            if max(abs(p[0] - w[0]), abs(p[1] - w[1])) > 1e-9:
                raise SystemExit(f"{bundle}: match {f.match_id} differs from the dev run's 1X2")
        return out

    return Refit(refit.as_of, refit.point, matrices, refit.expected, refit.n_prior)


def eight_steps(bundle: str, leagues: list[int], df: pl.DataFrame, seasons: list[int]
                ) -> Iterator[Step]:  # fmt: skip
    """Each weekly Phase 1a refit of a C2 bundle, as served, with its warm top-flight targets."""
    _check_dev(seasons)
    cfg = c2_live.scoring_config()
    for season in seasons:
        for as_of, tgt, _ in harness.refit_plan(df, cfg, [season], 7):
            fit = c2_live.fit_as_of(df, leagues, cfg, as_of, bundle)
            t = df[tgt]
            warm = [min(fit.n_prior(int(h)), fit.n_prior(int(a))) >= cfg.min_warmup_matches
                    for h, a in t.select("home", "away").iter_rows()]  # fmt: skip
            yield from_fit(fit, cfg.max_goals), t.filter(pl.Series(warm)), df


# --------------------------------------------------------------------------- fit and score


def fit_pairs(steps: Iterator[Step], pairs: list[Pair], lag_hours: float
              ) -> tuple[dict[Pair, float], int]:  # fmt: skip
    """Per (W, K): the summed log likelihood of the observed total goals; and the matches."""
    out, n = dict.fromkeys(pairs, 0.0), 0
    for refit, targets, df in steps:
        fs = {int(lg): levels(refit, df, int(lg), pairs, lag_hours)
              for lg in targets["league_id"].unique()}  # fmt: skip
        for r, m in zip(targets.iter_rows(named=True), refit.matrices(_fixtures(targets)),
                        strict=True):  # fmt: skip
            blocks, total = gl.block_totals(m), int(r["hg"]) + int(r["ag"])
            for p in pairs:
                pmf = gl.total_pmf(blocks, fs[int(r["league_id"])][p])
                out[p] += float(np.log(max(pmf[total], metrics.EPS)))
            n += 1
    return out, n


def choose(ll: dict[Pair, float]) -> Pair:
    """The best pair; a tie goes to the larger K, then the longer W (the smaller change)."""
    return max(ll, key=lambda p: (ll[p], p[1], p[0]))


@dataclass
class Scored:
    """Today's and the adjusted posterior-mean matrices of the judged matches."""

    ids: list[int] = field(default_factory=list)
    league: list[int] = field(default_factory=list)
    hg: list[int] = field(default_factory=list)
    ag: list[int] = field(default_factory=list)
    f: list[float] = field(default_factory=list)
    today: list[Arr] = field(default_factory=list)
    level: list[Arr] = field(default_factory=list)

    def add(self, r: dict[str, Any], m: Arr, f: Arr) -> None:
        self.ids.append(int(r["match_id"]))
        self.league.append(int(r["league_id"]))
        self.hg.append(int(r["hg"]))
        self.ag.append(int(r["ag"]))
        self.f.append(float(f.mean()))
        self.today.append(m.mean(axis=0))
        self.level.append(gl.adjust(m, f).mean(axis=0))

    def extend(self, o: Scored) -> None:
        for k, v in vars(o).items():
            getattr(self, k).extend(v)

    def subset(self, leagues: set[int]) -> Scored:
        """The matches of `leagues` only (D164: a league judged alone is left out)."""
        keep = [i for i, lg in enumerate(self.league) if lg in leagues]
        return Scored(**{k: [v[i] for i in keep] for k, v in vars(self).items()})

    def metrics(self, mats: list[Arr]) -> dict[str, Arr]:
        rows = [metrics.score_all(m, h, a) for m, h, a in zip(mats, self.hg, self.ag, strict=True)]
        return {k: np.array([r[k] for r in rows]) for k in SCORED}

    def frame(self) -> pl.DataFrame:
        over = {f"{n}_over25": [float(metrics.markets(m)["OU2.5"][0]) for m in mats]
                for n, mats in (("today", self.today), ("level", self.level))}  # fmt: skip
        return pl.DataFrame({"match_id": self.ids, "league_id": self.league, "hg": self.hg,
                             "ag": self.ag, "f": self.f, **over})  # fmt: skip


def score(steps: Iterator[Step], pair: Pair, lag_hours: float, keep: list[tuple[Any, ...]]
          ) -> Scored:  # fmt: skip
    """Each target under `pair`; every (refit, frame, league) goes to `keep` (check 6)."""
    out = Scored()
    for refit, targets, df in steps:
        fs = {}
        for lg in sorted(int(x) for x in targets["league_id"].unique()):
            fs[lg] = levels(refit, df, lg, [pair], lag_hours)[pair]
            keep.append((refit, df, lg))
        for r, m in zip(targets.iter_rows(named=True), refit.matrices(_fixtures(targets)),
                        strict=True):  # fmt: skip
            out.add(r, m, fs[int(r["league_id"])])
    return out


# --------------------------------------------------------------------------- the gate


def paired(a: Arr, b: Arr, level: float) -> dict[str, float]:
    """Mean of a - b relative to b's mean, with a normal interval at `level`."""
    d, base = a - b, float(b.mean())
    z = NormalDist().inv_cdf(0.5 + level / 2)
    half = z * float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
    m = float(d.mean())
    return {"n": len(d), "rel": m / base, "lo": (m - half) / base, "hi": (m + half) / base}


CREDIBLE_ALONE = "credible_alone"  # D164: the live looks' check 4


def _judge_alone(s: Scored, scope: str, gate: dict[str, Any], level: float) -> dict[str, Any]:
    """D164 (owner, 2026-12-27), live looks only: a league fails check 4 only when credibly worse
    (`looks.segment_fails`: over max_league_rel on the point estimate and its paired interval
    at the look's level wholly above 0); a league that fails is judged alone, left out, and the
    group's other checks are judged on the rest. Every league's check 4 is reported."""
    from adatta.eval import looks

    new, old = s.metrics(s.level), s.metrics(s.today)
    league = np.array(s.league)
    c4: list[dict[str, Any]] = []
    dropped: set[int] = set()
    for lg in sorted(set(s.league)):
        for m in gate["league_metrics"]:
            p = paired(new[m][league == lg], old[m][league == lg], level)
            fails = looks.segment_fails(p["rel"], p["lo"], gate["max_league_rel"])
            c4.append({"check": f"4 league {lg} {m}", **p, "pass": not fails})
            dropped |= {lg} if fails else set()
    keep = set(s.league) - dropped
    rest = s.subset(keep)
    if len(rest.ids) < 2:
        return {"n": len(s.ids), "checks": c4, "pass": False,
                "dropped_leagues": sorted(dropped), "judged_leagues": sorted(keep)}  # fmt: skip
    v = judge(rest, scope, {**gate, "league_rule": None}, level, live=True)
    others = [c for c in v["checks"] if not str(c["check"]).startswith("4 ")]
    return {**v, "checks": others + c4, "pass": all(bool(c["pass"]) for c in others),
            "dropped_leagues": sorted(dropped), "judged_leagues": sorted(keep)}  # fmt: skip


def judge(s: Scored, scope: str, gate: dict[str, Any], level: float, live: bool) -> dict[str, Any]:
    """Checks 1-5 (and, live, D85's calibration on over 2.5 and BTTS) for one group; live with
    the gate's `league_rule: credible_alone` (D164), check 4 as `_judge_alone`."""
    if live and gate.get("league_rule") == CREDIBLE_ALONE:
        return _judge_alone(s, scope, gate, level)
    if len(s.ids) < 2:
        raise SystemExit(f"{scope}: {len(s.ids)} matches to judge")
    new, old = s.metrics(s.level), s.metrics(s.today)
    league = np.array(s.league)
    checks: list[dict[str, Any]] = []
    for m in ("total:crps", "OU2.5:log_loss"):
        p = paired(new[m], old[m], level)
        checks.append(
            {"check": f"1 {m}", **p, "pass": p["rel"] < 0 and p["hi"] < gate["max_rel_hi"]}
        )
    mk_new = [metrics.markets(m) for m in s.level]
    mk_old = [metrics.markets(m) for m in s.today]
    gap = max(float(np.abs(a["1X2"] - b["1X2"]).max()) for a, b in zip(mk_new, mk_old, strict=True))
    checks.append({"check": "2 1X2 unchanged", "max_diff": gap, "pass": gap <= gate["x12_tol"]})
    p = paired(new["BTTS:log_loss"], old["BTTS:log_loss"], level)
    checks.append({"check": "3 BTTS:log_loss", **p, "pass": p["rel"] <= 0})
    for lg in sorted(set(s.league)):
        for m in gate["league_metrics"]:
            p = paired(new[m][league == lg], old[m][league == lg], level)
            checks.append({"check": f"4 league {lg} {m}", "n": p["n"], "rel": p["rel"],
                           "pass": p["rel"] <= gate["max_league_rel"]})  # fmt: skip
    y = dm.indicators(s.hg, s.ag)
    pn, po = (dm.probabilities(np.stack(x)) for x in (s.level, s.today))
    for key in sorted(derived.served(scope), key=str):
        ok = ~np.isnan(y[key]).any(axis=1)
        over = key[0] in derived.OVERLAPPING
        a, b = (dm._log_loss(q[key][ok], y[key][ok], over) for q in (pn, po))
        p = paired(a, b, level)
        checks.append({"check": f"5 {derived.market_name(*key)}", "n": p["n"], "rel": p["rel"],
                       "pass": p["rel"] <= gate["max_market_rel"]})  # fmt: skip
    goals = np.array(s.hg) + np.array(s.ag)
    happened = {"OU2.5": goals > 2, "BTTS": (np.array(s.hg) > 0) & (np.array(s.ag) > 0)}
    rates = {}
    for m, hit in happened.items():
        a, b = (np.array([float(x[m][0]) for x in mk]) for mk in (mk_new, mk_old))
        rates[m] = {"level": float(a.mean()), "today": float(b.mean()),
                    "happened": float(hit.mean())}  # fmt: skip
        if live:
            c = cal.calibration_check(a, b, hit.astype(float))
            checks.append({"check": f"D85 {m}", "line": cal.line(c), "pass": c.passed})
    return {"n": len(s.ids), "mean_f": float(np.mean(s.f)),
            "f_range": [float(np.min(s.f)), float(np.max(s.f))], "rates": rates,
            "1X2:log_loss": float(old["1X2:log_loss"].mean()), "checks": checks,
            "pass": all(bool(c["pass"]) for c in checks)}  # fmt: skip


# --------------------------------------------------------------------------- dev


def dev(groups: list[str], out: Path, now: datetime | None = None) -> dict[str, Any]:
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.model import backtest as bt

    if (now or datetime.now(UTC)).weekday() == 0:
        raise SystemExit("no backtest on a Monday (the live refits run): try again tomorrow")
    gate, cfg = load_gate(), harness.load_config()
    lag = cfg.result_available_after_hours
    pairs = [(w, k) for w in gate["grid"]["days"] for k in gate["grid"]["k"]]
    out.mkdir(parents=True, exist_ok=True)
    res: dict[str, Any] = {}
    for group in groups:
        frames = {b: bt._load(ls) for b, ls in bundles_of(group).items()}

        def steps(seasons: list[int], group: str = group, frames: Any = frames) -> Iterator[Step]:
            for b, ls in bundles_of(group).items():
                print(f"{group} {b} {seasons}", flush=True)
                if group == "five":
                    yield from five_steps(b, ls, frames[b], seasons, make_store(get_settings()))
                else:
                    yield from eight_steps(b, ls, frames[b], seasons)

        ll, n = fit_pairs(steps(gate["fit_seasons"]), pairs, lag)
        pair = choose(ll)
        chosen = {"days": pair[0], "k": pair[1], "n": n,
                  "log_lik": {f"W{w} K{k}": v for (w, k), v in ll.items()}}  # fmt: skip
        (out / f"{group}_chosen.json").write_text(json.dumps(chosen, indent=1))  # before scoring
        print(f"{group}: W {pair[0]} days, K {pair[1]} on {n} matches", flush=True)
        used: list[tuple[Any, ...]] = []
        s = score(steps(gate["check_seasons"]), pair, lag, used)
        v = judge(s, GROUPS[group], gate, gate["dev_interval"], live=False)
        rng = np.random.default_rng(gl.SEED)
        pick = rng.choice(len(used), min(gate["leakage_refits"], len(used)), replace=False)
        bad = sum(leaks(used[i][0], used[i][1], used[i][2], pair, lag) for i in pick)
        v["checks"].append({"check": "6 leakage", "refits": len(pick), "leaks": bad,
                            "pass": bad == 0})  # fmt: skip
        v["pass"] = v["pass"] and bad == 0
        res[group] = {"chosen": chosen, **v}
        path = out / group
        path.mkdir(exist_ok=True)
        s.frame().write_parquet(path / "predictions.parquet")  # local only, not in git
        (out / "dev.json").write_text(json.dumps(res, indent=1))
    return res


# --------------------------------------------------------------------------- the live looks


Served = tuple[dict[str, Any], dict[derived.Key, float]]  # component versions, probabilities


def served_rows(session: Session, ids: list[int], milestone: str) -> dict[int, Served]:
    """Per match with a stored forecast at the milestone: (the run's component versions, its
    1X2, O/U 2.5 and BTTS probabilities)."""
    MP, PR = models.MarketProjection, models.ProjectionRun
    out: dict[int, Served] = {}
    for i in range(0, len(ids), 500):
        for mid, mt, line, sel, p, cv in session.execute(
            select(MP.match_id, MP.market_type, MP.line, MP.selection, MP.probability,
                   PR.component_versions)
            .join(PR, PR.projection_run_id == MP.projection_run_id)
            .where(MP.match_id.in_(ids[i : i + 500]), MP.milestone == milestone,
                   MP.market_type.in_(["1X2", "OU", "BTTS"]))
        ):  # fmt: skip
            if mt == "OU" and line != 2.5:
                continue
            out.setdefault(mid, (cv or {}, {}))[1][(mt, line, sel)] = float(p)
    return out


def live_rows(session: Session, store: RawStore, group: str, pair: Pair, gate: dict[str, Any],
              end: datetime) -> tuple[Scored, dict[str, int]]:  # fmt: skip
    """A group's window to `end`: every warm finished league match with a served forecast at
    the milestone, rebuilt from the refit that served it and checked against the stored rows."""
    from adatta.model import backtest as bt

    cfg = harness.load_config() if group == "five" else c2_live.scoring_config()
    lag = cfg.result_available_after_hours
    out, count = Scored(), {"finished": 0, "no_forecast": 0, "cold": 0, "full_model": 0}
    for bundle, leagues in bundles_of(group).items():
        df = bt._load(leagues)
        t = df.filter((pl.col("season") == gate["season"]) & (pl.col("kickoff") < end)
                      & (pl.col("kickoff") >= _date(gate["window_from"])))  # fmt: skip
        if "target" in t.columns:
            t = t.filter(pl.col("target"))
        served = served_rows(session, t["match_id"].to_list(), gate["milestone"])
        refits: dict[int, Refit] = {}
        for r in t.iter_rows(named=True):
            count["finished"] += 1
            cv, probs = served.get(int(r["match_id"]), ({}, {}))
            if bundle not in cv:
                count["no_forecast"] += 1
                continue
            if "full_model" in cv[bundle]:  # D170: served on the full model, not Phase 1a
                count["full_model"] += 1
                continue
            rid = int(cv[bundle]["model_run_id"])
            if rid not in refits:
                refits[rid] = _load_refit(session, store, rid, group, cfg.max_goals)
            refit = refits[rid]
            if min(refit.n_prior(int(r["home"])), refit.n_prior(int(r["away"]))) < (
                cfg.min_warmup_matches
            ):
                count["cold"] += 1
                continue
            m = refit.matrices(_fixtures(t.filter(pl.col("match_id") == r["match_id"])))[0]
            mine = serve.market_draws(m)
            if max(abs(float(mine[k].mean()) - p) for k, p in probs.items()) > 1e-9:
                raise SystemExit(f"{bundle}: match {r['match_id']} differs from its served rows")
            f = levels(refit, df, int(r["league_id"]), [pair], lag)[pair]
            out.add(r, m, f)
    return out, count


def _load_refit(session: Session, store: RawStore, model_run_id: int, group: str,
                max_goals: int) -> Refit:  # fmt: skip
    run = session.get(models.ModelRun, model_run_id)
    if run is None:
        raise SystemExit(f"model_run {model_run_id} is missing")
    if group == "five":
        r = serve.load_refit(store, run)
        return from_draws(r.draws, r.fd, r.as_of, max_goals)
    return from_fit(c2_live.load(store, run), max_goals)


def floor(s: Scored, season: int) -> dict[str, float]:
    """Reported (the policy's floor): the five's served 1X2 against Phase 1a on the weekly
    plan, same matches. The level cannot move it."""
    from adatta.eval import c2_serve
    from adatta.model import backtest as bt

    cfg = harness.load_config()
    sel = cfg.phase1a_selected
    c = cfg.model_copy(update={"refit_every_days": c2_serve.EVERY_DAYS})
    ll: dict[int, float] = {}
    for leagues in cfg.bundles.values():
        p = harness.walk_forward(bt._load(leagues), leagues, c, sel.half_life_days, [season],
                                 ("dixon_coles",), sel.team_prior_sd)  # fmt: skip
        ll |= dict(p.select("match_id", "1X2:log_loss").iter_rows())
    ok = np.array([i in ll for i in s.ids])
    ours = s.metrics(s.today)["1X2:log_loss"][ok]
    return paired(ours, np.array([ll[i] for i in s.ids if i in ll]), 0.95)


def read(look: int, run_id: str, out: Path, now: datetime | None = None) -> dict[str, Any]:
    """One look, once: the groups in the gate file, less any that passed look 1."""
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.db.session import get_session
    from adatta.eval import holdout as ho
    from adatta.eval.baseline import _git_sha

    gate = load_gate()
    g = gate["looks"][look]
    if (now or datetime.now(UTC)).date() <= _date(g["opens_after"]).date():
        raise SystemExit(f"D110's look {look} is read once, after {g['opens_after']}")
    groups = dict(gate["groups"])
    if not groups:
        raise SystemExit("no group passed D110's dev check: nothing to read")
    store = make_store(get_settings())
    if look > 1:
        raw = try_get(store, VERDICT.format(1))
        if raw is None:
            raise SystemExit("D110's look 1 comes first")
        done = {k for k, v in json.loads(raw)["verdicts"].items() if v["pass"]}
        groups = {k: v for k, v in groups.items() if k not in done}
        if not groups:
            raise SystemExit("every group passed look 1: nothing to read")
    ho.claim(store, run_id, "goal_level", _git_sha(), opening=f"goal_level_{look}")
    verdicts: dict[str, Any] = {}
    out.mkdir(parents=True, exist_ok=True)
    with get_session() as session:
        for group, p in groups.items():
            s, count = live_rows(session, store, group, (int(p["days"]), int(p["k"])), gate,
                                 _date(g["to"]))  # fmt: skip
            v = judge(s, GROUPS[group], gate, g["interval"], live=True)
            verdicts[group] = {**v, "counts": count}
            if group == "five":
                verdicts[group]["floor_1x2_vs_phase1a"] = floor(s, gate["season"])
            (out / group).mkdir(exist_ok=True)
            s.frame().write_parquet(out / group / "predictions.parquet")  # local only
        session.rollback()
    res = {"decision": gate["decision"], "look": look, "run_id": run_id, "verdicts": verdicts}
    text = json.dumps(res, indent=1)
    (out / "verdict.json").write_text(text)
    store.put(VERDICT.format(look), text.encode())
    return res


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m adatta.eval.goal_level")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dev", help="choose W and K on 2019-2021, check on 2022-2023")
    d.add_argument("--group", choices=sorted(GROUPS))
    d.add_argument("--out", default="reports/goal_level/dev")
    r = sub.add_parser("read", help="one live look, once, after its date")
    r.add_argument("--look", type=int, choices=(1, 2), required=True)
    r.add_argument("--run-id", required=True)
    r.add_argument("--out", default="reports/goal_level/read")
    args = ap.parse_args()
    if args.cmd == "dev":
        groups = [args.group] if args.group else list(GROUPS)
        res = dev(groups, Path(args.out) / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    else:
        res = read(args.look, args.run_id, Path(args.out) / f"look{args.look}_{args.run_id}")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
