"""Read model behind the dashboard: fixture browser (spec §16.2) and match projection view
(§16.3). Read-only; reads Postgres and the stored refit draws, never odds (docs/
DASHBOARD_TASKS.md). Published numbers come from `market_projection`; the correct-score
matrix and the decomposition are recomputed from the refit that produced the latest milestone
and checked against it (§11.2), so the page cannot show a matrix the projection didn't use."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from scipy.stats import poisson
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from adatta.adapters.normalize import SOURCE_ID
from adatta.adapters.storage import RawStore
from adatta.api import lineups as al
from adatta.api import schemas as sc
from adatta.config import load_competitions
from adatta.db import models
from adatta.model.team_strength import FitData, rates_from_draws
from adatta.sim import derived, serve
from adatta.sim import half_serve as hsv

Arr = NDArray[np.float64]
TIER = "weekly"  # every bundle refits weekly for now (D11, §12.1)
SHOWN_GOALS = 6  # heatmap cells 0..6 per side; the rest is reported as one mass
COHERENCE_TOL = 1e-9
QUANTILES = serve.INTERVAL

UNAVAILABLE = [
    sc.Unavailable(panel="Player projections",
                   reason="The lineup offset failed on dev (D40); scorer forecasts (P3-e) are "
                          "not shown before their live verdict."),
]  # fmt: skip
NO_EDGE = ("Shown once a forecast published before kickoff has bookmakers' prices to set it "
           "against; odds never feed the model.")  # fmt: skip
# D95: the override drawer (adatta/api/overrides.py) replaced the "Override" entry; D96
# dropped "Knockout": cup ties are forecast (Stage A) and have their tie strip (D94)


def _utc(t: datetime) -> datetime:
    return t if t.tzinfo else t.replace(tzinfo=UTC)


def _prob(x: Arr) -> sc.Prob:
    lo, hi = np.quantile(x, QUANTILES)
    return sc.Prob(p=float(x.mean()), lo=float(lo), hi=float(hi))


# --------------------------------------------------------------------------- draws


@dataclass
class Context:
    """What every view needs: bundles, champion name, truncation, and a refit cache."""

    bundles: dict[str, list[int]]
    model_name: str
    max_goals: int
    store: RawStore
    loader: Callable[[RawStore, models.ModelRun], serve.Refit] = serve.load_refit
    _refits: dict[int, serve.Refit] | None = None
    _national: dict[int, dict[str, Any]] | None = None
    _shares: dict[int, hsv.Share] | None = None

    def share(self, run: models.ModelRun) -> hsv.Share:
        """A production share refit's draws (P3b-2), loaded once per process."""
        if self._shares is None:
            self._shares = {}
        if run.model_run_id not in self._shares:
            self._shares[run.model_run_id] = hsv.load_share(self.store, run)
        return self._shares[run.model_run_id]

    def national_draws(self, run: models.ModelRun) -> dict[str, Any]:
        """A national live refit's stored draws, loaded once per process."""
        from adatta.model import national_live

        if self._national is None:
            self._national = {}
        if run.model_run_id not in self._national:
            self._national[run.model_run_id] = national_live.load(self.store, run)
        return self._national[run.model_run_id]

    def refit(self, run: models.ModelRun) -> serve.Refit:
        """A refit's draws, loaded once per process (they never change once written)."""
        if self._refits is None:
            self._refits = {}
        if run.model_run_id not in self._refits:
            self._refits[run.model_run_id] = self.loader(self.store, run)
        return self._refits[run.model_run_id]

    @property
    def league_bundle(self) -> dict[int, str]:
        """Provider id -> bundle, for the bundle leagues and their cups (Stage A's 90' cup
        forecasts are served from the bundle's refit)."""
        out = {lid: b for b, ls in self.bundles.items() for lid in ls}
        cups = self.cups | self.pending_cups  # D130: pending cups are listed with a reason
        return out | {c: b for c, b in cups.items() if b in self.bundles}

    @property
    def cups(self) -> dict[int, str]:
        """The served cups: the five, and D130's once their dev check passes."""
        from adatta.eval import more_cups
        from adatta.features import cup_ties

        return cup_ties.cup_bundles() | more_cups.served()

    @property
    def pending_cups(self) -> dict[int, str]:
        """D130's captured cups that are not served (listed, never forecast)."""
        from adatta.eval import more_cups

        served = more_cups.served()
        return {c: b for c, b in more_cups.cups().items() if c not in served}


def horizon_weeks(fd: FitData, kickoff: datetime) -> int:
    """Weeks from the refit's last training step to kickoff, as `serve.project` uses."""
    return max((kickoff - fd.start).days // 7 - (fd.n_steps - 1), 0)


def decompose(d: serve.Draws, fd: FitData, fx: serve.Fixture
              ) -> dict[str, list[tuple[str, Arr]]]:  # fmt: skip
    """Per-draw additive terms of log lambda for each side (§13.1). Mirrors
    `rates_from_draws` term by term; the test holds exp(sum) equal to it per draw."""
    if "delta" in d:
        raise ValueError("D16 shifts are not served; the champion has none")
    tix = {int(t): i for i, t in enumerate(fd.team_ids)}
    lg = {lid: i for i, lid in enumerate(fd.leagues)}[fx.league_id]
    h, a = tix.get(fx.home, -1), tix.get(fx.away, -1)
    att, dfn = d["attack_last"], d["defence_last"]
    h_t = d["h_team"] * d["sigma_home"]
    zeros = np.zeros(att.shape[1])
    recent = fd.step > fd.step.max() - 52
    members = np.unique(np.concatenate([fd.home[recent & (fd.league == lg)],
                                        fd.away[recent & (fd.league == lg)]]))  # fmt: skip
    hz = horizon_weeks(fd, fx.kickoff)

    def team(t: int) -> tuple[Arr, Arr, Arr, Arr]:
        if t < 0:
            return att[members].mean(0), dfn[members].mean(0), zeros, zeros
        form = (np.asarray(d["phi"] ** hz * d["form_last"][t] / np.sqrt(2.0))
                if "form_last" in d else zeros)  # fmt: skip
        return att[t], dfn[t], h_t[t], form

    a_h, d_h, ht, f_h = team(h)
    a_a, d_a, _, f_a = team(a)
    base = np.asarray(d["mu_league"][lg])
    home = [("League baseline", base), ("Home advantage (league)", np.asarray(d["h_league"][lg])),
            ("Home advantage (team)", ht), ("Attack", a_h), ("Opponent defence", -d_a),
            ("Form", f_h - f_a)]  # fmt: skip
    away = [("League baseline", base), ("Attack", a_a), ("Opponent defence", -d_h),
            ("Form", f_a - f_h)]  # fmt: skip
    if "form_last" not in d:  # the model has no form term: leave it out rather than show 0
        home, away = home[:-1], away[:-1]
    return {"home": home, "away": away}


def _term(name: str, x: Arr) -> sc.Term:
    lo, hi = np.quantile(x, QUANTILES)
    return sc.Term(term=name, mean=float(x.mean()), lo=float(lo), hi=float(hi))


@dataclass
class Recomputed:
    matrix: sc.ScoreMatrix
    decomposition: list[sc.Decomposition]
    markets: dict[tuple[str, float | None, str], Arr]
    draws: Arr  # (draws, n, n) score matrices, for the half split (P3b-2)


def recompute(refit: serve.Refit, fx: serve.Fixture, names: tuple[str, str], max_goals: int,
              lineup: tuple[Arr, Arr] | None = None) -> Recomputed:  # fmt: skip
    """Matrix, markets and decomposition of one fixture from one refit's draws, exactly as
    `serve.project` computes the published rows. `lineup` (D133): a J-served forecast's
    per-draw offsets on the listed sides' log rates (`serve.lineup_offset`)."""
    d, fd = refit.draws, refit.fd
    tix = {int(t): i for i, t in enumerate(fd.team_ids)}
    lg = {lid: i for i, lid in enumerate(fd.leagues)}[fx.league_id]
    at = replace(fx, home=fx.away, away=fx.home, swapped=False) if fx.swapped else fx
    off = None
    if lineup is not None:
        oh, oa = (lineup[1], lineup[0]) if fx.swapped else lineup  # to the sides as scored
        off = (np.asarray(oh)[None, :], np.asarray(oa)[None, :])
    lam, mu_ = rates_from_draws(
        d, fd, np.array([tix.get(at.home, -1)]), np.array([tix.get(at.away, -1)]),
        np.array([lg]), horizon=np.array([horizon_weeks(fd, fx.kickoff)]), offset=off,
    )  # fmt: skip
    rho = np.asarray(d["rho"])
    rho_k = rho[lg] if rho.ndim == 2 else rho
    kappa = np.asarray(d["kappa"])[lg] if "kappa" in d else np.zeros_like(lam[0])
    m = serve.score_matrices(lam[0], mu_[0], rho_k, kappa, max_goals)
    parts = decompose(d, fd, at)
    if off is not None:
        parts = {
            "home": [*parts["home"], ("lineup", off[0][0])],
            "away": [*parts["away"], ("lineup", off[1][0])],
        }
    if fx.swapped:  # back to the listed orientation (rows = the listed home side's goals)
        m = m.transpose(0, 2, 1)
        lam, mu_ = mu_, lam
        parts = {"home": parts["away"], "away": parts["home"]}
    k = SHOWN_GOALS + 1
    cells = [[_prob(m[:, i, j]) for j in range(k)] for i in range(k)]
    rest = 1.0 - m[:, :k, :k].sum(axis=(1, 2))
    tail = 1.0 - poisson.cdf(max_goals, lam[0]) * poisson.cdf(max_goals, mu_[0])
    matrix = sc.ScoreMatrix(max_shown=SHOWN_GOALS, cells=cells, rest=_prob(rest),
                            tail_mass=float(tail.mean()), max_goals=max_goals)  # fmt: skip
    dec = []
    for side, team, rate, t in (("home", names[0], lam[0], fx.home),
                                ("away", names[1], mu_[0], fx.away)):  # fmt: skip
        terms = parts[side]
        total = np.sum([x for _, x in terms], axis=0)
        dec.append(sc.Decomposition(
            side=side, team=team, cold_start=t not in tix,
            terms=[_term(n, x) for n, x in terms], log_rate=_term("log λ", total),
            goals=_prob(rate),
        ))  # fmt: skip
    # every served selection, D81's derived markets included, so the coherence check covers
    # every stored row
    markets = {**serve.market_draws(m), **derived.probs(m)}
    return Recomputed(matrix=matrix, decomposition=dec, markets=markets, draws=m)


def _half(session: Session, ctx: Context, m: MatchRow, fx: serve.Fixture, rc: Recomputed,
          last: sc.Milestone) -> tuple[sc.Coherence | None, str | None]:  # fmt: skip
    """P3b-2 (d): the half markets of the latest milestone recomputed from its Layer 2 refit
    and share refit and checked against the stored rows; or why there are none."""
    stored = [s for s in last.selections if s.market in hsv.MARKETS]
    if not stored:
        if m.tier == "cup" or not (m.round or "").startswith("Regular Season"):
            return None, "Half-time markets are forecast for league matches only."
        season = session.get(models.Season, m.season_id)
        year = season.year if season is not None else None
        if year is None or not hsv.in_scope(session, {(m.league_id, year)}):
            return None, "No half-time data for this league-season, so no half-time forecast."
        return None, ("No half-time forecast at this milestone: there was no usable share "
                      "refit, or it was made before half-time markets were served.")  # fmt: skip
    pr = session.get(models.ProjectionRun, last.projection_run_id)
    cv = (pr.component_versions or {}).get(serve.HALF_KEY, {}) if pr is not None else {}
    run = session.get(models.ModelRun, cv["model_run_id"]) if "model_run_id" in cv else None
    if run is None:
        return sc.Coherence(milestone=last.milestone, coherent=False,
                            max_abs_diff=1.0), None  # no share refit recorded  # fmt: skip
    share = ctx.share(run)
    ph, pa = share.sides(fx.league_id, fx.home, fx.away)
    n = len(rc.draws)
    half = hsv.draw_markets(rc.draws, hsv.pair(ph, n), hsv.pair(pa, n))
    diff = max(abs(float(half[(s.market, s.line, s.selection)].mean()) - s.prob.p)
               if (s.market, s.line, s.selection) in half else 1.0
               for s in stored)  # fmt: skip
    return sc.Coherence(milestone=last.milestone, coherent=diff <= COHERENCE_TOL,
                        max_abs_diff=diff), None  # fmt: skip


# --------------------------------------------------------------------------- queries


@dataclass
class MatchRow:
    match_id: int
    kickoff: datetime
    status: str
    round: str | None
    league_id: int
    competition_id: int
    competition: str
    country: str
    level: str
    tier: str  # competition tier: "1", "2", "cup", "national" (config/competitions.yml)
    source_ref: str  # the provider's fixture id
    season_id: int
    home_id: int
    away_id: int
    home: str
    away: str
    team_level: str
    venue_id: int | None


def competition_order(country: str, tier: str, name: str) -> tuple[str, int, int, str]:
    """Lists of competitions: by country, then numbered tiers in order (1 before 2), then
    cups, then national-team competitions, then anything else; name breaks ties."""
    if tier.isdigit():
        return (country, 0, int(tier), name)
    return (country, {"cup": 1, "national": 2}.get(tier, 3), 0, name)


def _matches(session: Session, ctx: Context, where: list[Any], national: bool = False,
             leagues: list[int] | None = None) -> list[MatchRow]:  # fmt: skip
    """The bundle leagues' (and their cups') matches, with `national` those of the
    national-team competitions (Stage D), with `leagues` those leagues' (C2, D54)."""
    M, S, C, T = models.Match, models.Season, models.Competition, models.Team
    H, A = T.__table__.alias("h"), T.__table__.alias("a")
    refs = [str(x) for x in (ctx.league_bundle if leagues is None else leagues)]
    scope = C.is_national.is_(True) if national else C.source_ref.in_(refs)
    rows = session.execute(
        select(M.match_id, M.kickoff_time, M.status, M.round, C.source_ref, C.competition_id,
               C.name, C.country, C.level, M.season_id, M.home_team_id, M.away_team_id,
               H.c.name, A.c.name, H.c.team_level, M.venue_id, C.tier, M.source_ref)
        .join(S, S.season_id == M.season_id)
        .join(C, C.competition_id == S.competition_id)
        .join(H, H.c.team_id == M.home_team_id)
        .join(A, A.c.team_id == M.away_team_id)
        .where(C.source_id == SOURCE_ID, scope, *where)
        .order_by(M.kickoff_time, M.match_id)
    ).all()  # fmt: skip
    return [MatchRow(match_id=r[0], kickoff=_utc(r[1]), status=r[2], round=r[3],
                     league_id=int(r[4]), competition_id=r[5], competition=r[6], country=r[7],
                     level=r[8], season_id=r[9], home_id=r[10], away_id=r[11], home=r[12],
                     away=r[13], team_level=r[14], venue_id=r[15], tier=r[16],
                     source_ref=r[17])
            for r in rows]  # fmt: skip


def _cup_reasons(session: Session, ctx: Context, ids: list[int]) -> dict[int, str]:
    """Why a cup tie is not forecast (a side outside the bundle, a swapped venue, or, D130, a
    cup not served yet)."""
    if not ids:
        return {}
    out = {t.match_id: t.reason for t in serve.cup_ties(session, ctx.cups, ctx.bundles,
                                                        match_ids=ids) if t.reason}  # fmt: skip
    pending = ctx.pending_cups
    if pending:
        from adatta.eval import more_cups

        M, S, C = models.Match, models.Season, models.Competition
        for i in range(0, len(ids), 500):
            for mid, ref in session.execute(
                select(M.match_id, C.source_ref).join(S, S.season_id == M.season_id)
                .join(C, C.competition_id == S.competition_id)
                .where(M.match_id.in_(ids[i : i + 500]),
                       C.source_ref.in_([str(c) for c in pending]))
            ):  # fmt: skip
                out[mid] = more_cups.pending_reason(int(ref)) or ""
    return out


HEADLINE_MARKETS = ("1X2", "OU", "BTTS")  # all a list row reads (every milestone has its 1X2)


def _projections(session: Session, ids: list[int], markets: tuple[str, ...] | None = None
                 ) -> dict[int, dict[str, list[models.MarketProjection]]]:  # fmt: skip
    MP = models.MarketProjection
    out: dict[int, dict[str, list[models.MarketProjection]]] = {}
    only = [] if markets is None else [MP.market_type.in_(markets)]
    for i in range(0, len(ids), 500):
        for r in session.scalars(select(MP).where(MP.match_id.in_(ids[i : i + 500]), *only)):
            out.setdefault(r.match_id, {}).setdefault(r.milestone, []).append(r)
    return out


def _published_order(by_ms: dict[str, list[models.MarketProjection]]) -> list[str]:
    """Milestones in the order they were published (D41: a refit milestone can fall between
    the timed ones). Each (match, milestone) is written by one projection run, and run ids
    increase with time."""
    return sorted(by_ms, key=lambda ms: min(r.projection_run_id for r in by_ms[ms]))


def _latest_milestone(by_ms: dict[str, list[models.MarketProjection]]) -> str:
    return _published_order(by_ms)[-1]


def _runs_behind(session: Session, written: dict[int, tuple[int, str]],
                 lineups: dict[int, dict[str, Any]] | None = None
                 ) -> dict[int, models.ModelRun]:  # fmt: skip
    """Per match {match: (projection run id, bundle)}, the refit that produced its forecast
    (the projection run's model_run_id for the bundle). Read together: a query a match is
    most of the fixture list's time on a remote database."""
    PR, MR = models.ProjectionRun, models.ModelRun
    versions = {int(i): v or {} for i, v in session.execute(
        select(PR.projection_run_id, PR.component_versions)
        .where(PR.projection_run_id.in_({p for p, _ in written.values()})))}  # fmt: skip
    ids = {m: versions.get(p, {}).get(b, {}).get("model_run_id") for m, (p, b) in written.items()}
    if lineups is not None:  # D133: a J-served forecast's lineup inputs
        for m, (p, b) in written.items():
            got = (versions.get(p, {}).get(b, {}).get(serve.LINEUP_KEY) or {}).get(str(m))
            if got is not None:
                lineups[m] = got
    runs = {r.model_run_id: r for r in session.scalars(
        select(MR).where(MR.model_run_id.in_({i for i in ids.values() if i is not None})))
        } if written else {}  # fmt: skip
    return {m: runs[i] for m, i in ids.items() if i in runs}


def _p(r: models.MarketProjection) -> sc.Prob:
    lo, hi = r.interval_lo, r.interval_hi
    if lo is None or hi is None:
        raise ValueError(f"projection {r.projection_id} has no interval")  # never shown bare
    return sc.Prob(p=r.probability, lo=lo, hi=hi)


# D81 Part 2: the market switcher's groups (beside "main": 1X2, O/U 2.5, BTTS), each the
# served selections of these market types; correct score and HT/FT keep their likeliest few
MARKET_GROUPS: dict[str, tuple[str, ...]] = {
    "goals": ("OU",), "half": ("HT1X2", "HTFT", "HTOU"), "score": ("SCORE",),
    "result": ("DC", "DNB", "AH", "EH"), "team": ("TTH", "TTA", "CLEANH", "CLEANA"),
}  # fmt: skip
GROUP_TOP = {"SCORE": 3, "HTFT": 3}


def _baseline(p: sc.Prob) -> bool:
    """A baseline (point-fit) forecast: shown as one number, or with D157's drift range. Bets
    and Edge class it as before the ranges were shown."""
    return p.point or p.drift


def _edge_interval(p: models.MarketProjection) -> tuple[float | None, float | None]:
    """The range Edge reads: none for D157's drift ranges (Bets and Edge stay on the single
    numbers, as before they were shown)."""
    if p.interval_kind == "drift":
        return None, None
    return p.interval_lo, p.interval_hi


def _any_p(r: models.MarketProjection) -> sc.Prob:
    """A stored probability with its interval, or as the point forecast it is (C2, D54)."""
    if r.interval_lo is None or r.interval_hi is None:
        return sc.Prob(p=r.probability, point=True)
    return sc.Prob(p=r.probability, lo=r.interval_lo, hi=r.interval_hi,
                   drift=r.interval_kind == "drift")  # D157 served  # fmt: skip


def group_selections(rows: list[models.MarketProjection], group: str,
                     top: bool = True) -> list[sc.Selection]:  # fmt: skip
    """One milestone's selections of a switcher group, in the group's market order (lines
    ascending); correct score and HT/FT their likeliest GROUP_TOP (with `top`; the bets
    page takes every one), "other" left out."""
    types = MARKET_GROUPS[group]
    keep = [r for r in rows if r.market_type in types
            and not (r.market_type == "SCORE" and r.selection == "other")]  # fmt: skip
    out: list[models.MarketProjection] = []
    for mk in types:
        mine = [r for r in keep if r.market_type == mk]
        if mk in GROUP_TOP:
            mine = sorted(mine, key=lambda r: -r.probability)[: GROUP_TOP[mk] if top else None]
        else:
            mine = sorted(mine, key=lambda r: r.line if r.line is not None else 0.0)
        out += mine
    return [sc.Selection(market=r.market_type, line=r.line, selection=r.selection,
                         prob=_any_p(r), status=r.status) for r in out]  # fmt: skip


def add_market(sels: list[sc.Selection], quotes: dict[tuple[str, float | None, str], Any],
                line: sc.MarketLine | sc.PlayedMarket | None) -> list[sc.Selection]:  # fmt: skip
    """The bookmakers beside each selection: odds_summary's quote, or for over/under 2.5 the
    main market line's (odds_snapshot). Never a model input."""
    out = []
    for s in sels:
        q = quotes.get((s.market, s.line, s.selection))
        if q is None and (s.market, s.line) == ("OU", 2.5) and line is not None \
                and line.over25 is not None and s.selection in line.prices:  # fmt: skip
            pr = line.prices[s.selection]
            q = sc.SelectionMarket(p=line.over25 if s.selection == "over" else 1 - line.over25,
                                   mean=pr.mean, best=pr.best, books=pr.bookmakers)  # fmt: skip
        out.append(s.model_copy(update={"mkt": q}) if q is not None else s)
    return out


def biggest_gap(sels: list[sc.Selection]) -> sc.Selection | None:
    """The selection we rate furthest above the market (the bets page's rule: a tie goes to
    our likelier one); None if none is above it."""
    above = [(s.prob.p - s.mkt.p, s.prob.p, i) for i, s in enumerate(sels)
             if s.mkt is not None and s.prob.p > s.mkt.p]  # fmt: skip
    return sels[max(above)[2]] if above else None


def group_rows(session: Session, wanted: dict[int, str], group: str, top: bool = True
               ) -> dict[int, list[sc.Selection]]:  # fmt: skip
    """{match: milestone} -> that milestone's selections of the group (one query, only the
    group's market types); `top` as `group_selections`."""
    MP = models.MarketProjection
    rows: dict[int, list[models.MarketProjection]] = {}
    ids = list(wanted)
    for i in range(0, len(ids), 500):
        for r in session.scalars(
            select(MP).where(
                MP.match_id.in_(ids[i : i + 500]), MP.market_type.in_(MARKET_GROUPS[group])
            )
        ):
            if r.milestone == wanted[r.match_id]:
                rows.setdefault(r.match_id, []).append(r)
    return {mid: group_selections(rs, group, top) for mid, rs in rows.items()}


def _headline(ms: str, rows: list[models.MarketProjection],
              p: Callable[[models.MarketProjection], sc.Prob] = _p) -> sc.Headline:  # fmt: skip
    """The 1X2 of a milestone, with over/under 2.5 and both teams score where published."""
    x = {r.selection: p(r) for r in rows if r.market_type == "1X2"}
    two = {
        (r.market_type, r.selection): r
        for r in rows
        if (r.market_type, r.line, r.selection) in (("OU", 2.5, "over"), ("BTTS", None, "yes"))
    }
    over, btts = two.get(("OU", "over")), two.get(("BTTS", "yes"))
    return sc.Headline(milestone=ms, home=x["home"], draw=x["draw"], away=x["away"],
                       over25=None if over is None else p(over),
                       btts=None if btts is None else p(btts))  # fmt: skip


def _capabilities(session: Session, season_ids: set[int]
                  ) -> dict[int, list[models.CompetitionSourceCapability]]:  # fmt: skip
    CSC = models.CompetitionSourceCapability
    out: dict[int, list[models.CompetitionSourceCapability]] = {s: [] for s in season_ids}
    for r in session.scalars(select(CSC).where(CSC.season_id.in_(season_ids),
                                               CSC.valid_to.is_(None))
                             .order_by(CSC.capability)):  # fmt: skip
        out[r.season_id].append(r)
    return out


def _cap_view(rows: list[models.CompetitionSourceCapability]) -> list[sc.Capability]:
    return [sc.Capability(capability=r.capability, status=r.status, coverage=r.coverage_ratio)
            for r in rows]  # fmt: skip


def _champion(session: Session, model_name: str) -> models.ModelRun | None:
    MR = models.ModelRun
    return session.scalars(
        select(MR).where(MR.model_name == model_name, MR.status == "champion")
        .order_by(MR.model_run_id.desc())
    ).first()  # fmt: skip


def _freshness(bundle: str, run: models.ModelRun | None, now: datetime) -> sc.Freshness:
    if run is None or run.as_of is None:
        return sc.Freshness(tier=TIER, bundle=bundle, model_run_id=None, refit_as_of=None,
                            age_days=None, gates_pass=None, stale=True)  # fmt: skip
    as_of = _utc(run.as_of)
    age = (now - as_of) / timedelta(days=1)
    return sc.Freshness(tier=TIER, bundle=bundle, model_run_id=run.model_run_id,
                        refit_as_of=as_of, age_days=round(age, 2), gates_pass=run.status == "ok",
                        stale=now - as_of > serve.STALE_AFTER)  # fmt: skip


# --------------------------------------------------------------------------- confidence

# One checklist for every competition (owner, 2026-11-27): the same components in the same
# order, differing only in status. "Model" first, then the six of §13.2.
CHECKLIST = ("model", "history", "capability", "lineup", "cross_league", "stability",
             "freshness")  # fmt: skip
# Left out where it says nothing: cross_league when both sides play in the match's own league
# (owner, 2026-12-16).
OPTIONAL = frozenset({"cross_league"})


def checklist(parts: list[sc.Component]) -> list[sc.Component]:
    """The components in CHECKLIST order; refuses a missing (unless OPTIONAL), extra or
    repeated one."""
    by = {c.key: c for c in parts}
    if len(by) != len(parts) or not set(CHECKLIST) - OPTIONAL <= set(by) <= set(CHECKLIST):
        raise ValueError(f"confidence components {[c.key for c in parts]} != {CHECKLIST}")
    return [by[k] for k in CHECKLIST if k in by]


@lru_cache(maxsize=1)
def _warmup() -> int:
    """§13.2's data-sufficiency threshold: the harness's cold-start rule (evaluation.yml)."""
    from adatta.eval import harness

    return harness.load_config().min_warmup_matches


def capability_component(caps: list[models.CompetitionSourceCapability]) -> sc.Component:
    """Source capability: what the source has for this competition and season (the audit),
    the same for every competition. Which of it a model uses is the Model component's."""
    if not caps:
        return sc.Component(key="capability", label="Source capability", status="missing",
                            value="not audited",
                            detail="This competition's data for the season has not been "
                                   "audited yet.")  # fmt: skip
    xg = next((c for c in caps if c.capability == "has_xg"), None)
    xg_status = xg.status if xg else "unknown"
    cov = f" ({xg.coverage_ratio:.0%})" if xg and xg.coverage_ratio is not None else ""
    audited = max(_utc(c.last_audited_at) for c in caps)
    return sc.Component(
        key="capability", label="Source capability",
        status="ok" if xg_status == "available" else "limited",
        value=f"results + xG {xg_status}{cov}",
        detail=f"What the source has for this competition and season (audited "
               f"{audited:%Y-%m-%d}). Which of it the served model uses is under Model.",
    )  # fmt: skip


def _team_leagues(refit: serve.Refit, teams: tuple[int | None, ...]) -> dict[int, int]:
    """Team -> the league (provider id) of its last training match in the refit."""
    fd, out = refit.fd, {}
    pos = {int(t): i for i, t in enumerate(fd.team_ids)}
    for t in teams:
        if t is None or int(t) not in pos:
            continue
        rows = np.flatnonzero((fd.home == pos[int(t)]) | (fd.away == pos[int(t)]))
        if rows.size:
            last = rows[np.argmax(fd.step[rows])]
            out[int(t)] = int(fd.leagues[int(fd.league[last])])
    return out


LINEUP_MODEL = "lineup model J"  # D133: the label of a J-served milestone


def lineup_component(lineup: dict[str, Any] | None) -> sc.Component:
    """Lineup certainty: modelled when the latest milestone is J's (D133), from the XIs it
    used; otherwise team-level."""
    if lineup is None:
        return sc.Component(
            key="lineup", label="Lineup certainty", status="not_modelled", value="team-level",
            detail="This forecast doesn't use lineups. From T-60m, league matches are forecast "
                   "by the lineup model J (D133), from the announced XIs once both are seen.",
        )  # fmt: skip
    projected = [s for s in ("home", "away") if lineup.get(f"projected_{s}")]
    value = ("announced XIs" if not projected else "projected XIs" if len(projected) == 2
             else f"{'home' if projected == ['home'] else 'away'} XI projected")  # fmt: skip
    return sc.Component(
        key="lineup", label="Lineup certainty", status="limited" if projected else "ok",
        value=f"modelled · {value}",
        detail="The lineup model J (D133) moves each side's rate by who starts: missing "
               "regulars and the starters' ratings. "
               + ("Both XIs were announced when this forecast was made." if not projected else
                  "A side without an announced XI used P3-b's projected XI, flagged here."),
    )  # fmt: skip


def confidence(m: MatchRow, refit: serve.Refit | None, fresh: sc.Freshness,
               caps: list[models.CompetitionSourceCapability],
               champion: models.ModelRun | None, now: datetime,
               newer: models.ModelRun | None = None,
               lineup: dict[str, Any] | None = None) -> list[sc.Component]:  # fmt: skip
    """The six named components of §13.2, each with a plain status. No combined score:
    §13.2 requires the combining formula to be backtested first."""
    out = []
    if champion is None:
        out.append(sc.Component(key="model", label="Model", status="missing",
                                value="no champion", detail="Nothing is promoted."))  # fmt: skip
    elif m.tier == "cup":
        out.append(sc.Component(
            key="model", label="Model", status="limited", value="league model, 90' cup tie",
            detail="The bundle's league model applied unchanged to the 90 minutes (Stage A, "
                   "passed on the cup holdout): no lineups, no rotation term, and no chance "
                   "of going through (Stage B was not promoted).",
        ))  # fmt: skip
    else:
        out.append(sc.Component(
            key="model", label="Model", status="ok", value="full model · results + xG",
            detail=f"{champion.model_name}: the production team model (Phase 1b), posterior "
                   "draws with 90% intervals; it uses results, and xG where the source has "
                   "it.",
        ))  # fmt: skip
    if refit is None:
        out.append(sc.Component(key="history", label="Historical data strength",
                                status="missing", value="no refit",
                                detail="No passing refit covers this competition yet.",
                                ))  # fmt: skip
    else:
        fd = refit.fd
        tix = {int(t): i for i, t in enumerate(fd.team_ids)}
        counts = np.bincount(np.concatenate([fd.home, fd.away]), minlength=len(fd.team_ids))
        warmup = _warmup()
        parts, cold, thin = [], [], []
        for name, t in ((m.home, m.home_id), (m.away, m.away_id)):
            n = int(counts[tix[t]]) if t in tix else 0
            parts.append(f"{name} {n}")
            if n == 0:
                cold.append(name)
            elif n < warmup:  # P4-e (§13.2): the data-sufficiency threshold
                thin.append(name)
        notes = []
        if cold:
            notes.append(f"Cold start: {', '.join(cold)} not in the training window; rated as "
                         "the league average of the last 52 weeks.")  # fmt: skip
        if thin:
            notes.append(f"Prior-dominated: {', '.join(thin)} with fewer than {warmup} matches "
                         "in the training window.")  # fmt: skip
        out.append(sc.Component(
            key="history", label="Historical data strength",
            status="limited" if cold or thin else "ok", value=" · ".join(parts) + " matches",
            detail=" ".join(notes) if notes else
                   f"Training matches in the refit window as of {refit.as_of:%Y-%m-%d}.",
        ))  # fmt: skip
    out.append(capability_component(caps))
    out.append(lineup_component(lineup))
    sides = _team_leagues(refit, (m.home_id, m.away_id)) if refit is not None else {}
    if m.tier == "cup" and len(set(sides.values())) > 1:  # a tie across the bundle's tiers
        names = {c.league_id: c.name for c in load_competitions()}
        who = [f"{n} ({names.get(sides[t], sides[t])})"
               for n, t in ((m.home, m.home_id), (m.away, m.away_id))]  # fmt: skip
        out.append(sc.Component(
            key="cross_league", label="Cross-league prior dependence", status="ok",
            value=f"one scale, {fresh.bundle} bundle",
            detail=f"{who[0]} and {who[1]} play in different tiers. Both are rated on one "
                   f"scale in the {fresh.bundle} bundle's joint fit of its top two tiers, which "
                   "the clubs promoted and relegated between them link. A layer across "
                   "countries (§10.1) is not needed here.",
        ))  # fmt: skip
    # both sides in the match's own league (every league match): nothing to say, left out
    if champion is None:
        out.append(sc.Component(key="stability", label="Model stability", status="missing",
                                value="no champion", detail="Nothing is promoted."))  # fmt: skip
    else:
        since = (now - _utc(champion.created_at)) / timedelta(days=1)
        ok = bool(fresh.gates_pass)
        out.append(sc.Component(
            key="stability", label="Model stability", status="ok" if ok else "limited",
            value=f"champion {since:.0f} d · gates {'pass' if ok else 'fail'}",
            detail=f"{champion.model_name} promoted {champion.created_at:%Y-%m-%d}; the serving "
                   "refit passes R-hat, ESS and divergence gates." if ok else
                   "The serving refit did not pass its inference gates.",
        ))  # fmt: skip
    audited = max((_utc(c.last_audited_at) for c in caps), default=None)
    if fresh.refit_as_of is None:
        out.append(sc.Component(key="freshness", label="Data freshness", status="missing",
                                value="no refit", detail="No passing refit yet."))  # fmt: skip
    else:
        out.append(sc.Component(
            key="freshness", label="Data freshness",
            status="stale" if fresh.stale else "ok",
            value=f"refit {fresh.age_days:.1f} d old",
            detail=f"Forecast from the weekly refit as of {fresh.refit_as_of:%Y-%m-%d}"
                   + (f"; a newer refit (as of {_utc(newer.as_of):%Y-%m-%d}) has passed and is "
                      "used from the next capture tick" if newer and newer.as_of else "")
                   + (f"; capabilities audited {audited:%Y-%m-%d}." if audited else
                      "; capabilities never audited."),
        ))  # fmt: skip
    return checklist(out)


# --------------------------------------------------------------------------- views


def _serving(session: Session, ctx: Context, now: datetime) -> dict[str, models.ModelRun]:
    runs, _ = serve.latest_refits(session, now, ctx.model_name)
    return runs


def fixture_list(session: Session, ctx: Context, now: datetime, start: datetime | None = None,
                 end: datetime | None = None, competition_id: int | None = None,
                 team_level: str | None = None,
                 group: str | None = None) -> sc.FixtureList:  # fmt: skip
    start = start or now
    end = end or now + serve.HORIZON
    M, C = models.Match, models.Competition
    where: list[Any] = [M.kickoff_time >= start, M.kickoff_time <= end]
    if competition_id is not None:
        where.append(C.competition_id == competition_id)
    listed = [r for r in _matches(session, ctx, where) if r.status not in serve.NO_MATCH
              and (team_level is None or r.team_level == team_level)]  # fmt: skip
    rows = [r for r in listed
            if (r.round or "").startswith("Regular Season") or r.tier == "cup"]  # fmt: skip
    kept = {r.match_id for r in rows}
    playoff = [r for r in listed if r.match_id not in kept]  # D129: their trial rows, below
    proj = _projections(session, [r.match_id for r in rows], HEADLINE_MARKETS)
    cup_why = _cup_reasons(session, ctx, [r.match_id for r in rows if r.tier == "cup"])
    caps = _capabilities(session, {r.season_id for r in listed})
    runs = _serving(session, ctx, now)
    champ = _champion(session, ctx.model_name)
    lb = ctx.league_bundle
    groups: dict[int, sc.CompetitionGroup] = {}
    lineups: dict[int, dict[str, Any]] = {}
    behind = _runs_behind(session, {
        r.match_id: (by_ms[_latest_milestone(by_ms)][0].projection_run_id, lb[r.league_id])
        for r in rows if (by_ms := proj.get(r.match_id))}, lineups)  # fmt: skip
    for r in rows:
        bundle = lb[r.league_id]
        run = runs.get(bundle)
        fresh = _freshness(bundle, run, now)
        g = groups.get(r.competition_id)
        if g is None:
            g = groups[r.competition_id] = sc.CompetitionGroup(
                competition_id=r.competition_id, name=r.competition, country=r.country,
                level=r.level, tier=r.tier, capabilities=_cap_view(caps[r.season_id]),
                freshness=fresh, fixtures=[],
            )  # fmt: skip
        by_ms = proj.get(r.match_id)
        reason = None
        if not by_ms:
            reason = cup_why.get(r.match_id) or (
                "No passing refit for this bundle yet." if run is None else
                "Not projected yet: the next capture tick writes it.")  # fmt: skip
        # the row's freshness is that of the refit behind its forecast (the serving one if none)
        src = behind.get(r.match_id)
        row_run = src or run
        newer = run if (src and run and run.as_of and src.as_of
                        and _utc(run.as_of) > _utc(src.as_of)) else None  # fmt: skip
        g.fixtures.append(sc.FixtureRow(
            match_id=r.match_id, kickoff=r.kickoff, round=r.round, home=r.home, away=r.away,
            team_level=r.team_level,
            # _any_p: D162's outside cup ties are point forecasts
            headline=_headline(ms := _latest_milestone(by_ms), by_ms[ms], _any_p)
            if by_ms else None,
            no_projection_reason=reason,
            confidence=confidence(r, ctx.refit(row_run) if row_run else None,
                                  _freshness(bundle, row_run, now), caps[r.season_id], champ,
                                  now, newer, lineups.get(r.match_id)),
        ))  # fmt: skip
    from adatta.api import c2, cups, national, playoffs, uefa

    trial_rows = playoffs.fixture_rows(session, ctx, playoff, now)  # D129
    for r in playoff:
        if r.match_id not in trial_rows:
            continue
        g = groups.get(r.competition_id)
        if g is None:
            g = groups[r.competition_id] = sc.CompetitionGroup(
                competition_id=r.competition_id, name=r.competition, country=r.country,
                level=r.level, tier=r.tier, capabilities=_cap_view(caps[r.season_id]),
                freshness=_freshness(lb[r.league_id], runs.get(lb[r.league_id]), now),
                fixtures=[],
            )  # fmt: skip
        g.fixtures.append(trial_rows[r.match_id])
        g.fixtures.sort(key=lambda f: (f.kickoff, f.match_id))
    every = [*groups.values(), *national.groups(session, ctx, now, start, end, competition_id,
                                                 team_level),
             *c2.groups(session, ctx, now, start, end, competition_id, team_level),
             *playoffs.apart_groups(session, ctx, now, start, end, competition_id, team_level),
             *uefa.groups(session, ctx, now, start, end, competition_id, team_level),
             *cups.groups(session, ctx, now, start, end, competition_id, team_level)]  # fmt: skip
    order = sorted(every, key=lambda g: competition_order(g.country, g.tier, g.name))
    from adatta.sim import overrides as ov

    # D95: a badge where an override is in force; the headline stays the model's
    badged = ov.matches_with_active(session, [f.match_id for g in groups.values()
                                              for f in g.fixtures], now)  # fmt: skip
    for g in groups.values():
        for f in g.fixtures:
            f.overridden = f.match_id in badged
    lines = _market_lines(session, {f.match_id: f.kickoff for g in order for f in g.fixtures
                                    if f.headline is not None},
                          now)  # fmt: skip
    for g in order:
        for f in g.fixtures:
            f.market = lines.get(f.match_id)
    if group:  # D81: the switcher's market group, from each row's own milestone
        wanted = {f.match_id: f.headline.milestone for g in order for f in g.fixtures
                  if f.headline is not None and f.trial is None}  # fmt: skip
        trials = [f.match_id for g in order for f in g.fixtures
                  if f.headline is not None and f.trial is not None]  # fmt: skip
        from adatta.api.market import summary_quotes

        # every score is read, for the biggest gap; the row still lists its likeliest few
        extra = group_rows(session, wanted, group, top=group != "score")
        extra |= uefa.group_rows(session, trials, group)  # D111: from their own table
        extra |= playoffs.group_rows(session, trials, group)  # D129: from theirs
        quotes = summary_quotes(session, {mid: now for mid in [*wanted, *trials]},
                                markets=MARKET_GROUPS[group])  # fmt: skip
        for g in order:
            for f in g.fixtures:
                if f.headline is not None:
                    sels, q = extra.get(f.match_id, []), quotes.get(f.match_id, {})
                    sels = add_market(sels, q, f.market)
                    if group == "score":
                        f.headline.pick = biggest_gap(sels) if f.trial is None else None
                        sels = sels[: GROUP_TOP["SCORE"]]
                    f.headline.extra = sels
    return sc.FixtureList(generated_at=now, start=start, end=end, competitions=order)


def _market_lines(session: Session, upcoming: dict[int, datetime], now: datetime
                  ) -> dict[int, sc.MarketLine]:  # fmt: skip
    """The bookmakers' latest de-margined prices for upcoming forecasts {match: kickoff},
    shown beside ours (owner, 2026-11-27); the page marks, per market, the selection we rate
    furthest above it (owner, later that day). No "has edge" filter until an edge test is
    written and passed."""
    from adatta.api.market import market_view, upcoming_market

    view = market_view(session, {mid: min(now, _utc(k)) for mid, k in upcoming.items()
                                 if _utc(k) > now})  # fmt: skip
    return {mid: line for mid in view if (line := upcoming_market(view[mid])) is not None}


def _kickoff_market_lines(session: Session, kickoffs: dict[int, datetime]
                          ) -> dict[int, sc.MarketLine]:  # fmt: skip
    """The market as it stood at kickoff {match: kickoff}, for matches in play: each
    bookmaker's last price at or before kickoff, beside the pre-match projection."""
    from adatta.api.market import market_view, upcoming_market

    view = market_view(session, {mid: _utc(k) for mid, k in kickoffs.items()})
    return {mid: line for mid in view if (line := upcoming_market(view[mid])) is not None}


def _late(got: tuple[dict[str, Any], datetime] | None, hg: int, ag: int
          ) -> sc.PlayedMarket | None:  # fmt: skip
    """A played match's late market (prices fetched after kickoff), with their update time."""
    from adatta.api.market import played_market

    if got is None:
        return None
    pm = played_market(got[0], hg, ag)
    return None if pm is None else pm.model_copy(update={"late_published_at": got[1]})


def _kickoff_then(session: Session, m: MatchRow, at: datetime) -> datetime:
    """Kickoff as known when a projection was generated: `serve.project` used that one."""
    FS = models.FixtureSnapshot
    t = session.scalars(
        select(FS.kickoff_time).where(FS.match_id == m.match_id, FS.observed_at <= at)
        .order_by(FS.observed_at.desc()).limit(1)
    ).first()  # fmt: skip
    return _utc(t) if t is not None else m.kickoff


def match_view(session: Session, ctx: Context, match_id: int, now: datetime) -> sc.MatchView:
    """The match page, with the market line beside an upcoming senior forecast."""
    view = _match_view(session, ctx, match_id, now)
    h = view.header
    from adatta.sim import ties

    if h.competition_tier == "cup" or (h.competition_tier == "national"
                                       and ties.is_knockout_round(h.round)):  # fmt: skip
        from adatta.api import knockouts

        view.tie = knockouts.strip(session, ctx, match_id, now)
        if view.qualify is None and h.competition_tier == "cup":  # D131: the club tie's trial
            view.qualify = knockouts.club_qualify(session, ctx, match_id, now)
    if view.milestones:
        view.market = _market_lines(session, {h.match_id: h.kickoff}, now).get(h.match_id)
        if view.trial is None:  # D111: a trial forecast is kept out of the edge analysis
            view.edge = edge_strip(session, view, now)
    if view.edge is not None:  # the strip is shown: it is not "not available yet"
        view.unavailable = [u for u in view.unavailable if u.panel != "Edge"]
    return view


def _match_view(session: Session, ctx: Context, match_id: int, now: datetime) -> sc.MatchView:
    from adatta.adapters.normalize import FINISHED

    rows = _matches(session, ctx, [models.Match.match_id == match_id])
    is_c2 = False
    if not rows:  # C2 step 3 (D54): a C2 top flight's match (adatta.api.c2)
        from adatta.api import c2

        rows = _matches(session, ctx, [models.Match.match_id == match_id],
                        leagues=list(c2.leagues()))  # fmt: skip
        is_c2 = bool(rows)
    is_uefa = False
    if not rows:  # D111: a UEFA club match (adatta.api.uefa)
        from adatta.sim import uefa_trial

        rows = _matches(session, ctx, [models.Match.match_id == match_id],
                        leagues=list(uefa_trial.LEAGUES))  # fmt: skip
        is_uefa = bool(rows)
    is_apart = False
    if not rows:  # D155: a play-off competition stored apart from its league (a trial)
        from adatta.features.playoff_apart import apart

        rows = _matches(session, ctx, [models.Match.match_id == match_id],
                        leagues=list(apart()))  # fmt: skip
        is_apart = bool(rows)
    is_cup = False
    if not rows:  # D158 part 5: a baseline country's cup tie, blended (adatta.api.cups)
        from adatta.api import cups

        rows = _matches(session, ctx, [models.Match.match_id == match_id],
                        leagues=list(cups.leagues(session)))  # fmt: skip
        is_cup = bool(rows)
    is_national = not rows
    if is_national:  # Stage D v1: a national-team match (adatta.api.national)
        rows = _matches(session, ctx, [models.Match.match_id == match_id], national=True)
    if not rows:
        raise KeyError(match_id)
    m = rows[0]
    caps = _capabilities(session, {m.season_id})[m.season_id]
    venue = session.get(models.Venue, m.venue_id) if m.venue_id is not None else None
    WS, FS = models.WeatherSnapshot, models.FixtureSnapshot
    ws = session.scalars(select(WS).where(WS.match_id == match_id, WS.observed_at <= now)
                         .order_by(WS.observed_at.desc()).limit(1)).first()  # fmt: skip
    referee = session.scalars(select(FS.referee).where(FS.match_id == match_id,
                                                       FS.observed_at <= now)
                              .order_by(FS.observed_at.desc()).limit(1)).first()  # fmt: skip
    header = sc.Header(
        match_id=m.match_id, competition=m.competition, competition_id=m.competition_id,
        competition_tier=m.tier, country=m.country or "",
        round=m.round, kickoff=m.kickoff, status=m.status, home=m.home, away=m.away,
        home_id=m.home_id, away_id=m.away_id, team_level=m.team_level,
        venue=f"{venue.name}, {venue.city}" if venue else None,
        weather=sc.Weather(observed_at=_utc(ws.observed_at), lead_hours=ws.lead_hours,
                           temperature_c=ws.temperature_c, precipitation_mm=ws.precipitation_mm,
                           wind_speed_kmh=ws.wind_speed_kmh) if ws else None,
        referee=referee, capabilities=_cap_view(caps),
    )  # fmt: skip
    score = _results(session, [match_id]).get(match_id) if m.status in FINISHED else None
    if score is not None:
        header.result = sc.Result(home_goals=score[0], away_goals=score[1])
    if is_national:
        from adatta.api import national

        return national.match_view(session, ctx, m, header, now)
    if is_cup:
        from adatta.api import cups

        return cups.match_view(session, ctx, m, header, now)
    if not is_uefa:  # D129: a play-off between two modelled sides, a trial forecast
        from adatta.api import playoffs

        if is_apart or playoffs.is_playoff(session, ctx, m):
            return playoffs.match_view(session, ctx, m, header, now)
    if is_c2:
        from adatta.api import c2

        return c2.match_view(session, ctx, m, header, now)
    if is_uefa:
        from adatta.api import uefa

        return uefa.match_view(session, ctx, m, header, now)
    bundle = ctx.league_bundle[m.league_id]
    by_ms = _projections(session, [match_id]).get(match_id, {})
    runs = _serving(session, ctx, now)
    champ = _champion(session, ctx.model_name)
    milestones: list[sc.Milestone] = []
    last_cv: dict[str, Any] = {}
    for ms in _published_order(by_ms):
        pr = session.get(models.ProjectionRun, by_ms[ms][0].projection_run_id)
        assert pr is not None
        cv = pr.component_versions.get(bundle, {})
        last_cv = cv
        milestones.append(sc.Milestone(
            milestone=ms, generated_at=_utc(pr.generated_at),
            projection_run_id=pr.projection_run_id, model_run_id=cv.get("model_run_id"),
            model=LINEUP_MODEL if serve.LINEUP_KEY in cv else None,
            refit_as_of=datetime.fromisoformat(cv["as_of"]) if "as_of" in cv else None,
            selections=[sc.Selection(market=r.market_type, line=r.line, selection=r.selection,
                                     prob=_any_p(r), status=r.status) for r in by_ms[ms]],
        ))  # fmt: skip
    # the refit that made the latest milestone; the current serving refit if none yet
    run = None
    if milestones and milestones[-1].model_run_id is not None:
        run = session.get(models.ModelRun, milestones[-1].model_run_id)
    serving = runs.get(bundle)
    fresh = _freshness(bundle, run or serving, now)
    refit = ctx.refit(run) if run else None
    matrix, dec, coh, reason = None, [], None, None
    half_coh: sc.Coherence | None = None
    half_reason: str | None = None
    if refit is not None and milestones:
        last = milestones[-1]
        league, swapped = m.league_id, False
        if m.tier == "cup":  # scored as the home side's league fixture (Stage A)
            tie = serve.cup_ties(session, ctx.cups, ctx.bundles, match_ids=[m.match_id])
            if tie and tie[0].fixture is not None:
                league, swapped = tie[0].fixture.league_id, tie[0].fixture.swapped
        fx = serve.Fixture(m.match_id, _kickoff_then(session, m, last.generated_at),
                           league, m.home_id, m.away_id, swapped=swapped)  # fmt: skip
        rc = recompute(
            refit,
            fx,
            (m.home, m.away),
            ctx.max_goals,
            serve.lineup_offset(last_cv, m.match_id, refit.draws),
        )  # D133
        matrix, dec = rc.matrix, rc.decomposition
        diff = max(abs(float(rc.markets[(s.market, s.line, s.selection)].mean()) - s.prob.p)
                   for s in last.selections if s.market not in hsv.MARKETS)  # fmt: skip
        coh = sc.Coherence(milestone=last.milestone, coherent=diff <= COHERENCE_TOL,
                           max_abs_diff=diff)  # fmt: skip
        half_coh, half_reason = _half(session, ctx, m, fx, rc, last)
    else:
        reason = _cup_reasons(session, ctx, [m.match_id]).get(m.match_id) if m.tier == "cup" \
            else None  # fmt: skip
        reason = reason or ("No passing refit for this bundle yet." if serving is None else
                            "Not projected yet: the next capture tick writes it.")  # fmt: skip
    return sc.MatchView(
        generated_at=now, header=header, freshness=fresh,
        confidence=confidence(m, refit or (ctx.refit(serving) if serving else None), fresh,
                              caps, champ, now,
                              serving if (run and serving and run.as_of and serving.as_of
                                          and _utc(serving.as_of) > _utc(run.as_of)) else None,
                              (last_cv.get(serve.LINEUP_KEY) or {}).get(str(m.match_id))),
        # an incoherent recomputation is never shown (§11.2); the coherence flag says why
        milestones=milestones, matrix=matrix if coh is None or coh.coherent else None,
        decomposition=dec if coh is None or coh.coherent else [], coherence=coh,
        no_projection_reason=reason,
        # P3b-2: the half markets are shown only when they recompute (§11.2)
        half_coherence=half_coh if coh is not None and coh.coherent else None,
        half_reason=half_reason,
        squad=squad(session, m, now, ctx.store),
        unavailable=UNAVAILABLE,
    )  # fmt: skip


# --------------------------------------------------------------------------- squad panel

LINEUP_POLL_FROM = timedelta(minutes=75)  # capture.snapshots.LINEUP_POLL_FROM
STATUS_LABEL = {"missing": "out", "questionable": "doubtful"}


def _lineup(row: models.LineupSnapshot | None,
            ids: dict[str, int] | None = None) -> sc.Lineup | None:  # fmt: skip
    if row is None:
        return None
    ids = ids or {}

    def players(xs: list[dict[str, Any]]) -> list[sc.SquadPlayer]:
        return [sc.SquadPlayer(name=x.get("name") or "unnamed", number=x.get("number"),
                               pos=x.get("pos"), player_id=ids.get(str(x.get("player_ref"))))
                for x in xs]  # fmt: skip

    return sc.Lineup(observed_at=_utc(row.observed_at), formation=row.formation,
                     coach=row.coach_name, starters=players(row.starters),
                     bench=players(row.substitutes))  # fmt: skip


def squad(session: Session, m: MatchRow, now: datetime,
          store: RawStore | None = None) -> sc.Squad:  # fmt: skip
    """The squad panel (docs/DASHBOARD_TASKS.md): status spells valid at min(now, kickoff),
    the last status capture of the competition by then, and lineups seen by now. Every team
    level (D60)."""
    from adatta.adapters.normalize import FINISHED

    t = min(now, m.kickoff)
    L, P, PL, CL = (models.LineupSnapshot, models.PlayerStatusSnapshot, models.Player,
                    models.CaptureLog)  # fmt: skip
    checked = session.scalar(
        select(CL.run_at).where(CL.job == "status", CL.scope == str(m.league_id),
                                CL.outcome == "ok", CL.run_at <= t)
        .order_by(CL.run_at.desc()).limit(1)
    )  # fmt: skip
    note = None
    if m.kickoff > now:
        note = f"Not announced yet: polled from {int(LINEUP_POLL_FROM.total_seconds() // 60)} "
        note += "minutes before kickoff."
    teams = {"home": (m.home_id, m.home), "away": (m.away_id, m.away)}
    lineups = {r.team_id: r for r in session.scalars(
        select(L).where(L.match_id == m.match_id, L.observed_at <= now))}  # fmt: skip
    spells = session.execute(
        select(P, PL.name).join(PL, PL.player_id == P.player_id)
        .where(P.match_id == m.match_id, P.observed_at <= t,
               (P.superseded_at.is_(None)) | (P.superseded_at > t),
               (P.valid_to.is_(None)) | (P.valid_to > t))
        .order_by(P.status, PL.name)
    ).all()  # fmt: skip
    status = {r.player_id: STATUS_LABEL.get(r.status, r.status) for r, _ in spells}
    raw_now = {r.player_id: r.status for r, _ in spells}
    projection = _projected(session, m.match_id, now)
    pool = al.pooled(session, m.match_id, None, projection.generated_at) if projection else []
    league = str(m.league_id)
    season = session.scalar(select(models.Season.year).where(
        models.Season.season_id == m.season_id))  # fmt: skip
    finished = m.status in FINISHED
    scoring = al.scoring_runs(session, {m.match_id: m.kickoff}) if finished else ({}, {})
    out = {}
    for side, (tid, name) in teams.items():
        snap = lineups.get(tid)
        # the out rule reads the feed as the page stands (amendment 2), not as at the
        # projection's as-of time; P3-b's numbers are as stored. Played scores keep as-of.
        stored = {p.player_id: p.status_as_of for t, p, _ in pool if t == tid}
        xs = [replace(p, status_as_of=raw_now.get(p.player_id)) for t, p, _ in pool if t == tid]
        p_start = {p.player_id: p.p_start for p in xs}
        fv, frow = _formation(session, m.match_id, tid, now, p_start, status)
        rl = al.rules(store, fv.generated_at) if store is not None and fv else None
        limit = al.bench_limit(rl, league)
        refs = (
            {str(x.get("player_ref")) for x in [*(snap.starters or []), *(snap.substitutes or [])]}
            if snap
            else set()
        )
        lu = _lineup(snap, al.player_ids(session, refs) if refs else {})
        if lu is not None and snap is not None:
            # the grid test is a display property, not a forecast: without this fixture's
            # formation run, the latest rules by now say which league-seasons are positional
            FP = models.FormationProjection
            rl_pos = rl if rl is not None or store is None else al.rules(
                store, session.scalar(select(func.max(FP.generated_at))
                                      .where(FP.generated_at <= now)))  # fmt: skip
            positional = al.is_positional(rl_pos, league, int(season or 0))
            got = al.announced_pitch(snap.starters, positional)
            if got is not None:
                ids = al.player_ids(session, {str(x.get("player_ref")) for x, *_ in got[1]})
                lu.pitch_formation, lu.positional = got[0], positional
                lu.pitch = [sc.PitchPlayer(
                    name=x.get("name") or "unnamed", code=code, row=r, col=c,
                    player_id=ids.get(str(x.get("player_ref"))),
                    p_start=p_start.get(ids.get(str(x.get("player_ref")), -1)),
                    status=status.get(ids.get(str(x.get("player_ref")), -1)))
                    for x, code, r, c in got[1]]  # fmt: skip
                if fv is not None:
                    fv.announced, fv.announced_p = (
                        got[0],
                        _announced_p(session, m.match_id, tid, now, got[0]),
                    )
        projected: list[sc.ProjectedPlayer] = []
        bench_n = None
        if xs:
            slot_of: dict[int, tuple[str, bool]] = {}
            if fv is not None and frow is not None:
                sec, slot_of = _place_xi(fv, frow, xs, limit, al.team_bench(rl, tid), rl, league,
                                         int(season or 0), status)  # fmt: skip
                order = {pid: i for i, pid in enumerate(slot_of)}
                sec["xi"] = sorted(sec["xi"], key=lambda p: order.get(p.player_id, 99))
            else:
                sec = al.sections(xs, limit, al.team_bench(rl, tid))
            bench_n = len(sec["bench"])
            for key in ("xi", "bench", "out"):
                projected += [sc.ProjectedPlayer(
                    name=p.name, pos=p.pos, player_id=p.player_id, p_start=p.p_start,
                    p_bench=p.p_bench, emin=p.emin,
                    status=status.get(p.player_id),
                    status_as_of=STATUS_LABEL.get(stored.get(p.player_id) or "",
                                                  stored.get(p.player_id)),
                    section=key,
                    slot=slot_of.get(p.player_id, (None, False))[0] if key == "xi" else None,
                    moved=key == "xi" and slot_of.get(p.player_id, (None, False))[1])
                    for p in sec[key]]  # fmt: skip
            as_of = next(a for t, _, a in pool if t == tid)
            in_pool = {p.player_id for p in xs}
            projected += [sc.ProjectedPlayer(name=n, pos=pos, player_id=pid, p_start=None,
                                             p_bench=None,
                                             emin=None, status=status.get(pid), section="squad")
                          for pid, n, pos in al.registered(session, tid, as_of)
                          if pid not in in_pool]  # fmt: skip
        absences = [sc.Absence(player_id=r.player_id, name=n,
                               status=STATUS_LABEL.get(r.status, r.status),
                               reason=r.reason, since=_utc(r.valid_from))
                    for r, n in spells if r.team_id == tid]  # fmt: skip
        outcome = None
        gen24 = scoring[0].get(m.match_id)
        if finished and snap is not None and gen24 is not None:
            xs24 = [p for _, p, _ in al.pooled(session, m.match_id, tid, gen24)]
            refs = {str(x.get("player_ref")) for x in [*snap.starters, *snap.substitutes]}
            f24 = scoring[1].get((m.match_id, tid))
            rl24 = al.rules(store, f24.generated_at) if store is not None and f24 else None
            outcome = al.score(xs24, al.bench_limit(rl24, league), al.team_bench(rl24, tid),
                               snap, al.player_ids(session, refs), f24, rl24,
                               al.is_positional(rl24, league, int(season or 0)))  # fmt: skip
        out[side] = sc.TeamSquad(team=name, lineup=lu, absences=absences, projected=projected,
                                 bench_size=bench_n, bench_limit=limit, formation=fv,
                                 outcome=outcome)  # fmt: skip
    if note is None and (out["home"].lineup is None or out["away"].lineup is None):
        note = "Not captured: no lineup was seen before kickoff."
    if out["home"].lineup is not None and out["away"].lineup is not None:
        note = None
    return sc.Squad(as_of=t, status_checked_at=_utc(checked) if checked else None,
                    lineup_note=note, hidden_reason=None, projection=projection,
                    **out)  # fmt: skip


def _projected(session: Session, match_id: int, now: datetime) -> sc.Projection | None:
    """The latest projected-lineup run for a match generated by now (P3-b, append-only
    rows): the run's times."""
    LP = models.LineupProjection
    r0 = session.scalars(
        select(LP).where(LP.match_id == match_id, LP.generated_at <= now)
        .order_by(LP.generated_at.desc()).limit(1)
    ).first()  # fmt: skip
    if r0 is None:
        return None
    return sc.Projection(generated_at=_utc(r0.generated_at), as_of=_utc(r0.as_of),
                         refit_as_of=_utc(r0.refit_as_of))  # fmt: skip


def _announced_p(session: Session, match_id: int, team_id: int, now: datetime,
                 formation: str) -> float | None:  # fmt: skip
    """P3-c's probability for an announced formation, from the row the panel shows."""
    FP = models.FormationProjection
    r = session.scalars(
        select(FP).where(FP.match_id == match_id, FP.team_id == team_id, FP.generated_at <= now)
        .order_by(FP.generated_at.desc(), FP.formation_projection_id.desc()).limit(1)
    ).first()  # fmt: skip
    if r is None:
        return None
    key = formation if formation in r.probs else "other"
    return float(r.probs[key]) if key in r.probs else None


def _place_xi(fv: sc.FormationView, frow: models.FormationProjection, xs: list[al.Pooled],
              limit: int | None, expected: float | None, rl: dict[str, Any] | None,
              league: str, season: int, status: dict[int, str],
              ) -> tuple[dict[str, list[al.Pooled]], dict[int, tuple[str, bool]]]:  # fmt: skip
    """Fit the projected XI to the pitch (docs/DASHBOARD_TASKS.md, "Projected XI on the
    pitch"): the last lineup in the pitch formation, or an empty grid of it when there is
    none. Sets fv.pitch, fv.positional and fv.moved; returns the sections with the fitted
    XI and player -> (slot code, moved in) in grid order."""
    slots = frow.slots
    if not slots:
        fv.positional = al.is_positional(rl, league, season)
        slots = al.grid_slots(fv.pitch_formation, fv.positional)
    sec, placed = al.fit(xs, limit, expected, slots, rl, fv.positional, frow.team_id)
    if not placed:
        return sec, {}
    fv.pitch = [sc.PitchPlayer(
        name=x.player.name if x.player else "no keeper projected", code=x.code, row=x.row,
        player_id=x.player.player_id if x.player else None,
        col=x.col, p_start=x.player.p_start if x.player else None,
        status=status.get(x.player.player_id) if x.player else None, moved=x.moved,
        usual=x.usual) for x in placed]  # fmt: skip
    fv.moved = sum(x.moved for x in placed if x.player is not None)
    return sec, {x.player.player_id: (x.code, x.moved) for x in placed if x.player is not None}


def _formation(session: Session, match_id: int, team_id: int, now: datetime,
               p_start: dict[int, float], status: dict[int, str],
               ) -> tuple[sc.FormationView | None, models.FormationProjection | None]:  # fmt: skip
    """P3-h: the latest formation projection of a team for a match generated by now, with
    the last lineup's pitch (replaced by the projected XI's in `squad`) and its row."""
    FP, PL = models.FormationProjection, models.Player
    r = session.scalars(
        select(FP).where(FP.match_id == match_id, FP.team_id == team_id, FP.generated_at <= now)
        .order_by(FP.generated_at.desc(), FP.formation_projection_id.desc()).limit(1)
    ).first()  # fmt: skip
    if r is None:
        return None, None
    opts = sorted(r.probs.items(), key=lambda x: -float(x[1]))[:3]
    slots = r.slots or []
    ids = [int(x["player_id"]) for x in slots]
    names = dict(session.execute(select(PL.player_id, PL.name).where(PL.player_id.in_(ids))).all())
    pitch = [sc.PitchPlayer(name=names.get(int(x["player_id"])) or "unnamed", code=x["code"],
                            player_id=int(x["player_id"]),
                            row=int(x["row"]), col=int(x["col"]),
                            p_start=p_start.get(int(x["player_id"])),
                            status=status.get(int(x["player_id"])))
             for x in slots]  # fmt: skip
    return sc.FormationView(
        generated_at=_utc(r.generated_at), as_of=_utc(r.as_of), refit_as_of=_utc(r.refit_as_of),
        options=[sc.FormationOption(formation=f, p=float(p)) for f, p in opts],
        pitch_formation=r.pitch_formation,
        last_kickoff=_utc(r.last_kickoff) if r.last_kickoff else None,
        positional=r.positional, pitch=pitch,
    ), r  # fmt: skip


# --------------------------------------------------------------------------- played view


Slots = dict[int, dict[str, tuple[datetime, list[models.MarketProjection]]]]


def _forecast_slots(session: Session, kickoffs: dict[int, datetime]) -> Slots:
    """Per match and milestone: the latest projection run generated before kickoff, its
    generation time and rows. A run generated at or after kickoff is never used."""
    MP, PR = models.MarketProjection, models.ProjectionRun
    found: Slots = {}
    ids = list(kickoffs)
    for i in range(0, len(ids), 500):
        for r, gen in session.execute(
            select(MP, PR.generated_at)
            .join(PR, PR.projection_run_id == MP.projection_run_id)
            .where(MP.match_id.in_(ids[i : i + 500]))
        ):
            gen = _utc(gen)
            if gen >= kickoffs[r.match_id]:
                continue
            slot = found.setdefault(r.match_id, {})
            t, rows = slot.get(r.milestone, (gen, []))
            if gen > t:  # a newer run of the same milestone replaces the older one
                t, rows = gen, []
            if gen == t:
                rows.append(r)
            slot[r.milestone] = (t, rows)
    return found


def _opening_slots(found: Slots, prices: list[Any]) -> Slots:
    """The "initial" milestone read as the opening line (owner, 2026-12-10): per match, the
    forecast in force when the bookmakers' first price was seen (the latest run generated at or
    before it, of any milestone), stamped with that moment, so the decision prices are the
    opening ones. A match whose odds opened before any forecast of ours has no "initial" slot.
    `prices`: price_rows."""
    opening: dict[int, datetime] = {}
    for mid, _, _, _, (obs, _) in prices:
        if mid not in opening or obs < opening[mid]:
            opening[mid] = obs
    out: Slots = {}
    for mid, slot in found.items():
        new = {ms: v for ms, v in slot.items() if ms != "initial"}
        t = opening.get(mid)
        live = [v for v in slot.values() if t is not None and v[0] <= t]
        if t is not None and live:
            new["initial"] = (t, max(live, key=lambda v: v[0])[1])
        out[mid] = new
    return out


def _pick_slot(
    found: Slots, first: bool = False
) -> dict[int, tuple[str, datetime, list[models.MarketProjection]]]:
    """Per match: the latest milestone of `found` (with `first`, the earliest)."""
    out = {}
    for mid, slot in found.items():
        pick = min if first else max
        ms = pick(slot, key=lambda m: slot[m][0])
        out[mid] = (ms, *slot[ms])
    return out


def _pre_kickoff_forecasts(
    session: Session, kickoffs: dict[int, datetime], first: bool = False
) -> dict[int, tuple[str, datetime, list[models.MarketProjection]]]:
    """Per match: the latest milestone whose projection run was generated before kickoff
    (with `first`, the earliest), its generation time and rows. A run generated at or after
    kickoff is never used."""
    return _pick_slot(_forecast_slots(session, kickoffs), first)


def _results(session: Session, ids: list[int]) -> dict[int, tuple[int, int]]:
    R = models.MatchResult
    out: dict[int, tuple[int, int]] = {}
    for i in range(0, len(ids), 500):
        for mid, hg, ag in session.execute(
            select(R.match_id, R.home_goals_nt, R.away_goals_nt).where(
                R.match_id.in_(ids[i : i + 500]), R.superseded_at.is_(None))
        ):  # fmt: skip
            if hg is not None and ag is not None:
                out[mid] = (int(hg), int(ag))
    return out


def _half_results(session: Session, ids: list[int]) -> dict[int, tuple[int, int]]:
    """The half-time score, where the provider gave one (the half-time markets settle on it)."""
    R = models.MatchResult
    out: dict[int, tuple[int, int]] = {}
    for i in range(0, len(ids), 500):
        for mid, hg, ag in session.execute(
            select(R.match_id, R.home_goals_ht, R.away_goals_ht).where(
                R.match_id.in_(ids[i : i + 500]), R.superseded_at.is_(None))
        ):  # fmt: skip
            if hg is not None and ag is not None:
                out[mid] = (int(hg), int(ag))
    return out


def _mean_score(metric: str, xs: list[float]) -> sc.MeanScore:
    a = np.asarray(xs, dtype=float)
    m = float(a.mean())
    if len(a) < 2:  # one match has no interval (JSON has no NaN; the page shows the mean)
        return sc.MeanScore(metric=metric, n=len(a), mean=m, lo=None, hi=None)
    se = float(a.std(ddof=1) / np.sqrt(len(a)))
    return sc.MeanScore(metric=metric, n=len(a), mean=m, lo=m - 1.96 * se, hi=m + 1.96 * se)


PLAYED_METRICS = ("log_loss_1x2", "rps_1x2", "brier_1x2", "log_loss_ou25", "log_loss_btts")


def _lineup_summary(ms: list[sc.PlayedMatch]) -> sc.LineupSummary | None:
    xs = [x for m in ms for x in (m.home_lineup, m.away_lineup) if x is not None]
    if not xs:
        return None
    fs = [x.formation_top for x in xs if x.formation_top is not None]
    sl = [x for x in xs if x.slot_acc is not None and x.slot_acc_last is not None]
    return sc.LineupSummary(
        n=len(xs), xi_mean=float(np.mean([x.xi_hits for x in xs])),
        xi_raw_mean=float(np.mean([x.xi_hits_raw for x in xs])),
        bench_hits=sum(x.bench_hits for x in xs), bench_n=sum(x.bench_n for x in xs),
        n_formation=len(fs), formation_top=float(np.mean(fs)) if fs else None,
        n_slot=len(sl), slot_acc=float(np.mean([x.slot_acc for x in sl])) if sl else None,
        slot_acc_last=float(np.mean([x.slot_acc_last for x in sl])) if sl else None,
    )  # fmt: skip


def _summary(
    segment: str,
    cid: int | None,
    ms: list[sc.PlayedMatch],
    tier: str | None = None,
    country: str | None = None,
) -> sc.ScoreSummary:
    scores, market, diff = [], [], []
    for metric in PLAYED_METRICS:
        xs = [v for m in ms if (v := getattr(m.scores, metric)) is not None]
        if xs:
            scores.append(_mean_score(metric, xs))
        pairs = [(a, b) for m in ms if m.market is not None
                 and (a := getattr(m.scores, metric)) is not None
                 and (b := getattr(m.market.scores, metric)) is not None]  # fmt: skip
        if pairs:
            market.append(_mean_score(metric, [b for _, b in pairs]))
            diff.append(_mean_score(metric, [a - b for a, b in pairs]))
    from adatta.api.market import clv_summary

    return sc.ScoreSummary(segment=segment, competition_id=cid, tier=tier, country=country,
                           n=len(ms),
                           scores=scores, market_scores=market, vs_market=diff,
                           clv=clv_summary([m.clv for m in ms if m.clv is not None]),
                           lineup=_lineup_summary(ms))  # fmt: skip


def _lineup_scores(session: Session, store: RawStore, ms: list[sc.PlayedMatch],
                   rows: dict[int, MatchRow]) -> None:  # fmt: skip
    """Sets each played match's home_lineup / away_lineup: the stored projections as of
    kickoff - 24 h against the announced lineup (nothing reconstructed)."""
    gen, form = al.scoring_runs(session, {m.match_id: m.kickoff for m in ms})
    if not gen:
        return
    snaps = al.announced(session, list(gen))
    pools = al.pooled_many(session, gen)
    refs = {str(x.get("player_ref")) for s in snaps.values() for x in [*s.starters, *s.substitutes]}
    ids = al.player_ids(session, refs)
    year = dict(session.execute(select(models.Season.season_id, models.Season.year).where(
        models.Season.season_id.in_({rows[m].season_id for m in gen}))).all())  # fmt: skip
    for m in ms:
        if m.match_id not in gen:
            continue
        r = rows[m.match_id]
        for side, tid in (("home", r.home_id), ("away", r.away_id)):
            snap, xs = snaps.get((m.match_id, tid)), pools.get((m.match_id, tid))
            if snap is None or not xs:
                continue
            frow = form.get((m.match_id, tid))
            rl = al.rules(store, frow.generated_at) if frow else None
            pos = al.is_positional(rl, str(r.league_id), int(year.get(r.season_id) or 0))
            got = al.score(xs, al.bench_limit(rl, str(r.league_id)), al.team_bench(rl, tid),
                           snap, ids, frow, rl, pos)  # fmt: skip
            setattr(m, f"{side}_lineup", got)


def _played_matches(
    session: Session,
    ctx: Context,
    now: datetime,
    start: datetime | None = None,
    end: datetime | None = None,
    competition_id: int | None = None,
    with_clv: bool = True,
    keep: dict[str, Any] | None = None,
    with_market: bool = True,
    milestone: str | None = None,
    group: str | None = None,
    every: bool = False,
) -> tuple[list[sc.PlayedMatch], list[MatchRow], datetime | None, datetime | None, datetime]:
    """The played view's matches (each against the forecast published before kickoff and
    the market as it stood then), their rows, the first forecast time, the window start and
    end. Shared by the played view and the bets view so both read the same matches. The
    forecasts and the odds are read once; without `with_clv` (the bets view) closing-line
    value is not computed. `keep` receives every milestone's forecasts ("slots") and the
    prices ("prices") as read, for the edge view, which needs no market benchmark
    (`with_market` False). With `milestone` (Decision at: initial, T-7d, T-24h, T-60m,
    close), each match is read at that milestone's forecast, against the market when it was
    published (each bookmaker's last price from 6 h before it to 30 min after, as the edge
    test, D80); a match without that milestone is left out. Otherwise the last forecast before
    kickoff, against the last prices before kickoff. With `group`, each match carries that
    switcher group's selections (`extra`), its likeliest few, or with `every` all of them
    (the bets page)."""
    from adatta.adapters.normalize import FINISHED
    from adatta.api.market import clv_inputs, market_view, played_market, price_rows
    from adatta.eval import metrics

    end = end or now
    PR, M, C = models.ProjectionRun, models.Match, models.Competition
    first = session.scalar(select(PR.generated_at).order_by(PR.generated_at).limit(1))
    since = _utc(first) if first is not None else None
    lo = max(t for t in (start, since) if t is not None) if (start or since) else None
    where: list[Any] = [M.status.in_(FINISHED), M.kickoff_time <= end]
    if lo is not None:
        where.append(M.kickoff_time >= lo)
    if competition_id is not None:
        where.append(C.competition_id == competition_id)
    rows = [r for r in _matches(session, ctx, where)
            if (r.round or "").startswith("Regular Season") or r.tier == "cup"] \
        if since else []  # fmt: skip
    if since:  # every served competition (owner, 2026-11-27): C2 top flights, internationals
        from adatta.api import c2 as c2v

        c2_rows = _matches(session, ctx, where, leagues=list(c2v.leagues()))
        point_ids = {r.match_id for r in c2_rows}  # baseline point forecasts (D54)
        rows += c2_rows
        rows += _matches(session, ctx, where, national=True)  # every team level (D60)
    else:
        point_ids = set()
    results = _results(session, [r.match_id for r in rows])
    halves = _half_results(session, list(results)) if group else {}
    slots = _forecast_slots(session, {r.match_id: r.kickoff for r in rows if r.match_id in results})
    every_price = price_rows(session, list(slots)) if milestone == "initial" else None
    if milestone:
        read = _opening_slots(slots, every_price or []) if milestone == "initial" else slots
        forecasts = {mid: (milestone, *slot[milestone]) for mid, slot in read.items()
                     if milestone in slot}  # fmt: skip
    else:
        forecasts = _pick_slot(slots)
    priced = {
        r.match_id: r.kickoff for r in rows if r.match_id in forecasts and r.match_id in results
    }
    prices = (price_rows(session, list(priced)) if every_price is None
              else [x for x in every_price if x[0] in priced])  # fmt: skip
    if keep is not None:
        keep.update(slots=slots, prices=prices)
    cutoffs, not_before = priced, None
    if milestone:  # the market when the forecast was published (adatta.edge.clv)
        from adatta.edge.clv import DECISION_AFTER, DECISION_BEFORE

        published = {mid: _utc(forecasts[mid][1]) for mid in priced}
        cutoffs = {mid: min(published[mid] + DECISION_AFTER, _utc(k))
                   for mid, k in priced.items()}  # fmt: skip
        not_before = {mid: published[mid] - DECISION_BEFORE for mid in priced}
    market = market_view(session, cutoffs, prices, not_before) if with_market else {}
    late: dict[int, Any] = {}
    if with_market:  # owner, 2026-12-24: shown, labelled, where no pre-match price was captured
        from adatta.api.market import late_market

        late = late_market(session, [mid for mid in priced if mid not in market])
    quotes: dict[int, Any] = {}
    if group:  # the switcher's group: the bookmakers at the same moment as the main market
        from adatta.api.market import summary_quotes

        quotes = summary_quotes(session, cutoffs, not_before, MARKET_GROUPS[group])
    clv_in: dict[int, tuple[datetime, datetime, Any]] = {}
    if with_clv:
        for mid, (_, gen0, prs0) in _pick_slot({m: slots[m] for m in priced}, first=True).items():
            x0 = {q.selection: q.probability for q in prs0 if q.market_type == "1X2"}
            if {"home", "draw", "away"} <= x0.keys():
                clv_in[mid] = (gen0, priced[mid], np.array([x0["home"], x0["draw"], x0["away"]]))
    clv = clv_inputs(session, clv_in, prices)
    out: list[sc.PlayedMatch] = []
    for r in rows:
        if r.match_id not in forecasts or r.match_id not in results:
            continue
        ms, gen, prs = forecasts[r.match_id]
        sel = {(p.market_type, p.line, p.selection): p for p in prs}
        hg, ag = results[r.match_id]
        pp = c2v._p if r.match_id in point_ids else _p  # a C2 point forecast has no interval
        x = [sel[("1X2", None, s)] for s in ("home", "draw", "away")]
        p1x2 = np.array([p.probability for p in x])
        k = metrics.outcomes(hg, ag)
        over, btts = sel.get(("OU", 2.5, "over")), sel.get(("BTTS", None, "yes"))
        scores = sc.PlayedScores(
            log_loss_1x2=metrics.log_loss(p1x2, k["1X2"]), rps_1x2=metrics.rps(p1x2, k["1X2"]),
            brier_1x2=metrics.brier(p1x2, k["1X2"]),
            log_loss_ou25=None if over is None else metrics.log_loss(
                np.array([over.probability, 1 - over.probability]), k["OU2.5"]),
            log_loss_btts=None if btts is None else metrics.log_loss(
                np.array([btts.probability, 1 - btts.probability]), k["BTTS"]),
        )  # fmt: skip
        out.append(sc.PlayedMatch(
            match_id=r.match_id, kickoff=r.kickoff, competition_id=r.competition_id,
            competition=r.competition, competition_tier=r.tier, team_level=r.team_level,
            home=r.home, away=r.away, home_goals=hg, away_goals=ag, country=r.country or "",
            outcome=("home", "draw", "away")[k["1X2"]], milestone=ms, generated_at=gen,
            home_p=pp(x[0]), draw_p=pp(x[1]), away_p=pp(x[2]),
            over25=None if over is None else pp(over), btts=None if btts is None else pp(btts),
            scores=scores, market=played_market(market.get(r.match_id), hg, ag),
            late_market=_late(late.get(r.match_id), hg, ag),
            clv=clv.get(r.match_id),
            extra=add_market(group_selections(prs, group, top=not every),
                             quotes.get(r.match_id, {}),
                             played_market(market.get(r.match_id), hg, ag)) if group else [],
            home_goals_ht=halves.get(r.match_id, (None, None))[0],
            away_goals_ht=halves.get(r.match_id, (None, None))[1],
        ))  # fmt: skip
    return out, rows, since, lo, end


@dataclass(frozen=True)
class PlayedFilter:
    """The played page's filters, the bets page's own (owner, 2026-11-30). Match filters keep
    a match by its competition, country, team level and model. Selection filters (market,
    selection, gap and odds ranges, odds settled at the average or the best) keep a match with
    at least one selection above the market that meets them: the bets the bets page counts."""

    competitions: tuple[int, ...] = ()
    countries: tuple[str, ...] = ()
    level: str | None = None
    model: str | None = None  # "full" or "point" (the C2 baseline)
    markets: tuple[str, ...] = ()
    selections: tuple[str, ...] = ()
    gap_min: float | None = None  # percentage points
    gap_max: float | None = None
    odds_min: float | None = None
    odds_max: float | None = None
    settle: str = "mean"

    def by_selection(self) -> bool:
        return bool(self.markets or self.selections or self.gap_min is not None
                    or self.gap_max is not None or self.odds_min is not None
                    or self.odds_max is not None)  # fmt: skip

    def bet(self, b: sc.Bet) -> bool:
        odds = b.odds_best if self.settle == "best" else b.odds_mean
        gap = 100 * b.gap
        return ((not self.markets or b.market in self.markets)
                and (not self.selections or b.selection in self.selections)
                and (self.gap_min is None or gap >= self.gap_min)
                and (self.gap_max is None or gap <= self.gap_max)
                and (self.odds_min is None or odds >= self.odds_min)
                and (self.odds_max is None or odds <= self.odds_max))  # fmt: skip

    def keep(self, m: sc.PlayedMatch) -> bool:
        if ((self.competitions and m.competition_id not in self.competitions)
                or (self.countries and m.country not in self.countries)
                or (self.level and m.team_level != self.level)
                or (self.model and (self.model == "point") != _baseline(m.home_p))):  # fmt: skip
            return False
        return not self.by_selection() or any(self.bet(b) for b in bet_rows(m, m.country))


def played(
    session: Session,
    ctx: Context,
    now: datetime,
    start: datetime | None = None,
    end: datetime | None = None,
    competition_id: int | None = None,
    filters: PlayedFilter | None = None,
    milestone: str | None = None,
    group: str | None = None,
) -> sc.PlayedList:
    """Finished matches of every served competition (the five's leagues and cups, the C2
    top flights, senior internationals) against the forecast published before their kickoff
    (docs/DASHBOARD_TASKS.md, played view). Every summary is over the filtered matches."""
    out, rows, since, lo, end = _played_matches(session, ctx, now, start, end, competition_id,
                                                milestone=milestone, group=group)  # fmt: skip
    if filters is not None:
        out = [m for m in out if filters.keep(m)]
    _lineup_scores(session, ctx.store, out, {r.match_id: r for r in rows})
    out.sort(key=lambda m: (m.kickoff, m.match_id), reverse=True)
    summary = [_summary("all", None, out)] if out else []
    comps: dict[int, list[sc.PlayedMatch]] = {}
    for m in out:
        comps.setdefault(m.competition_id, []).append(m)
    country = {r.competition_id: r.country for r in rows}
    summary += [
        _summary(v[0].competition, cid, v, v[0].competition_tier, country[cid] or "")
        for cid, v in sorted(comps.items(), key=lambda kv: competition_order(
            country[kv[0]], kv[1][0].competition_tier, kv[1][0].competition))
    ]  # fmt: skip
    return sc.PlayedList(
        generated_at=now,
        forecasts_since=since,
        start=lo,
        end=end,
        uniform_log_loss_1x2=float(np.log(3)),
        summary=summary,
        reliability=_reliability(out),
        trend=_trend(out),
        matches=out,
    )


def _reliability(ms: list[sc.PlayedMatch], bins: int = 10) -> list[sc.ReliabilityBin]:
    """1X2 calibration: every outcome's forecast probability pooled, in equal-width bins."""
    p = np.array([[m.home_p.p, m.draw_p.p, m.away_p.p] for m in ms]).reshape(-1)
    y = np.array([[m.outcome == o for o in ("home", "draw", "away")] for m in ms],
                 dtype=float).reshape(-1)  # fmt: skip
    out = []
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        sel = (p >= lo) & ((p < hi) if i < bins - 1 else (p <= hi))
        if sel.any():
            out.append(sc.ReliabilityBin(lo=lo, hi=hi, n=int(sel.sum()),
                                         predicted=float(p[sel].mean()),
                                         observed=float(y[sel].mean())))  # fmt: skip
    return out


TREND_MIN = 10  # the running gap starts once this many matches have a market


def _trend(ms: list[sc.PlayedMatch]) -> list[sc.TrendPoint]:
    """The cumulative 1X2 log loss of ours and the market's, by kickoff day (UTC)."""
    xs = sorted((m for m in ms if m.market is not None), key=lambda m: (m.kickoff, m.match_id))
    ours, mkt, out = [], [], []
    for i, m in enumerate(xs):
        assert m.market is not None
        ours.append(m.scores.log_loss_1x2)
        mkt.append(m.market.scores.log_loss_1x2)
        day = _utc(m.kickoff).strftime("%Y-%m-%d")
        if i + 1 < len(xs) and _utc(xs[i + 1].kickoff).strftime("%Y-%m-%d") == day:
            continue
        if len(ours) < TREND_MIN:  # a handful of matches would set the scale
            continue
        d = _mean_score("diff", [a - b for a, b in zip(ours, mkt, strict=True)])
        out.append(sc.TrendPoint(day=day, n=len(ours), ours=float(np.mean(ours)),
                                 market=float(np.mean(mkt)), diff=d.mean, diff_lo=d.lo,
                                 diff_hi=d.hi))  # fmt: skip
    return out


def live(session: Session, ctx: Context, now: datetime, feed: Any | None,
         group: str | None = None) -> sc.LiveList:  # fmt: skip
    """Matches in play in every served competition (the played view's scope: the bundles
    and their cups, the C2 top flights, the national competitions at every team level): the
    provider's live score beside the latest projection published before kickoff
    (docs/DASHBOARD_TASKS.md, in play; no in-play recalculation). The provider is not asked
    unless one of these matches is in the live window; one request covers them all."""
    from adatta.adapters.api_football_capture import NO_MATCH
    from adatta.adapters.normalize import FINISHED
    from adatta.api import c2 as c2v
    from adatta.api import live as lv

    M = models.Match
    window = [M.kickoff_time >= now - lv.WINDOW_BEFORE, M.kickoff_time <= now + lv.WINDOW_AHEAD]
    c2_rows = _matches(session, ctx, window, leagues=list(c2v.leagues()))
    point_ids = {r.match_id for r in c2_rows}  # baseline point forecasts (D54)
    every = _matches(session, ctx, window) + c2_rows + _matches(session, ctx, window,
                                                                national=True)  # fmt: skip
    rows = [r for r in every if r.status not in FINISHED | NO_MATCH]
    if not rows:
        return sc.LiveList(generated_at=now, fetched_at=None, note=None, matches=[])
    if feed is None:
        return sc.LiveList(generated_at=now, fetched_at=None, note="live feed not configured",
                           matches=[])  # fmt: skip
    snap = feed.get(now, sorted({r.league_id for r in rows}))
    by_ref = {str(s.fixture_id): s for s in snap.states}
    playing = [(r, by_ref[r.source_ref]) for r in rows if r.source_ref in by_ref]
    kicks = {r.match_id: r.kickoff for r, _ in playing}
    forecasts = _pre_kickoff_forecasts(session, kicks)
    markets = _kickoff_market_lines(session, kicks)
    live_quotes: dict[int, Any] = {}
    if group:  # the switcher's group: the bookmakers at kickoff, as the main market
        from adatta.api.market import summary_quotes

        live_quotes = summary_quotes(session, kicks, markets=MARKET_GROUPS[group])
    out = []
    for r, s in playing:
        forecast = None
        if r.match_id in forecasts:
            ms, gen, prs = forecasts[r.match_id]
            pp = c2v._p if r.match_id in point_ids else _p  # a C2 point forecast: no interval
            if {"home", "draw", "away"} <= {p.selection for p in prs if p.market_type == "1X2"}:
                h = _headline(ms, prs, pp)
                forecast = sc.LiveForecast(milestone=ms, generated_at=gen, home=h.home,
                                           draw=h.draw, away=h.away, over25=h.over25,
                                           btts=h.btts)  # fmt: skip
                if group:
                    forecast.extra = add_market(group_selections(prs, group),
                                                 live_quotes.get(r.match_id, {}),
                                                 markets.get(r.match_id))  # fmt: skip
        out.append((r, sc.LiveMatch(
            match_id=r.match_id, kickoff=r.kickoff, competition_id=r.competition_id,
            competition=r.competition, competition_tier=r.tier, team_level=r.team_level,
            home=r.home, away=r.away, status=s.status, country=r.country or "",
            elapsed=s.elapsed, extra=s.extra,
            home_goals=s.home_goals, away_goals=s.away_goals, forecast=forecast,
            market=markets.get(r.match_id),
        )))  # fmt: skip
    out.sort(key=lambda t: (competition_order(t[0].country, t[0].tier, t[0].competition),
                            t[0].kickoff, t[0].match_id))  # fmt: skip
    return sc.LiveList(generated_at=now, fetched_at=snap.fetched_at, note=snap.note,
                       matches=[m for _, m in out])  # fmt: skip


def group_bets(m: sc.PlayedMatch, country: str) -> list[sc.Bet]:
    """A switcher group's bets (`m.extra`, every selection): each selection we rated above
    the market (odds_summary's consensus, margin removed) at its quoted odds, settled on the
    90-minute score, a half-time market on the half-time score (none without one). A
    two-way market stored on one side gets its complement."""
    from adatta.sim import derived

    sels = list(m.extra)
    have = {(s.market, s.line, s.selection) for s in sels}
    for s in m.extra:
        pair = derived.TWO_WAY.get(s.market)
        if pair and s.selection in pair:
            other = pair[1 - pair.index(s.selection)]
            if (s.market, s.line, other) not in have:
                sels.append(s.model_copy(update={"selection": other, "mkt": None,
                                                 "prob": sc.Prob(p=1 - s.prob.p)}))  # fmt: skip
    ht = None
    if m.home_goals_ht is not None and m.away_goals_ht is not None:
        ht = (m.home_goals_ht, m.away_goals_ht)
    out = []
    for s in sels:
        q = s.mkt
        if q is None or s.prob.p - q.p <= 0 or (s.market in derived.HALF and ht is None):
            continue
        out.append(sc.Bet(
            match_id=m.match_id, kickoff=m.kickoff, competition_id=m.competition_id,
            competition=m.competition, country=country, tier=m.competition_tier,
            team_level=m.team_level, home=m.home, away=m.away, home_goals=m.home_goals,
            away_goals=m.away_goals, market=derived.market_name(s.market, s.line),
            selection=s.selection, market_type=s.market, line=s.line,
            market_label=derived.market_label(s.market, s.line),
            label=derived.selection_label(s.market, s.line, s.selection), ours=s.prob.p,
            market_p=q.p, gap=s.prob.p - q.p, odds_mean=q.mean, odds_best=q.best,
            bookmakers=q.books,
            won=derived.came_in(s.market, s.line, s.selection, m.home_goals, m.away_goals, ht),
            point=_baseline(m.home_p), milestone=m.milestone,
        ))  # fmt: skip
    return out


def bet_rows(m: sc.PlayedMatch, country: str) -> list[sc.Bet]:
    """Every selection of a played match that we rated above the market before kickoff, as a
    1-unit bet at the bookmakers' odds as quoted, settled on the 90-minute score. A selection
    whose odds were not quoted whole (no price) is not a bet."""
    k = m.market
    if k is None:
        return []
    goals = m.home_goals + m.away_goals
    picks: list[tuple[str, str, float, float | None, bool]] = [
        ("1X2", s, p.p, mp, m.outcome == s)
        for s, p, mp in (("home", m.home_p, k.home), ("draw", m.draw_p, k.draw),
                         ("away", m.away_p, k.away))
    ]  # fmt: skip
    if m.over25 is not None and k.over25 is not None:
        picks += [("OU2.5", "over", m.over25.p, k.over25, goals > 2.5),
                  ("OU2.5", "under", 1 - m.over25.p, 1 - k.over25, goals < 2.5)]  # fmt: skip
    if m.btts is not None and k.btts is not None:
        both = m.home_goals > 0 and m.away_goals > 0
        picks += [("BTTS", "yes", m.btts.p, k.btts, both),
                  ("BTTS", "no", 1 - m.btts.p, 1 - k.btts, not both)]  # fmt: skip
    out = []
    for market, sel, ours, mp, won in picks:
        price = k.prices.get(sel)
        if mp is None or price is None or ours - mp <= 0:
            continue
        out.append(sc.Bet(
            match_id=m.match_id, kickoff=m.kickoff, competition_id=m.competition_id,
            competition=m.competition, country=country, tier=m.competition_tier,
            team_level=m.team_level, home=m.home, away=m.away, home_goals=m.home_goals,
            away_goals=m.away_goals, market=market, selection=sel, ours=ours, market_p=mp,
            gap=ours - mp, odds_mean=price.mean, odds_best=price.best,
            bookmakers=price.bookmakers, won=won, point=_baseline(m.home_p), milestone=m.milestone,
        ))  # fmt: skip
    return out


# Expecting too few goals flatters these (2026-12-22 diagnosis: Over 2.5 came in 57.7% against
# our 52.0% on 921 club matches, most on the Phase 1a leagues and the cups). Marked on the bets
# page until the goal level's live test (D110, register O17) has its first look read.
GOALS_CAUTION = frozenset({("1X2", "draw"), ("OU2.5", "under"), ("BTTS", "no")})
GOALS_READ = "goal_level/look1.json"  # adatta.eval.goal_level.VERDICT's first look


def goals_caution(store: Any, bets: list[sc.Bet]) -> bool:
    """Mark the club bets that expecting too few goals flatters, while O17 is unread; whether
    the mark is in force."""
    from adatta.adapters.storage import try_get

    on = store is not None and try_get(store, GOALS_READ) is None
    for b in bets:
        b.goals_caution = on and b.tier != "national" and (b.market, b.selection) in GOALS_CAUTION
    return on


def bets(session: Session, ctx: Context, now: datetime, milestone: str | None = None,
         group: str | None = None, start: datetime | None = None,
         end: datetime | None = None) -> sc.BetList:  # fmt: skip
    """Every played match's selections we rated above the market (the played view's matches,
    forecasts and market), for the bets page; it filters and totals them itself. With
    `milestone`, at that forecast and the odds when it was published (Decision at). With
    `group`, that switcher group's markets (D81) against odds_summary, else 1X2, O/U 2.5 and
    BTTS. `start` and `end` bound the kickoffs (the bets channel's recent results)."""
    out, rows, since, _, _ = _played_matches(session, ctx, now, start=start, end=end,
                                             with_clv=False, milestone=milestone, group=group,
                                             every=True)  # fmt: skip
    country = {r.match_id: r.country for r in rows}
    rows_of = group_bets if group else bet_rows
    found = [b for m in out for b in rows_of(m, country.get(m.match_id) or "")]
    found.sort(key=lambda b: (b.kickoff, b.match_id, b.market, b.selection))
    caution = goals_caution(ctx.store, found)
    return sc.BetList(generated_at=now, forecasts_since=since, bets=found, goals_caution=caution)


# --------------------------------------------------------------------- edge analytics (D80)

EDGE_TTL = timedelta(minutes=5)  # the played matches' forecasts and odds, kept between filters
_EDGE_CACHE: dict[str, tuple[datetime, Any]] = {}
FAV_BANDS = ((0.5, 1.01, "favourite (close ≥ 50%)"), (0.25, 0.5, "middle (25–50%)"),
             (0.0, 0.25, "longshot (< 25%)"))  # fmt: skip
WIDTH_BANDS = ((0.0, 0.10, "narrow (< 10 pts)"), (0.10, 0.20, "medium (10–20 pts)"),
               (0.20, 1.01, "wide (≥ 20 pts)"))  # fmt: skip
EV_BINS = (0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30)
MODEL_LABEL = {"full": "Full model", "cup": "League model on a cup tie",
               "baseline": "Baseline (C2)", "team-only": "Team-only (internationals)"}  # fmt: skip


@dataclass(frozen=True)
class EdgeMeta:
    competition_id: int
    competition: str
    country: str
    tier: str
    team_level: str
    model: str  # MODEL_LABEL's keys


@dataclass(frozen=True)
class EdgeInputs:
    sels: list[Any]  # adatta.edge.clv.Selection, every milestone and odds source
    fc: dict[str, list[tuple[int, str, str, float, bool]]]  # milestone -> FcRow
    meta: dict[int, EdgeMeta]
    odds_since: datetime | None
    kickoffs: dict[int, datetime]
    # a switcher group's (D81): its market names and selections in the group's order, labelled
    names: dict[str, str] = field(default_factory=dict)
    sel_names: dict[tuple[str, str], str] = field(default_factory=dict)


def _group_forecast(prs: list[models.MarketProjection], group: str,
                    unname: dict[str, tuple[str, float | None]]) -> Any:  # fmt: skip
    """A milestone's forecast of a group's markets, keyed by (market name, selection) as the
    edge definitions are (adatta.edge.clv.Forecast); a two-way market stored on one side
    gets its complement. `unname` receives each name's market type and line."""
    from adatta.sim import derived

    out: dict[tuple[str, str], tuple[float, float | None]] = {}
    for p in prs:
        if p.market_type not in MARKET_GROUPS[group] or p.selection == "other":
            continue
        lo, hi = _edge_interval(p)
        width = None if lo is None or hi is None else float(hi - lo)
        name = derived.market_name(p.market_type, p.line)
        unname[name] = (p.market_type, p.line)
        out[(name, p.selection)] = (p.probability, width)
        pair = derived.TWO_WAY.get(p.market_type)
        if pair and p.selection in pair:
            out.setdefault((name, pair[1 - pair.index(p.selection)]), (1 - p.probability, width))
    return out


def _sel_rank(k: tuple[str, str]) -> tuple[int, str]:
    """A selection's place within its market, as the dashboard lists them."""
    from adatta.sim import derived

    sel = k[1]
    for seq in (("home", "draw", "away"), ("over", "under"), ("yes", "no"), ("1", "X", "2"),
                ("1X", "12", "X2"), derived.MARKETS[("SCORE", None)],
                tuple(f"{a}/{b}" for a in "1X2" for b in "1X2")):  # fmt: skip
        if sel in seq:
            return seq.index(sel), sel
    return 99, sel


def edge_inputs(session: Session, ctx: Context, now: datetime,
                refresh: bool = False, group: str | None = None) -> EdgeInputs:  # fmt: skip
    """Every played match's selections at every milestone and odds source, with each
    milestone's forecasts and outcomes for the calibration cross-check, read once and kept
    EDGE_TTL in the process (a filter change does not read the database again). With
    `group`, that switcher group's markets (D81), priced from odds_summary; the calibration
    cross-check stays on the five main outcomes of the same matches."""
    from adatta.edge import clv

    hit = _EDGE_CACHE.get(f"inputs:{group}")
    if hit is not None and not refresh and now - hit[0] < EDGE_TTL:
        return cast(EdgeInputs, hit[1])
    keep: dict[str, Any] = {}
    out, rows, _, _, _ = _played_matches(session, ctx, now, with_clv=False, keep=keep,
                                         with_market=False)  # fmt: skip
    slots: Slots = _opening_slots(keep.get("slots", {}), keep.get("prices", []))
    quotes: dict[int, list[clv.Quote]] = {}
    for mid, bk, mk, sel, (obs, odds) in keep.get("prices", []):
        quotes.setdefault(mid, []).append((bk, mk, sel, obs, odds))
    by_id = {r.match_id: r for r in rows}
    sels: list[Any] = []
    fc: dict[str, list[tuple[int, str, str, float, bool]]] = {}
    meta: dict[int, EdgeMeta] = {}
    names: dict[str, str] = {}
    sel_names: dict[tuple[str, str], str] = {}
    sq: dict[int, list[clv.SumQuote]] = {}
    halves: dict[int, tuple[int, int]] = {}
    unname: dict[str, tuple[str, float | None]] = {}
    if group:
        from adatta.api.market import summary_rows
        from adatta.sim import derived

        ids = [m.match_id for m in out]
        halves = _half_results(session, ids)
        for mid, mk, line, sel, obs, fp, mean, best, books, so, sp in summary_rows(
                session, ids, MARKET_GROUPS[group]):  # fmt: skip
            name = derived.market_name(mk, line)
            sq.setdefault(mid, []).append((name, sel, obs, fp, mean, best, books, so, sp))
        obs_all = [q[2] for qs in sq.values() for q in qs]
    forecast_keys: set[tuple[str, str]] = set()
    for m in out:
        r = by_id[m.match_id]
        model = ("baseline" if _baseline(m.home_p) else "team-only" if r.tier == "national"
                 else "cup" if r.tier == "cup" else "full")  # fmt: skip
        meta[m.match_id] = EdgeMeta(m.competition_id, m.competition, r.country or "", r.tier,
                                    m.team_level, model)  # fmt: skip
        forecasts = {
            ms: (gen, clv.forecast((p.market_type, p.line, p.selection, p.probability,
                                    *_edge_interval(p)) for p in prs))
            for ms, (gen, prs) in slots.get(m.match_id, {}).items() if ms in clv.MILESTONES
        }  # fmt: skip
        won = clv.outcomes(m.home_goals, m.away_goals)
        for ms, (_, f) in forecasts.items():
            fc.setdefault(ms, []).extend((m.match_id, mk, s, p, won[(mk, s)])
                                         for (mk, s), (p, _) in f.items())  # fmt: skip
        if not group:
            sels += clv.selections(m.match_id, m.kickoff, forecasts,
                                   quotes.get(m.match_id, []),
                                   (m.home_goals, m.away_goals))  # fmt: skip
            continue
        ht = halves.get(m.match_id)
        gf = {
            ms: (gen, _group_forecast(prs, group, unname))
            for ms, (gen, prs) in slots.get(m.match_id, {}).items()
            if ms in clv.MILESTONES
        }
        keys = {k for _, f in gf.values() for k in f}  # fmt: skip
        forecast_keys |= keys
        settled = {
            (n, s): derived.came_in(*unname[n], s, m.home_goals, m.away_goals, ht)
            for n, s in keys if ht is not None or unname[n][0] not in derived.HALF
        }  # fmt: skip
        sels += clv.summary_selections(m.match_id, _utc(m.kickoff), gf,
                                       sq.get(m.match_id, []), settled)  # fmt: skip
    if group == "goals":  # O/U 2.5 is priced from odds_snapshot (the main markets), not the summary
        sels += [x for x in edge_inputs(session, ctx, now, refresh).sels if x.market == "OU2.5"]
    if group:  # the options: the markets we forecast, in the group's order, lines ascending
        order = sorted(
            forecast_keys,
            key=lambda k: (
                MARKET_GROUPS[group].index(unname[k[0]][0]),
                unname[k[0]][1] or 0.0,
                _sel_rank(k),
            ),
        )
        names = {n: derived.market_label(*unname[n]) for n, _ in order}
        sel_names = {(n, s): derived.selection_label(*unname[n], s) for n, s in order}
    obs = obs_all if group else [q[3] for qs in quotes.values() for q in qs]
    res = EdgeInputs(sels, fc, meta, min(obs) if obs else None,
                     {m.match_id: _utc(m.kickoff) for m in out}, names, sel_names)  # fmt: skip
    _EDGE_CACHE[f"inputs:{group}"] = (now, res)
    return res


def _interval(x: tuple[float, float | None, float | None]) -> sc.EdgeInterval:
    return sc.EdgeInterval(mean=x[0], lo=x[1], hi=x[2])


def _edge_row(key: str, label: str, sels: list[Any],
              fc: list[tuple[int, str, str, float, bool]]) -> sc.EdgeSummary | None:  # fmt: skip
    from adatta.edge import stats

    s = stats.summarize(sels, fc)
    if s is None:
        return None
    return sc.EdgeSummary(
        key=key, label=label, n=s.n, matches=s.matches, clv=_interval(s.clv),
        roi=_interval(s.roi), ev=s.ev, edge=s.edge, hit_rate=s.hit_rate, ours=s.ours,
        hit_minus_ours=_interval(s.hit_minus_ours),
        calibration=[sc.EdgeEce(market=c.market, selection=c.selection, n=c.n, ece=c.ece,
                                limit=c.limit, passed=c.passed) for c in s.calibration],
        thin=s.thin, verdict=s.label,
    )  # fmt: skip


def _band(v: float | None, bands: tuple[tuple[float, float, str], ...], none: str) -> str:
    if v is None:
        return none
    return next((lab for lo, hi, lab in bands if lo <= v < hi), none)


def _edge_trend(sels: list[Any]) -> list[sc.EdgeTrendPoint]:
    """The running mean CLV by kickoff week, clustered by match, from the first week on."""
    from adatta.edge import stats

    s = sorted((x for x in sels if x.clv is not None), key=lambda x: x.kickoff)
    weeks: dict[str, list[Any]] = {}
    for x in s:
        weeks.setdefault(f"{harness_week(x.kickoff):%Y-%m-%d}", []).append(x)
    out, run = [], []
    for wk, xs in weeks.items():
        run += xs
        c = stats.clustered(np.array([x.clv for x in run]),
                            np.array([x.match_id for x in run], dtype=np.int64))  # fmt: skip
        out.append(sc.EdgeTrendPoint(
            week=wk, n=len(run), matches=len({x.match_id for x in run}), clv=_interval(c),
            week_n=len(xs), week_clv=float(np.mean([x.clv for x in xs])),
        ))  # fmt: skip
    return out


def harness_week(t: datetime) -> datetime:
    t = _utc(t)
    return (t - timedelta(days=t.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)


def edge_excluded(session: Session, inp: EdgeInputs, leagues: tuple[int, ...]) -> set[int]:
    """The matches of the edge test's excluded provider leagues (2026-12-06 amendment)."""
    if not leagues:
        return set()
    C = models.Competition
    comps = set(session.scalars(select(C.competition_id).where(
        C.source_id == SOURCE_ID, C.source_ref.in_([str(x) for x in leagues]))))  # fmt: skip
    return {mid for mid, m in inp.meta.items() if m.competition_id in comps}


def edge_dropped(inp: EdgeInputs, markets: tuple[tuple[str, tuple[str, ...]], ...]
                 ) -> frozenset[tuple[int, str]]:  # fmt: skip
    """The (match, market) pairs the edge test leaves out by tier (D158, 2026-12-25)."""
    by_tier = dict(markets)
    return frozenset((mid, mk) for mid, m in inp.meta.items() for mk in by_tier.get(m.tier, ()))


def _edge_test(inp: EdgeInputs, store: Any, now: datetime,
               excluded: set[int] | None = None) -> sc.EdgeTest:  # fmt: skip
    from adatta.edge import gate

    g = gate.load()
    sels, _ = gate.population(inp.sels, [], excluded or set(),
                              edge_dropped(inp, g.exclude_markets))  # fmt: skip
    pr = gate.progress(sels, g, now)
    v = gate.stored(store) if store is not None else None
    status = ("passed" if v and v.get("passed") else "failed" if v else
              "not started" if now < g.window_from else
              "open" if now < g.opens_after else "ready to read")  # fmt: skip
    checks = []
    if v:
        c = v["clv"]
        span = f"{c['mean']:+.2%} [{c['lo']:+.2%}, {c['hi']:+.2%}]"
        checks.append(sc.EdgeTestCheck(name="CLV above 0", passed=c["pass"], detail=span))
        for e in v["calibration"]:
            checks.append(sc.EdgeTestCheck(
                name=f"ECE {e['market']} {e['selection']}", passed=e["pass"],
                detail=f"{e['ece']:.4f} vs noise floor {e['limit']:.4f}"))  # fmt: skip
        h = v["hit_minus_ours"]
        span = f"{h['mean']:+.2%} [{h['lo']:+.2%}, {h['hi']:+.2%}]"
        checks.append(sc.EdgeTestCheck(name="Hit rate minus ours reaches 0", passed=h["pass"],
                                       detail=span))  # fmt: skip
    return sc.EdgeTest(
        rule="EV > 0 at the consensus's average quoted odds; CLV against the de-margined "
             "closing consensus", milestone=g.milestone, markets=list(g.markets),
        window_from=g.window_from, window_to=g.window_to, opens_after=g.opens_after,
        selections=pr["selections"], matches=pr["matches"], status=status, checks=checks,
    )  # fmt: skip


def edge_test_status(session: Session, ctx: Context, now: datetime) -> sc.EdgeTest:
    """The edge test's status alone, counts only until read (D96's daily digest)."""
    from adatta.edge import gate

    inp = edge_inputs(session, ctx, now)
    return _edge_test(inp, ctx.store, now, edge_excluded(session, inp, gate.load().exclude_leagues))


def edge(session: Session, ctx: Context, now: datetime, milestone: str = "T-24h",
         source: str = "consensus", markets: list[str] | None = None,
         selections: list[str] | None = None, competitions: list[int] | None = None,
         countries: list[str] | None = None, level: str | None = None,
         model: str | None = None, start: datetime | None = None, end: datetime | None = None,
         refresh: bool = False, group: str | None = None) -> sc.EdgeView:  # fmt: skip
    """The edge analytics view (§16.4, D80): the CLV trend, §15.3's segments each with its
    count, interval and calibration cross-check, and the EV distribution, for one milestone
    and odds source under the filters; plus the edge test's status (counts only until read).
    With `group`, a switcher group's markets (D81); the edge test stays on its own markets.
    A selection filter is a selection ("home") or a market and selection ("OU1.5 over").
    Evaluation only: nothing here reaches a model (principle 1)."""
    from adatta.edge import clv

    inp = edge_inputs(session, ctx, now, refresh, group)
    main = edge_inputs(session, ctx, now, refresh) if group else inp
    from adatta.edge import gate as _gate

    excluded = edge_excluded(session, main, _gate.load().exclude_leagues)
    if group:
        market_order = list(inp.names.items())
        sel_order = [(f"{n} {s}", lab) for (n, s), lab in inp.sel_names.items()]
        sel_options = [sc.EdgeOption(value=s, label=lab, group=n)
                       for (n, s), lab in inp.sel_names.items()]  # fmt: skip
    else:
        market_order = [(m, m) for m in clv.MARKETS]
        sel_order = [(f"{m} {s}", f"{m} {s}") for m, (_, _, ss) in clv.MARKETS.items()
                     for s in ss]  # fmt: skip
        sel_options = [sc.EdgeOption(value=s, label=s, group=m)
                       for m, (_, _, ss) in clv.MARKETS.items() for s in ss]  # fmt: skip
    meta = inp.meta

    def match_ok(mid: int, kickoff: datetime) -> bool:
        e = meta[mid]
        return ((not competitions or e.competition_id in competitions)
                and (not countries or e.country in countries)
                and (not level or e.team_level == level) and (not model or e.model == model)
                and (start is None or kickoff >= start)
                and (end is None or kickoff <= end))  # fmt: skip

    pool = [x for x in inp.sels if match_ok(x.match_id, x.kickoff)
            and (not markets or x.market in markets)
            and (not selections or x.selection in selections
                 or f"{x.market} {x.selection}" in selections)]  # fmt: skip
    kick = {x.match_id: x.kickoff for x in inp.sels}
    fc_ok = {mid for mid in meta if mid in kick and match_ok(mid, kick[mid])}
    fc = {ms: [r for r in rows if r[0] in fc_ok] for ms, rows in inp.fc.items()}
    cur = [x for x in pool if x.milestone == milestone and x.source == source]
    f_cur = fc.get(milestone, [])

    def table(dim: str, title: str, groups: list[tuple[str, str, list[Any]]],
              f: list[tuple[int, str, str, float, bool]] = f_cur) -> sc.EdgeSegments:  # fmt: skip
        rows = [r for k, lab, xs in groups if xs and (r := _edge_row(k, lab, xs, f)) is not None]
        return sc.EdgeSegments(dimension=dim, title=title, rows=rows)

    Groups = list[tuple[str, str, list[Any]]]

    def by(key: Any, order: list[tuple[str, str]] | None = None) -> Groups:
        g: dict[str, list[Any]] = {}
        for x in cur:
            g.setdefault(key(x), []).append(x)
        keys = order or [(k, k) for k in sorted(g)]
        return [(k, lab, g.get(k, [])) for k, lab in keys]

    comps = sorted({(meta[x.match_id].competition_id, meta[x.match_id].competition,
                     meta[x.match_id].country, meta[x.match_id].tier) for x in cur},
                   key=lambda c: competition_order(c[2], c[3], c[1]))  # fmt: skip
    segments = [
        table(
            "source",
            "Odds source",
            [
                (s, s, [x for x in pool if x.milestone == milestone and x.source == s])
                for s in clv.SOURCES
            ],
        ),
        sc.EdgeSegments(
            dimension="milestone",
            title="Time to kickoff (milestone)",
            rows=[
                r
                for ms in clv.MILESTONES
                if (
                    r := _edge_row(
                        ms,
                        ms,
                        [x for x in pool if x.milestone == ms and x.source == source],
                        fc.get(ms, []),
                    )
                )
                is not None
            ],
        ),  # fmt: skip
        table("market", "Market", by(lambda x: x.market, market_order)),
        table("selection", "Selection", by(lambda x: f"{x.market} {x.selection}", sel_order)),
        table(
            "favourite",
            "Favourite or underdog (closing market)",
            by(lambda x: _band(x.close_p, FAV_BANDS, "?"), [(b[2], b[2]) for b in FAV_BANDS]),
        ),
        table(
            "confidence",
            "Confidence (our 90% interval width)",
            by(
                lambda x: _band(x.width, WIDTH_BANDS, "point forecast"),
                [(b[2], b[2]) for b in WIDTH_BANDS] + [("point forecast", "point forecast")],
            ),
        ),
        table("model", "Model", by(lambda x: meta[x.match_id].model, list(MODEL_LABEL.items()))),
        table("level", "Team level", by(lambda x: meta[x.match_id].team_level)),
        table("country", "Country", by(lambda x: meta[x.match_id].country)),
        table(
            "competition",
            "Competition",
            by(
                lambda x: str(meta[x.match_id].competition_id),
                [(str(c[0]), f"{c[2]} · {c[1]}") for c in comps],
            ),
        ),  # fmt: skip
    ]
    evs = [x for x in cur if x.clv is not None]
    hist = []
    for i, lo in enumerate(EV_BINS):
        hi = EV_BINS[i + 1] if i + 1 < len(EV_BINS) else None
        xs = [x for x in evs if x.ev >= lo and (hi is None or x.ev < hi)]
        mean = float(np.mean([x.clv for x in xs])) if xs else None
        hist.append(sc.EdgeHistBin(lo=lo, hi=hi, n=len(xs), clv=mean))
    every = set(inp.meta)
    options = {
        "milestone": [sc.EdgeOption(value=m, label=m) for m in clv.MILESTONES],
        "source": [sc.EdgeOption(value=s, label=s) for s in clv.SOURCES],
        "market": [sc.EdgeOption(value=m, label=lab) for m, lab in market_order],
        "selection": sel_options,
        "model": [sc.EdgeOption(value=k, label=v) for k, v in MODEL_LABEL.items()],
        "level": [
            sc.EdgeOption(value=v, label=v) for v in sorted({meta[m].team_level for m in every})
        ],  # fmt: skip
        "country": [
            sc.EdgeOption(value=v, label=v) for v in sorted({meta[m].country for m in every})
        ],  # fmt: skip
        "competition": [
            sc.EdgeOption(value=str(c[0]), label=c[1], group=c[2])
            for c in sorted(
                {
                    (meta[m].competition_id, meta[m].competition, meta[m].country, meta[m].tier)
                    for m in every
                },
                key=lambda c: competition_order(c[2], c[3], c[1]),
            )
        ],  # fmt: skip
    }
    return sc.EdgeView(
        generated_at=now, odds_since=inp.odds_since, milestone=milestone, source=source,
        headline=_edge_row("all", "All selections", cur, f_cur), trend=_edge_trend(cur),
        segments=segments, ev_hist=hist, test=_edge_test(main, ctx.store, now, excluded),
        options=options,
    )  # fmt: skip


def edge_strip(session: Session, view: sc.MatchView, now: datetime) -> sc.EdgeStrip | None:
    """§16.3's collapsed edge strip: every selection of the latest milestone published before
    kickoff, against the consensus at that forecast's decision time (EV, probability edge),
    and once the match has kicked off, its close (CLV). A comparison until the edge test
    passes."""
    from adatta.api.market import price_rows
    from adatta.edge import clv

    h = view.header
    kickoff = _utc(h.kickoff)
    ms = [m for m in view.milestones if m.milestone in clv.MILESTONES
          and _utc(m.generated_at) < kickoff]  # fmt: skip
    if not ms:
        return None
    last = ms[-1]
    f = clv.forecast((s.market, s.line, s.selection, s.prob.p, s.prob.lo, s.prob.hi)
                     for s in last.selections)  # fmt: skip
    quotes = [(bk, mk, sel, obs, odds) for _, bk, mk, sel, (obs, odds)
              in price_rows(session, [h.match_id])]  # fmt: skip
    closed = now >= kickoff
    score = (h.result.home_goals, h.result.away_goals) if h.result is not None else None
    sels = clv.selections(h.match_id, kickoff, {last.milestone: (_utc(last.generated_at), f)},
                          quotes, score, milestones=[last.milestone], sources=["consensus"],
                          every=True, closed=closed)  # fmt: skip
    if not sels:
        return None
    # D158 part 7: each pick carries its market's label (a two-way market's label is its stored
    # side's, the other side being its complement)
    label = {clv.FEED[s.market]: s.status for s in last.selections
             if s.market in clv.FEED and s.line == clv.MARKETS[clv.FEED[s.market]][1]}  # fmt: skip
    return sc.EdgeStrip(milestone=last.milestone, generated_at=_utc(last.generated_at), rows=[
        sc.EdgeStripRow(market=x.market, selection=x.selection, ours=x.ours,
                        market_p=x.decision_p, odds=x.odds, books=x.books, ev=x.ev,
                        edge=x.edge, close_p=x.close_p, clv=x.clv, won=x.won,
                        status=label.get(x.market))
        for x in sels
    ])  # fmt: skip


def market_counts(session: Session) -> dict[tuple[int, int], int]:
    """D92: matches with a stored price per (competition_id, season year), for the coverage
    page. Odds stay in adatta/api/market.py; this returns counts only."""
    from adatta.api.market import matches_priced

    return matches_priced(session)
