"""D129: play-offs between two modelled sides (docs/BEYOND_LEAGUES_PLAN.md "Play-offs
between two modelled sides"). No API requests.

Step 1, the rules (`config/playoff_rules.yml`): each play-off round of the five bundles'
leagues, by league, season and round, checked against every stored tie of 2016-2023 and
2026 (the holdout seasons are not read), as B0 checked the cups. Where a rule says a level
tie goes to the better-placed side (`level: seed`), the check also confirms that side went
through: the one seen later in that season's play-offs, or, after a final, the one in the
higher league (or still in the league) the next season.

Step 2, the dev reference: A1's scoring of the 2019-2023 play-off matches between two sides
of one bundle's leagues (`cup_backtest.score_season` on play-off targets: the bundle's
production weekly refit as of the match's Monday, the listed home side's league intercept
and home term, a swapped venue scored with the sides exchanged). Reported, not gated: about
140 matches can't gate. A Monday without a cached refit is fitted and cached, so it runs in
CI (`.github/workflows/playoffs.yml`); CI logs carry metrics only.

    uv run python -m adatta.eval.playoffs rules       # the check (local, no requests)
    uv run python -m adatta.eval.playoffs plan        # targets and refit weeks; fits nothing
    uv run --frozen --group model python -m adatta.eval.playoffs run \\
        --bundle italy --season 2021 --upload RUN_ID  # one bundle x season (CI)
    uv run python -m adatta.eval.playoffs assemble --fetch RUN_ID
"""

from __future__ import annotations

import argparse
import io
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from adatta.eval.selection import DEV
from adatta.features import cup_ties, knockout

RULES_PATH = Path("config/playoff_rules.yml")
SEASONS = (*range(2016, 2024), 2026)  # warm-up and dev, and the live season; no holdout
REGULAR = "Regular Season"
PREFIX = "playoffs"
OUT_DEFAULT = "reports/playoffs"
FINISHED = ("FT", "AET", "PEN")


def is_playoff(round_: str | None) -> bool:
    """Every round of a five-bundle league that is not the regular season is a play-off."""
    return not (round_ or "").startswith(REGULAR)


def leagues(path: Path | str = RULES_PATH) -> dict[int, str]:
    """League with play-offs -> its bundle (the five's; D155's competitions stored apart from
    their league are `apart`)."""
    raw = yaml.safe_load(Path(path).read_text())["formats"]
    return {int(k): str(v["bundle"]) for k, v in raw.items() if "parent" not in v}


def apart(path: Path | str = RULES_PATH) -> dict[int, Any]:
    """D155: play-off competition stored apart -> its family, bundle and parent leagues."""
    from adatta.features import playoff_apart

    return playoff_apart.apart(Path(path))


def names(path: Path | str = RULES_PATH) -> dict[int, str]:
    raw = yaml.safe_load(Path(path).read_text())["formats"]
    return {int(k): str(v["name"]) for k, v in raw.items()}


def load_rules(path: Path | str = RULES_PATH) -> dict[int, list[knockout.Entry]]:
    return knockout.load_rules(path)


def _raw(path: Path | str = RULES_PATH) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text()) or {}


def head_to_head(path: Path | str = RULES_PATH) -> set[int]:
    """Leagues whose table breaks a tie on points by the matches between the sides."""
    return {int(k) for k, v in _raw(path)["formats"].items() if v.get("tiebreak") == "head_to_head"}


def deductions(path: Path | str = RULES_PATH) -> dict[tuple[int, int], dict[str, int]]:
    """(league, season) -> provider team id -> points docked."""
    raw = _raw(path).get("deductions") or {}
    return {(int(lg), int(y)): {str(t): int(n) for t, n in teams.items()}
            for lg, seasons in raw.items() for y, teams in seasons.items()}  # fmt: skip


def status_fixes(path: Path | str = RULES_PATH) -> dict[str, str]:
    """Provider fixture id -> the status the check reads instead of the stored one."""
    raw = _raw(path).get("status_fixes") or {}
    return {str(k): str(v["status"]) for k, v in raw.items()}


def seed_exceptions(path: Path | str = RULES_PATH) -> dict[tuple[int, int], dict[int, str]]:
    """D155: (competition, season) -> provider team id -> why its place says nothing."""
    raw = _raw(path).get("seed_exceptions") or {}
    return {(int(c), int(y)): {int(t): str(w) for t, w in teams.items()}
            for c, by in raw.items() for y, teams in by.items()}  # fmt: skip


# ------------------------------------------------------------------------------ loading


@dataclass
class Data:
    ties: list[knockout.Tie]
    later: dict[tuple[int, int], list[tuple[datetime, int, int]]]  # (league, season) -> matches
    irregular: list[int]

    def later_teams(self, t: knockout.Tie) -> set[int]:
        end = t.last_kickoff
        return {x for k, h, a in self.later.get((t.cup, t.season), []) if k > end for x in (h, a)}


def load(session: Any, seasons: Sequence[int] = SEASONS,
         comps: Sequence[int] | None = None) -> Data:  # fmt: skip
    """The play-off matches of the rules' leagues (or `comps`) in `seasons` (no holdout):
    finished ones as ties, every one (any status) as the 'later' index."""
    from sqlalchemy import select

    from adatta.db import models

    M, S, C, R = models.Match, models.Season, models.Competition, models.MatchResult
    formats = cup_ties.load_formats(RULES_PATH)
    fixes = status_fixes()
    pairs: list[tuple[cup_ties.CupMatch, knockout.Played]] = []
    later: dict[tuple[int, int], list[tuple[datetime, int, int]]] = defaultdict(list)
    for lg in leagues() if comps is None else comps:
        rows = session.execute(
            select(M, S.year, R).join(S, S.season_id == M.season_id)
            .join(C, C.competition_id == S.competition_id)
            .outerjoin(R, (R.match_id == M.match_id) & R.superseded_at.is_(None))
            .where(C.source_ref == str(lg), S.year.in_(list(seasons)))
        ).all()  # fmt: skip
        for m, y, r in rows:
            if not is_playoff(m.round):
                continue
            k = m.kickoff_time.astimezone(UTC)
            later[(lg, int(y))].append((k, m.home_team_id, m.away_team_id))
            if m.status not in FINISHED:
                continue
            nt: tuple[int, int] | None = None
            if r is not None and r.home_goals_nt is not None and r.away_goals_nt is not None:
                nt = (int(r.home_goals_nt), int(r.away_goals_nt))
            played = knockout.Played(
                m.match_id, "", m.home_team_id, m.away_team_id, k,
                fixes.get(str(m.source_ref), m.status), nt,
                (r.home_goals_et, r.away_goals_et) if r is not None else (None, None),
                (r.home_pens, r.away_pens) if r is not None else (None, None))  # fmt: skip
            cm = cup_ties.CupMatch(m.match_id, lg, int(y), m.round or "", m.home_team_id,
                                   m.away_team_id, k)  # fmt: skip
            pairs.append((cm, played))
    labels, _ = cup_ties.label([c for c, _ in pairs], formats)
    pairs = [(c, knockout.Played(p.match_id, labels[c.match_id].kind, p.home, p.away, p.kickoff,
                                 p.status, p.nt, p.et, p.pens)) for c, p in pairs]  # fmt: skip
    ties, irregular = knockout.group(pairs, formats)
    return Data(ties, dict(later), irregular)


def table(session: Any, league: int, season: int, h2h_rule: bool | None = None,
          regular: Callable[[str], bool] | None = None) -> list[int]:  # fmt: skip
    """The league-season's regular-season order from the stored 90' results, less the points
    docked in the rules file: points, then (head-to-head leagues) points and goal difference
    in the matches between sides level on points, then goal difference and goals scored."""
    from sqlalchemy import select

    from adatta.db import models

    M, S, C, R, T = (models.Match, models.Season, models.Competition, models.MatchResult,
                     models.Team)  # fmt: skip
    pts: dict[int, list[int]] = defaultdict(lambda: [0, 0, 0])
    games: list[tuple[int, int, int, int]] = []
    for h, a, rnd, hg, ag in session.execute(
        select(M.home_team_id, M.away_team_id, M.round, R.home_goals_nt, R.away_goals_nt)
        .join(S, S.season_id == M.season_id).join(C, C.competition_id == S.competition_id)
        .join(R, (R.match_id == M.match_id) & R.superseded_at.is_(None))
        .where(C.source_ref == str(league), S.year == season, M.status.in_(FINISHED))
    ):  # fmt: skip
        if (is_playoff(rnd) if regular is None else not regular(rnd or "")) or hg is None \
                or ag is None:  # fmt: skip
            continue
        games.append((h, a, hg, ag))
        for t, f, g in ((h, hg, ag), (a, ag, hg)):
            pts[t][0] += 3 if f > g else 1 if f == g else 0
            pts[t][1] += f - g
            pts[t][2] += f
    docked = deductions().get((league, season), {})
    if docked:
        ref = {str(r): int(i) for i, r in session.execute(
            select(T.team_id, T.source_ref).where(T.source_ref.in_(list(docked))))}  # fmt: skip
        for r, n in docked.items():
            if r in ref and ref[r] in pts:
                pts[ref[r]][0] -= n
    h2h: dict[int, tuple[int, int]] = {}
    if (league in head_to_head()) if h2h_rule is None else h2h_rule:
        level: dict[int, list[int]] = defaultdict(list)
        for t, v in pts.items():
            level[v[0]].append(t)
        for group in level.values():
            if len(group) < 2:
                continue
            inside = set(group)
            mini: dict[int, list[int]] = {t: [0, 0] for t in group}
            for h, a, hg, ag in games:
                if h in inside and a in inside:
                    for t, f, g in ((h, hg, ag), (a, ag, hg)):
                        mini[t][0] += 3 if f > g else 1 if f == g else 0
                        mini[t][1] += f - g
            h2h |= {t: (v[0], v[1]) for t, v in mini.items()}
    return sorted(pts, key=lambda t: (-pts[t][0], *(-x for x in h2h.get(t, (0, 0))),
                                      -pts[t][1], -pts[t][2], t))  # fmt: skip


def _team_refs(session: Any, teams: set[int]) -> dict[int, int]:
    """Team id -> its provider id."""
    from sqlalchemy import select

    from adatta.db import models

    T = models.Team
    if not teams:
        return {}
    return {int(i): int(r) for i, r in session.execute(
        select(T.team_id, T.source_ref).where(T.team_id.in_(sorted(teams))))}  # fmt: skip


def places(session: Any, comp: int, season: int) -> dict[int, int]:
    """D155: team -> its place (0-based) in its own parent league's regular season, for a
    play-off competition stored apart (each group's table, the competition's tiebreak)."""
    from adatta.eval import c2
    from adatta.sim import c2_serve as cs

    a, h2h = apart()[comp], comp in head_to_head()
    conf = next(f for f in cs.families() if f.name == a.family).config()
    out: dict[int, int] = {}
    for lg in a.parent:
        classes = {k: v for k, v in dict(conf.rounds.get(lg, {})).items()}

        def regular(rnd: str, classes: dict[str, str] = classes) -> bool:
            return classes.get(c2.family(rnd)) == "regular"

        out |= {t: i for i, t in enumerate(table(session, lg, season, h2h, regular))}
    return out


def tiers_next(session: Any, bundle_leagues: list[int], season: int) -> dict[int, int]:
    """Team -> its tier (1-based position in the bundle's leagues) in the next season's
    regular season."""
    from sqlalchemy import select

    from adatta.db import models

    M, S, C = models.Match, models.Season, models.Competition
    out: dict[int, int] = {}
    for i, lg in enumerate(bundle_leagues):
        for h, a, rnd in session.execute(
            select(M.home_team_id, M.away_team_id, M.round).join(S, S.season_id == M.season_id)
            .join(C, C.competition_id == S.competition_id)
            .where(C.source_ref == str(lg), S.year == season + 1)
        ):  # fmt: skip
            if not is_playoff(rnd):
                for t in (h, a):
                    out.setdefault(t, i + 1)
    return out


def _level_at_end(t: knockout.Tie) -> bool:
    """Whether the tie was still level when it ended without a shootout (the stored extra-
    time columns of an AET match hold the extra-time goals only)."""
    last = t.matches[-1]
    if last.status == "PEN" or any(m.nt is None for m in t.matches):
        return False
    a = sum(m.nt[0] if m.home == t.a else m.nt[1] for m in t.matches if m.nt)
    b = sum(m.nt[1] if m.home == t.a else m.nt[0] for m in t.matches if m.nt)
    if a != b:
        return False
    return last.status == "FT" or (last.et[0] is not None and last.et[0] == last.et[1])


def check(session: Any, d: Data, rules: dict[int, list[knockout.Entry]],
          bundles: dict[str, list[int]]) -> dict[str, Any]:  # fmt: skip
    """Each tie against its rule, by league, and each tie a seed rule decided."""
    by: dict[int, Counter[str]] = defaultdict(Counter)
    problems: list[str] = []
    seeded: list[dict[str, Any]] = []
    parts = apart()
    of = leagues() | {k: a.bundle for k, a in parts.items()}
    exceptions = seed_exceptions()
    refs = _team_refs(session, {x for t in d.ties if t.cup in parts for x in (t.a, t.b)})
    for t in d.ties:
        rule = knockout.rule_for(rules, t.cup, t.season, t.round)
        why = knockout.check(t, rule)
        by[t.cup]["ties"] += 1
        if why is not None:
            by[t.cup]["problems"] += 1
            problems.append(f"{t.cup} {t.season} {t.round}: {why} "
                            f"(matches {[m.match_id for m in t.matches]})")  # fmt: skip
            continue
        if rule is None or rule.level != knockout.SEED or not _level_at_end(t):
            continue
        why = None
        if t.cup in parts:  # D155: places in each side's own group
            rank = places(session, t.cup, t.season)
            ex = exceptions.get((t.cup, t.season), {})
            why = next((ex[refs[x]] for x in (t.a, t.b) if refs.get(x) in ex), None)
        else:
            rank = {x: i for i, x in enumerate(table(session, t.cup, t.season))}
        if why is None and (t.a not in rank or t.b not in rank):
            why = "a side not in the regular season"
        elif why is None and rank[t.a] == rank[t.b]:
            why = "the same place in two groups"
        if why is not None:
            by[t.cup]["seed_unknown"] += 1
            if t.cup in parts:
                seeded.append({"league": t.cup, "season": t.season, "round": t.round,
                               "matches": [m.match_id for m in t.matches],
                               "better_placed": None, "went_through": None, "ok": None,
                               "why": why})  # fmt: skip
            continue
        better = t.a if rank[t.a] < rank[t.b] else t.b
        went: int | None = None
        later = d.later_teams(t)
        if (t.a in later) != (t.b in later):
            went = t.a if t.a in later else t.b
        elif t.cup in parts and t.season + 1 not in DEV:
            pass  # D155: who stayed shows only in a holdout season, which is not read
        else:  # a final: the side a league higher (or still in the league) next season
            nxt = tiers_next(session, bundles[of[t.cup]], t.season)
            if t.cup in parts:  # its groups are one tier: staying in any of them is staying
                nxt = dict.fromkeys(nxt, 1)
            ta, tb = nxt.get(t.a, 99), nxt.get(t.b, 99)
            if ta != tb:
                went = t.a if ta < tb else t.b
        ok = went == better if went is not None else None
        by[t.cup]["seed_ties"] += 1
        by[t.cup]["seed_ok" if ok else "seed_unconfirmed" if ok is None else "seed_wrong"] += 1
        seeded.append({"league": t.cup, "season": t.season, "round": t.round,
                       "matches": [m.match_id for m in t.matches], "better_placed": better,
                       "went_through": went, "ok": ok})  # fmt: skip
        if ok is False:
            problems.append(
                f"{t.cup} {t.season} {t.round}: level, but the better-placed side "
                f"did not go through (matches {[m.match_id for m in t.matches]})"
            )
    return {"by_league": {k: dict(v) for k, v in sorted(by.items())}, "problems": problems,
            "seeded": seeded, "irregular": d.irregular}  # fmt: skip


def lines(rep: dict[str, Any]) -> list[str]:
    nm = names()
    out = ["# D129 step 1: play-off rules against the stored ties (2016-2023 and 2026)", "",
           "| league | ties | problems | decided by the better-placed side (confirmed) |",
           "|---|---|---|---|"]  # fmt: skip
    for lg, c in rep["by_league"].items():
        out.append(
            f"| {nm.get(int(lg), lg)} | {c.get('ties', 0)} | {c.get('problems', 0)} | "
            f"{c.get('seed_ties', 0)} ({c.get('seed_ok', 0)}) |"
        )
    out += ["", f"Irregular matches (a pair meeting more often than the rule allows): "
            f"{len(rep['irregular'])}"]  # fmt: skip
    if rep["problems"]:
        out += ["", "Problems:", *[f"- {p}" for p in rep["problems"]]]
    return out


# ------------------------------------------------------------------------ dev reference


def load_ties(session: Any, league: int) -> pl.DataFrame:
    """Finished play-off matches of one league with a 90' score (cup_backtest.TIE_SCHEMA,
    `cup_id` the league), with the venue role and the tie kind."""
    from sqlalchemy import select

    from adatta.cli import _bundle_competition_ids
    from adatta.db import models
    from adatta.features import neutral
    from adatta.model import cup_backtest as cb

    M, S, C, R = models.Match, models.Season, models.Competition, models.MatchResult
    rows = [r for r in session.execute(
        select(M, S.year, R.home_goals_nt, R.away_goals_nt)
        .join(S, S.season_id == M.season_id)
        .join(C, C.competition_id == S.competition_id)
        .outerjoin(R, (R.match_id == M.match_id) & R.superseded_at.is_(None))
        .where(C.source_ref == str(league))
    ).all() if is_playoff(r[0].round)]  # fmt: skip
    if not rows:
        return pl.DataFrame(schema=cb.TIE_SCHEMA)
    labels, _ = cup_ties.label(
        [cup_ties.CupMatch(m.match_id, league, y, m.round or "", m.home_team_id, m.away_team_id,
                           m.kickoff_time) for m, y, _, _ in rows],
        cup_ties.load_formats(RULES_PATH),
    )  # fmt: skip
    league_ids, _ = _bundle_competition_ids(session)
    done = [r for r in rows if r[0].status in FINISHED and r[2] is not None and r[3] is not None]
    roles = neutral.venue_roles(session, [r[0] for r in done], league_ids, neutral.load_rules(),
                                {r[0].season_id: league for r in done})  # fmt: skip
    role_of = dict(zip(roles["match_id"].to_list(), roles["role"].to_list(), strict=True))
    return pl.DataFrame(
        [{"match_id": m.match_id, "cup_id": league, "season": y,
          "kickoff": m.kickoff_time.astimezone(UTC), "round": m.round or "",
          "home": m.home_team_id, "away": m.away_team_id, "hg": hg, "ag": ag,
          "role": role_of.get(m.match_id, "unknown"), "kind": labels[m.match_id].kind}
         for m, y, hg, ag in done],
        schema=cb.TIE_SCHEMA,
    )  # fmt: skip


def bundle_targets(session: Any, bundle: str, df: pl.DataFrame, bundle_leagues: list[int]
                   ) -> pl.DataFrame:  # fmt: skip
    """A bundle's play-off targets: both sides in a league of the bundle that season (`df`,
    regular-season matches only, gives each side's league), the home side's league."""
    from adatta.model import cup_backtest as cb

    ties = [load_ties(session, lg) for lg, b in leagues().items() if b == bundle]
    frame = pl.concat(ties) if ties else pl.DataFrame(schema=cb.TIE_SCHEMA)
    return cb.build_targets(frame, df, bundle_leagues)


def markdown(rep: dict[str, Any]) -> str:
    from adatta.model import cup_backtest as cb

    text = cb.markdown(rep)
    return text.replace("# Stage A, A1: the 1b model applied unchanged to dev cup ties",
                        "# D129 dev reference: the served model on 2019-2023 play-off matches "
                        "(reported, not gated)", 1)  # fmt: skip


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
    args = ap.parse_args(argv)
    cfg = harness.load_config()

    if args.cmd == "rules":
        with get_session() as s:
            rep = check(s, load(s), load_rules(), dict(cfg.bundles))
            s.rollback()
        print("\n".join(lines(rep)))
        if rep["problems"]:
            raise SystemExit(1)
        return
    spec = bt.production_spec(cfg)
    if args.cmd in ("plan", "run"):
        from adatta.model import cup_backtest as cb

        store = bt._store(args.cache)
        chosen = [args.bundle] if args.cmd == "run" else sorted(set(leagues().values()))
        for b in chosen:
            ls = cfg.bundles[b]
            df = bt._load(ls, spec.xg, spec.manager)
            with get_session() as s:
                targets = bundle_targets(s, b, df, ls)
                s.rollback()
            if args.cmd == "plan":
                dev = targets.filter(pl.col("season").is_in(cfg.dev_seasons))
                weeks = {harness.week_start(k) for k in dev["kickoff"].to_list()}
                h = bt.fit_hash(spec)
                cached = sum(try_get(store, bt.cache_key(h, b, w)) is not None for w in weeks)
                print(f"{b}: {dev.height} dev play-off matches, {len(weeks)} refit weeks, "
                      f"{cached} cached under {h}")  # fmt: skip
                continue
            pred = cb.score_season(df, ls, b, cfg, args.season, replace(spec, draws=args.draws),
                                   store, targets)  # fmt: skip
            if args.upload:
                store.put(f"{PREFIX}/parts/{args.upload}/{b}_{args.season}.parquet",
                          _parquet(pred))  # fmt: skip
            print(f"{b} {args.season}: {pred.height} play-off matches scored")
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
    out = Path(args.out) / args.fetch
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text(markdown(rep))
    (out / "summary.json").write_text(json.dumps(rep, indent=1, default=str))
    store.put(f"{PREFIX}/reports/{args.fetch}/predictions.parquet", _parquet(pred))
    print(markdown(rep))


if __name__ == "__main__":
    main()
