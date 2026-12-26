"""D160: men's youth national teams (docs/BEYOND_LEAGUES_PLAN.md "Men's youth internationals,
served blended"). D118's v2 form (the national model with its levelling gap and asymmetry,
`adatta.model.national_women.FORM`), fitted to youth results alone, one side per country and
age band (D160 (1) (a)). Dev is 2023-2024; the holdout, 2025-01-01 to 2026-12-09 (locked
since 2026-12-09), is loaded only with the "youth_int" opening's key.

A youth side takes its country's men's confederation. A country's teams in one band (U17 =
U15-U18, U20 = U19-U20, U23 = U21-U23) are one side, the one with the lowest id; a B team is
not a youth side. Youth sides never enter the senior model (rule 10).

    python -m adatta.model.national_youth refits --part i/n --upload RUN [--holdout RUN]
One backtest-type run at a time, never on a Monday. The repo is public: logs carry metrics.
"""

from __future__ import annotations

import argparse
import io
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from adatta.adapters.normalize import name_key
from adatta.adapters.storage import RawStore, make_store
from adatta.config import get_settings, load_competitions
from adatta.eval.harness import HoldoutKey, HoldoutLocked, stamp
from adatta.model import continental as ct
from adatta.model import national as nt
from adatta.model import national_women as nw

PREFIX = "youth_int"
VERSION = "v2"  # D118's form, as D159 serves for women
FORM = nw.FORM
OPENING = "youth_int"  # the holdout marker (eval.holdout)
WARM_FROM = datetime(2016, 1, 1, tzinfo=UTC)
DEV: nt.Window = (datetime(2023, 1, 1, tzinfo=UTC), datetime(2025, 1, 1, tzinfo=UTC))
HOLDOUT: nt.Window = (DEV[1], datetime(2026, 12, 10, tzinfo=UTC))  # to 9 December inclusive
COMPS_FILE = "config/youth_national_competitions.yml"
FRIENDLY = nt.FRIENDLY  # league 10: youth friendlies between two youth sides train it too
BANDS = {"u15": "u17", "u16": "u17", "u17": "u17", "u18": "u17", "u19": "u20", "u20": "u20",
         "u21": "u23", "u22": "u23", "u23": "u23"}  # fmt: skip
ROOT = Path(__file__).resolve().parents[2]


def model_name() -> str:
    return f"youth_int_{VERSION}"


@cache
def types() -> dict[str, str]:
    """League id -> its type in the model (finals or qualifier), from the competitions file."""
    with open(ROOT / COMPS_FILE) as f:
        rows = yaml.safe_load(f)["competitions"]
    return {str(r["league_id"]): str(r["type"]) for r in rows}


def comps() -> set[str]:
    return {str(c.league_id) for c in load_competitions(COMPS_FILE)} | {FRIENDLY}


def sides(session: Any, store: RawStore) -> tuple[dict[int, str], dict[int, int]]:
    """(team -> confederation, team -> side) of the men's youth national teams of a band whose
    country has a servable men's side."""
    from sqlalchemy import select

    from adatta.db import models
    from adatta.features import host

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
    rows = session.execute(select(T.team_id, T.name, T.team_level).where(
        T.is_national, T.gender == "men", T.team_level.in_(sorted(BANDS)))).all()  # fmt: skip
    team = {int(t): (key(str(n)), BANDS[str(lv)]) for t, n, lv in rows if key(str(n)) in conf}
    first: dict[tuple[str, str], int] = {}
    for t in sorted(team):
        first.setdefault(team[t], t)
    return ({t: conf[k] for t, (k, _) in team.items()},
            {t: first[kb] for t, kb in team.items()})  # fmt: skip


def bands(session: Any, ids: Sequence[int]) -> dict[int, str]:
    """Team -> its age band (u17, u20, u23)."""
    from sqlalchemy import select

    from adatta.db import models

    T = models.Team
    q = select(T.team_id, T.team_level).where(T.team_id.in_(sorted(set(ids))))
    return {int(t): BANDS.get(str(lv), "") for t, lv in session.execute(q)}


def tidy(tg: pl.DataFrame, side: dict[int, int], keep: set[str]) -> pl.DataFrame:
    """The targets between two different youth sides in D160's competitions and the youth
    friendlies: each team as its side, each competition's type from the file, a match the
    provider lists twice (the same two sides on the same day) once."""
    ty = types()
    out = tg.filter(pl.col("league_id").is_in(sorted(keep))).with_columns(
        home=pl.col("home").replace_strict(side, return_dtype=pl.Int64),
        away=pl.col("away").replace_strict(side, return_dtype=pl.Int64),
        type=pl.col("league_id").replace_strict(ty, default=pl.col("type")),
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


def frame(session: Any, store: RawStore, keep: Any) -> pl.DataFrame:
    """The targets, with each side's age band (band_home, band_away: H2's segments)."""
    conf, side = sides(session, store)
    cs = comps()
    out = tidy(nt.national_frame(session, store, keep, side=conf, comps=frozenset(cs)), side, cs)
    band = bands(session, sorted(set(side.values())))
    return out.with_columns(
        band_home=pl.col("home").replace_strict(band, default="", return_dtype=pl.Utf8),
        band_away=pl.col("away").replace_strict(band, default="", return_dtype=pl.Utf8),
    )


def check_upto(upto: datetime, holdout: HoldoutKey | None) -> None:
    if upto > HOLDOUT[1]:
        raise ValueError("evaluation targets end with the holdout")
    if upto > DEV[1] and (holdout is None or holdout.opening != OPENING):
        raise HoldoutLocked("the youth internationals' holdout is opened only by its own marker")


def targets(session: Any, store: RawStore, upto: datetime = DEV[1],
            holdout: HoldoutKey | None = None) -> pl.DataFrame:  # fmt: skip
    """Finished matches between two men's youth sides, kickoff in [WARM_FROM, upto), with the
    90' score and the host role."""
    check_upto(upto, holdout)

    def keep(m: Any, g: tuple[int | None, int | None]) -> bool:
        return (m.status in nt.FINISHED and WARM_FROM <= ct._utc(m.kickoff_time) < upto
                and g[0] is not None and g[1] is not None)  # fmt: skip

    out = frame(session, store, keep)
    assert out.is_empty() or out["kickoff"].max() < upto  # type: ignore[operator]
    return out


def refit_key(t: datetime, scale: float = 1.0) -> str:
    return f"{PREFIX}/refits/{VERSION}/s{scale:g}/{stamp(t)}.npz"


def main(argv: Sequence[str] | None = None) -> None:
    from adatta.db.session import get_session
    from adatta.eval import holdout as ho

    ap = argparse.ArgumentParser(prog="adatta.model.national_youth")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("refits", help="every n-th refit of the window from the i-th")
    f.add_argument("--part", default="0/1")
    f.add_argument("--upload", required=True)
    f.add_argument("--holdout", default="", help="the run that holds the opening")
    args = ap.parse_args(argv)
    store = make_store(get_settings())
    key = None
    if args.holdout:
        if args.holdout != args.upload:
            raise HoldoutLocked("the holdout is fitted in its own run")
        key = ho.unlock(store, args.holdout, model_name(), OPENING)
    window, period = (HOLDOUT, "the holdout") if key else (DEV, "dev")
    with get_session() as session:
        tg = targets(session, store, window[1], key)
        session.rollback()
    win = tg.filter(nt.in_window(window))
    print(f"{tg.height} matches, {win.height} on {period}, sides "
          f"{len(set(tg['home'].to_list()) | set(tg['away'].to_list()))}, refits "
          f"{len(nt.refit_times(tg, *window))}", flush=True)  # fmt: skip
    i, n = (int(x) for x in args.part.split("/"))
    rows, diags = nt.run_part(store, tg, (i, n), nt.FRIENDLY_WEIGHT, window, refit_key, **FORM)
    buf = io.BytesIO()
    rows.write_parquet(buf, compression="zstd")
    at = f"{PREFIX}/{args.upload}"
    store.put(f"{at}/{i}of{n}.parquet", buf.getvalue())
    store.put(f"{at}/{i}of{n}.json", json.dumps(diags, default=str).encode())
    print(f"part {i}/{n}: {len(diags)} refits, {rows.height} matches")


if __name__ == "__main__":
    main()
