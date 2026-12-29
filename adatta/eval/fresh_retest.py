"""D169: the retests judged now, on the fresh window (docs/BEYOND_LEAGUES_PLAN.md "The retests
judged now"; gate `config/fresh_retest_gate.yml`, register O60).

The leagues and tiers whose holdouts rejected Phase 1a (O14, O30, O40-O44) and Malta's
no-home-advantage version (O15) are judged on the finished matches after their holdout seasons,
each family's weekly refit replayed as of each Monday by its own functions (called, never
edited), against the base rates over the same training rows. Each unit (league, or tier with
its groups) alone, by its registered retest gate's checks, check 1's intervals at the look's
O'Brien-Fleming boundary. Two looks; a unit that passes is closed, look 2 judges the rest.

- `counts`: units and fresh-window matches per look (no fit, no score). Safe at any time.
- `read`: the next due look, once. Claims each retest's opening under the gate's one run id,
  records the look as read before any score, then judges and stores the verdict (metrics).

    python -m adatta.eval.fresh_retest counts
    python -m adatta.eval.fresh_retest read      # look 1 from 2026-12-29, look 2 from 2027-07-07
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from adatta.eval import harness, looks

GATE_FILE = "config/fresh_retest_gate.yml"
LEDGER = "fresh/d169"
OUT = "reports/fresh_retest"
TIERED = ("p6c", "p6d", "p6e")


def load_gate(path: str = GATE_FILE) -> dict[str, Any]:
    gate: dict[str, Any] = yaml.safe_load(Path(path).read_text())["fresh_retest"]
    return gate


def retest_gate(spec: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = yaml.safe_load(Path(spec["gate"]).read_text())[spec["key"]]
    return out


def group_looks(gate: dict[str, Any], group: str) -> list[looks.Look]:
    return looks.load_looks({"looks": gate["groups"][group].get("looks", gate["looks"])})


def units(group: str, rgate: dict[str, Any]) -> list[int]:
    """The judged units: tiers (with their groups) for the tiered waves, else leagues."""
    if group in TIERED:
        return sorted(int(t) for t in rgate["tiers"])
    return sorted(int(x) for x in rgate["leagues"])


# ------------------------------------------------------------------------ the families' parts


def family(group: str) -> Any:
    from adatta.eval import p6a, p6b, p6c, p6d, p6e, shared_grounds, wclub, youth

    return {"p6a": p6a, "p6b": p6b, "wclub": wclub, "p6c": p6c, "youth": youth, "p6d": p6d,
            "p6e": p6e, "p6m": shared_grounds}[group]  # fmt: skip


def model_name(group: str) -> str:
    from adatta.eval import shared_grounds

    if group == "p6a":
        return "phase1a_p6a"
    if group == "p6m":
        return shared_grounds.Z
    return str(family(group).MODEL_NAME)


def bundles(group: str, rgate: dict[str, Any]) -> dict[str, list[int]]:
    """The family's bundles holding a judged unit."""
    from adatta.eval import p6a

    if group == "p6m":
        return {rgate["bundle"]: list(p6a.load_config().bundles[rgate["bundle"]])}
    conf = family(group).load_config()
    want = set(int(x) for x in rgate["leagues"])
    return {b: list(ls) for b, ls in conf.bundles.items() if want & set(conf.targets_of(b))}


def load(group: str, leagues: list[int]) -> pl.DataFrame:
    """The bundle's played matches as its holdout loaded them."""
    from adatta.db.session import get_session
    from adatta.eval import p6a
    from adatta.model import backtest as bt

    lag = harness.load_config().result_available_after_hours
    if group in ("wclub", "youth", "p6m"):
        with get_session() as s:
            if group == "p6m":
                df, _ = p6a.load_matches(s, leagues, lag)
            else:
                fam = family(group)
                df, _ = fam.load_matches(s, leagues, lag, fam.load_config())
            s.rollback()
        return df
    return bt._load(leagues)


def predict(group: str, name: str, leagues: list[int], df: pl.DataFrame,
            seasons: list[int]) -> pl.DataFrame:  # fmt: skip
    """The family's Phase 1a (or Z) and base rates on the weekly plan, as its holdout ran
    them, with `unit`."""
    from adatta.eval import c2_serve, p6a, p6b, shared_grounds, wclub, youth

    cfg = harness.load_config()
    if group == "p6a":
        sel = cfg.phase1a_selected
        c = cfg.model_copy(update={"max_goals": p6a.MAX_GOALS,
                                   "refit_every_days": c2_serve.EVERY_DAYS})  # fmt: skip
        pred = harness.walk_forward(df, leagues, c, sel.half_life_days, seasons, harness.MODELS,
                                    sel.team_prior_sd)  # fmt: skip
    elif group == "p6m":
        pred = shared_grounds.predictions(df, leagues, cfg, seasons)
    elif group == "wclub":
        conf = wclub.load_config()
        pred = p6b.predictions(df, leagues, wclub.settings_for(cfg, conf, name), seasons, conf)
    elif group == "youth":
        pred = p6b.predictions(df, leagues, youth.eval_config(), seasons, youth.load_config())
    else:
        conf = family(group).load_config()
        pred = p6b.predictions(df, leagues, cfg, seasons, conf)
    pred = pred.with_columns(bundle=pl.lit(name))
    if group in TIERED:
        tiered: pl.DataFrame = family(group).with_tier(pred, family(group).load_config())
        return tiered.with_columns(unit=pl.col("tier"))
    return pred.with_columns(unit=pl.col("league_id").cast(pl.Int64))


Predictor = Callable[[str, dict[str, Any], datetime, list[int]], pl.DataFrame]


def fresh_predictions(group: str, rgate: dict[str, Any], final_by: datetime,
                      seasons: list[int]) -> pl.DataFrame:  # fmt: skip
    """Every judged bundle of the group, its matches kicking off before `final_by` only."""
    frames = []
    for name, leagues in bundles(group, rgate).items():
        df = load(group, leagues).filter(pl.col("kickoff") < final_by)
        frames.append(predict(group, name, leagues, df, seasons))
    return pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()


def shared_of(rgate: dict[str, Any], final_by: datetime, seasons: list[int]) -> dict[int, float]:
    """Malta's share of matches at a ground the away side also uses as home (no score)."""
    from adatta.db.session import get_session
    from adatta.eval import p6a, shared_grounds

    leagues = list(p6a.load_config().bundles[rgate["bundle"]])
    lag = harness.load_config().result_available_after_hours
    with get_session() as s:
        df, _ = p6a.load_matches(s, leagues, lag)
        df = df.filter((pl.col("kickoff") < final_by) & pl.col("season").is_in(seasons))
        table = shared_grounds.shared(shared_grounds.with_grounds(s, df))
        s.rollback()
    return {int(lg): shared_grounds.share(table.filter(pl.col("league_id") == lg))
            for lg in rgate["leagues"]}  # fmt: skip


# ------------------------------------------------------------------------------------ judging


def verdict(group: str, g: pl.DataFrame, rgate: dict[str, Any], look: looks.Look,
            ) -> dict[str, Any]:  # fmt: skip
    """One unit's warm matches by its retest gate's checks, check 1 at the look's interval."""
    from adatta.eval import p6a, p6b, shared_grounds

    if g.height == 0:
        return {"n": 0, "checks": [{"check": "no scored match", "pass": False}], "markets": {},
                "pass": False}  # fmt: skip
    if group == "p6m":
        return shared_grounds.league_verdict(g, {**rgate, "paired_interval": look.interval})
    v = p6a.league_verdict(g, rgate) if group == "p6a" else p6b.league_verdict(g, rgate)
    for c in v["checks"]:
        if c["check"].startswith("1 "):
            p = shared_grounds.paired(g, c["check"][2:], rgate["model"], rgate["comparator"],
                                      look.interval)  # fmt: skip
            c.update({"rel": p["rel"], "lo": p["lo"], "hi": p["hi"], "n": p["n"],
                      "interval": look.interval, "pass": p["hi"] < 0})  # fmt: skip
    v["pass"] = all(c["pass"] for c in v["checks"])
    return v


def _now(now: datetime | None) -> datetime:
    return now or datetime.now(UTC)


def due(gate: dict[str, Any], store: Any, now: datetime | None,
        ) -> tuple[str, dict[str, list[int]]]:  # fmt: skip
    """The look to read now and, per group, the units still open (not passed before). With
    `now` None the next look whatever its date (counts only)."""
    from adatta.adapters.storage import try_get

    names = [lk.name for lk in group_looks(gate, next(iter(gate["groups"])))]
    for i, name in enumerate(names):
        if try_get(store, f"{LEDGER}/{name}/read.json") is not None:
            continue
        opens = {g: group_looks(gate, g)[i].opens_after for g in gate["groups"]}
        if now is not None and now < min(opens.values()):
            raise SystemExit(f"look {name} is read once, after "
                             f"{min(opens.values()).date().isoformat()}")  # fmt: skip
        open_units: dict[str, list[int]] = {}
        for g, spec in gate["groups"].items():
            passed: set[int] = set()
            for prev in names[:i]:
                raw = try_get(store, f"{LEDGER}/{prev}/verdict.json")
                if raw is None:
                    raise SystemExit(f"look {prev} was read but has no verdict: a technical "
                                     "failure, reported to the owner, not re-run")  # fmt: skip
                res = json.loads(raw)["groups"].get(g, {})
                passed |= {int(u) for u in res.get("passed", [])}
            open_units[g] = [u for u in units(g, retest_gate(spec)) if u not in passed]
        return name, open_units
    raise SystemExit("every look was read; the fresh window is never re-judged")


def read(out: Path, now: datetime | None = None, store: Any = None,
         predictor: Predictor | None = None) -> dict[str, Any]:  # fmt: skip
    """The next due look, once: claims each retest's opening under the gate's run id, records
    the look as read, then scores and judges the open units and stores the verdict."""
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings
    from adatta.eval import holdout as ho
    from adatta.eval.baseline import _git_sha

    now = _now(now)
    if now.weekday() == 0:
        raise SystemExit("not on a Monday (the refit day): read on another day")
    gate = load_gate()
    store = store if store is not None else make_store(get_settings())
    name, open_units = due(gate, store, now)
    sha = _git_sha()
    for g, spec in gate["groups"].items():  # every claim before any score
        rg = retest_gate(spec)
        ho.claim(store, gate["run_id"], model_name(g), sha, opening=rg["opening"])
    store.put(f"{LEDGER}/{name}/read.json", json.dumps({"read_at": now.isoformat(), "look": name,
                                              "commit": sha}).encode())  # fmt: skip
    predictor = predictor or fresh_predictions
    res: dict[str, Any] = {"decision": gate["decision"], "register": gate["register"],
                           "look": name, "read_at": now.isoformat(), "commit": sha,
                           "groups": {}}  # fmt: skip
    frames = []
    for g, spec in gate["groups"].items():
        rg = retest_gate(spec)
        lk = next(x for x in group_looks(gate, g) if x.name == name)
        todo = open_units[g]
        if not todo:
            res["groups"][g] = {"retest": spec["retest"], "verdicts": {}, "passed": [],
                                "failed": [], "closed_before": units(g, rg)}  # fmt: skip
            continue
        assert lk.final_by is not None
        pred = predictor(g, rg, lk.final_by, list(gate["seasons"]))
        warm = pred.filter(~pl.col("cold_start")) if pred.height else pred
        vs = {u: verdict(g, warm.filter(pl.col("unit") == u) if warm.height else warm, rg, lk)
              for u in todo}  # fmt: skip
        if g == "p6m":  # D109: served only where enough matches were at a shared ground
            got = shared_of(rg, lk.final_by, list(gate["seasons"]))
            for u, v in vs.items():
                v["shared"] = got.get(u, 0.0)
                v["serve"] = bool(v["pass"] and v["shared"] >= rg["min_shared"])
        res["groups"][g] = {
            "retest": spec["retest"], "interval": lk.interval, "final_by": lk.final_by.isoformat(),
            "verdicts": vs, "passed": sorted(u for u, v in vs.items() if v["pass"]),
            "failed": sorted(u for u, v in vs.items() if not v["pass"]),
            "closed_before": sorted(set(units(g, rg)) - set(todo)),
        }  # fmt: skip
        print(f"{g} ({spec['retest']}) {name}: passed {res['groups'][g]['passed']}, "
              f"failed {res['groups'][g]['failed']}", flush=True)  # fmt: skip
        if pred.height:
            frames.append(pred.with_columns(group=pl.lit(g)))
    body = json.dumps(res, indent=2, default=str)
    store.put(f"{LEDGER}/{name}/verdict.json", body.encode())
    out = out / name
    out.mkdir(parents=True, exist_ok=True)
    if frames:  # match level: local only, not in git
        pl.concat(frames, how="diagonal_relaxed").write_parquet(out / "predictions.parquet")
    (out / "verdict.json").write_text(body)
    return res


# --------------------------------------------------------------------- serving a passed unit


def checked(store: Any) -> dict[int, dict[str, Any]]:
    """D169 choice 2 (a): league -> how it is served once its unit passed a look: on Phase 1a
    alone (no base-rate blend), the 1X2 labelled checked and over/under and both teams to score
    checked where the verdict served that market, failed where it did not. A tier's groups
    follow their tier. Malta's no-home model (O15, `p6m`) is not served by this route: a pass
    there needs its own serving, raised to the owner."""
    from adatta.adapters.storage import try_get

    gate = load_gate()
    out: dict[int, dict[str, Any]] = {}
    for name in [lk.name for lk in group_looks(gate, next(iter(gate["groups"])))]:
        raw = try_get(store, f"{LEDGER}/{name}/verdict.json")
        if raw is None:
            break
        for g, res in json.loads(raw)["groups"].items():
            if g == "p6m":
                continue
            rg = retest_gate(gate["groups"][g])
            for u in res.get("passed", []):
                v = res["verdicts"][str(u)]
                served = {m: bool(v.get("markets", {}).get(f"{c}:log_loss", {}).get("served"))
                          for m, c in (("OU", "OU2.5"), ("BTTS", "BTTS"))}  # fmt: skip
                lgs = rg["tiers"][int(u)] if g in TIERED else [int(u)]
                for lg in lgs:
                    out[int(lg)] = {"group": g, "look": name, "unit": int(u), **served}
    return out


def counts(store: Any = None) -> dict[str, Any]:
    """Units and played fresh-window matches of the next due look, per group (no fit, no
    score)."""
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings

    gate = load_gate()
    store = store if store is not None else make_store(get_settings())
    name, open_units = due(gate, store, None)
    out: dict[str, Any] = {"look": name, "groups": {}}
    for g, spec in gate["groups"].items():
        rg = retest_gate(spec)
        lk = next(x for x in group_looks(gate, g) if x.name == name)
        assert lk.final_by is not None
        per: dict[str, int] = {}
        for _, leagues in bundles(g, rg).items():
            df = load(g, leagues).filter((pl.col("kickoff") < lk.final_by)
                                         & pl.col("season").is_in(gate["seasons"]))  # fmt: skip
            for lg, n in df.group_by("league_id").len().iter_rows():
                if int(lg) in {int(x) for x in rg["leagues"]}:
                    per[str(int(lg))] = per.get(str(int(lg)), 0) + int(n)
        out["groups"][g] = {"retest": spec["retest"], "open": open_units[g],
                            "matches": dict(sorted(per.items())),
                            "total": sum(per.values())}  # fmt: skip
    return out


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m adatta.eval.fresh_retest")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("counts", help="units and fresh-window matches of the next look (no score)")
    rd = sub.add_parser("read", help="the next due look, once")
    rd.add_argument("--out", default=OUT)
    args = ap.parse_args()
    if args.cmd == "counts":
        print(json.dumps(counts(), indent=1))
        return
    res = read(Path(args.out))
    for g, r in res["groups"].items():
        print(f"{g}: passed {r['passed']}; failed {r['failed']}")


if __name__ == "__main__":
    main()
