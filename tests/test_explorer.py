"""Backtest explorer (D88): the gate's own numbers, slices that add up, the naive baseline
without leakage, and the guard that never shows an unread window."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from test_harness import league_df

from adatta.adapters.storage import LocalStore
from adatta.api import schemas as sc
from adatta.eval import c2, harness
from adatta.eval import explorer as ex
from adatta.eval import holdout as ho
from adatta.model import backtest

CFG = harness.load_config()
ALL = [*CFG.bundles, "portugal"]


@pytest.fixture(scope="module")
def world() -> tuple[pl.DataFrame, pl.DataFrame]:
    df = league_df(range(2016, 2020))
    pred = harness.walk_forward(df, [39, 40], CFG, 365, seasons=[2019]).with_columns(
        bundle=pl.lit("england")
    )
    return df, pred


def segmented(pred: pl.DataFrame) -> pl.DataFrame:
    return ex.attach(pred, {39: "England", 40: "England"}, {})


def test_the_naive_is_the_harness_base_rate(world: tuple[pl.DataFrame, pl.DataFrame]) -> None:
    df, pred = world
    mine = ex.naive_rows(pred, {"england": df}, CFG)
    theirs = pred.filter(pl.col("model") == "base_rate")
    j = mine.join(theirs, on=["match_id", "as_of"], suffix="_h")
    assert j.height == theirs.height == mine.height
    for c in ("p_home", "p_draw", "p_away", "p_over25", "p_btts", *ex.METRICS):
        assert (j[c] - j[f"{c}_h"]).abs().max() == 0.0


def test_the_naive_sees_nothing_after_its_as_of(world: tuple[pl.DataFrame, pl.DataFrame]) -> None:
    df, pred = world
    week = pred["as_of"].unique().sort()[len(pred["as_of"].unique()) // 2]
    rows = pred.filter(pl.col("as_of") == week)
    before = ex.naive_rows(rows, {"england": df}, CFG).sort("match_id")
    # every result not observable at that as-of (the rows' own included) set absurdly
    late = pl.col("kickoff") + pl.duration(hours=CFG.result_available_after_hours) > week
    poisoned = df.with_columns(hg=pl.when(late).then(9).otherwise(pl.col("hg")),
                               ag=pl.when(late).then(0).otherwise(pl.col("ag")))  # fmt: skip
    after = ex.naive_rows(rows, {"england": poisoned}, CFG).sort("match_id")
    cols = ["match_id", "p_home", "p_draw", "p_away", "p_over25", "p_btts"]
    assert rows.height and df.filter(late).height > rows.height // 3
    assert before.select(cols).equals(after.select(cols))


def test_the_numbers_are_the_gates(world: tuple[pl.DataFrame, pl.DataFrame]) -> None:
    _, pred = world
    rec = backtest.compare(pred, "league_poisson")  # what assemble records as compare_*.csv
    got = ex.verify(pred, rec, "league_poisson", "dixon_coles")
    assert got["rows"] > 0 and got["n"] == 0
    assert max(got["rel"], got["rel_lo"], got["rel_hi"]) < 1e-12
    off = rec.with_columns(rel=pl.col("rel") + 1e-6)
    assert ex.verify(pred, off, "league_poisson", "dixon_coles")["rel"] > 1e-7


def test_slices_add_up_and_cold_starts_stay_apart(
    world: tuple[pl.DataFrame, pl.DataFrame],
) -> None:
    df, pred = world
    both = segmented(pl.concat([pred, ex.naive_rows(pred, {"england": df}, CFG)],
                               how="diagonal_relaxed"))  # fmt: skip
    q = ex.Query(model="league_poisson", by="league_id")
    out = ex.explore(both, q)
    warm = [r for r in out["breakdown"] if not r["cold_start"]]
    assert sum(r["n"] for r in warm) == out["n"] == out["vs_reference"]["n"]
    rels = [r["vs_reference"]["rel"] for r in warm]
    assert rels == sorted(rels, reverse=True)  # worst first
    assert all(r["worse"] == (r["vs_reference"]["rel"] > ex.SEGMENT_MAX) for r in warm)
    one = ex.explore(both, ex.Query(model="league_poisson", leagues=[39]))
    assert one["n"] == next(r["n"] for r in warm if r["segment"] == "39")
    assert ex.facets(both)["confederation"] == ["UEFA"]
    assert ex.facets(both)["team_level"] == ["unknown"]  # says so, never invents a level
    assert sum(m["n"] for m in out["monthly"]) == out["n"]
    rel = out["reliability"]
    assert set(rel) == {"model", "reference", "naive"}
    assert sum(b["n"] for b in rel["model"]) == out["n"]
    with pytest.raises(ValueError):
        ex.explore(both, ex.Query(model="not_in_the_report"))


def test_a_difference_never_drops_its_interval() -> None:
    with pytest.raises(ValueError):
        sc.BtVersus(n=10, a=1.0, b=1.0, diff=0.0, lo=None, hi=None, rel=0.0, rel_lo=None,
                    rel_hi=None, detectable_rel=None)  # fmt: skip


def man(parts: list[str], **kw: object) -> dict[str, object]:
    return {"run": "x", "parts": parts, **kw}


def test_only_the_five_dev_and_opened_holdouts_are_shown() -> None:
    def shut(_: str) -> bool:
        return False

    def open_(_: str) -> bool:
        return True

    dev = man(["phase1b_x_england_2019-2020-2021_s0of2.parquet"])
    assert ex.classify(dev, CFG, shut, ALL) == ("dev", "")
    c2 = man(["phase1b_x_portugal_2019.parquet"])
    assert ex.classify(c2, CFG, open_, ALL)[0] is None
    live = man([f"phase1b_x_spain_{CFG.live_from_season}.parquet"])
    assert ex.classify(live, CFG, open_, ALL)[0] is None
    hold = man(["phase1b_x_italy_2024_s0of2.parquet", "phase1b_x_italy_2025_s0of2.parquet"])
    assert ex.classify(hold, CFG, shut, ALL)[0] is None  # never an unopened window
    assert ex.classify(hold, CFG, open_, ALL) == ("holdout", "")
    p2 = man(["phase1b_y_italy_2024.parquet"], reference="phase1b_x")
    assert ex.classify(p2, CFG, lambda o: o == "phase1b", ALL)[0] is None  # its own opening


World = tuple[pl.DataFrame, pl.DataFrame]


def test_the_store_lists_reads_and_explains(tmp_path: Path, world: World) -> None:
    _, pred = world
    store = LocalStore(tmp_path)
    buf = io.BytesIO()
    pred.write_parquet(buf)
    store.put(f"{ex.PREFIX}/20990101T000000Z/manifest.json",
              json.dumps(man(["league_poisson_england_2019.parquet"])).encode())  # fmt: skip
    store.put(f"{ex.PREFIX}/20990101T000000Z/predictions.parquet", buf.getvalue())
    held = man(["m_england_2024.parquet", "m_england_2025.parquet"])
    store.put(f"{ex.PREFIX}/20990102T000000Z/manifest.json", json.dumps(held).encode())
    st = ex.Store(store, CFG, ALL)
    reps = st.reports()
    assert list(reps) == ["20990101T000000Z"]
    assert reps["20990101T000000Z"].models == ["dixon_coles", "league_poisson"]
    assert st.skipped() == {"20990102T000000Z": "a locked holdout not opened"}
    store.put(ho.MARKERS["phase1b"], b"{}")
    assert "20990102T000000Z" in ex.Store(store, CFG, ALL).reports()
    assert st.rows("20990101T000000Z").height == pred.height
    with pytest.raises(KeyError):
        st.rows("20990102T000000Z")


def test_the_register_lists_closed_rows_only(tmp_path: Path) -> None:
    p = tmp_path / "r.md"
    p.write_text("## Open\n\n| O1 | a | b | c | d | e |\n\n## Closed\n\n| # | date |\n"
                 "|---|---|\n| 9 | 2026-11-11 | holdout | w | r | pass | src |\n")  # fmt: skip
    rows = ex.register(p)
    assert rows == [{"n": "9", "date": "2026-11-11", "item": "holdout", "window": "w",
                     "result": "r", "verdict": "pass", "source": "src",
                     "window_kind": "other", "verdict_kind": "pass"}]  # fmt: skip


def test_detectable_gain_is_the_power_statement(world: tuple[pl.DataFrame, pl.DataFrame]) -> None:
    _, pred = world
    v = ex.versus(pred.filter(~pl.col("cold_start")), "1X2:log_loss", "league_poisson",
                  "dixon_coles")  # fmt: skip
    w = (pred.filter(~pl.col("cold_start") & pl.col("model").is_in(["league_poisson",
                                                                     "dixon_coles"]))
         .pivot(on="model", index="match_id", values="1X2:log_loss"))  # fmt: skip
    d = (w["league_poisson"] - w["dixon_coles"]).to_numpy()
    base = float(w["dixon_coles"].mean())  # type: ignore[arg-type]
    assert v["detectable_rel"] == pytest.approx(2.8 * d.std(ddof=1) / np.sqrt(len(d)) / base)


def test_d143_c2_reports_are_shown_and_open_only_through_c2s_marker() -> None:
    every = [*CFG.bundles, *c2.load_config().bundles]
    dev = man(["phase1b_x_portugal_2019-2020.parquet"])
    assert ex.classify(dev, CFG, lambda _: False, every)[0] is None  # D88's default: five only
    assert ex.classify(dev, CFG, lambda _: False, every, every) == ("dev", "")
    hold = man(["phase1b_x_portugal_2024.parquet", "phase1b_x_portugal_2025.parquet"],
               opening="c2")  # fmt: skip
    assert ex.classify(hold, CFG, lambda o: o == "phase1b", every, every)[0] is None
    assert ex.classify(hold, CFG, lambda o: o == "c2", every, every) == ("holdout", "")
    unnamed = man(["phase1b_x_portugal_2024.parquet"])  # never through the five's marker
    assert ex.classify(unnamed, CFG, lambda _: True, every, every)[0] is None
    live = man([f"phase1b_x_portugal_{CFG.live_from_season}.parquet"])
    assert ex.classify(live, CFG, lambda _: True, every, every)[0] is None
    five = man(["phase1b_x_italy_2024.parquet", "phase1b_x_italy_2025.parquet"])
    assert ex.classify(five, CFG, lambda o: o == "c2", every, every)[0] is None
    assert ex.classify(five, CFG, lambda o: o == "phase1b", every, every) == ("holdout", "")


def test_d143_register_rows_carry_their_kinds_and_open_rows_no_score(tmp_path: Path) -> None:
    p = tmp_path / "r.md"
    p.write_text(
        "## Open (pre-registered, not read)\n\n| # | item | decision | window | gate | read |\n"
        "|---|---|---|---|---|---|\n| O3 | a test | D1 | 2026/27 | g | after 2027-02-07 |\n\n"
        "## Closed\n\n| # | date |\n|---|---|\n"
        "| 1 | 2026-11-01 | t | dev, 100 | r | pass (champion) | s |\n"
        "| 2 | 2026-11-02 | t | 2024/25-2025/26, 9 | r | fail (rejected) | s |\n"
        "| 3 | 2026-11-03 | t | 2026/27 to 2026-11-27, 5 | r | 9 of 13 leagues pass | s |\n"
        "| 4 | 2026-11-04 | t | as row 3 | r | pass | s |\n"
    )  # fmt: skip
    rows = ex.register(p)
    assert [(r["window_kind"], r["verdict_kind"]) for r in rows] == [
        ("dev", "pass"),
        ("holdout", "fail"),
        ("live", "partial"),
        ("other", "pass"),
    ]
    opens = ex.open_register(p)
    assert opens == [{"id": "O3", "item": "a test", "decision": "D1", "window": "2026/27",
                      "gate": "g", "read": "after 2027-02-07"}]  # fmt: skip
    assert not {"result", "verdict"} & set(sc.BtOpenRow.model_fields)


def test_d143_the_register_table_is_the_file() -> None:
    import re

    text = Path("docs/TEST_REGISTER.md").read_text()
    closed = text[text.index("## Closed") :]
    n_closed = len(re.findall(r"^\| \d+ \|", closed, flags=re.M))
    rows = ex.register()
    assert len(rows) == n_closed and len({r["n"] for r in rows}) == n_closed
    assert len(ex.open_register()) == len(re.findall(r"^\| O\d+ \|", text, flags=re.M))
    assert {r["window_kind"] for r in rows} <= {"dev", "holdout", "live", "other"}
    # 2026-12-28: rows 96-106 had no source cell and the backtests page failed on them
    assert all(sc.BtRegisterRow(**r) for r in rows)
