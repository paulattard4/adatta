"""D159 (D158 part 6): women's internationals served blended with base rates by experience
class (`config/women_blend_gate.yml`). Made-up data only: no real score is read here."""

from __future__ import annotations

import io
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from sqlalchemy import func, select

sys.path.insert(0, str(Path(__file__).parent))

from test_national_serve import KICK, MONDAY, World, fake_post  # noqa: E402

from adatta.adapters.storage import LocalStore  # noqa: E402
from adatta.db import models  # noqa: E402
from adatta.eval import holdout as ho  # noqa: E402
from adatta.eval import women_blend as ewb  # noqa: E402
from adatta.eval.harness import HoldoutLocked  # noqa: E402
from adatta.model import continental as ct  # noqa: E402
from adatta.model import national as nt  # noqa: E402
from adatta.model import national_women as nw  # noqa: E402
from adatta.model import women_blend as wb  # noqa: E402
from adatta.model import women_live as wl  # noqa: E402
from adatta.sim import complete, market_status  # noqa: E402
from adatta.sim import national_serve as ns  # noqa: E402
from adatta.sim import women_serve as ws  # noqa: E402

G = 20


def frame(rows: list[tuple[datetime, int, int, int, int]]) -> pl.DataFrame:
    out = [{"match_id": i + 1, "league_id": "1040", "type": "qualifier", "comp_conf": "UEFA",
            "kickoff": k, "monday": ct.monday(k), "home": h, "away": a, "conf_home": "UEFA",
            "conf_away": "UEFA", "role": "home", "hg": hg, "ag": ag}
           for i, (k, h, a, hg, ag) in enumerate(rows)]  # fmt: skip
    return pl.DataFrame(out, schema=nt.TARGET_SCHEMA)


# --------------------------------------------------------------------------- the classes


def test_levels_and_classes_follow_the_gate() -> None:
    assert wb.gate()["cuts"] == [3, 20]
    assert [wb.level(n) for n in (0, 2, 3, 19, 20, 99)] == [
        "new", "new", "developing", "developing", "established", "established"]  # fmt: skip
    assert wb.class_of(0, 25) == "new-established"
    assert len(wb.classes()) == 9 and set(wb.classes()) == {
        f"{a}-{b}" for a in wb.LEVELS for b in wb.LEVELS}  # fmt: skip


def test_experience_counts_only_earlier_matches() -> None:
    t0 = datetime(2024, 1, 1, tzinfo=UTC)
    tr = frame([(t0, 1, 2, 1, 0), (t0, 1, 3, 2, 2), (t0 + timedelta(days=3), 1, 2, 0, 1)])
    nh, na = wb.earlier(tr)
    assert nh.tolist() == [0, 0, 2] and na.tolist() == [0, 0, 1]  # same kickoff: not earlier
    assert wb.side_counts(tr) == {1: 3, 2: 2, 3: 1}


def test_base_matrices_are_positive_sum_to_one_and_fall_back_to_pooled() -> None:
    t0 = datetime(2024, 1, 1, tzinfo=UTC)
    rows = [(t0 + timedelta(days=i), 1 + i % 3, 4 + i % 2, i % 4, (i * 7) % 3) for i in range(60)]
    bs = wb.base(frame(rows))
    assert set(bs) == {*wb.classes(), "pooled"}
    for m in bs.values():
        assert m.shape == (G + 1, G + 1) and (m > 0).all() and abs(m.sum() - 1) < 1e-12
    # no training row is new-new after a side's first matches here but some class is empty:
    empty = [
        c
        for c in wb.classes()
        if c
        not in {wb.class_of(int(x), int(y)) for x, y in zip(*wb.earlier(frame(rows)), strict=True)}
    ]
    assert empty and all(np.allclose(bs[c], bs["pooled"]) for c in empty)
    assert np.allclose(wb.unstack(wb.stack(bs))["pooled"], bs["pooled"])


def test_weights_follow_the_better_source_and_shrink_to_the_pool() -> None:
    rng = np.random.default_rng(1)
    n = 400
    cls = np.array(["established-established"] * n + ["new-established"] * 50, dtype=object)
    m_obs = np.concatenate([rng.uniform(0.08, 0.12, n), rng.uniform(0.001, 0.01, 50)])
    b_obs = np.concatenate([rng.uniform(0.02, 0.04, n), rng.uniform(0.05, 0.1, 50)])
    fit = wb.weights(m_obs, b_obs, cls, k=300)
    assert fit["raw"]["established-established"] == 1.0
    assert fit["raw"]["new-established"] == 0.0
    w = fit["w"]["new-established"]
    assert w == pytest.approx((50 * 0.0 + 300 * fit["pooled"]) / 350)
    assert fit["w"]["new-new"] == pytest.approx(fit["pooled"])  # no matches: the pooled w


# ------------------------------------------------------------------------- the eval parts


def test_blended_summaries_equal_the_mixed_matrix() -> None:
    rng = np.random.default_rng(2)
    m, b = rng.dirichlet(np.ones(441)).reshape(21, 21), rng.dirichlet(np.ones(441)).reshape(21, 21)
    sm, sb, sp = ewb.summary(m, 2, 1), ewb.summary(b, 2, 1), ewb.summary(wb.mix(m, b, 0.7), 2, 1)
    rows = pl.DataFrame([{"cls": "new-new", **{f"m_{k}": v for k, v in sm.items()},
                          **{f"b_{k}": v for k, v in sb.items()}}])  # fmt: skip
    out = ewb.blended(rows, {"new-new": 0.7})
    for k in ewb.PARTS:
        assert out[f"p_{k}"][0] == pytest.approx(sp[k], abs=1e-12)
    assert max(ewb.coherence(out).values()) < 1e-12
    assert sm["home"] == pytest.approx(float(nt.one_x_two(m[None])[0, 0]))


def stored_world(tmp_path: Path) -> tuple[LocalStore, pl.DataFrame, nt.Window]:
    """Women's targets over 2024 and two stored weekly refits (fake draws), as dev reads them."""
    store = LocalStore(tmp_path / "s")
    rng = np.random.default_rng(4)
    t0 = datetime(2023, 6, 5, 18, tzinfo=UTC)
    rows = [(t0 + timedelta(days=7 * i), 1 + i % 4, 1 + (i + 1 + i // 4) % 4,
             int(rng.poisson(1.4)), int(rng.poisson(1.1))) for i in range(40)]  # fmt: skip
    rows = [r for r in rows if r[1] != r[2]]
    tg = frame(rows)
    window = (datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 3, 1, tzinfo=UTC))
    for t in nt.refit_times(tg, *window):
        buf = io.BytesIO()
        np.savez_compressed(buf, **fake_post([1, 2, 3, 4]))
        store.put(nw.refit_key(t), buf.getvalue())
        store.put(nw.refit_key(t) + ".json", json.dumps({"n_months": 100}).encode())
    return store, tg, window


def test_collect_reads_stored_refits_only_and_never_leaks(tmp_path: Path) -> None:
    store, tg, window = stored_world(tmp_path)
    rows = ewb.collect(store, tg, window)
    assert rows.height == tg.filter(nt.in_window(window)).height > 0
    assert rows["leak_ok"].all()
    assert (rows["m_sum"] - 1).abs().max() < 1e-9 and (rows["b_sum"] - 1).abs().max() < 1e-9  # type: ignore[operator]
    # the class is the sides' matches in the refit's training rows
    r = rows.row(0, named=True)
    seen = wb.side_counts(nt.training(tg, r["refit"]))
    src = tg.filter(pl.col("match_id") == r["match_id"]).row(0, named=True)
    assert r["cls"] == wb.class_of(seen.get(src["home"], 0), seen.get(src["away"], 0))
    assert r["refit"] <= r["kickoff"]
    with pytest.raises(SystemExit, match="not stored"):
        ewb.collect(LocalStore(tmp_path / "empty"), tg, window)


def test_the_judge_runs_its_four_checks_and_gives_labels(tmp_path: Path) -> None:
    store, tg, window = stored_world(tmp_path)
    rows = ewb.collect(store, tg, window)
    w = {c: 0.8 for c in wb.classes()}
    text, res = ewb.judge(tg, rows, w, datetime(2027, 1, 5, tzinfo=UTC))
    assert len(res["checks"]) == 4 and [k[:2] for k in res["checks"]] == ["H1", "H2", "H3", "H4"]
    assert set(res["labels"]) == {"1X2", "OU 2.5", "BTTS"}
    want = "checked" if res["passed"] else "failed"
    assert res["labels"]["1X2"] == want
    assert "PASSES" in text or "FAILS" in text


# -------------------------------------------------------------------------------- labels


def test_labels_wait_for_the_holdout_then_follow_its_verdict() -> None:
    assert market_status.women("1X2", None, None) == market_status.NOT_CHECKED
    fail = {"passed": False, "labels": {"1X2": "failed"}}
    some = (("1X2", None), ("OU", 2.5), ("BTTS", None), ("SCORE", None))
    assert {market_status.women(m, ln, fail) for m, ln in some} == {"failed"}
    ok = {"passed": True, "labels": {"1X2": "checked", "OU 2.5": "not_checked",
                                     "BTTS": "checked"}}  # fmt: skip
    assert market_status.women("1X2", None, ok) == "checked"
    assert market_status.women("OU", 2.5, ok) == "not_checked"
    assert market_status.women("BTTS", None, ok) == "checked"
    assert market_status.women("OU", 3.5, ok) == "not_checked"


# ------------------------------------------------------------------------------- holdout


def test_the_claim_needs_a_passing_dev_fit_and_opens_the_women_holdout_once(
    tmp_path: Path,
) -> None:
    store = LocalStore(tmp_path / "s")
    store.put(ho.MARKER, b"{}")  # the Phase 1b opening (D30) comes first
    with pytest.raises(HoldoutLocked, match="dev fit"):
        ewb.claim(store, "R1", "sha")
    store.put(ewb.DEV_KEY, json.dumps({"passed": True}).encode())
    m = ewb.claim(store, "R1", "sha")
    assert m["opening"] == "women" and m["models"] == sorted([wb.MODEL, nw.model_name()])
    assert ho.unlock(store, "R1", nw.model_name(), "women").opening == "women"  # v2's refits
    with pytest.raises(HoldoutLocked):
        ewb.claim(store, "R2", "sha")  # once
    store.put(f"{nw.PREFIX}/dev/verdict.json", json.dumps({"passed": True}).encode())
    with pytest.raises(HoldoutLocked):
        nw.claim(store, "R3", "dev", "sha")  # even a passing D118 dev could not open it now


def test_live_training_reads_past_dev_only_after_the_claim(tmp_path: Path) -> None:
    w = World(tmp_path)
    with pytest.raises(HoldoutLocked, match="D159"):
        wl.live_targets(w.s, w.store, MONDAY)
    assert wl.live_targets(w.s, w.store, nw.DEV[1]).height == 0  # dev rows: open already


# ------------------------------------------------------------------------------- serving


class WomenWorld(World):
    """World's men's sides N1-N4 (UEFA) and their women's sides N1 W to N3 W (11-13), in
    UEFA Nations League - Women (1040)."""

    def __init__(self, tmp_path: Path) -> None:
        super().__init__(tmp_path)
        s = self.s
        c = models.Competition(source_id="api_football", source_ref="1040",
                               name="UEFA Nations League - Women", country="World",
                               tier="national", is_national=True)  # fmt: skip
        s.add(c)
        s.flush()
        se = models.Season(competition_id=c.competition_id, year=2027)
        s.add(se)
        s.flush()
        self.season["1040"] = se.season_id
        for t in (11, 12, 13):
            s.add(models.Team(team_id=t, source_id="api_football", source_ref=str(t),
                              name=f"N{t - 10} W", is_national=True, gender="women",
                              team_level="senior"))  # fmt: skip
        s.flush()

    def weights(self, w: float = 0.6) -> None:
        self.s.add(models.ModelRun(
            model_name=wb.MODEL, component=wb.COMPONENT, status=wb.PROVISIONAL,
            created_at=MONDAY - timedelta(days=60), window=wb.WINDOW, git_commit="x",
            config_hash="g", lockfile_hash="", data_snapshot_hash="d", seed=0,
            manifest={"w": {c: w for c in wb.classes()}}))  # fmt: skip
        self.s.flush()

    def women_refit(self, as_of: datetime, status: str = "ok") -> int:
        key = wl.refit_key(as_of)
        buf = io.BytesIO()
        np.savez_compressed(buf, **fake_post([11, 12, 13]))
        self.store.put(key, buf.getvalue())
        rng = np.random.default_rng(5)
        base = np.stack([rng.dirichlet(np.ones(441)).reshape(21, 21) for _ in range(10)])
        buf = io.BytesIO()
        np.savez_compressed(buf, base=base, sides=np.array([11, 12]), counts=np.array([25, 4]))
        self.store.put(wl.base_key(key), buf.getvalue())
        r = models.ModelRun(
            model_name=nw.model_name(), component=wl.COMPONENT, status=status,
            created_at=as_of, as_of=as_of, window=wl.WINDOW, git_commit="x",
            config_hash=wl.config_hash(), lockfile_hash="x", data_snapshot_hash="d",
            seed=nt.SEED, trace_path=key, manifest={"n_months": 150, "n_train": 3000},
        )  # fmt: skip
        self.s.add(r)
        self.s.flush()
        return r.model_run_id

    def women_tick(self, now: datetime) -> Any:
        rep = ws.run_projection(self.s, self.store, {"git_commit": "a", "lockfile_hash": "l"},
                                now=now)  # fmt: skip
        self.s.commit()
        return rep


def test_women_are_served_blended_with_every_market_once_ready(tmp_path: Path) -> None:
    w = WomenWorld(tmp_path)
    m = w.match(KICK, 11, 13, lg="1040")
    now = MONDAY + timedelta(hours=6)
    assert w.women_tick(now).written == {}  # no weights, no refit
    assert ws.reason(w.s, w.store, m, KICK, now) == ws.NO_WEIGHTS
    w.weights(0.6)
    assert ws.reason(w.s, w.store, m, KICK, now) == ws.NO_REFIT
    rid = w.women_refit(MONDAY)
    rep = w.women_tick(now)
    every = len(complete.point(np.full((21, 21), 1 / 441), complete.DEFAULT))
    assert rep.written == {"initial": 1} and w.written(m) == {"initial": every}
    MP = models.MarketProjection
    rows = w.s.scalars(select(MP).where(MP.match_id == m)).all()
    assert {r.status for r in rows} == {market_status.NOT_CHECKED}  # holdout not read yet
    pr = w.s.get(models.ProjectionRun, rows[0].projection_run_id)
    assert pr is not None
    used = pr.component_versions[ws.KEY]
    assert used["model_run_id"] == rid and used["matches"][str(m)] == {
        "cls": "established-new",
        "w": 0.6,
    }  # 11 has 25 matches, 13 none
    one = {r.selection: r.probability for r in rows if r.market_type == "1X2"}
    assert sum(one.values()) == pytest.approx(1.0)
    # the served 1X2 is the blend of the model's draws and the class's base matrix
    post, extra = wl.load(w.store, w.s.get(models.ModelRun, rid))  # type: ignore[arg-type]
    fx = wl.upcoming(w.s, w.store, now)
    r0 = fx.row(0, named=True)
    md = ns.matrix_draws(post, r0, MONDAY, 150)
    want = nt.one_x_two(0.6 * md + 0.4 * extra["base"]["established-new"][None]).mean(axis=0)
    assert [one[s] for s in ("home", "draw", "away")] == pytest.approx(want.tolist(), abs=1e-12)
    for r in rows:
        if r.market_type == "1X2":
            assert r.interval_lo <= r.probability <= r.interval_hi  # type: ignore[operator]
    assert w.women_tick(now + timedelta(hours=1)).written == {}  # idempotent
    n = w.s.scalar(select(func.count()).select_from(MP).where(MP.match_id == m))
    assert n == every


def test_women_labels_follow_the_holdout_verdict_once_read(tmp_path: Path) -> None:
    w = WomenWorld(tmp_path)
    m = w.match(KICK, 11, 12, lg="1040")
    w.weights()
    w.women_refit(MONDAY)
    w.store.put(ws.HOLDOUT_KEY, json.dumps({"passed": False}).encode())
    w.women_tick(MONDAY + timedelta(hours=6))
    MP = models.MarketProjection
    got = set(w.s.scalars(select(MP.status).where(MP.match_id == m)).all())
    assert got == {market_status.FAILED}


def test_a_failed_or_stale_women_refit_is_not_served(tmp_path: Path) -> None:
    w = WomenWorld(tmp_path)
    m = w.match(KICK, 11, 12, lg="1040")
    w.weights()
    w.women_refit(MONDAY - timedelta(days=21))
    now = MONDAY + timedelta(hours=6)
    assert w.women_tick(now).written == {}
    assert ws.reason(w.s, w.store, m, KICK, now) == ws.NO_CURRENT
    w.women_refit(MONDAY, status="failed")
    rep = w.women_tick(now)
    assert rep.written == {} and rep.problems


def test_women_serving_runs_without_the_model_group() -> None:
    import subprocess

    code = (
        "import sys\nfrom adatta.sim import women_serve\nfrom adatta.api import women\n"
        "bad = [m for m in ('pymc', 'pytensor', 'jax', 'numpyro', 'arviz') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).parents[1])
