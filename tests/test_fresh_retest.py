"""D169: the retests judged now on the fresh window, two looks, each unit alone."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from adatta.adapters.storage import LocalStore, try_get
from adatta.eval import fresh_retest as fr
from adatta.eval import harness
from adatta.eval import holdout as ho

GOOD = {42, 106, 190, 63, 488, 71, 98, 393}  # units whose model is sharper than base rates


def _rows(unit: int, good: bool, model: str, comp: str, n: int, seed: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    base = np.array([0.45, 0.27, 0.28])
    out = []
    for i in range(n):
        p = rng.dirichlet([4.0, 2.4, 2.5]) if good else base
        o = int(rng.choice(3, p=p))
        hg, ag = [(2, 0), (1, 1), (0, 2)][o]
        mine = p if good else rng.dirichlet(base * 60)  # flat: noise around the base rates
        for name, q in ((model, mine), (comp, base)):
            cum, obs = np.cumsum(q)[:2], np.cumsum(np.eye(3)[o])[:2]
            out.append({"match_id": unit * 10_000 + i, "league_id": unit, "unit": unit,
                        "model": name, "hg": hg, "ag": ag, "cold_start": False,
                        "kickoff": datetime(2026, 10, 1, tzinfo=UTC),
                        "p_home": q[0], "p_draw": q[1], "p_away": q[2],
                        "1X2:log_loss": float(-np.log(q[o])),
                        "1X2:rps": float(((cum - obs) ** 2).sum() / 2),
                        "OU2.5:log_loss": 0.69, "BTTS:log_loss": 0.69})  # fmt: skip
    return out


def _predictor(seen: list[tuple[str, datetime]], store: LocalStore) -> fr.Predictor:
    def predict(group: str, rg: dict[str, Any], final_by: datetime,
                seasons: list[int]) -> pl.DataFrame:  # fmt: skip
        # every claim and the look's record come before any score
        assert try_get(store, ho.MARKERS[rg["opening"]]) is not None
        assert seasons == [2026, 2027]
        seen.append((group, final_by))
        model, comp = ((fr.family("p6m").Z, fr.family("p6m").BASE) if group == "p6m"
                       else (rg["model"], rg["comparator"]))  # fmt: skip
        rows: list[dict[str, Any]] = []
        for u in fr.units(group, rg):
            rows += _rows(u, u in GOOD, model, comp, 600, u)
        return pl.DataFrame(rows)

    return predict


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LocalStore:
    s = LocalStore(tmp_path / "store")
    ho.claim(s, "earlier", "phase1a", "sha")  # the Phase 1b opening comes first (D30)
    monkeypatch.setattr("adatta.eval.baseline._git_sha", lambda: "abc123")
    monkeypatch.setattr(fr, "shared_of", lambda rg, fb, seasons: {393: 0.9, 392: 0.9})
    return s


def test_d169_look1_claims_every_opening_then_judges_each_unit(
    store: LocalStore, tmp_path: Path
) -> None:
    seen: list[tuple[str, datetime]] = []
    res = fr.read(tmp_path / "out", now=datetime(2026, 12, 29, 12, tzinfo=UTC), store=store,
                  predictor=_predictor(seen, store))  # fmt: skip
    assert res["look"] == "look1" and len(seen) == 8
    assert {fb for _, fb in seen} == {datetime(2026, 12, 29, tzinfo=UTC)}  # kickoffs to 28 Dec
    for g, spec in fr.load_gate()["groups"].items():
        marker = json.loads(try_get(store, ho.MARKERS[fr.retest_gate(spec)["opening"]]) or b"")
        assert marker["run_id"] == "d169"
        r = res["groups"][g]
        assert set(r["passed"]) == set(fr.units(g, fr.retest_gate(spec))) & GOOD
    p6b = res["groups"]["p6b"]
    one = next(c for c in p6b["verdicts"][106]["checks"] if c["check"] == "1 1X2:log_loss")
    assert one["interval"] == pytest.approx(0.99483, abs=1e-4)
    assert res["groups"]["p6m"]["interval"] == pytest.approx(0.99854)
    assert res["groups"]["p6m"]["verdicts"][393]["serve"] is True
    assert try_get(store, f"{fr.LEDGER}/look1/verdict.json") is not None
    assert (tmp_path / "out" / "look1" / "verdict.json").exists()


def test_d169_look2_waits_then_judges_only_what_failed(store: LocalStore, tmp_path: Path) -> None:
    seen: list[tuple[str, datetime]] = []
    fr.read(tmp_path / "out", now=datetime(2026, 12, 29, 12, tzinfo=UTC), store=store,
            predictor=_predictor(seen, store))  # fmt: skip
    with pytest.raises(SystemExit, match="look2 is read once, after 2027-07-07"):
        fr.read(tmp_path / "out", now=datetime(2027, 3, 3, tzinfo=UTC), store=store,
                predictor=_predictor(seen, store))  # fmt: skip
    res = fr.read(tmp_path / "out", now=datetime(2027, 7, 8, tzinfo=UTC), store=store,
                  predictor=_predictor(seen, store))  # fmt: skip
    p6b = res["groups"]["p6b"]
    assert p6b["closed_before"] == [106] and 106 not in p6b["verdicts"]
    assert p6b["interval"] == pytest.approx(0.95201, abs=1e-4)
    assert seen[-1][1] == datetime(2027, 7, 1, tzinfo=UTC)
    with pytest.raises(SystemExit, match="never re-judged"):
        fr.read(tmp_path / "out", now=datetime(2027, 7, 9, tzinfo=UTC), store=store,
                predictor=_predictor(seen, store))  # fmt: skip


def test_d169_refuses_a_monday_and_an_opening_another_run_made(
    store: LocalStore, tmp_path: Path
) -> None:
    seen: list[tuple[str, datetime]] = []
    with pytest.raises(SystemExit, match="Monday"):
        fr.read(tmp_path / "out", now=datetime(2026, 12, 28, 12, tzinfo=UTC), store=store,
                predictor=_predictor(seen, store))  # fmt: skip
    ho.claim(store, "someone-else", "phase1a_p6b", "sha", opening="p6b_retest")
    with pytest.raises(harness.HoldoutLocked):
        fr.read(tmp_path / "out", now=datetime(2026, 12, 29, 12, tzinfo=UTC), store=store,
                predictor=_predictor(seen, store))  # fmt: skip
    assert seen == []


def test_d169_a_failed_read_is_not_rerun(store: LocalStore, tmp_path: Path) -> None:
    def broken(group: str, rg: dict[str, Any], fb: datetime, seasons: list[int]) -> pl.DataFrame:
        raise RuntimeError("database gone")

    with pytest.raises(RuntimeError):
        fr.read(tmp_path / "out", now=datetime(2026, 12, 29, 12, tzinfo=UTC), store=store,
                predictor=broken)  # fmt: skip
    with pytest.raises(SystemExit, match="technical failure"):
        fr.read(tmp_path / "out", now=datetime(2027, 7, 8, tzinfo=UTC), store=store,
                predictor=broken)  # fmt: skip


def test_d169_check_1_follows_the_look_and_the_rest_stays_the_gates() -> None:
    gate = fr.load_gate()
    rg = fr.retest_gate(gate["groups"]["p6b"])
    g = pl.DataFrame(_rows(106, True, rg["model"], rg["comparator"], 400, 7))
    l1, l2 = fr.group_looks(gate, "p6b")
    v1, v2 = fr.verdict("p6b", g, rg, l1), fr.verdict("p6b", g, rg, l2)
    c1 = {c["check"]: c for c in v1["checks"]}
    c2 = {c["check"]: c for c in v2["checks"]}
    assert c1["1 1X2:log_loss"]["hi"] > c2["1 1X2:log_loss"]["hi"]
    assert c1["1 1X2:log_loss"]["rel"] == pytest.approx(c2["1 1X2:log_loss"]["rel"])
    assert any(k.startswith("2 calibration") for k in c1) and set(v1["markets"]) == {
        "OU2.5:log_loss", "BTTS:log_loss"}  # fmt: skip
    assert fr.verdict("p6b", g.head(0), rg, l1)["pass"] is False


def test_d169_checked_maps_each_passed_unit_to_its_leagues(monkeypatch: pytest.MonkeyPatch,
                                                           tmp_path: Path) -> None:  # fmt: skip
    """Serving reads the stored verdicts: a passed unit's leagues (a tier's groups too) with the
    goals markets its retest served; failed units and Malta's no-home model are left out."""
    store = LocalStore(tmp_path / "s")
    gate = {"looks": [{"name": "look1"}, {"name": "look2"}],
            "groups": {"p6d": {"gate": "a", "key": "k"}, "p6b": {"gate": "b", "key": "k"},
                       "p6m": {"gate": "c", "key": "k"}}}  # fmt: skip
    monkeypatch.setattr(fr, "load_gate", lambda path=fr.GATE_FILE: gate)
    monkeypatch.setattr(
        fr,
        "group_looks",
        lambda g, name: [type("L", (), {"name": n})() for n in ("look1", "look2")],
    )
    monkeypatch.setattr(fr, "retest_gate", lambda spec: {"tiers": {7: [7, 8], 9: [9]}})
    mk = {"OU2.5:log_loss": {"served": True}, "BTTS:log_loss": {"served": False}}
    store.put(f"{fr.LEDGER}/look1/verdict.json", json.dumps({"groups": {
        "p6d": {"passed": [7], "failed": [9], "verdicts": {"7": {"markets": mk}, "9": {}}},
        "p6b": {"passed": [], "failed": [5], "verdicts": {"5": {}}},
        "p6m": {"passed": [3], "failed": [], "verdicts": {"3": {"markets": mk}}},
    }}).encode())  # fmt: skip
    got = fr.checked(store)
    assert set(got) == {7, 8}
    assert got[8] == {"group": "p6d", "look": "look1", "unit": 7, "OU": True, "BTTS": False}
