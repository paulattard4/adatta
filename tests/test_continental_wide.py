"""D136, C1 wide, in D142's form: the gate file, the pairings, prediction and the verdict (no
fit here: PyMC runs on CI, where `continental_wide smoke` fits synthetic matches)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml

from adatta.eval.harness import HoldoutKey, HoldoutLocked
from adatta.model import continental as ct
from adatta.model import continental_v3 as v3
from adatta.model import continental_wide as w


def test_the_gate_file_matches_the_code_and_the_served_waves() -> None:
    g = w.load_gate()
    assert g["checks"] == [1, 2, 3, 4, 5, 6]
    assert g["model"] == w.MODEL_NAME == "c1_wide_d142" and g["register"] == "O37"
    assert g["priors"]["kappa"] == [0.0, 0.3] and g["priors"]["home_p"] == [0.0, 0.2]
    grp = w.groups()
    assert len(grp) == 27 and "cyprus" in grp and grp["cyprus"] == ("a", 318)
    assert not set(grp) & set(ct.BUNDLE_ORDER)
    assert w.order()[: len(ct.BUNDLE_ORDER)] == ct.BUNDLE_ORDER


def test_d136s_gate_file_stays_as_read_and_no_longer_describes_the_code() -> None:
    old = "config/uefa_wide_gate.yml"
    g = yaml.safe_load(Path(old).read_text())["uefa_wide_gate"]
    assert g["model"] == "c1_wide" and "kappa" not in g["priors"]
    new = yaml.safe_load(Path(w.GATE_FILE).read_text())["uefa_wide_gate"]
    keep = ("groups", "dev_seasons", "holdout_seasons", "grid_days", "max_goals", "segments",
            "max_segment_rel_worse", "segment_rule", "calibration", "calibration_comparator",
            "inference", "leakage_n", "checks", "paired_interval")  # fmt: skip
    assert {k: g[k] for k in keep} == {k: new[k] for k in keep}  # D136's checks unchanged
    w._gate_raw.cache_clear()
    with pytest.raises(ValueError, match="does not match the scoring code"):
        w.load_gate(old)
    w._gate_raw.cache_clear()


def test_the_workflow_covers_every_bundle_and_group() -> None:
    wf = yaml.safe_load(Path(".github/workflows/uefa_wide.yml").read_text())
    assert tuple(wf["jobs"]["strengths"]["strategy"]["matrix"]["group"]) == w.order()


def test_pairings() -> None:
    assert w.pairing("england", "spain") == "13v13"
    assert w.pairing("england", "cyprus") == "13vP"
    assert w.pairing("cyprus", "england") == "13vP"
    assert w.pairing("cyprus", "wales") == "PvP"


def test_the_holdout_needs_its_own_opening() -> None:
    assert w.seasons() == (ct.SEASONS, ct.DEV)
    with pytest.raises(HoldoutLocked):
        w.seasons(HoldoutKey(run_id="1", opening="uefa"))
    loaded, scored = w.seasons(HoldoutKey(run_id="1", opening=w.OPENING))
    assert scored == (2024, 2025) and loaded[-2:] == (2024, 2025)


def _post(q: dict[str, float], spread: float = 0.0, k: int = ct.SIDE_DRAWS,
          kappa: float = 1.0, h_p: float = 0.0) -> dict[str, Any]:  # fmt: skip
    names = w.order()
    n13 = len(ct.BUNDLE_ORDER)
    Q = np.zeros((k, len(names)))
    for g, v in q.items():
        Q[:, names.index(g)] = v
    return {"c": np.full(k, 0.1), "h": np.full(k, 0.25), "Q": Q,
            "rho_u": np.full((k, len(ct.PHASES)), -0.05),
            "spread": np.full((k, len(names) - n13), spread),
            "kappa": np.full(k, kappa), "h_p": np.full(k, h_p)}  # fmt: skip


def test_rates_use_both_groups_levels_and_the_point_fit_spread() -> None:
    r = w.synthetic(1).row(0, named=True) | {"bundle_home": "england", "bundle_away": "cyprus",
                                             "neutral": False}  # fmt: skip
    lam0, mu0 = w.rates(_post({}), r)
    lam, mu = w.rates(_post({"cyprus": -0.4}), r)
    assert np.allclose(np.log(lam / lam0), 0.4) and np.allclose(np.log(mu / mu0), -0.4)
    assert np.ptp(lam0) == 0  # point strengths, no spread: every draw the same
    a, _ = w.rates(_post({}, spread=0.2), r)
    b, _ = w.rates(_post({}, spread=0.2), r)
    assert np.ptp(a) > 0 and np.array_equal(a, b)  # seeded by the match
    assert np.std(np.log(a)) == pytest.approx(0.2, rel=0.15)  # one Phase 1a side: its s
    both = r | {"bundle_home": "wales"}
    c, _ = w.rates(_post({}, spread=0.2), both)
    assert np.std(np.log(c)) == pytest.approx(0.2 * np.sqrt(2), rel=0.15)


def test_predict_gives_probabilities_and_small_tails() -> None:
    tg = w.synthetic(30)
    p, tail = w.predict(_post({"wales": -0.5}, 0.1), tg)
    assert p.shape == (30, 3) and np.allclose(p.sum(axis=1), 1) and (p > 0).all()
    assert tail.max() < ct.TAIL_MAX


def _scored(n: int = 400, better: float = 0.1) -> pl.DataFrame:
    rng = np.random.default_rng(3)
    tg = w.synthetic(n).filter(pl.col("pairing") != "13v13")
    m = tg.height
    truth = rng.dirichlet([4, 3, 3], m)
    y = np.array([rng.choice(3, p=t) for t in truth])
    hg, ag = np.where(y == 0, 1, 0), np.where(y == 2, 1, 0)
    flat = np.tile([0.4, 0.3, 0.3], (m, 1))
    c1 = (1 - better) * flat + better * truth
    cols = {f"{mdl}_{o}": p[:, j] for mdl, p in (("c1", truth * 0.9 + 0.1 * flat),
                                                 ("own", c1), ("elo", c1))
            for j, o in enumerate(w.OUTCOMES)}  # fmt: skip
    keep = ("match_id", "comp", "pairing", "phase", "bundle_home", "bundle_away")
    return tg.select(*keep).with_columns(
        hg=pl.Series(hg), ag=pl.Series(ag), c1_tail=pl.lit(1e-9), **cols)  # fmt: skip


def _diags(ok: bool = True) -> list[dict[str, Any]]:
    names = w.order()[len(ct.BUNDLE_ORDER) :]
    d = {"gates_ok": ok, "redone": False, "rhat": 1.0, "div_per_chain": [0, 0, 0, 0]}
    return [{"as_of": "2023-05-01T00:00:00+00:00", "c1": d, "own": d, "q_mu": [-0.3, 0.1],
             "q_tau": [0.2, 0.05], "q": {g: -0.3 for g in w.order()},
             "spread": {g: 0.1 for g in names}}]  # fmt: skip


def _sens(move: float = 0.0) -> dict[str, Any]:
    base = {v: [0.1, 0.1] for v in w.SENS_VARS} | {"spread": [[0.1], [0.05]],
                                                   "Q": [[0.0, -0.3], [0.1, 0.1]],
                                                   "p": [[0.4, 0.3, 0.3]]}  # fmt: skip
    shifted = base | {"q_mu": [0.1 + move, 0.1]}
    return {"1.0": base, "0.5": shifted, "2.0": base}


def test_the_verdict_passes_a_clearly_better_model_and_names_its_checks() -> None:
    text, rep = w.judge(_scored(), _diags(), _sens(), {"ok": True, "n": 50, "changed": 0})
    assert rep["checks"]["1 beats B_own (log loss and RPS, intervals below 0)"]
    assert rep["checks"]["5 inference gates (D135) and prior sensitivity"]
    assert "pairing 13vP" in rep["segments"] and "qualifying rounds" in rep["segments"]
    assert "C1 wide" in text and len(rep["checks"]) == 6


def test_a_failing_refit_or_prior_shift_fails_check_5() -> None:
    leak = {"ok": True, "n": 50, "changed": 0}
    _, rep = w.judge(_scored(), _diags(ok=False), _sens(), leak)
    assert not rep["checks"]["5 inference gates (D135) and prior sensitivity"]
    _, rep = w.judge(_scored(), _diags(), _sens(move=0.5), leak)  # 5 sds; forecasts unmoved
    assert rep["checks"]["5 inference gates (D135) and prior sensitivity"]  # D135's escape
    s = _sens(move=0.5)
    s["2.0"] = s["2.0"] | {"p": [[0.45, 0.28, 0.27]]}
    _, rep = w.judge(_scored(), _diags(), s, leak)
    assert not rep["checks"]["5 inference gates (D135) and prior sensitivity"]


def test_a_segment_fails_only_when_credibly_worse() -> None:
    sc = _scored(800)
    worse = (sc["pairing"] == "PvP").to_numpy()
    bad = sc.with_columns(**{f"c1_{o}": pl.when(pl.Series(worse)).then(1 / 3)
                             .otherwise(pl.col(f"c1_{o}")) for o in w.OUTCOMES})  # fmt: skip
    _, rep = w.judge(bad, _diags(), _sens(), {"ok": True, "n": 50, "changed": 0})
    assert rep["segments"]["pairing PvP"]["own"]["fails"]
    assert not rep["checks"]["3 no segment credibly worse than either by > 1.0%"]


def test_the_euro_offset_reaches_prediction_through_the_attack_draws() -> None:
    tg = w.synthetic(5)
    post = _post({})
    euro = v3.Euro.of(tg)
    k = len(post["c"])
    flat = {"sigma_u": np.full(k, 0.1), "phi_u": np.full(k, 0.8),
            "z_u": np.ones((k, len(euro.clubs), len(euro.seasons)))}  # fmt: skip
    post |= euro.offsets(flat, np.arange(k))
    p0, _ = w.predict(_post({}), tg)
    p1, _ = w.predict(post, w.prepare(post, tg))
    assert p0.shape == p1.shape and np.allclose(p1.sum(axis=1), 1)
    # kappa stretches strengths only: the offset gap is added after it, unscaled
    post2 = post | {"kappa": np.full(k, 2.0)}
    r = w.scaled(post2, tg)
    got = w.prepare(post2, tg)
    gap = np.asarray(got["att_draws_home"][0]) - np.asarray(r["att_draws_home"][0])
    assert np.allclose(gap, np.asarray(v3.shifted(post, tg)["att_draws_home"][0])
                       - np.asarray(tg["att_draws_home"][0]))  # fmt: skip


def test_kappa_stretches_phase_1a_sides_only() -> None:
    tg = w.synthetic(1).with_columns(bundle_home=pl.lit("england"), bundle_away=pl.lit("cyprus"))
    same = w.scaled(_post({}), tg)
    assert same["att_draws_away"].to_list() == tg["att_draws_away"].to_list()  # kappa 1: D136
    got = w.scaled(_post({}, kappa=1.5), tg)
    for v in ("att", "def"):
        assert got[f"{v}_draws_home"].to_list() == tg[f"{v}_draws_home"].to_list()  # England
        assert np.allclose(np.asarray(got[f"{v}_draws_away"][0]),
                           1.5 * np.asarray(tg[f"{v}_draws_away"][0]))  # fmt: skip


def test_a_phase_1a_hosts_extra_home_term() -> None:
    r = w.synthetic(1).row(0, named=True) | {"neutral": False}
    for home, away, moved in (("cyprus", "england", True), ("cyprus", "wales", True),
                              ("england", "cyprus", False)):  # fmt: skip
        x = r | {"bundle_home": home, "bundle_away": away}
        lam0, mu0 = w.rates(_post({}), x)
        lam, mu = w.rates(_post({}, h_p=0.3), x)
        assert np.allclose(np.log(lam / lam0), 0.3 if moved else 0.0)
        assert np.allclose(mu, mu0)
    neutral = r | {"bundle_home": "cyprus", "bundle_away": "england", "neutral": True}
    assert np.allclose(w.rates(_post({}, h_p=0.3), neutral)[0], w.rates(_post({}), neutral)[0])


def test_the_live_gate_has_two_obrien_fleming_looks() -> None:
    from adatta.eval import looks as lk

    g = yaml.safe_load(Path("config/uefa_wide_live_gate.yml").read_text())["uefa_wide_live_gate"]
    looks = lk.load_looks(g)
    assert [x.name for x in looks] == ["look0", "look1"]
    assert looks[0].interval == pytest.approx(0.9948, abs=1e-4)
    assert looks[1].interval == pytest.approx(0.952, abs=1e-3)
    assert g["checks"] == w.load_gate()["checks"]
    assert g["model"] == w.MODEL_NAME  # D142: amended before any live score
