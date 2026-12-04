"""P3b-7 / P3b-9 (D79, D100): the game-state buckets, C3's prediction mixed over P's score
matrix (check 1: coherence), and the six cells against the independence product."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from adatta.model import cards as mc
from adatta.model import cards_dep as cd

D = 8


def _post(delta: float = 0.0) -> dict[str, np.ndarray]:
    return {"sigma_match": np.full(D, 0.15), "delta_gs": np.full((4, D), delta)}


def _matrix(n: int = 8) -> np.ndarray:
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    m = np.exp(-0.9 * i - 1.1 * j)
    return np.asarray(m / m.sum())


def test_buckets_and_margins() -> None:
    assert cd.bucket(np.array([-5, -2, -1, 0, 1, 2, 7])).tolist() == [0, 0, 1, 2, 3, 4, 4]
    table = pl.DataFrame({"match_id": [1, 1, 2, 2], "is_home": [True, False, True, False],
                          "team_id": [10, 20, 30, 40]})  # fmt: skip
    matches = pl.DataFrame({"match_id": [1, 2], "hg": [3, None], "ag": [1, None]})
    t = cd.with_margin(table, matches).sort("team_id")
    assert t["margin"].to_list() == [2, -2]  # match 2 has no 90' score: dropped
    assert cd.outcome_cell(2, 0, 5) == ("H_over", "G_under_over")
    assert cd.outcome_cell(1, 1, 3) == ("D_under", "G_under_under")


def test_with_no_game_state_c3_is_c2_and_the_joint_returns_p() -> None:
    eta_h, eta_a = np.log(np.full(D, 2.1)), np.log(np.full(D, 2.4))
    nu = np.full(D, 1.1)
    zero = _post(0.0)
    tot_k = cd.c3_class_totals(eta_h, eta_a, nu, nu, zero)
    joint, _, _ = mc.match_pmfs(eta_h, eta_a, nu, nu, zero["sigma_match"])
    c2 = mc.joint_total(joint).mean(axis=0)
    pc, po = cd.class_probs(_matrix())
    assert pc.sum() == pytest.approx(1.0, abs=1e-12)
    marg = (pc[:, None] * tot_k).sum(axis=0)
    # check 1: with delta = 0 C3's cards marginal is C2's, to 1e-9
    assert np.max(np.abs(marg - c2)) < 1e-9
    # and its six cells are exactly the independence product
    c3 = cd.cells(pc, po, tot_k)
    ind = cd.independence(pc, po, c2)
    assert max(abs(c3[k] - ind[k]) for k in c3) < 1e-12
    # summed over cards, each outcome's cells return P's own 1X2 (times the cards' mass)
    mass = c2.sum()
    p_h = pc[3] + pc[4]
    assert c3["H_over"] + c3["H_under"] == pytest.approx(p_h * mass, abs=1e-12)
    assert sum(c3[k] for k in cd.CELLS) == pytest.approx(mass, abs=1e-12)


def test_game_state_moves_the_cells_not_p() -> None:
    eta_h, eta_a = np.log(np.full(D, 2.1)), np.log(np.full(D, 2.4))
    nu = np.full(D, 1.1)
    post = _post(0.0)
    post["delta_gs"][3] = -0.4  # a side two or more ahead calms down
    tot_k = cd.c3_class_totals(eta_h, eta_a, nu, nu, post)
    pc, po = cd.class_probs(_matrix())
    c3 = cd.cells(pc, po, tot_k)
    zero = cd.cells(pc, po, cd.c3_class_totals(eta_h, eta_a, nu, nu, _post(0.0)))
    assert c3["H_over"] < zero["H_over"]  # fewer cards in a big home win
    for o in "HDA":  # P's 1X2 is untouched: only the split of each outcome moves
        a = c3[f"{o}_over"] + c3[f"{o}_under"]
        b = zero[f"{o}_over"] + zero[f"{o}_under"]
        assert a == pytest.approx(b, abs=1e-9)


def test_holdout_seasons_are_refused() -> None:
    with pytest.raises(ValueError, match="dev season"):
        cd.run_part(pl.DataFrame(), "england", 2024, (0, 1), None)
