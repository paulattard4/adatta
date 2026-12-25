"""D158 part 5's cup ties on the site (adatta.api.cups): the tie's entry in the run that served
it, and the score grid read from the served correct-score rows."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from adatta.api import cups
from adatta.api import views as v
from adatta.sim import cup_serve, derived


def _run(bundles: dict[str, Any]) -> Any:
    return SimpleNamespace(component_versions={cup_serve.KEY: {"bundles": bundles}})


def test_the_tie_is_found_in_the_bundle_that_served_it() -> None:
    pr = _run(
        {
            "armenia": {"model_run_id": 7, "ties": {"11": {"cls": "same", "w": 0.8}}},
            "andorra": {"model_run_id": 9, "ties": {"12": {"cls": "home_outside", "w": 0.4}}},
        }
    )
    assert cups._tie(pr, 12) == ("andorra", {"cls": "home_outside", "w": 0.4, "model_run_id": 9})
    assert cups._tie(pr, 13) == (None, {})
    assert cups._tie(None, 11) == (None, {})
    model = cups._model({"cls": "same", "w": 0.8})
    assert model.value == "cup blend (failed)" and "tie class same, model weight 0.80" in (
        model.detail
    )


def test_the_grid_is_the_served_correct_score_market() -> None:
    k = derived.SCORE_TOP + 1
    rows = [SimpleNamespace(market_type="SCORE", selection=f"{h}-{a}", probability=0.02)
            for h in range(k) for a in range(k)]  # fmt: skip
    rows.append(SimpleNamespace(market_type="1X2", selection="home", probability=0.5))
    m = cups._matrix(rows)  # type: ignore[arg-type]
    assert m is not None
    n = min(v.SHOWN_GOALS, derived.SCORE_TOP) + 1
    assert m.max_shown == n - 1 and len(m.cells) == n and len(m.cells[0]) == n
    assert m.rest.p == pytest.approx(1.0 - 0.02 * n * n)
    assert cups._matrix([]) is None  # no score rows: no grid
