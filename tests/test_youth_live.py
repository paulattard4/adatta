"""Youth club leagues' serving (D121 step 3): renamed sides reach the fit under their current
id, each league's withheld goals markets stay withheld, the youth family comes last and
outside the play-off trial, the API describes its bundles, and the retested leagues are
refitted for their shadow. Synthetic fits; the verdict file is the holdout's."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pytest

from adatta.eval import youth
from adatta.model import c2_live, youth_live
from adatta.model import dixon_coles as dc
from adatta.sim import serve, youth_serve


def _fit() -> c2_live.Fit:
    params = dc.Params(mu=0.2, mu_league=np.zeros(1), home_league=np.array([0.25]),
                       attack=np.array([0.4, -0.1, 0.0]), defence=np.array([-0.2, 0.1, 0.0]),
                       rho=-0.05)  # fmt: skip
    return c2_live.Fit(bundle="italy_primavera_1", as_of=datetime(2027, 1, 11, tzinfo=UTC),
                       leagues=[705], team_ids=np.array([10, 20, 30]),
                       counts=np.array([40, 35, 3]), params=params,
                       league_att=np.zeros(1), league_def=np.zeros(1), n_train=500,
                       training_hash="h")  # fmt: skip


def test_a_renamed_side_is_found_under_its_current_id() -> None:
    fit = _fit()
    got = youth_live.with_aliases(fit, {11: 10, 21: 20, 99: 98, 30: 31})
    # 11 and 21 copy 10 and 20; 99's chain is unknown to the fit; 30 is already known
    assert got.team_ids.tolist() == [10, 20, 30, 11, 21]
    assert got.n_prior(11) == 40 and got.n_prior(21) == 35 and got.n_prior(99) == 0
    a, _ = got.matrix(11, 21, 705, 20)
    b, _ = fit.matrix(10, 20, 705, 20)
    assert np.allclose(a, b)
    unknown, _ = fit.matrix(11, 21, 705, 20)  # without the alias: league-average sides
    assert not np.allclose(unknown, b)
    assert youth_live.with_aliases(fit, {}) is fit
    assert fit.training_hash == got.training_hash and fit.params.rho == got.params.rho


def test_withheld_goals_markets_follow_the_holdout() -> None:
    w = youth_serve.withheld()
    assert w[702] == w[238] == {"BTTS"} and w[706] == {"OU"}
    assert w[705] == w[518] == frozenset()
    f = serve.Fixture(match_id=1, league_id=705, home=10, away=20,
                      kickoff=datetime(2027, 1, 16, 11, tzinfo=UTC))  # fmt: skip
    probs, tail = youth_serve.markets(_fit(), f, 20)
    assert tail < c2_live.TAIL_MAX
    assert {k[0] for k in probs} >= {"1X2", "OU", "BTTS"}
    assert abs(sum(p for k, p in probs.items() if k[0] == "1X2") - 1) < 1e-9
    g = serve.Fixture(match_id=2, league_id=706, home=10, away=20,
                      kickoff=datetime(2027, 1, 16, 11, tzinfo=UTC))  # fmt: skip
    fit6 = c2_live.Fit(**{**_fit().__dict__, "leagues": [706], "bundle": "italy_primavera_2"})
    assert "OU" not in {k[0] for k in youth_serve.markets(fit6, g, 20)[0]}


def test_the_youth_family_is_last_and_outside_the_playoff_trial() -> None:
    from adatta.sim import c2_serve as cs
    from adatta.sim import playoff_trial as pt

    fams = cs.families()
    fam = fams[-1]
    assert fam.name == "youth" and fam.label == youth_serve.LABEL and fam is not fams[4]
    assert "youth" not in pt.TRIAL_FAMILIES and "Low confidence" in fam.label
    fake = cs.Family(**{**fam.__dict__, "champions": lambda s: {705: 1, 238: 1}})
    _, bundle_of, _ = fake.served(None)  # type: ignore[arg-type]
    assert bundle_of == {705: "italy_primavera_1", 238: "russia_youth"}


def test_the_api_describes_the_youth_bundles() -> None:
    from adatta.api import c2 as api

    assert api.tiers("russia_youth", "youth") == "youth league"
    got = api.leagues()
    assert got[702] == "england_pl2" and got[488] == "germany_u19"


def test_served_and_retested_bundles_are_refitted(monkeypatch: pytest.MonkeyPatch) -> None:
    conf = youth.load_config()
    champs = {lg: SimpleNamespace() for lg in (238, 518, 668, 676, 701, 702, 705, 706)}
    monkeypatch.setattr(youth_live, "champions", lambda s: champs)
    served = youth_live.served_bundles(None, conf)  # type: ignore[arg-type]
    assert sorted(served) == sorted(b for b in conf.bundles if conf.bundles[b][0] in champs)
    assert youth_live.refit_bundles(None, conf) == list(conf.bundles)  # type: ignore[arg-type]


def test_the_live_hash_reads_the_youth_scope() -> None:
    cfg = youth_live.scoring_config("russia_youth")
    assert cfg.max_goals == 20 and len(youth_live.config_hash(cfg)) == 16
    assert youth_live.key("h", "russia_youth", datetime(2027, 1, 11, tzinfo=UTC)).startswith(
        "serving/youth_phase1a/h/russia_youth/"
    )
    assert youth_live.MODEL == "phase1a_youth" and youth_live.COMPONENT == "youth"
