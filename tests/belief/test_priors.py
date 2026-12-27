"""Tests for environment-agnostic GP prior mean callables."""

import numpy as np
import pytest

from firm_learning_reasoning.belief import PriorMean, VFIPrior, ZeroPrior
from firm_learning_reasoning.economic_agents import VFIAgent
from firm_learning_reasoning.environment import (
    ConsumptionSavingsEnvironment,
    ConsumptionSavingsParameters,
    EntrepreneurEnvironment,
    EntrepreneurParameters,
    PermanentProductivity,
)

pytestmark = pytest.mark.gp


class TestPriors:
    def test_zero_prior_matches_any_feature_dimension(self):
        prior = ZeroPrior()
        assert isinstance(prior, PriorMean)
        assert prior(np.ones((4, 3))) == pytest.approx(np.zeros(4))
        assert prior(np.ones((2, 4))) == pytest.approx(np.zeros(2))

    def test_vfi_prior_matches_action_value_on_1d_and_2d_environments(self):
        cs = ConsumptionSavingsEnvironment(
            ConsumptionSavingsParameters(), wealth_grid=np.linspace(0.5, 10.0, 15), n_consumption=15
        )
        vfi_cs = VFIAgent(cs).fit()
        menu_cs = cs.menu((1.0, 4.0))
        prior_cs = VFIPrior(vfi_cs)
        assert isinstance(prior_cs, PriorMean)
        assert prior_cs(menu_cs.points) == pytest.approx(vfi_cs.action_value(menu_cs.points))

    def test_vfi_prior_respects_prior_z_index(self):
        p = EntrepreneurParameters(productivity=PermanentProductivity([0.8, 1.2]))
        env = EntrepreneurEnvironment.calibrated(p, n_wealth=12, n_capital=12, n_debt=12)
        vfi = VFIAgent(env).fit()
        X = env.menu((1.2, 4.0)).points
        p0 = VFIPrior(vfi, prior_z_index=0)(X)
        p1 = VFIPrior(vfi, prior_z_index=1)(X)
        assert p1 == pytest.approx(vfi.action_value(X))
        assert not np.allclose(p0, p1)
