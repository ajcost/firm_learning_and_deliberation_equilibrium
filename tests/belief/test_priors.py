"""Prior means on the investment features (z, k, i): flow payoff + discounted continuation."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from firm_learning_reasoning.belief.priors import PerpetuityPrior, VFIPrior, ZeroPrior

pytestmark = pytest.mark.gp


@dataclass
class _P:
    depreciation: float = 0.1
    ALPHA: float = 0.5
    KAPPA: float = 0.0
    discount_factor: float = 0.9


class _FakeEnv:
    """Flow payoff = k for hand checks; b' irrelevant."""

    def __init__(self):
        self.p = _P()
        self.k_grid = np.linspace(0.5, 2.0, 7)
        self.z_grid = np.array([1.0])

    def optimal_b_next(self, k_next):
        return 0.0

    def gp_observation(self, z, k, i, b_next):
        return float(k)


class TestPriors:
    X = np.array([[1.0, 1.0, 0.1]])

    def test_zero_prior_is_flow_only(self):
        assert ZeroPrior(_FakeEnv())(self.X)[0] == pytest.approx(1.0)

    def test_perpetuity_prior_by_hand(self):
        # k' = 1: d_ss = 1^0.5 - 0.1*1 = 0.9; continuation = 0.9 / (1 - 0.9) = 9
        assert PerpetuityPrior(_FakeEnv())(self.X)[0] == pytest.approx(1.0 + 0.9 * 9.0)

    def test_true_value_prior_interpolates_v(self):
        env = _FakeEnv()
        agent = SimpleNamespace(env=env, v=(3.0 * env.k_grid)[None, :])
        assert VFIPrior(agent)(self.X)[0] == pytest.approx(1.0 + 0.9 * 3.0)
