r"""Oracles: who answers a bought contrast.

The VFI oracle prices the menu with the action value its solved V implies,

    Q*(z, wealth, k', b') = u(wealth + b' - k') + disc * E[V(z', wealth') | z],
    wealth' = z f(k') + (1 - delta) k' - (1 + R) b'.

An unfitted VFIAgent already carries a perfectly good V — the autarky value
u(wealth)/(1 - disc) — which makes every number below hand-checkable. With log utility,
alpha = 0.33, depreciation = 0.08, R = 0.04 and one permanent type z = 1:

    wealth = 2, k' = 1, b' = 0.5  ->  c = 1.5,  wealth' = 1 + 0.92 - 0.52 = 1.4,
    Q* = ln 1.5 + disc * V(1.4),   disc = discount_factor * (1 - rho) = 0.96 * 0.99 = 0.9504.
"""

import numpy as np
import pytest

from firm_learning_reasoning.economic_agents.vfi import VFIAgent
from firm_learning_reasoning.environment.elements import (
    CRRA,
    CapitalCobbDouglas,
    ConstantHazard,
    PermanentProductivity,
)
from firm_learning_reasoning.environment.entrepreneur import (
    EntrepreneurEnvironment,
    EntrepreneurParameters,
)
from firm_learning_reasoning.reasoning.oracle import Oracle, VFIOracle

pytestmark = pytest.mark.reasoning

X1 = np.array([[1.0, 2.0, 1.0, 0.5]])  # (z, wealth, k', b') -> c = 1.5, wealth' = 1.4


def make_env(z_nodes=(1.0,)):
    p = EntrepreneurParameters(
        utility=CRRA(1.0),
        production=CapitalCobbDouglas(0.33),
        productivity=PermanentProductivity(list(z_nodes)),
        death=ConstantHazard(0.01),
    )
    return EntrepreneurEnvironment(
        p,
        wealth_grid=np.linspace(0.5, 6.0, 12),
        k_grid=np.linspace(1e-3, 6.0, 8),
        b_grid=np.linspace(-6.0, 5.0, 8),
    )


class TestVFIOracle:
    def test_action_value_by_hand(self):
        """Q* = u(c) + disc * V(wealth'), read straight off the unfitted autarky V."""
        env = make_env()
        vfi = VFIAgent(env)
        wn = (
            1.0 + (1 - env.p.depreciation) * 1.0 - (1 + env.p.interest_rate) * 0.5
        )  # 1 + 0.92 - 0.52
        assert wn == pytest.approx(1.4)
        hand = np.log(1.5) + env.p.effective_discount * np.interp(wn, env.wealth_grid, vfi.V[0])
        assert vfi.action_value(X1)[0] == pytest.approx(hand)

    def test_query_returns_the_projection_exactly_with_zero_noise(self):
        """noise = 0 -> y = w' Q*(X), no randomness at all."""
        env = make_env()
        vfi = VFIAgent(env)
        oracle = VFIOracle(vfi, env)
        X = np.array([[1.0, 2.0, 1.0, 0.5], [1.0, 2.0, 1.2, 0.3], [1.0, 2.0, 0.8, 0.1]])
        w = np.array([1.0, -1.0, 0.0])  # a contrast
        q = vfi.action_value(X)
        assert oracle.query(X, w, 0.0, np.random.default_rng(0)) == pytest.approx(w @ q)
        assert oracle.q(X) == pytest.approx(q)

    def test_query_adds_exactly_the_priced_noise(self):
        """With noise sigma^2 the answer is w'Q* + N(0, sigma^2) from the given generator."""
        env = make_env()
        oracle = VFIOracle(VFIAgent(env), env)
        w = np.array([1.0])
        noise = 0.25
        draw = np.random.default_rng(3).normal(0.0, np.sqrt(noise))
        got = oracle.query(X1, w, noise, np.random.default_rng(3))
        assert got == pytest.approx(oracle.q(X1)[0] + draw)

    def test_matrix_query_answers_every_row_in_one_call(self):
        """W of shape (m, N) -> W Q*(X) + eta, with eta_i ~ N(0, noise_i) drawn in row order."""
        env = make_env()
        oracle = VFIOracle(VFIAgent(env), env)
        X = np.array([[1.0, 2.0, 1.0, 0.5], [1.0, 2.0, 1.2, 0.3], [1.0, 2.0, 0.8, 0.1]])
        W = np.array([[1.0, -1.0, 0.0], [0.0, 1.0, -1.0]])
        noise = np.array([0.25, 0.04])
        draws = np.random.default_rng(3).normal(0.0, np.sqrt(noise))
        got = oracle.query(X, W, noise, np.random.default_rng(3))
        assert got.shape == (2,)
        assert got == pytest.approx(W @ oracle.q(X) + draws)
        assert oracle.query(X, W, 0.0, np.random.default_rng(0)) == pytest.approx(W @ oracle.q(X))

    def test_answer_noise_has_the_priced_standard_deviation(self):
        """Over many draws the answers scatter about w'Q* with sd sigma, and no bias: the
        oracle adds exactly the noise the plan paid for and nothing on top of it."""
        env = make_env()
        oracle = VFIOracle(VFIAgent(env), env)
        w = np.array([1.0])
        sigma, n = 0.5, 4000
        rng = np.random.default_rng(0)
        errs = np.array([oracle.query(X1, w, sigma**2, rng) for _ in range(n)]) - oracle.q(X1)[0]
        assert np.mean(errs) == pytest.approx(0.0, abs=4 * sigma / np.sqrt(n))  # 4 sigma
        assert np.std(errs) == pytest.approx(sigma, abs=4 * sigma / np.sqrt(2 * n))

    def test_gamma_defaults_to_the_living_environment(self):
        """The discount comes from the env the agent lives in, and can be overridden."""
        env = make_env()
        vfi = VFIAgent(env)
        assert VFIOracle(vfi, env).gamma == pytest.approx(env.p.effective_discount)
        half = VFIOracle(vfi, env, gamma=0.5)
        cont = (vfi.action_value(X1)[0] - np.log(1.5)) / env.p.effective_discount
        assert half.q(X1)[0] == pytest.approx(np.log(1.5) + 0.5 * cont)

    def test_prior_z_index_forces_a_mismatched_continuation(self):
        """Two types with different value functions: conditioning the continuation on the
        wrong node changes Q*. The query's own z still sets the flow and wealth', so the gap
        is exactly disc * (V_0 - V_1) at the same wealth'."""
        env = make_env(z_nodes=(0.8, 1.2))
        vfi = VFIAgent(env)
        vfi.V = vfi.V * np.array([[1.0], [1.5]])  # make the two types value wealth differently
        X = np.array([[1.2, 2.0, 1.0, 0.5]])  # true node is z_grid[1] = 1.2
        true_q = vfi.action_value(X)[0]
        mismatched = vfi.action_value(X, prior_z_index=0)[0]
        assert vfi.action_value(X, prior_z_index=1)[0] == pytest.approx(true_q)

        wn = 1.2 * 1.0**0.33 + (1 - env.p.depreciation) * 1.0 - (1 + env.p.interest_rate) * 0.5
        og = env.wealth_grid
        gap = env.p.effective_discount * (np.interp(wn, og, vfi.V[0]) - np.interp(wn, og, vfi.V[1]))
        assert mismatched - true_q == pytest.approx(gap)

    def test_satisfies_the_oracle_protocol(self):
        env = make_env()
        assert isinstance(VFIOracle(VFIAgent(env), env), Oracle)
