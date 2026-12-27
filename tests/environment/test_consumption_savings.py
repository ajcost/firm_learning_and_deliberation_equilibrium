"""Tests for ConsumptionSavingsEnvironment and its composable elements."""

import numpy as np
import pytest

from firm_learning_reasoning.belief import GPBelief, GPBeliefParameters, RBFKernel
from firm_learning_reasoning.driver import run_episode
from firm_learning_reasoning.economic_agents import (
    ExperienceReasoningAgent,
    OneControlGoldenRefiner,
    VFIAgent,
)
from firm_learning_reasoning.environment import (
    CRRA,
    AdditiveIncome,
    BorrowingLimit,
    ConsumptionSavingsEnvironment,
    ConsumptionSavingsParameters,
    Environment,
    PermanentProductivity,
    ScalarShockVFIEnvironment,
)
from firm_learning_reasoning.reasoning import Planner, VFIOracle


class TestConsumptionSavingsEnvironment:
    def test_interface_and_default_refiner_on_vfi(self):
        env = ConsumptionSavingsEnvironment(ConsumptionSavingsParameters())
        assert isinstance(env, Environment)
        assert isinstance(env, ScalarShockVFIEnvironment)
        assert env.action_dim == 1 and env.feature_dim == 3
        assert env.action_grid(0) is None
        assert env.discount == pytest.approx(env.p.effective_discount)
        assert isinstance(VFIAgent(env).refiner, OneControlGoldenRefiner)

    def test_step_and_reward_match_pure_return(self):
        env = ConsumptionSavingsEnvironment(
            ConsumptionSavingsParameters(interest_rate=0.04, utility=CRRA(1.0))
        )
        state = (1.0, 10.0)
        action = np.array([2.5])
        assert env.reward(state=state, action=action) == pytest.approx(np.log(2.5))
        assert env.step(state=state, action=action) == (1.0, pytest.approx(7.5 * 1.04))

    def test_menu_midpoint_measure_and_feature_roundtrip(self):
        env = ConsumptionSavingsEnvironment(
            ConsumptionSavingsParameters(consumption_floor=0.1),
            n_consumption=20,
        )
        state = (1.0, 6.0)
        menu = env.menu(state)
        assert len(menu) == 20
        assert menu.actions.shape == (20, 1)
        assert menu.points.shape == (20, 3)
        assert menu.measure == pytest.approx(6.0 - 0.1)
        z, w, a = env.split_features(menu.points)
        assert np.all(z == 1.0) and np.all(w == 6.0)
        assert a == pytest.approx(menu.actions)

    def test_additive_income_and_borrowing_limit(self):
        p = ConsumptionSavingsParameters(
            interest_rate=0.05,
            wealth_transition=AdditiveIncome(scale=1.0),
            borrowing_constraint=BorrowingLimit(2.0),
            productivity=PermanentProductivity([1.0, 2.0]),
        )
        env = ConsumptionSavingsEnvironment(p, wealth_grid=np.linspace(-2.0, 10.0, 50))
        lo, hi = env.action_bounds(z=1.0, x=3.0)
        assert float(lo) == pytest.approx(p.consumption_floor)
        assert float(hi) == pytest.approx(5.0)
        assert env.step(state=(2.0, 3.0), action=np.array([4.0])) == (
            2.0,
            pytest.approx((3.0 - 4.0) * 1.05 + 2.0),
        )


class TestVFIAndAgentIntegration:
    @pytest.mark.parametrize("gamma", [1.0, 2.0])
    def test_vfi_matches_closed_form_crra_solution(self, gamma):
        p = ConsumptionSavingsParameters(
            discount_factor=0.9,
            interest_rate=0.05,
            utility=CRRA(gamma),
            consumption_floor=1e-6,
        )
        wg = 10.0 * np.linspace(0.0, 1.0, 150) ** 2
        env = ConsumptionSavingsEnvironment(p, wealth_grid=wg, n_consumption=80)
        discrete = VFIAgent(env, refiner=None).fit(tol=1e-7)
        refined = VFIAgent(env).fit(tol=1e-7, pol_tol=1e-6)
        assert np.all(refined.V >= discrete.V - 1e-6)
        interior = slice(40, -5)
        w = env.wealth_grid[interior]
        assert refined.pol[0, interior, 0] == pytest.approx(
            env.closed_form_consumption(w), rel=3e-2
        )

    def test_experience_reasoning_agent_runs_episode(self):
        p = ConsumptionSavingsParameters(
            discount_factor=0.9,
            interest_rate=0.04,
            initial_wealth=5.0,
        )
        env = ConsumptionSavingsEnvironment(
            p, wealth_grid=np.linspace(0.1, 10.0, 25), n_consumption=15
        )
        vfi = VFIAgent(env).fit()
        gp = GPBelief(
            gamma=env.discount,
            gp_params=GPBeliefParameters(RBFKernel(1.0, [1.0, 3.0, 3.0]), sigma_n=0.05),
            input_dim=env.feature_dim,
        )
        agent = ExperienceReasoningAgent(
            env, gp, Planner(kappa=0.5, h=0.5), VFIOracle(vfi, env), seed=0
        )
        path = run_episode(env, agent, 4, np.random.default_rng(0))
        assert path["states"].shape == (4, 2)
        assert path["actions"].shape == (4, 1)
        expected_w_next = (path["states"][:-1, 1] - path["actions"][:-1, 0]) * (
            1.0 + p.interest_rate
        )
        assert path["states"][1:, 1] == pytest.approx(expected_w_next)
        assert len(gp.r) == 4 + int(path["n_signals"].sum())
