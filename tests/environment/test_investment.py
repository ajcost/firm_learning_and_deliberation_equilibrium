r"""The firm's investment environment: state (z, k), action (i, b'), features (z, k, i, b')."""

import numpy as np
import pytest

from firm_learning_reasoning.environment import (
    EntrepreneurEnvironment,
    EntrepreneurParameters,
    Environment,
    InvestmentEnvironment,
    InvestmentParameters,
    PartialIrreversibility,
    PermanentProductivity,
    QuadraticAdjustmentCosts,
    ScalarShockVFIEnvironment,
    SumAdjustmentCosts,
)


def make_env(*, n_debt=20, **kw):
    return InvestmentEnvironment(
        InvestmentParameters(**kw),
        k_grid=np.linspace(1.0, 21.0, 11),
        n_debt=n_debt,
    )


def make_entrepreneur():
    return EntrepreneurEnvironment(
        EntrepreneurParameters(productivity=PermanentProductivity([1.0])),
        wealth_grid=np.linspace(1e-3, 20.0, 8),
        k_grid=np.linspace(1e-3, 8.0, 8),
        b_grid=np.linspace(-8.0, 6.0, 8),
    )


class TestInterface:
    def test_both_environments_implement_the_interface(self):
        inv, ent = make_env(), make_entrepreneur()
        for env in (inv, ent):
            assert isinstance(env, Environment)
            assert isinstance(env, ScalarShockVFIEnvironment)
            assert env.action_dim == 2 and env.feature_dim == 4
            assert env.discount == pytest.approx(env.p.effective_discount)
        assert inv.action_grid(0) is inv.i_grid
        assert ent.action_grid(0) is ent.k_grid
        assert inv.action_grid(1) is None
        assert ent.action_grid(1) is ent.b_grid

    @pytest.mark.parametrize(
        "env, state, action",
        [
            (make_env(), (1.0, 10.0), (2.4, 11.4)),
            (make_entrepreneur(), (1.0, 2.0), (1.0, 0.5)),
        ],
    )
    def test_reward_and_step_are_flow_and_next_x(self, env, state, action):
        z, x = state
        assert env.reward(state=state, action=action) == pytest.approx(
            env.flow(z=z, x=x, actions=action)[0]
        )
        assert env.step(state=state, action=action) == (
            1.0,
            pytest.approx(env.next_x(z=z, x=x, actions=action)[0]),
        )

    def test_x_grid_is_the_capital_grid(self):
        env = make_env()
        assert env.x_grid is env.k_grid


class TestInvestmentEnvironment:
    def test_flow_by_hand(self):
        env = make_env()
        hand = 10.0**0.33 - 0.4 - 0.0008 + 9.5 * (1 - 0.96 * 1.03)
        action = np.array([[0.4, 9.5]])
        assert env.flow(z=1.0, x=10.0, actions=action)[0] == pytest.approx(hand)
        assert env.reward(state=(1.0, 10.0), action=action) == pytest.approx(hand)

    def test_borrows_to_the_cap_when_debt_is_cheap(self):
        env = make_env()
        assert env.optimal_b_next(10.0) == pytest.approx(0.95 * 10.0)

    def test_does_not_borrow_when_debt_is_dear(self):
        env = make_env(interest_rate=0.05)
        assert env.optimal_b_next(10.0) == 0.0

    def test_split_features_inverts_featurize(self):
        env = make_env()
        actions = env.vfi_actions(10.0)
        X = env.featurize(state=(1.0, 10.0), actions=actions)
        z, k, back = env.split_features(X)
        assert np.all(z == 1.0)
        assert np.all(k == 10.0)
        assert back == pytest.approx(actions)

    def test_step_moves_capital_by_investment(self):
        env = make_env()
        z_next, k_next = env.step(state=(1.0, 10.0), action=np.array([[2.4, 11.4]]))
        assert (z_next, k_next) == (1.0, pytest.approx(12.0))

    def test_menu_uses_midpoint_investment_and_debt_up_to_cap(self):
        env = make_env(n_debt=5)
        k = 10.0
        menu = env.menu((1.0, k))
        i_nodes, bp = menu.actions[:, 0].reshape(11, 5), menu.actions[:, 1].reshape(11, 5)
        kp_nodes = (1.0 - env.p.depreciation) * k + i_nodes
        dk = (env.k_grid[-1] - env.k_grid[0]) / 11
        want_kp = env.k_grid[0] + dk * (np.arange(11) + 0.5)
        cap = 0.95 * want_kp
        assert kp_nodes == pytest.approx(np.repeat(want_kp[:, None], 5, axis=1))
        assert np.all(bp > 0.0) and np.all(bp < cap[:, None])
        assert menu.measure == pytest.approx(float(np.sum(dk * cap)))
        assert menu.points.shape == (55, 4)
        assert menu.points[:, 2:] == pytest.approx(menu.actions)


class TestPartialIrreversibility:
    def test_flow_of_a_sale_drops_by_the_resale_wedge(self):
        std = make_env()
        irr = make_env(
            adjustment_costs=SumAdjustmentCosts(
                QuadraticAdjustmentCosts(0.1), PartialIrreversibility(0.8)
            )
        )
        sell = np.array([[-1.0, 0.0]])
        buy = np.array([[1.0, 0.0]])
        assert std.flow(z=1.0, x=10.0, actions=sell)[0] - irr.flow(z=1.0, x=10.0, actions=sell)[
            0
        ] == pytest.approx(0.2)
        assert irr.flow(z=1.0, x=10.0, actions=buy)[0] == pytest.approx(
            std.flow(z=1.0, x=10.0, actions=buy)[0]
        )
