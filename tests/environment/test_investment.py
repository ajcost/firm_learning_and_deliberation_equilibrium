r"""The firm's investment environment: state (z, k), action (k', b'), features (z, k, i, b')."""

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
            assert env.action_grid(0) is env.k_grid
            assert env.discount == pytest.approx(env.p.effective_discount)
        assert inv.action_grid(1) is None
        assert ent.action_grid(1) is ent.b_grid

    @pytest.mark.parametrize(
        "env, state, action",
        [
            (make_env(), (1.0, 10.0), (12.0, 11.4)),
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
        action = np.array([[10.0, 9.5]])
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

    def test_step_moves_capital_to_k_next(self):
        env = make_env()
        z_next, k_next = env.step(state=(1.0, 10.0), action=np.array([[12.0, 11.4]]))
        assert (z_next, k_next) == (1.0, 12.0)

    def test_menu_crosses_the_capital_grid_with_debt_up_to_the_cap(self):
        env = make_env(n_debt=5)
        menu = env.menu((1.0, 10.0))
        kp, bp = menu.actions[:, 0].reshape(11, 5), menu.actions[:, 1].reshape(11, 5)
        cap = 0.95 * env.k_grid
        assert kp == pytest.approx(np.repeat(env.k_grid[:, None], 5, axis=1))
        assert bp[:, 0] == pytest.approx(np.zeros(11))
        assert bp[:, -1] == pytest.approx(cap)
        assert menu.measures.reshape(11, 5) == pytest.approx(
            np.repeat((2.0 * cap / 4)[:, None], 5, axis=1)
        )
        assert menu.points.shape == (55, 4)
        assert menu.points[:, 3] == pytest.approx(menu.actions[:, 1])


class TestPartialIrreversibility:
    def test_flow_of_a_sale_drops_by_the_resale_wedge(self):
        std = make_env()
        irr = make_env(
            adjustment_costs=SumAdjustmentCosts(
                QuadraticAdjustmentCosts(0.1), PartialIrreversibility(0.8)
            )
        )
        sell = np.array([[8.6, 0.0]])
        buy = np.array([[10.6, 0.0]])
        assert std.flow(z=1.0, x=10.0, actions=sell)[0] - irr.flow(z=1.0, x=10.0, actions=sell)[
            0
        ] == pytest.approx(0.2)
        assert irr.flow(z=1.0, x=10.0, actions=buy)[0] == pytest.approx(
            std.flow(z=1.0, x=10.0, actions=buy)[0]
        )
