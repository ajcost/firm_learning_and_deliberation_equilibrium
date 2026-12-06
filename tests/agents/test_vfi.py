r"""Value function iteration: VFIAgent on both environments.

Investment steady state. With the linear payoff, psi = kappa/2 * i^2 / k and b' at the cap,
the Euler equation at i = depreciation k is

    1 + kappa depreciation - c = discount_factor [f'(k*) + (1 - depreciation)(1 + kappa depreciation) + kappa depreciation^2 / 2],
    c = pledgeability resale_price (1 - discount_factor (1 + R)),   f'(k) = alpha k^(alpha - 1).

Entrepreneur. The rest point of the solved policy is within one wealth grid step of the
analytic unconstrained_wealth.

Both. The continuous stage only accepts moves that raise the Bellman score, so the refined V
is weakly above the discrete V (n_howard = 0).
"""

import warnings

import numpy as np
import pytest

from firm_learning_reasoning.agents import VFIAgent
from firm_learning_reasoning.environment import (
    EntrepreneurEnvironment,
    EntrepreneurParameters,
    InvestmentEnvironment,
    InvestmentParameters,
)
from firm_learning_reasoning.environment.elements import (
    PartialIrreversibility,
    PermanentProductivity,
    QuadraticAdjustmentCosts,
    SumAdjustmentCosts,
)


def analytic_k_star(p, alpha=0.33, kappa=0.1):
    d = p.depreciation
    c = p.pledgeability * p.resale_price * (1 - p.discount_factor * (1 + p.interest_rate))
    fp = (1 + kappa * d - c) / p.discount_factor - (1 - d) * (1 + kappa * d) - kappa * d**2 / 2
    return (alpha / fp) ** (1 / (1 - alpha))


def make_entrepreneur():
    p = EntrepreneurParameters(
        n_capital=20, n_debt=20, n_wealth=20, productivity=PermanentProductivity([0.8, 1.0, 1.26])
    )
    env = EntrepreneurEnvironment(p)
    env.setup_grids(calibrate=True)
    return env


@pytest.fixture(scope="module")
def entrepreneur():
    env = make_entrepreneur()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return env, VFIAgent(env).fit(n_howard=0), VFIAgent(env).fit()


class TestInvestment:
    def test_rest_point_within_one_grid_step_of_analytic(self):
        env = InvestmentEnvironment(InvestmentParameters())
        vfi = VFIAgent(env).fit()
        dk = env.k_grid[1] - env.k_grid[0]
        assert abs(vfi.fixed_point(z=1.0) - analytic_k_star(env.p)) < dk

    def test_action_value_at_the_policy_is_the_value(self):
        env = InvestmentEnvironment(InvestmentParameters(n_capital=30))
        vfi = VFIAgent(env).fit()
        for k in env.k_grid[::5]:
            X = env.featurize(state=(1.0, k), actions=np.array([vfi.policy((1.0, k))]))
            # TODO: comment potentially needed here
            assert vfi.action_value(X)[0] == pytest.approx(vfi.value(z=1.0, x=k), abs=1e-4)

    def test_refined_value_is_weakly_above_discrete(self):
        env = InvestmentEnvironment(InvestmentParameters(n_capital=30))
        discrete = VFIAgent(env).fit(n_howard=0)
        refined = VFIAgent(env).fit()
        assert np.all(refined.V >= discrete.V - 1e-9)

    @pytest.mark.parametrize("R", [0.03, 0.05])
    def test_learned_debt_is_the_known_optimum(self, R):
        """discount_factor (1 + R) = 0.9888 -> borrow to the cap; 1.008 -> do not borrow."""
        env = InvestmentEnvironment(InvestmentParameters(n_capital=30, interest_rate=R))
        vfi = VFIAgent(env).fit()
        assert vfi.bp_pol == pytest.approx(env.optimal_b_next(vfi.kp_pol), abs=1e-8)

    def test_irreversibility_slows_disinvestment(self):
        std = InvestmentEnvironment(InvestmentParameters(n_capital=30))
        irr = InvestmentEnvironment(
            InvestmentParameters(
                n_capital=30,
                adjustment_costs=SumAdjustmentCosts(
                    QuadraticAdjustmentCosts(0.1), PartialIrreversibility(0.8)
                ),
            )
        )
        kp_std = VFIAgent(std).fit().kp_pol[0, -1]
        kp_irr = VFIAgent(irr).fit().kp_pol[0, -1]
        assert kp_irr > kp_std

    def test_warns_when_rest_point_is_above_the_grid(self):
        env = InvestmentEnvironment(
            InvestmentParameters(n_capital=30, capital_max=5.0, initial_capital=2.0)
        )
        with pytest.warns(UserWarning, match="at or below the rest point"):
            VFIAgent(env).fit()


class TestEntrepreneur:
    def test_unfitted_value_is_autarky(self):
        env = make_entrepreneur()
        autarky = env.utility(env.wealth_grid) / (1 - env.p.effective_discount)
        assert VFIAgent(env).V == pytest.approx(np.tile(autarky, (3, 1)))

    def test_rest_point_within_one_grid_step_of_unconstrained_wealth(self, entrepreneur):
        env, _, refined = entrepreneur
        dw = np.max(np.diff(env.wealth_grid))
        for z in env.z_grid:
            unconstrained_wealth = float(np.ravel(env.unconstrained_wealth(z=z))[0])
            assert abs(refined.fixed_point(z=z) - unconstrained_wealth) < dw

    def test_refined_value_is_weakly_above_discrete(self, entrepreneur):
        _, discrete, refined = entrepreneur
        assert np.all(refined.V >= discrete.V - 1e-9)

    def test_refined_policy_is_feasible(self, entrepreneur):
        env, _, refined = entrepreneur
        for iz in range(env.actual_nz):
            lo, hi = env.b_bounds(x=env.wealth_grid, kp=refined.kp_pol[iz])
            assert np.all(refined.bp_pol[iz] >= lo - 1e-9)
            assert np.all(refined.bp_pol[iz] <= hi + 1e-9)
