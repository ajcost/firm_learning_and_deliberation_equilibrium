r"""Value function iteration: VFIAgent on investment, entrepreneur, and custom environments."""

import warnings

import numpy as np
import pytest

from firm_learning_reasoning.economic_agents import VFIAgent
from firm_learning_reasoning.environment import (
    EntrepreneurEnvironment,
    EntrepreneurParameters,
    InvestmentEnvironment,
    InvestmentParameters,
    PartialIrreversibility,
    PermanentProductivity,
    QuadraticAdjustmentCosts,
    ScalarShockVFIEnvironment,
    SumAdjustmentCosts,
)


def analytic_k_star(p, alpha=0.33, kappa=0.1):
    d = p.depreciation
    cap_unit = float(np.ravel(p.collateral.max_debt(kp=1.0, R=p.interest_rate, depreciation=d))[0])
    c = cap_unit * (1 - p.discount_factor * (1 + p.interest_rate))
    fp = (1 + kappa * d - c) / p.discount_factor - (1 - d) * (1 + kappa * d) - kappa * d**2 / 2
    return (alpha / fp) ** (1 / (1 - alpha))


def make_entrepreneur():
    p = EntrepreneurParameters(productivity=PermanentProductivity([0.8, 1.0, 1.26]))
    return EntrepreneurEnvironment.calibrated(p, n_capital=20, n_debt=20, n_wealth=20)


@pytest.fixture(scope="module")
def entrepreneur():
    env = make_entrepreneur()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return env, VFIAgent(env, refiner=None).fit(), VFIAgent(env).fit()


class TestInvestment:
    def test_rest_point_within_one_grid_step_of_analytic(self):
        env = InvestmentEnvironment(InvestmentParameters())
        vfi = VFIAgent(env).fit()
        dk = env.k_grid[1] - env.k_grid[0]
        assert abs(vfi.fixed_point(z=1.0) - analytic_k_star(env.p)) < dk

    def test_action_value_at_the_policy_is_the_value(self):
        env = InvestmentEnvironment(InvestmentParameters(), k_grid=np.linspace(0.01, 20.0, 30))
        vfi = VFIAgent(env).fit()
        for k in env.k_grid[::5]:
            X = env.featurize(state=(1.0, k), actions=np.array([vfi.policy((1.0, k))]))
            assert vfi.action_value(X)[0] == pytest.approx(vfi.value(z=1.0, x=k), abs=1e-4)

    def test_refined_value_is_weakly_above_discrete(self):
        env = InvestmentEnvironment(InvestmentParameters(), k_grid=np.linspace(0.01, 20.0, 30))
        discrete = VFIAgent(env, refiner=None).fit()
        refined = VFIAgent(env).fit()
        assert np.all(refined.V >= discrete.V - 1e-9)

    @pytest.mark.parametrize("R", [0.03, 0.05])
    def test_learned_debt_is_the_known_optimum(self, R):
        env = InvestmentEnvironment(
            InvestmentParameters(interest_rate=R), k_grid=np.linspace(0.01, 20.0, 30)
        )
        vfi = VFIAgent(env).fit()
        k_next = (1.0 - env.p.depreciation) * env.k_grid[None, :] + vfi.pol[:, :, 0]
        assert vfi.pol[:, :, 1] == pytest.approx(env.optimal_b_next(k_next), abs=1e-8)

    def test_irreversibility_slows_disinvestment(self):
        kg = np.linspace(0.01, 20.0, 30)
        std = InvestmentEnvironment(InvestmentParameters(), k_grid=kg)
        irr = InvestmentEnvironment(
            InvestmentParameters(
                adjustment_costs=SumAdjustmentCosts(
                    QuadraticAdjustmentCosts(0.1), PartialIrreversibility(0.8)
                ),
            ),
            k_grid=kg,
        )
        assert VFIAgent(irr).fit().pol[0, -1, 0] > VFIAgent(std).fit().pol[0, -1, 0]

    def test_warns_when_rest_point_is_above_the_grid(self):
        env = InvestmentEnvironment(
            InvestmentParameters(initial_capital=2.0), k_grid=np.linspace(0.01, 5.0, 30)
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
            wb = float(np.ravel(env.unconstrained_wealth(z=z))[0])
            assert abs(refined.fixed_point(z=z) - wb) < dw

    def test_refined_value_is_weakly_above_discrete(self, entrepreneur):
        _, discrete, refined = entrepreneur
        assert np.all(refined.V >= discrete.V - 1e-9)

    def test_refined_policy_is_feasible(self, entrepreneur):
        env, _, refined = entrepreneur
        for iz, z in enumerate(env.z_grid):
            lo, hi = env.action_bounds(
                1, z=float(z), x=env.wealth_grid, prior=(refined.pol[iz, :, 0],)
            )
            assert np.all(refined.pol[iz, :, 1] >= lo - 1e-9)
            assert np.all(refined.pol[iz, :, 1] <= hi + 1e-9)


class TestGenericActionDimVFI:
    @staticmethod
    def _make_1d_env():
        from firm_learning_reasoning.environment import ActionQuadrature

        class GridQuad(ActionQuadrature):
            def __call__(self, env, state):
                return env.x_grid[:, None], np.ones(len(env.x_grid))

        class OneControlTargetEnv(ScalarShockVFIEnvironment):
            def __init__(self):
                super().__init__(
                    productivity=PermanentProductivity([1.0]),
                    x_grid=np.linspace(0.1, 1.0, 10),
                    quadrature=GridQuad(),
                    seed=0,
                )

            @property
            def discount(self) -> float:
                return 0.9

            @property
            def action_dim(self) -> int:
                return 1

            @property
            def initial_x(self) -> float:
                return 0.2

            def vfi_actions(self, x):
                return self.x_grid[:, None]

            def flow(self, *, z, x, actions):
                xp = np.atleast_2d(actions)[:, 0]
                return -((xp - 0.5) ** 2)

            def next_x(self, *, z, x, actions):
                return np.atleast_2d(actions)[:, 0]

        return OneControlTargetEnv()

    def test_1d_action_env_solves_without_2d_hooks(self):
        env = self._make_1d_env()
        vfi = VFIAgent(env).fit()
        assert vfi.refiner is None
        assert vfi.pol.shape == (1, len(env.x_grid), 1)
        assert vfi.policy((1.0, 0.2)).shape == (1,)
        assert vfi.policy_vec(z=[1.0, 1.0], x=[0.2, 0.8]).shape == (2, 1)
        assert vfi.pol[0, :, 0] == pytest.approx(0.5, abs=0.051)

    def test_custom_refiner_on_vfi_agent_is_invoked(self):
        class ExactTargetRefiner:
            def __init__(self):
                self.calls = 0

            def is_compatible(self, env) -> bool:
                return True

            def __call__(self, env, V):
                self.calls += 1
                return np.full((1, len(env.x_grid), 1), 0.5)

        env = self._make_1d_env()
        refiner = ExactTargetRefiner()
        vfi = VFIAgent(env, refiner=refiner).fit()
        assert refiner.calls >= 1
        assert vfi.pol[0, :, 0] == pytest.approx(0.5)
        assert vfi.V[0] == pytest.approx(0.0, abs=1e-8)
