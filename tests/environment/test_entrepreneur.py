"""Tests for EntrepreneurParameters, EntrepreneurEnvironment, and landmark calibration."""

import numpy as np
import pytest

from firm_learning_reasoning.environment import (
    CRRA,
    CapitalCobbDouglas,
    ConstantHazard,
    DiscountedCollateral,
    EntrepreneurEnvironment,
    EntrepreneurParameters,
    MidpointQuadrature,
    PermanentProductivity,
    ScalarShockVFIEnvironment,
)


class TestEntrepreneurParameters:
    def test_knife_edge_constructors_are_pure(self):
        p0 = EntrepreneurParameters(
            discount_factor=1.0,
            interest_rate=0.04,
            death=ConstantHazard(0.05),
        )
        p_r = p0.with_knife_edge_interest_rate()
        assert p_r.knife_edge and not p0.knife_edge
        p_imp = p0.with_knife_edge_interest_rate(product=0.95)
        assert p_imp.impatient
        assert p_imp.effective_discount * (1.0 + p_imp.interest_rate) == pytest.approx(0.95)

        p_b = p0.with_knife_edge_discount()
        assert p_b.knife_edge


class TestEntrepreneurEnvironment:
    def test_calibrated_grids_admit_optimum_without_mutating_params(self):
        p = EntrepreneurParameters(
            utility=CRRA(2.0),
            production=CapitalCobbDouglas(0.6),
            collateral=DiscountedCollateral(0.5),
            productivity=PermanentProductivity([0.8, 1.0, 1.25]),
            death=ConstantHazard(0.05),
        )
        env = EntrepreneurEnvironment.calibrated(p, n_wealth=30, n_capital=30, n_debt=30)
        assert isinstance(env, ScalarShockVFIEnvironment) and env.action_dim == 2
        assert env.action_grid(0) is env.k_grid and env.action_grid(1) is env.b_grid
        assert env.grids_admit_optimum()
        assert env.p is p

    def test_step_size_calibration_and_quadrature_injection(self):
        p = EntrepreneurParameters()
        env = EntrepreneurEnvironment.calibrated(
            p, step_size=0.5, quadrature=MidpointQuadrature(10, 8)
        )
        assert np.allclose(np.diff(env.k_grid), 0.5)
        assert np.allclose(np.diff(env.wealth_grid), 0.5)
        menu = env.menu((1.0, 4.0))
        assert menu.points.shape == (len(menu), 4)
        assert np.all(env.feasible(wealth=4.0, kp=menu.actions[:, 0], bp=menu.actions[:, 1]))

    def test_budget_and_landmark_identities(self):
        env = EntrepreneurEnvironment(EntrepreneurParameters())
        ks = env.k_star(z=1.0)
        assert env.production.marginal_product(z=1.0, k=ks) == pytest.approx(
            env.p.interest_rate + env.p.depreciation
        )
        wb = env.unconstrained_wealth(z=1.0)
        bp_cap = env.collateral_cap(ks)
        assert env.equity(kp=ks, bp=bp_cap) == pytest.approx(env.downpayment * ks)
        assert wb > env.downpayment * ks
