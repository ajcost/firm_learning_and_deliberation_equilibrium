"""Unit tests for stateless economic primitives in ``environment.elements``."""

import numpy as np
import pytest

from firm_learning_reasoning.environment.elements import (
    CRRA,
    AdditiveIncome,
    BorrowingLimit,
    CapitalCobbDouglas,
    ConstantHazard,
    DiscountedCollateral,
    IIDDraw,
    MarkovAR1,
    MultiplicativeReturn,
    NoAdjustmentCosts,
    NoBorrowing,
    NoCollateral,
    NoDeath,
    PartialIrreversibility,
    PermanentProductivity,
    PureReturn,
    QuadraticAdjustmentCosts,
    ResaleCollateral,
    SumAdjustmentCosts,
)


class TestPreferencesAndProduction:
    def test_crra_log_and_power_and_inverse_marginal(self):
        log_u = CRRA(1.0)
        assert log_u(2.0) == pytest.approx(np.log(2.0))
        assert log_u.prime_inv(log_u.prime(3.5)) == pytest.approx(3.5)

        crra = CRRA(2.0)
        c = np.array([1.0, 2.0, 4.0])
        assert crra(c) == pytest.approx(-1.0 / c)
        assert crra.prime_inv(crra.prime(c)) == pytest.approx(c)

    def test_cobb_douglas_output_and_marginal_product(self):
        prod = CapitalCobbDouglas(0.5)
        assert prod(z=2.0, k=9.0) == pytest.approx(6.0)
        assert prod.marginal_product(z=2.0, k=9.0) == pytest.approx(1.0 / 3.0)


class TestFrictionsAndCollateral:
    def test_adjustment_costs(self):
        i = np.array([-2.0, 0.0, 2.0])
        assert NoAdjustmentCosts()(i=i, k=4.0) == pytest.approx([0.0, 0.0, 0.0])
        assert QuadraticAdjustmentCosts(0.5)(i=i, k=4.0) == pytest.approx([0.25, 0.0, 0.25])
        assert PartialIrreversibility(0.8)(i=i, k=4.0) == pytest.approx([0.4, 0.0, 0.0])
        combo = SumAdjustmentCosts(QuadraticAdjustmentCosts(0.5), PartialIrreversibility(0.8))
        assert combo(i=i, k=4.0) == pytest.approx([0.65, 0.0, 0.25])

    def test_collateral_constraints(self):
        kp = np.array([5.0, 10.0])
        assert NoCollateral().max_debt(kp=kp, R=0.04) == pytest.approx([0.0, 0.0])
        assert ResaleCollateral(0.8, 0.95).max_debt(kp=kp, R=0.04) == pytest.approx(0.76 * kp)
        assert DiscountedCollateral(0.5).max_debt(
            kp=kp, R=0.04, depreciation=0.08
        ) == pytest.approx(0.5 * 0.92 * kp / 1.04)


class TestShocksDeathAndSavings:
    def test_productivity_processes(self, rng):
        perm = PermanentProductivity([0.8, 1.2], probs=[0.25, 0.75])
        zg, P = perm.grid()
        assert P == pytest.approx(np.eye(2))
        z0 = perm.initial(n=10, rng=rng)
        assert perm.step(z=z0, rng=rng) is z0

        iid = IIDDraw([1.0, 2.0], probs=[0.4, 0.6])
        _, P_iid = iid.grid()
        assert P_iid == pytest.approx(np.array([[0.4, 0.6], [0.4, 0.6]]))

        ar1 = MarkovAR1(rho=0.8, sigma_eps=0.1, n_z=5)
        zg_ar, P_ar = ar1.grid()
        assert zg_ar.shape == (5,) and P_ar.sum(axis=1) == pytest.approx(np.ones(5))

    def test_death_processes(self, rng):
        assert NoDeath().survival_rate == 1.0
        assert not np.any(NoDeath().draw(n=20, rng=rng))
        hz = ConstantHazard(0.2)
        assert hz.survival_rate == pytest.approx(0.8)
        assert hz.draw(n=50, rng=rng).dtype == bool

    def test_wealth_transitions_and_borrowing_constraints(self):
        assert PureReturn()(z=2.0, w=10.0, c=3.0, R=0.05) == pytest.approx(7.35)
        assert AdditiveIncome(scale=1.5)(z=2.0, w=10.0, c=3.0, R=0.05) == pytest.approx(10.35)
        assert MultiplicativeReturn()(z=1.1, w=10.0, c=3.0, R=0.05) == pytest.approx(8.085)
        assert NoBorrowing().max_consumption(w=5.0, R=0.03) == pytest.approx(5.0)
        assert BorrowingLimit(2.5).max_consumption(w=5.0, R=0.03) == pytest.approx(7.5)
