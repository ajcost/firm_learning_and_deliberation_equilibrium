"""Tests for solver-owned policy refinement and compatibility resolution."""

import numpy as np
import pytest

from firm_learning_reasoning.economic_agents import (
    REFINERS,
    OneControlGoldenRefiner,
    PolicyRefiner,
    TwoControlRefiner,
    VFIAgent,
    compatible_refiners,
    register_refiner,
)
from firm_learning_reasoning.environment import (
    ConsumptionSavingsEnvironment,
    ConsumptionSavingsParameters,
    EntrepreneurEnvironment,
    EntrepreneurParameters,
    InvestmentEnvironment,
    InvestmentParameters,
)


def make_cs():
    return ConsumptionSavingsEnvironment(
        ConsumptionSavingsParameters(), wealth_grid=np.linspace(0.0, 20.0, 15), n_consumption=15
    )


def make_inv():
    return InvestmentEnvironment(
        InvestmentParameters(), k_grid=np.linspace(0.01, 20.0, 11), n_debt=5
    )


def make_ent():
    return EntrepreneurEnvironment(
        EntrepreneurParameters(),
        wealth_grid=np.linspace(1e-3, 20.0, 8),
        k_grid=np.linspace(1e-3, 8.0, 8),
        b_grid=np.linspace(-8.0, 6.0, 8),
    )


class TestCompatibility:
    def test_builtin_refiners_implement_protocol(self):
        assert isinstance(OneControlGoldenRefiner(), PolicyRefiner)
        assert isinstance(TwoControlRefiner(), PolicyRefiner)

    def test_one_control_refiner_compatibility(self):
        refiner = OneControlGoldenRefiner()
        assert refiner.is_compatible(make_cs()) is True
        assert refiner.is_compatible(make_inv()) is False
        assert refiner.is_compatible(make_ent()) is False

    def test_two_control_refiner_compatibility(self):
        refiner = TwoControlRefiner()
        assert refiner.is_compatible(make_inv()) is True
        assert refiner.is_compatible(make_ent()) is True
        assert refiner.is_compatible(make_cs()) is False

    def test_compatible_refiners_discovery(self):
        assert any(isinstance(r, OneControlGoldenRefiner) for r in compatible_refiners(make_cs()))
        assert not any(isinstance(r, TwoControlRefiner) for r in compatible_refiners(make_cs()))
        assert any(isinstance(r, TwoControlRefiner) for r in compatible_refiners(make_inv()))
        assert not any(
            isinstance(r, OneControlGoldenRefiner) for r in compatible_refiners(make_inv())
        )

    def test_vfi_rejects_incompatible_refiner(self):
        with pytest.raises(TypeError, match="not compatible"):
            VFIAgent(make_cs(), refiner=TwoControlRefiner())
        with pytest.raises(TypeError, match="not compatible"):
            VFIAgent(make_inv(), refiner=OneControlGoldenRefiner())
        with pytest.raises(TypeError, match="PolicyRefiner"):
            VFIAgent(make_cs(), refiner="not a refiner")

    def test_refiner_can_be_disabled(self):
        vfi = VFIAgent(make_cs(), refiner=None)
        assert vfi.refiner is None


class TestCustomRefiner:
    def test_user_can_register_and_attach_custom_refiner(self):
        class ConstantFractionRefiner:
            def __init__(self, frac: float):
                self.frac = frac
                self.calls = 0

            def is_compatible(self, env) -> bool:
                return isinstance(env, ConsumptionSavingsEnvironment)

            def __call__(self, env, V: np.ndarray) -> np.ndarray:
                self.calls += 1
                c = np.maximum(self.frac * env.x_grid, env.p.consumption_floor)
                return np.tile(c[None, :, None], (env.nz, 1, 1))

        custom = ConstantFractionRefiner(0.1)
        try:
            register_refiner(custom)
            env = make_cs()
            assert custom in compatible_refiners(env)
            assert custom not in compatible_refiners(make_inv())
            vfi = VFIAgent(env, refiner=custom).fit()
            assert custom.calls >= 1
            assert vfi.pol[0, :, 0] == pytest.approx(
                np.maximum(0.1 * env.x_grid, env.p.consumption_floor)
            )
        finally:
            if custom in REFINERS:
                REFINERS.remove(custom)
