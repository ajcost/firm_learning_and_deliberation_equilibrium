"""Entrepreneur environment: net worth ``wealth``, shock ``z``, action ``(k', b')``."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from scipy.optimize import brentq

from .base import TwoControlEnvironment
from .elements import (
    CRRA,
    CapitalCobbDouglas,
    CollateralConstraint,
    ConstantHazard,
    DeathProcess,
    DiscountedCollateral,
    Number,
    PermanentProductivity,
    Production,
    Productivity,
    Utility,
)
from .menu import ActionQuadrature, GridQuadrature


def _k_star(p: EntrepreneurParameters, z: Number = 1.0) -> Number:
    z_arr = np.asarray(z, dtype=float)
    user_cost = p.interest_rate + p.depreciation
    alpha = getattr(p.production, "alpha", None)
    if alpha is not None:
        out = (z_arr * alpha / user_cost) ** (1.0 / (1.0 - alpha))
        return float(out) if z_arr.ndim == 0 else out
    vals = np.array(
        [
            brentq(
                lambda k, zi=float(zi): p.production.marginal_product(z=zi, k=k) - user_cost,
                1e-8,
                1e6,
            )
            for zi in np.atleast_1d(z_arr)
        ]
    )
    return float(vals[0]) if z_arr.ndim == 0 else vals.reshape(z_arr.shape)


def _collateral_cap(p: EntrepreneurParameters, kp: Number) -> Number:
    return p.collateral.max_debt(kp=kp, R=p.interest_rate, depreciation=p.depreciation)


def _unconstrained_wealth(p: EntrepreneurParameters, z: Number = 1.0) -> Number:
    ks = _k_star(p, z)
    downpayment = 1.0 - float(np.ravel(_collateral_cap(p, 1.0))[0])
    pi = p.production(z=z, k=ks) - (p.interest_rate + p.depreciation) * ks
    return (1.0 + p.interest_rate) * downpayment * ks + pi


@dataclass(frozen=True)
class EntrepreneurParameters:
    """Economic primitives for :class:`EntrepreneurEnvironment`."""

    depreciation: float = 0.08
    interest_rate: float = 0.04
    discount_factor: float = 0.96
    initial_wealth: float = 1.0
    consumption_floor: float = 1e-4

    utility: Utility = field(default_factory=lambda: CRRA(1.0))
    production: Production = field(default_factory=lambda: CapitalCobbDouglas(0.33))
    collateral: CollateralConstraint = field(default_factory=lambda: DiscountedCollateral(0.95))
    productivity: Productivity = field(default_factory=lambda: PermanentProductivity([1.0]))
    death: DeathProcess = field(default_factory=lambda: ConstantHazard(0.01))

    @property
    def survival(self) -> float:
        return self.death.survival_rate

    @property
    def effective_discount(self) -> float:
        r"""Survival-adjusted discount factor :math:`\beta(1 - \rho)`."""
        return self.discount_factor * self.survival

    @property
    def knife_edge(self) -> bool:
        return abs(self.effective_discount * (1.0 + self.interest_rate) - 1.0) < 1e-9

    @property
    def impatient(self) -> bool:
        return self.effective_discount * (1.0 + self.interest_rate) < 1.0 - 1e-9

    def with_knife_edge_discount(self, product: float = 1.0) -> EntrepreneurParameters:
        r"""Return a copy with :math:`\beta(1 - \rho)(1 + R) = \text{product}`."""
        return replace(self, discount_factor=product / (self.survival * (1.0 + self.interest_rate)))

    def with_knife_edge_interest_rate(self, product: float = 1.0) -> EntrepreneurParameters:
        r"""Return a copy with :math:`\beta(1 - \rho)(1 + R) = \text{product}` via :math:`R`."""
        return replace(self, interest_rate=product / self.effective_discount - 1.0)


class EntrepreneurEnvironment(TwoControlEnvironment):
    r"""Entrepreneurial net-worth problem with state ``(z, wealth)`` and action ``(k', b')``."""

    def __init__(
        self,
        params: EntrepreneurParameters | None = None,
        *,
        wealth_grid: np.ndarray | None = None,
        k_grid: np.ndarray | None = None,
        b_grid: np.ndarray | None = None,
        quadrature: ActionQuadrature | None = None,
        seed: int = 42,
    ) -> None:
        params = EntrepreneurParameters() if params is None else params
        k_max = 1.5 * float(_k_star(params, 1.0)) if k_grid is None else float(np.max(k_grid))
        wg = np.linspace(1e-3, 20.0, 100) if wealth_grid is None else np.asarray(wealth_grid, float)
        kg = np.linspace(1e-3, k_max, 150) if k_grid is None else np.asarray(k_grid, float)
        if b_grid is None:
            b_cap = float(np.ravel(_collateral_cap(params, kg[-1]))[0])
            bg = np.linspace(-kg[-1], b_cap, 150)
        else:
            bg = np.asarray(b_grid, float)
        self._vfi_quad = GridQuadrature()
        quad = self._vfi_quad if quadrature is None else quadrature
        self.p = params
        self.utility = params.utility
        self.production = params.production
        self.collateral = params.collateral
        self.k_grid = kg
        self.b_grid = bg
        super().__init__(
            productivity=params.productivity,
            death=params.death,
            x_grid=wg,
            quadrature=quad,
            seed=seed,
        )

    @classmethod
    def calibrated(
        cls,
        params: EntrepreneurParameters | None = None,
        *,
        n_wealth: int = 100,
        n_capital: int = 150,
        n_debt: int = 150,
        k_headroom: float = 1.3,
        b_headroom: float = 3.0,
        wealth_headroom: float = 1.5,
        step_size: float | None = None,
        step_b: bool = False,
        quadrature: ActionQuadrature | None = None,
        seed: int = 42,
    ) -> EntrepreneurEnvironment:
        """Construct an environment with grids scaled to analytic steady-state landmarks."""
        p = EntrepreneurParameters() if params is None else params
        z_nodes, _ = p.productivity.grid()
        ks = np.array([float(_k_star(p, float(zz))) for zz in z_nodes])
        wb = np.array([float(_unconstrained_wealth(p, float(zz))) for zz in z_nodes])
        caps = np.array([float(np.ravel(_collateral_cap(p, k))[0]) for k in ks])
        k_top, w_top = float(ks.max()), float(wb.max())
        k_max, w_max = k_headroom * k_top, wealth_headroom * w_top
        b_min, b_max = -b_headroom * k_top, float(np.ravel(_collateral_cap(p, k_max))[0])
        if step_size is None:
            wg = np.unique(np.r_[np.linspace(1e-3, w_max, n_wealth), wb])
            kg = np.unique(np.r_[np.linspace(1e-3, k_max, n_capital), ks])
            bg = np.unique(np.r_[np.linspace(b_min, b_max, n_debt), caps, 0.0])
        else:
            wg = np.arange(1e-3, w_max + step_size, step_size)
            kg = np.arange(1e-3, k_max + step_size, step_size)
            bg = (
                np.arange(b_min, b_max + step_size, step_size)
                if step_b
                else np.unique(np.r_[np.linspace(b_min, b_max, n_debt), caps, 0.0])
            )
        return cls(p, wealth_grid=wg, k_grid=kg, b_grid=bg, quadrature=quadrature, seed=seed)

    @property
    def discount(self) -> float:
        return float(self.p.effective_discount)

    @property
    def initial_x(self) -> float:
        return float(self.p.initial_wealth)

    @property
    def wealth_grid(self) -> np.ndarray:
        return self.x_grid

    @property
    def primary_action_grid(self) -> np.ndarray:
        return self.k_grid

    @property
    def secondary_action_grid(self) -> np.ndarray:
        return self.b_grid

    @property
    def downpayment(self) -> float:
        r"""Self-financed equity share per unit of capital :math:`1 - \bar{b}(1)`."""
        return 1.0 - float(np.ravel(self.collateral_cap(1.0))[0])

    def collateral_cap(self, kp: Number) -> Number:
        """Return maximum next-period debt supported by capital ``kp``."""
        return _collateral_cap(self.p, kp)

    def k_star(self, *, z: Number = 1.0) -> Number:
        r"""Return unconstrained optimal capital :math:`k^*(z)`."""
        return _k_star(self.p, z)

    def pi_star(self, *, z: Number = 1.0) -> Number:
        r"""Return unconstrained static profit :math:`z f(k^*(z)) - (R + \delta) k^*(z)`."""
        k = self.k_star(z=z)
        return self.production(z=z, k=k) - (self.p.interest_rate + self.p.depreciation) * k

    def unconstrained_wealth(self, *, z: Number = 1.0) -> Number:
        r"""Return minimum self-financing net worth :math:`\bar{\omega}(z)`."""
        return _unconstrained_wealth(self.p, z)

    def consumption(self, *, wealth: Number, kp: Number, bp: Number) -> Number:
        return np.asarray(wealth, float) + np.asarray(bp, float) - np.asarray(kp, float)

    def equity(self, *, kp: Number, bp: Number) -> Number:
        return np.asarray(kp, float) - np.asarray(bp, float)

    def feasible(self, *, wealth: Number, kp: Number, bp: Number) -> np.ndarray:
        bp_arr = np.asarray(bp, float)
        c_ok = self.consumption(wealth=wealth, kp=kp, bp=bp_arr) > self.p.consumption_floor
        b_ok = bp_arr <= np.asarray(self.collateral_cap(kp), float) + 1e-10
        return np.asarray(c_ok & b_ok, dtype=bool)

    def next_wealth(self, *, kp: Number, bp: Number, z: Number = 1.0) -> Number:
        r"""Return next-period net worth :math:`z f(k') + (1 - \delta) k' - (1 + R) b'`."""
        kp_arr, bp_arr = np.asarray(kp, float), np.asarray(bp, float)
        return (
            self.production(z=np.asarray(z, float), k=kp_arr)
            + kp_arr * (1.0 - self.p.depreciation)
            - bp_arr * (1.0 + self.p.interest_rate)
        )

    def grids_admit_optimum(self, *, tol: float = 1e-8) -> bool:
        """Assert that analytic steady-state landmarks lie on ``k_grid`` and ``wealth_grid``."""
        for zz in self.z_grid:
            ks = float(self.k_star(z=float(zz)))
            wb = float(self.unconstrained_wealth(z=float(zz)))
            assert np.min(np.abs(self.k_grid - ks)) < tol, f"k*({zz:.3f}) not on k_grid"
            assert np.min(np.abs(self.wealth_grid - wb)) < tol, (
                f"w_bar({zz:.3f}) not on wealth_grid"
            )
            assert self.b_grid[0] <= ks - self.wealth_grid[-1], f"b_grid[0] too tight at z={zz:.3f}"
        return True

    def primary_action_bounds(self, *, z: Any = 1.0, x: Any) -> tuple[np.ndarray, np.ndarray]:
        x_arr = np.asarray(x, dtype=float)
        k_hi = np.minimum(
            (x_arr - self.p.consumption_floor) / self.downpayment * 0.999, self.k_grid[-1]
        )
        return np.full_like(x_arr, 0.01), np.maximum(k_hi, 0.02)

    def secondary_action_bounds(
        self, *, z: Any = 1.0, x: Any, a0: Any
    ) -> tuple[np.ndarray, np.ndarray]:
        a0_arr = np.asarray(a0, dtype=float)
        lo = np.maximum(self.p.consumption_floor + a0_arr - x + 1e-12, self.b_grid[0])
        return lo, np.asarray(self.collateral_cap(a0_arr), dtype=float)

    def slice_action_bounds(
        self, *, z: Any = 1.0, x: Any, a0: Any, a0_hi: float
    ) -> tuple[np.ndarray, np.ndarray]:
        a0_arr = np.asarray(a0, dtype=float)
        lo = np.maximum(a0_arr - x + self.p.consumption_floor + 1e-9, -3.0 * a0_hi)
        return lo, np.asarray(self.collateral_cap(a0_arr), dtype=float)

    def vfi_actions(self, x: float) -> np.ndarray:
        return self._vfi_quad(self, (float(self.z_grid[0]), float(x)))[0]

    def initial_value(self) -> np.ndarray:
        u = self.utility(np.maximum(self.wealth_grid, 1e-8)) / (1.0 - self.discount)
        return np.tile(u, (self.nz, 1))

    def flow(self, *, z: Any, x: Any, actions: np.ndarray) -> np.ndarray:
        a = np.atleast_2d(actions)
        c = self.consumption(wealth=x, kp=a[:, 0], bp=a[:, 1])
        return np.asarray(self.utility(np.maximum(c, self.p.consumption_floor)), dtype=float)

    def next_x(self, *, z: Any, x: Any, actions: np.ndarray) -> np.ndarray:
        a = np.atleast_2d(actions)
        return np.asarray(self.next_wealth(kp=a[:, 0], bp=a[:, 1], z=z), dtype=float)
