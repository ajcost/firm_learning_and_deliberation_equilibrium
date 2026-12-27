"""Firm investment environment: capital ``k``, shock ``z``, action ``(k', b')``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .base import ScalarShockVFIEnvironment
from .elements import (
    AdjustmentCosts,
    CapitalCobbDouglas,
    CollateralConstraint,
    DeathProcess,
    NoDeath,
    Number,
    PermanentProductivity,
    Production,
    Productivity,
    QuadraticAdjustmentCosts,
    ResaleCollateral,
)
from .menu import ActionQuadrature, SlicedGridQuadrature


@dataclass(frozen=True)
class InvestmentParameters:
    """Economic primitives for :class:`InvestmentEnvironment`."""

    depreciation: float = 0.04
    interest_rate: float = 0.03
    discount_factor: float = 0.96
    initial_capital: float = 10.0

    production: Production = field(default_factory=lambda: CapitalCobbDouglas(0.33))
    adjustment_costs: AdjustmentCosts = field(default_factory=lambda: QuadraticAdjustmentCosts(0.1))
    collateral: CollateralConstraint = field(
        default_factory=lambda: ResaleCollateral(pledgeability=1.0, resale_price=0.95)
    )
    productivity: Productivity = field(default_factory=lambda: PermanentProductivity([1.0]))
    death: DeathProcess = field(default_factory=NoDeath)

    @property
    def effective_discount(self) -> float:
        r"""Survival-adjusted discount factor :math:`\beta(1 - \rho)`."""
        return self.discount_factor * self.death.survival_rate


class InvestmentEnvironment(ScalarShockVFIEnvironment):
    r"""Risk-neutral firm investment problem with state ``(z, k)`` and action ``(k', b')``.

    With linear dividends, :math:`V(z, k, b) = W(z, k) - (1 + R) b`, so debt :math:`b` drops
    out of the state and :meth:`gp_observation` supplies the debt-adjusted flow payoff.
    """

    def __init__(
        self,
        params: InvestmentParameters | None = None,
        *,
        k_grid: np.ndarray | None = None,
        n_debt: int = 20,
        quadrature: ActionQuadrature | None = None,
        seed: int = 42,
    ) -> None:
        params = InvestmentParameters() if params is None else params
        kg = np.linspace(0.01, 20.0, 100) if k_grid is None else k_grid
        self._vfi_quad = SlicedGridQuadrature(n_debt, static=True)
        quad = self._vfi_quad if quadrature is None else quadrature
        self.p = params
        self.production = params.production
        self.adjustment_costs = params.adjustment_costs
        self.collateral = params.collateral
        super().__init__(
            productivity=params.productivity,
            death=params.death,
            x_grid=kg,
            quadrature=quad,
            action_dim=2,
            action_grids=(kg, None),
            seed=seed,
        )

    @property
    def discount(self) -> float:
        return self.p.effective_discount

    @property
    def initial_x(self) -> float:
        return self.p.initial_capital

    @property
    def k_grid(self) -> np.ndarray:
        return self.x_grid

    def collateral_cap(self, kp: Number) -> Number:
        """Return maximum next-period debt supported by capital ``kp``."""
        return self.collateral.max_debt(
            kp=kp, R=self.p.interest_rate, depreciation=self.p.depreciation
        )

    def action_bounds(
        self, dim: int = 0, *, z: Any = 1.0, x: Any, prior: tuple[Any, ...] = ()
    ) -> tuple[np.ndarray, np.ndarray]:
        if dim == 0:
            x_arr = np.asarray(x, dtype=float)
            return np.full_like(x_arr, self.x_grid[0]), np.full_like(x_arr, self.x_grid[-1])
        if dim == 1:
            a0 = np.asarray(prior[0], dtype=float)
            return np.zeros_like(a0), np.asarray(self.collateral_cap(a0), dtype=float)
        raise IndexError(f"InvestmentEnvironment has 2 controls, got dim={dim}")

    def optimal_b_next(self, k_next: Number) -> np.ndarray:
        r"""Return analytic optimal debt :math:`b'^*(k')` given :math:`\beta_{\text{eff}}(1 + R)`."""
        kn = np.asarray(k_next, dtype=float)
        if self.discount * (1.0 + self.p.interest_rate) <= 1.0:
            return np.asarray(self.collateral_cap(kn), dtype=float)
        return np.zeros_like(kn)

    def dividend(
        self, z: Number, k: Number, i: Number, b: Number = 0.0, b_next: Number = 0.0
    ) -> Number:
        r"""Compute cash dividend :math:`z f(k) - i - \psi(i, k) + b' - (1 + R) b`."""
        k_safe = np.maximum(k, 1e-8)
        return (
            self.production(z=z, k=k_safe)
            - i
            - self.adjustment_costs(i=i, k=k_safe)
            + b_next
            - (1.0 + self.p.interest_rate) * b
        )

    def gp_observation(self, z: Number, k: Number, i: Number, b_next: Number) -> Number:
        r"""Compute debt-adjusted flow payoff :math:`z f(k) - i - \psi(i, k) + b'(1 - \beta_{\text{eff}}(1 + R))`."""
        k_safe = np.maximum(k, 1e-8)
        wedge = 1.0 - self.discount * (1.0 + self.p.interest_rate)
        return (
            self.production(z=z, k=k_safe)
            - i
            - self.adjustment_costs(i=i, k=k_safe)
            + b_next * wedge
        )

    def vfi_actions(self, x: float) -> np.ndarray:
        return self._vfi_quad(self, (self.z_grid[0], x))[0]

    def featurize(self, *, state: tuple[float, float], actions: np.ndarray) -> np.ndarray:
        r"""Map ``(z, k)`` and ``(k', b')`` to features ``(z, k, i, b')`` with :math:`i = k' - (1 - \delta) k`."""
        z, k = state
        a = np.atleast_2d(actions)
        n = len(a)
        i = a[:, 0] - (1.0 - self.p.depreciation) * k
        return np.column_stack([np.full(n, z), np.full(n, k), i, a[:, 1]])

    def split_features(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = np.atleast_2d(X)
        z, k, i = X[:, 0], X[:, 1], X[:, 2]
        kp = (1.0 - self.p.depreciation) * k + i
        return z, k, np.column_stack([kp, X[:, 3]])

    def flow(self, *, z: Any, x: Any, actions: np.ndarray) -> np.ndarray:
        a = np.atleast_2d(actions)
        i = a[:, 0] - (1.0 - self.p.depreciation) * np.asarray(x, dtype=float)
        return np.asarray(self.gp_observation(z, x, i, a[:, 1]), dtype=float)

    def next_x(self, *, z: Any, x: Any, actions: np.ndarray) -> np.ndarray:
        return np.maximum(np.atleast_2d(actions)[:, 0], 1e-8)
