"""Consumption-savings environment: wealth ``w``, shock ``z``, consumption action ``c``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .base import ScalarShockVFIEnvironment
from .elements import (
    CRRA,
    BorrowingConstraint,
    DeathProcess,
    NoBorrowing,
    NoDeath,
    Number,
    PermanentProductivity,
    Productivity,
    PureReturn,
    Utility,
    WealthTransition,
)
from .menu import ActionQuadrature, MidpointQuadrature


@dataclass(frozen=True)
class ConsumptionSavingsParameters:
    """Economic primitives for :class:`ConsumptionSavingsEnvironment`."""

    interest_rate: float = 0.03
    discount_factor: float = 0.96
    initial_wealth: float = 5.0
    consumption_floor: float = 1e-4

    utility: Utility = field(default_factory=lambda: CRRA(1.0))
    productivity: Productivity = field(default_factory=lambda: PermanentProductivity([1.0]))
    death: DeathProcess = field(default_factory=NoDeath)
    wealth_transition: WealthTransition = field(default_factory=PureReturn)
    borrowing_constraint: BorrowingConstraint = field(default_factory=NoBorrowing)

    @property
    def effective_discount(self) -> float:
        r"""Survival-adjusted discount factor :math:`\beta(1 - \rho)`."""
        return self.discount_factor * self.death.survival_rate


class ConsumptionSavingsEnvironment(ScalarShockVFIEnvironment):
    r"""Consumption-savings problem with state ``(z, w)`` and 1D action ``(c,)``.

    Defaults to :class:`PureReturn` (:math:`w' = (w - c)(1 + R)`), :class:`CRRA`, and
    :class:`NoBorrowing` (:math:`c \le w`). Swap ``wealth_transition``,
    ``borrowing_constraint``, ``utility``, ``productivity``, or ``death`` on
    :class:`ConsumptionSavingsParameters` to configure income shocks, return shocks,
    or borrowing limits.
    """

    def __init__(
        self,
        params: ConsumptionSavingsParameters | None = None,
        *,
        wealth_grid: np.ndarray | None = None,
        n_consumption: int = 100,
        quadrature: ActionQuadrature | None = None,
        seed: int = 42,
    ) -> None:
        params = ConsumptionSavingsParameters() if params is None else params
        w_grid = np.linspace(0.0, 20.0, 100) if wealth_grid is None else wealth_grid
        quad = MidpointQuadrature(n_consumption) if quadrature is None else quadrature
        self.p = params
        self.n_consumption = n_consumption
        self.utility = params.utility
        self.wealth_transition = params.wealth_transition
        self.borrowing_constraint = params.borrowing_constraint
        super().__init__(
            productivity=params.productivity,
            death=params.death,
            x_grid=w_grid,
            quadrature=quad,
            action_dim=1,
            seed=seed,
        )

    @property
    def discount(self) -> float:
        return self.p.effective_discount

    @property
    def initial_x(self) -> float:
        return self.p.initial_wealth

    @property
    def wealth_grid(self) -> np.ndarray:
        return self.x_grid

    def action_bounds(
        self, dim: int = 0, *, z: Any = 1.0, x: Any, prior: tuple[Any, ...] = ()
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return feasible consumption bounds ``(lo, hi)`` at wealth ``x``."""
        if dim != 0:
            raise IndexError(f"ConsumptionSavingsEnvironment has 1 control, got dim={dim}")
        x_arr = np.asarray(x, dtype=float)
        lo = np.full_like(x_arr, self.p.consumption_floor)
        c_max = np.asarray(
            self.borrowing_constraint.max_consumption(w=x_arr, R=self.p.interest_rate, z=z),
            dtype=float,
        )
        return lo, np.maximum(lo, c_max)

    def vfi_actions(self, x: float) -> np.ndarray:
        lo, hi = self.action_bounds(x=x)
        return np.linspace(lo, hi, self.n_consumption)[:, None]

    def initial_value(self) -> np.ndarray:
        u = self.utility(np.maximum(self.x_grid, self.p.consumption_floor))
        return np.tile(u, (self.nz, 1))

    def flow(self, *, z: Any, x: Any, actions: np.ndarray) -> np.ndarray:
        c = np.atleast_2d(actions)[:, 0]
        return np.asarray(self.utility(np.maximum(c, self.p.consumption_floor)), dtype=float)

    def next_x(self, *, z: Any, x: Any, actions: np.ndarray) -> np.ndarray:
        c = np.atleast_2d(actions)[:, 0]
        return np.asarray(
            self.wealth_transition(z=z, w=x, c=c, R=self.p.interest_rate),
            dtype=float,
        )

    def closed_form_consumption(self, w: Number) -> np.ndarray:
        r"""Return analytic optimal consumption for :class:`PureReturn`, :class:`CRRA`, and :class:`NoBorrowing`.

        .. math::
            c^*(w) = (1 - \phi)\, w, \qquad \phi = \beta^{1/\gamma} (1 + R)^{1/\gamma - 1}.
        """
        if not (
            isinstance(self.wealth_transition, PureReturn)
            and isinstance(self.borrowing_constraint, NoBorrowing)
            and isinstance(self.utility, CRRA)
        ):
            raise ValueError("Closed form requires PureReturn, NoBorrowing, and CRRA utility")
        gamma = self.utility.gamma
        phi = self.discount ** (1.0 / gamma) * (1.0 + self.p.interest_rate) ** (1.0 / gamma - 1.0)
        if phi >= 1.0:
            raise ValueError(f"Transversality violated: phi = {phi:.6g} >= 1")
        return (1.0 - phi) * np.asarray(w, dtype=float)
