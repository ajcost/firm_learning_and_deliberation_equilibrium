"""Firm's investment problem: capital k, productivity z, action (k', b')."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .base import Environment
from .elements import (
    AdjustmentCosts,
    CapitalCobbDouglas,
    PermanentProductivity,
    Production,
    Productivity,
    QuadraticAdjustmentCosts,
)
from .menu import Menu


@dataclass
class InvestmentParameters:
    depreciation: float = 0.04  # depreciation rate
    interest_rate: float = 0.03  # interest rate
    discount_factor: float = 0.96  # discount factor (set independently of R)

    # Frictions
    resale_price: float = 0.95  # resale price of capital (partial irreversibility)

    # Financing
    pledgeability: float = 1.0  # credit state: fraction of collateral pledgeable (b' <= pledgeability * resale_price * k)

    # Grids
    n_capital: int = 100
    n_debt: int = 20
    capital_min: float = 0.01
    capital_max: float = 20.0
    initial_capital: float = 10.0

    production: Production = field(default_factory=lambda: CapitalCobbDouglas(0.33))
    adjustment_costs: AdjustmentCosts = field(default_factory=lambda: QuadraticAdjustmentCosts(0.1))
    productivity: Productivity = field(default_factory=lambda: PermanentProductivity([1.0]))

    @property
    def effective_discount(self) -> float:
        return self.discount_factor


class InvestmentEnvironment(Environment):
    r"""Environment for the firm's investment problem. ``x`` is capital :math:`k`.

    Debt is not a state. With a linear payoff, :math:`V(z, k, b) = W(z, k) - (1+R) b`, so the
    reward is :meth:`gp_observation`. :math:`b' \in [0, \zeta\theta_K k']` is an action that the
    agent must choose and learn; :meth:`optimal_b_next` is its known optimum.

    Partial irreversibility is an adjustment cost: pass
    ``SumAdjustmentCosts(QuadraticAdjustmentCosts(kappa), PartialIrreversibility(theta))``.
    """

    def __init__(self, params: InvestmentParameters, *, seed: int = 42):
        self.p = params
        self.production = params.production
        self.adjustment_costs = params.adjustment_costs
        self.productivity = params.productivity
        self.rng = np.random.default_rng(seed)
        self.setup_grids()

    def setup_grids(self):
        self.z_grid, self.P = self.productivity.grid()
        self.actual_nz = len(self.z_grid)
        self.k_grid = np.linspace(self.p.capital_min, self.p.capital_max, self.p.n_capital)
        s = np.linspace(0.0, 1.0, self.p.n_debt)
        kp = np.repeat(self.k_grid, self.p.n_debt)
        cap = self.collateral_cap(kp)
        self._actions = np.column_stack([kp, np.tile(s, self.p.n_capital) * cap])
        dk = (self.k_grid[-1] - self.k_grid[0]) / max(self.p.n_capital - 1, 1)
        self._measures = dk * cap / max(self.p.n_debt - 1, 1)

    def collateral_cap(self, kp):
        return self.p.pledgeability * self.p.resale_price * np.asarray(kp, float)

    @property
    def x_grid(self) -> np.ndarray:
        return self.k_grid

    def optimal_b_next(self, k_next):
        """Optimal next-period debt given k_next.

        With linear utility, the net PV of a unit of debt is (1 - beta*(1+R)):
        - beta*(1+R) <= 1: borrow at collateral constraint
        - beta*(1+R) >  1: don't borrow
        """
        k_next = np.asarray(k_next, float)
        if self.p.discount_factor * (1.0 + self.p.interest_rate) <= 1.0:
            return self.p.pledgeability * self.p.resale_price * k_next
        return np.zeros_like(k_next)

    def dividend(self, z, k, i, b=0.0, b_next=0.0):
        """d = f(z,k) - i - psi(i,k) + b_{t+1} - (1+R)*b_t"""
        k_safe = np.maximum(k, 1e-8)
        adj_cost = self.adjustment_costs(i=i, k=k_safe)
        return (
            self.production(z=z, k=k_safe) - i - adj_cost + b_next - (1 + self.p.interest_rate) * b
        )

    # TODO: Double check this
    def gp_observation(self, z, k, i, b_next):
        """Dividend corrected for debt terms for GP updates.

        The GP learns Q(z,k,b,i) = GP(z,k,i) - (1+R)*b.
        The correct GP observation target is::

            d + (1+R)*b - beta*(1+R)*b_next = f(z,k) - i - psi(i,k) + b_next*(1 - beta*(1+R))
        """
        k_safe = np.maximum(k, 1e-8)
        adj_cost = self.adjustment_costs(i=i, k=k_safe)
        correction = b_next * (1.0 - self.p.discount_factor * (1.0 + self.p.interest_rate))
        return self.production(z=z, k=k_safe) - i - adj_cost + correction

    def initial_state(self, *, z0: float = 1.0):
        return (float(z0), float(self.p.initial_capital))

    def vfi_actions(self, x):
        return self._actions

    def b_bounds(self, *, x, kp):
        kp = np.asarray(kp, float)
        return np.zeros_like(kp), self.collateral_cap(kp)

    def menu(self, state) -> Menu:
        r"""Every :math:`k'` on ``k_grid`` crossed with ``n_debt`` values of :math:`b'` in :math:`[0, \zeta\theta_K k']`.

        Row ``(k', b')`` has measure :math:`\mathrm{d}k\, \mathrm{d}b(k')`, with
        :math:`\mathrm{d}b(k') = \zeta\theta_K k' / (n_debt - 1)`.

        Args:
            state (tuple): ``(z, k)``.

        Returns:
            Menu: Actions ``(N, 2)``, measures ``(N,)``, and features ``(N, 4)``.
        """
        z, k = state
        return Menu(
            state=(float(z), float(k)),
            actions=self._actions,
            measures=self._measures,
            points=self.featurize(state=state, actions=self._actions),
        )

    def featurize(self, *, state, actions) -> np.ndarray:
        r"""Features ``(z, k, i, b')`` with :math:`i = k' - (1-\delta) k`."""
        z, k = state
        actions = np.atleast_2d(actions)
        n = len(actions)
        i = actions[:, 0] - (1.0 - self.p.depreciation) * k
        return np.column_stack([np.full(n, z), np.full(n, k), i, actions[:, 1]])

    def split_features(self, X):
        X = np.atleast_2d(X)
        z, k, i = X[:, 0], X[:, 1], X[:, 2]
        kp = (1.0 - self.p.depreciation) * k + i
        return z, k, np.column_stack([kp, X[:, 3]])

    def flow(self, *, z, x, actions):
        actions = np.atleast_2d(actions)
        i = actions[:, 0] - (1.0 - self.p.depreciation) * np.asarray(x, float)
        return self.gp_observation(z, x, i, actions[:, 1])

    def next_x(self, *, z, x, actions):
        return np.maximum(np.atleast_2d(actions)[:, 0], 1e-8)

    def gp_target(self, *, state, action, reward) -> float:
        return reward
