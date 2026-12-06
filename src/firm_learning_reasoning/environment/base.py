"""The interface every environment gives the agents and the driver."""

from abc import ABC, abstractmethod

import numpy as np

from .menu import Menu


class Environment(ABC):
    r"""State ``(z, x)``: a Markov shock ``z`` and one continuous state ``x``. Action ``(k', b')``.

    Attributes:
        p: Parameters; ``p.effective_discount`` is the per-period discount.
        x_grid (np.ndarray): Grid on ``x`` for VFI.
        k_grid (np.ndarray): Grid on :math:`k'` that VFI refines between.
        z_grid (np.ndarray): Shock support.
        P (np.ndarray): Shock transition matrix, ``P[i, j] = Pr(z_j | z_i)``.
        actual_nz (int): ``len(z_grid)``.
        productivity: Shock process; ``productivity.step(z=, rng=)`` draws :math:`z'`.
        rng (np.random.Generator): Default generator for :meth:`step`.
    """

    @abstractmethod
    def initial_state(self, *, z0: float = 1.0) -> tuple[float, float]: ...

    @abstractmethod
    def menu(self, state) -> Menu: ...

    @abstractmethod
    def featurize(self, *, state, actions) -> np.ndarray:
        r"""GP features at ``state`` for each row of ``actions``, shape ``(N, d)``."""

    @abstractmethod
    def split_features(self, X) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r"""Inverse of :meth:`featurize`: ``(z, x, actions)`` with shapes ``(n,)``, ``(n,)``, ``(n, 2)``."""

    def reward(self, *, state, action) -> float:
        r""":meth:`flow` at one ``state = (z, x)`` and one ``action = (k', b')``."""
        z, x = state
        return float(np.ravel(self.flow(z=z, x=x, actions=action))[0])

    def step(self, *, state, action, rng=None) -> tuple[float, float]:
        r"""One period: draw :math:`z'` and move ``x`` to :meth:`next_x`.

        Args:
            state (tuple): ``(z, x)``.
            action (array_like): ``(k', b')``.
            rng (np.random.Generator, optional): For the productivity draw; defaults to the
                environment's own generator.

        Returns:
            tuple: ``state_next = (z', x')``.
        """
        z, x = state
        rng = self.rng if rng is None else rng
        z_next = float(np.ravel(self.productivity.step(z=np.array([z]), rng=rng))[0])
        return (z_next, float(np.ravel(self.next_x(z=z, x=x, actions=action))[0]))

    @abstractmethod
    def gp_target(self, *, state, action, reward) -> float: ...

    @abstractmethod
    def vfi_actions(self, x) -> np.ndarray:
        r"""Feasible actions at ``x`` for VFI, shape ``(N, 2)``."""

    @abstractmethod
    def b_bounds(self, *, x, kp) -> tuple[np.ndarray, np.ndarray]:
        r"""Feasible :math:`b'` interval ``(lo, hi)`` for each :math:`k'`; ``x`` broadcasts against ``kp``."""

    def initial_value(self) -> np.ndarray:
        r"""Starting guess for VFI's ``V``, shape ``(actual_nz, len(x_grid))``."""
        return np.zeros((self.actual_nz, len(self.x_grid)))

    @abstractmethod
    def flow(self, *, z, x, actions) -> np.ndarray:
        r"""Flow payoff of each row of ``actions``; ``z`` and ``x`` broadcast against the rows."""

    @abstractmethod
    def next_x(self, *, z, x, actions) -> np.ndarray:
        r"""Next ``x`` for each row of ``actions``; ``z`` and ``x`` broadcast against the rows."""
