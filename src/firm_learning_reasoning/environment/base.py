"""Provides environment interface for economic decision problems."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from .elements import DeathProcess, NoDeath, Productivity
from .menu import ActionQuadrature, Menu


class Environment(ABC):
    """Economic Markov decision process."""

    @property
    @abstractmethod
    def discount(self) -> float:
        r"""Effective per-period discount factor :math:`\beta \in [0, 1)`."""

    @property
    @abstractmethod
    def action_dim(self) -> int:
        """Dimension of the action space."""

    @property
    @abstractmethod
    def feature_dim(self) -> int:
        """Dimension of feature matrices returned by :meth:`featurize`."""

    @abstractmethod
    def initial_state(self, *, rng: np.random.Generator | None = None) -> Any:
        """Return an initial state for an episode; pass ``rng`` for reproducible draws."""

    @abstractmethod
    def action_quadrature(self, state: Any) -> tuple[np.ndarray, np.ndarray]:
        """Return feasible ``(actions, measures)`` of shapes ``(N, action_dim)`` and ``(N,)``."""

    def menu(self, state: Any) -> Menu:
        """Return the feasible action :class:`Menu` at ``state``."""
        actions, measures = self.action_quadrature(state)
        return Menu(
            state=state,
            actions=actions,
            measures=measures,
            points=self.featurize(state=state, actions=actions),
        )

    @abstractmethod
    def featurize(self, *, state: Any, actions: np.ndarray) -> np.ndarray:
        """Map ``state`` and ``actions`` to feature rows of shape ``(N, feature_dim)``."""

    @abstractmethod
    def reward(self, *, state: Any, action: np.ndarray) -> float:
        r"""Return realized flow payoff :math:`r(s, a)`."""

    @abstractmethod
    def step(
        self, *, state: Any, action: np.ndarray, rng: np.random.Generator | None = None
    ) -> Any:
        """Advance the environment one period and return the next state.

        Pass ``rng`` for reproducible transitions; defaults to the environment's seeded generator.
        """

    def gp_target(self, *, state: Any, action: np.ndarray, reward: float) -> float:
        """Return the TD observation target passed to the GP; defaults to ``reward``."""
        return reward


class ScalarShockVFIEnvironment(Environment):
    """Environment with discrete Markov shock ``z``, scalar continuous state ``x``, and VFI hooks."""

    def __init__(
        self,
        *,
        productivity: Productivity,
        x_grid: np.ndarray,
        quadrature: ActionQuadrature,
        action_dim: int = 1,
        action_grids: tuple[np.ndarray | None, ...] = (),
        death: DeathProcess | None = None,
        seed: int = 42,
    ) -> None:
        self.productivity = productivity
        self.death = NoDeath() if death is None else death
        self.z_grid, self.P = productivity.grid()
        self.x_grid = np.asarray(x_grid, dtype=float)
        self.quadrature = quadrature
        self._action_dim = action_dim
        self._action_grids = tuple(
            None if g is None else np.asarray(g, dtype=float) for g in action_grids
        )
        self.rng = np.random.default_rng(seed)

    @property
    def action_dim(self) -> int:
        return self._action_dim

    @property
    def nz(self) -> int:
        return len(self.z_grid)

    @property
    def feature_dim(self) -> int:
        return 2 + self.action_dim

    @property
    @abstractmethod
    def initial_x(self) -> float: ...

    def action_grid(self, dim: int = 0, *, x: Any = None) -> np.ndarray | None:
        """Return discrete grid for control ``dim`` (optionally shifted by ``x``), or ``None``."""
        return self._action_grids[dim] if dim < len(self._action_grids) else None

    def action_bounds(
        self,
        dim: int = 0,
        *,
        z: Any = 1.0,
        x: Any,
        prior: tuple[Any, ...] = (),
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return feasible ``(lo, hi)`` bounds for control ``dim`` given ``(z, x)`` and ``prior`` controls."""
        raise NotImplementedError(f"{type(self).__name__} does not define action_bounds")

    def initial_state(
        self,
        *,
        z0: float | None = None,
        x0: float | None = None,
        rng: np.random.Generator | None = None,
    ) -> tuple[float, float]:
        """Return ``(z0, x0)``, drawing ``z0`` from ``productivity`` when ``None``."""
        rng = self.rng if rng is None else rng
        z = self.productivity.initial(n=1, rng=rng).item() if z0 is None else z0
        return (z, self.initial_x if x0 is None else x0)

    def action_quadrature(self, state: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
        return self.quadrature(self, state)

    def featurize(self, *, state: tuple[float, float], actions: np.ndarray) -> np.ndarray:
        z, x = state
        a = np.atleast_2d(actions)
        return np.column_stack([np.full(len(a), z), np.full(len(a), x), a])

    def split_features(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Invert :meth:`featurize` into ``(z, x, actions)``."""
        X = np.atleast_2d(X)
        return X[:, 0], X[:, 1], X[:, 2:]

    def reward(self, *, state: tuple[float, float], action: np.ndarray) -> float:
        z, x = state
        return np.asarray(self.flow(z=z, x=x, actions=action)).item()

    def step(
        self,
        *,
        state: tuple[float, float],
        action: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> tuple[float, float]:
        z, x = state
        rng = self.rng if rng is None else rng
        z_next = np.asarray(self.productivity.step(z=np.array([z]), rng=rng)).item()
        x_next = np.asarray(self.next_x(z=z, x=x, actions=action)).item()
        return (z_next, x_next)

    @abstractmethod
    def vfi_actions(self, x: float) -> np.ndarray:
        """Return feasible discrete actions at ``x`` for VFI, shape ``(N, action_dim)``."""

    def initial_value(self) -> np.ndarray:
        return np.zeros((self.nz, len(self.x_grid)))

    @abstractmethod
    def flow(self, *, z: Any, x: Any, actions: np.ndarray) -> np.ndarray: ...

    @abstractmethod
    def next_x(self, *, z: Any, x: Any, actions: np.ndarray) -> np.ndarray: ...
