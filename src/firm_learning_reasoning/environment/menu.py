"""Quadrature menus and action-space discretization strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Menu:
    r"""Quadrature rule over the feasible action set at one state.

    Row :math:`j` represents a cell of the action space with Lebesgue measure
    :math:`\Delta_j` and node action :math:`a_j`, approximating

    .. math::
        \sum_j \Delta_j\, g(a_j) \approx \int_{\text{menu}} g(a)\, \mathrm{d}a.

    Args:
        state: State at which the menu is constructed.
        actions: Feasible action nodes, shape ``(N, action_dim)``.
        measures: Cell quadrature weights :math:`\Delta_j`, shape ``(N,)``.
        points: Featurized ``(state, action)`` rows, shape ``(N, feature_dim)``.
    """

    state: Any
    actions: np.ndarray
    measures: np.ndarray
    points: np.ndarray

    def __len__(self) -> int:
        return len(self.actions)

    @property
    def measure(self) -> float:
        r"""Return total Lebesgue measure :math:`L = \sum_j \Delta_j`."""
        return float(np.sum(self.measures))


class ActionQuadrature(ABC):
    """Strategy mapping ``(env, state)`` to feasible ``(actions, measures)``."""

    @abstractmethod
    def __call__(self, env: Any, state: Any) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(actions, measures)`` of shapes ``(N, action_dim)`` and ``(N,)``."""


class MidpointQuadrature(ActionQuadrature):
    """Adaptive cell-center midpoint rule over feasible bounds in 1D or 2D.

    Pass one cell count ``MidpointQuadrature(n)`` for 1-control environments or two
    counts ``MidpointQuadrature(n0, n1)`` for 2-control environments.
    """

    def __init__(self, *cells: int) -> None:
        self.cells = tuple(int(c) for c in cells)

    def __repr__(self) -> str:
        return f"MidpointQuadrature({', '.join(map(str, self.cells))})"

    def _one_dim(self, env: Any, z: float, x: float) -> tuple[np.ndarray, np.ndarray]:
        """Compute 1D midpoint quadrature over feasible action bounds.

        Divides ``[lo, hi]`` from ``env.action_bounds`` into ``n`` equal cells, places
        one node at each cell center, and assigns each cell measure ``da = (hi - lo) / n``.
        Falls back to a single cell ``([[lo]], [1.0])`` when ``hi <= lo``.

        Args:
            env: Environment exposing ``action_bounds(z=, x=)``.
            z: Exogenous shock state.
            x: Continuous state.

        Returns:
            ``(action_midpoints, measures)`` of shapes ``(N, 1)`` and ``(N,)``.
        """
        lo, hi = (float(v) for v in env.action_bounds(z=z, x=x))
        if hi <= lo:
            return np.array([[lo]]), np.array([1.0])
        n = self.cells[0]
        da = (hi - lo) / n
        action_midpoints = (lo + da * (np.arange(n) + 0.5))[:, None]
        measures = np.full(n, da)
        return action_midpoints, measures

    def _two_dim(self, env: Any, z: float, x: float) -> tuple[np.ndarray, np.ndarray]:
        r"""Compute 2D sliced midpoint quadrature over feasible action bounds.

        Partitions the primary span ``[lo0, hi0]`` into ``n0`` slices of width
        ``da0 = (hi0 - lo0) / n0``, the interval width. Centers of each slice are the points ``g0``.
        Evaluates conditional secondary bounds ``[lo1(a0), hi1(a0)]`` at every slice center ``g0``
        using ``env.slice_action_bounds``.

        Drops infeasible slices where ``hi1 <= lo1``, and divides each surviving slice into
        ``n1`` sub-cells of height ``da1(a0) = (hi1 - lo1) / n1``. Places nodes at each
        cell center with area measure :math:`\Delta_{ij} = \mathrm{d}a_0\, \mathrm{d}a_1(a_{0,i})`.
        Falls back to ``([[lo0, 0.0]], [1.0])``, a single-cell degenerate quadrature,
        when ``hi0 <= lo0`` or no slice is feasible.

        Args:
            env: Environment exposing ``primary_action_bounds`` and ``slice_action_bounds``.
            z: Exogenous shock state.
            x: Continuous state.

        Returns:
            ``(action_midpoints, measures)`` of shapes ``(N, 2)`` and ``(N,)``.
        """
        n0, n1 = self.cells
        lo0, hi0 = (float(v) for v in env.primary_action_bounds(z=z, x=x))
        da0 = (hi0 - lo0) / n0
        g0 = lo0 + da0 * (np.arange(n0) + 0.5)
        lo1, hi1 = env.slice_action_bounds(z=z, x=x, a0=g0, a0_hi=hi0)
        lo1 = np.broadcast_to(np.asarray(lo1, dtype=float), g0.shape)
        hi1 = np.broadcast_to(np.asarray(hi1, dtype=float), g0.shape)
        keep = hi1 > lo1
        if hi0 <= lo0 or not np.any(keep):
            return np.array([[lo0, 0.0]]), np.array([1.0])
        g0, lo1, hi1 = g0[keep], lo1[keep], hi1[keep]
        da1 = (hi1 - lo1) / n1
        a0 = np.repeat(g0, n1)
        a1 = (lo1[:, None] + da1[:, None] * (np.arange(n1) + 0.5)).ravel()
        action_midpoints = np.column_stack([a0, a1])
        measures = np.repeat(da0 * da1, n1)
        return action_midpoints, measures

    def __call__(self, env: Any, state: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
        z, x = float(state[0]), float(state[1])
        return self._one_dim(env, z, x) if len(self.cells) == 1 else self._two_dim(env, z, x)


class GridQuadrature(ActionQuadrature):
    """Fixed discrete grid quadrature built on an environment's action grids.

    When ``n_secondary`` is ``None``, filters the Cartesian product
    ``primary_action_grid x secondary_action_grid`` to feasible rows with uniform cell
    area. When ``n_secondary`` is set, crosses ``primary_action_grid`` with ``n_secondary``
    nodes linearly spanning ``secondary_action_bounds``.
    """

    def __init__(self, n_secondary: int | None = None, *, static: bool = False) -> None:
        if n_secondary is not None and n_secondary < 1:
            raise ValueError(f"n_secondary must be >= 1, got {n_secondary}")
        self.n_secondary = None if n_secondary is None else int(n_secondary)
        self.static = bool(static)
        self._cache: tuple[Any, ...] | None = None

    def __call__(self, env: Any, state: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
        z, x = float(state[0]), float(state[1])
        g0 = env.primary_action_grid
        if self.n_secondary is not None:
            sig = (id(g0), len(g0))
            if self.static and self._cache is not None and self._cache[0] == sig:
                return self._cache[1], self._cache[2]
            n0, n1 = len(g0), self.n_secondary
            a0 = np.repeat(g0, n1)
            lo, hi = env.secondary_action_bounds(z=z, x=x, a0=a0)
            lo = np.broadcast_to(np.asarray(lo, dtype=float), a0.shape)
            hi = np.broadcast_to(np.asarray(hi, dtype=float), a0.shape)
            actions = np.column_stack([a0, lo + np.tile(np.linspace(0.0, 1.0, n1), n0) * (hi - lo)])
            da0 = (g0[-1] - g0[0]) / max(n0 - 1, 1)
            measures = da0 * np.maximum(hi - lo, 0.0) / max(n1 - 1, 1)
            if self.static:
                self._cache = (sig, actions, measures)
            return actions, measures

        g1 = env.secondary_action_grid
        sig = (id(g0), id(g1), len(g0), len(g1))
        if self._cache is None or self._cache[0] != sig:
            A0, A1 = np.meshgrid(g0, g1)
            da0 = (g0[-1] - g0[0]) / max(len(g0) - 1, 1)
            da1 = (g1[-1] - g1[0]) / max(len(g1) - 1, 1)
            self._cache = (sig, A0.ravel(), A1.ravel(), float(da0 * da1))
        _, a0, a1, area = self._cache
        lo, hi = env.secondary_action_bounds(z=z, x=x, a0=a0)
        m = (a1 >= lo) & (a1 <= np.asarray(hi, dtype=float) + 1e-10)
        if not np.any(m):
            return np.array([[g0[0], 0.0]]), np.array([area])
        return np.column_stack([a0[m], a1[m]]), np.full(int(np.sum(m)), area)
