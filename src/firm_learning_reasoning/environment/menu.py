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
        return np.sum(self.measures)


class ActionQuadrature(ABC):
    """Strategy mapping ``(env, state)`` to feasible ``(actions, measures)``."""

    @abstractmethod
    def __call__(self, env: Any, state: Any) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(actions, measures)`` of shapes ``(N, action_dim)`` and ``(N,)``."""


class MidpointQuadrature(ActionQuadrature):
    r"""Adaptive cell-center midpoint rule over fibered ``action_bounds`` in any dimension.

    Pass one cell count per control dimension, e.g. ``MidpointQuadrature(n0)`` for 1D or
    ``MidpointQuadrature(n0, n1)`` for 2D. At each dimension ``d``, divides conditional
    bounds ``[lo, hi] = env.action_bounds(d, z=z, x=x, prior=...)`` into ``cells[d]``
    equal cells, places nodes at cell centers, and multiplies each cell measure by
    :math:`\mathrm{d}a_d = (\text{hi} - \text{lo}) / n_d`.
    """

    def __init__(self, *cells: int) -> None:
        self.cells = cells

    def __repr__(self) -> str:
        return f"MidpointQuadrature({', '.join(map(str, self.cells))})"

    def __call__(self, env: Any, state: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
        z, x = state
        actions = np.empty((1, 0), dtype=float)
        measures = np.ones(1, dtype=float)
        fallback_first = 0.0
        for dim, n in enumerate(self.cells):
            prior = tuple(actions[:, d] for d in range(dim))
            lo_raw, hi_raw = env.action_bounds(dim, z=z, x=x, prior=prior)
            lo = np.broadcast_to(np.asarray(lo_raw, dtype=float), (len(actions),))
            hi = np.broadcast_to(np.asarray(hi_raw, dtype=float), (len(actions),))
            if dim == 0:
                fallback_first = lo[0]
            keep = hi > lo
            if not np.any(keep):
                fallback = np.zeros((1, len(self.cells)), dtype=float)
                fallback[0, 0] = fallback_first
                return fallback, np.array([1.0])
            actions, measures, lo, hi = actions[keep], measures[keep], lo[keep], hi[keep]
            da = (hi - lo) / n
            nodes = (lo[:, None] + da[:, None] * (np.arange(n) + 0.5)).ravel()
            actions = np.column_stack([np.repeat(actions, n, axis=0), nodes])
            measures = np.repeat(measures * da, n)
        return actions, measures


class GridQuadrature(ActionQuadrature):
    """Fixed discrete grid quadrature built on an environment's ``action_grid`` s.

    When ``n_secondary`` is ``None``, filters the Cartesian product
    ``env.action_grid(0) x env.action_grid(1)`` to feasible rows with uniform cell area.
    When ``n_secondary`` is set, crosses ``env.action_grid(0)`` with ``n_secondary`` nodes
    linearly spanning ``env.action_bounds(1, ...)``.
    """

    def __init__(self, n_secondary: int | None = None, *, static: bool = False) -> None:
        self.n_secondary = n_secondary
        self.static = static
        self._cache: tuple[Any, ...] | None = None

    def __call__(self, env: Any, state: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
        z, x = state
        g0 = env.action_grid(0)
        if self.n_secondary is not None:
            sig = (id(g0), len(g0))
            if self.static and self._cache is not None and self._cache[0] == sig:
                return self._cache[1], self._cache[2]
            n0, n1 = len(g0), self.n_secondary
            a0 = np.repeat(g0, n1)
            lo, hi = env.action_bounds(1, z=z, x=x, prior=(a0,))
            lo = np.broadcast_to(np.asarray(lo, dtype=float), a0.shape)
            hi = np.broadcast_to(np.asarray(hi, dtype=float), a0.shape)
            actions = np.column_stack([a0, lo + np.tile(np.linspace(0.0, 1.0, n1), n0) * (hi - lo)])
            da0 = (g0[-1] - g0[0]) / max(n0 - 1, 1)
            measures = da0 * np.maximum(hi - lo, 0.0) / max(n1 - 1, 1)
            if self.static:
                self._cache = (sig, actions, measures)
            return actions, measures

        g1 = env.action_grid(1)
        sig = (id(g0), id(g1), len(g0), len(g1))
        if self._cache is None or self._cache[0] != sig:
            A0, A1 = np.meshgrid(g0, g1)
            da0 = (g0[-1] - g0[0]) / max(len(g0) - 1, 1)
            da1 = (g1[-1] - g1[0]) / max(len(g1) - 1, 1)
            self._cache = (sig, A0.ravel(), A1.ravel(), da0 * da1)
        _, a0, a1, area = self._cache
        lo, hi = env.action_bounds(1, z=z, x=x, prior=(a0,))
        m = (a1 >= lo) & (a1 <= np.asarray(hi, dtype=float) + 1e-10)
        if not np.any(m):
            return np.array([[g0[0], 0.0]]), np.array([area])
        a0_m = a0[m]
        return np.column_stack([a0_m, a1[m]]), np.full(len(a0_m), area)
