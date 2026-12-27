"""Quadrature menus and action-space discretization strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Menu:
    r"""Quadrature over the feasible action set at one state.

    Row :math:`j` represents a cell of the action space with Lebesgue measure
    :math:`\Delta_j` and node action :math:`a_j`. The quadrature approximates
    integrals over the action space.

    .. math::
        \sum_j \Delta_j\, g(a_j) \approx \int_{\text{menu}} g(a)\, \mathrm{d}a.

    Args:
        state: State at which the menu is constructed.
        actions: Feasible action nodes, shape ``(N, action_dim)``.
        measures: Cell quadrature measures :math:`\Delta_j`, shape ``(N,)``.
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
    """Discretize ``env``'s feasible action set at ``state`` into ``N`` quadrature
    nodes and cell measures ``(actions, measures)``.
    """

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
            lo, hi = env.action_bounds(dim, z=z, x=x, prior=prior)
            lo = np.broadcast_to(np.asarray(lo, dtype=float), (len(actions),))
            hi = np.broadcast_to(np.asarray(hi, dtype=float), (len(actions),))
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
    """Fixed Cartesian-product grid quadrature filtered to feasible actions.

    Filters ``env.action_grid(0) x env.action_grid(1)`` against ``env.action_bounds(1, ...)``
    and assigns each surviving cell the uniform rectangular area ``da0 * da1``.
    """

    def __init__(self) -> None:
        self._cache: tuple[Any, ...] | None = None

    def __call__(self, env: Any, state: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
        z, x = state
        g0, g1 = env.action_grid(0), env.action_grid(1)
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


class SlicedGridQuadrature(ActionQuadrature):
    """Grid quadrature fixed on control 0 and linearly sliced along control 1's bounds.

    Crosses ``env.action_grid(0)`` with ``n_slice`` linearly spaced nodes across each
    conditional slice ``env.action_bounds(1, z=z, x=x, prior=(a0,))``. Set ``static=True``
    to cache the resulting mesh when bounds do not depend on ``state``.

    This approach is a hybrid between the :class:`GridQuadrature` and the :class:`MidpointQuadrature`
    in that it fixes one control and slices the other along its feasible bounds.
    """

    def __init__(self, n_slice: int, *, static: bool = False) -> None:
        self.n_slice = n_slice
        self.static = static
        self._cache: tuple[Any, ...] | None = None

    def __call__(self, env: Any, state: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
        z, x = state
        g0 = env.action_grid(0)
        sig = (id(g0), len(g0))
        if self.static and self._cache is not None and self._cache[0] == sig:
            return self._cache[1], self._cache[2]
        n0, n1 = len(g0), self.n_slice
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
