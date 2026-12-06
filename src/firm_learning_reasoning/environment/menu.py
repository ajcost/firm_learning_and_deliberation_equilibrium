from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Menu:
    r"""A quadrature rule over the feasible action set at one state.

    Immutable (to allow safe sharing and caching) object of action menu at a given state.

    Row :math:`j` is a cell of the continuous action space, of Lebesgue
    measure :math:`\Delta_j`, action :math:`a_j` sits at the midpoint.

    .. math::
        \sum_j \Delta_j\, g(a_j) \approx \int g(a)\, \mathrm{d}a \approx \int_{\text{menu}} g(a)\, \mathrm{d}a

    and :math:`L = \sum_j \Delta_j` is the Lebesgue measure of the menu region.
    These are the weights the planner takes as its ``areas``.

    Args:
        state (tuple): The ``(z, wealth)`` state reference for menu construction.
        actions (np.ndarray): Cell midpoints, shape ``(N, 2)``; rows ``(k', b')``.
        measures (np.ndarray): Cell measures :math:`\Delta_j`, shape ``(N,)``.
        points (np.ndarray): Menu features, shape ``(N, d)``; rows ``(z, wealth, k', b')``.
            Featurized representation of the menu (i.e., flattened state and action).
    """

    state: tuple[float, float]
    actions: np.ndarray
    measures: np.ndarray
    points: np.ndarray

    def __len__(self) -> int:
        return len(self.actions)

    @property
    def measure(self) -> float:
        r"""Total measure :math:`L = \sum_j \Delta_j` of the menu region."""
        return float(np.sum(self.measures))
