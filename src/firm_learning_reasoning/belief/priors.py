r"""Prior mean callables :math:`m(\mathbf{X})` for initializing :class:`~firm_learning_reasoning.belief.gp.GPBelief`.

Any prior mean maps a feature matrix ``X`` of shape ``(N, d)`` to a 1D array of shape
``(N,)`` and can be passed directly as ``prior_mean_fn`` to
:class:`~firm_learning_reasoning.belief.gp.GPBelief`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


class PriorMean(ABC):
    r"""Define the callable interface for GP prior mean functions :math:`m(\mathbf{X})`."""

    @abstractmethod
    def __call__(self, X: np.ndarray) -> np.ndarray:
        """Evaluate the prior mean at each row of ``X`` (shape ``(N, d)``), returning shape ``(N,)``."""


@dataclass(frozen=True)
class ZeroPrior(PriorMean):
    r"""Return the zero prior mean :math:`m(\mathbf{X}) = \mathbf{0}`."""

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return np.zeros(len(np.atleast_2d(X)))


@dataclass(frozen=True)
class VFIPrior(PriorMean):
    r"""Evaluate a prior mean from a :class:`~firm_learning_reasoning.economic_agents.vfi.VFIAgent`.

    Delegates evaluation to :meth:`~firm_learning_reasoning.economic_agents.vfi.VFIAgent.action_value`,
    yielding the true Bellman action value solved by the VFI agent.

    .. math::
        m(\mathbf{X}) = Q^*(\mathbf{X})
        = r(\mathbf{X}) + \gamma\, \mathbb{E}\big[V(z', x') \mid z\big].

    Args:
        vfi: Solved or initialized :class:`~firm_learning_reasoning.economic_agents.vfi.VFIAgent`
            exposing ``action_value``.
        gamma: Continuation discount :math:`\gamma`; defaults to the environment's discount
            when ``None``.
        prior_z_index: Optional shock-grid index used to condition the continuation
            expectation on a fixed type (miscalibrated type prior). ``None`` uses each
            query row's own shock.
    """

    vfi: Any
    gamma: float | None = None
    prior_z_index: int | None = None

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return np.ravel(
            self.vfi.action_value(X, gamma=self.gamma, prior_z_index=self.prior_z_index)
        )
