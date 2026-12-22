"""Environment-agnostic prior mean callables for GPBelief initialization."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


class PriorMean(ABC):
    """Callable mapping feature matrices ``X`` of shape ``(N, d)`` to prior means ``(N,)``."""

    @abstractmethod
    def __call__(self, X: np.ndarray) -> np.ndarray:
        """Return prior mean values for each row of ``X``, shape ``(N,)``."""


@dataclass(frozen=True)
class ZeroPrior(PriorMean):
    """Identically zero prior mean :math:`m(X) = 0` for any feature dimension."""

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return np.zeros(len(np.atleast_2d(X)))


@dataclass(frozen=True)
class VFIPrior(PriorMean):
    """Prior mean backed by ``vfi.action_value(X, gamma=..., prior_z_index=...)``."""

    vfi: Any
    gamma: float | None = None
    prior_z_index: int | None = None

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return np.ravel(
            self.vfi.action_value(X, gamma=self.gamma, prior_z_index=self.prior_z_index)
        )


def make_vfi_prior(
    vfi: Any,
    *,
    gamma: float | None = None,
    prior_z_index: int | None = None,
) -> VFIPrior:
    """Return a :class:`VFIPrior` wrapping ``vfi.action_value``."""
    return VFIPrior(vfi=vfi, gamma=gamma, prior_z_index=prior_z_index)
