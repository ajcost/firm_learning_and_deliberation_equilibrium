"""Abstract base class for economic decision agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class EconomicAgent(ABC):
    """Environment-agnostic economic decision agent interface."""

    def __init__(self, env: Any, name: str) -> None:
        self.env = env
        self.name = name

    def fit(self, **kwargs: Any) -> EconomicAgent:
        """Fit offline agent state if applicable and return ``self``."""
        return self

    @abstractmethod
    def policy(self, state: Any) -> np.ndarray:
        """Return an action of shape ``(action_dim,)`` at ``state``."""

    def policy_vec(self, *, z: Any, x: Any) -> np.ndarray:
        """Evaluate :meth:`policy` across matched 1D ``(z, x)`` arrays into shape ``(n, action_dim)``."""
        z_arr = np.atleast_1d(np.asarray(z, dtype=float))
        x_arr = np.atleast_1d(np.asarray(x, dtype=float))
        return np.asarray(
            [self.policy((zi, xi)) for zi, xi in zip(z_arr, x_arr)],
            dtype=float,
        )

    def _z_index(self, z: float) -> int:
        return np.argmin(np.abs(self.env.z_grid - z))
