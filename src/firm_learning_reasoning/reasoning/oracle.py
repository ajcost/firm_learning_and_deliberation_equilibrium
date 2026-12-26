from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Oracle(Protocol):
    r"""Answers query or weighted contrast about :math:`Q` on a menu."""

    def query(self, X, W, noise, rng) -> float | np.ndarray:
        r"""Return :math:`\mathbf{W} Q^*(X) + \boldsymbol{\eta}`, :math:`\eta_i \sim N(0, \text{noise}_i)`.

        Args:
            X (np.ndarray): Menu features, shape ``(N, d)``.
            W (np.ndarray): Query or contrast weights, shape ``(m, N)``, or one :math:`\mathbf{w}`, shape ``(N,)``.
            noise (float or np.ndarray): Variances :math:`\sigma_i^2`, shape ``(m,)`` or scalar.
            rng (np.random.Generator): Random number generator for reproducible answer noise draws.

        Returns:
            float or np.ndarray: The realised answers, shape ``(m,)``. A float if ``W`` is one vector.
        """
        ...


class VFIOracle:
    def __init__(self, vfi_agent, env, *, gamma=None):
        self.vfi_agent = vfi_agent
        self.env = env
        self.gamma = env.discount if gamma is None else gamma

    def q(self, X) -> np.ndarray:
        r"""True action values at the menu features ``X``, shape ``(N,)``."""
        return np.ravel(self.vfi_agent.action_value(X, gamma=self.gamma))

    def query(self, X, W, noise, rng) -> float | np.ndarray:
        r"""Project the true :math:`Q^*` on each row of ``W`` and add answer noise.

        Args:
            X (np.ndarray): Menu features, shape ``(N, d)``.
            W (np.ndarray): Contrast weights, shape ``(m, N)``, or one :math:`\mathbf{w}`, shape ``(N,)``.
            noise (float or np.ndarray): Answer variances :math:`\sigma_i^2`, shape ``(m,)`` or
                scalar. No noise ``0`` means exact answers.
            rng (np.random.Generator): Random number generator for reproducible noise draws.

        Returns:
            float or np.ndarray: :math:`\mathbf{W} Q^*(X) + \boldsymbol{\eta}`, shape ``(m,)``. A float
            if ``W`` is one vector.
        """
        single = np.ndim(W) == 1
        W = np.atleast_2d(W)
        noise = np.broadcast_to(np.asarray(noise, float), (W.shape[0],))
        r = W @ self.q(X) + rng.normal(0.0, np.sqrt(noise))
        return r[0].item() if single else r
