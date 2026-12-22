r"""Gaussian-Process over an action-value function Q.

This module implements a Gaussian-Process belief over an action-value function :math:`Q`.
It provides all necessary functionality to maintain and update this belief as new observations
are made.

We assume :math:`Q(\mathbf{X})` follows a Gaussian process with mean function :math:`m(\mathbf{X})` and
covariance function :math:`K(\mathbf{X}, \mathbf{X}')`. Equivalently, the decision maker has a prior
belief over :math:`Q` characterized by these functions. :math:`Q(\mathbf{X}) \sim \mathcal{N}(m(\mathbf{X}), K(\mathbf{X}, \mathbf{X}))`

By assumption, for any finite collection of points :math:`\mathbf{x}_1, \dots, \mathbf{x}_n`, the corresponding
function values :math:`Q(\mathbf{x}_1), \dots, Q(\mathbf{x}_n)` are jointly Gaussian.
The GP posterior given a set of observations :math:`\mathbf{r}` can be computed:

.. math::
    Q(\mathbf{X}_*) \mid \mathbf{r} \sim \mathcal{N}(\bar{m}(\mathbf{X}_*), \bar{K}(\mathbf{X}_*, \mathbf{X}_*))

where

.. math::
    \bar{m}(\mathbf{X}_*) &= m(\mathbf{X}_*) + K(\mathbf{X}_*, \mathbf{X}) [K(\mathbf{X}, \mathbf{X}) + \sigma_n^2 I]^{-1} (\mathbf{r} - m(\mathbf{X})) \\
    \bar{K}(\mathbf{X}_*, \mathbf{X}_*) &= K(\mathbf{X}_*, \mathbf{X}_*) - K(\mathbf{X}_*, \mathbf{X}) [K(\mathbf{X}, \mathbf{X}) + \sigma_n^2 I]^{-1} K(\mathbf{X}, \mathbf{X}_*)

:math:`\mathbf{X}_*` denotes the query points at which we want to evaluate the posterior.

To generalize to any input signal, we consider linear functionals of the form
:math:`r_i = \mathbf{w}_i^\top Q(\mathbf{X}_i) + \varepsilon_i`, where :math:`\varepsilon_i \sim \mathcal{N}(0, \sigma_i^2)`
is considered to be some independent Gaussian noise with variance :math:`\sigma_i^2` and could
plausibly be :math:`0`.

Note that a temporal-difference observation is a special case of this linear functional, with
:math:`r_i = Q(\mathbf{x}_{\text{decision}}) - \gamma\, Q(\mathbf{x}_{\text{outcome}})` and :math:`\varepsilon_i = 0`,
:math:`\mathbf{x}_{\text{decision}}` and :math:`\mathbf{x}_{\text{outcome}}` are the decision and outcome vectors, :math:`\mathbf{w}_i = (1, -\gamma)`.

The vector :math:`\mathbf{r}` reports the realized observations of the linear functionals.
Collecting all known weight vectors and input points, let :math:`\mathbf{X}_A` stack every input point. The linear system is then:

.. math::
    \mathbf{r} = W Q(\mathbf{X}_A) + \boldsymbol{\varepsilon}

Finally, :math:`\mathbf{r}` is a Gaussian random vector and jointly Gaussian with the function
values :math:`Q(\mathbf{X}_*)` at any set of query points :math:`\mathbf{X}_*`:

.. math::
    \begin{pmatrix}
    Q(\mathbf{X}_*) \\
    \mathbf{r}
    \end{pmatrix}
    \sim \mathcal{N}\left(
    \begin{pmatrix}
    m(\mathbf{X}_*) \\
    W m(\mathbf{X}_A)
    \end{pmatrix},
    \begin{pmatrix}
    K(\mathbf{X}_*, \mathbf{X}_*) & K(\mathbf{X}_*, \mathbf{X}_A) W^\top \\
    W K(\mathbf{X}_A, \mathbf{X}_*) & W K(\mathbf{X}_A, \mathbf{X}_A) W^\top + \operatorname{diag}(\sigma_1^2, \dots, \sigma_n^2)
    \end{pmatrix}
    \right)

Using the known formula for conditioning a jointly Gaussian vector on one of its blocks, the
posterior at the query points is

.. math::
    Q(\mathbf{X}_*) \mid \mathbf{r} \sim \mathcal{N}\left(\bar{m}(\mathbf{X}_*), \bar{K}(\mathbf{X}_*, \mathbf{X}_*)\right)

with

.. math::
    \bar{m}(\mathbf{X}_*) &= m(\mathbf{X}_*) + K(\mathbf{X}_*, \mathbf{X}_A) W^\top
        \left[W K(\mathbf{X}_A, \mathbf{X}_A) W^\top + \operatorname{diag}(\sigma_1^2, \dots, \sigma_n^2)\right]^{-1}
        \left(\mathbf{r} - W m(\mathbf{X}_A)\right) \\
    \bar{K}(\mathbf{X}_*, \mathbf{X}_*) &= K(\mathbf{X}_*, \mathbf{X}_*) - K(\mathbf{X}_*, \mathbf{X}_A) W^\top
        \left[W K(\mathbf{X}_A, \mathbf{X}_A) W^\top + \operatorname{diag}(\sigma_1^2, \dots, \sigma_n^2)\right]^{-1}
        W K(\mathbf{X}_A, \mathbf{X}_*)

We then can compute the posterior of :math:`Q(\mathbf{X}_*)` at any set of query points :math:`\mathbf{X}_*`.

This operation requires inverting the variance of the observed linear functionals,
:math:`\mathbf{C} = \operatorname{Var}(\mathbf{r})`. As the number of functionals grows this becomes
expensive, so we update :math:`\mathbf{C}^{-1}` incrementally using Schur complements.

Let the first :math:`n` functionals be :math:`\mathbf{r}_n = \mathbf{W}_n Q(\mathbf{X}_n) + \boldsymbol{\varepsilon}_n`,
where :math:`\mathbf{X}_n` (previously we referred to this as :math:`\mathbf{X}_A`, but here the :math:`n + m` notation
nicely illustrates the stacking of previous and new functionals). Suppose :math:`m` new
functionals arrive, :math:`\mathbf{r}_m = \mathbf{W}_m Q(\mathbf{X}_m) + \boldsymbol{\varepsilon}_m`. Their variances and
cross-covariance are

.. math::
    \mathbf{C}_n &= \mathbf{W}_n K(\mathbf{X}_n, \mathbf{X}_n) \mathbf{W}_n^\top + \operatorname{diag}(\sigma_1^2, \dots, \sigma_n^2), \\
    \mathbf{C}_m &= \mathbf{W}_m K(\mathbf{X}_m, \mathbf{X}_m) \mathbf{W}_m^\top + \operatorname{diag}(\sigma_{n+1}^2, \dots, \sigma_{n+m}^2), \\
    \mathbf{V} &= \operatorname{Cov}(\mathbf{r}_n, \mathbf{r}_m) = \mathbf{W}_n K(\mathbf{X}_n, \mathbf{X}_m) \mathbf{W}_m^\top,

so the variance of all :math:`n + m` functionals is

.. math::
    \mathbf{C}_{n+m} = \begin{pmatrix}
    \mathbf{C}_n & \mathbf{V} \\
    \mathbf{V}^\top & \mathbf{C}_m
    \end{pmatrix}.

By the formula for the inverse of a block matrix (Schur complement), we efficiently update :math:`\mathbf{C}_{n+m}^{-1}`.

.. math::

    \mathbf{C}_{n+m}^{-1} = \begin{pmatrix}
    \mathbf{C}_n^{-1} + \mathbf{C}_n^{-1} \mathbf{V} (\mathbf{C}_m - \mathbf{V}^\top \mathbf{C}_n^{-1} \mathbf{V})^{-1} \mathbf{V}^\top \mathbf{C}_n^{-1} & -\mathbf{C}_n^{-1} \mathbf{V} (\mathbf{C}_m - \mathbf{V}^\top \mathbf{C}_n^{-1} \mathbf{V})^{-1} \\
    -(\mathbf{C}_m - \mathbf{V}^\top \mathbf{C}_n^{-1} \mathbf{V})^{-1} \mathbf{V}^\top \mathbf{C}_n^{-1} & (\mathbf{C}_m - \mathbf{V}^\top \mathbf{C}_n^{-1} \mathbf{V})^{-1}
    \end{pmatrix}.

Which allows for incremental updates of the inverse without inverting the entire matrix, noting that we
have :math:`\mathbf{C}_n^{-1}` and the Schur complement :math:`\mathbf{C}_m - \mathbf{V}^\top \mathbf{C}_n^{-1} \mathbf{V}` available
from the previous step.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .kernels import Kernel


@dataclass(frozen=True)
class GPBeliefParameters:
    kernel: Kernel
    sigma_n: float = 0.01


class GPBelief:
    r"""Gaussian-Process Temporal-Difference belief over an action-value function :math:`Q`.

    Args:
        gamma: Per-period discount :math:`\gamma` in the TD weights :math:`\mathbf{w}_i = (1, -\gamma)`.
            Investment: ``discount_factor``. Entrepreneur: ``disc = discount_factor * (1 - rho_death)``.
        gp_params: Covariance function :math:`K` and TD noise :math:`\sigma_n`.
        input_dim: Feature-vector width :math:`d` (e.g., 3 for ``(z, k, i)``; 4 for ``(z, wealth, k', b')``).
        prior_mean_fn: Prior mean function :math:`m(\mathbf{X})`. Defaults to zero.

    Attributes:
        X_A (np.ndarray): Every stored input point :math:`\mathbf{X}_A`, shape ``(n_A, d)``.
        W (np.ndarray): Weight matrix :math:`W`, shape ``(n, n_A)``; row :math:`i` holds :math:`\mathbf{w}_i`.
        r (np.ndarray): Realized observations :math:`\mathbf{r}`, shape ``(n,)``.
        sigma_sq (np.ndarray): Noise variances :math:`(\sigma_1^2, \dots, \sigma_n^2)`, shape ``(n,)``.
        C_inv (np.ndarray): :math:`\mathbf{C}^{-1}`, the inverse of
            :math:`\mathbf{C} = \operatorname{Var}(\mathbf{r}) = W K(\mathbf{X}_A, \mathbf{X}_A) W^\top + \operatorname{diag}(\sigma_1^2, \dots, \sigma_n^2)`.
        alpha (np.ndarray): :math:`\boldsymbol{\alpha} = \mathbf{C}^{-1} \left(\mathbf{r} - W m(\mathbf{X}_A)\right)`.
    """

    def __init__(
        self,
        gamma: float,
        gp_params: GPBeliefParameters,
        input_dim: int,
        prior_mean_fn: Callable | None = None,
    ):
        self.gamma = float(gamma)
        self.gp_params = gp_params
        self.kernel = gp_params.kernel
        self.sigma_n_sq = gp_params.sigma_n**2
        self.input_dim = int(input_dim)
        self.prior_mean_fn = (
            prior_mean_fn if prior_mean_fn else (lambda X: np.zeros(np.atleast_2d(X).shape[0]))
        )
        self.reset()

    def _functional_cov(self, X_1, W_1, X_2, W_2):
        r"""Calculate the covariance between two sets of linear functionals of :math:`Q`.

        .. math::
            \operatorname{Cov}\left(\mathbf{W}_1 Q(\mathbf{X}_1), \mathbf{W}_2 Q(\mathbf{X}_2)\right)
            = \mathbf{W}_1 K(\mathbf{X}_1, \mathbf{X}_2) \mathbf{W}_2^\top

        A single functional :math:`\mathbf{w}_i^\top Q(\mathbf{X}_i)` is a one-row :math:`\mathbf{W}`.

        Args:
            X_1 (np.ndarray): Input points :math:`\mathbf{X}_1`, shape ``(p_1, d)``.
            W_1 (np.ndarray): Weights :math:`\mathbf{W}_1`, shape ``(m_1, p_1)`` or ``(p_1,)``.
            X_2 (np.ndarray): Input points :math:`\mathbf{X}_2`, shape ``(p_2, d)``.
            W_2 (np.ndarray): Weights :math:`\mathbf{W}_2`, shape ``(m_2, p_2)`` or ``(p_2,)``.

        Returns:
            np.ndarray: Covariance matrix, shape ``(m_1, m_2)``.
        """
        return np.atleast_2d(W_1) @ self.kernel(X_1, X_2) @ np.atleast_2d(W_2).T

    def _prior_obs(self):
        r"""Calculate the prior mean of every observation.

        .. math::
            \mathbb{E}[\mathbf{r}] = W m(\mathbf{X}_A)

        Returns:
            np.ndarray: Prior mean of every observation, shape ``(n,)``.
        """
        return self.W @ self.prior_mean_fn(self.X_A)

    def _k_star(self, X_star):
        r"""Calculate the covariance between the observations and :math:`Q` at the query points.

        .. math::
            \operatorname{Cov}(\mathbf{r}, Q(\mathbf{X}_*)) = W K(\mathbf{X}_A, \mathbf{X}_*)

        Args:
            X_star (np.ndarray): Query points :math:`\mathbf{X}_*`, shape ``(n_*, d)``.

        Returns:
            np.ndarray: Covariance between the observations and the query points, shape ``(n, n_*)``.
        """
        return self.W @ self.kernel(self.X_A, X_star)

    def add_functional(self, X_m, W_m, r_m, sigma_sq_m, return_gain=False):
        r"""Add :math:`m` linear-functional observations of :math:`Q`.

        .. math::
            \mathbf{r}_m = \mathbf{W}_m Q(\mathbf{X}_m) + \boldsymbol{\varepsilon}_m, \qquad
            \boldsymbol{\varepsilon}_m \sim \mathcal{N}\left(\mathbf{0}, \operatorname{diag}(\sigma_{n+1}^2, \dots, \sigma_{n+m}^2)\right)

        All rows of :math:`\mathbf{W}_m` weight the same points :math:`\mathbf{X}_m`. The update of
        :math:`\mathbf{C}^{-1}` uses the Schur complement
        :math:`\mathbf{S} = \mathbf{C}_m - \mathbf{V}^\top \mathbf{C}_n^{-1} \mathbf{V}` from the module docstring.

        Args:
            X_m (np.ndarray): Input points :math:`\mathbf{X}_m`, shape ``(p, d)``.
            W_m (np.ndarray): Weights :math:`\mathbf{W}_m`, shape ``(m, p)``, or one :math:`\mathbf{w}_i`, shape ``(p,)``.
            r_m (np.ndarray): Observations :math:`\mathbf{r}_m`, shape ``(m,)``.
            sigma_sq_m (np.ndarray): Noise variances :math:`(\sigma_{n+1}^2, \dots, \sigma_{n+m}^2)`, shape ``(m,)``.
            return_gain (bool, optional): Whether to return the gain. Defaults to False.

        Returns:
            float or np.ndarray or None: Gain :math:`\operatorname{diag}(\mathbf{S}) / \operatorname{diag}(\mathbf{C}_m)`
                if ``return_gain`` is True, otherwise None. A float if ``W_m`` is one vector.
        """
        single_ = np.ndim(W_m) == 1
        X_m = np.atleast_2d(X_m)
        W_m = np.atleast_2d(W_m)
        m = W_m.shape[0]
        r_m = np.asarray(r_m, float).reshape(m)
        sigma_sq_m = np.asarray(sigma_sq_m, float).reshape(m)

        C_m = self._functional_cov(X_m, W_m, X_m, W_m) + np.diag(sigma_sq_m)
        V = self._functional_cov(self.X_A, self.W, X_m, W_m)  # (n, m); empty when n = 0
        C_n_inv_V = self.C_inv @ V
        S = C_m - V.T @ C_n_inv_V
        lam, U = np.linalg.eigh(0.5 * (S + S.T))
        lam = np.maximum(lam, 1e-10)  # a redundant noiseless functional makes S singular
        S, S_inv = (U * lam) @ U.T, (U / lam) @ U.T
        self.C_inv = np.block(
            [
                [self.C_inv + C_n_inv_V @ S_inv @ C_n_inv_V.T, -C_n_inv_V @ S_inv],
                [-S_inv @ C_n_inv_V.T, S_inv],
            ]
        )

        n, n_A = self.W.shape
        W = np.zeros((n + m, n_A + X_m.shape[0]))
        W[:n, :n_A] = self.W
        W[n:, n_A:] = W_m
        self.W = W
        self.X_A = np.vstack([self.X_A, X_m])
        self.r = np.append(self.r, r_m)
        self.sigma_sq = np.append(self.sigma_sq, sigma_sq_m)
        self.alpha = self.C_inv @ (self.r - self._prior_obs())

        if not return_gain:
            return None
        gain = np.diag(S) / np.diag(C_m)
        return float(gain[0]) if single_ else gain

    def add_observation(self, x_dec, x_out, r, return_gain=False):
        r"""Add an experience (GPTD) observation.

        .. math::
            r_i = Q(\mathbf{x}_{\text{decision}}) - \gamma\, Q(\mathbf{x}_{\text{outcome}}) + \varepsilon_i, \qquad
            \varepsilon_i \sim \mathcal{N}(0, \sigma_n^2)

        This is :meth:`add_functional` with :math:`\mathbf{X}_i = (\mathbf{x}_{\text{decision}}, \mathbf{x}_{\text{outcome}})`
        and :math:`\mathbf{w}_i = (1, -\gamma)`.

        Args:
            x_dec (np.ndarray): Decision features :math:`\mathbf{x}_{\text{decision}} = (\mathbf{s}_t, \mathbf{a}_t)`.
            x_out (np.ndarray): Outcome features :math:`\mathbf{x}_{\text{outcome}} = (\mathbf{s}_{t+1}, \mathbf{a}_{t+1})`.
            r (float): Observed one-period reward :math:`r_i`.
            return_gain (bool, optional): Whether to return the gain. Defaults to False.

        Returns:
            float or None: Gain if ``return_gain`` is True, otherwise None.
        """
        X_i = np.vstack([np.atleast_2d(x_dec), np.atleast_2d(x_out)])
        w_i = np.array([1.0, -self.gamma])
        return self.add_functional(X_i, w_i, r, self.sigma_n_sq, return_gain)

    def _predict_no_observations(self, X_star, return_std):
        r"""Calculate the prior mean and (optionally) prior std of :math:`Q` at the query points.

        .. math::
            Q(\mathbf{X}_*) \sim \mathcal{N}(m(\mathbf{X}_*), K(\mathbf{X}_*, \mathbf{X}_*))

        This is used when no observations have been added yet.

        Args:
            X_star (np.ndarray): Query points :math:`\mathbf{X}_*`, shape ``(n_*, d)``.
            return_std (bool): Whether to also return the prior std :math:`\sqrt{\operatorname{diag} K(\mathbf{X}_*, \mathbf{X}_*)}`.

        Returns:
            np.ndarray or tuple: Prior mean, or ``(mean, std)`` if ``return_std``.
        """
        m_star = self.prior_mean_fn(X_star)
        if return_std:
            return m_star, np.sqrt(self.kernel.diag(X_star))
        return m_star

    def predict(self, X_star, return_std=False):
        r"""Calculate the posterior mean and (optionally) marginal std of :math:`Q` at the query points.

        .. math::
            \bar{m}(\mathbf{X}_*) &= m(\mathbf{X}_*) + K(\mathbf{X}_*, \mathbf{X}_A) W^\top \boldsymbol{\alpha}, \qquad
            \boldsymbol{\alpha} = \mathbf{C}^{-1} \left(\mathbf{r} - W m(\mathbf{X}_A)\right) \\
            \operatorname{diag} \bar{K}(\mathbf{X}_*, \mathbf{X}_*) &= \operatorname{diag}\left(K(\mathbf{X}_*, \mathbf{X}_*)
                - K(\mathbf{X}_*, \mathbf{X}_A) W^\top \mathbf{C}^{-1} W K(\mathbf{X}_A, \mathbf{X}_*)\right)

        The std is :math:`\sqrt{\operatorname{diag} \bar{K}(\mathbf{X}_*, \mathbf{X}_*)}`.

        Args:
            X_star (np.ndarray): Query points :math:`\mathbf{X}_*`, shape ``(n_*, d)``.
            return_std (bool, optional): Whether to also return the std. Defaults to False.

        Returns:
            np.ndarray or tuple: Posterior mean, or ``(mean, std)`` if ``return_std``.
        """
        X_star = np.atleast_2d(X_star)
        if len(self.r) == 0:
            return self._predict_no_observations(X_star, return_std)
        WK_A_star = self._k_star(X_star)
        m_bar = self.prior_mean_fn(X_star) + WK_A_star.T @ self.alpha
        if not return_std:
            return m_bar
        K_bar_diag = self.kernel.diag(X_star) - np.sum(WK_A_star * (self.C_inv @ WK_A_star), axis=0)
        return m_bar, np.sqrt(np.maximum(K_bar_diag, 0))

    def predict_full(self, X_star):
        r"""Calculate the posterior mean and full covariance of :math:`Q` at the query points.

        .. math::
            \bar{m}(\mathbf{X}_*) &= m(\mathbf{X}_*) + K(\mathbf{X}_*, \mathbf{X}_A) W^\top \boldsymbol{\alpha}, \qquad
            \boldsymbol{\alpha} = \mathbf{C}^{-1} \left(\mathbf{r} - W m(\mathbf{X}_A)\right) \\
            \bar{K}(\mathbf{X}_*, \mathbf{X}_*) &= K(\mathbf{X}_*, \mathbf{X}_*)
                - K(\mathbf{X}_*, \mathbf{X}_A) W^\top \mathbf{C}^{-1} W K(\mathbf{X}_A, \mathbf{X}_*)

        Args:
            X_star (np.ndarray): Query points :math:`\mathbf{X}_*`, shape ``(n_*, d)``.

        Returns:
            tuple: ``(m_bar, K_bar)`` with shapes ``(n_*,)`` and ``(n_*, n_*)``.
        """
        X_star = np.atleast_2d(X_star)
        if len(self.r) == 0:
            return self.prior_mean_fn(X_star), self.kernel(X_star, X_star)
        WK_A_star = self._k_star(X_star)
        m_bar = self.prior_mean_fn(X_star) + WK_A_star.T @ self.alpha
        K_bar = self.kernel(X_star, X_star) - WK_A_star.T @ self.C_inv @ WK_A_star
        return m_bar, K_bar

    def reset(self):
        r"""Discard all observations and return to the prior."""
        self.X_A = np.empty((0, self.input_dim))
        self.W = np.empty((0, 0))
        self.sigma_sq = np.empty(0)
        self.r = np.empty(0)
        self.C_inv = np.empty((0, 0))
        self.alpha = np.empty(0)
