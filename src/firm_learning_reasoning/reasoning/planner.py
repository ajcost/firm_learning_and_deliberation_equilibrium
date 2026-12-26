import warnings
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg
from scipy.optimize import brentq


@dataclass(frozen=True)
class Signal:
    r"""Immutable object representing a single contrast query about :math:`Q` on a discrete menu.

    The oracle returns :math:`y = w^\top Q^*(X) + \eta`, :math:`\eta \sim N(0, \sigma^2)`, with
    :math:`\sigma^2 = \lambda\theta/(\lambda-\theta)` set so that the posterior eigenvalue falls
    to the water level :math:`\theta`.

    The weights are the eigenvectors :math:`\psi` of the contrast matrix
    :math:`\tilde K = W^{1/2} P_W \Sigma P_W^\top W^{1/2}`, rescaled by cell measure,
    :math:`w = W^{1/2}\psi`; on a uniform mesh :math:`w \propto \psi`.

    Args:
        w (np.ndarray): Node weights, shape ``(N,)``; sum to zero.
        noise (float): Signal noise variance :math:`\sigma^2`.
    """

    w: np.ndarray
    noise: float

    @property
    def weights(self) -> np.ndarray:
        """Alias for :attr:`w` (contrast weight vector :math:`w`)."""
        return self.w


@dataclass(frozen=True)
class Plan:
    r"""Immutable object representing the agent's one period reasoning plan.

    Args:
        delta (float): Temperature :math:`\delta_t`.
        theta (float): Water level :math:`\theta_t`.
        signals (tuple): The reasoning :class:`Signal` s to acquire this period.
    """

    delta: float
    theta: float
    signals: tuple[Signal, ...] = field(default=())

    @property
    def temperature(self) -> float:
        r"""Alias for :attr:`delta` (softmax temperature :math:`\delta_t`)."""
        return self.delta

    @property
    def water_level(self) -> float:
        r"""Alias for :attr:`theta` (water-filling level :math:`\theta_t`)."""
        return self.theta


@dataclass(frozen=True)
class Decision:
    r"""Immutable object representing the agent's one-period decision.

    Args:
        probs (np.ndarray): Choice probabilities :math:`p_t \propto e^{\hat Q_t/\delta_t}\Delta`,
            shape ``(N,)``.
        plan (Plan): The agent's reasoning plan that produced the choice probabilities.
            shape ``(N,)``. Used later to query oracle and persist reasoning signals.
    """

    probs: np.ndarray
    plan: Plan


class Planner:
    r"""Builds and solves the experience-reasoning plan for the agent.

    Jointly solves for :math:`\delta_t` and :math:`\theta_t` given the menu and the reasoning cost.

    Args:
        kappa (float): Shadow price of one unit of reasoning. Alternatively, regularization parameter for reasoning.
        h (float): Entropy-floor scaling parameter.
    """

    def __init__(self, kappa: float, h: float):
        self.kappa = kappa
        self.h = h

    @property
    def reasoning_cost(self) -> float:
        r"""Alias for :attr:`kappa` (marginal reasoning cost :math:`\kappa`)."""
        return self.kappa

    @property
    def entropy_scale(self) -> float:
        r"""Alias for :attr:`h` (entropy-floor scaling parameter :math:`h`)."""
        return self.h

    @staticmethod
    def softmax(q, delta, measures):
        r"""Choice probabilities at temperature ``delta`` against the mesh measure.

        .. math::
            \pi_j = \frac{\exp(q_j/\delta)\, \Delta_j}{\sum_k \exp(q_k/\delta)\, \Delta_k}

        Args:
            q (np.ndarray): Action values of all actions on the menu, shape ``(N,)``.
            delta (float): Temperature :math:`\delta`.
            measures (np.ndarray): Cell measures :math:`\Delta_j`, shape ``(N,)``.

        Returns:
            np.ndarray: Probabilities, shape ``(N,)``.
        """
        z = np.ravel(q) / np.maximum(delta, 1e-300)
        p = np.exp(z - z.max()) * np.ravel(measures)
        return p / p.sum()

    @staticmethod
    def entropy(probs, measures):
        r"""Differential entropy of ``probs`` on the mesh, in nats.

        .. math::
            H = -\sum_j \pi_j \ln \pi_j + \sum_j \pi_j \ln \Delta_j

        Args:
            probs (np.ndarray): Probability vector, shape ``(N,)``.
            measures (np.ndarray): Cell measures :math:`\Delta_j`, shape ``(N,)``.

        Returns:
            float: Entropy in nats.
        """
        p, a = np.ravel(probs), np.ravel(measures)
        return -np.sum(p * np.log(np.maximum(p, 1e-300))) + np.sum(
            p * np.log(np.maximum(a, 1e-300))
        )

    @staticmethod
    def greedy(q, measures):
        r"""Find best believed action :math:`\delta \to 0` limit of :meth:`softmax`.

        Tie-breaking is done by providing proportional probability according to the
        measure of each quadrature cell that is tied for the maximum value.

        Args:
            q (np.ndarray): Action values, shape ``(N,)``.
            measures (np.ndarray): Cell measures :math:`\Delta_j`, shape ``(N,)``.

        Returns:
            np.ndarray: Probabilities concentrated on the maximisers, shape ``(N,)``.
        """
        q = np.ravel(q)
        a = np.ravel(measures)
        tied = (q >= q.max() - 1e-12) * a
        return tied / tied.sum()

    @staticmethod
    def contrast_trace(Sigma, measures):
        r"""Total advantage uncertainty :math:`V` on the menu.

        .. math::
            V = \sum_j \Delta_j \big[P_W \Sigma P_W^\top\big]_{jj}
              = \Delta^\top \operatorname{diag}\Sigma - \frac{\Delta^\top \Sigma \Delta}{L}

        Args:
            Sigma (np.ndarray): Prior covariance on the menu, shape ``(N, N)``.
            measures (np.ndarray): Cell measures :math:`\Delta_j`, shape ``(N,)``.

        Returns:
            float: :math:`V`, equal to the sum of the :meth:`spectrum`.
        """
        a = np.ravel(measures)
        return a @ np.diag(Sigma) - (a @ Sigma @ a) / a.sum()

    @staticmethod
    def total_advantage_uncertainty(Sigma, measures):
        """Alias for :meth:`contrast_trace`."""
        return Planner.contrast_trace(Sigma, measures)

    @staticmethod
    def spectrum(Sigma, measures, *, eigen_tolerance=1e-12, return_vectors=False, top=None):
        r"""Eigendecompose the weighted contrast covariance, clip negatives, and sort eigenvalues in descending order.

        .. math::
            \tilde K = W^{1/2} P_W \Sigma P_W^\top W^{1/2}, \qquad
            P_W = I - \frac{\mathbf{1}\Delta^\top}{L}

        Args:
            Sigma (np.ndarray): Prior covariance on the menu, shape ``(N, N)``.
            measures (np.ndarray): Cell measures :math:`\Delta_j`, shape ``(N,)``.
            eigen_tolerance (float): Tolerance for a "numerically nonzero" eigenvalue.
            return_vectors (bool): Return eigenvectors. Optional. (default: ``False``)
            top (int, optional): Compute only the ``top`` largest eigenpairs. Implies
                ``return_vectors``. A full ``eigh`` costs far more than ``eigvalsh`` on a
                large menu, so :meth:`solve` asks for vectors only for active directions.

        Returns:
            np.ndarray or tuple: ``lam`` ``(m,)``, or ``(lam, psi)`` with ``psi`` ``(N, m)``.
        """
        Sigma = np.atleast_2d(Sigma)
        a = np.ravel(measures)
        N = Sigma.shape[0]
        # trivial case of single action
        if N < 2:
            return (np.zeros(0), np.zeros((N, 0))) if return_vectors else np.zeros(0)
        L = a.sum()
        sa = Sigma @ a
        ones = np.ones(N)
        Sc = Sigma - np.outer(ones, sa) / L - np.outer(sa, ones) / L + (a @ sa) / L**2
        rw = np.sqrt(a)
        M = rw[:, None] * Sc * rw  # W^{1/2} P_W Sigma P_W' W^{1/2}
        if top is not None:
            return_vectors = True
            w, V = scipy.linalg.eigh(M, subset_by_index=[N - min(top, N - 1), N - 1])
        elif return_vectors:
            w, V = np.linalg.eigh(M)
        else:
            w, V = np.linalg.eigvalsh(M), None
        order = np.argsort(w)[::-1][: N - 1]  # sort highest to lowest
        w = np.maximum(w[order], 0.0)  # clip negatives
        V = V[:, order] if return_vectors else None
        # return early if no positive eigenvalues remain
        if w.size == 0 or w[0] <= 0.0:
            return (np.zeros(0), np.zeros((N, 0))) if return_vectors else np.zeros(0)
        keep = w > eigen_tolerance * w[0]
        return (w[keep], V[:, keep]) if return_vectors else w[keep]

    def floor(self, eigenvalues):
        r"""Entropy floor :math:`\ln(hV)`, with :math:`V` the total advantage uncertainty.

        .. math::
            \mathcal{H}(\pi) \ge \ln(hV), \qquad V = \sum_i \tilde\lambda_i

        Args:
            eigenvalues (np.ndarray or float): Contrast spectrum, or :math:`V` directly.

        Returns:
            float: The floor in nats; :math:`-\infty` when it cannot bind.
        """
        V = np.sum(eigenvalues)
        return np.log(self.h * V) if (V > 0 and self.h > 0) else -np.inf

    def theta(self, delta, lam):
        r"""Water level implied by a temperature.

        .. math::
            \frac{\delta}{\kappa} = \sum_i \min\!\left(1, \frac{\tilde\lambda_i}{\theta}\right)


        Args:
            delta (float): Temperature.
            lam (np.ndarray): Contrast eigenvalues, descending.
        """
        lam = np.ravel(lam)
        n = lam.size
        if delta <= 0.0:
            return np.inf
        if self.kappa <= 0.0:  # no reasoning technology: delta/kappa = inf
            return None
        r = delta / self.kappa
        if n == 0 or r >= n:
            return None
        k = np.arange(n)
        tail = lam.sum() - np.concatenate([[0.0], np.cumsum(lam)])[:n]  # S_k
        room = r - k
        th = tail / np.where(room > 0.0, room, 1.0)  # theta = S_k / (delta/kappa - k)
        upper = np.concatenate([[np.inf], lam[:-1]])
        ok = (room > 0.0) & (lam <= th) & (th < upper)
        j = np.argmax(ok)
        return th[j] if ok[j] else None

    def water_level(self, delta, lam):
        r"""Alias for :meth:`theta` (water-filling level :math:`\theta(\delta)`)."""
        return self.theta(delta, lam)

    def entropy_policy(self, q, floor, measures):
        r"""Temperature that puts the choice entropy exactly on a floor.

        .. math::
            H\big(\text{softmax}(q/\delta)\big) = \text{floor}

        Args:
            q (np.ndarray): Action values on the menu, shape ``(N,)``.
            floor (float): Entropy floor in nats.
            measures (np.ndarray): Cell measures :math:`\Delta_j`, shape ``(N,)``.

        Returns:
            Tuple[np.ndarray, float]: Probabilities and ``delta`` (``0.0`` greedy,
            ``np.inf`` uniform fallback).
        """
        floor = np.asarray(floor, dtype=float)
        if floor.ndim != 0:
            raise TypeError(
                "entropy_policy takes a scalar entropy floor in nats, not a per-action std"
                "vector. Use: planner.entropy_policy(mu, planner.floor(lam), measures)."
            )
        floor = floor.item()
        a = np.ravel(measures)
        L = a.sum()
        if not np.isfinite(floor) or floor <= self.entropy(self.greedy(q, a), a):
            return self.greedy(q, a), 0.0
        if floor >= np.log(L) - 1e-12:
            warnings.warn(
                f"[entropy] floor {floor:.4g} exceeds ln L = {np.log(L):.4g}: the "
                f"constraint cannot be met on this menu. Returning uniform."
            )
            return a / L, np.inf

        def f(d):
            return self.entropy(self.softmax(q, d, a), a) - floor

        lo, hi = 1e-12, 1e6
        k = 0
        while f(hi) <= 0.0 and k < 40:
            hi *= 10.0
            k += 1
        delta = brentq(f, lo, hi, maxiter=300)
        return self.softmax(q, delta, a), delta

    def solve(self, q, Sigma, measures):
        r"""Joint solve for the temperature :math:`\delta` and the water level :math:`\theta`.

        .. math::
            f(\delta) = H\big(\text{softmax}(q/\delta)\big)
                        - \ln\!\big(h\, V^{\text{post}}(\delta)\big),
            \qquad V^{\text{post}}(\delta) = \sum_i \min\{\theta(\delta), \tilde\lambda_i\},

        where :math:`\theta(\delta)` solves :math:`\delta/\kappa = \sum_i \min(1,
        \tilde\lambda_i/\theta)`.

        Early exits: greedy (:math:`\delta = 0`) when the floor
        cannot bind (``h <= 0``, ``V <= 0``, or a floor already below the greedy entropy).

        Args:
            q (np.ndarray): Prior (pre-reasoning) action values on the menu, shape ``(N,)``.
            Sigma (np.ndarray): Prior covariance on the menu, shape ``(N, N)``.
            measures (np.ndarray): Cell measures :math:`\Delta_j`, shape ``(N,)``.

        Returns:
            Decision: Resulting decision, the chosen action probabilities.
        """
        q = np.ravel(q)
        a = np.ravel(measures)
        N = q.size
        tied = self.greedy(q, a)
        V_E = self.contrast_trace(Sigma, a) if N > 1 else 0.0

        # Exit if the floor does not bind and return the greedy solution
        if self.floor(V_E) <= self.entropy(tied, a):
            return Decision(probs=tied, plan=Plan(delta=0.0, theta=np.inf))

        # if kappa is non-positive, experience only: no reasoning to price
        # return the entropy policy under the current floor
        if self.kappa <= 0.0:
            probs, delta = self.entropy_policy(q, self.floor(V_E), a)
            return Decision(probs=probs, plan=Plan(delta=delta, theta=np.inf))

        lam = self.spectrum(Sigma, a)
        if lam.size == 0:
            probs, delta = self.entropy_policy(q, self.floor(V_E), a)
            return Decision(probs=probs, plan=Plan(delta=delta, theta=np.inf))

        def f(d):
            th = self.theta(d, lam)
            if th is None:
                return np.inf
            V_post = np.minimum(lam, th).sum()
            if V_post <= 0.0:
                return np.inf
            return self.entropy(self.softmax(q, d, a), a) - np.log(self.h * V_post)

        # Bracketing for the root-finding of delta
        lo = 1e-12
        hi = self.kappa * lam.size * (1.0 - 1e-9)

        # Early exit if the lower bound already satisfies the floor constraint
        if f(lo) >= 0.0:
            return Decision(probs=tied, plan=Plan(delta=0.0, theta=np.inf))

        if not np.isfinite(f(hi)) or f(hi) <= 0.0:
            hi = np.nextafter(self.kappa * lam.size, 0.0)
            if f(hi) <= 0.0:
                warnings.warn(
                    "[entropy] no interior root below the water-filling corner; returning uniform."
                )
                return Decision(probs=a / a.sum(), plan=Plan(delta=np.inf, theta=np.inf))

        # Find the root of f(d) within the bracket [lo, hi] to determine delta
        delta = brentq(f, lo, hi, maxiter=300)
        th = self.theta(delta, lam)  # Compute theta given determined delta
        n_active = 0 if th is None else np.count_nonzero(lam > th)
        signals = ()
        if n_active:
            lam_top, psi_top = self.spectrum(Sigma, a, top=n_active)
            signals = self._signals(lam_top, psi_top, th, a)
        return Decision(
            probs=self.softmax(q, delta, a),
            plan=Plan(delta=delta, theta=np.inf if th is None else th, signals=signals),
        )

    @staticmethod
    def _signals(lam, psi, theta, measures):
        r"""One signal per active direction, priced to land its eigenvalue on :math:`\theta`.

        .. math::
            \sigma_i^2 = \frac{\tilde\lambda_i \theta}{\tilde\lambda_i - \theta},
            \qquad w_i = W^{1/2}\psi_i

        Args:
            lam (np.ndarray): Contrast eigenvalues, descending.
            psi (np.ndarray): Matching orthonormal eigenvectors, columns.
            theta (float or None): Water level; ``inf`` or ``None`` buys nothing.
            measures (np.ndarray): Cell measures :math:`\Delta_j`, shape ``(N,)``.

        Returns:
            tuple: :class:`Signal` s for the directions with
            :math:`\tilde\lambda_i > \theta`.
        """
        if theta is None or not np.isfinite(theta):
            return ()
        rw = np.sqrt(np.ravel(measures))
        active = np.flatnonzero(lam > theta)
        return tuple(
            Signal(w=rw * psi[:, i], noise=lam[i] * theta / (lam[i] - theta)) for i in active
        )
