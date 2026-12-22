"""Value function iteration solver with Howard acceleration and pluggable continuous refinement."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import brentq

from .base import Agent
from .refinement import PolicyRefiner, resolve_refiner


class VFIAgent(Agent):
    r"""Value function iteration on any :class:`~firm_learning_reasoning.environment.ScalarShockVFIEnvironment`.

    Solves

    .. math::
        V(z, x) = \max_{a \in \mathcal{A}(x)} \; r(z, x, a) + \beta\, \mathbb{E}\big[V(z', x') \mid z\big]

    on ``env.z_grid`` :math:`\times` ``env.x_grid``, with :math:`V` linearly interpolated in
    :math:`x`. :meth:`fit` runs discrete greedy + Howard sweeps followed by optional
    continuous off-grid policy refinement via :attr:`refiner`.
    """

    def __init__(
        self,
        env: Any,
        *,
        refiner: PolicyRefiner | str | None = "auto",
        name: str = "VFI",
    ) -> None:
        super().__init__(env, name=name)
        nz, nx = len(env.z_grid), len(env.x_grid)
        action_dim = getattr(env, "action_dim", None)
        if action_dim is None:
            action_dim = np.atleast_2d(env.vfi_actions(env.x_grid[0])).shape[1]
        self.V = np.array(env.initial_value(), dtype=float)
        self.pol = np.zeros((nz, nx, int(action_dim)))
        self.refiner: PolicyRefiner | None = None
        self._cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None
        self._v_interp: list[interp1d] | None = None
        self._v_interp_for: np.ndarray | None = None
        self.set_refiner(refiner)

    def set_refiner(self, refiner: PolicyRefiner | str | None) -> None:
        """Attach a compatible :class:`PolicyRefiner`, ``'auto'``, or ``None``."""
        self.refiner = resolve_refiner(self.env, refiner)

    def fit(
        self,
        *,
        tol: float = 1e-6,
        max_iter: int = 1000,
        n_eval: int = 40,
        n_howard: int = 20,
        pol_tol: float = 1e-5,
    ) -> VFIAgent:
        """Solve for ``V`` and ``pol`` of shape ``(nz, nx, action_dim)``."""
        if self._cache is None:
            self._build_cache()
        for _ in range(max_iter):
            gap, flow_star, xn_star = self._greedy_sweep()
            if gap < tol:
                break
            self._iterate_policy(flow_star, xn_star, max_iter=n_eval, tol=tol)

        if self.refiner is not None:
            prev: np.ndarray | None = None
            for _ in range(n_howard):
                self.pol = np.asarray(self.refiner(self.env, self.V), dtype=float)
                self._evaluate_policy(tol=tol)
                cur = self.pol.ravel()
                if prev is not None and np.max(np.abs(cur - prev)) < pol_tol:
                    break
                prev = cur.copy()
        self._check_grid()
        return self

    def _build_cache(self) -> None:
        env = self.env
        self._cache = {}
        for ix, x in enumerate(env.x_grid):
            actions = np.atleast_2d(np.asarray(env.vfi_actions(x), dtype=np.float64))
            for iz, z in enumerate(env.z_grid):
                flow = np.asarray(env.flow(z=float(z), x=x, actions=actions), dtype=np.float64)
                xn = np.asarray(env.next_x(z=float(z), x=x, actions=actions), dtype=np.float64)
                self._cache[(iz, ix)] = (actions, flow, xn)

    def _greedy_sweep(self) -> tuple[float, np.ndarray, np.ndarray]:
        assert self._cache is not None
        env = self.env
        disc, xg = env.discount, env.x_grid
        nz, nx = len(env.z_grid), len(xg)
        flow_star = np.empty((nz, nx))
        xn_star = np.empty((nz, nx))
        EV = env.P @ self.V
        Vn = np.empty_like(self.V)
        for iz in range(nz):
            evz = EV[iz]
            for ix in range(nx):
                actions, flow, xn = self._cache[(iz, ix)]
                vals = flow + disc * np.interp(xn, xg, evz)
                j = int(np.argmax(vals - 1e-8 * actions[:, 0]))
                Vn[iz, ix] = vals[j]
                self.pol[iz, ix] = actions[j]
                flow_star[iz, ix] = flow[j]
                xn_star[iz, ix] = xn[j]
        gap = float(np.max(np.abs(Vn - self.V)))
        self.V = Vn
        return gap, flow_star, xn_star

    def _iterate_policy(
        self, flow: np.ndarray, xn: np.ndarray, *, max_iter: int, tol: float
    ) -> None:
        env = self.env
        disc, xg, nz = env.discount, env.x_grid, len(env.z_grid)
        for _ in range(max_iter):
            EV = env.P @ self.V
            Vn = np.empty_like(self.V)
            for iz in range(nz):
                Vn[iz] = flow[iz] + disc * np.interp(xn[iz], xg, EV[iz])
            gap = float(np.max(np.abs(Vn - self.V)))
            self.V = Vn
            if gap < tol:
                break

    def _evaluate_policy(self, *, tol: float = 1e-8, max_iter: int = 2000) -> None:
        env = self.env
        xg = env.x_grid
        flow = np.empty_like(self.V)
        xn = np.empty_like(self.V)
        for iz, z in enumerate(env.z_grid):
            flow[iz] = env.flow(z=float(z), x=xg, actions=self.pol[iz])
            xn[iz] = env.next_x(z=float(z), x=xg, actions=self.pol[iz])
        self._iterate_policy(flow, xn, max_iter=max_iter, tol=tol)

    def _check_grid(self) -> None:
        env = self.env
        top = env.x_grid[-1]
        for iz, z in enumerate(env.z_grid):
            xn = float(np.ravel(env.next_x(z=float(z), x=top, actions=self.pol[iz, -1:]))[0])
            if xn >= top - 1e-9:
                warnings.warn(
                    f"[VFI] x_grid top ({top:.3g}) is at or below the rest point at "
                    f"z={float(z):.3g}: widen x_grid."
                )
                return

    def policy(self, state: tuple[float, float]) -> np.ndarray:
        """Return linearly interpolated optimal action of shape ``(action_dim,)`` at ``state``."""
        z, x = state
        iz = self._z_index(z)
        xg = self.env.x_grid
        return np.array(
            [np.interp(x, xg, self.pol[iz, :, d]) for d in range(self.pol.shape[2])],
            dtype=float,
        )

    def policy_vec(self, *, z: Any, x: Any) -> np.ndarray:
        """Vectorize :meth:`policy` across matched ``(z, x)`` arrays, shape ``(n, action_dim)``."""
        z_arr = np.atleast_1d(np.asarray(z, dtype=float))
        x_arr = np.atleast_1d(np.asarray(x, dtype=float))
        xg = self.env.x_grid
        iz = np.abs(self.env.z_grid[:, None] - z_arr[None, :]).argmin(axis=0)
        pol = np.empty((len(x_arr), self.pol.shape[2]))
        for j in np.unique(iz):
            m = iz == j
            for d in range(self.pol.shape[2]):
                pol[m, d] = np.interp(x_arr[m], xg, self.pol[j, :, d])
        return pol

    def value(self, *, z: float = 1.0, x: float | None = None) -> float:
        """Return linearly interpolated value :math:`V(z, x)`."""
        x_val = self.env.initial_state(z0=z)[1] if x is None else x
        return float(np.interp(x_val, self.env.x_grid, self.V[self._z_index(z)]))

    def fixed_point(self, *, z: float = 1.0) -> float:
        r"""Return state rest point :math:`\bar{x}` solving :math:`x'(\bar{x}) = \bar{x}` at ``z``."""
        env = self.env
        xg = env.x_grid

        def gap(x: float) -> float:
            action = np.array([self.policy((z, x))])
            return float(np.ravel(env.next_x(z=z, x=x, actions=action))[0]) - x

        return float(brentq(gap, xg[0], xg[-1]))

    def action_value(
        self,
        X: np.ndarray,
        *,
        gamma: float | None = None,
        prior_z_index: int | None = None,
    ) -> np.ndarray:
        r"""Evaluate Bellman action value :math:`Q^*(z, x, a)` at feature rows ``X``."""
        env = self.env
        g = env.discount if gamma is None else gamma
        z_grid, P = env.z_grid, env.P
        z, x, actions = env.split_features(X)
        flow = env.flow(z=z, x=x, actions=actions)
        x_next = env.next_x(z=z, x=x, actions=actions)
        if prior_z_index is None:
            iz = np.abs(z_grid[:, None] - z[None, :]).argmin(axis=0)
        else:
            iz = np.full(len(z), prior_z_index, dtype=int)
        Vmat = np.column_stack([f(x_next) for f in self._value_interpolators()])
        return flow + g * np.sum(P[iz, :] * Vmat, axis=1)

    def _value_interpolators(self) -> list[interp1d]:
        if self._v_interp_for is not self.V:
            xg = self.env.x_grid
            self._v_interp = [
                interp1d(xg, self.V[iz], kind="linear", fill_value="extrapolate")
                for iz in range(len(self.env.z_grid))
            ]
            self._v_interp_for = self.V
        assert self._v_interp is not None
        return self._v_interp
