"""Continuous off-grid policy refinement solvers for VFI."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..environment.base import OneControlEnvironment, TwoControlEnvironment


@runtime_checkable
class PolicyRefiner(Protocol):
    """Protocol for continuous off-grid VFI policy refiners."""

    def is_compatible(self, env: Any) -> bool: ...

    def __call__(self, env: Any, V: np.ndarray) -> np.ndarray: ...


def _has_vfi_hooks(env: Any) -> bool:
    return all(
        hasattr(env, a)
        for a in ("x_grid", "z_grid", "P", "discount", "flow", "next_x", "vfi_actions")
    )


def _action_dim(env: Any) -> int:
    dim = getattr(env, "action_dim", None)
    return (
        int(dim) if dim is not None else int(np.atleast_2d(env.vfi_actions(env.x_grid[0])).shape[1])
    )


def _bellman_q(
    env: Any, z: float, x: np.ndarray, actions: np.ndarray, EV: np.ndarray
) -> np.ndarray:
    return env.flow(z=z, x=x, actions=actions) + env.discount * np.interp(
        env.next_x(z=z, x=x, actions=actions), env.x_grid, EV
    )


def _golden_1d(
    val_fn: Callable[[np.ndarray], np.ndarray], lo: np.ndarray, hi: np.ndarray, *, n_gold: int = 60
):
    ok = hi >= lo
    eval_safe = lambda v: np.where(ok, val_fn(v), -1e18)
    invphi = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = lo.copy(), hi.copy()
    c1, c2 = b - invphi * (b - a), a + invphi * (b - a)
    f1, f2 = eval_safe(c1), eval_safe(c2)
    for _ in range(n_gold):
        m = f1 > f2
        a, b = np.where(m, a, c1), np.where(m, c2, b)
        c1, c2 = b - invphi * (b - a), a + invphi * (b - a)
        f1, f2 = eval_safe(c1), eval_safe(c2)
    star = 0.5 * (a + b)
    return star, eval_safe(star)


@dataclass(frozen=True)
class OneControlGoldenRefiner:
    """Refine a 1D control policy via vectorized golden-section search over ``action_bounds``."""

    n_gold: int = 60

    def is_compatible(self, env: Any) -> bool:
        return isinstance(env, OneControlEnvironment) or (
            _has_vfi_hooks(env)
            and callable(getattr(env, "action_bounds", None))
            and _action_dim(env) == 1
        )

    def __call__(self, env: Any, V: np.ndarray) -> np.ndarray:
        xg, EV_all = env.x_grid, env.P @ V
        pol = np.empty((len(env.z_grid), len(xg), 1))
        for iz, zz in enumerate(env.z_grid):
            z = float(zz)
            lo, hi = (
                np.broadcast_to(np.asarray(v, float), xg.shape)
                for v in env.action_bounds(z=z, x=xg)
            )
            q = lambda a, z=z, ev=EV_all[iz]: _bellman_q(env, z, xg, a[:, None], ev)
            star, v_star = _golden_1d(q, lo, hi, n_gold=self.n_gold)
            v_lo, v_hi = q(lo), q(hi)
            best = np.where(v_lo > v_star, lo, star)
            pol[iz, :, 0] = np.where(v_hi > np.maximum(v_lo, v_star), hi, best)
        return pol


@dataclass(frozen=True)
class TwoControlRefiner:
    """Refine a 2D policy via golden search on control 1 and 3-point parabolic fit on control 0."""

    n_gold: int = 60
    tie: float = 1e-8

    def is_compatible(self, env: Any) -> bool:
        return isinstance(env, TwoControlEnvironment) or (
            _has_vfi_hooks(env)
            and hasattr(env, "primary_action_grid")
            and callable(getattr(env, "secondary_action_bounds", None))
            and _action_dim(env) == 2
        )

    def _golden_second(self, env, z, x, a0, lo, hi, EV):
        return _golden_1d(
            lambda a1: _bellman_q(env, z, x, np.column_stack([a0, a1]), EV),
            lo,
            hi,
            n_gold=self.n_gold,
        )

    def _parabolic_first(self, env, z, j, vals, a0, a1, EV):
        xg, g0 = env.x_grid, env.primary_action_grid
        rows = np.arange(len(xg))
        jl, jr = np.maximum(j - 1, 0), np.minimum(j + 1, len(g0) - 1)
        x0, x1, x2 = g0[jl], g0[j], g0[jr]
        y0, y1, y2 = vals[rows, jl], vals[rows, j], vals[rows, jr]
        denom = (x1 - x0) * (y1 - y2) - (x1 - x2) * (y1 - y0)
        inner = (j > 0) & (j < len(g0) - 1) & (np.abs(denom) > 1e-300)
        with np.errstate(divide="ignore", invalid="ignore"):
            xv = x1 - 0.5 * ((x1 - x0) ** 2 * (y1 - y2) - (x1 - x2) ** 2 * (y1 - y0)) / denom
        xv = np.where(inner, np.clip(xv, x0, x2), x1)
        lo, hi = (
            np.broadcast_to(np.asarray(v, float), xg.shape)
            for v in env.secondary_action_bounds(z=z, x=xg, a0=xv)
        )
        a1v, vv = self._golden_second(env, z, xg, xv, lo, hi, EV)
        take = inner & (vv >= y1)
        return np.where(take, xv, a0), np.where(take, a1v, a1)

    def __call__(self, env: Any, V: np.ndarray) -> np.ndarray:
        xg, g0 = env.x_grid, env.primary_action_grid
        nx, n0 = len(xg), len(g0)
        rows, X, A0 = np.arange(nx), np.repeat(xg, n0), np.tile(g0, nx)
        EV_all = env.P @ V
        pol = np.empty((len(env.z_grid), nx, 2))
        for iz, zz in enumerate(env.z_grid):
            z = float(zz)
            lo, hi = (
                np.broadcast_to(np.asarray(v, float), X.shape)
                for v in env.secondary_action_bounds(z=z, x=X, a0=A0)
            )
            none = ~np.any((hi >= lo).reshape(nx, n0), axis=1)
            a1_star, vals = self._golden_second(env, z, X, A0, lo, hi, EV_all[iz])
            a1_star, vals = a1_star.reshape(nx, n0), vals.reshape(nx, n0)
            j = np.argmax(vals - self.tie * g0, axis=1)
            a0, a1 = self._parabolic_first(env, z, j, vals, g0[j], a1_star[rows, j], EV_all[iz])
            a0[none], a1[none] = g0[0], hi.reshape(nx, n0)[none, 0]
            pol[iz, :, 0], pol[iz, :, 1] = a0, a1
        return pol


REFINERS: list[PolicyRefiner] = [OneControlGoldenRefiner(), TwoControlRefiner()]


def register_refiner(refiner: PolicyRefiner) -> PolicyRefiner:
    """Register a custom :class:`PolicyRefiner` in :data:`REFINERS`."""
    if not isinstance(refiner, PolicyRefiner):
        raise TypeError("refiner must implement PolicyRefiner (is_compatible and __call__)")
    if refiner not in REFINERS:
        REFINERS.append(refiner)
    return refiner


def compatible_refiners(env: Any) -> list[PolicyRefiner]:
    """Return all registered refiners compatible with ``env``."""
    return [r for r in REFINERS if r.is_compatible(env)]


def resolve_refiner(env: Any, refiner: PolicyRefiner | str | None = "auto") -> PolicyRefiner | None:
    """Resolve ``'auto'``, ``None``, or an explicit :class:`PolicyRefiner` against ``env``."""
    if refiner is None:
        return None
    if refiner == "auto":
        matches = compatible_refiners(env)
        return matches[0] if matches else None
    if not isinstance(refiner, PolicyRefiner):
        raise TypeError("refiner must implement PolicyRefiner, be 'auto', or be None")
    if not refiner.is_compatible(env):
        raise TypeError(f"{type(refiner).__name__} is not compatible with {type(env).__name__}")
    return refiner
