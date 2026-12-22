"""Stateless, vectorized economic primitives for composing environments."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import quantecon as qe

Number: TypeAlias = "float | np.ndarray"


def _discrete_support(z_values: Sequence[float] | np.ndarray, probs: Sequence[float] | None):
    z = np.asarray(z_values, dtype=float)
    p = np.full(len(z), 1.0 / len(z)) if probs is None else np.asarray(probs, dtype=float)
    return z, p


class Utility(ABC):
    r"""Period utility :math:`u(c)` with first derivative :math:`u'(c)` and inverse :math:`(u')^{-1}`."""

    @abstractmethod
    def __call__(self, c: Number) -> Number: ...

    @abstractmethod
    def prime(self, c: Number) -> Number: ...

    @abstractmethod
    def prime_inv(self, x: Number) -> Number: ...


@dataclass(frozen=True)
class CRRA(Utility):
    r"""Isoelastic CRRA utility :math:`c^{1-\gamma}/(1-\gamma)`, or :math:`\ln c` at :math:`\gamma = 1`."""

    gamma: float = 1.0

    def __post_init__(self) -> None:
        if self.gamma <= 0.0:
            raise ValueError(f"gamma must be > 0, got {self.gamma}")

    def __call__(self, c: Number) -> Number:
        c_safe = np.maximum(c, 1e-12)
        return (
            np.log(c_safe)
            if abs(self.gamma - 1.0) < 1e-9
            else c_safe ** (1.0 - self.gamma) / (1.0 - self.gamma)
        )

    def prime(self, c: Number) -> Number:
        return np.maximum(c, 1e-12) ** (-self.gamma)

    def prime_inv(self, x: Number) -> Number:
        return np.maximum(x, 1e-12) ** (-1.0 / self.gamma)


class Production(ABC):
    r"""Production technology :math:`z f(k)` and marginal product :math:`z f'(k)`."""

    @abstractmethod
    def output(self, *, z: Number, k: Number) -> Number: ...

    @abstractmethod
    def marginal_product(self, *, z: Number, k: Number) -> Number: ...

    def __call__(self, *, z: Number, k: Number) -> Number:
        return self.output(z=z, k=k)


@dataclass(frozen=True)
class CapitalCobbDouglas(Production):
    r"""Decreasing-returns Cobb-Douglas technology :math:`z k^{\alpha}`, :math:`\alpha \in (0, 1)`."""

    alpha: float = 0.33

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")

    def output(self, *, z: Number, k: Number) -> Number:
        return z * np.maximum(k, 1e-12) ** self.alpha

    def marginal_product(self, *, z: Number, k: Number) -> Number:
        return self.alpha * z * np.maximum(k, 1e-12) ** (self.alpha - 1.0)


class AdjustmentCosts(ABC):
    r"""Capital adjustment cost :math:`\psi(i, k)` of investing ``i`` at capital ``k``."""

    @abstractmethod
    def __call__(self, *, i: Number, k: Number) -> Number: ...


@dataclass(frozen=True)
class NoAdjustmentCosts(AdjustmentCosts):
    r"""Zero capital adjustment cost :math:`\psi(i, k) = 0`."""

    def __call__(self, *, i: Number, k: Number) -> Number:
        return np.zeros_like(np.asarray(i, dtype=float))


@dataclass(frozen=True)
class QuadraticAdjustmentCosts(AdjustmentCosts):
    r"""Convex quadratic adjustment cost :math:`\psi(i, k) = \tfrac{\kappa}{2}\, i^2 / k`."""

    kappa: float = 0.1

    def __call__(self, *, i: Number, k: Number) -> Number:
        return (self.kappa / 2.0) * (np.asarray(i, dtype=float) ** 2 / np.maximum(k, 1e-8))


@dataclass(frozen=True)
class PartialIrreversibility(AdjustmentCosts):
    r"""Piecewise-linear resale loss :math:`\psi(i, k) = (1 - \theta)\, \max(-i, 0)`."""

    theta: float = 0.95

    def __call__(self, *, i: Number, k: Number) -> Number:
        return (1.0 - self.theta) * np.maximum(-np.asarray(i, dtype=float), 0.0)


class SumAdjustmentCosts(AdjustmentCosts):
    r"""Additive composite adjustment cost :math:`\psi(i, k) = \sum_m \psi_m(i, k)`."""

    def __init__(self, *costs: AdjustmentCosts) -> None:
        self.costs = costs

    def __call__(self, *, i: Number, k: Number) -> Number:
        return (
            sum(c(i=i, k=k) for c in self.costs)
            if self.costs
            else np.zeros_like(np.asarray(i, float))
        )


class Productivity(ABC):
    """Exogenous Markov shock process :math:`z_t`, vectorized across agents."""

    @abstractmethod
    def initial(self, *, n: int, rng: np.random.Generator) -> np.ndarray: ...

    @abstractmethod
    def step(self, *, z: np.ndarray, rng: np.random.Generator) -> np.ndarray: ...

    @abstractmethod
    def grid(self) -> tuple[np.ndarray, np.ndarray]: ...


class PermanentProductivity(Productivity):
    """Time-invariant type drawn once at birth (:math:`P = I`)."""

    def __init__(
        self, z_values: Sequence[float] | np.ndarray, probs: Sequence[float] | None = None
    ):
        self.z_values, self.probs = _discrete_support(z_values, probs)

    def initial(self, *, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.choice(self.z_values, size=n, p=self.probs)

    def step(self, *, z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return z

    def grid(self) -> tuple[np.ndarray, np.ndarray]:
        return self.z_values, np.eye(len(self.z_values))


class MarkovAR1(Productivity):
    r"""Tauchen-discretized persistent log-AR(1) process :math:`\ln z' = \rho \ln z + \varepsilon`."""

    def __init__(self, *, rho: float, sigma_eps: float, n_z: int, n_std: float = 3) -> None:
        self.rho, self.sigma_eps, self.n_z = rho, sigma_eps, n_z
        mc = qe.markov.approximation.tauchen(n_z, rho, sigma_eps, mu=0, n_std=n_std)
        self._z_grid, self._P = np.exp(mc.state_values), mc.P
        vals, vecs = np.linalg.eig(self._P.T)
        v = np.real(vecs[:, np.argmin(np.abs(vals - 1.0))])
        self._stat = v / v.sum()

    def initial(self, *, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.choice(self._z_grid, size=n, p=self._stat)

    def step(self, *, z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return np.exp(
            self.rho * np.log(np.maximum(z, 1e-12)) + rng.normal(0.0, self.sigma_eps, np.shape(z))
        )

    def grid(self) -> tuple[np.ndarray, np.ndarray]:
        return self._z_grid, self._P


class IIDDraw(Productivity):
    """Shock redrawn independently each period from a fixed discrete distribution."""

    def __init__(
        self, z_values: Sequence[float] | np.ndarray, probs: Sequence[float] | None = None
    ):
        self.z_values, self.probs = _discrete_support(z_values, probs)

    def initial(self, *, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.choice(self.z_values, size=n, p=self.probs)

    def step(self, *, z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return rng.choice(self.z_values, size=np.shape(z), p=self.probs)

    def grid(self) -> tuple[np.ndarray, np.ndarray]:
        return self.z_values, np.tile(self.probs, (len(self.z_values), 1))


class DeathProcess(ABC):
    r"""Exogenous exit and replacement hazard with survival rate :math:`1 - \rho`."""

    @abstractmethod
    def draw(self, *, n: int, rng: np.random.Generator) -> np.ndarray: ...

    @property
    @abstractmethod
    def survival_rate(self) -> float: ...


@dataclass(frozen=True)
class NoDeath(DeathProcess):
    """Zero exit hazard (:math:`1 - \rho = 1`)."""

    def draw(self, *, n: int, rng: np.random.Generator) -> np.ndarray:
        return np.zeros(n, dtype=bool)

    @property
    def survival_rate(self) -> float:
        return 1.0


@dataclass(frozen=True)
class ConstantHazard(DeathProcess):
    r"""Constant Bernoulli exit hazard :math:`\rho \in [0, 1)`."""

    rho_death: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.rho_death < 1.0:
            raise ValueError(f"rho_death must be in [0, 1), got {self.rho_death}")

    def draw(self, *, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(0.0, 1.0, size=n) < self.rho_death

    @property
    def survival_rate(self) -> float:
        return 1.0 - self.rho_death


class CollateralConstraint(ABC):
    r"""Capital-backed upper bound :math:`b' \le \bar{b}(k')` on next-period debt."""

    @abstractmethod
    def max_debt(self, *, kp: Number, R: float, depreciation: float = 0.0) -> Number: ...


@dataclass(frozen=True)
class NoCollateral(CollateralConstraint):
    r"""Zero debt capacity :math:`\bar{b}(k') = 0`."""

    def max_debt(self, *, kp: Number, R: float, depreciation: float = 0.0) -> Number:
        return np.zeros_like(np.asarray(kp, dtype=float))


@dataclass(frozen=True)
class ResaleCollateral(CollateralConstraint):
    r"""Liquidation collateral limit :math:`\bar{b}(k') = \zeta \theta_K k'`."""

    pledgeability: float = 1.0
    resale_price: float = 0.95

    def __post_init__(self) -> None:
        if self.pledgeability < 0.0 or self.resale_price < 0.0:
            raise ValueError("pledgeability and resale_price must be >= 0")

    def max_debt(self, *, kp: Number, R: float, depreciation: float = 0.0) -> Number:
        return self.pledgeability * self.resale_price * np.asarray(kp, dtype=float)


@dataclass(frozen=True)
class DiscountedCollateral(CollateralConstraint):
    r"""Present-value undepreciated collateral limit :math:`\bar{b}(k') = \zeta (1 - \delta) k' / (1 + R)`."""

    pledgeability: float = 0.95

    def __post_init__(self) -> None:
        if self.pledgeability < 0.0:
            raise ValueError(f"pledgeability must be >= 0, got {self.pledgeability}")

    def max_debt(self, *, kp: Number, R: float, depreciation: float = 0.0) -> Number:
        return self.pledgeability * (1.0 - depreciation) * np.asarray(kp, dtype=float) / (1.0 + R)


class WealthTransition(ABC):
    r"""Law of motion mapping ``(z, w, c, R)`` to next-period wealth :math:`w'`."""

    @abstractmethod
    def __call__(self, *, z: Number, w: Number, c: Number, R: float) -> Number: ...


@dataclass(frozen=True)
class PureReturn(WealthTransition):
    r"""Deterministic return on savings :math:`w' = (w - c)(1 + R)`."""

    def __call__(self, *, z: Number, w: Number, c: Number, R: float) -> Number:
        return (w - c) * (1.0 + R)


@dataclass(frozen=True)
class AdditiveIncome(WealthTransition):
    r"""Savings return plus exogenous income :math:`w' = (w - c)(1 + R) + s z`."""

    scale: float = 1.0

    def __call__(self, *, z: Number, w: Number, c: Number, R: float) -> Number:
        return (w - c) * (1.0 + R) + self.scale * z


@dataclass(frozen=True)
class MultiplicativeReturn(WealthTransition):
    r"""Shock-scaled return on savings :math:`w' = (w - c)(1 + R) z`."""

    def __call__(self, *, z: Number, w: Number, c: Number, R: float) -> Number:
        return (w - c) * (1.0 + R) * z


class BorrowingConstraint(ABC):
    """Upper bound on feasible consumption given wealth and interest rate."""

    @abstractmethod
    def max_consumption(self, *, w: Number, R: float, z: Number = 1.0) -> Number: ...


@dataclass(frozen=True)
class NoBorrowing(BorrowingConstraint):
    r"""Zero borrowing :math:`c \le w`."""

    def max_consumption(self, *, w: Number, R: float, z: Number = 1.0) -> Number:
        return w


@dataclass(frozen=True)
class BorrowingLimit(BorrowingConstraint):
    r"""Ad-hoc debt limit :math:`c \le w + \bar{b}` with :math:`\bar{b} \ge 0`."""

    max_debt: float

    def __post_init__(self) -> None:
        if self.max_debt < 0.0:
            raise ValueError(f"max_debt must be >= 0, got {self.max_debt}")

    def max_consumption(self, *, w: Number, R: float, z: Number = 1.0) -> Number:
        return w + self.max_debt
