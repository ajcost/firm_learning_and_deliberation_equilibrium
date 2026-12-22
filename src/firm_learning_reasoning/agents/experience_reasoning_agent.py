"""Online agent learning from GP temporal differences and entropy-priced oracle signals."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from .base import Agent


class ExperienceReasoningAgent(Agent):
    """Economic agent that learns from experience (GPTD) and from reasoning (oracle contrasts)."""

    def __init__(
        self,
        env: Any,
        belief: Any,
        planner: Any,
        oracle: Any | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__(env, name="Experience-Reasoning Agent")
        self.belief = belief
        self.planner = planner
        self.oracle = oracle
        self.rng = np.random.default_rng(seed)

    @property
    def experience_only(self) -> bool:
        return self.oracle is None

    def _can_reason(self, plan: Any, reason: bool) -> bool:
        return (
            reason and not self.experience_only and bool(plan.signals) and 0.0 < plan.delta < np.inf
        )

    def _query_oracle(self, points: np.ndarray, signals: tuple[Any, ...]) -> int:
        if not signals:
            return 0
        W = np.array([s.w for s in signals])
        noise = np.array([s.noise for s in signals])
        r = self.oracle.query(points, W, noise, self.rng)
        self.belief.add_functional(X_m=points, W_m=W, r_m=r, sigma_sq_m=noise)
        return len(signals)

    def act(self, state: Any, *, reason: bool = True) -> tuple[Any, Any]:
        r"""Price the menu at ``state``, optionally query the oracle, and return ``(menu, decision)``.

        .. math::
            p_t(a) = \frac{\exp(\hat Q_t^{\text{post}}(a)/\delta_t)\, \Delta_a}
                          {\sum_{a'} \exp(\hat Q_t^{\text{post}}(a')/\delta_t)\, \Delta_{a'}}.
        """
        menu = self.env.menu(state)
        mean, Sigma = self.belief.predict_full(menu.points)
        decision = self.planner.solve(np.ravel(mean), Sigma, menu.measures)
        if not self._can_reason(decision.plan, reason):
            return menu, decision
        self._query_oracle(menu.points, decision.plan.signals)
        probs = self.planner.softmax(
            self.belief.predict(menu.points), decision.plan.delta, menu.measures
        )
        return menu, replace(decision, probs=probs)

    def observe(self, state: Any, action: np.ndarray, reward: float, state_next: Any) -> None:
        r"""File one GPTD experience observation into :attr:`belief`.

        .. math::
            r_t = Q(x_{\text{dec}}) - \gamma\, Q(x_{\text{out}}) + \epsilon,
            \qquad \epsilon \sim \mathcal{N}(0, \sigma_n^2).
        """
        env = self.env
        x_dec = env.featurize(state=state, actions=np.atleast_2d(action))
        y = env.gp_target(state=state, action=action, reward=reward)
        nxt = env.menu(state_next)
        c_tilde = nxt.actions[int(np.argmax(self.belief.predict(nxt.points)))]
        x_out = env.featurize(state=state_next, actions=np.atleast_2d(c_tilde))
        self.belief.add_observation(x_dec, x_out, float(np.ravel(y)[0]))

    def policy(self, state: Any) -> np.ndarray:
        """Sample one action of shape ``(action_dim,)`` from :meth:`act`."""
        menu, decision = self.act(state)
        return np.asarray(
            menu.actions[self.rng.choice(len(menu.actions), p=decision.probs)],
            dtype=float,
        )

    def greedy(self, state: Any) -> np.ndarray:
        """Return the posterior-mean argmax action of shape ``(action_dim,)`` at ``state``."""
        menu = self.env.menu(state)
        return np.asarray(
            menu.actions[int(np.argmax(self.belief.predict(menu.points)))],
            dtype=float,
        )

    def expected(self, state: Any) -> np.ndarray:
        """Return the probability-weighted mean action at ``state`` without oracle queries."""
        menu, decision = self.act(state, reason=False)
        return np.asarray(decision.probs @ menu.actions, dtype=float)

    def fixed_point(self, *, z: float = 1.0) -> float:
        """Return the ``x_grid`` node minimizing :math:`|x'(x) - x|` under :meth:`expected`."""
        xg = self.env.x_grid
        actions = np.array([self.expected((float(z), float(x))) for x in xg])
        xn = np.ravel(self.env.next_x(z=float(z), x=xg, actions=actions))
        return float(xg[int(np.argmin(np.abs(xn - xg)))])
