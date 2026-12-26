r"""Period simulation loops: online learning episodes and fixed-policy Markov cross-sections.

This is the only module where agents and environments meet in sequence. The agent never
advances the environment, and the environment never queries the agent's belief:

.. code-block:: text

    menu, decision = agent.act(state)
    action     = draw from decision.probs
    reward     = env.reward(state=state, action=action)
    state_next = env.step(state=state, action=action, rng=rng)
    agent.observe(state, action, reward, state_next)
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def run_episode(
    env: Any,
    agent: Any,
    T: int,
    rng: np.random.Generator,
    *,
    state: Any = None,
) -> dict[str, np.ndarray]:
    """Run one learning episode of ``T`` periods and return the recorded trajectory.

    ``rng`` drives all action draws and environment transitions for reproducibility.
    """
    state = env.initial_state(rng=rng) if state is None else state
    states = []
    actions = []
    reward = np.empty(T)
    delta = np.empty(T)
    n_signals = np.empty(T, dtype=int)
    for t in range(T):
        menu, decision = agent.act(state)
        action = menu.actions[rng.choice(len(menu.actions), p=decision.probs)]
        r = env.reward(state=state, action=action)
        state_next = env.step(state=state, action=action, rng=rng)
        agent.observe(state, action, r, state_next)
        states.append(state)
        actions.append(action)
        reward[t] = r
        delta[t] = decision.plan.delta
        n_signals[t] = len(decision.plan.signals)
        state = state_next
    return {
        "t": np.arange(T),
        "states": np.asarray(states),
        "actions": np.asarray(actions, dtype=float),
        "reward": reward,
        "delta": delta,
        "n_signals": n_signals,
    }


def run_panel(
    env: Any,
    agents: Sequence[Any],
    T: int,
    rng: np.random.Generator,
    *,
    states: Sequence[Any] | None = None,
) -> dict[str, np.ndarray]:
    """Run one learning episode per agent and stack trajectories along axis 1.

    ``rng`` drives all action draws and environment transitions for reproducibility.
    """
    init_states = [None] * len(agents) if states is None else states
    paths = [run_episode(env, a, T, rng, state=s) for a, s in zip(agents, init_states)]
    out: dict[str, np.ndarray] = {"t": np.arange(T)}
    for key in ("states", "actions", "reward", "delta", "n_signals"):
        out[key] = np.stack([p[key] for p in paths], axis=1)
    return out


def simulate_panel(
    env: Any,
    agent: Any,
    *,
    n_agents: int = 1,
    T: int = 80,
    z0: float | None = None,
    x0: float | None = None,
    z_seed: int = 0,
    death_seed: int = 1,
) -> dict[str, np.ndarray]:
    """Simulate ``n_agents`` fixed-policy paths with ``env.death`` replacement at ``x0``."""
    x_init = env.initial_x if x0 is None else x0
    rng_z = np.random.default_rng(z_seed)
    rng_d = np.random.default_rng(death_seed)
    Z = np.empty((T, n_agents))
    Z[0] = env.productivity.initial(n=n_agents, rng=rng_z) if z0 is None else z0
    death = np.array([env.death.draw(n=n_agents, rng=rng_d) for _ in range(T)], dtype=bool)
    X = np.empty((T, n_agents))
    X[0] = x_init
    A = np.empty((T, n_agents, env.action_dim))
    F = np.empty((T, n_agents))
    for t in range(T):
        A[t] = agent.policy_vec(z=Z[t], x=X[t])
        F[t] = np.ravel(env.flow(z=Z[t], x=X[t], actions=A[t]))
        if t < T - 1:
            X[t + 1] = np.ravel(env.next_x(z=Z[t], x=X[t], actions=A[t]))
            Z[t + 1] = env.productivity.step(z=Z[t], rng=rng_z)
            nb = death[t + 1]
            if nb.any():
                X[t + 1, nb] = x_init
                Z[t + 1, nb] = env.productivity.initial(n=nb.sum(), rng=rng_z)
    return {"t": np.arange(T), "z": Z, "x": X, "actions": A, "flow": F, "death": death}
