r"""The period loop: that it runs in the documented order and hands each piece its own job.

    menu, decision = agent.act(state)
    action     = draw from decision.probs
    reward     = env.reward(state, action)
    state_next = env.step(state, action, rng)
    agent.observe(state, action, reward, state_next)

The fake world below makes every step identifiable: rewards are the chosen k', and wealth
counts periods, so the recorded path pins both the order and what was passed to whom.
"""

import numpy as np
import pytest

from firm_learning_reasoning.driver import run_episode, run_panel
from firm_learning_reasoning.environment.menu import Menu
from firm_learning_reasoning.reasoning.planner import Decision, Plan

ACTIONS = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])


class ScriptedEnv:
    """wealth counts periods; reward is the chosen k'; z never moves."""

    def __init__(self):
        self.calls = []

    def initial_state(self):
        return (1.0, 0.0)

    def menu(self, state):
        return Menu(state=state, actions=ACTIONS, measures=np.ones(3), points=ACTIONS[:, :1])

    def reward(self, *, state, action):
        self.calls.append(("reward", state, tuple(action)))
        return float(action[0])

    def step(self, *, state, action, rng=None):
        self.calls.append(("step", state, tuple(action)))
        z, wealth = state
        return (z, wealth + 1.0)


class ScriptedAgent:
    """Always plays row `pick`; records every call it receives."""

    def __init__(self, pick=1, delta=0.5, n_signals=2):
        self.pick = pick
        self.delta = delta
        self.n_signals = n_signals
        self.acts = []
        self.observations = []

    def act(self, state):
        self.acts.append(state)
        probs = np.zeros(3)
        probs[self.pick] = 1.0
        return ScriptedEnv().menu(state), Decision(
            probs=probs,
            plan=Plan(
                delta=self.delta,
                theta=np.inf,
                signals=tuple(range(self.n_signals)),
            ),
        )

    def observe(self, state, action, reward, state_next):
        self.observations.append((state, tuple(action), reward, state_next))


class TestRunEpisode:
    def test_calls_happen_in_the_documented_order(self):
        env, agent = ScriptedEnv(), ScriptedAgent()
        run_episode(env, agent, 3, np.random.default_rng(0))
        assert [c[0] for c in env.calls] == ["reward", "step"] * 3
        # the reward is priced at the state the agent acted from, not the one it moves to
        assert [c[1] for c in env.calls] == [(1.0, 0.0)] * 2 + [(1.0, 1.0)] * 2 + [(1.0, 2.0)] * 2

    def test_observe_receives_the_environment_s_next_state(self):
        """The agent never transitions the world; the driver hands it state_next."""
        env, agent = ScriptedEnv(), ScriptedAgent()
        run_episode(env, agent, 3, np.random.default_rng(0))
        assert [o[0] for o in agent.observations] == [(1.0, 0.0), (1.0, 1.0), (1.0, 2.0)]
        assert [o[3] for o in agent.observations] == [(1.0, 1.0), (1.0, 2.0), (1.0, 3.0)]
        assert [o[2] for o in agent.observations] == [2.0, 2.0, 2.0]  # reward = chosen k'
        assert all(o[1] == (2.0, 0.0) for o in agent.observations)

    def test_path_records_the_period(self):
        env, agent = ScriptedEnv(), ScriptedAgent(pick=2, delta=0.25, n_signals=1)
        path = run_episode(env, agent, 4, np.random.default_rng(0))
        assert set(path) == {"t", "z", "wealth", "kp", "bp", "reward", "delta", "n_signals"}
        assert all(len(v) == 4 for v in path.values())
        assert path["wealth"] == pytest.approx([0.0, 1.0, 2.0, 3.0])  # state acted FROM
        assert path["kp"] == pytest.approx([3.0] * 4)
        assert path["reward"] == pytest.approx([3.0] * 4)
        assert path["delta"] == pytest.approx([0.25] * 4)
        assert list(path["n_signals"]) == [1] * 4

    def test_start_state_can_be_given(self):
        env, agent = ScriptedEnv(), ScriptedAgent()
        path = run_episode(env, agent, 2, np.random.default_rng(0), state=(1.0, 7.0))
        assert path["wealth"] == pytest.approx([7.0, 8.0])
        assert agent.acts[0] == (1.0, 7.0)

    def test_the_draw_comes_from_the_drivers_generator(self):
        """Choice randomness lives in the driver, so a seed reproduces the path exactly."""

        class Coin(ScriptedAgent):
            def act(self, state):
                menu, decision = super().act(state)
                return menu, Decision(np.full(3, 1 / 3), decision.plan)

        a = run_episode(ScriptedEnv(), Coin(), 12, np.random.default_rng(4))
        b = run_episode(ScriptedEnv(), Coin(), 12, np.random.default_rng(4))
        c = run_episode(ScriptedEnv(), Coin(), 12, np.random.default_rng(5))
        assert a["kp"] == pytest.approx(b["kp"])
        assert not np.allclose(a["kp"], c["kp"])


class TestRunPanel:
    def test_stacks_one_episode_per_agent(self):
        env = ScriptedEnv()
        agents = [ScriptedAgent(pick=i) for i in range(3)]
        panel = run_panel(env, agents, 5, np.random.default_rng(0))
        assert panel["t"].shape == (5,)
        assert panel["kp"].shape == (5, 3)
        assert panel["kp"] == pytest.approx(np.tile(ACTIONS[:, 0], (5, 1)))
        assert all(len(a.observations) == 5 for a in agents)

    def test_per_agent_start_states(self):
        env = ScriptedEnv()
        agents = [ScriptedAgent() for _ in range(2)]
        panel = run_panel(
            env, agents, 3, np.random.default_rng(0), states=[(1.0, 0.0), (1.0, 10.0)]
        )
        assert panel["wealth"][:, 0] == pytest.approx([0.0, 1.0, 2.0])
        assert panel["wealth"][:, 1] == pytest.approx([10.0, 11.0, 12.0])
