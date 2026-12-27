r"""The period loop and fixed-policy panel simulator in ``driver.py``."""

import numpy as np
import pytest

from firm_learning_reasoning.driver import run_episode, run_panel, simulate_panel
from firm_learning_reasoning.economic_agents import VFIAgent
from firm_learning_reasoning.environment import (
    ConstantHazard,
    ConsumptionSavingsEnvironment,
    ConsumptionSavingsParameters,
    Menu,
    PermanentProductivity,
)
from firm_learning_reasoning.reasoning.planner import Decision, Plan

ACTIONS = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])


class ScriptedEnv:
    """wealth counts periods; reward is the chosen k'; z never moves."""

    def __init__(self):
        self.calls = []

    def initial_state(self, *, rng=None):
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
            plan=Plan(delta=self.delta, theta=np.inf, signals=tuple(range(self.n_signals))),
        )

    def observe(self, state, action, reward, state_next):
        self.observations.append((state, tuple(action), reward, state_next))


class TestRunEpisode:
    def test_calls_happen_in_the_documented_order(self):
        env, agent = ScriptedEnv(), ScriptedAgent()
        run_episode(env, agent, 3, np.random.default_rng(0))
        assert [c[0] for c in env.calls] == ["reward", "step"] * 3
        assert [c[1] for c in env.calls] == [(1.0, 0.0)] * 2 + [(1.0, 1.0)] * 2 + [(1.0, 2.0)] * 2

    def test_observe_receives_the_environment_s_next_state(self):
        env, agent = ScriptedEnv(), ScriptedAgent()
        run_episode(env, agent, 3, np.random.default_rng(0))
        assert [o[0] for o in agent.observations] == [(1.0, 0.0), (1.0, 1.0), (1.0, 2.0)]
        assert [o[3] for o in agent.observations] == [(1.0, 1.0), (1.0, 2.0), (1.0, 3.0)]
        assert [o[2] for o in agent.observations] == [2.0, 2.0, 2.0]
        assert all(o[1] == (2.0, 0.0) for o in agent.observations)

    def test_path_records_the_period(self):
        env, agent = ScriptedEnv(), ScriptedAgent(pick=2, delta=0.25, n_signals=1)
        path = run_episode(env, agent, 4, np.random.default_rng(0))
        assert set(path) == {"t", "states", "actions", "reward", "delta", "n_signals"}
        assert all(len(v) == 4 for v in path.values())
        assert path["states"].shape == (4, 2)
        assert path["actions"].shape == (4, 2)
        assert path["states"][:, 1] == pytest.approx([0.0, 1.0, 2.0, 3.0])
        assert path["actions"][:, 0] == pytest.approx([3.0] * 4)
        assert path["reward"] == pytest.approx([3.0] * 4)
        assert path["delta"] == pytest.approx([0.25] * 4)
        assert list(path["n_signals"]) == [1] * 4

    def test_start_state_can_be_given(self):
        env, agent = ScriptedEnv(), ScriptedAgent()
        path = run_episode(env, agent, 2, np.random.default_rng(0), state=(1.0, 7.0))
        assert path["states"][:, 1] == pytest.approx([7.0, 8.0])
        assert agent.acts[0] == (1.0, 7.0)

    def test_the_draw_comes_from_the_drivers_generator(self):
        class Coin(ScriptedAgent):
            def act(self, state):
                menu, decision = super().act(state)
                return menu, Decision(np.full(3, 1 / 3), decision.plan)

        a = run_episode(ScriptedEnv(), Coin(), 12, np.random.default_rng(4))
        b = run_episode(ScriptedEnv(), Coin(), 12, np.random.default_rng(4))
        c = run_episode(ScriptedEnv(), Coin(), 12, np.random.default_rng(5))
        assert a["actions"] == pytest.approx(b["actions"])
        assert not np.allclose(a["actions"], c["actions"])

    def test_handles_arbitrary_state_and_action_dimensions(self):
        actions_3d = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

        class CustomEnv:
            def initial_state(self, *, rng=None):
                return 0.5

            def menu(self, state):
                return Menu(state=state, actions=actions_3d, measures=np.ones(2), points=actions_3d)

            def reward(self, *, state, action):
                return float(np.sum(action))

            def step(self, *, state, action, rng=None):
                return state + 0.5

        class CustomAgent:
            def act(self, state):
                return CustomEnv().menu(state), Decision(
                    probs=np.array([0.0, 1.0]),
                    plan=Plan(delta=1.0, theta=np.inf, signals=()),
                )

            def observe(self, state, action, reward, state_next):
                pass

        path = run_episode(CustomEnv(), CustomAgent(), 3, np.random.default_rng(0))
        assert path["states"].shape == (3,)
        assert path["states"] == pytest.approx([0.5, 1.0, 1.5])
        assert path["actions"].shape == (3, 3)
        assert path["actions"] == pytest.approx(np.tile(actions_3d[1], (3, 1)))
        assert path["reward"] == pytest.approx([15.0] * 3)


class TestRunPanel:
    def test_stacks_one_episode_per_agent(self):
        env = ScriptedEnv()
        agents = [ScriptedAgent(pick=i) for i in range(3)]
        panel = run_panel(env, agents, 5, np.random.default_rng(0))
        assert panel["t"].shape == (5,)
        assert panel["states"].shape == (5, 3, 2)
        assert panel["actions"].shape == (5, 3, 2)
        assert panel["actions"][:, :, 0] == pytest.approx(np.tile(ACTIONS[:, 0], (5, 1)))
        assert all(len(a.observations) == 5 for a in agents)

    def test_per_agent_start_states(self):
        env = ScriptedEnv()
        agents = [ScriptedAgent() for _ in range(2)]
        panel = run_panel(
            env, agents, 3, np.random.default_rng(0), states=[(1.0, 0.0), (1.0, 10.0)]
        )
        assert panel["states"][:, 0, 1] == pytest.approx([0.0, 1.0, 2.0])
        assert panel["states"][:, 1, 1] == pytest.approx([10.0, 11.0, 12.0])


class TestSimulatePanel:
    def test_cross_section_handles_death_and_rebirth(self):
        p = ConsumptionSavingsParameters(
            initial_wealth=4.0,
            productivity=PermanentProductivity([1.0, 2.0]),
            death=ConstantHazard(0.25),
        )
        env = ConsumptionSavingsEnvironment(
            p, wealth_grid=np.linspace(0.1, 10.0, 20), n_consumption=15
        )
        vfi = VFIAgent(env).fit()
        pop = simulate_panel(env, vfi, n_agents=40, T=12, z_seed=1, death_seed=2)
        assert pop["x"].shape == (12, 40)
        assert pop["actions"].shape == (12, 40, 1)
        assert np.all(pop["x"][0] == 4.0)
        dead_next = pop["death"][1:]
        assert dead_next.any()
        assert np.all(pop["x"][1:][dead_next] == 4.0)
