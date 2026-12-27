r"""ExperienceReasoningAgent: the glue, checked against a real GPBelief and a fake world.

The agent owns no math, so what is tested here is wiring — that a period runs in the right
order and that nothing moves the belief except the two things that should.

The reasoning fixtures use the 1-D toy the belief tests use: three points a length-scale
apart under an RBF kernel, where the contrast spectrum and the effect of a bought signal are
computable by hand.

    X_Q = (0, 1, 2),  Q_TRUE = (1, 2, 5)

Signal noise that cuts lam to theta:  sigma^2 = lam theta / (lam - theta); filing that signal
drives the active eigenvalue down to exactly theta and leaves the others alone, so total
contrast uncertainty falls by exactly lam_0 - theta.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from firm_learning_reasoning.belief.gp import GPBelief, GPBeliefParameters
from firm_learning_reasoning.belief.kernels import RBFKernel
from firm_learning_reasoning.economic_agents.experience_reasoning_agent import (
    ExperienceReasoningAgent,
)
from firm_learning_reasoning.environment.menu import Menu
from firm_learning_reasoning.reasoning.planner import Planner

pytestmark = pytest.mark.reasoning

X_Q = np.array([[0.0], [1.0], [2.0]])
Q_TRUE = np.array([1.0, 2.0, 5.0])


class FakeOracle:
    """The truth as a callable, wrapped in the Oracle contract.

    The agent only ever asks for ``w' Q`` plus the noise its plan priced, so a test oracle is
    just the ``q_fn`` the world is supposed to hold.
    """

    def __init__(self, q_fn):
        self.q_fn = q_fn

    def query(self, X, W, noise, rng):
        q = np.ravel(self.q_fn(X))
        r = np.atleast_2d(W) @ q + rng.normal(0.0, np.sqrt(noise))
        return float(r[0]) if np.ndim(W) == 1 else r


class FakeEnv:
    """A 1-D world where the first coordinate of the action IS the feature."""

    def __init__(self, points=X_Q, measures=None):
        self.points = np.asarray(points, float).reshape(-1, 1)
        self.measures = (
            np.ones(len(self.points)) if measures is None else np.asarray(measures, float)
        )
        self.p = SimpleNamespace(initial_wealth=1.0)
        self.x_grid = np.linspace(0.0, 2.0, 5)
        self.stepped = 0

    def menu(self, state):
        actions = np.column_stack([self.points[:, 0], np.zeros(len(self.points))])
        return Menu(state=state, actions=actions, measures=self.measures, points=self.points)

    def featurize(self, *, state, actions):
        return np.atleast_2d(actions)[:, :1]

    def gp_target(self, *, state, action, reward):
        return reward

    def next_x(self, *, z, x, actions):
        return np.atleast_2d(actions)[:, 0]

    def step(self, *, state, action, rng=None):
        self.stepped += 1  # the agent must never call this
        return state


def make_gp(gamma=0.0, prior_mean_fn=None):
    return GPBelief(
        gamma,
        GPBeliefParameters(RBFKernel(1.0, [1.0]), sigma_n=1e-6),
        input_dim=1,
        prior_mean_fn=prior_mean_fn,
    )


def make_agent(kappa=1.0, h=1.0, *, gp=None, env=None, oracle=None, quiet=True):
    r"""Agent on the toy world. ``quiet`` stubs out the answer noise so signals land exactly."""
    agent = ExperienceReasoningAgent(
        env or FakeEnv(), gp or make_gp(), Planner(kappa=kappa, h=h), oracle, seed=0
    )
    if quiet:
        agent.rng = SimpleNamespace(normal=lambda loc, scale: 0.0, choice=lambda n, p=None: 0)
    return agent


class TestBuy:
    """Buying a priced contrast: one oracle answer in, one functional observation out."""

    def _setup(self, kappa=1.0, h=1.0):
        gp = make_gp()
        agent = make_agent(kappa, h, gp=gp, oracle=FakeOracle(lambda X: Q_TRUE))
        _, S0 = gp.predict_full(X_Q)
        lam, psi = agent.planner.spectrum(S0, np.ones(3), return_vectors=True)
        return agent, gp, S0, lam, psi

    def test_one_active_direction_lands_on_theta(self):
        """Make theta be between lam[0] and lam[1], check that the agent buys exactly one
        noisy observation into the GP.

        Noise is equal to lam0 theta/(lam0 - theta), and is stored in the GP.

        Total contrast uncertainty falls by exactly lam0 - theta."""
        agent, gp, S0, lam, psi = self._setup()
        theta = 0.5 * (lam[0] + lam[1])  # theta inbetween lam[0] and lam[1]
        signals = agent.planner._signals(lam, psi, theta, np.ones(3))
        assert agent._query_oracle(X_Q, signals) == 1  # one active direction
        assert len(gp.r) == 1  # one observation added to GP
        assert gp.sigma_sq[0] == pytest.approx(
            lam[0] * theta / (lam[0] - theta)
        )  # noise of observation is equal to lam0 theta/(lam0 - theta)
        assert gp.r[0] == pytest.approx(
            psi[:, 0] @ Q_TRUE
        )  # observation matches projection of true Q onto active direction
        assert abs(gp.W[0].sum()) < 1e-12  # weights of the observation sum to zero, it is contrast
        _, S1 = gp.predict_full(X_Q)  # posterior covariance after adding the observation
        lam1 = agent.planner.spectrum(S1, np.ones(3))  # spectrum of the new posterior covariance
        assert lam1[0] == pytest.approx(theta)  # top contrast eigenvalue equals theta
        assert lam1[1] == pytest.approx(lam[1])  # other eigenvalue unchanged
        assert lam1.sum() == pytest.approx(
            lam.sum() - (lam[0] - theta)
        )  # total contrast uncertainty falls by exactly lam0 - theta

    def test_two_active_directions(self):
        """Same as previous test but with two active directions instead of one."""
        agent, gp, S0, lam, psi = self._setup()
        theta = 0.5 * lam[1]  # theta below both eigenvalues
        signals = agent.planner._signals(lam, psi, theta, np.ones(3))
        assert agent._query_oracle(X_Q, signals) == 2  # we get two signals
        assert gp.sigma_sq == pytest.approx(
            lam * theta / (lam - theta)
        )  # noise is lam_i * theta / (lam_i - theta) for each active direction
        lam1 = agent.planner.spectrum(gp.predict_full(X_Q)[1], np.ones(3))
        assert lam1 == pytest.approx([theta, theta])  # both eigenvalues are cut down to theta

    def test_one_block_equals_one_by_one(self):
        """Filing all signals in one add_functional call gives the same posterior as one call each."""
        agent, gp, S0, lam, psi = self._setup()
        signals = agent.planner._signals(lam, psi, 0.5 * lam[1], np.ones(3))
        assert len(signals) >= 2
        agent._query_oracle(X_Q, signals)
        seq_agent, seq_gp, *_ = self._setup()
        for s in signals:
            r = seq_agent.oracle.query(X_Q, s.w, s.noise, seq_agent.rng)
            seq_gp.add_functional(X_m=X_Q, W_m=s.w, r_m=r, sigma_sq_m=s.noise)
        mean, cov = gp.predict_full(X_Q)
        seq_mean, seq_cov = seq_gp.predict_full(X_Q)
        assert mean == pytest.approx(seq_mean, abs=1e-8)
        assert cov == pytest.approx(seq_cov, abs=1e-8)

    def test_nothing_active(self):
        """Trivial edge case: no reasoning occurs because theta > all eigenvalues."""
        agent, gp, S0, lam, psi = self._setup()
        signals = agent.planner._signals(lam, psi, lam[0] + 1.0, np.ones(3))
        assert agent._query_oracle(X_Q, signals) == 0
        assert len(gp.r) == 0

    def test_mean_moves_along_bought_direction(self):
        """Posterior mean = prior + S0 v (y - v'm) / (lam0 + sigma^2) with y = v'Q_TRUE."""
        agent, gp, S0, lam, psi = self._setup()
        theta = 0.5 * (lam[0] + lam[1])
        v = psi[:, 0]
        m0 = gp.predict(X_Q)
        agent._query_oracle(X_Q, agent.planner._signals(lam, psi, theta, np.ones(3)))
        s2 = lam[0] * theta / (lam[0] - theta)
        expect = m0 + S0 @ v * (v @ Q_TRUE - v @ m0) / (lam[0] + s2)
        assert np.allclose(gp.predict(X_Q), expect)


class TestAct:
    KAPPA, H = 0.3, 2.0
    POINTS = np.linspace(0, 3, 7)[:, None]

    def _setup(self, **kw):
        gp = make_gp(prior_mean_fn=lambda X: np.sin(np.ravel(X)))
        env = FakeEnv(points=self.POINTS)
        oracle = FakeOracle(lambda X: np.sin(np.ravel(X)))
        return make_agent(self.KAPPA, self.H, gp=gp, env=env, oracle=oracle, **kw)

    def test_full_period_is_self_consistent(self):
        """One call to act() solves, buys, and re-prices; the water-filling identities all
        hold against the belief the agent is actually left holding."""
        agent = self._setup()
        planner, gp, ones = agent.planner, agent.belief, np.ones(len(self.POINTS))
        _, S0 = gp.predict_full(self.POINTS)
        lam = planner.spectrum(S0, ones)

        menu, decision = agent.act((1.0, 1.0))
        assert 0.0 < decision.plan.delta < np.inf
        th = planner.theta(decision.plan.delta, lam)
        assert th is not None and np.isfinite(th)
        assert decision.plan.theta == pytest.approx(th)

        n_bought = len(gp.r)
        assert n_bought == len(decision.plan.signals) == np.count_nonzero(lam > th)
        assert n_bought <= decision.plan.delta / self.KAPPA

        lam1 = planner.spectrum(gp.predict_full(self.POINTS)[1], ones)
        V_post = lam1.sum()
        assert V_post == pytest.approx(np.minimum(lam, th).sum(), rel=1e-6)
        assert th / V_post == pytest.approx(self.KAPPA / decision.plan.delta, rel=1e-6)

        # certainty equivalence: choose on the POSTERIOR mean at the SAME temperature
        assert decision.probs == pytest.approx(
            planner.softmax(gp.predict(menu.points), decision.plan.delta, menu.measures)
        )

    def test_pre_reasoning_probabilities_sit_on_the_entropy_floor(self):
        """Before anything is bought, H(pi) = ln(h V_post): that identity is what picks
        delta, and act(reason=False) is the plan the planner returned untouched."""
        agent = self._setup()
        planner, ones = agent.planner, np.ones(len(self.POINTS))
        _, S0 = agent.belief.predict_full(self.POINTS)
        lam = planner.spectrum(S0, ones)
        _, decision = agent.act((1.0, 1.0), reason=False)
        V_post = float(np.minimum(lam, planner.theta(decision.plan.delta, lam)).sum())
        assert planner.entropy(decision.probs, ones) == pytest.approx(
            np.log(self.H * V_post), rel=1e-6
        )

    def test_reason_false_leaves_the_belief_untouched(self):
        agent = self._setup()
        _, decision = agent.act((1.0, 1.0), reason=False)
        assert decision.plan.signals != ()  # the plan still prices them
        assert len(agent.belief.r) == 0  # they are just never bought

    def test_experience_only_tracks_the_oracle_both_ways(self):
        """The property is derived, so it follows the oracle in both directions rather than
        being a second switch that can fall out of sync with it."""
        agent = self._setup()
        assert agent.experience_only is False
        oracle = agent.oracle
        agent.oracle = None
        assert agent.experience_only is True
        agent.oracle = oracle
        assert agent.experience_only is False

    def test_experience_only_agent_still_learns_from_experience(self):
        """Reasoning off is not learning off: the agent buys nothing but still files what it
        lives through, which is the whole point of the experience-only ablation."""
        agent = self._setup()
        agent.oracle = None
        menu, _ = agent.act((1.0, 1.0))
        assert len(agent.belief.r) == 0  # nothing reasoned
        agent.observe((1.0, 1.0), menu.actions[0], 0.7, (1.0, 1.0))
        assert len(agent.belief.r) == 1  # but experience still lands
        assert agent.experience_only is True

    def test_a_priced_out_planner_is_not_an_experience_only_agent(self):
        """h = 0 buys nothing either, but the agent still holds an oracle: the distinction
        the property draws is about the channel being available, not about it being used."""
        agent = make_agent(kappa=1.0, h=0.0, gp=make_gp(), oracle=FakeOracle(lambda X: Q_TRUE))
        _, decision = agent.act((1.0, 1.0))
        assert decision.plan.signals == () and len(agent.belief.r) == 0
        assert agent.experience_only is False

    def test_no_oracle_means_no_reasoning(self):
        """No oracle is how deliberation is switched off: the plan is solved and its signals
        are priced, but nothing is bought, so the belief never moves and the choice is the
        entropy-only policy the planner returned."""
        agent = self._setup()
        agent.oracle = None
        _, decision = agent.act((1.0, 1.0))
        assert decision.plan.signals != ()
        assert len(agent.belief.r) == 0

        reference = self._setup()  # same seed, same prior, deliberation simply not run
        _, priced = reference.act((1.0, 1.0), reason=False)
        assert decision.plan.delta == pytest.approx(priced.plan.delta)
        assert decision.plan.theta == pytest.approx(priced.plan.theta)
        assert decision.probs == pytest.approx(priced.probs)

    def test_a_fake_oracle_files_exactly_the_planned_signals(self):
        """One bought signal per priced signal, each filed at the precision it was priced
        at — the belief holds the plan and nothing else."""
        agent = self._setup()
        _, decision = agent.act((1.0, 1.0))
        assert decision.plan.signals != ()
        assert len(agent.belief.r) == len(decision.plan.signals)
        assert agent.belief.sigma_sq == pytest.approx([s.noise for s in decision.plan.signals])
        for filed, priced in zip(agent.belief.W, decision.plan.signals):
            assert filed == pytest.approx(priced.w)

    def test_greedy_temperature_buys_nothing(self):
        """h = 0 removes the floor, so delta = 0 and there is nothing to reason about."""
        agent = make_agent(kappa=1.0, h=0.0, gp=make_gp(), oracle=FakeOracle(lambda X: Q_TRUE))
        _, decision = agent.act((1.0, 1.0))
        assert decision.plan.delta == 0.0 and decision.plan.signals == ()
        assert len(agent.belief.r) == 0

    def test_expected_does_not_reason(self):
        """A diagnostic swept across a grid must not move the object being plotted."""
        agent = self._setup()
        for w in (0.5, 1.0, 1.5):
            agent.expected((1.0, w))
        assert len(agent.belief.r) == 0

    def test_expected_is_the_probability_weighted_action(self):
        agent = self._setup()
        menu, decision = agent.act((1.0, 1.0), reason=False)
        assert agent.expected((1.0, 1.0)) == pytest.approx(decision.probs @ menu.actions)

    def test_greedy_is_the_argmax_of_the_posterior_mean(self):
        agent = self._setup()
        menu = agent.env.menu((1.0, 1.0))
        best = menu.actions[int(np.argmax(agent.belief.predict(menu.points)))]
        assert agent.greedy((1.0, 1.0)) == pytest.approx(best)
        assert len(agent.belief.r) == 0

    def test_policy_draws_a_row_of_the_menu(self):
        agent = self._setup(quiet=False)
        kp, bp = agent.policy((1.0, 1.0))
        assert (kp, bp) in [tuple(a) for a in agent.env.menu((1.0, 1.0)).actions]

    def test_fixed_point_uses_the_expected_action(self):
        """x' = kp in the toy world, so the rest point is the grid node closest to the
        expected k' — and finding it must not file anything."""
        agent = self._setup()
        og = agent.env.x_grid
        diffs = [abs(agent.expected((1.0, float(w)))[0] - float(w)) for w in og]
        assert agent.fixed_point(z=1.0) == pytest.approx(float(og[int(np.argmin(diffs))]))
        assert len(agent.belief.r) == 0


class TestObserve:
    def test_files_exactly_one_td_tuple(self):
        """x_dec = (s_t, a_t), x_out = (s_{t+1}, greedy a), weights (1, -gamma), y = reward."""
        gp = make_gp(gamma=0.5)
        env = FakeEnv()
        agent = make_agent(gp=gp, env=env)
        state, state_next = (1.0, 1.0), (1.0, 1.4)
        action = (2.0, 0.0)
        # the target is greedy under the belief as it stands BEFORE the tuple is filed
        greedy_next = env.menu(state_next).actions[int(np.argmax(gp.predict(env.points)))]

        agent.observe(state, action, reward=0.7, state_next=state_next)

        assert len(gp.r) == 1 and gp.r[0] == pytest.approx(0.7)
        assert gp.W == pytest.approx(np.array([[1.0, -0.5]]))  # (1, -gamma)
        assert gp.X_A == pytest.approx(np.array([[2.0], [greedy_next[0]]]))
        assert gp.sigma_sq[0] == pytest.approx(gp.sigma_n_sq)

    def test_does_not_advance_the_environment(self):
        """The driver owns the transition and hands state_next in; observe must not step."""
        env = FakeEnv()
        agent = make_agent(env=env)
        agent.observe((1.0, 1.0), (2.0, 0.0), reward=0.7, state_next=(1.0, 1.4))
        assert env.stepped == 0

    def test_outcome_point_tracks_the_belief(self):
        """The Q-learning target is greedy under the CURRENT belief, so pinning Q high at one
        menu point moves which outcome atom gets filed."""
        gp = make_gp(gamma=0.5)
        env = FakeEnv()
        agent = make_agent(gp=gp, env=env)
        gp.add_functional(np.array([[2.0]]), np.array([1.0]), r_m=10.0, sigma_sq_m=1e-8)
        agent.observe((1.0, 1.0), (0.0, 0.0), reward=0.7, state_next=(1.0, 1.4))
        assert gp.X_A[-1, 0] == pytest.approx(2.0)  # the point the belief now likes best


class TestAgainstTheRealEnvironment:
    """One wiring check against the actual entrepreneur world, not a fake.

    Everything above pins a layer in isolation; this pins that the layers fit: the menu the
    environment builds is the menu the planner prices, the oracle speaks the same feature
    rows, and one period of the driver's loop moves net worth the way the environment says.
    """

    @staticmethod
    def build(kappa=0.5, h=0.5):
        from firm_learning_reasoning.belief.priors import VFIPrior
        from firm_learning_reasoning.economic_agents.vfi import VFIAgent
        from firm_learning_reasoning.environment.elements import (
            CRRA,
            CapitalCobbDouglas,
            ConstantHazard,
            PermanentProductivity,
        )
        from firm_learning_reasoning.environment.entrepreneur import (
            EntrepreneurEnvironment,
            EntrepreneurParameters,
        )
        from firm_learning_reasoning.reasoning.oracle import VFIOracle

        p = EntrepreneurParameters(
            initial_wealth=3.0,
            utility=CRRA(1.0),
            production=CapitalCobbDouglas(0.33),
            productivity=PermanentProductivity([1.0]),
            death=ConstantHazard(0.01),
        )
        env = EntrepreneurEnvironment(
            p,
            wealth_grid=np.linspace(0.5, 8.0, 12),
            k_grid=np.linspace(1e-3, 8.0, 8),
            b_grid=np.linspace(-8.0, 6.0, 8),
        )
        vfi = VFIAgent(env)  # unfitted: V is the autarky value, and that is fine
        gp = GPBelief(
            gamma=p.effective_discount,
            gp_params=GPBeliefParameters(RBFKernel(2.0, [0.5, 4.0, 4.0, 4.0]), sigma_n=0.05),
            prior_mean_fn=VFIPrior(vfi),
            input_dim=4,
        )
        agent = ExperienceReasoningAgent(
            env, gp, Planner(kappa=kappa, h=h), VFIOracle(vfi, env), seed=0
        )
        return env, agent

    def test_one_period_buys_signals_and_chooses_a_feasible_action(self):
        env, agent = self.build()
        menu, decision = agent.act((1.0, 3.0))
        assert len(menu) > 1 and np.all(menu.measures > 0)
        assert decision.probs == pytest.approx(decision.probs.clip(0), abs=0)
        assert decision.probs.sum() == pytest.approx(1.0)
        assert len(agent.belief.r) == len(
            decision.plan.signals
        )  # exactly the plan's signals were filed
        kp, bp = menu.actions[int(np.argmax(decision.probs))]
        assert np.all(env.feasible(wealth=3.0, kp=kp, bp=bp))

    def test_an_episode_moves_net_worth_the_way_the_environment_says(self):
        from firm_learning_reasoning.driver import run_episode

        env, agent = self.build()
        T = 4
        path = run_episode(env, agent, T, np.random.default_rng(0), state=(1.0, 3.0))
        z, wealth = path["states"][:, 0], path["states"][:, 1]
        kp, bp = path["actions"][:, 0], path["actions"][:, 1]
        wn = np.ravel(env.next_wealth(kp=kp[:-1], bp=bp[:-1], z=z[:-1]))
        assert wealth[1:] == pytest.approx(wn)
        # one TD tuple per period, plus whatever the plans bought
        assert len(agent.belief.r) == T + int(path["n_signals"].sum())

    def test_reasoning_tapers_as_the_belief_sharpens(self):
        """Signals are bought against uncertainty, so a run cannot keep buying the maximum."""
        from firm_learning_reasoning.driver import run_episode

        env, agent = self.build()
        path = run_episode(env, agent, 6, np.random.default_rng(0), state=(1.0, 3.0))
        assert path["n_signals"][0] > 0
        assert path["n_signals"][-1] <= path["n_signals"][0]


class TestDomainAgnosticEnvironment:
    """A minimal Environment subclass with 1D scalar state and 1D action (no capital/debt/p)."""

    def test_minimal_custom_environment_runs_end_to_end(self):
        from firm_learning_reasoning.driver import run_episode
        from firm_learning_reasoning.environment import Environment

        class PricingEnv(Environment):
            def __init__(self):
                self._prices = np.linspace(1.0, 5.0, 5)[:, None]
                self._measures = np.ones(5)

            @property
            def discount(self) -> float:
                return 0.9

            @property
            def action_dim(self) -> int:
                return 1

            @property
            def feature_dim(self) -> int:
                return 2

            def initial_state(self, *, rng=None):
                return 2.0

            def action_quadrature(self, state):
                return self._prices, self._measures

            def featurize(self, *, state, actions):
                actions = np.atleast_2d(actions)
                return np.column_stack([np.full(len(actions), state), actions[:, 0]])

            def reward(self, *, state, action):
                p = float(np.ravel(action)[0])
                return -((p - state) ** 2)

            def step(self, *, state, action, rng=None):
                return float(state)

        env = PricingEnv()
        gp = GPBelief(
            gamma=env.discount,
            gp_params=GPBeliefParameters(RBFKernel(1.0, [1.0, 1.0]), sigma_n=0.05),
            input_dim=2,
        )
        agent = ExperienceReasoningAgent(env, gp, Planner(kappa=0.5, h=1.0), oracle=None, seed=0)
        path = run_episode(env, agent, 4, np.random.default_rng(0))
        assert path["states"].shape == (4,)
        assert path["actions"].shape == (4, 1)
        assert agent.greedy(2.0).shape == (1,)
        assert agent.expected(2.0).shape == (1,)
        assert agent.policy(2.0).shape == (1,)
        assert len(gp.r) == 4
