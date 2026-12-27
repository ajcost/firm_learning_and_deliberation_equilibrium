"""Tests for the Planner: the pure deliberation solve, on a mesh.

Every hand calculation below uses the same covariance matrix and its contrast spectrum,
on a UNIT mesh (areas = 1, so W = I and the weighted formulas collapse to the plain ones).

          | 4  2  0 |                     | 2/3  -1/3  -1/3 |
    SIG = | 2  4  2 |     P = I - 11'/3 = |-1/3   2/3  -1/3 |
          | 0  2  4 |                     |-1/3  -1/3   2/3 |

                1  |  20  -4  -16 |
    P SIG P  = --- | -4   8   -4  |
                9  | -16  -4   20 |

with eigenpairs

    lam_1 = 4     v_1 = (1,  0, -1) / sqrt(2)
    lam_2 = 4/3   v_2 = (1, -2,  1) / sqrt(6)
    lam_3 = 0     v_3 = (1,  1,  1) / sqrt(3)

Checks:  tr SIG = 12,  1'SIG 1 = 20,  V = tr(P SIG P) = 12 - 20/3 = 16/3 = 4 + 4/3.

Water level.  theta solves  delta/kappa = sum_i min(1, lam_i / theta):
    delta/kappa = 1.5 :  k=0 -> theta = (16/3)/1.5 = 3.56, needs theta >= 4, reject
                         k=1 -> theta = (4/3)/(1.5-1) = 8/3,  4 > 8/3 >= 4/3, accept
                         V_post = 8/3 + 4/3 = 4,  theta/V_post = 2/3 = kappa/delta
    delta/kappa = 0.5 :  k=0 -> theta = 32/3 > 4, nothing active, V_post = V_E = 16/3
    delta/kappa >= 2  :  no solution (m <= delta/kappa < n is required)

Signal noise that cuts lam to theta:  sigma^2 = lam theta / (lam - theta)
    lam = 4,   theta = 8/3 -> sigma^2 = 8       (check: 4*8/(4+8) = 8/3)
    lam = 4,   theta = 1   -> sigma^2 = 4/3
    lam = 4/3, theta = 1   -> sigma^2 = 4

Choice stage.  Q2 = (0, ln 3):  softmax(Q2, 1) = (1/4, 3/4),
    H_STAR = -(1/4 ln 1/4 + 3/4 ln 3/4) = 0.5623,  so a floor of H_STAR pins delta = 1.
    softmax(Q2, 2) = (1, sqrt3)/(1 + sqrt3).

Off the unit mesh (Prop 8) every formula carries the cell areas Delta_j, and the tests at the
bottom pin the two properties that buys: areas = 1 reproduces the formulas above exactly
(Prop 9), and rescaling every area by a common factor leaves the plan alone.
"""

import numpy as np
import pytest

from firm_learning_reasoning.reasoning.planner import Plan, Planner, Signal

pytestmark = pytest.mark.reasoning

SIG = np.array([[4.0, 2.0, 0.0], [2.0, 4.0, 2.0], [0.0, 2.0, 4.0]])
LAM = np.array([4.0, 4.0 / 3.0])
TILT = np.array([1.0, 0.0, -1.0]) / np.sqrt(2)
CURV = np.array([1.0, -2.0, 1.0]) / np.sqrt(6)
Q2 = np.array([0.0, np.log(3.0)])
H_STAR = -(0.25 * np.log(0.25) + 0.75 * np.log(0.75))

U3, U2 = np.ones(3), np.ones(2)  # unit mesh: Delta_j = 1


def make_planner(kappa=1.0, h=1.0):
    return Planner(kappa=kappa, h=h)


class TestPolicyPrimitives:
    def test_softmax_by_hand(self):
        """p_i = e^{q_i/d} / sum. q = (0, ln 3), d = 1: (1, 3)/4. d = 2: (1, sqrt3)/(1 + sqrt3)."""
        P = make_planner()
        assert P.softmax(Q2, 1.0, U2) == pytest.approx([0.25, 0.75])
        r = np.sqrt(3.0)
        assert P.softmax(Q2, 2.0, U2) == pytest.approx([1 / (1 + r), r / (1 + r)])

    def test_softmax_shift_invariance_and_limits(self):
        """Adding a constant to q changes nothing."""
        P = make_planner()
        q = np.array([0.3, -1.2, 2.0])
        assert np.allclose(P.softmax(q, 0.7, U3), P.softmax(q + 100.0, 0.7, U3))
        assert np.allclose(P.softmax(q, 1e-9, U3), [0.0, 0.0, 1.0])
        assert np.allclose(P.softmax(q, 1e9, U3), np.full(3, 1 / 3), atol=1e-8)

    def test_entropy_by_hand(self):
        """Uniform on N: ln N. Point mass: 0. (1/4, 3/4): H_STAR."""
        P = make_planner()
        assert P.entropy(np.full(4, 0.25), np.ones(4)) == pytest.approx(np.log(4.0))
        assert P.entropy(np.array([1.0, 0.0, 0.0]), U3) == pytest.approx(0.0)
        assert P.entropy(np.array([0.25, 0.75]), U2) == pytest.approx(H_STAR)

    def test_greedy_ties_share_mass(self):
        P = make_planner()
        assert np.allclose(P.greedy(np.array([1.0, 3.0, 2.0]), U3), [0, 1, 0])
        assert np.allclose(P.greedy(np.array([3.0, 3.0, 2.0]), U3), [0.5, 0.5, 0])


class TestSpectrum:
    def test_contrast_trace_by_hand(self):
        """V = tr(P S P) = tr S - 1'S1 / N = 12 - 20/3 = 16/3"""
        assert make_planner().contrast_trace(SIG, U3) == pytest.approx(16.0 / 3.0)

    def test_spectrum_eigenpairs_by_hand(self):
        """P S P has eigenvalues 4 (tilt), 4/3 (curvature), 0 (level, dropped): N-1 returned,
        descending, and every eigenvector sums to zero (it lives in 1-perp)."""
        P = make_planner()
        lam, V = P.spectrum(SIG, U3, return_vectors=True)
        assert lam == pytest.approx(LAM)
        assert abs(abs(V[:, 0] @ TILT) - 1.0) < 1e-10
        assert abs(abs(V[:, 1] @ CURV) - 1.0) < 1e-10
        assert np.allclose(V.sum(axis=0), 0.0)
        # check the spectral theorem: sum of eigenvalues should equal the contrast trace
        assert lam.sum() == pytest.approx(P.contrast_trace(SIG, U3))

    def test_spectrum_identity_and_degenerate(self):
        """Sigma = I_3: P I P = P has eigenvalues (1, 1, 0) -> [1, 1]. N < 2 -> empty."""
        P = make_planner()
        assert P.spectrum(np.eye(3), U3) == pytest.approx([1.0, 1.0])
        assert P.spectrum(np.eye(1), np.ones(1)).size == 0

    def test_spectrum_sum_equals_contrast_trace_random(self):
        """Random 6x6 matrix: sum of eigenvalues should equal the contrast trace.
        Verification of the spectral decomposition for a random 6x6 matrix.
        """
        rng = np.random.default_rng(0)
        A = rng.normal(size=(6, 6))
        S = A @ A.T
        P = make_planner()
        lam = P.spectrum(S, np.ones(6))
        assert lam.sum() == pytest.approx(P.contrast_trace(S, np.ones(6)))
        assert lam.size == 5 and np.all(np.diff(lam) <= 0)


class TestFloorAndTheta:
    def test_floor_by_hand(self):
        """floor = ln(h V) = ln(2 * 16/3). h = 0 or V = 0 -> -inf."""
        assert make_planner(h=2.0).floor(LAM) == pytest.approx(np.log(32.0 / 3.0))
        assert make_planner(h=0.0).floor(LAM) == -np.inf
        assert make_planner(h=2.0).floor(np.zeros(0)) == -np.inf

    def test_theta_worked_example(self):
        """delta/kappa = 1.5. k = 0 gives theta = (16/3)/1.5 = 3.56 but needs theta >= 4: reject.
        k = 1 gives theta = (4/3)/(1.5 - 1) = 8/3 with 4 > 8/3 >= 4/3: accept."""
        assert make_planner(kappa=1.0).theta(1.5, LAM) == pytest.approx(8.0 / 3.0)

    def test_theta_no_reasoning_regime(self):
        """delta/kappa = 0.5 < 1: k = 0, theta = (16/3)/0.5 = 32/3 > 4, so nothing is active
        and V_post = V_E = 16/3. Identity check: theta * delta/kappa = 16/3."""
        th = make_planner(kappa=1.0).theta(0.5, LAM)
        assert th == pytest.approx(32.0 / 3.0)
        assert np.minimum(LAM, th).sum() == pytest.approx(16.0 / 3.0)
        assert th * 0.5 == pytest.approx(16.0 / 3.0)

    def test_theta_none_when_all_directions_would_be_bought(self):
        """m <= delta/kappa < n is required; delta/kappa >= n has no solution."""
        assert make_planner(kappa=1.0).theta(2.0, LAM) is None
        assert make_planner(kappa=1.0).theta(5.0, LAM) is None
        assert make_planner(kappa=1.0).theta(1.0, np.zeros(0)) is None

    def test_theta_is_infinite_at_zero_temperature(self):
        """delta <= 0 buys nothing: the water level sits above every eigenvalue."""
        assert make_planner(kappa=1.0).theta(0.0, LAM) == np.inf
        assert make_planner(kappa=1.0).theta(-1.0, LAM) == np.inf
        assert make_planner(kappa=1.0)._signals(LAM, np.eye(3, 2), np.inf, U3) == ()

    @pytest.mark.parametrize("delta", [0.2, 0.7, 1.0, 1.3, 1.6, 1.95])
    def test_theta_satisfies_defining_identity(self, delta):
        """Check solve for theta given delta is correct. Both identities involving theta should hold.

        delta/kappa = sum_i min(1, lam_i / theta), and V_post/theta = delta/kappa.

        Check for several values of delta.
        """
        th = make_planner(kappa=1.0).theta(delta, LAM)
        assert np.minimum(1.0, LAM / th).sum() == pytest.approx(delta)
        assert np.minimum(LAM, th).sum() / th == pytest.approx(delta)

    def test_theta_depends_on_delta_over_kappa(self):
        assert make_planner(kappa=2.0).theta(3.0, LAM) == pytest.approx(
            make_planner(kappa=1.0).theta(1.5, LAM)
        )


class TestSignals:
    """The planner prices the contrasts; it never asks or files them."""

    def test_signal_noise_and_weights_by_hand(self):
        """theta between lam_0 and lam_1: one active direction, sigma^2 = lam0 th/(lam0 - th),
        weights are the eigenvector itself on a unit mesh and sum to zero (a contrast)."""
        P = make_planner()
        lam, psi = P.spectrum(SIG, U3, return_vectors=True)
        theta = 0.5 * (lam[0] + lam[1])
        (sig,) = P._signals(lam, psi, theta, U3)
        assert sig.noise == pytest.approx(lam[0] * theta / (lam[0] - theta))
        assert abs(abs(sig.w @ TILT) - 1.0) < 1e-10
        assert abs(sig.w.sum()) < 1e-12

    def test_two_active_directions_priced_independently(self):
        """theta below both eigenvalues: two signals, each priced to land on theta."""
        P = make_planner()
        lam, psi = P.spectrum(SIG, U3, return_vectors=True)
        theta = 0.5 * lam[1]
        sigs = P._signals(lam, psi, theta, U3)
        assert len(sigs) == 2
        assert [s.noise for s in sigs] == pytest.approx(lam * theta / (lam - theta))

    def test_nothing_active(self):
        """Trivial edge case: no signals because theta is above every eigenvalue."""
        P = make_planner()
        lam, psi = P.spectrum(SIG, U3, return_vectors=True)
        assert P._signals(lam, psi, lam[0] + 1.0, U3) == ()


class TestSolve:
    def test_all_actions_tied_reasoning_active(self):
        """Tests tied actions with active reasoning.

        Q = (0, 0, 0) for all actions, kappa = 1.0, h = 1.0. Tied actions result in a uniform
        softmax distribution.

        p(delta) = 1 / 3  for each action. H(delta) = -sum(p * log(p)) = 3 * (1/3 * log(3)) = log(3)

        f(delta) = H(delta) - ln(h V_post(delta)) = log(3) - ln(h V_post(delta))

        Contrast eigenvalues of SIG = (4, 4/3) => V_post = theta + 4/3 => theta = 5/3
        => delta = kappa * V_post / theta = 1.8
        """
        P = make_planner(kappa=1.0, h=1.0)
        decision = P.solve(np.zeros(3), SIG, U3)
        # assert that the softmax distribution is uniform for tied actions
        assert np.allclose(decision.probs, np.full(3, 1 / 3))
        assert decision.plan.delta == pytest.approx(
            1.8, rel=1e-6
        )  # assert that the computed delta = 1.8
        th = P.theta(decision.plan.delta, LAM)
        assert th == pytest.approx(5.0 / 3.0, rel=1e-6)  # assert that the computed theta = 5/3
        assert decision.plan.theta == pytest.approx(5.0 / 3.0, rel=1e-6)
        assert np.minimum(LAM, th).sum() == pytest.approx(3.0, rel=1e-6)
        assert len(decision.plan.signals) == 1  # only the tilt direction is above the water level

    def test_experience_only_two_actions(self):
        """Double check experience only behavior for two actions.

        q = (0, ln3), Sigma = np.eye(2) (uncorrelated two-action scenario) Contrast trace
        = 2 - 1 = 1.

        Floor: ln(h V_E) = ln(e^{H_STAR} * 1) = H_STAR.

        Softmax of Q2 at delta = 1 matches the floor H_STAR. So we expect delta = 1 and the
        corresponding softmax p = [0.25, 0.75].
        """
        P = make_planner(kappa=0.0, h=np.exp(H_STAR))  # kappa = 0 turns off reasoning
        decision = P.solve(Q2, np.eye(2), U2)
        assert decision.plan.delta == pytest.approx(1.0, rel=1e-6)
        assert decision.probs == pytest.approx([0.25, 0.75], rel=1e-6)
        assert decision.plan.signals == ()

    def test_reasoning_active_but_not_worth_buying(self):
        """Test above scenario with reasoning active but not worth buying. We should get
        the experience-only solution back.
        """
        P = make_planner(kappa=2.0, h=np.exp(H_STAR))
        decision = P.solve(Q2, np.eye(2), U2)
        assert decision.plan.delta == pytest.approx(1.0, rel=1e-6)
        assert decision.probs == pytest.approx([0.25, 0.75], rel=1e-6)
        assert P.theta(decision.plan.delta, np.array([1.0])) == pytest.approx(2.0, rel=1e-6)
        assert decision.plan.signals == ()  # theta = 2 sits above lam = 1

    def test_greedy_exits_with_reasoning_on(self):
        """Check that reasoning is active but the policy still goes greedy (delta = 0) under
        certain conditions. Reasoning is active (kappa > 0, h > 0). V_E = 0 (no confusion:
        Sigma = 0); h V_E <= m (floor ln(h V_E) <= ln m).
        """
        decision = make_planner(kappa=1.0, h=1.0).solve(Q2, np.zeros((2, 2)), U2)
        assert decision.plan.delta == 0.0 and np.allclose(decision.probs, [0.0, 1.0])

        decision = make_planner(kappa=1.0, h=1e-3).solve(Q2, np.eye(2), U2)
        assert decision.plan.delta == 0.0 and np.allclose(decision.probs, [0.0, 1.0])

        decision = make_planner(kappa=1.0, h=1.0).solve(np.zeros(2), np.eye(2), U2)
        assert decision.plan.delta == 0.0 and np.allclose(decision.probs, [0.5, 0.5])

    def test_reasoning_switches_off_through_kappa_and_h(self):
        """Deliberation is on iff kappa > 0 and h > 0; the planner carries both switches, so
        there is no separate `experience_only` flag any more."""
        on = make_planner(kappa=1.0, h=1.0).solve(np.zeros(3), SIG, U3)
        assert on.plan.signals != () and on.plan.delta == pytest.approx(1.8, rel=1e-6)
        # kappa = 0: nothing to price, so the entropy floor alone sets delta
        off = make_planner(kappa=0.0, h=np.exp(H_STAR)).solve(Q2, np.eye(2), U2)
        assert off.plan.signals == () and off.plan.delta == pytest.approx(1.0, rel=1e-6)
        # h = 0: no floor at all, so choice is greedy
        greedy_decision = make_planner(kappa=1.0, h=0.0).solve(Q2, SIG[:2, :2], U2)
        assert greedy_decision.plan.delta == 0.0 and greedy_decision.plan.signals == ()

    def test_full_period_is_self_consistent(self):
        """The solved (delta, theta) pair satisfies both defining identities at once."""
        kappa, h = 0.3, 2.0
        P = make_planner(kappa=kappa, h=h)
        rng = np.random.default_rng(11)
        A = rng.normal(size=(7, 7))
        Sigma = A @ A.T
        q = np.sin(np.linspace(0, 3, 7))
        decision = P.solve(q, Sigma, np.ones(7))
        assert 0.0 < decision.plan.delta < np.inf

        lam = P.spectrum(Sigma, np.ones(7))
        th = P.theta(decision.plan.delta, lam)
        assert th is not None and np.isfinite(th)
        V_post = float(np.minimum(lam, th).sum())
        assert P.entropy(decision.probs, np.ones(7)) == pytest.approx(np.log(h * V_post), rel=1e-6)
        assert len(decision.plan.signals) == np.count_nonzero(lam > th)
        assert len(decision.plan.signals) <= decision.plan.delta / kappa
        assert th / V_post == pytest.approx(kappa / decision.plan.delta, rel=1e-6)


class TestMeshWeighting:
    """Prop 8 (areas enter every formula) and Prop 9 (a unit mesh gives back the old ones)."""

    @staticmethod
    def _old_softmax(q, delta):
        z = q / max(float(delta), 1e-300)
        p = np.exp(z - z.max())
        return p / p.sum()

    @staticmethod
    def _old_entropy(p):
        return float(-np.sum(p * np.log(np.maximum(p, 1e-300))))

    @staticmethod
    def _old_contrast_trace(Sigma):
        N = Sigma.shape[0]
        return float(np.trace(Sigma) - Sigma.sum() / N)

    @staticmethod
    def _old_spectrum(Sigma):
        N = Sigma.shape[0]
        Sc = Sigma - Sigma.mean(0, keepdims=True) - Sigma.mean(1, keepdims=True) + Sigma.mean()
        w, V = np.linalg.eigh(Sc)
        order = np.argsort(w)[::-1]
        return np.maximum(w[order], 0.0)[: N - 1], V[:, order][:, : N - 1]

    def test_unit_mesh_reproduces_the_counting_measure_formulas(self):
        """areas = 1 => W = I, P_W = I - 11'/N, and every planner method collapses onto the
        formula it replaced."""
        rng = np.random.default_rng(3)
        A = rng.normal(size=(5, 5))
        Sigma = A @ A.T
        q = rng.normal(size=5)
        ones = np.ones(5)
        P = make_planner(kappa=0.4, h=1.5)

        assert P.softmax(q, 0.8, ones) == pytest.approx(self._old_softmax(q, 0.8))
        assert P.entropy(self._old_softmax(q, 0.8), ones) == pytest.approx(
            self._old_entropy(self._old_softmax(q, 0.8))
        )
        assert P.contrast_trace(Sigma, ones) == pytest.approx(self._old_contrast_trace(Sigma))

        lam_old, _ = self._old_spectrum(Sigma)
        lam_new, psi = P.spectrum(Sigma, ones, return_vectors=True)
        assert lam_new == pytest.approx(lam_old[: lam_new.size])
        # signal weights are the bare eigenvectors when there is no mesh to weight by
        (sig,) = P._signals(lam_new[:1], psi[:, :1], 0.5 * lam_new[0], ones)
        assert abs(abs(sig.w @ psi[:, 0]) - 1.0) < 1e-10

    def test_plan_is_invariant_to_a_uniform_rescaling_of_the_mesh(self):
        """Areas enter the entropy as +ln c and the spectrum as *c, and the two cancel inside
        f(delta): only the RELATIVE cell sizes can move a plan."""
        rng = np.random.default_rng(5)
        A = rng.normal(size=(6, 6))
        Sigma = A @ A.T
        q = rng.normal(size=6)
        P = make_planner(kappa=0.5, h=3.0)
        base = P.solve(q, Sigma, np.ones(6))
        scaled = P.solve(q, Sigma, np.full(6, 7.0))
        assert scaled.plan.delta == pytest.approx(base.plan.delta, rel=1e-6)
        assert scaled.probs == pytest.approx(base.probs, rel=1e-6)
        assert scaled.plan.theta == pytest.approx(7.0 * base.plan.theta, rel=1e-6)
        assert len(scaled.plan.signals) == len(base.plan.signals)

    def test_unequal_areas_tilt_choice_toward_the_wider_cells(self):
        """pi_j carries Delta_j: with tied values the wide cell takes proportionally more mass,
        and the differential entropy stays below ln L."""
        P = make_planner()
        areas = np.array([1.0, 3.0])
        probs = P.softmax(np.zeros(2), 1.0, areas)
        assert probs == pytest.approx([0.25, 0.75])
        assert P.entropy(probs, areas) == pytest.approx(np.log(4.0))  # uniform density on L = 4
        assert np.allclose(P.greedy(np.zeros(2), areas), [0.25, 0.75])

    def test_weighted_contrast_trace_matches_the_projector_form(self):
        """V = sum_j Delta_j [P_W Sigma P_W']_jj, computed the slow explicit way."""
        rng = np.random.default_rng(7)
        A = rng.normal(size=(4, 4))
        Sigma = A @ A.T
        areas = np.array([0.5, 2.0, 1.0, 0.25])
        L = areas.sum()
        P_W = np.eye(4) - np.outer(np.ones(4), areas) / L
        explicit = float(np.sum(areas * np.diag(P_W @ Sigma @ P_W.T)))
        P = make_planner()
        assert P.contrast_trace(Sigma, areas) == pytest.approx(explicit)
        assert P.spectrum(Sigma, areas).sum() == pytest.approx(explicit)
        assert np.allclose(P_W @ np.ones(4), 0.0)  # P_W kills the level

    def test_weighted_signal_weights_are_contrasts_with_prior_variance_lam(self):
        """w = W^{1/2} psi sums to zero and prices at w' Sigma w = lam: the eigenvalue IS the
        prior variance of the question being asked."""
        rng = np.random.default_rng(9)
        A = rng.normal(size=(5, 5))
        Sigma = A @ A.T
        areas = np.array([0.3, 1.7, 0.9, 2.2, 0.4])
        P = make_planner()
        lam, psi = P.spectrum(Sigma, areas, return_vectors=True)
        sigs = P._signals(lam, psi, 0.5 * lam[-1], areas)
        assert len(sigs) == lam.size
        for i, s in enumerate(sigs):
            assert abs(s.w.sum()) < 1e-10
            assert s.w @ Sigma @ s.w == pytest.approx(lam[i])


class TestPlanContainer:
    def test_plan_defaults_to_no_signals(self):
        plan = Plan(delta=0.0, theta=np.inf)
        assert plan.signals == ()

    def test_descriptive_aliases_match_canonical_fields(self):
        sig = Signal(w=np.array([1.0, -1.0]), noise=0.25)
        assert sig.weights is sig.w
        plan = Plan(delta=0.4, theta=1.2, signals=(sig,))
        assert plan.temperature == plan.delta == 0.4
        assert plan.water_level == plan.theta == 1.2
        planner = Planner(kappa=0.3, h=2.0)
        assert planner.reasoning_cost == planner.kappa == 0.3
        assert planner.entropy_scale == planner.h == 2.0
        lam = np.array([2.0, 0.5])
        assert planner.water_level(0.5, lam) == planner.theta(0.5, lam)

    def test_signal_is_a_value(self):
        s = Signal(w=np.array([1.0, -1.0]), noise=0.5)
        assert s.noise == 0.5 and np.allclose(s.w, [1.0, -1.0])
