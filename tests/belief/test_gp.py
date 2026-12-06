"""GPBelief: the four-term TD functional covariance, Schur updating, and prediction."""

import numpy as np
import pytest

from firm_learning_reasoning.belief.gp import GPBelief, GPBeliefParameters
from firm_learning_reasoning.belief.kernels import RBFKernel

pytestmark = pytest.mark.gp

FAR = np.array([[0.0], [100.0], [200.0]])  # far away states relative to the length scale
X0, X1 = np.array([[0.0]]), np.array([[1.0]])  # 1 length-scale apart
RHO = np.exp(-0.5)


def make_gp(gamma=0.0, sigma_n=1.0, prior_mean_fn=None, ls=1.0, sigma0=1.0):
    kern = RBFKernel(sigma0=sigma0, length_scales=[ls])
    return GPBelief(
        gamma, GPBeliefParameters(kern, sigma_n=sigma_n), input_dim=1, prior_mean_fn=prior_mean_fn
    )


def TD_functional_cov(kernel, g, Xd1, Xo1, Xd2, Xo2):
    return kernel(Xd1, Xd2) - g * kernel(Xd1, Xo2) - g * kernel(Xo1, Xd2) + g**2 * kernel(Xo1, Xo2)


class TestGPPrivateMethods:
    def test_functional_cov_reduces_to_four_term_formula(self):
        gp = make_gp(gamma=0.7, ls=1.5)
        rng = np.random.default_rng(3)
        Xd1, Xo1, Xd2, Xo2 = (rng.normal(size=(1, 1)) for _ in range(4))
        w = np.array([1.0, -gp.gamma])
        new = gp._functional_cov(np.vstack([Xd1, Xo1]), w, np.vstack([Xd2, Xo2]), w)
        old = TD_functional_cov(gp.kernel, gp.gamma, Xd1, Xo1, Xd2, Xo2)[0, 0]
        assert new == pytest.approx(old)

    def test_functional_cov_by_hand(self):
        """weight vector on two points: w = (1, -g)
        X0 = np.array([[0.0]])
        X1 = np.array([[1.0]])
        RHO = np.exp(-0.5)  # assuming RBF kernel with length-scale 1.0

        so the functional covariance should be 1 - 2*g*RHO + g^2
        """
        # w1 = (1, -g) on (X0, X1), same for w2:  1 - 2g*RHO + g^2
        gp = make_gp(gamma=0.5)
        X = np.vstack([X0, X1])
        w = np.array([1.0, -0.5])
        assert gp._functional_cov(X, w, X, w) == pytest.approx(1.0 - 2 * 0.5 * RHO + 0.5**2)

    def test_functional_cov_is_bilinear_and_symmetric(self):
        gp = make_gp(ls=2.0)
        rng = np.random.default_rng(4)
        Xa, Xb = rng.normal(size=(3, 1)), rng.normal(size=(2, 1))
        wa, wb, wc = rng.normal(size=3), rng.normal(size=2), rng.normal(size=3)
        assert gp._functional_cov(Xa, wa, Xb, wb) == pytest.approx(
            gp._functional_cov(Xb, wb, Xa, wa)
        )
        assert gp._functional_cov(Xa, 2 * wa + wc, Xb, wb) == pytest.approx(
            2 * gp._functional_cov(Xa, wa, Xb, wb) + gp._functional_cov(Xa, wc, Xb, wb)
        )

    def test_prior_obs_is_W_times_prior_mean(self):
        """Test that the prior observation is correctly computed as W times the prior mean.

        Use easy mean prior: m(x) = 2x
        """
        gp = make_gp(gamma=0.5, prior_mean_fn=lambda X: 2.0 * np.ravel(X))
        gp.add_observation(X0, X1, r=0.0)
        assert gp._prior_obs() == pytest.approx(np.array([-1.0]))
        # contrast functional with weights (1, -1, 0) on FAR (0, 100, 200): 0 - 200 = -200
        gp.add_functional(FAR, np.array([1.0, -1.0, 0.0]), r_m=0.0, sigma_sq_m=1.0)
        assert gp._prior_obs() == pytest.approx(np.array([-1.0, -200.0]))

    def test_k_star_matches_old_formula(self):
        gp = make_gp(gamma=0.6, ls=1.5)
        rng = np.random.default_rng(5)
        Xd, Xo = rng.normal(size=(4, 1)), rng.normal(size=(4, 1))
        for d, o in zip(Xd, Xo):
            gp.add_observation(d[None, :], o[None, :], 0.0)
        Xq = rng.normal(size=(6, 1))
        old = gp.kernel(Xd, Xq) - gp.gamma * gp.kernel(Xo, Xq)
        assert gp._k_star(Xq).shape == (4, 6)
        assert np.allclose(gp._k_star(Xq), old)

    def test_k_star_by_hand_for_contrast(self):
        gp = make_gp()
        gp.add_functional(FAR, np.array([1.0, -1.0, 0.0]), 0.0, 1.0)
        assert gp._k_star(FAR) == pytest.approx(np.array([[1.0, -1.0, 0.0]]))

    def test_first_functional_sets_state(self):
        """With n = 0 the Schur complement is C_m itself: Var(Q(0) - Q(100)) + 0.5 = 2 + 0.5."""
        gp = make_gp()
        w = np.array([1.0, -1.0, 0.0])
        gain = gp.add_functional(FAR, w, r_m=0.0, sigma_sq_m=0.5, return_gain=True)
        assert gain == pytest.approx(1.0)
        assert gp.C_inv == pytest.approx(np.array([[1.0 / 2.5]]))
        assert gp.W.shape == (1, 3) and np.allclose(gp.W[0], w)
        assert np.allclose(gp.X_A, FAR)


class TestGPBeliefUpdating:
    def test_first_observation_scalar_bayes(self):
        """Test very basic scalar Bayesian update for the first observation.

        gamma = 0; sigma_n = 1.0, reward = 2.0
        """
        gp = make_gp(gamma=0.0, sigma_n=1.0)
        gp.add_observation(FAR[:1], FAR[1:2], r=2.0)
        assert gp.C_inv == pytest.approx(
            np.array([[0.5]])
        )  # 1 / (sigma_n^2 + prior_var) = 1 / (1 + 1)
        assert gp.alpha == pytest.approx(
            np.array([1.0])
        )  # (reward - prior_mean) / (sigma_n^2 + prior_var) = (2 - 0) / 2
        assert gp.sigma_sq == pytest.approx(np.array([1.0]))  # sigma_n^2
        m, s = gp.predict(FAR[:1], return_std=True)
        assert m[0] == pytest.approx(
            1.0
        )  # posterior mean = prior_mean + alpha * C = 0 + 1 * 0.5 = 1.0
        assert s[0] ** 2 == pytest.approx(0.5)

    def test_first_observation_scalar_bayes_no_jitter(self):
        """Near-noiseless first observation pins Q at the observed point.

        gamma = 0 (functional is Q(x_dec)); prior var 1; sigma_n = 1e-10; reward = 2.
        """
        gp = make_gp(gamma=0.0, sigma_n=1e-10)
        gp.add_observation(FAR[:1], FAR[1:2], r=2.0)
        assert gp.C_inv == pytest.approx(np.array([[1.0]]))  # 1 / (prior var 1 + 1e-20) = 1 / 1 = 1
        assert gp.alpha == pytest.approx(np.array([2.0]))  # C_inv (y - 0) = 2
        assert gp.sigma_sq == pytest.approx(np.array([1e-20]), rel=1e-6)  # sigma_n^2
        m, s = gp.predict(FAR[:1], return_std=True)
        assert m[0] == pytest.approx(2.0)  # k_* alpha = 1 * 2
        assert s[0] ** 2 == pytest.approx(0.0, abs=1e-12)  # 1 - k_* C_inv k_* = 1 - 1 = 0

    def test_add_observation_builds_td_weights(self):
        """Check object builds TD weights correctly."""
        gp = make_gp(gamma=0.5, sigma_n=0.5)
        gp.add_observation(X0, X1, r=3.0)
        assert gp.W == pytest.approx(np.array([[1.0, -0.5]]))  # stores weights in correct format
        assert np.allclose(gp.X_A, np.vstack([X0, X1]))  # observation atoms are stored correctly
        assert gp.sigma_sq[0] == pytest.approx(0.25)  # noise variance is sigma_n^2 = 0.5^2 = 0.25

    def test_td_functional_posterior_by_hand(self):
        """Check TD functional posterior calculation by hand.

        same x for x_dec and x_out, gamma = 0.5, sigma_n = 0.5, reward = 3.0

        Var(0.5 Q(x)) = 0.25
        Var(y) = Var(0.5 Q(x) + eps) = 0.25 + 0.25 = 0.5
        Cov(Q, y) = Cov(Q, 0.5 Q + eps) = Cov(Q, 0.5 Q) + Cov(Q, eps) = 0.5 Var(Q) + 0 = 0.5
        E[Q | y] = Cov(Q, y) / Var(y) * y = 0.5 / 0.5 * 3 = 3
        """
        gp = make_gp(gamma=0.5, sigma_n=0.5)
        gp.add_observation(FAR[:1], FAR[:1], r=3.0)
        m, s = gp.predict(FAR[:1], return_std=True)
        assert m[0] == pytest.approx(3.0)
        assert s[0] ** 2 == pytest.approx(0.5)

    def test_W_bookkeeping_after_two_functionals(self):
        """Test if W is correctly updated after adding two functionals."""
        gp = make_gp()
        gp.add_observation(X0, X1, 0.0)
        gp.add_functional(FAR, np.array([1.0, -1.0, 0.0]), 0.0, 1.0)
        assert gp.X_A.shape == (5, 1) and gp.W.shape == (2, 5)
        assert np.allclose(gp.W, [[1.0, -0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, -1.0, 0.0]])
        assert len(gp.r) == 2 and len(gp.sigma_sq) == 2 and gp.C_inv.shape == (2, 2)

    def test_gain_first_then_redundant_then_unrelated(self):
        """Test the gain calculation when adding observations in sequence.

        First, we add an observation with a certain gain.
        Then, we add the same observation again, which should be redundant and have a reduced gain.
        Finally, we add an unrelated observation, which should have a full gain.
        """
        gp = make_gp(gamma=0.0, sigma_n=1.0)
        assert gp.add_observation(FAR[:1], FAR[1:2], 1.0, return_gain=True) == pytest.approx(1.0)
        # same functional again: s = 2, v = 1, S = 2 - 1*(1/2)*1 = 1.5, gain = 1.5 / 2
        assert gp.add_observation(FAR[:1], FAR[1:2], 1.0, return_gain=True) == pytest.approx(0.75)
        # unrelated point: v = 0, gain = 1
        assert gp.add_observation(FAR[2:3], FAR[1:2], 1.0, return_gain=True) == pytest.approx(1.0)

    def test_schur_update_matches_direct_inverse(self):
        """Check that incremental updates via the Schur complement match the direct inverse calculation."""
        rng = np.random.default_rng(1)
        gp = make_gp(gamma=0.9, sigma_n=0.3, ls=2.0)
        for _ in range(6):
            gp.add_observation(rng.normal(size=(1, 1)), rng.normal(size=(1, 1)), rng.normal())
        gp.add_functional(rng.normal(size=(3, 1)), rng.normal(size=3), rng.normal(), 0.2)
        C = gp.W @ gp.kernel(gp.X_A, gp.X_A) @ gp.W.T + np.diag(
            gp.sigma_sq
        )  # direct calculation of the covariance matrix
        assert np.allclose(
            gp.C_inv, np.linalg.inv(C), atol=1e-8
        )  # check that the Schur complement update matches the direct inverse calculation
        assert np.allclose(
            gp.alpha, np.linalg.solve(C, gp.r - gp._prior_obs())
        )  # check that the alpha vector matches the direct solution

    def test_batch_functionals_match_one_at_a_time(self):
        """Adding m functionals in one call gives the same posterior as m single calls."""
        rng = np.random.default_rng(9)
        X_m, W_m = rng.normal(size=(4, 1)), rng.normal(size=(3, 4))
        r_m, sigma_sq_m = rng.normal(size=3), np.array([0.1, 0.2, 0.3])
        x_dec, x_out, r = rng.normal(size=(1, 1)), rng.normal(size=(1, 1)), rng.normal()
        a, b = make_gp(gamma=0.5, ls=1.5), make_gp(gamma=0.5, ls=1.5)
        for g in (a, b):
            g.add_observation(x_dec, x_out, r)
        gain = a.add_functional(X_m, W_m, r_m, sigma_sq_m, return_gain=True)
        for w_i, r_i, sigma_sq_i in zip(W_m, r_m, sigma_sq_m):
            b.add_functional(X_m, w_i, r_i, sigma_sq_i)
        assert gain.shape == (3,) and np.all((0 < gain) & (gain <= 1))
        assert a.W.shape == (4, 6) and a.X_A.shape == (6, 1)  # X_m stored once for the batch
        C = a.W @ a.kernel(a.X_A, a.X_A) @ a.W.T + np.diag(a.sigma_sq)
        assert np.allclose(a.C_inv, np.linalg.inv(C), atol=1e-8)
        Xq = np.linspace(-2, 2, 5)[:, None]
        ma, Sa = a.predict_full(Xq)
        mb, Sb = b.predict_full(Xq)
        assert np.allclose(ma, mb) and np.allclose(Sa, Sb)

    def test_two_correlated_observations_by_hand(self):
        """Check that the GP correctly handles two correlated observations by hand."""
        # gamma = 0, noise 1, observe Q(X0) = 1 and Q(X1) = 1;  C = [[2, RHO], [RHO, 2]]
        gp = make_gp(gamma=0.0, sigma_n=1.0)
        gp.add_observation(X0, FAR[1:2], 1.0)
        gp.add_observation(X1, FAR[1:2], 1.0)
        C = np.array([[2.0, RHO], [RHO, 2.0]])
        assert np.allclose(
            gp.C_inv, np.linalg.inv(C)
        )  # check c_inv matches the direct inverse calculation
        # mean at X0 = k_*' C^{-1} y with k_* = (1, RHO), y = (1, 1)
        expect = np.array([1.0, RHO]) @ np.linalg.solve(C, np.ones(2))
        assert gp.predict(X0)[0] == pytest.approx(expect)

    def test_add_functional_scalar_update_along_direction(self):
        # Sigma = I on FAR. v = (1,-1,0)/sqrt2 has prior var lam = 1; theta = 0.25
        # -> sigma^2 = lam theta / (lam - theta) = 1/3; posterior var = lam s2 / (lam + s2) = 0.25
        gp = make_gp()
        v = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
        gp.add_functional(FAR, v, r_m=0.7, sigma_sq_m=1.0 / 3.0)
        _, S = gp.predict_full(FAR)
        assert v @ S @ v == pytest.approx(0.25)
        # orthogonal directions untouched
        u = np.array([1.0, 1.0, -2.0]) / np.sqrt(6)
        one = np.ones(3) / np.sqrt(3)
        assert u @ S @ u == pytest.approx(1.0)
        assert one @ S @ one == pytest.approx(1.0)

    def test_contrast_signal_moves_mean_along_v_only(self):
        # E[Q | y] = v * Cov(v'Q, y) / Var(y) * y = v * (1 / 2) * 2 = v
        gp = make_gp()
        v = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
        gp.add_functional(FAR, v, r_m=2.0, sigma_sq_m=1.0)
        assert np.allclose(gp.predict(FAR), v)

    def test_prior_mean_shrinks_toward_data(self):
        gp = make_gp(gamma=0.0, sigma_n=1.0, prior_mean_fn=lambda X: np.full(len(X), 5.0))
        gp.add_observation(FAR[:1], FAR[1:2], r=1.0)
        assert gp.predict(FAR[:1])[0] == pytest.approx(3.0)
        assert gp.predict(FAR[2:3])[0] == pytest.approx(5.0)

    def test_order_invariance(self):
        a, b = make_gp(gamma=0.5, sigma_n=0.4, ls=3.0), make_gp(gamma=0.5, sigma_n=0.4, ls=3.0)
        obs = [(X0, X1, 1.0), (np.array([[2.0]]), np.array([[0.5]]), -1.0)]
        a.add_observation(*obs[0])
        a.add_observation(*obs[1])
        b.add_observation(*obs[1])
        b.add_observation(*obs[0])
        Xq = np.linspace(-1, 3, 5)[:, None]
        ma, Sa = a.predict_full(Xq)
        mb, Sb = b.predict_full(Xq)
        assert np.allclose(ma, mb) and np.allclose(Sa, Sb)

    def test_reset_restores_prior(self):
        """Checks that resetting the GP restores the prior and clears all observations."""
        gp = make_gp()
        gp.add_observation(FAR[:1], FAR[1:2], 1.0)
        gp.reset()
        assert len(gp.r) == 0 and gp.W.shape == (0, 0) and gp.X_A.shape == (0, 1)
        assert len(gp.sigma_sq) == 0 and gp.C_inv.shape == (0, 0)
        m, s = gp.predict(FAR, return_std=True)
        assert np.allclose(m, 0.0) and np.allclose(s, 1.0)

    def test_along_contrast_eigenvectors_martingale_property_holds(self):
        """File a contrast signal along the top eigenvector of P Sigma P.

        Checks: the active eigenvalue drops to theta and the inactive contrast is unchanged;
        posterior uncertainty never exceeds the prior; the posterior mean equals
        prior + Sigma v (y - v'm) / (lambda + sigma^2); and the martingale property
        E_y[posterior mean] = prior mean (the update is linear in y, so two signals
        symmetric about E[y] average back to the prior exactly).
        """
        X = np.array([[0.0], [1.0], [2.0]])  # 1 length-scale apart: correlated
        prior_mean = lambda X: np.ravel(X) ** 2  # m(x) = x^2
        gp = make_gp(prior_mean_fn=prior_mean)
        m, S0 = gp.predict_full(X)
        N = len(X)
        P = np.eye(N) - np.ones((N, N)) / N  # centering operator (or centering matrix)
        lambdas, V = np.linalg.eigh(P @ S0 @ P)
        order = np.argsort(lambdas)[::-1]
        lambdas, V = lambdas[order], V[:, order]  # lambdas[-1] ~ 0 is the level
        theta = 0.5 * (lambdas[0] + lambdas[1])  # exactly one active direction
        active = [i for i in range(N - 1) if lambdas[i] > theta]
        assert active == [0]

        v = V[:, 0]
        sigma2 = lambdas[0] * theta / (lambdas[0] - theta)
        y_bar = v @ m  # expected signal under the prior
        y = y_bar + 0.8  # surprise of +0.8 (just making up the oracle)
        gp.add_functional(X, v, r_m=y, sigma_sq_m=sigma2)
        mu, S1 = gp.predict_full(X)

        # uncertainty never increases
        assert np.linalg.eigvalsh(S0 - S1).min() > -1e-10
        assert np.all(np.diag(S1) <= np.diag(S0) + 1e-12)
        assert v @ S1 @ v < v @ S0 @ v

        # active -> theta, inactive contrast untouched, total contrast uncertainty drops by
        # exactly lambda_0 - theta
        assert v @ S1 @ v == pytest.approx(theta)
        assert V[:, 1] @ S1 @ V[:, 1] == pytest.approx(lambdas[1])
        assert np.trace(P @ S1 @ P) == pytest.approx(np.trace(P @ S0 @ P) - (lambdas[0] - theta))

        # mean: prior + spillover * trust * surprise
        expect = m + S0 @ v * (y - y_bar) / (lambdas[0] + sigma2)
        assert np.allclose(mu, expect)

        # check martingale property E_y[posterior mean] = prior mean
        mus = []
        for a in (-0.8, 0.8):
            g = make_gp(prior_mean_fn=prior_mean)
            g.add_functional(X, v, r_m=y_bar + a, sigma_sq_m=sigma2)
            mus.append(g.predict(X))
        assert np.allclose(0.5 * (mus[0] + mus[1]), m)
        assert not np.allclose(mus[0], m)


class TestEdgeCases:
    def test_noiseless_observation_pins_the_point(self):
        gp = make_gp(gamma=0.0)
        gp.add_functional(FAR[:1], np.array([1.0]), r_m=4.0, sigma_sq_m=0.0)
        m, s = gp.predict(FAR[:1], return_std=True)
        assert m[0] == pytest.approx(4.0) and s[0] == pytest.approx(0.0, abs=1e-8)

    def test_redundant_noiseless_observation_hits_floor_not_nan(self):
        gp = make_gp(gamma=0.0)
        gp.add_functional(FAR[:1], np.array([1.0]), 4.0, sigma_sq_m=0.0)
        g = gp.add_functional(FAR[:1], np.array([1.0]), 4.0, sigma_sq_m=0.0, return_gain=True)
        assert np.isfinite(gp.C_inv).all() and np.isfinite(gp.alpha).all()
        assert g == pytest.approx(1e-10, rel=1e-3)
        assert gp.predict(FAR[:1])[0] == pytest.approx(4.0, abs=1e-6)

    def test_huge_noise_leaves_prior_untouched(self):
        gp = make_gp()
        gp.add_functional(FAR[:1], np.array([1.0]), r_m=1e3, sigma_sq_m=1e12)
        m, s = gp.predict(FAR[:1], return_std=True)
        assert m[0] == pytest.approx(0.0, abs=1e-6) and s[0] == pytest.approx(1.0, abs=1e-6)

    def test_zero_weights_add_nothing(self):
        gp = make_gp()
        gp.add_functional(FAR, np.zeros(3), r_m=7.0, sigma_sq_m=1.0)
        assert gp.C_inv == pytest.approx(np.array([[1.0]]))
        m, s = gp.predict(FAR, return_std=True)
        assert np.allclose(m, 0.0) and np.allclose(s, 1.0)

    def test_gamma_one_same_point_is_pure_noise(self):
        # w = (1, -1) on (x, x): functional is Q(x) - Q(x) = 0 -> nothing learned
        gp = make_gp(gamma=1.0, sigma_n=0.5)
        gp.add_observation(FAR[:1], FAR[:1], r=9.0)
        assert gp._functional_cov(gp.X_A, gp.W[0], gp.X_A, gp.W[0]) == pytest.approx(0.0)
        assert np.allclose(gp.predict(FAR), 0.0)

    def test_gamma_zero_makes_x_out_irrelevant(self):
        a, b = make_gp(gamma=0.0), make_gp(gamma=0.0)
        a.add_observation(X0, X1, 1.0)
        b.add_observation(X0, FAR[2:3], 1.0)
        Xq = np.linspace(-1, 2, 5)[:, None]
        assert np.allclose(a.predict(Xq), b.predict(Xq))

    def test_mismatched_X_and_w_raise(self):
        gp = make_gp()
        with pytest.raises((ValueError, IndexError)):
            gp.add_functional(FAR, np.array([1.0, -1.0]), 0.0, 1.0)

    def test_one_d_inputs_are_promoted(self):
        gp = make_gp(gamma=0.0)
        gp.add_observation(np.array([0.0]), np.array([100.0]), 1.0)
        assert gp.X_A.shape == (2, 1)
        assert gp.predict(np.array([0.0]))[0] == pytest.approx(0.5)

    def test_multidimensional_features(self):
        kern = RBFKernel(1.0, [1.0, 1.0, 1.0])
        gp = GPBelief(0.5, GPBeliefParameters(kern, sigma_n=0.1), input_dim=3)
        rng = np.random.default_rng(6)
        for _ in range(4):
            gp.add_observation(rng.normal(size=(1, 3)), rng.normal(size=(1, 3)), rng.normal())
        gp.add_functional(rng.normal(size=(5, 3)), rng.normal(size=5), 0.0, 0.3)
        Xq = rng.normal(size=(7, 3))
        m, S = gp.predict_full(Xq)
        assert m.shape == (7,) and S.shape == (7, 7)
        C = gp.W @ gp.kernel(gp.X_A, gp.X_A) @ gp.W.T + np.diag(gp.sigma_sq)
        assert np.allclose(gp.C_inv, np.linalg.inv(C), atol=1e-8)

    def test_long_sequence_stays_close_to_direct_inverse(self):
        rng = np.random.default_rng(8)
        gp = make_gp(gamma=0.95, sigma_n=0.05, ls=0.5)
        for _ in range(300):
            gp.add_observation(rng.uniform(0, 5, (1, 1)), rng.uniform(0, 5, (1, 1)), rng.normal())
        C = gp.W @ gp.kernel(gp.X_A, gp.X_A) @ gp.W.T + np.diag(gp.sigma_sq)
        assert np.allclose(gp.C_inv @ C, np.eye(300), atol=1e-6)


class TestGPBeliefPrediction:
    def test_no_observation_path(self):
        gp = make_gp(prior_mean_fn=lambda X: np.full(len(X), 2.0), sigma0=1.5)
        m, s = gp.predict(FAR, return_std=True)
        assert np.allclose(m, 2.0) and np.allclose(s, 1.5)
        m2, S = gp.predict_full(FAR)
        assert np.allclose(m2, 2.0) and np.allclose(S, 2.25 * np.eye(3))

    def test_shapes(self):
        gp = make_gp()
        gp.add_observation(FAR[:1], FAR[1:2], 1.0)
        Xq = np.linspace(0, 1, 4)[:, None]
        m, s = gp.predict(Xq, return_std=True)
        m2, S = gp.predict_full(Xq)
        assert m.shape == (4,) and s.shape == (4,) and m2.shape == (4,) and S.shape == (4, 4)

    def test_full_cov_consistent_with_std_and_psd(self):
        gp = make_gp(gamma=0.7, sigma_n=0.2, ls=1.5)
        rng = np.random.default_rng(2)
        for _ in range(5):
            gp.add_observation(rng.normal(size=(1, 1)), rng.normal(size=(1, 1)), rng.normal())
        Xq = np.linspace(-1, 1, 6)[:, None]
        m, s = gp.predict(Xq, return_std=True)
        m2, S = gp.predict_full(Xq)
        assert np.allclose(m, m2)
        assert np.allclose(s**2, np.diag(S), atol=1e-10)
        assert np.allclose(S, S.T) and np.linalg.eigvalsh(S).min() > -1e-8

    def test_predict_matches_batch_gp_formula(self):
        gp = make_gp(gamma=0.8, sigma_n=0.3, ls=1.2, prior_mean_fn=lambda X: np.ravel(X) ** 2)
        rng = np.random.default_rng(7)
        for _ in range(5):
            gp.add_observation(rng.normal(size=(1, 1)), rng.normal(size=(1, 1)), rng.normal())
        Xq = rng.normal(size=(4, 1))
        K = gp.kernel
        C = gp.W @ K(gp.X_A, gp.X_A) @ gp.W.T + np.diag(gp.sigma_sq)
        ks = gp.W @ K(gp.X_A, Xq)
        mean = gp.prior_mean_fn(Xq) + ks.T @ np.linalg.solve(
            C, gp.r - gp.W @ gp.prior_mean_fn(gp.X_A)
        )
        cov = K(Xq, Xq) - ks.T @ np.linalg.solve(C, ks)
        m, S = gp.predict_full(Xq)
        assert np.allclose(m, mean) and np.allclose(S, cov)

    def test_posterior_variance_never_exceeds_prior(self):
        gp = make_gp(ls=2.0)
        for x in np.linspace(0, 3, 4):
            gp.add_observation(np.array([[x]]), np.array([[x + 0.5]]), 0.3)
        _, s = gp.predict(np.linspace(-2, 5, 20)[:, None], return_std=True)
        assert np.all(s**2 <= 1.0 + 1e-10)
