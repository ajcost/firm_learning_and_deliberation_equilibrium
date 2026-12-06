"""Kernels: hand-checked values, symmetry/PSD, and the length-scale comparative static."""

import numpy as np
import pytest

from firm_learning_reasoning.belief.kernels import LaplacianKernel, RBFKernel

pytestmark = pytest.mark.gp

FAR = np.array([[0.0], [100.0], [200.0]])  # far away states relative to the length scale
X0, X1 = np.array([[0.0]]), np.array([[1.0]])  # 1 length-scale apart


class TestKernels:
    def test_rbf_values_by_hand(self):
        K = RBFKernel(sigma0=2.0, length_scales=[1.0])(np.vstack([X0, X1]), np.vstack([X0, X1]))
        assert K[0, 0] == pytest.approx(4.0)
        assert K[0, 1] == pytest.approx(4.0 * np.exp(-0.5))

    def test_laplacian_values_by_hand(self):
        K = LaplacianKernel(sigma0=2.0, length_scales=[1.0])(
            np.vstack([X0, X1]), np.vstack([X0, X1])
        )
        assert K[0, 0] == pytest.approx(4.0)
        assert K[0, 1] == pytest.approx(4.0 * np.exp(-1.0))

    @pytest.mark.parametrize("K", [RBFKernel, LaplacianKernel])
    def test_symmetric_psd_and_diag(self, K):
        k = K(sigma0=1.3, length_scales=[0.7, 2.0])
        X = np.random.default_rng(0).normal(size=(8, 2))
        G = k(X, X)
        assert np.allclose(G, G.T)
        assert np.linalg.eigvalsh(G).min() > -1e-10
        assert np.allclose(np.diag(G), k.diag(X))
        assert np.allclose(k.diag(X), 1.3**2)

    def test_far_points_are_independent(self):
        assert np.allclose(RBFKernel(1.0, [1.0])(FAR, FAR), np.eye(3))

    def test_longer_length_scale_means_more_correlation(self):
        assert RBFKernel(1.0, [0.5])(X0, X1)[0, 0] < RBFKernel(1.0, [2.0])(X0, X1)[0, 0]
