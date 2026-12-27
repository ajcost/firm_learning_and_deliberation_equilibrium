Belief
======

This module contains implementation of Gaussian-Process learning for experience
and reasoning agents, common kernel functions, and a module for computing prior means
to initialize the GP.

.. toctree::
   :maxdepth: 1

   gp
   kernels
   priors


Gaussian-Process
----------------

:doc:`gp` implements a Gaussian-Process belief over an action-value function :math:`Q`.
It provides all necessary functionality to maintain and update this belief as new observations
are made.

Assume :math:`Q(\mathbf{X})` follows a Gaussian process with mean function :math:`m(\mathbf{X})` and
covariance function :math:`K(\mathbf{X}, \mathbf{X}')`. The decision maker has a prior
belief over :math:`Q` characterized by these functions. :math:`Q(\mathbf{X}) \sim \mathcal{N}(m(\mathbf{X}), K(\mathbf{X}, \mathbf{X}))`

By assumption, for any finite collection of points :math:`\mathbf{x}_1, \dots, \mathbf{x}_n`, the corresponding
function values :math:`Q(\mathbf{x}_1), \dots, Q(\mathbf{x}_n)` are jointly Gaussian.
The GP posterior given a set of observations :math:`\mathbf{r}` can be computed:

.. math::
    Q(\mathbf{X}_*) \mid \mathbf{r} \sim \mathcal{N}(\bar{m}(\mathbf{X}_*), \bar{K}(\mathbf{X}_*, \mathbf{X}_*))

where

.. math::
    \bar{m}(\mathbf{X}_*) &= m(\mathbf{X}_*) + K(\mathbf{X}_*, \mathbf{X}) [K(\mathbf{X}, \mathbf{X}) + \sigma_n^2 I]^{-1} (\mathbf{r} - m(\mathbf{X})) \\
    \bar{K}(\mathbf{X}_*, \mathbf{X}_*) &= K(\mathbf{X}_*, \mathbf{X}_*) - K(\mathbf{X}_*, \mathbf{X}) [K(\mathbf{X}, \mathbf{X}) + \sigma_n^2 I]^{-1} K(\mathbf{X}, \mathbf{X}_*)

:math:`\mathbf{X}_*` denotes the query points at which we want to evaluate the posterior.

To generalize to any input signal, we consider linear functionals of the form
:math:`r_i = \mathbf{w}_i^\top Q(\mathbf{X}_i) + \varepsilon_i`, where :math:`\varepsilon_i \sim \mathcal{N}(0, \sigma_i^2)`
is considered to be some independent Gaussian noise with variance :math:`\sigma_i^2` and could
plausibly be :math:`0`. The temporal-difference observation is a special case of this linear functional, with
:math:`r_i = Q(\mathbf{x}_{\text{decision}}) - \gamma\, Q(\mathbf{x}_{\text{outcome}})` and :math:`\varepsilon_i = 0`,
:math:`\mathbf{x}_{\text{decision}}` and :math:`\mathbf{x}_{\text{outcome}}` are the decision and outcome vectors, :math:`\mathbf{w}_i = (1, -\gamma)`.

The vector :math:`\mathbf{r}` reports the realized observations of the linear functionals.
Collecting all known weight vectors and input points, let :math:`\mathbf{X}_A` stack every input point. The linear system is then:

.. math::
    \mathbf{r} = W Q(\mathbf{X}_A) + \boldsymbol{\varepsilon}

Finally, :math:`\mathbf{r}` is a Gaussian random vector and jointly Gaussian with the function
values :math:`Q(\mathbf{X}_*)` at any set of query points :math:`\mathbf{X}_*`:

.. math::
    \begin{pmatrix}
    Q(\mathbf{X}_*) \\
    \mathbf{r}
    \end{pmatrix}
    \sim \mathcal{N}\left(
    \begin{pmatrix}
    m(\mathbf{X}_*) \\
    W m(\mathbf{X}_A)
    \end{pmatrix},
    \begin{pmatrix}
    K(\mathbf{X}_*, \mathbf{X}_*) & K(\mathbf{X}_*, \mathbf{X}_A) W^\top \\
    W K(\mathbf{X}_A, \mathbf{X}_*) & W K(\mathbf{X}_A, \mathbf{X}_A) W^\top + \operatorname{diag}(\sigma_1^2, \dots, \sigma_n^2)
    \end{pmatrix}
    \right)

Using the known formula for conditioning a jointly Gaussian vector on one of its blocks, the
posterior at the query points is

.. math::
    Q(\mathbf{X}_*) \mid \mathbf{r} \sim \mathcal{N}\left(\bar{m}(\mathbf{X}_*), \bar{K}(\mathbf{X}_*, \mathbf{X}_*)\right)

with

.. math::
    \bar{m}(\mathbf{X}_*) &= m(\mathbf{X}_*) + K(\mathbf{X}_*, \mathbf{X}_A) W^\top
        \left[W K(\mathbf{X}_A, \mathbf{X}_A) W^\top + \operatorname{diag}(\sigma_1^2, \dots, \sigma_n^2)\right]^{-1}
        \left(\mathbf{r} - W m(\mathbf{X}_A)\right) \\
    \bar{K}(\mathbf{X}_*, \mathbf{X}_*) &= K(\mathbf{X}_*, \mathbf{X}_*) - K(\mathbf{X}_*, \mathbf{X}_A) W^\top
        \left[W K(\mathbf{X}_A, \mathbf{X}_A) W^\top + \operatorname{diag}(\sigma_1^2, \dots, \sigma_n^2)\right]^{-1}
        W K(\mathbf{X}_A, \mathbf{X}_*)

We then can compute the posterior of :math:`Q(\mathbf{X}_*)` at any set of query points :math:`\mathbf{X}_*`.

This operation requires inverting the variance of the observed linear functionals,
:math:`\mathbf{C} = \operatorname{Var}(\mathbf{r})`. As the number of functionals grows this becomes
expensive, so we update :math:`\mathbf{C}^{-1}` incrementally using Schur complements.

Let the first :math:`n` functionals be :math:`\mathbf{r}_n = \mathbf{W}_n Q(\mathbf{X}_n) + \boldsymbol{\varepsilon}_n`,
where :math:`\mathbf{X}_n` (previously we referred to this as :math:`\mathbf{X}_A`, but here the :math:`n + m` notation
nicely illustrates the stacking of previous and new functionals). Suppose :math:`m` new
functionals arrive, :math:`\mathbf{r}_m = \mathbf{W}_m Q(\mathbf{X}_m) + \boldsymbol{\varepsilon}_m`. Their variances and
cross-covariance are

.. math::
    \mathbf{C}_n &= \mathbf{W}_n K(\mathbf{X}_n, \mathbf{X}_n) \mathbf{W}_n^\top + \operatorname{diag}(\sigma_1^2, \dots, \sigma_n^2), \\
    \mathbf{C}_m &= \mathbf{W}_m K(\mathbf{X}_m, \mathbf{X}_m) \mathbf{W}_m^\top + \operatorname{diag}(\sigma_{n+1}^2, \dots, \sigma_{n+m}^2), \\
    \mathbf{V} &= \operatorname{Cov}(\mathbf{r}_n, \mathbf{r}_m) = \mathbf{W}_n K(\mathbf{X}_n, \mathbf{X}_m) \mathbf{W}_m^\top,

so the variance of all :math:`n + m` functionals is

.. math::
    \mathbf{C}_{n+m} = \begin{pmatrix}
    \mathbf{C}_n & \mathbf{V} \\
    \mathbf{V}^\top & \mathbf{C}_m
    \end{pmatrix}.

By the formula for the inverse of a block matrix (Schur complement), we efficiently update :math:`\mathbf{C}_{n+m}^{-1}`.

.. math::

    \mathbf{C}_{n+m}^{-1} = \begin{pmatrix}
    \mathbf{C}_n^{-1} + \mathbf{C}_n^{-1} \mathbf{V} (\mathbf{C}_m - \mathbf{V}^\top \mathbf{C}_n^{-1} \mathbf{V})^{-1} \mathbf{V}^\top \mathbf{C}_n^{-1} & -\mathbf{C}_n^{-1} \mathbf{V} (\mathbf{C}_m - \mathbf{V}^\top \mathbf{C}_n^{-1} \mathbf{V})^{-1} \\
    -(\mathbf{C}_m - \mathbf{V}^\top \mathbf{C}_n^{-1} \mathbf{V})^{-1} \mathbf{V}^\top \mathbf{C}_n^{-1} & (\mathbf{C}_m - \mathbf{V}^\top \mathbf{C}_n^{-1} \mathbf{V})^{-1}
    \end{pmatrix}.

Which allows for incremental updates of the inverse without inverting the entire matrix, noting that we
have :math:`\mathbf{C}_n^{-1}` and the Schur complement :math:`\mathbf{C}_m - \mathbf{V}^\top \mathbf{C}_n^{-1} \mathbf{V}` available
from the previous step.

Kernels
-------

:doc:`kernels` implements various covariance functions :math:`K` for Gaussian processes.
Including the Radial Basis Function (RBF) kernel, and the Laplace kernel. Both are
positive-definite, ensuring valid covariance matrices for Gaussian processes.

Prior Means
-----------

Any :doc:`gp` requires a covariance function :math:`K` and a prior mean function :math:`m(\mathbf{X})`.
:doc:`priors` implements prior mean callables :math:`m(\mathbf{X})`
for :class:`~firm_learning_reasoning.belief.gp.GPBelief`. Built-in priors include
:class:`~firm_learning_reasoning.belief.priors.ZeroPrior` (:math:`m(\mathbf{X}) = 0`) and
:class:`~firm_learning_reasoning.belief.priors.VFIPrior`. This enables the use of an
unbiased GP prior mean based on the VFI agent's action-value function. This function
extracts true action-value function from a :class:`~firm_learning_reasoning.economic_agents.vfi.VFIAgent`
(see :doc:`../economic_agents/vfi`).
