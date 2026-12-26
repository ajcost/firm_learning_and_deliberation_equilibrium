Reasoning
=========

This module implements the reasoning components for the agent. It includes
immutable data structures for reasoning signals, the agents reasoning plan,
and their decision which provides softmax action selection. It includes the
planner which solves the agent's reasoning problem. And it includes the oracle
which enables the persistent storage of knowledge obtained by the agent when
reasoning about the environment.

.. toctree::
   :maxdepth: 1

   planner
   oracle

Planner
-------

The :class:`~firm_learning_reasoning.reasoning.planner.Planner` jointly solves for the temperature :math:`\delta_t` and water level
:math:`\theta_t`. An outer root-find searches over :math:`\delta_t`; each trial value
implies a unique :math:`\theta_t`. The search stops when policy entropy equals the
floor :math:`\ln(h V^{\text{post}}_t)`. This is done within the :meth:`~firm_learning_reasoning.reasoning.planner.Planner.solve`
method. The :class:`~firm_learning_reasoning.reasoning.planner.Planner` also provides
other utility methods that assist in the solution of the agent's reasoning problem.

Oracle
------

The agent's :class:`~firm_learning_reasoning.reasoning.planner.Decision` can be obtained
without interacting with the oracle. However, to retain the knowledge acquired through
reasoning, the agent must query the oracle and persist the resulting signals, each a noisy
observation of a linear functional of :math:`Q`. To do this, we need a dataclass to
store reasoning signals which we do through the :class:`~firm_learning_reasoning.reasoning.planner.Signal`
and the :class:`~firm_learning_reasoning.reasoning.planner.Plan`.
The :class:`~firm_learning_reasoning.reasoning.oracle.Oracle` provides an interface
by which we can calculate the result of a contrast signal and persist it for future reasoning tasks.
This is done using the :meth:`~firm_learning_reasoning.reasoning.oracle.Oracle.query` method,
which calculates the result of a contrast signal. This can be added to the Gaussian process
maintained using the :meth:`~firm_learning_reasoning.belief.gp.GPBelief.add_functional` method.
