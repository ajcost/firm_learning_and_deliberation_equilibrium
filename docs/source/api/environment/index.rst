Environment
===========

This module provides interfaces for defining economic environment or the economic problem
which an agent faces in terms of available actions, payoffs, and state transitions.
Components of the environment are defined as objects in :mod:`firm_learning_reasoning.environment.elements`.
The three programmed environments are the standard consumption-savings problem, the
neoclassical investment problem, and the entrepreneurial problem. These are provided
in three separate modules: :mod:`firm_learning_reasoning.environment.consumption_savings`,
:mod:`firm_learning_reasoning.environment.investment`, and :mod:`firm_learning_reasoning.environment.entrepreneur`.
The menu module, :mod:`firm_learning_reasoning.environment.menu`, provides tools for
discretizing and packaging the action space for use in the programmed environments.
:class:`firm_learning_reasoning.environment.menu.Menu` provides the data structure
object for representing a discretized action space into a finite menu.
:class:`firm_learning_reasoning.environment.menu.ActionQuadrature` provides methods
by which to tessellate the continuous action space.


.. toctree::
   :maxdepth: 1

   base
   elements
   menu
   consumption_savings
   investment
   entrepreneur
