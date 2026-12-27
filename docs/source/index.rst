Experience and Reasoning Agent
==============================

.. code-block:: text

   belief/  reasoning/  environment/    three leaves; none may import another
   economic_agents/                     may import all three
   driver                               may import economic_agents + environment

:doc:`api/belief/index`
   The posterior over :math:`Q`, its kernels, and its prior means.

:doc:`api/reasoning/index`
   Pricing the menu's contrasts (the planner) and answering them (the oracle).

:doc:`api/environment/index`
   The entrepreneur's problem, the menu of actions, and the building blocks they compose from.

:doc:`api/economic_agents/index`
   The experience-and-reasoning learner, and the value-function-iteration benchmark.

:doc:`api/driver`
   The period loop that runs an episode or a panel.

.. toctree::
   :maxdepth: 2
   :caption: API Reference
   :hidden:

   api/index

Theory
======

Environment
-----------

.. TODO: theory text

Belief
------

.. TODO: theory text

Reasoning
---------

.. TODO: theory text

Economic Agents
---------------

.. TODO: theory text

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
