API Reference
=============

Every module of ``firm_learning_reasoning``, ordered by the dependency layering the package enforces:
``belief``, ``reasoning`` and ``environment`` are leaves that never import each other,
``agents`` composes all three, and ``driver`` sits on top.

.. toctree::
   :maxdepth: 2

   belief/index
   reasoning/index
   environment/index
   agents/index
   driver
