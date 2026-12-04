HodgeLaplacianDEC
=================

HodgeLaplacianDEC solves the Hodge Laplacian source problem
:math:`\Delta u = f` and the Hodge eigenvalue problem :math:`\Delta u = \lambda u`
for straight and twisted :math:`k`-forms in one, two and three dimensions,
with periodic, essential and natural boundary conditions, using the discrete
exterior calculus library `DecLib <https://github.com/celdredsandia/DecLib>`_.

Start with :doc:`getting-started/installation` and the
:doc:`getting-started/quickstart`. The user guide covers ``hodge-cli``, the
``hodge-flow`` workflow (run configurations, sweeps, batch runs, summaries,
field plots through DecLib's ``declib.post``) and the results files, with
:doc:`examples/index` produced by real runs. The theory document derives
the problems, their vector-calculus forms and the discretization, and the
reference covers the C++ and Python APIs.

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   getting-started/installation
   getting-started/quickstart

.. toctree::
   :maxdepth: 2
   :caption: User guide

   user-guide/cli
   user-guide/workflow
   user-guide/results
   examples/index

.. toctree::
   :maxdepth: 2
   :caption: Theory

   theory/index

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api/index
   api/python
