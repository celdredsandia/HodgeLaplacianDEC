HodgeLaplacianDEC
=================

HodgeLaplacianDEC solves the Hodge Laplacian source problem
:math:`\Delta u = f` and the Hodge eigenvalue problem :math:`\Delta u = \lambda u`
for straight and twisted :math:`k`-forms in one, two and three dimensions,
with periodic, essential and natural boundary conditions, using the discrete
exterior calculus library `DecLib <https://github.com/celdredsandia/DecLib>`_.

The project is being built in steps (see ``TODO.md`` in the repository). Steps
1 to 3 provide the problem specification, the mesh layer, the
boundary-condition translator, manufactured solutions, the primal and mixed
source solvers with inhomogeneous boundary data and harmonic forms, the
primal and mixed eigensolvers, the convergence tests, the theory document and
the C++ API reference. Step 4 adds ``hodge-flow``, for run configurations,
sweeps, batch runs and collected results.

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   getting-started/installation

.. toctree::
   :maxdepth: 2
   :caption: User guide

   user-guide/cli
   user-guide/workflow
   user-guide/results

.. toctree::
   :maxdepth: 2
   :caption: Theory

   theory/index

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api/index
