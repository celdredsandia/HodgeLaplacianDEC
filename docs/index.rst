HodgeLaplacianDEC
=================

HodgeLaplacianDEC solves the Hodge Laplacian source problem
:math:`\Delta u = f` and the Hodge eigenvalue problem :math:`\Delta u = \lambda u`
for straight and twisted :math:`k`-forms in one, two and three dimensions,
with periodic, essential and natural boundary conditions, using the discrete
exterior calculus library `DecLib <https://github.com/celdredsandia/DecLib>`_.

The project is being built in steps (see ``TODO.md`` in the repository). Step 1
provides the problem specification, the mesh layer, the boundary-condition
translator, manufactured solutions, a first primal source solver and the
theory document.

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   getting-started/installation

.. toctree::
   :maxdepth: 2
   :caption: User guide

   user-guide/cli

.. toctree::
   :maxdepth: 2
   :caption: Theory

   theory/index
