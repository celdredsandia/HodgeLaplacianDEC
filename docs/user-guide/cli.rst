Command-line driver
===================

``hodge-cli`` reads a problem from PETSc options, prints how its boundary
conditions are imposed, and (with ``-hodge_solve``) solves the source problem
for a manufactured solution on each refinement level, printing errors and
observed convergence rates.

.. code-block:: bash

   hodge-cli -hodge_dim 2 -hodge_k 1 -hodge_orientation twisted \
             -hodge_bc_x_low essential -hodge_bc_x_high natural -hodge_bc_y essential \
             -hodge_cells 8 -hodge_levels 4 -hodge_solve

Problem options
---------------

.. list-table::
   :header-rows: 1

   * - Option
     - Values
   * - ``-hodge_dim``
     - 1, 2, 3
   * - ``-hodge_k``
     - 0 … dim
   * - ``-hodge_orientation``
     - ``straight`` (primal-grid cochains under the default mapping), ``twisted`` (dual-grid cochains)
   * - ``-hodge_mapping``
     - ``straight_on_primal`` (default), ``twisted_on_primal``
   * - ``-hodge_formulation``
     - ``primal`` (step 1), ``mixed`` (step 2)
   * - ``-hodge_problem``
     - ``source``, ``eigen`` (step 3)
   * - ``-hodge_bc_x`` (``_y``, ``_z``)
     - ``periodic``, ``essential`` or ``natural`` on both faces (default periodic)
   * - ``-hodge_bc_x_low``, ``-hodge_bc_x_high``
     - ``essential`` or ``natural`` on one face; the other face of a periodic axis becomes natural
   * - ``-hodge_cells``
     - cells per axis at level 0, one value or one per axis
   * - ``-hodge_lengths``
     - domain lengths, one value or one per axis
   * - ``-hodge_levels``, ``-hodge_refinement_factor``
     - number of refinement levels and the cell factor between them
   * - ``-hodge_manufactured``
     - manufactured-solution family (``trig``)

Actions
-------

``-hodge_describe`` (default)
   Print the problem and the boundary-condition plan.
``-hodge_bc_table``
   Print the boundary-condition mapping table (see :doc:`../theory/discrete`).
``-hodge_solve``
   Solve on every level. The linear solver takes PETSc options with prefix
   ``hodge_`` (for example ``-hodge_ksp_type cg -hodge_pc_type gamg``).
