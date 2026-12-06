Command-line driver
===================

``hodge-cli`` reads a problem from PETSc options, prints how its boundary
conditions are imposed, and (with ``-hodge_solve``) solves on each refinement
level, printing errors and observed convergence rates: the source problem for
a manufactured solution, or the eigenproblem against the exact spectrum.

.. code-block:: bash

   hodge-cli -hodge_dim 2 -hodge_k 1 -hodge_orientation twisted \
             -hodge_bc_x_low essential -hodge_bc_x_high natural -hodge_bc_y essential \
             -hodge_bc_data inhomogeneous -hodge_formulation mixed \
             -hodge_cells 8 -hodge_levels 4 -hodge_solve -hodge_output run.h5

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
     - ``primal`` (default) or ``mixed``; both give the same solution (see :doc:`../theory/discrete`)
   * - ``-hodge_operator``
     - primal operator: ``declib`` (``declib::hodge_laplacian``, default) or ``composed`` (built here from
       :math:`d`, :math:`\star` and :math:`\star^{-1}`, as a check)
   * - ``-hodge_matrix_free``
     - apply the primal ``declib`` operator without assembling it (no preconditioner by default)
   * - ``-hodge_problem``
     - ``source`` (default) or ``eigen``: :math:`\Delta u = \lambda u` with homogeneous conditions
   * - ``-hodge_eigen_count``
     - eigenpairs wanted (default 10); more are computed if the last eigenspace is larger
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
   * - ``-hodge_bc_data``
     - ``homogeneous`` (default) or ``inhomogeneous``: nonzero data in all four boundary traces
       (:math:`\tr u`, :math:`\tr\delta u` on essential faces, :math:`\tr\star u`, :math:`\tr\star du` on
       natural faces)

Material coefficients
---------------------

Coefficient problems (:doc:`../theory/coefficients`) weight the inner
products with physically named coefficients. Which names a problem accepts,
and whether they enter inverted, follows from the physics, the degree and the
orientation; a name that does not enter is an error.

.. list-table::
   :header-rows: 1

   * - Option
     - Values
   * - ``-hodge_physics``
     - ``diffusion`` (``density``, ``conductivity``, ``gauge``) or ``electromagnetics``
       (``permittivity``, ``permeability``, ``gauge``)
   * - ``-hodge_coef_<name>``
     - one coefficient: ``constant:V``, ``trig:MEAN:A,wx,wy,wz,px,py,pz[;...]``,
       ``layers:AXIS:x1,...:v0,...``, ``box:LO:HI:IN:OUT`` (corners comma-separated) or
       ``checkpoint:FILE:DATASET``; a diagonal tensor separates its :math:`n` entries with ``|``
       (``conductivity``, ``permittivity``, ``permeability``)
   * - ``-hodge_coef_average``
     - ``layered`` (default), ``arithmetic``, ``harmonic`` or ``point``
   * - ``-hodge_coef_allow_misaligned``
     - accept layer and box interfaces off the primal grid planes

Source problems need ``constant`` or ``trig`` coefficients (the manufactured
forcing differentiates them). Eigenproblems take any type; with constant
scalar coefficients the exact spectrum is known, otherwise each level is
compared with the next and the table shows the next-to-finest level.

.. code-block:: bash

   hodge-cli -hodge_problem eigen -hodge_dim 2 -hodge_k 1 -hodge_bc_x essential \
             -hodge_physics electromagnetics \
             -hodge_coef_permittivity "layers:x:0.5:1,4|constant:2" -hodge_coef_permeability constant:3 \
             -hodge_cells 16 -hodge_levels 4 -hodge_solve

Actions
-------

``-hodge_describe`` (default)
   Print the problem and the boundary-condition plan.
``-hodge_bc_table``
   Print the boundary-condition mapping table (see :doc:`../theory/discrete`).
``-hodge_solve``
   Solve on every level and print one row per level: mesh size, global
   unknowns, number of harmonic forms, the relative max-norm and discrete
   :math:`L^2` errors of :math:`u`, the :math:`L^2` errors of :math:`du` and
   :math:`\delta u`, and the Krylov iterations; then the observed rates
   between levels. Errors are taken against the de Rham projection of the
   exact solution, after the harmonic part of the computed solution is set to
   that of the exact one.
``-hodge_problem eigen -hodge_solve``
   Solve the eigenproblem on every level. The first table has one row per
   level: mesh size, size of the eigenproblem (free dofs), modes compared,
   converged eigenpairs, computed zero eigenvalues and the Betti number
   (they must agree). The second has one row per mode at the finest level:
   exact and computed eigenvalue, relative eigenvalue error (absolute for a
   zero eigenvalue), the angle :math:`\lVert\sin\Theta\rVert_F` between the
   exact and computed eigenspaces, the largest relative max-norm error of an
   exact eigenform's projection on the computed eigenspace, and the observed
   rates of the eigenvalue error and of the angle between the last two
   levels. Angles at round-off give meaningless rates.
``-hodge_output FILE.h5``
   With ``-hodge_solve``, also write a results file: the problem
   description, the mesh and fields of every level and the convergence data
   (for eigenproblems, the spectra and the computed eigenforms),
   in one HDF5 file (see :doc:`results`), plus ``FILE.xmf`` for ParaView and
   VisIt.

Linear solvers
--------------

The primal system is symmetric positive semi-definite and uses CG with GAMG
(no preconditioner when matrix-free), relative tolerance
:math:`10^{-12}`, under the options prefix ``hodge_``. The mixed system uses
FGMRES with a full Schur-complement ``PCFIELDSPLIT`` under the prefix
``hodge_mixed_``, with fields ``sigma`` and ``u``. Both run through DecLib's
``LinearSolver``. The :math:`\sigma` block is diagonal, so DecLib's
``schur_complement`` assembles the exact Schur complement, which
preconditions the Schur block, and FGMRES converges in one iteration; the
inner solves default to

.. code-block:: text

   -hodge_mixed_fieldsplit_sigma_ksp_type preonly -hodge_mixed_fieldsplit_sigma_pc_type jacobi
   -hodge_mixed_fieldsplit_u_ksp_type cg -hodge_mixed_fieldsplit_u_pc_type gamg
   -hodge_mixed_fieldsplit_u_ksp_rtol 1e-13

Any of these can be overridden on the command line. Harmonic forms are
attached to both systems as a null space (and, for the mixed system, by
DecLib to its Schur complement, which is singular too). MUMPS is a robust direct fallback
when there are none, for example
``-hodge_ksp_type preonly -hodge_pc_type lu -hodge_pc_factor_mat_solver_type mumps``.

Eigensolvers
------------

The eigenproblem is solved with SLEPc, under the options prefix
``hodge_eigen_`` (see :doc:`../theory/discrete`). The defaults are
Krylov-Schur with shift-and-invert about :math:`-1`, a direct :math:`LDL^T`
factorization of the shifted matrix by MUMPS with a tiny pivoting threshold,
and tolerance :math:`10^{-11}`. The factorization takes the prefix
``hodge_eigen_st_`` in both formulations (the mixed problem is
shift-inverted by hand on its :math:`u`-dofs, with DecLib's ``LinearSolver``
factoring the monolithic :math:`A + B` under that prefix, so
``-hodge_eigen_st_type`` applies to primal only):

.. code-block:: text

   -hodge_eigen_st_type sinvert -hodge_eigen_st_ksp_type preonly
   -hodge_eigen_st_pc_type cholesky -hodge_eigen_st_pc_factor_mat_solver_type mumps
   -hodge_eigen_st_mat_mumps_cntl_1 1e-6 -hodge_eigen_st_mat_mumps_icntl_14 200
   -hodge_eigen_st_ksp_error_if_not_converged -hodge_eigen_eps_tol 1e-11

A second solve, with the eigenvectors found so far deflated, checks that no
eigenvalue below the wanted ones was missed, and the solve is repeated with
more pairs if one was (see :doc:`../theory/discrete`). Without MUMPS the
factorization is PETSc's LU. Any SLEPc option can be
given, for example ``-hodge_eigen_eps_view`` or ``-hodge_eigen_eps_monitor_conv``.
HodgeLaplacianDEC needs SLEPc for eigenproblems; without it,
``-hodge_problem eigen -hodge_solve`` reports that it is unsupported.

