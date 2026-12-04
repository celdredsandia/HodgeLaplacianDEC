Quickstart
==========

This page solves one source problem and one eigenproblem with ``hodge-cli``,
then runs the same kind of study from a configuration file with
``hodge-flow``. It assumes a build as in :doc:`installation`, with
``hodge-cli`` in ``build/``.

A source problem
----------------

A straight 1-form in 2D (a vector field :math:`u` read through :math:`u^\flat`)
with essential conditions on the faces normal to :math:`x` and natural ones on
the faces normal to :math:`y`, on :math:`16^2`, :math:`32^2` and
:math:`64^2` cells, against a manufactured solution:

.. code-block:: console

   $ build/hodge-cli -hodge_dim 2 -hodge_k 1 -hodge_bc_x essential -hodge_bc_y natural \
                     -hodge_cells 16 -hodge_levels 3 -hodge_solve
   source n=2 k=1 straight straight_on_primal primal data=homogeneous bc=x:essential/essential,y:natural/natural cells=16x16
   form: straight 1-form in 2D, hosted on the primal complex
     x-low: essential -> essential dofs
     x-high: essential -> essential dofs
     y-low: natural -> implicit natural
     y-high: natural -> implicit natural
    level            h       dofs harm      err_max       err_l2     err_l2_d err_l2_delta    its
        0   6.2500e-02        544    1   1.5368e-02   1.4628e-02   1.6943e-02   9.6303e-03     27
        1   3.1250e-02       2112    1   3.8242e-03   3.6338e-03   4.2145e-03   2.3961e-03     54
        2   1.5625e-02       8320    1   9.5493e-04   9.0703e-04   1.0523e-03   5.9830e-04    104
   rate 0->1: max 2.007  l2 2.009
   rate 1->2: max 2.002  l2 2.002

The header says how each face's condition is imposed (see
:doc:`../theory/discrete`). ``harm`` is the number of harmonic forms (one
here: :math:`dy`), the error columns are relative errors of :math:`u`,
:math:`du` and :math:`\delta u` against the de Rham projection of the exact
solution, and ``its`` the Krylov iterations. The errors fall by four per
level: second order. :doc:`../user-guide/cli` lists every option (twisted
forms, the other grid mapping, the mixed formulation, inhomogeneous boundary
data, matrix-free operators, MPI).

An eigenproblem
---------------

The same form type and boundary conditions, the six lowest eigenpairs:

.. code-block:: console

   $ build/hodge-cli -hodge_problem eigen -hodge_dim 2 -hodge_k 1 -hodge_bc_x essential \
                     -hodge_bc_y natural -hodge_cells 16 -hodge_levels 2 -hodge_eigen_count 6 -hodge_solve
   ...
    level            h       dofs  modes   conv   zero  betti
        0   6.2500e-02        512      7     20      1      1
        1   3.1250e-02       2048      7     20      1      1
   mode          exact       computed     rel_err       angle     vec_max    rate angle_r
      0     0.00000000     0.00000000   5.529e-14   4.700e-15   8.660e-15   -1.89   -1.51
      1     9.86960440     9.86167978   8.029e-04   1.252e-14   1.252e-14    2.00   -1.42
      2     9.86960440     9.86167978   8.029e-04   1.252e-14   1.252e-14    2.00   -1.42
      3    19.73920880    19.72335955   8.029e-04   4.699e-15   3.446e-15    2.00   -0.97
      4    19.73920880    19.72335955   8.029e-04   4.699e-15   3.446e-15    2.00   -0.97
      5    39.47841760    39.35174573   3.209e-03   1.862e-12   2.110e-12    1.99   -0.80
      6    39.47841760    39.35174573   3.209e-03   1.862e-12   2.110e-12    1.99   -0.80

One zero eigenvalue, matching the Betti number; the others are
:math:`\pi^2(a^2 + b^2)` with their multiplicities, converging at order 2.
``angle`` is the angle between the computed eigenspace and the projections of
the exact eigenforms: round-off, because those projections are exact
discrete eigenvectors (see :doc:`../theory/discrete`). Its "rate" is
meaningless at that level.

Saving results
--------------

``-hodge_output results.h5`` writes the meshes, the forms and the tables to
one HDF5 file (and ``results.xmf`` for ParaView); :doc:`../user-guide/results`
describes the layout.

The same study with hodge-flow
------------------------------

``hodge-flow`` describes runs in YAML, checks them against a JSON Schema,
runs them, and summarizes and plots the results. Install it from the
repository root (``pip install -e ".[plot]"``, plus ``pyvista`` for 3D field
plots and DecLib's ``python/`` folder on ``PYTHONPATH`` for field plots), then:

.. code-block:: console

   $ hodge-flow template > run.yaml        # edit: dimension, degree, boundary, ...
   $ hodge-flow validate run.yaml
   $ hodge-flow run run.yaml -r results --cli build/hodge-cli
   $ hodge-flow collect results --plots --fields -p

``collect`` writes ``summary.md`` and ``summary.json``, convergence or
spectrum plots, and plots of the fields themselves. To run many
configurations, write a sweep (``hodge-flow generate``); see
:doc:`../user-guide/workflow` and the :doc:`../examples/index`.
