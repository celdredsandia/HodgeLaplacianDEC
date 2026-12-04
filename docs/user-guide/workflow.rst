Workflow: configurations, sweeps and batch runs
===============================================

``hodge-flow`` is the Python front end to ``hodge-cli``. It describes each
simulation by a YAML configuration validated by a JSON Schema, expands sweeps
into many configurations, runs them (in parallel, under MPI, resuming after an
interruption), and collects the results files into tables and figures.
``hodge-cli`` itself never reads YAML: ``hodge-flow`` turns a configuration
into the PETSc options described in :doc:`cli`, so the CLI stays usable on
its own.

Install it from the repository root (Python 3.10 or later; ``[plot]`` adds
matplotlib for figures):

.. code-block:: bash

   pip install -e ".[plot]"
   export HODGE_CLI=$PWD/build/hodge-cli    # or put hodge-cli on PATH, or pass --cli

Configurations
--------------

A configuration describes one problem and its convergence study:

.. code-block:: yaml

   problem: source              # source | eigen
   dimension: 2
   degree: 1
   orientation: twisted         # straight | twisted
   grid_mapping: straight_on_primal
   formulation: mixed           # primal | mixed
   mesh: {cells: 8, lengths: 1.0}
   boundary:                    # axes left out are periodic
     x: essential
     y: {low: essential, high: natural}
   boundary_data: inhomogeneous
   refinement: {levels: 4, factor: 2}
   solver_options: {hodge_mixed_ksp_rtol: 1.0e-12}   # any PETSc/SLEPc option, without the dash

Material coefficients go in ``coefficients`` (:doc:`../theory/coefficients`):
a ``physics`` and physically named coefficients, each a number (a constant),
a string in hodge-cli's grammar (:doc:`cli`) or, for a diagonal tensor, a
list of one entry per axis:

.. code-block:: yaml

   coefficients:
     physics: electromagnetics    # diffusion | electromagnetics
     permittivity: ["layers:x:0.5:1,4", 2]
     permeability: 3
     average: layered             # layered | arithmetic | harmonic | point

``hodge-flow validate`` checks that every name enters the problem, that
tensors have one entry per axis where a tensor is allowed, and that source
problems use constant or trig coefficients. ``sweeps/material-source.yaml``
and ``sweeps/material-eigen.yaml`` are the coefficient matrices.

An eigenproblem replaces ``boundary_data`` (eigenproblems always use
homogeneous conditions) with ``eigen: {count: 10}``. The schema,
``python/hodge_flow/hodge-run.schema.json``, holds every field's type, default
and description, and the rules that cross fields: the degree is at most the
dimension, per-axis lists have one entry per axis, a box has no boundary entry
for an axis it lacks, a face of a periodic axis carries no condition,
eigen-only and source-only fields stay with their problem, and
``matrix_free`` needs the primal formulation and the ``declib`` operator.

.. code-block:: bash

   hodge-flow template > run.yaml      # every field, commented, with defaults
   hodge-flow validate run.yaml        # schema and semantic checks, one message per problem
   hodge-flow options run.yaml         # the PETSc options hodge-cli will get

Reference
~~~~~~~~~

.. include:: _generated/config-reference.rst

The template that ``hodge-flow template`` prints:

.. literalinclude:: _generated/config-template.yaml
   :language: yaml

Sweeps
------

A sweep is a base configuration plus lists of values; ``generate`` writes one
configuration per combination of the lists, after ``where`` (keep) and
``exclude`` (drop) rules:

.. code-block:: yaml

   base: {problem: source, boundary_data: inhomogeneous, refinement: {levels: 2}}
   vary:
     dimension: [1, 2, 3]
     degree: [0, 1, 2, 3]
     formulation: [primal, mixed]
     mesh.cells: [8, 16]          # dotted paths reach nested fields
   exclude:
     - {formulation: mixed, degree: 0}
     - {dimension: 3, mesh.cells: 16}

A rule matches when every field it names matches, by equality,
``{not: value}`` or ``{in: [...]}``. Combinations that fail the schema, such
as ``degree: 3`` in 2D, are dropped and counted, so a sweep can be written as
a plain product. Lists that depend on each other, such as boundary sets with
a ``z`` axis only in 3D, go in a list of sub-sweeps under ``sweeps:``, each
expanded on its own with the top-level ``base`` merged in.

Files are named ``<problem>-n<n>k<k>-<orientation><host>-<formulation>-<bc>-<hash>``,
for example ``source-n2k1-tp-mixed-EEN-1a2b3c4d``: ``tp`` is twisted under
``straight_on_primal``, the boundary letters are one per axis (``P``
periodic, ``E`` essential, ``N`` natural, two letters for low and high), and
the hash of the normalized configuration keeps names unique and stable. A
``name`` field replaces the readable part.

``sweeps/step2-source.yaml`` and ``sweeps/step3-eigen.yaml`` reproduce the
240-run convergence matrices of the source and eigenproblem tests:

.. code-block:: bash

   hodge-flow generate sweeps/step2-source.yaml -o configs/step2
   hodge-flow run configs/step2 -r results/step2 --jobs 4
   hodge-flow collect results/step2 --plots

Running
-------

``hodge-flow run CONFIG|FOLDER... -r RESULTS`` runs each configuration in its
own folder ``RESULTS/<name>/``:

``config.yaml``
   the configuration as given;
``hodge.opts``
   the PETSc options file, run as
   ``hodge-cli -options_file hodge.opts -hodge_solve -hodge_output results.h5``;
``log.txt``
   everything hodge-cli printed;
``results.h5``, ``results.xmf``
   the results file (see :doc:`results`) unless ``output: false``;
``run.json``
   the command, exit status, start time, wall time, the configuration hash,
   the host, and the DecLib and HodgeLaplacianDEC versions read back from
   the results file (``declib_version``, ``hodge_version``,
   ``hodge_revision``).

``--jobs N`` runs N configurations at a time; ``--mpi N`` (or the
configuration's ``ranks``) runs each under ``mpiexec -n N``, with launcher
flags from ``--mpiexec-flags``. A run whose ``run.json`` records success for
the same configuration hash is skipped, so rerunning a batch resumes it;
``--force`` reruns everything. ``--dry-run`` prints the commands only.

Collecting results
------------------

``hodge-flow collect RESULTS`` reads every run folder and writes:

``summary.json``
   one record per run: the problem, the finest-level errors and the last
   observed rates for source problems; the Betti number, the computed zero
   modes, the largest eigenvalue, angle and eigenvector errors and the lowest
   eigenvalue rate for eigenproblems; the status of runs without results.
``summary.md``
   the same as Markdown tables (``--print`` shows them).
``plots/`` (with ``--plots``)
   per run, the errors against :math:`h` with reference slopes 2 and 4
   (source), or the computed and exact spectrum, the relative error per mode
   and level, and the eigenvalue errors against :math:`h` (eigen); and
   ``rates.png``, the lowest observed rate of every run, to spot outliers.

The tables come from the results files' ``/hodge`` groups, read with h5py, so
collecting needs neither PETSc nor DecLib. From Python:

.. code-block:: python

   from hodge_flow import results, plot

   runs = results.collect("results/step2")
   r = runs[0].results                 # /hodge attributes and tables
   fig = plot.plot_convergence(r)

Fields on the mesh
------------------

The meshes and forms in a results file (solutions, exact solutions, errors,
eigenforms) are DecLib data, so hodge-flow loads, reconstructs and plots them
with DecLib's ``declib.post`` package (h5py and NumPy; matplotlib in 1D and
2D, pyvista in 3D; no PETSc). It lives in DecLib's ``python/`` folder: put that
folder on ``PYTHONPATH``, or install DecLib's Python package. CTest finds it in
the DecLib sources it builds against (or ``-DHODGE_DECLIB_PYTHON_DIR=...``).
Without it, everything above still works and the field errors and plots are
left out.

**Reconstructed-field error.** For each level of a source problem, the
computed solved form is reconstructed to point values at the cell centres
with ``declib.post.proxy`` (the same scheme as DecLib's
``ProxyReconstruction``) and compared with the exact field at the same points,
which hodge-cli saves as ``exact_field_<j>``. ``collect`` adds the relative
errors ``field_error_l2`` (cell-volume weighted, over all components) and
``field_error_max`` (largest component), and their observed rates, to the
summary and to the convergence plot (dashed lines, open markers). On uniform
grids they are second order, like the cochain errors.

**Field plots.** ``collect --fields`` (or ``hodge-flow plot RUN...``) writes,
for each run at the finest level (``--level`` picks another):

- source problems, ``<run>-fields``: the computed and exact solved form and
  the error. 1D: lines (0-forms) or one value per cell (1-forms, as
  densities). 2D: colour maps for scalars (a diverging map for the error),
  the magnitude with direction arrows for vector proxies. 3D (pyvista, off
  screen, PNG): slices for scalars, glyphs for vectors; the error goes to
  ``<run>-error.png``.
- eigenproblems, ``<run>-modes``: the first ``--modes`` eigenforms (6 by
  default), with their eigenvalues.

The vector reading follows the solver: 1-forms in 2D as :math:`u^\flat`
(``field_kind`` = ``one_form`` in ``/hodge``), all other degrees as their
components in the basis :math:`dx^I`.

.. code-block:: console

   hodge-flow collect results/step2 --plots --fields
   hodge-flow plot results/step3/eigen-n2k1-* --modes 9 -o figures

.. code-block:: python

   from hodge_flow import fields, results

   run = results.load_run("results/step2/source-n2k1-sp-primal-EP-1a2b3c4d")
   run.results.table["field_error_l2"]          # per level
   fields.plot_fields(run, "figures", level=0)
