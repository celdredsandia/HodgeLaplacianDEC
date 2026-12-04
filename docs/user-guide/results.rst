Results files
=============

``hodge-cli -hodge_solve -hodge_output run.h5`` (or
``hodge::convergence_study`` with a ``declib::CheckpointFile``) writes
everything a run produces to one HDF5 file: the problem description, the
mesh and fields of every refinement level, and the convergence data. The
file is a DecLib checkpoint file, so DecLib loads its meshes and forms back
on any number of MPI ranks, and the ``.xmf`` file written next to it opens
the fields in ParaView or VisIt. Writing results needs DecLib built with
HDF5 (see :doc:`../getting-started/installation`).

Layout
------

On top of DecLib's own layout (``/meshes`` and ``/forms``, described in
DecLib's checkpointing guide), a results file has:

``/hodge`` (attributes)
   ``hodge_format_version`` (1), ``hodge_version`` and ``hodge_revision``
   (the git revision the library was configured from), ``summary`` (the
   one-line description the
   CLI prints), ``problem``, ``dimension``, ``degree``, ``orientation``,
   ``mapping``, ``formulation``, ``operator``, ``matrix_free``, ``boundary``
   (per axis, for example ``x:essential/natural;y:periodic``),
   ``boundary_data``, ``levels``, and ``solved_form``: ``u``, or ``star_u``
   when natural conditions on a dual-hosted form make the solver work with
   :math:`\star u` (see :doc:`../theory/discrete`), and ``field_kind``: how
   the saved forms are read as vectors, ``one_form`` for 1-forms in 2D and
   ``components`` otherwise.
``/hodge/convergence`` (datasets, one entry per level)
   ``level``, ``dofs``, ``harmonic``, ``iterations`` and ``reason`` (integers,
   shape (levels, 1)); ``h``, ``error_max``, ``error_l2``, ``error_l2_d`` and
   ``error_l2_delta`` (doubles, shape (levels,)); ``cells`` (integers, shape
   (levels, dimension)). The columns are those of the CLI's table; errors
   are relative.
Meshes ``level_<j>`` and forms on them
   ``solution_<j>`` (the computed solved form, with the harmonic part of the
   exact one), ``exact_<j>`` (the de Rham projection of the exact solved
   form) and ``error_<j>``, as cochains. For :math:`0 < k < n` their point
   values at the cell centres (vector proxies for 1-forms in 2D and
   :math:`(n-1)`-forms, components otherwise) are saved as
   ``solution_proxy_<j>``, ``exact_proxy_<j>`` and ``error_proxy_<j>``;
   these, and the 0- and :math:`n`-forms, are what the XDMF file shows.
   ``exact_field_<j>`` is the exact solved form evaluated at the cell
   centres, in the same space as the proxies (for every :math:`k`), from
   which ``hodge-flow collect`` measures the error of the reconstructed field
   (:doc:`workflow`).

Eigenproblems (``-hodge_problem eigen``, or ``hodge::eigen_study``) write
the same ``/hodge`` attributes and, instead of the convergence group and the
fields above:

``/hodge/spectrum`` (datasets; attributes ``levels`` and ``modes``)
   ``level``, ``dofs``, ``harmonic``, ``zero_modes``, ``converged`` and
   ``iterations`` (integers, one entry per level), ``h`` (doubles), and
   ``exact``, ``computed``, ``subspace_error`` and ``vector_error``
   (doubles, shape (levels, modes)). ``hodge::read_spectrum`` returns them
   as ``EigenResult`` values.
Meshes ``level_<j>`` and forms on them
   ``mode_<j>_<i>``, the computed eigenforms in increasing order of
   eigenvalue, normalized in the discrete :math:`L^2` inner product; for
   :math:`0 < k < n` also ``mode_<j>_<i>_proxy``.

Reading results
---------------

From C++, ``hodge::read_results`` returns the convergence data as
``SourceResult`` values, and DecLib loads the fields:

.. code-block:: cpp

   auto in = declib::CheckpointFile::open(PETSC_COMM_WORLD, "run.h5", declib::FileMode::Read);
   std::vector<hodge::SourceResult> r = hodge::read_results(*in);
   auto M = in->load_manifold("level_1");
   declib::Form u = in->load(M->space(1, declib::Orientation::Straight), "solution_1");

From Python, any HDF5 reader works; the convergence data needs nothing from
DecLib:

.. code-block:: python

   import h5py

   with h5py.File("run.h5") as f:
       print(f["hodge"].attrs["summary"].decode())
       c = f["hodge/convergence"]
       h, e = c["h"][()], c["error_l2"][()]

DecLib's Python bindings (``declib.io.CheckpointFile``) load the meshes and
forms as DecLib objects.
