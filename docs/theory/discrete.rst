Discretization with DecLib
==========================

.. note::

   This section grows with the code. Step 1 covers cochains, the grid
   mappings and the boundary conditions; the primal and mixed assemblies, the
   eigensolver set-up and the observed convergence rates are added in steps 2
   and 3.

Cochains and grid mappings
--------------------------

DecLib represents a :math:`k`-form by its *cochain*: one value per
:math:`k`-cell, the integral of the form over that cell (the de Rham map
:math:`R`). On a structured grid the primal complex is the grid itself; the
dual complex has one dual :math:`(n-k)`-cell crossing each primal
:math:`k`-cell. Primal cells carry inner orientations and dual cells outer
orientations, so straight forms naturally live on the primal complex and
twisted forms on the dual. DecLib makes this choice explicit with a
``GridMapping``:

- ``straight_on_primal`` (the usual DEC convention, the default here):
  straight forms on primal cells, twisted forms on dual cells;
- ``twisted_on_primal`` (the finite-volume convention): the reverse.

Under either mapping a straight :math:`k`-form and a twisted
:math:`(n-k)`-form are stored on the same primal cells, so the diagonal Hodge
star is a pointwise scaling by the ratio of cell measures, and :math:`d` is
the (signed) incidence matrix of the hosting complex. Both mappings are
supported throughout HodgeLaplacianDEC and covered by the tests.

The discrete Hodge Laplacian is :math:`\Delta = d\delta + \delta d` with
:math:`\delta = (-1)^{n(k+1)+1}\star^{-1} d \star` (``declib::hodge_laplacian``).
The tests check that it agrees with the exact Laplacian of the manufactured
solutions at second order on periodic grids, for every :math:`n`, :math:`k`,
orientation and mapping.

Boundaries
----------

On a bounded axis the dual complex is closed by *extended* dual cells lying
in the boundary itself. A form hosted on the dual complex has no degrees of
freedom on the boundary; the extended cells hold its boundary values
(``Form::set_boundary_values``, zero by default), and the dual-complex
:math:`d` reads them, so the discrete Stokes theorem holds with boundary
terms. A form hosted on the primal complex has values on boundary cells,
which can be constrained (``FormSpace::with_essential`` and
``apply_essential``).

What each mechanism imposes
   Applying :math:`\Delta` to a form hosted on the **dual** complex reads its
   extended boundary values (:math:`\tr u`) through :math:`d`, and those of
   :math:`\delta u` through :math:`d\delta`: zero data imposes the
   *essential* conditions :math:`\tr u = 0`, :math:`\tr\delta u = 0`. For a
   form hosted on the **primal** complex, :math:`d` needs no boundary data,
   but :math:`\delta = \pm\star^{-1} d \star` applies the dual :math:`d` to
   :math:`\star u` and :math:`\star du`, whose extended boundary values are
   zero: an unconstrained primal form gets the *natural* conditions
   :math:`\tr\star u = 0`, :math:`\tr\star du = 0`.

Essential conditions on primal forms
   Constraining the boundary values of a primal :math:`k`-form fixes
   :math:`\tr u`. For :math:`k = 0` that is all (there is no :math:`\delta u`).
   For :math:`k \ge 1`, however, the zero extended data of :math:`\star u`
   would still impose :math:`\tr\star u = 0` through :math:`\delta u` instead
   of :math:`\tr\delta u = 0`, and the solution would not converge. The
   correct operator is the Laplacian of the *relative* cochain complex, in
   which :math:`\sigma = \delta u` is constrained on the essential faces as
   well:

   .. math::

      \Delta_E = d_{k-1} P_{k-1} \delta_k + \delta_{k+1} d_k,

   where :math:`P_{k-1}` zeroes the boundary values of :math:`(k-1)`-forms on
   the essential faces and the boundary values of :math:`u` are eliminated by
   ``apply_essential``. This is exactly the eliminated mixed problem with
   :math:`\sigma` and :math:`u` in the relative spaces.
   ``declib::hodge_laplacian`` builds :math:`\Delta_E` whenever its space
   carries essential conditions, with ``declib::boundary_projection`` as
   :math:`P_{k-1}`, so HodgeLaplacianDEC calls it directly.

Natural conditions on dual forms
   DecLib has no direct mechanism (the extended dual cells always carry the
   tangential trace). HodgeLaplacianDEC solves for :math:`v = \star u`
   instead: :math:`v` has degree :math:`n-k` and the opposite orientation, it
   is hosted on the primal complex, :math:`\Delta\star = \star\Delta`, and
   :math:`\star` swaps essential and natural conditions face by face. The
   discrete operators are conjugate exactly, :math:`\Delta_v \star = \star
   \Delta_u` (checked by the tests), so this is not an approximation.

The mapping table
-----------------

``hodge-cli -hodge_bc_table`` prints the mechanism chosen for every form type;
a test keeps this copy in sync with the code.

.. include:: bc-table.md
   :parser: myst_parser.sphinx_

Every cell is exercised by a test that solves a source problem with a
manufactured solution and checks second-order convergence, on 1, 2 and 4 MPI
ranks, for boundary configurations that mix essential and natural faces (one
axis always has mixed faces, so there are no harmonic forms in step 1).
