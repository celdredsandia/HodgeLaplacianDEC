Discretization with DecLib
==========================

This chapter describes how HodgeLaplacianDEC discretizes the problems of
:doc:`forms` with DecLib: cochains and the two grid mappings, the de Rham map
and the diagonal Hodge star, the boundary mechanisms and their data, the
primal and mixed assemblies, harmonic forms, point values for plots and field
errors, the observed convergence of the source problem, the eigenproblem, and
what changes on unstructured grids.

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

The de Rham map and the exterior derivative
   :math:`R\omega` collects the integrals of :math:`\omega` over the
   :math:`k`-cells; DecLib computes them by Gauss quadrature on each cell
   (``FormSpace::from_function``, exact for polynomials of degree 4 by
   default), whose error is far below the second-order discretization
   error. The discrete
   :math:`d` is the coboundary: the value of :math:`d\alpha` on a
   :math:`(k+1)`-cell is the signed sum of the values of :math:`\alpha` on
   its faces. By Stokes' theorem :math:`d R = R d` exactly, so :math:`d`
   introduces no discretization error, and :math:`d d = 0` holds to
   round-off on both complexes. All the approximation is in the Hodge star.

The diagonal Hodge star
   The star maps a primal :math:`k`-cochain to a dual :math:`(n-k)`-cochain
   cell by cell,

   .. math::

      (\star_h \alpha)_{\star\sigma} = \frac{|\star\sigma|}{|\sigma|}\, \alpha_\sigma ,

   where :math:`|\cdot|` is the length, area or volume and the sign comes
   from the pairing of the inner orientation of :math:`\sigma` with the
   outer orientation of :math:`\star\sigma`. The star of a dual cochain
   is the reciprocal scaling, with the sign that makes
   :math:`\star\star = (-1)^{k(n-k)}`. It is exact for a form that is constant over the
   two cells, and second order on uniform grids, where the centres of
   :math:`\sigma` and :math:`\star\sigma` coincide. On a bounded axis the
   dual cells that cross the boundary are cut by it: half cells next to a
   face, quarter (and eighth) cells at edges and corners. Their measures are
   the cut ones, which is where the boundary-cell effects in `Observed
   convergence`_ come from. The weights :math:`|\star\sigma|/|\sigma|` are
   also the discrete :math:`L^2` inner product (`Primal and mixed
   assembly`_).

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
``apply_essential``). Constrained values are degrees of freedom with known
values: the solvers eliminate them, moving their contribution to the
right-hand side, and work on the free ones only (the eigensolver restricts
its matrices to the free dofs, so the constraints add no spurious
eigenvalues).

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

Every cell is exercised by tests that solve source problems with
manufactured solutions and check second-order convergence on 1, 2 and 4 MPI
ranks (see `Observed convergence`_).

Boundary data
-------------

An essential face carries two traces, :math:`\tr u` and :math:`\tr\delta u`;
a natural face carries :math:`\tr\star u` and :math:`\tr\star du`. All four
are declared on the solution space, as DecLib boundary conditions, and none
is assembled by hand. In DecLib's vocabulary, data on primal-hosted dofs are
*essential* (``declib::EssentialCondition``, ``FormSpace::with_essential``)
and data on the extended dual boundary cells are *natural*
(``declib::NaturalCondition``, ``FormSpace::with_natural``):

Essential dofs (primal-hosted forms)
   ``value`` is :math:`\tr u`: the constrained values of :math:`u` are the
   de Rham projection of the exact solution. ``codifferential_value`` is
   :math:`\tr\delta u`: :math:`\sigma = \delta u` is fixed to its projection
   :math:`g_\sigma` on the :math:`(k-1)`-dofs of the essential regions, where
   :math:`P_{k-1}` removes :math:`\delta x`.
Dual boundary cells (dual-hosted forms)
   ``value`` is :math:`\tr u` and ``codifferential_value`` is
   :math:`\tr\delta_w u`, written on the extended dual boundary cells of
   :math:`u` and of :math:`\sigma`.
Implicit natural (primal-hosted forms)
   :math:`\delta = \pm\star d\star` reads the extended boundary cells of
   :math:`\star u` and of :math:`\star du`. ``star_value`` is
   :math:`\tr\star_w u` and ``star_derivative_value`` is
   :math:`\tr\star_w du`, the weighted fluxes when the Hodge star carries a
   material.

Natural data on a dual-hosted form become essential data on
:math:`v = \star u`. ``declib::hodge_laplacian`` applied to the solution
expression gives each intermediate form its data: with
:math:`\sigma = P\,\delta_w u + g_\sigma`, it is the affine operator

.. math::

   L u = d\sigma + \delta_w du,

where each term reads the declared data of its own form. Its linear part is
the relative Hodge Laplacian of the space, and its constant part is
:math:`d` and :math:`\delta` of the lifts of the data. ``declib::LinearProblem``
moves the constant part to the right-hand side, and ``declib::LinearSolver``
writes the essential values and the dual-boundary :math:`\tr u` into the
solution. The mixed formulation uses the same declarations: the space of
:math:`\sigma` carries :math:`\tr\delta u` (essential on primal-hosted
:math:`\sigma`, natural on dual-hosted :math:`\sigma`), and its rows are the
affine terms ``hodge_laplacian_terms`` returns. The test
``Source.DeclaredTracesMatchTheHandBuiltAffineParts`` checks both against the
affine parts this project used to assemble by hand.

The manufactured solutions exercise all four traces. On top of a separable
solution that satisfies the homogeneous conditions, each inhomogeneous trace
gets a term that is nonzero in that trace only. For example,
:math:`\delta\chi` with :math:`\chi` free on the essential faces has
:math:`\tr\delta\chi \ne 0` but :math:`\delta\delta\chi = 0`, and
:math:`d\phi` with :math:`\phi` homogeneous has :math:`\tr d\phi = 0` but
:math:`\tr\delta d\phi \ne 0`. The essential and natural classes are closed
under :math:`d` and :math:`\delta` face by face, so each term leaves the other
conditions homogeneous (``ManufacturedForm::exact_solution``).

Primal and mixed assembly
-------------------------

Let :math:`W_j` be the diagonal of the discrete :math:`L^2` inner product on
:math:`j`-forms: the diagonal Hodge star times the signs of the topological
pairing, so :math:`(\alpha, \beta) = \alpha^T W_j \beta` with all entries
positive. With :math:`D = d_{k-1}` and :math:`D_k = d_k`, the codifferential is
exactly the adjoint of :math:`d` in this inner product,
:math:`\delta_k = W_{k-1}^{-1} D^T W_k`. The tests check this by comparing
DecLib's operator with a hand-built one to round-off.

Primal
   Multiplying :math:`\Delta_E` by :math:`W_k` gives the symmetric positive
   semi-definite system

   .. math::

      K = W_k D P W_{k-1}^{-1} P D^T W_k + D_k^T W_{k+1} D_k,
      \qquad K u = W_k (f - a_\Delta),

   where :math:`a_\Delta` is the constant part of the affine Laplacian
   above (zero for homogeneous data).

   ``-hodge_operator declib`` is :math:`W_k` (``declib::diagonal``) times
   ``declib::hodge_laplacian`` of the solution expression, whose constant
   part is :math:`W_k a_\Delta`; ``composed`` builds :math:`K` from
   :math:`D`, :math:`D_k` and the weights with DecLib's operator algebra
   (``declib::transpose`` and products); ``-hodge_matrix_free`` applies the
   operator without assembling it. A ``declib::LinearProblem`` holds
   :math:`K`, the right-hand side and the harmonic forms as null space, and a
   ``declib::LinearSolver`` imposes the essential conditions of the solved
   space by elimination, which keeps :math:`K` symmetric. With the
   ``composed`` operator the constant is taken from the ``declib`` one.
Mixed
   With :math:`\sigma = \delta u` as a second unknown, the system is
   symmetric indefinite:

   .. math::

      \begin{bmatrix} -W_{k-1} & D^T W_k \\ W_k D & D_k^T W_{k+1} D_k \end{bmatrix}
      \begin{bmatrix} \sigma \\ u \end{bmatrix}
      =
      \begin{bmatrix} -W_{k-1} a_\sigma \\ W_k (f - a_\delta) \end{bmatrix},

   where :math:`a_\sigma` and :math:`a_\delta` are the constant parts of
   the affine terms :math:`\delta_w u` and :math:`\delta_w du` of
   ``declib::hodge_laplacian_terms``, from the natural data of the
   solution space.

   It is a ``declib::MultiOperator`` on the two-component
   ``declib::MultiFormSpace`` (``sigma``, ``u``), whose components carry the
   boundary conditions: those of :math:`u`, and :math:`\tr\delta u` on
   :math:`\sigma` (essential :math:`g_\sigma` on a primal-hosted
   :math:`\sigma`, natural on a dual-hosted one). The ``declib::LinearSolver`` eliminates those dofs with
   their data, assembles a ``MATNEST`` and preconditions it with a Schur
   field split whose Schur complement is ``declib::schur_complement``, which
   is :math:`K` exactly because :math:`-W_{k-1}` is diagonal.

Why they coincide
   The first row gives :math:`\sigma = W_{k-1}^{-1} D^T W_k u + a_\sigma`,
   and substituting it into the second row gives :math:`K` and the primal
   right-hand side exactly. With a diagonal star nothing is approximated by
   the elimination, so the two formulations give the same solution to solver
   tolerance (a test checks every case). The mixed form needs
   :math:`W_{k-1}` but never its inverse, which matters once the star is
   not diagonal (a Galerkin star, or unstructured grids): the eliminated
   operator would then be dense.

Harmonic forms
--------------

On a box with per-axis conditions, the discrete harmonic :math:`k`-forms
(the kernel of :math:`K` on the constrained space) are spanned by the
constant forms :math:`dx^A`, :math:`|A| = k`, whose axes include every axis
with essential conditions on both faces and no axis with natural conditions
on both faces. An axis with one face of each kind has no cohomology at all.
Their number is the coefficient of :math:`t^k` in the product of the per-axis
Poincaré polynomials: periodic :math:`1 + t`, natural :math:`1`, essential
:math:`t`, mixed :math:`0`. The tests check this count and that each basis
form is in the kernel of the assembled operator to round-off.

The basis, orthonormalized in the :math:`W_k` inner product, is attached to
the primal system (and as :math:`(0, h)` to the mixed one) as a PETSc null
space. The Krylov solvers then find the solution orthogonal to it, and the
harmonic part is set to that of the exact solution before errors are
measured.

Point values and field errors
-----------------------------

Cochains are integrals, so plots and pointwise comparisons need point values.
DecLib's ``ProxyReconstruction`` (and ``declib.post.proxy``, its NumPy twin)
evaluates the cubical Whitney form of a cochain at the cell centres: each
value divided by its cell's measure, averaged over the :math:`2^{n-k}` cells
of the stratum around the centre. It returns the :math:`\binom{n}{k}`
components in the basis :math:`dx^I`, or for 1-forms and
:math:`(n-1)`-forms the vector proxy (:math:`u` of :math:`u^\flat`, or
:math:`F` of :math:`i_F\,\mathrm{vol}`); HodgeLaplacianDEC reads 1-forms in 2D
as :math:`u^\flat` and everything else by components, as the manufactured
solutions do. The reconstruction is exact for constant fields and second
order on uniform grids, first order in a layer next to a non-periodic
boundary.

The results file holds the exact solved form at the cell centres
(``exact_field_<j>``), and ``hodge-flow collect`` measures the relative error
of the reconstructed solution against it, in the cell-volume weighted
:math:`L^2` norm and the max norm. It combines the discretization error and
the reconstruction error, and converges at order 2 like the cochain errors
(:doc:`../examples/index`).

Observed convergence
--------------------

Errors are relative and taken against the de Rham projection of the exact
solution: the max norm and the discrete :math:`L^2` norm
:math:`\lVert e\rVert^2 = e^T W_k e` of :math:`u`, and the :math:`L^2`
norms of :math:`du` and :math:`\delta u` (the discrete ones read the
boundary data). The test matrix covers :math:`n = 1, 2, 3`, every :math:`k`,
both orientations, both mappings, both formulations, and the boundary sets
all periodic, all essential, all natural and one per-face mix, all with
inhomogeneous data. That is 240 convergence studies. Between
:math:`16^n` and :math:`32^n` cells (:math:`8^3` and :math:`16^3` in 3D),
all four errors converge at order 2 (observed 1.9 to 2.1), apart from two
effects of the boundary cells of the dual complex.

The dual complex's boundary cells are half cells, and quarter or eighth
cells at corners. The diagonal Hodge star places each one at its primal
partner on the boundary, so a half dual cell's value behaves like the
integrand at the boundary times the half-cell measure, not like the integral
over the half cell. The two differ by a relative :math:`O(h)`, which shows
when the exact solution's normal derivative there does not vanish. Data that
vanish (sine-type solutions at essential faces, cosine-type at natural
ones) hide the effect.

Half cells of dual-hosted forms with data
   For a dual-hosted :math:`k`-form with data on its extended boundary cells,
   the values on the half cells next to the boundary carry an :math:`O(h)`
   relative error. That is a layer of width :math:`h`, so the :math:`L^2`
   rate drops toward :math:`3/2` and the max-norm rate toward 1, in
   :math:`u` for :math:`1 \le k < n` (its own cells include half cells) and
   in :math:`du` for every :math:`k < n`. Observed: :math:`du` 1.45 to 1.5;
   :math:`u` in :math:`L^2` 1.68 (2D) and 1.72 to 1.76 (3D); max 1.0 (2D,
   :math:`k = 1`).
Corners of primal-hosted forms with natural data
   For a primal-hosted :math:`k`-form, :math:`k \ge 1`, with nonzero natural
   data on two or more axes, :math:`\star u` and :math:`\star du` have quarter
   cells at the corners (and edges in 3D) where natural faces meet. The
   resulting error is local, so the :math:`L^2` rates stay at 2 (observed
   1.84 to 2.05) while the max-norm rate drops toward 1 (observed 1.1 to
   1.3).

Neither effect is a defect in how the data are imposed. The Hodge star
conjugates the two cases exactly: the twisted :math:`k`-form problem with a
source :math:`f` is the straight :math:`(n-k)`-form problem with the dual
conditions and the source :math:`\star R f`. Its operators, boundary terms
and harmonic forms correspond to round-off, and the starred solution agrees
with the conjugate solution to solver tolerance. A test checks this for every
case. Measured against the projection :math:`R\star u` on the primal grid,
the starred twisted solution converges at order 2. Only the reference
projection on the half dual cells differs. A non-diagonal star, or a
boundary-corrected one, would remove both effects. The convergence tests
assert order 2 (rate above 1.7) everywhere else, and in these two
categories rates above 1.4 in :math:`L^2` and above 0.9 in the max norm.

The eigenproblem
----------------

The eigenproblem :math:`\Delta u = \lambda u` with homogeneous conditions is
solved with SLEPc (``hodge::solve_eigen``) in either formulation. Both are
generalized symmetric problems:

primal
   :math:`K x = \lambda W_k x`, with :math:`K = W_k \Delta_E` and
   :math:`W_k` diagonal and positive, restricted to the free dofs.
   Restricting the matrices, rather than zeroing constrained rows and putting
   a unit on the diagonal, adds no spurious eigenvalues.
mixed
   :math:`A z = \lambda B z`, with :math:`A` the mixed matrix and
   :math:`B = \mathrm{diag}(0, W_k)`, restricted to the free :math:`\sigma`-
   and :math:`u`-dofs. :math:`B` is singular, which adds infinite
   eigenvalues. Shift-and-invert about :math:`-1` turns the pencil into
   :math:`T = (A + B)^{-1} B`, whose eigenvalues are
   :math:`1/(\lambda + 1)` and :math:`0` for the infinite ones. Only the
   :math:`u`-block of :math:`T` matters: :math:`Bz` depends on :math:`u`
   alone, so the nonzero eigenvalues of :math:`T` are those of
   :math:`T_u u = [(A + B)^{-1} (0, W_k u)]_u`, which is self-adjoint in the
   :math:`W_k` inner product. The solver hands SLEPc the symmetric operator
   :math:`W_k^{1/2} T_u W_k^{-1/2}` as a standard Hermitian problem, wanting
   its largest eigenvalues, with :math:`A + B` factored once. The infinite
   eigenvalues never appear. (Lanczos on the pencil itself, in the
   :math:`B` semi-inner product, broke down on small 3D grids, where the many
   repeated eigenvalues exhaust the Krylov space and a vector without a
   :math:`u` part has zero :math:`B`-norm.)

Both are therefore shift-and-invert about :math:`-1` (through SLEPc's
``STSINVERT`` for primal) with Krylov-Schur. The spectrum is non-negative,
so :math:`A + B` is nonsingular even with harmonic forms, and the eigenvalues
come out in increasing order, zero modes first. The shifted matrix is
symmetric *quasi-definite*: a negative definite block :math:`-W_{k-1}`
(mixed only) and a positive definite one, :math:`W_k` plus :math:`K` or
:math:`D_k^T W_{k+1} D_k`. Such a matrix has an :math:`LDL^T`
factorization for every symmetric ordering, so it needs no pivoting, and
MUMPS factors it with a pivoting threshold of :math:`10^{-6}` instead of its
default :math:`10^{-2}`. With the default, MUMPS delays the pivots of the
:math:`-W_{k-1}` block, whose entries are :math:`O(h^2)` smaller than their
neighbours, and runs out of workspace on fine 2D grids.

Box spectra have many exactly repeated eigenvalues, and Krylov-Schur can
miss copies of one: its Krylov space picks up the copies beyond the first
only through rounding errors. The solver asks for :math:`2m + 4` pairs,
where :math:`m` is the number wanted (rounded up to whole eigenspaces), and
keeps the lowest :math:`m`. That finds every copy most of the time, but not
always (one of twelve copies was missed on a :math:`12^3` torus). So it then
solves again from a fresh start with every eigenvector found below a cutoff
:math:`c`, in the gap above the wanted eigenvalues, deflated. A missed copy
is then the lowest remaining eigenvalue, which Krylov-Schur finds; if one
below :math:`c` turns up, the first solve is repeated with twice as many
pairs. (A Sylvester inertia count of :math:`A - cB` would be the textbook
check, but MUMPS's :math:`LDL^T` of that indefinite matrix ran out of
workspace in parallel however much it was given.)

Exact spectra
   On a box the eigenforms separate: each component
   :math:`f\,dx^A` is a product of 1D eigenfunctions, one per axis, of the
   1D Laplacian with that axis's conditions, flipped on the axes in
   :math:`A` (an essential face makes the factor vanish when the axis is
   not in :math:`A` and flat when it is). ``hodge::exact_modes`` lists them
   with multiplicities, completing the last eigenspace.
Errors
   For each exact eigenspace :math:`E` and the computed one :math:`H` of the
   same dimension (both orthonormal in the :math:`W_k` inner product, with
   :math:`E` the de Rham projections of the exact eigenforms), the angle
   :math:`\lVert\sin\Theta\rVert_F = (\sum_a \lVert e_a - P_H e_a\rVert^2)^{1/2}`
   and the largest relative max-norm error of :math:`P_H e_a`.

Observed convergence
   The test matrix covers :math:`n = 1, 2, 3`, every :math:`k`, both
   orientations, both mappings, both formulations, and the boundary sets
   all periodic, all essential, all natural and one per-face mix, between
   :math:`16^n` and :math:`32^n` cells (:math:`6^3` and :math:`12^3` in 3D).
   The number of zero eigenvalues equals the Betti number in every case,
   there are no spurious or missing modes, and the primal and mixed
   formulations give the same eigenvalues.

   The eigenvalues converge at exactly order 2, with no superconvergence:
   on a box the discrete eigenvalues are
   :math:`\lambda_h = \sum_i (4/h_i^2) \sin^2(\mu_i h_i/2)` for the 1D
   frequencies :math:`\mu_i`, so
   :math:`\lambda_h = \lambda - \sum_i \mu_i^4 h_i^2/12 + O(h^4)`. The
   eigenvectors, on the other hand, are exact: the de Rham projection of
   every exact eigenform lies in the discrete eigenspace to round-off
   (angles of order :math:`10^{-12}`). That is because the discrete
   operator is a product of 1D second differences, which have the sampled
   sines and cosines as exact eigenvectors. The exception is dual-hosted
   forms with essential faces, where the half cells at the boundary perturb
   the eigenvectors slightly: angles up to :math:`1.2 \cdot 10^{-6}` in 1D
   (the :math:`n`-form on 16 cells, converging at order about 6.5),
   :math:`8 \cdot 10^{-10}` in 2D and :math:`10^{-8}` in 3D (on
   :math:`6^3` cells). The tests assert eigenvalue rates above 1.8 (observed
   1.91 to 2.00) and angles and eigenvector errors below :math:`10^{-5}`.

Unstructured grids
------------------

DecLib's unstructured backend (DMPlex) is planned. HodgeLaplacianDEC keeps the
structured grid out of its generic layers: only ``StagBoxMeshFactory`` knows
about ``DMStag``. Everything else (``ProblemSpec``, the boundary-condition
plan, assembly, both solvers, errors and the workflow) goes through
``DiscreteManifold``, ``FormSpace`` and ``LinearOperator``. This is what is
expected to change:

Meshes and boundaries
   A ``PlexMeshFactory`` reads or generates simplicial or mixed meshes and
   names boundary parts with labels (``BoundaryRegion::label``) instead of
   box faces. Per-face conditions become per-label conditions; the
   mechanisms themselves (essential dofs on primal-hosted forms, extended
   dual cells on dual-hosted ones, the :math:`\star` swap) do not depend on
   the grid.
The Hodge star
   On a well-centred (for example Delaunay) mesh the diagonal circumcentric
   star still exists, but its accuracy depends on mesh quality and is
   generally lower than on uniform boxes. A Galerkin (Whitney) star is
   accurate on any mesh but not diagonal, so :math:`\star^{-1}` and the
   eliminated primal operator :math:`W_k D P W_{k-1}^{-1} P D^T W_k` become
   dense. The mixed formulation, which needs :math:`W_{k-1}` but never its
   inverse, is then the one to use, for the source problem and the
   eigenproblem alike. The mixed eigensolver's symmetric form
   :math:`W_k^{1/2} T_u W_k^{-1/2}` needs a factor of a non-diagonal
   :math:`W_k` (Cholesky instead of a square root) or a generalized problem
   in the :math:`W_k` inner product.
Harmonic forms
   The constant forms :math:`dx^A` span the harmonic forms only on boxes. On
   general domains the kernel has to be computed (the zero eigenpairs of the
   discrete operator, or a cohomology basis from the complex), and its
   dimension checked against the Betti numbers of the domain relative to
   the essential boundary.
Reference solutions
   The trigonometric manufactured solutions and the separable box spectra
   are box-specific. Manufactured solutions remain possible on any domain if
   the boundary data are computed from the exact solution, and reference
   spectra exist for discs and balls (zeros of Bessel functions); otherwise
   convergence is measured against a refined solution.
Point values, output and plots
   ``ProxyReconstruction`` and ``declib.post`` handle uniform grids only;
   Whitney interpolation on simplices and unstructured XDMF/VTK output and
   readers are needed for field errors and plots.

A test that builds the generic layers against a mock mesh factory would keep
the structured backend from leaking into them.
