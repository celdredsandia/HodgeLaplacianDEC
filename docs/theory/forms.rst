The Hodge Laplacian for differential forms
==========================================

Throughout, :math:`M \subset \R^n` (:math:`n = 1, 2, 3`) is a box
:math:`\prod_j [0, L_j]`, possibly periodic along some axes, with the
Euclidean metric and the standard orientation of :math:`\R^n`.

Forms and operators
-------------------

A :math:`k`-form is written in the basis :math:`dx^A = dx^{a_1} \wedge \dots
\wedge dx^{a_k}`, :math:`A = \{a_1 < \dots < a_k\}`, as
:math:`u = \sum_{|A| = k} u_A\, dx^A`.

Straight and twisted forms
   A *straight* (inner oriented) :math:`k`-form is integrated over
   :math:`k`-dimensional surfaces carrying an inner orientation (a direction
   along a curve, a sense of rotation on a surface). A *twisted* (outer
   oriented) form, or pseudo-form, is integrated over surfaces carrying an
   outer orientation (a crossing direction through a surface, a direction
   along the normal of a curve in 3D). With an orientation of
   :math:`\R^n` fixed, the two are identified and have the same components;
   they differ in how they transform under reflections, and, in the discrete
   setting, in where they live: straight forms on the primal grid and twisted
   forms on the dual grid.

Exterior derivative
   :math:`d u = \sum_A \sum_b \partial_b u_A\, dx^b \wedge dx^A`, mapping
   :math:`k`-forms to :math:`(k+1)`-forms of the same orientation, with
   :math:`d \circ d = 0`. It is metric free.

Hodge star
   :math:`\star dx^A = s_A\, dx^{A^c}`, where :math:`s_A = \pm 1` is the sign
   of :math:`dx^A \wedge dx^{A^c}` relative to :math:`dx^1 \wedge \dots
   \wedge dx^n`. It maps :math:`k`-forms to :math:`(n-k)`-forms of the
   *opposite* orientation (straight to twisted and back),
   :math:`\star\star = (-1)^{k(n-k)}`, and defines the :math:`L^2` inner
   product :math:`(u, v) = \int_M u \wedge \star v`.

Codifferential
   :math:`\delta = (-1)^{n(k+1)+1} \star d \star` on :math:`k`-forms, the
   formal :math:`L^2` adjoint of :math:`d`. In flat space,
   :math:`\delta(u_A dx^A) = -\sum_{b \in A} \partial_b u_A\, i_{e_b} dx^A`.

Hodge Laplacian
   :math:`\Delta = d\delta + \delta d`. In flat space it acts componentwise,
   :math:`(\Delta u)_A = -\nabla^2 u_A`, so it is a positive semi-definite
   operator; this sign is the one used throughout (and by DecLib). It
   commutes with :math:`d`, :math:`\delta` and :math:`\star`.

Traces and boundary conditions
------------------------------

On a face :math:`\Gamma` of the box with normal axis :math:`a`, the
*tangential trace* :math:`\tr u` keeps the components :math:`u_A` with
:math:`a \notin A` (the pull-back of :math:`u` to :math:`\Gamma`); the trace of
the Hodge dual, :math:`\tr \star u`, keeps the components with :math:`a \in A`
(the *normal* part of :math:`u`). The Hodge Laplacian is second order and
takes two conditions per face:

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Kind
     - Conditions
   * - Essential
     - :math:`\tr u = g`, :math:`\tr \delta u = 0`
   * - Natural
     - :math:`\tr \star u = g`, :math:`\tr \star du = 0`
   * - Periodic
     - none: the axis is identified

With essential conditions on the part :math:`\Gamma_E` of the boundary and
natural ones on the rest, the harmonic forms (the kernel of :math:`\Delta`)
represent the relative cohomology :math:`H^k(M, \Gamma_E)`: the absolute
cohomology :math:`H^k(M)` when every face is natural, :math:`H^k(M, \partial
M)` when every face is essential. Periodic axes contribute the cohomology of
a circle.

The names come from the variational form below: essential conditions are
built into the space, natural ones follow from the equations. The Hodge star
exchanges them: :math:`u` satisfies essential conditions exactly when
:math:`\star u` satisfies natural ones, and :math:`\star` maps harmonic
:math:`k`-forms to harmonic :math:`(n-k)`-forms (Poincaré–Lefschetz duality).
Conditions can differ from face to face.

The problems
------------

Source problem
   Given :math:`f`, find :math:`u` with :math:`\Delta u = f` in :math:`M`
   plus the boundary conditions. When harmonic forms :math:`\mathfrak{h}^k`
   exist, :math:`f` must be :math:`L^2`-orthogonal to them and :math:`u` is
   fixed by requiring :math:`u \perp \mathfrak{h}^k` (or a prescribed harmonic
   part).

Eigenvalue problem
   Find :math:`(\lambda, u \ne 0)` with :math:`\Delta u = \lambda u` plus
   homogeneous boundary conditions. The spectrum is real, non-negative and
   discrete; :math:`\lambda = 0` has multiplicity :math:`\dim \mathfrak{h}^k`.

Hodge decomposition
   :math:`L^2\Lambda^k = d H\Lambda^{k-1} \oplus \mathfrak{h}^k \oplus \delta
   H^*\Lambda^{k+1}`, with the boundary conditions built into the spaces.
   Each nonzero eigenform is either exact (:math:`u = d\sigma`) or co-exact
   (:math:`u = \delta\rho`), and :math:`d` maps the co-exact eigenforms of
   degree :math:`k` onto the exact eigenforms of degree :math:`k+1` with the
   same eigenvalue.

Mixed formulation
   With :math:`\sigma = \delta u` (Arnold, Falk and Winther, *Finite element
   exterior calculus*, Acta Numer. 2006): find
   :math:`\sigma \in H\Lambda^{k-1}`, :math:`u \in H\Lambda^k`,
   :math:`p \in \mathfrak{h}^k` such that

   .. math::

      (\sigma, \tau) - (d\tau, u) &= 0 && \forall \tau \in H\Lambda^{k-1}, \\
      (d\sigma, v) + (du, dv) + (p, v) &= (f, v) && \forall v \in H\Lambda^k, \\
      (u, q) &= 0 && \forall q \in \mathfrak{h}^k.

   Natural conditions need nothing more; essential conditions replace
   :math:`H\Lambda` by the subspaces with vanishing trace on
   :math:`\Gamma_E`, for :math:`\sigma` as well as for :math:`u`. The
   eigenproblem is the same system with :math:`f = \lambda u` and no
   :math:`p`. Eliminating :math:`\sigma` gives back :math:`\Delta u = f`;
   in DEC the two forms are the same discretization (see :doc:`discrete`).

Exact solutions on boxes
------------------------

Because :math:`\Delta` acts componentwise, separable products of sines and
cosines give exact eigenforms. For the component :math:`u_A` and the axis
:math:`j`, the boundary conditions on the two faces normal to :math:`j`
translate into one-dimensional conditions on the factor in :math:`x_j`, with
essential and natural **swapped when** :math:`j \in A`:

- essential (after the swap) means the factor vanishes on that face
  (sine-type); natural means its derivative vanishes (cosine-type);
- essential–essential: :math:`\sin(m\pi x_j / L_j)`, :math:`m \ge 1`;
- natural–natural: :math:`\cos(m\pi x_j / L_j)`, :math:`m \ge 0`;
- essential–natural: :math:`\sin((m + \tfrac12)\pi x_j / L_j)`,
  natural–essential: :math:`\cos((m + \tfrac12)\pi x_j / L_j)`, :math:`m \ge 0`;
- periodic: :math:`e^{2\pi i m x_j / L_j}`, :math:`m \in \mathbb{Z}`.

The eigenvalue is the sum of the squared frequencies over the axes. The
eigenvalues of the :math:`k`-form problem are the union over components
:math:`A` of these sums, with multiplicity.

Counting harmonic forms
   Per axis, the Poincaré polynomial is :math:`1 + t` (periodic), :math:`1`
   (natural–natural), :math:`t` (essential–essential) and :math:`0` (mixed
   faces). The number of harmonic :math:`k`-forms is the coefficient of
   :math:`t^k` in the product over the axes (Künneth formula): one constant
   0-form for an all-natural box, one :math:`n`-form for an all-essential
   box, :math:`\binom{n}{k}` on the torus, and none as soon as one axis has
   mixed faces.

Manufactured solutions
   HodgeLaplacianDEC builds :math:`u` from two such modes per component
   (``hodge::ManufacturedForm::for_spec``) and computes :math:`du`,
   :math:`\delta u`, :math:`\star u` and :math:`\Delta u` exactly, term by term;
   the source problem then uses :math:`f = \Delta u`.
