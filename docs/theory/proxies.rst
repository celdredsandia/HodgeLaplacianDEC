Vector-calculus proxies
=======================

In :math:`\R^n` with the Euclidean metric, forms of each degree can be
represented by scalar or vector fields, their *proxies*. Below,
:math:`\mathbf n` is the outward unit normal and :math:`\mathbf t` a unit
tangent of a face. Twisted forms have the same proxies, read as pseudo-scalars
and pseudo-vectors (they change sign under reflections): for example a
twisted 0-form in 3D is a density-like pseudo-scalar, and a twisted 1-form an
axial vector. Signs that depend only on orientation conventions are dropped
in the boundary conditions, where only the vanishing of a quantity matters.

One dimension
-------------

.. list-table::
   :header-rows: 1
   :widths: 14 22 30 34

   * - Degree
     - Proxy
     - :math:`d`, :math:`\delta`, :math:`\Delta`
     - Essential / natural
   * - 0
     - :math:`u`
     - :math:`du = u'\,dx`; :math:`\Delta u = -u''`
     - :math:`u = 0` / :math:`u' = 0`
   * - 1
     - :math:`f` in :math:`f\,dx`
     - :math:`\delta(f\,dx) = -f'`; :math:`\Delta f = -f''`
     - :math:`f' = 0` / :math:`f = 0`

The trace of a 1-form on a point vanishes, so the essential condition of a
1-form reduces to :math:`\tr\delta u = -f' = 0`, and the natural condition of a
0-form to :math:`\tr\star du = u' = 0`.

Two dimensions
--------------

Write :math:`\operatorname{grad} u = (\partial_x u, \partial_y u)`,
:math:`\operatorname{rot} \mathbf u = \partial_x u_2 - \partial_y u_1`,
:math:`\operatorname{curl} w = (\partial_y w, -\partial_x w)` and
:math:`\operatorname{div}`.

.. list-table::
   :header-rows: 1
   :widths: 10 22 34 34

   * - Degree
     - Proxy
     - :math:`d`, :math:`\delta`, :math:`\Delta`
     - Essential / natural
   * - 0
     - :math:`u`
     - :math:`d \leftrightarrow \operatorname{grad}`;
       :math:`\Delta u = -\operatorname{div}\operatorname{grad} u`
     - :math:`u = 0` / :math:`\partial_n u = 0`
   * - 1
     - :math:`\mathbf u = (u_1, u_2)` in :math:`u_1\,dx + u_2\,dy`
     - :math:`d \leftrightarrow \operatorname{rot}`,
       :math:`\delta \leftrightarrow -\operatorname{div}`;
       :math:`\Delta \mathbf u = \operatorname{curl}\operatorname{rot}\mathbf u
       - \operatorname{grad}\operatorname{div}\mathbf u`
     - :math:`\mathbf u\cdot\mathbf t = 0`, :math:`\operatorname{div}\mathbf u = 0`
       / :math:`\mathbf u\cdot\mathbf n = 0`, :math:`\operatorname{rot}\mathbf u = 0`
   * - 2
     - :math:`w` in :math:`w\,dx\wedge dy`
     - :math:`\delta \leftrightarrow \operatorname{curl}`;
       :math:`\Delta w = -\operatorname{div}\operatorname{grad} w`
     - :math:`\partial_n w = 0` / :math:`w = 0`

In 2D, 1-forms and :math:`(n-1)`-forms have the same degree. A vector field
:math:`\mathbf F` can also represent a 1-form as a *flux*,
:math:`i_{\mathbf F}\mathrm{vol} = F_1\,dy - F_2\,dx`, which is the
1-form above rotated by 90 degrees (:math:`\mathbf u = (-F_2, F_1)`). In flux
proxies :math:`d \leftrightarrow \operatorname{div}`, the essential conditions
read :math:`\mathbf F\cdot\mathbf n = 0`, :math:`\operatorname{rot}\mathbf F =
0` and the natural ones :math:`\mathbf F\cdot\mathbf t = 0`,
:math:`\operatorname{div}\mathbf F = 0`. DecLib asks which reading is meant
when a degree-1 form in 2D is built from a vector field (``FieldKind``).

Three dimensions
----------------

.. list-table::
   :header-rows: 1
   :widths: 10 24 33 33

   * - Degree
     - Proxy
     - :math:`d`, :math:`\delta`, :math:`\Delta`
     - Essential / natural
   * - 0
     - :math:`u`
     - :math:`d \leftrightarrow \operatorname{grad}`;
       :math:`\Delta u = -\operatorname{div}\operatorname{grad} u`
     - :math:`u = 0` / :math:`\partial_n u = 0`
   * - 1
     - :math:`\mathbf u` in :math:`u_1 dx + u_2 dy + u_3 dz` (circulation)
     - :math:`d \leftrightarrow \operatorname{curl}`,
       :math:`\delta \leftrightarrow -\operatorname{div}`;
       :math:`\Delta\mathbf u = \operatorname{curl}\operatorname{curl}\mathbf u
       - \operatorname{grad}\operatorname{div}\mathbf u`
     - :math:`\mathbf n\times\mathbf u = 0`, :math:`\operatorname{div}\mathbf u = 0`
       / :math:`\mathbf u\cdot\mathbf n = 0`,
       :math:`\mathbf n\times\operatorname{curl}\mathbf u = 0`
   * - 2
     - :math:`\mathbf F` in :math:`i_{\mathbf F}\mathrm{vol}` (flux)
     - :math:`d \leftrightarrow \operatorname{div}`,
       :math:`\delta \leftrightarrow \operatorname{curl}`;
       :math:`\Delta\mathbf F = \operatorname{curl}\operatorname{curl}\mathbf F
       - \operatorname{grad}\operatorname{div}\mathbf F`
     - :math:`\mathbf F\cdot\mathbf n = 0`,
       :math:`\mathbf n\times\operatorname{curl}\mathbf F = 0`
       / :math:`\mathbf n\times\mathbf F = 0`, :math:`\operatorname{div}\mathbf F = 0`
   * - 3
     - :math:`w` in :math:`w\,dx\wedge dy\wedge dz`
     - :math:`\delta \leftrightarrow -\operatorname{grad}`;
       :math:`\Delta w = -\operatorname{div}\operatorname{grad} w`
     - :math:`\partial_n w = 0` / :math:`w = 0`

Reading the tables
------------------

- The pattern is the same in every dimension: the essential conditions fix the
  *tangential* part of :math:`u` and the scalar or tangential part of
  :math:`\delta u`; the natural conditions fix the *normal* part of :math:`u`
  and the normal part of :math:`du`.
- Degree :math:`k` with essential conditions and degree :math:`n-k` with
  natural conditions are the same problem under :math:`\star` (compare the
  rows for 0 and 3, or 1 and 2, in 3D). DecLib uses this to impose natural
  conditions on dual-grid cochains, see :doc:`discrete`.
- For scalar proxies (:math:`k = 0` and :math:`k = n`) the conditions reduce to
  Dirichlet and Neumann; for :math:`k = 0` essential is Dirichlet, for
  :math:`k = n` essential is Neumann.
- The 3D 1-form problem with essential conditions is the electric-type
  (perfect conductor) vector Laplacian; the 2-form problem with essential
  conditions is the magnetic-type one.
