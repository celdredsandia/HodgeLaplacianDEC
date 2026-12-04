Material coefficients
=====================

This chapter adds spatially varying material coefficients to the problems of
:doc:`forms`: the weighted Hodge Laplacian and its eigenproblem, how users
name the coefficients physically, how the material Hodge star of DecLib
discretizes them, and how the solver is verified.

Weighted inner products and the weighted Laplacian
--------------------------------------------------

A coefficient problem weights the :math:`L^2` inner product of
:math:`j`-forms by a positive function :math:`w_j` (a diagonal tensor on
1-forms and :math:`(n-1)`-forms, see below):

.. math::

   (\alpha, \beta)_{w_j} = \int_\Omega w_j\, \alpha \wedge \star \beta
                        = \int_\Omega \alpha \wedge \star_{w_j} \beta,
   \qquad \star_{w} = w \star .

The adjoint of :math:`d` in these inner products is the weighted
codifferential :math:`\delta_w = w_{k-1}^{-1}\, \delta\, w_k` on
:math:`k`-forms, that is :math:`\delta_w = \pm \star_{1/w_{k-1}}\, d\, \star_{w_k}`,
and the weighted Hodge Laplacian is

.. math::

   L_w u = d \delta_w u + \delta_w d u
         = w_k^{-1} \delta (w_{k+1}\, du) + d\big(w_{k-1}^{-1}\, \delta (w_k u)\big).

Only three weights enter a :math:`k`-form problem: the *lower* weight
:math:`w_{k-1}`, the *mass* weight :math:`w_k` and the *upper* weight
:math:`w_{k+1}`. :math:`L_w` is self-adjoint in :math:`(\cdot,\cdot)_{w_k}`,
so the generalized eigenproblem :math:`L_w u = \lambda u` has real,
non-negative eigenvalues and :math:`w_k`-orthogonal eigenforms, and the
discrete operator :math:`W_k L_w` is symmetric.

With constant weights the two halves scale separately,

.. math::

   L_w = \frac{w_{k+1}}{w_k}\, \delta d + \frac{w_k}{w_{k-1}}\, d \delta ,

which gives exact reference spectra (below). The Hodge star conjugates the
weighted problem of a :math:`k`-form into one of an :math:`(n-k)`-form with
reciprocal weights in reverse order:
:math:`\star_{w_k} L_w = \pm L_{w'} \star_{w_k}` with
:math:`w' = (1/w_{k+1}, 1/w_k, 1/w_{k-1})` on degrees
:math:`(n-k-1, n-k, n-k+1)`.

Weighted harmonic forms
   The kernel of :math:`L_w` with the boundary conditions consists of forms
   with :math:`dh = 0` and :math:`\delta_w h = 0`; its dimension is still the
   Betti number of the box, but the forms depend on the mass weight. For
   :math:`k = 0` they are the constants. For :math:`k = n` they are
   :math:`w_n^{-1}` times the unweighted ones, which the solver computes
   pointwise. For :math:`0 < k < n` with a variable mass weight the solver
   corrects each constant form :math:`h_0` to :math:`h_0 + d\varphi` with
   :math:`P d^T W_k (h_0 + d\varphi) = 0` (MINRES with Jacobi; the system is
   singular but consistent) and orthonormalizes them in the weighted inner
   product.

Physical names
--------------

Users never name the slots. They choose a physics, and name coefficients
physically; the degree of the *straight* form of the problem decides which
slot each name fills and whether it enters inverted:

.. list-table::
   :header-rows: 1

   * - physics
     - straight :math:`k_s`
     - lower :math:`w_{k_s-1}`
     - mass :math:`w_{k_s}`
     - upper :math:`w_{k_s+1}`
   * - diffusion
     - 0 (temperature :math:`T`)
     -
     - ``density`` :math:`\rho c`
     - ``conductivity`` :math:`\kappa`
   * - diffusion
     - :math:`n-1` (flux :math:`q`, :math:`n \ge 2`)
     - ``gauge``
     - 1/``conductivity``
     - 1/``density``
   * - diffusion
     - :math:`n` (density form)
     - 1/``conductivity``
     - 1/``density``
     -
   * - electromagnetics
     - 1 (:math:`E`)
     - ``gauge``
     - ``permittivity`` :math:`\varepsilon`
     - 1/``permeability`` :math:`\mu`
   * - electromagnetics
     - 2 (:math:`B`, :math:`n = 3`)
     - ``gauge``
     - 1/``permeability``
     -
   * - electromagnetics
     - 0 (potential :math:`\phi`)
     -
     -
     - ``permittivity``
   * - electromagnetics
     - :math:`n` (charge density)
     - 1/``permittivity``
     -
     -

So :math:`k_s = 0` diffusion is :math:`-\rho c\,^{-1} \nabla\cdot(\kappa\nabla T)`
and :math:`k_s = 1` electromagnetics in 3D is
:math:`\varepsilon^{-1}\nabla\times(\mu^{-1}\nabla\times E) - \nabla(\ldots)`
with a gauge-weighted divergence term. Diffusion has no proxy for straight
1-forms in 3D (use electromagnetics). A twisted :math:`k`-form problem uses
the names of its star conjugate, the straight :math:`(n-k)`-form problem,
with reciprocal weights in reverse order, so a twisted 0-form diffusion
problem takes ``density`` and ``conductivity`` in the same roles as the
straight one. ``gauge`` and ``density`` are always scalars.

Diagonal tensors
   ``conductivity``, ``permittivity`` and ``permeability`` may be diagonal
   tensors :math:`\mathrm{diag}(K_1, \dots, K_n)` where their slot weights
   1-forms or :math:`(n-1)`-forms. The tensor acts on the vector proxy: on a
   field intensity (gradient, :math:`E`), a 1-form, component :math:`i` is
   the one tangent to the edge (DecLib reading ``OneForm``); on a flux
   (:math:`q`, :math:`D`, :math:`B`), an :math:`(n-1)`-form, it is the one
   normal to the face (``NMinusOneForm``). In 2D both are degree 1, so the
   reading follows the proxy: the gradient of a :math:`k_s = 0` diffusion
   problem and :math:`E` read 1-forms, the diffusive flux and :math:`D` read
   fluxes. Permeability is a tensor only in 3D (:math:`B` is a 2-form, a
   scalar, in 2D).

Coefficient types
   ``constant:V``; ``trig:MEAN:A,ωx,ωy,ωz,φx,φy,φz[;...]``
   (:math:`\mathrm{MEAN} + \sum A \prod_a \sin(\omega_a x_a + \varphi_a)`,
   required to stay positive); ``layers:AXIS:x1,...:v0,...`` (piecewise
   constant slabs); ``box:LO:HI:IN:OUT`` (an inclusion); and
   ``checkpoint:FILE:DATASET``, a 0-form saved in a DecLib CheckpointFile
   (values at cell centres are piecewise constant, values at vertices are
   interpolated multilinearly, on the same or a coarser mesh). Layer and box
   interfaces must lie on primal grid planes of level 0 (so of every level)
   unless ``allow_misaligned`` is set.

The material Hodge star
-----------------------

DecLib's material star multiplies the diagonal star by one averaged
coefficient per primal–dual pair :math:`(\sigma, \star\sigma)`:

.. math::

   (\star_w)_{\sigma\sigma} = \bar w_\sigma \frac{|\star\sigma|}{|\sigma|},

with the same :math:`\bar w_\sigma` on the star of the opposite complex, so
:math:`\star_{1/w} \star_w = \pm 1` exactly when :math:`1/w` is built as the
reciprocal of the same material (``Material::reciprocal()``). The average is
taken over the *diamond* of the pair, the region spanned by :math:`\sigma`
and :math:`\star\sigma`:

- ``point``: :math:`w` at the pair centre;
- ``arithmetic`` and ``harmonic``: the means over the diamond;
- ``layered`` (default): harmonic along the member of the pair that carries
  the field intensity, of the arithmetic mean across the member that carries
  the flux: "in series along the integration cell, in parallel across the
  flux cell", as in the finite integration technique. It is exact for
  layered media whose interfaces lie on primal grid planes.

Which member carries the intensity depends on how the coefficient enters. A
coefficient in a slot with power 1 maps the straight form (an intensity, such
as :math:`E`) to the twisted one (a flux, :math:`D = \varepsilon E`), so the
layered average is harmonic along the straight member. A coefficient that
enters inverted maps a straight flux to a twisted intensity
(:math:`H = B/\mu`, or the twisted gradient of a :math:`k_s = n` diffusion
problem), so its layered average is harmonic along the *twisted* member
(DecLib ``MaterialSeries::Twisted``). The solver chooses the side from the
physical table. With the wrong side, a 1D two-layer eigenproblem converged
erratically (observed rates between -0.7 and 1.6); with the right one it is
second order like the smooth cases.

All averages are second order for smooth coefficients (first order on the
half diamonds at a physical boundary, which does not lower the observed
rates). Natural boundary data reach the operators through
:math:`\star(w_k u)` and :math:`\star(w_{k+1} du)` on the dual boundary
cells, and essential data carry :math:`\mathrm{tr}\,\delta_w u`.

Verification
------------

Source problems
   Manufactured solutions need derivatives of the coefficients, so source
   problems take smooth (``constant`` or ``trig``) coefficients; layers,
   boxes and checkpoint data are for eigenproblems. The forcing
   :math:`L_w u` is evaluated pointwise from the value, gradient and Hessian
   of :math:`u` and of each coefficient (product and chain rules), and
   checked against the unweighted formulas with unit and constant weights
   and against finite differences. ``Coefficient.ConvergenceMatrix`` runs
   every dimension, degree and orientation on four boundary sets, primal and
   mixed, with a different trig coefficient in every slot and diagonal
   tensors where allowed: :math:`u`, :math:`du` and :math:`\delta_w u`
   converge at order 2, except the boundary half-cell class of the
   unweighted problem (dual-hosted forms with data on half cells: order
   3/2 in :math:`L^2`, 1 in the max norm). With weights its data are larger
   and the asymptotic rate appears later (2D twisted 2-form, essential,
   :math:`\delta_w u`: 1.37, 1.41, 1.45, 1.47 from 16 to 256 cells), so that
   class is measured from 64 cells in 1D and 2D. Weights of 1 given
   explicitly reproduce the unweighted errors, and the assembled DecLib
   operator equals the one composed from :math:`d` and the weighted
   inner-product diagonals, symmetric, with the weighted harmonic forms in
   its kernel.

Eigenproblems with constant weights
   Each eigenspace of :math:`\Delta` at :math:`\lambda > 0` splits into its
   exact part (:math:`d\delta f/\lambda` for its eigenforms :math:`f`), an
   eigenspace of :math:`L_w` at :math:`\lambda w_k/w_{k-1}`, and its coexact
   part (:math:`\delta d f/\lambda`) at :math:`\lambda w_{k+1}/w_k`
   (``weighted_exact_modes()``). Eigenvalues converge at order 2; computed
   eigenspaces that mix components converge at order 2 too (the de Rham
   projection does not commute with :math:`\delta`), the others are exact to
   round-off; zero modes equal the Betti numbers.

Eigenproblems with variable weights
   There is no exact spectrum, so each level is compared with the next
   (self-convergence): the reference of level :math:`j` is the computed
   spectrum of level :math:`j+1` and the finest level has none. For order
   :math:`p` and refinement factor 2,
   :math:`|\lambda_j - \lambda_{j+1}| = (1 - 2^{-p}) C h_j^p + \dots`, so the
   observed rates are those of the error. Smooth coefficients and layered
   media converge at order 2; near-degenerate eigenvalues need finer grids
   before the rate settles (the tests measure it between 32, 64 and 128
   cells in 2D). Results files store NaN as the finest level's reference,
   and hodge-flow reports the rates over the levels that have one.

Limitations
   The boundary operators of DecLib (``BoundaryHodgeStar``) have no
   material version yet, which only matters for problems that use them
   directly; the solver's natural data go through the weighted stars above.
   An exact 1D layered spectrum (a transcendental equation) is not used as a
   reference; layered media are checked by self-convergence.
