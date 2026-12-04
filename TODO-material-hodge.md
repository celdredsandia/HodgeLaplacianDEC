# Material Hodge stars and coefficient Hodge problems: plan

Plan for two pieces of work, no code yet:

1. **DecLib**: a *material* diagonal Hodge star, the diagonal star weighted by
   a positive, spatially varying scalar coefficient (permittivity,
   conductivity, density, inverse permeability, ...), and the derived
   operators built from it (weighted codifferential, Hodge Laplacian, mass).
2. **HodgeLaplacianDEC**: coefficient versions of the Hodge Laplacian source
   problem and the Hodge eigenproblem that use it, for every case the
   constant-coefficient code covers today (1D/2D/3D, k = 0..n, straight and
   twisted, both grid mappings, essential/natural/periodic BCs, primal and
   mixed), with manufactured-solution and reference-spectrum convergence
   tests, HDF5 output, `hodge-flow` sweeps, plots and docs.

This file lives in HodgeLaplacianDEC because the plan spans both repos and
this is where the project's plans live (`TODO.md`). The DecLib half
(steps M1 and M2) is done upstream in DecLib, as Chris prefers; when M1
starts, DecLib's own `TODO.md` gets an item pointing here (DecLib's
`AGENTS.md` asks for that in the same PR).

Status: plan only, waiting for Chris's review. Open questions are at the end.

---

## 0. Mathematics and decisions

### 0.1 Weighted inner products

Give each degree j a positive scalar weight w_j(x). The weighted L² inner
product of j-forms is

    (α, β)_{w_j} = ∫ w_j α ∧ ⋆β = ∫ α ∧ ⋆_{w_j} β,   ⋆_{w} := w ⋆.

The weighted codifferential on j-forms is the adjoint of d for these inner
products,

    δ_w v = (-1)^{...} ⋆_{w_{j-1}}^{-1} d ⋆_{w_j} v = w_{j-1}^{-1} δ(w_j v),

and the weighted Hodge Laplacian on k-forms is

    L_w u = δ_w d u + d δ_w u
          = w_k^{-1} δ(w_{k+1} du) + d( w_{k-1}^{-1} δ(w_k u) ).

Only the three weights w_{k-1}, w_k, w_{k+1} enter a k-form problem; this
plan calls them **lower**, **mass** and **upper** in configs and the API of
the solver (unused ones are rejected for k = 0 and k = n).

Problems:

- Source: L_w u = f, i.e. in symmetric form
  `d^T M_{k+1} d u + M_k d M_{k-1}^{-1} d^T M_k u = M_k f` with
  M_j = ⋆_{w_j} up to pairing signs.
- Eigen: L_w u = λ u, i.e. the GHEP `A u = λ M_k u` with A as above. A is
  symmetric and M_k is diagonal and positive, so the current SLEPc setup
  (GHEP, shift-invert, the mixed shell with M^{1/2}) carries over.

Vector-calculus proxies (these go in the theory docs):

Write a, b, c for the weights (lower, mass, upper). Proxies on R^n, straight
forms (twisted ones follow from 0.4; signs fixed in the theory docs):

| n, k | weighted operator L_w u | typical physics |
|---|---|---|
| any, 0 | −b^{-1} ∇·(c ∇u) | diffusion / acoustics, mass b = ρ, upper c = κ |
| any, n | −∇·(a^{-1} ∇(b p)) for u = p vol | the same problem for q = b p with κ = 1/a and mass 1/b |
| 3, 1 | b^{-1} ∇×(c ∇×E) − ∇(a^{-1} ∇·(b E)) | Maxwell: b = ε, c = 1/μ, a gauge weight |
| 3, 2 | −b^{-1} ∇(c ∇·F) + ∇×(a^{-1} ∇×(b F)) | mixed diffusion / Darcy on fluxes, b = 1/κ |
| 2, 1 | 2D analogues of the two rows above | both 2D Maxwell polarizations |


### 0.2 Boundary conditions with weights

- **Natural**: tr ⋆_{w_k} u = 0 and tr ⋆_{w_{k+1}} du = 0. A positive scalar
  factor does not change a homogeneous condition, but inhomogeneous data is
  now *weighted* data (flux data such as κ ∂u/∂n), and the extended dual
  boundary cells hold tr(w ⋆u).
- **Essential**: tr u = g and, in the relative complex, tr δ_w u = 0. Since
  δ_w u = w_{k-1}^{-1}(w_k δu − i_{∇w_k} u), a homogeneous manufactured
  solution with tr u = tr δu = 0 also needs tr i_{∇w_k} u = 0, i.e. zero
  normal derivative of w_k on essential faces. The homogeneous test suite
  picks weights that satisfy this; general weights go through the existing
  inhomogeneous-data path (which already carries tr δu data, now tr δ_w u).
- **Periodic**: weights must be periodic on periodic axes (checked).

### 0.3 The discrete material star

The diagonal star maps a form on primal cell σ to one on its dual cell ⋆σ
(both directions, both complexes): (⋆)_{σσ} = |⋆σ|/|σ|. The material star
multiplies by one sampled coefficient per (σ, ⋆σ) pair:

    (⋆_w)_{σσ} = w̄_σ |⋆σ|/|σ|,   and on the opposite complex
    (⋆_w)_{⋆σ⋆σ} = ± w̄_σ |σ|/|⋆σ|.

Consequences, all exact and all tested: ⋆_w with w ≡ 1 is today's star
bit for bit; ⋆_w with w ≡ c is c⋆; ⋆_w^{-1} = ⋆_{1/w̄} (diagonal, exact);
⋆_w ⋆_w = ±w̄²; ⟨u, ⋆_w u⟩ ≥ 0 with the pairing signs.

w̄_σ is an average of w over the **diamond** of the pair: the region spanned
by σ and ⋆σ (on a structured grid the box σ × (⋆σ ∩ M); half boxes at the
boundary, where ⋆σ is a half cell). Averaging choices
(`CoefficientAverage`):

- `Point`: w at the pair centre (σ ∩ ⋆σ). Cheapest; order 2 for smooth w.
- `Arithmetic`: mean over the diamond.
- `Harmonic`: harmonic mean over the diamond.
- `Layered` (recommended default): harmonic along σ of the arithmetic mean
  across ⋆σ, w̄ = (mean_{s∈σ} (mean_{t∈⋆σ} w(s,t))^{-1})^{-1}. This is
  "series along the integration cell, parallel across the flux cell", the
  finite-integration choice. It reduces to arithmetic for 0-forms (σ a
  vertex) and harmonic for n-forms, and it is exact for piecewise-constant
  layered media whose interfaces lie on primal grid planes.

All four are second order for smooth w. For piecewise-constant w the
interfaces should lie on primal cell faces (materials are given per primal
n-cell, as in FIT); misaligned interfaces give first-order staircase error,
which is expected and documented, not a bug.

Which side is "along" and which is "across" follows the form, not the
complex: averages are taken along the cell that holds the straight form of
the pair and across the one that holds the twisted form, so both grid
mappings give the same w̄ for the same pair.

The extended dual boundary cells (natural data) get a boundary material star
sampled on the codimension-1 boundary diamond, the same way.

### 0.4 Twisted forms and the star conjugation

The existing solver uses that twisted k is the star conjugate of straight
n−k (test `TwistedIsStarOfStraight`) and solves natural BCs on dual-hosted
forms via v = ⋆u. With weights: v = ⋆_{w_k} u turns the weighted twisted
k-problem with (lower, mass, upper) = (w_{k-1}, w_k, w_{k+1}) into the
weighted straight (n−k)-problem with (1/w_{k+1}, 1/w_k, 1/w_{k-1}), and
⋆_{w_k} L_w = ±L_{w'} ⋆_{w_k} holds exactly in the discrete setting too
(same w̄ per pair, so the reciprocals match). The v = ⋆u path keeps working
with v = ⋆_w u. This is checked by a weighted version of
`TwistedIsStarOfStraight`.

### 0.5 Expected convergence

- Smooth weights: order 2 for the source problem (L2 and max) and for
  eigenvalues, as now. The two known boundary half-cell reductions (dual
  boundary data: L2 1.5, max 1; corners with natural data on ≥2 axes: max 1)
  stay; they are not caused by weights.
- Eigenvectors: no longer exact discrete eigenvectors once w varies, so
  subspace angles converge at a finite order (expect 2); measure it.
- Piecewise-constant, aligned interfaces, `Layered`: order 2 (exact in 1D
  for the source problem). `Point`/`Arithmetic` at interfaces: expect order 1
  in max for fluxes; record, use as a reason for the default.
- Misaligned interfaces: order 1. Not part of the CTest rate assertions.

---

## Step M1 (DecLib): `Material` and the material diagonal star

Branch and PR in DecLib.

- [ ] `include/declib/geometry/material.hpp` (generic layer, no `stag::`):
  - `CoefficientFunction = std::function<Real(std::span<const Real> x)>`.
  - `enum class CoefficientAverage { Point, Arithmetic, Harmonic, Layered }`.
  - `class Material`: built from a function (`Material::from_function(G, f,
    average, Quadrature)`) or from per-primal-n-cell values
    (`Material::from_cells(G, CellField)`, piecewise constant, the usual way
    to give regions). Immutable, shared as `std::shared_ptr<const Material>`.
    `const CellField& pair_weights(CellSet cells) const` returns w̄ on the
    primal strata of the given degree (the strata both stars of that degree
    act on), computed lazily and cached. Throws on non-positive or
    non-finite samples, and on non-periodic functions on periodic axes
    (sample check).
  - The constant material (`Material::constant(G, c)`), so callers do not
    special-case "no material".
- [ ] Diamond quadrature in the structured backend (`src/stag/material.*`):
  tensor-product Gauss over σ × (⋆σ ∩ M) per stratum, with half diamonds at
  physical boundaries and wrap-around on periodic axes; owned entries
  computed per rank, ghosts filled by the usual local-vector scatter.
  For `from_cells`, exact cell-wise sums (no quadrature). A virtual on
  `Geometry` (`pair_average(...)`) keeps the entry point generic so DMPlex
  can implement it later on simplicial diamonds.
- [ ] `HodgeStar::create(domain, scheme, std::shared_ptr<const Material>
  material = nullptr)`: multiply the existing `scale_num` by w̄ (one extra
  ghosted Vec, product cached in the Material per degree and mapping).
  `material()` accessor; `name()` becomes `star1[eps]` when weighted;
  `is_diagonal()` unchanged; `inverse()` stays exact. Non-diagonal schemes
  keep throwing.
- [ ] Python bindings: `declib.Material.from_function(manifold, f,
  average="layered")`, `from_cells`, `constant`; `HodgeStar(space, scheme,
  material=None)`.
- [ ] Tests (GoogleTest on 1, 2, 4 ranks, plus pytest):
  w ≡ 1 bitwise equal to the plain star; w ≡ c gives c⋆; inverse and
  ⋆_w⋆_w = ±w̄² to round-off; positivity of ⟨u, ⋆_w u⟩; each average of a
  smooth w converges at order 2 to w at the pair centre; `Layered` exact on
  piecewise-constant layered data; periodic wrap and boundary half
  diamonds; both grid mappings give the same w̄ per pair; parallel results
  independent of the rank count.

Done when: the material star builds for every degree, orientation and
mapping in 1D/2D/3D, and the tests above pass in CI.

## Step M2 (DecLib): weighted derived operators, boundary star, output, docs

- [ ] `struct MaterialSet` (a Material, or none, per degree 0..n) and
  overloads `codifferential(space, const MaterialSet&, scheme)`,
  `hodge_laplacian(space, const MaterialSet&, scheme)` and
  `mass(space, const MaterialSet&, scheme)` that use ⋆_{w_j} for the right
  degrees. The relative Laplacian on essential spaces
  (`boundary_projection`) works unchanged: P acts between the stars.
  Existing signatures keep their meaning (all weights 1).
- [ ] `BoundaryHodgeStar` with a Material (boundary diamonds), so weighted
  natural data can be converted the same way as now.
- [ ] `CheckpointFile`: save a Material's per-degree pair weights and its
  point values at cell centres as CellField datasets, with the average kind
  as an attribute; `declib.post` reads them so coefficient fields can be
  plotted next to solutions.
- [ ] Tests: weighted Laplacian against a hand-assembled
  `d^T M_{k+1} d + M_k d M_{k-1}^{-1} d^T M_k` (row-scaled) for all n, k,
  orientations, mappings and BC kinds; weighted star conjugation (0.4);
  a 1D two-layer Poisson problem (k = 0 and k = 1) solved exactly with
  `Layered`; the smooth-weight weighted Laplacian of a smooth form converges
  at order 2 in the interior.
- [ ] Docs: user-guide page "Materials" (building a Material, averages,
  interfaces on primal faces, examples); a theory subsection on weighted
  inner products and the diamond averages; update the README status list and
  DecLib `TODO.md` (mark done, add tensor coefficients as a later item, see
  open questions).

Done when: the weighted operators and the boundary star are in DecLib main
with tests and docs, and HodgeLaplacianDEC can build against them.

## Step M3 (HodgeLaplacianDEC): coefficients in the spec and the operators

CI pins `HODGE_DECLIB_GIT_TAG` to the DecLib M2 branch until it merges, then
back to main (as with DecLib #15).

- [ ] `include/hodge/coefficient.hpp`: `CoefficientSpec` types, each with
  value, gradient and Hessian at a point (the manufactured forcing needs
  them; see M4):
  - `constant` (value);
  - `trig`: mean + Σ TrigTerm, validated positive (mean > Σ|a|), reusing
    `TrigTerm`; an option to force zero normal derivative on essential faces
    (cosine factor in that axis) for the homogeneous suite;
  - `layers`: piecewise constant along one axis (interfaces + values);
  - `box`: a piecewise-constant inclusion (lower/upper corners, inside and
    outside values).
  Piecewise-constant types are passed to DecLib as per-cell values
  (`Material::from_cells`) and validated so that interfaces lie on primal
  grid planes on **every** refinement level (otherwise the run is rejected,
  or allowed with `allow_misaligned: true` for staircase studies, which then
  skip rate assertions).
- [ ] `ProblemSpec::coefficients` (lower, mass, upper, average); defaults are
  all-constant 1, which must reproduce today's results bit for bit (test).
- [ ] Operators: `PrimalOperator::DecLib` uses
  `declib::hodge_laplacian(space, materials)` with rows scaled by the
  weighted mass; `PrimalOperator::Composed` uses weighted M_j; the mixed
  formulation uses weighted M_{k-1}, M_k (it never inverts a star, so it
  stays the preferred cross-check). `inner_product_weights()` takes the mass
  Material. Primal == mixed to round-off stays a test.
- [ ] Harmonic null spaces: harmonic forms are now ker d ∩ ker(d^T M_k);
  their dimension (Betti numbers) does not change but the vectors do, so
  the null-space basis is computed with the weighted M_k.
- [ ] `hodge-cli` options: `-hodge_coef_{lower,mass,upper}` (type and
  parameters) and `-hodge_coef_average`, written by `hodge-flow` into the
  options file like the rest of the config.
- [ ] Generic layers stay backend free: coefficients reach DecLib only
  through `Material`, built by the mesh factory from the spec.

## Step M4 (HodgeLaplacianDEC): weighted manufactured solutions, source convergence

- [ ] Weighted forcing, evaluated pointwise at quadrature points (DecLib's
  `de_rham` with a `FormFunction`), using exact derivatives of the
  `ManufacturedForm` and the coefficient's value, gradient and Hessian:

      L_w u = w_k^{-1}( w_{k+1} δdu − i_{∇w_{k+1}} du )
              + d[ w_{k-1}^{-1}( w_k δu − i_{∇w_k} u ) ]

  with δ(f v) = f δv − i_{∇f} v and d(g σ) = dg ∧ σ + g dσ. A small
  "form value plus first derivatives at a point" helper does the algebra;
  it is cross-checked against finite differences of the pieces in a unit
  test, and against the constant-coefficient `laplacian()` when all weights
  are constant.
- [ ] Right-hand side M_k f; weighted inhomogeneous data: natural data
  tr(w_k ⋆u) and tr(w_{k+1} ⋆du) through `de_rham_boundary`, essential data
  tr u and tr δ_w u, the affine codifferential terms with weighted stars.
- [ ] Natural BCs on dual-hosted forms via v = ⋆_{w_k} u with the reciprocal,
  reversed weights (0.4).
- [ ] Convergence matrix: the existing CTest matrix (n, k, orientation,
  mapping, BC, formulation, homogeneous/inhomogeneous) runs once more with a
  smooth "all three weights vary" scenario at a contrast of about 10,
  asserting the same thresholds as now (order 2 with the known boundary
  exceptions). To keep CTest near its current ~4 minutes, it uses the
  coarse levels; the full set (contrasts 1, 10, 1000; each average) is a
  `hodge-flow` sweep (`sweeps/material-source.yaml`).
- [ ] Interface cases: 1D two- and three-layer problems with exact
  piecewise-smooth solutions (k = 0 and k = 1, both orientations, all BCs),
  and a 2D/3D layered case separable along the layered axis; assert order 2
  with `Layered`, record the other averages.

## Step M5 (HodgeLaplacianDEC): coefficient eigenproblem

- [ ] SLEPc setup unchanged in shape: GHEP with the weighted mass; the mixed
  shell uses M_k^{1/2} (still diagonal).
- [ ] Rescale the heuristics that assumed unit weights: the infinite-
  eigenvalue filter (now 10·4n/h²) and default `nev`/target use a bound with
  max(w_{k+1}/w_k, w_k/w_{k-1}) over the grid (Gershgorin-style); the
  repeated-eigenvalue deflation check stays.
- [ ] References with exact spectra:
  - constant weights: the δd branch scales by w_{k+1}/w_k and the dδ branch
    by w_k/w_{k-1}, exactly, so box spectra and Betti zero-mode counts are
    checked as now;
  - 1D layered media: eigenvalues from the transcendental interface
    condition (det of the transfer matrix), solved by a bracketed root
    finder in the test, for k = 0 and k = 1, both orientations, all BCs;
  - 2D/3D layered in one axis for k = 0 and k = n (separable: λ = λ_1D +
    box eigenvalues of the other axes).
- [ ] Smooth weights (no closed form): self-convergence against the next
  finer level, observed order from three levels, expected 2. Eigenvectors
  via subspace angles against the finest level (they are no longer exact).
- [ ] Zero modes still equal Betti numbers for every weighting; no spurious
  modes (counted below the first nonzero reference eigenvalue).
- [ ] 3D tests stay at 6³/12³ like now; contrast-1000 cases only in sweeps.

## Step M6 (HodgeLaplacianDEC): workflow, output, plots, docs

- [ ] JSON Schema: a `coefficients` block (lower, mass, upper as
  `{type: constant|trig|layers|box, ...}`, `average`), with `hodge-flow
  generate` rejecting weights that a degree does not use, periodic-axis
  violations and misaligned interfaces (unless allowed). Example:

  ```yaml
  coefficients:
    average: layered
    mass:  {type: trig, mean: 2.0, terms: [{amplitude: 0.5, omega: [1, 2]}]}
    upper: {type: layers, axis: x, interfaces: [0.5], values: [1.0, 10.0]}
  ```

- [ ] Output: `/hodge` attributes record the coefficient spec (as JSON) and
  the average; the Materials are saved through `CheckpointFile` (M2) on
  every level; convergence datasets gain the contrast. Nothing goes to CSV
  except what `hodge-flow collect` already writes.
- [ ] Plots: `hodge-flow plot` shows the coefficient field next to the
  solution / eigenmodes (matplotlib 1D/2D, pyvista 3D), and rate plots group
  by average and contrast.
- [ ] Sweeps: `sweeps/material-source.yaml`, `sweeps/material-eigen.yaml`.
- [ ] Docs (Sphinx, warnings as errors): theory section "Material
  coefficients" (0.1 to 0.5 above, with the exact proxy table for every n,
  k and orientation, weighted BCs, the diamond averages and why `Layered`,
  expected rates); user-guide config reference regenerated from the schema;
  an example page with figures from real runs (2D two-layer eigenmodes, a
  3D inclusion source solve, a rate plot comparing averages).
- [ ] Update `TODO.md` status and this file as items finish.

---

## Unstructured-grid readiness

Nothing here is structured-only by design: `Material` and
`CoefficientAverage` are generic; only the diamond quadrature
(`Geometry::pair_average`) needs a DMPlex implementation, on the simplicial
diamonds of circumcentric duals. Per-cell materials map to cell labels /
regions of the mesh. In the solver, coefficients reach DecLib only through
`Material`, built by the `MeshFactory`; the mock-factory test covers the
new spec fields.

## Open questions for Chris

1. **API shape.** An optional `Material` argument on `HodgeStar::create`
   (proposed: one star class, derived operators take a `MaterialSet`) or a
   separate `MaterialHodgeStar` class?
2. **Default average.** `Layered` (proposed) or `Point`?
3. **Naming.** lower / mass / upper weights per problem, or physical names
   per proxy (ρ, κ, ε, 1/μ) only in the docs?
4. **Scope of coefficient types.** constant, trig, layers, box now; is
   reading a coefficient field from an HDF5 file (`CheckpointFile`) needed
   in this round?
5. **Anisotropic coefficients.** Diagonal tensors diag(κ_x, κ_y, κ_z) still
   give a diagonal star on orthogonal grids (the weight per pair depends on
   the axes of σ). Add now, or as a later DecLib TODO item (proposed)?
