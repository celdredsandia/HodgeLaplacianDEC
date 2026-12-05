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

Status (2026-12-05): implemented. DecLib PR #32 (steps M1, M2; merged) and
HodgeLaplacianDEC PR #10 (steps M3 to M6; the plan merged in #9) on branches
`claude/project-thread-5o9s36`. Chris answered the open questions on
2026-12-04; the answers are under "Decisions" at the end and are folded into
the steps. Items marked *Open* below are follow-ups; *Done* notes record
where the implementation differs from the plan.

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

Only the three weights w_{k-1}, w_k, w_{k+1} enter a k-form problem. The
C++ code calls them **lower**, **mass** and **upper** internally; users never
see those names. Configs, the CLI and output use **physical names per
proxy** (0.6), which map onto the slots, with reciprocals where the physics
asks for them (permeability μ enters as 1/μ).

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

**Diagonal tensors.** On an orthogonal grid a diagonal tensor
K = diag(K_1, ..., K_n) still gives a diagonal star. A tensor acts on the
vector proxy, so it only makes sense on the weight of a degree-1 slot
(1-forms, proxy tangent to the edge) or a degree-(n−1) slot ((n−1)-forms,
proxy normal to the face):

- 1-form reading: the pair's weight is K_i averaged, i the axis of the edge
  that holds the 1-form;
- (n−1)-form reading: K_i with i the face normal (the axis of its dual edge);
- inverse tensors (1/μ) are taken componentwise, so ⋆_K^{-1} = ⋆_{K^{-1}}
  exactly.

In 2D the two readings are both degree 1 and give different stars (K_x vs
K_y on an x-edge), the same ambiguity as DecLib's `FieldKind::OneForm` vs
`NMinusOneForm`, so a tensor Material carries that reading explicitly
(the solver infers it from the physics, 0.6). Tensors on degree-0 and
degree-n slots are rejected (a scalar is required). Each component is
averaged with the chosen `CoefficientAverage`. In the continuum the
weighted problem with a tensor uses the tensor inner product on the
1-form or (n−1)-form proxy; manufactured forcing (M4) handles it
componentwise.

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

### 0.6 Physical names per proxy

Each config names a `physics` (`diffusion` or `electromagnetics`), and the
schema allows only that physics' coefficient names for the (n, k,
orientation) of the run. A twisted k-form uses the names of its star
conjugate, straight n−k (0.4), so both orientations of one problem share
names. Proposed table (the theory docs carry the exact, sign-checked
version):

| physics | straight k | lower (k−1) | mass (k) | upper (k+1) | tensor allowed |
|---|---|---|---|---|---|
| diffusion | 0 | – | `density` ρ | `conductivity` κ | κ |
| diffusion | n−1 (flux) | `gauge` g | 1/`conductivity` | 1/`density` | κ |
| diffusion | n | 1/`conductivity` | 1/`density` | – | κ |
| electromagnetics | 1 | `gauge` g | `permittivity` ε | 1/`permeability` | ε, μ |
| electromagnetics | n−1 (3D) | `gauge` g | 1/`permeability` | – (div part, 1) | μ |
| electromagnetics | 0 (potential) | – | `permittivity` ε (scalar) | – | – |

In 2D, k = 1 is both rows "1" and "n−1": the physics key picks the reading
(electromagnetics → 1-form, diffusion → flux). Missing names default to 1.
`gauge` and `density` are always scalar.

---

## Step M1 (DecLib): `Material` and the material diagonal star

Branch and PR in DecLib.

- [x] `include/declib/geometry/material.hpp` (generic layer, no `stag::`):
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
  - Diagonal tensors (0.3): `Material::from_function` and `from_cells`
    accept n components plus a `TensorReading` (`OneForm` or
    `NMinusOneForm`, reusing `FieldKind`); `pair_weights` then picks the
    component per stratum. Using a tensor Material on a degree-0 or
    degree-n star throws.
- [x] Diamond quadrature in the structured backend (`src/stag/material.*`):
  tensor-product Gauss over σ × (⋆σ ∩ M) per stratum, with half diamonds at
  physical boundaries and wrap-around on periodic axes; owned entries
  computed per rank, ghosts filled by the usual local-vector scatter.
  For `from_cells`, exact cell-wise sums (no quadrature). A virtual on
  `Geometry` (`pair_average(...)`) keeps the entry point generic so DMPlex
  can implement it later on simplicial diamonds.
  *Done:* in `src/stag/uniform_geometry.cpp` (`UniformGeometry::pair_average`). Layered averages also take `MaterialOptions::series` (`MaterialSeries::Straight`/`Twisted`): a coefficient that enters inverted is in series along the twisted member (found by the 1D layered eigen tests, see the theory page).
- [x] `HodgeStar::create(domain, scheme, std::shared_ptr<const Material>
  material = nullptr)` (decided: an optional argument on the existing star,
  no separate class; default average `Layered`): multiply the existing `scale_num` by w̄ (one extra
  ghosted Vec, product cached in the Material per degree and mapping).
  `material()` accessor; `name()` becomes `star1[eps]` when weighted;
  `is_diagonal()` unchanged; `inverse()` stays exact. Non-diagonal schemes
  keep throwing.
- [x] Python bindings: `declib.Material.from_function(manifold, f,
  average="layered")`, `from_cells`, `constant`; `HodgeStar(space, scheme,
  material=None)`.
- [x] Tests (GoogleTest on 1, 2, 4 ranks, plus pytest):
  w ≡ 1 bitwise equal to the plain star; w ≡ c gives c⋆; inverse and
  ⋆_w⋆_w = ±w̄² to round-off; positivity of ⟨u, ⋆_w u⟩; each average of a
  smooth w converges at order 2 to w at the pair centre; `Layered` exact on
  piecewise-constant layered data; periodic wrap and boundary half
  diamonds; both grid mappings give the same w̄ per pair; parallel results
  independent of the rank count.

Done when: the material star builds for every degree, orientation and
mapping in 1D/2D/3D, and the tests above pass in CI.

## Step M2 (DecLib): weighted derived operators, boundary star, output, docs

- [x] `struct MaterialSet` (a Material, or none, per degree 0..n) and
  overloads `codifferential(space, const MaterialSet&, scheme)`,
  `hodge_laplacian(space, const MaterialSet&, scheme)` and
  `mass(space, const MaterialSet&, scheme)` that use ⋆_{w_j} for the right
  degrees. The relative Laplacian on essential spaces
  (`boundary_projection`) works unchanged: P acts between the stars.
  Existing signatures keep their meaning (all weights 1).
- [ ] `BoundaryHodgeStar` with a Material (boundary diamonds), so weighted
  natural data can be converted the same way as now.
  *Open:* not needed by the solver (its natural data go through the weighted stars); listed in DecLib `TODO.md`.
- [ ] `CheckpointFile`: save a Material's per-degree pair weights and its
  point values at cell centres as CellField datasets, with the average kind
  as an attribute; `declib.post` reads them so coefficient fields can be
  plotted next to solutions.
  *Open:* the solver saves `Material::cell_values()` as forms (`coefficient_<name>_<j>`), which `declib.post` reads; pair weights are not saved.
- [x] Read coefficients back: `Material::from_checkpoint(G, file, name,
  average)` loads a coefficient saved in a `CheckpointFile`, as per-primal-
  n-cell values (piecewise constant, goes through `from_cells`) or as vertex
  values (a straight 0-form, multilinearly interpolated, goes through
  `from_function`), scalar or diagonal-tensor. The file's mesh must equal
  the target mesh or be coarser by an integer factor per axis (cell values
  are inherited by child cells, vertex values interpolated), so one file
  serves every level of a refinement study. A
  `CheckpointFile::write_coefficient` helper (and the same in `declib.post`
  / Python) writes such fields, so coefficients can be made in Python.
  Tests: write/read round trip bit for bit on 1, 2, 4 ranks (different
  rank counts for write and read), prolongation from a coarse file, and
  mesh-mismatch errors.
  *Done:* no separate `write_coefficient` helper: save `Material::cell_values()` (or any 0-form) with `CheckpointFile::save`.
- [x] Tests: weighted Laplacian against a hand-assembled
  `d^T M_{k+1} d + M_k d M_{k-1}^{-1} d^T M_k` (row-scaled) for all n, k,
  orientations, mappings and BC kinds; weighted star conjugation (0.4);
  a 1D two-layer Poisson problem (k = 0 and k = 1) solved exactly with
  `Layered`; the smooth-weight weighted Laplacian of a smooth form converges
  at order 2 in the interior.
- [x] Docs: user-guide page "Materials" (building a Material, averages,
  interfaces on primal faces, examples); a theory subsection on weighted
  inner products, the diamond averages and diagonal tensors; reading
  coefficients from checkpoints; update the README status list and DecLib
  `TODO.md`.
  *Done:* a "Material Hodge star" section of the linear-operators page rather than its own page.

Done when: the weighted operators and the boundary star are in DecLib main
with tests and docs, and HodgeLaplacianDEC can build against them.

## Step M3 (HodgeLaplacianDEC): coefficients in the spec and the operators

CI pins `HODGE_DECLIB_GIT_TAG` to the DecLib M2 branch until it merges, then
back to main (as with DecLib #15).

- [x] `include/hodge/coefficient.hpp`: `CoefficientSpec` types, each with
  value, gradient and Hessian at a point (the manufactured forcing needs
  them; see M4):
  - `constant` (value);
  - `trig`: mean + Σ TrigTerm, validated positive (mean > Σ|a|), reusing
    `TrigTerm`; an option to force zero normal derivative on essential faces
    (cosine factor in that axis) for the homogeneous suite;
  - `layers`: piecewise constant along one axis (interfaces + values);
  - `box`: a piecewise-constant inclusion (lower/upper corners, inside and
    outside values);
  - `checkpoint`: a field read with `Material::from_checkpoint` (file,
    dataset name; cell or vertex data). No derivatives, so it is used with
    reference/self-convergence studies, not manufactured forcing;
  - every type except `checkpoint` may be given per axis (a list of n
    specs) to make a diagonal tensor where 0.6 allows one.
  Piecewise-constant types are passed to DecLib as per-cell values
  (`Material::from_cells`) and validated so that interfaces lie on primal
  grid planes on **every** refinement level (otherwise the run is rejected,
  or allowed with `allow_misaligned: true` for staircase studies, which then
  skip rate assertions).
  *Done:* split into `coefficient_spec.hpp` (user-facing, part of ProblemSpec) and `coefficient.hpp` (Weights, WeightedExact). Not done: the trig option forcing zero normal derivatives; misaligned runs are accepted but their rates are not special-cased.
- [x] `ProblemSpec::physics` and `ProblemSpec::coefficients`, keyed by
  physical name (0.6) and mapped to lower/mass/upper (with reciprocals and
  the 2D tensor reading) in one tested function; the average defaults to
  `layered`. All names missing means all weights 1, which must reproduce
  today's results bit for bit (test).
  *Done:* physics lives in `CoefficientsSpec`; the tensor reading is part of each slot (`Slot::reading`).
- [x] Operators: `PrimalOperator::DecLib` uses
  `declib::hodge_laplacian(space, materials)` with rows scaled by the
  weighted mass; `PrimalOperator::Composed` uses weighted M_j; the mixed
  formulation uses weighted M_{k-1}, M_k (it never inverts a star, so it
  stays the preferred cross-check). `inner_product_weights()` takes the mass
  Material. Primal == mixed to round-off stays a test.
- [x] Harmonic null spaces: harmonic forms are now ker d ∩ ker(d^T M_k);
  their dimension (Betti numbers) does not change but the vectors do, so
  the null-space basis is computed with the weighted M_k.
  *Done:* pointwise for k = n, MINRES correction h0 + dφ for 0 < k < n.
- [x] `hodge-cli` options: `-hodge_physics`, `-hodge_coef_<name>` (type and
  parameters, e.g. `-hodge_coef_permittivity`) and `-hodge_coef_average`, written by `hodge-flow` into the
  options file like the rest of the config.
  *Done:* also `-hodge_coef_allow_misaligned`; tensors separate entries with `|`.
- [x] Generic layers stay backend free: coefficients reach DecLib only
  through `Material`, built by the mesh factory from the spec.

## Step M4 (HodgeLaplacianDEC): weighted manufactured solutions, source convergence

- [x] Weighted forcing, evaluated pointwise at quadrature points (DecLib's
  `de_rham` with a `FormFunction`), using exact derivatives of the
  `ManufacturedForm` and the coefficient's value, gradient and Hessian:
  *Done:* jets (value, gradient, Hessian) in `WeightedExact`.

      L_w u = w_k^{-1}( w_{k+1} δdu − i_{∇w_{k+1}} du )
              + d[ w_{k-1}^{-1}( w_k δu − i_{∇w_k} u ) ]

  with δ(f v) = f δv − i_{∇f} v and d(g σ) = dg ∧ σ + g dσ. A small
  "form value plus first derivatives at a point" helper does the algebra;
  it is cross-checked against finite differences of the pieces in a unit
  test, and against the constant-coefficient `laplacian()` when all weights
  are constant.
  Diagonal tensors enter componentwise (K ∇u, K^{-1} on fluxes), with the
  divergence/curl of K-weighted proxies by the product rule per component.
- [x] Right-hand side M_k f; weighted inhomogeneous data: natural data
  tr(w_k ⋆u) and tr(w_{k+1} ⋆du) through `de_rham_boundary`, essential data
  tr u and tr δ_w u, the affine codifferential terms with weighted stars.
- [x] Natural BCs on dual-hosted forms via v = ⋆_{w_k} u with the reciprocal,
  reversed weights (0.4).
  *Done:* the solved form v is manufactured directly with the solved-frame weights (reciprocal, reversed).
- [x] Convergence matrix: the existing CTest matrix (n, k, orientation,
  mapping, BC, formulation, homogeneous/inhomogeneous) runs once more with a
  smooth "all three weights vary" scenario at a contrast of about 10,
  asserting the same thresholds as now (order 2 with the known boundary
  exceptions). To keep CTest near its current ~4 minutes, it uses the
  coarse levels; the full set (contrasts 1, 10, 1000; each average) is a
  `hodge-flow` sweep (`sweeps/material-source.yaml`).
  *Done:* `Coefficient.ConvergenceMatrix` (114 cases, contrast about 2, primal and mixed, tensors where allowed). The half-cell class is measured from 64 cells in 1D/2D (pre-asymptotic at 16). Contrast 1000 and the per-average sweep are not in `sweeps/material-source.yaml` yet.
- [ ] Tensor cases: constant anisotropic tensors (exact scaling per axis of
  box modes) and smooth per-axis tensors, for the degree-1 and (n−1) slots,
  both 2D readings; order 2.
  *Open:* smooth per-axis tensors run in the convergence matrix (both 2D readings via diffusion and electromagnetics); the constant-anisotropic exact-scaling test is not written.
- [ ] Interface cases: 1D two- and three-layer problems with exact
  piecewise-smooth solutions (k = 0 and k = 1, both orientations, all BCs),
  and a 2D/3D layered case separable along the layered axis; assert order 2
  with `Layered`, record the other averages.
  *Open:* source problems take only smooth coefficients (layers, box and checkpoint are rejected with a SpecError); piecewise-smooth manufactured solutions are a follow-up. Layered media are covered by eigen self-convergence.

## Step M5 (HodgeLaplacianDEC): coefficient eigenproblem

- [x] SLEPc setup unchanged in shape: GHEP with the weighted mass; the mixed
  shell uses M_k^{1/2} (still diagonal).
- [x] Rescale the heuristics that assumed unit weights: the infinite-
  eigenvalue filter (now 10·4n/h²) and default `nev`/target use a bound with
  max(w_{k+1}/w_k, w_k/w_{k-1}) over the grid (Gershgorin-style); the
  repeated-eigenvalue deflation check stays.
  *Done:* the bound uses the extreme ratios of weighted to unweighted inner-product diagonals.
- [ ] References with exact spectra:
  - constant weights: the δd branch scales by w_{k+1}/w_k and the dδ branch
    by w_k/w_{k-1}, exactly, so box spectra and Betti zero-mode counts are
    checked as now;
  - 1D layered media: eigenvalues from the transcendental interface
    condition (det of the transfer matrix), solved by a bracketed root
    finder in the test, for k = 0 and k = 1, both orientations, all BCs;
  - 2D/3D layered in one axis for k = 0 and k = n (separable: λ = λ_1D +
    box eigenvalues of the other axes).
  *Open:* constant weights done (`weighted_exact_modes()`, eigenvalues order 2, mixed-component eigenspaces converge at order 2). The 1D transcendental and separable layered references are not written; layered media are checked by self-convergence instead.
- [x] Smooth weights (no closed form): self-convergence against the next
  finer level, observed order from three levels, expected 2. Eigenvectors
  via subspace angles against the finest level (they are no longer exact).
  *Done:* also layered media; eigenvector errors are not computed (NaN) for variable weights. Rates are measured on 32/64/128 (2D) and 64/128/256 (1D) cells, where near-degenerate eigenvalues have separated.
- [x] Zero modes still equal Betti numbers for every weighting; no spurious
  modes (counted below the first nonzero reference eigenvalue).
- [x] 3D tests stay at 6³/12³ like now; contrast-1000 cases only in sweeps.

## Step M6 (HodgeLaplacianDEC): workflow, output, plots, docs

- [x] JSON Schema: `physics` and a `coefficients` block keyed by physical
  name, each `{type: constant|trig|layers|box|checkpoint, ...}` or a
  per-axis list for tensors, plus `average` (default `layered`);
  `hodge-flow generate` rejects names the physics/degree does not use,
  tensors where 0.6 forbids them, periodic-axis violations and misaligned
  interfaces (unless allowed). Example:
  *Done:* coefficients are numbers, strings in the hodge-cli grammar, or per-axis lists, with `physics`, `average` and `allow_misaligned` inside the `coefficients` block; hodge-flow checks names, tensors and source smoothness.

  ```yaml
  physics: electromagnetics
  coefficients:
    permittivity: {type: trig, mean: 2.0, terms: [{amplitude: 0.5, omega: [1, 2]}]}
    permeability:                     # diagonal tensor
      - {type: constant, value: 1.0}
      - {type: layers, axis: x, interfaces: [0.5], values: [1.0, 10.0]}
  ```

- [x] Output: `/hodge` attributes record the coefficient spec (as JSON) and
  the average; the Materials are saved through `CheckpointFile` (M2) on
  every level; convergence datasets gain the contrast. Nothing goes to CSV
  except what `hodge-flow collect` already writes.
  *Done:* `physics` and `coefficients` (the summary string) attributes, `coefficient_<name>_<j>` forms on every level; no contrast dataset.
- [ ] Plots: `hodge-flow plot` shows the coefficient field next to the
  solution / eigenmodes (matplotlib 1D/2D, pyvista 3D), and rate plots group
  by average and contrast.
  *Open:* `<run>-coefficients` figures in 1D/2D and self-convergence-aware spectrum plots are done; 3D coefficient views (pyvista) and rate plots grouped by average and contrast are not.
- [x] Sweeps: `sweeps/material-source.yaml`, `sweeps/material-eigen.yaml`.
- [ ] Docs (Sphinx, warnings as errors): theory section "Material
  coefficients" (0.1 to 0.5 above, with the exact proxy table for every n,
  k and orientation, weighted BCs, the diamond averages and why `Layered`,
  expected rates); user-guide config reference regenerated from the schema;
  an example page with figures from real runs (2D two-layer eigenmodes, a
  3D inclusion source solve, a rate plot comparing averages).
  *Open:* theory page `docs/theory/coefficients.rst`, CLI options, workflow and results-file docs done; the example page with figures from real runs is not.
- [x] Update `TODO.md` status and this file as items finish.

---

## Unstructured-grid readiness

Nothing here is structured-only by design: `Material` and
`CoefficientAverage` are generic; only the diamond quadrature
(`Geometry::pair_average`) needs a DMPlex implementation, on the simplicial
diamonds of circumcentric duals. Per-cell materials map to cell labels /
regions of the mesh. In the solver, coefficients reach DecLib only through
`Material`, built by the `MeshFactory`; the mock-factory test covers the
new spec fields.

## Decisions (Chris, 2026-12-04)

1. **API shape:** the material is an optional argument on
   `HodgeStar::create` (and on `BoundaryHodgeStar`); derived operators take
   a `MaterialSet`. No separate class.
2. **Default average:** `Layered`.
3. **Naming:** physical names per proxy in configs, CLI, output and docs
   (0.6); lower/mass/upper stay internal.
4. **Coefficient sources:** add reading a coefficient from a
   `CheckpointFile` (M2, M3).
5. **Anisotropy:** add diagonal tensors now (0.3, M1, M3).
6. **Scalar-only weights:** `gauge` and `density` stay scalars (no
   `acoustics` physics with a density tensor for now).
