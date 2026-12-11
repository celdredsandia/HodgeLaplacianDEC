# HodgeLaplacianDEC: plan

A small C++ library, command-line driver and workflow toolkit that uses
[DecLib](https://github.com/celdredsandia/DecLib) to solve the Hodge Laplacian
source problem and the Hodge eigenvalue problem for scalar-valued differential
forms, with convergence testing, plotting and documentation.

Status: steps 1 to 3 done (scaffold, problem spec, BC design, manufactured
solutions; primal and mixed source solvers with inhomogeneous data, harmonic
forms and the convergence matrix; primal and mixed eigensolvers against exact
box spectra; theory sections 1 to 3; C++ API docs); step 4 next. Steps are listed in the order they will be
done; documentation (step 5) runs alongside steps 1 to 4.

---

## 0. Scope and decisions

### Problems

- **Source problem:** find a k-form u with Δu = f, where Δ = dδ + δd, together
  with boundary conditions (and orthogonality to harmonic forms where they
  exist).
- **Eigenproblem:** find (λ, u) with Δu = λu and the same boundary conditions.

### Coverage matrix

| Axis | Values |
|---|---|
| Dimension n | 1, 2, 3 |
| Degree k | 0, 1, …, n (so both 1-forms and (n−1)-forms in 3D) |
| Orientation | straight (primal-grid cochains), twisted (dual-grid cochains) |
| Grid mapping | `straight_on_primal` (default), `twisted_on_primal` (DecLib can host either orientation on the primal grid) |
| Boundary conditions | periodic, essential, natural, chosen **per face** (periodic per axis) |
| Formulation | eliminated primal (δd + dδ through ⋆⁻¹) and mixed saddle point |
| Problem type | source, eigen |
| Grids | structured (DecLib `stag`, uniform geometry) now; unstructured (DMPlex) when DecLib phase 4 lands |

"Twisted" means dual-grid cochains. Under `twisted_on_primal` the roles of the
complexes swap, and that mapping is fully supported and in the test matrix.

### Technology

- **C++20**, CMake ≥ 3.24, linked against DecLib (`find_package(DecLib)`),
  PETSc ≥ 3.22 with Kokkos (as DecLib requires) **and SLEPc**.
- **SLEPc** for eigensolvers (EPS + ST); linear solves through the PETSc/SLEPc
  stack (KSP, PC, and KSP inside ST for shift-invert).
- A direct solver for shift-invert and small systems: configure PETSc with
  `--download-mumps --download-scalapack` (in addition to `--download-slepc`).
- **Python ≥ 3.10** for workflow tooling and plotting: `jsonschema`, `PyYAML`,
  `numpy`, `matplotlib` (1D/2D), `pyvista` (3D).
- Deliverable shape: **a library (`hodge`) + a CLI (`hodge-cli`) + tests**
  (CTest/GoogleTest for C++, pytest for Python).
- Follow DecLib's conventions where they apply (style, `DECLIB_PETSC`-style
  error wrapping, PETSc version guards, docs with warnings as errors, tests
  on 1, 2 and 4 MPI ranks).

### Formulations

In DEC the mixed saddle-point and the primal forms are the same
discretization; the mixed form is sometimes computationally preferable because
some Hodge stars (or their inverses) can be dense. With DecLib's current
diagonal star they give identical answers, so each is used to check the other,
and the mixed path is ready for a Galerkin ⋆ (DecLib phase 3) and unstructured
grids.

- **Primal (eliminated):** Δ_k = d_{k−1} δ_k + δ_{k+1} d_k using DecLib's
  `hodge_laplacian(V)`, or assembled by hand from `ExteriorDerivative`,
  `HodgeStar` and `inverse(HodgeStar)` so both paths can be compared.
  Symmetric form for solvers: K = M_k Δ_k
  = M_k d M_{k−1}⁻¹ dᵀ M_k + dᵀ M_{k+1} d, with M_j = `mass(V_j)`.
- **Mixed:** unknowns (σ, u) with σ = δu ∈ V_{k−1}:

  ```
  [ M_{k-1}      -dᵀ M_k       ] [σ]   [0    ]
  [ M_k d        dᵀ M_{k+1} d  ] [u] = [M_k f]
  ```

  As built in step 2 (symmetric indefinite, W_j = pairing signs × diagonal
  of `mass(V_j)`):
  `[[-W_{k-1}, dᵀ W_k], [W_k d, dᵀ W_{k+1} d]]`, as a PETSc `MatNest`
  converted to AIJ with an index-set split for `PCFIELDSPLIT`.

### Expected convergence (to be confirmed numerically)

- **Source problem, diagonal ⋆, uniform grids:** order 2 in all norms for
  every n, k, orientation, mapping and BC. **Confirmed in step 2**, except two
  boundary-cell effects with nonzero data (see `docs/theory/discrete.rst`,
  "Observed convergence"): dual-hosted forms with data on their dual boundary
  cells (L2 → 3/2, max → 1 on the half cells) and primal-hosted k ≥ 1 forms
  with natural data on two or more axes (max → 1 at corners, L2 stays 2).
- **Eigenvalues:** expected order 2. In 1D the 0-form operator is the
  3-point stencil, λ_h = (4/h²) sin²(mπh/2L) = λ(1 − λh²/12 + …); box spectra
  are sums of 1D spectra, so the h² term survives in 2D/3D, and ⋆ only
  rescales for other k. **Check for superconvergence (order 4) anyway.**
- **Eigenvectors:** possibly *exact*. On separable boxes the de Rham
  projection of an exact eigenform appears to be an exact discrete
  eigenvector (e.g. sin(mπx) sampled at nodes, or integrated over edges/cells).
  If so the cochain error is at round-off, and a rate shows only in the error
  of the reconstructed field. Measure all three of:
  1. principal angles between the discrete eigenspace and the de Rham
     projection of the exact eigenspace (eigenvalues repeat, so compare
     subspaces, not vectors);
  2. mass-weighted L2 error of the reconstructed field;
  3. max-norm error.
- **CTest rate thresholds are set from the first sweep**, not assumed.

---

## Step 1: scaffold, problem spec and boundary-condition design

### 1.1 Repository scaffold

- [x] `CMakeLists.txt` (C++20, `find_package(DecLib)`, PETSc and SLEPc via
      `pkg-config` (`PETSc`, `SLEPc`), Kokkos via `Kokkos_DIR`), options
      `HODGE_BUILD_TESTS`, `HODGE_BUILD_DOCS`, `HODGE_BUILD_PYTHON_TOOLS`,
      `HODGE_MPIEXEC_PREFLAGS`.
- [x] Layout:

  | Path | Contents |
  |---|---|
  | `include/hodge/` | Public headers |
  | `src/` | Library implementation |
  | `apps/hodge-cli.cpp` | Command-line driver |
  | `tests/` | GoogleTest suites (run on 1, 2, 4 ranks) |
  | `python/hodge_flow/` | Workflow tooling and plotting (pip-installable) |
  | `python/tests/` | pytest suites |
  | `schema/hodge-run.schema.json` | Run-config schema (single source of truth) |
  | `configs/examples/`, `configs/sweeps/` | Example configs and sweep specs |
  | `docs/` | Sphinx + Doxygen/Breathe docs, including `docs/theory/` |
  | `.github/workflows/` | CI and docs |
  | `tools/` | Environment setup scripts |

- [x] ~~`tools/setup.sh`~~: done instead by extending DecLib's `petsc-cache`
      (SLEPc, MUMPS, ScaLAPACK, METIS/ParMETIS, hypre) and its
      `tools/cloud-setup.sh`; CI downloads that cache and fetches DecLib.
      Original item: builds or installs PETSc with Kokkos, SLEPc, MUMPS,
      ScaLAPACK and petsc4py (optional), then DecLib. DecLib's `petsc-cache`
      tarball does **not** include SLEPc; either build our own cached PETSc in
      this repo's CI, or propose adding SLEPc/MUMPS to DecLib's cache workflow
      (needs a separate OK, since it changes DecLib).
- [x] CI workflow: build, CTest (1/2/4 ranks), pytest, strict docs build.
- [x] `AGENTS.md`/`CLAUDE.md` with build/test commands and conventions.

### 1.2 Generic layers (no `stag::` outside the mesh backend)

Keep everything above the mesh backend independent of `DMStag`, so a DMPlex
backend only adds implementations.

- [x] **`MeshFactory`** (abstract): builds a `DiscreteManifold` from a mesh
      description and a `GridMapping`.
  - `StagBoxMeshFactory`: `stag::Topology<n>` + `stag::UniformGeometry<n>`,
    cells per axis, lengths, periodic/ghosted per axis, stencil width.
  - Placeholder `PlexMeshFactory` interface (not implemented) to make sure the
    (step 1: `make_mesh_factory` rejects `plex`; the abstract `MeshFactory`
    and `BoundaryPart` naming are what a DMPlex backend implements)
    abstraction holds: mesh file or generated box, boundary labels.
- [x] **`Domain`/boundary naming:** faces named by `BoundaryRegion::face(axis,
      side)` on structured grids and `BoundaryRegion::label(name, value)` on
      unstructured ones; the problem spec refers to boundary parts by name so
      it is backend independent.
- [x] **`ProblemSpec`:** n, k, orientation, grid mapping, formulation, problem
      type, per-boundary-part BC kind and data, manufactured solution or
      spectrum reference, refinement levels, solver options, outputs.
- [x] **`BCTranslator`:** turns a `ProblemSpec`'s BCs into DecLib mechanisms
      for the chosen form type and mapping (see 1.3), producing the
      `FormSpace` (with `with_essential` conditions where used) and the
      boundary data/lift for the right-hand side.

### 1.3 Boundary-condition semantics and the mapping table

Continuous semantics (for a k-form u, with tr the tangential trace):

| BC | Conditions for the Hodge Laplacian | Harmonic forms |
|---|---|---|
| Natural | tr ⋆u = g₁, tr ⋆du = g₂ | absolute cohomology H^k(M) |
| Essential | tr u = g₁, tr δu = g₂ | relative cohomology H^k(M, ∂M) |
| Periodic | none (axis identified) | contributes torus cohomology |

Twisted forms: ⋆ maps straight k-forms to twisted (n−k)-forms and exchanges
essential and natural conditions, so (twisted k, essential) ≅ (straight n−k,
natural) and vice versa. The tests use this isomorphism (equal spectra and
mapped solutions).

DecLib mechanisms available today:

- **Essential:** constrained dofs on forms hosted on the **primal** complex,
  `FormSpace::with_essential({EssentialCondition{region, value}})` +
  `apply_essential(space, A, x, b)` (`MatZeroRowsColumns`, symmetric).
- **Natural/boundary data on the dual complex:** extended dual boundary cells
  (`DualBoundary::Extended`), homogeneous by default,
  `Form::set_boundary_values(region, g)`, affine apply with
  `Form::boundary_lift()` holding the inhomogeneous part.
- **Periodic:** `stag::Boundary::Periodic` per axis.

Which mechanism realizes which continuous condition depends on where the form
is hosted (for example, a dual-hosted 0-form's extended boundary cells impose
u = g, a Dirichlet condition, while an unconstrained primal-hosted 0-form gets
a homogeneous Neumann condition through the dual boundary of ⋆du).

- [x] Write the full table: rows are (n, k, orientation, mapping), columns
      are (essential, natural), cells give the DecLib mechanism, what is
      constrained or prescribed, and the inhomogeneous-data path.
- [x] Mixed BCs per face (e.g. essential on x-low, natural on x-high,
      periodic in y): confirm `with_essential` and `set_boundary_values` work
      per face for every row.
- [x] One small test per table cell: impose the BC on a manufactured
      solution and check the discrete residual/trace (cheap, coarse grid).
- [x] Check that both mappings give the same answer for the same continuous
      problem (up to discretization error, and exactly where the cochain
      spaces coincide).
- [x] **Flag gaps.** Found in step 1: `hodge_laplacian` on a primal-hosted
      k-form (k ≥ 1) with essential dofs still imposes tr ⋆u = 0 through δu.
      Fixed in DecLib itself (DecLib PR #15, merged): `declib::hodge_laplacian` now
      builds the relative Laplacian d P δ + δ d on spaces with essential
      conditions, and the local `hodge_operator` / `BoundaryProjection`
      workaround is gone. Natural conditions on dual-hosted forms go
      through v = ⋆u.
      Original item: (combinations DecLib can't express yet, e.g. an essential
      condition on a dual-hosted form, or inhomogeneous natural data on a
      primal-hosted form) and record each as a DecLib issue or a local
      workaround, rather than silently skipping it.
- [x] The table goes into the theory document (section 2 and 3, see step 5).

### 1.4 Manufactured solutions library

- [x] `ManufacturedForm`: a smooth k-form given by components on the basis
      dx^A (same component order as DecLib: by dimension, then axis bit mask),
      with closed-form u, du, δu and Δu, usable through
      `FormSpace::from_function`.
- [ ] Families:
  - separable trig products per component, with per-axis factors chosen to
    satisfy each face's BC (sin/cos/shifted phases; for component dx^A the
    BC type flips on the axes in A, essential ↔ natural);
  - periodic trig on the torus;
  - non-separable variants (sums of separable terms with different
    frequencies, polynomial × trig) so the source tests are not accidentally
    exact;
  - inhomogeneous-BC variants (nonzero traces) for each BC kind.
- [x] Unit tests: analytic d, δ, Δ checked by finite differences, and d∘d = 0,
      δ∘δ = 0.

---

## Step 2: source problem and convergence

Done in PR "Step 2: source solver" (branch `claude/step2-source-solver`).

- [x] **Assembly:**
  - primal: `hodge_laplacian(V)` (DecLib's relative Laplacian, DecLib #15)
    and the hand-built composition, both assembled, and matrix-free
    (`shell()`), `-hodge_operator`, `-hodge_matrix_free`;
  - mixed: block system above, as `MatNest` converted to monolithic AIJ.
  - (since DecLib's operators-and-solvers work: both are DecLib operators,
    `declib::MultiOperator` for the mixed system, solved with
    `declib::LinearProblem` / `declib::LinearSolver`; see Open items.)
- [x] **Boundary conditions:** via the BC plan; all four traces with nonzero
      data (tr u and tr δu on essential faces, tr ⋆u and tr ⋆du on natural
      ones) declared on the spaces as DecLib essential/natural conditions,
      `-hodge_bc_data inhomogeneous`.
- [x] **Harmonic forms and solvability:** closed-form basis dx^A from the
      per-axis Poincaré factors, `MatSetNullSpace` on both systems, harmonic
      part of the solution set to the manufactured one.
- [x] **Solvers:** primal CG + GAMG (none when matrix-free); mixed FGMRES +
      Schur `PCFIELDSPLIT` (selfp is exact: one iteration); MUMPS fallback
      documented. All overridable under `hodge_` / `hodge_mixed_`.
- [x] **Errors:** relative max norm and W-weighted L2 of u, L2 of du and δu,
      against the de Rham projection. The reconstructed-field error moves to
      step 4 (shared with plotting).
- [x] **Convergence study:** `convergence_study`, `observed_rates`.
- [x] **Results files** (Chris, 2026-12-03: use DecLib's `CheckpointFile`,
      not CSV): one HDF5 file per run with the problem description, the
      mesh and fields of every level (cochains, plus cell-centre proxies for
      0 < k < n), and the convergence data; `-hodge_output FILE.h5` also
      writes `FILE.xmf` for ParaView. Layout in `include/hodge/output.hpp`
      and `docs/user-guide/results.rst`.
- [x] **Cross-checks:** primal = mixed (and composed, matrix-free) to solver
      tolerance; both mappings agree; twisted k = ⋆ straight n−k exactly
      (operators, data and harmonic forms; solutions to solver tolerance).
- [x] **CTest:** `Source.ConvergenceMatrix`: n ∈ {1,2,3}, all k, both
      orientations and mappings, BC sets {periodic, essential, natural, one
      per-face mix}, both formulations, inhomogeneous data; 16/32 cells
      (8/16 in 3D). Asserts rate > 1.7 for the L2 errors of u, du, δu and the
      max error, except the two documented boundary-cell categories
      (L2 > 1.4, max > 0.9). Runs on 1, 2 and 4 ranks.

---

## Step 3: Hodge eigenproblem

- [x] **Primal formulation:** generalized symmetric problem K x = λ M_k x
      (`EPS_GHEP`), K = M_k Δ_k symmetric, M_k diagonal SPD.
  - Essential conditions: solve on the free dofs only (`MatCreateSubMatrix`
    with the complement of `boundary_indices`), rather than zeroed rows with a
    unit diagonal, which would inject spurious eigenvalues λ = 1.
- [x] **Mixed formulation:** symmetric indefinite A with singular B =
      diag(0, M_k); use shift-invert (`STSINVERT`) with a target near 0⁺
      (`EPS_TARGET_MAGNITUDE`) and either MUMPS (`KSPPREONLY` + `PCLU`) or a
      fieldsplit solve inside ST; compare against the primal spectrum.
      Done as shift-invert about −1 by hand on the u-dofs (SLEPc's Lanczos
      in the singular B semi-inner product broke down on small 3D grids),
      with a MUMPS LDLᵀ of A + B with a tiny pivot threshold (A + B is
      quasi-definite).
- [x] **Solver setup:** number of eigenpairs, target, tolerance and
      `-eps_*`/`-st_*` options configurable; deflate or count the zero modes.
- [x] **Reference spectra on boxes:** separable; for each component dx^A,
      per-axis 1D spectra with the BC flipped on axes in A:
      Dirichlet-type → (mπ/L)², m ≥ 1; Neumann-type → (mπ/L)², m ≥ 0;
      periodic → (2mπ/L)², m ∈ ℤ; mixed ends → ((m+½)π/L)², m ≥ 0.
      λ = sum over axes; multiplicities from components and ± modes. Generate
      the sorted exact list with multiplicities.
- [x] **Zero modes = Betti numbers:** per axis, Poincaré polynomial periodic
      → (1 + t), natural–natural → 1, essential–essential → t, mixed ends → 0;
      the number of zero eigenvalues for degree k is the coefficient of t^k in
      the product over axes. (So a natural box gives 1 for k = 0, an essential
      box 1 for k = n, the torus C(n, k).)
- [x] **No spurious modes:** match the computed spectrum one-to-one against the
      exact one up to a cutoff (no extra, missing or wrongly multiple
      eigenvalues), for both formulations and mappings.
- [x] **Errors and rates:** relative eigenvalue error per mode; eigenvector
      errors as described in section 0 (principal angles per eigenspace,
      reconstructed L2, max); verify the predicted order 2 for eigenvalues and
      look explicitly for order-4 superconvergence and for exact
      eigenvectors. Result: eigenvalues exactly order 2 (no superconvergence),
      eigenvectors exact to round-off, except dual-hosted forms with
      essential faces (angles up to 1.2e-6 in 1D, 1e-9 in 2D, 1e-8 in 3D).
- [x] **CTest:** same loop as step 2 with the lowest few eigenpairs; asserts
      on Betti counts, spectrum matching and rates (thresholds from the first
      sweep).

---

## Step 4: workflow tooling, output and plotting

### 4.1 Run configs and schema

- [x] YAML run config, one per simulation (`hodge-flow template` prints
      the full commented template), e.g.:

  ```yaml
  problem: eigen            # source | eigen
  dimension: 2
  degree: 1
  orientation: straight     # straight | twisted
  grid_mapping: straight_on_primal   # or twisted_on_primal
  formulation: mixed        # primal | mixed
  mesh:
    backend: stag           # stag (now) | plex (later)
    cells: [16, 16]
    lengths: [1.0, 1.0]
  boundary:                 # per face; periodic is per axis
    x: periodic
    y: {low: essential, high: natural}
  manufactured: trig          # source problems
  boundary_data: inhomogeneous
  # eigen: {count: 20}        # eigen problems
  refinement: {levels: 5, factor: 2}
  solver_options: {hodge_mixed_ksp_rtol: 1.0e-12}   # passed as PETSc options
  output: true              # results.h5 (CheckpointFile) + results.xmf in the run folder
  ```

- [x] `python/hodge_flow/hodge-run.schema.json` (JSON Schema 2020-12) as the single source
      of truth: types, enums, defaults, and cross-field rules (a periodic
      axis can't carry essential/natural data, `degree ≤ dimension`, cell
      count length matches `dimension`, eigen-only and source-only fields).
- [x] The C++ side does **not** parse YAML: `hodge-flow` turns a config into a
      PETSc options file and `hodge-cli` reads only PETSc options
      (`-hodge_dim`, `-hodge_k`, `-hodge_orientation`, `-hodge_bc_x_low`, …),
      so the CLI stays usable on its own.

### 4.2 `hodge-flow` (Python CLI)

- [x] `hodge-flow generate SWEEP.yaml -o DIR`: expands a sweep spec (a base
      config plus lists of values per field, and include/exclude rules) into
      one config per combination, validates each against the schema, drops
      invalid combinations with a report, names files deterministically
      (readable stem plus a short hash).
- [x] `hodge-flow template` / `hodge-flow schema [--rst]`: write a commented
      template config from the schema's defaults and descriptions.
- [x] `hodge-flow validate CONFIG...`: schema and semantic checks with clear
      messages.
- [x] `hodge-flow run CONFIG... [--jobs N] [--mpi N] [--dry-run]`: writes
      the PETSc options file, launches `hodge-cli` locally in parallel or
      under `mpiexec`, one results folder per run containing the config, the
      options file, the log, outputs, timings, and DecLib/HodgeLaplacianDEC git
      hashes; skips runs whose results are up to date (resume). Slurm/batch
      submission later.
- [x] `hodge-flow collect RESULTS_DIR`: reads the `/hodge` attributes and
      `/hodge/convergence` of each run's results file (h5py), merges them into
      one table, computes observed rates, and calls the plotting
      (`summary.json`, `summary.md`, `plots/`).
- [x] pytest for generation, validation, options-file translation and collect
      (CTest `hodge_flow`, end to end with hodge-cli).
- [x] Ship sweep specs that reproduce the step 2 and 3 convergence studies
      (`sweeps/step2-source.yaml`, `sweeps/step3-eigen.yaml`).

### 4.3 Output from the C++ side

All output goes through DecLib's `CheckpointFile` (HDF5) and
`write_xdmf` (Chris, 2026-12-03).

- [x] Source problem: results file with meshes, fields, proxies and the
      convergence data (step 2, `output.hpp`).
- [x] Eigenproblem: spectra (computed and exact eigenvalues per level) under
      `/hodge/spectrum` and eigenforms as forms (or a series indexed by mode).
- [x] Reconstruction of cochains to point values for plotting: DecLib's
      `ProxyReconstruction` (cell-centre proxies are saved for 0 < k < n).
- [x] The reconstructed-field error: hodge-cli saves the exact field at the
      cell centres (`exact_field_<j>`), and `hodge-flow collect` compares
      it with `declib.post.proxy` of the solution (`field_error_l2`,
      `field_error_max` and their rates; order 2).

### 4.4 Plotting (Python)

Field plots (solutions, errors, eigenforms on the mesh) go through DecLib's
`declib.post` (loader `load_form`/`load_mesh`/`list_forms`, densities and
proxies, `plot_1d`, `plot_scalar_2d`, `plot_vector_2d`, `plot_scalar_3d`,
`plot_vector_3d`, animations, mesh plots; Chris, 2026-12-03; DecLib PRs
23-26). hodge-flow reads only the `/hodge` tables itself; `collect --fields`
and `hodge-flow plot` make the field figures.

- [x] matplotlib, 1D: computed vs exact solution and eigenmodes, pointwise
      error.
- [x] matplotlib, 2D: `pcolormesh` for scalars, magnitude with arrows for
      vector proxies, error maps.
- [x] pyvista, 3D: slices for scalars, glyphs for vector proxies,
      eigenmode galleries, off-screen rendering for CI.
- [x] Convergence plots: log-log error vs h with reference slopes 2 and 4;
      spectrum plots (computed vs exact eigenvalues, relative error per mode).

---

## Step 5: documentation (alongside steps 1 to 4)

### 5.1 Docs infrastructure

- [x] Sphinx + Doxygen/Breathe like DecLib, built in CI with warnings as
      errors; deployed to GitHub Pages from `main` (`.github/workflows/pages.yml`;
      needs Settings > Pages > Source: GitHub Actions).
- [x] Every public C++ class/function documented with Doxygen (the docs
      build fails on an undocumented declaration); Python docstrings for
      `hodge_flow`, rendered by autodoc (`docs/api/python.rst`).
- [x] Pages: installation (PETSc with Kokkos, SLEPc, MUMPS; DecLib;
      hodge-flow), quickstart, `hodge-cli` guide, `hodge-flow` guide, config
      reference **generated from the JSON Schema** (so it can't drift), API
      reference, worked examples with figures produced by real runs
      (`docs/examples/make_figures.py`).

### 5.2 Theory document (`docs/theory/`)

1. **Differential forms** (drafted in step 1: `docs/theory/forms.rst`)
   - [x] d, ⋆, δ, Δ = dδ + δd on manifolds with boundary; straight and
         twisted forms.
   - [x] Hodge decomposition, harmonic forms, absolute and relative
         cohomology; periodic domains.
   - [x] Tangential and normal traces; essential vs natural BCs for the Hodge
         Laplacian; per-face mixed BCs.
   - [x] Source problem, eigenproblem, solvability, and their mixed weak
         forms.
   - [x] Exact spectra and harmonic-form counts on boxes and tori.
2. **Vector-calculus proxies in 1D, 2D and 3D** (drafted in step 1:
   `docs/theory/proxies.rst`)
   - [x] For each n and k, straight and twisted: proxy fields, d and δ as
         grad/curl/rot/div, and Δ (−div grad, curl curl − grad div,
         −grad div, …).
   - [x] Each BC in proxy terms (u = 0, n·∇u = 0, n×u = 0, n·u = 0, and the
         second conditions on δu or du).
   - [x] The BC mapping table from step 1.3.
3. **Discrete implementation with DecLib** (filled in during steps 2 and 3;
   step 1 wrote cochains, mappings, boundary mechanisms and the table:
   `docs/theory/discrete.rst`)
   - [x] Cochains, primal/dual complexes, both grid mappings, the de Rham map.
   - [x] Diagonal Hodge star, extended dual cells, essential conditions as
         constrained dofs.
   - [x] Primal and mixed assemblies and why they coincide in DEC; when the
         mixed form is preferred (dense ⋆).
   - [x] Boundary data for all four traces; harmonic forms on boxes.
   - [x] SLEPc setup (GHEP, shift-invert, free-dof restriction, mixed
         eigenproblem).
   - [x] Expected and observed convergence rates (source problem done in
         step 2, with the boundary-cell analysis), including the eigenvector
         superconvergence/exactness analysis (step 3).
   - [x] Point values (proxies) and the reconstructed-field error.
   - [x] What changes for unstructured grids.

---

## Unstructured-grid readiness (DecLib phase 4)

Only these pieces should need new implementations:

- [ ] `PlexMeshFactory` (mesh input/generation, labels for boundary parts).
- [ ] Boundary naming via `BoundaryRegion::label`.
- [ ] Output writer (VTK unstructured) and plotting readers.
- [ ] Manufactured problems on non-box domains and reference spectra (e.g.
      disc/ball) as new cases.

Everything else (`ProblemSpec`, `BCTranslator`, assembly, solvers, errors,
convergence, workflow) works through `DiscreteManifold`, `FormSpace` and
`LinearOperator` only.

- [x] Tests that keep that boundary honest: the generic layers run on a mock
      mesh factory (label-style part names, no axes, scrambled order, its own
      mesh size) and match the structured factory (`tests/test_mesh_factory.cpp`);
      CTest `generic_layers_backend_free` fails if anything but the mesh
      factory names `declib::stag`. `DiscreteProblem::build` and
      `solve_eigen` take a `MeshFactory`.

---

## Open items

- [x] Exact CTest rate thresholds (set from the first sweep, step 2).
- [x] Where CI gets PETSc + SLEPc + MUMPS (own cached build vs extending
      DecLib's `petsc-cache`).
- [ ] Slurm/batch support in `hodge-flow run` (later).
- [x] Make DecLib's `hodge_laplacian` constrain δu on a space's essential
      faces (the relative Laplacian): DecLib #15.
- [ ] Consider raising against DecLib: a direct natural-BC mechanism for dual
      forms, and a boundary-corrected Hodge star on the half dual cells (would
      remove the two boundary-cell rate reductions).
- [ ] License.
- [x] Material (coefficient-weighted) Hodge stars in DecLib and coefficient
      Hodge Laplacian / eigenproblems here (DecLib PR #32, PR #10); open
      follow-ups are marked in `TODO-material-hodge.md`.
- [x] Move onto DecLib's operator algebra and solvers (DecLib PRs 34 to 45):
      primal and mixed operators from `declib::diagonal`, `transpose`,
      products and `MultiOperator` (no hand-built `MatNest`, index sets or
      `MatZeroRowsColumns`); source solves and the weighted harmonic-form
      MINRES on `LinearProblem` / `LinearSolver` with `NullSpace`; the
      essential conditions of the mixed `sigma` component are now conditions
      of its space. The eigensolver assembles the same operators and takes
      the free dofs from `MultiFormSpace::essential_is()`. Needs DecLib #46
      (merged: the Schur complement of a singular block system gets the null space).
- [x] Natural boundary data through the solver's automatic lift: `tr u` on
      the dual boundary cells of a dual-hosted u is natural data of the
      solution (`DiscreteProblem::u_natural`), and in the mixed formulation
      `tr δu` is natural data of σ (`sigma_natural`); `LinearSolver` lifts
      both (test `Source.NaturalDataLiftMatchesTheAffineParts`).
- [x] All four traces declared on the spaces (DecLib #47): essential
      conditions carry `tr u` and `tr δu` (`codifferential_value`), natural
      conditions carry `tr ⋆_w u`, `tr ⋆_w du` (primal-hosted) or `tr u`,
      `tr δ_w u` (dual-hosted). The primal operator is the affine
      `declib::hodge_laplacian(Expr)`, the mixed rows are
      `hodge_laplacian_terms`; `a_sigma`, `a_delta`, `a_dsigma` and the
      `d g_sigma` term are gone from `DiscreteProblem` (test
      `Source.DeclaredTracesMatchTheHandBuiltAffineParts`).
- [x] Inner shift-invert solve of the mixed eigenproblem on a
      `LinearSolver`: `A + B` as a `LinearProblem` on the mixed space with
      homogeneous essential conditions (`mixed_operator(P, true)`),
      monolithic `MATAIJ`, MUMPS Cholesky options under `hodge_eigen_st_`.
