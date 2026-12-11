# AGENTS.md

Guidance for coding agents working on HodgeLaplacianDEC. Read `README.md` for
what the project does, `plans/` for the plans and their status (`plans/TODO.md` is the main plan), and
`docs/theory/` for the mathematics.

## Project at a glance

- C++20 library (`hodge`), CLI (`hodge-cli`) and tests on top of
  [DecLib](https://github.com/celdredsandia/DecLib) (PETSc `DMStag` + Kokkos),
  with SLEPc for eigenproblems.
- Only `src/mesh_factory.cpp` (and `StagBoxMeshFactory`) may know about the
  structured backend (`declib::stag`). Everything else goes through
  `DiscreteManifold`, `FormSpace` and `LinearOperator`, so an unstructured
  (DMPlex) backend only adds a `MeshFactory`.
- Boundary conditions go through `plan_boundary_conditions()`; build the
  operator with `declib::hodge_laplacian(plan.solve_space(M))`. On a space
  with essential conditions DecLib returns the relative Laplacian
  d P δ + δ d (see "Essential conditions on primal forms" in
  `docs/theory/discrete.rst`), so it needs a DecLib that has
  `declib::boundary_projection`.

## Build and test

In a fresh Ubuntu 24.04 cloud session, run DecLib's `sudo tools/cloud-setup.sh`
(PETSc + Kokkos, and SLEPc/MUMPS/hypre once DecLib's cache has them, in
`/opt/petsc`). Then either build DecLib once and point `DECLIB_ROOT` at its
install, or let CMake fetch it.

```bash
export PKG_CONFIG_PATH=/opt/petsc/lib/pkgconfig
export Kokkos_DIR=/opt/petsc/lib/cmake/Kokkos
export DECLIB_ROOT=/opt/declib      # optional
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx \
      -DHODGE_MPIEXEC_PREFLAGS="--oversubscribe"
cmake --build build -j
ctest --test-dir build --output-on-failure   # C++ tests on 1, 2, 4 ranks + CLI + docs table check
```

- One test: `./build/tests/hodge_tests --gtest_filter='BCSolve.*'`.
- Set `OMP_NUM_THREADS=1 OMP_PROC_BIND=false`. As root, OpenMPI also needs
  `OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1` and
  `--allow-run-as-root` in `HODGE_MPIEXEC_PREFLAGS`.
- Docs: `pip install -r docs/requirements.txt && sphinx-build -W -b html docs build-docs/html`.
- After changing the boundary-condition logic, regenerate
  `docs/theory/bc-table.md` with `hodge-cli -hodge_bc_table`; a test fails
  when it is out of date.

## Conventions

- Follow DecLib's style: 4-space indent, braces on the next line for
  functions, `snake_case` functions, `PascalCase` types, Doxygen comments on
  every public declaration.
- Prefer tests that check discrete identities or convergence rates over
  comparing numbers. Loop over dimensions 1–3, all degrees, both
  orientations, both grid mappings, and boundary configurations that mix
  essential and natural faces. Tests must pass on 1, 2 and 4 ranks (at least
  4 cells per axis).
- Never weaken, skip or delete a test to make CI pass.
- Long runs (full sweeps, builds over ~10 minutes) go to GitHub Actions on a
  pushed branch, not the cloud session.

## Git

- One feature branch per pull request, named for its work (for example
  `claude/step2-source-solver`), from the current `main`.
