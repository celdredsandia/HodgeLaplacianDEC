# HodgeLaplacianDEC

Solves the Hodge Laplacian and Hodge eigenvalue problems for scalar-valued
differential forms with [DecLib](https://github.com/celdredsandia/DecLib):
straight and twisted k-forms (k = 0 … n) in 1D, 2D and 3D, with periodic,
essential and natural boundary conditions per face, on both of DecLib's grid
mappings. Structured grids now; unstructured grids once DecLib supports them.

Status: step 1 of the plan in [`TODO.md`](TODO.md) is in place: problem
specification, mesh layer, boundary-condition translator, manufactured
solutions, a primal source solver with convergence tests, and the theory
document. See [`docs/`](docs/) and [`AGENTS.md`](AGENTS.md) for building.

```bash
hodge-cli -hodge_dim 3 -hodge_k 1 -hodge_bc_x_low essential -hodge_bc_x_high natural \
          -hodge_bc_y essential -hodge_bc_z natural -hodge_cells 8 -hodge_levels 3 -hodge_solve
```
