# HodgeLaplacianDEC

Solves the Hodge Laplacian and Hodge eigenvalue problems for scalar-valued
differential forms with [DecLib](https://github.com/celdredsandia/DecLib):
straight and twisted k-forms (k = 0 … n) in 1D, 2D and 3D, with periodic,
essential and natural boundary conditions per face, on both of DecLib's grid
mappings, with optional material coefficients (diffusion: density and
conductivity; electromagnetics: permittivity and permeability; scalar or
diagonal tensors, smooth, layered or read from a checkpoint) through DecLib's
material Hodge star. Structured grids now; unstructured grids once DecLib
supports them.

Documentation: https://celdredsandia.github.io/HodgeLaplacianDEC/ (installation,
quickstart, user guide, worked examples, theory and API reference; sources in
[`docs/`](docs/)). The plans and their status are in [`plans/`](plans/) (main plan: [`plans/TODO.md`](plans/TODO.md)), and
[`AGENTS.md`](AGENTS.md) has build notes.

```bash
hodge-cli -hodge_dim 3 -hodge_k 1 -hodge_bc_x_low essential -hodge_bc_x_high natural \
          -hodge_bc_y essential -hodge_bc_z natural -hodge_cells 8 -hodge_levels 3 -hodge_solve
```

Runs can also be described in YAML, checked against a JSON Schema, swept and
summarised with `hodge-flow` (`pip install -e .[plot]`):

```bash
hodge-flow template > run.yaml          # commented starting point
hodge-flow generate sweeps/step2-source.yaml -o runs/configs
hodge-flow run runs/configs -r runs -j 4
hodge-flow collect runs --plots
```
