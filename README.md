# HodgeLaplacianDEC

> **This repository is archived.** The solver moved into
> [GEMINA-DEC](https://github.com/celdredsandia/GEMINA-DEC) as its
> `hodge-laplacian` model, with `steady` and `eigen` run kinds (the
> eigensolver is DecLib++'s `EigenSolver`) and time stepping of the heat
> equation by GEMINA-DEC's implicit methods. GEMINA-DEC ports or covers
> every test here and runs the source, eigen and coefficient sweeps in its
> verification report; the move is described in its
> [plan](https://github.com/celdredsandia/GEMINA-DEC/blob/main/plans/advection-and-hodge-laplacian-models.md). New work and
> open items go to GEMINA-DEC's [`TODO.md`](https://github.com/celdredsandia/GEMINA-DEC/blob/main/TODO.md). The documentation
> site below stays as it was when the solver moved.
>
> | Here | In GEMINA-DEC |
> |---|---|
> | `hodge-cli` options, `hodge-flow` YAML runs | `gemina-run` with `model.type: hodge-laplacian`: [models page](https://github.com/celdredsandia/GEMINA-DEC/blob/main/docs/user-guide/models.md), [run kinds](https://github.com/celdredsandia/GEMINA-DEC/blob/main/docs/user-guide/run-kinds.md), examples in [`configs/hodge-laplacian/`](https://github.com/celdredsandia/GEMINA-DEC/blob/main/configs/hodge-laplacian) |
> | theory (forms, discrete operators, boundary conditions, coefficients, proxies) | [`docs/theory/hodge-laplacian.md`](https://github.com/celdredsandia/GEMINA-DEC/blob/main/docs/theory/hodge-laplacian.md) |
> | results (`hodge-cli` tables, `hodge-flow collect`) | [`output.md`](https://github.com/celdredsandia/GEMINA-DEC/blob/main/docs/user-guide/output.md) (`statistics.h5`, the `/spectrum` table, modes in `fields.h5`) and `gemina_workflows`: [`workflows.md`](https://github.com/celdredsandia/GEMINA-DEC/blob/main/docs/user-guide/workflows.md) |
> | `sweeps/`, worked examples | [`workflows/verification/hodge-*.yaml`](https://github.com/celdredsandia/GEMINA-DEC/blob/main/workflows/verification) in the [verification report](https://github.com/celdredsandia/GEMINA-DEC/blob/main/docs/verification/index.md) |
>
> The rest of this README describes the code as it was when it moved.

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
