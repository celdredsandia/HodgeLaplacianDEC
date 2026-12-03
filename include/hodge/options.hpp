/**
 * @file options.hpp
 * @brief Reading a ProblemSpec from the PETSc options database.
 *
 * `hodge-cli` reads only PETSc options, so it works without YAML; the
 * `hodge-flow` tooling turns YAML configs into PETSc options files. Options
 * (all with prefix `-hodge_`):
 *
 * | Option | Values |
 * |---|---|
 * | `-hodge_dim` | 1, 2, 3 |
 * | `-hodge_k` | 0 … dim |
 * | `-hodge_orientation` | `straight`, `twisted` |
 * | `-hodge_mapping` | `straight_on_primal`, `twisted_on_primal` |
 * | `-hodge_formulation` | `primal`, `mixed` |
 * | `-hodge_problem` | `source`, `eigen` |
 * | `-hodge_bc_x` (y, z) | `periodic`, `essential`, `natural` (both faces) |
 * | `-hodge_bc_x_low`, `-hodge_bc_x_high` | `essential`, `natural` (one face) |
 * | `-hodge_cells` | comma-separated cells per axis at level 0 |
 * | `-hodge_lengths` | comma-separated lengths per axis |
 * | `-hodge_stencil_width` | halo width |
 * | `-hodge_refinement_factor` | cell factor between levels |
 * | `-hodge_levels` | number of refinement levels |
 * | `-hodge_eigen_count` | eigenpairs to compute (eigen problems) |
 * | `-hodge_manufactured` | manufactured-solution family (`trig`) |
 */
#pragma once

#include "hodge/problem_spec.hpp"

namespace hodge {

/**
 * @brief Build a ProblemSpec from the PETSc options database.
 *
 * Unset options keep the defaults of ProblemSpec (after
 * ProblemSpec::complete_defaults()). The result is validated.
 *
 * @throws SpecError on unknown values or inconsistent options.
 */
[[nodiscard]] ProblemSpec spec_from_options();

} // namespace hodge
