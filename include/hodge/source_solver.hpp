/**
 * @file source_solver.hpp
 * @brief The Hodge Laplacian source problem with a manufactured solution.
 *
 * Step 1 version: primal (eliminated) formulation, homogeneous boundary
 * conditions, problems without harmonic forms. Step 2 adds the mixed
 * formulation, harmonic null spaces, inhomogeneous data and more norms.
 */
#pragma once

#include <vector>

#include <mpi.h>
#include <petscksp.h>

#include "hodge/bc_translator.hpp"
#include "hodge/problem_spec.hpp"

namespace hodge {

/// @brief Outcome of one solve at one refinement level.
struct SourceResult {
    int level = 0;               ///< Refinement level.
    Real h = 0;                  ///< Mesh size.
    PetscInt dofs = 0;           ///< Global size of the solved space.
    Real error_max = 0;          ///< Relative max-norm error against the de Rham projection.
    Real error_l2 = 0;           ///< Relative discrete \f$L^2\f$ error, \f$\langle e, M e\rangle^{1/2}\f$.
    PetscInt iterations = 0;     ///< Krylov iterations.
    KSPConvergedReason reason{}; ///< Krylov convergence reason.
};

/**
 * @brief Solve \f$\Delta u = f\f$ at @p level for the manufactured solution of @p spec.
 *
 * Errors are measured on the solved form (\f$\star u\f$ when the plan uses
 * the Hodge dual), against the de Rham projection of the exact solution.
 * The `KSP` takes options with prefix @p prefix (default GMRES with the
 * default preconditioner, relative tolerance 1e-12).
 *
 * @throws SpecError for eigen problems or the mixed formulation (not yet).
 */
[[nodiscard]] SourceResult solve_source(const ProblemSpec& spec, int level, MPI_Comm comm,
                                        const char* prefix = "hodge_");

/// @brief Observed convergence rates \f$\log(e_j/e_{j+1})/\log(h_j/h_{j+1})\f$ of the max-norm errors.
[[nodiscard]] std::vector<Real> observed_rates(const std::vector<SourceResult>& results);

} // namespace hodge
