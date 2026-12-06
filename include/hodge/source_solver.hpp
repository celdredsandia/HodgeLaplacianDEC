/**
 * @file source_solver.hpp
 * @brief The Hodge Laplacian source problem with a manufactured solution.
 *
 * Builds the DiscreteProblem at each level, builds the primal or the mixed
 * operator (assembly.hpp) with the boundary data in the right-hand side,
 * and solves it as a declib::LinearProblem with a declib::LinearSolver,
 * which eliminates the essential conditions of the domain spaces; the
 * harmonic forms are the null space. Then it measures the errors against
 * the de Rham projection of the exact solution.
 *
 * Solver defaults, all overridable from the options database:
 *
 * - primal (prefix `hodge_`): CG with GAMG, or no preconditioner when
 *   matrix-free; relative tolerance \f$10^{-12}\f$;
 * - mixed (prefix `hodge_mixed_`): FGMRES with a full Schur-complement
 *   `PCFIELDSPLIT` (fields `sigma` and `u`). The \f$\sigma\f$ block is
 *   diagonal, so declib::schur_complement() gives the exact Schur
 *   complement \f$K\f$, which preconditions the Schur block; its
 *   defaults are `-hodge_mixed_fieldsplit_sigma_{ksp_type preonly,pc_type jacobi}`
 *   and `-hodge_mixed_fieldsplit_u_{ksp_type cg,pc_type gamg,ksp_rtol 1e-13}`.
 *
 * MUMPS is a robust fallback for both, for example
 * `-hodge_ksp_type preonly -hodge_pc_type lu -hodge_pc_factor_mat_solver_type mumps`
 * when there are no harmonic forms.
 */
#pragma once

#include <optional>
#include <vector>

#include <mpi.h>
#include <petscksp.h>

#include <declib/forms/form.hpp>
#include <declib/io/checkpoint.hpp>

#include "hodge/problem_spec.hpp"

namespace hodge {

struct DiscreteProblem;

/// @brief Outcome of one solve at one refinement level.
struct SourceResult {
    int level = 0;               ///< Refinement level.
    Real h = 0;                  ///< Mesh size.
    PetscInt dofs = 0;           ///< Global size of the solved system.
    int harmonic = 0;            ///< Dimension of the discrete harmonic forms (null space).
    Real error_max = 0;          ///< Relative max-norm error of \f$u\f$ against the de Rham projection.
    Real error_l2 = 0;           ///< Relative discrete \f$L^2\f$ error of \f$u\f$.
    Real error_l2_d = 0;         ///< Relative discrete \f$L^2\f$ error of \f$du\f$ (0 for \f$k = n\f$).
    Real error_l2_delta = 0;     ///< Relative discrete \f$L^2\f$ error of \f$\delta u\f$ (0 for \f$k = 0\f$).
    PetscInt iterations = 0;     ///< Krylov iterations.
    KSPConvergedReason reason{}; ///< Krylov convergence reason.
};

/**
 * @brief Solve \f$\Delta u = f\f$ at @p level for the manufactured solution of @p spec.
 *
 * Errors are measured on the solved form (\f$\star u\f$ when the plan uses
 * the Hodge dual), against the de Rham projection of the exact solution,
 * after the harmonic part of the solution has been set to that of the exact
 * solution. Relative errors fall back to absolute ones when the exact norm
 * vanishes.
 *
 * @param spec The problem.
 * @param level Refinement level.
 * @param comm Communicator of the mesh and solvers.
 * @param prefix Options prefix of the primal `KSP`; the mixed one uses
 *        @p prefix followed by `mixed_`.
 * @param output If given, the mesh and fields of this level are saved to it
 *        (save_level() in output.hpp).
 * @throws SpecError for eigen problems.
 */
[[nodiscard]] SourceResult solve_source(const ProblemSpec& spec, int level, MPI_Comm comm,
                                        const char* prefix = "hodge_", declib::CheckpointFile* output = nullptr);

/**
 * @brief Solve a problem that is already built, with its own source and data.
 *
 * solve_source() builds the DiscreteProblem and calls this. Tests use it to
 * change the source first, for example in the Hodge-star conjugacy check.
 *
 * @param problem The built problem.
 * @param comm Communicator of the problem's mesh.
 * @param prefix Options prefix, as for solve_source().
 * @param solution If given, receives the solved form, with the harmonic part
 *        of the exact solution.
 */
[[nodiscard]] SourceResult solve_discrete(const DiscreteProblem& problem, MPI_Comm comm, const char* prefix = "hodge_",
                                          std::optional<declib::Form>* solution = nullptr);

/**
 * @brief solve_source() at levels \f$0, \dots, \f$ `spec.levels - 1`.
 *
 * With @p output, also writes the problem description, the meshes and
 * fields of every level and the convergence data to it, in the layout of
 * output.hpp.
 */
[[nodiscard]] std::vector<SourceResult> convergence_study(const ProblemSpec& spec, MPI_Comm comm,
                                                          const char* prefix = "hodge_",
                                                          declib::CheckpointFile* output = nullptr);

/// @brief Observed rates \f$\log(e_j/e_{j+1})/\log(h_j/h_{j+1})\f$ of the error @p member (default: max norm).
[[nodiscard]] std::vector<Real> observed_rates(const std::vector<SourceResult>& results,
                                               Real SourceResult::*member = &SourceResult::error_max);

} // namespace hodge
