/**
 * @file eigen_solver.hpp
 * @brief The Hodge eigenvalue problem \f$\Delta u = \lambda u\f$ with SLEPc.
 *
 * Both formulations are symmetric problems:
 *
 * - **primal:** \f$K x = \lambda W_k x\f$ with \f$K = W_k \Delta_E\f$
 *   (assemble_primal()) and \f$W_k\f$ diagonal positive, restricted to the
 *   free dofs (`EPS_GHEP`). Restricting, rather than zeroing constrained rows
 *   with a unit diagonal, adds no spurious eigenvalues.
 * - **mixed:** \f$A z = \lambda B z\f$ with \f$A\f$ the mixed matrix
 *   (mixed_operator() assembled as one matrix) and \f$B = \mathrm{diag}(0, W_k)\f$, restricted to the
 *   free \f$\sigma\f$- and \f$u\f$-dofs. \f$B\f$ is singular, so the pencil is
 *   shift-inverted by hand on the \f$u\f$-dofs, where \f$B\f$ is definite:
 *   SLEPc gets the symmetric operator
 *   \f$y \mapsto W_k^{1/2} [(A + B)^{-1} (0, W_k^{1/2} y)]_u\f$ (`EPS_HEP`,
 *   largest eigenvalues \f$1/(\lambda + 1)\f$), and the infinite eigenvalues
 *   never appear. The inner solve is a declib::LinearSolver on the
 *   declib::LinearProblem \f$A + B\f$ (homogeneous essential conditions,
 *   eliminated), assembled as one `MATAIJ` and factored once.
 *
 * Both are shift-and-invert about \f$-1\f$ (`STSINVERT` for primal), below
 * the spectrum (which is non-negative), so \f$A + B\f$ is nonsingular even
 * with harmonic forms and the eigenvalues come out in increasing order, zero
 * modes first. \f$A + B\f$ is symmetric quasi-definite, so its factorization
 * defaults to \f$LDL^T\f$ by MUMPS with a tiny pivoting threshold when PETSc
 * has it (LU otherwise). Options take the prefix `hodge_eigen_`, and the
 * factorization's (for both formulations) `hodge_eigen_st_`, for example
 * `-hodge_eigen_eps_tol 1e-12` or `-hodge_eigen_st_pc_factor_mat_solver_type superlu_dist`.
 *
 * Krylov-Schur can miss copies of repeated eigenvalues, so it is asked for
 * about twice as many pairs as wanted; a second solve, with the eigenvectors
 * found below a cutoff above the wanted eigenvalues deflated, checks that
 * none were missed, and the solve is repeated with more pairs if any were.
 *
 * The computed eigenpairs are checked against exact_modes(): eigenvalue
 * errors, and for each exact eigenspace the angles between it (de Rham
 * projection) and the computed one.
 */
#pragma once

#include <optional>
#include <vector>

#include <mpi.h>

#include <declib/forms/form.hpp>
#include <declib/io/checkpoint.hpp>

#include "hodge/mesh_factory.hpp"
#include "hodge/problem_spec.hpp"

namespace hodge {

/// @brief Outcome of one eigensolve at one refinement level.
struct EigenResult {
    int level = 0;                    ///< Refinement level.
    Real h = 0;                       ///< Mesh size.
    PetscInt dofs = 0;                ///< Size of the eigenproblem (free dofs).
    int harmonic = 0;                 ///< Expected zero modes (Betti number).
    int zero_modes = 0;               ///< Computed eigenvalues at zero (relative to the largest wanted, 1e-8).
    int converged = 0;                ///< Converged eigenpairs.
    PetscInt iterations = 0;          ///< Eigensolver iterations (restarts), over all attempts.
    std::vector<Real> exact;          ///< Exact eigenvalues, increasing, whole eigenspaces.
    std::vector<Real> computed;       ///< Computed eigenvalues, increasing, as many as exact (NaN if not converged).
    std::vector<Real> subspace_error; ///< Per mode, for its eigenspace: \f$\lVert\sin\Theta\rVert_F\f$ between the exact and computed eigenspaces (W inner product).
    std::vector<Real> vector_error;   ///< Per mode, for its eigenspace: largest relative max-norm error of an exact eigenform's projection on the computed eigenspace.

    /// @brief Relative error of eigenvalue @p i (absolute for a zero eigenvalue).
    [[nodiscard]] Real eigenvalue_error(std::size_t i) const;
};

/**
 * @brief Solve the eigenproblem of @p spec at @p level and compare with the exact spectrum.
 *
 * The lowest `spec.eigen_count` modes are computed (more if the last
 * eigenspace is larger). Boundary data are always homogeneous.
 *
 * @param spec The problem (its `problem` field is not checked).
 * @param level Refinement level.
 * @param comm Communicator of the mesh and solvers.
 * @param prefix Options prefix of the SLEPc `EPS`.
 * @param output If given, the mesh of this level (`level_<j>`) and the
 *        computed eigenforms (`mode_<j>_<i>`, W-normalized, with cell-centre
 *        proxies for \f$0 < k < n\f$) are saved to it.
 * @param vectors If given, receives the computed eigenforms on the solved space.
 * @param mesh Mesh factory to build the problem with; make_mesh_factory() when null.
 * @throws UnsupportedError if HodgeLaplacianDEC was built without SLEPc.
 */
[[nodiscard]] EigenResult solve_eigen(const ProblemSpec& spec, int level, MPI_Comm comm,
                                      const char* prefix = "hodge_eigen_", declib::CheckpointFile* output = nullptr,
                                      std::vector<declib::Form>* vectors = nullptr, const MeshFactory* mesh = nullptr);

/**
 * @brief Self-convergence references for levels without exact ones.
 *
 * Variable weights have no exact spectrum: solve_eigen() leaves
 * EigenResult::exact NaN. This sets the reference of level \f$j\f$ to the
 * computed eigenvalues of level \f$j+1\f$; the finest level keeps NaN.
 * The rates of \f$|\lambda_j - \lambda_{j+1}|\f$ are those of the error for
 * refinement factor 2 and order 2. eigen_study() calls it.
 */
void use_self_convergence(std::vector<EigenResult>& results);

/// @brief True if @p r has exact references (not all NaN).
[[nodiscard]] bool has_references(const EigenResult& r);

/**
 * @brief solve_eigen() at levels \f$0, \dots, \f$ `spec.levels - 1`.
 *
 * With @p output, also writes the problem description and the spectra
 * (write_spectrum() in output.hpp).
 */
[[nodiscard]] std::vector<EigenResult> eigen_study(const ProblemSpec& spec, MPI_Comm comm,
                                                   const char* prefix = "hodge_eigen_",
                                                   declib::CheckpointFile* output = nullptr);

/// @brief Observed rate of the error of mode @p i between consecutive levels (eigenvalue error by default).
[[nodiscard]] std::vector<Real> eigen_rates(const std::vector<EigenResult>& results, std::size_t i,
                                            std::vector<Real> EigenResult::*member = nullptr);

} // namespace hodge
