/**
 * @file assembly.hpp
 * @brief The symmetric operators of the primal and mixed source problems.
 *
 * With \f$W_j\f$ the diagonal of the \f$L^2\f$ inner product on
 * \f$j\f$-forms (inner_product_weights()) and \f$D_j\f$ the coefficient
 * matrix of \f$d\f$ on \f$j\f$-forms, the codifferential is
 * \f$\delta_{j+1} = W_j^{-1} D_j^T W_{j+1}\f$ (its exact adjoint), and the
 * two formulations are
 *
 * - **primal:** \f$K = W_k \Delta_E = W_k D_{k-1} P W_{k-1}^{-1} D_{k-1}^T W_k
 *   + D_k^T W_{k+1} D_k\f$, symmetric positive semi-definite, whose null
 *   space is the discrete harmonic forms;
 * - **mixed:** unknowns \f$(\sigma, u)\f$ with \f$\sigma = \delta u\f$,
 *   \f[
 *   \begin{pmatrix} -W_{k-1} & D_{k-1}^T W_k \\ W_k D_{k-1} & D_k^T W_{k+1} D_k \end{pmatrix}
 *   \begin{pmatrix} \sigma \\ u \end{pmatrix}
 *   = \begin{pmatrix} -W_{k-1} a_\sigma \\ W_k (f - \delta a_{du} - a_\delta) \end{pmatrix},
 *   \f]
 *   symmetric indefinite. Eliminating \f$\sigma\f$ gives \f$K\f$ exactly (the
 *   essential \f$\sigma\f$-dofs, eliminated with the \f$u\f$-dofs, play the role
 *   of \f$P\f$), so in DEC the two formulations are the same discretization.
 *   The mixed one never inverts a star, which matters once stars are not
 *   diagonal.
 *
 * Both are built from DecLib operators (declib::diagonal(),
 * declib::ExteriorDerivative, declib::transpose() and the operator algebra),
 * so declib::LinearProblem and declib::LinearSolver solve them and impose
 * the essential conditions of their domain spaces, and the eigensolver
 * assembles the same operators.
 */
#pragma once

#include <declib/forms/multi_form.hpp>
#include <declib/operators/linear_operator.hpp>
#include <declib/operators/multi_operator.hpp>

#include "hodge/discrete_problem.hpp"

namespace hodge {

/**
 * @brief \f$K = W_k \Delta_E\f$ as an operator on the solved space `P.V`, whose
 *        essential conditions (carrying the exact values) a
 *        declib::LinearSolver imposes.
 *
 * PrimalOperator::DecLib is \f$W_k\f$ times declib::hodge_laplacian(); the
 * Composed operator is the product of \f$D_j\f$ and \f$W_j\f$ above. The two
 * agree to round-off (a test checks it).
 */
[[nodiscard]] declib::OpPtr primal_operator(const DiscreteProblem& P, PrimalOperator op);

/// @brief primal_operator() assembled as one `MATAIJ`, before essential conditions are imposed. Caller owns it.
[[nodiscard]] Mat assemble_primal(const DiscreteProblem& P, PrimalOperator op);

/**
 * @brief The space of the mixed unknowns \f$(\sigma, u)\f$, components named
 *        `sigma` and `u`.
 *
 * Both carry essential conditions on the essential regions: \f$u\f$ the
 * exact solution (as `P.V`), \f$\sigma\f$ the trace \f$\mathrm{tr}\,\delta u\f$
 * (homogeneous when the problem has no boundary data). Needs \f$k \ge 1\f$.
 *
 * @param P The problem.
 * @param homogeneous Give both components homogeneous conditions on the
 *        same regions instead (for the eigenproblem).
 */
[[nodiscard]] declib::MultiSpacePtr mixed_space(const DiscreteProblem& P, bool homogeneous = false);

/// @brief The mixed block operator of @p P on mixed_space(P, homogeneous) (needs \f$k \ge 1\f$).
[[nodiscard]] declib::MultiOpPtr mixed_operator(const DiscreteProblem& P, bool homogeneous = false);

/// @brief The diagonal operator \f$W\f$ on @p space with diagonal @p w (copied).
[[nodiscard]] declib::OpPtr weight_operator(const declib::SpacePtr& space, Vec w, Real scale = 1);

} // namespace hodge
