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
 *   = \begin{pmatrix} 0 \\ W_k f \end{pmatrix} + \text{boundary data},
 *   \f]
 *   symmetric indefinite. Eliminating \f$\sigma\f$ gives \f$K\f$ exactly (the
 *   essential \f$\sigma\f$-dofs, eliminated with the \f$u\f$-dofs, play the role
 *   of \f$P\f$), so in DEC the two formulations are the same discretization.
 *   The mixed one never inverts a star, which matters once stars are not
 *   diagonal.
 *
 * Both are built from DecLib operators (declib::diagonal(),
 * declib::ExteriorDerivative, declib::transpose() and the operator algebra),
 * and the eigensolver assembles them. The source problem solves their
 * affine versions (primal_affine_operator(), mixed_affine_operator()),
 * built from declib::hodge_laplacian() and declib::hodge_laplacian_terms()
 * of an expression: the boundary data declared on the spaces enter as
 * their constant part, which declib::LinearProblem moves to the right-hand
 * side, and declib::LinearSolver imposes the essential conditions and
 * writes the declared data of dual-hosted forms.
 */
#pragma once

#include <declib/forms/multi_form.hpp>
#include <declib/operators/composed.hpp>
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
 * @brief \f$u \mapsto W_k L_w u\f$ with the boundary data of the conditions of
 *        `P.V`: an affine declib::ComposedOperator whose linear part is
 *        primal_operator(), for declib::LinearProblem.
 *
 * PrimalOperator::DecLib is \f$W_k\f$ times declib::hodge_laplacian() of
 * the argument, which reads \f$\mathrm{tr}\,\delta_w u\f$,
 * \f$\mathrm{tr}\star_w u\f$ and \f$\mathrm{tr}\star_w du\f$ from the
 * conditions; PrimalOperator::Composed is the hand-built \f$K\f$ plus the
 * same constant part.
 */
[[nodiscard]] declib::ComposedPtr primal_affine_operator(const DiscreteProblem& P, PrimalOperator op);

/**
 * @brief The space of the mixed unknowns \f$(\sigma, u)\f$, components named
 *        `sigma` and `u`.
 *
 * `P.V_sigma` and `P.V`, with the conditions that carry the traces of the
 * exact solution (\f$\sigma\f$ carries \f$\mathrm{tr}\,\delta_w u\f$).
 * Needs \f$k \ge 1\f$.
 *
 * @param P The problem.
 * @param homogeneous Give both components homogeneous conditions on the
 *        same regions instead (for the eigenproblem).
 */
[[nodiscard]] declib::MultiSpacePtr mixed_space(const DiscreteProblem& P, bool homogeneous = false);

/// @brief The mixed block operator of @p P on mixed_space(P, homogeneous) (needs \f$k \ge 1\f$).
[[nodiscard]] declib::MultiOpPtr mixed_operator(const DiscreteProblem& P, bool homogeneous = false);

/**
 * @brief The mixed operator with the boundary data of the conditions: an
 *        affine declib::ComposedOperator on mixed_space(P), with outputs
 *        \f$-W_{k-1}\sigma + W_{k-1}\delta_w u\f$ and
 *        \f$W_k d\sigma + W_k \delta_w du\f$.
 *
 * The codifferentials come from declib::hodge_laplacian_terms(), so they
 * read \f$\mathrm{tr}\star_w u\f$ and \f$\mathrm{tr}\star_w du\f$; the
 * solver imposes \f$\mathrm{tr}\,u\f$ and \f$\mathrm{tr}\,\delta_w u\f$
 * from the conditions of the two components. Its linear part is
 * mixed_operator(P). Needs \f$k \ge 1\f$.
 */
[[nodiscard]] declib::ComposedPtr mixed_affine_operator(const DiscreteProblem& P);

/// @brief The diagonal operator \f$W\f$ on @p space with diagonal @p w (copied).
[[nodiscard]] declib::OpPtr weight_operator(const declib::SpacePtr& space, Vec w, Real scale = 1);

} // namespace hodge
