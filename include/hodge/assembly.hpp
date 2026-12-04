/**
 * @file assembly.hpp
 * @brief Symmetric matrices of the primal and mixed source problems.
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
 */
#pragma once

#include <petscmat.h>

#include "hodge/discrete_problem.hpp"

namespace hodge {

/**
 * @brief \f$K = W_k \Delta_E\f$ assembled (type `MATAIJ`), before essential conditions are imposed.
 *
 * PrimalOperator::DecLib scales the rows of declib::hodge_laplacian(); the
 * Composed operator multiplies the assembled \f$D_j\f$ and \f$W_j\f$ as above.
 * The two agree to round-off (a test checks it).
 */
[[nodiscard]] Mat assemble_primal(const DiscreteProblem& P, PrimalOperator op);

/// @brief The mixed system as one `MATAIJ` matrix, with the index sets of its two fields.
struct MixedSystem {
    Mat A = nullptr;        ///< Monolithic matrix, before essential conditions are imposed.
    IS is_sigma = nullptr;  ///< Rows of \f$\sigma\f$.
    IS is_u = nullptr;      ///< Rows of \f$u\f$.

    MixedSystem() = default;
    MixedSystem(const MixedSystem&) = delete;
    MixedSystem& operator=(const MixedSystem&) = delete;
    ~MixedSystem();
};

/**
 * @brief Assemble the mixed system of @p P (needs \f$k \ge 1\f$).
 *
 * Built as a `MATNEST` of the four blocks and converted to `MATAIJ`; the
 * index sets of the nest give the fields, for `PCFIELDSPLIT`.
 */
[[nodiscard]] std::unique_ptr<MixedSystem> assemble_mixed(const DiscreteProblem& P);

/// @brief 1 on the free dofs of the solved space of @p P, 0 on those its essential conditions constrain. Caller owns it.
[[nodiscard]] Vec free_mask(const DiscreteProblem& P);

/**
 * @brief Rows of @p S constrained by the essential conditions of @p P: the
 *        \f$u\f$-dofs and the \f$\sigma\f$-dofs on the essential regions, in
 *        the monolithic numbering, sorted. Caller owns it.
 */
[[nodiscard]] IS mixed_essential_rows(const DiscreteProblem& P, const MixedSystem& S);

} // namespace hodge
