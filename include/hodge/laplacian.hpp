/**
 * @file laplacian.hpp
 * @brief The discrete Hodge Laplacian with boundary conditions.
 *
 * declib::hodge_laplacian() builds \f$d\delta + \delta d\f$ with
 * \f$\delta = \pm\star^{-1} d \star\f$, where the dual-complex \f$d\f$ reads
 * the extended dual boundary cells (zero by default). For a primal-hosted
 * form that is the natural problem. For essential conditions on a
 * primal-hosted \f$k\f$-form with \f$k \ge 1\f$ it is not enough to
 * constrain the boundary dofs of \f$u\f$: the zero dual boundary data would
 * still impose \f$\mathrm{tr}\star u = 0\f$ through \f$\delta u\f$, instead of
 * \f$\mathrm{tr}\,\delta u = 0\f$. The Laplacian of the relative cochain
 * complex \f$C^\bullet(M, \Gamma_E)\f$ instead constrains
 * \f$\sigma = \delta u\f$ on the essential faces too:
 *
 * \f[ \Delta_E = d_{k-1} P_{k-1} \delta_k + \delta_{k+1} d_k, \f]
 *
 * where \f$P_{k-1}\f$ zeroes the boundary dofs of \f$(k-1)\f$-forms on the
 * essential faces, and the boundary dofs of \f$u\f$ are eliminated by
 * declib::apply_essential(). This is the eliminated form of the mixed
 * problem with \f$\sigma \in C^{k-1}(M, \Gamma_E)\f$.
 */
#pragma once

#include <vector>

#include <declib/forms/form_space.hpp>
#include <declib/operators/linear_operator.hpp>

#include "hodge/bc_translator.hpp"

namespace hodge {

/**
 * @brief The projection that zeroes the dofs of @p space on @p regions.
 *
 * Diagonal, with entries 1 (free) and 0 (constrained). @p space must be
 * hosted on the primal complex.
 */
class BoundaryProjection final : public declib::LinearOperator {
public:
    /// @brief Build the projection; regions are typically the essential faces.
    [[nodiscard]] static std::shared_ptr<const BoundaryProjection>
    create(declib::SpacePtr space, const std::vector<declib::BoundaryRegion>& regions);

    ~BoundaryProjection() override;
    [[nodiscard]] const declib::SpacePtr& domain() const noexcept override { return space_; }
    [[nodiscard]] const declib::SpacePtr& range() const noexcept override { return space_; }
    void apply(const declib::Form& x, declib::Form& y) const override;
    void apply_transpose(const declib::Form& y, declib::Form& x) const override { apply(y, x); }
    [[nodiscard]] Mat assemble(MatType type = MATAIJKOKKOS) const override;
    [[nodiscard]] bool is_diagonal() const noexcept override { return true; }
    [[nodiscard]] std::string name() const override { return "boundary_projection"; }

private:
    BoundaryProjection(declib::SpacePtr space, const std::vector<declib::BoundaryRegion>& regions);
    declib::SpacePtr space_;
    Vec mask_ = nullptr; // 1 on free dofs, 0 on constrained ones
};

/**
 * @brief The Hodge Laplacian on the solved space of @p plan.
 *
 * declib::hodge_laplacian() when no face carries essential dofs, otherwise
 * the relative Laplacian \f$\Delta_E\f$ above. The domain is
 * `plan.solve_space(M)` (with its essential conditions), so
 * declib::apply_essential() finishes the job on the assembled matrix.
 */
[[nodiscard]] declib::OpPtr hodge_operator(const BCPlan& plan, const declib::DiscreteManifold& M);

} // namespace hodge
