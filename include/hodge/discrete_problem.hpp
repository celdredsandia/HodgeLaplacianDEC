/**
 * @file discrete_problem.hpp
 * @brief The discrete source problem: spaces, boundary data, harmonic forms.
 *
 * DiscreteProblem collects what both formulations need at one refinement
 * level: the solved space with its boundary conditions, the de Rham
 * projection of the source and of the exact solution, and a basis of the
 * discrete harmonic forms.
 *
 * An essential face carries two traces, \f$\mathrm{tr}\,u\f$ and
 * \f$\mathrm{tr}\,\delta_w u\f$; a natural face carries
 * \f$\mathrm{tr}\star_w u\f$ and \f$\mathrm{tr}\star_w du\f$. All of them
 * are declared on the solved space `V`, from the exact solution, one way per
 * mechanism of the BCPlan:
 *
 * - **Essential dofs:** declib::EssentialCondition with the value
 *   \f$\mathrm{tr}\,u\f$ and the codifferential value
 *   \f$\mathrm{tr}\,\delta_w u\f$.
 * - **Dual boundary cells:** a dual-hosted form takes its traces as data on
 *   its extended dual boundary cells: declib::NaturalCondition with the
 *   value \f$\mathrm{tr}\,u\f$ and the codifferential value
 *   \f$\mathrm{tr}\,\delta_w u\f$.
 * - **Implicit natural:** for a primal-hosted form,
 *   declib::NaturalCondition with \f$\mathrm{tr}\star_w u\f$ and
 *   \f$\mathrm{tr}\star_w du\f$, the data of the intermediate forms that
 *   \f$\delta_w = \pm\star d \star\f$ reads.
 *
 * declib::hodge_laplacian() of an expression on `V` reads them as the
 * constant part of an affine operator, which declib::LinearProblem moves to
 * the right-hand side, and declib::LinearSolver writes the declared
 * \f$\mathrm{tr}\,u\f$ into the solution. The space `V_sigma` of
 * \f$\sigma = \delta_w u\f$ carries \f$\mathrm{tr}\,\delta_w u\f$ the same way
 * for the mixed formulation.
 */
#pragma once

#include <memory>
#include <optional>
#include <vector>

#include <mpi.h>
#include <petscvec.h>

#include <declib/forms/form.hpp>
#include <declib/forms/form_space.hpp>
#include <declib/manifold/discrete_manifold.hpp>
#include <declib/operators/derived.hpp>

#include "hodge/bc_translator.hpp"
#include "hodge/coefficient.hpp"
#include "hodge/manufactured.hpp"
#include "hodge/mesh_factory.hpp"
#include "hodge/problem_spec.hpp"

namespace hodge {

/**
 * @brief The diagonal of the \f$L^2\f$ inner product on @p space as a vector.
 *
 * \f$(\alpha, \beta) = \sum_i w_i \alpha_i \beta_i\f$ with
 * \f$w_i = s_i M_{ii}\f$, the pairing signs times the diagonal Hodge star.
 * All entries are positive. The caller owns the result.
 */
[[nodiscard]] Vec inner_product_weights(const declib::FormSpace& space);

/**
 * @brief The diagonal of the weighted inner product \f$(\alpha, \beta)_w = \int w\, \alpha \wedge \star\beta\f$ on @p space.
 *
 * As inner_product_weights(const declib::FormSpace&), with the material star
 * \f$\star_w\f$ of @p material (the plain star when null). The caller owns the result.
 */
[[nodiscard]] Vec inner_product_weights(const declib::FormSpace& space, declib::MaterialPtr material);

/// @brief \f$\sum_i w_i a_i b_i\f$ for forms of a space with weights @p w.
[[nodiscard]] Real weighted_dot(Vec w, const declib::Form& a, const declib::Form& b);

/**
 * @brief The degrees \f$k\f$ with harmonic forms and their bases, for a box with per-axis conditions.
 *
 * On a box each axis contributes a factor to the Poincaré polynomial:
 * periodic \f$1 + t\f$, natural on both faces \f$1\f$, essential on both
 * faces \f$t\f$, mixed \f$0\f$. The harmonic \f$k\f$-forms are the constant
 * forms \f$dx^A\f$ with \f$|A| = k\f$ whose axes include every
 * essential-essential axis and no natural-natural axis (and no mixed axis
 * exists).
 *
 * @param boundary Per-axis conditions on the form.
 * @param k Degree.
 * @return Bit masks \f$A\f$ of the harmonic basis forms.
 */
[[nodiscard]] std::vector<unsigned> harmonic_masks(const std::vector<AxisBC>& boundary, int k);

/// @brief Everything both formulations need at one level.
struct DiscreteProblem {
    ProblemSpec spec;                               ///< The problem.
    int level = 0;                                  ///< Refinement level.
    Real h = 0;                                     ///< Mesh size.
    BCPlan plan;                                    ///< How the conditions are imposed.
    std::shared_ptr<const declib::DiscreteManifold> manifold; ///< The mesh.
    ManufacturedForm exact{1, 0};                   ///< Exact solved form (\f$u\f$, or \f$\star u\f$ under the Hodge dual).
    std::shared_ptr<const Weights> weights;         ///< Coefficient weights \f$w_j\f$ of the solved form (inactive without coefficients).
    declib::MaterialSet materials;                  ///< DecLib materials of the weights on this mesh (empty without coefficients).
    std::vector<AxisBC> solve_boundary;             ///< Per-axis conditions on the solved form.
    declib::SpacePtr V;                             ///< Solved space, with essential and natural conditions carrying the traces of the exact solution.
    declib::SpacePtr V0;                            ///< Solved space without conditions.
    declib::SpacePtr V_low;                         ///< Degree \f$k-1\f$, same orientation (null for \f$k = 0\f$).
    declib::SpacePtr V_sigma;                       ///< V_low with the conditions of \f$\sigma = \delta_w u\f$ (\f$\mathrm{tr}\,\delta_w u\f$); null for \f$k = 0\f$.
    declib::SpacePtr V_high;                        ///< Degree \f$k+1\f$, same orientation (null for \f$k = n\f$).
    Vec w = nullptr;                                ///< inner_product_weights() of V.
    Vec w_low = nullptr;                            ///< inner_product_weights() of V_low.
    Vec w_high = nullptr;                           ///< inner_product_weights() of V_high.
    Vec p_low = nullptr;                            ///< On V_low: 0 on dofs in essential regions, 1 elsewhere.
    std::optional<declib::Form> source;             ///< De Rham projection of \f$f = \Delta u\f$.
    std::optional<declib::Form> solution;           ///< De Rham projection of the exact solved form.
    std::vector<declib::Form> harmonic;             ///< Discrete harmonic forms, orthonormal in the (weighted) inner product.

    /// @brief The exact solved form with the weights: \f$\delta_w\f$, \f$L_w\f$ and the natural data.
    [[nodiscard]] WeightedExact weighted_exact() const { return WeightedExact(exact, weights); }

    /**
     * @brief Build the problem of @p spec at @p level.
     * @param spec The problem.
     * @param level Refinement level.
     * @param comm Communicator of the mesh.
     * @param exact_u The exact solution \f$u\f$; ManufacturedForm::exact_solution() when not given.
     */
    static std::unique_ptr<DiscreteProblem> build(const ProblemSpec& spec, int level, MPI_Comm comm,
                                                  const std::optional<ManufacturedForm>& exact_u = std::nullopt);

    /**
     * @brief Build the problem of @p spec at @p level on the meshes of @p mesh.
     *
     * The same as the other overload, which uses make_mesh_factory(). The
     * problem touches the mesh only through the MeshFactory interface, so any
     * backend's factory can be passed (tests pass a mock).
     *
     * @param spec The problem.
     * @param level Refinement level.
     * @param comm Communicator of the mesh.
     * @param mesh Builds the manifold and names the boundary parts.
     * @param exact_u The exact solution \f$u\f$; ManufacturedForm::exact_solution() when not given.
     */
    static std::unique_ptr<DiscreteProblem> build(const ProblemSpec& spec, int level, MPI_Comm comm,
                                                  const MeshFactory& mesh,
                                                  const std::optional<ManufacturedForm>& exact_u = std::nullopt);

    DiscreteProblem() = default;
    DiscreteProblem(const DiscreteProblem&) = delete;
    DiscreteProblem& operator=(const DiscreteProblem&) = delete;
    ~DiscreteProblem();

    /// @brief True if some face carries essential dofs.
    [[nodiscard]] bool has_essential_dofs() const;

    /// @brief Remove the harmonic part of @p x and put in that of the exact solution.
    void fix_harmonic_part(declib::Form& x) const;

    /// @brief \f$P\,\delta_w x + g_\sigma\f$ with the natural data of `V`, the discrete \f$\delta u\f$ of a solution @p x (needs \f$k \ge 1\f$).
    [[nodiscard]] declib::Form codifferential_of(const declib::Form& x) const;

    /// @brief \f$dx\f$ with the declared \f$\mathrm{tr}\,u\f$ of a dual-hosted form, the discrete \f$du\f$ of a solution @p x (needs \f$k < n\f$).
    [[nodiscard]] declib::Form derivative_of(const declib::Form& x) const;

};

} // namespace hodge
