/**
 * @file bc_translator.hpp
 * @brief Turning boundary conditions into DecLib mechanisms.
 *
 * DecLib offers three mechanisms on structured grids:
 *
 * - **Essential dofs:** forms hosted on the primal complex have values on
 *   boundary cells; FormSpace::with_essential() constrains them and
 *   apply_essential() eliminates them from an assembled system.
 * - **Extended dual cells:** forms hosted on the dual complex have no
 *   boundary dofs; the extended dual complex carries their boundary values
 *   (Form::set_boundary_values(), homogeneous by default), which is their
 *   tangential trace.
 * - **Periodic axes.**
 *
 * Which continuous condition each mechanism imposes depends on where the
 * form is hosted:
 *
 * | Host | Essential (\f$\mathrm{tr}\,u\f$, \f$\mathrm{tr}\,\delta u\f$) | Natural (\f$\mathrm{tr}\star u\f$, \f$\mathrm{tr}\star du\f$) |
 * |---|---|---|
 * | primal | essential dofs | implicit: the dual boundary cells of \f$\star u\f$ and \f$\star du\f$ hold zero |
 * | dual | extended dual cells of \f$u\f$ and \f$\delta u\f$ | none directly: solve for \f$\star u\f$ instead |
 *
 * For the last cell the translator uses the Hodge dual: \f$v = \star u\f$ is
 * a form of degree \f$n-k\f$ and opposite orientation, hosted on the primal
 * complex, \f$\Delta \star = \star \Delta\f$, and \f$\star\f$ swaps essential and
 * natural conditions. So a problem for a dual-hosted form with any natural
 * face is solved for \f$v\f$ with every face's kind swapped, and
 * \f$u = \star^{-1} v\f$.
 */
#pragma once

#include <optional>
#include <string>
#include <vector>

#include <declib/forms/boundary_condition.hpp>
#include <declib/forms/form_space.hpp>
#include <declib/forms/form_type.hpp>
#include <declib/manifold/discrete_manifold.hpp>

#include "hodge/mesh_factory.hpp"
#include "hodge/problem_spec.hpp"

namespace hodge {

/// @brief How one face's condition is realized in DecLib.
enum class Mechanism {
    Periodic,          ///< Periodic axis.
    EssentialDofs,     ///< Constrained boundary dofs (with_essential + apply_essential).
    ImplicitNatural,   ///< Unconstrained primal-hosted form; zero data on the dual boundary cells of its star.
    DualBoundaryCells  ///< Values on the extended dual boundary cells (set_boundary_values).
};

/// @brief Short name, for tables and logs.
[[nodiscard]] std::string to_string(Mechanism m);

/// @brief One-sentence explanation of @p m, for documentation.
[[nodiscard]] std::string explain(Mechanism m);

/**
 * @brief The mechanism that imposes @p kind directly on a form hosted on @p host.
 * @return The mechanism, or nothing when DecLib has none (natural conditions
 *         on dual-hosted forms), in which case the Hodge dual is solved.
 */
[[nodiscard]] std::optional<Mechanism> direct_mechanism(Complex host, BCKind kind) noexcept;

/// @brief The plan for one boundary part.
struct FacePlan {
    std::string name;              ///< Boundary part name, for example `x-low`.
    int axis = -1;                 ///< Normal axis on structured boxes.
    declib::BoundaryRegion region; ///< Where the part is.
    BCKind requested;              ///< Condition on \f$u\f$ from the spec.
    BCKind imposed;                ///< Condition on the solved form (swapped when solving for \f$\star u\f$).
    Mechanism mechanism;           ///< How it is imposed on the solved form.
};

/// @brief How a problem's boundary conditions are imposed.
struct BCPlan {
    int dimension = 0;                      ///< \f$n\f$.
    declib::FormType requested_type;        ///< Type of \f$u\f$.
    declib::FormType solve_type;            ///< Type of the solved form: \f$u\f$, or \f$\star u\f$ when hodge_dual.
    Complex requested_host = Complex::Primal; ///< Complex hosting \f$u\f$.
    Complex host = Complex::Primal;         ///< Complex hosting the solved form.
    bool hodge_dual = false;                ///< True if the problem is solved for \f$\star u\f$.
    std::vector<FacePlan> faces;            ///< One entry per non-periodic boundary part.

    /// @brief Homogeneous essential conditions for the solved form's space.
    [[nodiscard]] std::vector<declib::EssentialCondition> essential_conditions() const;

    /// @brief The space of the solved form on @p M, with its essential conditions.
    [[nodiscard]] declib::SpacePtr solve_space(const declib::DiscreteManifold& M) const;

    /// @brief The space of \f$u\f$ on @p M (no conditions).
    [[nodiscard]] declib::SpacePtr requested_space(const declib::DiscreteManifold& M) const;

    /// @brief Multi-line human-readable description.
    [[nodiscard]] std::string describe() const;
};

/**
 * @brief Decide how the conditions of @p spec are imposed.
 *
 * Only the form type, the grid mapping and the boundary kinds matter; the
 * plan does not depend on the refinement level.
 */
[[nodiscard]] BCPlan plan_boundary_conditions(const ProblemSpec& spec, const MeshFactory& mesh);

/**
 * @brief The full mapping table as Markdown, for the documentation.
 *
 * Rows: dimension, degree, orientation, grid mapping. Columns: the host
 * complex, and the mechanism for essential and natural conditions.
 */
[[nodiscard]] std::string bc_table_markdown();

} // namespace hodge
