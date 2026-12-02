/**
 * @file types.hpp
 * @brief Enumerations and errors shared by every HodgeLaplacianDEC component.
 */
#pragma once

#include <stdexcept>
#include <string>
#include <string_view>

#include <declib/core/types.hpp>
#include <declib/mapping/grid_mapping.hpp>

namespace hodge {

using declib::Real;
using declib::Scalar;
using declib::Orientation;
using declib::Complex;
using declib::GridMapping;

/// @brief Error in a problem specification (bad option, inconsistent fields).
class SpecError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// @brief A requested combination that the discretization cannot express yet.
class UnsupportedError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/**
 * @brief Kind of boundary condition on one face of the domain.
 *
 * For a \f$k\f$-form \f$u\f$ the Hodge Laplacian takes two conditions per
 * face:
 * - Essential: \f$\mathrm{tr}\,u = g\f$ and \f$\mathrm{tr}\,\delta u = 0\f$
 *   (harmonic forms are the relative cohomology \f$H^k(M, \partial M)\f$);
 * - Natural: \f$\mathrm{tr} \star u = g\f$ and
 *   \f$\mathrm{tr} \star d u = 0\f$ (absolute cohomology \f$H^k(M)\f$);
 * - Periodic: the axis is identified, no condition.
 */
enum class BCKind {
    Periodic,  ///< Periodic axis (both faces).
    Essential, ///< Tangential trace prescribed.
    Natural    ///< Normal trace (trace of the Hodge dual) prescribed.
};

/// @brief Essential and natural swap under the Hodge star; periodic stays.
constexpr BCKind hodge_dual(BCKind k) noexcept
{
    switch (k) {
    case BCKind::Essential: return BCKind::Natural;
    case BCKind::Natural: return BCKind::Essential;
    default: return k;
    }
}

/// @brief Which problem is solved.
enum class ProblemKind {
    Source, ///< \f$\Delta u = f\f$.
    Eigen   ///< \f$\Delta u = \lambda u\f$.
};

/// @brief How the Hodge Laplacian is assembled.
enum class Formulation {
    Primal, ///< Eliminated: \f$d\delta + \delta d\f$ with \f$\delta\f$ through \f$\star^{-1}\f$.
    Mixed   ///< Saddle point in \f$(\sigma, u)\f$ with \f$\sigma = \delta u\f$; never inverts a star.
};

/// @brief Lower-case name, for options, configs and output.
[[nodiscard]] std::string to_string(BCKind k);
/// @copydoc to_string(BCKind)
[[nodiscard]] std::string to_string(ProblemKind k);
/// @copydoc to_string(BCKind)
[[nodiscard]] std::string to_string(Formulation f);
/// @copydoc to_string(BCKind)
[[nodiscard]] std::string to_string(Orientation o);
/// @brief `straight_on_primal` or `twisted_on_primal`.
[[nodiscard]] std::string to_string(const GridMapping& m);
/// @brief `primal` or `dual`.
[[nodiscard]] std::string to_string(Complex c);

/// @brief Parse the names produced by to_string(); throws SpecError otherwise.
[[nodiscard]] BCKind parse_bc_kind(std::string_view s);
/// @copydoc parse_bc_kind
[[nodiscard]] ProblemKind parse_problem_kind(std::string_view s);
/// @copydoc parse_bc_kind
[[nodiscard]] Formulation parse_formulation(std::string_view s);
/// @copydoc parse_bc_kind
[[nodiscard]] Orientation parse_orientation(std::string_view s);
/// @copydoc parse_bc_kind
[[nodiscard]] GridMapping parse_grid_mapping(std::string_view s);

} // namespace hodge
