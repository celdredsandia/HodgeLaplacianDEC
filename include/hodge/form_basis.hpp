/**
 * @file form_basis.hpp
 * @brief The basis \f$dx^A\f$ of \f$k\f$-forms in \f$n\f$ dimensions.
 *
 * A basis element is identified by its axis set \f$A \subseteq \{0, \dots,
 * n-1\}\f$, \f$|A| = k\f$, stored as a bit mask. Components are ordered as
 * DecLib orders them: increasing axes \f$i_1 < \dots < i_k\f$ in
 * lexicographic order (in 3D: x, y, z for 1-forms and xy, xz, yz for
 * 2-forms).
 */
#pragma once

#include <string_view>
#include <vector>

namespace hodge {

/// @brief \f$\binom{n}{k}\f$.
[[nodiscard]] int binomial(int n, int k) noexcept;

/// @brief Axis masks of the basis \f$k\f$-forms in component order.
[[nodiscard]] std::vector<unsigned> basis_masks(int n, int k);

/// @brief Component index of the basis form with axis mask @p mask.
[[nodiscard]] int component_index(int n, unsigned mask);

/// @brief Number of axes in @p mask.
[[nodiscard]] int degree_of(unsigned mask) noexcept;

/// @brief True if axis @p a is in @p mask.
[[nodiscard]] constexpr bool has_axis(unsigned mask, int a) noexcept { return (mask >> a) & 1u; }

/**
 * @brief Sign of \f$dx^b \wedge dx^A\f$ relative to \f$dx^{A \cup \{b\}}\f$.
 *
 * \f$(-1)^m\f$ with \f$m\f$ the number of axes of \f$A\f$ below \f$b\f$;
 * zero if \f$b \in A\f$.
 */
[[nodiscard]] int wedge_sign(int b, unsigned mask) noexcept;

/**
 * @brief Sign \f$s_A\f$ of \f$dx^A \wedge dx^{A^c}\f$ relative to the volume form.
 *
 * The flat Hodge star is \f$\star dx^A = s_A\, dx^{A^c}\f$.
 */
[[nodiscard]] int star_sign(int n, unsigned mask) noexcept;

/// @brief Axis names "x", "y", "z".
[[nodiscard]] const char* axis_name(int a) noexcept;

/// @brief Basis element name, for example "dx^dz", or "1" for the 0-form.
[[nodiscard]] std::string_view basis_name(int n, unsigned mask);

} // namespace hodge
