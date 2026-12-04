/**
 * @file trig_term.hpp
 * @brief One separable trigonometric term, shared by manufactured forms and coefficients.
 */
#pragma once

#include <array>

#include "hodge/types.hpp"

namespace hodge {

/// @brief \f$a \prod_{j<n} \sin(\omega_j x_j + \varphi_j)\f$.
struct TrigTerm {
    Real amplitude = 1;               ///< \f$a\f$.
    std::array<Real, 3> omega{};      ///< Angular frequency per axis.
    std::array<Real, 3> phase{};      ///< Phase per axis.

    /// @brief Value at @p x (first @p n coordinates).
    [[nodiscard]] Real operator()(int n, const Real* x) const noexcept;
    /// @brief \f$\partial_b\f$ of this term (another TrigTerm).
    [[nodiscard]] TrigTerm derivative(int b) const noexcept;
    /// @brief \f$\sum_j \omega_j^2\f$ over the first @p n axes (\f$-\nabla^2\f$ eigenvalue).
    [[nodiscard]] Real omega2(int n) const noexcept;
};

} // namespace hodge
