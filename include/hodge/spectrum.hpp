/**
 * @file spectrum.hpp
 * @brief Exact spectra and eigenforms of the Hodge Laplacian on boxes.
 *
 * On a box \f$\prod_a [0, L_a]\f$ with per-axis conditions, the Hodge
 * Laplacian acts on each component \f$u_A\f$ of a \f$k\f$-form as
 * \f$-\nabla^2\f$, and the conditions decouple too: on a face normal to axis
 * \f$a\f$, an essential condition (\f$\mathrm{tr}\,u = 0\f$,
 * \f$\mathrm{tr}\,\delta u = 0\f$) makes \f$u_A\f$ vanish when
 * \f$a \notin A\f$ and its normal derivative vanish when \f$a \in A\f$; a
 * natural condition does the opposite. Each component is therefore a
 * product of 1D eigenfunctions,
 *
 * - vanishing at both ends: \f$\sin(m\pi x/L)\f$, \f$m \ge 1\f$;
 * - flat at both ends: \f$\cos(m\pi x/L)\f$, \f$m \ge 0\f$;
 * - one of each: \f$\sin((m+\frac12)\pi x/L)\f$ or \f$\cos((m+\frac12)\pi x/L)\f$, \f$m \ge 0\f$;
 * - periodic: \f$1\f$, and \f$\cos(2m\pi x/L)\f$, \f$\sin(2m\pi x/L)\f$, \f$m \ge 1\f$;
 *
 * with eigenvalue \f$\sum_a \omega_a^2\f$. The zero modes are the constant
 * forms of harmonic_masks(), one per Betti number.
 */
#pragma once

#include <vector>

#include "hodge/bc_translator.hpp"
#include "hodge/manufactured.hpp"

namespace hodge {

/// @brief One exact eigenform: \f$\Delta u = \lambda u\f$ with the conditions of the box.
struct ExactMode {
    Real lambda = 0;            ///< Eigenvalue.
    ManufacturedForm form{1, 0}; ///< Eigenform (one component, one separable term).
};

/**
 * @brief The lowest exact eigenpairs of \f$k\f$-forms on a box, sorted by eigenvalue.
 *
 * Returns at least @p count modes: the lowest @p count, followed by the
 * rest of the last eigenspace, so that no eigenspace is cut.
 *
 * @param lengths Box extent per axis (origin at 0).
 * @param boundary Per-axis conditions on the form.
 * @param degree \f$k\f$.
 * @param count Number of modes wanted.
 */
[[nodiscard]] std::vector<ExactMode> exact_modes(const std::vector<Real>& lengths, const std::vector<AxisBC>& boundary,
                                                 int degree, int count);

/**
 * @brief The lowest exact eigenpairs of the weighted Laplacian with constant scalar weights.
 *
 * With constant weights \f$L_w = \frac{w_{k+1}}{w_k}\delta d + \frac{w_k}{w_{k-1}} d\delta\f$,
 * so each eigenspace of \f$\Delta\f$ at \f$\lambda > 0\f$ splits into its
 * exact part (\f$d\delta f/\lambda\f$ of its eigenforms \f$f\f$), with
 * eigenvalue \f$\lambda w_k/w_{k-1}\f$, and its coexact part
 * (\f$\delta d f/\lambda\f$), with eigenvalue \f$\lambda w_{k+1}/w_k\f$.
 * Zero modes stay. Independent forms of each part are picked by sampling
 * them at random points. As exact_modes(), whole eigenspaces.
 *
 * @param lengths Box extent per axis.
 * @param boundary Per-axis conditions on the form.
 * @param degree \f$k\f$.
 * @param count Number of modes wanted.
 * @param w_lower \f$w_{k-1}\f$ (ignored for \f$k = 0\f$).
 * @param w_mass \f$w_k\f$.
 * @param w_upper \f$w_{k+1}\f$ (ignored for \f$k = n\f$).
 */
[[nodiscard]] std::vector<ExactMode> weighted_exact_modes(const std::vector<Real>& lengths,
                                                          const std::vector<AxisBC>& boundary, int degree, int count,
                                                          Real w_lower, Real w_mass, Real w_upper);

/// @brief Index ranges [first, last) of the eigenspaces of @p modes (equal eigenvalues, relative tolerance 1e-10).
[[nodiscard]] std::vector<std::pair<int, int>> eigenspaces(const std::vector<Real>& lambdas);

} // namespace hodge
