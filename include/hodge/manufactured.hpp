/**
 * @file manufactured.hpp
 * @brief Manufactured smooth forms with exact \f$d\f$, \f$\delta\f$, \f$\star\f$ and \f$\Delta\f$.
 *
 * A ManufacturedForm is a \f$k\f$-form on \f$\mathbb{R}^n\f$ whose
 * components (in the basis \f$dx^A\f$, see form_basis.hpp) are sums of
 * separable trigonometric terms
 * \f$a \prod_{j<n} \sin(\omega_j x_j + \varphi_j)\f$. That class is closed
 * under partial derivatives, so \f$d\f$, \f$\delta\f$, \f$\star\f$ and
 * \f$\Delta = d\delta + \delta d\f$ are computed exactly, term by term.
 *
 * Conventions (flat metric): \f$d(u_A dx^A) = \sum_b \partial_b u_A\, dx^b
 * \wedge dx^A\f$, \f$\delta(u_A dx^A) = -\sum_{b \in A} \partial_b u_A\,
 * i_{e_b} dx^A\f$, \f$\star dx^A = s_A dx^{A^c}\f$; then \f$\Delta =
 * -\nabla^2\f$ componentwise, a positive operator, matching DecLib's
 * declib::hodge_laplacian(). Twisted forms use the same components through
 * the standard orientation of \f$\mathbb{R}^n\f$.
 */
#pragma once

#include <array>
#include <initializer_list>
#include <vector>

#include <declib/geometry/geometry.hpp>

#include "hodge/problem_spec.hpp"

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

/// @brief A smooth \f$k\f$-form in \f$n\f$ dimensions, as sums of TrigTerm per component.
class ManufacturedForm {
public:
    /// @brief The zero \f$k\f$-form.
    ManufacturedForm(int n, int k);

    /**
     * @brief A form satisfying the homogeneous boundary conditions of @p spec.
     *
     * For component \f$dx^A\f$ and axis \f$j\f$ the factor in \f$x_j\f$ is
     * chosen from the axis' face kinds, flipped (essential \f$\leftrightarrow\f$
     * natural) when \f$j \in A\f$: an essential face makes the factor vanish
     * there (sine-type), a natural face makes its derivative vanish
     * (cosine-type), mixed faces give quarter-wave factors, and periodic axes
     * get full periods. Then \f$\mathrm{tr}\,u\f$ and \f$\mathrm{tr}\,\delta u\f$ vanish on
     * essential faces and \f$\mathrm{tr}\star u\f$ and \f$\mathrm{tr}\star du\f$ on natural
     * ones. Each component gets two modes so that the solution is not a
     * single eigenform.
     *
     * @param spec The problem: dimension, degree, lengths and face kinds.
     * @param modes Number of terms per component (1 gives an exact eigenform per component).
     */
    [[nodiscard]] static ManufacturedForm for_spec(const ProblemSpec& spec, int modes = 2);

    /**
     * @brief A separable form whose factors follow the faces of @p spec, with some faces left free.
     *
     * Like for_spec(), except that faces whose kind is in @p free_kinds put
     * no condition on the factors (their frequencies and phases are generic,
     * so the traces there are nonzero). @p variant shifts the frequencies and
     * phases so that different calls give different forms.
     */
    [[nodiscard]] static ManufacturedForm separable(const ProblemSpec& spec, int degree,
                                                    std::initializer_list<BCKind> free_kinds, int modes, int variant);

    /**
     * @brief The exact solution of the source problem of @p spec.
     *
     * for_spec(), plus, with BoundaryData::Inhomogeneous, one term for each
     * of the four boundary traces (essential faces carry \f$\mathrm{tr}\,u\f$
     * and \f$\mathrm{tr}\,\delta u\f$, natural faces \f$\mathrm{tr}\star u\f$
     * and \f$\mathrm{tr}\star du\f$), each nonzero in one trace only:
     *
     * - essential, \f$k < n\f$: \f$\delta\chi_1\f$ with \f$\chi_1\f$ free on the
     *   essential faces, so \f$\mathrm{tr}\,u \ne 0\f$ and \f$\delta(\delta\chi_1) = 0\f$;
     * - essential, \f$k \ge 1\f$: \f$d\phi\f$ with \f$\phi\f$ homogeneous, so
     *   \f$\mathrm{tr}\,d\phi = 0\f$ and \f$\mathrm{tr}\,\delta d\phi \ne 0\f$;
     * - natural, \f$k \ge 1\f$: \f$d\psi\f$ with \f$\psi\f$ free on the natural
     *   faces, so \f$\mathrm{tr}\star u \ne 0\f$ and \f$d(d\psi) = 0\f$;
     * - natural, \f$k < n\f$: \f$\delta\chi_2\f$ with \f$\chi_2\f$ homogeneous, so
     *   \f$\mathrm{tr}\star\delta\chi_2 = 0\f$ and \f$\mathrm{tr}\star d\delta\chi_2 \ne 0\f$
     *   (Neumann data for \f$k = 0\f$).
     *
     * "Free" and "homogeneous" refer to separable(); the essential and
     * natural classes are each closed under \f$d\f$ and \f$\delta\f$ face by
     * face, so each term keeps the other conditions homogeneous.
     */
    [[nodiscard]] static ManufacturedForm exact_solution(const ProblemSpec& spec);

    /// @brief Dimension \f$n\f$.
    [[nodiscard]] int dimension() const noexcept { return n_; }
    /// @brief Degree \f$k\f$.
    [[nodiscard]] int degree() const noexcept { return k_; }
    /// @brief Terms of component @p i (component order of form_basis.hpp).
    [[nodiscard]] const std::vector<TrigTerm>& terms(int i) const { return comps_.at(i); }
    /// @brief Add a term to component @p i.
    void add(int i, const TrigTerm& t) { comps_.at(i).push_back(t); }

    /// @brief \f$du\f$.
    [[nodiscard]] ManufacturedForm d() const;
    /// @brief \f$\delta u\f$.
    [[nodiscard]] ManufacturedForm codifferential() const;
    /// @brief \f$\star u\f$.
    [[nodiscard]] ManufacturedForm star() const;
    /// @brief \f$\Delta u = d\delta u + \delta d u\f$.
    [[nodiscard]] ManufacturedForm laplacian() const;
    /// @brief \f$a u + b w\f$ (concatenates terms).
    [[nodiscard]] ManufacturedForm combine(Real a, const ManufacturedForm& w, Real b) const;

    /// @brief Components at @p x.
    void evaluate(const Real* x, Scalar* out) const;
    /// @brief As a DecLib FormFunction (components; see field_kind()).
    [[nodiscard]] declib::FormFunction function() const;
    /**
     * @brief How DecLib must read function().
     *
     * Components, except for degree-1 forms in 2D, where DecLib needs to be
     * told the reading; the components of a 1-form are its vector proxy, so
     * OneForm is used there.
     */
    [[nodiscard]] declib::FieldKind field_kind() const noexcept;

private:
    int n_;
    int k_;
    std::vector<std::vector<TrigTerm>> comps_;
};

} // namespace hodge
