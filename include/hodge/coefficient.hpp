/**
 * @file coefficient.hpp
 * @brief Material coefficients: specifications, physical names and the weights of a problem.
 *
 * A coefficient problem weights the inner product of \f$j\f$-forms by a
 * positive coefficient \f$w_j\f$ (see the theory page "Material
 * coefficients"):
 * \f[ L_w u = w_k^{-1}\delta(w_{k+1} du) + d\big(w_{k-1}^{-1}\delta(w_k u)\big). \f]
 * Users name the coefficients physically (`conductivity`, `density`,
 * `permittivity`, `permeability`, `gauge`); the physics of the run and the
 * degree of the straight form decide which slot (lower \f$w_{k-1}\f$, mass
 * \f$w_k\f$, upper \f$w_{k+1}\f$) each name fills and whether it enters
 * inverted (physical_slots()). A twisted \f$k\f$-form problem uses the names
 * of its star conjugate, the straight \f$(n-k)\f$-form problem, with
 * reciprocal weights in reverse order.
 */
#pragma once

#include <array>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <declib/forms/form_type.hpp>
#include <declib/geometry/geometry.hpp>
#include <declib/geometry/material.hpp>
#include <declib/manifold/discrete_manifold.hpp>
#include <declib/operators/derived.hpp>

#include "hodge/coefficient_spec.hpp"
#include "hodge/manufactured.hpp"
#include "hodge/types.hpp"

namespace hodge {

/// @brief Where a physical name enters a straight-form problem: slot, power and tensor reading.
struct Slot {
    std::string name; ///< Physical name.
    int power = 1;    ///< 1, or -1 if the slot weight is its reciprocal.
    /**
     * @brief How a diagonal tensor acts on the slot, empty where only scalars apply.
     *
     * FieldKind::OneForm when the straight forms of the slot are field
     * intensities (gradients, \f$E\f$), FieldKind::NMinusOneForm when they
     * are fluxes (diffusive flux, \f$D\f$, \f$B\f$). In 2D both are
     * degree 1, so the reading depends on the proxy, not only on the degree.
     */
    std::optional<declib::FieldKind> reading;
};

/// @brief The physical names of the three slots of a straight \f$k_s\f$-form problem.
struct SlotTable {
    std::optional<Slot> lower; ///< \f$w_{k_s-1}\f$.
    std::optional<Slot> mass;  ///< \f$w_{k_s}\f$.
    std::optional<Slot> upper; ///< \f$w_{k_s+1}\f$.
};

/**
 * @brief The slots of the straight \f$k_s\f$-form problem of @p physics in dimension @p n.
 *
 * | physics | straight \f$k_s\f$ | lower | mass | upper |
 * |---|---|---|---|---|
 * | diffusion | 0 | | `density` | `conductivity` |
 * | diffusion | \f$n-1\f$ (flux, \f$n \ge 2\f$) | `gauge` | 1/`conductivity` | 1/`density` |
 * | diffusion | \f$n\f$ | 1/`conductivity` | 1/`density` | |
 * | electromagnetics | 1 | `gauge` | `permittivity` | 1/`permeability` |
 * | electromagnetics | 2 (\f$n = 3\f$) | `gauge` | 1/`permeability` | |
 * | electromagnetics | 0 (potential) | | | `permittivity` |
 * | electromagnetics | \f$n\f$ | 1/`permittivity` | | |
 *
 * `conductivity`, `permittivity` and `permeability` may be diagonal
 * tensors where their slot has a reading (Slot::reading): conductivity and
 * permittivity on 1-forms read field intensities (OneForm) and on
 * \f$(n-1)\f$-forms fluxes (NMinusOneForm); permeability reads the flux
 * \f$B\f$ in 3D (in 2D \f$B\f$ is a 2-form, so a scalar).
 *
 * @throws SpecError for a combination with no proxy (diffusion of straight
 *         1-forms in 3D).
 */
[[nodiscard]] SlotTable physical_slots(Physics physics, int n, int ks);

/// @brief The physical names allowed for (physics, n, degree, orientation).
[[nodiscard]] std::vector<std::string> allowed_names(Physics physics, int n, int k, Orientation o);

/// @brief True if @p name may be a diagonal tensor (`conductivity`, `permittivity`, `permeability`).
[[nodiscard]] bool tensor_name(const std::string& name) noexcept;

/**
 * @brief The weights \f$w_j\f$ of the solved form of a problem.
 *
 * Built for the solved form type (which differs from the problem's under
 * the Hodge dual; see BCPlan::hodge_dual). Gives the continuum factor of
 * each basis component (for the manufactured forcing) and the DecLib
 * MaterialSet of a mesh (for the operators).
 */
class Weights {
public:
    /// @brief No weights (all 1).
    Weights() = default;

    /**
     * @brief The weights of @p spec for the solved form type @p solved.
     * @throws SpecError if a name is not allowed for the problem or a tensor is
     *         given where a scalar is required.
     */
    [[nodiscard]] static Weights build(const ProblemSpec& spec, const declib::FormType& solved);

    /// @brief True if some weight is set.
    [[nodiscard]] bool active() const noexcept { return active_; }
    /// @brief True if every set weight is a scalar constant.
    [[nodiscard]] bool scalar_constant() const noexcept;
    /// @brief True if every set weight is smooth.
    [[nodiscard]] bool smooth() const noexcept;
    /// @brief Constant value of \f$w_j\f$ (1 if unset); needs scalar_constant().
    [[nodiscard]] Real constant_value(int j) const;
    /// @brief True if \f$w_j\f$ is unset or constant (all components Constant).
    [[nodiscard]] bool constant(int j) const noexcept;
    /// @brief Physical name of \f$w_j\f$ (empty if unset).
    [[nodiscard]] const std::string& name(int j) const noexcept;
    /// @brief True if \f$w_j\f$ is set.
    [[nodiscard]] bool has(int j) const noexcept;

    /// @brief Factor of \f$w_j\f$ on the basis component @p mask at @p x, with derivatives (1 if unset).
    [[nodiscard]] Jet factor(int j, unsigned mask, const Real* x) const;

    /// @brief DecLib materials of the weights on @p M (empty when inactive). Collective for checkpoint coefficients.
    [[nodiscard]] declib::MaterialSet materials(const declib::DiscreteManifold& M) const;

private:
    struct Entry {
        PhysicalCoefficient coef;          // straight-slot coefficient (1 or n components)
        int power = 1;                     // effective power in the solved frame
        int straight_power = 1;            // power in the straight slot table (-1: in series along the twisted member)
        bool complement = false;           // twisted solved form: component mask A <-> straight A^c
        declib::FieldKind reading = declib::FieldKind::OneForm;
        std::string name;
    };
    int n_ = 0;
    bool active_ = false;
    declib::CoefficientAverage average_ = declib::CoefficientAverage::Layered;
    std::array<std::optional<Entry>, 4> entries_{}; // by solved degree
};

/**
 * @brief A manufactured form with the quantities of the weighted problem.
 *
 * Wraps the exact solved form \f$u\f$ (a ManufacturedForm) and the Weights,
 * and evaluates pointwise, with exact derivatives of \f$u\f$ and of smooth
 * coefficients:
 * \f$u\f$, \f$du\f$, \f$\delta_w u = w_{k-1}^{-1}\delta(w_k u)\f$,
 * \f$\star(w_k u)\f$, \f$\star(w_{k+1} du)\f$ and
 * \f$L_w u\f$. Without active weights every function is the
 * ManufacturedForm's own (bit for bit).
 */
class WeightedExact {
public:
    /// @brief Wrap @p u with @p weights (shared).
    WeightedExact(ManufacturedForm u, std::shared_ptr<const Weights> weights);

    /// @brief The form.
    [[nodiscard]] const ManufacturedForm& form() const noexcept { return u_; }
    /// @brief Degree.
    [[nodiscard]] int degree() const noexcept { return u_.degree(); }
    /// @brief How DecLib reads the functions of degree-\f$k\f$ quantities.
    [[nodiscard]] declib::FieldKind field_kind() const noexcept { return u_.field_kind(); }
    /// @brief How DecLib reads the functions of degree-@p j quantities.
    [[nodiscard]] declib::FieldKind field_kind(int j) const noexcept;

    /// @brief \f$u\f$.
    [[nodiscard]] declib::FormFunction function() const;
    /// @brief \f$du\f$.
    [[nodiscard]] declib::FormFunction d() const;
    /// @brief \f$\delta_w u\f$.
    [[nodiscard]] declib::FormFunction codifferential() const;
    /// @brief \f$\star(w_k u)\f$, the natural data \f$\mathrm{tr}\star_w u\f$.
    [[nodiscard]] declib::FormFunction star() const;
    /// @brief \f$\star(w_{k+1} du)\f$, the natural data \f$\mathrm{tr}\star_w du\f$.
    [[nodiscard]] declib::FormFunction star_d() const;
    /// @brief \f$L_w u\f$.
    [[nodiscard]] declib::FormFunction laplacian() const;

private:
    ManufacturedForm u_;
    std::shared_ptr<const Weights> w_;
};

} // namespace hodge
