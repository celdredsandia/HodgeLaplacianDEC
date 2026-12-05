/**
 * @file coefficient_spec.hpp
 * @brief User-facing description of material coefficients (part of ProblemSpec).
 */
#pragma once

#include <array>
#include <map>
#include <string>
#include <vector>

#include <declib/geometry/material.hpp>

#include "hodge/trig_term.hpp"
#include "hodge/types.hpp"

namespace hodge {

/// @brief A value with its gradient and Hessian at a point (unused axes zero).
struct Jet {
    Real v = 0;                                ///< Value.
    std::array<Real, 3> g{};                   ///< Gradient.
    std::array<std::array<Real, 3>, 3> H{};    ///< Hessian.

    /// @brief The constant @p c.
    [[nodiscard]] static Jet constant(Real c) noexcept
    {
        Jet j;
        j.v = c;
        return j;
    }
};

/// @brief \f$ab\f$ with the product rule.
[[nodiscard]] Jet operator*(const Jet& a, const Jet& b) noexcept;
/// @brief \f$1/a\f$ with the chain rule.
[[nodiscard]] Jet reciprocal(const Jet& a) noexcept;

/// @brief One scalar coefficient field: how it is given and how it is evaluated.
struct CoefficientSpec {
    /// @brief How the coefficient is given.
    enum class Type {
        Constant,  ///< `value`.
        Trig,      ///< `mean` + sum of `terms` (smooth, periodic), validated positive.
        Layers,    ///< Piecewise constant along `axis`: `values[i]` between `interfaces[i-1]` and `interfaces[i]`.
        Box,       ///< `inside` on the box [`lo`, `hi`], `outside` elsewhere.
        Checkpoint ///< A 0-form `dataset` in the CheckpointFile `file` (declib::Material::from_checkpoint()).
    };
    Type type = Type::Constant;     ///< Kind.
    Real value = 1;                 ///< Constant value.
    Real mean = 1;                  ///< Trig: mean.
    std::vector<TrigTerm> terms;    ///< Trig: terms.
    int axis = 0;                   ///< Layers: axis.
    std::vector<Real> interfaces;   ///< Layers: increasing interface coordinates.
    std::vector<Real> values;       ///< Layers: one more value than interfaces.
    std::array<Real, 3> lo{};       ///< Box: low corner.
    std::array<Real, 3> hi{};       ///< Box: high corner.
    Real inside = 1;                ///< Box: value inside.
    Real outside = 1;               ///< Box: value outside.
    std::string file;               ///< Checkpoint: file path.
    std::string dataset;            ///< Checkpoint: form name in the file.

    /// @brief True for Constant and Trig (derivatives available, manufactured forcing possible).
    [[nodiscard]] bool is_smooth() const noexcept { return type == Type::Constant || type == Type::Trig; }
    /// @brief True for Layers and Box (given per primal cell).
    [[nodiscard]] bool is_piecewise_constant() const noexcept { return type == Type::Layers || type == Type::Box; }
    /// @brief Value at @p x (first @p n coordinates); Checkpoint coefficients throw.
    [[nodiscard]] Real value_at(int n, const Real* x) const;
    /// @brief Value, gradient and Hessian at @p x (zero derivatives for piecewise-constant types).
    [[nodiscard]] Jet jet(int n, const Real* x) const;
    /// @brief Throws SpecError if the coefficient is not positive or its fields are inconsistent.
    void validate(int n) const;
    /// @brief The textual form accepted by parse(), e.g. `trig:2:0.5,6.28,0,0,0,0,0`.
    [[nodiscard]] std::string to_string() const;
    /**
     * @brief Parse one coefficient.
     *
     * Grammar (numbers are plain decimals):
     * - `constant:V`
     * - `trig:MEAN:A,wx,wy,wz,px,py,pz[;A,wx,...]` (`wx..` angular frequencies, `px..` phases)
     * - `layers:AXIS:x1,x2,...:v0,v1,...` (AXIS 0, 1, 2 or x, y, z)
     * - `box:lox,loy,loz:hix,hiy,hiz:INSIDE:OUTSIDE`
     * - `checkpoint:FILE:DATASET`
     */
    [[nodiscard]] static CoefficientSpec parse(const std::string& text);
};

/// @brief A named physical coefficient: one CoefficientSpec, or \f$n\f$ for a diagonal tensor.
using PhysicalCoefficient = std::vector<CoefficientSpec>;

/// @brief The physics that names the coefficients.
enum class Physics {
    None,            ///< No coefficients (all weights 1).
    Diffusion,       ///< `density`, `conductivity`, `gauge`.
    Electromagnetics ///< `permittivity`, `permeability`, `gauge`.
};

/// @brief Lower-case name of @p p.
[[nodiscard]] std::string to_string(Physics p);
/// @brief Parse `none`, `diffusion` or `electromagnetics`.
[[nodiscard]] Physics parse_physics(const std::string& s);

/// @brief The coefficients of a problem, as given by the user.
struct CoefficientsSpec {
    Physics physics = Physics::None;                          ///< Names in use.
    std::map<std::string, PhysicalCoefficient> by_name;       ///< Coefficient per physical name.
    declib::CoefficientAverage average = declib::CoefficientAverage::Layered; ///< Diamond average.
    bool allow_misaligned = false;                            ///< Allow interfaces off the grid planes.

    /// @brief True if no coefficient is given (the unweighted problem).
    [[nodiscard]] bool empty() const noexcept { return by_name.empty(); }
    /// @brief True if every coefficient is smooth (Constant or Trig).
    [[nodiscard]] bool smooth() const noexcept;
    /// @brief True if every coefficient is a scalar constant.
    [[nodiscard]] bool scalar_constant() const noexcept;
    /// @brief One line, e.g. `diffusion conductivity=trig:... average=layered`.
    [[nodiscard]] std::string summary() const;
};

} // namespace hodge
