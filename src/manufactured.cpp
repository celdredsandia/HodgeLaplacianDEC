#include "hodge/manufactured.hpp"

#include <cmath>
#include <numbers>

#include "hodge/form_basis.hpp"

namespace hodge {

namespace {
constexpr Real pi = std::numbers::pi_v<Real>;
}

Real TrigTerm::operator()(int n, const Real* x) const noexcept
{
    Real v = amplitude;
    for (int j = 0; j < n; ++j) v *= std::sin(omega[j] * x[j] + phase[j]);
    return v;
}

TrigTerm TrigTerm::derivative(int b) const noexcept
{
    TrigTerm t = *this;
    t.amplitude *= omega[b];
    t.phase[b] += pi / 2; // d/dx sin(w x + p) = w sin(w x + p + pi/2)
    return t;
}

Real TrigTerm::omega2(int n) const noexcept
{
    Real s = 0;
    for (int j = 0; j < n; ++j) s += omega[j] * omega[j];
    return s;
}

ManufacturedForm::ManufacturedForm(int n, int k) : n_(n), k_(k), comps_(static_cast<std::size_t>(binomial(n, k))) {}

namespace {

// Shape of a factor at one face: it vanishes there (sine-type), its
// derivative vanishes there (cosine-type), or nothing is imposed.
enum class Shape { Zero, Flat, Free };

// Frequency and phase of sin(omega x + phase) on [0, L] with the given
// shapes at x = 0 and x = L; m >= 1 picks the mode.
void factor(Shape lo, Shape hi, int m, Real L, int variant, int j, Real& omega, Real& phase)
{
    const Real generic = (m + 0.35 + 0.1 * variant) * pi / L;
    const Real p0 = 0.4 + 0.3 * j + 0.2 * variant;
    if (lo != Shape::Free && hi != Shape::Free) {
        omega = (lo == hi ? m : m - 0.5) * pi / L;
        phase = lo == Shape::Zero ? 0 : pi / 2;
    } else if (lo != Shape::Free) {
        omega = generic;
        phase = lo == Shape::Zero ? 0 : pi / 2;
    } else if (hi != Shape::Free) {
        // sin(-omega x + omega L [+ pi/2]): the same shape at x = L.
        omega = -generic;
        phase = generic * L + (hi == Shape::Zero ? 0 : pi / 2);
    } else {
        omega = generic;
        phase = p0;
    }
}

bool contains(std::initializer_list<BCKind> kinds, BCKind k)
{
    for (BCKind c : kinds)
        if (c == k) return true;
    return false;
}

} // namespace

ManufacturedForm ManufacturedForm::separable(const ProblemSpec& spec, int degree, std::initializer_list<BCKind> free_kinds,
                                             int modes, int variant)
{
    const int n = spec.dimension;
    ManufacturedForm u(n, degree);
    const auto masks = basis_masks(n, degree);
    for (std::size_t i = 0; i < masks.size(); ++i) {
        for (int mode = 0; mode < modes; ++mode) {
            TrigTerm t;
            t.amplitude = (mode == 0 ? 1.0 : 0.5) * (variant == 0 ? 1.0 : 0.7);
            for (int j = 0; j < n; ++j) {
                const Real L = spec.mesh.lengths[j];
                const int m = 1 + static_cast<int>((i + j) % 2) + mode;
                const AxisBC& bc = spec.boundary[j];
                if (bc.is_periodic()) {
                    // One full period per mode (a period is already four quarter waves).
                    t.omega[j] = 2 * pi * (1 + mode) / L;
                    t.phase[j] = 0.3 + 0.7 * static_cast<Real>(i) + 1.1 * j + 0.4 * mode + 0.5 * variant;
                    continue;
                }
                // Essential: the factor vanishes at the face (sine-type);
                // natural: its derivative vanishes (cosine-type). A face that
                // is essential for u is natural for the coefficient of dx^A
                // when the axis is in A, and the other way round.
                auto shape = [&](BCKind kind) {
                    if (contains(free_kinds, kind)) return Shape::Free;
                    if (has_axis(masks[i], j)) kind = hodge_dual(kind);
                    return kind == BCKind::Essential ? Shape::Zero : Shape::Flat;
                };
                factor(shape(bc.low), shape(bc.high), m, L, variant, j, t.omega[j], t.phase[j]);
            }
            u.add(static_cast<int>(i), t);
        }
    }
    return u;
}

ManufacturedForm ManufacturedForm::for_spec(const ProblemSpec& spec, int modes)
{
    return separable(spec, spec.degree, {}, modes, 0);
}

ManufacturedForm ManufacturedForm::exact_solution(const ProblemSpec& spec)
{
    const int n = spec.dimension;
    const int k = spec.degree;
    ManufacturedForm u = for_spec(spec);
    if (spec.boundary_data == BoundaryData::Homogeneous) return u;
    bool essential = false, natural = false;
    for (const auto& b : spec.boundary)
        for (BCKind kind : {b.low, b.high}) {
            essential = essential || kind == BCKind::Essential;
            natural = natural || kind == BCKind::Natural;
        }
    if (essential && k < n) u = u.combine(1, separable(spec, k + 1, {BCKind::Essential}, 1, 1).codifferential(), 1);
    if (essential && k >= 1) u = u.combine(1, separable(spec, k - 1, {}, 1, 4).d(), 1);
    if (natural && k >= 1) u = u.combine(1, separable(spec, k - 1, {BCKind::Natural}, 1, 2).d(), 1);
    if (natural && k < n) u = u.combine(1, separable(spec, k + 1, {}, 1, 3).codifferential(), 1);
    return u;
}

ManufacturedForm ManufacturedForm::d() const
{
    ManufacturedForm r(n_, k_ + 1);
    if (k_ >= n_) return r;
    const auto masks = basis_masks(n_, k_);
    for (std::size_t i = 0; i < masks.size(); ++i)
        for (int b = 0; b < n_; ++b) {
            const int s = wedge_sign(b, masks[i]);
            if (!s) continue;
            const int out = component_index(n_, masks[i] | (1u << b));
            for (const auto& t : comps_[i]) {
                TrigTerm dt = t.derivative(b);
                dt.amplitude *= s;
                r.comps_[out].push_back(dt);
            }
        }
    return r;
}

ManufacturedForm ManufacturedForm::codifferential() const
{
    ManufacturedForm r(n_, k_ - 1 < 0 ? 0 : k_ - 1);
    if (k_ == 0) return ManufacturedForm(n_, 0); // delta of a 0-form is zero (empty terms)
    const auto masks = basis_masks(n_, k_);
    for (std::size_t i = 0; i < masks.size(); ++i)
        for (int b = 0; b < n_; ++b) {
            if (!has_axis(masks[i], b)) continue;
            // i_{e_b} dx^A = (-1)^{position of b in A} dx^{A \ b}, and dx^b ^ dx^{A\b} = same sign times dx^A.
            const unsigned rest = masks[i] & ~(1u << b);
            const int s = wedge_sign(b, rest);
            const int out = component_index(n_, rest);
            for (const auto& t : comps_[i]) {
                TrigTerm dt = t.derivative(b);
                dt.amplitude *= -s;
                r.comps_[out].push_back(dt);
            }
        }
    return r;
}

ManufacturedForm ManufacturedForm::star() const
{
    ManufacturedForm r(n_, n_ - k_);
    const unsigned all = (1u << n_) - 1u;
    const auto masks = basis_masks(n_, k_);
    for (std::size_t i = 0; i < masks.size(); ++i) {
        const int s = star_sign(n_, masks[i]);
        const int out = component_index(n_, all & ~masks[i]);
        for (auto t : comps_[i]) {
            t.amplitude *= s;
            r.comps_[out].push_back(t);
        }
    }
    return r;
}

ManufacturedForm ManufacturedForm::laplacian() const
{
    ManufacturedForm r(n_, k_);
    if (k_ > 0) r = r.combine(1, codifferential().d(), 1);
    if (k_ < n_) r = r.combine(1, d().codifferential(), 1);
    return r;
}

ManufacturedForm ManufacturedForm::combine(Real a, const ManufacturedForm& w, Real b) const
{
    ManufacturedForm r(n_, k_);
    for (std::size_t i = 0; i < comps_.size(); ++i) {
        for (auto t : comps_[i]) {
            t.amplitude *= a;
            r.comps_[i].push_back(t);
        }
        for (auto t : w.comps_.at(i)) {
            t.amplitude *= b;
            r.comps_[i].push_back(t);
        }
    }
    return r;
}

void ManufacturedForm::evaluate(const Real* x, Scalar* out) const
{
    for (std::size_t i = 0; i < comps_.size(); ++i) {
        Real v = 0;
        for (const auto& t : comps_[i]) v += t(n_, x);
        out[i] = v;
    }
}

declib::FormFunction ManufacturedForm::function() const
{
    return [f = *this](std::span<const Real> x, std::span<Scalar> v) { f.evaluate(x.data(), v.data()); };
}

declib::FieldKind ManufacturedForm::field_kind() const noexcept
{
    return n_ == 2 && k_ == 1 ? declib::FieldKind::OneForm : declib::FieldKind::Components;
}

} // namespace hodge
