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

ManufacturedForm ManufacturedForm::for_spec(const ProblemSpec& spec, int modes)
{
    const int n = spec.dimension;
    const int k = spec.degree;
    ManufacturedForm u(n, k);
    const auto masks = basis_masks(n, k);
    for (std::size_t i = 0; i < masks.size(); ++i) {
        for (int mode = 0; mode < modes; ++mode) {
            TrigTerm t;
            t.amplitude = mode == 0 ? 1.0 : 0.5;
            for (int j = 0; j < n; ++j) {
                const Real L = spec.mesh.lengths[j];
                const int m = 1 + static_cast<int>((i + j) % 2) + mode;
                const AxisBC& bc = spec.boundary[j];
                if (bc.is_periodic()) {
                    // One full period per mode (a period is already four quarter waves).
                    t.omega[j] = 2 * pi * (1 + mode) / L;
                    t.phase[j] = 0.3 + 0.7 * static_cast<Real>(i) + 1.1 * j + 0.4 * mode;
                    continue;
                }
                BCKind lo = bc.low, hi = bc.high;
                if (has_axis(masks[i], j)) lo = hodge_dual(lo), hi = hodge_dual(hi);
                // Essential: the factor vanishes at the face (sine-type);
                // natural: its derivative vanishes (cosine-type).
                const bool dlo = lo == BCKind::Essential, dhi = hi == BCKind::Essential;
                if (dlo == dhi) {
                    t.omega[j] = m * pi / L;
                    t.phase[j] = dlo ? 0 : pi / 2;
                } else {
                    t.omega[j] = (m - 0.5) * pi / L;
                    t.phase[j] = dlo ? 0 : pi / 2;
                }
            }
            u.add(static_cast<int>(i), t);
        }
    }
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
