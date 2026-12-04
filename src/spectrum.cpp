#include "hodge/spectrum.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

#include "hodge/form_basis.hpp"

namespace hodge {

namespace {

constexpr Real pi = std::numbers::pi_v<Real>;

// One 1D eigenfunction sin(omega x + phase).
struct Mode1D {
    Real omega = 0;
    Real phase = 0;
};

// The 1D eigenfunctions with omega <= omega_max, for a factor that vanishes
// (zero_lo/zero_hi) or is flat at each end, or is periodic.
std::vector<Mode1D> modes_1d(bool periodic, bool zero_lo, bool zero_hi, Real L, Real omega_max)
{
    std::vector<Mode1D> out;
    if (periodic) {
        out.push_back({0, pi / 2});
        for (int m = 1; 2 * m * pi / L <= omega_max * (1 + 1e-12); ++m) {
            out.push_back({2 * m * pi / L, pi / 2}); // cos
            out.push_back({2 * m * pi / L, 0});      // sin
        }
        return out;
    }
    const Real shift = zero_lo == zero_hi ? 0 : 0.5;
    const int first = (zero_lo && zero_hi) ? 1 : 0;
    for (int m = first; (m + shift) * pi / L <= omega_max * (1 + 1e-12); ++m)
        out.push_back({(m + shift) * pi / L, zero_lo ? 0 : pi / 2});
    return out;
}

// Every mode with eigenvalue <= cutoff.
std::vector<ExactMode> modes_below(const std::vector<Real>& lengths, const std::vector<AxisBC>& boundary, int k,
                                   Real cutoff)
{
    const int n = static_cast<int>(boundary.size());
    const Real omega_max = std::sqrt(cutoff);
    std::vector<ExactMode> out;
    for (unsigned A : basis_masks(n, k)) {
        std::vector<std::vector<Mode1D>> axis(static_cast<std::size_t>(n));
        for (int a = 0; a < n; ++a) {
            const AxisBC& b = boundary[a];
            auto zero = [&](BCKind kind) { return (kind == BCKind::Essential) != has_axis(A, a); };
            axis[a] = modes_1d(b.is_periodic(), zero(b.low), zero(b.high), lengths[a], omega_max);
            if (axis[a].empty()) goto next_component;
        }
        {
            std::vector<std::size_t> idx(static_cast<std::size_t>(n), 0);
            while (true) {
                TrigTerm t;
                Real lambda = 0;
                for (int a = 0; a < n; ++a) {
                    t.omega[a] = axis[a][idx[a]].omega;
                    t.phase[a] = axis[a][idx[a]].phase;
                    lambda += t.omega[a] * t.omega[a];
                }
                if (lambda <= cutoff * (1 + 1e-12)) {
                    ExactMode m;
                    m.lambda = lambda;
                    m.form = ManufacturedForm(n, k);
                    m.form.add(component_index(n, A), t);
                    out.push_back(std::move(m));
                }
                int a = 0;
                while (a < n && ++idx[a] == axis[a].size()) idx[a++] = 0;
                if (a == n) break;
            }
        }
    next_component:;
    }
    std::stable_sort(out.begin(), out.end(), [](const ExactMode& x, const ExactMode& y) { return x.lambda < y.lambda; });
    return out;
}

bool same(Real a, Real b) { return std::abs(a - b) <= 1e-10 * std::max<Real>(1, std::max(std::abs(a), std::abs(b))); }

} // namespace

std::vector<ExactMode> exact_modes(const std::vector<Real>& lengths, const std::vector<AxisBC>& boundary, int degree,
                                   int count)
{
    Real lmax = 0;
    for (Real L : lengths) lmax = std::max(lmax, L);
    Real cutoff = 4 * (pi / lmax) * (pi / lmax);
    std::vector<ExactMode> all;
    while (true) {
        all = modes_below(lengths, boundary, degree, cutoff);
        // Enough modes, and the eigenspace of mode count-1 is complete below the cutoff.
        if (static_cast<int>(all.size()) > count && !same(all[count - 1].lambda, all.back().lambda)) break;
        cutoff *= 2;
    }
    std::size_t end = static_cast<std::size_t>(count);
    while (end < all.size() && same(all[end].lambda, all[count - 1].lambda)) ++end;
    all.resize(end);
    return all;
}

std::vector<std::pair<int, int>> eigenspaces(const std::vector<Real>& lambdas)
{
    std::vector<std::pair<int, int>> out;
    int i = 0;
    const int n = static_cast<int>(lambdas.size());
    while (i < n) {
        int j = i + 1;
        while (j < n && same(lambdas[j], lambdas[i])) ++j;
        out.emplace_back(i, j);
        i = j;
    }
    return out;
}

} // namespace hodge
