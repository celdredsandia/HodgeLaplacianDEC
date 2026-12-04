#include "hodge/spectrum.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <random>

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

std::vector<ExactMode> weighted_exact_modes(const std::vector<Real>& lengths, const std::vector<AxisBC>& boundary,
                                            int degree, int count, Real w_lower, Real w_mass, Real w_upper)
{
    const int n = static_cast<int>(lengths.size());
    const int k = degree;
    const Real se = w_mass / w_lower, sc = w_upper / w_mass;
    Real smin = std::numeric_limits<Real>::max();
    if (k > 0) smin = std::min(smin, se);
    if (k < n) smin = std::min(smin, sc);
    // Sample points for the independence test (fixed, so every rank agrees).
    std::mt19937 gen(12345);
    std::vector<Real> L(lengths);
    std::vector<std::array<Real, 3>> pts(24);
    for (auto& x : pts)
        for (int a = 0; a < n; ++a) x[static_cast<std::size_t>(a)] = std::uniform_real_distribution<Real>(0, L[static_cast<std::size_t>(a)])(gen);
    const std::size_t nc = static_cast<std::size_t>(binomial(n, k));
    auto samples = [&](const ManufacturedForm& f) {
        std::vector<Real> v(pts.size() * nc);
        std::vector<Scalar> c(nc);
        for (std::size_t p = 0; p < pts.size(); ++p) {
            f.evaluate(pts[p].data(), c.data());
            for (std::size_t i = 0; i < nc; ++i) v[p * nc + i] = PetscRealPart(c[i]);
        }
        return v;
    };
    // Keep the forms of @p fs that are independent (Gram-Schmidt on samples).
    auto independent = [&](const std::vector<ManufacturedForm>& fs) {
        std::vector<std::vector<Real>> basis;
        std::vector<ManufacturedForm> out;
        for (const auto& f : fs) {
            std::vector<Real> v = samples(f);
            Real n0 = 0;
            for (Real x : v) n0 += x * x;
            if (n0 == 0) continue;
            for (const auto& b : basis) {
                Real d = 0;
                for (std::size_t i = 0; i < v.size(); ++i) d += v[i] * b[i];
                for (std::size_t i = 0; i < v.size(); ++i) v[i] -= d * b[i];
            }
            Real n1 = 0;
            for (Real x : v) n1 += x * x;
            if (n1 <= 1e-16 * n0) continue;
            for (Real& x : v) x /= std::sqrt(n1);
            basis.push_back(std::move(v));
            out.push_back(f);
        }
        return out;
    };
    for (int c = count;; c *= 2) {
        const auto modes = exact_modes(lengths, boundary, k, c);
        const Real top = modes.back().lambda;
        std::vector<ExactMode> cand;
        const std::vector<Real> lambdas = [&] {
            std::vector<Real> l;
            for (const auto& m : modes) l.push_back(m.lambda);
            return l;
        }();
        for (auto [first, last] : eigenspaces(lambdas)) {
            const Real lambda = lambdas[static_cast<std::size_t>(first)];
            if (lambda <= 1e-12) {
                for (int i = first; i < last; ++i) cand.push_back(modes[static_cast<std::size_t>(i)]);
                continue;
            }
            std::vector<ManufacturedForm> ex, co;
            for (int i = first; i < last; ++i) {
                const auto& f = modes[static_cast<std::size_t>(i)].form;
                if (k > 0) ex.push_back(f.codifferential().d().combine(1 / lambda, ManufacturedForm(n, k), 0));
                if (k < n) co.push_back(f.d().codifferential().combine(1 / lambda, ManufacturedForm(n, k), 0));
            }
            for (auto& f : independent(ex)) cand.push_back(ExactMode{lambda * se, std::move(f)});
            for (auto& f : independent(co)) cand.push_back(ExactMode{lambda * sc, std::move(f)});
        }
        std::stable_sort(cand.begin(), cand.end(), [](const ExactMode& a, const ExactMode& b) { return a.lambda < b.lambda; });
        // Complete below top * smin: higher unweighted eigenspaces scale above it.
        const Real bound = top * smin * (1 + 1e-12);
        std::size_t end = static_cast<std::size_t>(count);
        if (cand.size() < end || cand[end - 1].lambda > bound) continue;
        while (end < cand.size() && same(cand[end].lambda, cand[end - 1].lambda)) ++end;
        if (cand[end - 1].lambda > bound) continue;
        cand.resize(end);
        return cand;
    }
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
