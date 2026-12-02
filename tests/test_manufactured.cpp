#include <cmath>
#include <random>

#include <declib/operators/derived.hpp>

#include "common.hpp"

using namespace hodge;

namespace {

std::vector<AxisBC> bc_set(int n, int which)
{
    // A few boundary configurations exercising every face kind.
    std::vector<AxisBC> b;
    for (int a = 0; a < n; ++a) {
        switch ((which + a) % 4) {
        case 0: b.push_back({BCKind::Essential, BCKind::Natural}); break;
        case 1: b.push_back(AxisBC::both(BCKind::Essential)); break;
        case 2: b.push_back(AxisBC::both(BCKind::Natural)); break;
        default: b.push_back(AxisBC::periodic()); break;
        }
    }
    return b;
}

Real max_abs(const ManufacturedForm& f, int samples = 20)
{
    std::mt19937 gen(7);
    std::uniform_real_distribution<Real> U(0, 1);
    const int n = f.dimension();
    std::vector<Scalar> v(static_cast<std::size_t>(binomial(n, f.degree())));
    Real m = 0;
    for (int s = 0; s < samples; ++s) {
        Real x[3] = {U(gen), U(gen), U(gen)};
        f.evaluate(x, v.data());
        for (auto c : v) m = std::max(m, std::abs(c));
    }
    return m;
}

} // namespace

TEST(Manufactured, ExteriorCalculusIdentities)
{
    for (int n = 1; n <= 3; ++n)
        for (int k = 0; k <= n; ++k)
            for (int which = 0; which < 4; ++which) {
                const auto spec = test::make_spec(n, k, Orientation::Straight, GridMapping::straight_on_primal(),
                                                  bc_set(n, which));
                const auto u = ManufacturedForm::for_spec(spec);
                const Real scale = max_abs(u.laplacian()) + 1;
                SCOPED_TRACE(test::label(spec));
                EXPECT_LT(max_abs(u.d().d()), 1e-10 * scale);
                EXPECT_LT(max_abs(u.codifferential().codifferential()), 1e-10 * scale);
                // Delta = -nabla^2 componentwise.
                ManufacturedForm minus_lap(n, k);
                for (int i = 0; i < binomial(n, k); ++i)
                    for (auto t : u.terms(i)) {
                        t.amplitude *= t.omega2(n);
                        minus_lap.add(i, t);
                    }
                EXPECT_LT(max_abs(u.laplacian().combine(1, minus_lap, -1)), 1e-10 * scale);
                // star Delta = Delta star, and delta = (-1)^{n(k+1)+1} * d * on k-forms.
                EXPECT_LT(max_abs(u.laplacian().star().combine(1, u.star().laplacian(), -1)), 1e-10 * scale);
                if (k > 0) {
                    const Real sgn = (n * (k + 1) + 1) % 2 ? -1 : 1;
                    EXPECT_LT(max_abs(u.codifferential().combine(1, u.star().d().star(), -sgn)), 1e-10 * scale);
                }
            }
}

TEST(Manufactured, SatisfiesHomogeneousBoundaryConditions)
{
    std::mt19937 gen(11);
    std::uniform_real_distribution<Real> U(0, 1);
    for (int n = 1; n <= 3; ++n)
        for (int k = 0; k <= n; ++k)
            for (int which = 0; which < 4; ++which) {
                const auto spec = test::make_spec(n, k, Orientation::Straight, GridMapping::straight_on_primal(),
                                                  bc_set(n, which));
                SCOPED_TRACE(test::label(spec));
                const auto u = ManufacturedForm::for_spec(spec);
                const ManufacturedForm du = u.d(), deltau = u.codifferential();
                auto check_face = [&](int a, Real xa, BCKind kind) {
                    // Essential: tangential components (a not in A) of u and delta u vanish.
                    // Natural: normal components (a in A) of u and du vanish.
                    auto check = [&](const ManufacturedForm& f, bool tangential) {
                        const auto masks = basis_masks(n, f.degree());
                        std::vector<Scalar> v(masks.size());
                        for (int s = 0; s < 10; ++s) {
                            Real x[3] = {U(gen), U(gen), U(gen)};
                            x[a] = xa;
                            f.evaluate(x, v.data());
                            for (std::size_t i = 0; i < masks.size(); ++i)
                                if (has_axis(masks[i], a) != tangential) EXPECT_NEAR(v[i], 0, 1e-10);
                        }
                    };
                    if (kind == BCKind::Essential) {
                        check(u, true);
                        if (k > 0) check(deltau, true);
                    } else {
                        check(u, false);
                        if (k < n) check(du, false);
                    }
                };
                for (int a = 0; a < n; ++a) {
                    if (spec.boundary[a].is_periodic()) continue;
                    check_face(a, 0, spec.boundary[a].low);
                    check_face(a, spec.mesh.lengths[a], spec.boundary[a].high);
                }
            }
}

// The manufactured Laplacian agrees with DecLib's hodge_laplacian (same sign
// convention): on periodic grids the consistency error converges at second order.
TEST(Manufactured, MatchesDecLibLaplacianOnPeriodicGrids)
{
    for (int n = 1; n <= 3; ++n)
        for (int k = 0; k <= n; ++k)
            for (auto o : test::orientations())
                for (const auto& m : test::mappings()) {
                    Real err[2];
                    for (int lev = 0; lev < 2; ++lev) {
                        auto spec = test::make_spec(n, k, o, m, std::vector<AxisBC>(n, AxisBC::periodic()),
                                                    n == 3 ? 8 : 16);
                        const auto mesh = make_mesh_factory(spec);
                        const auto M = mesh->build(spec, lev, PETSC_COMM_WORLD);
                        const auto V = M->space(k, o);
                        const auto u = ManufacturedForm::for_spec(spec, 1);
                        const declib::Form x = V->from_function(u.function(), u.field_kind());
                        const declib::Form exact = V->from_function(u.laplacian().function(), u.field_kind());
                        declib::Form y = (*declib::hodge_laplacian(V))(x);
                        y.axpy(-1, exact);
                        err[lev] = y.norm_max() / exact.norm_max();
                    }
                    SCOPED_TRACE("n=" + std::to_string(n) + " k=" + std::to_string(k) + " " + to_string(o) + " " +
                                 to_string(m));
                    EXPECT_LT(err[0], 0.2);
                    EXPECT_GT(std::log2(err[0] / err[1]), 1.8);
                }
}
