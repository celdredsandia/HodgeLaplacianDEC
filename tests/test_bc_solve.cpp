// Every cell of the boundary-condition table, exercised by a solve: for each
// dimension, degree, orientation and grid mapping, boundary configurations
// that put essential and natural faces on the same domain (with a mixed axis,
// so there are no harmonic forms) converge at second order.
#include <cmath>

#include <declib/operators/derived.hpp>
#include <declib/operators/hodge_star.hpp>

#include "common.hpp"

using namespace hodge;

namespace {

std::vector<std::vector<AxisBC>> configs(int n)
{
    const AxisBC EN{BCKind::Essential, BCKind::Natural}, NE{BCKind::Natural, BCKind::Essential};
    const AxisBC EE = AxisBC::both(BCKind::Essential), NN = AxisBC::both(BCKind::Natural), P = AxisBC::periodic();
    switch (n) {
    case 1: return {{EN}, {NE}};
    case 2: return {{EN, EE}, {NE, NN}, {EN, P}};
    default: return {{EN, EE, NN}, {NE, NN, EE}, {EN, P, P}};
    }
}

} // namespace

TEST(BCSolve, EveryMechanismConvergesAtSecondOrder)
{
    for (int n = 1; n <= 3; ++n)
        for (int k = 0; k <= n; ++k)
            for (auto o : test::orientations())
                for (const auto& m : test::mappings())
                    for (const auto& bc : configs(n)) {
                        const auto spec = test::make_spec(n, k, o, m, bc, n == 1 ? 16 : 8);
                        const auto mesh = make_mesh_factory(spec);
                        const auto plan = plan_boundary_conditions(spec, *mesh);
                        SCOPED_TRACE(test::label(spec) + (plan.hodge_dual ? " (via *u)" : ""));
                        std::vector<SourceResult> r;
                        for (int lev = 0; lev < 2; ++lev) {
                            r.push_back(solve_source(spec, lev, PETSC_COMM_WORLD));
                            EXPECT_GT(r.back().reason, 0);
                        }
                        const Real rate = observed_rates(r)[0];
                        EXPECT_GT(rate, 1.6);
                        EXPECT_LT(r.back().error_max, 0.1);
                    }
}

// Solving for *u is exact, not an approximation: the discrete Hodge
// Laplacians of a dual-hosted form and of its (primal-hosted) Hodge dual are
// conjugate by the diagonal star, Delta_v * = * Delta_u, on bounded grids.
TEST(BCSolve, HodgeDualConjugatesTheLaplacian)
{
    for (int n = 1; n <= 3; ++n)
        for (int k = 0; k <= n; ++k)
            for (auto o : test::orientations())
                for (const auto& m : test::mappings()) {
                    if (m.host(o) != Complex::Dual) continue;
                    const auto spec = test::make_spec(n, k, o, m, std::vector<AxisBC>(n, AxisBC::both(BCKind::Essential)), 6);
                    const auto M = make_mesh_factory(spec)->build(spec, 0, PETSC_COMM_WORLD);
                    const auto Vu = M->space(k, o);
                    const auto Vv = M->space(n - k, declib::opposite(o));
                    const auto star = declib::HodgeStar::create(Vu);
                    const auto u = ManufacturedForm::for_spec(spec, 1);
                    const declib::Form x = Vu->from_function(u.function(), u.field_kind());
                    declib::Form lhs = (*declib::hodge_laplacian(Vv))((*star)(x));
                    const declib::Form rhs = (*star)((*declib::hodge_laplacian(Vu))(x));
                    lhs.axpy(-1, rhs);
                    SCOPED_TRACE("n=" + std::to_string(n) + " k=" + std::to_string(k) + " " + to_string(o) + " " +
                                 to_string(m));
                    EXPECT_LT(lhs.norm_max(), 1e-10 * (rhs.norm_max() + 1));
                }
}
