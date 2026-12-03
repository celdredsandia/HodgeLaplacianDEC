// The eigenproblem: exact box spectra, Betti numbers, no spurious modes,
// formulation and mapping cross-checks, and the convergence matrix.
#include <cmath>
#include <cstdio>

#include "common.hpp"

using namespace hodge;

namespace {

const AxisBC P = AxisBC::periodic(), EE = AxisBC::both(BCKind::Essential), NN = AxisBC::both(BCKind::Natural),
             EN{BCKind::Essential, BCKind::Natural}, NE{BCKind::Natural, BCKind::Essential};

struct Case {
    const char* name;
    std::vector<AxisBC> bc;
};

std::vector<Case> boundary_sets(int n)
{
    auto all = [n](AxisBC b) { return std::vector<AxisBC>(static_cast<std::size_t>(n), b); };
    std::vector<Case> c{{"periodic", all(P)}, {"essential", all(EE)}, {"natural", all(NN)}};
    switch (n) {
    case 1: c.push_back({"mixed", {EN}}); break;
    case 2: c.push_back({"mixed", {EN, NE}}); break;
    default: c.push_back({"mixed", {EN, P, NE}}); break;
    }
    return c;
}

ProblemSpec eigen_spec(int n, int k, Orientation o, const GridMapping& m, const std::vector<AxisBC>& bc,
                       Formulation f = Formulation::Primal)
{
    ProblemSpec s = test::make_spec(n, k, o, m, bc, n == 3 ? 6 : 16);
    s.problem = ProblemKind::Eigen;
    s.formulation = f;
    s.eigen_count = 8;
    s.levels = 2;
    s.validate();
    return s;
}

} // namespace

// The exact spectrum: the zero modes are the Betti numbers, and simple
// cases have the textbook eigenvalues.
TEST(Eigen, ExactSpectra)
{
    const Real pi2 = M_PI * M_PI;
    // 1D Dirichlet 0-forms: (m pi)^2, m >= 1.
    auto d = exact_modes({1.0}, {EE}, 0, 3);
    ASSERT_EQ(d.size(), 3u);
    EXPECT_NEAR(d[0].lambda, pi2, 1e-12);
    EXPECT_NEAR(d[2].lambda, 9 * pi2, 1e-12);
    // 1D periodic 0-forms: 0, then pairs (2 m pi)^2.
    auto p = exact_modes({1.0}, {P}, 0, 3);
    ASSERT_EQ(p.size(), 3u);
    EXPECT_EQ(p[0].lambda, 0);
    EXPECT_NEAR(p[1].lambda, 4 * pi2, 1e-12);
    EXPECT_NEAR(p[2].lambda, 4 * pi2, 1e-12);
    // The 3-torus has C(3, k) harmonic k-forms, and no eigenspace is cut.
    for (int k = 0; k <= 3; ++k) {
        auto t = exact_modes({1.0, 1.0, 1.0}, {P, P, P}, k, 5);
        int zeros = 0;
        for (const auto& m : t) zeros += m.lambda == 0;
        EXPECT_EQ(zeros, binomial(3, k));
        EXPECT_GE(t.size(), 5u);
        const auto spaces = eigenspaces([&] {
            std::vector<Real> l;
            for (const auto& m : t) l.push_back(m.lambda);
            return l;
        }());
        EXPECT_GE(spaces.back().second - spaces.back().first, 1);
    }
    // Mixed ends: ((m + 1/2) pi)^2.
    auto mx = exact_modes({1.0}, {EN}, 0, 2);
    EXPECT_NEAR(mx[0].lambda, 0.25 * pi2, 1e-12);
    EXPECT_NEAR(mx[1].lambda, 2.25 * pi2, 1e-12);
}

// The convergence matrix: Betti numbers, every exact eigenvalue found once
// (no spurious or missing modes), eigenvalue rates, and the eigenspace
// errors.
// Primal and mixed are the same discrete eigenproblem (the mixed one
// eliminates sigma = delta u exactly), so their eigenvalues agree to solver
// tolerance, including the zero modes.
TEST(Eigen, FormulationsAgree)
{
#ifndef HODGE_HAVE_SLEPC
    GTEST_SKIP() << "built without SLEPc";
#endif
    const std::vector<ProblemSpec> specs{
        eigen_spec(1, 1, Orientation::Twisted, GridMapping::straight_on_primal(), {EN}),
        eigen_spec(2, 1, Orientation::Straight, GridMapping::twisted_on_primal(), {EN, NE}),
        eigen_spec(2, 2, Orientation::Straight, GridMapping::straight_on_primal(), {P, P}),
        eigen_spec(3, 2, Orientation::Twisted, GridMapping::straight_on_primal(), {EE, P, NN}),
    };
    for (auto spec : specs) {
        spec.levels = 1;
        SCOPED_TRACE(test::label(spec));
        const auto primal = solve_eigen(spec, 0, PETSC_COMM_WORLD);
        spec.formulation = Formulation::Mixed;
        const auto mixed = solve_eigen(spec, 0, PETSC_COMM_WORLD);
        ASSERT_EQ(primal.computed.size(), mixed.computed.size());
        EXPECT_EQ(primal.zero_modes, mixed.zero_modes);
        for (std::size_t i = 0; i < primal.computed.size(); ++i)
            EXPECT_NEAR(primal.computed[i], mixed.computed[i], 1e-8 * (1 + primal.computed[i]));
    }
}

TEST(Eigen, ConvergenceMatrix)
{
#ifndef HODGE_HAVE_SLEPC
    GTEST_SKIP() << "built without SLEPc";
#endif
    for (int n = 1; n <= 3; ++n)
        for (const auto& c : boundary_sets(n))
            for (int k = 0; k <= n; ++k)
                for (auto o : test::orientations())
                    for (const auto& m : test::mappings())
                        for (auto f : {Formulation::Primal, Formulation::Mixed}) {
                            if (f == Formulation::Mixed && k == 0) continue;
                            const auto spec = eigen_spec(n, k, o, m, c.bc, f);
                            SCOPED_TRACE(test::label(spec));
                            const auto r = eigen_study(spec, PETSC_COMM_WORLD);
                            Real worst_rate = 10, worst_err = 0, worst_sub = 0, worst_vec = 0;
                            for (const auto& x : r) {
                                EXPECT_EQ(x.zero_modes, x.harmonic);
                                EXPECT_GE(x.converged, static_cast<int>(x.exact.size()));
                                for (std::size_t i = 0; i < x.exact.size(); ++i) {
                                    worst_err = std::max(worst_err, x.eigenvalue_error(i));
                                    worst_sub = std::max(worst_sub, x.subspace_error[i]);
                                    worst_vec = std::max(worst_vec, x.vector_error[i]);
                                }
                            }
                            for (std::size_t i = 0; i < r[0].exact.size(); ++i)
                                if (r[0].exact[i] > 0) worst_rate = std::min(worst_rate, eigen_rates(r, i)[0]);
                            PetscPrintf(PETSC_COMM_WORLD,
                                        "  %-9s n=%d k=%d %-8s %-18s %-6s betti %d modes %zu  max rel err %.2e  "
                                        "min rate %.2f  subspace %.1e  vector %.1e\n",
                                        c.name, n, k, to_string(o).c_str(), to_string(m).c_str(),
                                        to_string(f).c_str(), r[0].harmonic, r[0].exact.size(), (double)worst_err,
                                        (double)worst_rate, (double)worst_sub, (double)worst_vec);
                            EXPECT_GT(worst_rate, 1.8);
                            EXPECT_LT(worst_err, 0.3); // the 8th mode on 16 cells is off by (lambda h)^2/12 ~ 0.2
                            // The de Rham projections of the exact eigenforms are discrete
                            // eigenvectors, to round-off except for dual-hosted forms with
                            // essential faces (up to 1.2e-6, for the 1D n-form on 16 cells).
                            EXPECT_LT(worst_sub, 1e-5);
                            EXPECT_LT(worst_vec, 1e-5);
                        }
}
