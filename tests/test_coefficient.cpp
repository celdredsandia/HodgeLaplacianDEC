// Material coefficients: specs, physical names, weights, the weighted
// manufactured quantities, the weighted discrete operators and the
// convergence of weighted source problems.
#include <bit>
#include <cmath>
#include <cstdio>
#include <random>
#include <sstream>

#include <declib/operators/essential.hpp>

#include "common.hpp"
#include "hodge/form_basis.hpp"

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

// A smooth positive periodic coefficient; @p seed varies mean and phases.
std::string trig(int seed)
{
    std::ostringstream s;
    s.precision(17);
    const Real tau = 2 * std::numbers::pi;
    s << "trig:" << 1.5 + 0.25 * seed << ":" << 0.5 << "," << tau << "," << tau << "," << tau << ","
      << 0.3 + 0.4 * seed << "," << 0.7 + 0.2 * seed << "," << 1.1 + 0.3 * seed;
    return s.str();
}

// The physics with a proxy for the straight degree ks (diffusion where it has one).
Physics physics_for(int n, int ks)
{
    return (ks == 0 || ks == n || ks == n - 1) ? Physics::Diffusion : Physics::Electromagnetics;
}

// Every allowed name of the problem set to a different smooth coefficient.
void set_smooth(ProblemSpec& s, Physics physics, bool tensors = false)
{
    s.coefficients = {};
    s.coefficients.physics = physics;
    const int ks = s.orientation == Orientation::Straight ? s.degree : s.dimension - s.degree;
    const SlotTable t = physical_slots(physics, s.dimension, ks);
    int seed = 0;
    for (const auto* slot : {&t.lower, &t.mass, &t.upper}) {
        if (!*slot) continue;
        PhysicalCoefficient c;
        const int comps = (tensors && (*slot)->reading && tensor_name((*slot)->name)) ? s.dimension : 1;
        for (int i = 0; i < comps; ++i) c.push_back(CoefficientSpec::parse(trig(seed++)));
        s.coefficients.by_name[(*slot)->name] = c;
    }
}

ProblemSpec spec_for(int n, int k, Orientation o, const GridMapping& m, const std::vector<AxisBC>& bc,
                     Formulation f = Formulation::Primal)
{
    ProblemSpec s = test::make_spec(n, k, o, m, bc, n == 3 ? 8 : 16);
    s.formulation = f;
    s.boundary_data = BoundaryData::Inhomogeneous;
    s.levels = 2;
    return s;
}

Real rate_of(const std::vector<SourceResult>& r, Real SourceResult::*member)
{
    if (r[0].*member == 0 && r[1].*member == 0) return 2;
    return observed_rates(r, member)[0];
}

// The boundary-cell rate classes of test_source.cpp (half dual cells, corners).
struct RateClass {
    bool half_cells = false;
    bool corners = false;
};

RateClass classify(const ProblemSpec& spec)
{
    const BCPlan plan = plan_boundary_conditions(spec, *make_mesh_factory(spec));
    RateClass c;
    unsigned natural_axes = 0;
    for (const auto& f : plan.faces) {
        c.half_cells = c.half_cells || f.mechanism == Mechanism::DualBoundaryCells;
        if (f.mechanism == Mechanism::ImplicitNatural) natural_axes |= 1u << f.axis;
    }
    c.corners = plan.solve_type.degree >= 1 && std::popcount(natural_axes) >= 2;
    return c;
}

Real mat_rel_diff(Mat A, Mat B)
{
    Mat C;
    MatDuplicate(A, MAT_COPY_VALUES, &C);
    MatAXPY(C, -1, B, DIFFERENT_NONZERO_PATTERN);
    Real a, c;
    MatNorm(A, NORM_FROBENIUS, &a);
    MatNorm(C, NORM_FROBENIUS, &c);
    MatDestroy(&C);
    return c / a;
}

// Evaluate a form function at x into a vector.
std::vector<Scalar> eval(const declib::FormFunction& f, int n, int k, const std::array<Real, 3>& x)
{
    std::vector<Scalar> v(static_cast<std::size_t>(binomial(n, k)));
    f(std::span<const Real>(x.data(), static_cast<std::size_t>(n)), v);
    return v;
}

} // namespace

TEST(Coefficient, ParseRoundTrip)
{
    for (const std::string text : {"constant:2.5", "trig:2:0.5,6.28,0,0,0,1,0", "trig:3:0.5,1,2,3,0,0,0;0.25,2,0,0,1,1,1",
                                   "layers:1:0.25,0.5:1,10,1", "box:0.25,0.25,0:0.75,0.75,1:100:1",
                                   "checkpoint:coef.h5:sigma"}) {
        SCOPED_TRACE(text);
        const CoefficientSpec c = CoefficientSpec::parse(text);
        const CoefficientSpec d = CoefficientSpec::parse(c.to_string());
        EXPECT_EQ(c.to_string(), d.to_string());
        EXPECT_EQ(c.type, d.type);
    }
    EXPECT_EQ(CoefficientSpec::parse("layers:y:0.5:1,2").axis, 1);
    const CoefficientSpec l = CoefficientSpec::parse("layers:0:0.25,0.5:1,10,3");
    const Real x0[] = {0.1}, x1[] = {0.3}, x2[] = {0.9};
    EXPECT_EQ(l.value_at(1, x0), 1);
    EXPECT_EQ(l.value_at(1, x1), 10);
    EXPECT_EQ(l.value_at(1, x2), 3);
    for (const std::string bad : {"", "constant", "constant:-1", "constant:x", "trig:1:2,0,0,0,0,0,0", "trig:1:0.5,1",
                                  "layers:0:0.5:1", "layers:0:0.5,0.25:1,2,3", "layers:5:0.5:1,2", "box:0:1:1:1",
                                  "box:0,0,0:1,1,1:0:1", "checkpoint:onlyfile", "spline:1"}) {
        SCOPED_TRACE(bad);
        EXPECT_THROW(
            {
                const CoefficientSpec c = CoefficientSpec::parse(bad);
                c.validate(3);
            },
            SpecError);
    }
}

// The jet of a trig coefficient matches central differences of its values.
TEST(Coefficient, JetsMatchFiniteDifferences)
{
    const CoefficientSpec c = CoefficientSpec::parse("trig:3:0.5,1,2,3,0.1,0.2,0.3;0.25,2,1,0.5,1,1,1");
    const Real x[3] = {0.3, 0.6, 0.2}, e = 1e-4;
    const Jet j = c.jet(3, x);
    EXPECT_NEAR(j.v, c.value_at(3, x), 1e-15);
    for (int a = 0; a < 3; ++a) {
        Real xp[3] = {x[0], x[1], x[2]}, xm[3] = {x[0], x[1], x[2]};
        xp[a] += e;
        xm[a] -= e;
        EXPECT_NEAR(j.g[a], (c.value_at(3, xp) - c.value_at(3, xm)) / (2 * e), 1e-7);
        const Jet jp = c.jet(3, xp), jm = c.jet(3, xm);
        for (int b = 0; b < 3; ++b) EXPECT_NEAR(j.H[a][b], (jp.g[b] - jm.g[b]) / (2 * e), 1e-7);
    }
    const Jet r = reciprocal(j);
    EXPECT_NEAR(r.v, 1 / j.v, 1e-15);
    EXPECT_NEAR((j * r).v, 1, 1e-15);
    for (int a = 0; a < 3; ++a) {
        EXPECT_NEAR((j * r).g[a], 0, 1e-14);
        for (int b = 0; b < 3; ++b) EXPECT_NEAR((j * r).H[a][b], 0, 1e-13);
    }
}

TEST(Coefficient, PhysicalNames)
{
    // Diffusion of a straight 0-form and of its star conjugate, the twisted
    // n-form, use the same names in the same slots of the solved frame.
    for (int n = 1; n <= 3; ++n) {
        ProblemSpec s = test::make_spec(n, 0, Orientation::Straight, GridMapping::straight_on_primal(),
                                        std::vector<AxisBC>(static_cast<std::size_t>(n), P));
        s.coefficients.physics = Physics::Diffusion;
        s.coefficients.by_name["density"] = {CoefficientSpec::parse("constant:3")};
        s.coefficients.by_name["conductivity"] = {CoefficientSpec::parse("constant:5")};
        s.validate();
        const Weights a = Weights::build(s, declib::FormType{0, Orientation::Straight});
        EXPECT_EQ(a.constant_value(0), 3);
        EXPECT_EQ(a.constant_value(1), 5);
        // Twisted 0-form: straight n-form names (1/conductivity, 1/density), reciprocal.
        s.orientation = Orientation::Twisted;
        s.validate();
        const Weights b = Weights::build(s, declib::FormType{0, Orientation::Twisted});
        EXPECT_EQ(b.constant_value(0), 3);
        EXPECT_EQ(b.constant_value(1), 5);
        // Straight n-form.
        s.orientation = Orientation::Straight;
        s.degree = n;
        s.validate();
        const Weights c = Weights::build(s, declib::FormType{n, Orientation::Straight});
        EXPECT_DOUBLE_EQ(c.constant_value(n), 1.0 / 3);
        EXPECT_DOUBLE_EQ(c.constant_value(n - 1), 1.0 / 5);
    }
    // Names that do not enter, tensors where scalars are required, no proxy.
    ProblemSpec s = test::make_spec(3, 1, Orientation::Straight, GridMapping::straight_on_primal(), {P, P, P});
    s.coefficients.physics = Physics::Electromagnetics;
    s.coefficients.by_name["conductivity"] = {CoefficientSpec::parse("constant:1")};
    EXPECT_THROW(s.validate(), SpecError);
    s.coefficients.by_name.clear();
    s.coefficients.by_name["gauge"] = {CoefficientSpec::parse("constant:1"), CoefficientSpec::parse("constant:2"),
                                       CoefficientSpec::parse("constant:3")};
    EXPECT_THROW(s.validate(), SpecError);
    s.coefficients.by_name.clear();
    s.coefficients.by_name["permittivity"] = {CoefficientSpec::parse("constant:1"),
                                              CoefficientSpec::parse("constant:2")};
    EXPECT_THROW(s.validate(), SpecError); // needs 3 entries
    s.coefficients.by_name["permittivity"].push_back(CoefficientSpec::parse("constant:3"));
    EXPECT_NO_THROW(s.validate());
    s.coefficients.physics = Physics::Diffusion;
    EXPECT_THROW(s.validate(), SpecError); // no diffusion proxy for 3D straight 1-forms
    s.coefficients.physics = Physics::None;
    EXPECT_THROW(s.validate(), SpecError);
    // Source problems need smooth coefficients; interfaces on grid planes.
    ProblemSpec e = test::make_spec(2, 0, Orientation::Straight, GridMapping::straight_on_primal(), {P, P}, 8);
    e.coefficients.physics = Physics::Diffusion;
    e.coefficients.by_name["conductivity"] = {CoefficientSpec::parse("layers:0:0.5:1,10")};
    EXPECT_THROW(e.validate(), SpecError);
    e.problem = ProblemKind::Eigen;
    EXPECT_NO_THROW(e.validate());
    e.coefficients.by_name["conductivity"] = {CoefficientSpec::parse("layers:0:0.3:1,10")};
    EXPECT_THROW(e.validate(), SpecError);
    e.coefficients.allow_misaligned = true;
    EXPECT_NO_THROW(e.validate());
}

// Constant weights scale the pieces of the manufactured quantities; weights
// of 1 that go through the weighted code reproduce the unweighted ones.
TEST(Coefficient, WeightedExactConstantWeights)
{
    std::mt19937 gen(7);
    std::uniform_real_distribution<Real> U(0, 1);
    for (int n = 1; n <= 3; ++n)
        for (int k = 0; k <= n; ++k)
            for (auto o : test::orientations())
                for (Real scale : {1.0, 0.0}) {
                    ProblemSpec s = test::make_spec(n, k, o, GridMapping::straight_on_primal(),
                                                    std::vector<AxisBC>(static_cast<std::size_t>(n), EE));
                    const int ks = o == Orientation::Straight ? k : n - k;
                    s.coefficients.physics = physics_for(n, ks);
                    const SlotTable t = physical_slots(s.coefficients.physics, n, ks);
                    const Real vals[3] = {2, 3, 7};
                    int i = 0;
                    for (const auto* slot : {&t.lower, &t.mass, &t.upper}) {
                        if (!*slot) continue;
                        CoefficientSpec c;
                        c.value = scale == 1.0 ? 1 : vals[i++];
                        s.coefficients.by_name[(*slot)->name] = {c};
                    }
                    s.validate();
                    SCOPED_TRACE(test::label(s));
                    const auto W = std::make_shared<const Weights>(
                        Weights::build(s, declib::FormType{k, o}));
                    ASSERT_TRUE(W->active());
                    const ManufacturedForm u = ManufacturedForm::for_spec(s);
                    const WeightedExact we(u, W);
                    const Real wl = W->constant_value(k - 1), wm = W->constant_value(k),
                               wu = W->constant_value(k + 1);
                    for (int trial = 0; trial < 3; ++trial) {
                        const std::array<Real, 3> x{U(gen), U(gen), U(gen)};
                        auto check = [&](const declib::FormFunction& got, const std::vector<Scalar>& want, int deg) {
                            const auto g = eval(got, n, deg, x);
                            for (std::size_t c = 0; c < g.size(); ++c)
                                EXPECT_NEAR(g[c], want[c], 1e-11 * (1 + std::abs(want[c])));
                        };
                        auto combo = [&](Real a, const ManufacturedForm& f, Real b, const ManufacturedForm& g,
                                         int deg) {
                            auto vf = eval(f.function(), n, deg, x), vg = eval(g.function(), n, deg, x);
                            for (std::size_t c = 0; c < vf.size(); ++c) vf[c] = a * vf[c] + b * vg[c];
                            return vf;
                        };
                        const ManufacturedForm zero(n, k);
                        if (k > 0) {
                            const ManufacturedForm du = u.codifferential();
                            check(we.codifferential(), combo(wm / wl, du, 0, ManufacturedForm(n, k - 1), k - 1), k - 1);
                        }
                        check(we.star(), combo(wm, u.star(), 0, ManufacturedForm(n, n - k), n - k), n - k);
                        if (k < n)
                            check(we.star_d(), combo(wu, u.d().star(), 0, ManufacturedForm(n, n - k - 1), n - k - 1),
                                  n - k - 1);
                        const ManufacturedForm dd = k < n ? u.d().codifferential() : zero;
                        const ManufacturedForm dd2 = k > 0 ? u.codifferential().d() : zero;
                        check(we.laplacian(), combo(wu / wm, dd, wm / wl, dd2, k), k);
                    }
                }
}

// Variable weights: L_w u of a 0-form is -w0^{-1} div(w1 grad u), checked by
// central differences of the flux.
TEST(Coefficient, WeightedLaplacianMatchesFiniteDifferences)
{
    for (int n = 1; n <= 3; ++n) {
        ProblemSpec s = test::make_spec(n, 0, Orientation::Straight, GridMapping::straight_on_primal(),
                                        std::vector<AxisBC>(static_cast<std::size_t>(n), P));
        set_smooth(s, Physics::Diffusion, true);
        s.validate();
        const auto W = std::make_shared<const Weights>(Weights::build(s, declib::FormType{0, Orientation::Straight}));
        const ManufacturedForm u = ManufacturedForm::for_spec(s);
        const WeightedExact we(u, W);
        const std::array<Real, 3> x{0.31, 0.57, 0.23};
        const Real e = 1e-4;
        const ManufacturedForm du = u.d();
        Real div = 0;
        for (int a = 0; a < n; ++a) {
            auto flux = [&](Real xa) {
                std::array<Real, 3> y = x;
                y[static_cast<std::size_t>(a)] = xa;
                const auto g = eval(du.function(), n, 1, y);
                return W->factor(1, 1u << a, y.data()).v * g[static_cast<std::size_t>(a)];
            };
            div += (flux(x[a] + e) - flux(x[a] - e)) / (2 * e);
        }
        const Real want = -div / W->factor(0, 0, x.data()).v;
        const auto got = eval(we.laplacian(), n, 0, x);
        EXPECT_NEAR(got[0], want, 1e-6 * (1 + std::abs(want))) << "n=" << n;
    }
}

// Weights of 1 given explicitly reproduce the unweighted solve.
TEST(Coefficient, UnitWeightsMatchUnweighted)
{
    for (int n = 1; n <= 2; ++n)
        for (const auto& c : boundary_sets(n))
            for (int k = 0; k <= n; ++k)
                for (auto o : test::orientations()) {
                    ProblemSpec s = spec_for(n, k, o, GridMapping::straight_on_primal(), c.bc);
                    s.levels = 1;
                    const SourceResult a = solve_source(s, 0, PETSC_COMM_WORLD);
                    const int ks = o == Orientation::Straight ? k : n - k;
                    s.coefficients.physics = physics_for(n, ks);
                    for (const auto& name : allowed_names(s.coefficients.physics, n, k, o))
                        s.coefficients.by_name[name] = {CoefficientSpec::parse("constant:1")};
                    s.validate();
                    SCOPED_TRACE(test::label(s));
                    const SourceResult b = solve_source(s, 0, PETSC_COMM_WORLD);
                    EXPECT_NEAR(b.error_l2, a.error_l2, 1e-9 * a.error_l2 + 1e-13);
                    EXPECT_NEAR(b.error_max, a.error_max, 1e-9 * a.error_max + 1e-13);
                    EXPECT_EQ(a.harmonic, b.harmonic);
                }
}

// With variable weights, the composed K = W d P W^-1 d^T W + d^T W d equals
// W_k times DecLib's weighted Hodge Laplacian, and the weighted harmonic
// forms lie in its kernel.
TEST(Coefficient, WeightedOperatorsAgree)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& c : boundary_sets(n))
            for (int k = 0; k <= n; ++k)
                for (auto o : test::orientations()) {
                    ProblemSpec s = spec_for(n, k, o, GridMapping::straight_on_primal(), c.bc);
                    if (n == 3) s.mesh.cells.assign(3, 6);
                    const int ks = o == Orientation::Straight ? k : n - k;
                    set_smooth(s, physics_for(n, ks), true);
                    s.validate();
                    SCOPED_TRACE(test::label(s));
                    const auto Pb = DiscreteProblem::build(s, 0, PETSC_COMM_WORLD);
                    Mat A = assemble_primal(*Pb, PrimalOperator::DecLib);
                    Mat B = assemble_primal(*Pb, PrimalOperator::Composed);
                    EXPECT_LT(mat_rel_diff(A, B), 1e-13);
                    // Symmetric.
                    Mat T;
                    MatTranspose(A, MAT_INITIAL_MATRIX, &T);
                    EXPECT_LT(mat_rel_diff(A, T), 1e-13);
                    MatDestroy(&T);
                    if (!Pb->harmonic.empty()) {
                        declib::Form x = Pb->V->zeros(), b = Pb->V->zeros();
                        if (Pb->has_essential_dofs()) declib::apply_essential(*Pb->V, A, x, b);
                        Real knorm;
                        MatNorm(A, NORM_INFINITY, &knorm);
                        for (const auto& h : Pb->harmonic) {
                            declib::Form y = Pb->V0->zeros();
                            MatMult(A, h.global_vec(), y.global_vec());
                            EXPECT_LT(y.norm_max(), 1e-10 * knorm * h.norm_max());
                        }
                        for (std::size_t i = 0; i < Pb->harmonic.size(); ++i)
                            for (std::size_t j = 0; j < Pb->harmonic.size(); ++j)
                                EXPECT_NEAR(weighted_dot(Pb->w, Pb->harmonic[i], Pb->harmonic[j]), i == j ? 1 : 0,
                                            1e-10);
                    }
                    MatDestroy(&A);
                    MatDestroy(&B);
                }
}

// Order 2 for smooth weights over dimension, degree, orientation, boundary
// conditions and formulation (diagonal tensors where the slot allows).
TEST(Coefficient, ConvergenceMatrix)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& c : boundary_sets(n))
            for (int k = 0; k <= n; ++k)
                for (auto o : test::orientations())
                    for (auto f : {Formulation::Primal, Formulation::Mixed}) {
                        if (f == Formulation::Mixed && k == 0) continue;
                        if (n == 3 && f == Formulation::Mixed) continue; // primal == mixed is checked in 1D/2D
                        const int ks = o == Orientation::Straight ? k : n - k;
                        std::vector<Physics> physics{physics_for(n, ks)};
                        if (n == 2 && ks == 1) physics.push_back(Physics::Electromagnetics);
                        for (Physics ph : physics) {
                            ProblemSpec s = spec_for(n, k, o, GridMapping::straight_on_primal(), c.bc, f);
                            set_smooth(s, ph, n >= 2);
                            s.validate();
                            SCOPED_TRACE(test::label(s));
                            const RateClass cls = classify(s);
                            // The half-cell class tends to L2 order 3/2 (test_source.cpp). With
                            // weights its boundary data is larger and 16 -> 32 cells is still
                            // pre-asymptotic (2D twisted 2-form, essential, delta u: 1.37, 1.41,
                            // 1.45, 1.47 from 16 to 256 cells), so measure it from 64 cells in 1D/2D.
                            if (cls.half_cells && n <= 2) s.mesh.cells.assign(static_cast<std::size_t>(n), 64);
                            const auto r = convergence_study(s, PETSC_COMM_WORLD);
                            for (const auto& x : r) EXPECT_GT(x.reason, 0);
                            const Real rm = rate_of(r, &SourceResult::error_max);
                            const Real rl = rate_of(r, &SourceResult::error_l2);
                            const Real rd = rate_of(r, &SourceResult::error_l2_d);
                            const Real rs = rate_of(r, &SourceResult::error_l2_delta);
                            PetscPrintf(PETSC_COMM_WORLD,
                                        "  %-9s n=%d k=%d %-8s %-6s %-16s %-10s harm %d  err %.2e  rates max %.2f "
                                        "l2 %.2f d %.2f delta %.2f\n",
                                        c.name, n, k, to_string(o).c_str(), to_string(f).c_str(),
                                        to_string(ph).c_str(),
                                        cls.half_cells ? "half-cells" : (cls.corners ? "corners" : "-"),
                                        r[0].harmonic, (double)r[1].error_l2, (double)rm, (double)rl, (double)rd,
                                        (double)rs);
                            const Real l2_min = cls.half_cells ? 1.4 : 1.7;
                            const Real max_min = (cls.half_cells || cls.corners) ? 0.9 : 1.7;
                            EXPECT_GT(rl, l2_min);
                            EXPECT_GT(rd, l2_min);
                            EXPECT_GT(rs, l2_min);
                            EXPECT_GT(rm, max_min);
                        }
                    }
}

// ---------------------------------------------------------------- eigenproblems

namespace {

ProblemSpec weighted_eigen_spec(int n, int k, Orientation o, const std::vector<AxisBC>& bc, PetscInt cells,
                                Formulation f = Formulation::Primal)
{
    ProblemSpec s = test::make_spec(n, k, o, GridMapping::straight_on_primal(), bc, cells);
    s.problem = ProblemKind::Eigen;
    s.formulation = f;
    s.eigen_count = 6;
    s.levels = 2;
    return s;
}

// Constant weights 2, 3, 7 in the slots of the problem (lower, mass, upper).
void set_constant(ProblemSpec& s)
{
    const int ks = s.orientation == Orientation::Straight ? s.degree : s.dimension - s.degree;
    s.coefficients = {};
    s.coefficients.physics = physics_for(s.dimension, ks);
    const SlotTable t = physical_slots(s.coefficients.physics, s.dimension, ks);
    const Real vals[3] = {2, 3, 7};
    int i = 0;
    for (const auto* slot : {&t.lower, &t.mass, &t.upper}) {
        ++i;
        if (!*slot) continue;
        CoefficientSpec c;
        c.value = vals[i - 1];
        s.coefficients.by_name[(*slot)->name] = {c};
    }
}

} // namespace

// The split spectrum of constant weights: unit weights give the box
// spectrum, and every mode is an eigenform of L_w.
TEST(CoefficientEigen, WeightedExactModes)
{
    std::mt19937 gen(3);
    std::uniform_real_distribution<Real> U(0, 1);
    for (int n = 1; n <= 3; ++n)
        for (const auto& c : boundary_sets(n))
            for (int k = 0; k <= n; ++k) {
                SCOPED_TRACE("n=" + std::to_string(n) + " k=" + std::to_string(k) + " " + c.name);
                const std::vector<Real> L(static_cast<std::size_t>(n), 1.0);
                const auto a = exact_modes(L, c.bc, k, 8);
                const auto b = weighted_exact_modes(L, c.bc, k, 8, 1, 1, 1);
                ASSERT_EQ(a.size(), b.size());
                for (std::size_t i = 0; i < a.size(); ++i) EXPECT_NEAR(a[i].lambda, b[i].lambda, 1e-10 * (1 + a[i].lambda));
                ProblemSpec s = test::make_spec(n, k, Orientation::Straight, GridMapping::straight_on_primal(), c.bc);
                set_constant(s);
                s.validate();
                const auto W = std::make_shared<const Weights>(Weights::build(s, declib::FormType{k, Orientation::Straight}));
                const auto m = weighted_exact_modes(L, c.bc, k, 8, W->constant_value(k - 1), W->constant_value(k),
                                                    W->constant_value(k + 1));
                EXPECT_GE(m.size(), 8u);
                for (const auto& mode : m) {
                    const WeightedExact we(mode.form, W);
                    const std::array<Real, 3> x{U(gen), U(gen), U(gen)};
                    const auto lu = eval(we.laplacian(), n, k, x);
                    const auto u = eval(mode.form.function(), n, k, x);
                    for (std::size_t i = 0; i < u.size(); ++i)
                        EXPECT_NEAR(lu[i], mode.lambda * u[i], 1e-9 * (1 + mode.lambda));
                }
            }
}

// Constant weights against the split exact spectrum: Betti zero modes, order 2.
TEST(CoefficientEigen, ConstantWeights)
{
#ifndef HODGE_HAVE_SLEPC
    GTEST_SKIP() << "built without SLEPc";
#endif
    for (int n = 1; n <= 3; ++n)
        for (const auto& c : boundary_sets(n))
            for (int k = 0; k <= n; ++k)
                for (auto o : test::orientations())
                    for (auto f : {Formulation::Primal, Formulation::Mixed}) {
                        if (f == Formulation::Mixed && (k == 0 || n == 3)) continue;
                        if (n == 3 && std::string(c.name) != "periodic" && std::string(c.name) != "mixed") continue;
                        ProblemSpec s = weighted_eigen_spec(n, k, o, c.bc, n == 3 ? 6 : 16, f);
                        set_constant(s);
                        s.validate();
                        SCOPED_TRACE(test::label(s));
                        const auto r = eigen_study(s, PETSC_COMM_WORLD);
                        Real worst_rate = 10, worst_err = 0, worst_sub = 0, worst_sub_rate = 10;
                        for (const auto& x : r) {
                            EXPECT_EQ(x.zero_modes, x.harmonic);
                            EXPECT_GE(x.converged, static_cast<int>(x.exact.size()));
                            for (std::size_t i = 0; i < x.exact.size(); ++i) {
                                worst_err = std::max(worst_err, x.eigenvalue_error(i));
                                worst_sub = std::max(worst_sub, x.subspace_error[i]);
                            }
                        }
                        for (std::size_t i = 0; i < r[0].exact.size(); ++i) {
                            if (r[0].exact[i] > 0) worst_rate = std::min(worst_rate, eigen_rates(r, i)[0]);
                            // Eigenspaces that mix components converge at order 2; the rest are exact.
                            if (r[0].subspace_error[i] > 1e-8)
                                worst_sub_rate = std::min(
                                    worst_sub_rate, eigen_rates(r, i, &EigenResult::subspace_error)[0]);
                        }
                        PetscPrintf(PETSC_COMM_WORLD,
                                    "  %-9s n=%d k=%d %-8s %-6s betti %d modes %zu  max rel err %.2e  min rate %.2f  "
                                    "subspace %.1e (rate %.2f)\n",
                                    c.name, n, k, to_string(o).c_str(), to_string(f).c_str(), r[0].harmonic,
                                    r[0].exact.size(), (double)worst_err, (double)worst_rate, (double)worst_sub,
                                    (double)worst_sub_rate);
                        EXPECT_GT(worst_rate, 1.8);
                        EXPECT_GT(worst_sub_rate, 1.8);
                        EXPECT_LT(worst_err, 0.3);
                    }
}

// Variable weights: no exact spectrum; each level against the next
// (self-convergence), smooth and layered coefficients, Betti zero modes.
TEST(CoefficientEigen, VariableWeightsSelfConverge)
{
#ifndef HODGE_HAVE_SLEPC
    GTEST_SKIP() << "built without SLEPc";
#endif
    for (int n = 1; n <= 2; ++n)
        for (const auto& c : boundary_sets(n))
            for (int k = 0; k <= n; ++k)
                for (auto o : test::orientations())
                    for (const char* kind : {"trig", "layers"}) {
                        // Self-convergence needs finer grids than exact references: the
                        // rates are measured between 32/64/128 (2D) and 64/128/256 (1D) cells,
                        // where near-degenerate eigenvalues have separated.
                        ProblemSpec s = weighted_eigen_spec(n, k, o, c.bc, n == 1 ? 32 : 16);
                        s.levels = 4;
                        const int ks = o == Orientation::Straight ? k : n - k;
                        if (std::string(kind) == "trig") {
                            set_smooth(s, physics_for(n, ks), n >= 2);
                        } else {
                            s.coefficients = {};
                            s.coefficients.physics = physics_for(n, ks);
                            int seed = 0;
                            for (const auto& name : allowed_names(s.coefficients.physics, n, k, o)) {
                                const std::string v = seed++ % 2 ? "1,4" : "5,1";
                                s.coefficients.by_name[name] = {
                                    CoefficientSpec::parse("layers:" + std::to_string(n - 1) + ":0.5:" + v)};
                            }
                        }
                        s.validate();
                        SCOPED_TRACE(test::label(s));
                        const auto r = eigen_study(s, PETSC_COMM_WORLD);
                        ASSERT_EQ(r.size(), 4u);
                        for (const auto& x : r) EXPECT_EQ(x.zero_modes, x.harmonic);
                        EXPECT_FALSE(has_references(r.back()));
                        // Rate of |lambda_j - lambda_{j+1}| between the two finest pairs.
                        const std::vector<EigenResult> pair(r.begin() + 1, r.end() - 1);
                        Real worst = 10;
                        for (std::size_t i = 0; i < pair[0].exact.size(); ++i)
                            if (pair[0].exact[i] > 0) worst = std::min(worst, eigen_rates(pair, i)[0]);
                        PetscPrintf(PETSC_COMM_WORLD, "  %-9s n=%d k=%d %-8s %-6s betti %d  min rate %.2f\n", c.name, n,
                                    k, to_string(o).c_str(), kind, r[0].harmonic, (double)worst);
                        EXPECT_GT(worst, 1.8);
                    }
}
