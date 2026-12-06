// The source problem: harmonic forms, operator and formulation cross-checks,
// and the convergence matrix over dimension, degree, orientation, grid
// mapping, boundary conditions and formulation, with inhomogeneous data.
#include <bit>
#include <cmath>
#include <cstdio>

#include <declib/operators/derived.hpp>
#include <declib/operators/essential.hpp>
#include <declib/operators/exterior_derivative.hpp>
#include <declib/operators/hodge_star.hpp>

#include "common.hpp"
#include "hodge/assembly.hpp"

using namespace hodge;

namespace {

const AxisBC P = AxisBC::periodic(), EE = AxisBC::both(BCKind::Essential), NN = AxisBC::both(BCKind::Natural),
             EN{BCKind::Essential, BCKind::Natural}, NE{BCKind::Natural, BCKind::Essential};

struct Case {
    const char* name;
    std::vector<AxisBC> bc;
};

// Boundary sets of the convergence matrix: periodic, essential, natural and
// one per-face mix.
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

// Max-norm difference of two forms of the same space.
Real diff_max(const declib::Form& a, const declib::Form& b)
{
    declib::Form e = a.copy();
    e.axpy(-1, b);
    return e.norm_max();
}

PetscInt coarse_cells(int n) { return n == 3 ? 8 : 16; }

ProblemSpec spec_for(int n, int k, Orientation o, const GridMapping& m, const std::vector<AxisBC>& bc,
                     Formulation f = Formulation::Primal, BoundaryData data = BoundaryData::Inhomogeneous)
{
    ProblemSpec s = test::make_spec(n, k, o, m, bc, coarse_cells(n));
    s.formulation = f;
    s.boundary_data = data;
    s.levels = 2;
    s.validate();
    return s;
}

// The observed rate of @p member between the two levels, or 2 when the
// error vanishes (the solved form has no such derivative).
Real rate_of(const std::vector<SourceResult>& r, Real SourceResult::*member)
{
    if (r[0].*member == 0 && r[1].*member == 0) return 2;
    return observed_rates(r, member)[0];
}

// Boundary cells of the dual complex are half cells (quarter cells at
// corners), and the diagonal Hodge star places each one at its primal
// partner on the boundary. Two consequences show with nonzero data:
//  - half_cells: a dual-hosted form with data on its extended dual boundary
//    cells. Its half-cell values are first-order approximations of the
//    half-cell integrals, so L2 rates fall to 3/2 and max rates to 1.
//  - corners: a primal-hosted k-form (k >= 1) with natural data on two or
//    more axes. The quarter dual cells of *u and *du at corners give a
//    first-order max-norm error; L2 rates stay at 2.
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

// The weighted-orthogonal projection of x off the harmonic forms.
void remove_harmonic(const DiscreteProblem& P, declib::Form& x)
{
    for (const auto& h : P.harmonic) x.axpy(-weighted_dot(P.w, h, x), h);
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

} // namespace

// The harmonic basis has the dimension of the cohomology (the coefficient of
// t^k in the product of the per-axis Poincare polynomials) and lies in the
// kernel of the assembled operator.
TEST(Source, HarmonicFormsSpanTheKernel)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& c : boundary_sets(n))
            for (int k = 0; k <= n; ++k)
                for (auto o : test::orientations())
                    for (const auto& m : test::mappings()) {
                        const auto spec = spec_for(n, k, o, m, c.bc);
                        SCOPED_TRACE(test::label(spec));
                        const auto Pb = DiscreteProblem::build(spec, 0, PETSC_COMM_WORLD);
                        // Expected count: product of (1 + t) per periodic axis, 1 per
                        // natural axis, t per essential axis, 0 per mixed axis.
                        std::vector<int> poly{1};
                        for (const auto& b : Pb->solve_boundary) {
                            std::vector<int> next(poly.size() + 1, 0);
                            for (std::size_t i = 0; i < poly.size(); ++i) {
                                if (b.is_periodic()) {
                                    next[i] += poly[i];
                                    next[i + 1] += poly[i];
                                } else if (b.low != b.high) {
                                } else if (b.low == BCKind::Natural) {
                                    next[i] += poly[i];
                                } else {
                                    next[i + 1] += poly[i];
                                }
                            }
                            poly = next;
                        }
                        const int kk = Pb->exact.degree();
                        EXPECT_EQ(static_cast<int>(Pb->harmonic.size()), poly[static_cast<std::size_t>(kk)]);
                        if (Pb->harmonic.empty()) continue;
                        Mat K = assemble_primal(*Pb, PrimalOperator::DecLib);
                        declib::Form x = Pb->V->zeros(), b = Pb->V->zeros();
                        if (Pb->has_essential_dofs()) declib::apply_essential(*Pb->V, K, x, b);
                        Real knorm;
                        MatNorm(K, NORM_INFINITY, &knorm);
                        for (const auto& h : Pb->harmonic) {
                            declib::Form y = Pb->V0->zeros();
                            MatMult(K, h.global_vec(), y.global_vec());
                            EXPECT_LT(y.norm_max(), 1e-11 * knorm * h.norm_max());
                        }
                        MatDestroy(&K);
                    }
}

// The hand-built K = W d P W^-1 d^T W + d^T W d equals W times DecLib's
// Hodge Laplacian: DecLib's codifferential is the exact adjoint of d.
TEST(Source, ComposedOperatorMatchesDecLib)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& c : boundary_sets(n))
            for (int k = 0; k <= n; ++k)
                for (auto o : test::orientations())
                    for (const auto& m : test::mappings()) {
                        const auto spec = spec_for(n, k, o, m, c.bc);
                        SCOPED_TRACE(test::label(spec));
                        const auto Pb = DiscreteProblem::build(spec, 0, PETSC_COMM_WORLD);
                        Mat A = assemble_primal(*Pb, PrimalOperator::DecLib);
                        Mat B = assemble_primal(*Pb, PrimalOperator::Composed);
                        EXPECT_LT(mat_rel_diff(A, B), 1e-13);
                        MatDestroy(&A);
                        MatDestroy(&B);
                    }
}

// The natural data of a dual-hosted solution reach the right-hand side
// through declib::LinearSolver's lift: K(lift) and the u row of the mixed
// operator applied to (sigma_lift, u_lift) equal W_k (delta_w d lift) and
// W_k (delta_w d lift + d sigma_lift), the affine parts written out by hand.
TEST(Source, NaturalDataLiftMatchesTheAffineParts)
{
    int lifted = 0, mixed = 0;
    for (int n = 1; n <= 3; ++n)
        for (int k = 0; k < n; ++k)
            for (auto o : test::orientations())
                for (const auto& m : test::mappings()) {
                    const auto spec = spec_for(n, k, o, m, std::vector<AxisBC>(static_cast<std::size_t>(n), EE));
                    SCOPED_TRACE(test::label(spec));
                    const auto Pb = DiscreteProblem::build(spec, 0, PETSC_COMM_WORLD);
                    // Essential faces of a dual-hosted form use its dual boundary cells.
                    if (!Pb->u_natural && !Pb->sigma_natural) continue;
                    ++lifted;
                    const auto d = declib::ExteriorDerivative::create(Pb->V0);
                    declib::Form lift = Pb->V->zeros();
                    Pb->set_natural_data(lift);
                    declib::Form want = Pb->V0->zeros();
                    if (Pb->V_high) want = (*declib::codifferential(Pb->V_high, Pb->materials))((*d)(lift));
                    VecPointwiseMult(want.global_vec(), want.global_vec(), Pb->w);
                    const Real scale = std::max<Real>(want.norm_max(), 1);
                    for (auto op : {PrimalOperator::DecLib, PrimalOperator::Composed}) {
                        const declib::Form got = (*primal_operator(*Pb, op))(lift);
                        EXPECT_LT(diff_max(got, want), 1e-12 * scale) << to_string(op);
                    }
                    if (!Pb->V_low) continue; // k = 0 has no mixed form
                    // Mixed: sigma carries tr delta u as natural data too.
                    const auto A = mixed_operator(*Pb);
                    declib::MultiForm x = A->domain()->zeros();
                    x[1] = lift.copy();
                    if (Pb->sigma_natural) {
                        Pb->sigma_natural->apply(x[0]);
                        declib::Form sl = Pb->V_low->zeros();
                        Pb->sigma_natural->apply(sl);
                        declib::Form ds = (*declib::ExteriorDerivative::create(Pb->V_low))(sl);
                        VecPointwiseMult(ds.global_vec(), ds.global_vec(), Pb->w);
                        want.axpy(1, ds);
                        // The primal formulation keeps it as the affine part a_dsigma.
                        ASSERT_TRUE(Pb->a_dsigma.has_value());
                    }
                    if (Pb->sigma_natural) ++mixed;
                    const declib::MultiForm y = (*A)(x);
                    EXPECT_LT(diff_max(y[1], want), 1e-12 * std::max<Real>(want.norm_max(), 1));
                    EXPECT_LT(y[0].norm_max(), 1e-12 * scale); // W_{k-1} and D^T W_k read no boundary data
                }
    EXPECT_GT(lifted, 0);
    EXPECT_GT(mixed, 0);
}

// Primal and mixed formulations give the same solution, and so do the
// matrix-free and composed variants of the primal one.
TEST(Source, FormulationsAgree)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& c : boundary_sets(n))
            for (int k = 1; k <= n; ++k)
                for (auto o : test::orientations())
                    for (const auto& m : test::mappings()) {
                        auto spec = spec_for(n, k, o, m, c.bc);
                        SCOPED_TRACE(test::label(spec));
                        const auto primal = solve_source(spec, 0, PETSC_COMM_WORLD);
                        spec.formulation = Formulation::Mixed;
                        const auto mixed = solve_source(spec, 0, PETSC_COMM_WORLD);
                        EXPECT_GT(primal.reason, 0);
                        EXPECT_GT(mixed.reason, 0);
                        EXPECT_NEAR(primal.error_l2, mixed.error_l2, 1e-8 * primal.error_l2 + 1e-12);
                        EXPECT_NEAR(primal.error_l2_delta, mixed.error_l2_delta, 1e-7 * primal.error_l2_delta + 1e-10);
                        if (n == 2 && k == 1) {
                            spec.formulation = Formulation::Primal;
                            spec.primal_operator = PrimalOperator::Composed;
                            const auto composed = solve_source(spec, 0, PETSC_COMM_WORLD);
                            EXPECT_NEAR(primal.error_l2, composed.error_l2, 1e-8 * primal.error_l2 + 1e-12);
                            spec.primal_operator = PrimalOperator::DecLib;
                            spec.matrix_free = true;
                            const auto mf = solve_source(spec, 0, PETSC_COMM_WORLD);
                            EXPECT_GT(mf.reason, 0);
                            EXPECT_NEAR(primal.error_l2, mf.error_l2, 1e-7 * primal.error_l2 + 1e-12);
                        }
                    }
}

// A straight form under one grid mapping and a twisted form under the other
// live on the same cells with the same operators: the results coincide.
TEST(Source, MappingsAgree)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& c : boundary_sets(n))
            for (int k = 0; k <= n; ++k) {
                const auto a = spec_for(n, k, Orientation::Straight, GridMapping::straight_on_primal(), c.bc);
                const auto b = spec_for(n, k, Orientation::Twisted, GridMapping::twisted_on_primal(), c.bc);
                SCOPED_TRACE(test::label(a));
                const auto ra = solve_source(a, 0, PETSC_COMM_WORLD);
                const auto rb = solve_source(b, 0, PETSC_COMM_WORLD);
                EXPECT_EQ(ra.dofs, rb.dofs);
                EXPECT_EQ(ra.harmonic, rb.harmonic);
                EXPECT_NEAR(ra.error_l2, rb.error_l2, 1e-8 * ra.error_l2 + 1e-12);
                EXPECT_NEAR(ra.error_max, rb.error_max, 1e-8 * ra.error_max + 1e-12);
            }
}

// Under the Hodge star, the twisted k-form problem is the straight
// (n-k)-form problem with the dual conditions: the operators, the boundary
// data and the harmonic forms correspond exactly. Given the starred source,
// the starred solution is the conjugate solution to solver tolerance. When
// the plan solves both for the same form, the two problems coincide.
TEST(Source, TwistedIsStarOfStraight)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& c : boundary_sets(n))
            for (int k = 0; k <= n; ++k)
                for (const auto& m : test::mappings()) {
                    const auto tw = spec_for(n, k, Orientation::Twisted, m, c.bc);
                    std::vector<AxisBC> dual_bc;
                    for (const auto& b : c.bc) dual_bc.push_back(AxisBC{hodge_dual(b.low), hodge_dual(b.high)});
                    const auto st = spec_for(n, n - k, Orientation::Straight, m, dual_bc);
                    SCOPED_TRACE(test::label(tw));
                    const ManufacturedForm u = ManufacturedForm::exact_solution(tw);
                    const auto Pt = DiscreteProblem::build(tw, 0, PETSC_COMM_WORLD, u);
                    const auto Ps = DiscreteProblem::build(st, 0, PETSC_COMM_WORLD, u.star());
                    const bool same = Pt->plan.solve_type == Ps->plan.solve_type;
                    std::optional<declib::Form> star_sol;
                    if (!same) {
                        // The source of the straight problem: the star of the twisted one.
                        const auto star = declib::HodgeStar::create(Pt->V0);
                        declib::Form f = (*star)(*Pt->source);
                        VecCopy(f.global_vec(), Ps->source->global_vec());
                        star_sol.emplace((*star)(*Pt->solution));
                    }
                    const declib::Form& ref = same ? *Pt->solution : *star_sol;
                    // The two exact forms agree up to the sign of the double star.
                    const Real sign = weighted_dot(Ps->w, ref, *Ps->solution) > 0 ? 1 : -1;
                    std::optional<declib::Form> xt, xs;
                    const auto rt = solve_discrete(*Pt, PETSC_COMM_WORLD, "hodge_", &xt);
                    const auto rs = solve_discrete(*Ps, PETSC_COMM_WORLD, "hodge_", &xs);
                    ASSERT_GT(rt.reason, 0);
                    ASSERT_GT(rs.reason, 0);
                    EXPECT_EQ(Pt->harmonic.size(), Ps->harmonic.size());
                    remove_harmonic(*Pt, *xt);
                    remove_harmonic(*Ps, *xs);
                    declib::Form y = same ? xt->copy() : (*declib::HodgeStar::create(Pt->V0))(*xt);
                    Vec diff;
                    VecDuplicate(xs->global_vec(), &diff);
                    VecWAXPY(diff, -sign, y.global_vec(), xs->global_vec());
                    PetscReal dn, xn;
                    VecNorm(diff, NORM_INFINITY, &dn);
                    VecNorm(xs->global_vec(), NORM_INFINITY, &xn);
                    VecDestroy(&diff);
                    EXPECT_LT(dn, 1e-8 * xn) << (same ? "same solved form" : "starred");
                }
}

// The convergence matrix. The discrete L2 errors of u, du and delta u and
// the max-norm error of u converge at second order, except for the two
// boundary-cell effects described at RateClass.
TEST(Source, ConvergenceMatrix)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto& c : boundary_sets(n))
            for (int k = 0; k <= n; ++k)
                for (auto o : test::orientations())
                    for (const auto& m : test::mappings())
                        for (auto f : {Formulation::Primal, Formulation::Mixed}) {
                            if (f == Formulation::Mixed && k == 0) continue;
                            const auto spec = spec_for(n, k, o, m, c.bc, f);
                            SCOPED_TRACE(test::label(spec));
                            const RateClass cls = classify(spec);
                            const auto r = convergence_study(spec, PETSC_COMM_WORLD);
                            for (const auto& x : r) EXPECT_GT(x.reason, 0);
                            const Real rm = rate_of(r, &SourceResult::error_max);
                            const Real rl = rate_of(r, &SourceResult::error_l2);
                            const Real rd = rate_of(r, &SourceResult::error_l2_d);
                            const Real rs = rate_of(r, &SourceResult::error_l2_delta);
                            PetscPrintf(PETSC_COMM_WORLD,
                                        "  %-9s n=%d k=%d %-8s %-18s %-6s %-10s harm %d  err %.2e  rates max %.2f "
                                        "l2 %.2f d %.2f delta %.2f\n",
                                        c.name, n, k, to_string(o).c_str(), to_string(m).c_str(),
                                        to_string(f).c_str(),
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
