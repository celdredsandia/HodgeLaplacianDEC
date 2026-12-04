#include "hodge/discrete_problem.hpp"

#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>

#include <declib/operators/derived.hpp>
#include <declib/operators/exterior_derivative.hpp>
#include <declib/operators/hodge_star.hpp>
#include <declib/operators/pairing.hpp>

#include <petscksp.h>

#include "hodge/form_basis.hpp"

namespace hodge {

namespace {

void check(PetscErrorCode ierr)
{
    if (ierr) throw std::runtime_error("PETSc error " + std::to_string(static_cast<int>(ierr)));
}

// The sign in delta = c star d star on k-forms in n dimensions.
Real codifferential_sign(int n, int k) { return ((n * (k + 1) + 1) % 2 == 0) ? 1 : -1; }

// A constant form dx^A (component A equal to 1).
ManufacturedForm constant_form(int n, unsigned mask)
{
    ManufacturedForm c(n, degree_of(mask));
    TrigTerm t;
    t.phase = {std::numbers::pi / 2, std::numbers::pi / 2, std::numbers::pi / 2};
    c.add(component_index(n, mask), t);
    return c;
}

// The affine part of c star d star on a form whose star has natural data:
// z holds the data on its boundary cells and zero owned values.
// With weights, the outer star is the material star of 1/w_{k-1} (lower).
declib::Form affine_codifferential(const declib::Form& z, int n, int k, const declib::MaterialPtr& lower)
{
    const auto d = declib::ExteriorDerivative::create(z.space_ptr());
    const auto s = declib::HodgeStar::create(d->range(), declib::HodgeScheme::Diagonal,
                                             lower ? lower->reciprocal() : nullptr);
    declib::Form dz = (*d)(z);
    declib::Form r = (*s)(dz);
    check(VecScale(r.global_vec(), codifferential_sign(n, k)));
    return r;
}

} // namespace

namespace {

// Correct the constant form h to a weighted harmonic form h + D phi with
// P D^T W_k (h + D phi) = 0: MINRES on (P D^T W_k D P + I - P) phi = -P D^T W_k h.
void weighted_harmonic(const DiscreteProblem& P, declib::Form& h)
{
    Mat D = declib::ExteriorDerivative::create(P.V_low)->assemble(MATAIJ);
    Mat F, K;
    check(MatDuplicate(D, MAT_COPY_VALUES, &F));
    check(MatDiagonalScale(F, P.w, nullptr));
    check(MatTransposeMatMult(D, F, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &K));
    check(MatDiagonalScale(K, P.p_low, P.p_low));
    Vec q, b, phi, t;
    check(VecDuplicate(P.p_low, &q));
    check(VecSet(q, 1));
    check(VecAXPY(q, -1, P.p_low));
    check(MatDiagonalSet(K, q, ADD_VALUES));
    check(VecDuplicate(P.p_low, &b));
    check(VecDuplicate(P.p_low, &phi));
    check(VecDuplicate(P.w, &t));
    check(VecPointwiseMult(t, P.w, h.global_vec()));
    check(MatMultTranspose(D, t, b));
    check(VecPointwiseMult(b, b, P.p_low));
    check(VecScale(b, -1));
    KSP ksp;
    PC pc;
    check(KSPCreate(PetscObjectComm(reinterpret_cast<PetscObject>(K)), &ksp));
    check(KSPSetOptionsPrefix(ksp, "hodge_harmonic_"));
    check(KSPSetOperators(ksp, K, K));
    // MINRES: the system is singular (D P vanishes on closed forms) but consistent.
    check(KSPSetType(ksp, KSPMINRES));
    check(KSPGetPC(ksp, &pc));
    check(PCSetType(pc, PCJACOBI));
    check(KSPSetTolerances(ksp, 1e-12, 1e-50, PETSC_DETERMINE, 100000));
    check(KSPSetFromOptions(ksp));
    Real b0;
    check(VecNorm(b, NORM_2, &b0));
    check(KSPSolve(ksp, b, phi));
    check(MatMultAdd(D, phi, h.global_vec(), h.global_vec()));
    // Check the harmonic condition directly.
    check(VecPointwiseMult(t, P.w, h.global_vec()));
    check(MatMultTranspose(D, t, b));
    check(VecPointwiseMult(b, b, P.p_low));
    Real r;
    check(VecNorm(b, NORM_2, &r));
    if (r > 1e-8 * b0) {
        KSPConvergedReason reason;
        check(KSPGetConvergedReason(ksp, &reason));
        throw std::runtime_error("weighted harmonic forms: MINRES left |P D^T W h| = " + std::to_string(r) +
                                 " of " + std::to_string(b0) + " (reason " + std::to_string(static_cast<int>(reason)) +
                                 ")");
    }
    check(KSPDestroy(&ksp));
    for (Vec* v : {&q, &b, &phi, &t}) check(VecDestroy(v));
    for (Mat* a : {&D, &F, &K}) check(MatDestroy(a));
}

} // namespace

Vec inner_product_weights(const declib::FormSpace& space) { return inner_product_weights(space, nullptr); }

Vec inner_product_weights(const declib::FormSpace& space, declib::MaterialPtr material)
{
    const auto self = space.shared_from_this();
    const auto M = declib::HodgeStar::create(self, declib::HodgeScheme::Diagonal, std::move(material));
    // The star is diagonal: its matrix applied to ones is its diagonal.
    declib::Form ones = self->zeros();
    ones.fill(1);
    declib::Form m = (*M)(ones);
    Vec w = declib::TopologicalPairing::signs(space);
    check(VecPointwiseMult(w, w, m.global_vec()));
    return w;
}

Real weighted_dot(Vec w, const declib::Form& a, const declib::Form& b)
{
    Vec t;
    check(VecDuplicate(w, &t));
    check(VecPointwiseMult(t, w, a.global_vec()));
    PetscScalar r;
    check(VecDot(t, b.global_vec(), &r));
    check(VecDestroy(&t));
    return PetscRealPart(r);
}

std::vector<unsigned> harmonic_masks(const std::vector<AxisBC>& boundary, int k)
{
    const int n = static_cast<int>(boundary.size());
    unsigned must = 0, never = 0;
    for (int a = 0; a < n; ++a) {
        const AxisBC& b = boundary[a];
        if (b.is_periodic()) continue;
        if (b.low != b.high) return {}; // a mixed axis has no cohomology
        (b.low == BCKind::Essential ? must : never) |= 1u << a;
    }
    std::vector<unsigned> out;
    for (unsigned A : basis_masks(n, k))
        if ((A & must) == must && (A & never) == 0) out.push_back(A);
    return out;
}

DiscreteProblem::~DiscreteProblem()
{
    VecDestroy(&w);
    VecDestroy(&w_low);
    VecDestroy(&w_high);
    VecDestroy(&p_low);
}

std::unique_ptr<DiscreteProblem> DiscreteProblem::build(const ProblemSpec& spec, int level, MPI_Comm comm,
                                                        const std::optional<ManufacturedForm>& exact_u)
{
    return build(spec, level, comm, *make_mesh_factory(spec), exact_u);
}

std::unique_ptr<DiscreteProblem> DiscreteProblem::build(const ProblemSpec& spec, int level, MPI_Comm comm,
                                                        const MeshFactory& mesh,
                                                        const std::optional<ManufacturedForm>& exact_u)
{
    auto P = std::make_unique<DiscreteProblem>();
    P->spec = spec;
    P->level = level;
    P->manifold = mesh.build(spec, level, comm);
    P->h = mesh.mesh_size(spec, level);
    P->plan = plan_boundary_conditions(spec, mesh);
    const BCPlan& plan = P->plan;
    const auto& M = *P->manifold;
    const int n = spec.dimension;

    const ManufacturedForm u = exact_u ? *exact_u : ManufacturedForm::exact_solution(spec);
    P->exact = plan.hodge_dual ? u.star() : u;
    const ManufacturedForm& w = P->exact;
    const int k = w.degree();
    P->weights = std::make_shared<const Weights>(Weights::build(spec, plan.solve_type));
    P->materials = P->weights->materials(M);
    const WeightedExact we = P->weighted_exact();
    const auto& mat = P->materials;

    P->solve_boundary = spec.boundary;
    if (plan.hodge_dual)
        for (auto& b : P->solve_boundary) b = AxisBC{hodge_dual(b.low), hodge_dual(b.high)};

    // Spaces. Essential conditions carry the exact solution as their value.
    P->V0 = M.space(plan.solve_type);
    std::vector<declib::EssentialCondition> conditions;
    for (const auto& f : plan.faces)
        if (f.mechanism == Mechanism::EssentialDofs)
            conditions.push_back(declib::EssentialCondition{f.region, w.function(), w.field_kind()});
    P->V = conditions.empty() ? P->V0 : P->V0->with_essential(conditions);
    const auto o = plan.solve_type.orientation;
    if (k > 0) P->V_low = M.space(k - 1, o);
    if (k < n) P->V_high = M.space(k + 1, o);

    P->w = inner_product_weights(*P->V0, mat[k]);
    if (P->V_low) {
        P->w_low = inner_product_weights(*P->V_low, mat[k - 1]);
        declib::Form ones = P->V_low->zeros();
        ones.fill(1);
        check(VecDuplicate(ones.global_vec(), &P->p_low));
        check(VecCopy(ones.global_vec(), P->p_low));
        for (const auto& c : conditions) {
            IS is = P->V_low->boundary_indices(c.region);
            check(VecISSet(P->p_low, is, 0));
            check(ISDestroy(&is));
        }
    }
    if (P->V_high) P->w_high = inner_product_weights(*P->V_high, mat[k + 1]);

    // Non-smooth weights (layers, box, checkpoint) have no manufactured
    // forcing or weighted boundary data: such problems are eigen problems,
    // whose data are homogeneous, so those parts stay zero.
    const bool data = P->weights->smooth();
    P->source.emplace(data ? P->V0->from_function(we.laplacian(), w.field_kind()) : P->V0->zeros());
    P->solution.emplace(P->V0->from_function(w.function(), w.field_kind()));

    // Boundary data that the operators read from boundary cells.
    bool implicit_natural = false, dual_cells = false;
    for (const auto& f : plan.faces) {
        implicit_natural = implicit_natural || f.mechanism == Mechanism::ImplicitNatural;
        dual_cells = dual_cells || f.mechanism == Mechanism::DualBoundaryCells;
    }
    if (data && implicit_natural && k > 0) {
        // tr *(w_k u) on the boundary cells of *_w u.
        const auto star = declib::HodgeStar::create(P->V0);
        const auto su = we.star();
        declib::Form z = star->range()->zeros();
        for (const auto& f : plan.faces)
            if (f.mechanism == Mechanism::ImplicitNatural)
                z.set_boundary_values(f.region, su, we.field_kind(n - k));
        P->a_sigma.emplace(affine_codifferential(z, n, k, mat[k - 1]));
    }
    if (data && implicit_natural && k < n) {
        // tr *(w_{k+1} du) on the boundary cells of *_w du.
        const auto star = declib::HodgeStar::create(P->V_high);
        const auto sdu = we.star_d();
        declib::Form z = star->range()->zeros();
        for (const auto& f : plan.faces)
            if (f.mechanism == Mechanism::ImplicitNatural)
                z.set_boundary_values(f.region, sdu, we.field_kind(n - k - 1));
        P->a_delta.emplace(affine_codifferential(z, n, k + 1, mat[k]));
    }
    if (dual_cells && k < n) {
        // The tangential trace of u on its own extended dual cells.
        declib::Form lift = P->V0->zeros();
        for (const auto& f : plan.faces)
            if (f.mechanism == Mechanism::DualBoundaryCells)
                lift.set_boundary_values(f.region, w.function(), w.field_kind());
        P->a_du.emplace((*declib::ExteriorDerivative::create(P->V0))(lift));
    }
    if (data && k > 0) {
        // tr delta u: on the (k-1)-dofs of essential regions, or on the
        // extended dual boundary cells of sigma.
        const auto dw = we.codifferential();
        const auto dkind = we.field_kind(k - 1);
        if (!conditions.empty()) {
            declib::Form g = P->V_low->from_function(dw, dkind);
            Vec t;
            check(VecDuplicate(P->p_low, &t));
            check(VecPointwiseMult(t, P->p_low, g.global_vec()));
            check(VecAXPY(g.global_vec(), -1, t)); // (1 - P) g
            check(VecDestroy(&t));
            P->sigma_bc.emplace(std::move(g));
        }
        if (dual_cells) {
            declib::Form lift = P->V_low->zeros();
            for (const auto& f : plan.faces)
                if (f.mechanism == Mechanism::DualBoundaryCells)
                    lift.set_boundary_values(f.region, dw, dkind);
            P->a_dsigma.emplace((*declib::ExteriorDerivative::create(P->V_low))(lift));
        }
    }
    if (P->a_sigma || P->a_du || P->a_delta || P->sigma_bc || P->a_dsigma) {
        declib::Form a = P->V0->zeros();
        if (P->a_sigma) {
            declib::Form s = P->a_sigma->copy();
            check(VecPointwiseMult(s.global_vec(), s.global_vec(), P->p_low));
            a.axpy(1, (*declib::ExteriorDerivative::create(P->V_low))(s));
        }
        if (P->sigma_bc) a.axpy(1, (*declib::ExteriorDerivative::create(P->V_low))(*P->sigma_bc));
        if (P->a_dsigma) a.axpy(1, *P->a_dsigma);
        if (P->a_du) a.axpy(1, (*declib::codifferential(P->V_high, mat))(*P->a_du));
        if (P->a_delta) a.axpy(1, *P->a_delta);
        P->a_laplacian.emplace(std::move(a));
    }

    // Harmonic forms: constant forms dx^A, already orthogonal without a
    // variable mass weight; otherwise corrected to weighted harmonic forms.
    std::vector<declib::Form> h0;
    for (unsigned A : harmonic_masks(P->solve_boundary, k)) {
        const ManufacturedForm c = constant_form(n, A);
        h0.push_back(P->V0->from_function(c.function(), c.field_kind()));
    }
    const bool correct = !h0.empty() && k > 0 && !P->weights->constant(k);
    Vec w1 = nullptr;
    if (correct && k == n) w1 = inner_product_weights(*P->V0);
    for (auto& hf : h0) {
        if (correct && k == n) {
            // D h = 0 holds for every n-form, and W h = W_1 h0 makes
            // P D^T W h = P D^T W_1 h0 = 0: h = W^{-1} W_1 h0, pointwise.
            check(VecPointwiseMult(hf.global_vec(), hf.global_vec(), w1));
            check(VecPointwiseDivide(hf.global_vec(), hf.global_vec(), P->w));
        } else if (correct) {
            weighted_harmonic(*P, hf);
        }
        for (const auto& q : P->harmonic) hf.axpy(-weighted_dot(P->w, q, hf), q);
        const Real nrm = std::sqrt(weighted_dot(P->w, hf, hf));
        check(VecScale(hf.global_vec(), 1 / nrm));
        P->harmonic.push_back(std::move(hf));
    }
    check(VecDestroy(&w1));
    return P;
}

bool DiscreteProblem::has_essential_dofs() const { return !V->essential_conditions().empty(); }

void DiscreteProblem::fix_harmonic_part(declib::Form& x) const
{
    for (const auto& hf : harmonic) {
        const Real c = weighted_dot(w, hf, x) - weighted_dot(w, hf, *solution);
        x.axpy(-c, hf);
    }
}

declib::Form DiscreteProblem::codifferential_of(const declib::Form& x) const
{
    declib::Form s = (*declib::codifferential(V0, materials))(x);
    if (a_sigma) s.axpy(1, *a_sigma);
    check(VecPointwiseMult(s.global_vec(), s.global_vec(), p_low));
    if (sigma_bc) s.axpy(1, *sigma_bc);
    return s;
}

declib::Form DiscreteProblem::derivative_of(const declib::Form& x) const
{
    declib::Form y = (*declib::ExteriorDerivative::create(V0))(x);
    if (a_du) y.axpy(1, *a_du);
    return y;
}

} // namespace hodge
