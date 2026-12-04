#include "hodge/discrete_problem.hpp"

#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>

#include <declib/operators/derived.hpp>
#include <declib/operators/exterior_derivative.hpp>
#include <declib/operators/hodge_star.hpp>
#include <declib/operators/pairing.hpp>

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
declib::Form affine_codifferential(const declib::Form& z, int n, int k)
{
    const auto d = declib::ExteriorDerivative::create(z.space_ptr());
    const auto s = declib::HodgeStar::create(d->range());
    declib::Form dz = (*d)(z);
    declib::Form r = (*s)(dz);
    check(VecScale(r.global_vec(), codifferential_sign(n, k)));
    return r;
}

} // namespace

Vec inner_product_weights(const declib::FormSpace& space)
{
    const auto self = space.shared_from_this();
    const auto M = declib::mass(self);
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

    P->w = inner_product_weights(*P->V0);
    if (P->V_low) {
        P->w_low = inner_product_weights(*P->V_low);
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
    if (P->V_high) P->w_high = inner_product_weights(*P->V_high);

    P->source.emplace(P->V0->from_function(w.laplacian().function(), w.field_kind()));
    P->solution.emplace(P->V0->from_function(w.function(), w.field_kind()));

    // Boundary data that the operators read from boundary cells.
    bool implicit_natural = false, dual_cells = false;
    for (const auto& f : plan.faces) {
        implicit_natural = implicit_natural || f.mechanism == Mechanism::ImplicitNatural;
        dual_cells = dual_cells || f.mechanism == Mechanism::DualBoundaryCells;
    }
    if (implicit_natural && k > 0) {
        // tr *u on the boundary cells of *u.
        const auto star = declib::HodgeStar::create(P->V0);
        const ManufacturedForm su = w.star();
        declib::Form z = star->range()->zeros();
        for (const auto& f : plan.faces)
            if (f.mechanism == Mechanism::ImplicitNatural)
                z.set_boundary_values(f.region, su.function(), su.field_kind());
        P->a_sigma.emplace(affine_codifferential(z, n, k));
    }
    if (implicit_natural && k < n) {
        // tr *du on the boundary cells of *du.
        const auto star = declib::HodgeStar::create(P->V_high);
        const ManufacturedForm sdu = w.d().star();
        declib::Form z = star->range()->zeros();
        for (const auto& f : plan.faces)
            if (f.mechanism == Mechanism::ImplicitNatural)
                z.set_boundary_values(f.region, sdu.function(), sdu.field_kind());
        P->a_delta.emplace(affine_codifferential(z, n, k + 1));
    }
    if (dual_cells && k < n) {
        // The tangential trace of u on its own extended dual cells.
        declib::Form lift = P->V0->zeros();
        for (const auto& f : plan.faces)
            if (f.mechanism == Mechanism::DualBoundaryCells)
                lift.set_boundary_values(f.region, w.function(), w.field_kind());
        P->a_du.emplace((*declib::ExteriorDerivative::create(P->V0))(lift));
    }
    if (k > 0) {
        // tr delta u: on the (k-1)-dofs of essential regions, or on the
        // extended dual boundary cells of sigma.
        const ManufacturedForm dw = w.codifferential();
        if (!conditions.empty()) {
            declib::Form g = P->V_low->from_function(dw.function(), dw.field_kind());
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
                    lift.set_boundary_values(f.region, dw.function(), dw.field_kind());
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
        if (P->a_du) a.axpy(1, (*declib::codifferential(P->V_high))(*P->a_du));
        if (P->a_delta) a.axpy(1, *P->a_delta);
        P->a_laplacian.emplace(std::move(a));
    }

    // Harmonic forms: constant forms dx^A, already orthogonal; normalize.
    for (unsigned A : harmonic_masks(P->solve_boundary, k)) {
        const ManufacturedForm c = constant_form(n, A);
        declib::Form hf = P->V0->from_function(c.function(), c.field_kind());
        const Real nrm = std::sqrt(weighted_dot(P->w, hf, hf));
        check(VecScale(hf.global_vec(), 1 / nrm));
        P->harmonic.push_back(std::move(hf));
    }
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
    declib::Form s = (*declib::codifferential(V0))(x);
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
