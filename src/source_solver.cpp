#include "hodge/source_solver.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

#include <declib/forms/form.hpp>
#include <declib/operators/derived.hpp>
#include <declib/operators/essential.hpp>
#include <declib/solvers/linear_solver.hpp>

#include "hodge/assembly.hpp"
#include "hodge/discrete_problem.hpp"
#include "hodge/form_basis.hpp"
#include "hodge/output.hpp"

namespace hodge {

namespace {

void check(PetscErrorCode ierr)
{
    if (ierr) throw std::runtime_error("PETSc error " + std::to_string(static_cast<int>(ierr)));
}

// Insert -<prefix><name> <value> into the options database unless it is set.
void default_option(const std::string& prefix, const char* name, const char* value)
{
    const std::string key = "-" + prefix + name;
    PetscBool set;
    check(PetscOptionsHasName(nullptr, nullptr, key.c_str(), &set));
    if (!set) check(PetscOptionsSetValue(nullptr, key.c_str(), value));
}

// The harmonic forms as a null space (the operators are symmetric, so it is also the transpose null space).
declib::NullSpace harmonic_null_space(const DiscreteProblem& P)
{
    std::vector<const declib::Form*> v;
    for (const auto& hf : P.harmonic) v.push_back(&hf);
    return declib::NullSpace::from_forms(v);
}

// The right-hand side of the u rows: W_k (f - a_Delta) for the primal
// formulation, W_k (f - a_delta) for the mixed one, where sigma's essential
// values and natural data enter through the solver. The natural data of u
// are lifted by the solver in both.
declib::Form u_rhs(const DiscreteProblem& P, bool primal)
{
    declib::Form r = P.source->copy();
    if (primal && P.a_laplacian) {
        r.axpy(-1, *P.a_laplacian);
    } else if (!primal && P.a_delta) {
        r.axpy(-1, *P.a_delta);
    }
    check(VecPointwiseMult(r.global_vec(), r.global_vec(), P.w));
    return r;
}

// ---------------------------------------------------------------- errors

Real relative(Real err2, Real ref2) { return ref2 > 1e-24 ? std::sqrt(err2 / ref2) : std::sqrt(err2); }

void measure(const DiscreteProblem& P, declib::Form& x, const declib::Form* sigma, SourceResult& r)
{
    P.fix_harmonic_part(x);
    declib::Form e = x.copy();
    e.axpy(-1, *P.solution);
    r.error_max = e.norm_max() / std::max<Real>(P.solution->norm_max(), 1e-300);
    r.error_l2 = relative(weighted_dot(P.w, e, e), weighted_dot(P.w, *P.solution, *P.solution));
    const ManufacturedForm& w = P.exact;
    if (P.V_high) {
        const declib::Form exact = P.V_high->from_function(w.d().function(), w.d().field_kind());
        declib::Form ed = P.derivative_of(x);
        ed.axpy(-1, exact);
        r.error_l2_d = relative(weighted_dot(P.w_high, ed, ed), weighted_dot(P.w_high, exact, exact));
    }
    if (P.V_low) {
        const WeightedExact we = P.weighted_exact();
        const declib::Form exact = P.V_low->from_function(we.codifferential(), we.field_kind(we.degree() - 1));
        declib::Form es = sigma ? sigma->copy() : P.codifferential_of(x);
        es.axpy(-1, exact);
        r.error_l2_delta = relative(weighted_dot(P.w_low, es, es), weighted_dot(P.w_low, exact, exact));
    }
}

// ---------------------------------------------------------------- primal

declib::Form solve_primal(const DiscreteProblem& P, MPI_Comm comm, const std::string& prefix, SourceResult& r)
{
    // K x = W_k (f - a_Delta); the solver imposes the essential conditions of
    // P.V (the exact values) by elimination, which keeps K symmetric.
    auto problem = declib::LinearProblem::create(primal_operator(P, P.spec.primal_operator), u_rhs(P, true));
    // K is symmetric: its kernel is also the kernel of its transpose.
    if (!P.harmonic.empty()) problem->set_null_space(harmonic_null_space(P), harmonic_null_space(P));
    declib::LinearSolver solver(comm, {.prefix = prefix,
                                       .rtol = 1e-12,
                                       .atol = 1e-50,
                                       .max_it = 20000,
                                       .matrix_free = P.spec.matrix_free,
                                       .strategy = declib::SolverStrategy::Krylov,
                                       .throw_on_divergence = false,
                                       .mat_type = MATAIJ,
                                       .field_splits = {}});
    solver.set_problem(problem);
    // CG with algebraic multigrid (none matrix-free), unless the options choose otherwise.
    KSP ksp = solver.ksp();
    PC pc;
    check(KSPSetType(ksp, KSPCG));
    check(KSPGetPC(ksp, &pc));
    check(PCSetType(pc, P.spec.matrix_free ? PCNONE : PCGAMG));
    check(KSPSetFromOptions(ksp));
    declib::Form x = P.V->zeros();
    P.set_natural_data(x); // tr u on the dual boundary cells: lifted by the solver
    const declib::SolveResult s = solver.solve(x);
    r.iterations = s.iterations;
    r.reason = static_cast<KSPConvergedReason>(s.reason);
    check(VecGetSize(P.w, &r.dofs));
    declib::Form u = P.V0->zeros();
    check(VecCopy(x.global_vec(), u.global_vec()));
    measure(P, u, nullptr, r);
    return u;
}

// ---------------------------------------------------------------- mixed

declib::Form solve_mixed(const DiscreteProblem& P, MPI_Comm comm, const std::string& prefix, SourceResult& r)
{
    const declib::MultiOpPtr A = mixed_operator(P);
    const declib::MultiSpacePtr& X = A->domain();

    // Right-hand side: (-W_{k-1} a_sigma, W_k (f - a_delta)); the natural data
    // of sigma and u are lifted by the solver.
    declib::MultiForm b = A->range()->zeros();
    b[1] = u_rhs(P, false);
    if (P.a_sigma) {
        declib::Form bs = P.a_sigma->copy();
        check(VecPointwiseMult(bs.global_vec(), bs.global_vec(), P.w_low));
        bs.scale(-1);
        b[0] = std::move(bs);
    }
    // The essential conditions of the two components (u = exact, sigma =
    // tr delta u on the essential faces) are eliminated by the solver.
    auto problem = declib::LinearProblem::create(A, b);
    // Eliminating sigma (A00 = -W_{k-1} is diagonal) gives the Schur
    // complement K exactly: precondition with it.
    problem->set_schur_preconditioner(declib::schur_complement(A));
    if (!P.harmonic.empty()) {
        std::vector<declib::MultiForm> h;
        for (const auto& hf : P.harmonic) {
            declib::MultiForm v = X->zeros();
            v[1] = hf.copy();
            h.push_back(std::move(v));
        }
        std::vector<const declib::MultiForm*> ptrs;
        for (const auto& v : h) ptrs.push_back(&v);
        // Symmetric: the kernel is also the kernel of the transpose. DecLib
        // gives the u parts to the Schur complement K, which is singular too.
        problem->set_null_space(declib::NullSpace::from_forms(ptrs), declib::NullSpace::from_forms(ptrs));
    }

    const std::string mp = prefix + "mixed_";
    default_option(mp, "ksp_type", "fgmres");
    default_option(mp, "ksp_gmres_restart", "200");
    default_option(mp, "pc_fieldsplit_schur_fact_type", "full");
    default_option(mp, "fieldsplit_sigma_ksp_type", "preonly");
    default_option(mp, "fieldsplit_sigma_pc_type", "jacobi");
    default_option(mp, "fieldsplit_u_ksp_type", "cg");
    default_option(mp, "fieldsplit_u_pc_type", "gamg");
    default_option(mp, "fieldsplit_u_ksp_rtol", "1e-13");
    declib::LinearSolver solver(comm, {.prefix = mp,
                                       .rtol = 1e-12,
                                       .atol = 1e-50,
                                       .max_it = 2000,
                                       .strategy = declib::SolverStrategy::Krylov,
                                       .throw_on_divergence = false,
                                       .mat_type = {}, // MATNEST of the blocks, for the field split
                                       .field_splits = {}});
    solver.set_problem(problem);
    declib::MultiForm x = X->zeros();
    if (P.sigma_natural) P.sigma_natural->apply(x[0]); // tr delta u on sigma's dual boundary cells
    P.set_natural_data(x[1]);                           // tr u on u's dual boundary cells
    const declib::SolveResult s = solver.solve(x);
    r.iterations = s.iterations;
    r.reason = static_cast<KSPConvergedReason>(s.reason);
    check(VecGetSize(x.global_vec(), &r.dofs));

    declib::Form u = P.V0->zeros();
    declib::Form sigma = P.V_low->zeros();
    check(VecCopy(x[1].global_vec(), u.global_vec()));
    check(VecCopy(x[0].global_vec(), sigma.global_vec()));
    measure(P, u, &sigma, r);
    return u;
}

} // namespace

SourceResult solve_discrete(const DiscreteProblem& P, MPI_Comm comm, const char* prefix,
                            std::optional<declib::Form>* solution)
{
    SourceResult r;
    r.level = P.level;
    r.h = P.h;
    r.harmonic = static_cast<int>(P.harmonic.size());
    declib::Form x = (P.spec.formulation == Formulation::Mixed && P.V_low)
                         ? solve_mixed(P, comm, prefix, r)
                         : solve_primal(P, comm, prefix, r); // k = 0: the mixed system has no sigma
    if (solution) solution->emplace(std::move(x));
    return r;
}

SourceResult solve_source(const ProblemSpec& spec, int level, MPI_Comm comm, const char* prefix,
                          declib::CheckpointFile* output)
{
    if (spec.problem != ProblemKind::Source) throw SpecError("solve_source needs a source problem");
    const auto P = DiscreteProblem::build(spec, level, comm);
    std::optional<declib::Form> x;
    const SourceResult r = solve_discrete(*P, comm, prefix, output ? &x : nullptr);
    if (output) save_level(*output, *P, *x);
    return r;
}

std::vector<SourceResult> convergence_study(const ProblemSpec& spec, MPI_Comm comm, const char* prefix,
                                            declib::CheckpointFile* output)
{
    if (output) write_problem(*output, spec, plan_boundary_conditions(spec, *make_mesh_factory(spec)).hodge_dual);
    std::vector<SourceResult> out;
    for (int l = 0; l < spec.levels; ++l) out.push_back(solve_source(spec, l, comm, prefix, output));
    if (output) write_results(*output, spec, out);
    return out;
}

std::vector<Real> observed_rates(const std::vector<SourceResult>& results, Real SourceResult::*member)
{
    std::vector<Real> rates;
    for (std::size_t i = 1; i < results.size(); ++i) {
        const auto& a = results[i - 1];
        const auto& b = results[i];
        rates.push_back(std::log(a.*member / b.*member) / std::log(a.h / b.h));
    }
    return rates;
}

} // namespace hodge
