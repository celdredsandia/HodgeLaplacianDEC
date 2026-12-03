#include "hodge/source_solver.hpp"

#include <cmath>
#include <ostream>
#include <stdexcept>
#include <string>

#include <declib/forms/form.hpp>
#include <declib/operators/derived.hpp>
#include <declib/operators/essential.hpp>

#include "hodge/assembly.hpp"
#include "hodge/discrete_problem.hpp"
#include "hodge/form_basis.hpp"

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

// A null space spanned by @p vecs (orthonormalized in the Euclidean inner product).
MatNullSpace null_space(MPI_Comm comm, const std::vector<Vec>& vecs)
{
    std::vector<Vec> q;
    for (Vec v : vecs) {
        Vec c;
        check(VecDuplicate(v, &c));
        check(VecCopy(v, c));
        for (Vec p : q) {
            PetscScalar a;
            check(VecDot(c, p, &a));
            check(VecAXPY(c, -a, p));
        }
        check(VecNormalize(c, nullptr));
        q.push_back(c);
    }
    MatNullSpace nsp;
    check(MatNullSpaceCreate(comm, PETSC_FALSE, static_cast<PetscInt>(q.size()), q.data(), &nsp));
    for (Vec& c : q) check(VecDestroy(&c));
    return nsp;
}

void attach_null_space(Mat A, MatNullSpace nsp)
{
    check(MatSetNullSpace(A, nsp));
    check(MatSetTransposeNullSpace(A, nsp));
}

// 1 on free dofs of the solved space, 0 on the constrained ones.
Vec free_mask(const DiscreteProblem& P)
{
    declib::Form ones = P.V0->zeros();
    ones.fill(1);
    Vec m;
    check(VecDuplicate(ones.global_vec(), &m));
    check(VecCopy(ones.global_vec(), m));
    for (const auto& c : P.V->essential_conditions()) {
        IS is = P.V->boundary_indices(c.region);
        check(VecISSet(m, is, 0));
        check(ISDestroy(&is));
    }
    return m;
}

// Monolithic indices of the field dofs @p field_idx, given the field's rows @p rows and layout @p layout.
IS to_monolithic(IS rows, Vec layout, IS field_idx)
{
    PetscInt rstart, rend, n;
    const PetscInt *map, *idx;
    check(VecGetOwnershipRange(layout, &rstart, &rend));
    check(ISGetLocalSize(field_idx, &n));
    check(ISGetIndices(rows, &map));
    check(ISGetIndices(field_idx, &idx));
    std::vector<PetscInt> out(static_cast<std::size_t>(n));
    for (PetscInt i = 0; i < n; ++i) {
        if (idx[i] < rstart || idx[i] >= rend) throw std::runtime_error("boundary index not owned by this rank");
        out[static_cast<std::size_t>(i)] = map[idx[i] - rstart];
    }
    check(ISRestoreIndices(field_idx, &idx));
    check(ISRestoreIndices(rows, &map));
    MPI_Comm comm;
    check(PetscObjectGetComm(reinterpret_cast<PetscObject>(rows), &comm));
    IS is;
    check(ISCreateGeneral(comm, n, out.data(), PETSC_COPY_VALUES, &is));
    return is;
}

// W_k (f - a_dsigma - delta a_du - a_delta): the right-hand side of the u rows
// (sigma_bc enters through the elimination of the essential sigma dofs).
declib::Form u_rhs(const DiscreteProblem& P, bool with_sigma_part)
{
    declib::Form r = P.source->copy();
    if (with_sigma_part && P.a_laplacian) {
        r.axpy(-1, *P.a_laplacian);
    } else {
        if (P.a_dsigma) r.axpy(-1, *P.a_dsigma);
        if (P.a_du) r.axpy(-1, (*declib::codifferential(P.V_high))(*P.a_du));
        if (P.a_delta) r.axpy(-1, *P.a_delta);
    }
    check(VecPointwiseMult(r.global_vec(), r.global_vec(), P.w));
    return r;
}

// ---------------------------------------------------------------- matrix-free

struct ShellContext {
    Mat L = nullptr; // shell of the Hodge Laplacian
    Vec w = nullptr; // inner product weights
    Vec m = nullptr; // free mask
    Vec t = nullptr; // work
};

PetscErrorCode shell_mult(Mat A, Vec x, Vec y)
{
    ShellContext* c;
    PetscFunctionBeginUser;
    PetscCall(MatShellGetContext(A, &c));
    // y = m W L (m x) + (1 - m) x
    PetscCall(VecPointwiseMult(c->t, c->m, x));
    PetscCall(MatMult(c->L, c->t, y));
    PetscCall(VecPointwiseMult(y, y, c->w));
    PetscCall(VecPointwiseMult(y, y, c->m));
    PetscCall(VecAXPY(y, 1, x));
    PetscCall(VecPointwiseMult(c->t, c->m, x));
    PetscCall(VecAXPY(y, -1, c->t));
    PetscFunctionReturn(PETSC_SUCCESS);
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
        const ManufacturedForm dw = w.codifferential();
        const declib::Form exact = P.V_low->from_function(dw.function(), dw.field_kind());
        declib::Form es = sigma ? sigma->copy() : P.codifferential_of(x);
        es.axpy(-1, exact);
        r.error_l2_delta = relative(weighted_dot(P.w_low, es, es), weighted_dot(P.w_low, exact, exact));
    }
}

// ---------------------------------------------------------------- primal

declib::Form solve_primal(const DiscreteProblem& P, MPI_Comm comm, const std::string& prefix, SourceResult& r)
{
    declib::Form b = u_rhs(P, true);
    declib::Form x = P.V->zeros();
    Mat K = nullptr;
    ShellContext ctx;
    if (P.spec.matrix_free) {
        ctx.L = declib::hodge_laplacian(P.V)->shell();
        check(VecDuplicate(P.w, &ctx.w));
        check(VecCopy(P.w, ctx.w));
        ctx.m = free_mask(P);
        check(VecDuplicate(P.w, &ctx.t));
        PetscInt nl, N;
        check(VecGetLocalSize(P.w, &nl));
        check(VecGetSize(P.w, &N));
        check(MatCreateShell(comm, nl, nl, N, N, &ctx, &K));
        check(MatShellSetOperation(K, MATOP_MULT, reinterpret_cast<void (*)(void)>(shell_mult)));
        // b = m (b - W L x_bc) + (1 - m) x_bc with x_bc the exact values on constrained dofs.
        Vec xbc, t;
        check(VecDuplicate(P.w, &xbc));
        check(VecDuplicate(P.w, &t));
        check(VecCopy(P.solution->global_vec(), xbc));
        check(VecPointwiseMult(t, ctx.m, xbc));
        check(VecAXPY(xbc, -1, t)); // (1 - m) solution
        check(MatMult(ctx.L, xbc, t));
        check(VecPointwiseMult(t, t, P.w));
        check(VecAXPY(b.global_vec(), -1, t));
        check(VecPointwiseMult(b.global_vec(), b.global_vec(), ctx.m));
        check(VecAXPY(b.global_vec(), 1, xbc));
        check(VecCopy(xbc, x.global_vec()));
        check(VecDestroy(&xbc));
        check(VecDestroy(&t));
    } else {
        K = assemble_primal(P, P.spec.primal_operator);
        if (P.has_essential_dofs()) declib::apply_essential(*P.V, K, x, b);
    }
    MatNullSpace nsp = nullptr;
    if (!P.harmonic.empty()) {
        std::vector<Vec> v;
        for (const auto& hf : P.harmonic) v.push_back(hf.global_vec());
        nsp = null_space(comm, v);
        attach_null_space(K, nsp);
    }

    KSP ksp;
    PC pc;
    check(KSPCreate(comm, &ksp));
    check(KSPSetOptionsPrefix(ksp, prefix.c_str()));
    check(KSPSetOperators(ksp, K, K));
    check(KSPSetType(ksp, KSPCG));
    check(KSPGetPC(ksp, &pc));
    check(PCSetType(pc, P.spec.matrix_free ? PCNONE : PCGAMG));
    check(KSPSetTolerances(ksp, 1e-12, 1e-50, PETSC_DETERMINE, 20000));
    check(KSPSetFromOptions(ksp));
    check(KSPSolve(ksp, b.global_vec(), x.global_vec()));
    check(KSPGetIterationNumber(ksp, &r.iterations));
    check(KSPGetConvergedReason(ksp, &r.reason));
    check(KSPDestroy(&ksp));
    check(MatNullSpaceDestroy(&nsp));
    check(MatDestroy(&K));
    if (ctx.L) {
        check(MatDestroy(&ctx.L));
        check(VecDestroy(&ctx.w));
        check(VecDestroy(&ctx.m));
        check(VecDestroy(&ctx.t));
    }
    check(VecGetSize(P.w, &r.dofs));
    measure(P, x, nullptr, r);
    return x;
}

// ---------------------------------------------------------------- mixed

declib::Form solve_mixed(const DiscreteProblem& P, MPI_Comm comm, const std::string& prefix, SourceResult& r)
{
    const auto S = assemble_mixed(P);
    Vec xm, bm;
    check(MatCreateVecs(S->A, &xm, &bm));

    // Right-hand side.
    declib::Form bu = u_rhs(P, false);
    check(VecISCopy(bm, S->is_u, SCATTER_FORWARD, bu.global_vec()));
    if (P.a_sigma) {
        declib::Form bs = P.a_sigma->copy();
        check(VecPointwiseMult(bs.global_vec(), bs.global_vec(), P.w_low));
        check(VecScale(bs.global_vec(), -1));
        check(VecISCopy(bm, S->is_sigma, SCATTER_FORWARD, bs.global_vec()));
    }

    // Essential conditions: u = exact and sigma = tr delta u on the essential faces.
    if (P.has_essential_dofs()) {
        Vec m = free_mask(P);
        declib::Form xu = P.solution->copy();
        Vec t;
        check(VecDuplicate(m, &t));
        check(VecPointwiseMult(t, m, xu.global_vec()));
        check(VecAXPY(xu.global_vec(), -1, t)); // exact values on constrained dofs only
        check(VecISCopy(xm, S->is_u, SCATTER_FORWARD, xu.global_vec()));
        if (P.sigma_bc) check(VecISCopy(xm, S->is_sigma, SCATTER_FORWARD, P.sigma_bc->global_vec()));
        check(VecDestroy(&t));
        check(VecDestroy(&m));
        const declib::Form layout_u = P.V0->zeros();
        const declib::Form layout_s = P.V_low->zeros();
        std::vector<PetscInt> all;
        auto append = [&](IS is) {
            PetscInt n;
            const PetscInt* idx;
            check(ISGetLocalSize(is, &n));
            check(ISGetIndices(is, &idx));
            all.insert(all.end(), idx, idx + n);
            check(ISRestoreIndices(is, &idx));
        };
        for (const auto& c : P.V->essential_conditions()) {
            IS fu = P.V->boundary_indices(c.region);
            IS mu = to_monolithic(S->is_u, layout_u.global_vec(), fu);
            append(mu);
            IS fs = P.V_low->boundary_indices(c.region);
            IS ms = to_monolithic(S->is_sigma, layout_s.global_vec(), fs);
            append(ms);
            for (IS* is : {&fu, &mu, &fs, &ms}) check(ISDestroy(is));
        }
        IS rows;
        check(ISCreateGeneral(comm, static_cast<PetscInt>(all.size()), all.data(), PETSC_COPY_VALUES, &rows));
        check(ISSortRemoveDups(rows));
        check(MatZeroRowsColumnsIS(S->A, rows, 1, xm, bm));
        check(ISDestroy(&rows));
    }

    MatNullSpace nsp = nullptr, nsp_u = nullptr;
    if (!P.harmonic.empty()) {
        std::vector<Vec> full, part;
        for (const auto& hf : P.harmonic) {
            Vec v;
            check(VecDuplicate(xm, &v));
            check(VecSet(v, 0));
            check(VecISCopy(v, S->is_u, SCATTER_FORWARD, hf.global_vec()));
            full.push_back(v);
            part.push_back(hf.global_vec());
        }
        nsp = null_space(comm, full);
        nsp_u = null_space(comm, part);
        for (Vec& v : full) check(VecDestroy(&v));
        attach_null_space(S->A, nsp);
    }

    const std::string mp = prefix + "mixed_";
    default_option(mp, "fieldsplit_sigma_ksp_type", "preonly");
    default_option(mp, "fieldsplit_sigma_pc_type", "jacobi");
    default_option(mp, "fieldsplit_u_ksp_type", "cg");
    default_option(mp, "fieldsplit_u_pc_type", "gamg");
    default_option(mp, "fieldsplit_u_ksp_rtol", "1e-13");

    KSP ksp;
    PC pc;
    check(KSPCreate(comm, &ksp));
    check(KSPSetOptionsPrefix(ksp, mp.c_str()));
    check(KSPSetOperators(ksp, S->A, S->A));
    check(KSPSetType(ksp, KSPFGMRES));
    check(KSPGMRESSetRestart(ksp, 200));
    check(KSPGetPC(ksp, &pc));
    check(PCSetType(pc, PCFIELDSPLIT));
    check(PCFieldSplitSetIS(pc, "sigma", S->is_sigma));
    check(PCFieldSplitSetIS(pc, "u", S->is_u));
    check(PCFieldSplitSetType(pc, PC_COMPOSITE_SCHUR));
    check(PCFieldSplitSetSchurFactType(pc, PC_FIELDSPLIT_SCHUR_FACT_FULL));
    check(PCFieldSplitSetSchurPre(pc, PC_FIELDSPLIT_SCHUR_PRE_SELFP, nullptr));
    check(KSPSetTolerances(ksp, 1e-12, 1e-50, PETSC_DETERMINE, 2000));
    check(KSPSetFromOptions(ksp));
    if (nsp_u) {
        // The Schur complement is K, singular too: give its solver the null space.
        check(KSPSetUp(ksp));
        PCType type;
        check(PCGetType(pc, &type));
        PetscBool is_fs;
        check(PetscStrcmp(type, PCFIELDSPLIT, &is_fs));
        if (is_fs) {
            PetscInt nsub = 0;
            KSP* sub = nullptr;
            if (PCFieldSplitSchurGetSubKSP(pc, &nsub, &sub) == PETSC_SUCCESS && nsub == 2) {
                Mat Sa, Sp;
                check(KSPGetOperators(sub[1], &Sa, &Sp));
                attach_null_space(Sa, nsp_u);
                attach_null_space(Sp, nsp_u);
                check(PetscFree(sub));
            }
        }
    }
    check(KSPSolve(ksp, bm, xm));
    check(KSPGetIterationNumber(ksp, &r.iterations));
    check(KSPGetConvergedReason(ksp, &r.reason));
    check(KSPDestroy(&ksp));
    check(MatNullSpaceDestroy(&nsp));
    check(MatNullSpaceDestroy(&nsp_u));
    check(VecGetSize(xm, &r.dofs));

    declib::Form x = P.V0->zeros();
    declib::Form sigma = P.V_low->zeros();
    check(VecISCopy(xm, S->is_u, SCATTER_REVERSE, x.global_vec()));
    check(VecISCopy(xm, S->is_sigma, SCATTER_REVERSE, sigma.global_vec()));
    check(VecDestroy(&xm));
    check(VecDestroy(&bm));
    measure(P, x, &sigma, r);
    return x;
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

SourceResult solve_source(const ProblemSpec& spec, int level, MPI_Comm comm, const char* prefix)
{
    if (spec.problem != ProblemKind::Source) throw SpecError("solve_source needs a source problem");
    return solve_discrete(*DiscreteProblem::build(spec, level, comm), comm, prefix);
}

std::vector<SourceResult> convergence_study(const ProblemSpec& spec, MPI_Comm comm, const char* prefix)
{
    std::vector<SourceResult> out;
    for (int l = 0; l < spec.levels; ++l) out.push_back(solve_source(spec, l, comm, prefix));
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

const char* csv_header()
{
    return "dimension,degree,orientation,mapping,formulation,operator,matrix_free,boundary,boundary_data,level,"
           "cells,h,dofs,harmonic,error_max,error_l2,error_l2_d,error_l2_delta,iterations,reason";
}

void write_csv(std::ostream& out, const ProblemSpec& spec, const std::vector<SourceResult>& results, bool header)
{
    if (header) out << csv_header() << "\n";
    std::string bc;
    for (std::size_t a = 0; a < spec.boundary.size(); ++a) {
        const auto& b = spec.boundary[a];
        bc += std::string(a ? ";" : "") + axis_name(static_cast<int>(a)) + ":" +
              (b.is_periodic() ? std::string("periodic") : to_string(b.low) + "/" + to_string(b.high));
    }
    for (const auto& r : results) {
        std::string cells;
        for (auto c : spec.cells_at(r.level)) cells += std::string(cells.empty() ? "" : "x") + std::to_string(c);
        out << spec.dimension << ',' << spec.degree << ',' << to_string(spec.orientation) << ','
            << to_string(spec.mapping) << ',' << to_string(spec.formulation) << ',' << to_string(spec.primal_operator)
            << ',' << (spec.matrix_free ? 1 : 0) << ',' << bc << ',' << to_string(spec.boundary_data) << ','
            << r.level << ',' << cells << ',' << r.h << ',' << r.dofs << ',' << r.harmonic << ',' << r.error_max << ','
            << r.error_l2 << ',' << r.error_l2_d << ',' << r.error_l2_delta << ',' << r.iterations << ','
            << static_cast<int>(r.reason) << "\n";
    }
}

} // namespace hodge
