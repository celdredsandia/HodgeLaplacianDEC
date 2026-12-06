#include "hodge/eigen_solver.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>

#include <petscmat.h>

#ifdef HODGE_HAVE_SLEPC
#include <slepceps.h>
#endif

#include <declib/forms/multi_form.hpp>
#include <declib/operators/proxy.hpp>
#include <declib/solvers/linear_solver.hpp>

#include "hodge/assembly.hpp"
#include "hodge/discrete_problem.hpp"
#include "hodge/output.hpp"
#include "hodge/spectrum.hpp"

namespace hodge {

Real EigenResult::eigenvalue_error(std::size_t i) const
{
    const Real e = std::abs(computed.at(i) - exact.at(i));
    return exact[i] > 0 ? e / exact[i] : e;
}

bool has_references(const EigenResult& r)
{
    for (Real e : r.exact)
        if (!std::isnan(e)) return true;
    return false;
}

void use_self_convergence(std::vector<EigenResult>& results)
{
    for (std::size_t j = 0; j + 1 < results.size(); ++j)
        if (!results[j].exact.empty() && !has_references(results[j])) {
            results[j].exact = results[j + 1].computed;
            // The zero modes (one per Betti number) are exactly zero.
            for (std::size_t i = 0; i < results[j].exact.size() && i < static_cast<std::size_t>(results[j].harmonic); ++i)
                results[j].exact[i] = 0;
        }
}

std::vector<Real> eigen_rates(const std::vector<EigenResult>& results, std::size_t i,
                              std::vector<Real> EigenResult::*member)
{
    std::vector<Real> rates;
    for (std::size_t j = 1; j < results.size(); ++j) {
        const auto& a = results[j - 1];
        const auto& b = results[j];
        const Real ea = member ? (a.*member).at(i) : a.eigenvalue_error(i);
        const Real eb = member ? (b.*member).at(i) : b.eigenvalue_error(i);
        rates.push_back(std::log(ea / eb) / std::log(a.h / b.h));
    }
    return rates;
}

#ifdef HODGE_HAVE_SLEPC

namespace {

void check(PetscErrorCode ierr)
{
    if (ierr) throw std::runtime_error("PETSc/SLEPc error " + std::to_string(static_cast<int>(ierr)));
}

void default_option(const std::string& prefix, const char* name, const char* value)
{
    const std::string key = "-" + prefix + name;
    PetscBool set;
    check(PetscOptionsHasName(nullptr, nullptr, key.c_str(), &set));
    if (!set) check(PetscOptionsSetValue(nullptr, key.c_str(), value));
}

// A diagonal AIJ matrix with diagonal d.
Mat diagonal_matrix(Vec d)
{
    MPI_Comm comm;
    check(PetscObjectGetComm(reinterpret_cast<PetscObject>(d), &comm));
    PetscInt n, N;
    check(VecGetLocalSize(d, &n));
    check(VecGetSize(d, &N));
    Mat D;
    check(MatCreateAIJ(comm, n, n, N, N, 1, nullptr, 0, nullptr, &D));
    check(MatSetOption(D, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));
    check(MatDiagonalSet(D, d, INSERT_VALUES));
    return D;
}

// Owned indices where the mask is nonzero.
IS indices_of(Vec mask)
{
    PetscInt rstart, rend;
    check(VecGetOwnershipRange(mask, &rstart, &rend));
    const PetscScalar* m;
    check(VecGetArrayRead(mask, &m));
    std::vector<PetscInt> idx;
    for (PetscInt i = rstart; i < rend; ++i)
        if (PetscRealPart(m[i - rstart]) != 0) idx.push_back(i);
    check(VecRestoreArrayRead(mask, &m));
    MPI_Comm comm;
    check(PetscObjectGetComm(reinterpret_cast<PetscObject>(mask), &comm));
    IS is;
    check(ISCreateGeneral(comm, static_cast<PetscInt>(idx.size()), idx.data(), PETSC_COPY_VALUES, &is));
    return is;
}

// W-orthonormalize forms in place (modified Gram-Schmidt, twice).
void orthonormalize(Vec w, std::vector<declib::Form>& v)
{
    for (int pass = 0; pass < 2; ++pass)
        for (std::size_t i = 0; i < v.size(); ++i) {
            for (std::size_t j = 0; j < i; ++j) v[i].axpy(-weighted_dot(w, v[j], v[i]), v[j]);
            const Real nrm = std::sqrt(weighted_dot(w, v[i], v[i]));
            if (nrm > 0) check(VecScale(v[i].global_vec(), 1 / nrm));
        }
}

// The eigenproblem matrices on the free dofs, and how to get u back.
struct Operators {
    Mat A = nullptr, B = nullptr; // restricted to the free dofs
    IS free = nullptr;            // free dofs in the full numbering (primal: V0; mixed: monolithic)
    IS is_u = nullptr;            // mixed only: u rows of the monolithic numbering
    Vec full = nullptr;           // work vector in the full numbering
    bool mixed = false;
    declib::MultiOpPtr M;         // mixed only: the operator, homogeneous essential conditions
    ~Operators()
    {
        MatDestroy(&A);
        MatDestroy(&B);
        ISDestroy(&free);
        ISDestroy(&is_u);
        VecDestroy(&full);
    }
};

// The free dofs of @p X: the complement of the values its essential conditions constrain.
IS free_dofs(const declib::MultiFormSpace& X, Mat A)
{
    IS constrained = X.essential_is();
    PetscInt rstart, rend;
    check(MatGetOwnershipRange(A, &rstart, &rend));
    IS free;
    check(ISComplement(constrained, rstart, rend, &free));
    check(ISDestroy(&constrained));
    return free;
}

// The operators of primal_operator() / mixed_operator() assembled, restricted
// to the dofs the essential conditions leave free.
void build_operators(const DiscreteProblem& P, Operators& op)
{
    op.mixed = P.spec.formulation == Formulation::Mixed && P.V_low;
    if (!op.mixed) {
        Mat K = assemble_primal(P, P.spec.primal_operator);
        op.free = free_dofs(*declib::MultiFormSpace::create({P.V}), K);
        Mat W = diagonal_matrix(P.w);
        check(MatCreateSubMatrix(K, op.free, op.free, MAT_INITIAL_MATRIX, &op.A));
        check(MatCreateSubMatrix(W, op.free, op.free, MAT_INITIAL_MATRIX, &op.B));
        check(MatDestroy(&K));
        check(MatDestroy(&W));
        check(VecDuplicate(P.w, &op.full));
        return;
    }
    op.M = mixed_operator(P, true);
    const declib::MultiOpPtr& M = op.M;
    Mat A = M->assemble(MATAIJ); // monolithic, in the layout of the mixed space
    op.is_u = M->domain()->global_is(1);
    Vec b;
    check(MatCreateVecs(A, &b, nullptr));
    check(VecSet(b, 0));
    check(VecISCopy(b, op.is_u, SCATTER_FORWARD, P.w));
    Mat B = diagonal_matrix(b);
    // Free rows: everything but the essential sigma- and u-dofs.
    op.free = free_dofs(*M->domain(), A);
    check(MatCreateSubMatrix(A, op.free, op.free, MAT_INITIAL_MATRIX, &op.A));
    check(MatCreateSubMatrix(B, op.free, op.free, MAT_INITIAL_MATRIX, &op.B));
    check(MatDestroy(&A));
    check(MatDestroy(&B));
    op.full = b;
}

// The u part of an eigenvector of the restricted problem, as a form of V0.
declib::Form u_part(const DiscreteProblem& P, Operators& op, Vec x)
{
    check(VecSet(op.full, 0));
    check(VecISCopy(op.full, op.free, SCATTER_FORWARD, x));
    declib::Form u = P.V0->zeros();
    if (op.mixed)
        check(VecISCopy(op.full, op.is_u, SCATTER_REVERSE, u.global_vec()));
    else
        check(VecCopy(op.full, u.global_vec()));
    return u;
}

// Shift-and-invert of the mixed pencil (A, B), B = diag(0, W), on the u-dofs:
//   y -> W^{1/2} [(A + B)^{-1} (0, W^{1/2} y)]_u.
// It is symmetric, with eigenvalues 1 / (lambda + 1) for the finite
// eigenvalues lambda of the pencil and eigenvectors y = W^{1/2} u; the
// infinite eigenvalues that come with the singular B do not appear at all.
// Lanczos on the pencil itself, in the B semi-inner product, can break down
// on vectors without a u part (SLEPc then reports an indefinite inner
// product), which happens on small 3D grids with many repeated eigenvalues.
struct MixedInverse {
    std::unique_ptr<declib::LinearSolver> solver; // A + B, factored once
    std::optional<declib::MultiForm> rhs, sol;
    IS is_u = nullptr;   // u rows of the restricted numbering (where B is nonzero)
    IS u_free = nullptr; // the same dofs in the monolithic numbering of the mixed space
    Vec wh = nullptr;    // W^{1/2} on the u rows
    Vec yu = nullptr;
    Mat S = nullptr; // the shell operator
    ~MixedInverse()
    {
        ISDestroy(&is_u);
        ISDestroy(&u_free);
        VecDestroy(&wh);
        VecDestroy(&yu);
        MatDestroy(&S);
    }

    static PetscErrorCode mult(Mat S, Vec y, Vec z)
    {
        MixedInverse* m;
        PetscFunctionBeginUser;
        PetscCall(MatShellGetContext(S, &m));
        PetscCall(VecPointwiseMult(m->yu, m->wh, y));
        m->rhs->fill(0);
        PetscCall(VecISCopy(m->rhs->global_vec(), m->u_free, SCATTER_FORWARD, m->yu));
        try {
            m->solver->solve(*m->rhs, *m->sol);
        } catch (const std::exception& e) {
            SETERRQ(PetscObjectComm(reinterpret_cast<PetscObject>(S)), PETSC_ERR_LIB, "%s", e.what());
        }
        PetscCall(VecISCopy(m->sol->global_vec(), m->u_free, SCATTER_REVERSE, z));
        PetscCall(VecPointwiseMult(z, m->wh, z));
        PetscFunctionReturn(PETSC_SUCCESS);
    }

    // The shift-and-invert of the pencil of @p op (built by build_operators()
    // for @p P). A + B on the mixed space is a declib::LinearProblem; its
    // declib::LinearSolver eliminates the (homogeneous) essential dofs, so
    // on the free dofs it solves the restricted system, and takes the ST
    // options under @p prefix (MUMPS Cholesky on the monolithic matrix).
    MixedInverse(const DiscreteProblem& P, const Operators& op, const std::string& prefix)
    {
        const declib::MultiOpPtr& A = op.M;
        const declib::MultiSpacePtr& X = A->domain();
        const MPI_Comm comm = X->comm();
        const declib::MultiOpPtr B = declib::MultiOperator::create(
            {{nullptr, nullptr}, {nullptr, weight_operator(X->component(1), P.w)}}, X, A->range());
        rhs.emplace(A->range()->zeros());
        sol.emplace(X->zeros());
        auto problem = declib::LinearProblem::create(A + B, *rhs);
        solver = std::make_unique<declib::LinearSolver>(comm, declib::LinearSolverOptions{
                                                                  .prefix = prefix,
                                                                  .strategy = declib::SolverStrategy::Krylov,
                                                                  .mat_type = MATAIJ, // monolithic, for MUMPS
                                                                  .field_splits = {}});
        solver->set_problem(problem);
        // The free u-dofs: in the restricted numbering, where B is nonzero;
        // in the monolithic one, the u rows that are free.
        Vec d;
        check(MatCreateVecs(op.B, &d, nullptr));
        check(MatGetDiagonal(op.B, d));
        is_u = indices_of(d);
        check(VecDestroy(&d));
        check(ISIntersect(op.is_u, op.free, &u_free));
        declib::MultiForm wfull = X->zeros();
        check(VecCopy(P.w, wfull[1].global_vec()));
        Vec t;
        check(VecGetSubVector(wfull.global_vec(), u_free, &t));
        check(VecDuplicate(t, &wh));
        check(VecCopy(t, wh));
        check(VecRestoreSubVector(wfull.global_vec(), u_free, &t));
        check(VecSqrtAbs(wh));
        check(VecDuplicate(wh, &yu));
        PetscInt n, N;
        check(VecGetLocalSize(wh, &n));
        check(VecGetSize(wh, &N));
        check(MatCreateShell(comm, n, n, N, N, this, &S));
        check(MatShellSetOperation(S, MATOP_MULT, reinterpret_cast<void (*)(void)>(&MixedInverse::mult)));
        check(MatSetOption(S, MAT_SYMMETRIC, PETSC_TRUE));
    }
};

} // namespace

EigenResult solve_eigen(const ProblemSpec& spec_in, int level, MPI_Comm comm, const char* prefix,
                        declib::CheckpointFile* output, std::vector<declib::Form>* vectors, const MeshFactory* mesh)
{
    ProblemSpec spec = spec_in;
    spec.boundary_data = BoundaryData::Homogeneous;
    const auto P = mesh ? DiscreteProblem::build(spec, level, comm, *mesh) : DiscreteProblem::build(spec, level, comm);
    const int k = P->exact.degree();
    const Weights& W = *P->weights;
    // Exact references: the box spectrum, split and scaled for constant
    // scalar weights; none for variable weights (eigen_study() compares
    // each level with the next instead).
    const bool references = !W.active() || W.scalar_constant();
    std::vector<ExactMode> modes;
    if (!W.active())
        modes = exact_modes(spec.mesh.lengths, P->solve_boundary, k, spec.eigen_count);
    else if (references)
        modes = weighted_exact_modes(spec.mesh.lengths, P->solve_boundary, k, spec.eigen_count,
                                     W.constant_value(k - 1), W.constant_value(k), W.constant_value(k + 1));
    const auto nwant = static_cast<PetscInt>(references ? modes.size() : static_cast<std::size_t>(spec.eigen_count));

    EigenResult r;
    r.level = level;
    r.h = P->h;
    r.harmonic = static_cast<int>(P->harmonic.size());
    for (const auto& m : modes) r.exact.push_back(m.lambda);
    if (!references) r.exact.assign(static_cast<std::size_t>(nwant), std::numeric_limits<Real>::quiet_NaN());

    Operators op;
    build_operators(*P, op);
    check(MatGetSize(op.A, &r.dofs, nullptr));

    const std::string pre = prefix;
    default_option(pre, "st_type", "sinvert");
    default_option(pre, "st_ksp_type", "preonly");
    // A failed factorization must stop the solve, not feed it garbage.
    default_option(pre, "st_ksp_error_if_not_converged", "true");
#if defined(PETSC_HAVE_MUMPS)
    // A + B is symmetric quasi-definite: [-W, C; C^T, M] with W and M positive
    // definite (M = W_k for primal, W_k + D^T W_{k+1} D for mixed), so an
    // LDL^T factorization exists for every symmetric ordering and needs no
    // pivoting. MUMPS's default threshold pivoting (0.01) would delay the
    // pivots of the -W block, whose entries are O(h^2) smaller than their
    // neighbours, until its workspace overflows (INFOG(1) = -9); a tiny
    // threshold keeps the ordering. (A threshold of exactly 0 turns pivoting
    // off altogether, which gave NaNs with MUMPS's default scaling in 3D.)
    default_option(pre, "st_pc_type", "cholesky");
    default_option(pre, "st_pc_factor_mat_solver_type", "mumps");
    default_option(pre, "st_mat_mumps_cntl_1", "1e-6");
    // In parallel the few delayed pivots left still overflow MUMPS's default
    // workspace estimate (+20%) on fine 2D grids.
    default_option(pre, "st_mat_mumps_icntl_14", "200");
#else
    default_option(pre, "st_pc_type", "lu");
#endif

    // The finite spectrum lies in [0, 4 n / h_min^2].
    Real hmin = std::numeric_limits<Real>::max();
    for (std::size_t a = 0; a < spec.mesh.lengths.size(); ++a)
        hmin = std::min(hmin, spec.mesh.lengths[a] / static_cast<Real>(spec.cells_at(level)[a]));
    Real bound = 4.0 * spec.dimension / (hmin * hmin);
    if (W.active()) {
        // Weighted: scale by the largest ratio of neighbouring weights,
        // measured as weighted over unweighted inner-product weights.
        auto range = [&](Vec wv, const declib::SpacePtr& space) -> std::pair<Real, Real> {
            if (!wv) return {1, 1};
            Vec w1 = inner_product_weights(*space);
            check(VecPointwiseDivide(w1, wv, w1));
            Real lo, hi;
            check(VecMin(w1, nullptr, &lo));
            check(VecMax(w1, nullptr, &hi));
            check(VecDestroy(&w1));
            return {lo, hi};
        };
        const auto [l0, h0] = range(P->w_low, P->V_low);
        const auto [l1, h1] = range(P->w, P->V0);
        const auto [l2, h2] = range(P->w_high, P->V_high);
        bound *= std::max(P->w_low ? h1 / l0 : 0, P->w_high ? h2 / l1 : 0);
    }

    EPS eps = nullptr;
    std::vector<std::pair<Real, PetscInt>> pairs;
    // Krylov-Schur can miss copies of an exactly repeated eigenvalue (the
    // spectra of boxes have many): its Krylov space only picks them up through
    // rounding errors. Oversampling finds them most of the time; a deflated
    // second solve checks that none below the wanted ones are missing, and
    // if some are, the solve is repeated with more pairs.
    // The mixed problem is shift-inverted by hand on its u-dofs (MixedInverse):
    // its inner solver takes the ST options, prefix <prefix>st_.
    std::unique_ptr<MixedInverse> inv;
    PetscInt nmax = r.dofs; // size of the eigenproblem SLEPc sees
    if (op.mixed) {
        inv = std::make_unique<MixedInverse>(*P, op, pre + "st_");
        check(MatGetSize(inv->S, &nmax, nullptr));
    }
    // An eigensolver for nev pairs, and the eigenvalue of the pencil for one
    // of its eigenvalues (NaN if it stands for no finite one).
    auto make_eps = [&](PetscInt nev) {
        EPS e;
        check(EPSCreate(comm, &e));
        check(EPSSetOptionsPrefix(e, prefix));
        if (inv) {
            check(EPSSetOperators(e, inv->S, nullptr));
            check(EPSSetProblemType(e, EPS_HEP));
        } else {
            check(EPSSetOperators(e, op.A, op.B));
            check(EPSSetProblemType(e, EPS_GHEP));
            check(EPSSetWhichEigenpairs(e, EPS_TARGET_MAGNITUDE));
            check(EPSSetTarget(e, -1.0));
        }
        check(EPSSetDimensions(e, nev, PETSC_DETERMINE, PETSC_DETERMINE));
        check(EPSSetTolerances(e, 1e-11, 1000));
        check(EPSSetFromOptions(e));
        if (inv) {
            // The operator is already inverted: no spectral transformation,
            // and the wanted eigenvalues are the largest.
            ST st;
            check(EPSGetST(e, &st));
            check(STSetType(st, STSHIFT));
            check(STSetShift(st, 0));
            check(EPSSetWhichEigenpairs(e, EPS_LARGEST_REAL));
        }
        return e;
    };
    // Values far outside the finite spectrum would be spurious; none have
    // been seen since the mixed problem is solved on its u-dofs, but guard.
    auto eigenvalue = [&](EPS e, PetscInt i) {
        PetscScalar re, im;
        check(EPSGetEigenvalue(e, i, &re, &im));
        const Real nan = std::numeric_limits<Real>::quiet_NaN();
        if (inv && PetscRealPart(re) <= 0) return nan;
        const Real l = inv ? 1 / PetscRealPart(re) - 1 : PetscRealPart(re);
        return l < -1e-6 * bound || l > 10 * bound ? nan : l;
    };

    PetscInt nev = std::min<PetscInt>(2 * nwant + 4, nmax);
    for (int attempt = 0;; ++attempt) {
        check(EPSDestroy(&eps));
        eps = make_eps(nev);
        check(EPSSolve(eps));
        PetscInt nconv, its;
        check(EPSGetConverged(eps, &nconv));
        check(EPSGetIterationNumber(eps, &its));
        r.converged = static_cast<int>(nconv);
        r.iterations += its;

        // Eigenpairs in increasing order.
        pairs.clear();
        for (PetscInt i = 0; i < nconv; ++i) {
            const Real l = eigenvalue(eps, i);
            if (!std::isnan(l)) pairs.emplace_back(l, i);
        }
        std::sort(pairs.begin(), pairs.end());
        const bool last_try = attempt == 3 || nev == nmax;
        if (last_try) break;
        if (pairs.size() < static_cast<std::size_t>(nwant)) {
            nev = std::min<PetscInt>(2 * nev, nmax);
            continue;
        }

        // Check for missed copies: deflate everything found below a cutoff in
        // the first gap above the wanted eigenvalues, and solve again from a
        // fresh start. A missed copy is then the lowest remaining eigenvalue,
        // which Krylov-Schur does not miss.
        const Real top = pairs[static_cast<std::size_t>(nwant) - 1].first;
        Real next = top + std::max<Real>(1, top) * 1e-3;
        for (const auto& p : pairs)
            if (p.first > top + 1e-8 * std::max<Real>(1, top)) {
                next = p.first;
                break;
            }
        const Real cutoff = (top + next) / 2;
        std::vector<Vec> below;
        for (const auto& p : pairs) {
            if (p.first >= cutoff) break;
            Vec v;
            check(MatCreateVecs(inv ? inv->S : op.A, &v, nullptr));
            check(EPSGetEigenvector(eps, p.second, v, nullptr));
            below.push_back(v);
        }
        bool missed = false;
        if (static_cast<PetscInt>(below.size()) < nmax) {
            EPS check_eps = make_eps(std::min<PetscInt>(4, nmax - static_cast<PetscInt>(below.size())));
            check(EPSSetDeflationSpace(check_eps, static_cast<PetscInt>(below.size()), below.data()));
            check(EPSSolve(check_eps));
            PetscInt n2;
            check(EPSGetConverged(check_eps, &n2));
            check(EPSGetIterationNumber(check_eps, &its));
            r.iterations += its;
            for (PetscInt i = 0; i < n2; ++i) {
                const Real l = eigenvalue(check_eps, i);
                if (!std::isnan(l) && l < cutoff) missed = true;
            }
            check(EPSDestroy(&check_eps));
        }
        for (auto& v : below) check(VecDestroy(&v));
        if (!missed) break;
        nev = std::min<PetscInt>(2 * nev, nmax);
    }

    const Real nan = std::numeric_limits<Real>::quiet_NaN();
    const Real scale = std::max<Real>(1, references ? r.exact.back() : (pairs.empty() ? 1 : pairs[std::min(pairs.size(), static_cast<std::size_t>(nwant)) - 1].first));
    std::vector<declib::Form> found;
    Vec x;
    check(MatCreateVecs(op.A, &x, nullptr));
    for (std::size_t i = 0; i < static_cast<std::size_t>(nwant); ++i) {
        if (i < pairs.size()) {
            r.computed.push_back(pairs[i].first);
            if (inv) {
                check(EPSGetEigenvector(eps, pairs[i].second, inv->yu, nullptr));
                check(VecPointwiseDivide(inv->yu, inv->yu, inv->wh));
                check(VecSet(x, 0));
                check(VecISCopy(x, inv->is_u, SCATTER_FORWARD, inv->yu));
            } else {
                check(EPSGetEigenvector(eps, pairs[i].second, x, nullptr));
            }
            found.push_back(u_part(*P, op, x));
        } else {
            r.computed.push_back(nan);
        }
    }
    for (const auto& p : pairs)
        if (std::abs(p.first) < 1e-8 * scale) ++r.zero_modes;
    check(VecDestroy(&x));
    check(EPSDestroy(&eps));

    // Eigenspace errors.
    r.subspace_error.assign(static_cast<std::size_t>(nwant), nan);
    r.vector_error.assign(static_cast<std::size_t>(nwant), nan);
    for (auto [first, last] : eigenspaces(r.exact)) {
        if (!references || static_cast<std::size_t>(last) > found.size()) break;
        std::vector<declib::Form> E, H;
        for (int i = first; i < last; ++i) {
            const auto& f = modes[static_cast<std::size_t>(i)].form;
            E.push_back(P->V0->from_function(f.function(), f.field_kind()));
            H.push_back(found[static_cast<std::size_t>(i)].copy());
        }
        orthonormalize(P->w, E);
        orthonormalize(P->w, H);
        const std::size_t m = E.size();
        Real s2 = 0, verr = 0;
        for (std::size_t a = 0; a < m; ++a) {
            // Residual of E[a] after W-projection on the computed eigenspace.
            declib::Form p = E[a].copy();
            for (std::size_t b = 0; b < m; ++b) p.axpy(-weighted_dot(P->w, H[b], E[a]), H[b]);
            s2 += weighted_dot(P->w, p, p);
            verr = std::max(verr, p.norm_max() / E[a].norm_max());
        }
        const Real s = std::sqrt(s2);
        for (int i = first; i < last; ++i) {
            r.subspace_error[static_cast<std::size_t>(i)] = s;
            r.vector_error[static_cast<std::size_t>(i)] = verr;
        }
    }

    // W-normalized eigenforms.
    for (auto& f : found) {
        const Real nrm = std::sqrt(weighted_dot(P->w, f, f));
        if (nrm > 0) check(VecScale(f.global_vec(), 1 / nrm));
    }
    if (output) {
        const std::string j = std::to_string(level);
        output->save(*P->manifold, "level_" + j);
        save_coefficients(*output, *P);
        const bool proxies = k > 0 && k < spec.dimension;
        const auto kind = P->exact.field_kind();
        for (std::size_t i = 0; i < found.size(); ++i) {
            const std::string name = "mode_" + j + "_" + std::to_string(i);
            output->save(found[i], name);
            if (proxies) output->save(declib::reconstruct_proxy(found[i], kind), name + "_proxy");
        }
    }
    if (vectors) *vectors = std::move(found);
    return r;
}

#else

EigenResult solve_eigen(const ProblemSpec&, int, MPI_Comm, const char*, declib::CheckpointFile*,
                        std::vector<declib::Form>*, const MeshFactory*)
{
    throw UnsupportedError("eigenproblems need HodgeLaplacianDEC built with SLEPc");
}

#endif

std::vector<EigenResult> eigen_study(const ProblemSpec& spec, MPI_Comm comm, const char* prefix,
                                     declib::CheckpointFile* output)
{
    if (output) write_problem(*output, spec, plan_boundary_conditions(spec, *make_mesh_factory(spec)).hodge_dual);
    std::vector<EigenResult> out;
    for (int l = 0; l < spec.levels; ++l) out.push_back(solve_eigen(spec, l, comm, prefix, output));
    use_self_convergence(out);
    if (output) write_spectrum(*output, out);
    return out;
}

} // namespace hodge
