#include "hodge/assembly.hpp"

#include <stdexcept>
#include <string>
#include <vector>

#include <declib/operators/derived.hpp>
#include <declib/operators/exterior_derivative.hpp>

namespace hodge {

namespace {

void check(PetscErrorCode ierr)
{
    if (ierr) throw std::runtime_error("PETSc error " + std::to_string(static_cast<int>(ierr)));
}

// diag(d) as an assembled MATAIJ.
Mat diagonal_matrix(Vec d)
{
    MPI_Comm comm;
    PetscInt nlocal, N;
    check(PetscObjectGetComm(reinterpret_cast<PetscObject>(d), &comm));
    check(VecGetLocalSize(d, &nlocal));
    check(VecGetSize(d, &N));
    Mat A;
    check(MatCreate(comm, &A));
    check(MatSetSizes(A, nlocal, nlocal, N, N));
    check(MatSetType(A, MATAIJ));
    std::vector<PetscInt> dnnz(static_cast<std::size_t>(nlocal), 1), onnz(static_cast<std::size_t>(nlocal), 0);
    check(MatXAIJSetPreallocation(A, 1, dnnz.data(), onnz.data(), nullptr, nullptr));
    check(MatDiagonalSet(A, d, INSERT_VALUES));
    check(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
    check(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));
    return A;
}

// D_k^T W_{k+1} D_k.
Mat upper_block(const DiscreteProblem& P)
{
    Mat D = declib::ExteriorDerivative::create(P.V0)->assemble(MATAIJ);
    Mat F, K;
    check(MatDuplicate(D, MAT_COPY_VALUES, &F));
    check(MatDiagonalScale(F, P.w_high, nullptr));
    check(MatTransposeMatMult(D, F, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &K));
    check(MatDestroy(&F));
    check(MatDestroy(&D));
    return K;
}

} // namespace

Mat assemble_primal(const DiscreteProblem& P, PrimalOperator op)
{
    if (op == PrimalOperator::DecLib) {
        Mat A = declib::hodge_laplacian(P.V, P.materials)->assemble(MATAIJ);
        check(MatDiagonalScale(A, P.w, nullptr));
        return A;
    }
    Mat K = nullptr;
    if (P.V_low) {
        // W_k D P W^{-1} D^T W_k.
        Mat D = declib::ExteriorDerivative::create(P.V_low)->assemble(MATAIJ);
        Mat E;
        Vec s;
        check(VecDuplicate(P.p_low, &s));
        check(VecPointwiseDivide(s, P.p_low, P.w_low));
        check(MatDuplicate(D, MAT_COPY_VALUES, &E));
        check(MatDiagonalScale(E, nullptr, s));
        check(MatMatTransposeMult(E, D, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &K));
        check(MatDiagonalScale(K, P.w, P.w));
        check(MatDestroy(&E));
        check(MatDestroy(&D));
        check(VecDestroy(&s));
    }
    if (P.V_high) {
        Mat K2 = upper_block(P);
        if (K) {
            check(MatAXPY(K, 1, K2, DIFFERENT_NONZERO_PATTERN));
            check(MatDestroy(&K2));
        } else {
            K = K2;
        }
    }
    return K;
}

MixedSystem::~MixedSystem()
{
    MatDestroy(&A);
    ISDestroy(&is_sigma);
    ISDestroy(&is_u);
}

std::unique_ptr<MixedSystem> assemble_mixed(const DiscreteProblem& P)
{
    if (!P.V_low) throw SpecError("the mixed formulation needs a k-form with k >= 1");
    Vec mw;
    check(VecDuplicate(P.w_low, &mw));
    check(VecAXPY(mw, -1, P.w_low));
    Mat A00 = diagonal_matrix(mw);
    check(VecDestroy(&mw));

    Mat D = declib::ExteriorDerivative::create(P.V_low)->assemble(MATAIJ);
    Mat A10, A01;
    check(MatDuplicate(D, MAT_COPY_VALUES, &A10));
    check(MatDiagonalScale(A10, P.w, nullptr)); // W_k D
    check(MatTranspose(A10, MAT_INITIAL_MATRIX, &A01)); // D^T W_k
    check(MatDestroy(&D));
    Mat A11 = P.V_high ? upper_block(P) : nullptr;

    Mat blocks[4] = {A00, A01, A10, A11};
    MPI_Comm comm;
    check(PetscObjectGetComm(reinterpret_cast<PetscObject>(A00), &comm));
    Mat N;
    check(MatCreateNest(comm, 2, nullptr, 2, nullptr, blocks, &N));
    auto S = std::make_unique<MixedSystem>();
    IS rows[2];
    check(MatNestGetISs(N, rows, nullptr));
    check(ISDuplicate(rows[0], &S->is_sigma));
    check(ISCopy(rows[0], S->is_sigma));
    check(ISDuplicate(rows[1], &S->is_u));
    check(ISCopy(rows[1], S->is_u));
    check(MatConvert(N, MATAIJ, MAT_INITIAL_MATRIX, &S->A));
    check(MatDestroy(&N));
    for (Mat& b : blocks) check(MatDestroy(&b));
    return S;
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

namespace {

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

} // namespace

IS mixed_essential_rows(const DiscreteProblem& P, const MixedSystem& S)
{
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
        IS mu = to_monolithic(S.is_u, layout_u.global_vec(), fu);
        append(mu);
        IS fs = P.V_low->boundary_indices(c.region);
        IS ms = to_monolithic(S.is_sigma, layout_s.global_vec(), fs);
        append(ms);
        for (IS* is : {&fu, &mu, &fs, &ms}) check(ISDestroy(is));
    }
    MPI_Comm comm;
    check(PetscObjectGetComm(reinterpret_cast<PetscObject>(S.A), &comm));
    IS rows;
    check(ISCreateGeneral(comm, static_cast<PetscInt>(all.size()), all.data(), PETSC_COPY_VALUES, &rows));
    check(ISSortRemoveDups(rows));
    return rows;
}

} // namespace hodge
