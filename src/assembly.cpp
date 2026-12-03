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
        Mat A = declib::hodge_laplacian(P.V)->assemble(MATAIJ);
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

} // namespace hodge
