#include "hodge/assembly.hpp"

#include <stdexcept>
#include <string>
#include <vector>

#include <declib/operators/composed.hpp>
#include <declib/operators/derived.hpp>
#include <declib/operators/exterior_derivative.hpp>

namespace hodge {

namespace {

void check(PetscErrorCode ierr)
{
    if (ierr) throw std::runtime_error("PETSc error " + std::to_string(static_cast<int>(ierr)));
}

// D_k^T W_{k+1} D_k on @p U (the solved space unless given).
declib::OpPtr upper_block(const DiscreteProblem& P, declib::SpacePtr U = nullptr)
{
    const declib::OpPtr D = declib::ExteriorDerivative::create(U ? U : P.V);
    return declib::transpose(D) * weight_operator(P.V_high, P.w_high) * D;
}

} // namespace

declib::OpPtr weight_operator(const declib::SpacePtr& space, Vec w, Real scale)
{
    declib::Form d = space->zeros();
    check(VecCopy(w, d.global_vec()));
    if (scale != 1) check(VecScale(d.global_vec(), scale));
    return declib::diagonal(std::move(d));
}

declib::OpPtr primal_operator(const DiscreteProblem& P, PrimalOperator op)
{
    const declib::OpPtr W = weight_operator(P.V, P.w);
    if (op == PrimalOperator::DecLib) return W * declib::hodge_laplacian(P.V, P.materials);
    declib::OpPtr K;
    if (P.V_low) {
        // W_k D P W^{-1} D^T W_k, with P W^{-1} one diagonal.
        Vec s;
        check(VecDuplicate(P.p_low, &s));
        check(VecPointwiseDivide(s, P.p_low, P.w_low));
        const declib::OpPtr D = declib::ExteriorDerivative::create(P.V_low);
        K = W * D * weight_operator(P.V_low, s) * declib::transpose(D) * W;
        check(VecDestroy(&s));
    }
    if (P.V_high) K = K ? K + upper_block(P) : upper_block(P);
    return K;
}

Mat assemble_primal(const DiscreteProblem& P, PrimalOperator op) { return primal_operator(P, op)->assemble(MATAIJ); }

declib::ComposedPtr primal_affine_operator(const DiscreteProblem& P, PrimalOperator op)
{
    const auto u = declib::Expr::argument(P.V, "u");
    const declib::OpPtr W = weight_operator(P.V, P.w);
    const auto G = declib::ComposedOperator::create((*W)(declib::hodge_laplacian(u, P.materials)), {u}, "W L_w u");
    if (op == PrimalOperator::DecLib) return G;
    // The hand-built linear part, with the constant part of the DecLib
    // operator: G(0) on a form without boundary data holds only the data
    // that the conditions declare on intermediate forms.
    const declib::Form c = (*G)(P.V->zeros());
    return declib::ComposedOperator::create((*primal_operator(P, op))(u) + declib::Expr::constant(c.copy(), "data"),
                                            {u}, "K u + data");
}

declib::MultiSpacePtr mixed_space(const DiscreteProblem& P, bool homogeneous)
{
    if (!P.V_low) throw SpecError("the mixed formulation needs a k-form with k >= 1");
    if (!homogeneous) return declib::MultiFormSpace::create({P.V_sigma, P.V}, {"sigma", "u"});
    // The same regions with zero data, for the eigenproblem.
    declib::SpacePtr S = P.V_low, U = P.V0;
    if (P.has_essential_dofs()) {
        std::vector<declib::EssentialCondition> zero;
        for (const auto& c : P.V->essential_conditions()) {
            declib::EssentialCondition z;
            z.region = c.region;
            zero.push_back(std::move(z));
        }
        S = P.V_low->with_essential(zero);
        U = P.V0->with_essential(zero);
    }
    return declib::MultiFormSpace::create({S, U}, {"sigma", "u"});
}

declib::MultiOpPtr mixed_operator(const DiscreteProblem& P, bool homogeneous)
{
    const auto X = mixed_space(P, homogeneous);
    const declib::SpacePtr& S = X->component(0);
    const declib::OpPtr W = weight_operator(X->component(1), P.w);
    const declib::OpPtr D = declib::ExteriorDerivative::create(S);
    const declib::OpPtr A00 = weight_operator(S, P.w_low, -1);
    const declib::OpPtr A10 = W * D;                    // W_k D
    const declib::OpPtr A01 = declib::transpose(D) * W; // D^T W_k
    const declib::OpPtr A11 = P.V_high ? upper_block(P, X->component(1)) : nullptr;
    return declib::MultiOperator::create({{A00, A01}, {A10, A11}}, X);
}

declib::ComposedPtr mixed_affine_operator(const DiscreteProblem& P)
{
    const auto X = mixed_space(P);
    const auto s = declib::Expr::argument(X->component(0), "sigma");
    const auto u = declib::Expr::argument(X->component(1), "u");
    const auto t = declib::hodge_laplacian_terms(u, P.materials);
    const declib::OpPtr W = weight_operator(P.V, P.w);
    const declib::OpPtr W0 = weight_operator(P.V_low, P.w_low);
    const declib::OpPtr D = declib::ExteriorDerivative::create(X->component(0));
    // -W_{k-1} sigma + W_{k-1} delta_w u  and  W_k d sigma + W_k delta_w d u,
    // with the data of *_w u and *_w du in the codifferentials; the data of
    // sigma and u themselves are written by the solver.
    declib::Expr row0 = (*weight_operator(P.V_low, P.w_low, -1))(s) + (*W0)(t.codifferential);
    declib::Expr row1 = (*W)((*D)(s));
    if (t.codifferential_of_derivative) row1 = row1 + (*W)(t.codifferential_of_derivative);
    return declib::ComposedOperator::create({row0, row1}, {s, u}, "mixed W L_w");
}

} // namespace hodge
