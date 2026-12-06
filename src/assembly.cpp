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

declib::MultiSpacePtr mixed_space(const DiscreteProblem& P, bool homogeneous)
{
    if (!P.V_low) throw SpecError("the mixed formulation needs a k-form with k >= 1");
    declib::SpacePtr S = P.V_low, U = P.V;
    if (P.has_essential_dofs()) {
        // sigma = tr delta u on the (k-1)-dofs of the essential regions.
        std::vector<declib::EssentialCondition> conditions, zero_u;
        for (const auto& c : P.V->essential_conditions()) {
            declib::EssentialCondition s{c.region, std::nullopt, c.kind, nullptr};
            if (P.sigma_value && !homogeneous) {
                s.value = P.sigma_value->function;
                s.kind = P.sigma_value->kind;
            }
            conditions.push_back(std::move(s));
            zero_u.push_back(declib::EssentialCondition{c.region, std::nullopt, c.kind, nullptr});
        }
        S = P.V_low->with_essential(conditions);
        if (homogeneous) U = P.V0->with_essential(zero_u);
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

} // namespace hodge
