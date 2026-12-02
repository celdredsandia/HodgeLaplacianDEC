#include "hodge/laplacian.hpp"

#include <stdexcept>
#include <string>

#include <declib/forms/form.hpp>
#include <declib/manifold/discrete_manifold.hpp>
#include <declib/operators/derived.hpp>
#include <declib/operators/exterior_derivative.hpp>

namespace hodge {

namespace {

void check(PetscErrorCode ierr)
{
    if (ierr) throw std::runtime_error("PETSc error " + std::to_string(static_cast<int>(ierr)));
}

} // namespace

BoundaryProjection::BoundaryProjection(declib::SpacePtr space, const std::vector<declib::BoundaryRegion>& regions)
    : space_(std::move(space))
{
    if (space_->cells().complex != Complex::Primal)
        throw UnsupportedError("BoundaryProjection: the space must be hosted on the primal complex");
    declib::Form ones = space_->zeros();
    ones.fill(1);
    check(VecDuplicate(ones.global_vec(), &mask_));
    check(VecCopy(ones.global_vec(), mask_));
    for (const auto& r : regions) {
        IS is = space_->boundary_indices(r);
        check(VecISSet(mask_, is, 0.0));
        check(ISDestroy(&is));
    }
}

BoundaryProjection::~BoundaryProjection() { VecDestroy(&mask_); }

std::shared_ptr<const BoundaryProjection> BoundaryProjection::create(declib::SpacePtr space,
                                                                     const std::vector<declib::BoundaryRegion>& regions)
{
    return std::shared_ptr<const BoundaryProjection>(new BoundaryProjection(std::move(space), regions));
}

void BoundaryProjection::apply(const declib::Form& x, declib::Form& y) const
{
    check_args(x, y);
    check(VecPointwiseMult(y.global_vec(), x.global_vec(), mask_));
}

Mat BoundaryProjection::assemble(MatType type) const
{
    MPI_Comm comm;
    PetscInt nlocal, N;
    check(PetscObjectGetComm(reinterpret_cast<PetscObject>(mask_), &comm));
    check(VecGetLocalSize(mask_, &nlocal));
    check(VecGetSize(mask_, &N));
    Mat A;
    check(MatCreate(comm, &A));
    check(MatSetSizes(A, nlocal, nlocal, N, N));
    check(MatSetType(A, type));
    std::vector<PetscInt> dnnz(static_cast<std::size_t>(nlocal), 1), onnz(static_cast<std::size_t>(nlocal), 0);
    check(MatXAIJSetPreallocation(A, 1, dnnz.data(), onnz.data(), nullptr, nullptr));
    check(MatDiagonalSet(A, mask_, INSERT_VALUES));
    check(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
    check(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));
    return A;
}

declib::OpPtr hodge_operator(const BCPlan& plan, const declib::DiscreteManifold& M)
{
    const auto V = plan.solve_space(M);
    const auto conditions = plan.essential_conditions();
    const int n = M.dimension();
    const int k = V->type().degree;
    if (conditions.empty() || k == 0) return declib::hodge_laplacian(V);

    std::vector<declib::BoundaryRegion> regions;
    for (const auto& c : conditions) regions.push_back(c.region);
    // d P delta on the essential faces, plus delta d.
    const declib::OpPtr delta = declib::codifferential(V);
    const declib::OpPtr P = BoundaryProjection::create(delta->range(), regions);
    const declib::OpPtr d_low = declib::ExteriorDerivative::create(delta->range());
    declib::OpPtr L = d_low * (P * delta);
    if (k < n) {
        const declib::OpPtr d = declib::ExteriorDerivative::create(V);
        L = L + declib::codifferential(d->range()) * d;
    }
    return L;
}

} // namespace hodge
