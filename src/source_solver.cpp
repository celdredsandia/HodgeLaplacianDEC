#include "hodge/source_solver.hpp"

#include <cmath>

#include <declib/forms/form.hpp>
#include <declib/operators/derived.hpp>
#include <declib/operators/essential.hpp>
#include <declib/operators/pairing.hpp>

#include "hodge/manufactured.hpp"
#include "hodge/mesh_factory.hpp"

namespace hodge {

namespace {

void check(PetscErrorCode ierr)
{
    if (ierr) throw std::runtime_error("PETSc error " + std::to_string(static_cast<int>(ierr)));
}

} // namespace

SourceResult solve_source(const ProblemSpec& spec, int level, MPI_Comm comm, const char* prefix)
{
    if (spec.problem != ProblemKind::Source) throw SpecError("solve_source needs a source problem");
    if (spec.formulation != Formulation::Primal) throw SpecError("the mixed formulation arrives in step 2");

    const auto mesh = make_mesh_factory(spec);
    const auto M = mesh->build(spec, level, comm);
    const BCPlan plan = plan_boundary_conditions(spec, *mesh);
    const ManufacturedForm u = ManufacturedForm::for_spec(spec);
    const ManufacturedForm w = plan.hodge_dual ? u.star() : u;

    const auto V = plan.solve_space(*M);
    // On a space with essential conditions DecLib builds the relative
    // Laplacian d P delta + delta d, so apply_essential finishes the job.
    const auto L = declib::hodge_laplacian(V);
    Mat A = L->assemble(MATAIJ);
    declib::Form b = V->from_function(w.laplacian().function(), w.field_kind());
    declib::Form x = V->zeros();
    if (!plan.essential_conditions().empty()) declib::apply_essential(*V, A, x, b);

    KSP ksp;
    check(KSPCreate(comm, &ksp));
    check(KSPSetOptionsPrefix(ksp, prefix));
    check(KSPSetOperators(ksp, A, A));
    check(KSPSetType(ksp, KSPGMRES));
    check(KSPGMRESSetRestart(ksp, 200));
    check(KSPSetTolerances(ksp, 1e-12, 1e-14, PETSC_DEFAULT, 10000));
    check(KSPSetInitialGuessNonzero(ksp, PETSC_TRUE));
    check(KSPSetFromOptions(ksp));
    check(KSPSolve(ksp, b.global_vec(), x.global_vec()));

    SourceResult r;
    r.level = level;
    r.h = mesh->mesh_size(spec, level);
    r.dofs = V->global_size();
    check(KSPGetConvergedReason(ksp, &r.reason));
    check(KSPGetIterationNumber(ksp, &r.iterations));
    check(KSPDestroy(&ksp));
    check(MatDestroy(&A));

    const declib::Form exact = V->from_function(w.function(), w.field_kind());
    declib::Form e = x.copy();
    e.axpy(-1, exact);
    r.error_max = e.norm_max() / exact.norm_max();
    const auto mass = declib::mass(V);
    const auto pair = declib::TopologicalPairing::create(V);
    const Real ee = (*pair)(e, (*mass)(e));
    const Real uu = (*pair)(exact, (*mass)(exact));
    r.error_l2 = std::sqrt(std::abs(ee) / std::abs(uu));
    return r;
}

std::vector<Real> observed_rates(const std::vector<SourceResult>& results)
{
    std::vector<Real> rates;
    for (std::size_t j = 0; j + 1 < results.size(); ++j)
        rates.push_back(std::log(results[j].error_max / results[j + 1].error_max) /
                        std::log(results[j].h / results[j + 1].h));
    return rates;
}

} // namespace hodge
