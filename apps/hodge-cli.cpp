// hodge-cli: solve Hodge Laplacian problems configured through PETSc options.
//
//   hodge-cli -hodge_dim 2 -hodge_k 1 -hodge_bc_x_low essential -hodge_bc_x_high natural -hodge_solve
//
// Options (see include/hodge/options.hpp for the problem options):
//   -hodge_describe   print the problem and how its boundary conditions are imposed (default)
//   -hodge_bc_table   print the boundary-condition mapping table (Markdown) and exit
//   -hodge_solve      solve the source problem on every refinement level and print errors and rates
#include <exception>

#include <petscsys.h>

#include "hodge/hodge.hpp"

namespace {

int run()
{
    PetscBool table = PETSC_FALSE, solve = PETSC_FALSE;
    PetscCall(PetscOptionsGetBool(nullptr, nullptr, "-hodge_bc_table", &table, nullptr));
    PetscCall(PetscOptionsGetBool(nullptr, nullptr, "-hodge_solve", &solve, nullptr));
    if (table) {
        PetscCall(PetscPrintf(PETSC_COMM_WORLD, "%s", hodge::bc_table_markdown().c_str()));
        return 0;
    }
    const hodge::ProblemSpec spec = hodge::spec_from_options();
    const auto mesh = hodge::make_mesh_factory(spec);
    const auto plan = hodge::plan_boundary_conditions(spec, *mesh);
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "%s\n%s", spec.summary().c_str(), plan.describe().c_str()));
    if (!solve) return 0;

    std::vector<hodge::SourceResult> results;
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "%6s %12s %10s %14s %14s %6s\n", "level", "h", "dofs", "err_max",
                          "err_l2", "its"));
    for (int level = 0; level < spec.levels; ++level) {
        results.push_back(hodge::solve_source(spec, level, PETSC_COMM_WORLD));
        const auto& r = results.back();
        PetscCall(PetscPrintf(PETSC_COMM_WORLD, "%6d %12.4e %10" PetscInt_FMT " %14.6e %14.6e %6" PetscInt_FMT "%s\n",
                              r.level, (double)r.h, r.dofs, (double)r.error_max, (double)r.error_l2, r.iterations,
                              r.reason > 0 ? "" : "  (not converged)"));
    }
    const auto rates = hodge::observed_rates(results);
    for (std::size_t j = 0; j < rates.size(); ++j)
        PetscCall(PetscPrintf(PETSC_COMM_WORLD, "rate %zu->%zu: %.3f\n", j, j + 1, (double)rates[j]));
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    PetscCall(PetscInitialize(&argc, &argv, nullptr, nullptr));
    int status = 0;
    try {
        status = run();
    } catch (const std::exception& e) {
        PetscPrintf(PETSC_COMM_WORLD, "hodge-cli: %s\n", e.what());
        status = 1;
    }
    PetscCall(PetscFinalize());
    return status;
}
