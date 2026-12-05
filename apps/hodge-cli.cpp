// hodge-cli: solve Hodge Laplacian problems configured through PETSc options.
//
//   hodge-cli -hodge_dim 2 -hodge_k 1 -hodge_bc_x_low essential -hodge_bc_x_high natural -hodge_solve
//
// Options (see include/hodge/options.hpp for the problem options):
//   -hodge_describe   print the problem and how its boundary conditions are imposed (default)
//   -hodge_bc_table   print the boundary-condition mapping table (Markdown) and exit
//   -hodge_solve      solve on every refinement level and print errors and rates: the source
//                     problem, or with -hodge_problem eigen the lowest -hodge_eigen_count eigenpairs
//   -hodge_output FILE.h5  with -hodge_solve, write meshes, fields and convergence data to an HDF5
//                     results file (include/hodge/output.hpp) and an XDMF file FILE.xmf next to it
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <petscsys.h>
#ifdef HODGE_HAVE_SLEPC
#include <slepcsys.h>
#endif

#include "hodge/hodge.hpp"

namespace {

// The source problem on every level: errors per level, then observed rates.
void run_source(const hodge::ProblemSpec& spec, declib::CheckpointFile* file)
{
    std::vector<hodge::SourceResult> results;
    PetscPrintf(PETSC_COMM_WORLD, "%6s %12s %10s %4s %12s %12s %12s %12s %6s\n", "level", "h", "dofs", "harm", "err_max",
                "err_l2", "err_l2_d", "err_l2_delta", "its");
    for (int level = 0; level < spec.levels; ++level) {
        results.push_back(hodge::solve_source(spec, level, PETSC_COMM_WORLD, "hodge_", file));
        const auto& r = results.back();
        PetscPrintf(PETSC_COMM_WORLD, "%6d %12.4e %10" PetscInt_FMT " %4d %12.4e %12.4e %12.4e %12.4e %6" PetscInt_FMT "%s\n",
                    r.level, (double)r.h, r.dofs, r.harmonic, (double)r.error_max, (double)r.error_l2,
                    (double)r.error_l2_d, (double)r.error_l2_delta, r.iterations,
                    r.reason > 0 ? "" : "  (not converged)");
    }
    const auto rates = hodge::observed_rates(results);
    const auto rates_l2 = hodge::observed_rates(results, &hodge::SourceResult::error_l2);
    for (std::size_t j = 0; j < rates.size(); ++j)
        PetscPrintf(PETSC_COMM_WORLD, "rate %zu->%zu: max %.3f  l2 %.3f\n", j, j + 1, (double)rates[j],
                    (double)rates_l2[j]);
    if (file) hodge::write_results(*file, spec, results);
}

// The eigenproblem on every level: a summary per level, then each mode's
// eigenvalues, errors and rates.
void run_eigen(const hodge::ProblemSpec& spec, declib::CheckpointFile* file)
{
    std::vector<hodge::EigenResult> results;
    PetscPrintf(PETSC_COMM_WORLD, "%6s %12s %10s %6s %6s %6s %6s\n", "level", "h", "dofs", "modes", "conv", "zero",
                "betti");
    for (int level = 0; level < spec.levels; ++level) {
        results.push_back(hodge::solve_eigen(spec, level, PETSC_COMM_WORLD, "hodge_eigen_", file));
        const auto& r = results.back();
        PetscPrintf(PETSC_COMM_WORLD, "%6d %12.4e %10" PetscInt_FMT " %6zu %6d %6d %6d\n", r.level, (double)r.h, r.dofs,
                    r.exact.size(), r.converged, r.zero_modes, r.harmonic);
    }
    // Variable weights: no exact spectrum, so each level is compared with the next.
    const bool self = !hodge::has_references(results.front());
    hodge::use_self_convergence(results);
    if (file) hodge::write_spectrum(*file, results);
    if (self && results.size() < 2) return;
    if (self) PetscPrintf(PETSC_COMM_WORLD, "no exact spectrum: 'exact' is the next finer level\n");
    std::vector<hodge::EigenResult> shown(results.begin(), results.end() - (self ? 1 : 0));
    const auto& last = shown.back();
    PetscPrintf(PETSC_COMM_WORLD, "%4s %14s %14s %11s %11s %11s %7s %7s\n", "mode", "exact", "computed", "rel_err",
                "angle", "vec_max", "rate", "angle_r");
    for (std::size_t i = 0; i < last.exact.size(); ++i) {
        const auto rate = hodge::eigen_rates(shown, i);
        const auto arate = hodge::eigen_rates(shown, i, &hodge::EigenResult::subspace_error);
        PetscPrintf(PETSC_COMM_WORLD, "%4zu %14.8f %14.8f %11.3e %11.3e %11.3e %7.2f %7.2f\n", i,
                    (double)last.exact[i], (double)last.computed[i], (double)last.eigenvalue_error(i),
                    (double)last.subspace_error[i], (double)last.vector_error[i],
                    rate.empty() ? 0.0 : (double)rate.back(), arate.empty() ? 0.0 : (double)arate.back());
    }
}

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

    char path[PETSC_MAX_PATH_LEN] = "";
    PetscBool has_output = PETSC_FALSE;
    PetscCall(PetscOptionsGetString(nullptr, nullptr, "-hodge_output", path, sizeof path, &has_output));
    std::shared_ptr<declib::CheckpointFile> file;
    if (has_output) {
        if (!declib::CheckpointFile::available())
            throw std::runtime_error("-hodge_output needs DecLib built with HDF5 (a PETSc configured with HDF5)");
        file = declib::CheckpointFile::open(PETSC_COMM_WORLD, path, declib::FileMode::Write);
        hodge::write_problem(*file, spec, plan.hodge_dual);
    }

    if (spec.problem == hodge::ProblemKind::Eigen)
        run_eigen(spec, file.get());
    else
        run_source(spec, file.get());

    if (file) {
        std::string xdmf(path);
        const auto dot = xdmf.find_last_of('.');
        const auto slash = xdmf.find_last_of('/');
        if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) xdmf.erase(dot);
        xdmf += ".xmf";
        file->write_xdmf(xdmf);
        file->close();
        PetscCall(PetscPrintf(PETSC_COMM_WORLD, "wrote %s and %s\n", path, xdmf.c_str()));
    }
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
#ifdef HODGE_HAVE_SLEPC
    PetscCall(SlepcInitialize(&argc, &argv, nullptr, nullptr));
#else
    PetscCall(PetscInitialize(&argc, &argv, nullptr, nullptr));
#endif
    int status = 0;
    try {
        status = run();
    } catch (const std::exception& e) {
        PetscPrintf(PETSC_COMM_WORLD, "hodge-cli: %s\n", e.what());
        status = 1;
    }
#ifdef HODGE_HAVE_SLEPC
    PetscCall(SlepcFinalize());
#else
    PetscCall(PetscFinalize());
#endif
    return status;
}
