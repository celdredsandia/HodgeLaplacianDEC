#include "hodge/output.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>
#include <string>

#include <petscis.h>
#include <petscvec.h>
#include <petscviewerhdf5.h>

#include <declib/operators/proxy.hpp>

#include "hodge/discrete_problem.hpp"
#include "hodge/form_basis.hpp"

#ifndef HODGE_VERSION
#define HODGE_VERSION "unknown"
#endif
#ifndef HODGE_REVISION
#define HODGE_REVISION "unknown"
#endif

namespace hodge {

namespace {

void check(PetscErrorCode ierr)
{
    if (ierr) throw std::runtime_error("PETSc error " + std::to_string(static_cast<int>(ierr)));
}

const char* const group = "/hodge";
const char* const conv_group = "/hodge/convergence";
const char* const spec_group = "/hodge/spectrum";

void attr(PetscViewer v, const char* name, const std::string& value)
{
    check(PetscViewerHDF5WriteAttribute(v, group, name, PETSC_STRING, value.c_str()));
}

void attr(PetscViewer v, const char* name, PetscInt value)
{
    check(PetscViewerHDF5WriteAttribute(v, group, name, PETSC_INT, &value));
}

PetscInt read_int_attr(PetscViewer v, const char* parent, const char* name)
{
    PetscInt value = 0;
    check(PetscViewerHDF5ReadAttribute(v, parent, name, PETSC_INT, nullptr, &value));
    return value;
}

// Everything lives on rank 0, the rest pass empty arrays.
bool is_root(MPI_Comm comm)
{
    PetscMPIInt rank;
    MPI_Comm_rank(comm, &rank);
    return rank == 0;
}

void write_real(PetscViewer v, MPI_Comm comm, const char* name, const std::vector<Real>& values, PetscInt bs = 1)
{
    const bool root = is_root(comm);
    Vec x;
    check(VecCreate(comm, &x));
    check(VecSetSizes(x, root ? static_cast<PetscInt>(values.size()) : 0, PETSC_DETERMINE));
    check(VecSetBlockSize(x, bs));
    check(VecSetFromOptions(x));
    check(PetscObjectSetName(reinterpret_cast<PetscObject>(x), name));
    if (root) {
        PetscScalar* a;
        check(VecGetArray(x, &a));
        for (std::size_t i = 0; i < values.size(); ++i) a[i] = values[i];
        check(VecRestoreArray(x, &a));
    }
    check(VecView(x, v));
    check(VecDestroy(&x));
}

void write_int(PetscViewer v, MPI_Comm comm, const char* name, const std::vector<PetscInt>& values, PetscInt bs = 1)
{
    const bool root = is_root(comm);
    IS is;
    check(ISCreateGeneral(comm, root ? static_cast<PetscInt>(values.size()) : 0, values.data(), PETSC_COPY_VALUES,
                          &is));
    if (bs > 1) check(ISSetBlockSize(is, bs));
    check(PetscObjectSetName(reinterpret_cast<PetscObject>(is), name));
    check(ISView(is, v));
    check(ISDestroy(&is));
}

std::vector<Real> read_real(PetscViewer v, MPI_Comm comm, const char* name)
{
    Vec x, all;
    VecScatter sc;
    check(VecCreate(comm, &x));
    check(PetscObjectSetName(reinterpret_cast<PetscObject>(x), name));
    check(VecLoad(x, v));
    check(VecScatterCreateToAll(x, &sc, &all));
    check(VecScatterBegin(sc, x, all, INSERT_VALUES, SCATTER_FORWARD));
    check(VecScatterEnd(sc, x, all, INSERT_VALUES, SCATTER_FORWARD));
    PetscInt n;
    const PetscScalar* a;
    check(VecGetLocalSize(all, &n));
    check(VecGetArrayRead(all, &a));
    std::vector<Real> out(static_cast<std::size_t>(n));
    for (PetscInt i = 0; i < n; ++i) out[static_cast<std::size_t>(i)] = PetscRealPart(a[i]);
    check(VecRestoreArrayRead(all, &a));
    check(VecScatterDestroy(&sc));
    check(VecDestroy(&all));
    check(VecDestroy(&x));
    return out;
}

std::vector<PetscInt> read_int(PetscViewer v, MPI_Comm comm, const char* name)
{
    IS is, all;
    check(ISCreate(comm, &is));
    check(PetscObjectSetName(reinterpret_cast<PetscObject>(is), name));
    check(ISLoad(is, v));
    check(ISAllGather(is, &all));
    PetscInt n;
    const PetscInt* a;
    check(ISGetLocalSize(all, &n));
    check(ISGetIndices(all, &a));
    std::vector<PetscInt> out(a, a + n);
    check(ISRestoreIndices(all, &a));
    check(ISDestroy(&all));
    check(ISDestroy(&is));
    return out;
}

std::string boundary_string(const ProblemSpec& spec)
{
    std::string bc;
    for (std::size_t a = 0; a < spec.boundary.size(); ++a) {
        const auto& b = spec.boundary[a];
        bc += std::string(a ? ";" : "") + axis_name(static_cast<int>(a)) + ":" +
              (b.is_periodic() ? std::string("periodic") : to_string(b.low) + "/" + to_string(b.high));
    }
    return bc;
}

} // namespace

void write_problem(declib::CheckpointFile& file, const ProblemSpec& spec, bool solved_dual)
{
    PetscViewer v = file.viewer();
    check(PetscViewerHDF5WriteGroup(v, group));
    attr(v, "hodge_format_version", static_cast<PetscInt>(results_format_version));
    attr(v, "hodge_version", std::string(HODGE_VERSION));
    attr(v, "hodge_revision", std::string(HODGE_REVISION));
    attr(v, "summary", spec.summary());
    attr(v, "problem", to_string(spec.problem));
    attr(v, "dimension", static_cast<PetscInt>(spec.dimension));
    attr(v, "degree", static_cast<PetscInt>(spec.degree));
    attr(v, "orientation", to_string(spec.orientation));
    attr(v, "mapping", to_string(spec.mapping));
    attr(v, "formulation", to_string(spec.formulation));
    attr(v, "operator", to_string(spec.primal_operator));
    attr(v, "matrix_free", static_cast<PetscInt>(spec.matrix_free));
    attr(v, "boundary", boundary_string(spec));
    attr(v, "boundary_data", to_string(spec.boundary_data));
    attr(v, "levels", static_cast<PetscInt>(spec.levels));
    attr(v, "solved_form", std::string(solved_dual ? "star_u" : "u"));
    // How the proxies read the saved forms (ManufacturedForm::field_kind()).
    const int saved_degree = solved_dual ? spec.dimension - spec.degree : spec.degree;
    attr(v, "field_kind", std::string(spec.dimension == 2 && saved_degree == 1 ? "one_form" : "components"));
    attr(v, "physics", spec.coefficients.empty() ? std::string("none") : to_string(spec.coefficients.physics));
    if (!spec.coefficients.empty()) attr(v, "coefficients", spec.coefficients.summary());
}

void save_coefficients(declib::CheckpointFile& file, const DiscreteProblem& problem)
{
    if (!problem.weights || !problem.weights->active()) return;
    std::set<std::string> done;
    const std::string j = std::to_string(problem.level);
    for (int d = 0; d < 4; ++d) {
        if (!problem.weights->has(d)) continue;
        const std::string& name = problem.weights->name(d);
        if (!done.insert(name).second) continue;
        // cell_values() gives the coefficient itself, also for a reciprocal slot.
        file.save(problem.materials[d]->cell_values(*problem.manifold), "coefficient_" + name + "_" + j);
    }
}

void save_level(declib::CheckpointFile& file, const DiscreteProblem& problem, const declib::Form& x)
{
    const std::string j = std::to_string(problem.level);
    const std::string mesh = "level_" + j;
    file.save(*problem.manifold, mesh);
    declib::Form error = x.copy();
    error.axpy(-1, *problem.solution);
    const int k = problem.exact.degree();
    const bool proxies = k > 0 && k < problem.spec.dimension;
    const auto kind = problem.exact.field_kind();
    auto save = [&](const declib::Form& f, const std::string& name) {
        file.save(f, name + "_" + j);
        if (proxies) file.save(declib::reconstruct_proxy(f, kind), name + "_proxy_" + j);
    };
    save(x, "solution");
    save(*problem.solution, "exact");
    save(error, "error");
    // The exact field itself at the cell centers, in the space of the proxies,
    // to measure the error of the reconstructed field (hodge-flow collect).
    const auto R = declib::ProxyReconstruction::create(x.space_ptr(), kind);
    file.save(R->range()->from_function(problem.exact.function(), declib::FieldKind::Components),
              "exact_field_" + j);
    save_coefficients(file, problem);
}

void write_results(declib::CheckpointFile& file, const ProblemSpec& spec, const std::vector<SourceResult>& results)
{
    PetscViewer v = file.viewer();
    const MPI_Comm comm = file.comm();
    check(PetscViewerHDF5WriteGroup(v, conv_group));
    check(PetscViewerHDF5PushGroup(v, conv_group));
    std::vector<PetscInt> level, dofs, harmonic, iterations, reason, cells;
    std::vector<Real> h, emax, el2, el2d, el2s;
    for (const auto& r : results) {
        level.push_back(r.level);
        dofs.push_back(r.dofs);
        harmonic.push_back(r.harmonic);
        iterations.push_back(r.iterations);
        reason.push_back(static_cast<PetscInt>(r.reason));
        for (PetscInt c : spec.cells_at(r.level)) cells.push_back(c);
        h.push_back(r.h);
        emax.push_back(r.error_max);
        el2.push_back(r.error_l2);
        el2d.push_back(r.error_l2_d);
        el2s.push_back(r.error_l2_delta);
    }
    write_int(v, comm, "level", level);
    write_int(v, comm, "dofs", dofs);
    write_int(v, comm, "harmonic", harmonic);
    write_int(v, comm, "iterations", iterations);
    write_int(v, comm, "reason", reason);
    write_int(v, comm, "cells", cells, spec.dimension);
    write_real(v, comm, "h", h);
    write_real(v, comm, "error_max", emax);
    write_real(v, comm, "error_l2", el2);
    write_real(v, comm, "error_l2_d", el2d);
    write_real(v, comm, "error_l2_delta", el2s);
    check(PetscViewerHDF5PopGroup(v));
    const PetscInt n = static_cast<PetscInt>(results.size());
    check(PetscViewerHDF5WriteAttribute(v, conv_group, "levels", PETSC_INT, &n));
}

std::vector<SourceResult> read_results(declib::CheckpointFile& file)
{
    PetscViewer v = file.viewer();
    const MPI_Comm comm = file.comm();
    const PetscInt version = read_int_attr(v, group, "hodge_format_version");
    if (version != results_format_version)
        throw std::runtime_error("unsupported results format version " + std::to_string(version));
    const auto n = static_cast<std::size_t>(read_int_attr(v, conv_group, "levels"));
    std::vector<SourceResult> out(n);
    check(PetscViewerHDF5PushGroup(v, conv_group));
    const auto level = read_int(v, comm, "level"), dofs = read_int(v, comm, "dofs"),
               harmonic = read_int(v, comm, "harmonic"), iterations = read_int(v, comm, "iterations"),
               reason = read_int(v, comm, "reason");
    const auto h = read_real(v, comm, "h"), emax = read_real(v, comm, "error_max"),
               el2 = read_real(v, comm, "error_l2"), el2d = read_real(v, comm, "error_l2_d"),
               el2s = read_real(v, comm, "error_l2_delta");
    check(PetscViewerHDF5PopGroup(v));
    for (std::size_t i = 0; i < n; ++i) {
        auto& r = out[i];
        r.level = static_cast<int>(level.at(i));
        r.dofs = dofs.at(i);
        r.harmonic = static_cast<int>(harmonic.at(i));
        r.iterations = iterations.at(i);
        r.reason = static_cast<KSPConvergedReason>(reason.at(i));
        r.h = h.at(i);
        r.error_max = emax.at(i);
        r.error_l2 = el2.at(i);
        r.error_l2_d = el2d.at(i);
        r.error_l2_delta = el2s.at(i);
    }
    return out;
}

void write_spectrum(declib::CheckpointFile& file, const std::vector<EigenResult>& results)
{
    PetscViewer v = file.viewer();
    const MPI_Comm comm = file.comm();
    const std::size_t modes = results.empty() ? 0 : results.front().exact.size();
    check(PetscViewerHDF5WriteGroup(v, spec_group));
    check(PetscViewerHDF5PushGroup(v, spec_group));
    std::vector<PetscInt> level, dofs, harmonic, zero, conv, its;
    std::vector<Real> h, exact, computed, sub, vec;
    for (const auto& r : results) {
        if (r.exact.size() != modes) throw std::runtime_error("write_spectrum: levels with different mode counts");
        level.push_back(r.level);
        dofs.push_back(r.dofs);
        harmonic.push_back(r.harmonic);
        zero.push_back(r.zero_modes);
        conv.push_back(r.converged);
        its.push_back(r.iterations);
        h.push_back(r.h);
        exact.insert(exact.end(), r.exact.begin(), r.exact.end());
        computed.insert(computed.end(), r.computed.begin(), r.computed.end());
        sub.insert(sub.end(), r.subspace_error.begin(), r.subspace_error.end());
        vec.insert(vec.end(), r.vector_error.begin(), r.vector_error.end());
    }
    const auto bs = static_cast<PetscInt>(std::max<std::size_t>(modes, 1));
    write_int(v, comm, "level", level);
    write_int(v, comm, "dofs", dofs);
    write_int(v, comm, "harmonic", harmonic);
    write_int(v, comm, "zero_modes", zero);
    write_int(v, comm, "converged", conv);
    write_int(v, comm, "iterations", its);
    write_real(v, comm, "h", h);
    write_real(v, comm, "exact", exact, bs);
    write_real(v, comm, "computed", computed, bs);
    write_real(v, comm, "subspace_error", sub, bs);
    write_real(v, comm, "vector_error", vec, bs);
    check(PetscViewerHDF5PopGroup(v));
    const auto nl = static_cast<PetscInt>(results.size());
    const auto nm = static_cast<PetscInt>(modes);
    check(PetscViewerHDF5WriteAttribute(v, spec_group, "levels", PETSC_INT, &nl));
    check(PetscViewerHDF5WriteAttribute(v, spec_group, "modes", PETSC_INT, &nm));
}

std::vector<EigenResult> read_spectrum(declib::CheckpointFile& file)
{
    PetscViewer v = file.viewer();
    const MPI_Comm comm = file.comm();
    const PetscInt version = read_int_attr(v, group, "hodge_format_version");
    if (version != results_format_version)
        throw std::runtime_error("unsupported results format version " + std::to_string(version));
    const auto nl = static_cast<std::size_t>(read_int_attr(v, spec_group, "levels"));
    const auto nm = static_cast<std::size_t>(read_int_attr(v, spec_group, "modes"));
    check(PetscViewerHDF5PushGroup(v, spec_group));
    const auto level = read_int(v, comm, "level"), dofs = read_int(v, comm, "dofs"),
               harmonic = read_int(v, comm, "harmonic"), zero = read_int(v, comm, "zero_modes"),
               conv = read_int(v, comm, "converged"), its = read_int(v, comm, "iterations");
    const auto h = read_real(v, comm, "h"), exact = read_real(v, comm, "exact"),
               computed = read_real(v, comm, "computed"), sub = read_real(v, comm, "subspace_error"),
               vec = read_real(v, comm, "vector_error");
    check(PetscViewerHDF5PopGroup(v));
    std::vector<EigenResult> out(nl);
    for (std::size_t i = 0; i < nl; ++i) {
        auto& r = out[i];
        r.level = static_cast<int>(level.at(i));
        r.dofs = dofs.at(i);
        r.harmonic = static_cast<int>(harmonic.at(i));
        r.zero_modes = static_cast<int>(zero.at(i));
        r.converged = static_cast<int>(conv.at(i));
        r.iterations = its.at(i);
        r.h = h.at(i);
        auto slice = [&](const std::vector<Real>& a) {
            return std::vector<Real>(a.begin() + static_cast<std::ptrdiff_t>(i * nm),
                                     a.begin() + static_cast<std::ptrdiff_t>((i + 1) * nm));
        };
        r.exact = slice(exact);
        r.computed = slice(computed);
        r.subspace_error = slice(sub);
        r.vector_error = slice(vec);
    }
    return out;
}

std::string read_summary(declib::CheckpointFile& file)
{
    char* value = nullptr;
    check(PetscViewerHDF5ReadAttribute(file.viewer(), group, "summary", PETSC_STRING, nullptr, &value));
    std::string s(value ? value : "");
    check(PetscFree(value));
    return s;
}

} // namespace hodge
