// Results files: the convergence data, the problem description and the
// per-level meshes and fields round-trip through a declib::CheckpointFile,
// on any number of ranks.
#include <algorithm>
#include <cstdio>
#include <string>

#include <declib/io/checkpoint.hpp>

#include "common.hpp"

using namespace hodge;

namespace {

// A file name shared by all ranks, distinct per test case and rank count
// (CTest runs the 1-, 2- and 4-rank suites concurrently).
std::string file_name(const std::string& stem)
{
    PetscMPIInt size;
    MPI_Comm_size(PETSC_COMM_WORLD, &size);
    return "hodge_output_" + stem + "_np" + std::to_string(size) + ".h5";
}

Real max_diff(const declib::Form& a, const declib::Form& b)
{
    Vec d;
    VecDuplicate(a.global_vec(), &d);
    VecWAXPY(d, -1, b.global_vec(), a.global_vec());
    PetscReal r;
    VecNorm(d, NORM_INFINITY, &r);
    VecDestroy(&d);
    return r;
}

struct Case {
    const char* stem;
    ProblemSpec spec;
};

std::vector<Case> cases()
{
    const AxisBC EN{BCKind::Essential, BCKind::Natural}, NN = AxisBC::both(BCKind::Natural);
    auto with = [](ProblemSpec s, Formulation f) {
        s.formulation = f;
        s.boundary_data = BoundaryData::Inhomogeneous;
        s.levels = 2;
        s.validate();
        return s;
    };
    return {
        {"2d_k1", with(test::make_spec(2, 1, Orientation::Twisted, GridMapping::straight_on_primal(), {EN, NN}, 8),
                       Formulation::Mixed)},
        {"1d_k0", with(test::make_spec(1, 0, Orientation::Straight, GridMapping::straight_on_primal(),
                                       {AxisBC::periodic()}, 8),
                       Formulation::Primal)},
        {"3d_k2", with(test::make_spec(3, 2, Orientation::Straight, GridMapping::twisted_on_primal(),
                                       {EN, AxisBC::periodic(), NN}, 4),
                       Formulation::Primal)},
    };
}

} // namespace

TEST(Output, ResultsFileRoundTrips)
{
    if (!declib::CheckpointFile::available()) GTEST_SKIP() << "DecLib built without HDF5";
    for (const auto& c : cases()) {
        const ProblemSpec& spec = c.spec;
        SCOPED_TRACE(test::label(spec));
        const std::string path = file_name(c.stem);
        std::vector<SourceResult> results;
        {
            auto out = declib::CheckpointFile::open(PETSC_COMM_WORLD, path, declib::FileMode::Write);
            results = convergence_study(spec, PETSC_COMM_WORLD, "hodge_", out.get());
            out->close();
        }
        auto in = declib::CheckpointFile::open(PETSC_COMM_WORLD, path, declib::FileMode::Read);
        EXPECT_EQ(read_summary(*in), spec.summary());

        const auto back = read_results(*in);
        ASSERT_EQ(back.size(), results.size());
        for (std::size_t i = 0; i < results.size(); ++i) {
            EXPECT_EQ(back[i].level, results[i].level);
            EXPECT_EQ(back[i].dofs, results[i].dofs);
            EXPECT_EQ(back[i].harmonic, results[i].harmonic);
            EXPECT_EQ(back[i].iterations, results[i].iterations);
            EXPECT_EQ(back[i].reason, results[i].reason);
            EXPECT_EQ(back[i].h, results[i].h);
            EXPECT_EQ(back[i].error_max, results[i].error_max);
            EXPECT_EQ(back[i].error_l2, results[i].error_l2);
            EXPECT_EQ(back[i].error_l2_d, results[i].error_l2_d);
            EXPECT_EQ(back[i].error_l2_delta, results[i].error_l2_delta);
        }

        // Fields of every level, on the rebuilt mesh and on a freshly built one.
        for (int level = 0; level < spec.levels; ++level) {
            const std::string j = std::to_string(level);
            const auto P = DiscreteProblem::build(spec, level, PETSC_COMM_WORLD);
            const auto M = in->load_manifold("level_" + j);
            const auto type = P->V0->type();
            const declib::Form exact = in->load(P->V0, "exact_" + j);
            EXPECT_EQ(max_diff(exact, *P->solution), 0);
            const declib::Form u = in->load(M->space(type.degree, type.orientation), "solution_" + j);
            const declib::Form e = in->load(M->space(type.degree, type.orientation), "error_" + j);
            const declib::Form x = in->load(P->V0, "solution_" + j);
            declib::Form ex = x.copy();
            ex.axpy(-1, exact);
            const declib::Form e0 = in->load(P->V0, "error_" + j);
            EXPECT_LT(max_diff(ex, e0), 1e-14 * exact.norm_max());
            EXPECT_NEAR(u.norm_max(), x.norm_max(), 1e-14 * x.norm_max());
            EXPECT_NEAR(e.norm_max(), e0.norm_max(), 1e-14 * exact.norm_max() + 1e-300);
            const int k = type.degree;
            const bool proxies = k > 0 && k < spec.dimension;
            const auto names = in->forms();
            EXPECT_EQ(std::count(names.begin(), names.end(), "solution_proxy_" + j), proxies ? 1 : 0);
        }
        in->write_xdmf(path + ".xmf");
        in->close();
        PetscBarrier(nullptr);
        PetscMPIInt rank;
        MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
        if (rank == 0) {
            std::remove(path.c_str());
            std::remove((path + ".xmf").c_str());
        }
    }
}
