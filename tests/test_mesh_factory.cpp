// The generic layers (boundary-condition plan, discrete problem, source and
// eigen solvers) must reach the mesh only through the MeshFactory interface,
// so that an unstructured backend only has to add a factory. These tests run
// them on a mock factory that hides everything a structured box would give
// away: its boundary parts carry label-style names, no normal axis and come
// in a scrambled order, and it reports its own mesh size. The results must
// match the structured factory's.

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "common.hpp"

using namespace hodge;

namespace {

class MockMeshFactory final : public MeshFactory {
public:
    mutable int builds = 0;
    mutable int part_queries = 0;

    [[nodiscard]] std::shared_ptr<const declib::DiscreteManifold>
    build(const ProblemSpec& spec, int level, MPI_Comm comm) const override
    {
        ++builds;
        return inner_.build(spec, level, comm);
    }

    [[nodiscard]] std::vector<BoundaryPart> boundary_parts(const ProblemSpec& spec) const override
    {
        ++part_queries;
        auto parts = inner_.boundary_parts(spec);
        std::reverse(parts.begin(), parts.end());
        for (std::size_t i = 0; i < parts.size(); ++i) {
            parts[i].name = "label-" + std::to_string(10 + i);
            parts[i].axis = -1;
        }
        return parts;
    }

    // A different value from the box's, to show it is taken from the factory.
    [[nodiscard]] Real mesh_size(const ProblemSpec& spec, int level) const override
    {
        return 0.5 * inner_.mesh_size(spec, level);
    }

private:
    StagBoxMeshFactory inner_;
};

const AxisBC P = AxisBC::periodic();
const AxisBC EE = AxisBC::both(BCKind::Essential);
const AxisBC NN = AxisBC::both(BCKind::Natural);
const AxisBC EN{BCKind::Essential, BCKind::Natural};

std::vector<AxisBC> mixed_bc(int n)
{
    const std::vector<AxisBC> all{EN, NN, EE};
    return {all.begin(), all.begin() + n};
}

void expect_close(Real a, Real b, const char* what)
{
    EXPECT_NEAR(a, b, 1e-9 * std::max<Real>(1, std::abs(b))) << what;
}

} // namespace

// The plan depends on the parts' regions and conditions only, not on their
// names, axes or order.
TEST(MockMeshFactory, PlanIgnoresNamesAxesAndOrder)
{
    const StagBoxMeshFactory box;
    const MockMeshFactory mock;
    for (int n = 1; n <= 3; ++n)
        for (int k = 0; k <= n; ++k)
            for (auto o : test::orientations())
                for (const auto& m : test::mappings()) {
                    const auto spec = test::make_spec(n, k, o, m, mixed_bc(n), 4);
                    SCOPED_TRACE(test::label(spec));
                    const BCPlan a = plan_boundary_conditions(spec, box);
                    const BCPlan b = plan_boundary_conditions(spec, mock);
                    EXPECT_EQ(a.hodge_dual, b.hodge_dual);
                    EXPECT_EQ(a.solve_type.degree, b.solve_type.degree);
                    EXPECT_EQ(a.solve_type.orientation, b.solve_type.orientation);
                    EXPECT_EQ(a.host, b.host);
                    ASSERT_EQ(a.faces.size(), b.faces.size());
                    for (std::size_t i = 0; i < a.faces.size(); ++i) {
                        const auto& fa = a.faces[i];
                        const auto& fb = b.faces[a.faces.size() - 1 - i];
                        EXPECT_EQ(fb.axis, -1);
                        EXPECT_EQ(fa.requested, fb.requested);
                        EXPECT_EQ(fa.imposed, fb.imposed);
                        EXPECT_EQ(fa.mechanism, fb.mechanism);
                    }
                }
}

// Source problems built on the mock solve to the same errors as on the box,
// with the mesh size the factory reports.
TEST(MockMeshFactory, SourceProblemsMatchTheBox)
{
    std::vector<ProblemSpec> specs{
        test::make_spec(1, 0, Orientation::Twisted, GridMapping::straight_on_primal(), {EN}, 8),
        test::make_spec(2, 1, Orientation::Twisted, GridMapping::straight_on_primal(), {EN, P}, 8),
        test::make_spec(2, 1, Orientation::Straight, GridMapping::twisted_on_primal(), {EE, NN}, 8),
        test::make_spec(3, 2, Orientation::Straight, GridMapping::straight_on_primal(), mixed_bc(3), 4),
    };
    specs[2].formulation = Formulation::Mixed;
    for (auto& spec : specs) {
        spec.boundary_data = BoundaryData::Inhomogeneous;
        SCOPED_TRACE(test::label(spec));
        const MockMeshFactory mock;
        const auto Pm = DiscreteProblem::build(spec, 0, PETSC_COMM_WORLD, mock);
        EXPECT_EQ(mock.builds, 1);
        EXPECT_GE(mock.part_queries, 1);
        EXPECT_EQ(Pm->h, mock.mesh_size(spec, 0));
        const auto Pb = DiscreteProblem::build(spec, 0, PETSC_COMM_WORLD);
        EXPECT_EQ(Pm->harmonic.size(), Pb->harmonic.size());
        const SourceResult rm = solve_discrete(*Pm, PETSC_COMM_WORLD);
        const SourceResult rb = solve_discrete(*Pb, PETSC_COMM_WORLD);
        EXPECT_GT(rm.reason, 0);
        EXPECT_EQ(rm.dofs, rb.dofs);
        expect_close(rm.error_l2, rb.error_l2, "error_l2");
        expect_close(rm.error_max, rb.error_max, "error_max");
        expect_close(rm.error_l2_d, rb.error_l2_d, "error_l2_d");
        expect_close(rm.error_l2_delta, rb.error_l2_delta, "error_l2_delta");
    }
}

// The eigensolver on the mock finds the same spectrum, zero modes included.
TEST(MockMeshFactory, EigenproblemsMatchTheBox)
{
#ifndef HODGE_HAVE_SLEPC
    GTEST_SKIP() << "built without SLEPc";
#endif
    std::vector<ProblemSpec> specs{
        test::make_spec(2, 1, Orientation::Straight, GridMapping::straight_on_primal(), {EE, NN}, 8),
        test::make_spec(3, 1, Orientation::Twisted, GridMapping::twisted_on_primal(), {EN, P, NN}, 4),
    };
    specs[1].formulation = Formulation::Mixed;
    for (auto& spec : specs) {
        spec.problem = ProblemKind::Eigen;
        spec.eigen_count = 4;
        spec.levels = 1;
        SCOPED_TRACE(test::label(spec));
        const MockMeshFactory mock;
        const auto rm = solve_eigen(spec, 0, PETSC_COMM_WORLD, "hodge_eigen_", nullptr, nullptr, &mock);
        const auto rb = solve_eigen(spec, 0, PETSC_COMM_WORLD);
        EXPECT_EQ(mock.builds, 1);
        EXPECT_EQ(rm.zero_modes, rb.zero_modes);
        EXPECT_EQ(rm.h, mock.mesh_size(spec, 0));
        ASSERT_EQ(rm.computed.size(), rb.computed.size());
        for (std::size_t i = 0; i < rb.computed.size(); ++i)
            EXPECT_NEAR(rm.computed[i], rb.computed[i], 1e-8 * (1 + rb.computed[i])) << i;
    }
}
