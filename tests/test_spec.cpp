#include "common.hpp"

using namespace hodge;

TEST(ProblemSpec, DefaultsValidate)
{
    for (int n = 1; n <= 3; ++n) {
        ProblemSpec s;
        s.dimension = n;
        s.complete_defaults();
        EXPECT_NO_THROW(s.validate());
        EXPECT_TRUE(s.fully_periodic());
    }
}

TEST(ProblemSpec, RejectsInconsistentFields)
{
    ProblemSpec s;
    s.dimension = 2;
    s.complete_defaults();
    s.degree = 3;
    EXPECT_THROW(s.validate(), SpecError);
    s.degree = 1;
    s.boundary[0] = {BCKind::Periodic, BCKind::Essential};
    EXPECT_THROW(s.validate(), SpecError);
    s.boundary[0] = AxisBC::both(BCKind::Essential);
    s.mesh.cells = {8};
    EXPECT_THROW(s.validate(), SpecError);
    s.mesh.cells = {8, 8};
    s.mesh.backend = "plex";
    EXPECT_THROW(s.validate(), SpecError);
    s.mesh.backend = "stag";
    EXPECT_NO_THROW(s.validate());
}

TEST(ProblemSpec, Refinement)
{
    ProblemSpec s;
    s.dimension = 2;
    s.mesh.cells = {4, 6};
    s.complete_defaults();
    EXPECT_EQ(s.cells_at(2), (std::vector<PetscInt>{16, 24}));
}

TEST(ProblemSpec, ParsesNames)
{
    EXPECT_EQ(parse_bc_kind("natural"), BCKind::Natural);
    EXPECT_EQ(parse_grid_mapping("twisted_on_primal"), GridMapping::twisted_on_primal());
    EXPECT_EQ(to_string(parse_formulation("mixed")), "mixed");
    EXPECT_THROW((void)parse_orientation("bent"), SpecError);
}
