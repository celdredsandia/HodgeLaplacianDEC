#include <algorithm>
#include <sstream>

#include "common.hpp"

using namespace hodge;

namespace {

BCPlan plan_for(int n, int k, Orientation o, GridMapping m, std::vector<AxisBC> bc)
{
    const auto spec = test::make_spec(n, k, o, m, std::move(bc));
    return plan_boundary_conditions(spec, *make_mesh_factory(spec));
}

const FacePlan& face(const BCPlan& p, const std::string& name)
{
    return *std::find_if(p.faces.begin(), p.faces.end(), [&](const FacePlan& f) { return f.name == name; });
}

} // namespace

TEST(BCPlan, PrimalHostedFormsUseDofsAndImplicitNatural)
{
    for (const auto& [o, m] : {std::pair{Orientation::Straight, GridMapping::straight_on_primal()},
                               std::pair{Orientation::Twisted, GridMapping::twisted_on_primal()}}) {
        const auto p = plan_for(2, 1, o, m, {{BCKind::Essential, BCKind::Natural}, AxisBC::periodic()});
        EXPECT_FALSE(p.hodge_dual);
        EXPECT_EQ(p.host, Complex::Primal);
        ASSERT_EQ(p.faces.size(), 2u);
        EXPECT_EQ(face(p, "x-low").mechanism, Mechanism::EssentialDofs);
        EXPECT_EQ(face(p, "x-high").mechanism, Mechanism::ImplicitNatural);
        EXPECT_EQ(p.essential_conditions().size(), 1u);
    }
}

TEST(BCPlan, DualHostedEssentialUsesDualBoundaryCells)
{
    const auto p = plan_for(3, 2, Orientation::Twisted, GridMapping::straight_on_primal(),
                            std::vector<AxisBC>(3, AxisBC::both(BCKind::Essential)));
    EXPECT_FALSE(p.hodge_dual);
    EXPECT_EQ(p.host, Complex::Dual);
    for (const auto& f : p.faces) EXPECT_EQ(f.mechanism, Mechanism::DualBoundaryCells);
    EXPECT_TRUE(p.essential_conditions().empty());
}

TEST(BCPlan, DualHostedNaturalGoesThroughTheHodgeDual)
{
    for (const auto& [o, m] : {std::pair{Orientation::Twisted, GridMapping::straight_on_primal()},
                               std::pair{Orientation::Straight, GridMapping::twisted_on_primal()}}) {
        const auto p = plan_for(3, 1, o, m,
                                {{BCKind::Essential, BCKind::Natural}, AxisBC::both(BCKind::Natural), AxisBC::periodic()});
        EXPECT_TRUE(p.hodge_dual);
        EXPECT_EQ(p.solve_type.degree, 2);
        EXPECT_EQ(p.solve_type.orientation, declib::opposite(o));
        EXPECT_EQ(p.host, Complex::Primal);
        EXPECT_EQ(face(p, "x-low").imposed, BCKind::Natural);
        EXPECT_EQ(face(p, "x-low").mechanism, Mechanism::ImplicitNatural);
        EXPECT_EQ(face(p, "x-high").imposed, BCKind::Essential);
        EXPECT_EQ(face(p, "y-low").mechanism, Mechanism::EssentialDofs);
        EXPECT_EQ(p.essential_conditions().size(), 3u);
    }
}

TEST(BCPlan, PeriodicHasNoFaces)
{
    const auto p = plan_for(2, 0, Orientation::Twisted, GridMapping::straight_on_primal(),
                            std::vector<AxisBC>(2, AxisBC::periodic()));
    EXPECT_TRUE(p.faces.empty());
    EXPECT_FALSE(p.hodge_dual);
}

TEST(BCPlan, SolveSpaceCarriesEssentialConditions)
{
    const auto spec = test::make_spec(2, 0, Orientation::Straight, GridMapping::straight_on_primal(),
                                      {AxisBC::both(BCKind::Essential), {BCKind::Natural, BCKind::Essential}});
    const auto mesh = make_mesh_factory(spec);
    const auto p = plan_boundary_conditions(spec, *mesh);
    const auto M = mesh->build(spec, 0, PETSC_COMM_WORLD);
    EXPECT_EQ(p.solve_space(*M)->essential_conditions().size(), 3u);
}

TEST(BCPlan, TableCoversEveryFormType)
{
    const std::string t = bc_table_markdown();
    // Header, separator and 2 orientations x 2 mappings x (2 + 3 + 4) degrees.
    EXPECT_EQ(std::count(t.begin(), t.end(), '\n'), 2 + 4 * 9);
    EXPECT_NE(t.find("via *u"), std::string::npos);
}
