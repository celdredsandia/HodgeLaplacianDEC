#include "hodge/types.hpp"

namespace hodge {

std::string to_string(BCKind k)
{
    switch (k) {
    case BCKind::Periodic: return "periodic";
    case BCKind::Essential: return "essential";
    case BCKind::Natural: return "natural";
    }
    return "?";
}

std::string to_string(ProblemKind k) { return k == ProblemKind::Source ? "source" : "eigen"; }
std::string to_string(Formulation f) { return f == Formulation::Primal ? "primal" : "mixed"; }
std::string to_string(BoundaryData b) { return b == BoundaryData::Homogeneous ? "homogeneous" : "inhomogeneous"; }
std::string to_string(PrimalOperator o) { return o == PrimalOperator::DecLib ? "declib" : "composed"; }
std::string to_string(Orientation o) { return o == Orientation::Straight ? "straight" : "twisted"; }
std::string to_string(Complex c) { return c == Complex::Primal ? "primal" : "dual"; }

std::string to_string(const GridMapping& m)
{
    return m == GridMapping::straight_on_primal() ? "straight_on_primal" : "twisted_on_primal";
}

namespace {
[[noreturn]] void bad(std::string_view what, std::string_view s, std::string_view allowed)
{
    throw SpecError("unknown " + std::string(what) + " '" + std::string(s) + "' (expected " + std::string(allowed) +
                    ")");
}
} // namespace

BCKind parse_bc_kind(std::string_view s)
{
    if (s == "periodic") return BCKind::Periodic;
    if (s == "essential") return BCKind::Essential;
    if (s == "natural") return BCKind::Natural;
    bad("boundary condition", s, "periodic, essential or natural");
}

ProblemKind parse_problem_kind(std::string_view s)
{
    if (s == "source") return ProblemKind::Source;
    if (s == "eigen") return ProblemKind::Eigen;
    bad("problem", s, "source or eigen");
}

Formulation parse_formulation(std::string_view s)
{
    if (s == "primal") return Formulation::Primal;
    if (s == "mixed") return Formulation::Mixed;
    bad("formulation", s, "primal or mixed");
}

BoundaryData parse_boundary_data(std::string_view s)
{
    if (s == "homogeneous") return BoundaryData::Homogeneous;
    if (s == "inhomogeneous") return BoundaryData::Inhomogeneous;
    bad("boundary data", s, "homogeneous or inhomogeneous");
}

PrimalOperator parse_primal_operator(std::string_view s)
{
    if (s == "declib") return PrimalOperator::DecLib;
    if (s == "composed") return PrimalOperator::Composed;
    bad("primal operator", s, "declib or composed");
}

Orientation parse_orientation(std::string_view s)
{
    if (s == "straight") return Orientation::Straight;
    if (s == "twisted") return Orientation::Twisted;
    bad("orientation", s, "straight or twisted");
}

GridMapping parse_grid_mapping(std::string_view s)
{
    if (s == "straight_on_primal") return GridMapping::straight_on_primal();
    if (s == "twisted_on_primal") return GridMapping::twisted_on_primal();
    bad("grid mapping", s, "straight_on_primal or twisted_on_primal");
}

} // namespace hodge
