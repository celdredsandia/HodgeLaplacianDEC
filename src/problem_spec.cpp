#include "hodge/problem_spec.hpp"

#include <cmath>
#include <sstream>

#include "hodge/coefficient.hpp"
#include "hodge/form_basis.hpp"

namespace hodge {

void ProblemSpec::complete_defaults()
{
    const auto n = static_cast<std::size_t>(dimension > 0 ? dimension : 0);
    if (mesh.cells.empty()) mesh.cells.assign(n, dimension == 3 ? 8 : 16);
    if (mesh.lengths.empty()) mesh.lengths.assign(n, 1.0);
    if (boundary.empty()) boundary.assign(n, AxisBC::periodic());
}

void ProblemSpec::validate() const
{
    auto fail = [](const std::string& m) { throw SpecError(m); };
    if (dimension < 1 || dimension > 3) fail("dimension must be 1, 2 or 3");
    if (degree < 0 || degree > dimension) fail("degree must be between 0 and the dimension");
    const auto n = static_cast<std::size_t>(dimension);
    if (mesh.backend != "stag") {
        if (mesh.backend == "plex") fail("the plex (unstructured) backend is not available yet");
        fail("unknown mesh backend '" + mesh.backend + "'");
    }
    if (mesh.cells.size() != n) fail("mesh cells must have one entry per axis");
    if (mesh.lengths.size() != n) fail("mesh lengths must have one entry per axis");
    if (boundary.size() != n) fail("boundary conditions must have one entry per axis");
    for (std::size_t a = 0; a < n; ++a) {
        const std::string ax = axis_name(static_cast<int>(a));
        if (mesh.cells[a] < 1) fail("cells along " + ax + " must be positive");
        if (!(mesh.lengths[a] > 0)) fail("length along " + ax + " must be positive");
        const AxisBC& bc = boundary[a];
        if ((bc.low == BCKind::Periodic) != (bc.high == BCKind::Periodic))
            fail("axis " + ax + ": a periodic axis is periodic on both faces");
        if (bc.is_periodic() && mesh.cells[a] < mesh.stencil_width)
            fail("axis " + ax + ": a periodic axis needs at least stencil_width cells");
    }
    if (mesh.stencil_width < 1) fail("stencil_width must be at least 1");
    if (mesh.refinement_factor < 2) fail("refinement_factor must be at least 2");
    if (levels < 1) fail("levels must be at least 1");
    if (eigen_count < 1) fail("eigen_count must be at least 1");
    if (manufactured != "trig") fail("unknown manufactured solution '" + manufactured + "' (expected trig)");
    if (matrix_free && formulation != Formulation::Primal) fail("matrix_free needs the primal formulation");
    if (matrix_free && primal_operator != PrimalOperator::DecLib) fail("matrix_free needs the declib primal operator");
    validate_coefficients();
}

void ProblemSpec::validate_coefficients() const
{
    auto fail = [](const std::string& m) { throw SpecError(m); };
    const CoefficientsSpec& c = coefficients;
    if (c.empty()) return;
    if (c.physics == Physics::None) fail("coefficients need a physics (diffusion or electromagnetics)");
    for (const auto& [name, comps] : c.by_name) {
        if (comps.empty()) fail("coefficient '" + name + "' is empty");
        for (const auto& s : comps) {
            s.validate(dimension);
            if (s.type == CoefficientSpec::Type::Checkpoint && comps.size() != 1)
                fail("coefficient '" + name + "': a checkpoint tensor is one dataset with n components");
            if (c.allow_misaligned) continue;
            // Interfaces must lie on primal grid planes at level 0 (and so at every level).
            auto aligned = [&](int axis, Real x) {
                const Real hx = mesh.lengths[static_cast<std::size_t>(axis)] /
                                static_cast<Real>(mesh.cells[static_cast<std::size_t>(axis)]);
                const Real r = x / hx;
                return std::abs(r - std::round(r)) < 1e-9 * std::max<Real>(1, std::abs(r));
            };
            if (s.type == CoefficientSpec::Type::Layers) {
                for (Real x : s.interfaces)
                    if (!aligned(s.axis, x))
                        fail("coefficient '" + name + "': layer interface " + std::to_string(x) + " along " +
                             axis_name(s.axis) + " is not on a grid plane (set allow_misaligned to accept it)");
            } else if (s.type == CoefficientSpec::Type::Box) {
                for (int a = 0; a < dimension; ++a)
                    for (Real x : {s.lo[static_cast<std::size_t>(a)], s.hi[static_cast<std::size_t>(a)]})
                        if (!aligned(a, x))
                            fail("coefficient '" + name + "': box face " + std::to_string(x) + " along " +
                                 axis_name(a) + " is not on a grid plane (set allow_misaligned to accept it)");
            }
        }
    }
    (void)Weights::build(*this, declib::FormType{degree, orientation});
    if (problem == ProblemKind::Source && !c.smooth())
        fail("source problems need smooth coefficients (constant or trig) for the manufactured forcing; "
             "layers, box and checkpoint coefficients are for eigen problems");
}

std::vector<PetscInt> ProblemSpec::cells_at(int level) const
{
    PetscInt f = 1;
    for (int j = 0; j < level; ++j) f *= mesh.refinement_factor;
    std::vector<PetscInt> c = mesh.cells;
    for (auto& v : c) v *= f;
    return c;
}

bool ProblemSpec::fully_periodic() const noexcept
{
    for (const auto& b : boundary)
        if (!b.is_periodic()) return false;
    return true;
}

std::string ProblemSpec::summary() const
{
    std::ostringstream s;
    s << to_string(problem) << " n=" << dimension << " k=" << degree << " " << to_string(orientation) << " "
      << to_string(mapping) << " " << to_string(formulation);
    if (formulation == Formulation::Primal && primal_operator != PrimalOperator::DecLib)
        s << "(" << to_string(primal_operator) << ")";
    if (matrix_free) s << "(matrix-free)";
    if (problem == ProblemKind::Eigen)
        s << " modes=" << eigen_count;
    else
        s << " data=" << to_string(boundary_data);
    s << " bc=";
    for (std::size_t a = 0; a < boundary.size(); ++a) {
        const auto& b = boundary[a];
        s << (a ? "," : "") << axis_name(static_cast<int>(a)) << ":";
        if (b.is_periodic())
            s << "periodic";
        else
            s << to_string(b.low) << "/" << to_string(b.high);
    }
    if (!coefficients.empty()) s << " coefficients=[" << coefficients.summary() << "]";
    s << " cells=";
    for (std::size_t a = 0; a < mesh.cells.size(); ++a) s << (a ? "x" : "") << mesh.cells[a];
    return s.str();
}

} // namespace hodge
