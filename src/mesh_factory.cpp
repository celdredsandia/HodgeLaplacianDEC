#include "hodge/mesh_factory.hpp"

#include <algorithm>

#include <declib/stag/topology.hpp>
#include <declib/stag/rectilinear_geometry.hpp>

#include "hodge/form_basis.hpp"

namespace hodge {

namespace {

template <int Dim>
std::shared_ptr<const declib::DiscreteManifold> build_box(const ProblemSpec& spec, int level, MPI_Comm comm)
{
    namespace stag = declib::stag;
    const auto cells = spec.cells_at(level);
    typename stag::Topology<Dim>::Options o;
    for (int a = 0; a < Dim; ++a) {
        o.cells[a] = cells[a];
        o.boundary[a] = spec.boundary[a].is_periodic() ? stag::Boundary::Periodic : stag::Boundary::Ghosted;
    }
    o.stencil_width = spec.mesh.stencil_width;
    auto topo = stag::Topology<Dim>::create(comm, o);
    typename stag::RectilinearGeometry<Dim>::Options g;
    for (int a = 0; a < Dim; ++a) g.lengths[a] = spec.mesh.lengths[a];
    auto geom = stag::RectilinearGeometry<Dim>::create(topo, g);
    return declib::DiscreteManifold::create(topo, geom, spec.mapping);
}

} // namespace

std::shared_ptr<const declib::DiscreteManifold> StagBoxMeshFactory::build(const ProblemSpec& spec, int level,
                                                                          MPI_Comm comm) const
{
    spec.validate();
    switch (spec.dimension) {
    case 1: return build_box<1>(spec, level, comm);
    case 2: return build_box<2>(spec, level, comm);
    default: return build_box<3>(spec, level, comm);
    }
}

std::vector<BoundaryPart> StagBoxMeshFactory::boundary_parts(const ProblemSpec& spec) const
{
    std::vector<BoundaryPart> parts;
    for (int a = 0; a < spec.dimension; ++a) {
        const AxisBC& bc = spec.boundary[a];
        if (bc.is_periodic()) continue;
        const std::string ax = axis_name(a);
        parts.push_back({ax + "-low", declib::BoundaryRegion::face(a, declib::Side::Low), bc.low, a});
        parts.push_back({ax + "-high", declib::BoundaryRegion::face(a, declib::Side::High), bc.high, a});
    }
    return parts;
}

Real StagBoxMeshFactory::mesh_size(const ProblemSpec& spec, int level) const
{
    const auto cells = spec.cells_at(level);
    Real h = 0;
    for (int a = 0; a < spec.dimension; ++a) h = std::max(h, spec.mesh.lengths[a] / static_cast<Real>(cells[a]));
    return h;
}

std::unique_ptr<MeshFactory> make_mesh_factory(const ProblemSpec& spec)
{
    if (spec.mesh.backend == "stag") return std::make_unique<StagBoxMeshFactory>();
    if (spec.mesh.backend == "plex") throw SpecError("the plex (unstructured) backend is not available yet");
    throw SpecError("unknown mesh backend '" + spec.mesh.backend + "'");
}

} // namespace hodge
