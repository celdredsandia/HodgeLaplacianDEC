/**
 * @file mesh_factory.hpp
 * @brief Building discrete manifolds and naming their boundary parts.
 *
 * This is the only layer that knows about a mesh backend. Everything above
 * it (boundary conditions, assembly, solvers, error norms) works through
 * declib::DiscreteManifold, declib::FormSpace and declib::LinearOperator,
 * so an unstructured backend only adds a MeshFactory implementation.
 */
#pragma once

#include <memory>
#include <string>
#include <vector>

#include <mpi.h>

#include <declib/forms/boundary_condition.hpp>
#include <declib/manifold/discrete_manifold.hpp>

#include "hodge/problem_spec.hpp"

namespace hodge {

/**
 * @brief One named part of the boundary and the condition the spec puts on it.
 *
 * Structured boxes have one part per face (`x-low`, `x-high`, …);
 * unstructured meshes will name parts by `DMLabel` values.
 */
struct BoundaryPart {
    std::string name;              ///< For example `x-low`.
    declib::BoundaryRegion region; ///< Where the part is, in DecLib terms.
    BCKind kind;                   ///< Condition from the spec.
    int axis = -1;                 ///< Normal axis on structured boxes, otherwise -1.
};

/// @brief Builds the manifold of a problem at a refinement level.
class MeshFactory {
public:
    virtual ~MeshFactory() = default;

    /// @brief The manifold for @p spec at refinement @p level, with the spec's grid mapping.
    [[nodiscard]] virtual std::shared_ptr<const declib::DiscreteManifold>
    build(const ProblemSpec& spec, int level, MPI_Comm comm) const = 0;

    /// @brief The non-periodic boundary parts of @p spec's domain with their conditions.
    [[nodiscard]] virtual std::vector<BoundaryPart> boundary_parts(const ProblemSpec& spec) const = 0;

    /// @brief Representative mesh size \f$h\f$ at @p level (largest cell extent).
    [[nodiscard]] virtual Real mesh_size(const ProblemSpec& spec, int level) const = 0;
};

/// @brief Structured boxes on DecLib's `stag` backend (`DMStag`, uniform geometry).
class StagBoxMeshFactory final : public MeshFactory {
public:
    [[nodiscard]] std::shared_ptr<const declib::DiscreteManifold>
    build(const ProblemSpec& spec, int level, MPI_Comm comm) const override;
    [[nodiscard]] std::vector<BoundaryPart> boundary_parts(const ProblemSpec& spec) const override;
    [[nodiscard]] Real mesh_size(const ProblemSpec& spec, int level) const override;
};

/// @brief The factory for `spec.mesh.backend`; throws SpecError for unknown or unavailable backends.
[[nodiscard]] std::unique_ptr<MeshFactory> make_mesh_factory(const ProblemSpec& spec);

} // namespace hodge
