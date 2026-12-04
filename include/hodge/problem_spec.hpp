/**
 * @file problem_spec.hpp
 * @brief Backend-independent description of one Hodge Laplacian problem.
 */
#pragma once

#include <string>
#include <vector>

#include <petscsystypes.h>

#include "hodge/coefficient_spec.hpp"
#include "hodge/types.hpp"

namespace hodge {

/// @brief Boundary condition on the two faces normal to one axis.
struct AxisBC {
    BCKind low = BCKind::Periodic;  ///< Face at the low end of the axis.
    BCKind high = BCKind::Periodic; ///< Face at the high end of the axis.

    /// @brief Both faces periodic.
    [[nodiscard]] static AxisBC periodic() noexcept { return {BCKind::Periodic, BCKind::Periodic}; }
    /// @brief The same non-periodic kind on both faces.
    [[nodiscard]] static AxisBC both(BCKind k) noexcept { return {k, k}; }
    /// @brief True for a periodic axis.
    [[nodiscard]] bool is_periodic() const noexcept { return low == BCKind::Periodic; }
    /// @brief Equality of both faces.
    friend bool operator==(const AxisBC&, const AxisBC&) = default;
};

/**
 * @brief The mesh part of a problem.
 *
 * Structured boxes for now: cells and lengths per axis at refinement level
 * 0; level \f$j\f$ multiplies the cell counts by `refinement_factor^j`.
 * Unstructured meshes will add a mesh file or generator here.
 */
struct MeshSpec {
    std::string backend = "stag";       ///< `stag` (structured) or, later, `plex`.
    std::vector<PetscInt> cells;        ///< Cells per axis at level 0.
    std::vector<Real> lengths;          ///< Domain extent per axis.
    int stencil_width = 1;              ///< Halo width in cells.
    int refinement_factor = 2;          ///< Cell-count factor between levels.
};

/**
 * @brief Everything that defines one problem, independent of the mesh backend.
 *
 * Filled from PETSc options (spec_from_options()) or, through `hodge-flow`,
 * from a YAML config. validate() checks the fields against each other.
 */
struct ProblemSpec {
    int dimension = 2;                                       ///< \f$n\f$, 1 to 3.
    int degree = 0;                                          ///< \f$k\f$, 0 to \f$n\f$.
    Orientation orientation = Orientation::Straight;         ///< Straight (primal cochains) or twisted (dual).
    GridMapping mapping = GridMapping::straight_on_primal(); ///< Which complex hosts straight forms.
    Formulation formulation = Formulation::Primal;           ///< Primal or mixed assembly.
    ProblemKind problem = ProblemKind::Source;               ///< Source or eigen problem.
    std::vector<AxisBC> boundary;                            ///< One entry per axis.
    MeshSpec mesh;                                           ///< Mesh at level 0.
    std::string manufactured = "trig";                       ///< Manufactured-solution family (source problems).
    BoundaryData boundary_data = BoundaryData::Homogeneous;  ///< Zero or nonzero boundary data in the manufactured solution.
    PrimalOperator primal_operator = PrimalOperator::DecLib; ///< How the primal operator is built.
    bool matrix_free = false;                                ///< Apply the primal operator matrix-free (no preconditioner).
    int levels = 3;                                          ///< Refinement levels for convergence studies.
    int eigen_count = 10;                                    ///< Eigenpairs to compute and check (eigen problems).
    CoefficientsSpec coefficients;                           ///< Material coefficients (empty: unweighted problem).

    /// @brief Fill unset fields (cells, lengths, boundary) with defaults for the dimension.
    void complete_defaults();
    /// @brief Throw SpecError if the fields are inconsistent.
    void validate() const;
    /// @brief Throw SpecError if the coefficients do not fit the problem (called by validate()).
    void validate_coefficients() const;
    /// @brief Cells per axis at refinement level @p level.
    [[nodiscard]] std::vector<PetscInt> cells_at(int level) const;
    /// @brief True if every axis is periodic.
    [[nodiscard]] bool fully_periodic() const noexcept;
    /// @brief One-line summary, for logs.
    [[nodiscard]] std::string summary() const;
};

} // namespace hodge
