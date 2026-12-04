/**
 * @file output.hpp
 * @brief Results files: meshes, fields and convergence data in one HDF5 file.
 *
 * A results file is a declib::CheckpointFile, so DecLib loads its meshes and
 * forms back on any number of ranks, and declib::CheckpointFile::write_xdmf()
 * makes it readable by ParaView and VisIt. HodgeLaplacianDEC adds two
 * groups, written through the file's PETSc HDF5 viewer.
 *
 * **Layout** (version 1, on top of DecLib's layout):
 * - `/hodge` carries the attributes `hodge_format_version` (1),
 *   `hodge_version` and `hodge_revision` (the git revision the library was
 *   configured from, or `unknown`), `summary`
 *   (ProblemSpec::summary()), `problem`, `dimension`, `degree`,
 *   `orientation`, `mapping`, `formulation`, `operator`, `matrix_free`,
 *   `boundary` (per axis, for example `x:essential/natural;y:periodic`),
 *   `boundary_data`, `levels`, and `solved_form`: `u`, or `star_u` when
 *   the plan solves for \f$\star u\f$, and `field_kind`: how the proxies
 *   read the saved forms (`one_form` for 1-forms in 2D, otherwise
 *   `components`; see ManufacturedForm::field_kind()). Problems with
 *   material coefficients add `physics` (`diffusion` or
 *   `electromagnetics`) and `coefficients` (CoefficientsSpec::summary());
 *   others write `physics` = `none`.
 * - With coefficients, every level holds the physical coefficients at the
 *   cell centres (declib::Material::cell_values(), a 0-form, with \f$n\f$
 *   components for a diagonal tensor) as `coefficient_<name>_<j>`, for
 *   example `coefficient_conductivity_1`, next to the fields of the level.
 * - `/hodge/convergence` holds one dataset per SourceResult member, one
 *   entry per level: `level`, `dofs`, `harmonic`, `iterations` and `reason`
 *   as integers; `h`, `error_max`, `error_l2`, `error_l2_d` and
 *   `error_l2_delta` as doubles; and `cells`, an integer dataset of shape
 *   (levels, dimension).
 * - Meshes `level_<j>`, and on each the forms `solution_<j>` (the computed
 *   solved form, with the harmonic part of the exact one), `exact_<j>` (the
 *   de Rham projection of the exact solved form) and `error_<j>`. For
 *   \f$0 < k < n\f$, their point values at cell centers
 *   (declib::reconstruct_proxy()) are saved as `solution_proxy_<j>`,
 *   `exact_proxy_<j>` and `error_proxy_<j>`, so that write_xdmf() can show
 *   them. `exact_field_<j>` holds the exact solved form evaluated at the
 *   cell centers, in the same space as the proxies (for every k), so that
 *   the error of the reconstructed field can be measured
 *   (`hodge-flow collect`, with declib.post).
 *
 * Eigenproblems (eigen_study()) write, instead of the convergence group and
 * the fields above:
 * - `/hodge/spectrum` with the integer datasets `level`, `dofs`,
 *   `harmonic`, `zero_modes`, `converged` and `iterations` (one entry per
 *   level), the double dataset `h`, and the double datasets `exact`,
 *   `computed`, `subspace_error` and `vector_error` of shape (levels,
 *   modes); attributes `levels` and `modes`.
 * - Meshes `level_<j>` with the computed eigenforms `mode_<j>_<i>`
 *   (normalized in the W inner product) and, for \f$0 < k < n\f$, their
 *   proxies `mode_<j>_<i>_proxy`.
 *
 * Requires DecLib built with HDF5 (declib::CheckpointFile::available()).
 */
#pragma once

#include <string>
#include <vector>

#include <declib/forms/form.hpp>
#include <declib/io/checkpoint.hpp>

#include "hodge/eigen_solver.hpp"
#include "hodge/problem_spec.hpp"
#include "hodge/source_solver.hpp"

namespace hodge {

struct DiscreteProblem;

/// @brief Version of the HodgeLaplacianDEC layout written by write_problem().
inline constexpr int results_format_version = 1;

/**
 * @brief Write the `/hodge` attributes describing @p spec.
 * @param file An open file, in write or append mode.
 * @param spec The problem.
 * @param solved_dual True if the plan solves for \f$\star u\f$.
 */
void write_problem(declib::CheckpointFile& file, const ProblemSpec& spec, bool solved_dual);

/**
 * @brief Save the mesh of @p problem as `level_<j>` and its fields at level j.
 * @param file An open file, in write or append mode.
 * @param problem The problem at level j.
 * @param x The computed solved form, with its harmonic part fixed.
 */
void save_level(declib::CheckpointFile& file, const DiscreteProblem& problem, const declib::Form& x);

/**
 * @brief Save the physical coefficients of @p problem at its level as `coefficient_<name>_<j>`.
 *
 * Nothing without coefficients. save_level() and the eigensolver call it.
 * @param file An open file, in write or append mode.
 * @param problem The problem at level j.
 */
void save_coefficients(declib::CheckpointFile& file, const DiscreteProblem& problem);

/**
 * @brief Write the convergence data of @p results to `/hodge/convergence`.
 * @param file An open file, in write or append mode.
 * @param spec The problem (for the cells per level).
 * @param results One result per level, in level order.
 */
void write_results(declib::CheckpointFile& file, const ProblemSpec& spec, const std::vector<SourceResult>& results);

/// @brief Read back the convergence data written by write_results().
[[nodiscard]] std::vector<SourceResult> read_results(declib::CheckpointFile& file);

/// @brief Write the spectra of @p results to `/hodge/spectrum`.
void write_spectrum(declib::CheckpointFile& file, const std::vector<EigenResult>& results);

/// @brief Read back the spectra written by write_spectrum().
[[nodiscard]] std::vector<EigenResult> read_spectrum(declib::CheckpointFile& file);

/// @brief The `summary` attribute written by write_problem().
[[nodiscard]] std::string read_summary(declib::CheckpointFile& file);

} // namespace hodge
