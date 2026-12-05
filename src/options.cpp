#include "hodge/options.hpp"

#include <array>
#include <string>

#include <petscsys.h>

#include "hodge/form_basis.hpp"

namespace hodge {

namespace {

bool get_string(const char* name, std::string& out)
{
    char buf[4096];
    PetscBool set = PETSC_FALSE;
    if (PetscOptionsGetString(nullptr, nullptr, name, buf, sizeof buf, &set)) throw SpecError("bad option " +
                                                                                              std::string(name));
    if (set) out = buf;
    return set;
}

bool get_int(const char* name, int& out)
{
    PetscInt v = 0;
    PetscBool set = PETSC_FALSE;
    if (PetscOptionsGetInt(nullptr, nullptr, name, &v, &set)) throw SpecError("bad option " + std::string(name));
    if (set) out = static_cast<int>(v);
    return set;
}

} // namespace

ProblemSpec spec_from_options()
{
    ProblemSpec s;
    std::string str;
    get_int("-hodge_dim", s.dimension);
    if (s.dimension < 1 || s.dimension > 3) throw SpecError("-hodge_dim must be 1, 2 or 3");
    get_int("-hodge_k", s.degree);
    if (get_string("-hodge_orientation", str)) s.orientation = parse_orientation(str);
    if (get_string("-hodge_mapping", str)) s.mapping = parse_grid_mapping(str);
    if (get_string("-hodge_formulation", str)) s.formulation = parse_formulation(str);
    if (get_string("-hodge_problem", str)) s.problem = parse_problem_kind(str);
    if (get_string("-hodge_manufactured", str)) s.manufactured = str;
    if (get_string("-hodge_bc_data", str)) s.boundary_data = parse_boundary_data(str);
    if (get_string("-hodge_operator", str)) s.primal_operator = parse_primal_operator(str);
    {
        PetscBool flag = PETSC_FALSE, set = PETSC_FALSE;
        if (PetscOptionsGetBool(nullptr, nullptr, "-hodge_matrix_free", &flag, &set))
            throw SpecError("bad option -hodge_matrix_free");
        if (set) s.matrix_free = flag == PETSC_TRUE;
    }
    if (get_string("-hodge_physics", str)) s.coefficients.physics = parse_physics(str);
    for (const char* name : {"density", "conductivity", "permittivity", "permeability", "gauge"}) {
        if (!get_string(("-hodge_coef_" + std::string(name)).c_str(), str)) continue;
        // A diagonal tensor separates its n components with '|'.
        PhysicalCoefficient c;
        std::size_t start = 0;
        while (true) {
            const std::size_t bar = str.find('|', start);
            c.push_back(CoefficientSpec::parse(str.substr(start, bar - start)));
            if (bar == std::string::npos) break;
            start = bar + 1;
        }
        s.coefficients.by_name[name] = std::move(c);
    }
    if (get_string("-hodge_coef_average", str)) {
        try {
            s.coefficients.average = declib::coefficient_average_from_string(str);
        } catch (const std::exception& e) {
            throw SpecError(std::string("-hodge_coef_average: ") + e.what());
        }
    }
    {
        PetscBool flag = PETSC_FALSE, set = PETSC_FALSE;
        if (PetscOptionsGetBool(nullptr, nullptr, "-hodge_coef_allow_misaligned", &flag, &set))
            throw SpecError("bad option -hodge_coef_allow_misaligned");
        if (set) s.coefficients.allow_misaligned = flag == PETSC_TRUE;
    }
    get_int("-hodge_levels", s.levels);
    get_int("-hodge_eigen_count", s.eigen_count);
    get_int("-hodge_stencil_width", s.mesh.stencil_width);
    get_int("-hodge_refinement_factor", s.mesh.refinement_factor);

    const auto n = static_cast<std::size_t>(s.dimension);
    std::array<PetscInt, 3> cells{};
    PetscInt nc = 3;
    PetscBool set = PETSC_FALSE;
    if (PetscOptionsGetIntArray(nullptr, nullptr, "-hodge_cells", cells.data(), &nc, &set))
        throw SpecError("bad option -hodge_cells");
    if (set) {
        if (nc == 1) cells.fill(cells[0]), nc = static_cast<PetscInt>(n);
        s.mesh.cells.assign(cells.begin(), cells.begin() + nc);
    }
    std::array<PetscReal, 3> lengths{};
    PetscInt nl = 3;
    if (PetscOptionsGetRealArray(nullptr, nullptr, "-hodge_lengths", lengths.data(), &nl, &set))
        throw SpecError("bad option -hodge_lengths");
    if (set) {
        if (nl == 1) lengths.fill(lengths[0]), nl = static_cast<PetscInt>(n);
        s.mesh.lengths.assign(lengths.begin(), lengths.begin() + nl);
    }

    s.complete_defaults();
    for (std::size_t a = 0; a < n; ++a) {
        const std::string ax = axis_name(static_cast<int>(a));
        if (get_string(("-hodge_bc_" + ax).c_str(), str)) s.boundary[a] = AxisBC::both(parse_bc_kind(str));
        // Setting one face of a periodic axis makes the other face natural
        // unless it is set too.
        const bool lo = get_string(("-hodge_bc_" + ax + "_low").c_str(), str);
        if (lo) {
            if (s.boundary[a].is_periodic()) s.boundary[a].high = BCKind::Natural;
            s.boundary[a].low = parse_bc_kind(str);
        }
        if (get_string(("-hodge_bc_" + ax + "_high").c_str(), str)) {
            if (!lo && s.boundary[a].is_periodic()) s.boundary[a].low = BCKind::Natural;
            s.boundary[a].high = parse_bc_kind(str);
        }
    }
    s.validate();
    return s;
}

} // namespace hodge
