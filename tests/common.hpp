// Shared helpers for the C++ tests.
#pragma once

#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "hodge/hodge.hpp"

namespace hodge::test {

// A spec on the unit box with the given axis conditions.
inline ProblemSpec make_spec(int n, int k, Orientation o, GridMapping m, std::vector<AxisBC> bc,
                             PetscInt cells = 8)
{
    ProblemSpec s;
    s.dimension = n;
    s.degree = k;
    s.orientation = o;
    s.mapping = m;
    s.boundary = std::move(bc);
    s.mesh.cells.assign(static_cast<std::size_t>(n), cells);
    s.complete_defaults();
    s.validate();
    return s;
}

inline std::string label(const ProblemSpec& s) { return s.summary(); }

inline const std::vector<GridMapping>& mappings()
{
    static const std::vector<GridMapping> m{GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};
    return m;
}

inline const std::vector<Orientation>& orientations()
{
    static const std::vector<Orientation> o{Orientation::Straight, Orientation::Twisted};
    return o;
}

} // namespace hodge::test
