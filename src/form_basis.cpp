#include "hodge/form_basis.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <stdexcept>
#include <string>
#include <string_view>

namespace hodge {

int binomial(int n, int k) noexcept
{
    if (k < 0 || k > n) return 0;
    int r = 1;
    for (int i = 1; i <= k; ++i) r = r * (n - k + i) / i;
    return r;
}

int degree_of(unsigned mask) noexcept { return std::popcount(mask); }

std::vector<unsigned> basis_masks(int n, int k)
{
    // Lexicographic order of the sorted axis tuples.
    std::vector<std::vector<int>> tuples;
    for (unsigned m = 0; m < (1u << n); ++m) {
        if (degree_of(m) != k) continue;
        std::vector<int> t;
        for (int a = 0; a < n; ++a)
            if (has_axis(m, a)) t.push_back(a);
        tuples.push_back(t);
    }
    std::sort(tuples.begin(), tuples.end());
    std::vector<unsigned> masks;
    for (const auto& t : tuples) {
        unsigned m = 0;
        for (int a : t) m |= 1u << a;
        masks.push_back(m);
    }
    return masks;
}

int component_index(int n, unsigned mask)
{
    const auto masks = basis_masks(n, degree_of(mask));
    const auto it = std::find(masks.begin(), masks.end(), mask);
    if (it == masks.end()) throw std::out_of_range("axis mask out of range");
    return static_cast<int>(it - masks.begin());
}

int wedge_sign(int b, unsigned mask) noexcept
{
    if (has_axis(mask, b)) return 0;
    const int below = std::popcount(mask & ((1u << b) - 1u));
    return below % 2 ? -1 : 1;
}

int star_sign(int n, unsigned mask) noexcept
{
    // Sign of the permutation (A, A^c) of (0, ..., n-1): count pairs a in A,
    // c in A^c with c < a.
    int inversions = 0;
    for (int a = 0; a < n; ++a) {
        if (!has_axis(mask, a)) continue;
        for (int c = 0; c < a; ++c)
            if (!has_axis(mask, c)) ++inversions;
    }
    return inversions % 2 ? -1 : 1;
}

const char* axis_name(int a) noexcept
{
    static constexpr std::array<const char*, 3> names{"x", "y", "z"};
    return a >= 0 && a < 3 ? names[a] : "?";
}

std::string_view basis_name(int n, unsigned mask)
{
    static const std::array<std::string, 8> names = [] {
        std::array<std::string, 8> s;
        for (unsigned m = 0; m < 8; ++m) {
            if (m == 0) {
                s[m] = "1";
                continue;
            }
            std::string r;
            for (int a = 0; a < 3; ++a) {
                if (!has_axis(m, a)) continue;
                if (!r.empty()) r += "^";
                r += std::string("d") + axis_name(a);
            }
            s[m] = r;
        }
        return s;
    }();
    (void)n;
    return mask < 8 ? std::string_view(names[mask]) : std::string_view("?");
}

} // namespace hodge
