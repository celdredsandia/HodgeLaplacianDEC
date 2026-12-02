#include "common.hpp"

using namespace hodge;

TEST(FormBasis, CountsAndOrder)
{
    for (int n = 1; n <= 3; ++n)
        for (int k = 0; k <= n; ++k) EXPECT_EQ(static_cast<int>(basis_masks(n, k).size()), binomial(n, k));
    // DecLib order in 3D: xy, xz, yz.
    EXPECT_EQ(basis_masks(3, 2), (std::vector<unsigned>{0b011, 0b101, 0b110}));
    EXPECT_EQ(component_index(3, 0b101), 1);
}

TEST(FormBasis, StarSignsGiveStarStarIdentity)
{
    // star star = (-1)^{k(n-k)} on k-forms in flat space.
    for (int n = 1; n <= 3; ++n)
        for (int k = 0; k <= n; ++k)
            for (unsigned A : basis_masks(n, k)) {
                const unsigned C = ((1u << n) - 1u) & ~A;
                EXPECT_EQ(star_sign(n, A) * star_sign(n, C), (k * (n - k)) % 2 ? -1 : 1);
            }
}

TEST(FormBasis, WedgeSign)
{
    EXPECT_EQ(wedge_sign(0, 0b110), 1);  // dx ^ dy^dz = dx^dy^dz
    EXPECT_EQ(wedge_sign(1, 0b101), -1); // dy ^ dx^dz = -dx^dy^dz
    EXPECT_EQ(wedge_sign(2, 0b011), 1);
    EXPECT_EQ(wedge_sign(1, 0b010), 0);
}
