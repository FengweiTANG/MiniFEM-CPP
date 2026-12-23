#include "minifem/core/Types.hpp"

#include <vector>

#include <Eigen/SparseLU>
#include <gtest/gtest.h>

namespace {

/// Assembles a 2x2 SPD matrix from triplets and solves A x = b with SparseLU.
///
/// Textbook system:
///   [ 2  1 ] [x]   [3]
///   [ 1  2 ] [y] = [3]
/// which is symmetric positive definite and has the unique solution (1, 1).
TEST(SmokeTest, SparseLuSolvesTwoByTwoSpdSystem) {
  std::vector<minifem::Triplet> triplets;
  triplets.emplace_back(0, 0, 2.0);
  triplets.emplace_back(0, 1, 1.0);
  triplets.emplace_back(1, 0, 1.0);
  triplets.emplace_back(1, 1, 2.0);

  minifem::SparseMat a(2, 2);
  a.setFromTriplets(triplets.begin(), triplets.end());
  a.makeCompressed();

  Eigen::Vector2d b;
  b << 3.0, 3.0;

  Eigen::SparseLU<minifem::SparseMat> solver;
  solver.compute(a);
  ASSERT_EQ(solver.info(), Eigen::Success);

  const Eigen::Vector2d x = solver.solve(b);
  ASSERT_EQ(solver.info(), Eigen::Success);

  constexpr double kTol = 1.0e-12;
  EXPECT_NEAR(x(0), 1.0, kTol);
  EXPECT_NEAR(x(1), 1.0, kTol);

  const Eigen::Vector2d residual = a * x - b;
  EXPECT_NEAR(residual.norm(), 0.0, kTol);
}

TEST(SmokeTest, VersionStringIs010) { EXPECT_EQ(minifem::version(), "0.1.0"); }

}  // namespace
