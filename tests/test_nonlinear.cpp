#include <gtest/gtest.h>                          // GoogleTest 框架

#include <cmath>                                  // sin, cos, sqrt
#include <numbers>                                // C++20 圆周率 std::numbers::pi
#include <vector>

#include "minifem/core/Mesh.hpp"
#include "minifem/physics/NonlinearDiffusion.hpp"
#include "minifem/solver/NewtonSolver.hpp"

namespace minifem {
namespace {

// 测试 1（最硬的防 Bug 自检）：把非线性系数设为 alpha = 0，方程退化为线性扩散
// 任何正确的 Newton-Raphson 求解器解线性方程，必须【严格只需 1 步】直接收敛到机器精度！
TEST(NonlinearDiffusionTest, LinearLimitConvergesInOneIteration) {
  const Mesh mesh = Mesh::CreateRectangle(2.0, 1.0, 8, 4);
  const NonlinearDiffusion physics(2.5, 0.0);     // k0 = 2.5, alpha = 0.0（纯线性）

  std::vector<DirichletBC> bcs;
  for (Index node : mesh.boundary_nodes("left")) bcs.push_back({node, 0.0});
  for (Index node : mesh.boundary_nodes("right")) bcs.push_back({node, 100.0});

  NewtonConfig cfg;
  cfg.tolerance = 1e-10;
  const NewtonResult res = NewtonSolver::Solve(mesh, physics, bcs, cfg);

  EXPECT_TRUE(res.converged);                     // 必须收敛
  EXPECT_EQ(res.iterations, 1U);                  // 线性问题必须严格 1 步搞定！

  for (Index i = 0; i < mesh.num_nodes(); ++i) {
    const Real u_exact = 50.0 * mesh.nodes()[i].x();
    EXPECT_NEAR(res.solution(static_cast<Eigen::Index>(i)), u_exact, 1e-11);
  }
}

// 测试 2（强非线性 MMS 制造解）：k(u) = 1 + 2u^2（区域中心扩散系数是边界的 3 倍！）
// 精确解 u(x,y) = sin(πx)sin(πy)，代入 -∇·(k(u)∇u) = -k'(u)|∇u|^2 - k(u)Δu 推得精确源项 f(x,y)
TEST(NonlinearDiffusionTest, StrongNonlinearityMmsAndFastConvergence) {
  constexpr Real pi = std::numbers::pi;
  const Real k0 = 1.0;
  const Real alpha = 2.0;                         // 强非线性强度

  const Mesh mesh = Mesh::CreateRectangle(1.0, 1.0, 16, 16);
  const NonlinearDiffusion physics(k0, alpha, [k0, alpha, pi](Real x, Real y) {
    const Real sx = std::sin(pi * x);
    const Real cx = std::cos(pi * x);
    const Real sy = std::sin(pi * y);
    const Real cy = std::cos(pi * y);
    const Real u = sx * sy;
    const Real ux = pi * cx * sy;
    const Real uy = pi * sx * cy;
    const Real grad_sq = ux * ux + uy * uy;       // |∇u|^2
    // 精确解析源项：f = -2*k0*alpha*u*|∇u|^2 + 2*π^2*k0*(1 + alpha*u^2)*u
    return -2.0 * k0 * alpha * u * grad_sq + 2.0 * pi * pi * k0 * (1.0 + alpha * u * u) * u;
  });

  // 四周施加齐次边界 u = 0
  std::vector<DirichletBC> bcs;
  for (const std::string& side : {"left", "right", "bottom", "top"}) {
    for (Index node : mesh.boundary_nodes(side)) {
      bcs.push_back({node, 0.0});
    }
  }

  NewtonConfig cfg;
  cfg.max_iterations = 15;
  cfg.tolerance = 1e-11;
  const NewtonResult res = NewtonSolver::Solve(mesh, physics, bcs, cfg);

  EXPECT_TRUE(res.converged);                     // 必须收敛
  // 因为我们写了精确一致切线矩阵，强非线性问题也能在 7 步以内压到 1e-11（Picard 迭代需 20+ 步）
  EXPECT_LE(res.iterations, 7U);
  EXPECT_LT(res.residual_history.back(), 1e-11);

  // 检验数值解与精确解 u = sin(πx)sin(πy) 的均方根误差
  Real sum_sq = 0.0;
  for (Index i = 0; i < mesh.num_nodes(); ++i) {
    const Vec2& p = mesh.nodes()[i];
    const Real u_exact = std::sin(pi * p.x()) * std::sin(pi * p.y());
    const Real diff = res.solution(static_cast<Eigen::Index>(i)) - u_exact;
    sum_sq += diff * diff;
  }
  const Real rms_error = std::sqrt(sum_sq / static_cast<Real>(mesh.num_nodes()));
  EXPECT_LT(rms_error, 5e-3);                     // 16x16 网格强非线性误差仍小于 5e-3
}

}  // namespace
}  // namespace minifem