#include <gtest/gtest.h>                          // GoogleTest 框架

#include <Eigen/SparseLU>                         // Eigen 稀疏直接求解器（LU 分解）
#include <cmath>                                  // sin, sqrt, log2
#include <numbers>                                // C++20 标准数学常量（std::numbers::pi）
#include <vector>

#include "minifem/core/Mesh.hpp"
#include "minifem/physics/LinearDiffusion.hpp"
#include "minifem/solver/Assembler.hpp"

namespace minifem {
namespace {

// 测试 1（经典分片验证）：左边固定 u=0，右边固定 u=100，上下绝热，无源项 f=0
// 精确解析解应为线性分布 u(x,y) = (100 / Lx) * x，Q4 单元必须精确复现到机器精度 1e-11！
TEST(DiffusionTest, LinearFieldPatchTestExact) {
  const Real lx = 2.0;
  const Real ly = 1.0;
  const Mesh mesh = Mesh::CreateRectangle(lx, ly, 8, 4);
  const LinearDiffusion physics(2.5);             // 任意正扩散系数 k=2.5，默认源项 f=0

  // 1. 组装全局稀疏刚度矩阵 K 和右端项 f
  GlobalLinearSystem sys = Assembler::AssembleScalar(mesh, physics);

  // 2. 收集左、右边界的狄利克雷条件（上下边不加条件，自动满足自然零通量边界 ∂u/∂n=0）
  std::vector<DirichletBC> bcs;
  for (Index node : mesh.boundary_nodes("left")) bcs.push_back({node, 0.0});
  for (Index node : mesh.boundary_nodes("right")) bcs.push_back({node, 100.0});
  Assembler::ApplyDirichletBC(sys, bcs);          // 原地对称消元施加边界条件

  // 3. 用 Eigen::SparseLU 求解稀疏方程组 K * u = f
  Eigen::SparseLU<SparseMat> solver;
  solver.compute(sys.K);                          // 符号分析 + 数值 LU 分解
  ASSERT_EQ(solver.info(), Eigen::Success);       // 确认矩阵非奇异、分解成功
  const Eigen::VectorXd u = solver.solve(sys.f);  // 回代求出节点解向量 u
  ASSERT_EQ(solver.info(), Eigen::Success);

  // 4. 逐节点比对数值解与精确解 u_exact = 50.0 * x
  for (Index i = 0; i < mesh.num_nodes(); ++i) {
    const Real u_exact = 50.0 * mesh.nodes()[i].x();
    EXPECT_NEAR(u(static_cast<Eigen::Index>(i)), u_exact, 1e-11);
  }
}

// 测试 2（工业/顶刊金标准 MMS 制造解验证）：检验网格加密一倍，误差是否精确按 1/4 缩小（二阶收敛 O(h^2)）
TEST(DiffusionTest, ManufacturedSolutionSecondOrderConvergence) {
  constexpr Real pi = std::numbers::pi;           // C++20 精确圆周率 π
  const Real k = 1.0;

  // 辅助 Lambda：给定网格细分数 n，在 [0,1]^2 上求解并返回节点均方根误差（RMS error）
  // 制造精确解 u(x,y) = sin(πx)sin(πy) -> 代入 -∇·(k∇u) 得源项 f(x,y) = 2π²k sin(πx)sin(πy)
  auto solve_and_compute_error = [&](Index n) -> Real {
    const Mesh mesh = Mesh::CreateRectangle(1.0, 1.0, n, n);
    const LinearDiffusion physics(k, [k, pi](Real x, Real y) {
      return 2.0 * pi * pi * k * std::sin(pi * x) * std::sin(pi * y);
    });

    GlobalLinearSystem sys = Assembler::AssembleScalar(mesh, physics);

    // 四条边上精确解 sin(πx)sin(πy) 全为 0 -> 四周施加齐次狄利克雷边界 u = 0
    std::vector<DirichletBC> bcs;
    for (const std::string& side : {"left", "right", "bottom", "top"}) {
      for (Index node : mesh.boundary_nodes(side)) {
        bcs.push_back({node, 0.0});
      }
    }
    Assembler::ApplyDirichletBC(sys, bcs);

    Eigen::SparseLU<SparseMat> solver;
    solver.compute(sys.K);
    EXPECT_EQ(solver.info(), Eigen::Success);
    const Eigen::VectorXd u = solver.solve(sys.f);

    // 计算数值解与精确解 sin(πx)sin(πy) 的均方根误差
    Real sum_sq = 0.0;
    for (Index i = 0; i < mesh.num_nodes(); ++i) {
      const Vec2& p = mesh.nodes()[i];
      const Real u_exact = std::sin(pi * p.x()) * std::sin(pi * p.y());
      const Real diff = u(static_cast<Eigen::Index>(i)) - u_exact;
      sum_sq += diff * diff;
    }
    return std::sqrt(sum_sq / static_cast<Real>(mesh.num_nodes()));
  };

  // 分别在 8x8 和 16x16 两套网格上求解，计算收敛阶 rate = log2(err_8 / err_16)
  const Real err_8 = solve_and_compute_error(8);
  const Real err_16 = solve_and_compute_error(16);
  const Real rate = std::log2(err_8 / err_16);

  EXPECT_LT(err_16, 5e-3);                        // 16x16 网格绝对误差必须足够小
  EXPECT_GT(rate, 1.9);                           // 理论收敛阶为 2.0，要求实测 > 1.9
}

}  // namespace
}  // namespace minifem