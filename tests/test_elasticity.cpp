#include <gtest/gtest.h>                          // GoogleTest 框架

#include <Eigen/SparseLU>                         // 稀疏直接求解器
#include <cmath>                                  // std::abs
#include <vector>

#include "minifem/core/Mesh.hpp"
#include "minifem/physics/LinearElasticity.hpp"
#include "minifem/solver/Assembler.hpp"

namespace minifem {
namespace {

// 测试 1（商业软件必过基准：单轴拉伸 Patch Test）
// 平面应力矩形板 [0,2]x[0,1]，右端受均匀水平拉应力 σ0 = 10；
// 左端用滚轴支座只锁 ux=0，仅左下角锁 uy=0（允许泊松横向自由收缩，不引入额外约束应力！）
// 精确解析解：ux = (σ0/E)*x，uy = -ν*(σ0/E)*y，处处 von Mises 应力严格等于 σ0 = 10.0！
TEST(ElasticityTest, UniaxialTensionPatchTestExact) {
  const Real E = 200.0;
  const Real nu = 0.3;
  const Real sigma0 = 10.0;

  const Mesh mesh = Mesh::CreateRectangle(2.0, 1.0, 6, 3);
  const LinearElasticity physics(E, nu, ElasticityMode::PlaneStress);

  GlobalLinearSystem sys = Assembler::AssembleElasticity(mesh, physics);
  Assembler::ApplyEdgeTraction(sys, mesh, "right", Vec2(sigma0, 0.0));  // 右端施加水平拉应力

  // 边界条件：左端所有节点锁 ux=0，仅 0 号点（左下角）锁 uy=0 消除刚体竖向平动
  std::vector<DirichletBC> bcs;
  for (Index node : mesh.boundary_nodes("left")) {
    bcs.push_back({2U * node, 0.0});              // 锁 ux
  }
  bcs.push_back({1U, 0.0});                       // 锁 0 号点的 uy（全局自由度编号 = 2*0 + 1 = 1）
  Assembler::ApplyDirichletBC(sys, bcs);

  Eigen::SparseLU<SparseMat> solver;
  solver.compute(sys.K);
  ASSERT_EQ(solver.info(), Eigen::Success);
  const Eigen::VectorXd u = solver.solve(sys.f);
  ASSERT_EQ(solver.info(), Eigen::Success);

  // 1. 逐节点核对位移解析解（必须精确到 1e-11！）
  const Real eps_xx = sigma0 / E;
  const Real eps_yy = -nu * eps_xx;
  for (Index i = 0; i < mesh.num_nodes(); ++i) {
    const Vec2& p = mesh.nodes()[i];
    EXPECT_NEAR(u(static_cast<Eigen::Index>(2U * i)), eps_xx * p.x(), 1e-11);
    EXPECT_NEAR(u(static_cast<Eigen::Index>(2U * i + 1U)), eps_yy * p.y(), 1e-11);
  }

  // 2. 逐单元核对中心 von Mises 等效应力（必须处处严格等于 σ0 = 10.0！）
  const auto& nodes = mesh.nodes();
  for (const auto& elem : mesh.elements()) {
    const std::array<Vec2, 4> coords = {
        nodes[elem[0]], nodes[elem[1]], nodes[elem[2]], nodes[elem[3]]};
    Eigen::Matrix<Real, 8, 1> u_elem;
    for (std::size_t a = 0; a < 4; ++a) {
      u_elem(static_cast<int>(2 * a))     = u(static_cast<Eigen::Index>(2U * elem[a]));
      u_elem(static_cast<int>(2 * a + 1)) = u(static_cast<Eigen::Index>(2U * elem[a] + 1U));
    }
    EXPECT_NEAR(physics.ComputeCenterVonMises(coords, u_elem), sigma0, 1e-10);
  }
}

// 测试 2（大厂经典对标算例：2D 悬臂梁端部受剪弯曲，对标 Timoshenko 梁精确解析解！）
// 顺便验证有限元经典现象：Q4 单元在加密网格下克服剪切锁死（Shear Locking），逼近精确挠度
TEST(ElasticityTest, CantileverBeamMatchesTimoshenkoSolution) {
  const Real L = 10.0;                            // 梁长 10.0
  const Real H = 1.0;                             // 梁高 1.0（长高比 10:1 细长梁）
  const Real E = 1.0e5;                           // 杨氏模量
  const Real nu = 0.3;                            // 泊松比
  const Real P = 100.0;                           // 右端总向下剪力

  // Timoshenko 梁解析末端挠度 = 弯曲挠度 (P*L^3)/(3*E*I) + 剪切挠度 (12*(1+ν)/5)*(P*L)/(E*H)
  // 这里 I = H^3 / 12 -> 弯曲项 = 4.0，剪切项 = 0.0312 -> 精确末端竖向位移 ≈ -4.0312
  const Real I = (H * H * H) / 12.0;
  const Real tip_exact = -(P * L * L * L / (3.0 * E * I) +
                           (12.0 * (1.0 + nu) / 5.0) * (P * L / (E * H)));

  // 辅助 Lambda：给定网格 (nx, ny)，返回右端中点 (x=L, y=H/2) 的竖向挠度 uy
  auto solve_tip_deflection = [&](Index nx, Index ny) -> Real {
    const Mesh mesh = Mesh::CreateRectangle(L, H, nx, ny);
    const LinearElasticity physics(E, nu, ElasticityMode::PlaneStress);

    GlobalLinearSystem sys = Assembler::AssembleElasticity(mesh, physics);
    Assembler::ApplyEdgeTraction(sys, mesh, "right", Vec2(0.0, -P / H));  // 右端均匀向下剪力

    // 左端完全固支（所有左边界节点的 ux 和 uy 全锁 0）
    std::vector<DirichletBC> bcs;
    for (Index node : mesh.boundary_nodes("left")) {
      bcs.push_back({2U * node, 0.0});
      bcs.push_back({2U * node + 1U, 0.0});
    }
    Assembler::ApplyDirichletBC(sys, bcs);

    Eigen::SparseLU<SparseMat> solver;
    solver.compute(sys.K);
    EXPECT_EQ(solver.info(), Eigen::Success);
    const Eigen::VectorXd u = solver.solve(sys.f);

    // 找到右端面最中间那个节点（j = ny/2, i = nx）的 uy
    const Index mid_right_node = (ny / 2U) * (nx + 1U) + nx;
    return u(static_cast<Eigen::Index>(2U * mid_right_node + 1U));
  };

  // 分别用中等网格 (40x4) 和精细正方形网格 (80x8) 求解，验证网格加密收敛逼近 Timoshenko 解
  const Real tip_coarse = solve_tip_deflection(40, 4);
  const Real tip_fine = solve_tip_deflection(80, 8);

  const Real rel_err_coarse = std::abs(tip_coarse - tip_exact) / std::abs(tip_exact);
  const Real rel_err_fine = std::abs(tip_fine - tip_exact) / std::abs(tip_exact);

  EXPECT_LT(rel_err_fine, rel_err_coarse);        // 加密网格误差必须严格小于粗网格
  EXPECT_LT(rel_err_fine, 0.03);                  // 80x8 网格相对误差必须小于 3%！
}

}  // namespace
}  // namespace minifem