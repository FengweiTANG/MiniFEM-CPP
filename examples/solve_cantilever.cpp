#include <Eigen/SparseLU>
#include <algorithm>                              // std::max_element 找最大应力
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

#include "minifem/core/Mesh.hpp"
#include "minifem/io/VtkWriter.hpp"
#include "minifem/physics/LinearElasticity.hpp"
#include "minifem/solver/Assembler.hpp"

int main() {
  // 1. 建立经典 10x1 悬臂梁模型，切分 80x8 = 640 个正方形 Q4 单元（1458 个位移自由度）
  const minifem::Real L = 10.0;
  const minifem::Real H = 1.0;
  const minifem::Real E = 1.0e5;
  const minifem::Real nu = 0.3;
  const minifem::Real P = 100.0;

  const minifem::Mesh mesh = minifem::Mesh::CreateRectangle(L, H, 80, 8);
  const minifem::LinearElasticity physics(E, nu, minifem::ElasticityMode::PlaneStress);

  // 2. 组装 2N x 2N 弹性刚度矩阵 + 右端面施加向下剪力
  minifem::GlobalLinearSystem sys = minifem::Assembler::AssembleElasticity(mesh, physics);
  minifem::Assembler::ApplyEdgeTraction(sys, mesh, "right", minifem::Vec2(0.0, -P / H));

  // 3. 左端完全固支（ux = uy = 0）
  std::vector<minifem::DirichletBC> bcs;
  for (minifem::Index node : mesh.boundary_nodes("left")) {
    bcs.push_back({2U * node, 0.0});
    bcs.push_back({2U * node + 1U, 0.0});
  }
  minifem::Assembler::ApplyDirichletBC(sys, bcs);

  // 4. 求解稀疏线性方程组 K * u = f
  Eigen::SparseLU<minifem::SparseMat> solver;
  solver.compute(sys.K);
  if (solver.info() != Eigen::Success) {
    std::cerr << "SparseLU failed for cantilever beam!\n";
    return 1;
  }
  const Eigen::VectorXd u = solver.solve(sys.f);

  // 5. 后处理：逐单元计算中心 von Mises 等效应力
  std::vector<minifem::Real> cell_vm;
  cell_vm.reserve(mesh.num_elements());
  const auto& nodes = mesh.nodes();
  for (const auto& elem : mesh.elements()) {
    const std::array<minifem::Vec2, 4> coords = {
        nodes[elem[0]], nodes[elem[1]], nodes[elem[2]], nodes[elem[3]]};
    Eigen::Matrix<minifem::Real, 8, 1> u_elem;
    for (std::size_t a = 0; a < 4; ++a) {
      u_elem(static_cast<int>(2 * a))     = u(static_cast<Eigen::Index>(2U * elem[a]));
      u_elem(static_cast<int>(2 * a + 1)) = u(static_cast<Eigen::Index>(2U * elem[a] + 1U));
    }
    cell_vm.push_back(physics.ComputeCenterVonMises(coords, u_elem));
  }

  // 6. 与 Timoshenko 解析解对标打印精度，并导出 VTK 供 ParaView 看弯曲变形云图
  const minifem::Index mid_right = 4U * 81U + 80U;
  const minifem::Real tip_fem = u(static_cast<Eigen::Index>(2U * mid_right + 1U));
  const minifem::Real I = (H * H * H) / 12.0;
  const minifem::Real tip_exact = -(P * L * L * L / (3.0 * E * I) +
                                    (12.0 * (1.0 + nu) / 5.0) * (P * L / (E * H)));
  const minifem::Real rel_err_pct = 100.0 * std::abs(tip_fem - tip_exact) / std::abs(tip_exact);
  const minifem::Real max_vm = *std::max_element(cell_vm.begin(), cell_vm.end());

  minifem::VtkWriter::WriteElasticityResult("cantilever_2d.vtk", mesh, u, cell_vm);

  std::cout << std::fixed << std::setprecision(4)
            << "Cantilever Beam (80x8 Q4, 1458 DOFs):\n"
            << "  FEM Tip Deflection        = " << tip_fem << '\n'
            << "  Timoshenko Exact Solution = " << tip_exact << '\n'
            << "  Relative Error            = " << rel_err_pct << " %\n"
            << "  Max Cell von Mises Stress = " << max_vm << '\n';
  return 0;
}