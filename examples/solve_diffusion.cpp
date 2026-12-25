#include <Eigen/SparseLU>                         // 稀疏直接求解器
#include <cmath>                                  // std::exp 构造高斯热点热源
#include <iostream>
#include <vector>

#include "minifem/core/Mesh.hpp"
#include "minifem/io/VtkWriter.hpp"
#include "minifem/physics/LinearDiffusion.hpp"
#include "minifem/solver/Assembler.hpp"

int main() {
  // 1. 生成 2.0 x 1.0 平板，切分 60 x 30 = 1800 个 Q4 单元
  const minifem::Mesh mesh = minifem::Mesh::CreateRectangle(2.0, 1.0, 60, 30);

  // 2. 定义物理方程：导热系数 k = 1.0，并在平板偏左下方加一个高斯局部热源（让云图呈现非对称 2D 温度场）
  const minifem::LinearDiffusion physics(1.0, [](minifem::Real x, minifem::Real y) {
    const minifem::Real dx = x - 0.8;
    const minifem::Real dy = y - 0.35;
    return 1500.0 * std::exp(-15.0 * (dx * dx + dy * dy));
  });

  // 3. 组装全局稀疏系统 K * u = f
  minifem::GlobalLinearSystem sys = minifem::Assembler::AssembleScalar(mesh, physics);

  // 4. 施加边界条件：左墙恒温 T = 100，右墙冷却 T = 0，上下墙绝热（零通量）
  std::vector<minifem::DirichletBC> bcs;
  for (minifem::Index node : mesh.boundary_nodes("left")) bcs.push_back({node, 100.0});
  for (minifem::Index node : mesh.boundary_nodes("right")) bcs.push_back({node, 0.0});
  minifem::Assembler::ApplyDirichletBC(sys, bcs);

  // 5. SparseLU 求解
  Eigen::SparseLU<minifem::SparseMat> solver;
  solver.compute(sys.K);
  if (solver.info() != Eigen::Success) {
    std::cerr << "SparseLU factorization failed!\n";
    return 1;
  }
  const Eigen::VectorXd temperature = solver.solve(sys.f);

  // 6. 导出带标量云图的 VTK 文件
  minifem::VtkWriter::WriteScalarField("diffusion_2d.vtk", mesh, "temperature", temperature);
  std::cout << "Solved 2D diffusion (" << mesh.num_nodes() << " DOFs). "
            << "T_min = " << temperature.minCoeff()
            << ", T_max = " << temperature.maxCoeff() << '\n';
  return 0;
}