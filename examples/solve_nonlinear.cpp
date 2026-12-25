#include <cmath>                                  // std::exp
#include <iostream>
#include <vector>

#include "minifem/core/Mesh.hpp"
#include "minifem/io/VtkWriter.hpp"
#include "minifem/physics/NonlinearDiffusion.hpp"
#include "minifem/solver/NewtonSolver.hpp"

int main() {
  // 1. 生成 2.0 x 1.0 平板，切分 40 x 20 = 800 个 Q4 单元
  const minifem::Mesh mesh = minifem::Mesh::CreateRectangle(2.0, 1.0, 40, 20);

  // 2. 强非线性扩散：k(u) = 1.0 * (1 + 2.0 * u^2)，左下角加高斯局部源项
  const minifem::NonlinearDiffusion physics(1.0, 2.0, [](minifem::Real x, minifem::Real y) {
    const minifem::Real dx = x - 0.8;
    const minifem::Real dy = y - 0.35;
    return 25.0 * std::exp(-15.0 * (dx * dx + dy * dy));
  });

  // 3. 边界条件：左墙 u = 1.0，右墙 u = 0.0，上下绝热
  std::vector<minifem::DirichletBC> bcs;
  for (minifem::Index node : mesh.boundary_nodes("left")) bcs.push_back({node, 1.0});
  for (minifem::Index node : mesh.boundary_nodes("right")) bcs.push_back({node, 0.0});

  // 4. 打开 verbose 日志，亲眼观察牛顿残差二次收敛过程
  minifem::NewtonConfig cfg;
  cfg.max_iterations = 20;
  cfg.tolerance = 1e-12;
  cfg.verbose = true;

  std::cout << "Running 2D Nonlinear Diffusion Newton-Raphson Solver...\n";
  const minifem::NewtonResult res = minifem::NewtonSolver::Solve(mesh, physics, bcs, cfg);

  if (!res.converged) {
    std::cerr << "Newton solver did NOT converge!\n";
    return 1;
  }

  minifem::VtkWriter::WriteScalarField("nonlinear_diffusion_2d.vtk", mesh, "u_nonlinear",
                                       res.solution);
  std::cout << "Converged in " << res.iterations << " iterations! "
            << "u_min = " << res.solution.minCoeff()
            << ", u_max = " << res.solution.maxCoeff() << '\n';
  return 0;
}