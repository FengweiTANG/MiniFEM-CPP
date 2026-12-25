#include "minifem/solver/NewtonSolver.hpp"       // 第一行先引对应头文件

#include <Eigen/SparseLU>                        // 非对称稀疏直接求解器（一致切线矩阵非对称，正好适用！）
#include <iomanip>                               // 科学计数法打印残差（std::scientific）
#include <iostream>                              // 可选打印迭代日志
#include <stdexcept>

namespace minifem {

NewtonResult NewtonSolver::Solve(const Mesh& mesh, const NonlinearDiffusion& physics,
                                 const std::vector<DirichletBC>& bcs,
                                 const NewtonConfig& config) {
  const Index num_nodes = mesh.num_nodes();
  const Index num_elems = mesh.num_elements();
  const auto n = static_cast<Eigen::Index>(num_nodes);

  // 1. 准备初始试探解 u^(0)：内部点全为 0，边界点立刻设成精确狄利克雷值 g_i
  //    这样后续每一步牛顿增量 Δu 在边界点上都严格为 0，自动永久满足边界条件！
  NewtonResult result;
  result.solution = Eigen::VectorXd::Zero(n);

  std::vector<DirichletBC> zero_increment_bcs;   // 给增量方程 Kt * Δu = -R 用的零增量边界列表
  zero_increment_bcs.reserve(bcs.size());
  for (const auto& bc : bcs) {
    if (bc.node >= num_nodes) {
      throw std::out_of_range("DirichletBC node index out of range.");
    }
    result.solution(static_cast<Eigen::Index>(bc.node)) = bc.value;
    zero_increment_bcs.push_back({bc.node, 0.0});
  }

  // 提前在循环外面申请好 triplets 缓冲数组，每次牛顿迭代 .clear() 复用，零重复内存申请！
  std::vector<Triplet> triplets;
  triplets.reserve(num_elems * 16U);

  const auto& nodes = mesh.nodes();
  Eigen::SparseLU<SparseMat> linear_solver;      // 稀疏 LU 求解器实例

  // === 2. Newton-Raphson 主迭代循环 ===
  for (Index iter = 0; iter <= config.max_iterations; ++iter) {
    triplets.clear();                            // 清空上一轮的三元组数据（保留已分配容量！）
    GlobalLinearSystem sys;
    sys.K.resize(n, n);
    sys.f = Eigen::VectorXd::Zero(n);            // 这里 sys.f 用来存放全局残差 R(u)

    // 2.1 遍历所有单元，组装全局一致切线矩阵 Kt 和全局残差 R(u)
    for (const auto& elem : mesh.elements()) {
      const std::array<Vec2, 4> coords = {
          nodes[elem[0]], nodes[elem[1]], nodes[elem[2]], nodes[elem[3]]};

      // 提取当前单元 4 个节点上的试探解 u_elem
      Eigen::Vector4d u_elem;
      for (int a = 0; a < 4; ++a) {
        u_elem(a) = result.solution(static_cast<Eigen::Index>(elem[static_cast<std::size_t>(a)]));
      }

      // 算局部 Kt (4x4) 和 Re (4x1)
      const NonlinearElementSystem local = physics.ComputeElementTangentAndResidual(coords, u_elem);

      // 写入全局残差和 triplets
      for (int a = 0; a < 4; ++a) {
        const Index gi = elem[static_cast<std::size_t>(a)];
        sys.f(static_cast<Eigen::Index>(gi)) += local.Re(a);
        for (int b = 0; b < 4; ++b) {
          const Index gj = elem[static_cast<std::size_t>(b)];
          triplets.emplace_back(static_cast<int>(gi), static_cast<int>(gj), local.Kt(a, b));
        }
      }
    }

    sys.K.setFromTriplets(triplets.begin(), triplets.end());

    // 2.2 把右端项取负号变成 -R(u)，再施加【零增量边界条件 Δu = 0】
    //     【FEM 核心细节】边界点上的原始残差 R_i 是支座反力/边界通量（绝不为 0），
    //     ApplyDirichletBC 把边界行置 0 后，sys.f.norm() 算的才是真正的“内部自由节点残差范数”！
    sys.f = -sys.f;
    Assembler::ApplyDirichletBC(sys, zero_increment_bcs);

    const Real res_norm = sys.f.norm();          // L2 残差范数 ||R_free||_2
    result.residual_history.push_back(res_norm);

    if (config.verbose) {
      std::cout << "  [Newton iter " << iter << "] ||R||_2 = "
                << std::scientific << std::setprecision(4) << res_norm << '\n';
    }

    // 2.3 收敛判定：残差低于容差，立即胜利退出！
    if (res_norm < config.tolerance) {
      result.converged = true;
      result.iterations = iter;
      return result;
    }

    // 如果已达到最大迭代步数仍未收敛，退出循环返回 converged = false
    if (iter == config.max_iterations) {
      result.iterations = iter;
      break;
    }

    // 2.4 求解切线线性方程组：Kt * Δu = -R
    //     （因为每步非零拓扑结构完全不变，未来甚至可只做一次 analyzePattern 进一步提速）
    linear_solver.compute(sys.K);
    if (linear_solver.info() != Eigen::Success) {
      throw std::runtime_error("SparseLU failed during Newton-Raphson iteration.");
    }
    const Eigen::VectorXd delta_u = linear_solver.solve(sys.f);
    if (linear_solver.info() != Eigen::Success) {
      throw std::runtime_error("SparseLU solve failed during Newton-Raphson iteration.");
    }

    // 2.5 更新解向量：u^(m+1) = u^(m) + Δu
    result.solution += delta_u;
  }

  return result;
}

}  // namespace minifem