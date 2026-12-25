#pragma once                                     // 防止头文件重复包含

#include <Eigen/Dense>                           // 解向量 Eigen::VectorXd
#include <vector>                                // 记录每一步牛顿残差，用来检查二次收敛

#include "minifem/core/Mesh.hpp"
#include "minifem/core/Types.hpp"
#include "minifem/physics/NonlinearDiffusion.hpp"
#include "minifem/solver/Assembler.hpp"          // 复用 DirichletBC 结构体和边界施加函数

namespace minifem {

// 牛顿-拉夫逊求解器配置参数（带合理默认值）
struct NewtonConfig {
  Index max_iterations = 20;                     // 最大允许迭代步数（二次收敛通常 4~7 步就完事）
  Real tolerance = 1e-10;                        // 自由节点残差 L2 范数收敛容差
  bool verbose = false;                          // 是否在终端打印每一步迭代残差日志
};

// 牛顿求解器的完整输出包（工业软件标配：绝不只返回一个裸向量，必须附带收敛诊断！）
struct NewtonResult {
  Eigen::VectorXd solution;                      // 最终节点解向量 u
  bool converged = false;                        // 是否在最大步数内收敛
  Index iterations = 0;                          // 实际消耗的牛顿迭代步数
  std::vector<Real> residual_history;            // 每一步的残差范数记录（用来验证二次收敛）
};

class NewtonSolver {
 public:
  // 静态求解入口：给定网格、非线性物理模型、边界条件与配置，执行全套 Newton-Raphson 迭代
  [[nodiscard]] static NewtonResult Solve(const Mesh& mesh,
                                          const NonlinearDiffusion& physics,
                                          const std::vector<DirichletBC>& bcs,
                                          const NewtonConfig& config = {});
};

}  // namespace minifem