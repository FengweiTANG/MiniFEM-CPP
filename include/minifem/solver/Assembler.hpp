#pragma once                                     // 防止头文件重复包含

#include <Eigen/Dense>                           // 提供全局右端向量 Eigen::VectorXd
#include <vector>                                // 存储狄利克雷边界条件列表

#include "minifem/core/Mesh.hpp"                 // 读取网格拓扑与节点坐标
#include "minifem/core/Types.hpp"                // 引入 Index, Real, SparseMat, Triplet
#include "minifem/physics/LinearDiffusion.hpp"   // 调用单胞物理计算器

#include <string>                                // ApplyEdgeTraction 的参数 std::string 需要它
#include "minifem/physics/LinearElasticity.hpp"  // 让 Assembler 认识 LinearElasticity 类

namespace minifem {

// 描述单个节点上的狄利克雷（第一类固定值）边界条件：节点 node 的解固定为 value
struct DirichletBC {
  Index node;                                    // 全局节点编号
  Real value;                                    // 固定的物理场数值（如温度 T = 100.0）
};

// 打包组装完成的全局线性方程组：K * u = f
struct GlobalLinearSystem {
  SparseMat K;                                   // 全局压缩稀疏刚度矩阵（CSR/CSC 格式，极省内存）
  Eigen::VectorXd f;                             // 全局右端载荷向量（长度 = 节点总数）
};

class Assembler {
 public:
  // 1. 遍历网格中所有 Q4 单元，用 Eigen Triplet 高效组装全局稀疏矩阵 K 和向量 f
  [[nodiscard]] static GlobalLinearSystem AssembleScalar(const Mesh& mesh,
                                                         const LinearDiffusion& physics);

  // 2. 对全局系统 (K, f) 采用【对称消元法】精确施加狄利克雷边界条件：
  //    把已知自由度项移到右端 f，同时将对应行/列清零、对角元置 1，100% 保持 K 的对称正定性！
  static void ApplyDirichletBC(GlobalLinearSystem& system,
                               const std::vector<DirichletBC>& bcs);

  // 3. 组装 2D 线弹性全局系统（每节点 2 自由度，矩阵尺寸 2N x 2N）
  [[nodiscard]] static GlobalLinearSystem AssembleElasticity(const Mesh& mesh,
    const LinearElasticity& physics);

  // 4. 在指定边界（如 "right" 右端面）上施加均匀面力（牵引力 traction = [tx, ty]）
  //    这是做悬臂梁端部受剪力、平板单轴拉伸等工业算例的必备加载工具！
  static void ApplyEdgeTraction(GlobalLinearSystem& system, const Mesh& mesh,
  const std::string& boundary_name, const Vec2& traction);
};

}  // namespace minifem