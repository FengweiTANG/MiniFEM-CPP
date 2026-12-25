#pragma once                                     // 防止头文件重复包含

#include <Eigen/Dense>                           // 提供固定尺寸矩阵 Matrix4d / Vector4d
#include <array>                                 // 单单元 4 个角点坐标
#include <functional>                            // 接收任意源项函数 f(x, y)

#include "minifem/core/Types.hpp"                // 引入 Real, Vec2

namespace minifem {

// 打包单个 Q4 单元在当前试探解 u_elem 下算出的：一致切线矩阵 Kt (4x4) + 局部残差 Re (4x1)
struct NonlinearElementSystem {
  Eigen::Matrix4d Kt;                            // 4x4 局部一致切线刚度矩阵 ∂Re / ∂ue（注意：非对称！）
  Eigen::Vector4d Re;                            // 4x1 局部残差向量（内力 - 外载）
};

// 非线性扩散物理类：k(u) = k0 * (1 + alpha * u^2)
class NonlinearDiffusion {
 public:
  using SourceFunction = std::function<Real(Real, Real)>;

  // 构造函数：传入基准系数 k0 > 0，非线性强度 alpha >= 0（alpha=0 时退化为线性扩散），以及可选源项
  NonlinearDiffusion(
      Real k0, Real alpha,
      SourceFunction source = [](Real, Real) { return 0.0; });

  // 在当前单元节点解 u_elem 处，计算该单元的一致切线矩阵 Kt 和残差 Re
  [[nodiscard]] NonlinearElementSystem ComputeElementTangentAndResidual(
      const std::array<Vec2, 4>& coords, const Eigen::Vector4d& u_elem) const;

 private:
  Real k0_;                                      // 基准扩散系数 k0 > 0
  Real alpha_;                                   // 非线性系数 alpha >= 0
  SourceFunction source_;                        // 源项函数 f(x, y)
};

}  // namespace minifem