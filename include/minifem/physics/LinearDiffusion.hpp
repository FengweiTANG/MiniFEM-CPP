#pragma once                                     // 防止头文件重复包含

#include <Eigen/Dense>                           // 提供固定尺寸矩阵 Matrix4d / Vector4d
#include <array>                                 // 接收单单元 4 个角点坐标
#include <functional>                            // 引入 std::function：允许用户传入任意源项函数 f(x, y)

#include "minifem/core/Types.hpp"                // 引入 Real, Vec2

namespace minifem {

// 打包单个 Q4 单元算出来的局部刚度矩阵 Ke (4x4) 和局部载荷向量 fe (4x1)
struct ScalarElementSystem {
  Eigen::Matrix4d Ke;                            // 4x4 单元刚度矩阵（存在栈上，零堆分配）
  Eigen::Vector4d fe;                            // 4x1 单元右端载荷向量
};

class LinearDiffusion {
 public:
  // 起一个好读的别名：SourceFunction 代表“输入 (x, y) 返回源项数值”的任意函数/Lambda
  using SourceFunction = std::function<Real(Real, Real)>;

  // 构造函数：传入扩散系数/导热系数 k，以及可选的源项函数 f(x, y)（默认源项恒为 0）
  // explicit：防止 C++ 发生意外的隐式类型转换（商业 C++ 单参构造函数标配习惯）
  explicit LinearDiffusion(
      Real diffusivity,
      SourceFunction source = [](Real, Real) { return 0.0; });  // C++ Lambda 匿名函数：默认返回 0

  // 计算单个 Q4 单元的 (Ke, fe)；末尾 const 表示本函数只读材料参数，不修改对象状态
  [[nodiscard]] ScalarElementSystem ComputeElement(const std::array<Vec2, 4>& coords) const;

 private:
  Real diffusivity_;                             // 物理参数：导热系数 / 扩散系数 k > 0
  SourceFunction source_;                        // 源项函数 f(x, y)
};

}  // namespace minifem