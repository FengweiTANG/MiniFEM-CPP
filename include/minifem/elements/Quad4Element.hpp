#pragma once                                     // 防止头文件重复包含

#include <Eigen/Dense>                           // 引入固定尺寸矩阵：Vector4d, Matrix2d, .inverse()
#include <array>                                 // 接收单个 Q4 单元的 4 个节点坐标 std::array<Vec2, 4>

#include "minifem/core/Types.hpp"                // 引入 Real, Vec2

namespace minifem {

// 打包“某一个高斯点上的全部几何估值结果”，一次返回，避免零散传一堆输出参数
struct Quad4EvalData {
  Eigen::Vector4d N;                             // 4 个形函数值 [N0, N1, N2, N3]^T（存在栈上）
  Eigen::Matrix<Real, 2, 4> dN_dx;               // 2x4 物理空间导数矩阵：第0行 ∂N/∂x，第1行 ∂N/∂y
  Real detJ;                                     // 雅可比行列式 det(J)（局部面积到物理面积的缩放比）
};

class Quad4Element {
 public:
  // 静态无状态工具函数（不用 virtual 虚函数，避免在高斯积分最内层循环产生虚表跳转性能损耗）
  // 参数 coords 用 const & 零拷贝传入该单元 4 个角点的物理坐标（逆时针 CCW 顺序）
  [[nodiscard]] static Quad4EvalData Evaluate(Real xi, Real eta,
                                              const std::array<Vec2, 4>& coords);
};

}  // namespace minifem