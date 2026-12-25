#include "minifem/elements/Quad4Element.hpp"     // 第一行永远引自己对应的头文件

#include <stdexcept>                             // 异常类：单元翻转或畸变时抛 std::runtime_error

namespace minifem {

Quad4EvalData Quad4Element::Evaluate(Real xi, Real eta, const std::array<Vec2, 4>& coords) {
  Quad4EvalData data;                            // 在栈上准备要返回的估值结果包

  // === 1. 计算 4 个双线性形函数 N_i(ξ, η) ===
  // 逆时针节点映射：0:(-1,-1)左下, 1:(+1,-1)右下, 2:(+1,+1)右上, 3:(-1,+1)左上
  data.N(0) = 0.25 * (1.0 - xi) * (1.0 - eta);
  data.N(1) = 0.25 * (1.0 + xi) * (1.0 - eta);
  data.N(2) = 0.25 * (1.0 + xi) * (1.0 + eta);
  data.N(3) = 0.25 * (1.0 - xi) * (1.0 + eta);

  // === 2. 计算形函数对参考坐标 (ξ, η) 的偏导矩阵 dN_dxi (2x4) ===
  // 第 0 行是 ∂N_i / ∂ξ，第 1 行是 ∂N_i / ∂η
  Eigen::Matrix<Real, 2, 4> dN_dxi;
  dN_dxi(0, 0) = -0.25 * (1.0 - eta);            // ∂N0 / ∂ξ
  dN_dxi(0, 1) =  0.25 * (1.0 - eta);            // ∂N1 / ∂ξ
  dN_dxi(0, 2) =  0.25 * (1.0 + eta);            // ∂N2 / ∂ξ
  dN_dxi(0, 3) = -0.25 * (1.0 + eta);            // ∂N3 / ∂ξ

  dN_dxi(1, 0) = -0.25 * (1.0 - xi);             // ∂N0 / ∂η
  dN_dxi(1, 1) = -0.25 * (1.0 + xi);             // ∂N1 / ∂η
  dN_dxi(1, 2) =  0.25 * (1.0 + xi);             // ∂N2 / ∂η
  dN_dxi(1, 3) =  0.25 * (1.0 - xi);             // ∂N3 / ∂η

  // === 3. 组装 2x2 雅可比矩阵 J ===
  // 定义：J = [ ∂x/∂ξ  ∂y/∂ξ ]  (这样满足链式法则：dN_dxi = J * dN_dx)
  //           [ ∂x/∂η  ∂y/∂η ]
  // 先把 4 个节点坐标装进 4x2 矩阵 X（每行是 [x_i, y_i]），则 J = dN_dxi * X
  Eigen::Matrix<Real, 4, 2> X;
  for (int i = 0; i < 4; ++i) {
    // static_cast<std::size_t>(i)：Eigen 索引是 int，std::array 下标是 size_t，显式转换消警告
    X(i, 0) = coords[static_cast<std::size_t>(i)].x();
    X(i, 1) = coords[static_cast<std::size_t>(i)].y();
  }

  const Eigen::Matrix2d J = dN_dxi * X;          // 2x4 乘 4x2 = 2x2 雅可比矩阵 J
  data.detJ = J.determinant();                   // 计算雅可比行列式 det(J)

  // === 4. 防御性拦截：检查单元是否翻转（顺时针编号）或退化成一条线 ===
  if (data.detJ <= 0.0) {
    throw std::runtime_error(
        "Non-positive Jacobian determinant in Quad4Element (inverted or degenerate element).");
  }

  // === 5. 链式法则反求物理空间导数：dN_dx = J^{-1} * dN_dxi ===
  // 对 2x2 极小矩阵，Eigen::Matrix2d::inverse() 会直接展开成解析公式，极快且精准
  data.dN_dx = J.inverse() * dN_dxi;

  return data;                                   // 触发 NRVO 优化，直接返回栈上结构体，零拷贝
}

}  // namespace minifem