#include <gtest/gtest.h>                          // 引入 GoogleTest 测试框架

#include <array>                                  // 用于构造 4 个角点坐标
#include <stdexcept>                              // 用于验证畸变/翻转单元抛 std::runtime_error

#include "minifem/elements/GaussQuadrature.hpp"   // 引入我们刚写的 2x2 和 3x3 高斯积分表
#include "minifem/elements/Quad4Element.hpp"      // 引入我们刚写的 Q4 等参单元

namespace minifem {
namespace {

// 测试 1：验证 2x2 和 3x3 高斯积分表数值完全精确
TEST(ElementTest, GaussQuadratureExactness) {
  // 检验 2x2 高斯积分：在 [-1,1]^2 上积分 f(ξ,η) = 1 + 2ξ^2η^2 + 3ξ^3 - 4η
  // 解析解：∫∫ 1 = 4，∫∫ 2ξ^2η^2 = 2*(2/3)*(2/3) = 8/9，奇函数项积分为 0 -> 精确值 = 44/9
  Real integral_2x2 = 0.0;
  for (const auto& gp : GaussQuadrature::Quad2x2()) {
    const Real xi = gp.xi;
    const Real eta = gp.eta;
    const Real f = 1.0 + 2.0 * xi * xi * eta * eta + 3.0 * xi * xi * xi - 4.0 * eta;
    integral_2x2 += gp.weight * f;                // 累加 权重 * 函数值
  }
  EXPECT_NEAR(integral_2x2, 44.0 / 9.0, 1e-12);   // 误差必须小于 1e-12

  // 检验 3x3 高斯积分：积分 g(ξ,η) = ξ^4 * η^4（4次多项式，2x2 算不准，3x3 必须精确）
  // 解析解：(2/5) * (2/5) = 4/25 = 0.16
  Real integral_3x3 = 0.0;
  for (const auto& gp : GaussQuadrature::Quad3x3()) {
    const Real xi2 = gp.xi * gp.xi;
    const Real eta2 = gp.eta * gp.eta;
    integral_3x3 += gp.weight * (xi2 * xi2) * (eta2 * eta2);
  }
  EXPECT_NEAR(integral_3x3, 0.16, 1e-12);
}

// 测试 2：在歪斜四边形上验证“形函数归一性（∑Ni=1）”和“角点插值性（Ni(ξj,ηj)=δij）”
TEST(ElementTest, PartitionOfUnityAndKroneckerDelta) {
  // 故意构造一个不规则歪斜凸四边形（逆时针），绝不用矩形敷衍（矩形会掩盖矩阵转置 Bug！）
  const std::array<Vec2, 4> distorted_quad = {
      Vec2(0.0, 0.0), Vec2(2.0, 0.5), Vec2(1.5, 2.5), Vec2(0.2, 1.8)};

  // 1) 在任意内部点 (0.3, -0.4) 处，4 个形函数之和必须严格等于 1.0
  const Quad4EvalData eval = Quad4Element::Evaluate(0.3, -0.4, distorted_quad);
  EXPECT_NEAR(eval.N.sum(), 1.0, 1e-12);

  // 2) 在 4 个参考角点处，自己节点形函数必须为 1，其余 3 个节点形函数必须为 0
  const std::array<Vec2, 4> ref_corners = {
      Vec2(-1.0, -1.0), Vec2(1.0, -1.0), Vec2(1.0, 1.0), Vec2(-1.0, 1.0)};
  for (int j = 0; j < 4; ++j) {
    const auto corner_eval = Quad4Element::Evaluate(
        ref_corners[static_cast<std::size_t>(j)].x(),
        ref_corners[static_cast<std::size_t>(j)].y(), distorted_quad);
    for (int i = 0; i < 4; ++i) {
      const Real expected = (i == j) ? 1.0 : 0.0; // 三目运算符：同点为 1，异点为 0
      EXPECT_NEAR(corner_eval.N(i), expected, 1e-12);
    }
  }
}

// 测试 3（最硬核）：在歪斜四边形上验证“精确复现线性场梯度”和“精确积分面积”
// 只要这关通过，就证明你的雅可比矩阵 J 和 J^{-1} 绝对没有转置或符号错误！
TEST(ElementTest, DistortedQuadExactLinearGradientAndArea) {
  const std::array<Vec2, 4> quad = {
      Vec2(0.0, 0.0), Vec2(2.0, 0.5), Vec2(1.5, 2.5), Vec2(0.2, 1.8)};

  // 构造解析线性场 u(x, y) = 2 + 3x - 5y，它的精确物理梯度处处恒为 [∂u/∂x, ∂u/∂y]^T = [3, -5]^T
  Eigen::Vector4d u_nodes;
  for (int i = 0; i < 4; ++i) {
    const Vec2& p = quad[static_cast<std::size_t>(i)];
    u_nodes(i) = 2.0 + 3.0 * p.x() - 5.0 * p.y();
  }

  Real area = 0.0;
  for (const auto& gp : GaussQuadrature::Quad2x2()) {
    const Quad4EvalData eval = Quad4Element::Evaluate(gp.xi, gp.eta, quad);

    // 验证导数完备性：∑(∂Ni/∂x) = 0 且 ∑(∂Ni/∂y) = 0（对应常数场梯度必为 0）
    EXPECT_NEAR(eval.dN_dx.row(0).sum(), 0.0, 1e-12);
    EXPECT_NEAR(eval.dN_dx.row(1).sum(), 0.0, 1e-12);

    // 验证物理梯度插值：grad_u = dN_dx (2x4) * u_nodes (4x1) 必须严格等于 [3.0, -5.0]
    const Vec2 grad_u = eval.dN_dx * u_nodes;
    EXPECT_NEAR(grad_u.x(), 3.0, 1e-12);
    EXPECT_NEAR(grad_u.y(), -5.0, 1e-12);

    // 累加单元面积：Area = ∫∫ 1 dxdy = ∑ w_q * detJ_q
    area += gp.weight * eval.detJ;
  }

  // 用鞋带公式手算该歪斜四边形的精确面积 = 0.5 * (4.25 + 2.20) = 3.225
  EXPECT_NEAR(area, 3.225, 1e-12);
}

// 测试 4：验证防御性检查——把节点改成顺时针（翻转单元）时必须立刻抛异常
TEST(ElementTest, InvertedClockwiseQuadThrows) {
  const std::array<Vec2, 4> clockwise_quad = {
      Vec2(0.0, 0.0), Vec2(0.2, 1.8), Vec2(1.5, 2.5), Vec2(2.0, 0.5)};

  EXPECT_THROW(static_cast<void>(Quad4Element::Evaluate(0.0, 0.0, clockwise_quad)),
               std::runtime_error);
}

}  // namespace
}  // namespace minifem