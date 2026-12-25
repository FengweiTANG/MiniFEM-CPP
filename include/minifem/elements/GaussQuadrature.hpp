#pragma once                                     // 防止头文件重复包含

#include <array>                                 // 固定长度数组：数据直接存在栈/静态区，零堆分配

#include "minifem/core/Types.hpp"                // 引入 Real (double)

namespace minifem {

// 轻量结构体（struct 默认成员全部 public，适合只打包数据的纯数据结构）
struct GaussPoint2D {
  Real xi;                                       // 参考单元局部坐标 ξ ∈ [-1, 1]
  Real eta;                                      // 参考单元局部坐标 η ∈ [-1, 1]
  Real weight;                                   // 2D 高斯积分权重 w = w_ξ * w_η
};

class GaussQuadrature {
 public:
  // constexpr：告诉编译器“这个函数的结果在编译阶段就能直接算成常量写死”
  // 2x2 高斯积分（4 个点）：可精确积分双三次多项式（最高到 ξ^3, η^3），是 Q4 单元标配
  [[nodiscard]] static constexpr std::array<GaussPoint2D, 4> Quad2x2() noexcept {
    // 1 / sqrt(3) 的 64 位 double 满精度常量（不用 std::sqrt 是为了兼容 Clang C++20 constexpr）
    constexpr Real p = 0.57735026918962576451;
    // 返回包含 4 个 GaussPoint2D 的静态定长数组，每个点权重均为 1.0 * 1.0 = 1.0
    return {{
        {-p, -p, 1.0},                           // 左下积分点
        {p, -p, 1.0},                            // 右下积分点
        {p, p, 1.0},                             // 右上积分点
        {-p, p, 1.0},                            // 左上积分点
    }};
  }

  // 3x3 高斯积分（9 个点）：预留给后续非线性问题/高阶项更精确的数值积分
  [[nodiscard]] static constexpr std::array<GaussPoint2D, 9> Quad3x3() noexcept {
    constexpr Real p = 0.77459666924148337704;   // sqrt(3/5) 的满精度常量
    constexpr Real w1 = 5.0 / 9.0;               // 两侧 1D 权重 5/9
    constexpr Real w2 = 8.0 / 9.0;               // 中间 1D 权重 8/9
    return {{
        {-p, -p, w1 * w1}, {0.0, -p, w2 * w1}, {p, -p, w1 * w1},
        {-p, 0.0, w1 * w2}, {0.0, 0.0, w2 * w2}, {p, 0.0, w1 * w2},
        {-p, p, w1 * w1}, {0.0, p, w2 * w1}, {p, p, w1 * w1},
    }};
  }
};

}  // namespace minifem