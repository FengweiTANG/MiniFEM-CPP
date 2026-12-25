#include "minifem/physics/LinearDiffusion.hpp"   // 第一行先引对应头文件

#include <stdexcept>                             // 异常类：防止传入 k <= 0
#include <utility>                               // 引入 std::move（高效移动函数对象，避免拷贝）

#include "minifem/elements/GaussQuadrature.hpp"  // 2x2 高斯积分点表
#include "minifem/elements/Quad4Element.hpp"     // Q4 形函数、导数与雅可比计算

namespace minifem {

// ": diffusivity_(diffusivity), source_(std::move(source))" 叫【成员初始化列表】：
// 在进入函数体前直接初始化成员变量，比在花括号里赋值更快（std::move 把外部函数对象直接“搬”进来）
LinearDiffusion::LinearDiffusion(Real diffusivity, SourceFunction source)
    : diffusivity_(diffusivity), source_(std::move(source)) {
  if (diffusivity_ <= 0.0) {                     // 防御检查：扩散系数必须严格为正
    throw std::invalid_argument("Diffusivity k must be strictly positive.");
  }
}

ScalarElementSystem LinearDiffusion::ComputeElement(const std::array<Vec2, 4>& coords) const {
  ScalarElementSystem sys;
  sys.Ke.setZero();                              // 必须先清零！Eigen 栈矩阵默认包含内存垃圾值
  sys.fe.setZero();

  // 遍历 2x2 共 4 个高斯积分点（编译期常量数组，零内存分配）
  for (const auto& gp : GaussQuadrature::Quad2x2()) {
    // 1. 算当前高斯点的形函数 N、物理导数 dN_dx (2x4) 和雅可比行列式 detJ
    const Quad4EvalData eval = Quad4Element::Evaluate(gp.xi, gp.eta, coords);

    // 2. 物理微元面积权重：dΩ = w_q * det(J)
    const Real dV = gp.weight * eval.detJ;

    // 3. 累加单元刚度矩阵：Ke += k * (dN_dx^T * dN_dx) * dV
    //    维度校验：(4x2) 乘 (2x4) = (4x4)，自动天然对称！
    sys.Ke += (diffusivity_ * dV) * (eval.dN_dx.transpose() * eval.dN_dx);

    // 4. 用等参插值算出当前高斯点的物理坐标 (x_q, y_q) = ∑ N_i * (x_i, y_i)，用来求源项 f(x_q, y_q)
    Real x_q = 0.0;
    Real y_q = 0.0;
    for (int i = 0; i < 4; ++i) {
      const Vec2& p = coords[static_cast<std::size_t>(i)];
      x_q += eval.N(i) * p.x();
      y_q += eval.N(i) * p.y();
    }

    // 5. 累加单元载荷向量：fe += N * f(x_q, y_q) * dV
    const Real f_val = source_(x_q, y_q);
    sys.fe += (f_val * dV) * eval.N;
  }

  return sys;                                    // NRVO 零拷贝返回
}

}  // namespace minifem