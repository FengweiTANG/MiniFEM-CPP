#include "minifem/physics/NonlinearDiffusion.hpp"  // 第一行先引对应头文件

#include <stdexcept>                               // 参数校验抛异常
#include <utility>                                 // std::move

#include "minifem/elements/GaussQuadrature.hpp"    // 启用第 2 步预留的 3x3 (9点) 高斯积分
#include "minifem/elements/Quad4Element.hpp"       // Q4 形函数与物理导数

namespace minifem {

NonlinearDiffusion::NonlinearDiffusion(Real k0, Real alpha, SourceFunction source)
    : k0_(k0), alpha_(alpha), source_(std::move(source)) {
  if (k0_ <= 0.0) {
    throw std::invalid_argument("Base diffusivity k0 must be strictly positive.");
  }
  if (alpha_ < 0.0) {
    throw std::invalid_argument("Nonlinearity parameter alpha must be non-negative.");
  }
}

NonlinearElementSystem NonlinearDiffusion::ComputeElementTangentAndResidual(
    const std::array<Vec2, 4>& coords, const Eigen::Vector4d& u_elem) const {
  NonlinearElementSystem sys;
  sys.Kt.setZero();                              // 必须清零！Eigen 栈矩阵不自动初始化
  sys.Re.setZero();

  // 【启用 9 点高斯积分 Quad3x3】非线性被积函数多项式阶数升高，3x3 保证积分精确与牛顿二次收敛
  for (const auto& gp : GaussQuadrature::Quad3x3()) {
    const Quad4EvalData eval = Quad4Element::Evaluate(gp.xi, gp.eta, coords);
    const Real dV = gp.weight * eval.detJ;

    // 1. 插值算出当前高斯点处的标量值 u_q 和梯度向量 grad_u (2x1)
    const Real u_q = eval.N.dot(u_elem);         // .dot() 是向量点积：u_q = ∑ N_i * u_i
    const Vec2 grad_u = eval.dN_dx * u_elem;     // (2x4) 乘 (4x1) = (2x1) 物理梯度 ∇u

    // 2. 计算非线性本构系数 k(u_q) 及其导数 dk/du
    const Real k = k0_ * (1.0 + alpha_ * u_q * u_q);
    const Real dk_du = 2.0 * k0_ * alpha_ * u_q;

    // 3. 计算高斯点物理坐标 (x_q, y_q)，求源项 f(x_q, y_q)
    Real x_q = 0.0;
    Real y_q = 0.0;
    for (int i = 0; i < 4; ++i) {
      const Vec2& p = coords[static_cast<std::size_t>(i)];
      x_q += eval.N(i) * p.x();
      y_q += eval.N(i) * p.y();
    }
    const Real f_val = source_(x_q, y_q);

    // 4. 累加局部残差向量 Re = ∫ (k * dN_dx^T * grad_u - f * N) dΩ
    //    先算好公共的 (4x1) 向量 dN_dx^T * grad_u，后面残差和切线矩阵都能复用！
    const Eigen::Vector4d B_grad_u = eval.dN_dx.transpose() * grad_u;
    sys.Re += dV * (k * B_grad_u - f_val * eval.N);

    // 5. 累加局部一致切线刚度矩阵 Kt = ∂Re / ∂ue：
    //    第 1 项：标准对称刚度项 k * dN_dx^T * dN_dx
    //    第 2 项：非对称非线性切线项 dk/du * (dN_dx^T * grad_u) * N^T  [(4x1)*(1x4) = 4x4 外积]
    sys.Kt += dV * (k * (eval.dN_dx.transpose() * eval.dN_dx) +
                    dk_du * (B_grad_u * eval.N.transpose()));
  }

  return sys;
}

}  // namespace minifem