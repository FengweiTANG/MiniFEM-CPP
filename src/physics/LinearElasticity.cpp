#include "minifem/physics/LinearElasticity.hpp"  // 第一行先引对应头文件

#include <cmath>                                 // std::sqrt 算 von Mises 应力
#include <stdexcept>                             // 校验 E, nu 合法性

#include "minifem/elements/GaussQuadrature.hpp"  // 2x2 高斯积分
#include "minifem/elements/Quad4Element.hpp"     // Q4 形函数与物理导数

namespace minifem {

namespace {
// 本文件内部辅助函数：给定 Q4 单元的物理导数 dN_dx (2x4)，组装 3x8 Voigt 应变-位移矩阵 B
// 满足关系：ε = [ε_xx, ε_yy, γ_xy]^T = B * [ux0, uy0, ux1, uy1, ux2, uy2, ux3, uy3]^T
Eigen::Matrix<Real, 3, 8> BuildBMatrix(const Eigen::Matrix<Real, 2, 4>& dN_dx) {
  Eigen::Matrix<Real, 3, 8> B = Eigen::Matrix<Real, 3, 8>::Zero();
  for (int a = 0; a < 4; ++a) {
    const Real dNx = dN_dx(0, a);                // ∂Na / ∂x
    const Real dNy = dN_dx(1, a);                // ∂Na / ∂y
    B(0, 2 * a)     = dNx;                       // ε_xx = ∂ux / ∂x
    B(1, 2 * a + 1) = dNy;                       // ε_yy = ∂uy / ∂y
    B(2, 2 * a)     = dNy;                       // γ_xy = ∂ux / ∂y + ∂uy / ∂x
    B(2, 2 * a + 1) = dNx;
  }
  return B;
}
}  // namespace

LinearElasticity::LinearElasticity(Real youngs_modulus, Real poissons_ratio, ElasticityMode mode,
                                   Vec2 body_force)
    : E_(youngs_modulus), nu_(poissons_ratio), mode_(mode), body_force_(body_force) {
  if (E_ <= 0.0) {
    throw std::invalid_argument("Young's modulus E must be strictly positive.");
  }
  if (nu_ < 0.0 || nu_ >= 0.5) {                 // nu = 0.5 时平面应变不可压缩，分母 (1 - 2nu) 为 0
    throw std::invalid_argument("Poisson's ratio nu must be in [0.0, 0.5).");
  }

  // 根据模式一次性构造 3x3 弹性本构矩阵 D
  D_.setZero();
  if (mode_ == ElasticityMode::PlaneStress) {
    const Real coeff = E_ / (1.0 - nu_ * nu_);
    D_(0, 0) = coeff;
    D_(0, 1) = coeff * nu_;
    D_(1, 0) = coeff * nu_;
    D_(1, 1) = coeff;
    D_(2, 2) = coeff * 0.5 * (1.0 - nu_);        // 对应工程剪应变 γ_xy = 2*ε_xy
  } else {                                       // PlaneStrain 平面应变
    const Real coeff = E_ / ((1.0 + nu_) * (1.0 - 2.0 * nu_));
    D_(0, 0) = coeff * (1.0 - nu_);
    D_(0, 1) = coeff * nu_;
    D_(1, 0) = coeff * nu_;
    D_(1, 1) = coeff * (1.0 - nu_);
    D_(2, 2) = coeff * 0.5 * (1.0 - 2.0 * nu_);
  }
}

ElasticityElementSystem LinearElasticity::ComputeElement(const std::array<Vec2, 4>& coords) const {
  ElasticityElementSystem sys;
  sys.Ke.setZero();
  sys.fe.setZero();

  for (const auto& gp : GaussQuadrature::Quad2x2()) {
    const Quad4EvalData eval = Quad4Element::Evaluate(gp.xi, gp.eta, coords);
    const Real dV = gp.weight * eval.detJ;       // 单位厚度 h = 1.0

    // 1. 组装 3x8 应变矩阵 B，并累加 8x8 刚度矩阵：Ke += (B^T * D * B) * dV
    const Eigen::Matrix<Real, 3, 8> B = BuildBMatrix(eval.dN_dx);
    sys.Ke += dV * (B.transpose() * D_ * B);

    // 2. 累加体力载荷：节点 a 的 x 分量加 N_a * bx，y 分量加 N_a * by
    for (int a = 0; a < 4; ++a) {
      sys.fe(2 * a)     += dV * eval.N(a) * body_force_.x();
      sys.fe(2 * a + 1) += dV * eval.N(a) * body_force_.y();
    }
  }

  return sys;
}

Real LinearElasticity::ComputeCenterVonMises(const std::array<Vec2, 4>& coords,
                                             const Eigen::Matrix<Real, 8, 1>& u_elem) const {
  // 在参考单元中心 (0, 0) 处计算应变 ε = B * u_elem 和应力 σ = D * ε = [σ_xx, σ_yy, τ_xy]^T
  const Quad4EvalData eval = Quad4Element::Evaluate(0.0, 0.0, coords);
  const Eigen::Matrix<Real, 3, 8> B = BuildBMatrix(eval.dN_dx);
  const Eigen::Vector3d sigma = D_ * (B * u_elem);

  const Real sxx = sigma(0);
  const Real syy = sigma(1);
  const Real txy = sigma(2);
  // 平面应力 σ_zz = 0；平面应变 σ_zz = ν * (σ_xx + σ_yy)
  const Real szz = (mode_ == ElasticityMode::PlaneStrain) ? (nu_ * (sxx + syy)) : 0.0;

  // 标准 3D von Mises 等效应力公式（同时统一适用于平面应力与平面应变！）
  const Real d1 = sxx - syy;
  const Real d2 = syy - szz;
  const Real d3 = szz - sxx;
  return std::sqrt(0.5 * (d1 * d1 + d2 * d2 + d3 * d3) + 3.0 * txy * txy);
}

}  // namespace minifem