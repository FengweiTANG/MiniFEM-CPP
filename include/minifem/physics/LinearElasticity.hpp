#pragma once                                     // 防止头文件重复包含

#include <Eigen/Dense>                           // 固定尺寸矩阵：Matrix<Real, 8, 8>, Matrix3d 等
#include <array>                                 // 单单元 4 个角点坐标

#include "minifem/core/Types.hpp"                // Real, Vec2

namespace minifem {

// enum class（强类型枚举，现代 C++ 规范）：比传统 C enum 更安全，不会发生隐式整数混用
enum class ElasticityMode {
  PlaneStress,                                   // 平面应力（薄板、悬臂梁对标算例标配）
  PlaneStrain,                                   // 平面应变（岩土、挡土墙、隧道标配）
};

// 打包单个 Q4 弹性单元的 8x8 局部刚度矩阵 Ke 和 8x1 局部体力载荷向量 fe
struct ElasticityElementSystem {
  Eigen::Matrix<Real, 8, 8> Ke;                  // 8x8 单元刚度矩阵（存在栈上，零堆分配）
  Eigen::Matrix<Real, 8, 1> fe;                  // 8x1 单元体力载荷向量 [fx0, fy0, ..., fx3, fy3]^T
};

class LinearElasticity {
 public:
  // 构造函数：杨氏模量 E > 0，泊松比 0 <= nu < 0.5，模式（默认平面应力），体力密度（默认无重力）
  LinearElasticity(Real youngs_modulus, Real poissons_ratio,
                   ElasticityMode mode = ElasticityMode::PlaneStress,
                   Vec2 body_force = Vec2(0.0, 0.0));

  // 计算单个 Q4 单元的 8x8 刚度矩阵 Ke 和 8x1 载荷向量 fe
  [[nodiscard]] ElasticityElementSystem ComputeElement(const std::array<Vec2, 4>& coords) const;

  // 后处理：在单元中心 (ξ=0, η=0)（Q4 单元经典超收敛应力点）计算该单元的 von Mises 等效应力
  [[nodiscard]] Real ComputeCenterVonMises(const std::array<Vec2, 4>& coords,
                                           const Eigen::Matrix<Real, 8, 1>& u_elem) const;

  // 只读获取 3x3 弹性本构矩阵 D（供测试验证用）
  [[nodiscard]] const Eigen::Matrix3d& constitutive_matrix() const noexcept { return D_; }

 private:
  Real E_;                                       // 杨氏模量
  Real nu_;                                      // 泊松比
  ElasticityMode mode_;                          // 平面应力或平面应变模式
  Vec2 body_force_;                              // 体力密度向量 [bx, by]（如重力 ρg）
  Eigen::Matrix3d D_;                            // 3x3 弹性本构矩阵 D（构造时一次性算好缓存）
};

}  // namespace minifem