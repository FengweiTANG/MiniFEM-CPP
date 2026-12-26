#include "minifem/solver/Assembler.hpp"          // 第一行先引对应头文件

#include <cstdint>                               // 提供 std::uint8_t（比 std::vector<bool> 更快更安全）
#include <stdexcept>                             // 边界节点编号越界时抛异常

namespace minifem {

GlobalLinearSystem Assembler::AssembleScalar(const Mesh& mesh, const LinearDiffusion& physics) {
  const Index num_nodes = mesh.num_nodes();
  const Index num_elems = mesh.num_elements();
  const auto n = static_cast<Eigen::Index>(num_nodes);

  GlobalLinearSystem sys;
  sys.K.resize(n, n);                            // 设定全局稀疏矩阵维度 N x N
  sys.f = Eigen::VectorXd::Zero(n);              // 初始化全 0 右端载荷向量

  // 【CAE 面试必考点】为什么先塞进 triplets 再一次性 setFromTriplets？
  // 因为压缩稀疏矩阵（CSC/CSR）内存是紧挨着排的，如果循环里直接 K.coeffRef(I,J) += val，
  // 每次插入新非零元都要挪动后面几万个数字（O(N^2) 灾难）；
  // 先用 vector 攒齐所有 (行, 列, 值) 三元组，最后 Eigen 一次性排序合并成稀疏格式，快 100 倍！
  std::vector<Triplet> triplets;
  triplets.reserve(num_elems * 16U);             // 每个 Q4 单元有 4x4=16 个数，提前一次性预分配内存

  const auto& nodes = mesh.nodes();
  for (const auto& elem : mesh.elements()) {     // 遍历网格中每一个 Q4 单元
    // 1. 取出该单元 4 个角点的物理坐标
    const std::array<Vec2, 4> coords = {
        nodes[elem[0]], nodes[elem[1]], nodes[elem[2]], nodes[elem[3]]};

    // 2. 调用物理模块算该单元的局部 4x4 刚度矩阵 Ke 和 4x1 载荷 fe
    const ScalarElementSystem local = physics.ComputeElement(coords);

    // 3. 按单元节点编号映射到全局自由度 (I, J)，装入 triplets 和全局 f
    for (int a = 0; a < 4; ++a) {
      const Index global_i = elem[static_cast<std::size_t>(a)];
      sys.f(static_cast<Eigen::Index>(global_i)) += local.fe(a);

      for (int b = 0; b < 4; ++b) {
        const Index global_j = elem[static_cast<std::size_t>(b)];
        // emplace_back 原地构造三元组 (行, 列, 累加值)；重复的 (I, J) Eigen 会自动相加合并！
        triplets.emplace_back(static_cast<int>(global_i), static_cast<int>(global_j),
                              local.Ke(a, b));
      }
    }
  }

  // 4. 一次性压缩构建全局稀疏矩阵 K（自动将共享节点处的重复三元组累加求和）
  sys.K.setFromTriplets(triplets.begin(), triplets.end());
  return sys;
}

void Assembler::ApplyDirichletBC(GlobalLinearSystem& system,
                                 const std::vector<DirichletBC>& bcs) {
  const auto n = static_cast<Index>(system.f.size());

  // 用两个 O(1) 查表数组记录：哪些节点是固定边界点？固定值是多少？
  // （用 uint8_t 代替 vector<bool>，避免 C++ 标准库 vector<bool> 代理引用的坑）
  std::vector<std::uint8_t> is_fixed(n, 0U);
  std::vector<Real> fixed_val(n, 0.0);

  for (const auto& bc : bcs) {
    if (bc.node >= n) {
      throw std::out_of_range("DirichletBC node index out of range.");
    }
    is_fixed[bc.node] = 1U;
    fixed_val[bc.node] = bc.value;
  }

  // 【O(nnz) 原地对称消元】只遍历稀疏矩阵里现有的非零元，零内存重分配！
  // Eigen 默认按列压缩（CSC），外层循环遍历每一列 k，内层 InnerIterator 遍历该列所有非零元素
  for (int k = 0; k < system.K.outerSize(); ++k) {
    for (SparseMat::InnerIterator it(system.K, k); it; ++it) {
      const auto r = static_cast<Index>(it.row());  // 当前非零元的行号
      const auto c = static_cast<Index>(it.col());  // 当前非零元的列号

      if (is_fixed[r] && is_fixed[c]) {
        // 情况 1：行和列都是边界点 -> 对角元置 1.0，非对角元清 0
        it.valueRef() = (r == c) ? 1.0 : 0.0;
      } else if (is_fixed[r]) {
        // 情况 2：该行是边界点，列是内部自由点 -> 整行非对角元清 0（保证方程为 1*u_r = g_r）
        it.valueRef() = 0.0;
      } else if (is_fixed[c]) {
        // 情况 3：行是内部自由点，列是边界点 -> 把已知项 K_rc * u_c 移到方程右端减掉，再清 0 该列！
        system.f(static_cast<Eigen::Index>(r)) -= it.value() * fixed_val[c];
        it.valueRef() = 0.0;
      }
    }
  }

  // 最后把所有边界点对应的右端项 f_i 直接设为固定值 g_i（构成精确方程 1 * u_i = g_i）
  for (Index i = 0; i < n; ++i) {
    if (is_fixed[i]) {
      system.f(static_cast<Eigen::Index>(i)) = fixed_val[i];
    }
  }
}

GlobalLinearSystem Assembler::AssembleElasticity(const Mesh& mesh,
  const LinearElasticity& physics) {
const Index num_nodes = mesh.num_nodes();
const Index num_elems = mesh.num_elements();
const auto total_dofs = static_cast<Eigen::Index>(2U * num_nodes);  // 每节点 2 个自由度

GlobalLinearSystem sys;
sys.K.resize(total_dofs, total_dofs);
sys.f = Eigen::VectorXd::Zero(total_dofs);

std::vector<Triplet> triplets;
triplets.reserve(num_elems * 64U);             // 每个 Q4 弹性单元是 8x8 = 64 个数，预分配内存

const auto& nodes = mesh.nodes();
for (const auto& elem : mesh.elements()) {
const std::array<Vec2, 4> coords = {
nodes[elem[0]], nodes[elem[1]], nodes[elem[2]], nodes[elem[3]]};

const ElasticityElementSystem local = physics.ComputeElement(coords);

// 构造该单元 8 个局部自由度对应的全局自由度编号映射表：[2*n0, 2*n0+1, ..., 2*n3, 2*n3+1]
std::array<Index, 8> dof_map{};
for (std::size_t a = 0; a < 4; ++a) {
dof_map[2 * a]     = 2U * elem[a];         // 节点 a 的 ux 全局自由度
dof_map[2 * a + 1] = 2U * elem[a] + 1U;    // 节点 a 的 uy 全局自由度
}

// 按映射表把 8x8 局部刚度矩阵和 8x1 载荷组装进全局系统
for (int i = 0; i < 8; ++i) {
const Index gi = dof_map[static_cast<std::size_t>(i)];
sys.f(static_cast<Eigen::Index>(gi)) += local.fe(i);
for (int j = 0; j < 8; ++j) {
const Index gj = dof_map[static_cast<std::size_t>(j)];
triplets.emplace_back(static_cast<int>(gi), static_cast<int>(gj), local.Ke(i, j));
}
}
}

sys.K.setFromTriplets(triplets.begin(), triplets.end());
return sys;
}

void Assembler::ApplyEdgeTraction(GlobalLinearSystem& system, const Mesh& mesh,
const std::string& boundary_name, const Vec2& traction) {
const auto& bc_nodes = mesh.boundary_nodes(boundary_name);
if (bc_nodes.size() < 2U) {
throw std::invalid_argument("Boundary set must have at least 2 nodes to apply edge traction.");
}

const auto& nodes = mesh.nodes();
// Mesh::CreateRectangle 保证四条边上的节点严格按空间顺序排列，相邻两点即构成一条单元边界线段
// 均匀面力在长度为 L_edge 的线性边上，精确等效节点载荷为两端点各分担一半：(L_edge / 2) * traction
for (std::size_t i = 0; i + 1 < bc_nodes.size(); ++i) {
const Index nA = bc_nodes[i];
const Index nB = bc_nodes[i + 1];
const Real edge_len = (nodes[nB] - nodes[nA]).norm();  // 计算该边界线段的物理长度
const Vec2 nodal_force = 0.5 * edge_len * traction;

system.f(static_cast<Eigen::Index>(2U * nA))      += nodal_force.x();
system.f(static_cast<Eigen::Index>(2U * nA + 1U)) += nodal_force.y();
system.f(static_cast<Eigen::Index>(2U * nB))      += nodal_force.x();
system.f(static_cast<Eigen::Index>(2U * nB + 1U)) += nodal_force.y();
}
}

}  // namespace minifem

