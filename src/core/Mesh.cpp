#include "minifem/core/Mesh.hpp"     // 第一行永远先引自己对应的 .hpp，让编译器知道类的声明

#include <stdexcept>                 // 标准库：异常类（invalid_argument / out_of_range）
#include <string>                    // 标准库：字符串拼接支持

namespace minifem {                  // 必须和头文件处于同一个命名空间

// 第一个 Mesh 是返回类型；Mesh::CreateRectangle 里的 "::" 表示“实现 Mesh 类里的这个函数”
// （注意 .cpp 里不再重复写 static 和 [[nodiscard]]）
Mesh Mesh::CreateRectangle(Real lx, Real ly, Index nx, Index ny) {
  // === 1. 输入防御检查 ===
  if (lx <= 0.0 || ly <= 0.0) {      // "||" 是逻辑“或”；长或宽 <= 0 直接拒绝
    throw std::invalid_argument("Mesh dimensions lx and ly must be strictly positive.");
  }
  if (nx == 0 || ny == 0) {          // 单元数为 0 会导致后面除以 0 崩溃，提前拦截
    throw std::invalid_argument("Mesh subdivisions nx and ny must be at least 1.");
  }

  Mesh mesh;                         // 在栈上建一个空 Mesh 对象，准备往里填数据
  const Index num_nodes_x = nx + 1;  // x 方向节点数（const 表示算完就锁死，防后面误改）
  const Index num_nodes_y = ny + 1;  // y 方向节点数

  // === 2. 预分配连续内存 + 提前绑定边界引用 ===
  mesh.nodes_.reserve(num_nodes_x * num_nodes_y);  // 一次性向内存要够位置，避免循环里反复扩容拷贝
  mesh.elements_.reserve(nx * ny);                 // 同理，提前给单元数组留够 nx*ny 个位置

  // mesh.boundary_sets_["left"] 在哈希表里创建并返回键为 "left" 的空 vector
  // "auto&" 自动推导类型为 std::vector<Index>&，【"&" 绝对不能漏】：
  // 有 "&" 才是绑定表里的原数组；漏了 "&" 就会拷贝出副本，后面塞的数据写不进 mesh 里！
  auto& left = mesh.boundary_sets_["left"];
  auto& right = mesh.boundary_sets_["right"];
  auto& bottom = mesh.boundary_sets_["bottom"];
  auto& top = mesh.boundary_sets_["top"];

  left.reserve(num_nodes_y);         // 提前给 4 条边的数组预留精确长度
  right.reserve(num_nodes_y);
  bottom.reserve(num_nodes_x);
  top.reserve(num_nodes_x);

  // === 3. 双层循环生成节点坐标 + 标记边界 ===
  // static_cast<Real>(nx): 现代 C++ 安全强转，把整数 nx 转成 double 再算步长
  const Real dx = lx / static_cast<Real>(nx);
  const Real dy = ly / static_cast<Real>(ny);

  for (Index j = 0; j < num_nodes_y; ++j) {        // 外层循环：逐行遍历 y（++j 是前置自增）
    const Real y = static_cast<Real>(j) * dy;      // 算出当前行的 y 坐标
    for (Index i = 0; i < num_nodes_x; ++i) {      // 内层循环：从左到右遍历该行每一列 x
      const Real x = static_cast<Real>(i) * dx;    // 算出当前节点的 x 坐标
      const Index node_id = j * num_nodes_x + i;   // 二维 (i, j) 映射成一维全局节点号 0,1,2...

      mesh.nodes_.emplace_back(x, y);              // 直接在预留内存里原地构造 Vec2(x, y)，比 push_back 少一次临时对象

      // 必须用 4 个独立 if（绝不能用 else if），保证 4 个角点同时被归入相邻的两条边
      if (i == 0) left.push_back(node_id);         // 最左列 -> 塞进 left 边界
      if (i == nx) right.push_back(node_id);       // 最右列 -> 塞进 right 边界
      if (j == 0) bottom.push_back(node_id);       // 最底行 -> 塞进 bottom 边界
      if (j == ny) top.push_back(node_id);         // 最顶行 -> 塞进 top 边界
    }
  }

  // === 4. 双层循环生成 Q4 单元连接表（逆时针 CCW，保证雅可比 detJ > 0） ===
  for (Index j = 0; j < ny; ++j) {                 // 遍历每一行单元
    for (Index i = 0; i < nx; ++i) {               // 遍历每一列单元
      const Index n0 = j * num_nodes_x + i;        // 左下角节点号
      const Index n1 = n0 + 1;                     // 右下角（往右挪 1 格）
      const Index n2 = n1 + num_nodes_x;           // 右上角（从右下往上挪一整行）
      const Index n3 = n0 + num_nodes_x;           // 左上角（从左下往上挪一整行）
      mesh.elements_.push_back({n0, n1, n2, n3});  // 花括号自动构造 std::array<Index, 4> 存入单元表
    }
  }

  return mesh;                       // 返回造好的网格（编译器自动做 NRVO 优化，不会发生深拷贝）
}

// 必须和头文件一字不差（尤其是末尾的 const，漏掉会编译报错）
const std::vector<Index>& Mesh::boundary_nodes(const std::string& name) const {
  // 用 .find() 只读查找，返回一个指向记录的“迭代器 it”
  // （在 const 函数里不能用 []，因为 [] 找不到时会偷偷插空数据，破坏 const 只读承诺）
  const auto it = boundary_sets_.find(name);

  if (it == boundary_sets_.end()) {  // .end() 是表尾“没找到”的哨兵位置
    throw std::out_of_range("Unknown boundary set: " + name);  // 找不到边界名直接抛错
  }

  // 哈希表每条记录是 (key, value) 对：it->first 是名字，it->second 是节点数组
  // "->" 是通过迭代器访问其内部成员的箭头运算符；直接按常量引用返回（零拷贝）
  return it->second;
}

}  // namespace minifem              // 关闭命名空间