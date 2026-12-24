#pragma once                         // 防止同一个头文件被重复引入导致“重定义”报错

#include <array>                     // 标准库：定长数组 std::array（每个单元固定存 4 个节点号）
#include <string>                    // 标准库：字符串 std::string（边界名，如 "left"）
#include <unordered_map>             // 标准库：哈希表/字典（实现 "边界名" -> 节点号数组 的映射）
#include <vector>                    // 标准库：动态连续数组 std::vector

#include "minifem/core/Types.hpp"    // 引入我们自己定义的别名：Real=double, Index=size_t, Vec2=Eigen::Vector2d

namespace minifem {                  // 打开命名空间 minifem，防止和别的库里同名的 Mesh 撞名

class Mesh {                         // 定义一个名为 Mesh 的类
 public:                             // 【公开区】外部任何文件都可以调用以下函数

  // [[nodiscard]]: 提醒调用者必须接收返回值，不能白算扔掉
  // static:        静态函数，不用先建空对象，直接用 Mesh::CreateRectangle(...) 调用
  // 末尾分号 ";":  这里只写“声明”，具体代码写在 Mesh.cpp 里
  [[nodiscard]] static Mesh CreateRectangle(Real lx, Real ly, Index nx, Index ny);

  // const:    承诺这个函数“只读不改”对象内部数据
  // noexcept: 承诺这个函数“绝不抛异常”，利于编译器优化
  // { ... }:  代码只有一行，直接写在头文件里返回节点数 / 单元数
  [[nodiscard]] Index num_nodes() const noexcept { return nodes_.size(); }
  [[nodiscard]] Index num_elements() const noexcept { return elements_.size(); }

  // 返回类型 "const std::vector<Vec2>&"：
  //   "&"（引用）    = 直接给原件，绝不深拷贝几万个节点（零拷贝）
  //   前面的 "const" = 外部只能看、不能篡改原件
  [[nodiscard]] const std::vector<Vec2>& nodes() const noexcept { return nodes_; }

  // 同上：零拷贝、只读返回所有单元的连接表
  [[nodiscard]] const std::vector<std::array<Index, 4>>& elements() const noexcept {
    return elements_;
  }

  // 参数 "const std::string& name": 按只读引用接收边界名（传参零拷贝）
  // 注意没写 noexcept：因为找不到边界名时会主动抛出异常
  [[nodiscard]] const std::vector<Index>& boundary_nodes(const std::string& name) const;

 private:                            // 【私有区】锁在类内部，只有 Mesh 自己的函数能改，防外部误操作
  std::vector<Vec2> nodes_;                                      // 所有节点的 (x, y) 坐标（末尾 "_" 表示成员变量）
  std::vector<std::array<Index, 4>> elements_;                   // 所有 Q4 单元，每单元 4 个节点号，内存中严格连续
  std::unordered_map<std::string, std::vector<Index>> boundary_sets_;  // 哈希表：边界名 -> 边界节点编号列表
};                                   // C++ 语法规定：类定义结尾的大括号后【必须加分号】

}  // namespace minifem              // 关闭命名空间