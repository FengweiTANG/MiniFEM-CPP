#include <gtest/gtest.h>                    // 引入 GoogleTest 单元测试框架

#include <array>                            // 用于比对 Q4 单元的 4 个节点号
#include <stdexcept>                        // 用于验证非法输入是否按预期抛出标准异常
#include <vector>                           // 用于比对边界节点列表

#include "minifem/core/Mesh.hpp"            // 引入我们要测试的 Mesh 类

namespace minifem {                         // 放进同命名空间，省去每次写 minifem::
namespace {                                 // 匿名命名空间：限制内部内容仅在本测试文件可见

// TEST(测试组名, 具体测试用例名)：注册一个独立测试，ctest 会自动发现并运行它
TEST(MeshTest, CreateRectangleTopologyAndCoordinates) {
  // 造一个长 2.0、宽 3.0，x 切 2 格、y 切 3 格的矩形网格
  // 预期：x 有 3 列、y 有 4 行 -> 共 12 个节点，6 个单元
  const Mesh mesh = Mesh::CreateRectangle(2.0, 3.0, 2, 3);

  // EXPECT_EQ(实际值, 预期值)：断言两者相等（末尾加 U 表示无符号整数，匹配 Index 类型防编译警告）
  EXPECT_EQ(mesh.num_nodes(), 12U);
  EXPECT_EQ(mesh.num_elements(), 6U);

  // EXPECT_DOUBLE_EQ：专门比对 double 浮点数（自动容忍极小浮点舍入误差）
  // 检查左下角 0 号点是否为 (0, 0)，右上角 11 号点是否为 (2, 3)
  EXPECT_DOUBLE_EQ(mesh.nodes()[0].x(), 0.0);
  EXPECT_DOUBLE_EQ(mesh.nodes()[0].y(), 0.0);
  EXPECT_DOUBLE_EQ(mesh.nodes()[11].x(), 2.0);
  EXPECT_DOUBLE_EQ(mesh.nodes()[11].y(), 3.0);

  // 检查第 0 号单元（左下第一格）的逆时针 4 个角点编号：
  // 第 0 行节点是 0,1,2；第 1 行节点是 3,4,5 -> 逆时针应为 {0, 1, 4, 3}
  const std::array<Index, 4> expected_elem0 = {0, 1, 4, 3};
  EXPECT_EQ(mesh.elements()[0], expected_elem0);
}

TEST(MeshTest, BoundarySetsContainExpectedNodesAndCorners) {
  const Mesh mesh = Mesh::CreateRectangle(2.0, 3.0, 2, 3);

  // 用 const auto& 零拷贝拿到四条边界的节点号数组
  const auto& left = mesh.boundary_nodes("left");
  const auto& right = mesh.boundary_nodes("right");
  const auto& bottom = mesh.boundary_nodes("bottom");
  const auto& top = mesh.boundary_nodes("top");

  // 左右边各应有 ny+1 = 4 个节点；上下边各应有 nx+1 = 3 个节点
  EXPECT_EQ(left.size(), 4U);
  EXPECT_EQ(right.size(), 4U);
  EXPECT_EQ(bottom.size(), 3U);
  EXPECT_EQ(top.size(), 3U);

  // 精确核对每条边上的节点号（同时验证角点 0,2,9,11 都归属了两条相邻边）
  EXPECT_EQ(left, (std::vector<Index>{0, 3, 6, 9}));
  EXPECT_EQ(right, (std::vector<Index>{2, 5, 8, 11}));
  EXPECT_EQ(bottom, (std::vector<Index>{0, 1, 2}));
  EXPECT_EQ(top, (std::vector<Index>{9, 10, 11}));

  // EXPECT_THROW(语句, 异常类型)：断言查不存在的边界名时，必须抛出 std::out_of_range
  // static_cast<void>(...) 显式丢弃 [[nodiscard]] 返回值，消除编译警告
  EXPECT_THROW(static_cast<void>(mesh.boundary_nodes("front")), std::out_of_range);
}

TEST(MeshTest, InvalidArgumentsThrow) {
  // 断言长 <= 0、宽 <= 0 或网格数为 0 时，必须抛出 std::invalid_argument 拦住非法输入
  EXPECT_THROW(static_cast<void>(Mesh::CreateRectangle(0.0, 1.0, 2, 2)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(Mesh::CreateRectangle(1.0, -2.0, 2, 2)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(Mesh::CreateRectangle(1.0, 1.0, 0, 2)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(Mesh::CreateRectangle(1.0, 1.0, 2, 0)), std::invalid_argument);
}

}  // namespace
}  // namespace minifem