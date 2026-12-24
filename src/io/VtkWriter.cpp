#include "minifem/io/VtkWriter.hpp"              // 第一行先引自己对应的头文件

#include <fstream>                               // 标准库文件流：std::ofstream 用来往硬盘写文件
#include <iomanip>                               // 控制浮点数输出位数（std::setprecision）
#include <stdexcept>                             // 标准异常：文件打不开时抛 std::runtime_error

namespace minifem {

void VtkWriter::WriteMesh(const std::string& filepath, const Mesh& mesh) {
  // std::ofstream（output file stream）：按路径打开或新建文件准备写入
  std::ofstream out(filepath);
  if (!out.is_open()) {                          // 防御检查：路径无效或无写权限时立刻报错
    throw std::runtime_error("Failed to open VTK output file: " + filepath);
  }

  out << std::setprecision(12);                  // 设置浮点数保留 12 位有效数字，防坐标精度截断

  // === 1. 写入 VTK 标准文件头（ParaView 靠这 4 行识别文件类型） ===
  out << "# vtk DataFile Version 3.0\n";         // VTK 格式版本头（固定写法）
  out << "MiniFEM-CPP 2D Q4 Mesh\n";             // 标题描述（单行任意英文）
  out << "ASCII\n";                              // 明文格式（方便你在 Cursor 里直接点开核对数字）
  out << "DATASET UNSTRUCTURED_GRID\n";          // 非结构化网格（通用性最强，以后换 Gmsh 也通用）

  // === 2. 写入所有节点坐标（VTK 规定必须写 3D 坐标，2D 网格把 z 补 0.0） ===
  out << "POINTS " << mesh.num_nodes() << " double\n";
  // 范围 for 循环（现代 C++ 写法）：const auto& 遍历每个节点，零拷贝且只读
  for (const auto& node : mesh.nodes()) {
    out << node.x() << ' ' << node.y() << " 0.0\n";
  }

  // === 3. 写入所有 Q4 单元连接表 ===
  // VTK 语法：CELLS <单元总数> <下面总共要写的整数个数>
  // 每个 Q4 单元写 5 个整数："4 n0 n1 n2 n3"，所以总整数数 = 5 * 单元数
  const Index num_elems = mesh.num_elements();
  out << "\nCELLS " << num_elems << ' ' << (num_elems * 5U) << '\n';
  for (const auto& elem : mesh.elements()) {
    out << "4 " << elem[0] << ' ' << elem[1] << ' ' << elem[2] << ' ' << elem[3] << '\n';
  }

  // === 4. 写入每个单元的几何形状代号 ===
  // VTK 官方标准规定：代号 9 代表 VTK_QUAD（逆时针 4 节点四边形）
  out << "\nCELL_TYPES " << num_elems << '\n';
  for (Index e = 0; e < num_elems; ++e) {
    out << "9\n";
  }
}  // 【C++ RAII 亮点】函数结束时 out 自动销毁并安全关闭文件，不需要手动写 out.close()

}  // namespace minifem