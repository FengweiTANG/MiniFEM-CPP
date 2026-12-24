#pragma once                                     // 防止头文件重复包含

#include <string>                                // 标准库字符串：用来接收输出文件路径

#include "minifem/core/Mesh.hpp"                 // 需要读取 Mesh 里的节点与单元数据

namespace minifem {                              // 放进统一命名空间 minifem

class VtkWriter {                                // 专门负责导出 ParaView 可读文件的工具类
 public:
  // static: 静态工具函数，无需造对象，直接用 VtkWriter::WriteMesh("mesh.vtk", mesh) 调用
  // 两个参数都用 const ...&（常量引用）：传路径和网格时零拷贝、只读不改
  static void WriteMesh(const std::string& filepath, const Mesh& mesh);
};

}  // namespace minifem