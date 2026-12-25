#include <iostream>                              // 终端打印信息（std::cout）

#include "minifem/core/Mesh.hpp"                 // 引入网格类
#include "minifem/io/VtkWriter.hpp"              // 引入 VTK 导出类

int main() {                                     // C++ 独立可执行程序的入口函数
  // 造一个长 2.0、宽 1.0，切分 10x5 = 50 个 Q4 单元的网格
  const minifem::Mesh mesh = minifem::Mesh::CreateRectangle(15.0, 5.0, 300, 100);

  // 调用静态工具函数，导出到当前目录下的 mesh.vtk
  minifem::VtkWriter::WriteMesh("mesh.vtk", mesh);

  std::cout << "Exported mesh.vtk (" << mesh.num_nodes() << " nodes, "
            << mesh.num_elements() << " elements).\n";
  return 0;                                      // 返回 0 告诉操作系统程序正常结束
}