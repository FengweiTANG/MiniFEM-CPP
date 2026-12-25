#pragma once                                     // 防止头文件重复包含

#include <Eigen/Dense>                           // 引入 Eigen::VectorXd，接收所有节点的求解结果 u
#include <string>                                // 文件路径和物理场名称字符串

#include "minifem/core/Mesh.hpp"                 // 引入网格类

namespace minifem {

class VtkWriter {
 public:
  // 原有函数：只导出纯网格（无物理场数据）
  static void WriteMesh(const std::string& filepath, const Mesh& mesh);

  // 导出网格 + 节点标量场云图（例如温度 T、水头/压力 u），ParaView 打开直接上色
  static void WriteScalarField(const std::string& filepath, const Mesh& mesh,
                               const std::string& field_name,
                               const Eigen::VectorXd& nodal_values);
};

}  // namespace minifem