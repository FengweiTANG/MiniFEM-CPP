#pragma once

#include <cstddef>
#include <string_view>

#include <Eigen/Core>
#include <Eigen/SparseCore>

namespace minifem {

/// Zero-based index type used for nodes, elements, and degrees of freedom.
using Index = std::size_t;

/// Default floating-point scalar for assembly and solves.
using Real = double;

/// Two-dimensional Euclidean vector (physical or reference coordinates).
using Vec2 = Eigen::Vector2d;

/// Global sparse matrix type (compressed storage after assembly).
using SparseMat = Eigen::SparseMatrix<double>;

/// Scalar triplet used to assemble a SparseMat from local contributions.
using Triplet = Eigen::Triplet<double>;

/// Returns the MiniFEM-CPP library version string.
[[nodiscard]] std::string_view version() noexcept;

}  // namespace minifem
