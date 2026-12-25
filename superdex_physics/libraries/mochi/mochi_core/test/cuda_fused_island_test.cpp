/*
 * Copyright (c) superdex-cuda contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Added by superdex-cuda; not part of upstream SuperDex.

#include <gtest/gtest.h>

#include <mochi_core/solvers/cuda_fused_island.h>

TEST(CudaFusedIsland, AsksForTheFusedSolverOnlyWithBlockJacobi) {
  using namespace mochi;
  KrylovSolverParams params;
  params.solverType = LinearSolverType::CudaCG;
  params.preconditionerType = PreconditionerType::BlockJacobi;
  EXPECT_EQ(bool(MOCHI_USE_CUDA), details::UsesFusedPcg(params));
  params.preconditionerType = PreconditionerType::Jacobi;
  EXPECT_FALSE(details::UsesFusedPcg(params));
  params.preconditionerType = PreconditionerType::BlockJacobi;
  params.normType = LinearSolverConvergenceNorm::ResidualL2;
  EXPECT_FALSE(details::UsesFusedPcg(params));
  params.normType = LinearSolverConvergenceNorm::Default;
  params.solverType = LinearSolverType::CG;
  EXPECT_FALSE(details::UsesFusedPcg(params));
}

#if MOCHI_USE_CUDA

#include <mochi_core/linear_algebra/block_sparse_matrix.h>
#include <mochi_core/linear_algebra/matrix.h>
#include <mochi_core/linear_algebra/sparse_matrix.h>
#include <mochi_core/linear_algebra/utils/matrix_conversions.h>
#include <mochi_core/solvers/island_operators.h>
#include <mochi_core/utils/cuda_utils.h>
#include <mochi_core/utils/dynamic_array.h>

#include "cuda_fused_test_helpers.h"

#include <cmath>
#include <deque>
#include <optional>
#include <random>
#include <utility>
#include <vector>

using namespace mochi;
using mochi::test::BlockSystem;
using mochi::test::GridSystem;

namespace {

// An island of two soft bodies, an articulation of seven joints and a rigid body, with every kind of
// matrix the physics hands over, next to the same matrix written out densely in double.
struct Island {
  int constexpr static kSoftA = 0, kSoftB = 192, kJoints = 273, kRigid = 280, kRows = 286;

  std::deque<BlockSparseMatrix<float, 3>> blocks;
  std::deque<SparseMatrix<float>> scalars;
  std::deque<Matrix<float>> denses;
  std::vector<std::pair<int, AnyMatrixView<float const>>> actors;
  std::vector<AnyInteractionMatrixViewInfo<float const>> interactions;
  std::vector<double> dense = std::vector<double>(size_t(kRows) * kRows, 0.0);
  std::mt19937 random{5};
  std::uniform_real_distribution<double> uniform{-1.0, 1.0};

  double& At(int r, int c) {
    return dense[size_t(r) * kRows + c];
  }

  static BlockSparseMatrix<float, 3> AsBlocks(BlockSystem const& s, int blockCols) {
    return {blockCols, DynamicArray<int>(s.ptr), DynamicArray<int>(s.idx), DynamicArray<float>(s.values)};
  }

  // The scalar format with every row listing whole blocks stores its values like the block format.
  static SparseMatrix<float> AsScalar(BlockSystem const& s, int cols, int rows) {
    std::vector<int> ptr(1, 0), idx;
    for (int row = 0; row < s.n; ++row) {
      for (int r = 0; r < 3; ++r) {
        for (int k = s.ptr[row]; k < s.ptr[row + 1]; ++k) {
          for (int c = 0; c < 3; ++c) {
            idx.push_back(3 * s.idx[k] + c);
          }
        }
        ptr.push_back(int(idx.size()));
      }
    }
    ptr.resize(rows + 1, int(idx.size())); // rows past the body stay empty
    return {cols, DynamicArray<int>(ptr), DynamicArray<int>(idx), DynamicArray<float>(s.values)};
  }

  void AddDense(BlockSystem const& s, int row, int col) {
    for (int i = 0; i < s.n; ++i) {
      for (int k = 0; k < s.ptr[i + 1] - s.ptr[i]; ++k) {
        for (int e = 0; e < 9; ++e) {
          At(row + 3 * i + e / 3, col + 3 * s.idx[s.ptr[i] + k] + e % 3) += s.At(i, k, e / 3, e % 3);
        }
      }
    }
  }

  Matrix<float> const& Dense(int rows, int cols, int row, int col, double scale, bool spd) {
    Matrix<float>& m = denses.emplace_back(rows, cols);
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < cols; ++c) {
        m(r, c) = float(scale * uniform(random));
      }
    }
    if (spd) {
      Matrix<float> const half = m;
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
          double sum = r == c ? double(rows) : 0.0;
          for (int k = 0; k < cols; ++k) {
            sum += double(half(r, k)) * half(c, k);
          }
          m(r, c) = float(sum);
        }
      }
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < r; ++c) {
          m(r, c) = m(c, r);
        }
      }
    }
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < cols; ++c) {
        At(row + r, col + c) += m(r, c);
      }
    }
    return m;
  }

  Matrix<float> const& Transposed(Matrix<float> const& of, int row, int col) {
    Matrix<float>& m = denses.emplace_back(of.Cols(), of.Rows());
    for (int r = 0; r < m.Rows(); ++r) {
      for (int c = 0; c < m.Cols(); ++c) {
        m(r, c) = of(c, r);
        At(row + r, col + c) += m(r, c);
      }
    }
    return m;
  }

  // wholeBlocks = false leaves one number out of the matrix that soft body B hands over on top of its
  // own, so that it no longer consists of whole 3x3 blocks.
  explicit Island(bool wholeBlocks = true) {
    using View = AnyMatrixView<float const>;
    BlockSystem const softA = GridSystem(4, 4, 4, 21), softB = GridSystem(3, 3, 3, 22);

    actors.emplace_back(kSoftA, View{AsConstView(blocks.emplace_back(AsBlocks(softA, softA.n)))});
    AddDense(softA, kSoftA, kSoftA);
    actors.emplace_back(kSoftB, View{AsConstView(scalars.emplace_back(AsScalar(softB, 3 * softB.n, 3 * softB.n)))});
    AddDense(softB, kSoftB, kSoftB);
    actors.emplace_back(kJoints, View{AsConstView(Dense(7, 7, kJoints, kJoints, 1.0, true))});
    actors.emplace_back(kRigid, View{AsConstView(Dense(6, 6, kRigid, kRigid, 1.0, true))});

    // Contact between the soft bodies: blocks, and their transposes as a second matrix.
    BlockSystem contact, back;
    contact.n = softA.n, back.n = softB.n, contact.ptr.assign(1, 0), back.ptr.assign(1, 0);
    std::vector<std::vector<std::pair<int, test::Block>>> columns(softB.n);
    for (int i = 0; i < softA.n; ++i) {
      std::vector<std::pair<int, test::Block>> row;
      if (i % 3 == 0) {
        test::Block block, transposed;
        for (int e = 0; e < 9; ++e) {
          block[e] = 0.03 * uniform(random);
        }
        for (int e = 0; e < 9; ++e) {
          transposed[e] = block[3 * (e % 3) + e / 3];
        }
        int const j = (5 * i + 1) % softB.n;
        row.emplace_back(j, block), columns[j].emplace_back(i, transposed);
      }
      contact.Append(row);
    }
    for (auto const& column : columns) {
      back.Append(column);
    }
    interactions.emplace_back(kSoftA, kSoftB, View{AsConstView(blocks.emplace_back(AsBlocks(contact, softB.n)))}, std::nullopt);
    AddDense(contact, kSoftA, kSoftB);
    interactions.emplace_back(kSoftB, kSoftA, View{AsConstView(blocks.emplace_back(AsBlocks(back, softA.n)))}, std::nullopt);
    AddDense(back, kSoftB, kSoftA);

    // The joints against twelve numbers of soft body A: dense, and with rows that are no blocks.
    Matrix<float> const& grip = Dense(7, 12, kJoints, 30, 0.02, false);
    interactions.emplace_back(kJoints, 30, View{AsConstView(grip)}, std::nullopt);
    interactions.emplace_back(30, kJoints, View{AsConstView(Transposed(grip, 30, kJoints))}, std::nullopt);

    // The rigid body against the joints: in scalar format, with rows that are no blocks.
    Matrix<float> const& hinge = Dense(6, 7, kRigid, kJoints, 0.03, false);
    scalars.emplace_back(ToSparseMatrix(hinge, true));
    interactions.emplace_back(kRigid, kJoints, View{AsConstView(scalars.back())}, std::nullopt);
    scalars.emplace_back(ToSparseMatrix(Transposed(hinge, kJoints, kRigid), true));
    interactions.emplace_back(kJoints, kRigid, View{AsConstView(scalars.back())}, std::nullopt);

    // What soft body B adds to its own matrix, handed over as a scalar matrix that runs from its
    // first row to the end of the island: its rows and columns as a whole are no blocks, its numbers are.
    BlockSystem extra;
    extra.n = softB.n, extra.ptr.assign(1, 0);
    for (int i = 0; i < softB.n; ++i) {
      std::vector<std::pair<int, test::Block>> row;
      test::Block const tie{0.05, 0.01, 0, 0.01, 0.05, 0.01, 0, 0.01, 0.05};
      if (i > 0) {
        row.emplace_back(i - 1, tie);
      }
      row.emplace_back(i, test::Block{0.5, 0, 0, 0, 0.5, 0, 0, 0, 0.5});
      if (i + 1 < softB.n) {
        row.emplace_back(i + 1, tie);
      }
      extra.Append(row);
    }
    AddDense(extra, kSoftB, kSoftB);
    SparseMatrix<float> over = AsScalar(extra, kRows - kSoftB, kRows - kSoftB);
    if (!wholeBlocks) {
      // Drop the last number of the first scalar row, which is a zero of the last block of that row.
      std::vector<int> ptr(over.Pointers().begin(), over.Pointers().end()), idx(over.Indices().begin(), over.Indices().end());
      std::vector<float> values(over.Values().begin(), over.Values().end());
      int const at = ptr[1] - 1;
      EXPECT_EQ(0.f, values[at]);
      idx.erase(idx.begin() + at), values.erase(values.begin() + at);
      for (size_t r = 1; r < ptr.size(); ++r) {
        ptr[r] -= 1;
      }
      over = SparseMatrix<float>{kRows - kSoftB, DynamicArray<int>(ptr), DynamicArray<int>(idx), DynamicArray<float>(values)};
    }
    interactions.emplace_back(kSoftB, kSoftB, View{AsConstView(scalars.emplace_back(std::move(over)))}, std::nullopt);
  }

  // The solution by Cholesky factorisation in double.
  [[nodiscard]] std::vector<double> Solve(std::vector<float> const& b) const {
    int const n = kRows;
    std::vector<double> L = dense, x(b.begin(), b.end());
    for (int j = 0; j < n; ++j) {
      for (int k = 0; k < j; ++k) {
        L[size_t(j) * n + j] -= L[size_t(j) * n + k] * L[size_t(j) * n + k];
      }
      L[size_t(j) * n + j] = std::sqrt(L[size_t(j) * n + j]);
      for (int i = j + 1; i < n; ++i) {
        for (int k = 0; k < j; ++k) {
          L[size_t(i) * n + j] -= L[size_t(i) * n + k] * L[size_t(j) * n + k];
        }
        L[size_t(i) * n + j] /= L[size_t(j) * n + j];
      }
    }
    for (int i = 0; i < n; ++i) {
      for (int k = 0; k < i; ++k) {
        x[i] -= L[size_t(i) * n + k] * x[k];
      }
      x[i] /= L[size_t(i) * n + i];
    }
    for (int i = n - 1; i >= 0; --i) {
      for (int k = i + 1; k < n; ++k) {
        x[i] -= L[size_t(k) * n + i] * x[k];
      }
      x[i] /= L[size_t(i) * n + i];
    }
    return x;
  }
};

KrylovSolverParams FusedParams() {
  KrylovSolverParams params;
  params.solverType = LinearSolverType::CudaCG;
  params.preconditionerType = PreconditionerType::BlockJacobi;
  params.relTol = 1e-6, params.absTol = 0, params.maxIter = 2000, params.abortIfNotSpd = false;
  return params;
}

// Returns how many matrices went each way: as blocks, as a scalar matrix of whole blocks, regrouped.
std::array<long, 3> SolveAndCheck(Island& island) {
  IslandOperators<float> const ops(island.actors, island.interactions, {});
  EXPECT_EQ(Island::kRows, ops.Rows());

  // The test's dense matrix is the operator.
  auto const full = ToMatrix(ops);
  double worst = 0;
  for (int r = 0; r < Island::kRows; ++r) {
    for (int c = 0; c < Island::kRows; ++c) {
      worst = std::max(worst, std::abs(double(full(r, c)) - island.At(r, c)));
      EXPECT_NEAR(island.At(r, c), island.At(c, r), 1e-6);
    }
  }
  EXPECT_LT(worst, 1e-5);

  std::vector<float> b(Island::kRows), x(Island::kRows, 0.f);
  for (float& v : b) {
    v = float(island.uniform(island.random));
  }
  krylov::SetFusedProfile(true);
  krylov::TakeFusedTimes(true);
  auto const status = details::SolveIslandFused(ops, b.data(), x.data(), FusedParams());
  auto const times = krylov::TakeFusedTimes(true);
  krylov::SetFusedProfile(false);

  EXPECT_TRUE(status.has_value());
  if (status) {
    EXPECT_EQ(LinearSolverConvergenceStatus::Converged, status->convergence);
    EXPECT_GT(status->numIterDone, 3);
  }
  std::vector<double> const reference = island.Solve(b);
  double dd = 0, xx = 0;
  for (int k = 0; k < Island::kRows; ++k) {
    dd += (x[k] - reference[k]) * (x[k] - reference[k]), xx += reference[k] * reference[k];
  }
  EXPECT_LT(std::sqrt(dd / xx), 1e-3);
  EXPECT_EQ(1, times.solves);
  EXPECT_EQ(96, times.rows); // 64 + 27 nodes, 7 joints in 3 rows, 6 numbers of the rigid body in 2
  return {times.kindCount[0], times.kindCount[1], times.kindCount[2]};
}

} // namespace

TEST(CudaFusedIsland, SolvesAnIslandOfEveryKindOfMatrix) {
  if (!IsCudaAvailable()) {
    GTEST_SKIP() << "no CUDA device";
  }
  Island island;
  auto const kinds = SolveAndCheck(island);
  EXPECT_EQ(3, kinds[0]); // soft body A and the two contact matrices
  EXPECT_EQ(2, kinds[1]); // soft body B and what it hands over on top
  EXPECT_EQ(6, kinds[2]); // joints, rigid body and their four interaction matrices
}

TEST(CudaFusedIsland, RegroupsAScalarMatrixThatIsNotWholeBlocks) {
  if (!IsCudaAvailable()) {
    GTEST_SKIP() << "no CUDA device";
  }
  Island island(false);
  auto const kinds = SolveAndCheck(island);
  EXPECT_EQ(3, kinds[0]);
  EXPECT_EQ(1, kinds[1]);
  EXPECT_EQ(7, kinds[2]);
}

#endif // MOCHI_USE_CUDA
