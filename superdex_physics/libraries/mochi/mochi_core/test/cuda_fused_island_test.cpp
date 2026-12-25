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

#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <random>
#include <thread>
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

// What the actors of the island say about their nodes. The soft bodies are grids with unit spacing, each
// in a frame of its own.
struct ActorInfos {
  std::array<std::unique_ptr<ActorPreconditioner<float>>, 4> none;
  std::vector<float> reference, still;
  std::vector<ActorPreconditionerInfo<float>> list;

  explicit ActorInfos(std::uint64_t firstIdentity) {
    for (int k = 0; k < 64; ++k) {
      reference.insert(reference.end(), {float(k / 16), float(k / 4 % 4), float(k % 4)});
    }
    for (int k = 0; k < 27; ++k) {
      reference.insert(reference.end(), {float(k / 9), float(k / 3 % 3), float(k % 3)});
    }
    still.assign(reference.size(), 0.f);
    int constexpr kOffsets[4] = {Island::kSoftA, Island::kSoftB, Island::kJoints, Island::kRigid};
    for (int a = 0; a < 4; ++a) {
      ActorPreconditionerInfo<float> info{.offset = kOffsets[a], .preconditioner = none[a]};
      info.identity = firstIdentity + a;
      if (a < 2) {
        size_t const from = a == 0 ? 0 : 192, count = a == 0 ? 192 : 81;
        info.nodePositions = {{reference.data() + from, count}, {still.data() + from, count}};
        info.toWorld = {0, -1, 0, 1, 0, 0, 0, 0, 1, 10.f * a, 0, 0}; // a quarter turn about z
      }
      list.push_back(info);
    }
  }
};

KrylovSolverParams FusedParams() {
  KrylovSolverParams params;
  params.solverType = LinearSolverType::CudaCG;
  params.preconditionerType = PreconditionerType::BlockJacobi;
  params.relTol = 1e-6, params.absTol = 0, params.maxIter = 2000, params.abortIfNotSpd = false;
  return params;
}

// Solves for a random right-hand side and compares with the reference.
krylov::FusedPcgTimes SolveAndCheck(
    Island& island,
    std::vector<ActorPreconditionerInfo<float>> const& infos = {},
    KrylovSolverParams const& params = FusedParams()) {
  IslandOperators<float> const ops(island.actors, island.interactions, infos);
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
  auto const status = details::SolveIslandFused(ops, b.data(), x.data(), params);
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
  return times;
}

} // namespace

TEST(CudaFusedIsland, SolvesAnIslandOfEveryKindOfMatrix) {
  if (!IsCudaAvailable()) {
    GTEST_SKIP() << "no CUDA device";
  }
  Island island;
  auto const times = SolveAndCheck(island);
  EXPECT_EQ(3, times.kindCount[0]); // soft body A and the two contact matrices
  EXPECT_EQ(2, times.kindCount[1]); // soft body B and what it hands over on top
  EXPECT_EQ(6, times.kindCount[2]); // joints, rigid body and their four interaction matrices
}

TEST(CudaFusedIsland, RegroupsAScalarMatrixThatIsNotWholeBlocks) {
  if (!IsCudaAvailable()) {
    GTEST_SKIP() << "no CUDA device";
  }
  Island island(false);
  auto const times = SolveAndCheck(island);
  EXPECT_EQ(3, times.kindCount[0]);
  EXPECT_EQ(1, times.kindCount[1]);
  EXPECT_EQ(7, times.kindCount[2]);
}

TEST(CudaFusedIsland, GivesSoftBodiesACoarseLevelWhenAsked) {
  if (!IsCudaAvailable()) {
    GTEST_SKIP() << "no CUDA device";
  }
  Island island;
  ActorInfos infos(100);
  KrylovSolverParams params = FusedParams();
  auto times = SolveAndCheck(island, infos.list, params);
  EXPECT_EQ(0, times.coarseSolves); // not asked for
  auto const plain = times.iterations;

  params.twoLevelTol = 1e-5;
  times = SolveAndCheck(island, infos.list, params);
  EXPECT_EQ(1, times.coarseSolves);
  EXPECT_EQ(1, times.builds);
  EXPECT_LT(times.iterations, plain);
  times = SolveAndCheck(island, infos.list, params);
  EXPECT_EQ(1, times.coarseSolves);
  EXPECT_EQ(0, times.builds); // the preconditioner is still there

  // Other actors, even of the same sizes, get a preconditioner of their own.
  times = SolveAndCheck(island, ActorInfos(200).list, params);
  EXPECT_EQ(1, times.builds);

  // Without places, without names, or with a place for only some of the rows: block Jacobi.
  EXPECT_EQ(0, SolveAndCheck(island, {}, params).coarseSolves);
  ActorInfos nameless(300);
  nameless.list[3].identity = 0;
  EXPECT_EQ(0, SolveAndCheck(island, nameless.list, params).coarseSolves);
  ActorInfos placeless(400);
  placeless.list[0].nodePositions = {}, placeless.list[1].nodePositions = {};
  EXPECT_EQ(0, SolveAndCheck(island, placeless.list, params).coarseSolves);
}

// Several scenes at once, and more islands than preconditioners are kept.
TEST(CudaFusedIsland, KeepsCoarseLevelsApartAmongThreads) {
  if (!IsCudaAvailable()) {
    GTEST_SKIP() << "no CUDA device";
  }
  int constexpr kThreads = 6, kIslands = 40;
  Island const island;
  std::vector<float> b(Island::kRows);
  for (int k = 0; k < Island::kRows; ++k) {
    b[k] = float(k % 7) - 3;
  }
  std::vector<double> const reference = island.Solve(b);
  KrylovSolverParams params = FusedParams();
  params.twoLevelTol = 1e-5;
  std::vector<double> worst(kThreads, 0);
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t] {
      for (int k = 0; k < kIslands; ++k) {
        ActorInfos const infos(1000 + 10 * ((k + t) % kIslands)); // at times the same island as another thread
        IslandOperators<float> const ops(island.actors, island.interactions, infos.list);
        std::vector<float> x(Island::kRows, 0.f);
        auto const status = details::SolveIslandFused(ops, b.data(), x.data(), params);
        double dd = 0, xx = 0;
        for (int r = 0; r < Island::kRows; ++r) {
          dd += (x[r] - reference[r]) * (x[r] - reference[r]), xx += reference[r] * reference[r];
        }
        worst[t] = std::max(worst[t], status ? std::sqrt(dd / xx) : 1.0);
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  for (double const w : worst) {
    EXPECT_LT(w, 1e-3);
  }
}

#endif // MOCHI_USE_CUDA
