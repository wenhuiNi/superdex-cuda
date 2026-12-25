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

#if MOCHI_USE_CUDA

#include <mochi_core/linear_algebra/cuda/cuda_fused_pcg.h>
#include <mochi_core/utils/cuda_utils.h>

#include "cuda_fused_test_helpers.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <thread>
#include <vector>

using namespace mochi;
using mochi::krylov::CudaFusedPCG;
using mochi::krylov::FusedPcgParams;
using mochi::test::BlockSystem;
using mochi::test::GridSystem;

namespace {

// Single precision and a condition number of a few hundred leave the true residual near 1e-5.
double constexpr kTolerance = 1e-3;

FusedPcgParams Params(bool singleLaunch, int maxIter = 2000) {
  return {.relTol = 1e-6, .absTol = 0, .relDivTol = 1e6, .maxIter = maxIter, .abortIfNotSpd = false, .singleLaunch = singleLaunch};
}

} // namespace

#define SKIP_WITHOUT_GPU()                \
  if (!IsCudaAvailable()) {               \
    GTEST_SKIP() << "no CUDA device";     \
  }

TEST(CudaFusedPcg, SolvesGridOnBothPaths) {
  SKIP_WITHOUT_GPU();
  BlockSystem const s = GridSystem(12, 12, 12, 1);
  std::vector<float> one(3 * s.n), two(3 * s.n);
  auto const first = CudaFusedPCG(s.n, s.ptr.data(), s.idx.data(), s.values.data(), s.b.data(), one.data(), Params(true));
  auto const second = CudaFusedPCG(s.n, s.ptr.data(), s.idx.data(), s.values.data(), s.b.data(), two.data(), Params(false));
  EXPECT_EQ(0, first.outcome);
  EXPECT_EQ(0, second.outcome);
  EXPECT_GT(first.iterations, 5);
  EXPECT_LE(std::abs(first.iterations - second.iterations), 2);
  EXPECT_LE(first.relativeResidualNorm, 1e-6);
  EXPECT_LT(s.RelativeResidual(one), kTolerance);
  EXPECT_LT(s.RelativeResidual(two), kTolerance);
  EXPECT_LT(mochi::test::RelativeDifference(one, two), kTolerance);
  EXPECT_LT(mochi::test::RelativeDifference(one, s.Reference()), kTolerance);
}

// Blocks of a row may come in any order, and blocks of the same column add up.
TEST(CudaFusedPcg, TakesBlocksInAnyOrderAndInPieces) {
  SKIP_WITHOUT_GPU();
  BlockSystem const sorted = GridSystem(9, 8, 7, 2);
  BlockSystem const mixed = sorted.ShuffledWithSplitDiagonal(3);
  ASSERT_GT(mixed.idx.size(), sorted.idx.size());
  for (bool const singleLaunch : {true, false}) {
    std::vector<float> a(3 * sorted.n), b(3 * sorted.n);
    auto const one = CudaFusedPCG(sorted.n, sorted.ptr.data(), sorted.idx.data(), sorted.values.data(), sorted.b.data(), a.data(), Params(singleLaunch));
    auto const two = CudaFusedPCG(mixed.n, mixed.ptr.data(), mixed.idx.data(), mixed.values.data(), mixed.b.data(), b.data(), Params(singleLaunch));
    EXPECT_EQ(0, one.outcome);
    EXPECT_EQ(0, two.outcome);
    EXPECT_LT(sorted.RelativeResidual(b), kTolerance);
    EXPECT_LT(mochi::test::RelativeDifference(a, b), kTolerance);
  }
}

// More block rows than one launch holds on any current GPU, so this takes two kernels an iteration.
TEST(CudaFusedPcg, SolvesLargeSystem) {
  SKIP_WITHOUT_GPU();
  BlockSystem const s = GridSystem(64, 64, 64, 4);
  std::vector<float> x(3 * s.n);
  auto const status = CudaFusedPCG(s.n, s.ptr.data(), s.idx.data(), s.values.data(), s.b.data(), x.data(), Params(true));
  EXPECT_EQ(0, status.outcome);
  EXPECT_LT(s.RelativeResidual(x), kTolerance);
}

TEST(CudaFusedPcg, StopsAtTheIterationLimit) {
  SKIP_WITHOUT_GPU();
  BlockSystem const s = GridSystem(10, 10, 10, 5);
  for (bool const singleLaunch : {true, false}) {
    std::vector<float> x(3 * s.n);
    auto const status = CudaFusedPCG(s.n, s.ptr.data(), s.idx.data(), s.values.data(), s.b.data(), x.data(), Params(singleLaunch, 3));
    EXPECT_EQ(1, status.outcome);
    EXPECT_EQ(3, status.iterations);
    EXPECT_LT(status.relativeResidualNorm, 1.0);
    EXPECT_GT(s.RelativeResidual(x), 10 * kTolerance);
  }
}

TEST(CudaFusedPcg, ZeroRightHandSideGivesZero) {
  SKIP_WITHOUT_GPU();
  BlockSystem s = GridSystem(6, 6, 6, 6);
  std::fill(s.b.begin(), s.b.end(), 0.f);
  for (bool const singleLaunch : {true, false}) {
    std::vector<float> x(3 * s.n, 7.f);
    auto const status = CudaFusedPCG(s.n, s.ptr.data(), s.idx.data(), s.values.data(), s.b.data(), x.data(), Params(singleLaunch));
    EXPECT_EQ(0, status.outcome);
    EXPECT_EQ(0, status.iterations);
    EXPECT_TRUE(std::all_of(x.begin(), x.end(), [](float v) { return v == 0.f; }));
  }
}

TEST(CudaFusedPcg, ReportsAMatrixThatIsNotPositiveDefinite) {
  SKIP_WITHOUT_GPU();
  BlockSystem s = GridSystem(6, 6, 6, 7);
  for (float& v : s.values) {
    v = -v;
  }
  std::vector<float> x(3 * s.n);
  FusedPcgParams params = Params(true);
  params.abortIfNotSpd = true;
  auto const status = CudaFusedPCG(s.n, s.ptr.data(), s.idx.data(), s.values.data(), s.b.data(), x.data(), params);
  EXPECT_EQ(2, status.outcome);
  EXPECT_EQ(1, status.iterations);
}

// Systems of different islands are solved at the same time.
TEST(CudaFusedPcg, SolvesFromSeveralThreadsAtOnce) {
  SKIP_WITHOUT_GPU();
  int constexpr kThreads = 6, kRounds = 5;
  std::vector<BlockSystem> systems;
  for (int t = 0; t < kThreads; ++t) {
    systems.push_back(GridSystem(6 + t, 7, 8, 10 + t));
  }
  std::vector<double> worst(kThreads, 0.0);
  std::vector<int> failures(kThreads, 0);
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t] {
      BlockSystem const& s = systems[t];
      for (int round = 0; round < kRounds; ++round) {
        std::vector<float> x(3 * s.n);
        auto const status =
            CudaFusedPCG(s.n, s.ptr.data(), s.idx.data(), s.values.data(), s.b.data(), x.data(), Params(round % 2 == 0));
        failures[t] += status.outcome != 0;
        worst[t] = std::max(worst[t], s.RelativeResidual(x));
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  for (int t = 0; t < kThreads; ++t) {
    EXPECT_EQ(0, failures[t]);
    EXPECT_LT(worst[t], kTolerance);
  }
}

#endif // MOCHI_USE_CUDA
