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
#include <mochi_core/linear_algebra/cuda/cuda_two_level.h>
#include <mochi_core/utils/cuda_utils.h>

#include "cuda_fused_test_helpers.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <vector>

using namespace mochi;
using mochi::krylov::FusedPcgParams;
using mochi::krylov::FusedPcgStatus;
using mochi::krylov::FusedPcgSystem;
using mochi::krylov::MakePatchLayout;
using mochi::krylov::PatchLayout;
using mochi::krylov::PatchModes;
using mochi::krylov::PatchNodes;
using mochi::krylov::TwoLevel;
using mochi::test::BlockSystem;
using mochi::test::GridSystem;

#define SKIP_WITHOUT_GPU()            \
  if (!IsCudaAvailable()) {           \
    GTEST_SKIP() << "no CUDA device"; \
  }

namespace {

// The nodes of a grid with unit spacing, in the order of GridSystem.
std::vector<float> GridPlaces(int nx, int ny, int nz) {
  std::vector<float> out;
  for (int x = 0; x < nx; ++x) {
    for (int y = 0; y < ny; ++y) {
      for (int z = 0; z < nz; ++z) {
        out.insert(out.end(), {float(x), float(y), float(z)});
      }
    }
  }
  return out;
}

std::vector<int> Rows(int from, int count) {
  std::vector<int> out(count);
  std::iota(out.begin(), out.end(), from);
  return out;
}

// A turn about the axis (1, 2, 2) / 3, by rows.
std::array<float, 9> Turn(double angle) {
  double const u[3] = {1. / 3, 2. / 3, 2. / 3}, c = std::cos(angle), s = std::sin(angle);
  double const cross[9] = {0, -u[2], u[1], u[2], 0, -u[0], -u[1], u[0], 0};
  std::array<float, 9> out{};
  for (int k = 0; k < 9; ++k) {
    out[k] = float(c * (k % 4 == 0) + s * cross[k] + (1 - c) * u[k / 3] * u[k % 3]);
  }
  return out;
}

// One grid as one soft body, with its coarse level.
struct Body {
  BlockSystem system;
  std::vector<float> place;
  std::array<float, 9> turn = Turn(0);
  TwoLevel twoLevel;

  Body(int nx, int ny, int nz, unsigned seed, int mostGroups = krylov::MostPatches())
      : system(GridSystem(nx, ny, nz, seed)), place(GridPlaces(nx, ny, nz)) {
    twoLevel.layout = MakePatchLayout({.soft = {Rows(0, system.n)}, .stiff = {}}, place, system.n, mostGroups, 32, 2);
    Renew();
  }

  // Asks for the preconditioner to be computed with the next solve.
  void Renew() {
    if (twoLevel.layout.groups > 0) {
      twoLevel.modes = PatchModes(twoLevel.layout, place, std::vector<float const*>(system.n, turn.data()));
    }
  }

  // Solves with the coarse level, or with block Jacobi when `coarse` is false. The solution comes back in
  // the order of the grid.
  FusedPcgStatus Solve(std::vector<float>& x, FusedPcgParams const& params, bool coarse = true) {
    std::vector<int> const& newRow = twoLevel.layout.newRow;
    auto const at = [&](int row) { return coarse ? newRow[row] : row; };
    std::vector<int> old(system.n);
    for (int row = 0; row < system.n; ++row) {
      old[at(row)] = row;
    }
    FusedPcgSystem gpu(system.n, int(system.idx.size()));
    gpu.rowPtr[0] = 0;
    for (int row = 0; row < system.n; ++row) {
      int const from = system.ptr[old[row]], count = system.ptr[old[row] + 1] - from, to = gpu.rowPtr[row];
      gpu.rowPtr[row + 1] = to + count;
      std::copy_n(&system.values[9 * size_t(from)], 9 * size_t(count), &gpu.values[9 * size_t(to)]);
      std::copy_n(&system.b[3 * size_t(old[row])], 3, &gpu.b[3 * size_t(row)]);
      for (int k = 0; k < count; ++k) {
        gpu.colIdx[to + k] = at(system.idx[from + k]);
      }
    }
    gpu.twoLevel = coarse ? &twoLevel : nullptr;
    std::vector<float> solution(3 * size_t(system.n));
    auto const status = gpu.Solve(solution.data(), params);
    x.resize(solution.size());
    for (int row = 0; row < system.n; ++row) {
      std::copy_n(&solution[3 * size_t(row)], 3, &x[3 * size_t(old[row])]);
    }
    return status;
  }

  // |x - reference| / |reference| in the energy norm.
  [[nodiscard]] double EnergyError(std::vector<float> const& x, std::vector<float> const& reference) const {
    std::vector<double> d(x.size()), r(reference.begin(), reference.end());
    for (size_t k = 0; k < d.size(); ++k) {
      d[k] = double(x[k]) - reference[k];
    }
    std::vector<double> const Ad = system.Apply(d), Ar = system.Apply(r);
    return std::sqrt(std::inner_product(d.begin(), d.end(), Ad.begin(), 0.0) / std::inner_product(r.begin(), r.end(), Ar.begin(), 0.0));
  }
};

FusedPcgParams Params(double energyTol, int maxIter = 2000) {
  return {.relTol = 1e-6, .absTol = 0, .relDivTol = 1e6, .maxIter = maxIter, .abortIfNotSpd = false, .energyTol = energyTol};
}

// Counts what one or several solves have added to the counters.
template <typename Call>
krylov::FusedPcgTimes Counted(Call const& call) {
  krylov::SetFusedProfile(true);
  krylov::TakeFusedTimes(true);
  call();
  auto const times = krylov::TakeFusedTimes(true);
  krylov::SetFusedProfile(false);
  return times;
}

} // namespace

// Two soft bodies of 420 and 60 nodes, an articulation of three block rows and a rigid body of two.
TEST(CudaTwoLevel, LayoutSharesOutTheRows) {
  int constexpr kRows = 485, kGroups = 24;
  std::vector<float> place = GridPlaces(12, 7, 5);
  for (float const v : GridPlaces(5, 4, 3)) {
    place.push_back(v + 40);
  }
  place.resize(3 * kRows, 0.f);
  PatchNodes const nodes{.soft = {Rows(0, 420), Rows(420, 60)}, .stiff = {Rows(480, 3), Rows(483, 2)}};
  PatchLayout const layout = MakePatchLayout(nodes, place, kRows, kGroups, 16, 2);

  ASSERT_EQ(kGroups, layout.groups);
  ASSERT_EQ(kGroups / 2 + 3, layout.centres); // a pair of groups each, then two and one for the stiff rows
  ASSERT_EQ(kGroups + 1, int(layout.start.size()));
  EXPECT_EQ(0, layout.start.front());
  EXPECT_EQ(kRows, layout.start.back());
  std::vector<int> old(kRows, -1);
  for (int row = 0; row < kRows; ++row) {
    ASSERT_GE(layout.newRow[row], 0);
    ASSERT_LT(layout.newRow[row], kRows);
    EXPECT_EQ(-1, old[layout.newRow[row]]);
    old[layout.newRow[row]] = row;
  }

  std::vector<int> sizes[2]; // of the patches of each soft body
  int stiff = 0;
  for (int g = 0; g < layout.groups; ++g) {
    int const rows = layout.start[g + 1] - layout.start[g], soft = layout.soft[g];
    EXPECT_LE(rows, layout.mostRows);
    EXPECT_LE(rows - soft, 2);
    int const body = old[layout.start[g]] >= 420;
    sizes[body].push_back(soft);
    double low[3], high[3];
    for (int k = 0; k < rows; ++k) {
      int const row = layout.start[g] + k;
      EXPECT_EQ(layout.centre[2 * g + (k >= soft)], layout.rowCentre[row]);
      if (k >= soft) {
        EXPECT_GE(old[row], 480);
        ++stiff;
        continue;
      }
      EXPECT_EQ(body, old[row] >= 420); // a patch never reaches from one body to another
      for (int c = 0; c < 3; ++c) {
        double const v = place[3 * size_t(old[row]) + c];
        low[c] = k == 0 ? v : std::min(low[c], v), high[c] = k == 0 ? v : std::max(high[c], v);
      }
    }
    // About twenty neighbouring nodes: nowhere near the twelve nodes that the larger body is long.
    EXPECT_LE(std::max({high[0] - low[0], high[1] - low[1], high[2] - low[2]}), 6);
  }
  EXPECT_EQ(5, stiff);
  for (auto const& of : sizes) {
    ASSERT_FALSE(of.empty());
    EXPECT_LE(*std::max_element(of.begin(), of.end()) - *std::min_element(of.begin(), of.end()), 2);
  }
  EXPECT_GT(sizes[0].size(), 4 * sizes[1].size()); // in proportion to the nodes
  for (int c = 0; c < layout.centres; ++c) {
    int const g = layout.owner[c];
    EXPECT_TRUE(layout.centre[2 * g] == c || layout.centre[2 * g + 1] == c);
    EXPECT_TRUE(g == 0 || layout.centre[2 * (g - 1)] != c);
  }
}

TEST(CudaTwoLevel, LayoutRefusesWhatDoesNotSuitIt) {
  std::vector<float> const place(3 * 64, 0.f);
  PatchNodes nodes{.soft = {}, .stiff = {Rows(0, 64)}};
  EXPECT_EQ(0, MakePatchLayout(nodes, place, 64, 100, 8, 2).groups); // no soft body
  nodes = {.soft = {Rows(0, 16)}, .stiff = {}};
  for (int k = 16; k < 64; k += 2) {
    nodes.stiff.push_back(Rows(k, 2));
  }
  EXPECT_EQ(0, MakePatchLayout(nodes, place, 64, 100, 8, 2).groups); // 24 rigid bodies, eight groups
  nodes = {.soft = {Rows(0, 60)}, .stiff = {}};
  EXPECT_EQ(0, MakePatchLayout(nodes, place, 64, 100, 8, 2).groups); // four rows belong to nothing
  nodes = {.soft = {Rows(0, 64)}, .stiff = {}};
  EXPECT_EQ(8, MakePatchLayout(nodes, place, 64, 100, 8, 2).groups); // nodes in one place are no obstacle
}

// The six columns of a pair of patches are six independent movements that leave every distance as it is:
// together they are all the ways to move a rigid piece.
TEST(CudaTwoLevel, ModesMoveEachPairOfPatchesAsARigidPiece) {
  int const n = 6 * 5 * 4;
  std::vector<float> place = GridPlaces(6, 5, 4);
  std::array<float, 9> const turn = Turn(0.7); // from the body's axes to world axes
  PatchLayout const layout = MakePatchLayout({.soft = {Rows(0, n)}, .stiff = {}}, place, n, 8, 8, 2);
  ASSERT_EQ(8, layout.groups);
  std::vector<float> const modes = PatchModes(layout, place, std::vector<float const*>(n, turn.data()));
  ASSERT_EQ(18 * size_t(n), modes.size());

  // The movement of a node in world axes for one of the six unknowns.
  auto const moved = [&](int row, int mode) {
    float const* P = &modes[18 * size_t(layout.newRow[row])];
    std::array<double, 3> out{};
    for (int r = 0; r < 3; ++r) {
      for (int k = 0; k < 3; ++k) {
        out[r] += double(turn[3 * r + k]) * P[6 * k + mode];
      }
    }
    return out;
  };
  std::vector<std::vector<int>> pieces(layout.centres);
  for (int row = 0; row < n; ++row) {
    pieces[layout.rowCentre[layout.newRow[row]]].push_back(row);
  }
  for (auto const& piece : pieces) {
    ASSERT_GT(piece.size(), 20);
    double gram[6][6] = {};
    for (int a = 0; a < 6; ++a) {
      for (int const i : piece) {
        auto const u = moved(i, a);
        for (int b = 0; b < 6; ++b) {
          auto const v = moved(i, b);
          gram[a][b] += (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / double(piece.size());
        }
        for (int const j : piece) {
          auto const w = moved(j, a);
          double stretch = 0;
          for (int k = 0; k < 3; ++k) {
            stretch += (u[k] - w[k]) * (place[3 * size_t(i) + k] - place[3 * size_t(j) + k]);
          }
          EXPECT_NEAR(0, stretch, 1e-5);
        }
      }
    }
    // Independent, and of the same order: the elimination leaves pivots far from zero.
    for (int k = 0; k < 6; ++k) {
      EXPECT_GT(gram[k][k], 0.05);
      EXPECT_LT(gram[k][k], 2);
      for (int r = k + 1; r < 6; ++r) {
        double const f = gram[r][k] / gram[k][k];
        for (int c = k; c < 6; ++c) {
          gram[r][c] -= f * gram[k][c];
        }
      }
    }
  }
}

TEST(CudaTwoLevel, SolvesToTheToleranceInFewerIterations) {
  SKIP_WITHOUT_GPU();
  // Long and thin: a force has to cross 80 nodes.
  Body body(80, 8, 8, 21);
  ASSERT_GT(body.twoLevel.layout.groups, 0);
  std::vector<float> const reference = body.system.Reference();
  int last = 0;
  for (double const tolerance : {1e-2, 1e-4}) {
    body.Renew();
    std::vector<float> x;
    FusedPcgStatus status{};
    auto const times = Counted([&] { status = body.Solve(x, Params(tolerance)); });
    EXPECT_EQ(0, status.outcome);
    EXPECT_EQ(1, times.solves);
    EXPECT_EQ(1, times.coarseSolves);
    EXPECT_EQ(1, times.builds);
    EXPECT_GT(status.iterations, last);
    last = status.iterations;
    // The error is estimated from the last few iterations, so it may lie a little above the tolerance.
    EXPECT_LT(body.EnergyError(x, reference), 2 * tolerance);
  }
  // Block Jacobi with the same number of iterations is still far off.
  std::vector<float> x;
  EXPECT_EQ(1, body.Solve(x, Params(0, last), false).outcome);
  EXPECT_GT(body.EnergyError(x, reference), 1e-2);
}

TEST(CudaTwoLevel, KeepsThePreconditionerUntilItIsWorn) {
  SKIP_WITHOUT_GPU();
  Body body(20, 12, 10, 22);
  std::vector<float> first, again;
  FusedPcgStatus a{}, b{};
  auto times = Counted([&] { a = body.Solve(first, Params(1e-3)); });
  EXPECT_EQ(1, times.builds);
  EXPECT_FALSE(body.twoLevel.IsWorn());
  times = Counted([&] { b = body.Solve(again, Params(1e-3)); });
  EXPECT_EQ(1, times.coarseSolves);
  EXPECT_EQ(0, times.builds);
  // The sums do not depend on which part of the GPU is first: the same system gives the same bits.
  EXPECT_EQ(a.iterations, b.iterations);
  EXPECT_EQ(first, again);
  body.Renew();
  EXPECT_EQ(1, Counted([&] { body.Solve(again, Params(1e-3)); }).builds);
  EXPECT_EQ(first, again);

  TwoLevel kept;
  for (int k = 0; k < TwoLevel::kFresh; ++k) {
    kept.Count(10, false);
  }
  kept.Count(12, false);
  EXPECT_FALSE(kept.IsWorn());
  kept.Count(100, false); // 90 more than it needed when it was new
  EXPECT_TRUE(kept.IsWorn());
  TwoLevel old;
  for (int k = 0; k < 100; ++k) {
    old.Count(10, false);
  }
  EXPECT_TRUE(old.IsWorn());
  TwoLevel broken;
  broken.Count(3, true);
  EXPECT_TRUE(broken.IsWorn());
}

TEST(CudaTwoLevel, StopsAtTheIterationLimitAndAtTheAbsoluteTolerance) {
  SKIP_WITHOUT_GPU();
  Body body(16, 10, 10, 23);
  std::vector<float> x;
  auto status = body.Solve(x, Params(1e-6, 4));
  EXPECT_EQ(1, status.outcome);
  EXPECT_EQ(4, status.iterations);
  FusedPcgParams loose = Params(0);
  loose.absTol = 1e-2;
  status = body.Solve(x, loose);
  EXPECT_EQ(0, status.outcome);
  EXPECT_LE(status.residualNorm, 1e-2);
  EXPECT_GT(status.iterations, 2);

  std::fill(body.system.b.begin(), body.system.b.end(), 0.f);
  status = body.Solve(x, Params(1e-2));
  EXPECT_EQ(0, status.outcome);
  EXPECT_EQ(0, status.iterations);
  EXPECT_TRUE(std::all_of(x.begin(), x.end(), [](float v) { return v == 0.f; }));
}

// Falls back on block Jacobi, with its own tolerance, in the order that the rows have been given.
TEST(CudaTwoLevel, FallsBackOnBlockJacobi) {
  SKIP_WITHOUT_GPU();
  {
    Body body(10, 9, 8, 24);
    for (float& v : body.system.values) {
      v = -v; // not positive definite
    }
    std::vector<float> x;
    FusedPcgParams params = Params(1e-2);
    params.abortIfNotSpd = true;
    auto const status = body.Solve(x, params);
    EXPECT_EQ(2, status.outcome);
    EXPECT_TRUE(body.twoLevel.IsWorn());
  }
  {
    Body body(40, 40, 40, 25); // hundreds of rows a patch, more than a thread block can hold
    ASSERT_GT(body.twoLevel.layout.groups, 0);
    std::vector<float> x;
    FusedPcgStatus status{};
    auto const times = Counted([&] { status = body.Solve(x, Params(1e-2)); });
    EXPECT_EQ(0, times.coarseSolves);
    EXPECT_EQ(1, times.solves);
    EXPECT_EQ(0, status.outcome);
    EXPECT_LE(status.relativeResidualNorm, 1e-6);
    EXPECT_LT(body.system.RelativeResidual(x), 1e-3);
  }
}

#endif // MOCHI_USE_CUDA
