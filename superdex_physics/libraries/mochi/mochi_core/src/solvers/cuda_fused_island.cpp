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
// See cuda_fused_island.h.

#include <mochi_core/solvers/cuda_fused_island.h>

#include <mochi_core/linear_algebra/any_matrix_utils.h>
#include <mochi_core/linear_algebra/block_sparse_matrix.h>
#include <mochi_core/solvers/island_operators.h>
#include <mochi_core/utils/task_scheduler.h>

#include <mochi_core/linear_algebra/cuda/cuda_fused_pcg.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <deque>
#include <utility>
#include <vector>

namespace mochi::details {

bool UsesFusedPcg(KrylovSolverParams const& params) {
#if MOCHI_USE_CUDA
  return params.solverType == LinearSolverType::CudaCG &&
      params.preconditionerType == PreconditionerType::BlockJacobi &&
      params.normType != LinearSolverConvergenceNorm::ResidualL2 &&
      params.normType != LinearSolverConvergenceNorm::ResidualPreconditionerInduced &&
      krylov::UseCudaFusedPCG();
#else
  (void)params;
  return false;
#endif
}

#if MOCHI_USE_CUDA
namespace {
// One matrix of the island as block rows. The scalar and the block format store the values alike.
struct Part {
  int row = 0, rows = 0, col = 0;
  int const *ptr = nullptr, *idx = nullptr;
  float const* values = nullptr;
};

// Blocks of a matrix whose scalar rows and columns do not line up with the 3x3 blocks.
struct Regrouped {
  int first = 0; // block row of the GPU system that ptr starts at
  std::vector<int> ptr, idx;
  std::vector<float> values;
};

struct Parts {
  std::vector<int> padded; // scalar row of the island -> scalar row on the GPU
  std::vector<Part> list;
  std::deque<BlockViewStructure<3>> structures; // of the matrices that come in scalar format
  std::deque<Regrouped> regrouped;
  mutable std::vector<int> slot; // scratch of Regroup: block column -> place in the current block row
  krylov::FusedPcgTimes times; // of this island, while profiling

  void Add(int row, int col, AnyMatrixView<float const> const& any) {
    int const rows = GetNumRows(any), cols = GetNumCols(any);
    int const r0 = padded[row], c0 = padded[col];
    bool const aligned = r0 % 3 == 0 && c0 % 3 == 0 && padded[row + rows - 1] == r0 + rows - 1 &&
        padded[col + cols - 1] == c0 + cols - 1;
    Part part{.row = r0 / 3, .col = c0 / 3};
    auto const take = [&](auto const& ptr, auto const& idx, float const* values) {
      part.rows = isize(ptr) - 1, part.ptr = ptr.data(), part.idx = idx.data(), part.values = values;
    };
    auto const* blocks = std::get_if<BlockSparseMatrixView<float const, 3>>(&any);
    auto const* scalar = std::get_if<SparseMatrixView<float const>>(&any);
    auto const began = std::chrono::steady_clock::now();
    int kind = 0;
    if (blocks && aligned) {
      take(blocks->Pointers(), blocks->Indices(), blocks->Values().data());
    } else if (scalar && aligned && IsBlockable<3>(*scalar)) {
      auto const& s = structures.emplace_back(BlockedStructure<3>(*scalar));
      take(s.ptr, s.ndIndices, scalar->Values().data());
      kind = 1;
    } else if (scalar && TakeBlocks(row, col, *scalar, part)) {
      kind = 1;
    } else {
      auto const& s = regrouped.emplace_back(Regroup(row, col, any));
      part.row = s.first, part.col = 0; // its columns are those of the GPU system
      take(s.ptr, s.idx, s.values.data());
      kind = 2;
    }
    if (krylov::FusedProfile()) {
      times.kindUs[kind] += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - began).count();
      times.kindCount[kind] += 1, times.kindEntries[kind] += part.ptr[part.rows];
    }
    list.push_back(part);
  }

  // A scalar matrix whose entries are whole 3x3 blocks of the GPU system although its rows and columns
  // as a whole are not: the matrix of one soft body that is given over the rest of the island, for example.
  // Its values stay where they are. Refused where Regroup would give other blocks or another order.
  bool TakeBlocks(int row, int col, SparseMatrixView<float const> const& m, Part& part) {
    auto const ptr = m.Pointers();
    int const rows = m.Rows(), entries = rows > 0 ? int(ptr[rows]) : 0;
    if (entries == 0 || ptr[0] != 0) return false;
    int const begin = int(std::upper_bound(ptr.begin(), ptr.begin() + rows + 1, 0) - ptr.begin()) - 1;
    int const end = int(std::lower_bound(ptr.begin(), ptr.begin() + rows + 1, entries) - ptr.begin());
    int const r0 = padded[row + begin];
    if ((end - begin) % 3 != 0 || r0 % 3 != 0 || padded[row + end - 1] != r0 + end - begin - 1) return false;
    int const* const all = m.Indices().data();
    float const* const values = m.Values().data();
    Regrouped& out = regrouped.emplace_back();
    out.ptr.reserve((end - begin) / 3 + 1), out.idx.reserve(entries / 9);
    bool fine = true;
    for (int r = begin; r < end && fine; r += 3) {
      int const at = ptr[r], count = ptr[r + 1] - at;
      fine = at % 9 == 0 && count % 3 == 0 && ptr[r + 2] - ptr[r + 1] == count && ptr[r + 3] - ptr[r + 2] == count;
      if (!fine) break;
      int const* a = all + at;
      fine = std::equal(a, a + count, a + count) && std::equal(a, a + count, a + 2 * count);
      out.ptr.push_back(at / 9);
      int before = -1;
      for (int k = 0; k < count && fine; k += 3) {
        int const c = padded[col + a[k]];
        float const *u = values + at + k, *v = u + count, *w = v + count;
        bool const empty = u[0] == 0 && u[1] == 0 && u[2] == 0 && v[0] == 0 && v[1] == 0 && v[2] == 0 && w[0] == 0 && w[1] == 0 && w[2] == 0;
        fine = !empty && c % 3 == 0 && a[k + 1] == a[k] + 1 && a[k + 2] == a[k] + 2 && padded[col + a[k] + 2] == c + 2 && c / 3 > before;
        out.idx.push_back(before = c / 3);
      }
    }
    if (!fine) {
      regrouped.pop_back();
      return false;
    }
    out.ptr.push_back(entries / 9);
    part.row = r0 / 3, part.col = 0, part.rows = (end - begin) / 3;
    part.ptr = out.ptr.data(), part.idx = out.idx.data(), part.values = values;
    return true;
  }

  [[nodiscard]] Regrouped Regroup(int row, int col, AnyMatrixView<float const> const& any) const {
    int const rows = GetNumRows(any), blockRows = (padded.back() + 1 + 2) / 3;
    Regrouped out;
    if (rows == 0) {
      out.ptr.assign(1, 0);
      return out;
    }
    int const first = padded[row] / 3, last = padded[row + rows - 1] / 3;
    out.first = first;
    out.ptr.assign(last - first + 2, 0);
    // Blocks of the current block row: where the block of a column sits, and the columns that have one.
    // A row of an articulation against a soft body has hundreds of blocks, so they are not searched for.
    slot.assign(blockRows, -1);
    std::vector<int> order;
    std::vector<std::pair<int, std::array<float, 9>>> line;
    int current = -1;
    auto const flush = [&] {
      if (current < 0) return;
      size_t const at = out.values.size(), count = line.size();
      order.resize(count);
      for (size_t k = 0; k < count; ++k) order[k] = int(k), slot[line[k].first] = -1;
      std::sort(order.begin(), order.end(), [&](int a, int b) { return line[a].first < line[b].first; });
      out.values.resize(at + 9 * count);
      for (size_t k = 0; k < count; ++k) {
        auto const& block = line[order[k]];
        out.idx.push_back(block.first);
        for (int e = 0; e < 9; ++e) out.values[at + 3 * count * (e / 3) + 3 * k + e % 3] = block.second[e];
      }
      out.ptr[current - first + 1] = int(count);
      line.clear();
    };
    auto const add = [&](int r, int c, float v) {
      if (v == 0) return;
      int const R = padded[row + r], C = padded[col + c];
      if (R / 3 != current) flush(), current = R / 3;
      int& at = slot[C / 3];
      if (at < 0) at = int(line.size()), line.push_back({C / 3, {}});
      line[at].second[3 * (R % 3) + C % 3] += v;
    };
    std::visit(
        [&](auto const& m) {
          using M = std::decay_t<decltype(m)>;
          if constexpr (IsSparseMatrix<M>) {
            for (int r = 0; r < rows; ++r) {
              auto const idx = m.Indices(r);
              auto const values = m.Values(r);
              for (int k = 0; k < isize(idx); ++k) add(r, idx[k], values[k]);
            }
          } else if constexpr (IsBlockSparseMatrix<M>) {
            int constexpr B = M::kBlockSize;
            for (int r = 0; r < rows; ++r) {
              int const begin = m.Pointers()[r / B], count = m.Pointers()[r / B + 1] - begin;
              float const* strip = m.Values().data() + size_t(B) * B * begin + size_t(r % B) * B * count;
              for (int k = 0; k < count; ++k) {
                for (int c = 0; c < B; ++c) add(r, B * m.Indices()[begin + k] + c, strip[B * k + c]);
              }
            }
          } else {
            for (int r = 0; r < rows; ++r) {
              for (int c = 0; c < m.Cols(); ++c) add(r, c, m(r, c));
            }
          }
        },
        any);
    flush();
    for (int r = 0; r <= last - first; ++r) out.ptr[r + 1] += out.ptr[r];
    return out;
  }
};
} // namespace

std::optional<LinearSolverStatus>
SolveIslandFused(IslandOperators<float> const& A, float const* b, float* x, KrylovSolverParams const& params) {
  // Every actor starts at a multiple of three. The rows this leaves empty, behind the joints of a
  // robot for example, get a one on the diagonal and a zero on the right-hand side.
  auto const began = std::chrono::steady_clock::now();
  auto const since = [](auto const& from) {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - from).count();
  };
  Parts parts;
  parts.padded.resize(A.Rows());
  std::vector<int> empty;
  int end = 0;
  for (auto const& [offset, matrix] : A.GetActorMatrices()) {
    int const rows = GetNumRows(matrix);
    for (int k = 0; k < rows; ++k) parts.padded[offset + k] = end + k;
    for (end += rows; end % 3 != 0; ++end) empty.push_back(end);
  }
  int const n = end / 3;
  for (auto const& [offset, matrix] : A.GetActorMatrices()) parts.Add(offset, offset, matrix);
  for (auto const& [row, col, matrix, _] : A.GetInteractionMatrices()) parts.Add(row, col, matrix);
  Regrouped ones;
  if (!empty.empty()) {
    ones.ptr.assign(n + 1, 0);
    for (int const e : empty) {
      if (ones.idx.empty() || ones.idx.back() != e / 3) {
        ones.idx.push_back(e / 3), ones.values.resize(ones.values.size() + 9), ones.ptr[e / 3 + 1] = 1;
      }
      ones.values[ones.values.size() - 9 + 4 * (e % 3)] = 1;
    }
    for (int r = 0; r < n; ++r) ones.ptr[r + 1] += ones.ptr[r];
    parts.list.push_back({.row = 0, .rows = n, .col = 0, .ptr = ones.ptr.data(), .idx = ones.idx.data(), .values = ones.values.data()});
  }

  std::vector<int> start(n + 1, 0);
  for (Part const& p : parts.list) {
    for (int r = 0; r < p.rows; ++r) start[p.row + r + 1] += p.ptr[r + 1] - p.ptr[r];
  }
  for (int r = 0; r < n; ++r) start[r + 1] += start[r];

  double const gatherUs = since(began);
  auto const fillBegan = std::chrono::steady_clock::now();
  krylov::FusedPcgSystem system(n, start[n]);
  std::memcpy(system.rowPtr, start.data(), (n + 1) * sizeof(int));
  std::memset(system.b, 0, 3 * size_t(n) * sizeof(float));
  for (int k = 0; k < A.Rows(); ++k) system.b[parts.padded[k]] = b[k];
  int constexpr kRows = 256;
  ParallelForN("FusedPcgFill", (n + kRows - 1) / kRows, 1, [&](int chunk) {
    int const from = chunk * kRows, to = Min(n, from + kRows);
    int filled[kRows] = {};
    for (Part const& p : parts.list) {
      int const last = Min(to, p.row + p.rows);
      for (int r = Max(from, p.row); r < last; ++r) {
        int const begin = p.ptr[r - p.row], count = p.ptr[r - p.row + 1] - begin;
        if (count == 0) continue;
        int const at = start[r], total = start[r + 1] - at, done = filled[r - from];
        for (int k = 0; k < count; ++k) system.colIdx[at + done + k] = p.idx[begin + k] + p.col;
        for (int k = 0; k < 3; ++k) {
          std::memcpy(
              system.values + 9 * size_t(at) + 3 * (size_t(k) * total + done),
              p.values + 9 * size_t(begin) + 3 * size_t(k) * count,
              3 * size_t(count) * sizeof(float));
        }
        filled[r - from] += count;
      }
    }
  });

  double const fillUs = since(fillBegan);
  auto const solveBegan = std::chrono::steady_clock::now();
  std::vector<float> solution(3 * size_t(n));
  auto const result = system.Solve(
      solution.data(), {params.relTol, params.absTol, params.relDivTol, params.maxIter, params.abortIfNotSpd});
  if (krylov::FusedProfile()) {
    krylov::FusedPcgTimes& t = parts.times;
    t.gatherUs = gatherUs, t.fillUs = fillUs, t.solveUs = since(solveBegan), t.iterations = result.iterations;
    krylov::AddFusedTimes(t);
  }
  for (int k = 0; k < A.Rows(); ++k) x[k] = solution[parts.padded[k]];
  return LinearSolverStatus{
      .numIterDone = result.iterations,
      .residualNorm = result.residualNorm,
      .relativeResidualNorm = result.relativeResidualNorm,
      .convergence = result.outcome == 0 ? LinearSolverConvergenceStatus::Converged
          : result.outcome == 1          ? LinearSolverConvergenceStatus::Stopped
                                         : LinearSolverConvergenceStatus::Diverged};
}
#endif

} // namespace mochi::details
