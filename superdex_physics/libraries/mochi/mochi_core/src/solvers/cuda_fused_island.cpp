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
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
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
  std::vector<Regrouped> regrouped; // one for each part, for those that need it

  // Makes room for ``count`` matrices, which Set may then fill in at the same time.
  void Reserve(int count) {
    list.resize(count), regrouped.resize(count);
  }

  void Set(int k, int row, int col, AnyMatrixView<float const> const& any) {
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
    } else if (scalar && TakeBlocks(row, col, *scalar, part, regrouped[k])) {
      kind = 1;
    } else {
      auto const& s = regrouped[k] = Regroup(row, col, any);
      part.row = s.first, part.col = 0; // its columns are those of the GPU system
      take(s.ptr, s.idx, s.values.data());
      kind = 2;
    }
    if (krylov::FusedProfile()) {
      krylov::FusedPcgTimes t;
      t.kindUs[kind] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - began).count();
      t.kindCount[kind] = 1, t.kindEntries[kind] = part.ptr[part.rows];
      krylov::AddFusedTimes(t);
    }
    list[k] = part;
  }

  // A scalar matrix whose entries are whole 3x3 blocks of the GPU system although its rows and columns
  // as a whole are not: the matrix of one soft body that is given over the rest of the island, for example.
  // Its values stay where they are. Refused where Regroup would give other blocks or another order.
  bool TakeBlocks(int row, int col, SparseMatrixView<float const> const& m, Part& part, Regrouped& out) const {
    auto const ptr = m.Pointers();
    int const rows = m.Rows(), entries = rows > 0 ? int(ptr[rows]) : 0;
    if (entries == 0 || ptr[0] != 0) return false;
    int const begin = int(std::upper_bound(ptr.begin(), ptr.begin() + rows + 1, 0) - ptr.begin()) - 1;
    int const end = int(std::lower_bound(ptr.begin(), ptr.begin() + rows + 1, entries) - ptr.begin());
    int const r0 = padded[row + begin];
    if ((end - begin) % 3 != 0 || r0 % 3 != 0 || padded[row + end - 1] != r0 + end - begin - 1) return false;
    int const* const all = m.Indices().data();
    float const* const values = m.Values().data();
    out = {};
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
    if (!fine) return false;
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
    thread_local std::vector<int> slot;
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

// The preconditioner of an island, kept while the same actors make up the island. Its patches are cut
// when these actors first meet; its numbers are computed anew when it has worn out.
struct KeptTwoLevel {
  std::vector<std::uint64_t> key;
  long used = 0;
  bool isBusy = false;
  krylov::TwoLevel twoLevel;
};

// Never destroyed: the CUDA runtime may be gone when the program ends.
std::mutex& KeptMutex() {
  static auto* const mutex = new std::mutex;
  return *mutex;
}

struct GiveBack {
  void operator()(KeptTwoLevel* kept) const {
    std::scoped_lock const lock(KeptMutex());
    kept->isBusy = false;
  }
};
using LentTwoLevel = std::unique_ptr<KeptTwoLevel, GiveBack>;

// The one kept for this key, or an empty one in the place of the one that has not been used for longest.
// Null when all of them are in use.
LentTwoLevel Lend(std::vector<std::uint64_t> const& key) {
  static auto* const all = new std::deque<KeptTwoLevel>;
  static long clock = 0;
  int constexpr kMost = 32;
  std::scoped_lock const lock(KeptMutex());
  KeptTwoLevel* found = nullptr;
  for (auto& one : *all) {
    if (one.key == key) found = &one;
  }
  if (found && found->isBusy) return nullptr;
  if (!found && isize(*all) < kMost) found = &all->emplace_back();
  if (!found) {
    for (auto& one : *all) {
      if (!one.isBusy && (!found || one.used < found->used)) found = &one;
    }
    if (!found) return nullptr;
  }
  if (found->key != key) found->key = key, found->twoLevel = {};
  found->used = ++clock, found->isBusy = true;
  return LentTwoLevel{found};
}

// What the coarse level needs to know about the actors of an island.
struct Bodies {
  std::vector<int> first; // block row on the GPU that each actor starts at, and the end
  std::vector<bool> isSoft; // whether each block row of the actor is a node whose place is known
};

// Empty when the island does not say which of its rows are nodes, or which actors it is made of.
std::optional<Bodies> FindBodies(IslandOperators<float> const& A, Parts const& parts, int blockRows) {
  auto const& actors = A.GetActorPreconditioners();
  auto const& matrices = A.GetActorMatrices();
  if (actors.empty() || actors.size() != matrices.size()) return {};
  Bodies out;
  for (int a = 0; a < isize(actors); ++a) {
    if (actors[a].identity == 0 || actors[a].offset != matrices[a].first) return {};
    if (a > 0 && actors[a].offset <= actors[a - 1].offset) return {};
    size_t const known = actors[a].nodePositions.reference.size();
    out.first.push_back(parts.padded[actors[a].offset] / 3);
    out.isSoft.push_back(known > 0 && known == size_t(GetNumRows(matrices[a].second)));
  }
  out.first.push_back(blockRows);
  return out;
}

// Soft bodies whose nodes are tied to each other one by one, such as a skin and what fills it, are cut
// together, so that a patch holds a node of the one with its counterpart of the other.
krylov::PatchNodes SortNodes(Bodies const& bodies, Parts const& parts, int blockRows) {
  int const count = isize(bodies.isSoft);
  auto const rowsOf = [&](int a) { return bodies.first[a + 1] - bodies.first[a]; };
  std::vector<int> actorOf(blockRows, 0), group(count);
  for (int a = 0; a < count; ++a) {
    group[a] = a;
    std::fill(actorOf.begin() + bodies.first[a], actorOf.begin() + bodies.first[a + 1], a);
  }
  auto const root = [&](int a) {
    while (group[a] != a) a = group[a];
    return a;
  };
  // Of each pair of actors: how many rows of the one have a block with the other.
  std::vector<int> met(size_t(count) * count, 0), last(size_t(count) * count, -1);
  for (Part const& p : parts.list) {
    for (int r = 0; r < p.rows; ++r) {
      int const row = p.row + r, a = actorOf[row];
      for (int k = p.ptr[r]; k < p.ptr[r + 1]; ++k) {
        size_t const pair = size_t(a) * count + actorOf[p.idx[k] + p.col];
        if (last[pair] != row) last[pair] = row, ++met[pair];
      }
    }
  }
  for (int a = 0; a < count; ++a) {
    for (int b = 0; b < count; ++b) {
      if (a == b || !bodies.isSoft[a] || !bodies.isSoft[b]) continue;
      if (10 * met[size_t(a) * count + b] >= 9 * Min(rowsOf(a), rowsOf(b))) group[Max(root(a), root(b))] = Min(root(a), root(b));
    }
  }
  krylov::PatchNodes out;
  std::vector<int> place(count, -1); // of a group among out.soft
  for (int a = 0; a < count; ++a) {
    std::vector<int>* to = nullptr;
    if (bodies.isSoft[a]) {
      int& at = place[root(a)];
      if (at < 0) at = isize(out.soft), out.soft.emplace_back();
      to = &out.soft[at];
    } else {
      to = &out.stiff.emplace_back();
    }
    for (int row = bodies.first[a]; row < bodies.first[a + 1]; ++row) to->push_back(row);
  }
  return out;
}

// The preconditioner with a coarse level for this island. Null when the island does not suit it.
LentTwoLevel FindTwoLevel(IslandOperators<float> const& A, Parts const& parts, int blockRows) {
  int constexpr kShare = 2, kLeastRows = 32;
  auto const bodies = FindBodies(A, parts, blockRows);
  if (!bodies) return nullptr;
  auto const& actors = A.GetActorPreconditioners();
  std::vector<std::uint64_t> key{std::uint64_t(blockRows)};
  for (auto const& actor : actors) {
    key.insert(key.end(), {actor.identity, std::uint64_t(actor.offset), std::uint64_t(actor.nodePositions.reference.size())});
  }
  LentTwoLevel lent = Lend(key);
  if (!lent) return nullptr;
  krylov::TwoLevel& out = lent->twoLevel;
  bool const isNew = out.layout.newRow.empty();
  if (!isNew && out.layout.groups == 0) return nullptr;
  if (!isNew && !out.IsWorn()) return lent;

  std::vector<float> place(3 * size_t(blockRows), 0.f);
  std::vector<float const*> turn(blockRows, nullptr);
  for (int a = 0; a < isize(actors); ++a) {
    if (!bodies->isSoft[a]) continue;
    auto const& nodes = actors[a].nodePositions;
    float const* const R = actors[a].toWorld.data();
    for (int i = 0; i < isize(nodes.reference) / 3; ++i) {
      int const row = bodies->first[a] + i;
      float local[3];
      for (int k = 0; k < 3; ++k) local[k] = nodes.reference[3 * i + k] + nodes.displacement[3 * i + k];
      for (int k = 0; k < 3; ++k) {
        place[3 * size_t(row) + k] = R[3 * k] * local[0] + R[3 * k + 1] * local[1] + R[3 * k + 2] * local[2] + R[9 + k];
      }
      turn[row] = R;
    }
  }
  if (isNew) {
    out.layout = krylov::MakePatchLayout(SortNodes(*bodies, parts, blockRows), place, blockRows, krylov::MostPatches(), kLeastRows, kShare);
    if (out.layout.groups == 0) {
      out.layout.newRow.assign(1, 0); // known not to work
      return nullptr;
    }
  }
  out.modes = krylov::PatchModes(out.layout, place, turn);
  return lent;
}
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
  auto const& own = A.GetActorMatrices();
  auto const& shared = A.GetInteractionMatrices();
  parts.Reserve(isize(own) + isize(shared));
  ParallelForN("FusedPcgGather", isize(parts.list), 1, [&](int k) {
    if (k < isize(own)) {
      parts.Set(k, own[k].first, own[k].first, own[k].second);
    } else {
      auto const& [row, col, matrix, _] = shared[k - isize(own)];
      parts.Set(k, row, col, matrix);
    }
  });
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

  auto const layoutBegan = std::chrono::steady_clock::now();
  LentTwoLevel const lent = params.twoLevelTol > 0 ? FindTwoLevel(A, parts, n) : nullptr;
  double const layoutUs = since(layoutBegan);
  // The coarse level puts the block rows into an order of its own.
  int const* const order = lent ? lent->twoLevel.layout.newRow.data() : nullptr;
  auto const place = [order](int row) { return order ? order[row] : row; };

  std::vector<int> start(n + 1, 0);
  for (Part const& p : parts.list) {
    for (int r = 0; r < p.rows; ++r) start[place(p.row + r) + 1] += p.ptr[r + 1] - p.ptr[r];
  }
  for (int r = 0; r < n; ++r) start[r + 1] += start[r];

  double const gatherUs = since(began);
  auto const fillBegan = std::chrono::steady_clock::now();
  krylov::FusedPcgSystem system(n, start[n]);
  std::memcpy(system.rowPtr, start.data(), (n + 1) * sizeof(int));
  std::memset(system.b, 0, 3 * size_t(n) * sizeof(float));
  system.twoLevel = lent ? &lent->twoLevel : nullptr;
  auto const scalarPlace = [&](int k) { return 3 * place(parts.padded[k] / 3) + parts.padded[k] % 3; };
  for (int k = 0; k < A.Rows(); ++k) system.b[scalarPlace(k)] = b[k];
  int constexpr kRows = 256;
  ParallelForN("FusedPcgFill", (n + kRows - 1) / kRows, 1, [&](int chunk) {
    int const from = chunk * kRows, to = Min(n, from + kRows);
    int filled[kRows] = {};
    for (Part const& p : parts.list) {
      int const last = Min(to, p.row + p.rows);
      for (int r = Max(from, p.row); r < last; ++r) {
        int const begin = p.ptr[r - p.row], count = p.ptr[r - p.row + 1] - begin;
        if (count == 0) continue;
        int const row = place(r), at = start[row], total = start[row + 1] - at, done = filled[r - from];
        for (int k = 0; k < count; ++k) system.colIdx[at + done + k] = place(p.idx[begin + k] + p.col);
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
      solution.data(),
      {.relTol = params.relTol,
       .absTol = params.absTol,
       .relDivTol = params.relDivTol,
       .maxIter = params.maxIter,
       .abortIfNotSpd = params.abortIfNotSpd,
       .energyTol = params.twoLevelTol});
  if (krylov::FusedProfile()) {
    krylov::FusedPcgTimes t;
    t.gatherUs = gatherUs, t.fillUs = fillUs, t.solveUs = since(solveBegan), t.iterations = result.iterations;
    t.layoutUs = layoutUs;
    krylov::AddFusedTimes(t);
  }
  for (int k = 0; k < A.Rows(); ++k) x[k] = solution[scalarPlace(k)];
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
