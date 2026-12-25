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
// A preconditioner with a second, coarse level for the conjugate gradient of cuda_fused_pcg.h, for
// islands with soft bodies.
//
//   M^-1 = B + P (P^T A P)^-1 P^T
//
// B inverts the diagonal block of each patch: a few dozen neighbouring nodes of a soft body. The columns
// of P move pairs of neighbouring patches as rigid pieces, so that a force on one side of a body reaches
// the other side within one iteration instead of one element an iteration.

#pragma once

#include <memory>
#include <vector>

namespace mochi::krylov {

/// How the block rows of a system are shared out among the thread blocks of the GPU. Each thread block
/// ("group") has one patch of nodes that lie close together, and at most two rows of a rigid body or of
/// an articulation's joints behind them. ``share`` neighbouring groups follow one coarse node, which has
/// six unknowns: the shift and the turn of their patches. The rows of a rigid body or of joints have a
/// coarse node of their own, two rows each.
struct PatchLayout {
  int groups = 0, centres = 0, share = 1, mostRows = 0;
  std::vector<int> newRow; // block row of the island -> block row on the GPU
  std::vector<int> start; // groups + 1: first row of each group
  std::vector<int> soft; // of each group: how many of its rows are nodes of soft bodies; they come first
  std::vector<int> centre; // two a group: coarse node of its nodes, and of its other rows or -1
  std::vector<int> rowCentre; // of each row on the GPU
  std::vector<int> owner; // of each coarse node: its first group
};

/// Rows of the island that belong together.
struct PatchNodes {
  std::vector<std::vector<int>> soft; // nodes of each soft body, or of several that are tied node by node
  std::vector<std::vector<int>> stiff; // block rows of each rigid body or articulation
};

/// The most groups a layout may have: as many as run at the same time with a multiprocessor each.
int MostPatches();

/// Cuts every soft body into patches of even size. ``place``: three coordinates for each block row.
/// ``leastRows``: fewer rows a group are not worth a thread block. A layout without groups when the
/// system does not suit it: no soft body, or more rigid bodies and joints than there are groups.
PatchLayout MakePatchLayout(PatchNodes const& nodes, std::vector<float> const& place, int blockRows, int mostGroups, int leastRows, int share);

/// The movement of each node for the six unknowns of its coarse node: 3x6 numbers a row on the GPU.
/// ``turn``: for each block row of the island the nine numbers, by rows, that take its axes to world
/// axes, or null for a row that is not a node.
std::vector<float> PatchModes(PatchLayout const& layout, std::vector<float> const& place, std::vector<float const*> const& turn);

/// What stays on the GPU from one solve of an island to the next.
struct TwoLevelMemory;
struct TwoLevelRelease {
  void operator()(TwoLevelMemory* memory) const;
};
using TwoLevelMemoryPtr = std::unique_ptr<TwoLevelMemory, TwoLevelRelease>;

/// A preconditioner that is kept for several solves of the same island.
struct TwoLevel {
  PatchLayout layout;
  std::vector<float> modes; // set to compute the preconditioner anew with the next solve, else empty
  TwoLevelMemoryPtr memory;
  int solves = 0; // since it was computed
  int fresh = 0; // iterations of the first kFresh of them together
  int excess = 0; // iterations that later solves needed beyond the mean of these

  static constexpr int kFresh = 6;
  /// To be called with the iterations of each solve, and whether it broke down.
  void Count(int iterations, bool brokeDown);
  /// Whether computing it anew costs less than going on with it: the bodies move and touch elsewhere.
  [[nodiscard]] bool IsWorn() const;
};

} // namespace mochi::krylov
