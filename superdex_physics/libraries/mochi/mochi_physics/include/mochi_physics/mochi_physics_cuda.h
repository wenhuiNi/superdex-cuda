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

#pragma once

#include <mochi_physics/utils/mochi_physics_macros.h>

namespace mochi {

/// Totals of the fused GPU conjugate gradient since they were last cleared.
struct CudaSolveProfile {
  long solves = 0, blockRows = 0, blocks = 0, iterations = 0;
  /// Milliseconds spent on gathering the matrices of the islands, filling the upload buffers,
  /// uploading, and solving (upload and iterations together).
  double gatherMs = 0, fillMs = 0, uploadMs = 0, solveMs = 0;
  /// Of the solves with a coarse level (LinearSolverParams::twoLevelTol): their number, how often its
  /// preconditioner was computed anew, and the milliseconds spent on cutting soft bodies into patches
  /// (part of gatherMs), on computing the preconditioner and on iterating (parts of solveMs).
  long coarseSolves = 0, builds = 0;
  double layoutMs = 0, buildMs = 0, iterateMs = 0;
  /// How the matrices of the islands were taken: as block matrices, as scalar matrices of whole 3x3
  /// blocks, or entry by entry. The number of matrices, their blocks, and the milliseconds of gatherMs.
  long kindMatrices[3] = {}, kindBlocks[3] = {};
  double kindMs[3] = {};
};

/// Whether this build has the CUDA linear solvers and a CUDA device is present.
[[nodiscard]] MOCHI_API bool IsCudaSolverAvailable();

/// Starts or stops the counters of GetCudaSolveProfile. While they run, every GPU solve waits for its
/// upload so that it can be timed. They also run when the environment variable SDX_PROFILE is set.
MOCHI_API void SetCudaSolveProfile(bool enabled);

/// The counters, which are cleared when `clear` is set. All zero in a build without CUDA.
[[nodiscard]] MOCHI_API CudaSolveProfile GetCudaSolveProfile(bool clear);

} // namespace mochi
