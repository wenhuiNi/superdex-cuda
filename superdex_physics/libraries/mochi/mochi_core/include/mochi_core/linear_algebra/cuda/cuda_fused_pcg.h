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
// Preconditioned conjugate gradient on the GPU for systems of 3x3 blocks. A whole solve runs in one
// kernel launch when the system fits, and in two kernels an iteration otherwise.

#pragma once

namespace mochi::krylov {

struct FusedPcgParams {
  double relTol, absTol, relDivTol;
  int maxIter;
  bool abortIfNotSpd;
  /// False keeps to two kernels an iteration, which is also what systems too large for one launch get.
  bool singleLaunch = true;
};

struct FusedPcgStatus {
  int iterations;
  double residualNorm, relativeResidualNorm;
  int outcome; // 0 converged, 1 stopped at the iteration limit, 2 diverged
};

/// A x = b with a symmetric positive definite A of 3x3 blocks, to be written straight into the upload
/// buffers. A block row is stored like in BlockSparseMatrix: three scalar rows one after another,
/// each over all blocks of the row. The blocks of a row may come in any order, and blocks of the same
/// column add up. Systems of different islands can be solved at the same time.
class FusedPcgSystem {
 public:
  struct Context;

  FusedPcgSystem(int blockRows, int blocks);
  ~FusedPcgSystem();
  FusedPcgSystem(FusedPcgSystem const&) = delete;
  FusedPcgSystem& operator=(FusedPcgSystem const&) = delete;

  /// Starts from x = 0 with the 3x3 block-Jacobi preconditioner and stops on the norm of the
  /// preconditioned residual like StatusPreconditionedResidualL2.
  FusedPcgStatus Solve(float* x, FusedPcgParams const& params);

  int const blockRows, blocks;
  int *rowPtr, *colIdx;
  float *values, *b;

 private:
  Context* _context = nullptr;
};

/// The same for a matrix that is already in one piece.
FusedPcgStatus CudaFusedPCG(
    int blockRows, int const* rowPtr, int const* colIdx, float const* values, float const* b, float* x, FusedPcgParams const& params);

/// Where the time of the solves went since these counters were last cleared: microseconds and counts.
/// Kept only while FusedProfile() holds.
struct FusedPcgTimes {
  double gatherUs = 0, fillUs = 0, uploadUs = 0, solveUs = 0;
  long solves = 0, rows = 0, blocks = 0, iterations = 0;
  double kindUs[3] = {}; // of gatherUs: block matrices, scalar ones in blocks, regrouped ones
  long kindCount[3] = {}, kindEntries[3] = {};
};
/// Adds to the counters; islands that are solved at the same time may call it together.
void AddFusedTimes(FusedPcgTimes const& more);
/// The counters, which are cleared when `clear` is set.
FusedPcgTimes TakeFusedTimes(bool clear);

/// Whether the counters are kept: by default when the environment variable SDX_PROFILE is set. Solve()
/// then waits for the upload to time it.
bool FusedProfile();
void SetFusedProfile(bool on);

/// False when the environment variable SDX_STOCK_CUDA is set: CUDA_CG then runs upstream's own solver,
/// for comparison.
bool UseCudaFusedPCG();

} // namespace mochi::krylov
