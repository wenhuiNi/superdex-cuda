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

#include <mochi_physics/mochi_physics_cuda.h>

#include <mochi_core/utils/cuda_utils.h>
#if MOCHI_USE_CUDA
#include <mochi_core/linear_algebra/cuda/cuda_fused_pcg.h>
#endif

namespace mochi {

bool IsCudaSolverAvailable() {
  return IsCudaAvailable();
}

void SetCudaSolveProfile([[maybe_unused]] bool enabled) {
#if MOCHI_USE_CUDA
  krylov::SetFusedProfile(enabled);
#endif
}

CudaSolveProfile GetCudaSolveProfile([[maybe_unused]] bool clear) {
  CudaSolveProfile out;
#if MOCHI_USE_CUDA
  auto const t = krylov::TakeFusedTimes(clear);
  out.solves = t.solves, out.blockRows = t.rows, out.blocks = t.blocks, out.iterations = t.iterations;
  out.gatherMs = 1e-3 * t.gatherUs, out.fillMs = 1e-3 * t.fillUs;
  out.uploadMs = 1e-3 * t.uploadUs, out.solveMs = 1e-3 * t.solveUs;
  out.coarseSolves = t.coarseSolves, out.builds = t.builds;
  out.layoutMs = 1e-3 * t.layoutUs, out.buildMs = 1e-3 * t.buildUs, out.iterateMs = 1e-3 * t.iterateUs;
  for (int k = 0; k < 3; ++k) {
    out.kindMatrices[k] = t.kindCount[k], out.kindBlocks[k] = t.kindEntries[k], out.kindMs[k] = 1e-3 * t.kindUs[k];
  }
#endif
  return out;
}

} // namespace mochi
