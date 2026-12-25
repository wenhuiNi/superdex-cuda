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
// @not-generated: This file is maintained by hand.
//
// Whether this build can solve on a GPU, and where the time of the GPU solves went.

#include "pybind_include.h"

#include <mochi_physics/mochi_physics_cuda.h>

#include <nanobind/nanobind.h>

namespace nb = nanobind;

namespace mochi {

void DefineCuda(nb::module_& m) {
  m.def(
      "is_cuda_available",
      []() { return IsCudaSolverAvailable(); },
      "Whether this build has the CUDA linear solvers and a CUDA device is present.");

  m.def(
      "set_cuda_profile",
      [](bool enabled) { SetCudaSolveProfile(enabled); },
      nb::arg("enabled"),
      "Starts or stops the counters of :func:`get_cuda_profile`. While they run, every GPU solve waits\n"
      "for its upload so that it can be timed, which costs a little.");

  m.def(
      "get_cuda_profile",
      [](bool clear) {
        auto const t = GetCudaSolveProfile(clear);
        nb::dict out;
        out["solves"] = t.solves, out["block_rows"] = t.blockRows, out["blocks"] = t.blocks;
        out["iterations"] = t.iterations;
        out["gather_ms"] = t.gatherMs, out["fill_ms"] = t.fillMs;
        out["upload_ms"] = t.uploadMs, out["solve_ms"] = t.solveMs;
        char const* const kinds[3] = {"block", "scalar_blocks", "regrouped"};
        for (int k = 0; k < 3; ++k) {
          nb::dict kind;
          kind["matrices"] = t.kindMatrices[k], kind["blocks"] = t.kindBlocks[k], kind["ms"] = t.kindMs[k];
          out[kinds[k]] = kind;
        }
        return out;
      },
      nb::arg("clear") = true,
      "Totals of the fused GPU conjugate gradient since the counters were last cleared, as a dictionary:\n"
      "the number of solves, their block rows, blocks and iterations, and the milliseconds spent on\n"
      "gathering the matrices of the islands, filling the upload buffers, uploading, and solving\n"
      "(upload and iterations together). ``block``, ``scalar_blocks`` and ``regrouped`` say how many\n"
      "matrices were taken as they are, as scalar matrices of whole 3x3 blocks, or entry by entry.\n"
      "All zero in a build without CUDA.");
}

} // namespace mochi
