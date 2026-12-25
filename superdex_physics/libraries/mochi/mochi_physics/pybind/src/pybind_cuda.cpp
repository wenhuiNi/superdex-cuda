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
// Whether this build can solve on a GPU, where the time of the GPU solves went, and the solver parameters
// that superdex-cuda adds.

#include "pybind_include.h"

#include <mochi_physics/mochi_physics_cuda.h>

#include <nanobind/nanobind.h>

namespace nb = nanobind;

namespace {

/// Adds a property to a class that the generated bindings define.
template <typename Params>
void AddTolerance(char const* name, mochi::real Params::* member, char const* doc) {
  nb::object const read = nb::cpp_function([member](Params const& self) { return self.*member; });
  nb::object const write = nb::cpp_function([member](Params& self, mochi::real value) { self.*member = value; });
  nb::object const property = nb::module_::import_("builtins").attr("property");
  nb::setattr(nb::type<Params>(), name, property(read, write, nb::none(), doc));
}

} // namespace

namespace mochi {

void DefineCuda(nb::module_& m) {
  AddTolerance(
      "two_level_tol",
      &LinearSolverParams::twoLevelTol,
      "Gives :class:`CUDA_CG <superdex.physics.LinearSolverType>` with :class:`BLOCK_JACOBI\n"
      "<superdex.physics.PreconditionerType>` a second, coarse level, and stops the solve when its error, in\n"
      "the energy norm, is about this share of the solution. 0, the default, leaves the coarse level out;\n"
      "1e-2 is a good value. Only islands with a soft body use it.");
  AddTolerance(
      "step_energy_tol",
      &NonLinearSolverParams::stepEnergyTol,
      "Ends the iterations of an island after a step whose energy dx A dx [J] is this small. 0, the\n"
      "default, disables it. Use it together with ``unbalanced_tol``.");
  AddTolerance(
      "unbalanced_tol",
      &NonLinearSolverParams::unbalancedTol,
      "Goes on after such a step while the forces on a body do not add up to its inertia, to within this\n"
      "acceleration [m/s^2]. 0, the default, disables it.");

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
        out["coarse_solves"] = t.coarseSolves, out["builds"] = t.builds;
        out["layout_ms"] = t.layoutMs, out["build_ms"] = t.buildMs, out["iterate_ms"] = t.iterateMs;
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
      "``coarse_solves`` counts the solves with a coarse level (``two_level_tol``) and ``builds`` how often\n"
      "their preconditioner was computed anew; ``layout_ms`` is the part of the gathering that cut soft\n"
      "bodies into patches, ``build_ms`` and ``iterate_ms`` are parts of the solving.\n"
      "All zero in a build without CUDA.");
}

} // namespace mochi
