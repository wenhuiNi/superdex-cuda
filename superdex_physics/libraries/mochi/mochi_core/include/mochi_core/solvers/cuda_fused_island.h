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
// The matrices of an island written straight into the upload buffers of the fused conjugate gradient,
// without merging them into one matrix first.

#pragma once

#include <mochi_core/linear_algebra/cuda/cuda_fused_pcg.h>
#include <mochi_core/solvers/krylov_solver.h>

#include <optional>

namespace mochi {
template <typename T>
struct IslandOperators;

namespace details {
/// Whether the solver parameters ask for the fused conjugate gradient of cuda_fused_pcg.h.
[[nodiscard]] bool UsesFusedPcg(KrylovSolverParams const& params);

/// Solves A x = b from x = 0. Empty when the matrices do not consist of 3x3 blocks.
[[nodiscard]] std::optional<LinearSolverStatus>
SolveIslandFused(IslandOperators<float> const& A, float const* b, float* x, KrylovSolverParams const& params);
} // namespace details
} // namespace mochi
