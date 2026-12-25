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
// The kernels of the two-level preconditioner (cuda_two_level.h) and of the conjugate gradient that uses
// it. Included by cuda_fused_pcg.cu.
//
// One thread block has one patch and keeps all it needs in shared memory. What a thread block has to tell
// the others goes through global memory into a place of its own, never through an atomic, so that the
// sums do not depend on who comes first and a solve gives the same bits every time.

#pragma once

#include <mochi_core/linear_algebra/cuda/cuda_two_level.h>

namespace mochi::krylov {
namespace {

constexpr int kThreads = 1024, kWarps = kThreads / 32, kWindow = 5;
constexpr int kSumPlaces = 160, kMostGroups = 160, kMostPatchTurns = 5;

struct TwoLevelResult {
  int iterations, state; // state: 0 stopped at the limit, 1 converged, 2 broke down
  float error, start, last, energy; // energy: x A x
};

// Shared memory of SolveTwoLevel for one group, in floats.
__host__ __device__ __forceinline__ int SolveFloats(int rows, int entries, int centres, int share, bool stiff, bool copyValues) {
  int const m = 3 * rows, nd = 6 * centres;
  return (copyValues ? 10 : 1) * entries + rows + 1 + m * (m + 1) / 2 + 18 * rows + (stiff ? 12 : 6) * nd + nd + share * centres + 6 * m + 24;
}
__host__ __device__ __forceinline__ int CoarseFloats(int entries, int centres) { return 72 * centres + 19 * entries + 2 * centres; }
__host__ __device__ __forceinline__ int PatchFloats(int rows) { return 9 * rows * rows + 6 * rows; }

struct TwoLevelProblem {
  int n, groups, centres, share;
  int const *ptr, *idx;
  float const *val, *b;
  int const *start, *soft, *centre, *rowCentre, *owner;
  float const* modes; // 18 a row
  float* patch; // lower triangle of the inverse of each patch, patchSize a group
  int patchSize;
  float* coarse; // inverse of the coarse matrix
  float* pivots; // work space of the same size
  float *z, *x;
  float* sums; // three rows of kSumPlaces, one place a group
  float* down; // of each group and its two coarse nodes: the six sums of P^T A p
  TwoLevelResult* result;
  float tolerance, absolute; // of the error in the energy norm, relative to the solution; of r M^-1 r
  int maxIter;
  bool copyValues;
};

__device__ __forceinline__ int Packed(int i, int j) { // place of an entry of a symmetric matrix
  return i >= j ? i * (i + 1) / 2 + j : j * (j + 1) / 2 + i;
}

// Which group's sums a coarse node gets: the k-th of those that follow it, and which of its two.
__device__ __forceinline__ int Down(TwoLevelProblem const& q, int c, int k) {
  int const g = q.owner[c];
  bool const soft = q.centre[2 * g] == c;
  return soft ? 12 * (g + k) : k == 0 ? 12 * g + 6 : -1;
}

// Inverts the diagonal block of each patch by Gauss-Jordan elimination in shared memory.
__global__ __launch_bounds__(kThreads) void InvertPatches(TwoLevelProblem q) {
  extern __shared__ float D[];
  int const t = threadIdx.x, lane = t & 31, warp = t >> 5;
  int const g = blockIdx.x, first = q.start[g], rows = q.start[g + 1] - first, m = 3 * rows;
  float* const row = D + m * m; // of the pivot
  float* const col = row + m;
  __shared__ float inverse;
  for (int i = warp; i < rows; i += kWarps) {
    int const begin = q.ptr[first + i], count = q.ptr[first + i + 1] - begin;
    float const* a = q.val + 9 * size_t(begin);
    for (int j = lane; j < rows; j += 32) {
      float s[9] = {};
      for (int k = 0; k < count; ++k) {
        if (q.idx[begin + k] != first + j) continue;
        for (int u = 0; u < 9; ++u) s[u] += a[3 * k + (u / 3) * 3 * count + u % 3];
      }
      for (int u = 0; u < 9; ++u) D[(3 * i + u / 3) * m + 3 * j + u % 3] = s[u];
    }
  }
  __syncthreads();
  for (int k = 0; k < m; ++k) {
    if (t == 0) inverse = 1.f / D[k * m + k];
    if (t < m) col[t] = D[t * m + k];
    __syncthreads();
    if (t < m) row[t] = t == k ? inverse : D[k * m + t] * inverse;
    __syncthreads();
    for (int i = warp; i < m; i += kWarps) {
      float const f = col[i];
      for (int j = lane; j < m; j += 32) {
        float& d = D[i * m + j];
        d = i == k ? row[j] : j == k ? -f * inverse : d - f * row[j];
      }
    }
    __syncthreads();
  }
  float* const out = q.patch + size_t(q.patchSize) * g;
  for (int i = warp; i < m; i += kWarps) {
    for (int j = lane; j <= i; j += 32) out[Packed(i, j)] = D[i * m + j];
  }
}

// The coarse matrix and its inverse. Each group works on the six rows of each of its coarse nodes.
__global__ __launch_bounds__(kThreads) void InvertCoarse(TwoLevelProblem q) {
  extern __shared__ float memory[];
  auto grid = cooperative_groups::this_grid();
  int const t = threadIdx.x, g = blockIdx.x, first = q.start[g], rows = q.start[g + 1] - first, soft = q.soft[g];
  int const base = q.ptr[first], entries = q.ptr[first + rows] - base, nd = 6 * q.centres;
  float* const C = memory; // 12 x nd
  float* const F = C + 12 * nd; // of each block of the matrix its product with the modes of its column
  int* const place = (int*)(F + 18 * entries); // of each block: 2 * neighbour + whether its row is a stiff one
  int* const slot = place + entries; // of each coarse node: 0 when it is a neighbour, else -1
  int* const known = slot + q.centres; // the neighbours' coarse nodes
  __shared__ int neighbours;
  __shared__ float inverse, column[6];

  for (int e = t; e < 12 * nd; e += kThreads) C[e] = 0;
  if (t < q.centres) slot[t] = -1;
  __syncthreads();
  for (int i = 0; i < rows; ++i) {
    int const begin = q.ptr[first + i], count = q.ptr[first + i + 1] - begin;
    for (int k = (t + kThreads - (begin - base) % kThreads) % kThreads; k < count; k += kThreads) {
      int const j = q.idx[begin + k], e = begin - base + k;
      float const *a = q.val + 9 * size_t(begin) + 3 * k, *P = q.modes + 18 * size_t(j);
      for (int u = 0; u < 3; ++u) {
        for (int v = 0; v < 6; ++v) F[18 * e + 6 * u + v] = a[3 * u * count] * P[v] + a[3 * u * count + 1] * P[6 + v] + a[3 * u * count + 2] * P[12 + v];
      }
      place[e] = 2 * q.rowCentre[j] + (i < soft ? 0 : 1);
      slot[q.rowCentre[j]] = 0;
    }
  }
  __syncthreads();
  if (t == 0) {
    int found = 0;
    for (int c = 0; c < q.centres; ++c) {
      if (slot[c] == 0) known[found++] = c;
    }
    neighbours = found;
  }
  __syncthreads();
  // One thread an entry: sums over all blocks of the group in their order.
  for (int e = t; e < 72 * neighbours; e += kThreads) {
    int const own = e % 2, u = e / 2 % 6, v = e / 12 % 6, c = known[e / 72], wanted = 2 * c + own;
    float s = 0;
    for (int i = own ? soft : 0; i < (own ? rows : soft); ++i) {
      float const* P = q.modes + 18 * size_t(first + i) + u;
      float const p0 = P[0], p1 = P[6], p2 = P[12];
      for (int k = q.ptr[first + i] - base; k < q.ptr[first + i + 1] - base; ++k) {
        if (place[k] == wanted) s += p0 * F[18 * k + v] + p1 * F[18 * k + 6 + v] + p2 * F[18 * k + 12 + v];
      }
    }
    C[(6 * own + u) * nd + 6 * c + v] = s;
  }
  __syncthreads();
  int const mine = q.centre[2 * g], other = q.centre[2 * g + 1];
  bool const owner = q.owner[mine] == g;
  if (!owner) { // hands its part to the first group of the coarse node
    for (int e = t; e < 6 * nd; e += kThreads) q.pivots[size_t(6 * nd) * (q.centres + g) + e] = C[e];
  }
  grid.sync();
  if (owner) {
    for (int k = 1; k < q.share && q.centre[2 * (g + k)] == mine; ++k) {
      for (int e = t; e < 6 * nd; e += kThreads) C[e] += q.pivots[size_t(6 * nd) * (q.centres + g + k) + e];
      __syncthreads();
    }
  }
  if (t < 12) { // the unused unknowns of a node with one row, and a little more on the diagonal
    int const c = t < 6 ? mine : other;
    if (c >= 0) {
      float& d = C[t * nd + 6 * c + t % 6];
      d = d == 0.f ? 1.f : d * (1.f + 1e-6f);
    }
  }
  __syncthreads();
  // Block Gauss-Jordan elimination, six unknowns at a time.
  for (int c = 0; c < q.centres; ++c) {
    float* const row = q.pivots + size_t(6 * nd) * c;
    if (q.owner[c] == g) {
      float* const R = C + (c == mine ? 0 : 6 * nd);
      for (int k = 0; k < 6; ++k) {
        int const p = 6 * c + k;
        if (t < 6) column[t] = R[t * nd + p];
        if (t == 0) inverse = 1.f / R[k * nd + p];
        __syncthreads();
        for (int j = t; j < nd; j += kThreads) {
          float const v = j == p ? inverse : R[k * nd + j] * inverse;
          for (int u = 0; u < 6; ++u) {
            if (u != k) R[u * nd + j] = j == p ? -column[u] * inverse : R[u * nd + j] - column[u] * v;
          }
          R[k * nd + j] = v;
        }
        __syncthreads();
      }
      for (int e = t; e < 6 * nd; e += kThreads) row[e] = R[e];
    }
    grid.sync();
    for (int own = 0; own < 2; ++own) {
      int const e = own ? other : mine;
      if (e < 0 || e == c || (own == 0 && !owner)) continue;
      float* const R = C + 6 * nd * own;
      __shared__ float factor[36];
      if (t < 36) factor[t] = R[t / 6 * nd + 6 * c + t % 6];
      __syncthreads();
      for (int j = t; j < nd; j += kThreads) {
        float pivot[6];
        for (int w = 0; w < 6; ++w) pivot[w] = row[w * nd + j];
        bool const inside = j / 6 == c;
        for (int u = 0; u < 6; ++u) {
          float s = inside ? 0.f : R[u * nd + j];
          for (int w = 0; w < 6; ++w) s -= factor[6 * u + w] * pivot[w];
          R[u * nd + j] = s;
        }
      }
      __syncthreads();
    }
  }
  for (int own = 0; own < 2; ++own) {
    int const c = own ? other : mine;
    if (c < 0 || (own == 0 && !owner)) continue;
    for (int e = t; e < 6 * nd; e += kThreads) q.coarse[size_t(6 * nd) * c + e] = C[6 * nd * own + e];
  }
}

// The whole solve. Of an iteration's two halves the first ends with the sums that give the step
// length, the second with those that give the next direction.
__global__ __launch_bounds__(kThreads) void SolveTwoLevel(TwoLevelProblem q) {
  extern __shared__ float memory[];
  auto grid = cooperative_groups::this_grid();
  int const t = threadIdx.x, lane = t & 31, warp = t >> 5, g = blockIdx.x;
  int const first = q.start[g], rows = q.start[g + 1] - first, soft = q.soft[g], m = 3 * rows, nd = 6 * q.centres;
  int const base = q.ptr[first], entries = q.ptr[first + rows] - base;
  int const other = q.centre[2 * g + 1], own = other >= 0 ? 12 : 6; // coarse unknowns of this group
  float const* val = q.copyValues ? memory : q.val + 9 * size_t(base);
  int* const idx = (int*)(memory + (q.copyValues ? 9 * entries : 0));
  int* const ptr = idx + entries;
  float* const B = (float*)(ptr + rows + 1);
  float* const P = B + m * (m + 1) / 2;
  float* const C = P + 18 * rows;
  float* const rc = C + own * nd;
  int* const from = (int*)(rc + nd); // where the parts of P^T A p lie, share a coarse node
  float *x = (float*)(from + q.share * q.centres), *r = x + m, *z = r + m, *p = z + m, *Ap = p + m, *y = Ap + m; // y: m for the patch, then the coarse sums
  __shared__ float part[4][kWarps], drops[kWindow], total, before[2]; // before: r z of the last two iterations
  __shared__ int state; // 0 goes on, 1 converged, 2 broke down

  if (q.copyValues) {
    for (int k = t; k < 9 * entries; k += kThreads) memory[k] = q.val[9 * size_t(base) + k];
  }
  for (int k = t; k < entries; k += kThreads) idx[k] = 3 * q.idx[base + k];
  for (int k = t; k <= rows; k += kThreads) ptr[k] = q.ptr[first + k] - base;
  for (int k = t; k < m * (m + 1) / 2; k += kThreads) B[k] = q.patch[size_t(q.patchSize) * g + k];
  for (int k = t; k < 18 * rows; k += kThreads) P[k] = q.modes[18 * size_t(first) + k];
  for (int k = t; k < own * nd; k += kThreads) C[k] = q.coarse[size_t(k < 6 * nd ? q.centre[2 * g] : other - 1) * 6 * nd + k];
  for (int k = t; k < q.share * q.centres; k += kThreads) from[k] = k % q.share == 0 || q.centre[2 * q.owner[k / q.share]] == k / q.share ? Down(q, k / q.share, k % q.share) : -1;
  for (int k = t; k < m; k += kThreads) x[k] = p[k] = 0, z[k] = 0, r[k] = Ap[k] = q.b[3 * size_t(first) + k];
  if (t < nd) rc[t] = 0;
  if (t == 0) total = 0, before[0] = before[1] = 1, state = 0;
  if (t < kWindow) drops[t] = 0;
  __syncthreads();

  // Sums over the groups: one row of 160 places for each of them, five warps a row.
  static_assert(kMostGroups <= 160);
  float* const sumsA = q.sums;
  float* const sumsB = sumsA + kSumPlaces;
  // P^T of a vector of this group, for its one or two coarse nodes.
  auto const restrictTo = [&](float const* v) {
    if (warp < own) {
      int const u = warp % 6, begin = warp < 6 ? 0 : 3 * soft, end = warp < 6 ? 3 * soft : m;
      float s = 0;
      for (int k = begin + lane; k < end; k += 32) s += P[6 * k + u] * v[k];
      s = WarpSum(s);
      if (lane == 0) q.down[12 * g + warp] = s;
    }
  };
  // The total of a sum over the groups from what five warps have left in ``part``.
  auto const five = [&](float const* v) { return (v[0] + v[1]) + (v[2] + v[3]) + v[4]; };
  restrictTo(Ap);
  grid.sync();

  int iter = 0;
  __shared__ float error;
  for (;; ++iter) {
    // Second half: the step along p, then z = M^-1 r. At the start P^T b goes into the coarse residual.
    // All that comes from the other groups is asked for at once, since each answer takes a while.
    float pAp = t < q.groups && iter > 0 ? sumsA[t] : 0.f, below = 0;
    if (t < nd) {
      for (int e = 0; e < q.share; ++e) {
        int const at = from[q.share * (t / 6) + e];
        if (at >= 0) below += q.down[at + t % 6];
      }
    }
    if (warp < 5) {
      pAp = WarpSum(pAp);
      if (lane == 0) part[0][warp] = pAp;
    }
    __syncthreads();
    float const all = five(part[0]), alpha = iter == 0 ? -1.f : before[0] / all;
    if (t < nd) rc[t] -= alpha * below;
    if (t < m) {
      if (iter == 0) Ap[t] = 0;
      else x[t] += alpha * p[t], r[t] -= alpha * Ap[t];
    }
    if (t == 0 && iter > 0) {
      float const drop = alpha * before[0];
      total += drop, drops[iter % kWindow] = drop;
      if (!(all > 0) || !isfinite(alpha)) state = 2;
    }
    __syncthreads();
    // One warp a row: first the rows of the patch, then those of the coarse matrix.
    float mine[kMostPatchTurns]; // the part of r that this lane multiplies with
    for (int k = lane, e = 0; e < kMostPatchTurns; ++e, k += 32) mine[e] = k < m ? r[k] : 0.f;
    for (int job = warp; job < m + 2 * own; job += kWarps) {
      float s = 0;
      if (job < m) {
        for (int k = lane, e = 0; k < m; ++e, k += 32) s += B[Packed(job, k)] * mine[e];
      } else { // two warps for each of these rows
        int const row = (job - m) / 2;
        for (int k = 32 * ((job - m) % 2) + lane; k < nd; k += 64) s += C[row * nd + k] * rc[k];
      }
      s = WarpSum(s);
      if (lane == 0) y[job] = s;
    }
    __syncthreads();
    float rz = 0, rzOld = 0;
    if (t < m) {
      float s = y[t];
      float const* c = y + m + (t < 3 * soft ? 0 : 12);
      for (int u = 0; u < 6; ++u) s += P[6 * t + u] * (c[2 * u] + c[2 * u + 1]);
      rz = r[t] * s, rzOld = r[t] * z[t];
      z[t] = s, q.z[3 * size_t(first) + t] = s;
    }
    rz = WarpSum(rz), rzOld = WarpSum(rzOld);
    if (lane == 0) part[0][warp] = rz, part[1][warp] = rzOld;
    __syncthreads();
    if (warp < 2) {
      float const s = WarpSum(part[warp][lane]);
      if (lane == 0) sumsB[kSumPlaces * warp + g] = s;
    }
    grid.sync();

    // First half: A z, then the direction p and A p.
    float got[2] = {};
    if (warp < 5 && t < q.groups) got[0] = sumsB[t], got[1] = sumsB[kSumPlaces + t];
    for (int j = warp; j < rows; j += kWarps) {
      int const begin = ptr[j], count = ptr[j + 1] - begin;
      float const* row = val + 9 * begin;
      float s0 = 0, s1 = 0, s2 = 0;
      for (int k = lane; k < count; k += 32) {
        float const* v = q.z + idx[begin + k];
        float const u0 = v[0], u1 = v[1], u2 = v[2];
        float const *a0 = row + 3 * k, *a1 = a0 + 3 * count, *a2 = a1 + 3 * count;
        s0 += a0[0] * u0 + a0[1] * u1 + a0[2] * u2;
        s1 += a1[0] * u0 + a1[1] * u1 + a1[2] * u2;
        s2 += a2[0] * u0 + a2[1] * u1 + a2[2] * u2;
      }
      s0 = WarpSum(s0), s1 = WarpSum(s1), s2 = WarpSum(s2);
      if (lane < 3) y[3 * j + lane] = lane == 0 ? s0 : lane == 1 ? s1 : s2;
    }
    if (warp < 5) {
      got[0] = WarpSum(got[0]), got[1] = WarpSum(got[1]);
      if (lane == 0) part[0][warp] = got[0], part[1][warp] = got[1];
    }
    __syncthreads();
    float const now = five(part[0]), last = before[0], beta = iter == 0 ? 0.f : (now - five(part[1])) / last;
    float s = 0;
    if (t < m) {
      p[t] = z[t] + beta * p[t], Ap[t] = y[t] + beta * Ap[t];
      s = p[t] * Ap[t];
    }
    s = WarpSum(s);
    if (lane == 0) part[2][warp] = s;
    __syncthreads();
    if (t == 0) {
      float sum = 0;
      for (float const d : drops) sum += d;
      error = iter == 0 ? 1.f : sqrtf(sum / total);
      if (state == 0 && (now <= q.absolute || (iter >= kWindow && error < q.tolerance))) state = 1;
      if (!isfinite(now) || now < 0) state = 2;
      before[0] = now;
      if (iter == 0) before[1] = now;
    }
    restrictTo(Ap);
    if (warp == 1) {
      float const sum = WarpSum(part[2][lane]);
      if (lane == 0) sumsA[g] = sum;
    }
    __syncthreads();
    if (state != 0 || iter == q.maxIter) break;
    grid.sync();
  }
  if (t < m) q.x[3 * size_t(first) + t] = x[t];
  if (g == 0 && t == 0) *q.result = {iter, state, error, before[1], before[0], total};
}

} // namespace
} // namespace mochi::krylov
