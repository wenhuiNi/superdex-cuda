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
// See cuda_fused_pcg.h.

#include <mochi_core/linear_algebra/cuda/cuda_fused_pcg.h>

#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <mutex>
#include <vector>

namespace mochi::krylov {
namespace {

#define FUSED_PCG_CHECK(call)                                                                     \
  do {                                                                                            \
    cudaError_t const fusedError = (call);                                                        \
    if (fusedError != cudaSuccess) {                                                              \
      std::fprintf(stderr, "fused PCG: %s: %s\n", #call, cudaGetErrorString(fusedError));         \
      std::abort();                                                                               \
    }                                                                                             \
  } while (0)

// Sums of one iteration. Every iteration writes its own slot, so nothing has to be reset while the
// iterations are queued ahead of the host.
struct Sums {
  double pAp, rz, rzOld, zz;
};

struct Problem {
  int n;
  int const* ptr;
  int const* idx;
  float const* val;
  float* minv; // 6 numbers a row, symmetric
  float *x, *r, *z, *p[2], *Ap;
  Sums* sums; // slot 0 holds the start
  double relTol2, absTol2;
  bool abortIfNotSpd;
};

__device__ __forceinline__ bool Finished(Problem const& q, Sums const& last) {
  // A slot that was never written stays zero, which keeps later iterations idle as well.
  return !(last.zz > fmax(q.relTol2 * q.sums[0].zz, q.absTol2));
}

__device__ __forceinline__ float WarpSum(float v) {
  for (int s = 16; s > 0; s >>= 1) v += __shfl_xor_sync(0xffffffffu, v, s);
  return v;
}

// Adds one number a warp over the thread block and that total to global memory. Float inside the block
// and double between blocks: consumer GPUs run double at 1/64 of the float rate. One atomic a block:
// thousands of warps adding to the same address would queue up.
template <int kWarps, int kSums>
__device__ __forceinline__ void AddBlock(float (&shared)[3][kWarps], float const (&v)[kSums], double* const (&to)[kSums]) {
  if ((threadIdx.x & 31) == 0) {
    for (int k = 0; k < kSums; ++k) shared[k][threadIdx.x >> 5] = v[k];
  }
  __syncthreads();
  int const k = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (k < kSums) {
    float const total = WarpSum(lane < kWarps ? shared[k][lane] : 0.f);
    if (lane == 0) atomicAdd(to[k], double(total));
  }
}

constexpr int kNodeThreads = 512, kRowThreads = 256, kMaxRowGroups = 100000;

__device__ __forceinline__ void Precondition(float const* m, float const* r, float* z) {
  z[0] = m[0] * r[0] + m[1] * r[1] + m[2] * r[2];
  z[1] = m[1] * r[0] + m[3] * r[1] + m[4] * r[2];
  z[2] = m[2] * r[0] + m[4] * r[1] + m[5] * r[2];
}

// One thread a node: inverse of the diagonal block, first residual and its sums.
__global__ void Setup(Problem q, float const* b) {
  float rz = 0, zz = 0;
  int const i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < q.n) {
    int const begin = q.ptr[i], count = q.ptr[i + 1] - begin;
    float const* row = q.val + 9 * begin;
    double a = 0, c = 0, d = 0, e = 0, f = 0, g = 0;
    for (int k = 0; k < count; ++k) {
      if (q.idx[begin + k] == i) { // may come in several pieces
        a += row[3 * k], c += row[3 * k + 1], d += row[3 * k + 2];
        e += row[3 * count + 3 * k + 1], f += row[3 * count + 3 * k + 2];
        g += row[6 * count + 3 * k + 2];
      }
    }
    double const A = e * g - f * f, B = d * f - c * g, C = c * f - d * e;
    double const inv = 1.0 / (a * A + c * B + d * C);
    float* m = q.minv + 6 * i;
    m[0] = A * inv, m[1] = B * inv, m[2] = C * inv;
    m[3] = (a * g - d * d) * inv, m[4] = (c * d - a * f) * inv, m[5] = (a * e - c * c) * inv;
    float r[3], z[3];
    for (int k = 0; k < 3; ++k) r[k] = b[3 * i + k];
    Precondition(m, r, z);
    for (int k = 0; k < 3; ++k) {
      q.x[3 * i + k] = 0, q.r[3 * i + k] = r[k], q.z[3 * i + k] = z[k];
      q.p[0][3 * i + k] = q.p[1][3 * i + k] = 0;
      rz += r[k] * z[k], zz += z[k] * z[k];
    }
  }
  __shared__ float shared[3][kNodeThreads / 32];
  AddBlock(shared, {WarpSum(rz), WarpSum(zz)}, {&q.sums[0].rz, &q.sums[0].zz});
}

// One warp a block row, one lane a block. The direction p = z + beta p is formed while it is read,
// which saves a kernel; it is written to the other of two buffers.
__global__ void Multiply(Problem q, int iter) {
  Sums const& last = q.sums[iter - 1];
  if (Finished(q, last)) return;
  float const beta = iter == 1 ? 0.f : float((last.rz - last.rzOld) / q.sums[iter - 2].rz);
  float const* pOld = q.p[iter & 1];
  float* pNew = q.p[(iter + 1) & 1];
  int const lane = threadIdx.x & 31;
  int const stride = gridDim.x * (blockDim.x >> 5);
  float pAp = 0;
  for (int i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); i < q.n; i += stride) {
    int const begin = q.ptr[i], count = q.ptr[i + 1] - begin;
    float const* row = q.val + 9 * begin;
    float s0 = 0, s1 = 0, s2 = 0;
    for (int k = lane; k < count; k += 32) {
      int const j = 3 * q.idx[begin + k];
      float const u = q.z[j] + beta * pOld[j], v = q.z[j + 1] + beta * pOld[j + 1],
                  w = q.z[j + 2] + beta * pOld[j + 2];
      float const *a = row + 3 * k, *b = a + 3 * count, *c = b + 3 * count;
      s0 += a[0] * u + a[1] * v + a[2] * w;
      s1 += b[0] * u + b[1] * v + b[2] * w;
      s2 += c[0] * u + c[1] * v + c[2] * w;
    }
    s0 = WarpSum(s0), s1 = WarpSum(s1), s2 = WarpSum(s2);
    if (lane < 3) {
      float const s = lane == 0 ? s0 : lane == 1 ? s1 : s2;
      float const p = q.z[3 * i + lane] + beta * pOld[3 * i + lane];
      pNew[3 * i + lane] = p, q.Ap[3 * i + lane] = s;
      pAp += p * s;
    }
  }
  __shared__ float shared[3][kRowThreads / 32];
  AddBlock(shared, {WarpSum(pAp)}, {&q.sums[iter].pAp});
}

// One thread a node: solution, residual, preconditioned residual and their sums.
__global__ void Update(Problem q, int iter) {
  Sums const& last = q.sums[iter - 1];
  if (Finished(q, last)) return;
  double const pAp = q.sums[iter].pAp;
  if (q.abortIfNotSpd && !(pAp > 0)) return;
  float const alpha = float(last.rz / pAp);
  float const* p = q.p[(iter + 1) & 1];
  float rz = 0, rzOld = 0, zz = 0;
  int const i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < q.n) {
    float r[3], z[3];
    for (int k = 0; k < 3; ++k) {
      q.x[3 * i + k] += alpha * p[3 * i + k];
      r[k] = q.r[3 * i + k] - alpha * q.Ap[3 * i + k];
      q.r[3 * i + k] = r[k];
      rzOld += r[k] * q.z[3 * i + k];
    }
    Precondition(q.minv + 6 * i, r, z);
    for (int k = 0; k < 3; ++k) {
      q.z[3 * i + k] = z[k];
      rz += r[k] * z[k], zz += z[k] * z[k];
    }
  }
  __shared__ float shared[3][kNodeThreads / 32];
  AddBlock(shared, {WarpSum(rz), WarpSum(iter > 1 ? rzOld : 0.f), WarpSum(zz)},
           {&q.sums[iter].rz, &q.sums[iter].rzOld, &q.sums[iter].zz});
}

// The whole solve in one launch. Each thread block keeps its rows of the matrix and of the vectors in
// shared memory; only z passes between blocks, through global memory. A p follows from A z by the
// recurrence A p = A z + beta A p, so an iteration needs two grid barriers.
constexpr size_t kGroupBytes = 96 * 1024;
constexpr int kGroupRows = 32, kGroupThreads = 1024;

__global__ void SolveInOneLaunch(Problem q, float const* b, int rowsPerGroup, int entriesPerGroup, bool copyValues, int maxIter) {
  extern __shared__ float memory[];
  auto grid = cooperative_groups::this_grid();
  int const t = threadIdx.x, lane = t & 31, warp = t >> 5;
  int const first = blockIdx.x * rowsPerGroup, rows = min(rowsPerGroup, q.n - first);
  int const base = q.ptr[first], entries = q.ptr[first + rows] - base;
  // Large systems leave the numbers of the matrix in global memory and keep the rest here.
  float const* val = copyValues ? memory : q.val + 9 * base;
  int* idx = (int*)(memory + (copyValues ? 9 * entriesPerGroup : 0));
  int* ptr = idx + entriesPerGroup;
  float* minv = (float*)(ptr + rowsPerGroup + 1);
  float *x = minv + 6 * rowsPerGroup, *r = x + 3 * rowsPerGroup, *z = r + 3 * rowsPerGroup;
  float *p = z + 3 * rowsPerGroup, *Ap = p + 3 * rowsPerGroup;
  __shared__ float part[3][kGroupThreads / 32], alphaBeta[2];
  __shared__ bool stop;

  if (copyValues) {
    for (int k = t; k < 9 * entries; k += kGroupThreads) memory[k] = q.val[9 * base + k];
  }
  for (int k = t; k < entries; k += kGroupThreads) idx[k] = q.idx[base + k];
  for (int k = t; k <= rows; k += kGroupThreads) ptr[k] = q.ptr[first + k] - base;
  float rz = 0, zz = 0;
  int const i = t, g = 3 * (first + t);
  bool const owner = t < rows;
  if (owner) {
    for (int k = 0; k < 6; ++k) minv[6 * i + k] = q.minv[2 * g + k];
    for (int k = 0; k < 3; ++k) {
      x[3 * i + k] = 0, p[3 * i + k] = 0, Ap[3 * i + k] = 0, r[3 * i + k] = b[g + k];
      z[3 * i + k] = q.z[g + k];
    }
  }
  __syncthreads();

  int iter = 1;
  for (; iter <= maxIter; ++iter) {
    if (t == 0) {
      Sums const last = q.sums[iter - 1];
      stop = Finished(q, last);
      alphaBeta[1] = iter == 1 ? 0.f : float((last.rz - last.rzOld) / q.sums[iter - 2].rz);
    }
    __syncthreads();
    if (stop) break;
    float const beta = alphaBeta[1];
    float pAp = 0;
    for (int j = warp; j < rows; j += kGroupThreads / 32) {
      int const begin = ptr[j], count = ptr[j + 1] - begin;
      float const* row = val + 9 * begin;
      float s0 = 0, s1 = 0, s2 = 0;
      for (int k = lane; k < count; k += 32) {
        float const* v = q.z + 3 * idx[begin + k];
        float const u0 = v[0], u1 = v[1], u2 = v[2];
        float const *a0 = row + 3 * k, *a1 = a0 + 3 * count, *a2 = a1 + 3 * count;
        s0 += a0[0] * u0 + a0[1] * u1 + a0[2] * u2;
        s1 += a1[0] * u0 + a1[1] * u1 + a1[2] * u2;
        s2 += a2[0] * u0 + a2[1] * u1 + a2[2] * u2;
      }
      s0 = WarpSum(s0), s1 = WarpSum(s1), s2 = WarpSum(s2);
      if (lane < 3) {
        float const s = lane == 0 ? s0 : lane == 1 ? s1 : s2;
        int const k = 3 * j + lane;
        p[k] = z[k] + beta * p[k], Ap[k] = s + beta * Ap[k];
        pAp += p[k] * Ap[k];
      }
    }
    AddBlock(part, {WarpSum(pAp)}, {&q.sums[iter].pAp});
    grid.sync();
    if (t == 0) alphaBeta[0] = float(q.sums[iter - 1].rz / q.sums[iter].pAp);
    __syncthreads();
    float const alpha = alphaBeta[0];
    rz = 0, zz = 0;
    float rzOld = 0;
    if (owner) {
      float rNew[3], zNew[3];
      for (int k = 0; k < 3; ++k) {
        x[3 * i + k] += alpha * p[3 * i + k];
        rNew[k] = r[3 * i + k] -= alpha * Ap[3 * i + k];
        rzOld += rNew[k] * z[3 * i + k];
      }
      Precondition(minv + 6 * i, rNew, zNew);
      for (int k = 0; k < 3; ++k) {
        z[3 * i + k] = q.z[g + k] = zNew[k];
        rz += rNew[k] * zNew[k], zz += zNew[k] * zNew[k];
      }
    }
    AddBlock(part, {WarpSum(rz), WarpSum(iter > 1 ? rzOld : 0.f), WarpSum(zz)},
             {&q.sums[iter].rz, &q.sums[iter].rzOld, &q.sums[iter].zz});
    grid.sync();
  }
  if (owner) {
    for (int k = 0; k < 3; ++k) q.x[g + k] = x[3 * i + k];
  }
}

template <typename T>
struct Buffer {
  T* device = nullptr;
  T* host = nullptr; // pinned
  size_t size = 0;

  void Reserve(size_t n) {
    if (n <= size) return;
    if (size) {
      FUSED_PCG_CHECK(cudaFree(device));
      FUSED_PCG_CHECK(cudaFreeHost(host));
    }
    size = n + n / 2;
    FUSED_PCG_CHECK(cudaMalloc((void**)&device, size * sizeof(T)));
    FUSED_PCG_CHECK(cudaMallocHost((void**)&host, size * sizeof(T)));
  }
  void Send(size_t n, cudaStream_t s) {
    FUSED_PCG_CHECK(cudaMemcpyAsync(device, host, n * sizeof(T), cudaMemcpyHostToDevice, s));
  }
};

// The first iteration of [from, to] that ends the solve, or `to` when none does.
FusedPcgStatus Judge(Sums const* sums, int from, int to, Problem const& q, FusedPcgParams const& params) {
  double const start = sums[0].zz, limit = std::max(q.relTol2 * start, q.absTol2);
  double const diverged = params.relDivTol * params.relDivTol * start;
  FusedPcgStatus out{to, 0, 0, 1};
  for (int i = from; i <= to && out.outcome == 1; ++i) {
    bool const notSpd = i > 0 && params.abortIfNotSpd && !(sums[i].pAp > 0);
    if (notSpd || !std::isfinite(sums[i].zz) || sums[i].zz > diverged) out.outcome = 2, out.iterations = i;
    else if (sums[i].zz <= limit) out.outcome = 0, out.iterations = i;
  }
  double const zz = sums[out.iterations].zz;
  out.residualNorm = std::sqrt(zz), out.relativeResidualNorm = start > 0 ? std::sqrt(zz / start) : 0.0;
  return out;
}

double MicrosecondsSince(std::chrono::steady_clock::time_point began) {
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - began).count();
}

} // namespace
} // namespace mochi::krylov

#include "cuda_two_level.cuh"

namespace mochi::krylov {

struct FusedPcgSystem::Context {
  static constexpr int kBurst = 24;
  cudaStream_t stream{};
  cudaEvent_t events[2]{};
  Buffer<int> ptr, idx;
  Buffer<float> val, rhs, x, work;
  Buffer<Sums> sums;
  Buffer<TwoLevelResult> result;

  Context() {
    FUSED_PCG_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (auto& e : events) FUSED_PCG_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  }
};

namespace {
std::mutex& TimesMutex() {
  static auto* const mutex = new std::mutex;
  return *mutex;
}
FusedPcgTimes& Times() {
  static FusedPcgTimes times;
  return times;
}
} // namespace
void AddFusedTimes(FusedPcgTimes const& more) {
  std::scoped_lock const lock(TimesMutex());
  FusedPcgTimes& t = Times();
  t.gatherUs += more.gatherUs, t.fillUs += more.fillUs, t.uploadUs += more.uploadUs, t.solveUs += more.solveUs;
  t.solves += more.solves, t.rows += more.rows, t.blocks += more.blocks, t.iterations += more.iterations;
  t.coarseSolves += more.coarseSolves, t.builds += more.builds;
  t.layoutUs += more.layoutUs, t.buildUs += more.buildUs, t.iterateUs += more.iterateUs;
  for (int k = 0; k < 3; ++k) {
    t.kindUs[k] += more.kindUs[k], t.kindCount[k] += more.kindCount[k], t.kindEntries[k] += more.kindEntries[k];
  }
}
FusedPcgTimes TakeFusedTimes(bool clear) {
  std::scoped_lock const lock(TimesMutex());
  FusedPcgTimes const out = Times();
  if (clear) {
    Times() = {};
  }
  return out;
}
namespace {
std::atomic<int> profile{-1}; // -1: not asked yet
} // namespace
bool FusedProfile() {
  int on = profile.load(std::memory_order_relaxed);
  if (on < 0) {
    on = std::getenv("SDX_PROFILE") != nullptr;
    profile.store(on, std::memory_order_relaxed);
  }
  return on != 0;
}
void SetFusedProfile(bool on) {
  profile.store(on, std::memory_order_relaxed);
}

bool UseCudaFusedPCG() {
  static bool const use = std::getenv("SDX_STOCK_CUDA") == nullptr;
  return use;
}

namespace {
// Never destroyed: the CUDA runtime may be gone when the program ends.
std::mutex& PoolMutex() {
  static auto* const mutex = new std::mutex;
  return *mutex;
}
std::vector<FusedPcgSystem::Context*>& Pool() {
  static auto* const pool = new std::vector<FusedPcgSystem::Context*>;
  return *pool;
}
} // namespace

FusedPcgSystem::FusedPcgSystem(int rows, int count) : blockRows(rows), blocks(count) {
  {
    std::scoped_lock const lock(PoolMutex());
    if (!Pool().empty()) _context = Pool().back(), Pool().pop_back();
  }
  if (!_context) _context = new Context;
  Context& c = *_context;
  c.ptr.Reserve(rows + 1), c.idx.Reserve(count), c.val.Reserve(9 * size_t(count));
  c.rhs.Reserve(3 * rows), c.x.Reserve(3 * rows), c.work.Reserve(24 * size_t(rows));
  rowPtr = c.ptr.host, colIdx = c.idx.host, values = c.val.host, b = c.rhs.host;
}

FusedPcgSystem::~FusedPcgSystem() {
  std::scoped_lock const lock(PoolMutex());
  Pool().push_back(_context);
}

FusedPcgStatus CudaFusedPCG(
    int n, int const* rowPtr, int const* colIdx, float const* values, float const* b, float* x, FusedPcgParams const& params) {
  size_t const blocks = rowPtr[n];
  FusedPcgSystem system(n, int(blocks));
  std::memcpy(system.rowPtr, rowPtr, (n + 1) * sizeof(int));
  std::memcpy(system.colIdx, colIdx, blocks * sizeof(int));
  std::memcpy(system.values, values, 9 * blocks * sizeof(float));
  std::memcpy(system.b, b, 3 * size_t(n) * sizeof(float));
  return system.Solve(x, params);
}

FusedPcgStatus FusedPcgSystem::Solve(float* x, FusedPcgParams const& params) {
  Context& c = *_context;
  int const n = blockRows, maxIter = params.maxIter;
  if (twoLevel) {
    if (auto const status = SolveTwoLevel(x, params)) return *status;
  }
  c.sums.Reserve(maxIter + 1);
  auto const began = std::chrono::steady_clock::now();
  c.ptr.Send(n + 1, c.stream), c.idx.Send(blocks, c.stream);
  c.val.Send(9 * size_t(blocks), c.stream), c.rhs.Send(3 * n, c.stream);
  FUSED_PCG_CHECK(cudaMemsetAsync(c.sums.device, 0, (maxIter + 1) * sizeof(Sums), c.stream));
  if (FusedProfile()) {
    FUSED_PCG_CHECK(cudaStreamSynchronize(c.stream));
    FusedPcgTimes t;
    t.uploadUs = MicrosecondsSince(began);
    t.solves = 1, t.rows = n, t.blocks = blocks;
    AddFusedTimes(t);
  }

  Problem q{};
  q.n = n, q.ptr = c.ptr.device, q.idx = c.idx.device, q.val = c.val.device, q.x = c.x.device;
  float* w = c.work.device;
  q.minv = w, q.r = w + 6 * n, q.z = w + 9 * n, q.p[0] = w + 12 * n, q.p[1] = w + 15 * n;
  q.Ap = w + 18 * n, q.sums = c.sums.device;
  q.relTol2 = params.relTol * params.relTol, q.absTol2 = params.absTol * params.absTol;
  q.abortIfNotSpd = params.abortIfNotSpd;

  int const nodeGroups = (n + kNodeThreads - 1) / kNodeThreads;
  int const rowGroups = std::min(kMaxRowGroups, (n + kRowThreads / 32 - 1) / (kRowThreads / 32));
  Setup<<<nodeGroups, kNodeThreads, 0, c.stream>>>(q, c.rhs.device);

  if (!params.abortIfNotSpd && params.singleLaunch) {
    int device = 0, sms = 0, perSm = 0;
    FUSED_PCG_CHECK(cudaGetDevice(&device));
    FUSED_PCG_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    int const rowsPerGroup = std::max(kGroupRows, (n + sms - 1) / sms), groups = (n + rowsPerGroup - 1) / rowsPerGroup;
    int entries = 0;
    for (int g = 0; g < groups; ++g) {
      entries = std::max(entries, rowPtr[std::min(n, (g + 1) * rowsPerGroup)] - rowPtr[g * rowsPerGroup]);
    }
    size_t const small = 4 * (size_t(entries) + 22 * size_t(rowsPerGroup) + 1), large = small + 36 * size_t(entries);
    bool copyValues = large <= kGroupBytes;
    size_t const bytes = copyValues ? large : small;
    if (bytes <= kGroupBytes && rowsPerGroup <= kGroupThreads) {
      FUSED_PCG_CHECK(cudaFuncSetAttribute(SolveInOneLaunch, cudaFuncAttributeMaxDynamicSharedMemorySize, int(kGroupBytes)));
      FUSED_PCG_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, SolveInOneLaunch, kGroupThreads, bytes));
    }
    if (groups <= perSm * sms) {
      float const* rhs = c.rhs.device;
      int limit = maxIter;
      void* args[] = {&q, &rhs, const_cast<int*>(&rowsPerGroup), &entries, &copyValues, &limit};
      FUSED_PCG_CHECK(cudaLaunchCooperativeKernel((void const*)SolveInOneLaunch, dim3(groups), dim3(kGroupThreads), args, bytes, c.stream));
      FUSED_PCG_CHECK(cudaMemcpyAsync(c.sums.host, c.sums.device, (maxIter + 1) * sizeof(Sums), cudaMemcpyDeviceToHost, c.stream));
      FUSED_PCG_CHECK(cudaMemcpyAsync(c.x.host, c.x.device, 3 * size_t(n) * sizeof(float), cudaMemcpyDeviceToHost, c.stream));
      FUSED_PCG_CHECK(cudaStreamSynchronize(c.stream));
      std::memcpy(x, c.x.host, 3 * size_t(n) * sizeof(float));
      return Judge(c.sums.host, 0, maxIter, q, params);
    }
  }

  // The next burst is queued before the sums of the last one are looked at, so the GPU never waits.
  Sums const* sums = c.sums.host;
  auto const launch = [&](int first, int last, int which) {
    for (int i = first; i <= last; ++i) {
      Multiply<<<rowGroups, kRowThreads, 0, c.stream>>>(q, i);
      Update<<<nodeGroups, kNodeThreads, 0, c.stream>>>(q, i);
    }
    int const from = first == 1 ? 0 : first;
    FUSED_PCG_CHECK(cudaMemcpyAsync(
        c.sums.host + from, c.sums.device + from, (last + 1 - from) * sizeof(Sums), cudaMemcpyDeviceToHost, c.stream));
    FUSED_PCG_CHECK(cudaEventRecord(c.events[which], c.stream));
  };
  FusedPcgStatus out{maxIter, 0, 0, 1};
  int checked = 0, queued = std::min(maxIter, Context::kBurst), which = 0;
  launch(1, queued, which);
  for (bool done = false; !done && checked < maxIter;) {
    int const end = queued;
    if (queued < maxIter) {
      int const next = std::min(maxIter, queued + Context::kBurst);
      launch(queued + 1, next, which ^ 1);
      queued = next;
    }
    FUSED_PCG_CHECK(cudaEventSynchronize(c.events[which]));
    which ^= 1;
    FusedPcgStatus const seen = Judge(sums, checked == 0 ? 0 : checked + 1, end, q, params);
    done = seen.outcome != 1;
    out = seen;
    checked = end;
  }
  FUSED_PCG_CHECK(cudaMemcpyAsync(c.x.host, c.x.device, 3 * size_t(n) * sizeof(float), cudaMemcpyDeviceToHost, c.stream));
  FUSED_PCG_CHECK(cudaStreamSynchronize(c.stream));
  std::memcpy(x, c.x.host, 3 * size_t(n) * sizeof(float));
  return out;
}

int MostPatches() {
  static int const count = [] {
    int device = 0, sms = 0;
    FUSED_PCG_CHECK(cudaGetDevice(&device));
    FUSED_PCG_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    return std::min(sms, kMostGroups);
  }();
  return count;
}

struct TwoLevelMemory {
  // On the GPU only.
  struct Numbers {
    float* at = nullptr;
    size_t size = 0;
    void Reserve(size_t n) {
      if (n <= size) return;
      if (at) FUSED_PCG_CHECK(cudaFree(at));
      FUSED_PCG_CHECK(cudaMalloc((void**)&at, n * sizeof(float)));
      size = n;
    }
  };
  Buffer<int> tables;
  Buffer<float> modes;
  Numbers patch, coarse, pivots, sums, down;
  bool hasTables = false;
};

void TwoLevelRelease::operator()(TwoLevelMemory* memory) const {
  auto const release = [](auto& buffer) {
    if (buffer.size == 0) return;
    FUSED_PCG_CHECK(cudaFree(buffer.device));
    FUSED_PCG_CHECK(cudaFreeHost(buffer.host));
  };
  release(memory->tables), release(memory->modes);
  for (auto* numbers : {&memory->patch, &memory->coarse, &memory->pivots, &memory->sums, &memory->down}) {
    if (numbers->at) FUSED_PCG_CHECK(cudaFree(numbers->at));
  }
  delete memory;
}

std::optional<FusedPcgStatus> FusedPcgSystem::SolveTwoLevel(float* x, FusedPcgParams const& params) {
  Context& c = *_context;
  PatchLayout const& layout = twoLevel->layout;
  int const n = blockRows, groups = layout.groups, nd = 6 * layout.centres;
  int mostEntries = 0, floats[2] = {}; // shared memory without and with a copy of the matrix's values
  for (int g = 0; g < groups; ++g) {
    int const rows = layout.start[g + 1] - layout.start[g], entries = rowPtr[layout.start[g + 1]] - rowPtr[layout.start[g]];
    mostEntries = std::max(mostEntries, entries);
    for (int copy = 0; copy < 2; ++copy) {
      floats[copy] = std::max(floats[copy], SolveFloats(rows, entries, layout.centres, layout.share, layout.centre[2 * g + 1] >= 0, copy == 1));
    }
  }
  bool const copyValues = 4 * size_t(floats[1]) <= kGroupBytes;
  size_t const solveBytes = 4 * size_t(floats[copyValues]), coarseBytes = 4 * size_t(CoarseFloats(mostEntries, layout.centres));
  size_t const patchBytes = 4 * size_t(PatchFloats(layout.mostRows));
  bool const fits = std::max({solveBytes, coarseBytes, patchBytes}) <= kGroupBytes && groups <= MostPatches() &&
      3 * layout.mostRows <= 32 * kMostPatchTurns && nd <= kThreads;
  if (!fits) return {};
  static bool const ready = [] {
    for (void const* kernel : {(void const*)InvertPatches, (void const*)InvertCoarse, (void const*)krylov::SolveTwoLevel}) {
      FUSED_PCG_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(kGroupBytes)));
    }
    return true;
  }();
  (void)ready;

  auto const began = std::chrono::steady_clock::now();
  if (!twoLevel->memory) twoLevel->memory.reset(new TwoLevelMemory);
  TwoLevelMemory& memory = *twoLevel->memory;
  int const patchSize = 3 * layout.mostRows * (3 * layout.mostRows + 1) / 2;
  if (!memory.hasTables) {
    memory.tables.Reserve(groups + 1 + groups + 2 * size_t(groups) + n + layout.centres), memory.modes.Reserve(18 * size_t(n));
    int* to = memory.tables.host;
    for (auto const* from : {&layout.start, &layout.soft, &layout.centre, &layout.rowCentre, &layout.owner}) to = std::copy(from->begin(), from->end(), to);
    memory.tables.Send(to - memory.tables.host, c.stream);
    memory.patch.Reserve(size_t(patchSize) * groups), memory.coarse.Reserve(size_t(nd) * nd);
    memory.pivots.Reserve(size_t(6 * nd) * (layout.centres + groups));
    memory.sums.Reserve(3 * kSumPlaces), memory.down.Reserve(12 * size_t(groups));
    memory.hasTables = true;
  }
  c.result.Reserve(1);
  c.ptr.Send(n + 1, c.stream), c.idx.Send(blocks, c.stream);
  c.val.Send(9 * size_t(blocks), c.stream), c.rhs.Send(3 * n, c.stream);

  TwoLevelProblem q{};
  q.n = n, q.groups = groups, q.centres = layout.centres, q.share = layout.share;
  q.ptr = c.ptr.device, q.idx = c.idx.device, q.val = c.val.device, q.b = c.rhs.device;
  q.start = memory.tables.device, q.soft = q.start + groups + 1, q.centre = q.soft + groups;
  q.rowCentre = q.centre + 2 * groups, q.owner = q.rowCentre + n;
  q.modes = memory.modes.device, q.patch = memory.patch.at, q.patchSize = patchSize;
  q.coarse = memory.coarse.at, q.pivots = memory.pivots.at, q.sums = memory.sums.at, q.down = memory.down.at;
  q.z = c.work.device, q.x = c.x.device, q.result = c.result.device;
  q.tolerance = float(params.energyTol), q.absolute = float(params.absTol * params.absTol);
  q.maxIter = params.maxIter, q.copyValues = copyValues;
  void* args[] = {&q};
  FusedPcgTimes t;
  bool const profile = FusedProfile();
  if (profile) {
    FUSED_PCG_CHECK(cudaStreamSynchronize(c.stream));
    t.uploadUs = MicrosecondsSince(began), t.solves = t.coarseSolves = 1, t.rows = n, t.blocks = blocks;
  }
  if (!twoLevel->modes.empty()) {
    auto const buildBegan = std::chrono::steady_clock::now();
    std::copy(twoLevel->modes.begin(), twoLevel->modes.end(), memory.modes.host);
    memory.modes.Send(18 * size_t(n), c.stream);
    FUSED_PCG_CHECK(cudaLaunchKernel((void const*)InvertPatches, dim3(groups), dim3(kThreads), args, patchBytes, c.stream));
    FUSED_PCG_CHECK(cudaLaunchCooperativeKernel((void const*)InvertCoarse, dim3(groups), dim3(kThreads), args, coarseBytes, c.stream));
    twoLevel->modes.clear(), twoLevel->solves = twoLevel->fresh = twoLevel->excess = 0;
    if (profile) {
      FUSED_PCG_CHECK(cudaStreamSynchronize(c.stream));
      t.buildUs = MicrosecondsSince(buildBegan), t.builds = 1;
    }
  }
  auto const solveBegan = std::chrono::steady_clock::now();
  FUSED_PCG_CHECK(cudaLaunchCooperativeKernel((void const*)krylov::SolveTwoLevel, dim3(groups), dim3(kThreads), args, solveBytes, c.stream));
  FUSED_PCG_CHECK(cudaMemcpyAsync(c.result.host, c.result.device, sizeof(TwoLevelResult), cudaMemcpyDeviceToHost, c.stream));
  FUSED_PCG_CHECK(cudaMemcpyAsync(c.x.host, c.x.device, 3 * size_t(n) * sizeof(float), cudaMemcpyDeviceToHost, c.stream));
  FUSED_PCG_CHECK(cudaStreamSynchronize(c.stream));
  if (profile) {
    t.iterateUs = MicrosecondsSince(solveBegan);
    AddFusedTimes(t);
  }
  TwoLevelResult const& result = *c.result.host;
  twoLevel->Count(result.iterations, result.state == 2);
  if (result.state == 2) return {}; // Solve goes on with the plain preconditioner
  std::memcpy(x, c.x.host, 3 * size_t(n) * sizeof(float));
  return FusedPcgStatus{
      result.iterations,
      std::sqrt(double(result.last)),
      result.start > 0 ? std::sqrt(double(result.last) / result.start) : 0.0,
      result.state == 1 ? 0 : 1};
}

} // namespace mochi::krylov
