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
// Symmetric positive definite systems of 3x3 blocks for the tests of the fused conjugate gradient.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <random>
#include <utility>
#include <vector>

namespace mochi::test {

using Block = std::array<double, 9>;

/// Rows of 3x3 blocks in the layout of FusedPcgSystem: for a row of `count` blocks, three scalar rows
/// one after another, each over all blocks of the row.
struct BlockSystem {
  int n = 0;
  std::vector<int> ptr, idx;
  std::vector<float> values, b;

  [[nodiscard]] float At(int row, int k, int r, int c) const {
    int const begin = ptr[row], count = ptr[row + 1] - begin;
    return values[9 * size_t(begin) + 3 * size_t(count) * r + 3 * k + c];
  }

  /// A x in double.
  [[nodiscard]] std::vector<double> Apply(std::vector<double> const& x) const {
    std::vector<double> y(3 * size_t(n), 0.0);
    for (int row = 0; row < n; ++row) {
      for (int k = 0; k < ptr[row + 1] - ptr[row]; ++k) {
        int const col = idx[ptr[row] + k];
        for (int r = 0; r < 3; ++r) {
          for (int c = 0; c < 3; ++c) {
            y[3 * row + r] += double(At(row, k, r, c)) * x[3 * col + c];
          }
        }
      }
    }
    return y;
  }

  /// |b - A x| / |b|.
  [[nodiscard]] double RelativeResidual(std::vector<float> const& x) const {
    std::vector<double> const y = Apply(std::vector<double>(x.begin(), x.end()));
    double rr = 0, bb = 0;
    for (size_t k = 0; k < y.size(); ++k) {
      rr += (b[k] - y[k]) * (b[k] - y[k]), bb += double(b[k]) * b[k];
    }
    return std::sqrt(rr / bb);
  }

  /// The solution by plain conjugate gradient in double.
  [[nodiscard]] std::vector<float> Reference() const {
    size_t const size = 3 * size_t(n);
    std::vector<double> x(size, 0.0), r(b.begin(), b.end()), p = r;
    auto const dot = [&](std::vector<double> const& u, std::vector<double> const& v) {
      double s = 0;
      for (size_t k = 0; k < size; ++k) {
        s += u[k] * v[k];
      }
      return s;
    };
    double rr = dot(r, r);
    double const stop = 1e-24 * rr;
    for (int iter = 0; iter < 20000 && rr > stop; ++iter) {
      std::vector<double> const Ap = Apply(p);
      double const alpha = rr / dot(p, Ap);
      for (size_t k = 0; k < size; ++k) {
        x[k] += alpha * p[k], r[k] -= alpha * Ap[k];
      }
      double const next = dot(r, r);
      for (size_t k = 0; k < size; ++k) {
        p[k] = r[k] + next / rr * p[k];
      }
      rr = next;
    }
    return {x.begin(), x.end()};
  }

  /// The same matrix with the blocks of every row in another order and the diagonal block in two pieces.
  [[nodiscard]] BlockSystem ShuffledWithSplitDiagonal(unsigned seed) const {
    std::mt19937 random(seed);
    BlockSystem out;
    out.n = n, out.b = b, out.ptr.assign(1, 0);
    for (int row = 0; row < n; ++row) {
      std::vector<std::pair<int, Block>> blocks;
      for (int k = 0; k < ptr[row + 1] - ptr[row]; ++k) {
        Block block;
        for (int e = 0; e < 9; ++e) {
          block[e] = At(row, k, e / 3, e % 3);
        }
        int const col = idx[ptr[row] + k];
        if (col == row) {
          Block part;
          for (int e = 0; e < 9; ++e) {
            part[e] = 0.25 * block[e], block[e] -= float(part[e]);
          }
          blocks.emplace_back(col, part);
        }
        blocks.emplace_back(col, block);
      }
      std::shuffle(blocks.begin(), blocks.end(), random);
      out.Append(blocks);
    }
    return out;
  }

  void Append(std::vector<std::pair<int, Block>> const& blocks) {
    size_t const at = values.size(), count = blocks.size();
    values.resize(at + 9 * count);
    for (size_t k = 0; k < count; ++k) {
      idx.push_back(blocks[k].first);
      for (int e = 0; e < 9; ++e) {
        values[at + 3 * count * (e / 3) + 3 * k + e % 3] = float(blocks[k].second[e]);
      }
    }
    ptr.push_back(int(idx.size()));
  }
};

/// Unit masses on an nx x ny x nz grid, tied to their six neighbours by springs with a random
/// symmetric positive definite stiffness block each: the pattern and conditioning of a small elastic body.
[[nodiscard]] inline BlockSystem GridSystem(int nx, int ny, int nz, unsigned seed) {
  std::mt19937 random(seed);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  int const n = nx * ny * nz;
  std::vector<std::map<int, Block>> rows(n);
  auto const add = [&](int row, int col, Block const& block, double sign) {
    Block& to = rows[row][col];
    for (int e = 0; e < 9; ++e) {
      to[e] += sign * block[e];
    }
  };
  auto const node = [&](int x, int y, int z) { return (x * ny + y) * nz + z; };
  for (int i = 0; i < n; ++i) {
    add(i, i, Block{1, 0, 0, 0, 1, 0, 0, 0, 1}, 1.0);
  }
  for (int x = 0; x < nx; ++x) {
    for (int y = 0; y < ny; ++y) {
      for (int z = 0; z < nz; ++z) {
        int const i = node(x, y, z);
        for (int const j : {x + 1 < nx ? node(x + 1, y, z) : -1, y + 1 < ny ? node(x, y + 1, z) : -1, z + 1 < nz ? node(x, y, z + 1) : -1}) {
          if (j < 0) {
            continue;
          }
          // k (I + 0.2 S) with |S| <= 3 is positive definite.
          double const k = 10.0 * (1.5 + uniform(random));
          Block spring{};
          for (int r = 0; r < 3; ++r) {
            for (int c = r; c < 3; ++c) {
              spring[3 * r + c] = spring[3 * c + r] = k * ((r == c) + 0.2 * uniform(random));
            }
          }
          add(i, i, spring, 1.0), add(j, j, spring, 1.0), add(i, j, spring, -1.0), add(j, i, spring, -1.0);
        }
      }
    }
  }
  BlockSystem out;
  out.n = n, out.ptr.assign(1, 0), out.b.resize(3 * size_t(n));
  for (int i = 0; i < n; ++i) {
    out.Append({rows[i].begin(), rows[i].end()});
  }
  for (float& v : out.b) {
    v = float(uniform(random));
  }
  return out;
}

[[nodiscard]] inline double RelativeDifference(std::vector<float> const& a, std::vector<float> const& b) {
  double dd = 0, aa = 0;
  for (size_t k = 0; k < a.size(); ++k) {
    dd += (double(a[k]) - b[k]) * (double(a[k]) - b[k]), aa += double(a[k]) * a[k];
  }
  return std::sqrt(dd / aa);
}

} // namespace mochi::test
