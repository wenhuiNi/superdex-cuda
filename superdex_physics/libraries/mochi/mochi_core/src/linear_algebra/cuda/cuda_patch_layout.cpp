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
// See cuda_two_level.h.

#include <mochi_core/linear_algebra/cuda/cuda_two_level.h>

#include <algorithm>
#include <cmath>
#include <numeric>

namespace mochi::krylov {
namespace {

// The direction in which the nodes [begin, end) reach farthest.
void LongestAxis(int const* begin, int const* end, float const* place, float (&axis)[3]) {
  double mean[3] = {}, c[3][3] = {};
  for (int const* i = begin; i != end; ++i) {
    for (int k = 0; k < 3; ++k) mean[k] += place[3 * *i + k];
  }
  for (double& m : mean) m /= double(end - begin);
  for (int const* i = begin; i != end; ++i) {
    double d[3];
    for (int k = 0; k < 3; ++k) d[k] = place[3 * *i + k] - mean[k];
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) c[a][b] += d[a] * d[b];
    }
  }
  int most = 0;
  for (int k = 1; k < 3; ++k) {
    if (c[k][k] > c[most][most]) most = k;
  }
  double v[3] = {c[0][most], c[1][most], c[2][most]};
  for (int step = 0; step < 24; ++step) {
    double w[3] = {}, size = 0;
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) w[a] += c[a][b] * v[b];
      size += w[a] * w[a];
    }
    if (!(size > 0)) break;
    for (int a = 0; a < 3; ++a) v[a] = w[a] / std::sqrt(size);
  }
  for (int k = 0; k < 3; ++k) axis[k] = float(v[k]);
}

// Reorders the nodes [begin, end) so that ``parts`` pieces of even size lie one after another, and
// appends the end of each piece, counted from ``first``.
void Cut(int* first, int* begin, int* end, int parts, float const* place, std::vector<int>& ends) {
  if (parts <= 1) {
    ends.push_back(int(end - first));
    return;
  }
  float axis[3];
  LongestAxis(begin, end, place, axis);
  auto const along = [&](int i) { return axis[0] * place[3 * i] + axis[1] * place[3 * i + 1] + axis[2] * place[3 * i + 2]; };
  int* const middle = begin + (end - begin) * (parts / 2) / parts;
  std::nth_element(begin, middle, end, [&](int a, int b) {
    float const u = along(a), v = along(b);
    return u != v ? u < v : a < b;
  });
  Cut(first, begin, middle, parts / 2, place, ends);
  Cut(first, middle, end, parts - parts / 2, place, ends);
}

// Computing a preconditioner takes as long as this many iterations.
int constexpr kBuild = 70;

} // namespace

void TwoLevel::Count(int iterations, bool brokeDown) {
  if (brokeDown) {
    excess = kBuild + 1;
  } else if (solves++ < kFresh) {
    fresh += iterations;
  } else {
    excess += std::max(0, iterations - fresh / kFresh);
  }
  // A solve that takes this long points to a contact that the preconditioner does not know.
  int constexpr kMany = 150;
  if (iterations > kMany) excess += iterations;
}

bool TwoLevel::IsWorn() const {
  int constexpr kMost = 24;
  return excess > kBuild || solves >= kMost;
}

PatchLayout MakePatchLayout(PatchNodes const& nodes, std::vector<float> const& place, int blockRows, int mostGroups, int leastRows, int share) {
  PatchLayout out;
  out.share = share;
  int soft = 0, stiffPairs = 0;
  for (auto const& body : nodes.soft) soft += int(body.size());
  for (auto const& body : nodes.stiff) stiffPairs += int(body.size() + 1) / 2;
  if (soft == 0) return out;
  // Coarse nodes of each soft body, in proportion to its nodes and at least one.
  int const wanted = std::max(1, std::min(mostGroups / share, (blockRows + leastRows * share - 1) / (leastRows * share)));
  if (int(nodes.soft.size()) > wanted || stiffPairs > wanted * share) return out;
  std::vector<int> count(nodes.soft.size(), 1);
  for (int left = wanted - int(count.size()); left > 0; --left) { // to the body with the largest patches
    size_t most = 0;
    for (size_t k = 1; k < count.size(); ++k) {
      if (nodes.soft[k].size() * size_t(count[most]) > nodes.soft[most].size() * size_t(count[k])) most = k;
    }
    ++count[most];
  }
  std::vector<std::vector<int>> rows; // of each group
  for (size_t k = 0; k < count.size(); ++k) {
    std::vector<int> order = nodes.soft[k], ends;
    if (int(order.size()) < count[k] * share) return PatchLayout{};
    std::vector<int> coarse;
    Cut(order.data(), order.data(), order.data() + order.size(), count[k], place.data(), coarse);
    int from = 0;
    for (int const to : coarse) {
      Cut(order.data(), order.data() + from, order.data() + to, share, place.data(), ends);
      from = to;
    }
    from = 0;
    for (int const to : ends) {
      rows.emplace_back(order.begin() + from, order.begin() + to);
      std::sort(rows.back().begin(), rows.back().end());
      from = to;
    }
  }
  out.groups = int(rows.size());
  out.centres = out.groups / share;
  for (int g = 0; g < out.groups; ++g) {
    out.soft.push_back(int(rows[g].size()));
    out.centre.push_back(g / share), out.centre.push_back(-1);
    if (g % share == 0) out.owner.push_back(g);
  }
  // Rigid bodies and joints: two rows at a time behind the smallest patches.
  std::vector<int> bySize(out.groups);
  std::iota(bySize.begin(), bySize.end(), 0);
  std::stable_sort(bySize.begin(), bySize.end(), [&](int a, int b) { return rows[a].size() < rows[b].size(); });
  int next = 0;
  for (auto const& body : nodes.stiff) {
    for (size_t k = 0; k < body.size(); k += 2) {
      int const g = bySize[next++];
      rows[g].insert(rows[g].end(), body.begin() + k, body.begin() + std::min(body.size(), k + 2));
      out.centre[2 * g + 1] = out.centres++;
      out.owner.push_back(g);
    }
  }
  out.newRow.assign(blockRows, -1);
  out.start.push_back(0);
  for (int g = 0; g < out.groups; ++g) {
    for (size_t k = 0; k < rows[g].size(); ++k) {
      out.newRow[rows[g][k]] = int(out.rowCentre.size());
      out.rowCentre.push_back(out.centre[2 * g + (int(k) < out.soft[g] ? 0 : 1)]);
    }
    out.start.push_back(int(out.rowCentre.size()));
    out.mostRows = std::max(out.mostRows, int(rows[g].size()));
  }
  if (int(out.rowCentre.size()) != blockRows) return PatchLayout{}; // some rows belong to nothing
  return out;
}

std::vector<float> PatchModes(PatchLayout const& layout, std::vector<float> const& place, std::vector<float const*> const& turn) {
  int const n = int(layout.newRow.size());
  std::vector<double> mean(4 * size_t(layout.centres), 0.0), size(layout.centres, 0.0);
  auto const centreOf = [&](int row) { return layout.rowCentre[layout.newRow[row]]; };
  for (int i = 0; i < n; ++i) {
    if (!turn[i]) continue;
    double* m = &mean[4 * size_t(centreOf(i))];
    for (int k = 0; k < 3; ++k) m[k] += place[3 * size_t(i) + k];
    m[3] += 1;
  }
  for (int c = 0; c < layout.centres; ++c) {
    for (int k = 0; k < 3; ++k) mean[4 * size_t(c) + k] /= std::max(1.0, mean[4 * size_t(c) + 3]);
  }
  for (int i = 0; i < n; ++i) {
    if (!turn[i]) continue;
    for (int k = 0; k < 3; ++k) {
      double const d = place[3 * size_t(i) + k] - mean[4 * size_t(centreOf(i)) + k];
      size[centreOf(i)] += d * d;
    }
  }
  for (int c = 0; c < layout.centres; ++c) size[c] = std::sqrt(size[c] / std::max(1.0, mean[4 * size_t(c) + 3]));
  std::vector<float> out(18 * size_t(n), 0.f);
  std::vector<int> seen(layout.centres, 0);
  for (int row = 0; row < n; ++row) {
    // Rows without a place are three of the six unknowns of their coarse node themselves.
    if (turn[row]) continue;
    int const c = centreOf(row), at = 3 * seen[c]++;
    float* P = &out[18 * size_t(layout.newRow[row])];
    for (int k = 0; k < 3; ++k) P[6 * k + at + k] = 1;
  }
  for (int i = 0; i < n; ++i) {
    if (!turn[i]) continue;
    int const c = centreOf(i);
    float const* R = turn[i];
    float* P = &out[18 * size_t(layout.newRow[i])];
    double r[3];
    for (int k = 0; k < 3; ++k) r[k] = (place[3 * size_t(i) + k] - mean[4 * size_t(c) + k]) / std::max(1e-9, size[c]);
    double const world[3][6] = {{1, 0, 0, 0, r[2], -r[1]}, {0, 1, 0, -r[2], 0, r[0]}, {0, 0, 1, r[1], -r[0], 0}};
    for (int a = 0; a < 3; ++a) {
      for (int m = 0; m < 6; ++m) P[6 * a + m] = float(R[a] * world[0][m] + R[3 + a] * world[1][m] + R[6 + a] * world[2][m]);
    }
  }
  return out;
}

} // namespace mochi::krylov
