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
// Contact points in bulk. Actor.get_contact_points_world() hands out one Python object a point,
// which is the larger part of a step for a reader that takes thousands of points, such as a tactile
// array. The functions here return the same numbers as blocks of memory for NumPy.

#include "pybind_include.h"

#include <nanobind/nanobind.h>

#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

using namespace mochi;
namespace nb = nanobind;

namespace {

mochi::Span<mochi::ContactPoint const> ContactPointsOrThrow(mochi::Actor& actor) {
  mochi::Error error;
  auto found = actor.GetContactPointsWorld(error);
  if (!error.IsOK()) {
    throw MochiErrorException(error);
  }
  return found;
}

nb::bytes AsBytes(std::vector<double> const& values) {
  return nb::bytes(reinterpret_cast<char const*>(values.data()), values.size() * sizeof(double));
}

} // namespace

namespace mochi {

void DefineContactBulk(nb::module_& m) {
  nb::handle const actor = nb::type<mochi::Actor>();

  nb::cpp_function_def(
      [](mochi::Actor& self) {
        static_assert(std::is_trivially_copyable_v<mochi::ContactPoint>);
        auto const found = ContactPointsOrThrow(self);
        return nb::bytes(reinterpret_cast<char const*>(found.data()), found.size() * sizeof(mochi::ContactPoint));
      },
      nb::scope(actor),
      nb::name("get_contact_points_world_bytes"),
      nb::is_method(),
      "The contact points of :meth:`get_contact_points_world` as one bytes object: an array of\n"
      "contact points laid out as :func:`contact_point_dtype` says.\n\n"
      "Example:\n"
      "    ``points = np.frombuffer(actor.get_contact_points_world_bytes(),\n"
      "    np.dtype(superdex.physics.contact_point_dtype()))``");

  m.def(
      "contact_point_dtype",
      []() {
        char const* const scalar = sizeof(real) == 8 ? "<f8" : "<f4";
        nb::list names, formats, offsets;
        auto const add = [&](char const* name, nb::object format, size_t offset) {
          names.append(name), formats.append(format), offsets.append(offset);
        };
        nb::object const one = nb::str(scalar), three = nb::make_tuple(scalar, nb::make_tuple(3));
        add("actor_a", nb::str("<u8"), offsetof(ContactPoint, actorA));
        add("actor_b", nb::str("<u8"), offsetof(ContactPoint, actorB));
        add("distance", one, offsetof(ContactPoint, distance));
        add("pos_a", three, offsetof(ContactPoint, posA));
        add("pos_b", three, offsetof(ContactPoint, posB));
        add("normal", three, offsetof(ContactPoint, normal));
        add("force", three, offsetof(ContactPoint, force));
        add("point_velocity_a", three, offsetof(ContactPoint, pointVelocityA));
        add("point_velocity_b", three, offsetof(ContactPoint, pointVelocityB));
        add("sample_index", nb::str("<i4"), offsetof(ContactPoint, sampleIndex));
        add("int_weight", one, offsetof(ContactPoint, intWeight));
        add("element_index", nb::str("<i4"), offsetof(ContactPoint, elementIndex));
        add("parametric_coords", three, offsetof(ContactPoint, parametricCoords));
        nb::dict layout;
        layout["names"] = names, layout["formats"] = formats, layout["offsets"] = offsets;
        layout["itemsize"] = sizeof(ContactPoint);
        return layout;
      },
      "The layout of one contact point in :meth:`Actor.get_contact_points_world_bytes`, as the\n"
      "dictionary ``numpy.dtype`` takes. The fields carry the names of :class:`ContactPoint`.");

  nb::cpp_function_def(
      [](mochi::Actor& self, mochi::Actor* also) {
        std::vector<double> out;
        for (mochi::Actor* const actor : {&self, also}) {
          if (!actor) {
            continue;
          }
          auto const found = ContactPointsOrThrow(*actor);
          auto const me = actor->GetHandle().value;
          out.reserve(out.size() + 6 * found.size());
          for (auto const& c : found) {
            bool const first = c.actorA.value == me;
            auto const& at = first ? c.posA : c.posB;
            for (int k = 0; k < 3; ++k) {
              out.push_back(double(at[k]));
            }
            for (int k = 0; k < 3; ++k) {
              out.push_back(first ? double(c.force[k]) : -double(c.force[k]));
            }
          }
        }
        return AsBytes(out);
      },
      nb::scope(actor),
      nb::name("get_contact_sides_bytes"),
      nb::is_method(),
      nb::arg("also").none() = nb::none(),
      "For every contact point of this actor, six doubles: where the point lies on this actor and the\n"
      "force on this actor there, both in the world frame. The points of `also` follow in the same\n"
      "form, seen from `also`: a pad and the link it is mounted on can be read in one call.\n\n"
      "Returns:\n"
      "    bytes of an N x 6 array of float64.");

  m.def(
      "bin_contact_grid",
      [](nb::bytes points, nb::bytes forces, double pitch, int nx, int ny, double offset_x, double offset_y,
         nb::bytes present) {
        size_t const n = points.size() / (3 * sizeof(double)), cells = size_t(nx) * size_t(ny);
        if (forces.size() != points.size() || present.size() != cells) {
          throw std::invalid_argument("bin_contact_grid: sizes do not match");
        }
        std::vector<double> p(3 * n), f(3 * n), normal(cells, 0.0), shear(2 * cells, 0.0), outside;
        std::memcpy(p.data(), points.c_str(), 3 * n * sizeof(double));
        std::memcpy(f.data(), forces.c_str(), 3 * n * sizeof(double));
        char const* const here = present.c_str();
        for (size_t i = 0; i < n; ++i) {
          double const cx = std::floor(p[3 * i] / pitch + offset_x), cy = std::floor(p[3 * i + 1] / pitch + offset_y);
          bool inside = cx >= 0 && cx < nx && cy >= 0 && cy < ny;
          size_t const cell = inside ? size_t(cx) * size_t(ny) + size_t(cy) : 0;
          inside = inside && here[cell];
          if (inside) {
            normal[cell] += -f[3 * i + 2];
            shear[2 * cell] += f[3 * i];
            shear[2 * cell + 1] += f[3 * i + 1];
          } else {
            outside.push_back(f[3 * i + 2]);
          }
        }
        return nb::make_tuple(AsBytes(normal), AsBytes(shear), AsBytes(outside));
      },
      nb::arg("points"),
      nb::arg("forces"),
      nb::arg("pitch"),
      nb::arg("nx"),
      nb::arg("ny"),
      nb::arg("offset_x"),
      nb::arg("offset_y"),
      nb::arg("present"),
      "Sums contact forces over the cells of a flat nx x ny tactile array.\n\n"
      "`points` and `forces` are N x 3 float64 in the frame of the array, whose z axis is its normal.\n"
      "A point falls into cell ``(floor(x / pitch + offset_x), floor(y / pitch + offset_y))``, and the\n"
      "cells are stored row-major, x first. `present` holds one byte a cell: zero marks a cell the\n"
      "array does not have.\n\n"
      "Returns:\n"
      "    Three bytes objects of float64: the normal load ``-fz`` a cell (nx x ny), the shear\n"
      "    ``fx, fy`` a cell (nx x ny x 2), and ``fz`` of every point outside the array or on a cell that\n"
      "    is not present, in the order of the points. All sums run in the order of the points.");
}

} // namespace mochi
