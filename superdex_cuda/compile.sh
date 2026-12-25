#!/bin/bash
# Copyright (c) superdex-cuda contributors.
# Licensed under the Apache License, Version 2.0; see the LICENSE file at the root of this repository.
#
# Builds SuperDex Physics with the CUDA solvers and its Python bindings, and puts the result together as
# an importable package.
#
# usage: superdex_cuda/compile.sh [build directory]        default: build-cuda at the root of the repository
#   PYTHON=...              the interpreter the bindings are built for (default: python3)
#   CC=... CXX=...          the compilers; upstream supports Clang 17 or newer. nvcc gets CXX as its host compiler.
#   CUDA_ARCHITECTURES=...  passed as CMAKE_CUDA_ARCHITECTURES (default: native, the GPU of this machine)
#   CMAKE_ARGS="..."        more CMake arguments, for example -DMOCHI_USE_HDF5=OFF
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
out=$(realpath -m "${1:-$root/build-cuda}")
python=$(command -v "${PYTHON:-python3}")

args=()
if ! "${CXX:-c++}" --version 2>/dev/null | grep -qi clang; then
  # Upstream supports Clang only and stops at configure time otherwise. GCC 13 builds this fork as well.
  echo "superdex-cuda: the C++ compiler is not Clang; passing -DMOCHI_SKIP_COMPILER_CHECK=ON" >&2
  args+=(-DMOCHI_SKIP_COMPILER_CHECK=ON)
fi
if [ -n "${CXX:-}" ] && [ -z "${CUDAHOSTCXX:-}" ]; then
  export CUDAHOSTCXX=$(command -v "$CXX")  # the device files with the same compiler as the rest
fi

# shellcheck disable=SC2086
cmake -S "$root/superdex_physics" -B "$out" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DMOCHI_USE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-native}" \
  -DMOCHI_BUILD_SHARED=ON -DMOCHI_USE_PYBIND=ON -DMOCHI_BUILD_MESH_LIB=ON \
  -DMOCHI_BUILD_DEBUGGER=OFF -DMOCHI_BUILD_MESH_CLI=OFF -DMOCHI_BUILD_RENDERER=OFF \
  -DSUPERDEX_BUILD_RECORDER=OFF -DSUPERDEX_BUILD_ROBOTICS=OFF \
  -DPython_EXECUTABLE="$python" -DPython3_EXECUTABLE="$python" "${args[@]}" ${CMAKE_ARGS:-}
cmake --build "$out" --target mochi_physics_pybind mochi_mesh_pybind

# The Python sources of the wheel next to the libraries that were just built.
package=$out/package
rm -rf "$package"
mkdir -p "$package"
cp -r "$root/superdex_physics/wheels/superdex-physics/superdex" "$package/"
native=$package/superdex/physics/_native
mkdir -p "$native"
cp -a "$out"/bin/lib*.so* "$native/"
cp "$out/bin/mochi_physics.so" "$out/bin/mochi_mesh.so" "$native/"
echo "superdex-cuda: built. Use it with PYTHONPATH=$package"
