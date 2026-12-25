# superdex-cuda

An unofficial fork of [Project SuperDex](https://github.com/facebookresearch/project_superdex) 1.2.0
that solves the linear systems of large simulation islands on an NVIDIA GPU. It is not affiliated
with or endorsed by Meta. "SuperDex" is used here only to say what this is a fork of.

Everything else is SuperDex as released: contact detection, assembly, the Newton iteration and the
line search stay on the CPU, and a scene that does not ask for the GPU behaves as it does upstream.

The branch `superdex-cuda` is upstream's `stable` branch at the tag `v1.2.0` with the changes listed
under [What is changed](#what-is-changed) on top; upstream's own branches are left as they are.
Problems with what this fork adds belong in this repository and not with upstream:
`CONTRIBUTING.md` is upstream's and describes contributing to SuperDex itself.

## What it adds

SuperDex 1.2.0 contains CUDA linear solvers and the solver type `CUDA_CG`, but its open-source build
has no switch that compiles them. This fork adds that switch and the following.

- **A fused conjugate gradient.** `CUDA_CG` with the `BLOCK_JACOBI` preconditioner runs a whole
  solve, every iteration of it, in one kernel launch when the system fits (see Limits), and in two
  launches an iteration otherwise. Upstream's CUDA conjugate gradient makes several cuSPARSE and
  cuBLAS calls an iteration and reads sums back to the CPU in between.
- **Islands uploaded as they are.** The matrices of an island (soft bodies, rigid bodies,
  articulations, and the contact and constraint blocks between them) are gathered into 3x3 block rows
  directly. Upstream's CUDA solvers take one merged matrix, which the CPU has to assemble first.
- **Small islands stay on the CPU.** An island of fewer than 1000 degrees of freedom is solved
  faster on the CPU than it is uploaded. When the scene asks for the fused solver, such an island
  gets `LDLT` (up to 50 degrees of freedom) or `CG` with the per-actor preconditioner instead.
- **Contact points in bulk** for Python: `Actor.get_contact_points_world_bytes()`,
  `contact_point_dtype()`, `Actor.get_contact_sides_bytes()` and `bin_contact_grid()`. A reader that
  takes thousands of contact points a step, such as a tactile array, spends most of its time on the
  one Python object a point that `get_contact_points_world()` hands out.
- **Timings**: `is_cuda_available()`, `set_cuda_profile()`, `get_cuda_profile()` in Python, the same
  in C++ (`mochi_physics/mochi_physics_cuda.h`), and a line a step on stderr with `SDX_PROFILE=1`.

## Build

Needs what SuperDex needs (Clang 17 or newer, CMake, Ninja), the CUDA Toolkit, and an NVIDIA GPU.
From the root of the repository:

```bash
CC=clang CXX=clang++ PYTHON=/path/to/python superdex_cuda/compile.sh
```

This configures with `-DMOCHI_USE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native`, builds the physics
library and its Python bindings into `build-cuda/`, and puts an importable package together in
`build-cuda/package`. `nvcc` has to be on `PATH`, or pass
`CMAKE_ARGS="-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCUDAToolkit_ROOT=/usr/local/cuda"`;
it gets `CXX` as its host compiler. Without `CC` and `CXX` the script takes the system compiler, and
if that is not Clang it turns upstream's compiler check off. The script leaves out the debugger,
the mesh command-line tool, the renderer, the recorder and robotics; read it for the plain CMake
call if you need them.

```bash
PYTHONPATH=build-cuda/package python superdex_cuda/benchmark.py
```

`uv sync`, the way upstream builds its wheels, does not turn the switch on and has not been tried
with it. To build the C++ libraries only, add `-DMOCHI_USE_CUDA=ON` to upstream's CMake call.

## Use

```python
import superdex.physics as sdp

params = scene.get_solver_params()
linear = params.linear_solver
linear.solver_type = sdp.LinearSolverType.CUDA_CG
linear.preconditioner_type = sdp.PreconditionerType.BLOCK_JACOBI
params.linear_solver = linear
scene.set_solver_params(params)
```

Any other preconditioner with `CUDA_CG`, and the other CUDA solver types, use upstream's CUDA
solvers. This fork only compiles those; beyond upstream's unit tests they have not been tried here,
and upstream has disabled its own GMRES tests. `SDX_STOCK_CUDA=1` in the environment sends `CUDA_CG`
with `BLOCK_JACOBI` to upstream's solver as well, for comparison.

Contact points without one object a point:

```python
import numpy as np

points = np.frombuffer(actor.get_contact_points_world_bytes(), np.dtype(sdp.contact_point_dtype()))
sides = np.frombuffer(actor.get_contact_sides_bytes()).reshape(-1, 6)  # place and force on this actor
```

## Timings

```python
sdp.set_cuda_profile(True)
...  # step the scene
print(sdp.get_cuda_profile())  # solves, block rows, iterations, and milliseconds by stage
```

With `SDX_PROFILE=1` every step prints three lines to stderr. Times are milliseconds.

| line | columns |
| :-- | :-- |
| `SDX` | islands awake, their degrees of freedom, Newton iterations, linear iterations, line-search iterations, the step, contact, assembly, solve, queries |
| `SDXG` | GPU solves, their block rows, blocks, iterations, then gather, fill, upload, solve (upload and iterations) |
| `SDXK` | matrices taken as block matrices, as scalar matrices of whole 3x3 blocks, entry by entry; the blocks of each kind; the gather time of each kind |

While the counters run, every GPU solve waits for its upload so that it can be timed.

## Measured

`superdex_cuda/benchmark.py`, which needs no files. One machine: RTX 6000 Ada (48 GB), Threadripper
7980X, Ubuntu 24.04, Clang 18.1, CUDA 12.8, single precision. 16 worker threads, 100 timed steps of
1/240 s after 60 steps of warm-up, the default Newton settings (at most four iterations a step).
Median milliseconds a step, the whole step and not the linear solve alone.

24 soft cubes on a free rigid tray, one island:

| degrees of freedom | CPU, default solver | CPU, CG + block Jacobi | GPU, this fork | GPU, upstream's CUDA CG | fork against CPU default | fork against upstream's |
| --: | --: | --: | --: | --: | --: | --: |
| 24,702 | 14.9 | 20.2 | 9.4 | 26.0 | 1.6x | 2.8x |
| 95,838 | 75.9 | 98.0 | 36.5 | 71.7 | 2.1x | 2.0x |
| 243,006 | 278.9 | 360.6 | 142.8 | 228.5 | 2.0x | 1.6x |

One soft block:

| degrees of freedom | CPU, default solver | CPU, CG + block Jacobi | GPU, this fork | GPU, upstream's CUDA CG | fork against CPU default | fork against upstream's |
| --: | --: | --: | --: | --: | --: | --: |
| 14,739 | 6.5 | 10.6 | 3.4 | 9.7 | 1.9x | 2.9x |
| 46,875 | 21.9 | 36.7 | 8.8 | 22.5 | 2.5x | 2.6x |
| 107,811 | 73.0 | 91.4 | 30.7 | 55.0 | 2.4x | 1.8x |

- A build with GCC 13.3 gave the two columns that matter, the CPU default and this fork, within
  about 5 % of these, except the largest tray, whose step times fall into two groups: 127.4 ms there
  against 142.8 ms here by the median, 128.9 against 132.2 ms by the mean. The other two columns
  vary more from run to run: CPU CG + block Jacobi at 46,875 gave 28.3 and 36.0 ms in two runs of
  the GCC build.
- With 32 worker threads the CPU default takes 15.7, 71.7 and 276.0 ms on the tray and the fork 9.6,
  34.0 and 138.2 ms: more threads do not help the CPU solver here.
- The step is bounded by what stays on the CPU. At 107,811 degrees of freedom the GPU's share of the
  30.7 ms is 6.7 ms (gather 0.2, fill 2.1, upload and iterations 4.4); the rest is contact
  detection and assembly.
- After the 160 steps the soft bodies' nodes lie within 0.0009 mm (tray) and 0.00006 mm (block) of
  where the CPU default solver puts them. The cubes are 100 mm wide.
- The scenes are regular grids of one soft material. Islands of bodies with very different
  stiffness need many more iterations with the block-Jacobi preconditioner, on the CPU and on the
  GPU alike, and gain less.

## Tests

`MOCHI_BUILD_TESTS=ON` builds upstream's unit tests; with `MOCHI_USE_CUDA=ON` they include upstream's
own CUDA tests, which the open-source build never compiled, and the tests of this fork
(`cuda_fused_pcg_test.cpp`, `cuda_fused_island_test.cpp`, and `test_cuda.py` for the bindings).

Every unit test was run in a process of its own on three builds: SuperDex 1.2.0 unchanged, this fork
with CUDA, and this fork without. With Clang 18.1, which upstream supports (`nvcc` with Clang as its
host compiler):

| test program | 1.2.0 unchanged | fork, CUDA | fork, no CUDA |
| :-- | --: | --: | --: |
| `mochi_core_test` | 2497 of 2497 | 2536 of 2536 | 2498 of 2498 |
| `mochi_physics_test` | 2712 of 2712 | 2712 of 2712 | 2712 of 2712 |
| `mochi_physics_differentiable_test` | 112 of 112 | 112 of 112 | 112 of 112 |
| `mochi_mesh_protocol_test` | 53 of 53 | 53 of 53 | 53 of 53 |
| `mochi_mesh_test` | 51 of 113 | 51 of 113 | 51 of 113 |
| Python bindings (`unittest`) | 217, 17 skipped, 2 failed | 224, 17 skipped, 2 failed | not run |

- The 39 tests that the CUDA build adds to `mochi_core_test` are 29 of upstream's, four of which
  upstream has disabled, and 10 of this fork. The seven more Python tests are this fork's.
- The 62 `mochi_mesh_test` failures need the mesh command-line tool, which was not built.
- The two Python failures need a free-threaded interpreter.
- The asset files that the tests read were taken from `superdex_physics/assets` with
  `MOCHI_ASSETS_PATH`.

The same three builds with GCC 13.3, which upstream does not support, gave the same picture: no test
that passes in the unchanged build fails in the fork. Three tests fail there in all three builds,
`TransmissionActuator.McKibbenActuator_*` of `mochi_core_test`, which miss a tolerance with GCC.

## Limits

- **One machine.** Built and run only on Linux x86-64 with Clang 18.1 and GCC 13.3, CUDA 12.8 and one
  RTX 6000 Ada. Windows, other CUDA versions and other GPUs have not been tried.
- **Single precision.** The fused solver computes in `float`. A double-precision build sends
  `CUDA_CG` to upstream's CUDA solver; that build has not been tried.
- **Block Jacobi only.** The fused solver has no other preconditioner. Iteration counts grow with
  the size of the system and with the spread of stiffness in it.
- **One GPU**, the current CUDA device. Islands that are solved at the same time share it.
- **The linear solve only.** Contact detection, assembly and queries run on the CPU as upstream.
- **The single launch has a size.** The rows are divided over the GPU's multiprocessors, and each
  share has to fit in 96 KB of shared memory and 1024 threads. On the GPU above the block scene fits
  up to somewhere between 91,125 and 103,823 block rows (three degrees of freedom each). A row with
  thousands of blocks, such as a rigid body that touches thousands of nodes, breaks the limit
  earlier: the tray scene does between 54,002 and 67,502 block rows, so its largest size in the
  table above is past it. The solve then takes two launches an iteration, which was 2.2 times (tray)
  and 4 times (block) slower an iteration. `abort_if_not_spd` also takes that path.
- **The convergence norms** `RESIDUAL_L2` and `RESIDUAL_PRECONDITIONER_INDUCED` are not implemented
  in the fused solver; with them `CUDA_CG` uses upstream's solver.
- **Python stubs.** The generated `.pyi` files do not list the functions this fork adds.
- **Based on 1.2.0.** Upstream's `main` moves fast and has since changed files that this fork
  changes; the changes have not been carried there.

## What is changed

New files, all marked "Added by superdex-cuda":

- `CUDA.md`, `superdex_cuda/compile.sh`, `superdex_cuda/benchmark.py`
- under `superdex_physics/libraries/mochi/mochi_core`:
  `include/mochi_core/linear_algebra/cuda/cuda_fused_pcg.h`, `src/linear_algebra/cuda/cuda_fused_pcg.cu`,
  `include/mochi_core/solvers/cuda_fused_island.h`, `src/solvers/cuda_fused_island.cpp`,
  `test/cuda_fused_pcg_test.cpp`, `test/cuda_fused_island_test.cpp`, `test/cuda_fused_test_helpers.h`
- under `superdex_physics/libraries/mochi/mochi_physics`:
  `include/mochi_physics/mochi_physics_cuda.h`, `src/mochi_physics_cuda.cpp`,
  `pybind/src/pybind_contact_bulk.cpp`, `pybind/src/pybind_cuda.cpp`, `pybind/test/test_cuda.py`

Files of SuperDex that are changed, each with a note under its licence header that says how:

- `README.md`: the note at the top.
- `superdex_physics/libraries/mochi/cmake/settings.cmake`: the option `MOCHI_USE_CUDA`.
- `superdex_physics/libraries/mochi/mochi_core/CMakeLists.txt`: compiles the CUDA sources.
- `.../mochi_core/include/mochi_core/solvers/linear_solver.h`: sends island operators to the fused
  solver.
- `.../mochi_physics/src/mochi_simulation.cpp`: keeps small islands on the CPU.
- `.../mochi_physics/src/mochi_scene.cpp`: the `SDX_PROFILE` lines.
- `.../mochi_physics/pybind/src/mochi_physics_pybind.cpp`: registers the added bindings.

## Licence

The changes are under the Apache License 2.0, as SuperDex's own source is; see [LICENSE](LICENSE).
The repository also carries third-party code and assets under other licences, some of them for
non-commercial use only: the Licence section of [README.md](README.md) applies to this fork
unchanged.
