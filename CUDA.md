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
- **A coarse level for soft bodies**, when `two_level_tol` asks for it. Block Jacobi passes a force
  on from node to node, one element an iteration, so a thin or unevenly stiff body takes hundreds of
  iterations. The preconditioner with a coarse level inverts patches of a few dozen neighbouring
  nodes and moves pairs of patches as rigid pieces; it is kept on the GPU from one solve to the next
  and computed anew when it no longer fits. The scene `cushion` below then takes 16 iterations a
  solve instead of 148 to 220.
- **Newton iterations that end when a step is solved**, on the CPU and on the GPU. `step_energy_tol`
  ends them after a step whose energy is small, and `unbalanced_tol` keeps them going while the
  forces on a body do not add up. Upstream's tolerance is on the residual, which a single contact
  point that opens or closes can keep large, so most steps run into the limit of iterations.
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

For soft bodies, and for Newton iterations that end by themselves:

```python
linear.two_level_tol = 1e-2  # with CUDA_CG and BLOCK_JACOBI: the error of a linear solve, relative, in the energy norm

newton = params.non_linear_solver
newton.max_iter = 10
newton.step_energy_tol = 1e-5  # J; for scenes of bodies of a few hundred grams
newton.unbalanced_tol = 0.15  # m/s^2
params.non_linear_solver = newton
```

All three are 0 by default, which leaves a scene as it was. `step_energy_tol` belongs together with
`unbalanced_tol`: with the energy alone a body on a slope starts to slide too late, by three degrees
in the test of this fork, because its first tiny slip takes hardly any energy. Any linear solver
does for these two. The energy to choose grows with the masses and the distances of the scene:
lifting 100 g by 0.01 mm takes 1e-5 J.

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

With `SDX_PROFILE=1` every step prints four lines to stderr. Times are milliseconds.

| line | columns |
| :-- | :-- |
| `SDX` | islands awake, their degrees of freedom, Newton iterations, linear iterations, line-search iterations, the step, contact, assembly, solve, queries |
| `SDXG` | GPU solves, their block rows, blocks, iterations, then gather, fill, upload, solve (upload and iterations) |
| `SDXK` | matrices taken as block matrices, as scalar matrices of whole 3x3 blocks, entry by entry; the blocks of each kind; the gather time of each kind |
| `SDXT` | GPU solves with a coarse level, how often its preconditioner was computed anew, then the time for cutting patches, computing the preconditioner, iterating |

While the counters run, every GPU solve waits for its upload so that it can be timed.

## Measured

`superdex_cuda/benchmark.py`, which needs no files. One machine: RTX 6000 Ada (48 GB), Threadripper
7980X, Ubuntu 24.04, Clang 18.1, CUDA 12.8, single precision. 16 worker threads, 100 timed steps of
1/240 s after 60 steps of warm-up, the default Newton settings (at most four iterations a step)
except in the last column. Median milliseconds a step, the whole step and not the linear solve alone.

- *Block Jacobi*: `CUDA_CG` with `BLOCK_JACOBI`, nothing else changed.
- *Coarse level, stop rules*: the same with `two_level_tol` 1e-2, `max_iter` 10, `step_energy_tol`
  1e-5 and `unbalanced_tol` 0.15 (`gpu-coarse` in the script).

A thin cushion, a stiff skin over a loose filling, that hangs from two fingers pressing on it
(`--scene cushion`):

| degrees of freedom | CPU, default solver | CPU, CG + block Jacobi | GPU, upstream's CUDA CG | GPU, this fork, block Jacobi | GPU, this fork, coarse level, stop rules |
| --: | --: | --: | --: | --: | --: |
| 4,941 | 20.8 | 24.4 | 19.6 | 5.4 (148 iterations a solve) | 2.5 (16) |
| 12,900 | 55.7 | 66.6 | 34.3 | 10.3 (220) | 4.6 (16) |
| 26,205 | 123.6 | 141.9 | 44.2 | 16.8 (270) | 9.1 (281, see below) |

24 soft cubes on a free rigid tray, one island:

| degrees of freedom | CPU, default solver | CPU, CG + block Jacobi | GPU, upstream's CUDA CG | GPU, this fork, block Jacobi | GPU, this fork, coarse level, stop rules |
| --: | --: | --: | --: | --: | --: |
| 24,702 | 16.1 | 23.0 | 25.3 | 10.4 | 7.5 |
| 95,838 | 77.9 | 106.5 | 71.9 | 38.6 | 27.3 |
| 243,006 | 279.2 | 355.4 | 232.3 | 144.4 | 84.8 |

One soft block:

| degrees of freedom | CPU, default solver | CPU, CG + block Jacobi | GPU, upstream's CUDA CG | GPU, this fork, block Jacobi | GPU, this fork, coarse level, stop rules |
| --: | --: | --: | --: | --: | --: |
| 14,739 | 7.1 | 11.1 | 10.0 | 3.6 | 3.3 |
| 46,875 | 24.5 | 32.7 | 22.3 | 8.9 | 8.7 |
| 107,811 | 81.3 | 114.8 | 54.3 | 32.4 | 22.0 |

- Only the two smaller cushions and the smallest block have the coarse level: the other systems are
  too large for it (see Limits) and are solved with block Jacobi. What the last column gains there
  comes from the end of the Newton iterations: 165 of them in the 100 steps of the largest tray
  instead of 351.
- The cushion against a run on the CPU in which every step is solved as far as single precision goes
  (`converged` in the script): the forces on the fingers differ by 0.19, 1.60 and 0.24 % with the
  default Newton settings, on the CPU and on the GPU alike, and by 0.21, 1.58 and 0.15 % in the last
  column. In the run in the middle the cushion settles between the fingers a little differently and
  ends 7 mm away, with the default settings on the CPU as well; with tolerances of 1e-3 and 1e-8 J it
  ends 0.15 mm away.
- After the 160 steps the cubes' and the block's nodes lie within 0.0002 mm of where the CPU default
  solver puts them, and within 0.002 mm in the last column. The cubes are 100 mm wide.
- The step is bounded by what stays on the CPU. At 107,811 degrees of freedom the GPU's share of the
  32.4 ms is 7.5 ms (gather 0.2, fill 2.8, upload and iterations 4.5); the rest is contact
  detection and assembly.
- With 32 worker threads the CPU default took 15.7, 71.7 and 276.0 ms on the tray, in an earlier run
  that gave 14.9, 75.9 and 278.9 ms with 16: more threads do not help the CPU solver here. Between
  these two runs, on different days, the medians of the same solver differ by up to 15 %, those of
  CPU CG + block Jacobi by more.

## Tests

`MOCHI_BUILD_TESTS=ON` builds upstream's unit tests; with `MOCHI_USE_CUDA=ON` they include upstream's
own CUDA tests, which the open-source build never compiled, and the tests of this fork
(`cuda_fused_pcg_test.cpp`, `cuda_two_level_test.cpp`, `cuda_fused_island_test.cpp`, and
`test_cuda.py` for the bindings).

Every unit test was run in a process of its own on three builds: SuperDex 1.2.0 unchanged, this fork
with CUDA, and this fork without. With Clang 18.1, which upstream supports (`nvcc` with Clang as its
host compiler):

| test program | 1.2.0 unchanged | fork, CUDA | fork, no CUDA |
| :-- | --: | --: | --: |
| `mochi_core_test` | 2497 of 2497 | 2545 of 2545 | 2498 of 2498 |
| `mochi_physics_test` | 2712 of 2712 | 2712 of 2712 | 2712 of 2712 |
| `mochi_physics_differentiable_test` | 112 of 112 | 112 of 112 | 112 of 112 |
| `mochi_mesh_protocol_test` | 53 of 53 | 53 of 53 | 53 of 53 |
| `mochi_mesh_test` | 51 of 113 | 51 of 113 | 51 of 113 |
| Python bindings (`unittest`) | 255, 31 skipped, 2 failed | 265, 31 skipped, 2 failed | not run |

- The 48 tests that the CUDA build adds to `mochi_core_test` are 29 of upstream's, four of which
  upstream has disabled, and 19 of this fork. The ten more Python tests are this fork's.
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
- **Two preconditioners.** The fused solver has block Jacobi, whose iteration counts grow with the
  size of the system and with the spread of stiffness in it, and the one with a coarse level.
- **The coarse level has a size.** Each multiprocessor holds one patch, of at most 53 block rows and
  with everything it needs in 96 KB of shared memory: up to about 7,500 block rows on the GPU
  above, fewer when many bodies touch. It takes an island with a soft body and with fewer rigid
  bodies and joints than there are patches. Any other island, and a solve that breaks down with it,
  is solved with block Jacobi and that one's tolerances, without a message; `coarse_solves` in the
  profile tells. The 32 islands used last keep their preconditioner on the GPU.
- **`two_level_tol` replaces `rel_tol`** where the coarse level is used: `linear_tolerance_strategy`
  does not reach it. The error is estimated from the last five iterations, so a solve takes at least
  six, and a scene of compact, evenly soft bodies gains nothing from it.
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
  `include/mochi_core/linear_algebra/cuda/cuda_two_level.h`, `src/linear_algebra/cuda/cuda_two_level.cuh`,
  `src/linear_algebra/cuda/cuda_patch_layout.cpp`,
  `include/mochi_core/solvers/cuda_fused_island.h`, `src/solvers/cuda_fused_island.cpp`,
  `test/cuda_fused_pcg_test.cpp`, `test/cuda_two_level_test.cpp`, `test/cuda_fused_island_test.cpp`,
  `test/cuda_fused_test_helpers.h`
- under `superdex_physics/libraries/mochi/mochi_physics`:
  `include/mochi_physics/mochi_physics_cuda.h`, `src/mochi_physics_cuda.cpp`,
  `pybind/src/pybind_contact_bulk.cpp`, `pybind/src/pybind_cuda.cpp`, `pybind/test/test_cuda.py`

Files of SuperDex that are changed, each with a note under its licence header that says how:

- `README.md`: the note at the top.
- `superdex_physics/libraries/mochi/cmake/settings.cmake`: the option `MOCHI_USE_CUDA`.
- `superdex_physics/libraries/mochi/mochi_core/CMakeLists.txt`: compiles the CUDA sources.
- `.../mochi_core/include/mochi_core/solvers/linear_solver.h`: sends island operators to the fused
  solver.
- `.../mochi_core/include/mochi_core/solvers/`: `linear_solver_params.h`, `krylov_solver.h`,
  `nonlinear_solver_params.h`, `newton_solver_params.h` (the three parameters),
  `actor_preconditioner.h`, `island_operators.h` (where the nodes of soft bodies are), and
  `snle_problem.h` (what the end of the Newton iterations needs).
- `.../mochi_core/src/solvers/newton_solver.cpp`, `snle_problem.cpp`: the end of the Newton
  iterations.
- `.../mochi_physics/src/mochi_simulation.cpp`: keeps small islands on the CPU, hands the parameters
  on.
- `.../mochi_physics/src/mochi_solve.cpp`: tells the solvers where the nodes are and which bodies
  move freely.
- `.../mochi_physics/src/mochi_scene.cpp`: checks the parameters, and the `SDX_PROFILE` lines.
- `.../mochi_physics/pybind/src/mochi_physics_pybind.cpp`: registers the added bindings.

## Licence

The changes are under the Apache License 2.0, as SuperDex's own source is; see [LICENSE](LICENSE).
The repository also carries third-party code and assets under other licences, some of them for
non-commercial use only: the Licence section of [README.md](README.md) applies to this fork
unchanged.
