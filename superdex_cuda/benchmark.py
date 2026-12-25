#!/usr/bin/env python3
# Copyright (c) superdex-cuda contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Times a scene with the linear solvers of the CPU and of the GPU.

The scenes need no files.

tray   Soft cubes standing on a rigid tray that lies free on the ground. The tray ties the cubes into
       one island, which is solved as one linear system: soft bodies, a rigid body and the contact
       between them. Soft bodies do not collide with each other here, so the cubes stand apart.
block  One soft cube on the ground, as large as --cells says.

    python superdex_cuda/benchmark.py                       # the tray at a few sizes, every solver
    python superdex_cuda/benchmark.py --scene block --cells 24 32 --solvers cpu gpu --threads 32

cpu           what a scene does when nothing is chosen
cpu-cg        conjugate gradient with the block-Jacobi preconditioner: what the GPU does, on the CPU
gpu           CUDA_CG with BLOCK_JACOBI: the fused conjugate gradient of superdex-cuda
gpu-upstream  the same choice with SDX_STOCK_CUDA=1: the CUDA conjugate gradient that upstream ships

Each solver runs in a process of its own. Newton is the number of Newton iterations of the timed steps
(at most four a step unless the scene says otherwise). The largest difference is that of the soft
bodies' nodes after the last step, against the first solver of the list.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time

import numpy as np

SIDE = 0.1  # of a cube of the tray scene, m
TRAY = 0.02  # thickness of the tray, m
SOLVERS = {
    "cpu": (None, {}),
    "cpu-cg": ("CG", {}),
    "gpu": ("CUDA_CG", {}),
    "gpu-upstream": ("CUDA_CG", {"SDX_STOCK_CUDA": "1"}),
}


def box_mesh(cells, size, corner):
    """Nodes and tetrahedra of a box of cells[0] x cells[1] x cells[2] cells, six tetrahedra to a cell."""
    cells = np.asarray(cells)
    n = cells + 1
    grid = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3)
    points = grid / cells * np.asarray(size) + np.asarray(corner)
    first = grid[(grid < cells).all(1)]
    tets = []
    for order in itertools.permutations(range(3)):
        one, two = np.eye(3, dtype=int)[list(order[:2])]
        path = [first, first + one, first + one + two, first + 1]
        tets.append(np.stack([(p[:, 0] * n[1] + p[:, 1]) * n[2] + p[:, 2] for p in path], 1))
    tets = np.concatenate(tets)
    a, b, c, d = (points[tets[:, i]] for i in range(4))
    inverted = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) < 0
    tets[inverted] = tets[inverted][:, [0, 2, 1, 3]]
    return points, tets


def run(args) -> dict:
    import superdex.physics as sdp

    sdp.initialize(num_worker_threads=args.threads)
    real = np.float64 if sdp.uses_double_precision() else np.float32
    scene = sdp.create_scene(args.scene)

    contact = sdp.ContactParams()
    contact.coulomb_friction_coefficient = 0.5
    ground = sdp.RigidActorParams()
    ground.shape = sdp.create_plane_shape(normal=[0, 0, 1], distance=0)
    ground.is_static = True
    ground.contact = contact
    scene.create_rigid_actor(ground)

    material = sdp.SoftMaterialParams()
    material.type = sdp.SoftMaterialType.NEO_HOOKEAN
    material.density = 100.0
    law = material.neo_hookean
    law.youngs_modulus, law.poisson_ratio = args.youngs_modulus, 0.3
    material.neo_hookean = law
    def shape(points, tets):
        return sdp.create_tet_mesh_shape(points.astype(real).ravel(), tets.astype(np.int32).ravel())

    cells, soft = args.cells[0], []
    if args.scene == "tray":
        rows = -(-args.cubes // args.width)
        pitch = SIDE + 0.02
        tray = sdp.RigidActorParams()
        tray.shape = shape(*box_mesh((2 * args.width, 2 * rows, 1), (args.width * pitch, rows * pitch, TRAY), (0.0, 0.0, 0.001)))
        tray.density = 500.0
        tray.contact = contact
        scene.create_rigid_actor(tray)
        boxes = [
            ((cells,) * 3, (SIDE,) * 3, ((i % args.width) * pitch + 0.01, (i // args.width) * pitch + 0.01, TRAY + 0.002))
            for i in range(args.cubes)
        ]
    else:
        boxes = [((cells,) * 3, (0.3,) * 3, (0.0, 0.0, 0.001))]
    for box in boxes:
        params = sdp.SoftActorParams()
        params.shape = shape(*box_mesh(*box))
        params.material = material
        params.contact = contact
        soft.append(scene.create_soft_actor(params))

    solver, _ = SOLVERS[args.run]
    solver_params = scene.get_solver_params()
    linear = solver_params.linear_solver
    if solver:
        linear.solver_type = getattr(sdp.LinearSolverType, solver)
        linear.preconditioner_type = sdp.PreconditionerType.BLOCK_JACOBI
        solver_params.linear_solver = linear
        scene.set_solver_params(solver_params)
    chosen = f"{linear.solver_type.name}+{linear.preconditioner_type.name}"

    def step(i):
        # Gravity sways, so that the soft bodies keep moving and every step has something to solve.
        sway = args.sway * np.sin(2 * np.pi * 2.0 * i * args.dt)
        scene.set_gravity([sway, 0, -9.81])
        scene.step(args.dt)

    for i in range(args.warm_up):  # everything comes to rest on what carries it; the GPU's first solves set it up
        step(i)
    profiled = args.profile and sdp.is_cuda_available()
    if profiled:
        sdp.set_cuda_profile(True)
        sdp.get_cuda_profile()
    took, newton, ended = [], 0, {}
    for i in range(args.warm_up, args.warm_up + args.steps):
        began = time.perf_counter()
        step(i)
        took.append(1e3 * (time.perf_counter() - began))
        stats = scene.get_solver_stats()
        newton += stats.max_non_linear_iters
        ended[stats.convergence_status.name] = ended.get(stats.convergence_status.name, 0) + 1
    state = np.concatenate(
        [np.r_[np.asarray(a.get_displacements(), float), np.asarray(a.get_root_transform().translation, float)] for a in soft]
    )
    out = {
        "solver": args.run,
        "chosen": chosen,
        "dofs": int(3 * (cells + 1) ** 3 * len(soft)) + 6 * (args.scene == "tray"),
        "median_ms": float(np.median(took)),
        "mean_ms": float(np.mean(took)),
        "worst_ms": float(np.max(took)),
        "newton": int(newton),
        "ended": ended,
        "sunk_mm": float(-1e3 * state.reshape(len(soft), -1)[:, -1].min()),
        "state": state.tolist(),
    }
    if profiled:
        out["profile"] = sdp.get_cuda_profile()
    sdp.destroy_scene(scene)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", choices=("tray", "block"), default="tray")
    parser.add_argument("--cells", type=int, nargs="+", default=[6, 10, 14], help="cells along a cube's edge; one run each")
    parser.add_argument("--cubes", type=int, default=24, help="on the tray")
    parser.add_argument("--width", type=int, default=6, help="cubes in a row on the tray")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--warm-up", type=int, default=60, help="steps before the timed ones")
    parser.add_argument("--dt", type=float, default=1 / 240)
    parser.add_argument("--threads", type=int, default=16, help="worker threads of the library")
    parser.add_argument("--youngs-modulus", type=float, default=3.0e4, help="of the soft bodies, Pa")
    parser.add_argument("--sway", type=float, default=2.0, help="sideways gravity that swings at 2 Hz, m/s^2")
    parser.add_argument("--solvers", nargs="+", default=list(SOLVERS), choices=list(SOLVERS))
    parser.add_argument("--profile", action="store_true", help="also print where the time of the GPU solves went")
    parser.add_argument("--json", help="write every result to this file")
    parser.add_argument("--run", choices=list(SOLVERS), help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.run:
        result = run(args)
        print("RESULT " + json.dumps(result))
        return

    results = []
    what = f"{args.cubes} soft cubes on a tray" if args.scene == "tray" else "one soft block"
    print(f"{what}, {args.threads} worker threads, {args.steps} steps of {1e3 * args.dt:.2f} ms")
    print(f"{'cells':>5} {'DOFs':>8} {'solver':<13} {'median ms':>10} {'mean ms':>9} {'worst ms':>9} {'Newton':>7} {'x first':>8} {'largest difference':>19}")
    for cells in args.cells:
        first = None
        for name in args.solvers:
            command = [sys.executable, __file__, "--run", name, "--cells", str(cells)]
            for key in ("scene", "cubes", "width", "steps", "warm_up", "dt", "threads", "youngs_modulus", "sway"):
                command += ["--" + key.replace("_", "-"), str(getattr(args, key))]
            command += ["--profile"] * args.profile
            done = subprocess.run(command, env={**os.environ, **SOLVERS[name][1]}, capture_output=True, text=True)
            lines = [line for line in done.stdout.splitlines() if line.startswith("RESULT ")]
            if done.returncode or not lines:
                print(f"{cells:>5} {'':>8} {name:<13} failed: {(done.stderr.strip().splitlines() or ['no output'])[-1][:120]}")
                continue
            result = json.loads(lines[-1][7:])
            state = np.array(result.pop("state"))
            if first is None:
                first = (result, state)
            apart = np.abs(state - first[1]).max()
            # STOPPED is a step that ended at the iteration limit or on a step too small to go on: no failure.
            notes = f"  {result['ended']['DIVERGED']} steps diverged" if result["ended"].get("DIVERGED") else ""
            print(
                f"{cells:>5} {result['dofs']:>8} {name:<13} {result['median_ms']:>10.2f} {result['mean_ms']:>9.2f} {result['worst_ms']:>9.2f}"
                f" {result['newton']:>7} {first[0]['median_ms'] / result['median_ms']:>8.2f} {1e3 * apart:>16.5f} mm{notes}"
            )
            if "profile" in result and result["profile"]["solves"]:
                p = result["profile"]
                print(
                    f"      GPU: {p['solves']} solves of {p['block_rows'] // p['solves']} block rows, {p['iterations'] / p['solves']:.0f} iterations each; a step, ms:"
                    f" gather {p['gather_ms'] / args.steps:.3f}, fill {p['fill_ms'] / args.steps:.3f},"
                    f" upload and iterate {p['solve_ms'] / args.steps:.3f}"
                )
            results.append({**result, "cells": cells, "largest_difference_m": float(apart)})
    if args.json:
        with open(args.json, "w") as out:
            json.dump({"arguments": {k: v for k, v in vars(args).items() if k not in ("run", "json")}, "results": results}, out, indent=1)


if __name__ == "__main__":
    main()
