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

tray     Soft cubes standing on a rigid tray that lies free on the ground. The tray ties the cubes into
         one island, which is solved as one linear system: soft bodies, a rigid body and the contact
         between them. Soft bodies do not collide with each other here, so the cubes stand apart.
block    One soft cube on the ground, as large as --cells says.
cushion  A thin cushion, a stiff skin over a loose filling, that hangs from two fingers pressing on it.
         Light, hard to bend one way and easy the other, and held at one small place: a system on which
         block Jacobi needs many iterations.

    python superdex_cuda/benchmark.py                       # the tray at a few sizes
    python superdex_cuda/benchmark.py --scene block --cells 24 32 --solvers cpu gpu --threads 32
    python superdex_cuda/benchmark.py --scene cushion

cpu           what a scene does when nothing is chosen
cpu-cg        conjugate gradient with the block-Jacobi preconditioner: what the GPU does, on the CPU
gpu           CUDA_CG with BLOCK_JACOBI: the fused conjugate gradient of superdex-cuda
gpu-coarse    the same with a coarse level (two_level_tol) and with Newton iterations that end when a
              step no longer changes much (step_energy_tol, unbalanced_tol) instead of after four
gpu-upstream  "gpu" with SDX_STOCK_CUDA=1: the CUDA conjugate gradient that upstream ships
converged     "cpu-cg" with every step solved as far as single precision goes, to compare with

Each solver runs in a process of its own. Newton is the number of Newton iterations of the timed steps.
The largest difference is that of the soft bodies' nodes after the last step, against the first solver of
the list. For the cushion the forces on the fingers are compared as well, over all timed steps.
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
CUSHION = (0.14, 0.02, 0.20)  # width, thickness and height, m
SOLVERS = {  # linear solver, environment, settings of the linear solver, settings of the Newton iteration
    "cpu": (None, {}, {}, {}),
    "cpu-cg": ("CG", {}, {}, {}),
    "gpu": ("CUDA_CG", {}, {}, {}),
    "gpu-coarse": (
        "CUDA_CG",
        {},
        {"two_level_tol": 1e-2},
        {"max_iter": 10, "step_energy_tol": 1e-5, "unbalanced_tol": 0.15},
    ),
    "gpu-upstream": ("CUDA_CG", {"SDX_STOCK_CUDA": "1"}, {}, {}),
    "converged": ("CG", {}, {"rel_tol": 1e-6}, {"max_iter": 60, "abs_tol": 1e-6}),
}
DEFAULT_CELLS = {"tray": [6, 10, 14], "block": [16, 24, 32], "cushion": [2, 3, 4]}
DEFAULT_SOLVERS = {"cushion": ["converged", "cpu", "cpu-cg", "gpu", "gpu-coarse"]}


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


def world(actor, rest):
    """Where the nodes of a soft body are. Its displacements are given in its own frame, which moves with it."""
    root = actor.get_root_transform()
    x, y, z, w = np.asarray(root.rotation, float)
    turn = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    local = rest + np.asarray(actor.get_displacements(), float).reshape(-1, 3)
    return local @ turn.T + np.asarray(root.translation, float)


def skin_of(tets):
    """The outer triangles of a tetrahedral mesh."""
    faces = tets[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
    _, first, count = np.unique(np.sort(faces, 1), axis=0, return_index=True, return_counts=True)
    return faces[first[count == 1]]


def hang_cushion(sdp, scene, real, shape, cells, contact):
    """The cushion, 0.2 kg in all, and the two fingers that press on it with 5 N near its upper edge."""
    wide, thick, high = CUSHION
    points, tets = box_mesh((7 * cells, cells, 10 * cells), CUSHION, (-wide / 2, -thick / 2, 0.0))
    filling = sdp.SoftMaterialParams()
    filling.type = sdp.SoftMaterialType.NEO_HOOKEAN
    filling.density, filling.stiffness_damping_coefficient = 0.1 / (thick * wide * high), 0.02
    law = filling.neo_hookean
    law.youngs_modulus, law.poisson_ratio = 2.0e4, 0.2
    filling.neo_hookean = law
    # Only the skin touches the fingers.
    inside = sdp.SoftActorParams()
    inside.shape, inside.material, inside.contact, inside.layer = shape(points, tets), filling, contact, "inside"
    inside = scene.create_soft_actor(inside)
    faces = skin_of(tets)
    nodes, numbers = np.unique(faces, return_inverse=True)
    skin = sdp.ShellMaterialParams()
    skin.areal_density = 0.1 / (2 * (thick * wide + thick * high + wide * high))
    skin.membrane_mu, skin.membrane_lambda = 1.2e3, 1.0e3  # N/m
    skin.bending_alpha, skin.bending_beta, skin.stiffness_damping_coefficient = 1e-7, 1e-6, 0.02
    outside = sdp.ShellActorParams()
    outside.shape = sdp.create_tri_mesh_shape(points[nodes].astype(real).ravel(), numbers.astype(np.int32).ravel())
    outside.material, outside.contact, outside.layer = skin, contact, "outside"
    outside = scene.create_shell_actor(outside)
    for k, node in enumerate(nodes):
        scene.create_deformable_node_to_deformable_node_constraint(
            actor_a=inside.get_handle(), actor_b=outside.get_handle(), node_index_a=int(node), node_index_b=k, stiffness=1.0e3
        )
    for one, other in (("inside", "finger"), ("inside", "outside")):
        scene.enable_layer_contact_symmetric(one, other, False)
    fingers = []
    for side in (-1, 1):
        size = np.array([0.025, 0.008, 0.035])  # the fingers start 5 mm away
        finger = sdp.RigidActorParams()
        finger.shape = shape(*box_mesh((6, 2, 8), size, (-size[0] / 2, side * (thick + size[1] + 0.01) / 2 - size[1] / 2, high - 0.05)))
        finger.density, finger.has_gravity, finger.contact, finger.layer = 0.2 / size.prod(), False, contact, "finger"
        finger = scene.create_rigid_actor(finger)
        finger.add_boundary_condition_dofs_world_permanent(np.array([0, 2, 3, 4, 5], np.int32), np.zeros(5, real))  # slides along y only
        finger.set_external_forces_on_dofs(np.arange(3, dtype=np.int32), np.array([0, -5.0 * side, 0], real))
        finger.register_query(sdp.QueryType.TOTAL_CONTACT_FORCE)
        fingers.append(finger)
    return [(inside, points), (outside, points[nodes])], fingers


def run(args) -> dict:
    import superdex.physics as sdp

    sdp.initialize(num_worker_threads=args.threads)
    real = np.float64 if sdp.uses_double_precision() else np.float32
    scene = sdp.create_scene(args.scene)

    contact = sdp.ContactParams()
    contact.coulomb_friction_coefficient = 0.5
    if args.scene != "cushion":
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

    cells, soft, fingers, boxes = args.cells[0], [], [], []
    if args.scene == "cushion":
        soft, fingers = hang_cushion(sdp, scene, real, shape, cells, contact)
    elif args.scene == "tray":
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
        points, tets = box_mesh(*box)
        params = sdp.SoftActorParams()
        params.shape = shape(points, tets)
        params.material = material
        params.contact = contact
        soft.append((scene.create_soft_actor(params), points))

    solver, _, linear_settings, newton_settings = SOLVERS[args.run]
    solver_params = scene.get_solver_params()
    linear, non_linear = solver_params.linear_solver, solver_params.non_linear_solver
    if solver:
        linear.solver_type = getattr(sdp.LinearSolverType, solver)
        linear.preconditioner_type = sdp.PreconditionerType.BLOCK_JACOBI
        for name, value in linear_settings.items():
            setattr(linear, name, value)
        for name, value in newton_settings.items():
            setattr(non_linear, name, value)
        solver_params.linear_solver, solver_params.non_linear_solver = linear, non_linear
        scene.set_solver_params(solver_params)
    chosen = f"{linear.solver_type.name}+{linear.preconditioner_type.name}"

    def step(i):
        # Gravity sways, so that the soft bodies keep moving and every step has something to solve.
        sway = args.sway * np.sin(2 * np.pi * 2.0 * i * args.dt)
        # The cushion gets its weight little by little, while the fingers take hold of it.
        weight = min(1.0, i / args.warm_up) if fingers else 1.0
        scene.set_gravity([weight * sway, 0, weight * -9.81])
        scene.step(args.dt)

    for i in range(args.warm_up):  # everything comes to rest on what carries it; the GPU's first solves set it up
        step(i)
    profiled = args.profile and sdp.is_cuda_available()
    if profiled:
        sdp.set_cuda_profile(True)
        sdp.get_cuda_profile()
    took, newton, ended, forces = [], 0, {}, []
    for i in range(args.warm_up, args.warm_up + args.steps):
        began = time.perf_counter()
        step(i)
        took.append(1e3 * (time.perf_counter() - began))
        stats = scene.get_solver_stats()
        newton += stats.max_non_linear_iters
        ended[stats.convergence_status.name] = ended.get(stats.convergence_status.name, 0) + 1
        forces.append([np.asarray(finger.get_contact_force_world(), float).tolist() for finger in fingers])
    state = np.concatenate([world(actor, rest) for actor, rest in soft]).ravel()
    out = {
        "solver": args.run,
        "chosen": chosen,
        "dofs": sum(rest.size for _, rest in soft) + 6 * (len(fingers) + (args.scene == "tray")),
        "median_ms": float(np.median(took)),
        "mean_ms": float(np.mean(took)),
        "worst_ms": float(np.max(took)),
        "newton": int(newton),
        "ended": ended,
        "forces": forces,
        "state": state.tolist(),
    }
    if profiled:
        out["profile"] = sdp.get_cuda_profile()
    sdp.destroy_scene(scene)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", choices=tuple(DEFAULT_CELLS), default="tray")
    parser.add_argument("--cells", type=int, nargs="+", help="how fine the mesh is, one run each: cells along a cube's edge or through the thickness of the cushion")
    parser.add_argument("--cubes", type=int, default=24, help="on the tray")
    parser.add_argument("--width", type=int, default=6, help="cubes in a row on the tray")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--warm-up", type=int, default=60, help="steps before the timed ones")
    parser.add_argument("--dt", type=float, default=1 / 240)
    parser.add_argument("--threads", type=int, default=16, help="worker threads of the library")
    parser.add_argument("--youngs-modulus", type=float, default=3.0e4, help="of the soft bodies, Pa")
    parser.add_argument("--sway", type=float, default=2.0, help="sideways gravity that swings at 2 Hz, m/s^2")
    parser.add_argument("--solvers", nargs="+", choices=list(SOLVERS))
    parser.add_argument("--profile", action="store_true", help="also print where the time of the GPU solves went")
    parser.add_argument("--json", help="write every result to this file")
    parser.add_argument("--run", choices=list(SOLVERS), help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.cells = args.cells or DEFAULT_CELLS[args.scene]
    args.solvers = args.solvers or DEFAULT_SOLVERS.get(args.scene, ["cpu", "cpu-cg", "gpu", "gpu-coarse", "gpu-upstream"])

    if args.run:
        result = run(args)
        print("RESULT " + json.dumps(result))
        return

    results = []
    what = {"tray": f"{args.cubes} soft cubes on a tray", "block": "one soft block", "cushion": "a cushion held by two fingers"}[args.scene]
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
            state, forces = np.array(result.pop("state")), np.array(result.pop("forces"))
            if first is None:
                first = (result, state, forces)
            apart = np.abs(state - first[1]).max()
            # STOPPED is a step that ended at the iteration limit or on a step too small to go on: no failure.
            notes = f"  {result['ended']['DIVERGED']} steps diverged" if result["ended"].get("DIVERGED") else ""
            if forces.size:
                off = np.linalg.norm(forces - first[2], axis=2).mean() / np.linalg.norm(first[2], axis=2).mean()
                result["force_difference"] = float(off)
                notes = f", forces {100 * off:.2f} %" + notes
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
                    + (f"; {p['coarse_solves']} solves with a coarse level, computed {p['builds']} times" if p["coarse_solves"] else "")
                )
            results.append({**result, "cells": cells, "largest_difference_m": float(apart)})
    if args.json:
        with open(args.json, "w") as out:
            json.dump({"arguments": {k: v for k, v in vars(args).items() if k not in ("run", "json")}, "results": results}, out, indent=1)


if __name__ == "__main__":
    main()
