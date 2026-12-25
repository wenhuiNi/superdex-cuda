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

# Added by superdex-cuda; not part of upstream SuperDex.

from __future__ import annotations

import itertools
import unittest
from test.conftest import (
    MochiTestBase,
    np_real,
    small_cube_tet_mesh_connectivity,
    small_cube_tet_mesh_coordinates,
)

import numpy as np
import superdex.physics as mochi

requires_cuda = unittest.skipUnless(mochi.is_cuda_available(), "Requires MOCHI_USE_CUDA=ON and a CUDA device")


def cube_mesh(cells: int, side: float, centre=(0.0, 0.0, 0.0)):
    """Nodes and tetrahedra of a cube of cells**3 cells, six tetrahedra to a cell."""
    n = cells + 1
    grid = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3)
    points = (grid / cells - 0.5) * side + np.asarray(centre)
    corner = grid[(grid < cells).all(1)]
    tets = []
    for order in itertools.permutations(range(3)):
        first, second = np.eye(3, dtype=int)[list(order[:2])]
        path = [corner, corner + first, corner + first + second, corner + 1]
        tets.append(np.stack([(p[:, 0] * n + p[:, 1]) * n + p[:, 2] for p in path], 1))
    tets = np.concatenate(tets)
    a, b, c, d = (points[tets[:, i]] for i in range(4))
    inverted = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) < 0
    tets[inverted] = tets[inverted][:, [0, 2, 1, 3]]
    return points.astype(np_real).ravel(), tets.astype(np.int32).ravel()


class TestContactBulk(MochiTestBase):
    def _stacked_boxes(self):
        """Two boxes, one on the other, on the ground; both report their contact points."""
        scene = mochi.create_scene("My Scene")
        scene.set_gravity([0, -9.8, 0])
        ground_params = mochi.RigidActorParams()
        ground_params.shape = mochi.create_plane_shape(normal=[0, 1, 0], distance=-0.105)
        ground_params.is_static = True
        scene.create_rigid_actor(ground_params)
        lower = self._create_rigid_box_actor(scene)
        params = mochi.RigidActorParams()
        raised = small_cube_tet_mesh_coordinates.reshape(-1, 3) + np.array([0, 0.205, 0], np_real)
        params.shape = mochi.create_tet_mesh_shape(raised.ravel(), small_cube_tet_mesh_connectivity)
        upper = scene.create_rigid_actor(params)
        queries = [(actor, actor.register_query(type=mochi.QueryType.CONTACT_POINTS)) for actor in (upper, lower)]
        for _i in range(1000):
            scene.step(0.01)
            if len(upper.get_contact_points_world()) > 0:
                break
        self.assertGreater(len(upper.get_contact_points_world()), 0)
        return scene, lower, upper, queries

    def _close(self, scene, queries):
        for actor, handle in queries:
            actor.cancel_query(handle)
        mochi.destroy_scene(scene)

    def test_contact_points_world_bytes(self):
        scene, lower, _upper, queries = self._stacked_boxes()
        layout = np.dtype(mochi.contact_point_dtype())
        points = lower.get_contact_points_world().tolist()
        raw = np.frombuffer(lower.get_contact_points_world_bytes(), layout)
        self.assertEqual(len(points), len(raw))
        self.assertEqual(sorted(layout.names), sorted(n for n in dir(mochi.ContactPoint) if not n.startswith("_")))
        for point, row in zip(points, raw):
            for name in layout.names:
                if name.startswith("actor"):
                    self.assertEqual(getattr(point, name).value, row[name])
                else:
                    np.testing.assert_array_equal(np.asarray(getattr(point, name), layout[name].base), row[name])
        self._close(scene, queries)

    def test_contact_sides_bytes(self):
        scene, lower, upper, queries = self._stacked_boxes()

        def expected(actor):
            rows = []
            for point in actor.get_contact_points_world().tolist():
                first = point.actor_a == actor.get_handle()
                place = point.pos_a if first else point.pos_b
                rows.append([*place, *(np.asarray(point.force, float) * (1 if first else -1))])
            return np.array(rows, float)

        sides = np.frombuffer(upper.get_contact_sides_bytes()).reshape(-1, 6)
        np.testing.assert_array_equal(expected(upper), sides)
        # The lower box carries the upper one: the force on the upper one points up, at its underside.
        self.assertGreater(sides[:, 4].sum(), 0)
        self.assertLess(sides[:, 1].max(), 0.15)

        both = np.frombuffer(upper.get_contact_sides_bytes(lower)).reshape(-1, 6)
        np.testing.assert_array_equal(np.concatenate([expected(upper), expected(lower)]), both)
        # The lower box is pressed from above and carried from below.
        of_lower = both[len(sides) :]
        self.assertGreater(len(of_lower), len(sides))
        self.assertLess(of_lower[of_lower[:, 1] > 0, 4].sum(), 0)
        self.assertGreater(of_lower[of_lower[:, 1] < 0, 4].sum(), 0)
        np.testing.assert_array_equal(sides, np.frombuffer(upper.get_contact_sides_bytes(also=None)).reshape(-1, 6))
        self._close(scene, queries)

    def test_contact_bytes_need_a_registered_query(self):
        scene = mochi.create_scene("My Scene")
        box = self._create_rigid_box_actor(scene)
        with self.assertRaises(Exception) as from_objects:
            box.get_contact_points_world()
        for read in (box.get_contact_points_world_bytes, box.get_contact_sides_bytes):
            with self.assertRaises(type(from_objects.exception)):
                read()
        mochi.destroy_scene(scene)

    def test_bin_contact_grid(self):
        rng = np.random.default_rng(3)
        nx, ny, pitch = 6, 9, 0.002
        offset = (nx / 2, 1.5)
        points = rng.uniform(-0.012, 0.022, (500, 3))
        forces = rng.normal(size=(500, 3))
        present = rng.random((nx, ny)) > 0.2

        cell = np.floor(points[:, :2] / pitch + offset).astype(int)
        inside = ((cell >= 0) & (cell < (nx, ny))).all(1)
        inside[inside] &= present[tuple(cell[inside].T)]
        self.assertTrue(40 < inside.sum() < 460)
        normal_expected = np.zeros((nx, ny))
        shear_expected = np.zeros((nx, ny, 2))
        for (i, j), force in zip(cell[inside], forces[inside]):  # in the order of the points, as the sums are
            normal_expected[i, j] += -force[2]
            shear_expected[i, j] += force[:2]

        normal, shear, outside = mochi.bin_contact_grid(
            points.tobytes(), forces.tobytes(), pitch, nx, ny, *offset, present.astype(np.uint8).tobytes()
        )
        np.testing.assert_array_equal(normal_expected, np.frombuffer(normal).reshape(nx, ny))
        np.testing.assert_array_equal(shear_expected, np.frombuffer(shear).reshape(nx, ny, 2))
        np.testing.assert_array_equal(forces[~inside, 2], np.frombuffer(outside))

        empty = mochi.bin_contact_grid(b"", b"", pitch, nx, ny, *offset, present.astype(np.uint8).tobytes())
        self.assertEqual((nx * ny * 8, nx * ny * 16, 0), tuple(len(part) for part in empty))
        with self.assertRaises(ValueError):
            mochi.bin_contact_grid(points.tobytes(), forces[:-1].tobytes(), pitch, nx, ny, *offset, bytes(nx * ny))
        with self.assertRaises(ValueError):
            mochi.bin_contact_grid(points.tobytes(), forces.tobytes(), pitch, nx, ny, *offset, bytes(nx * ny - 1))


class TestCuda(MochiTestBase):
    def _drop_cube(self, cells: int, solver, steps: int = 60):
        """A soft cube dropped on the ground: how its nodes and its root have moved after ``steps`` steps."""
        scene = mochi.create_scene("My Scene")
        scene.set_gravity([0, 0, -9.8])
        ground_params = mochi.RigidActorParams()
        ground_params.shape = mochi.create_plane_shape(normal=[0, 0, 1], distance=0)
        ground_params.is_static = True
        scene.create_rigid_actor(ground_params)

        material = mochi.SoftMaterialParams()
        material.type = mochi.SoftMaterialType.NEO_HOOKEAN
        material.density = 200.0
        law = material.neo_hookean
        law.youngs_modulus, law.poisson_ratio = 5.0e3, 0.3
        material.neo_hookean = law
        params = mochi.SoftActorParams()
        coordinates, connectivity = cube_mesh(cells, 0.1, (0.0, 0.0, 0.052))
        params.shape = mochi.create_tet_mesh_shape(coordinates, connectivity)
        params.material = material
        cube = scene.create_soft_actor(params)

        solver_params = scene.get_solver_params()
        linear = solver_params.linear_solver
        linear.solver_type = solver
        linear.preconditioner_type = mochi.PreconditionerType.BLOCK_JACOBI
        solver_params.linear_solver = linear
        scene.set_solver_params(solver_params)

        for _i in range(steps):
            scene.step(1 / 240)
        # The displacements are those in the cube's own frame; its root holds the rest of its motion.
        moved = np.asarray(cube.get_displacements(), float).reshape(-1, 3)
        root = np.asarray(cube.get_root_transform().translation, float)
        mochi.destroy_scene(scene)
        return moved, root

    def test_cuda_queries(self):
        self.assertIsInstance(mochi.is_cuda_available(), bool)
        profile = mochi.get_cuda_profile(clear=False)
        for key in ("solves", "block_rows", "blocks", "iterations", "gather_ms", "fill_ms", "upload_ms", "solve_ms"):
            self.assertIn(key, profile)
        for key in ("block", "scalar_blocks", "regrouped"):
            self.assertEqual({"matrices", "blocks", "ms"}, set(profile[key]))

    @requires_cuda
    def test_cuda_cg_agrees_with_cpu_cg(self):
        mochi.set_cuda_profile(True)
        self.addCleanup(mochi.set_cuda_profile, False)
        mochi.get_cuda_profile()
        on_cpu, root_on_cpu = self._drop_cube(8, mochi.LinearSolverType.CG)
        self.assertEqual(0, mochi.get_cuda_profile()["solves"])
        on_gpu, root_on_gpu = self._drop_cube(8, mochi.LinearSolverType.CUDA_CG)
        profile = mochi.get_cuda_profile()
        self.assertGreater(profile["solves"], 0)
        self.assertEqual(9**3 * profile["solves"], profile["block_rows"])
        self.assertGreater(profile["iterations"], 0)
        # The cube has sunk under its weight by more than a millimetre, and the same way on both.
        self.assertGreater(np.abs(on_cpu).max(), 1e-3)
        # Measured with CUDA 12.8 on an RTX 6000 Ada: 5e-9 m between the two.
        np.testing.assert_allclose(on_gpu, on_cpu, atol=1e-6)
        np.testing.assert_allclose(root_on_gpu, root_on_cpu, atol=1e-6)

    @requires_cuda
    def test_small_islands_stay_on_the_cpu(self):
        mochi.set_cuda_profile(True)
        self.addCleanup(mochi.set_cuda_profile, False)
        mochi.get_cuda_profile()
        self._drop_cube(2, mochi.LinearSolverType.CUDA_CG, steps=20)  # 27 nodes, 81 degrees of freedom
        self.assertEqual(0, mochi.get_cuda_profile()["solves"])


if __name__ == "__main__":
    unittest.main()
