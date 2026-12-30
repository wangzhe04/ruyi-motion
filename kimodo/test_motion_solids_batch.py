"""Batched convex projection preserves the serial worker's result and bounds scratch space."""
from unittest import TestCase, mock

import numpy as np

import motion_rules as rules
import motion_solids as solids


class HullBatch(TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1527)
        self.box = solids.Solid(dict(shape="convex", points=[[x, y, z] for x in (-1., 1.) for y in (-1., 1.) for z in (-1., 1.)]))

    def compare(self, shape, points, expected=True):
        with rules.by(18), mock.patch.object(solids, "_project_faces", side_effect=AssertionError("legacy path")):
            before = shape._on_hull(points)
        with rules.by(19), mock.patch.object(solids, "_project_faces", wraps=solids._project_faces) as project:
            after = shape._on_hull(points)
            self.assertEqual(project.called, expected)
        self.assertEqual(before.shape, after.shape)
        self.assertEqual(before.dtype, after.dtype)
        self.assertEqual(before.tobytes(), after.tobytes())

    def test_odd_even_random_nonaligned_and_near_boundary(self):
        for count in (4, 6, 9, 16, 32):
            vertices = self.rng.normal(size=(count, 3))+[.12, -1.9, .47]
            shape = solids.Solid(dict(shape="convex", points=vertices.tolist()))
            for n in (1, 2, 3, 5, 9, 56, 127, 256):
                points = self.rng.normal(size=(n+1, 3))[1:]
                self.compare(shape, points)
            faces = shape.hull[2]
            at = np.concatenate([vertices, faces.mean(axis=1), .5*(faces[:, 0]+faces[:, 1])])
            self.compare(shape, np.concatenate([at, at-1e-10, at+1e-10]))

    def test_ties_and_public_distance_surface(self):
        at = np.array([[0., 0., 0.], [2., 2., 2.], [1., 0., 0.], [-1., -1., 0.], [1., 1., -1.], [1.2, 1.1, 1.]])
        self.compare(self.box, at)
        with rules.by(18):
            expected = self.box.surface(at), self.box.distance(at)
        with rules.by(19):
            for a, b in zip(expected, (self.box.surface(at), self.box.distance(at))):
                self.assertEqual(a.tobytes(), b.tobytes())

    def test_large_and_empty_arrays_use_original_path(self):
        for n in (0, 1025, 2060):
            self.compare(self.box, self.rng.normal(size=(n, 3)), False)
        self.compare(self.box, self.rng.normal(size=(1024, 3)))
        self.compare(self.box, self.rng.normal(size=(20, 3))[::2], False)
        self.compare(self.box, self.rng.normal(size=(5, 3)).astype("f4"), False)
        cloud = self.rng.normal(size=(32, 3))
        cloud /= np.linalg.norm(cloud, axis=1, keepdims=True)
        hull = solids.Solid(dict(shape="convex", points=cloud.tolist()))
        self.assertEqual(len(hull.hull[2]), 60)
        self.compare(hull, self.rng.normal(size=(273, 3)))
        self.compare(hull, self.rng.normal(size=(274, 3)), False)

    def test_invalid_and_degenerate_input(self):
        with np.errstate(invalid="ignore", over="ignore"):
            self.compare(self.box, np.array([[np.nan, 0., np.inf], [1., 1., 1.]]), False)
            self.compare(self.box, np.full((3, 3), 1e300))
        malformed = np.ones((2, 2), float)
        for version in (18, 19):
            with rules.by(version), self.assertRaises(ValueError):
                self.box._on_hull(malformed)
        faces = self.box.hull[2]
        faces[0] = faces[0, 0]
        self.compare(self.box, self.rng.normal(size=(13, 3)))
