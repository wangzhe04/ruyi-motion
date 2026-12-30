"""A patch still follows the same joints. Historical takes use their original arithmetic."""
import sys
import unittest
from unittest.mock import patch

import numpy as np

import motion_rules
import motion_skin
from motion_surface import Patch


def rotations(rng, shape):
    yaw = rng.uniform(-np.pi, np.pi, size=shape)
    out = np.broadcast_to(np.eye(3), shape+(3, 3)).copy()
    out[..., 0, 0] = out[..., 2, 2] = np.cos(yaw)
    out[..., 0, 2] = np.sin(yaw)
    out[..., 2, 0] = -np.sin(yaw)
    return out


def sample(count=173, frames=25, influences=5):
    rng = np.random.default_rng(72)
    bind = np.broadcast_to(np.eye(4), (9, 4, 4)).copy()
    bind[:, :3, :3] = rotations(rng, (9,))
    bind[:, :3, 3] = rng.normal(size=(9, 3))
    points, normals = rng.normal(size=(2, count, 3))
    indices = rng.integers(0, 9, (count, influences))
    weights = rng.random((count, influences))
    if influences > 1:
        indices[::3, 0] = indices[::3, 1]  # two influences may be on the same joint
        weights[::4, 1:] = 0.
    skin = Patch(np.arange(count), points, normals, indices, weights, bind)
    return skin, rotations(rng, (frames, 9)), rng.normal(size=(frames, 9, 3))


def pose(data, rule):
    skin, r, p = data
    with motion_rules.by(rule):
        return skin.points_at(r, p), skin.normals_at(r)


class SparseSkin(unittest.TestCase):
    def check(self, data):
        old = pose(data, 11)
        current = pose(data, 12)
        for a, b in zip(old, current):
            self.assertEqual(a.shape, b.shape)
            self.assertEqual(b.dtype, np.float64)
            np.testing.assert_allclose(a, b, rtol=0., atol=3e-12)
        return current

    def test_counts_weights_wide_offsets_and_historical_replay(self):
        for count, frames, influences in ((27, 259, 1), (1024, 2, 2), (50, 64, 4), (289, 70, 7)):
            with self.subTest(count=count, frames=frames, influences=influences):
                skin, r, p = sample(count, frames, influences)
                p += [970., -.7, -880.]
                data = skin, r, p
                legacy = pose(data, 11)
                self.check(data)
                self.assertTrue(all(skin._maps[k] is not None for k in (True, False)))
                with patch.object(skin, "_map", side_effect=AssertionError("made the same map twice")):
                    self.check((skin, r[::-1], p[::-1]))
                for version in (9, 10, 11):
                    for a, b in zip(legacy, pose(data, version)):
                        np.testing.assert_array_equal(a, b)

    def test_maps_are_lazy_for_small_batches_and_legacy_receipts(self):
        for count, n, version in ((0, 200, 12), (2500, 0, 12), (1000, 2, 12), (257, 50, 11)):
            with self.subTest(count=count, frames=n, version=version):
                data = sample(count, n)
                with patch.object(data[0], "_map", side_effect=AssertionError("unnecessary setup")):
                    points, normals = pose(data, version)
                self.assertEqual(points.shape, (n, count, 3))
                self.assertEqual(normals.shape, (n, count, 3))
                self.assertEqual(data[0]._maps, {})

    def test_missing_sparse_library_keeps_the_original_computation(self):
        data = sample()
        expected = pose(data, 11)
        with patch.dict(sys.modules, {"scipy.sparse": None}):
            actual = pose(data, 12)
        for a, b in zip(expected, actual):
            np.testing.assert_array_equal(a, b)

    def test_no_false_normal_or_hidden_nonfinite_transform(self):
        data = sample()
        skin, r, p = data
        skin.normals[:] = 0.
        skin.joints[0] = [0, 1, 2, 3]
        skin.share[0] = [1., 0., 0., 0.]
        r[0, 3] = np.nan
        p[1, 2] = np.nan
        with np.errstate(invalid="ignore"):
            points, normals = self.check(data)
            self.assertTrue(np.isnan(points[:2, 0]).all())
            self.assertTrue(np.isnan(normals).all())
            r[:] = np.eye(3)
            self.assertTrue(np.isnan(self.check(data)[1]).all())

    def test_reference_mesh_single_axis_and_noncontiguous_frames(self):
        rng = np.random.default_rng(15)
        r = rotations(rng, (18, 77))[::2]
        p = rng.uniform(-1., 1., size=(18, 77, 3))[::2]
        for skin in (motion_skin.whole(), motion_skin._every("left-hand"), motion_skin.patches()["right-leg"][0]):
            with self.subTest(vertices=skin.count):
                points, _ = self.check((skin, r, p))
                with motion_rules.by(12):
                    height = skin.points_at(r[:, :, 1:2], p[:, :, 1:2])
                np.testing.assert_allclose(height, points[..., 1:2], rtol=0., atol=1e-12)


if __name__ == "__main__":
    unittest.main()
