"""Tests against an independent linear program. Production module uses NumPy only."""

from unittest import TestCase
import numpy as np
from motion_triangle_box import depth, over

FACE = [[0, 1, 2]]


class Cases(TestCase):
    def test_outside_vertices_and_a_passing_middle(self):
        t = np.array(
            [
                [[-2.0, 0, 0], [2.0, 0, 0], [0, 2, 0]],
                [[2.0, 0, 0], [0, 2.0, 0], [0, 0, 2.0]],
                [[2.0, 2.0, 0.0], [0.0, 4.0, 0.0], [2.0, 3.0, 0.0]],
                [[-2.0, 1.0, 0.0], [2.0, 1.0, 0.0], [1.0, 2.0, 0.0]],
                [[2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
                [[-1.0, 2.0, 0.0], [1.0, 2.0, 0.0], [0.0, 2.0, 1.0]],
            ]
        )
        expected = np.array([1.0, 1.0 / 3.0, 0.0, 0.0, 0.0, 0.0])
        result, hit = depth(t, FACE, [1.0, 1.0, 1.0], witness=True)
        np.testing.assert_allclose(result, expected, atol=1.0e-13)
        np.testing.assert_array_equal(hit, [0, 0, -1, -1, -1, -1])
        np.testing.assert_array_equal(over(t, FACE, [1.0, 1.0, 1.0]), expected > 0)
        np.testing.assert_array_equal(over(t, FACE, [1.0, 1.0, 1.0], 0.4), expected > 0.4)

    def test_degenerate_segment_point_thin_box_and_loose_vertex(self):
        t = np.array([[[0.0, 0.0, 0.0], [-2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 0.0, 0.0]]])
        np.testing.assert_allclose(depth(t, [[1, 2, 3]], [1.0, 1.0, 0.04]), [0.04])
        np.testing.assert_array_equal(over(t, [[1, 2, 3]], [1.0, 1.0, 0.04], 0.04), [False])
        np.testing.assert_array_equal(depth(t, [[1, 1, 1]], [1.0, 1.0, 0.04]), [0.0])
        np.testing.assert_array_equal(over(t, [[1, 1, 1]], [1.0, 1.0, 0.04]), [False])
        self.assertEqual(depth(t, [[0, 0, 0]], [1.0, 1.0, 0.04], witness=True)[1].tolist(), [0])

    def test_corner_difference_from_front_plane(self):
        t = np.array([[[-0.03, 0.08, 0.025], [0.03, 0.08, 0.025], [0.0, 0.12, 0.005]]])
        h = [0.21, 0.10, 0.02]
        np.testing.assert_allclose(depth(t, FACE, h), [0.01 / 3.0], atol=1.0e-13)
        self.assertTrue(over(t, FACE, h, 0.003)[0])
        self.assertFalse(over(t, FACE, h, 0.0035)[0])

    def test_witness_is_a_real_face_across_batches(self):
        p = np.array(
            [[[0.01, 0.01, 0.01], [0.02, 0.02, 0.02], [0.03, 0.03, 0.03], [-0.15, 0.0, 0.0], [0.15, 0.0, 0.0], [0.15, 0.05, 0.0]]]
        )
        p = np.repeat(p, 55, axis=0)
        t = np.repeat([[0, 1, 2]], 5100, axis=0)
        t[-32] = [3, 4, 5]
        out, ids = depth(p, t, [0.06, 0.04, 0.05], witness=True)
        np.testing.assert_allclose(out, 0.04, atol=1.0e-12)
        np.testing.assert_array_equal(ids, len(t) - 32)
        self.assertTrue(over(p, t, [0.06, 0.04, 0.05], 0.0399).all())

    def test_invalid_or_empty(self):
        p = np.empty((3, 0, 3))
        self.assertEqual(depth(p, [], [1.0, 1.0, 1.0], witness=True)[1].tolist(), [-1, -1, -1])
        self.assertEqual(over(np.zeros((0, 3, 3)), FACE, [1.0, 1.0, 1.0]).shape, (0,))
        a = np.zeros((3, 4, 3))
        h = [0.1, 0.2, 0.3]
        for x, t, b in (
            (p, FACE, h),
            (a, [[-1, 0, 1]], h),
            (a, [[0.1, 1.0, 2.0]], h),
            (a, FACE, [0.0, 2.0, 1.0]),
            (a, FACE, [1.0, np.inf, 0.4]),
            (a[0], FACE, h),
            (np.full_like(a, np.nan), FACE, h),
        ):
            with self.assertRaises(ValueError):
                depth(x, t, b)
        for t in (-0.005, np.nan, np.inf, [0.001], True):
            with self.assertRaises(ValueError):
                over(a, FACE, h, t)

    def test_independent_program_against_random_poses(self):
        from scipy.optimize import linprog
        import warnings

        rng = np.random.default_rng(7391)
        h = np.array([0.134, 0.09, 0.021])
        batch = rng.uniform(-1.0, 1.0, (72, 3, 3)) * [0.34, 0.24, 0.09]
        old = batch.copy()
        calc, idx = depth(batch, FACE, h, witness=True)
        for f, t in enumerate(batch):
            A = np.column_stack((np.r_[t.T, -t.T], np.ones(6)))
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Unrecognized options detected:.*threads.*")
                solution = linprog(
                    [0.0, 0.0, 0.0, -1.0],
                    A_ub=A,
                    b_ub=np.r_[h, h],
                    A_eq=[[1.0, 1.0, 1.0, 0.0]],
                    b_eq=[1.0],
                    bounds=[(0.0, None)] * 3 + [(None, None)],
                    method="highs",
                    options={"threads": 1},
                )
            self.assertTrue(solution.success)
            self.assertAlmostEqual(calc[f], max(0.0, -solution.fun), places=8)
            self.assertEqual(idx[f], 0 if calc[f] > 0.0 else -1)
        for limit in (0.0, 0.001, 0.005, 0.013, 0.02, 0.021):
            np.testing.assert_array_equal(over(batch, FACE, h, limit), calc > limit)
        np.testing.assert_array_equal(batch, old)

    def test_strict_threshold_roundoff_and_one_ulp(self):
        # h - (h-x) can round to the next representable x. The strict test
        # compares a depth, so equality must still return False.
        x = np.asarray([0.03553571775056206, 0.1091886465742685, 0.43109546214207944])
        h = np.asarray([0.8070825496980333, 0.38794176961937155, 0.8907518285224644])
        value = float(np.min(h - np.abs(x)))
        for n in (1, 199):
            p = np.broadcast_to(x, (4, n, 3)).copy()
            p[0, 0, 0] = 1.2
            t = [[0, 0, 0]]
            np.testing.assert_array_equal(depth(p, t, h), [0.0, value, value, value])
            for limit in (np.nextafter(value, 0.0), value, np.nextafter(value, np.inf)):
                np.testing.assert_array_equal(over(p, t, h, limit), depth(p, t, h) > limit)

    def test_reordered_frames_and_noncontiguous_vertex_coordinates(self):
        p = np.empty((81, 219, 3))
        p[:] = [1.5, 3.0, 9.0]
        p[3::5, 2] = [0.1, 0.1, 0.1]
        p[5::9, 4] = [0.0, 0.0, 0.0]
        p[7, 1] = [100.0, 100.0, 100.0]
        p = p[::-2, :, ::-1]
        faces = np.array([[2, 2, 2], [4, 4, 4]], np.uint32)
        expected = np.maximum(0.0, 0.2 - np.abs(p[:, [2, 4]]).max(axis=2).min(axis=1))
        got, ids = depth(p, faces, [0.2] * 3, witness=True)
        np.testing.assert_array_equal(expected, got)
        np.testing.assert_array_equal(got > 0.0, ids >= 0)
        for limit in (0.001, 0.10, 0.199999999, 0.2):
            np.testing.assert_array_equal(over(p, faces, [0.2] * 3, limit), got > limit)
