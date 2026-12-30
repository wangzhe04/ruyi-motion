"""Boundary and equivalence checks for the local geometry fast paths. CPU only."""
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np
from scipy.spatial import cKDTree

import motion_clearance as clearance
import motion_geometry_cache as cache
import motion_selfclip as clip
from motion_solids import Solid


class GeometryFastPaths(TestCase):
    def test_box_keeps_the_reference_order_for_turns_views_and_edges(self):
        rng = np.random.default_rng(731)
        for extra in ({}, {"turn": [20., -39., 10.]}):
            solid = Solid(dict(boxMin=[-.4, -.2, -.1], boxMax=[.4, .2, .1], **extra))
            points = rng.normal(size=(411, 3))
            points[:8] = solid.corners
            points[8] = 0.
            for array in (points[:0], points[0], points[1:128], points[1:129], points,
                          points[:-1].reshape(10, -1, 3), points[::-2], points.astype("f4"),
                          np.broadcast_to(points[0], (5, 3, 28, 3)), np.asfortranarray(points)):
                x = array.copy()
                away = np.abs((array-solid.middle) @ solid.turned)-solid.half
                old = np.linalg.norm(np.maximum(away, 0.), axis=-1)+np.minimum(away.max(axis=-1), 0.)
                new = solid.distance(array)
                self.assertEqual((old.shape, old.dtype, old.tobytes()), (new.shape, new.dtype, new.tobytes()))
                np.testing.assert_array_equal(array, x)

    def test_round_shapes_match_the_unbatched_formula(self):
        rng = np.random.default_rng(514)
        for kind in ("capsule", "cylinder", "ring"):
            row = (dict(center=[.3, 1., .5], axis=[.5, .8, .2], thickness=.02)
                   if kind == "ring" else {"from": [.03, .11, .05], "to": [.44, .8, .03]})
            solid = Solid(dict(shape=kind, radius=.07, **row))
            x = rng.normal(size=(23, 129, 3))
            for p in (x, x[:, 3::2], x[:1, :127], np.asfortranarray(x), x.astype("f4")):
                def ordinary(delta):
                    return np.linalg.norm(delta, axis=-1)

                with mock.patch("motion_solids._length", ordinary):
                    old = solid.distance(p)
                self.assertEqual(old.tobytes(), solid.distance(p).tobytes())

    def test_depth_only_keeps_the_six_neighbours_and_does_not_write_normals(self):
        rng = np.random.default_rng(3126)
        body = rng.normal(size=(701, 3))*.1
        ways = body/np.linalg.norm(body, axis=1, keepdims=True)
        own = np.arange(len(body)) % 5 != 0
        tree = cKDTree(body)
        ways.flags.writeable = False
        for points in (body[:0], body, body[:100]*.5, body[::4]*12):
            first, directions = clip.inside(points, body, ways, own, tree)
            again, null = clip.inside(points, body, ways, own, tree, directions=False)
            self.assertEqual(first.tobytes(), again.tobytes())
            self.assertEqual(directions.shape, points.shape)
            self.assertIsNone(null)

    def test_moments_keep_both_endpoints_and_exact_subframes(self):
        rng = np.random.default_rng(241)
        for n in (0, 1, 2, 17, 149):
            for speed in (0., .01, .1, 2.):
                x = speed*rng.normal(size=(n, 3, 3))
                gap = rng.choice([.01, clearance._NEAR, .16, 1.], size=(n, 3))
                here = (gap < clearance._NEAR).any(axis=1)
                way = np.linalg.norm(np.diff(x, axis=0), axis=-1)
                between = np.minimum(gap[1:], gap[:-1])-way/2 < clearance._NEAR
                expected = []
                for f in range(n):
                    if here[f] or f and between[f-1].any() or f+1 < n and between[f].any():
                        expected.append((f, 0.))
                    if f+1 < n and between[f].any():
                        count = min(clearance._LOOKS, int(np.ceil(way[f][between[f]].max()/clearance._STEP)))
                        expected.extend((f, k/count) for k in range(1, count))
                self.assertEqual(clearance.looks(gap, x, None), expected)

    def test_finger_on_one_side_and_finger_through_a_panel(self):
        solid = Solid(dict(boxMin=[-.15, -.15, -.03], boxMax=[.15, .15, .03]))
        normals, offsets = clearance.halves(solid)
        for sideways in (0., .15, .1500001):
            line = np.array([[sideways, 0., -.10], [sideways, 0., .0], [sideways, 0., .11]])
            hit = clearance._past(line, normals, offsets)
            if sideways > .15:
                self.assertIsNone(hit)
            else:
                self.assertIsNotNone(hit)
                self.assertGreater(hit[0], .05)

    def test_before_only_subtracts_and_an_exact_threshold_still_compares(self):
        prior = SimpleNamespace(xyz=np.zeros((7, 77, 3)))
        xyz = np.zeros((5, 77, 3))

        def measured(d):
            return ([(f, 0.) for f in range(5)], np.full(5, d), np.zeros((5, 3)),
                    np.zeros((5, 3)), ["LeftHand"]*5)

        def report(d):
            return clip._summary(xyz, lambda pair: measured(d), pairs=(("left-hand", "torso"),), before=prior)

        with mock.patch.object(clip, "_soft", return_value=0.), mock.patch.object(clip, "_name", return_value="belly"), \
                mock.patch.object(clip, "depths", return_value=measured(.0)) as old:
            self.assertEqual(report(np.nextafter(.02, 0.)), [])
            old.assert_not_called()
            self.assertEqual(report(.02)[0]["depthMetres"], .02)
            old.assert_called_once()
            old.return_value = measured(.025)
            self.assertEqual(report(.026), [])
            self.assertEqual(report(.036)[0]["depthMetres"], .036)

    def test_repair_attempts_do_not_exhaust_receipt_cache_or_weaken_byte_limit(self):
        calls = []

        @cache.remember("legs")
        def read(x, **kw):
            calls.append(1)
            return [x.copy()]

        key = dict(pairs=(("left-leg", "right-leg"),))
        with cache.job() as stats:
            for i in range(18):
                read(np.array([i], dtype=float), **key)
            read(np.array([17.]), **key)[0][0] = -5
            self.assertEqual(read(np.array([17.]), **key)[0][0], 17.)
            self.assertEqual(len(calls), 18)
            read(np.array([np.nextafter(17., 18.)]), **key)
            self.assertEqual(len(calls), 19)
            for i in range(cache._ENTRIES*2):
                read(np.array([i+60.]), **key)
            self.assertEqual(stats["entries"], cache._ENTRIES)
            self.assertLessEqual(stats["bytes"], 8*1024**2)
        with cache.job() as stats, mock.patch.object(cache, "_BYTES", 128):
            read(np.array([17.]), **key)
            self.assertEqual(stats["entries"], 0)
