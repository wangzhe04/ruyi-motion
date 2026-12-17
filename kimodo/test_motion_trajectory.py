"""Scalar and public-schema tests for actual, source-frame root coordinates."""
import json
import math
import random
import unittest

import jsonschema
import numpy as np

import motion_audition as audition
import motion_hyperlink as link
import motion_trajectory as trajectory
import plugin


def point(frame, x, z):
    return dict(frame=frame, x=x, z=z)


def route(*points, mode="keys", tolerance=0.):
    return dict(mode=mode, points=list(points), toleranceMetres=tolerance)


class WorldTrajectory(unittest.TestCase):
    def test_keys_vs_linear_absolute_axes_euclidean_error_and_earliest_peak(self):
        # The whole route goes along negative X. Vertical motion, a stale FK cache and
        # a synthetic smoothed trajectory have no bearing on the actual root gate.
        roots = np.array([[7, 86, -9], [6, -6, -9], [8, .8, -5], [7, .4, -5], [3, 5, -9], [2, 96, -9]])
        data = dict(root_positions=roots, smooth_root_pos=np.zeros_like(roots),
                    posed_joints=np.zeros((len(roots), 77, 3)))
        target = route(point(1, 6, -9), point(4, 3, -9))
        self.assertEqual(trajectory.measure(data, target),
                         dict(trajectoryErrorMetres=0., trajectoryPeakFrame=1, trajectoryMeasuredFrames=2))
        whole = dict(target, mode="linear", toleranceMetres=5.)
        metrics = trajectory.measure(data, whole)
        self.assertEqual(metrics, dict(trajectoryErrorMetres=5., trajectoryPeakFrame=2, trajectoryMeasuredFrames=4))
        self.assertEqual(list(audition._gates(dict(measurements=metrics), dict(trajectoryXZ=whole))), [])
        fail = dict(whole, toleranceMetres=4.99)
        gate = next(audition._gates(dict(measurements=metrics), dict(trajectoryXZ=fail)))
        self.assertEqual(gate, dict(metric="trajectoryXZ", action="review_trajectory", limit=4.99,
                                    value=5., frames=[2, 3]))

    def test_uneven_corners_do_not_extrapolate_or_realign_origin(self):
        roots = np.array([[999, 4, -111], [-12, 0, 2], [-11, 0, 3], [-10, 0, 4],
                          [-10, 1, 3], [-10, 1, 2], [-10, 1, 1], [-10, 1, 0], [-303, 0, 75]], dtype=float)
        target = route(point(1, -12, 2), point(3, -10, 4), point(7, -10, 0), mode="linear")
        data = dict(root_positions=roots)
        self.assertEqual(trajectory.measure(data, target),
                         dict(trajectoryErrorMetres=0., trajectoryPeakFrame=1, trajectoryMeasuredFrames=7))
        roots[:, 0] += 2.
        self.assertEqual(trajectory.measure(data, target)["trajectoryErrorMetres"], 2.)
        for mode in ("keys", "linear"):
            self.assertEqual(trajectory.measure(data, route(point(5, -8, 2), mode=mode)),
                             dict(trajectoryErrorMetres=0., trajectoryPeakFrame=5, trajectoryMeasuredFrames=1))

    def test_partial_window_is_never_truncated_and_missing_data_never_passes(self):
        target = route(point(0, 400, 20), point(3, 0, 0))
        for data in [{}, dict(root_positions=np.zeros((3, 3))), dict(root_positions=np.zeros((5, 2))),
                     dict(root_positions=np.full((4, 3), np.inf)), dict(root_positions=np.zeros((4, 3), bool))]:
            for mode in ("keys", "linear"):
                bound = dict(target, mode=mode)
                metrics = trajectory.measure(data, bound)
                self.assertEqual(metrics, dict(trajectoryErrorMetres=None, trajectoryPeakFrame=None,
                                               trajectoryMeasuredFrames=0))
                gate = next(audition._gates(dict(measurements=metrics), dict(trajectoryXZ=bound)))
                self.assertEqual(gate, dict(metric="trajectoryXZ", action="missing_evidence",
                                            value=None, limit=0., frames=None))

    def test_irregular_paths_against_independent_scalar_distance(self):
        rng = random.Random(6021)
        for count in (2, 3, 8, 37, 64):
            keys = sorted(rng.sample(range(300), count))
            points = [point(i, rng.uniform(-50., 50.), rng.uniform(-50., 50.)) for i in keys]
            actual = [[rng.uniform(-50., 50.) for _ in range(3)] for i in range(300)]
            for mode in ("keys", "linear"):
                expected = {}
                for a, b in zip(points, points[1:]):
                    frames = (a["frame"], b["frame"]) if mode == "keys" else range(a["frame"], b["frame"]+1)
                    for i in frames:
                        t = (i-a["frame"])/(b["frame"]-a["frame"])
                        goal = [a[k]*(1.-t)+b[k]*t for k in ("x", "z")]
                        expected[i] = math.dist(goal, (actual[i][0], actual[i][2]))
                result = trajectory.measure(dict(root_positions=actual), route(*points, mode=mode))
                self.assertEqual(result["trajectoryMeasuredFrames"], len(expected))
                self.assertEqual(result["trajectoryPeakFrame"], max(expected, key=expected.get))
                self.assertAlmostEqual(result["trajectoryErrorMetres"], max(expected.values()), places=11)
                json.dumps(result, allow_nan=False)

    def test_schema_and_worker_reject_ambiguous_frames_and_invalid_bounds(self):
        self.assertTrue(link.capabilities()["capabilities"]["trajectoryXZ"])
        schema = plugin.TOOLS["motion_audition"]["inputSchema"]["properties"]["criteria"]["properties"]["trajectoryXZ"]
        self.assertEqual(schema, trajectory.SCHEMA)
        jsonschema.Draft202012Validator.check_schema(schema)
        for bound in [route(point(0, -10000, 10000)), route(*[point(i, 0., 0.) for i in range(64)]),
                      route(point(9599, 0., 0.), mode="linear", tolerance=1000.)]:
            jsonschema.validate(bound, schema)
            audition.validate(dict(motions=["inbox/test.npz"], criteria=dict(trajectoryXZ=bound)))
        key = point(12, 0., 5.)
        for bound in [{}, route(), route(*[point(i, 0., 0.) for i in range(65)]),
                      route(point(-1, 1., 0.)), route(point(9600, 0., 0.)), route(point(True, 0., 0.)),
                      route(point(.5, 0., 0.)), route(point(0, False, 0)), route(point(0, -10001, 0.)),
                      route(dict(key, y=1)), route(dict(frame=0, z=1)), route(key, mode="step"),
                      route(key, tolerance=-.01), route(key, tolerance=1001.), route(key, tolerance=True),
                      dict(route(key), origin="first"), dict(points=[key], toleranceMetres=1.)]:
            with self.subTest(bound=bound):
                with self.assertRaises(jsonschema.ValidationError):
                    jsonschema.validate(bound, schema)
                with self.assertRaises(ValueError):
                    trajectory.validate(bound)
        for bound in [route(key, key), route(key, point(1, 0, 0)), route(point(1, float("nan"), 0)),
                      route(key, tolerance=float("nan")), route(point(12, 4., float("inf")))]:
            with self.subTest(bound=bound), self.assertRaises(ValueError):
                audition.validate(dict(motions=["inbox/test.npz"], criteria=dict(trajectoryXZ=bound)))


if __name__ == "__main__":
    unittest.main()
