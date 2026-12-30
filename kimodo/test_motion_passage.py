"""A declared crossing checks the skin against the named geometry, including intervening motion."""
from copy import deepcopy
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import motion_fit
import motion_fit_solve
import motion_keys
import motion_passage as passage
import motion_rules
import motion_solids
import motion_task
from test_motion_interaction import standing, stage
from test_motion_keys import KeyTests


def boxes(width=.88):
    return [dict(name="left", kind="frame", boxMin=[-2., 0., -.05], boxMax=[-width, 2.4, .05]),
            dict(name="right", kind="frame", boxMin=[width, 0., -.05], boxMax=[2., 2.4, .05])]


def wish(**more):
    return dict(dict(jambs=["left", "right"], startFrame=0, endFrame=11, minSideDegrees=50.), **more)


def walk(angle=80., offset=0., stop=1., spin=0., width=.88, **more):
    r, p = standing(11)
    p[:, 2] = np.linspace(-1., stop, len(p))
    p[:, 0] = offset
    r[:, 0] = Rotation.from_euler("y", angle+spin, degrees=True).as_matrix() @ r[:, 0]
    turn = Rotation.from_euler("y", spin, degrees=True).as_matrix()
    p = p @ turn.T
    scene = motion_fit.moved(dict(poses=[], obstacles=boxes(width)), [0., 0., 0.], spin)
    return stage(r, p, obstacles=scene["obstacles"]+more.pop("extra", []), **more)


class Passage(unittest.TestCase):
    def setUp(self):
        self.enterContext(motion_rules.by(25))

    def test_no_effect_on_a_legacy_report_and_invalid_requests(self):
        req = dict(taskChecks=dict(passages=[wish()]))
        with motion_rules.by(24), self.assertRaisesRegex(ValueError, "25"):
            motion_task.validate(req)
        motion_task.validate(req, 11)
        for edit in (dict(jambs=["left"]), dict(jambs=["left", "left"]), dict(jambs=()), dict(jambs=[1, 2]),
                     dict(avoid=[]), dict(avoid=["left"]), dict(avoid=["bad"]*9), dict(clearanceMetres=-.005),
                     dict(clearanceMetres=True), dict(minSideDegrees=91.), dict(minSideDegrees=float("nan")), dict(endFrame=12)):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                motion_task.validate(dict(taskChecks=dict(passages=[wish(**edit)])), 11)
        with self.assertRaisesRegex(ValueError, "window"):
            motion_task.independently(walk(), req, {}, 1, 11)

    def test_crossing_needs_the_whole_body_and_side_profile_in_the_gap(self):
        for spin in (0., 47., -154.):
            result = passage.check(walk(spin=spin), wish(jambs=["right", "left"]))
            self.assertTrue(result["passed"], result)
            self.assertGreater(result["leastSideDegrees"], 65.)
            self.assertAlmostEqual(result["widthMetres"], 1.76, places=5)
        self.assertFalse(passage.check(walk(angle=0.), wish())["passed"])
        self.assertFalse(passage.check(walk(offset=3.), wish())["crosses"])
        stopped = passage.check(walk(stop=.1), wish())
        self.assertFalse(stopped["through"])
        self.assertFalse(stopped["passed"])
        self.assertFalse(passage.check(walk(stop=-.12), wish())["passed"])

    def test_turning_back_between_successive_poses_breaks_the_requested_turn(self):
        poses = walk()
        z = np.where(np.arange(11) <= 5, -.23, .23)
        for name, sign in (("LeftArm", 1.), ("RightArm", -1.)):
            poses.xyz[:, poses.names.index(name), 0] = sign*.12
            poses.xyz[:, poses.names.index(name), 2] = poses.root[:, 2]+sign*z
        record = passage.check(poses, wish())
        self.assertFalse(record["passed"])
        self.assertEqual(record["leastSideDegrees"], 0.)
        self.assertAlmostEqual(record["sideFrame"], 5.5)

    def test_static_and_moving_obstacles_and_missing_shapes(self):
        s = walk()
        self.assertFalse(passage.check(s, wish(avoid=["absent"]))["passed"])
        self.assertIsNone(passage.check(s, wish(endFrame=1))["passed"])
        self.assertIsNone(passage.opening(motion_solids.Solid(dict(boxes()[0], object="carrier")),
                                          motion_solids.Solid(boxes()[1])))
        frame = dict(name="screen", boxMin=[-.7, 0., -.03], boxMax=[.7, 2.3, .03])
        self.assertFalse(passage.check(walk(extra=[frame]), wish(avoid=["screen"]))["clear"])
        moving = dict(screen=(np.tile(np.eye(3), (11, 1, 1)), np.tile([2., 0., 0.], (11, 1))))
        panel = dict(frame, object="screen")
        away = walk(extra=[panel], moving=moving, homes=dict(screen=[0., 0., 0.]))
        self.assertTrue(passage.check(away, wish(avoid=["screen"]))["passed"])
        moving["screen"][1][:, 0] = np.linspace(-1.5, 1.5, 11)
        record = passage.check(away, wish(avoid=["screen"]))
        self.assertFalse(record["passed"])
        self.assertEqual(record["obstacle"], "screen")
        self.assertLess(record["signedMetres"], 0.)
        self.assertEqual(len(record["at"]), 3)

    def test_sweep_catches_a_thin_bar_between_endpoint_and_midpoint(self):
        q = np.array([[[0., 0., 0.]], [[1., 0., 0.]]])
        bar = motion_solids.Solid(dict(name="bar", boxMin=[.246, -.01, -.01], boxMax=[.254, .01, .01]))
        self.assertTrue((bar.distance(np.concatenate([q[:, 0], q.mean(axis=0)])) > 0.).all())
        sweep = passage.Sweep(.0)
        sweep.chords(bar, q, 13)
        self.assertLess(sweep.best, -.0039)
        self.assertAlmostEqual(sweep.hit[-1], 13.25, places=4)
        displaced = q+[0., .011, 0.]
        margin = passage.Sweep(.002)
        margin.chords(bar, displaced, 13)
        self.assertGreater(margin.best, 0.)
        self.assertLess(margin.best, margin.margin)

    def test_retiming_and_mirroring_keep_names_and_window(self):
        req = dict(poses=[dict(frame=0)], taskChecks=dict(passages=[wish()]))
        self.assertEqual(motion_fit.mirror(req)["taskChecks"], req["taskChecks"])
        moved = deepcopy(req)
        self.assertTrue(motion_fit_solve._checks(moved, req, lambda frame: frame*2, 21))
        self.assertEqual(moved["taskChecks"]["passages"], [wish(endFrame=21)])


class Delivered(KeyTests):
    def test_advisory_measurement_is_verified_without_changing_the_walk(self):
        request = dict(frames=61, layers=dict(alive=0.), obstacles=boxes(),
                       poses=[dict(frame=0, pelvis=dict(position=[0., 1., -.85]), move="walk"),
                              dict(frame=60, pelvis=dict(position=[0., 1., .85]))])
        with motion_rules.by(25):
            _, old, _ = self.author(**request)
            request["taskChecks"] = dict(passages=[wish(endFrame=61)])
            result, data, _ = self.author(**request)
            for key in ("local_rot_mats", "root_positions"):
                np.testing.assert_array_equal(old[key], data[key])
            task = result["keys"]["task"]
            self.assertFalse(task["declaredPassed"])
            check = task["checks"]["passages"][0]
            self.assertTrue(check["through"])
            self.assertTrue(check["clear"])
            motion_keys.verify(data, request, result)
            check["leastSideDegrees"] += 5.
            with self.assertRaisesRegex(ValueError, "Task"):
                motion_keys.verify(data, request, result)


if __name__ == "__main__":
    unittest.main()
