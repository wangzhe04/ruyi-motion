"""Carried prop checks use exact frame intervals, not sparse collision probes."""
import json
from types import SimpleNamespace
import unittest

import jsonschema
import numpy as np
from scipy.optimize import minimize_scalar

import motion_audition as audition
import motion_carried_box as prop
from motion_quality import effector_index, pose_tracks
import motion_scene
import plugin
import test_motion_audition
from test_motion_ik import pose
from test_motion_scene import contact


def obstacle(lo=(-1., -.5, -.01), hi=(1., .5, .01)):
    return dict(boxMin=np.asarray(lo).tolist(), boxMax=np.asarray(hi).tolist())


def box(**fields):
    return dict(dict(anchor="both-hands", sizeMetres=[.3, .3, .3], obstacles=[obstacle()]), **fields)


def path(z=(-1., 1.)):
    sk = SimpleNamespace(bone_order_names=["root", "right", "left"], left_hand_joint_names=["left"],
                         right_hand_joint_names=["right"])
    xyz = np.zeros((len(z), 3, 3))
    xyz[:, :, 2] = np.asarray(z)[:, None]
    xyz[:, 1, 0] = -.2
    xyz[:, 2, 0] = .2
    return dict(posed_joints=xyz, root_positions=xyz[:, 0]), sk


class Geometry(unittest.TestCase):
    def test_schema_and_direct_validation(self):
        schema = plugin.TOOLS["motion_audition"]["inputSchema"]
        valid = box(anchor="right-hand", offsetMetres=[-10, 0, 10], sizeMetres=[10, 1, .5],
                    startFrame=0, endFrame=9600, toleranceMetres=.25, obstacles=[obstacle()]*24)
        jsonschema.validate(dict(motions=["inbox/m.npz"], criteria=dict(carriedBox=valid)), schema)
        prop.validate(valid)
        for invalid in (dict(anchor="body"), dict(sizeMetres=[1., 0., 1.]), dict(sizeMetres=[1., True, 1.]),
                        dict(sizeMetres=[.2, .3]), dict(sizeMetres=[10.01, 1., 1.]), dict(toleranceMetres=-.01),
                        dict(obstacles=[]), dict(obstacles=[obstacle()]*25), dict(offsetMetres=[0., 10.1, 0.]),
                        dict(startFrame=-1), dict(endFrame=9601), dict(rotation=[0., 0., 0.]),
                        dict(obstacles=[dict(obstacle(), name="other")])):
            with self.subTest(invalid=invalid):
                with self.assertRaises(jsonschema.ValidationError):
                    jsonschema.validate(box(**invalid), prop.SCHEMA)
                with self.assertRaises(ValueError):
                    prop.validate(box(**invalid))
        for invalid in (dict(startFrame=20, endFrame=20), dict(offsetMetres=[0., np.nan, 1.]),
                        dict(obstacles=[obstacle([0., .5, 0.])]), dict(sizeMetres=[0., np.inf, 1.])):
            with self.assertRaises(ValueError):
                audition.validate(dict(motions=["inbox/x.npz"], criteria=dict(carriedBox=box(**invalid))))

    def test_thin_obstacle_between_clear_samples_and_source_coordinates(self):
        data, sk = path((-3., -2., -1., 2., 3.))
        check = box(sizeMetres=[.1, .1, .002], startFrame=2, endFrame=4,
                    obstacles=[obstacle([-1., -1., 0.], [1., 1., .00002])])
        actual = prop.measure(data, sk, check)
        self.assertEqual(actual["carriedBoxPeakFrame"], 2)
        self.assertAlmostEqual(actual["carriedBoxPeakFraction"], 1.00001/3)
        self.assertAlmostEqual(actual["carriedBoxPenetrationMetres"], .00101)
        self.assertEqual(actual["carriedBoxMeasuredFrames"], 2)
        issue, = audition._gates(dict(measurements=actual), dict(carriedBox=check))
        self.assertEqual((issue["action"], issue["frames"]), ("review_carried_box", [2, 4]))
        for start, end in ((0, 3), (2, 3), (3, 4), (3, 5)):
            single = prop.measure(data, sk, dict(check, startFrame=start, endFrame=end))
            self.assertEqual(single["carriedBoxPenetrationMetres"], 0)
            self.assertIsNone(single["carriedBoxPeakFrame"])

    def test_tangency_and_tolerance_while_moving_past_both_jambs(self):
        data, sk = path()
        doors = [obstacle([-2., -.8, -.03], [-.5, .8, .03]), obstacle([.5, -.8, -.03], [2., .8, .03])]
        narrow = box(sizeMetres=[1., .4, .3], obstacles=doors)
        self.assertEqual(prop.measure(data, sk, narrow)["carriedBoxPenetrationMetres"], 0.)
        wide = dict(narrow, sizeMetres=[1.12, .4, .3], offsetMetres=[.02, 0., 0.])
        report = prop.measure(data, sk, wide)
        self.assertEqual(report["carriedBoxObstacle"], 2)
        self.assertAlmostEqual(report["carriedBoxPenetrationMetres"], .08)
        tolerated = dict(wide, toleranceMetres=.08)
        checked = prop.measure(data, sk, tolerated)
        self.assertFalse(list(audition._gates(dict(measurements=checked), dict(carriedBox=tolerated))))
        self.assertTrue(list(audition._gates(dict(measurements=report), dict(carriedBox=wide))))

    def test_crossed_wrists_and_fixed_world_offset(self):
        data, sk = path((0., 0., 0.))
        data["posed_joints"][1, :, 0] = 0.
        data["posed_joints"][2, :, 0] *= -1
        original = data["posed_joints"].copy()
        both = box(offsetMetres=[.125, 0., .3])
        np.testing.assert_array_equal(prop.trajectory(data, sk, both), [[.125, 0., .3]]*3)
        for anchor, i in (("left-hand", 2), ("right-hand", 1)):
            center = prop.trajectory(data, sk, dict(both, anchor=anchor))
            np.testing.assert_array_equal(center, original[:, i]+[.125, 0., .3])
        # The wrists cross, so a passing box does not imply the grip stayed constant.
        criteria = dict(grip=dict(distanceMetres=.4, toleranceMetres=.01), carriedBox=both)
        metrics = audition._measure(data, sk, criteria["grip"], both)
        issue, = audition._gates(dict(measurements=metrics), criteria)
        self.assertEqual((issue["metric"], issue["frames"]), ("grip", [1, 2]))
        np.testing.assert_array_equal(original, data["posed_joints"])

    def test_missing_wrist_never_invents_a_midpoint_or_crossing(self):
        data, sk = path((-1., 0., 1.))
        data["posed_joints"][1, 2, 1] = np.nan
        for anchor in ("left-hand", "both-hands"):
            metrics = prop.measure(data, sk, box(anchor=anchor))
            self.assertIsNone(metrics["carriedBoxPenetrationMetres"])
            self.assertEqual(metrics["carriedBoxMeasuredFrames"], 0)
            json.dumps(metrics, allow_nan=False)
        self.assertGreater(prop.measure(data, sk, box(anchor="right-hand"))["carriedBoxPenetrationMetres"], 0)
        self.assertEqual(prop.measure(data, sk, box(endFrame=1))["carriedBoxPenetrationMetres"], 0)
        for item in (box(startFrame=3), box(endFrame=4), box(startFrame=2, endFrame=5)):
            self.assertIsNone(prop.measure(data, sk, item)["carriedBoxPenetrationMetres"])
        data, sk = path()
        del sk.left_hand_joint_names
        self.assertIsNone(prop.trajectory(data, sk, box()))
        sk.left_hand_joint_names = ["right"]
        self.assertIsNone(prop.trajectory(data, sk, box()))
        self.assertIsNone(prop.trajectory(dict(root_positions=data["root_positions"]), sk, box()))

    def test_numerical_witnesses_match_independent_convex_minimization(self):
        rng = np.random.default_rng(2301)
        data, sk = path()
        for _ in range(160):
            a, b = rng.uniform(-2., 2., (2, 3))
            center = rng.uniform(-.7, .7, 3)
            half = rng.uniform(.001, .8, 3)
            size = rng.uniform(.001, 1.6, 3)
            data["posed_joints"][:] = np.asarray([a, b])[:, None]
            check = box(sizeMetres=size.tolist(), obstacles=[obstacle(center-half, center+half)])
            report = prop.measure(data, sk, check)

            def distance(t):
                return float(np.max(np.abs(a+(b-a)*t-center)-half-.5*size))

            opt = minimize_scalar(distance, bounds=(0., 1.), method="bounded", options={"xatol": 1e-13})
            expected = max(0., -min(opt.fun, distance(0.), distance(1.)))
            self.assertAlmostEqual(report["carriedBoxPenetrationMetres"], expected, delta=1e-7)
            if expected > 1e-7:
                t = report["carriedBoxPeakFrame"] + report["carriedBoxPeakFraction"]
                self.assertAlmostEqual(-distance(t), report["carriedBoxPenetrationMetres"], delta=1e-10)

    def test_space_repair_rollback_and_independent_prop_recheck(self):
        sk, r, p = pose(77)
        before = pose_tracks(r, p, sk, 30)
        goal = contact(before, sk)
        wrist = before["posed_joints"][15, effector_index(sk, "right-hand")]
        target = np.asarray(goal["position"]) + [0., 0., .25]
        prop_spec = box(anchor="right-hand", sizeMetres=[.01]*3, offsetMetres=[0., 0., .25],
                        obstacles=[obstacle(target-.001, target+.001)])
        guard = dict(mode="inside", joint="right-hand", radiusMetres=.001,
                     boxMin=(wrist-.002).tolist(), boxMax=(wrist+.002).tolist())
        blocked, info = motion_scene.repair_scene(r, p, sk, dict(scene=[goal], space=[guard]))
        self.assertEqual(info["reason"], "space_conflict")
        np.testing.assert_array_equal(blocked, r)
        self.assertEqual(prop.measure(pose_tracks(blocked, p, sk, 30), sk, prop_spec)["carriedBoxPenetrationMetres"], 0)
        allowed, info = motion_scene.repair_scene(r, p, sk, dict(scene=[goal]))
        self.assertEqual(info["status"], "applied")
        actual = pose_tracks(allowed, p, sk, 30)
        self.assertEqual(motion_scene.measure(actual, sk, [goal])["status"], "passed")
        self.assertGreater(prop.measure(actual, sk, prop_spec)["carriedBoxPenetrationMetres"], .005)


class Worker(unittest.TestCase):
    setUp = test_motion_audition.AuditionTests.setUp
    exercise = test_motion_audition.AuditionTests.exercise

    def test_wrist_distance_and_body_clearance_do_not_admit_a_wide_box(self):
        sk, r, p = pose(77)
        r[:] = np.eye(3)
        p[:, 1] = .85
        fk = pose_tracks(r, p, sk, 30)
        center = prop.trajectory(fk, sk, box())[0]
        left, right = (effector_index(sk, j) for j in prop.ANCHORS[1:])
        span = float(np.linalg.norm(fk["posed_joints"][0, left] - fk["posed_joints"][0, right]))
        gate = center+[.709, 0., 1.5]
        post = obstacle(gate-.001, gate+.001)
        body = dict(post, mode="avoid", joint="body", radiusMetres=.04)
        check = box(sizeMetres=[.002, 1., .3], offsetMetres=[0., 0., 1.5], obstacles=[post])
        grip = dict(distanceMetres=span, toleranceMetres=.0001)
        result = self.exercise(space=[body], criteria=dict(grip=grip, carriedBox=check))
        self.assertEqual((result["recommendedIndex"], result["eligibleCount"]), (1, 1))
        first, crossed, upward = result["candidates"]
        self.assertEqual(first["metrics"]["carriedBoxMeasuredFrames"], 31)
        for row in (crossed, upward):
            self.assertEqual((row["checks"]["space"], row["checks"]["criteria"]), ("passed", "failed"))
            self.assertLess(row["metrics"]["gripErrorMetres"], .0001)
            self.assertEqual(row["issues"][0]["action"], "review_carried_box")
            self.assertAlmostEqual(row["metrics"]["carriedBoxPenetrationMetres"], .002, places=6)
            self.assertGreater(row["metrics"]["carriedBoxPeakFraction"], .1)

    def test_held_window_can_be_inconclusive_on_one_candidate_only(self):
        report = self.exercise(criteria=dict(carriedBox=box(startFrame=35, offsetMetres=[0., 0., 4.])))
        self.assertEqual((report["status"], report["eligibleCount"]), ("passed", 2))
        short = report["candidates"][-1]
        self.assertEqual((short["index"], short["status"]), (1, "inconclusive"))
        self.assertEqual(short["issues"][0]["action"], "missing_evidence")
        self.assertIsNone(short["metrics"]["carriedBoxPenetrationMetres"])


if __name__ == "__main__":
    unittest.main()
