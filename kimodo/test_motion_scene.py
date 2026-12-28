"""World-space scene measurements and explicitly bounded, non-destructive limb corrections."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from jsonschema import ValidationError, validate
import numpy as np

import engine
import motion_hyperlink as link
import plugin
from motion_quality import effector_index, pose_tracks, target_points
from motion_scene import _guard, issues, measure, repair_scene
from test_motion_ik import pose


def contact(data, sk, joint="right-hand", frame=15, distance=.035):
    idx = effector_index(sk, joint)
    wrist = data["posed_joints"][frame, idx]
    shoulder = data["posed_joints"][frame, sk.joint_parents[sk.joint_parents[idx]]]
    axis = (shoulder-wrist)/np.linalg.norm(shoulder-wrist)
    return dict(joint=joint, mode="contact", startFrame=frame-2, endFrame=frame+3,
                position=(target_points(data, sk, joint)[frame]+distance*axis).tolist(), toleranceMetres=.0001)


def box(**extra):
    return dict(dict(joint="pelvis", mode="avoid", boxMin=[-1., -1., -1.], boxMax=[1., 1., 1.]), **extra)


class SceneTests(unittest.TestCase):
    def test_box_projection_matches_independent_signed_distance(self):
        from motion_scene import _signals
        rng = np.random.default_rng(20261217)
        for _ in range(8):
            center = rng.uniform(-500., 500., 3)
            half = rng.uniform(.01, .6, 3)
            radius = rng.uniform(0., .25)
            points = center + rng.uniform(-1., 1., (256, 3))
            points[:3] = [center, center+half, center-half]
            q = np.abs(points-center)-half
            expected = np.linalg.norm(np.maximum(q, 0.), axis=1) + np.minimum(q.max(axis=1), 0.) - radius
            shape = box(mode="contact", boxMin=(center-half).tolist(), boxMax=(center+half).tolist(),
                        radiusMetres=radius)
            errors, depths, _, delta = _signals(points, shape)
            np.testing.assert_allclose(errors, np.abs(expected), atol=1e-11)
            np.testing.assert_allclose(depths, np.maximum(-expected, 0.), atol=1e-11)
            self.assertLess(_signals(points+delta, shape)[0].max(), 1e-10)

    def test_signed_distance_inside_face_corner_and_sphere(self):
        sk, r, p = pose(22, frames=5)
        p[:] = [[.5, 0, 0], [0, 0, 0], [1., 0, 0], [1.03, 1.04, 0], [2., 0, 0]]
        data = pose_tracks(r, p, sk, 30)
        req = [box(radiusMetres=.1), box(mode="contact", radiusMetres=.1, startFrame=3, endFrame=4),
               box(mode="contact", startFrame=2, endFrame=3), box(startFrame=4)]
        scene = measure(data, sk, req)
        a, b, c, d = scene["constraints"]
        self.assertEqual(scene["status"], "failed")
        self.assertEqual(scene["failedCount"], 2)
        self.assertAlmostEqual(a["maxPenetrationMetres"], 1.1)
        self.assertEqual((a["peakFrame"], a["violatedFrames"]), (1, 4))
        self.assertIsNone(a["maxContactErrorMetres"])
        self.assertAlmostEqual(b["maxPenetrationMetres"], .05)
        self.assertAlmostEqual(b["maxContactErrorMetres"], .05)
        self.assertEqual(c["status"], "passed")
        self.assertEqual(d["status"], "passed")
        self.assertEqual([x["frames"] for x in issues(scene)], [[1, 2], [3, 4]])
        json.dumps(scene, allow_nan=False)

    def test_contact_only_hover_is_measured_above_platform(self):
        sk, r, p = pose(77)
        data = pose_tracks(r, p, sk, 30)
        foot = data["posed_joints"][0, effector_index(sk, "left-foot")]
        req = box(joint="left-foot", mode="contact", radiusMetres=.05,
                  boxMin=(foot-[.1, .3, .1]).tolist(), boxMax=(foot+[.1, -.08, .1]).tolist())
        scene = measure(data, sk, [req, dict(req, mode="avoid")])
        self.assertAlmostEqual(scene["maxHoverMetres"], .03)
        self.assertEqual(scene["constraints"][0]["hoverFrame"], 0)
        self.assertIsNone(scene["constraints"][1]["maxHoverMetres"])
        p[:, 0] += 1.
        outside = measure(pose_tracks(r, p, sk, 30), sk, [req])
        self.assertIsNone(outside["maxHoverMetres"])
        self.assertIsNone(measure(data, sk, [box()])["maxHoverMetres"])

    def test_swept_box_contact_and_avoid_cannot_cross_a_thin_wall(self):
        sk, r, p = pose(77, frames=3)
        p[:] = [[-.06, 0., 0.], [.06, 0., 0.], [.06, 0., 0.]]
        data = pose_tracks(r, p, sk, 30.)
        wall = box(boxMin=[-.01, -1., -1.], boxMax=[.01, 1., 1.],
                   radiusMetres=.05, toleranceMetres=1e-6)
        request = [wall, dict(wall, mode="contact"), dict(wall, startFrame=21),
                   dict(wall, endFrame=21), dict(wall, endFrame=25, toleranceMetres=.061)]
        scene = measure(data, sk, request, offset=20)
        for row in scene["constraints"][:2]:
            self.assertEqual((row["status"], row["violatedFrames"], row["violatedIntervals"]), ("failed", 0, 1))
            self.assertEqual((row["peakFrame"], row["penetrationFrame"]), (20, 20))
            self.assertAlmostEqual(row["peakFraction"], .5, places=6)
            self.assertAlmostEqual(row["penetrationFraction"], .5, places=6)
            self.assertAlmostEqual(row["maxPenetrationMetres"], .06)
        self.assertAlmostEqual(scene["maxContactErrorMetres"], .06)
        self.assertEqual([row["status"] for row in scene["constraints"][2:]], ["passed", "passed", "inconclusive"])
        self.assertEqual([i["frames"] for i in issues(scene)], [[20, 22], [20, 22], None])
        data["posed_joints"][1, 0, 0] = np.nan
        missing = measure(data, sk, [wall])["constraints"][0]
        self.assertEqual((missing["status"], missing["peakFraction"], missing["violatedIntervals"]),
                         ("inconclusive", None, 0))
        self.assertTrue(link.capabilities()["capabilities"]["sceneSweep"])

    def test_deepest_sweep_and_sample_peaks_are_independent(self):
        sk, r, p = pose(77, frames=3)
        p[:] = [[-2., 0., 0.], [.5, 0., 0.], [4., 0., 0.]]
        row = measure(pose_tracks(r, p, sk, 30.), sk, [box(mode="contact")])["constraints"][0]
        self.assertEqual((row["violatedFrames"], row["violatedIntervals"]), (3, 0))
        self.assertEqual((row["maxContactErrorMetres"], row["peakFrame"], row["peakFraction"]), (3., 2, 0.))
        self.assertEqual((row["maxPenetrationMetres"], row["penetrationFrame"]), (1., 0))
        self.assertAlmostEqual(row["penetrationFraction"], .8)

    def test_interframe_only_ik_is_diagnostic_and_new_crossings_are_refused(self):
        sk, r, p = pose(77, frames=3)
        center = target_points(pose_tracks(r, p, sk, 30.), sk, "left-hand")[0]
        p[0, 0] -= .03
        p[1:, 0] += .03
        wall = box(joint="left-hand", boxMin=(center-.005).tolist(), boxMax=(center+.005).tolist(),
                   toleranceMetres=0.)
        updated, report = repair_scene(r, p, sk, dict(scene=[wall], repairScene=True))
        self.assertEqual((report["status"], report["reason"]), ("unchanged", "diagnostic_only"))
        self.assertEqual(report["before"]["status"], "failed")
        np.testing.assert_array_equal(updated, r)
        crossing = pose_tracks(r, p, sk, 30.)
        rows = measure(crossing, sk, [wall])["constraints"]
        p[0, 0] += .06
        safe = pose_tracks(r, p, sk, 30.)
        self.assertEqual(_guard(safe, crossing, sk, rows, None), "regressed_penetration")

    def test_source_offset_missing_windows_and_partial_violations(self):
        sk, r, p = pose(30, frames=6)
        data = pose_tracks(r, p, sk, 30)
        req = [box(startFrame=18, endFrame=24), box(startFrame=26, endFrame=31),
               box(startFrame=24, endFrame=30, boxMin=[2.,2.,2.], boxMax=[3.,3.,3.])]
        report = measure(data, sk, req, offset=20)
        a, b, c = report["constraints"]
        self.assertEqual((a["status"], a["peakFrame"], a["measuredFrames"], a["missingFrames"]),
                         ("failed", 20, 4, 2))
        self.assertEqual((b["status"], b["violatedFrames"], b["maxPenetrationMetres"]),
                         ("inconclusive", None, None))
        self.assertEqual((c["status"], c["missingFrames"]), ("inconclusive", 4))
        self.assertEqual(report["unknownCount"], 2)
        self.assertEqual(list(issues(report))[1]["action"], "missing_evidence")
        missing = measure(dict(root_positions=p), sk, [box()])["constraints"][0]
        self.assertEqual((missing["status"], missing["reason"]), ("inconclusive", "missing_evidence"))
        self.assertIsNone(missing["peakFrame"])
        truncated = dict(data, posed_joints=data["posed_joints"][:-1])
        self.assertEqual(measure(truncated, sk, [box()])["status"], "inconclusive")

    def test_contract_and_worker_validate_geometry(self):
        sk, r, p = pose(22)
        data = pose_tracks(r, p, sk, 30)
        valid = dict(source="inbox/a.npz", loopMode="travel", repairScene=True, scene=[box()])
        schema = plugin.TOOLS["motion_loop"]["inputSchema"]
        validate(valid, schema)
        bad = [dict(valid, scene=[box(position=[0,0,0])]), dict(valid, scene=[box()]*25),
               dict(valid, scene=[dict(joint="right-foot", mode="avoid", position=[0,0,0])]),
               dict(valid, scene=[dict(contact(data, sk), radiusMetres=.01)]),
               dict(source="inbox/a.npz", loopMode="travel", repairScene=True)]
        for args in bad:
            with self.assertRaises(ValidationError):
                validate(args, schema)
        for row in (box(boxMin=[-1., 1., -1.]), box(boxMax=[0., float("nan"), 1.]),
                    box(startFrame=5, endFrame=5), box(position=[1.,1.,1.]), box(radiusMetres=-.01)):
            with self.assertRaises(ValueError):
                measure(data, sk, [row])
        self.assertTrue(link.capabilities()["capabilities"]["sceneRepair"])

    def test_correction_is_local_preserves_orientation_and_respects_window(self):
        for n in (22, 30, 77):
            with self.subTest(joints=n):
                sk, r, p = pose(n)
                data = pose_tracks(r, p, sk, 30)
                goal = contact(data, sk)
                orig = r.copy()
                updated, repair = repair_scene(r, p, sk, dict(scene=[goal], repairScene=True))
                actual = pose_tracks(updated, p, sk, 30)
                scene = measure(actual, sk, [goal], repair=repair)
                idx = effector_index(sk, "right-hand")
                self.assertEqual(repair["status"], "applied", repair)
                self.assertEqual(scene["status"], "passed", scene)
                self.assertLessEqual(repair["maxCorrectionMetres"], .08)
                self.assertGreater(repair["affectedFrames"], 0)
                self.assertEqual(scene["repair"]["before"]["status"], "failed")
                self.assertEqual(scene["repair"]["after"]["status"], "passed")
                np.testing.assert_allclose(data["global_rot_mats"][:, idx],
                                           actual["global_rot_mats"][:, idx], atol=1e-6)
                np.testing.assert_array_equal(orig, r)
                np.testing.assert_array_equal(updated[:9], orig[:9])
                np.testing.assert_array_equal(updated[22:], orig[22:])
                np.testing.assert_array_equal(updated[:, 0], orig[:, 0])
                np.testing.assert_allclose(np.linalg.det(updated), 1., atol=1e-6)

    def test_protected_targets_support_and_closed_endpoints(self):
        sk, r, p = pose(77)
        data = pose_tracks(r, p, sk, 30)
        key = contact(data, sk)
        ankle = contact(data, sk, joint="left-foot")
        start = dict(key, startFrame=0, endFrame=2)
        end = dict(key, startFrame=29, endFrame=31)
        args = dict(scene=[key, ankle, start, end], targets=[dict(joint="right-hand", frame=15)],
                    lockFeet=True, loopMode="travel", repairScene=True)
        result, repair = repair_scene(r, p, sk, args, support=np.ones((31, 4), dtype=bool))
        self.assertEqual(repair["status"], "unchanged", repair)
        np.testing.assert_array_equal(result, r)
        args.pop("targets")
        result, repair = repair_scene(r, p, sk, args, support=np.ones((31, 4), dtype=bool))
        self.assertEqual(repair["status"], "applied")
        np.testing.assert_array_equal(result[[0,1,-2,-1]], r[[0,1,-2,-1]])
        fixed = measure(pose_tracks(result, p, sk, 30), sk, args["scene"], repair=repair)
        self.assertEqual([row["status"] for row in fixed["constraints"]],
                         ["passed", "failed", "failed", "failed"])

    def test_explicit_scene_contact_protects_root_smoothing_window(self):
        from motion_edit import _seam_acceleration
        path = np.zeros((24, 3))
        path[9, 0] = .12
        labels = np.zeros((24, 4), dtype=bool)
        seams = [dict(startFrame=4, frames=12, sourceHorizontalAcceleration=1.)]
        obstacle = box()
        anchor = box(mode="contact", joint="right-hand", startFrame=6, endFrame=14)
        free, _ = _seam_acceleration(path, labels, seams, scene=[obstacle])
        self.assertLess(free[9, 0], .12)
        fixed, _ = _seam_acceleration(path, labels, seams, scene=[anchor])
        np.testing.assert_array_equal(fixed[6:14], path[6:14])

    def test_not_moving_pelvis_robot_or_incomplete_constraint(self):
        for n in (34, 77):
            sk, r, p = pose(n)
            data = pose_tracks(r, p, sk, 30)
            goal = contact(data, sk)
            if n == 77:
                goal["endFrame"] = 45
            updated, report = repair_scene(r, p, sk, dict(scene=[box(), goal], repairScene=True))
            np.testing.assert_array_equal(updated, r)
            self.assertEqual(report["status"], "unchanged")
            self.assertEqual(report["stages"][0]["reason"], "diagnostic_only")
            self.assertEqual(report["stages"][1]["reason"],
                             "diagnostic_only" if n == 34 else "missing_evidence")

    def test_no_regression_of_already_passed_constraint(self):
        sk, r, p = pose(77)
        data = pose_tracks(r, p, sk, 30)
        anchor = contact(data, sk, distance=0.)
        move = contact(data, sk)
        updated, report = repair_scene(r, p, sk, dict(scene=[anchor, move], repairScene=True))
        np.testing.assert_array_equal(updated, r)
        self.assertEqual(report["status"], "rejected")
        self.assertEqual(report["reason"], "regressed_constraint")
        # A far point may improve without becoming reachable.
        far = contact(data, sk, distance=4.)
        updated, report = repair_scene(r, p, sk, dict(scene=[far], repairScene=True))
        self.assertLessEqual(report["maxCorrectionMetres"], .08)
        self.assertGreater(report["stages"][0]["displacementLimitedFrames"], 0)
        after = measure(pose_tracks(updated, p, sk, 30), sk, [far], repair=report)
        self.assertEqual(after["status"], "failed")
        self.assertGreater(after["maxContactErrorMetres"], 3.)

    def test_distant_requests_still_fade_at_the_window_edges(self):
        from motion_scene import _proposal
        row = dict(mode="contact", joint="right-hand", position=[100., 0., 0.], startFrame=10,
                   endFrame=14, status="failed", toleranceMetres=.005)
        delta, limited = _proposal(np.zeros((21, 3)), [row], {}, None)
        self.assertEqual(limited, 4)
        self.assertLessEqual(delta.max(), .08)
        self.assertTrue((np.diff(delta[5:11, 0]) > 0.).all())
        self.assertTrue((np.diff(delta[13:19, 0]) < 0.).all())

    def test_contact_cannot_improve_by_crossing_inside_the_surface(self):
        from motion_scene import _guard
        sk, r, p = pose(77)
        data = pose_tracks(r, p, sk, 30)
        idx = effector_index(sk, "right-hand")
        hand = target_points(data, sk, "right-hand")[15]
        surface = box(joint="right-hand", mode="contact",
                      boxMin=(hand-[.2, .2, .2]).tolist(), boxMax=(hand+[.2, -.04, .2]).tolist())
        old = measure(data, sk, [surface])
        # Distance decreases from 40 mm above to 20 mm below the requested surface.
        candidate = dict(data, posed_joints=data["posed_joints"].copy())
        candidate["posed_joints"][:, idx, 1] -= .06
        self.assertEqual(_guard(data, candidate, sk, old["constraints"], None), "regressed_penetration")

    def test_ankle_avoidance_and_ground_guard(self):
        sk, r, p = pose(30)
        data = pose_tracks(r, p, sk, 30)
        foot = data["posed_joints"][15, effector_index(sk, "left-foot")]
        obstacle = box(joint="left-foot", startFrame=13, endFrame=18,
                       boxMin=(foot-[.1, .03, .1]).tolist(), boxMax=(foot+[.1, .01, .1]).tolist())
        updated, report = repair_scene(r, p, sk, dict(scene=[obstacle], repairScene=True))
        actual = pose_tracks(updated, p, sk, 30)
        self.assertEqual(measure(actual, sk, [obstacle])["status"], "passed", report)
        self.assertEqual(report["status"], "applied")
        # Try flattening the bent leg back through an explicit raised plane.
        goal = contact(actual, sk, joint="left-foot")
        goal["position"] = foot.tolist()
        refused, rejected = repair_scene(updated, p, sk, dict(scene=[goal], repairScene=True,
                                                                groundMetres=float(foot[1]+.02)))
        self.assertEqual(rejected["reason"], "ground_penetration")
        np.testing.assert_array_equal(updated, refused)

    def test_saved_masters_recheck_and_diagnostic_status_is_independent(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp).resolve()
            for folder in ("inbox", "jobs"):
                (home/folder).mkdir()
            self.enterContext(patch.object(plugin, "HOME", home))
            self.enterContext(patch.object(engine, "HOME", home))
            sk, r, p = pose(77)
            goal = contact(pose_tracks(r, p, sk, 30), sk)
            source = "inbox/pose.npz"
            np.savez(home/source, local_rot_mats=r, root_positions=p)
            digest = link.sha256(home/source)

            def run(i, name, **args):
                job = home/"jobs"/f"{i:032x}"
                job.mkdir()
                expected = {item:link.sha256(home/item) for item in link.sources(args)}
                plugin.save(job / "request.json", dict(name=name, args=args, expectedSources=expected))
                engine.work(job)
                status = plugin.call("kimodo_status", dict(id=job.name))
                self.assertEqual(status["state"], "done", status)
                self.assertEqual(digest, link.sha256(home/source))
                return status

            scene = [goal, box()]
            options = dict(clips=[dict(source=source)], scene=scene, blender=False, unreal=False)
            original = run(1, "motion_compose", **options)
            self.assertEqual(original["result"]["scene"]["repair"]["status"], "not_requested")
            with np.load(home/"jobs"/original["id"]/"motion.npz", allow_pickle=False) as actual:
                np.testing.assert_array_equal(actual["local_rot_mats"], r.astype(np.float32))
            solved = run(2, "motion_compose", **options, repairScene=True)
            master = next(a for a in solved["rlink"]["artifacts"] if a["role"] == "master")
            output = master["scene"]
            self.assertEqual(output["repair"]["status"], "applied")
            self.assertEqual(output["failedCount"], 1)
            self.assertEqual(output["constraints"][0]["status"], "passed")
            self.assertEqual(output["constraints"][1]["status"], "failed")
            check = dict(name="scene_constraints", status="failed")
            self.assertIn(check, solved["rlink"]["checks"])
            view = plugin.call("kimodo_status", dict(id=solved["id"], scope="masters"))
            self.assertIn(check, view["rlink"]["checks"])
            report = run(3, "motion_analyze", source=master["path"], scene=scene)
            self.assertEqual(report["result"]["status"], "failed")
            self.assertEqual(report["result"]["numericStatus"], "measured")
            self.assertEqual(report["rlink"]["analysis"]["scene"]["constraints"], output["constraints"])
            self.assertNotIn("analysis_limits", [c["name"] for c in report["rlink"]["checks"]])
            partial = run(4, "motion_analyze", source=master["path"], scene=[dict(goal, endFrame=38,
                          startFrame=32)], limits={"maxRootStepMetres": .2})
            self.assertEqual(partial["result"]["status"], "inconclusive")
            self.assertEqual(partial["result"]["numericStatus"], "passed")
            self.assertIn(dict(name="analysis_limits", status="passed"), partial["rlink"]["checks"])


if __name__ == "__main__":
    unittest.main()
