"""Controlled support drift, missing evidence and rollback of unsafe automatic repairs."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import compose
import engine
import motion_edit
import motion_join
import motion_rules
from motion_quality import evidence, pose_tracks
import plugin
from test_motion_ik import pose


class RepairTests(unittest.TestCase):
    def skim(self, *, airborne=False, loop=False, short=False, **options):
        from test_motion_join import stand, SK
        places = np.zeros((41, 2, 2))
        places[:, :, 0] = [.1, -.1]
        places[:, 0, 1] = .1*np.clip((np.arange(41)-12)/12, 0, 1)
        lifts = np.zeros((41, 2))
        if short:
            places[:, 0, 1] = .045*np.clip(np.arange(41)-16, -3, 4)
            lifts[13:21, 0] = [.05, .04, .022, 0., 0., .022, .04, .05]
        if airborne:
            lifts[:, 1] = .15
        r, p = stand(places, lifts, root=[0, 0])
        p[:, 1] += .35
        if loop:
            r, p = np.concatenate((r, r[-2::-1])), np.concatenate((p, p[-2::-1]))
            r, p = motion_edit.close_cycle(r, p, "travel", 7)
        v, q, report, _ = motion_edit.repair_motion(r, p, SK, ground=.29, automatic=False, lock_feet=True,
                                                    blend=7 if loop else None, **options)
        np.testing.assert_array_equal(q, p)
        return SK, pose_tracks(r, p, SK, 30), pose_tracks(v, q, SK, 30), report["stages"]

    def test_step_keeps_endpoints_and_every_other_joint(self):
        sk, old, new, stages = self.skim()
        step = stages[-1]
        self.assertEqual((step["stage"], step["status"]), ("foot_step", "accepted"), step)
        self.assertEqual(step["runs"], [["left-foot", 12, 24, .1]])
        self.assertAlmostEqual(step["maxCorrectionMetres"], .05)
        self.assertEqual(step["affectedFootFrames"], 11)
        self.assertAlmostEqual(motion_join.worst(old, sk, 30, ground=.29)["footSlideMetres"], .1)
        self.assertEqual(motion_join.worst(new, sk, 30, ground=.29)["footSlideMetres"], 0.)
        others = [i for i, name in enumerate(sk.bone_order_names) if name not in ("LeftLeg", "LeftShin", "LeftFoot")]
        for key in ("local_rot_mats", "posed_joints"):
            np.testing.assert_array_equal(old[key][[12, 24]], new[key][[12, 24]])
        np.testing.assert_array_equal(old["local_rot_mats"][:, others], new["local_rot_mats"][:, others])
        outside = [i for i in others if not sk.bone_order_names[i].startswith("LeftToe")]
        np.testing.assert_array_equal(old["posed_joints"][:, outside], new["posed_joints"][:, outside])

    def test_short_step_only_changes_foot_height(self):
        from motion_quality import foot_indices
        sk, old, new, stages = self.skim(short=True)
        self.assertEqual(stages[-1]["runs"], [["left-foot", 16, 17, .045]], stages[-1])
        delta = (new["posed_joints"]-old["posed_joints"])[:, foot_indices(sk)[:2]]
        np.testing.assert_allclose(delta[:, :, [0, 2]], 0., atol=1e-8)
        self.assertGreater(delta[16:18, :, 1].min(), .0299)
        self.assertGreater(delta[[15, 18], :, 1].min(), 0.)
        np.testing.assert_array_equal(delta[[13, 20]], 0.)

    def test_rejected_step_does_not_discard_previous_step(self):
        with patch.object(motion_edit, "_reject_step", side_effect=[None, "knee_pop", "knee_pop"]):
            _, old, new, stages = self.skim(loop=True)
        self.assertEqual(stages[-1]["runs"], [["left-foot", 12, 24, .1]])
        self.assertEqual(stages[-1]["left"], [["left-foot", 56, 68, .1, "knee_pop"]])
        np.testing.assert_array_equal(old["local_rot_mats"][41:], new["local_rot_mats"][41:])
        self.assertFalse(np.array_equal(old["local_rot_mats"][18], new["local_rot_mats"][18]))

    def test_a_still_foot_stands_although_another_clip_has_a_lower_floor(self):
        from test_motion_join import stand, SK
        places, lifts = np.zeros((81, 2, 2)), np.zeros((81, 2))
        places[:, :, 0] = [.1, -.1]
        places[:, 0, 1] = .1*np.clip((np.arange(81)-12)/12, 0, 1)
        lifts[:41, 1] = .045        # The right foot of the first clip never came lower.
        places[41:50, 1, 1] = np.linspace(0, .2, 9)
        places[50:, 1, 1] = .2
        r, p = stand(places, lifts, root=[0, 0])
        p[:, 1] += .35
        _, _, report, _ = motion_edit.repair_motion(r, p, SK, ground=.29, automatic=False, lock_feet=True)
        self.assertIn(["left-foot", 12, 24], [row[:3] for row in report["stages"][-1]["runs"]], report["stages"][-1])

    def test_step_leaves_weight_bearing_and_targeted_feet_alone(self):
        for field, args in (("carries", dict(airborne=True)),
                            ("protected", dict(targets=[dict(joint="left-foot", frame=26, falloffFrames=3)]))):
            with self.subTest(field=field):
                _, old, new, stages = self.skim(**args)
                self.assertEqual(stages[-1][field], [["left-foot", 12, 24, .1]])
                np.testing.assert_array_equal(old["local_rot_mats"], new["local_rot_mats"])

    def test_step_keeps_the_first_and_the_last_pose_of_a_clip(self):
        from test_motion_join import stand, SK
        for flip in (1, -1):
            with self.subTest(flip=flip):
                places = np.zeros((41, 2, 2))
                places[:, :, 0] = [.1, -.1]
                places[:, 0, 1] = .1*np.clip(np.arange(41)[::flip]/12, 0, 1)
                r, p = stand(places, np.zeros((41, 2)), root=[0, 0])
                p[:, 1] += .35
                v, _, report, _ = motion_edit.repair_motion(r, p, SK, ground=.29, automatic=False, lock_feet=True)
                self.assertEqual(report["stages"][-1]["status"], "accepted", report["stages"][-1])
                np.testing.assert_array_equal(v[[0, -1]], r[[0, -1]])

    def test_a_step_that_cannot_be_done_is_rejected_with_its_reason(self):
        with patch.object(motion_edit, "_reject_step", return_value="knee_pop"):
            _, old, new, stages = self.skim()
        self.assertEqual((stages[-1]["status"], stages[-1]["reason"]), ("rejected", "no_measured_improvement"))
        self.assertEqual(stages[-1]["left"][0][-1], "knee_pop")
        np.testing.assert_array_equal(old["local_rot_mats"], new["local_rot_mats"])

    def test_step_keeps_loop_closed(self):
        _, _, new, stages = self.skim(loop=True)
        self.assertEqual(stages[-1]["status"], "accepted", stages)
        np.testing.assert_array_equal(new["local_rot_mats"][0], new["local_rot_mats"][-1])

    def test_step_guard_checks_each_foot_and_joint(self):
        sk, old, new, _ = self.skim()
        self.assertEqual(motion_edit._reject_step(old, old, sk, .29), "no_measured_improvement")
        for name, reason in (("RightToeBase", "regressed_minFootHeightMetres"), ("LeftHand", "displacement_limit")):
            xyz = new["posed_joints"].copy()
            xyz[18, sk.bone_order_names.index(name), 1] -= .1
            self.assertEqual(motion_edit._reject_step(old, dict(new, posed_joints=xyz), sk, .29), reason)
        turns = new["local_rot_mats"].copy()
        turns[18, sk.bone_order_names.index("LeftShin")] = Rotation.from_euler("y", 90., degrees=True).as_matrix()
        self.assertEqual(motion_edit._reject_step(old, dict(new, local_rot_mats=turns), sk, .29), "angular_limit")

    def test_rule_six_only_locks_stances(self):
        with motion_rules.by(6):
            _, old, new, stages = self.skim()
        self.assertEqual([row["stage"] for row in stages], ["foot_lock"])
        np.testing.assert_array_equal(old["local_rot_mats"], new["local_rot_mats"])

    def test_seam_smoothing_pins_boundary_support_and_vertical_jump(self):
        p = np.zeros((20, 3))
        p[:, 2] = .05*np.arange(20)
        p[:, 1] = .9+.35*np.sin(np.linspace(0., np.pi, 20))
        p[9, 2] += .09
        labels = np.zeros((20, 4), dtype=bool)
        labels[5:7, 1] = True
        seam = dict(startFrame=4, frames=12, sourceHorizontalAcceleration=7.)
        q, info = motion_edit._seam_acceleration(p, labels, [seam])
        row = info["seams"][0]
        self.assertLess(row["after"], row["before"]*.5)
        self.assertEqual(info["peakFrame"], 9)
        self.assertTrue(any(a <= 9 < b for a, b in info["changedRanges"]))
        self.assertLessEqual(info["maxCorrectionMetres"], .2)
        np.testing.assert_array_equal(q[:8], p[:8])
        np.testing.assert_array_equal(q[15:], p[15:])
        np.testing.assert_array_equal(q[:, 1], p[:, 1])
        pinned, _ = motion_edit._seam_acceleration(
            p, labels, [seam], [dict(frame=9, joint="left-hand", falloffFrames=3)])
        np.testing.assert_array_equal(pinned[7:12], p[7:12])
        # A stronger acceleration already in a source or an entirely planted
        # interval is not permission to change an authored stop.
        for contacts, peak in ((labels, 170.), (np.ones_like(labels), 0.)):
            original, result = motion_edit._seam_acceleration(
                p, contacts, [dict(seam, sourceHorizontalAcceleration=peak)])
            np.testing.assert_array_equal(p, original)
            self.assertEqual(result["maxCorrectionMetres"], 0.)

    def test_excess_acceleration_is_repaired_only_inside_the_synthetic_overlap(self):
        sk, r, p = pose(77, height=1.6)
        p[:, 2] = .05*np.arange(len(p))
        q = p.copy()
        q[:, 2] = .17*np.arange(len(p))
        (rot, path), seam = compose.stitch((r, p), (r, q), 9)
        _, repaired, report, _ = motion_edit.repair_motion(rot, path, sk, ground=None,
                                                           automatic=True, lock_feet=False, seams=[seam])
        row = report["stages"][-1]
        self.assertEqual((row["stage"], row["status"]), ("seam_root", "accepted"), report)
        self.assertLess(report["after"]["maxRootAcceleration"], report["before"]["maxRootAcceleration"])
        np.testing.assert_array_equal(path[:23], repaired[:23])
        np.testing.assert_array_equal(path[30:], repaired[30:])
        with tempfile.TemporaryDirectory() as tmp:
            import motion_hyperlink as link
            home = Path(tmp).resolve()
            self.enterContext(patch.object(plugin, "HOME", home))
            job = home / "jobs" / ("a"*32)
            job.mkdir(parents=True)
            (home / "inbox").mkdir()
            clips = []
            for name, track in (("inbox/slow.npz", p), ("inbox/fast.npz", q)):
                np.savez(home / name, local_rot_mats=r, root_positions=track)
                clips.append(dict(source=name))
            args = dict(clips=clips, blender=False, unreal=False, blendFrames=9, repairSeams=True)
            result = compose.compose(job, args, lambda _: None)
            manifest = link.describe(job, "motion_compose", args, result, {})
            saved = plugin.read(job / "edit.json")["seams"][0]
            self.assertEqual(saved["maxRootStepMetres"], manifest["seams"][0]["maxRootStepMetres"])
            self.assertGreater(saved["preEditMaxRootStepMetres"], saved["maxRootStepMetres"])

    def test_ankle_and_toe_only_stances_on_all_human_skeletons(self):
        for n in (22, 30, 77):
            for toe_only in (True, False):
                with self.subTest(joints=n, toe_only=toe_only):
                    height = (1.10 if n == 22 else 1.08) if toe_only else .96
                    sk, r, p = pose(n, drift=.002, height=height)
                    v, q, report, fixed = motion_edit.repair_motion(
                        r, p, sk, ground=None, automatic=False, lock_feet=True)
                    self.assertEqual(int(fixed.sum()), (2 if toe_only else 4)*31)
                    self.assertEqual(report["status"], "applied", report)
                    self.assertAlmostEqual(report["before"]["maxContactDriftMetres"], .06)
                    self.assertLess(report["after"]["maxContactDriftMetres"], .0001)
                    self.assertLessEqual(report["stages"][0]["maxCorrectionMetres"], .08)
                    np.testing.assert_array_equal(p, q)
                    np.testing.assert_array_equal(r[:, 0], v[:, 0])
                    np.testing.assert_allclose(np.linalg.det(v), 1., atol=1e-8)

    def test_repair_never_implies_foot_lock_or_seam_relocation(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp).resolve()
            (home / "inbox").mkdir()
            self.enterContext(patch.object(plugin, "HOME", home))
            sk, r, p = pose(77, drift=.002)
            np.savez(home / "inbox/slide.npz", local_rot_mats=r, root_positions=p)
            options = dict(clips=[dict(source="inbox/slide.npz")]*2, blender=False,
                           unreal=False, stabilizeFeet=False)
            compose.compose(home, options, lambda _: None)
            previous = engine.arrays(home / "motion.npz")
            edited = compose.compose(home, dict(options, repair=True), lambda _: None)
            current = engine.arrays(home / "motion.npz")
            self.assertFalse(edited["repair"]["lockFeet"])
            self.assertFalse(edited["repair"]["repairSeams"])
            self.assertEqual([s["stage"] for s in edited["repair"]["stages"]], ["root_spike", "ground_lift"])
            for key in ("local_rot_mats", "root_positions", "foot_contacts"):
                np.testing.assert_array_equal(current[key], previous[key])
            self.assertGreater(edited["metrics"]["maxContactDriftMetres"], .05)

    def test_identifies_spike_and_floor_without_lifting_unrelated_airborne_frames(self):
        sk, r, p = pose(77, drift=.002)
        p[15, 2] = .03
        original = p.copy()
        v, q, report, support = motion_edit.repair_motion(r, p, sk, ground=0., automatic=True, lock_feet=True)
        self.assertEqual([s["status"] for s in report["stages"]], ["accepted"]*3+["skipped"], report)
        self.assertEqual(len(report["stages"][-1]["carries"]), 2)
        self.assertAlmostEqual(report["before"]["maxRootAcceleration"], 54.)
        self.assertGreater(report["before"]["maxPenetrationMetres"], .02)
        self.assertLess(report["after"]["maxRootAcceleration"], 1e-5)
        self.assertLess(report["after"]["maxPenetrationMetres"], 1e-5)
        self.assertLess(report["after"]["maxContactDriftMetres"], .0001)
        np.testing.assert_array_equal(p, original)
        self.assertLessEqual(float((q[:, 1]-p[:, 1]).max()), .08)
        p[:7, 1] += .2
        p[-7:, 1] += .2
        raised, _ = motion_edit._ground_lift(p, pose_tracks(r, p, sk, 30), sk, 0.)
        np.testing.assert_array_equal(p[:3], raised[:3])
        np.testing.assert_array_equal(p[-3:], raised[-3:])

    def test_no_inferred_ground_or_airborne_lock(self):
        sk, r, p = pose(30, drift=.001, height=1.7)
        v, q, report, _ = motion_edit.repair_motion(r, p, sk, ground=None, automatic=True, lock_feet=True)
        self.assertEqual(report["status"], "unchanged")
        self.assertEqual(report["contactEvidence"]["status"], "no_support")
        self.assertEqual([s["reason"] for s in report["stages"]],
                         ["no_correction", "missing_ground", "missing_evidence", "no_correction"])
        np.testing.assert_array_equal(r, v)
        np.testing.assert_array_equal(p, q)
        sk, r, p = pose(34)
        with self.assertRaisesRegex(ValueError, "G1"):
            motion_edit.repair_motion(r, p, sk, ground=0., automatic=False, lock_feet=True)

    def test_sparse_support_leaves_requested_lock_unapplied(self):
        sk, r, p = pose(77, drift=.002, height=1.5, frames=100)
        p[10:16, 1] = .96
        v, q, report, _ = motion_edit.repair_motion(r, p, sk, ground=0., automatic=False, lock_feet=True)
        self.assertEqual(report["contactEvidence"]["status"], "sparse")
        self.assertEqual(report["stages"][0]["reason"], "sparse_evidence")
        np.testing.assert_array_equal(v, r)
        np.testing.assert_array_equal(q, p)

    def test_contacts_cannot_be_erased_to_claim_improvement(self):
        sk, r, p = pose(77, drift=.002)
        def bad_lock(data, sk):
            altered = data["local_rot_mats"].copy()
            altered[1::2, 0] = Rotation.from_euler("x", 90., degrees=True).as_matrix()
            return altered, dict(maxCorrectionMetres=.079)
        with patch.object(motion_edit, "_lock_feet", bad_lock):
            v, q, report, _ = motion_edit.repair_motion(r, p, sk, ground=0., automatic=False, lock_feet=True)
        row = report["stages"][0]
        self.assertEqual((row["status"], row["reason"]), ("rejected", "regressed_peakRotationDegrees"))
        self.assertIsNotNone(row["proposed"]["maxContactDriftMetres"])
        self.assertEqual(report["before"], report["after"])
        np.testing.assert_array_equal(v, r)
        np.testing.assert_array_equal(q, p)

    def test_loop_closure_is_checked_before_accepting_repairs(self):
        sk, r, p = pose(77, drift=.002)
        v, q, report, _ = motion_edit.repair_motion(r, p, sk, ground=None, automatic=False, lock_feet=True,
                                                    blend=7)
        self.assertEqual(report["status"], "unchanged")
        self.assertEqual(report["stages"][0]["status"], "rejected")
        np.testing.assert_array_equal(r, v)
        np.testing.assert_array_equal(p, q)

    def test_float32_static_pose_does_not_create_rotation_or_acceleration(self):
        sk, r, p = pose(77)
        data = pose_tracks(r.astype(np.float32), p, sk, 30)
        self.assertLess(evidence(data, sk)["peakRotationDegrees"], 1e-9)
        data["local_rot_mats"][10, 3] = Rotation.from_euler("y", 180, degrees=True).as_matrix()
        self.assertAlmostEqual(evidence(data, sk)["peakRotationDegrees"], 180.)

    def test_real_worker_reports_repaired_targets_and_scoped_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp).resolve()
            self.enterContext(patch.object(plugin, "HOME", home))
            self.enterContext(patch.object(engine, "HOME", home))
            (home / "inbox").mkdir()
            sk, r, p = pose(77, drift=.002)
            np.savez(home / "inbox/walk.npz", local_rot_mats=r, root_positions=p)
            for operation, params in (
                    ("motion_compose", dict(clips=[dict(source="inbox/walk.npz")])),
                    ("motion_loop", dict(source="inbox/walk.npz", blendFrames=8, loopMode="inPlace"))):
                job = home / "jobs" / (("1" if operation == "motion_compose" else "2")*32)
                job.mkdir(parents=True)
                args = dict(params, lockFeet=True, repair=True, groundMetres=0., unreal=False, blender=False)
                plugin.save(job / "request.json", dict(name=operation, args=args, expectedSources={}))
                engine.work(job)
                status = plugin.call("kimodo_status", dict(id=job.name))
                self.assertEqual(status["state"], "done", status)
                master = next(a for a in status["rlink"]["artifacts"] if a["role"] == "master")
                self.assertEqual(master["repair"], status["result"]["repair"])
                self.assertTrue(master["repair"]["fixedSupport"])
                self.assertEqual(master["repair"]["status"], "applied")
                self.assertLess(master["repair"]["delivered"]["maxPenetrationMetres"], .00001)
                if operation == "motion_loop":
                    self.assertAlmostEqual(master["repair"]["removedTravelMetres"][0], .06)
                    self.assertAlmostEqual(master["loop"]["after"]["rootGapMetres"], 0.)
                else:
                    self.assertLess(master["repair"]["delivered"]["maxContactDriftMetres"], .0001)
                settings = status["rlink"]["settings"]
                for key in ("groundMetres", "lockFeet", "repair"):
                    self.assertEqual(settings[key], args[key])


if __name__ == "__main__":
    unittest.main()
