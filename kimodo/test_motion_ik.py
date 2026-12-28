"""Kinematic editing on real human skeletons, including degenerate limb and closure cases."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import compose
import engine
import motion_hyperlink as link
import motion_rules
import plugin
from motion_edit import fit_targets, roll
from motion_quality import effector_index, pose_tracks, target_evidence, target_points


def pose(n, *, drift=0., height=.96, frames=31):
    sk = compose.skeleton(n)
    r = np.tile(np.eye(3), (frames, n, 1, 1))
    r[:, 0] = Rotation.from_euler("y", 43., degrees=True).as_matrix()
    p = np.tile([0., height, 0.], (frames, 1))
    p[:, 0] = np.arange(frames)*drift
    return sk, r, p


def goal(data, sk, joint, frame=15, dz=.06):
    idx = effector_index(sk, joint)
    orig = data["posed_joints"][frame, idx]
    center = data["posed_joints"][frame, sk.joint_parents[sk.joint_parents[idx]]]
    target = target_points(data, sk, joint)[frame] + .15*(center-orig) + [0., 0., dz]
    return dict(frame=frame, joint=joint, position=target.tolist(), toleranceMetres=.00001)


class TargetTests(unittest.TestCase):
    def test_reopen_wrist_jobs_and_edit_their_masters(self):
        from test_motion_frozen import Studio
        with Studio() as studio:
            sk, r, p = pose(77)
            np.savez(studio.home/"inbox/pose.npz", local_rot_mats=r, root_positions=p)
            options = dict(blender=False, unreal=False)
            for number in (1, 2, 3):
                with self.subTest(rules=number):
                    with motion_rules.by(number), patch.object(motion_rules, "NOW", number):
                        target = goal(pose_tracks(r, p, sk, 30), sk, "right-hand")
                        point = np.array(target["position"])
                        window = dict(joint="right-hand", startFrame=15, endFrame=16)
                        checks = dict(targets=[target], scene=[dict(window, mode="contact", position=point.tolist(), toleranceMetres=.001)],
                                      space=[dict(window, mode="inside", boxMin=(point-.01).tolist(), boxMax=(point+.01).tolist(), radiusMetres=.001)])
                        old = studio.ask(f"wrist{number}", "motion_compose", dict(options, clips=[dict(source="inbox/pose.npz")], **checks))
                    self.assertEqual(old["state"], "done", old)
                    reopened = plugin.call("kimodo_status", dict(id=old["id"]))
                    self.assertEqual(reopened["result"], old["result"])
                    view = plugin.call("kimodo_status", dict(id=old["id"], scope="masters"))
                    self.assertEqual(view["rlink"]["rules"], number)
                    master, = view["rlink"]["artifacts"]
                    self.assertTrue(master["targets"][0]["passed"])
                    self.assertEqual([master[key]["status"] for key in ("scene", "space")], ["passed", "passed"])
                    # Reusing the file does not reinterpret its saved evidence. A fresh request uses the palm.
                    new = studio.ask(f"palm{number}", "motion_analyze", dict(source=master["path"], **checks))
                    result = new["result"]
                    self.assertLess(result["targets"][0]["wrist"]["errorMetres"], .00001)
                    self.assertAlmostEqual(result["targets"][0]["errorMetres"], np.hypot(.085, .02), places=5)
                    self.assertEqual([result[key]["status"] for key in ("scene", "space")], ["failed", "failed"])
                    moved = studio.ask(f"edit{number}", "motion_compose", dict(options, clips=[dict(source=master["path"])], **checks))
                    self.assertTrue(moved["result"]["targets"][0]["passed"])
                    self.assertEqual([moved["result"][key]["status"] for key in ("scene", "space")], ["passed", "passed"])

    def test_four_simultaneous_targets_and_preserved_effector_orientation(self):
        for n in (22, 30, 77):
            with self.subTest(joints=n):
                sk, r, p = pose(n)
                data = pose_tracks(r, p, sk, 30)
                requests = [goal(data, sk, j) for j in ("left-hand", "right-hand", "left-foot", "right-foot")]
                out, before = fit_targets(data, sk, requests)
                self.assertFalse(any(item["passed"] for item in before))
                solved = pose_tracks(out, p, sk, 30)
                after = target_evidence(solved, sk, requests)
                self.assertTrue(all(item["passed"] for item in after), after)
                np.testing.assert_array_equal(r[:10], out[:10])
                np.testing.assert_array_equal(r[21:], out[21:])
                np.testing.assert_array_equal(r[:, 0], out[:, 0])
                np.testing.assert_allclose(np.linalg.det(out), 1., atol=1e-8)
                for target in requests:
                    idx = effector_index(sk, target["joint"])
                    np.testing.assert_allclose(solved["global_rot_mats"][:, idx],
                                               data["global_rot_mats"][:, idx], atol=1e-8)

    def test_the_forearm_takes_the_roll_that_keeps_the_hand(self):
        sk, r, p = pose(77)
        names = sk.bone_order_names
        for side, sign in (("Left", -1.), ("Right", 1.)):
            r[:, names.index(side+"Arm")] = Rotation.from_euler("ZX", [sign*60., 30.], degrees=True).as_matrix()
            r[:, names.index(side+"ForeArm")] = Rotation.from_euler("y", sign*70., degrees=True).as_matrix()
            r[:, names.index(side+"Hand")] = Rotation.from_euler("z", sign*50., degrees=True).as_matrix()      # bent, not rolled
        data = pose_tracks(r, p, sk, 30)
        requests = []
        for joint, move in (("left-hand", [-.15, .35, .1]), ("right-hand", [.15, .35, .1])):
            at = target_points(data, sk, joint)[15]
            requests.append(dict(frame=15, joint=joint, position=(at+move).tolist(), toleranceMetres=.001))
        out, _ = fit_targets(data, sk, requests)
        solved = pose_tracks(out, p, sk, 30)
        rest = sk.neutral_joints.numpy().astype(float)
        for target in requests:
            hand = effector_index(sk, target["joint"])
            along = rest[hand]-rest[sk.joint_parents[hand]]
            wrist, forearm = (np.degrees(roll(out[:, j], along/np.linalg.norm(along))) for j in (hand, int(sk.joint_parents[hand])))
            self.assertLess(np.abs(wrist).max(), .01)
            self.assertGreater(np.abs(forearm).max(), 10.)
            np.testing.assert_allclose(solved["global_rot_mats"][:, hand], data["global_rot_mats"][:, hand], atol=1e-8)
            self.assertLess(np.linalg.norm(target_points(solved, sk, target["joint"])[15]-target["position"]), .001)

    def test_overlap_is_order_independent_and_exact_at_keys(self):
        sk, r, p = pose(77)
        data = pose_tracks(r, p, sk, 30)
        goals = [goal(data, sk, "left-hand", frame=i, dz=z) for i, z in ((12, .03), (17, -.04))]
        out, _ = fit_targets(data, sk, goals)
        reverse, _ = fit_targets(data, sk, goals[::-1])
        np.testing.assert_allclose(out, reverse, atol=1e-9)
        self.assertTrue(all(t["passed"] for t in target_evidence(pose_tracks(out, p, sk, 30), sk, goals)))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            fit_targets(data, sk, goals*2)
        with self.assertRaisesRegex(ValueError, "outside"):
            fit_targets(data, sk, [dict(goals[0], frame=len(r))])

    def test_human_ik_refuses_robot(self):
        sk, r, p = pose(34)
        data = pose_tracks(r, p, sk, 30)
        with self.assertRaisesRegex(ValueError, "G1"):
            fit_targets(data, sk, [goal(data, sk, "left-foot")])

    def test_antipodal_and_zero_length_targets_do_not_corrupt_rotations(self):
        sk, r, p = pose(77)
        data = pose_tracks(r, p, sk, 30)
        idx = effector_index(sk, "left-hand")
        shoulder = data["posed_joints"][15, sk.joint_parents[sk.joint_parents[idx]]]
        wrist = data["posed_joints"][15, idx]
        for target in (shoulder, 2*shoulder-wrist, wrist+10):
            offset = target_points(data, sk, "left-hand")[15]-wrist
            req = dict(joint="left-hand", frame=15, position=(target+offset).tolist())
            out, before = fit_targets(data, sk, [req])
            np.testing.assert_allclose(np.linalg.det(out), 1., atol=1e-8)
            result = target_evidence(pose_tracks(out, p, sk, 30), sk, [req])[0]
            self.assertTrue(np.isfinite(result["errorMetres"]))
            if target is shoulder:
                self.assertTrue(before[0]["reachClamped"])

    def test_result_attests_actual_saved_error_and_flags_unreachable_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp).resolve()
            job = home / "jobs" / ("a"*32)
            job.mkdir(parents=True)
            (home / "inbox").mkdir()
            self.enterContext(patch.object(plugin, "HOME", home))
            self.enterContext(patch.object(engine, "HOME", home))
            sk, r, p = pose(77)
            data = pose_tracks(r, p, sk, 30)
            target = goal(data, sk, "right-hand")
            bad = dict(target, joint="left-hand", position=[99., 90., 80.])
            source = home / "inbox/pose.npz"
            np.savez(source, local_rot_mats=r, root_positions=p)
            digest = link.sha256(source)
            args = dict(clips=[dict(source="inbox/pose.npz")], targets=[target, bad], unreal=False,
                        blender=False, loopMode="travel", loopBlendFrames=6, expectedFrames=31)
            plugin.save(job / "request.json", dict(name="motion_compose", args=args,
                                                   expectedSources={"inbox/pose.npz": digest}))
            engine.work(job)
            status = plugin.call("kimodo_status", dict(id=job.name))
            self.assertEqual(status["state"], "done", status)
            self.assertEqual(link.sha256(source), digest)
            manifest = status["rlink"]
            master = next(a for a in manifest["artifacts"] if a["role"] == "master")
            fields = {"joint", "frame", "errorMetres", "toleranceMetres", "passed", "beforeMetres", "reachClamped"}
            for saved, reported in zip(master["targets"], status["result"]["targets"], strict=True):
                self.assertEqual(set(reported), fields | {"position", "wrist"})
                self.assertEqual(saved, {k: reported[k] for k in fields})
            self.assertEqual(manifest["settings"]["targets"], [target, bad])
            self.assertTrue(master["targets"][0]["passed"])
            self.assertFalse(master["targets"][1]["passed"])
            self.assertTrue(master["targets"][1]["reachClamped"])
            self.assertIn(dict(name="effector_targets", status="failed"), manifest["checks"])
            self.assertLess(master["loop"]["after"]["angularVelocityGapDegreesPerSecond"], .001)
            with np.load(job / "motion.npz", allow_pickle=False) as actual:
                rows = target_evidence(actual, sk, [target, bad])
            self.assertEqual(rows[0]["errorMetres"], master["targets"][0]["errorMetres"])
            self.assertEqual(rows[1]["errorMetres"], master["targets"][1]["errorMetres"])


if __name__ == "__main__":
    unittest.main()
