"""Key-pose authoring: geometry on the delivered NPZ, admission, receipts and the generate hand-off."""
from contextlib import contextmanager, redirect_stderr
import copy
import io
import json
import os
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
from unittest.mock import patch

import numpy as np
from jsonschema import Draft202012Validator, ValidationError, validate
from scipy.spatial.transform import Rotation

import compose
import engine
import motion_clearance
import motion_hyperlink as link
import motion_fit
import motion_keys
import motion_keys_solve as solver
import motion_readback
import motion_rules
import motion_skin
import motion_solids
import plugin
import motion_edit
from motion_edit import roll
from motion_editor import source_manifest
from motion_quality import pose_tracks

SK = compose.skeleton(77)
NAMES = SK.bone_order_names
LEG = dict(left=(67, 68, 69), right=(72, 73, 74))
ARM = dict(left=(12, 13, 14), right=(40, 41, 42))


@contextmanager
def older_legs():
    """People stand straighter since rules 64. This gives the rules of today the legs of before, for a test that compares a take with one of older rules to the last bit."""
    with patch.object(motion_keys, "upright", lambda args: args), patch.object(solver, "straight", lambda pace=0., carries=1.: (.99, .985)):
        yield


def rotation_steps(r):
    delta = (r[:-1].swapaxes(-1, -2) @ r[1:]).reshape(-1, 3, 3)
    return np.degrees(Rotation.from_matrix(delta).magnitude()).reshape(len(r)-1, -1)


class KeyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        for sub in ("jobs", "inbox", "motions"):
            (self.home / sub).mkdir()
        for module in (plugin, engine):
            self.enterContext(patch.object(module, "HOME", self.home))
        self.count = 0

    def author(self, **args):
        """Run the worker entry point and read the published channels back."""
        schema = plugin.TOOLS["motion_keyframe"]["inputSchema"]
        validate(args, schema)
        args = plugin.typed_arguments(args, schema)
        motion_keys.validate(args)
        self.count += 1
        job = self.home / "jobs" / f"{self.count:032x}"
        job.mkdir()
        result = motion_keys.keyframe(job, args, lambda stage: None)
        data = engine.arrays(job / "motion.npz")
        # Trust the rotations only, never the auxiliary FK channels.
        tracks = pose_tracks(data["local_rot_mats"].astype(float), data["root_positions"].astype(float), SK, 30)
        self.assertTrue(np.isfinite(data["local_rot_mats"]).all())
        np.testing.assert_allclose(np.linalg.det(data["local_rot_mats"]), 1., atol=1e-5)
        return result, data, tracks

    def walk(self, frames=60, joints=77):
        """A moving base with rotation on many joints, so an unwanted edit cannot hide."""
        r = np.tile(solver.preset("stand")["joints"] if joints == 77 else np.tile(np.eye(3), (joints, 1, 1)),
                    (frames, 1, 1, 1))
        t = np.arange(frames)
        if joints == 77:
            for j, size in ((1, 4), (12, 20), (40, 15), (67, 12), (72, 10)):
                r[:, j] = Rotation.from_euler("x", size*np.sin(t[:, None]*.2+j), degrees=True).as_matrix() @ r[:, j]
            for j in (68, 73):
                r[:, j] = Rotation.from_euler("x", 12+10*np.sin(t[:, None]*.2+j), degrees=True).as_matrix()
        p = np.tile([0., .95, 0.], (frames, 1))
        p[:, 2] = .02*t
        path = self.home / "inbox" / f"base{joints}.npz"
        np.savez(path, local_rot_mats=r.astype(np.float32), root_positions=p.astype(np.float32))
        return "inbox/" + path.name, r.astype(np.float32), p.astype(np.float32)


class PositionTests(KeyTests):
    def test_two_edits_in_one(self):
        source, _, _ = self.walk(40)
        base = dict(source=source, degrees="written")
        hand = dict(by=[0, .03, .02])
        changes = dict(head=dict(yawDegrees=10), spine=dict(leanDegrees=4))
        self.author(base=base, poses=[dict(frame=16, rightHand=hand)])
        previous = f"jobs/{self.count:032x}/motion.npz"
        for more in ({}, dict(layers=dict(alive=.5))):
            _, expected, _ = self.author(base=dict(base, source=previous), poses=[dict(frame=16, **changes)], **more)
            mixed = dict(base=base, poses=[dict(frame=16, rightHand=hand, **changes)], **more)
            result, data, _ = self.author(**mixed)
            for name in expected:
                np.testing.assert_array_equal(data[name], expected[name], err_msg=name)
            motion_keys.verify(data, mixed, result)

    def test_salute_uses_the_palm_for_distance_to_the_head(self):
        xyz = np.zeros((2, 77, 3))
        xyz[:, 42, 0] = .34
        data = dict(posed_joints=xyz, global_rot_mats=np.tile(np.eye(3), (2, 77, 1, 1)))
        args = dict(poses=[dict(frame=0, rightHand=dict(position=[.255, -.02, 0]))])
        with motion_rules.by(5):
            self.assertNotIn("body", motion_keys.hand_windows(args, [], data, SK)[0])
        self.assertTrue(motion_keys.hand_windows(args, [], data, SK)[0].get("body"))

    def test_read_paste_and_measure_the_saved_palm(self):
        hand = dict(position=[-.2804, 1.2003, .4204], wristDegrees=15)
        args = dict(frames=12, poses=[dict(frame=0, rightHand=hand), dict(frame=7, rightHand=hand)])
        result, data, tracks = self.author(**args)
        where = result["keys"]["where"]
        self.assertEqual(where["frame"], [0, 7, 11])
        for key, joint in motion_keys.LIMBS.items():
            np.testing.assert_allclose(where[key], solver.points(tracks, SK, joint)[where["frame"]], atol=.000501)
        np.testing.assert_allclose(where["pelvis"], tracks["root_positions"][where["frame"]], atol=.000501)
        point = where["rightHand"][1]
        pasted = self.author(poses=[dict(frame=7, rightHand=point)])[2]
        here = solver.points(tracks, SK, "right-hand")[7]
        self.assertLess(np.linalg.norm(solver.points(pasted, SK, "right-hand")[7]-here), .002)
        motion_keys.verify(data, args, result)
        point[0] += .1
        with self.assertRaisesRegex(ValueError, "Where"):
            motion_keys.verify(data, args, result)

    def test_draft_scale_sampling_and_old_rules(self):
        poses = [dict(frame=i*2, pelvis=dict(position=[.123, 1.2, .456])) for i in range(23)]
        args = dict(poses=poses, frames=48, draft=True, characterScale=1.2)
        result, data, tracks = self.author(**args)
        where = result["keys"]["where"]
        self.assertEqual(where["frame"], [*range(0, 45, 4), 47])
        self.assertLessEqual(len(json.dumps(where, separators=(",", ":"))), 1500)
        for key, joint in motion_keys.LIMBS.items():
            np.testing.assert_allclose(where[key], 1.2*solver.points(tracks, SK, joint)[where["frame"]], atol=.000501)
        np.testing.assert_allclose(where["pelvis"][0], [.123, 1.2*1.008, .456], atol=.000501)     # Who stands is upright since rules 64.
        motion_keys.verify(data, args, result)
        _, data, _ = self.author(**args, layers=dict(upright=False))
        with motion_rules.by(5):
            old, before, _ = self.author(**args)
        self.assertNotIn("where", old["keys"])
        np.testing.assert_allclose(data["local_rot_mats"], before["local_rot_mats"], atol=.006)     # Legs that stand may get a little straighter since rules 64.
        motion_keys.verify(before, args, old)

    def test_array_and_object_are_the_same_request(self):
        places = dict(leftFoot=[.1, 0, 0], rightFoot=[-.1, 0, 0], pelvis=[0, 1, 0],
                      leftHand=[.27, 1.3, .42], rightHand=[-.27, 1.3, .42])
        row = dict(frame=0, name="stand", support=["left-foot", "right-foot"])
        short = dict(frames=6, poses=[dict(row, **places)])
        long = dict(frames=6, poses=[dict(row, **{k: dict(position=v) for k, v in places.items()})])
        self.assertEqual(plugin.call("motion_plan", short)["poses"], long["poses"])
        self.assertEqual(motion_keys.prepared(short), motion_keys.prepared(long))
        a, b = self.author(**short)[1], self.author(**long)[1]
        for field in ("root_positions", "local_rot_mats"):
            np.testing.assert_array_equal(a[field], b[field])

    def test_by_moves_only_the_chosen_chain_and_keeps_a_cup_level(self):
        grip = dict(position=[-.29, 1.07, .38], fingers="grip", thumb=[0, 1, 0])
        cup = dict(name="cup", origin=grip["position"], points=[0, .2, 0],
                   held=[dict(joint="right-hand", startFrame=0, endFrame=31)])
        args = dict(frames=31, poses=[dict(frame=0, rightHand=grip)], objects=[cup])
        _, data, old = self.author(**args)
        folder = self.home/"jobs"/f"{self.count:032x}"
        plugin.save(folder/"request.json", dict(name="motion_keyframe", args=args))
        before = engine.read(folder/"objects.json")["objects"][0]
        edit = motion_keys.prepared(dict(base=dict(source=f"jobs/{folder.name}/motion.npz"), poses=[dict(frame=15, rightHand=dict(by=[0, .15, 0]))]))
        result, changed, tracks = self.author(**edit)
        motion_keys.verify(changed, edit, result)
        after = engine.read(self.home/"jobs"/f"{self.count:032x}"/"objects.json")["objects"][0]
        self.assertTrue(result["keys"]["targets"][0]["passed"])
        np.testing.assert_allclose(np.array(after["positions"])[15]-before["positions"][15], [0, .15, 0], atol=.00001)
        np.testing.assert_allclose(Rotation.from_quat(after["quaternions"]).as_matrix(),
                                   Rotation.from_quat(before["quaternions"]).as_matrix(), atol=.00001)
        untouched = sorted(set(range(77))-set(ARM["right"]))
        self.assertEqual(data["local_rot_mats"][:, untouched].tobytes(), changed["local_rot_mats"][:, untouched].tobytes())
        for field in ("root_positions", "foot_contacts"):
            self.assertEqual(data[field].tobytes(), changed[field].tobytes())
        np.testing.assert_array_equal(data["local_rot_mats"][:6], changed["local_rot_mats"][:6])
        np.testing.assert_allclose(tracks["global_rot_mats"][:, 42], old["global_rot_mats"][:, 42], atol=1e-6)

    def test_by_on_moving_trimmed_base(self):
        source, rotations, root = self.walk()
        base = dict(source=source, startFrame=8, endFrame=48)
        for key, joint in (("leftFoot", "left-foot"), ("pelvis", "pelvis")):
            step = [0, .05, 0]
            args = dict(base=base, characterScale=1.25, poses=[dict(frame=14, **{key: dict(by=step)})])
            result, data, tracks = self.author(**args)
            motion_keys.verify(data, args, result)
            if key == "pelvis":
                np.testing.assert_array_equal(rotations[8:48], data["local_rot_mats"])
                np.testing.assert_allclose(1.25*(tracks["root_positions"][14]-root[22]), step, atol=1e-6)
            else:
                old = pose_tracks(rotations.astype(float), root.astype(float), SK, 30)
                np.testing.assert_allclose(1.25*(solver.points(tracks, SK, joint)[14]-solver.points(old, SK, joint)[22]), step, atol=1e-6)
                np.testing.assert_array_equal(root[8:48], data["root_positions"])
        with self.assertRaisesRegex(ValueError, "base"):
            motion_keys.validate(dict(frames=20, poses=args["poses"]))
        with self.assertRaisesRegex(ValueError, "by"):
            motion_keys.validate(dict(base=base, poses=[dict(frame=14, leftHand=dict(position=[0, 1, 0], by=step))]))
        for more in (dict(tempo=dict(bpm=120)), dict(flow=dict(ease="linear"))):
            with self.subTest(more=more), self.assertRaisesRegex(ValueError, "by alone first"):
                motion_keys.validate(dict(args, **more))

    def test_analyze_hand_and_keep_wrist(self):
        import motion_quality
        _, _, tracks = self.author(poses=[dict(frame=6, leftHand=dict(position=[.29, 1.18, .38], wristDegrees=32))])
        hand = solver.points(tracks, SK, "left-hand")[5]
        target = dict(frame=35, joint="left-hand", position=hand.tolist(), toleranceMetres=.002)
        args = dict(targets=[target], scene=[dict(joint="left-hand", mode="contact", position=hand.tolist(),
                                                  startFrame=35, endFrame=36, toleranceMetres=.002)])
        with motion_rules.by(5):
            old = motion_quality.analyze_tracks(tracks, SK, 30, args, 30)["targets"][0]
        self.assertAlmostEqual(old["errorMetres"], np.hypot(.085, .02))
        report = motion_quality.analyze_tracks(tracks, SK, 30, args, 30)
        row = report["targets"][0]
        self.assertLess(row["errorMetres"], 1e-7)
        self.assertEqual(row["wrist"]["errorMetres"], old["errorMetres"])
        self.assertEqual(set(row["wrist"]), {"position", "errorMetres"})
        np.testing.assert_allclose(row["wrist"]["position"], tracks["posed_joints"][5, SK.bone_order_names.index("LeftHand")])
        np.testing.assert_allclose(row["position"], hand)
        self.assertEqual(report["status"], "passed")

    def test_by_needs_a_base_in_planning_too(self):
        row = dict(frame=4, name="lift", support=[], rightHand=dict(by=[0, .15, 0]))
        with self.assertRaisesRegex(ValueError, "base"):
            plugin.call("motion_plan", dict(poses=[row]))
        self.assertEqual(plugin.call("motion_plan", dict(base=dict(source="inbox/base.npz"), poses=[row]))["poses"], [row])

    def test_relative_hand_edit_preserves_authored_contact_labels(self):
        labels, xyz = np.zeros((6, 4)), np.zeros((6, 77, 3))
        old = dict(foot_contacts=np.ones_like(labels), posed_joints=xyz.copy())
        xyz[3, 42] = .1
        clip = dict(source="jobs/a/motion.npz", sourceFps=30, startFrame=0)
        with patch("motion_keys_solve.source"), patch("motion_keys_solve.arrays", return_value=old):
            actual = solver.kept_labels(labels, xyz, clip, feet=SK)
        np.testing.assert_array_equal(actual, old["foot_contacts"])


class GeometryTests(KeyTests):
    def test_the_ue_root_of_a_base_stays_with_an_unchanged_pelvis(self):
        _, r, p = self.walk()
        track = np.arange(60)[:, None]*[.01, .05, .002]
        np.savez(self.home/"inbox/ue.npz", local_rot_mats=r, root_positions=p, ue_root_xy_yaw=track)
        head = [dict(frame=6, head=dict(yawDegrees=0)), dict(frame=18, head=dict(yawDegrees=25))]

        def edit(poses, **more):
            result, data, _ = self.author(base=dict(source="inbox/ue.npz"), poses=poses, unreal=True, **more)
            packet = json.loads((self.home/"jobs"/f"{self.count:032x}"/"motion.ue.json").read_text("utf8"))
            return result, data, packet
        result, data, packet = edit(head)
        np.testing.assert_allclose(data["ue_root_xy_yaw"], track)
        np.testing.assert_allclose(packet["rootXYCmYaw"], track*[100, 100, 1])
        self.assertEqual(result["ueRoot"]["frames"], 60)
        self.assertFalse(any("UE travel" in w for w in result["keys"]["warnings"]))
        crouch = [dict(frame=6, head=dict(yawDegrees=0)), dict(frame=18, pelvis=dict(position=[0., .7, .36]))]
        for poses, more in ((head, dict(frames=40)), (crouch, {})):
            with self.subTest(more=more):
                result, data, packet = edit(poses, **more)
                self.assertNotIn("rootXYCmYaw", packet)
                self.assertNotIn("ue_root_xy_yaw", data)
                self.assertTrue(any("UE travel" in w for w in result["keys"]["warnings"]))

    def test_a_joint_has_no_second_turn(self):
        def wound(*stops):
            x = np.interp(np.arange(len(stops)*5-4), np.arange(len(stops))*5, stops)
            return np.degrees(motion_edit.wound(Rotation.from_rotvec(np.radians(x)[:, None]*[0, 1, 0]).as_matrix(), np.array([0, 1., 0])))
        # It passes half a turn and comes back without a jump. After a whole spin it is where it was.
        self.assertLess(np.abs(np.diff(wound(0, 170, 190, 170, 0))).max(), 40)
        self.assertLess(abs(wound(0, 170, 190, 360)[-1]), 1.)
        both = ["left-foot@ground", "right-foot@ground"]
        # A spin on the way to a new place. It ends in the pose that the same place has without the spin.
        def ends(yaw):
            at = lambda frame, go: dict(frame=frame, support=both, pelvis=dict(position=[.04-.3*go, .87-.27*go, .5+.92*go], yawDegrees=go*(yaw+6)), **{  # noqa: E731
                "leftFoot": dict(position=[.18-.197*go, 0, .26+.954*go], yawDegrees=35+go*(yaw-5), pitchDegrees=10+18*go),
                "rightFoot": dict(position=[-.04-.3*go, 0, .65+1.07*go], yawDegrees=2+go*(yaw+4))})
            values = self.author(poses=[at(0, 0), at(14, 0), at(28, 1), at(42, 1), at(56, 1)])[1]
            return values["posed_joints"][-1, [solver.SIDES[s]["leg"][1] for s in ("left", "right")]]
        self.assertLess(np.abs(ends(360)-ends(0)).max(), .02)

    def test_hurried_turn_takes_bigger_steps(self):
        both = ["left-foot@ground", "right-foot@ground"]

        def steps(frames, degrees):
            keys = self.author(poses=[dict(frame=0, move="turn", support=both, pelvis=dict(position=[0, .98, 0])), dict(
                frame=frames, support=both, pelvis=dict(position=[0, .98, 0], yawDegrees=degrees))])[0]["keys"]
            self.assertFalse([w for w in keys["warnings"] if "do not fit" in w])
            return len(keys["steps"])
        self.assertEqual([steps(32, 180), steps(24, 90), steps(75, 180)], [3, 2, 5])
        # Two steps for more than a quarter turn would cross the legs. Then the old plan says that there is no time.
        with self.assertRaises(AssertionError):
            steps(24, 120)

    def test_pinned_foot_and_hand_stay_while_the_body_moves(self):
        result, _, tracks = self.author(
            frames=50,
            poses=[{"frame": 0, "leftHand": {"position": [.35, 1.15, .4]},
                    "leftFoot": {"position": [.1, 0, 0], "pitchDegrees": 0}, "rightFoot": {"position": [-.1, 0, 0], "pitchDegrees": 0}},
                   {"frame": 45, "pelvis": {"position": [.12, .78, .08], "yawDegrees": 25},
                    "spine": {"leanDegrees": 15}}],
            contacts=[dict(joint=j, startFrame=0, endFrame=50) for j in ("left-hand", "left-foot", "right-foot")],
            layers=dict(breath={}, settle=True))
        self.assertTrue(result["keys"]["passed"], result["keys"])
        for joint, goal in (("left-hand", [.35, 1.15, .4]), ("left-foot", None), ("right-foot", None)):
            track = solver.points(tracks, SK, joint)
            drift = np.linalg.norm(track-(track[0] if goal is None else goal), axis=1).max()
            self.assertLess(drift, .003, joint)
        for side in LEG:
            ankle = tracks["posed_joints"][:, LEG[side][2]]
            self.assertLess(np.ptp(ankle, axis=0).max(), .003)
            self.assertLess(rotation_steps(tracks["global_rot_mats"][:, [LEG[side][2]]]).max(), .05)
        self.assertTrue((np.ptp(tracks["root_positions"], axis=0) > .07).all())

    def test_hand_follows_a_turning_door_and_lets_go(self):
        door = dict(name="door", origin=[.2, 0, .9], keys=[dict(frame=10, degrees=0), dict(frame=40, degrees=-45)])
        result, _, tracks = self.author(
            frames=80, objects=[door],
            poses=[{"frame": 0},
                   {"frame": 10, "leftHand": {"space": "door", "position": [0, 1.1, -.45], "fingers": "grip"}},
                   {"frame": 40, "pelvis": {"position": [.1, .97, .14]}}, {"frame": 70, "leftHand": {"relax": True}}],
            contacts=[dict(joint="left-hand", startFrame=10, endFrame=41, object="door")])
        self.assertTrue(result["keys"]["passed"], result["keys"])
        hand = solver.points(tracks, SK, "left-hand")
        turn, origin = solver.object_tracks([door], 80)["door"]
        local = np.einsum("nij,ni->nj", turn, hand-origin)
        self.assertLess(np.linalg.norm(local[10:41]-[0, 1.1, -.45], axis=1).max(), .004)
        self.assertGreater(np.linalg.norm(hand[40]-hand[10]), .3)
        # The gripping hand turns with the door while that is easy for the wrist, then on the handle, and hangs beside the body again.
        wrist = ARM["left"][2]
        bend, aside = np.array([solver.wrist_angles(tracks, SK, "left", f) for f in range(80)]).T
        easy = ((np.abs(bend) < 45) & (aside > -33) & (aside < 23))[11:41]
        along = rotation_steps((turn.swapaxes(-1, -2) @ tracks["global_rot_mats"][:, wrist])[:, None])[:, 0]
        self.assertLess(along[10:40][easy].max(), .1)
        self.assertGreater(easy.sum(), 8)
        self.assertTrue((np.abs(bend) < 60).all() and (aside > -50).all() and (aside < 40).all(), (bend, aside))
        self.assertLess(hand[79, 1], tracks["root_positions"][79, 1]-.05)
        self.assertLess(np.linalg.norm(np.diff(hand, axis=0), axis=1).max()*30, 3.)
        saved = json.loads((self.home / "jobs" / f"{1:032x}" / "objects.json").read_text("utf8"))
        self.assertEqual((saved["frames"], len(saved["objects"][0]["positions"])), (80, 80))
        np.testing.assert_allclose(Rotation.from_quat(saved["objects"][0]["quaternions"]).as_matrix(), turn, atol=1e-6)

    def test_a_wrist_that_holds_something_stays_a_wrist(self):
        """Whichever way the thing turns, the hand turns on it before the wrist goes where none goes, and the palm stays in its place."""
        import motion_around
        import motion_interaction
        for axis, by in (([0, 1, 0], -90), ([0, 1, 0], 90), ([1, 0, 0], 90), ([1, 0, 0], -90), ([0, 0, 1], 90), ([0, 0, 1], -90)):
            wheel = dict(name="wheel", origin=[.2, 1.15, .42], axis=axis, keys=[dict(frame=20, degrees=0), dict(frame=50, degrees=by)])
            hold = dict(space="wheel", position=[0, 0, 0], palm=[0, 0, 1], fingers="grip")
            args = dict(frames=70, objects=[wheel], poses=[dict(frame=0), dict(frame=20, leftHand=hold), dict(frame=50, leftHand=dict(space="wheel", position=[0, 0, 0])), dict(frame=69)],
                        contacts=[dict(joint="left-hand", startFrame=20, endFrame=60, object="wheel")])
            worst = {}
            for rule in (motion_rules.OLD, motion_rules.NOW):
                with self.subTest(axis=axis, by=by, rule=rule), motion_rules.by(rule):
                    result, _, tracks = self.author(**args)
                    angles = motion_interaction.angles(motion_around.of_request(args, tracks, SK))
                    worst[rule] = max(float(np.maximum(low-angles[name, "left"], angles[name, "left"]-high).max()) for name in ("wrist", "wristSide") for low, high in [motion_rules.JOINTS[name]["limit"]])
                    self.assertLess(max(row["maxDriftMetres"] for row in result["keys"]["contacts"]), .004)
                    if rule == motion_rules.NOW:
                        self.assertLess(worst[rule], 0.)
                        self.assertLess(rotation_steps(tracks["local_rot_mats"][:, ARM["left"]])[:, 2].max(), 20.)
                        # The report is built from the file, and says the same.
                        self.assertNotIn("joint_wristSide", [row["kind"] for row in result["keys"]["interaction"]["worst"]])
            self.assertLess(worst[motion_rules.NOW], max(0., worst[motion_rules.OLD])+1e-6)

    def test_a_held_wrist_gives_way_without_a_whirl(self):
        """The forearm passes close by the thumb of the held hand, where a small turn is a large change of the angle to the palm."""
        frames, side = 41, "left"
        hand, lower = solver.SIDES[side]["arm"][3], solver.SIDES[side]["arm"][2]
        rest = SK.neutral_joints.numpy().astype(float)
        relaxed, along = SK.relaxed_hands_rest_pose.numpy()[hand].astype(float), rest[hand]-rest[lower]
        along = along/np.linalg.norm(along)
        natural = np.tile(relaxed, (frames, 1, 1))
        body = SimpleNamespace(sk=SK, rest=np.array([rest[j]-rest[p] if p >= 0 else rest[j] for j, p in enumerate(SK.joint_parents.tolist())]))
        step = lambda r: np.degrees(Rotation.from_matrix(r[:-1].swapaxes(1, 2) @ r[1:]).magnitude()).max()  # noqa: E731
        t, paths, rng = np.radians(np.linspace(-60, 60, frames)), {}, np.random.default_rng(7)
        for beside in (25, 15, 8, 3):
            m = np.radians(beside)
            paths[f"{beside} degrees beside the thumb"] = np.stack((np.sin(m)*np.cos(t), np.sin(t), np.cos(m)*np.cos(t)), axis=1)
        for k in range(60):
            # Any other way, also those that touch the edge of the range and come back.
            one, other = rng.normal(size=(2, 3))+[1.2, 0., 0.]
            one, other = one/np.linalg.norm(one), other-(other @ one)/(one @ one)*one
            paths[f"way {k}"] = one*np.cos(t)[:, None]+other/np.linalg.norm(other)*np.sin(t)[:, None]
        straight = relaxed.T @ along
        for name, seen in paths.items():
            if (seen @ straight).min() < -.6:
                continue                                       # Turned right round there is no shorter way back.
            held = np.stack([Rotation.align_vectors([along], [relaxed @ v])[0].as_matrix() @ relaxed for v in seen])
            found = solver.Solver.spared(body, side, natural, held, np.tile(along, (frames, 1)))
            flex, aside = solver.bent(side, found, np.tile(along, (frames, 1)), straight)
            with self.subTest(name):
                self.assertLess(step(found), 1.6*step(held))
                self.assertTrue(-72 < flex.min() and flex.max() < 85 and -50 < aside.min() and aside.max() < 40, (flex, aside))
        # The hand by itself is bent both ways at once, so far that a person can only just do it. That is no leave to go beyond the limits elsewhere.
        for asked in ((80., 25.), (80., -35.), (-70., 25.), (-70., -35.), (95., -20.)):
            spare = .6 if asked[0] > 85 else 0.
            low, high = [min(v, end)-spare for v, end in zip(asked, (-72, -50))], [max(v, end)+spare for v, end in zip(asked, (85, 40))]
            natural = solver.wrist_bend(side, *asked).reshape(3, 3) @ relaxed
            np.testing.assert_allclose([v[0] for v in solver.bent(side, natural[None], along[None], straight)], asked, atol=1.)
            for k in range(24):
                axis = rng.normal(size=3)
                turns = Rotation.from_rotvec(np.radians(np.linspace(0, 100, frames))[:, None]*axis/np.linalg.norm(axis)).as_matrix()
                held = natural @ turns
                if (np.einsum("nji,j->ni", held, along) @ straight).min() < -.6:
                    continue
                found = solver.Solver.spared(body, side, np.tile(natural, (frames, 1, 1)), held, np.tile(along, (frames, 1)))
                flex, aside = solver.bent(side, found, np.tile(along, (frames, 1)), straight)
                with self.subTest(asked=asked, way=k):
                    np.testing.assert_allclose(found[0], natural, atol=1e-6)
                    self.assertLess(step(found), 2.8*step(held))
                    self.assertTrue(low[0] < flex.min() and flex.max() < high[0] and low[1] < aside.min() and aside.max() < high[1], (flex, aside))

    def test_a_wrist_that_the_request_bends_holds_within_the_limits_too(self):
        import motion_around
        import motion_interaction
        for bend, aside, axis, by in ((-60, 0, [0, 1, 0], -90), (75, 0, [0, 1, 0], 90), (80, -35, [0, 1, 0], -90), (80, 25, [1, 0, 0], 90), (-70, 25, [0, 1, 0], 90), (-70, -35, [1, 0, 0], -90)):
            wheel = dict(name="wheel", origin=[.2, 1.15, .42], axis=axis, keys=[dict(frame=20, degrees=0), dict(frame=50, degrees=by)])
            hold = dict(space="wheel", position=[0, 0, 0], wristDegrees=bend, fingers="grip", **(dict(wristSideDegrees=aside) if aside else {}))
            args = dict(frames=70, objects=[wheel], poses=[dict(frame=0), dict(frame=20, leftHand=hold), dict(frame=50, leftHand=dict(hold)), dict(frame=69)],
                        contacts=[dict(joint="left-hand", startFrame=20, endFrame=60, object="wheel")])
            with self.subTest(bend=bend, aside=aside):
                angles = motion_interaction.angles(motion_around.of_request(args, self.author(**args)[2], SK))
                flex, side = angles["wrist", "left"], angles["wristSide", "left"]
                self.assertTrue(-72 < flex.min() and flex.max() < 85, (flex.min(), flex.max()))
                self.assertTrue(-50 < side.min() and side.max() < 40, (side.min(), side.max()))

    def test_a_take_of_the_old_rules_is_checked_by_the_old_rules(self):
        """An arm that swings over directly is solved again when its report is checked, and there the wrist has to be as free as it was."""
        door = dict(name="door", origin=[.2, 0, .9], keys=[dict(frame=10, degrees=0), dict(frame=40, degrees=-75)])
        hand = dict(space="door", position=[0, 1.1, -.45], fingers="grip")
        args = dict(frames=80, objects=[door], poses=[dict(frame=0), dict(frame=10, leftHand=hand), dict(frame=40, pelvis=dict(position=[.1, .97, .14]), leftHand=hand),
                                                      dict(frame=70, leftHand=dict(relax=True))],
                    obstacles=[dict(name="leaf", object="door", boxMin=[.17, .2, .0], boxMax=[.215, 1.9, .9], kind="panel")],
                    contacts=[dict(joint="left-hand", startFrame=10, endFrame=41, object="door")])
        with motion_rules.by(motion_rules.OLD):
            old, data, _ = self.author(**args)
        self.assertNotIn("scoreV2", old["keys"]["interaction"])
        self.assertEqual(motion_keys.verify(data, args, old)["passed"], old["keys"]["passed"])
        self.assertEqual(motion_rules.rule(), motion_rules.NOW)
        # A take that this engine has just made cannot ask for them.
        with self.assertRaisesRegex(ValueError, "rules of an older engine"):
            motion_keys.verify(data, args, old, new=True)
        # The same file by the rules of today: the hand is in the leaf, and that is told.
        now = motion_keys.assess(args, *motion_keys.walked(args, None, 80)[:2], {k: v for k, v in data.items()}, SK, None, {}, [])
        self.assertIn("scoreV2", now["interaction"])
        self.assertEqual(now["interaction"]["score"], old["keys"]["interaction"]["score"])
        self.assertGreaterEqual(len(now["clearance"]), len(old["keys"]["clearance"]))

    def test_a_hand_turns_over_calmly_around_a_pose_without_a_palm(self):
        """Nobody asks for a palm in the pose between. It used to change over halfway between the others, where one of them was still asked for."""
        at, hand = [.28, 1.15, .38], SK.bone_order_names.index("LeftHand")
        for middle, end, most in ((10, 60, 16.), (10, 100, 16.), (20, 100, 9.), (30, 60, 9.)):
            _, _, tracks = self.author(frames=end+1, layers=dict(alive=0), poses=[dict(frame=0, leftHand=dict(position=at, palm=[0, -1, 0])), dict(frame=middle, leftHand=dict(position=at)),
                                                                                  dict(frame=end, leftHand=dict(position=at, palm=[0, 1, 0]))])
            with self.subTest(middle=middle, end=end):
                self.assertLess(rotation_steps(tracks["global_rot_mats"][:, hand:hand+1]).max(), most)

    def test_toes_do_not_snap_when_a_foot_in_a_swing_is_moved_a_little(self):
        """In this clip the shin folds back until the foot is beyond the vertical, and its toes hang. They went back and forth by 82 degrees in a frame."""
        import kimodo
        path = Path(kimodo.__file__).parent/"assets/demo/examples/kimodo-soma-rp/01_single_text_prompt/motion.npz"
        if not path.is_file():
            self.skipTest("Kimodo sample clips are not installed")
        with np.load(path) as clip:
            world, points = clip["global_rot_mats"].astype(float)[:110], clip["posed_joints"].astype(float)[:110]
        parents = compose.skeleton(30).joint_parents.tolist()
        local = np.stack([world[:, j] if p < 0 else world[:, p].swapaxes(-1, -2) @ world[:, j] for j, p in enumerate(parents)], axis=1)
        np.savez(self.home/"inbox/sample.npz", local_rot_mats=local.astype(np.float32), root_positions=points[:, 0].astype(np.float32))
        toes = [SK.bone_order_names.index(side+"ToeBase") for side in ("Left", "Right")]
        turns = {}
        for name, poses in (("as it is", [dict(frame=54, head=dict(yawDegrees=1))]), ("moved", [dict(frame=54, leftFoot=dict(position=[-.117, .135, 2.225], pitchDegrees=71.1, yawDegrees=-17.9))])):
            _, _, tracks = self.author(base=dict(source="inbox/sample.npz"), layers=dict(alive=0), poses=poses)
            turns[name] = [rotation_steps(tracks["global_rot_mats"][:, toe:toe+1]) for toe in toes]
        self.assertLess(turns["moved"][0].max(), max(turns["as it is"][0].max(), 25.)+10.)
        np.testing.assert_allclose(turns["moved"][1], turns["as it is"][1], atol=1e-3)            # Nobody mentions the other foot.

    def test_a_foot_goes_back_to_a_clip_that_spins_round_one_side(self):
        """The clip turns more than half round while an edit fades in or out. The short way changed sides then, and in a sample clip the foot flipped by 156
        degrees in a frame. Followed from the clip and not from the key it would go the long way round."""
        r, p = np.tile(solver.preset("stand")["joints"], (60, 1, 1, 1)), np.tile([0., .95, 0.], (60, 1))
        for way in (1, -1):
            r[:, 0] = solver.body(way*24.*np.arange(60))
            np.savez(self.home/"inbox/spin.npz", local_rot_mats=r.astype(np.float32), root_positions=p.astype(np.float32))
            _, _, tracks = self.author(base=dict(source="inbox/spin.npz"), layers=dict(alive=0), poses=[
                dict(frame=20, rightFoot=dict(position=[-.1, .1, .1], yawDegrees=way*480))])
            foot = SK.bone_order_names.index("RightFoot")
            self.assertLess(rotation_steps(tracks["global_rot_mats"][:, foot:foot+1]).max(), 60., way)          # 78 before, and 24 in the clip
        # A long fade, in which the clip goes on beyond a whole turn.
        _, _, tracks = self.author(base=dict(source="inbox/spin.npz", blendFrames=20), layers=dict(alive=0), poses=[dict(frame=30, rightFoot=dict(position=[-.1, .1, .1], yawDegrees=-720))])
        self.assertLess(rotation_steps(tracks["global_rot_mats"][:, foot:foot+1]).max(), 60.)

    def test_a_foot_changes_over_from_a_body_that_turns_round_one_side(self):
        """A turning kick: the foot is written from the body, and on the floor again after more than half a turn. It flipped by up to 163 degrees in a frame."""
        foot = SK.bone_order_names.index("RightFoot")
        for space, low, turns in (("pelvis", -.6, (200, -250)), ("chest", -1., (200,))):
            for turn in turns:
                a, away = np.radians(turn), dict(space=space, position=[-.12, low, .25], pitchDegrees=20)
                floor = dict(position=[-.1*np.cos(a), 0, .1*np.sin(a)], yawDegrees=turn)
                for name, first, last in (("to the floor", away, floor), ("from the floor", dict(position=[-.1, 0, 0], yawDegrees=0), away)):
                    _, _, tracks = self.author(frames=60, layers=dict(alive=0), poses=[
                        dict(frame=10, pelvis=dict(position=[0, .92, 0], yawDegrees=0), rightFoot=first),
                        dict(frame=40, pelvis=dict(position=[0, .92, 0], yawDegrees=turn), rightFoot=last)])
                    with self.subTest(space=space, turn=turn, way=name):
                        self.assertLess(rotation_steps(tracks["global_rot_mats"][:, foot:foot+1]).max(), 35.)

    def turning_kicks(self, *names):
        foot, up = SK.bone_order_names.index("RightFoot"), lambda turn: dict(position=[0, .92, 0], yawDegrees=turn)  # noqa: E731
        kick = lambda pitch=20: dict(space="pelvis", position=[-.12, -.6, .25], pitchDegrees=pitch)  # noqa: E731
        down = lambda turn, **more: dict(position=[-.1*np.cos(np.radians(turn)), 0, .1*np.sin(np.radians(turn))], yawDegrees=turn, **more)  # noqa: E731
        board = lambda *keys: [dict(name="board", keys=[dict(frame=f, position=[0, 0, 0], degrees=a) for f, a in keys])]  # noqa: E731
        spin, held = 8*np.arange(90.), dict(position=[-.1*np.cos(np.radians(200)), .1, .1*np.sin(np.radians(200))], yawDegrees=200)
        cases = {
            "the body turns after the foot is down": (0, 20, 8, dict(frames=60, poses=[
                dict(frame=0, pelvis=up(0), rightFoot=kick()), dict(frame=20, pelvis=up(0), rightFoot=down(0)), dict(frame=59, pelvis=up(250))])),
            "a clip that turns before the fade": (25, 55, 16, dict(base=dict(source="inbox/spin.npz", blendFrames=30), poses=[dict(frame=25, rightFoot=held)])),
            "a board that sways": (10, 40, 15, dict(frames=60, objects=board((0, 0), (59, 1)), poses=[
                dict(frame=10, pelvis=up(0), rightFoot=kick()), dict(frame=40, pelvis=up(200), rightFoot=down(200, space="board"))])),
            "a board that turns later": (10, 40, 15, dict(frames=60, objects=board((0, 0), (42, 0), (59, 30)), poses=[
                dict(frame=10, pelvis=up(0), rightFoot=kick()), dict(frame=40, pelvis=up(200), rightFoot=down(200, space="board"))])),
            "a turn and a half": (10, 40, 40, dict(frames=60, poses=[dict(frame=10, pelvis=up(0), rightFoot=kick()), dict(frame=40, pelvis=up(540), rightFoot=down(540))])),
            "a turn and a half, up": (10, 40, 40, dict(frames=60, poses=[dict(frame=10, pelvis=up(0), rightFoot=down(0)), dict(frame=40, pelvis=up(540), rightFoot=kick())])),
            "a whole turn from a steep foot": (10, 40, 28, dict(frames=60, poses=[dict(frame=10, pelvis=up(0), rightFoot=kick(45)), dict(frame=40, pelvis=up(360), rightFoot=down(360))]))}
        cases["a board that rocks"] = (10, 40, 22, dict(frames=60, objects=board(*((f, float(20*np.sin(np.pi*(f-10)/5))) for f in range(0, 60, 2))), poses=[
            dict(frame=10, pelvis=up(0), rightFoot=kick()), dict(frame=40, pelvis=up(200), rightFoot=down(200, space="board"))]))
        r, p = np.tile(solver.preset("stand")["joints"], (90, 1, 1, 1)), np.tile([0., .95, 0.], (90, 1))
        r[:, 0] = solver.body(spin)
        np.savez(self.home/"inbox/spin.npz", local_rot_mats=r.astype(np.float32), root_positions=p.astype(np.float32))
        for name in names:
            a, b, most, request = cases[name]
            turned = self.author(layers=dict(alive=0), **request)[2]["global_rot_mats"].astype(float)
            way = [np.degrees(np.unwrap(np.arctan2(turned[:, j, 0, 2], turned[:, j, 2, 2]))) for j in (0, foot)]
            pelvis, own = (row[b]-row[a] for row in way)
            tilt = np.degrees(np.arccos(np.clip(turned[a:b+1, foot, 1, 1], -1, 1)))
            with self.subTest(name):
                self.assertLess(abs(own-pelvis), 10, (own, pelvis))
                self.assertLess(rotation_steps(turned[a:b+1, foot]).max(), most)
                self.assertLess(tilt.max(), max(tilt[0], tilt[-1])+15)

    def test_a_foot_turns_only_while_the_body_does(self):
        """One spun once more in a stretch where nobody turned, because the clip or the body turned before or after it."""
        self.turning_kicks("the body turns after the foot is down", "a clip that turns before the fade")

    def test_a_foot_goes_with_the_body_whatever_it_steps_on(self):
        """It went against the body because the board under it moved by a degree."""
        self.turning_kicks("a board that sways", "a board that turns later", "a board that rocks")

    def test_a_foot_passes_a_key_between_two_turns_calmly(self):
        """Round first and then over the head: the speed of the one went on as a speed of the other, 25 degrees a frame."""
        foot, high = SK.bone_order_names.index("RightFoot"), lambda f, **more: dict(frame=f, support=[], pelvis=dict(position=[0, 1.6, 0], **more))  # noqa: E731
        there = np.radians(250)
        for pitch in (360, -360):
            _, _, tracks = self.author(frames=60, layers=dict(alive=0), poses=[
                dict(high(10, yawDegrees=0, pitchDegrees=0), rightFoot=dict(position=[-.1, .7, 0], yawDegrees=0)),
                dict(high(30, yawDegrees=250, pitchDegrees=0), rightFoot=dict(space="pelvis", position=[-.12, -.7, .1])),
                dict(high(50, yawDegrees=250, pitchDegrees=pitch), rightFoot=dict(position=[-.1*np.cos(there), .7, .1*np.sin(there)], yawDegrees=250))])
            turned = tracks["global_rot_mats"][:, foot].astype(float)
            speed = Rotation.from_matrix(turned[1:] @ turned[:-1].swapaxes(1, 2)).as_rotvec(degrees=True)
            self.assertLess(np.linalg.norm(speed[30]-speed[29]), 12, pitch)

    def test_a_foot_does_not_brake_at_a_key_half_a_turn_on(self):
        """The body turns evenly. With the key two frames later the foot fell from 17 degrees a frame to 9 there: one side of the key was counted in another way."""
        foot, turn, passing = SK.bone_order_names.index("RightFoot"), lambda f: 8*(f-10.), []  # noqa: E731
        end, high = np.radians(turn(50)), lambda f: dict(frame=f, support=[], pelvis=dict(position=[0, 1.6, 0], yawDegrees=turn(f)))  # noqa: E731
        for key in (32, 34):
            _, _, tracks = self.author(frames=60, layers=dict(alive=0), poses=[
                dict(high(10), rightFoot=dict(position=[-.1, .7, 0], yawDegrees=0)), dict(high(key), rightFoot=dict(space="pelvis", position=[-.12, -.7, .1])),
                dict(high(50), rightFoot=dict(position=[-.1*np.cos(end), .7, .1*np.sin(end)], yawDegrees=turn(50)))])
            passing.append(rotation_steps(tracks["global_rot_mats"][:, foot:foot+1].astype(float))[key-1:key+1].mean())
        self.assertLess(abs(passing[0]-passing[1]), 2, passing)

    def test_every_lowered_take_off_can_be_told(self):
        """Two hops from where the body stands free, and a third one that a far foot lowers."""
        near, far = dict(position=[.1, 0, 0]), dict(position=[.1, 0, .4])
        right = lambda z: dict(position=[-.1, 0, z])  # noqa: E731
        poses = [dict(frame=f, leftFoot=near, rightFoot=right(0), pelvis=dict(position=[0, .9, 0])) for f in (0, 10, 20, 30, 40)]
        poses += [dict(frame=48, leftFoot=far, rightFoot=right(0), pelvis=dict(position=[0, .97, 0])), dict(frame=60, leftFoot=far, rightFoot=right(0), pelvis=dict(position=[0, .97, 0]))]
        poses += [dict(frame=74, leftFoot=dict(position=[.1, 0, .3]), rightFoot=right(.3), pelvis=dict(position=[0, .9, .3]))]
        result = self.author(frames=80, layers=dict(alive=0), contacts=[dict(joint="left-foot", startFrame=48, endFrame=60)], poses=poses,
                             ballistic=[dict(startFrame=a, endFrame=a+6) for a in (12, 32, 61)])[0]
        told = [text for text in result["keys"]["warnings"] if "The pelvis was lowered" in text]
        self.assertTrue(told and "At the take-off at frame 61" in told[0], result["keys"]["warnings"])

    def test_a_foot_stays_upright_beyond_a_whole_turn(self):
        """It lay upside down there."""
        self.turning_kicks("a turn and a half", "a turn and a half, up", "a whole turn from a steep foot")

    def test_toes_that_the_clip_has_bent_are_not_bent_again(self):
        toe, foot = (SK.bone_order_names.index(name) for name in ("LeftToeBase", "LeftFoot"))
        up = lambda tracks, joint: np.degrees(np.arcsin(np.clip(-tracks["global_rot_mats"][:, joint, 1, 2], -1, 1)))  # noqa: E731
        step = lambda pitch, frame, high=0.: dict(frame=frame, leftFoot=dict(position=[.12, high, 0], pitchDegrees=pitch))  # noqa: E731
        _, clip, tracks = self.author(frames=90, layers=dict(alive=0), poses=[step(0, 0), step(40, 45), step(0, 89)])
        np.testing.assert_allclose(up(tracks, toe), 0, atol=.5)                                  # Flat on the floor under a heel that rises and sinks.
        np.savez(self.home/"inbox/heel.npz", local_rot_mats=clip["local_rot_mats"], root_positions=clip["root_positions"])
        for pitch in (0, 30, 50):
            _, _, tracks = self.author(base=dict(source="inbox/heel.npz"), layers=dict(alive=0), poses=[step(pitch, 45)])
            with self.subTest(pitch=pitch):
                self.assertAlmostEqual(up(tracks, foot)[45], pitch, delta=1.)
                np.testing.assert_allclose(up(tracks, toe), 0, atol=1.5)
        # A pose that is taken from the clip has the toes of the clip.
        _, _, tracks = self.author(frames=30, layers=dict(alive=0), poses=[dict(frame=f, pose=dict(source="inbox/heel.npz", frame=45)) for f in (0, 29)])
        self.assertAlmostEqual(up(tracks, foot)[15], 40, delta=1.)
        np.testing.assert_allclose(up(tracks, toe), 0, atol=1.5)
        # Toes that hang straight in a swing come down with a foot that is set down flat. They neither curl up nor snap into place.
        _, clip, _ = self.author(frames=90, layers=dict(alive=0), poses=[step(40, 0, .2), step(40, 89, .2)])
        local = clip["local_rot_mats"].copy()
        local[:, toe] = np.eye(3)
        np.savez(self.home/"inbox/swing.npz", local_rot_mats=local, root_positions=clip["root_positions"])
        _, _, tracks = self.author(base=dict(source="inbox/swing.npz"), layers=dict(alive=0), poses=[step(0, 45)])
        self.assertGreater(up(tracks, toe).min(), -1.)
        self.assertLess((up(tracks, toe)-up(tracks, foot)).max(), 1.)
        self.assertLess(rotation_steps(tracks["global_rot_mats"][:, toe:toe+1]).max(), 20.)
        self.assertAlmostEqual(up(tracks, toe)[45], 0, delta=1.)
        # The legs are solved anew when the hips move. A foot that no pose mentions keeps the toes that the clip has under its raised heel.
        height, heel = float(clip["root_positions"][0, 1]), dict(source="inbox/heel.npz")
        lower = lambda frame, **more: dict(frame=frame, pelvis=dict(position=[0, round(height-.03, 3), 0]), **more)  # noqa: E731
        for name, alive, poses in (("hips", 0, [lower(30), lower(60)]), ("hips and the other foot", 0, [lower(f, rightFoot=dict(position=[-.12, 0, .1])) for f in (30, 60)]),
                                   ("breath only", 1, [dict(frame=45, head=dict(yawDegrees=20))]), ("a preset", 0, [dict(frame=45, pose=dict(preset="stand"))])):
            _, _, tracks = self.author(base=heel, layers=dict(alive=alive), poses=poses)
            with self.subTest(name):
                np.testing.assert_allclose(up(tracks, toe), 0, atol=1.5)
        # Toes that hang straight in a pose from a clip never point into the floor when the request, in the same pose or a later one, or a planned walk puts
        # that foot down flat.
        swing = lambda frame=0, part=None, **more: dict(frame=frame, pose=dict(source="inbox/swing.npz", frame=10, **(dict(bodyPart=part) if part else {})), **more)  # noqa: E731
        flat = dict(leftFoot=dict(position=[.12, 0, 0]))
        for name, more, poses in (("later", dict(frames=60), [swing(), step(0, 30), step(0, 59)]), ("later, legs only", dict(frames=60), [swing(part="lower-body"), step(0, 30), step(0, 59)]),
                                  ("in the same pose", dict(frames=60), [swing(**flat), swing(59, **flat)]), ("in the same pose, on a clip", dict(base=heel), [swing(40, **flat), swing(50, **flat)]),
                                  ("between two such poses", dict(base=heel), [swing(20), step(0, 35), swing(50)]), ("soon after", dict(base=heel), [swing(30), step(0, 35), step(0, 60)]),
                                  # The foot swings in the clip and stands on its ball where the request puts it.
                                  ("on its ball", dict(base=dict(source="inbox/swing.npz")), [step(50, 45)]), ("on its ball, from a pose", dict(base=heel), [swing(45, leftFoot=step(50, 45)["leftFoot"])])):
            _, _, tracks = self.author(layers=dict(alive=0), poses=poses, **more)
            with self.subTest(name):
                self.assertGreater(tracks["posed_joints"][:, toe+1, 1].min(), -.005)       # Flat toes under a heel that is up by 50 degrees: -.0036.
                np.testing.assert_allclose(up(tracks, toe)[up(tracks, foot) < 1.], 0, atol=1.5)
        both = ["left-foot@ground", "right-foot@ground"]
        result, _, tracks = self.author(frames=100, layers=dict(alive=0), poses=[
            swing(), dict(frame=20, move="walk", support=both, pelvis=dict(position=[0, .95, .1])), dict(frame=90, support=both, pelvis=dict(position=[0, .95, 1.8]))])
        self.assertGreater(len(result["keys"]["steps"]), 2)
        self.assertLess(up(tracks, toe)[35:].max(), 5.)

    def test_rotations_take_the_short_way_through_half_a_turn(self):
        _, _, tracks = self.author(frames=31, poses=[
            {"frame": 0, "pelvis": {"yawDegrees": 170}, "head": {"yawDegrees": 60}},
            {"frame": 30, "pelvis": {"yawDegrees": -170}, "head": {"yawDegrees": -60}}])
        root = tracks["local_rot_mats"][:, 0]
        self.assertAlmostEqual(rotation_steps(root[:, None]).sum(), 20., delta=.05)
        self.assertLess(root[15, 2, 2], -.99)
        self.assertLess(rotation_steps(tracks["local_rot_mats"]).max(), 12.)
        # A gaze point that passes behind the back cannot spin the neck.
        _, _, tracks = self.author(frames=61, poses=[
            {"frame": 0, "head": {"lookAt": [.4, 1.6, -3]}},
            {"frame": 60, "pelvis": {"yawDegrees": 60}, "head": {"lookAt": [.4, 1.6, -3]}}])
        self.assertLess(rotation_steps(tracks["local_rot_mats"][:, 4:7]).max(), 6.)

    def test_first_pose_is_complete_and_later_gaps_interpolate(self):
        _, _, tracks = self.author(frames=61, poses=[
            {"frame": 0}, {"frame": 30, "head": {"yawDegrees": 20}},
            {"frame": 60, "pelvis": {"position": [.1, .9, .4], "yawDegrees": 60}}])
        p, root = tracks["root_positions"], tracks["global_rot_mats"][:, 0]
        np.testing.assert_allclose(p[0], [0, 1.008, 0], atol=1e-3)
        np.testing.assert_allclose(root[0], np.eye(3), atol=1e-5)
        # Frame 30 says nothing about the pelvis, so it is simply on its way there.
        np.testing.assert_allclose(p[30], [.05, .95, .2], atol=.011)
        self.assertAlmostEqual(np.degrees(np.arctan2(root[30, 0, 2], root[30, 2, 2])), 30., delta=.1)
        self.assertAlmostEqual(np.degrees(np.arctan2(root[60, 0, 2], root[60, 2, 2])), 60., delta=.1)

    def test_eases_shape_the_way_between_two_poses(self):
        def path(ease):
            _, _, tracks = self.author(frames=41, poses=[
                {"frame": 0, "ease": ease, "pelvis": {"position": [0, 1, 0]}},
                {"frame": 40, "pelvis": {"position": [.4, 1, 0]}}])
            return tracks["root_positions"][:, 0]
        hold, linear, fast, slow, smooth = map(path, ("hold", "linear", "accelerate", "decelerate", "smooth"))
        np.testing.assert_allclose(hold[:25], 0., atol=1e-6)
        self.assertGreater(hold[32], .1)
        np.testing.assert_allclose(linear, np.linspace(0, .4, 41), atol=1e-6)
        np.testing.assert_allclose(fast, .4*(np.arange(41)/40)**2, atol=1e-6)
        np.testing.assert_allclose(slow, .4-fast[::-1], atol=1e-6)
        self.assertAlmostEqual(smooth[20], .2, places=5)
        for track in (hold, linear, fast, slow, smooth):
            self.assertAlmostEqual(track[-1], .4, places=5)
            self.assertGreaterEqual(np.diff(track).min(), -1e-6)

    def test_curves_pass_keys_without_stopping_or_overshooting(self):
        heights = {0: 1.008, 15: .7, 30: .55, 45: .55, 60: .98}
        result, _, tracks = self.author(frames=61, poses=[
            {"frame": f, "pelvis": {"position": [f*.002, y, 0]}} for f, y in heights.items()])
        p, lowered = tracks["root_positions"], result["keys"]["pelvisLoweredMetres"]
        for f, y in heights.items():
            self.assertAlmostEqual(p[f, 1], y, delta=lowered+1e-5)
        self.assertGreaterEqual(p[:, 1].min(), .55-1e-5)
        self.assertLess(np.ptp(p[30:46, 1]), 1e-5)
        self.assertGreater(p[16, 0]-p[14, 0], .003)

    def test_a_bigger_character_meets_the_same_scene(self):
        door = dict(name="door", origin=[.9, 0., .5], keys=[dict(frame=0, degrees=0), dict(frame=39, degrees=40)])
        poses = [dict(frame=0, pelvis=dict(position=[.5, 1.06, -.2])),
                 dict(frame=20, pelvis=dict(position=[.4, 1.06, 0.]), leftHand=dict(position=[-.3, 1.2, -.05], space="door"),
                      rightFoot=dict(position=[.3, 0., .1]), head=dict(lookAt=[.5, 1.4, 3.])),
                 dict(frame=39, pelvis=dict(position=[.4, 1.06, 0.]))]
        shelf = dict(name="shelf", boxMin=[-1., 1.5, .4], boxMax=[1., 1.55, .8])
        args = dict(frames=40, poses=poses, objects=[door], characterScale=1.12, obstacles=[shelf],
                    contacts=[dict(joint="left-hand", object="door", startFrame=20, endFrame=40)])
        result, data, tracks = self.author(**args)
        keys = result["keys"]
        self.assertTrue(keys["passed"], keys["warnings"])
        # On the character everything is 1.12 times the master. There the palm is on the real door.
        moving = solver.object_tracks([door], 40)["door"]
        palm = solver.points(tracks, SK, "left-hand")*1.12
        for frame in (20, 30, 39):
            goal = moving[0][frame] @ np.array([-.3, 1.2, -.05])+moving[1][frame]
            self.assertLess(np.linalg.norm(palm[frame]-goal), .012)
        np.testing.assert_allclose(tracks["root_positions"][20]*1.12, [.4, 1.06, 0.], atol=1e-3)
        self.assertAlmostEqual(keys["placement"]["xMetres"], .5, places=3)
        self.assertIn("pelvis 1.06 high at x 0.40", keys["body"][1]["body"])
        self.assertTrue(motion_keys.verify(data, args, result)["passed"])
        same, _, _ = self.author(frames=30, poses=poses[:1], characterScale=1.)
        plain, _, _ = self.author(frames=30, poses=poses[:1])
        self.assertEqual(same["keys"]["body"], plain["keys"]["body"])

    def test_reference_leg_is_the_skeleton_the_masters_use(self):
        from motion_editor_rig import REFERENCE_LEG, autodetect, frame, indices
        rest = np.asarray(SK.neutral_joints.tolist(), float)
        ids = indices(list(NAMES), SK.joint_parents.tolist(), autodetect(list(NAMES)))
        self.assertAlmostEqual(frame(rest, ids)[1], REFERENCE_LEG, places=6)

    def test_obstacles_steps_and_words_come_with_the_result(self):
        both = ["left-foot@ground", "right-foot@ground"]
        walk = [dict(frame=0, name="start", move="walk", support=both, pelvis=dict(position=[0., .985, 0.])),
                dict(frame=75, name="there", support=both, pelvis=dict(position=[0., .985, 1.9]))]
        wall = dict(name="wall", boxMin=[-1., 0., .9], boxMax=[1., 2., 1.1])
        args = dict(frames=90, poses=walk, obstacles=[dict(wall, boxMin=[1., 0., .9], boxMax=[2., 2., 1.1])])
        result, data, tracks = self.author(**args)
        keys = result["keys"]
        self.assertTrue(keys["passed"], keys["warnings"])
        self.assertIn("1.9 m straight ahead", " ".join(result["measured"]))
        self.assertIn("left", " ".join(result["measured"]))
        self.assertIn("right", " ".join(result["measured"]))
        self.assertEqual((keys["clearance"], [row["frame"] for row in keys["body"]]), ([], [0, 75]))
        self.assertIn(f"pelvis {data['root_positions'][75, 1]:.2f} high", keys["body"][1]["body"])
        self.assertGreaterEqual(len(keys["steps"]), 3)
        self.assertEqual([row["name"] for row in keys["poses"]], ["start", "there"])
        self.assertEqual(keys["pins"][0]["frames"], [0, 75])
        feet = [solver.points(tracks, SK, side+"-foot") for side in ("left", "right")]
        self.assertTrue(all(abs(foot[-1, 2]-1.9) < .03 for foot in feet))
        self.assertTrue(np.all(np.minimum(feet[0][:, 1], feet[1][:, 1]) < .05))
        self.assertTrue(motion_keys.verify(data, args, result)["passed"])
        blocked, data, _ = self.author(**dict(args, obstacles=[wall]))
        self.assertFalse(blocked["keys"]["passed"])
        self.assertIn("inside 'wall'", " ".join(blocked["keys"]["warnings"]))
        seen = motion_keys.verify(data, dict(args, obstacles=[wall]), blocked)
        self.assertEqual((seen["passed"], seen["overlaps"] > 0), (False, True))
        forged = copy.deepcopy(blocked)
        forged["keys"].update(clearance=[], passed=True)
        with self.assertRaisesRegex(ValueError, "Clearance does not match"):
            motion_keys.verify(data, dict(args, obstacles=[wall]), forged)

    def test_report_says_where_the_actor_stands(self):
        from motion_editor import start_placement
        row = dict(frame=0, pelvis=dict(position=[.5, 1., -.12]))
        result, _, _ = self.author(frames=30, poses=[row, dict(frame=29, pelvis=dict(position=[0., 1., 0.]))])
        self.assertAlmostEqual(result["keys"]["placement"]["xMetres"], .5, places=3)
        self.assertAlmostEqual(result["keys"]["placement"]["zMetres"], -.12, places=3)
        master = self.home / "jobs" / f"{self.count:032x}" / "motion.npz"
        self.assertEqual(start_placement(master), result["keys"]["placement"])
        # Unreal drops the offset and Blender keeps it, so one sentence cannot serve both.
        self.assertIn("Blender and plain Godot imports already contain", result["keys"]["placement"]["note"])
        centred, _, _ = self.author(frames=30, poses=[dict(frame=0, pelvis=dict(position=[0., 1., 0.]))])
        self.assertNotIn("placement", centred["keys"])
        self.assertIsNone(start_placement(self.home / "missing.npz"))

    def test_flight_follows_gravity(self):
        result, data, tracks = self.author(
            frames=60, ballistic=[dict(startFrame=20, endFrame=33)],
            poses=[{"frame": 0}, {"frame": 14, "pose": {"preset": "crouch"}},
                   {"frame": 20, "pelvis": {"position": [0, 1.0, .1]}},
                   {"frame": 33, "pose": {"preset": "stand"}, "pelvis": {"position": [0, 1.0, .6]}},
                   {"frame": 42, "pelvis": {"position": [0, .78, .62]}},
                   {"frame": 59, "pelvis": {"position": [0, 1.0, .62]}}])
        # The mass of the body falls, and the hips give way to what the legs and arms do meanwhile.
        p = solver.motion_flight.mass(tracks["posed_joints"])
        np.testing.assert_allclose(np.diff(p[20:34, 1], n=2)*900, -9.81, atol=.02)
        np.testing.assert_allclose(np.diff(p[20:34, [0, 2]], n=2, axis=0)*900, 0., atol=.02)
        flight = result["keys"]["ballistic"][0]
        self.assertAlmostEqual(flight["riseMetres"], 9.81*(13/30)**2/8, delta=.01)
        feet = np.minimum(*(solver.points(tracks, SK, side+"-foot")[:, 1] for side in LEG))
        self.assertGreater(feet[26], .15)
        self.assertFalse(data["foot_contacts"][23:31].any())
        self.assertGreater(p[19, 1]-p[18, 1], .02)
        long = self.author(frames=50, poses=[{"frame": 0}], ballistic=[dict(startFrame=5, endFrame=45)])[0]
        self.assertIn("rises", " ".join(long["keys"]["warnings"]))

    def spring(self, size=1., floor=0., turn=0., **change):
        """A jump with everything a person does in it. `change` replaces or drops (None) a pose by its name."""
        both = ["left-foot@ground", "right-foot@ground"]
        way = Rotation.from_euler("y", turn, degrees=True)

        def put(x, y, z):
            return [float(v) for v in way.apply([x*size, y*size, z*size])+[0., floor, 0.]]

        def row(frame, y, z, pitch, lean, hand, feet=None, support=both):
            out = dict(frame=frame, support=support, pelvis=dict(position=put(0., y, z), yawDegrees=turn, pitchDegrees=pitch),
                       spine=dict(leanDegrees=lean))
            for side, x in (("left", 1), ("right", -1)):
                out[side+"Hand"] = dict(space="pelvis", position=[.24*x*size, hand[0]*size, hand[1]*size]) if hand else dict(relax=True)
                if feet:
                    out[side+"Foot"] = dict(position=put(.1*x, feet[0], feet[1]), yawDegrees=turn, pitchDegrees=feet[2])
            return out
        poses = dict(stand=row(0, 1., 0., 0, 0, None, (0., 0., 0)), crouch=row(13, .7, -.06, 30, 22, (0., -.27), (0., 0., 0)),
                     off=row(20, 1.06, .15, 4, 3, (.5, .6), (.005, .06, 40)),
                     land=row(32, .95, .8, 12, 14, (.3, .68), (0., .9, 0)), sink=row(38, .74, .88, 26, 24, (-.12, .45), (0., .9, 0)),
                     end=row(58, 1., .93, 0, 0, None, (0., .9, 0)))
        poses = {k: change.get(k, v) for k, v in poses.items()}
        return dict(frames=60, ballistic=[dict(startFrame=20, endFrame=32)], poses=[p for p in poses.values() if p],
                    **({"characterScale": size} if size != 1 else {}), **({"groundMetres": floor} if floor else {}))

    def stiff(self, args):
        result, data, _ = self.author(**copy.deepcopy(args))
        notes = [text for text in result["keys"]["warnings"] if text.startswith("The jump")]
        self.assertEqual(result["keys"]["passed"], motion_keys.verify(data, args, json.loads(json.dumps(result)))["passed"])
        return result["keys"]["passed"], " ".join(notes)

    def test_a_jump_made_of_pelvis_heights_is_called_stiff(self):
        feet = ["left-foot@ground", "right-foot@ground"]
        at = lambda frame, y, z=0., **more: dict(frame=frame, pelvis=dict(position=[0, y, z], yawDegrees=0), support=feet, **more)  # noqa: E731
        bare = dict(frames=110, ballistic=[dict(startFrame=10, endFrame=22)], poses=[
            at(0, 1.), at(10, .85), at(22, .85, .8), at(34, 1., .8, move="walk"), at(94, 1., 2.8)])
        passed, note = self.stiff(bare)
        self.assertTrue(passed)
        for words in ("from frame 10 to 22", "torso stays upright", "arms do not swing", "knees are still bent by 7",
                      "feet are flat", "does not sink after the landing", "a crouch at frame 3", "jump-vertical-land"):
            self.assertIn(words, note)
        self.assertLess(len(note), 800)
        # Who writes what the note asks for hears nothing more.
        hands = lambda y, z: {side+"Hand": dict(space="pelvis", position=[x, y, z]) for side, x in (("left", .24), ("right", -.24))}  # noqa: E731
        low = dict(pitchDegrees=30, yawDegrees=0)
        toes = {side+"Foot": dict(position=[x, 0, .06], pitchDegrees=40) for side, x in (("left", .1), ("right", -.1))}
        poses = [at(0, 1.), dict(at(3, .7), pelvis=dict(low, position=[0, .7, 0]), spine=dict(leanDegrees=20), **hands(0, -.27)),
                 dict(at(10, 1.05), spine=dict(leanDegrees=0), **hands(.5, .5), **toes), at(22, .85, .8),
                 dict(at(28, .73, .8), spine=dict(leanDegrees=20)), at(40, 1., .8, move="walk"), at(100, 1., 2.8)]
        self.assertEqual(self.stiff(dict(bare, poses=poses)), (True, ""))

    def test_each_missing_part_of_a_jump_is_named_alone(self):
        whole = {p["frame"]: p for p in self.spring()["poses"]}
        free = {"leftHand": dict(relax=True), "rightHand": dict(relax=True)}
        still = {k: dict(whole[f], **free) for k, f in (("crouch", 13), ("off", 20), ("land", 32), ("sink", 38))}
        knees = dict(whole[20], pelvis=dict(whole[20]["pelvis"], position=[0, .85, .05]))
        upright = dict(whole[13], pelvis=dict(position=[0, .7, 0.], pitchDegrees=0), spine=dict(leanDegrees=0))
        behind = dict(upright, pelvis=dict(position=[0, .7, -.25], pitchDegrees=0))
        for words, change in (("", {}), ("arms do not swing", still), ("knees are still bent", dict(off=knees)),
                              ("torso stays upright", dict(crouch=upright)), ("m behind the ankles", dict(crouch=behind)),
                              ("does not sink", dict(sink=None)), ("nothing bends before it", dict(crouch=None))):
            with self.subTest(words):
                note = self.stiff(self.spring(**change))[1]
                self.assertEqual(note.partition(" looks stiff: ")[2].partition(". Write")[0].count(","), 0, note)
                self.assertIn(words, note)
                self.assertEqual(bool(words), bool(note))

    def test_a_good_jump_is_good_in_any_size_place_and_direction(self):
        for args in (dict(size=.5), dict(size=1.4), dict(floor=-2.), dict(floor=3.), dict(turn=135.)):
            with self.subTest(args):
                self.assertEqual(self.stiff(self.spring(**args))[1], "")
                bad = self.spring(**args, sink=None)
                bad["poses"] = [{k: v for k, v in p.items() if "Hand" not in k} for p in bad["poses"]]
                note = self.stiff(bad)[1]
                self.assertIn("arms do not swing, the body does not sink", note)
                self.assertIn(f"pelvis {.73*args.get('size', 1.):.2f} m", note)

    def test_flights_that_are_no_jump_off_both_feet_are_left_alone(self):
        one, two = ["right-foot@ground"], ["left-foot@ground", "right-foot@ground"]
        at = lambda frame, y, z=0., support=two, **more: dict(frame=frame, pelvis=dict(position=[0, y, z]), support=support, **more)  # noqa: E731
        bare = lambda *poses, a=12, b=24, **more: dict(frames=60, ballistic=[dict(startFrame=a, endFrame=b)], poses=list(poses), **more)  # noqa: E731
        self.assertTrue(self.stiff(bare(at(0, 1.), at(12, .85), at(24, .85, .5)))[1])
        hang = {side+"Hand": dict(position=[x, 1.9, .2]) for side, x in (("left", .25), ("right", -.25))}
        for name, args in dict(
                leap=bare(at(0, .95), at(12, .9, 1., one), at(24, .9, 2., ["left-foot@far"])),
                run=bare(at(0, .95, move="run"), at(12, .9, 1.3), at(24, .9, 2.6)),
                fast=bare(at(0, .95), at(12, .9, 1.3), at(24, .9, 2.6)),
                hop=bare(at(0, 1.), at(12, .95), at(19, .95, .1), b=19),
                skipping=dict(frames=80, poses=[at(0, 1.), at(70, 1.)],
                              ballistic=[dict(startFrame=f, endFrame=f+10) for f in (10, 26, 42)]),
                drop=dict(frames=60, ballistic=[dict(startFrame=12, endFrame=30)], poses=[
                    dict(at(0, 2.6, support=["left-foot@roof", "right-foot@roof"]), **{s+"Foot": dict(position=[x, 1.6, 0]) for s, x in (("left", .1), ("right", -.1))}),
                    dict(at(12, 2.55, .1, ["left-foot@roof", "right-foot@roof"]), **{s+"Foot": dict(position=[x, 1.6, 0]) for s, x in (("left", .1), ("right", -.1))}),
                    dict(at(30, .95, .6), **{s+"Foot": dict(position=[x, 0, .6]) for s, x in (("left", .1), ("right", -.1))})]),
                fall=bare(at(0, 1.), at(12, .85, move="fall"), at(24, .85, .5)),
                thrown=bare(at(0, 1.), at(12, .9), at(24, .9, -1.2)),
                on_the_back=bare(at(0, 1.), at(12, .9), dict(at(24, .3, -.4, ["pelvis@ground"]), pelvis=dict(position=[0, .3, -.4], pitchDegrees=-80))),
                bar=bare(at(0, 1.), dict(at(12, .95), **hang), at(24, .95, .2), contacts=[
                    dict(joint="left-hand", startFrame=12, endFrame=20)]),
                vault=bare(at(0, 1.), at(12, .85, support=[*two, "left-hand@wall"]), at(24, .85, .5))).items():
            with self.subTest(name):
                self.assertEqual(self.stiff(args)[1], "")

    def test_hands_that_hold_something_need_not_swing(self):
        args = self.spring()
        for row in args["poses"]:
            for side, x in (("left", .12), ("right", -.12)):
                row[side+"Hand"] = dict(space="chest", position=[x, .05, .35])
        self.assertIn("arms do not swing", self.stiff(args)[1])
        for side in ("left", "right"):
            args["poses"][0][side+"Hand"]["fingers"] = "grip"
        self.assertEqual(self.stiff(args)[1], "")

    def test_a_flight_before_the_first_pose_is_read_too(self):
        at = lambda frame: dict(frame=frame, pelvis=dict(position=[0, 1., 0]), support=["left-foot@ground", "right-foot@ground"])  # noqa: E731
        for first in (12, 24):
            self.stiff(dict(frames=60, ballistic=[dict(startFrame=10, endFrame=22)], poses=[at(first), at(40)]))

    def test_an_edited_clip_answers_for_itself(self):
        base, _, _ = self.still()
        at = lambda frame, y: dict(frame=frame, pelvis=dict(position=[0, y, 0]))  # noqa: E731
        self.assertEqual(self.stiff(dict(base=base, ballistic=[dict(startFrame=20, endFrame=32)], poses=[at(20, .85), at(32, .85)]))[1], "")

    def still(self, height=.998, frames=60):
        """A base that stands still, so every difference belongs to the edit."""
        r = np.tile(solver.preset("stand")["joints"], (frames, 1, 1, 1)).astype(np.float32)
        p = np.tile([0., height, 0.], (frames, 1)).astype(np.float32)
        np.savez(self.home / "inbox/still.npz", local_rot_mats=r, root_positions=p)
        return dict(source="inbox/still.npz"), r, p

    def heading(self, tracks):
        ahead = tracks["global_rot_mats"][:, 0, :, 2]
        return np.degrees(np.unwrap(np.arctan2(ahead[:, 0], ahead[:, 2])))

    def test_a_foot_key_in_flight_is_met_exactly(self):
        jump = dict(frames=40, ballistic=[dict(startFrame=10, endFrame=22)])
        for frame in (11, 16, 21):
            result, _, tracks = self.author(**jump, poses=[
                {"frame": 0}, {"frame": 10}, {"frame": frame, "rightFoot": {"position": [-.1, .6, .4]}},
                {"frame": 22, "pose": {"preset": "stand"}}])
            self.assertTrue(result["keys"]["passed"], result["keys"])
            self.assertLess(result["keys"]["targets"][0]["errorMetres"], .002)
        # The other foot has no key in the air. It leaves with the body and stands again at the landing.
        free = solver.points(tracks, SK, "left-foot")
        self.assertGreater(free[16, 1], .15)                  # The hips sink a little, because the other leg is up and the mass keeps its curve.
        np.testing.assert_allclose(free[[10, 22], 1], 0., atol=.005)
        tuck = self.author(**jump, poses=[
            {"frame": 0}, {"frame": 16, "leftFoot": {"position": [.1, -.5, .2], "space": "pelvis"}},
            {"frame": 22, "pose": {"preset": "stand"}}])[0]["keys"]
        self.assertTrue(tuck["passed"], tuck)
        # Nothing but a real contact window gets the blame for a miss.
        held = dict(frames=40, poses=[{"frame": 0}, {"frame": 10, "leftHand": {"position": [.2, 1.2, .4]}},
                                      {"frame": 25, "leftHand": {"position": [.3, 1.0, .4]}}])
        self.assertTrue(self.author(**held)[0]["keys"]["passed"])
        pinned = self.author(**held, contacts=[dict(joint="left-hand", startFrame=10, endFrame=30)])[0]["keys"]
        self.assertIn("Its contact window holds it somewhere else", " ".join(pinned["warnings"]))

    def test_elbows_keep_their_side_and_a_snap_is_reported(self):
        result, _, tracks = self.author(
            frames=41, contacts=[dict(joint="right-hand", startFrame=0, endFrame=41)],
            poses=[{"frame": 0, "rightHand": {"position": [-.05, 1.5, .45]}}, {"frame": 40, "spine": {"leanDegrees": 50}}])
        self.assertTrue(result["keys"]["passed"])
        self.assertLess(rotation_steps(tracks["local_rot_mats"]).max(), 8.)
        # Random requests: an arm may only whirl where the keys ask for it, and then the report says so.
        rng, body = np.random.default_rng(7), solver.BODY
        for _ in range(16):
            frames = [0, *sorted(rng.choice(np.arange(3, 60), 3, replace=False).tolist())]
            poses = [{"frame": f, "pelvis": {"position": [0, rng.uniform(.8, 1.), .25*i], "yawDegrees": rng.uniform(-60, 60)},
                      "spine": {"leanDegrees": rng.uniform(-10, 45), "twistDegrees": rng.uniform(-30, 30)},
                      "leftHand": {"position": [*rng.uniform([0, .9], [.4, 1.5]), .25*i+rng.uniform(.2, .5)]},
                      "rightHand": {"position": [*rng.uniform([-.4, .9], [0, 1.5]), .25*i+rng.uniform(.2, .5)]}}
                     for i, f in enumerate(frames)]
            result, _, tracks = self.author(frames=62, poses=poses)
            step = rotation_steps(tracks["local_rot_mats"][:, body]).max(axis=1)
            peak, keys = int(step.argmax()), result["keys"]
            if step[peak] > solver.SNAP:
                self.assertRegex(" ".join(keys["warnings"]), rf"turns \d+ degrees from frame {peak} to {peak+1}")
                self.assertTrue({peak, peak+1} <= set(keys["reviewFrames"]))
                after = next(f for f in (*frames, 61) if f > peak)
                self.assertLess(after-max(f for f in frames if f <= peak), 8, (frames, peak, step[peak]))
        fast = self.author(frames=20, poses=[
            {"frame": 0, "leftHand": {"position": [.1, 1.5, .4]}}, {"frame": 1, "leftHand": {"position": [.3, .7, .1]}}])[0]
        self.assertRegex(" ".join(fast["keys"]["warnings"]), r"Left\w+ turns \d+ degrees from frame 0 to 1")
        self.assertTrue({0, 1} <= set(fast["keys"]["reviewFrames"]))

    def test_headings_turn_as_written(self):
        for first, last, end in ((0, 270, 270), (0, -270, -270), (0, 360, 360), (0, 720, 720), (0, 181, 181),
                                 (350, 10, 370), (-179, 179, -181), (90, -170, -170), (10, 350, -10)):
            tracks = self.author(frames=61, poses=[{"frame": 0, "pelvis": {"yawDegrees": first}},
                                                   {"frame": 60, "pelvis": {"yawDegrees": last}}])[2]
            yaw = self.heading(tracks)
            self.assertAlmostEqual(yaw[-1]-yaw[0], end-first, delta=.1, msg=f"{first} to {last}")
        tracks = self.author(frames=91, poses=[{"frame": 30*i, "pelvis": {"yawDegrees": 180*i}} for i in range(4)])[2]
        np.testing.assert_allclose(np.diff(self.heading(tracks)[::30]), 180., atol=.1)
        # A full turn on a base ends as the base, without unwinding.
        base, r, p = self.still()
        _, data, tracks = self.author(base=base, poses=[{"frame": 10, "pelvis": {"yawDegrees": 0}},
                                                        {"frame": 40, "pelvis": {"yawDegrees": 360}}])
        yaw = self.heading(tracks)
        self.assertAlmostEqual(yaw[-1]-yaw[0], 360., delta=.1)
        np.testing.assert_allclose(yaw[40:], 360., atol=.1)
        np.testing.assert_array_equal(data["local_rot_mats"][50:], r[50:])

    def tumble(self, name, *degrees, **first):
        """The pelvis goes through these angles, ten frames each, high above the floor."""
        return self.author(poses=[{"frame": 10*i, "support": [], "pelvis": dict(first, position=[0, 1.5, 0], **{name+"Degrees": v})}
                                  for i, v in enumerate(degrees)])

    def test_rolls_go_over_the_head_as_written(self):
        for name, axis in (("pitch", 0), ("roll", 2)):
            for degrees in ((0, 95, 270, 360), (0, 90, 180, 308, 2), (0, -95, -270, -360), (0, 360, 720)):
                result, _, tracks = self.tumble(name, *degrees)
                turned = tracks["global_rot_mats"][:, 0]
                steps = Rotation.from_matrix(turned[:-1].swapaxes(-1, -2) @ turned[1:]).as_rotvec(degrees=True)
                total = {2: 362, 360: 360, 720: 720, -360: -360}[degrees[-1]]*(1 if name == "pitch" else -1)
                self.assertAlmostEqual(steps[:, axis].sum(), total, delta=.1, msg=f"{name} {degrees}")
                self.assertLess(np.abs(np.delete(steps, axis, axis=1)).max(), .01)
        # Written backwards it goes back, as before. That is said, because hardly anybody means it.
        result, _, tracks = self.tumble("pitch", 95, -90)
        self.assertGreater(tracks["global_rot_mats"][5, 0, 1, 1], .99)
        self.assertRegex(" ".join(result["keys"]["warnings"]), r"pitchDegrees goes from 95 back to -90 through upright between frames 0 and 10.*Write 270")
        for degrees in ((95, 270), (0, 200), (200, 20), (90, -80), (0, 360), (350, 10)):
            self.assertNotIn("through upright", " ".join(self.tumble("pitch", *degrees)[0]["keys"]["warnings"]), degrees)
        # Lying across the way and turning about the long axis is a log roll.
        _, _, tracks = self.tumble("pitch", 90, 270, 450, rollDegrees=90, yawDegrees=-90)
        np.testing.assert_allclose(tracks["global_rot_mats"][:, 0, :, 1], np.tile([0., 0., 1.], (21, 1)), atol=1e-5)
        np.testing.assert_allclose(tracks["global_rot_mats"][10, 0, :, 2], [0., 1., 0.], atol=1e-5)

    def test_a_stand_after_a_roll_stays_up(self):
        for last in ({"pose": {"preset": "stand"}}, {"pelvis": {"position": [0, 1., 0], "pitchDegrees": 360}}):
            _, _, tracks = self.author(frames=60, poses=[
                {"frame": 0}, {"frame": 15, "support": [], "pelvis": {"position": [0, .6, .5], "pitchDegrees": 150}},
                {"frame": 30, "support": [], "pelvis": {"position": [0, .4, 1.], "pitchDegrees": 290}}, {"frame": 45, **last}])
            height = tracks["global_rot_mats"][:, 0, 1, 1]
            self.assertGreater(height[45:].min(), .99)
            self.assertTrue((np.diff(height[30:45]) > -1e-6).all())
            # The neck does not stay bent by half of the 360 degrees.
            self.assertLess(np.degrees(np.arccos(tracks["global_rot_mats"][50, 6, 1, 1])), 25.)

    def test_a_foot_in_the_space_of_the_body_turns_with_it(self):
        def shape(pitch=0., roll=0., yaw=0., **foot):
            keys = {side+"Foot": dict(dict(space="pelvis", position=[x, -.5, .3], pitchDegrees=10), **foot) for side, x in (("left", .1), ("right", -.1))}
            result, _, tracks = self.author(poses=[{"frame": f, "support": [], "pelvis": dict(
                position=[0, 1.5, 0], pitchDegrees=pitch, rollDegrees=roll, yawDegrees=yaw), **keys} for f in (0, 4)])
            self.assertTrue(result["keys"]["passed"], result["keys"])
            self.assertLess(max(row["errorMetres"] for row in result["keys"]["targets"]), 1e-4)
            ids = [j for side in LEG for j in (*LEG[side], solver.SIDES[side]["toe"])]
            return tracks["local_rot_mats"][2, ids]
        still = shape()
        for turn in (dict(pitch=90), dict(pitch=180), dict(pitch=270, yaw=70), dict(pitch=-90), dict(roll=90), dict(roll=180),
                     dict(pitch=130, roll=20, yaw=-100), dict(pitch=360), dict(pitch=200, yaw=195)):
            np.testing.assert_allclose(shape(**turn), still, atol=2e-5, err_msg=str(turn))
        # A body that only leans leaves the foot as it is in the world.
        for pitch in (0, 8, 30):
            foot = self.author(poses=[{"frame": f, "support": [], "pelvis": dict(position=[0, 1.5, 0], pitchDegrees=pitch),
                                       "leftFoot": dict(space="pelvis", position=[.1, -.5, .3], pitchDegrees=20)} for f in (0, 4)])[2]
            np.testing.assert_allclose(foot["global_rot_mats"][2, LEG["left"][2]], solver.body(5., 20.), atol=1e-5)

    def test_a_foot_in_the_space_of_the_body_goes_down_with_it(self):
        """The engine lowers a body whose standing foot is too far away. A foot that is written from the body stayed behind by up to 8 cm."""
        standing = [dict(joint="left-foot", startFrame=0, endFrame=40)]
        poses = lambda **right: [dict(frame=f, leftFoot=dict(position=[.1, 0, .4]), rightFoot=dict(right)) for f in (0, 20, 39)]  # noqa: E731
        keys = self.author(frames=40, contacts=standing, poses=poses(space="pelvis", position=[-.12, -.55, .2]))[0]["keys"]
        self.assertGreater(keys["pelvisLoweredMetres"], .05)
        self.assertTrue(keys["passed"], keys)
        self.assertLess(max(row["errorMetres"] for row in keys["targets"] if row["joint"] == "right-foot"), .005)
        # Hanging in the air it asks for nothing: a leg that would be too long does not pull the body down by itself.
        hangs = self.author(frames=40, contacts=standing, poses=[dict(row, leftFoot=dict(position=[.1, 0, .05])) for row in poses(space="pelvis", position=[-.12, -.95, .1])])
        self.assertLess(hangs[0]["keys"]["pelvisLoweredMetres"], .005)
        # Between a key from the body and one on the floor it changes over without a jump.
        half = self.author(frames=40, contacts=standing, poses=[*poses(space="pelvis", position=[-.12, -.55, .2])[:1], *poses(position=[-.1, 0, 0])[1:]])
        self.assertLess(max(row["errorMetres"] for row in half[0]["keys"]["targets"]), .02)

    def test_a_foot_of_the_body_goes_over_to_steps_and_to_a_contact_calmly(self):
        """The standing leg lowers the body meanwhile. The foot that is written from the body goes with it, and then stands by itself."""
        there, foot = dict(position=[.1, 0, .4]), NAMES.index("RightFoot")
        stand = dict(joint="left-foot", startFrame=0, endFrame=21)
        for hangs in (dict(space="pelvis", position=[-.12, -.75, .05]), dict(space="chest", position=[-.12, -1.15, .05])):
            begun = [dict(frame=0, leftFoot=there, rightFoot=hangs), dict(frame=20, leftFoot=there, rightFoot=hangs)]
            for name, contacts, poses in (("steps", [stand], [begun[0], dict(begun[1], move="walk"), dict(frame=59, pelvis=dict(position=[0, .95, 1.5]))]),
                                          ("a contact", [stand, dict(joint="right-foot", startFrame=30, endFrame=60)], [*begun, dict(frame=30, rightFoot=dict(position=[-.1, 0, 0])), dict(frame=59)])):
                _, _, tracks = self.author(frames=60, contacts=contacts, poses=poses)
                way = np.linalg.norm(np.diff(tracks["posed_joints"][:, foot], axis=0), axis=1)
                with self.subTest(space=hangs["space"], then=name):
                    self.assertLess(way[:32].max(), .05)
                    self.assertLess(np.abs(np.diff(way[:32])).max(), .025)

    def test_a_lowered_body_takes_off_from_where_it_is(self):
        """A standing foot that is too far away lowers the body. At the take-off it sprang back up within one frame, by 10 cm, and took both feet along."""
        there, ahead = dict(position=[.1, 0, .4]), dict(position=[0, .95, .5])
        for right in (dict(space="pelvis", position=[-.12, -.75, .05]), dict(position=[-.1, 0, 0])):
            result, _, tracks = self.author(frames=60, contacts=[dict(joint="left-foot", startFrame=0, endFrame=21)], ballistic=[dict(startFrame=22, endFrame=34)], poses=[
                dict(frame=0, leftFoot=there, rightFoot=right), dict(frame=20, leftFoot=there, rightFoot=right), dict(frame=28, pelvis=dict(position=[0, 1.2, .3])),
                dict(frame=40, pelvis=ahead, leftFoot=dict(position=[.1, 0, .5]), rightFoot=dict(position=[-.1, 0, .5]))])
            self.assertTrue(any("At the take-off at frame 22 it is still 0.08 m lower, so hands reach less high in that flight" in text for text in result["keys"]["warnings"]), result["keys"]["warnings"])
            high = tracks["posed_joints"][:, 0, 1]
            step = np.diff(high)
            self.assertLess(high[21], 1.09)                                      # It is lowered, or this measures nothing.
            self.assertLess(step.max(), .07, right)
            # In the air gravity alone changes the speed of the mass. The hips move about it a little.
            self.assertLess(np.abs(np.diff(step[23:32])+9.81/900).max(), .004, right)
            for foot in ("LeftFoot", "RightFoot"):                                # 10 cm in frame 21. The landing is as fast as it was.
                self.assertLess(np.linalg.norm(np.diff(tracks["posed_joints"][:30, NAMES.index(foot)], axis=0), axis=1).max(), .07, (right, foot))

    def test_a_palm_in_the_space_of_the_body_turns_with_it(self):
        for turn in (dict(pitchDegrees=180), dict(rollDegrees=180), dict(pitchDegrees=90, yawDegrees=40)):
            keys = self.author(poses=[{"frame": f, "support": [], "pelvis": dict(turn, position=[0, 1.5, 0]),
                                       "leftHand": dict(space="pelvis", position=[.3, .1, .3], palm="inward")} for f in (0, 4)])[0]["keys"]
            self.assertLess(max(row["palmDegrees"] for row in keys["targets"]), 45., turn)
        # A hand on the floor still faces the floor under a body that stands on its head.
        keys = self.author(poses=[{"frame": f, "support": [], "pelvis": dict(position=[0, 1., 0], pitchDegrees=180),
                                   "leftHand": dict(position=[.2, .02, -.1], palm="down")} for f in (0, 4)])[0]["keys"]
        self.assertLess(max(row["palmDegrees"] for row in keys["targets"]), 75.)

    def test_limbs_inside_the_body_are_named_and_touching_ones_are_not(self):
        hand = lambda x, y, z, space="pelvis", **more: dict(more, space=space, position=[x, y, z])  # noqa: E731
        foot = lambda x, z, yaw=0: dict(position=[x, 0, z], yawDegrees=yaw)  # noqa: E731
        both = lambda x, y, z, space="pelvis", **more: dict(  # noqa: E731
            leftHand=hand(x, y, z, space, **more), rightHand=hand(-x, y, z, space, **more))
        seat = dict(pelvis=dict(position=[0, .55, 0], pitchDegrees=-5), leftFoot=foot(.12, .42), rightFoot=foot(-.12, .42))

        def told(pose, **more):
            keys = self.author(poses=[dict(pose, frame=0, support=[]), dict(pose, frame=5, support=[])], **more)[0]["keys"]
            return [text for text in keys["warnings"] if " inside the " in text], keys
        for name, pose in {
                "hanging": {}, "relaxed": dict(pose=dict(preset="relaxed")), "crouch": dict(pose=dict(preset="crouch")),
                "hips": both(.15, .10, -.02, palm="backward"), "fists at the waist": both(.16, .14, .06, fingers="grip"),
                "belt": both(.07, .03, .14, palm="backward"), "behind the back": both(.04, 0, -.15, palm="backward"),
                "pockets": both(.16, -.08, .06, palm="inward"), "head": both(.07, .52, .03, "chest", palm="down"),
                "folded": dict(leftHand=hand(-.17, .03, .13, "chest", palm="backward"), rightHand=hand(.17, .06, .15, "chest", palm="backward")),
                "legs crossed": dict(leftFoot=foot(-.06, .12), rightFoot=foot(.04, -.04)),
                "legs crossed closely": dict(leftFoot=foot(-.06, .06, 10), rightFoot=foot(.05, -.07, -5)),
                "seated": seat, "hands on knees": dict(seat, **both(.12, .09, .42)), "ankles crossed": dict(seat, leftFoot=foot(-.03, .5), rightFoot=foot(.03, .42)),
                "one leg over": dict(seat, leftFoot=foot(.1, .42), rightFoot=dict(position=[.16, .22, .52], yawDegrees=10, pitchDegrees=-5)),
                "knees hugged": dict(pelvis=dict(position=[0, .13, 0], pitchDegrees=-10), spine=dict(leanDegrees=35), leftFoot=foot(.08, .34),
                                     rightFoot=foot(-.08, .34), leftHand=dict(position=[0, .34, .46]), rightHand=dict(position=[0, .32, .44])),
                "tucked": dict(spine=dict(leanDegrees=40), leftFoot=hand(.09, -.28, .4), rightFoot=hand(-.09, -.28, .4), **both(.17, -.12, .46))}.items():
            with self.subTest(name):
                self.assertEqual(told(pose)[0], [])
        inside = dict(pelvis=dict(position=[0, .9, 0]), leftFoot=dict(position=[.15, .75, .35], swivelDegrees=20), leftHand=dict(position=[.15, .75, .3]))
        free = told(dict(inside, leftHand=dict(position=[.35, 1., .3])))[1]
        texts, keys = told(inside)
        self.assertEqual(len(texts), 1)
        self.assertRegex(texts[0], r"The left (upper arm|forearm) is 0\.0\d m inside the left thigh at frame \d \(frames 0 to 5\)")
        self.assertEqual((keys["passed"], free["passed"]), (True, True))
        self.assertRegex(told(dict(leftFoot=foot(-.08, 0), rightFoot=foot(.08, 0)))[0][0], "left (thigh|shin) is .* inside the right (thigh|shin)")
        self.assertRegex(told(dict(seat, leftHand=dict(position=[.1, .42, .25])))[0][0], "left forearm is .* inside the left thigh")
        # Sizes are told in the metres of the character.
        big = {k: dict(v, position=[1.5*x for x in v["position"]]) for k, v in inside.items()}
        self.assertAlmostEqual(float(told(big, characterScale=1.5)[0][0].split(" is ")[1][:4]), 1.5*float(texts[0].split(" is ")[1][:4]), delta=.011)

    def test_an_edit_does_not_answer_for_limbs_inside_each_other_in_its_base(self):
        poses = [dict(frame=f, support=[], leftFoot=dict(position=[-.08, 0, 0]), rightFoot=dict(position=[.08, 0, 0])) for f in (0, 59)]
        result, data, _ = self.author(poses=poses)
        self.assertIn(" inside the ", " ".join(result["keys"]["warnings"]))
        np.savez(self.home/"inbox"/"crossed.npz", local_rot_mats=data["local_rot_mats"], root_positions=data["root_positions"])
        for key, count in ((dict(rightHand=dict(position=[-.3, 1.2, .4])), 0), (dict(leftHand=dict(space="pelvis", position=[0, -.25, 0])), 2)):
            warnings = self.author(base=dict(source="inbox/crossed.npz"), poses=[dict(key, frame=30)])[0]["keys"]["warnings"]
            self.assertEqual(sum(" inside the " in text for text in warnings), count, warnings)

    def test_a_roll_in_an_approved_clip_can_be_edited_and_lent(self):
        source, data, _ = self.tumble("pitch", 0, 120, 240, 360)
        np.savez(self.home/"inbox"/"tumble.npz", local_rot_mats=data["local_rot_mats"], root_positions=data["root_positions"])
        whole = self.author(base=dict(source="inbox/tumble.npz", blendFrames=3), poses=[
            {"frame": 15, "pelvis": {"pitchDegrees": 200, "yawDegrees": 0, "rollDegrees": 0}}])[2]
        np.testing.assert_allclose(whole["global_rot_mats"][15, 0], solver.body(0., 200.), atol=1e-4)
        self.assertLess(rotation_steps(whole["local_rot_mats"][:, :1]).max(), 25.)
        lent = self.author(poses=[{"frame": 10*i, "support": [], "pelvis": {"position": [0, 1.5, 0]},
                                   "pose": {"source": "inbox/tumble.npz", "frame": 10*i}} for i in range(4)])[2]
        turned = lent["global_rot_mats"][:, 0]
        np.testing.assert_allclose(turned[::10], [solver.body(0., v) for v in (0, 120, 240, 360)], atol=1e-4)
        self.assertGreater(turned[:, 0, 0].min(), .999)

    def test_flight_on_a_base_takes_the_feet_along(self):
        base, r, p = self.still()
        for height, ahead, poses in ((.998, 0., []), (.998, .3, []), (.96, .3, [{"frame": 12, "pelvis": {"position": [0, .85, 0]}}])):
            result, data, tracks = self.author(base=base, ballistic=[dict(startFrame=20, endFrame=32)], poses=[
                *poses, {"frame": 20, "pelvis": {"position": [0, .998, 0]}},
                {"frame": 32, "pelvis": {"position": [0, height, ahead]}}])
            self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
            self.assertEqual(result["keys"]["reach"], [])
            for side in LEG:
                foot = solver.points(tracks, SK, side+"-foot")
                self.assertGreater(foot[26, 1], .15)
                np.testing.assert_allclose(foot[[18, 20, 32, 58], 1], 0., atol=.02)
                self.assertAlmostEqual(foot[32, 2]-foot[20, 2], ahead, delta=.02)
            np.testing.assert_array_equal(data["local_rot_mats"][46:], r[46:])
            np.testing.assert_array_equal(data["root_positions"][:2], p[:2])

    def test_contact_labels_need_a_real_support(self):
        def feet(**args):
            result, data, _ = self.author(**args)
            labels = data["foot_contacts"]
            return result["keys"], labels[:, 0], labels[:, labels.shape[1]//2]
        both = ["left-foot@ground", "right-foot@ground"]
        missed, left, _ = feet(frames=20, poses=[{"frame": 0, "leftFoot": {"position": [.1, .5, 5.]}}],
                               contacts=[dict(joint="left-foot", startFrame=0, endFrame=20)])
        self.assertFalse(missed["contacts"][0]["passed"] or left.any())
        raised = {"frame": 0, "support": both, "leftFoot": {"position": [.1, .4, .3]}}
        _, left, right = feet(poses=[raised, {"frame": 19, "support": both}])
        self.assertFalse(left.any())
        self.assertTrue(right.all())
        _, left, right = feet(frames=40, ballistic=[dict(startFrame=10, endFrame=22)], poses=[
            {"frame": 0}, *({"frame": f, "support": both} for f in (10, 16, 22))])
        self.assertFalse(left[11:22].any() or right[11:22].any())
        self.assertTrue(left[23:].all() and right[23:].all())

    def test_base_edit_holds_to_the_end_without_room_to_fade(self):
        base, r, _ = self.still()
        reach = {"rightHand": {"position": [-.3, 1.2, .4]}}
        for first, last in ((30, 58), (30, 55), (1, 40), (4, 40), (2, 57)):
            result, data, tracks = self.author(base=base, poses=[{"frame": first, **reach}, {"frame": last, **reach}])
            self.assertLess(rotation_steps(tracks["local_rot_mats"]).max(), 16., (first, last))
            hand = solver.points(tracks, SK, "right-hand")
            for held, frame in ((last > 49, 59), (first < 10, 0)):
                (self.assertLess if held else self.assertGreater)(np.linalg.norm(hand[frame]-[-.3, 1.2, .4]), .02)
            np.testing.assert_array_equal(data["local_rot_mats"][:, 1:39], r[:, 1:39])

    def test_report_points_at_implausible_moves(self):
        def warn(**args):
            return " ".join(self.author(**args)[0]["keys"]["warnings"])
        flight = dict(frames=40, ballistic=[dict(startFrame=10, endFrame=22)])
        jump = [{"frame": 0}, {"frame": 10, "pelvis": {"position": [0, 1, 0]}}, {"frame": 22, "pelvis": {"position": [0, 1, .2]}}]
        ignored = warn(**flight, poses=[*jump[:2], {"frame": 16, "pelvis": {"position": [0, 1.35, .6]}}, jump[2]])
        self.assertRegex(ignored, r"pelvis position at frame 16 is 0\.\d\d m off, because gravity")
        # Nothing is said of gravity here, only of how stiff it is.
        self.assertRegex(warn(**flight, poses=jump), r"^The jump from frame 10 to 22 looks stiff: nothing bends before it, [^.]*\. Write[^\n]*meant\.$")
        twisted = [{"frame": 0}, {"frame": 60, "pelvis": {"yawDegrees": 120}}]
        self.assertRegex(warn(poses=twisted), r"left foot stays planted while the pelvis faces 1\d\d degrees away .* leftFoot key")
        step = {"leftFoot": {"position": [-.05, 0, -.1], "yawDegrees": 125}, "rightFoot": {"position": [.05, 0, .1], "yawDegrees": 115}}
        self.assertNotIn("planted", warn(poses=[twisted[0], {**twisted[1], **step}]))

        def travel(metres, **more):
            return warn(frames=61, poses=[{"frame": 0}, {"frame": 60, "pelvis": {"position": [0, 1, metres]}, "leftFoot": {
                "position": [.1, 0, metres]}, "rightFoot": {"position": [-.1, 0, metres]}}], **more)
        self.assertNotIn("m/s", travel(2.5))
        self.assertIn("ballistic", travel(6.))
        self.assertIn("No person is that fast", travel(20.))
        self.assertNotIn("m/s", travel(6., ballistic=[dict(startFrame=25, endFrame=35)]))
        self.assertNotIn("m/s", travel(20., objects=[dict(name="car", keys=[
            dict(frame=0, position=[0, 0, 0]), dict(frame=60, position=[0, 0, 20.])])]))

    def test_the_place_of_a_palm_comes_first(self):
        for point, palm in (([-.05, 1.5, .3], "outward"), ([-.05, 1.2, .2], "outward"), ([-.4, 1.35, .2], "backward")):
            result = self.author(frames=2, poses=[{"frame": 0, "rightHand": {"position": point, "palm": palm}}])[0]
            row = result["keys"]["targets"][0]
            self.assertLess(row["errorMetres"], .005)
            self.assertEqual(row["palmDegrees"] > solver.PALM, "palm faces" in " ".join(result["keys"]["warnings"]))
        row = self.author(frames=2, poses=[{"frame": 0, "rightHand": {"position": [-.25, 1.1, .4], "palm": "down"}}])
        self.assertLess(row[0]["keys"]["targets"][0]["palmDegrees"], 30.)
        away = self.author(frames=2, poses=[{"frame": 0, "rightHand": {"position": [-.2, 1.2, .5], "palm": "backward"}}])
        self.assertIn("Its place comes first", " ".join(away[0]["keys"]["warnings"]))

    def test_warnings_name_the_cause_and_the_remedy(self):
        # The window overlaps the start of the swing, so the foot pulls the pelvis down.
        walk = dict(frames=60, poses=[
            {"frame": 0}, {"frame": 30, "pelvis": {"position": [0, 1., .35]}},
            {"frame": 40, "leftFoot": {"position": [.1, 0, .6]}, "rightFoot": {"position": [-.1, 0, .3]}}])
        text = " ".join(self.author(**walk, contacts=[dict(joint="left-foot", startFrame=0, endFrame=32)])[0]["keys"]["warnings"])
        self.assertRegex(text, r"while the left foot still stands at frame \d+\. Its contact window 0 to 32 holds it there\. "
                               r"End the window before it moves")
        walk["poses"][0]["support"] = walk["poses"][1]["support"] = ["left-foot@ground"]
        walk["poses"][2].pop("rightFoot")
        text = " ".join(self.author(**walk)[0]["keys"]["warnings"])
        self.assertRegex(text, r"poses 0 to 30 list left-foot in support at the same place.* Leave it out of the pose where it lifts")
        for point, side, limit, way in (([1., 1.4, -2.5], "left", 78, "Turn"), ([-1., 1.4, -2.5], "right", 78, "Turn"),
                                        ([0, 9., 1.2], "up", 55, "Tilt")):
            text = " ".join(self.author(frames=20, poses=[{"frame": 0, "head": {"lookAt": point}}])[0]["keys"]["warnings"])
            self.assertRegex(text, rf"stops \d+ degrees short of lookAt at frame 0\. The point lies \d+ degrees (to the )?{side} of "
                                   rf"the chest, the neck reaches {limit}\. {way} the pelvis or spine \d+ degrees towards it")

    def test_unreachable_target_is_reported_without_stretching(self):
        goal = [-.3, 1.4, 1.1]
        result, _, tracks = self.author(frames=40, poses=[
            {"frame": 0}, {"frame": 20, "rightHand": {"position": goal}}, {"frame": 39, "rightHand": {"relax": True}}])
        keys = result["keys"]
        row, clamp = keys["targets"][0], keys["reach"][0]
        self.assertFalse(keys["passed"] or row["passed"])
        self.assertRegex(keys["warnings"][0], r"^rightHand is 0\.\d\d m out of reach at frame \d+ .*"
                                              r"Move the pelvis by \[.*\]( with a step for the feet)? in the pose at 20, or the target\. Or leave pelvis, spine and feet out and write way auto: then the engine finds the body\.$")
        self.assertTrue(clamp["startFrame"] < 20 < clamp["endFrame"])
        self.assertAlmostEqual(clamp["maxShortfallMetres"], row["errorMetres"], delta=.01)
        self.assertIn(clamp["peakFrame"], keys["reviewFrames"])
        xyz, parents, rest = tracks["posed_joints"], SK.joint_parents.tolist(), SK.neutral_joints.numpy()
        length = np.linalg.norm(xyz[:, 1:]-xyz[:, parents[1:]], axis=-1)
        np.testing.assert_allclose(length, np.tile(np.linalg.norm(rest[1:]-rest[parents[1:]], axis=1), (40, 1)), atol=1e-5)
        # The arm still points at the goal.
        shoulder, hand = xyz[20, ARM["right"][0]], solver.points(tracks, SK, "right-hand")[20]
        a, b = hand-shoulder, np.array(goal)-shoulder
        self.assertGreater(a @ b/np.linalg.norm(a)/np.linalg.norm(b), .99)

    def test_joints_bend_the_natural_way_and_do_not_pop(self):
        _, _, tracks = self.author(frames=121, poses=[
            {"frame": 0}, {"frame": 25, "pose": {"preset": "crouch"}}, {"frame": 50, "pose": {"preset": "stand"}},
            {"frame": 75, "pose": {"preset": "seated"}},
            {"frame": 100, "pose": {"preset": "relaxed"}, "leftHand": {"position": [.2, 1.3, .62]}},
            {"frame": 120, "leftHand": {"position": [.2, 1.3, .25]}}])
        xyz, turned = tracks["posed_joints"], tracks["global_rot_mats"]
        for side in LEG:
            hip, knee, ankle = LEG[side]
            middle = xyz[:, knee]-(xyz[:, hip]+xyz[:, ankle])/2
            self.assertGreater(np.einsum("ni,ni->n", middle, turned[:, 0, :, 2]).min(), 0.)
            shoulder, elbow, wrist = ARM[side]
            middle = xyz[:, elbow]-(xyz[:, shoulder]+xyz[:, wrist])/2
            self.assertLess(np.einsum("ni,ni->n", middle, turned[:, 3, :, 2]+turned[:, 3, :, 1]).max(), .02)
        self.assertLess(rotation_steps(tracks["local_rot_mats"]).max(), 22.)
        # Leaving a hanging arm, or coming back to it, does not jerk the elbow.
        _, _, tracks = self.author(frames=80, poses=[
            {"frame": 0}, {"frame": 35, "rightHand": {"position": [-.25, 1.25, .45]}},
            {"frame": 70, "rightHand": {"relax": True}}])
        elbow = np.diff(tracks["posed_joints"][:, ARM["right"][1]], n=2, axis=0)*900
        self.assertLess(np.linalg.norm(elbow, axis=1).max(), 12.)

    def test_hands_are_relaxed_by_default_and_travel_on_arcs(self):
        _, _, tracks = self.author(frames=41, poses=[
            {"frame": 0}, {"frame": 20, "rightHand": {"position": [-.2, 1.35, .5]}},
            {"frame": 40, "rightHand": {"position": [-.2, 1.35, .5], "fingers": "grip"}}])
        finger = tracks["local_rot_mats"][:, NAMES.index("RightHandMiddle3")]
        curl = np.degrees(Rotation.from_matrix(finger).magnitude())
        self.assertTrue(8. < curl[0] < 30. and curl[40] > 45.)
        hand = solver.points(tracks, SK, "right-hand")[:21]
        chord = (hand[-1]-hand[0])/np.linalg.norm(hand[-1]-hand[0])
        away = hand-hand[0]-np.outer((hand-hand[0]) @ chord, chord)
        self.assertTrue(.03 < np.linalg.norm(away, axis=1).max() < .3)

    def heels(self, *turns, at=(-.1, 0, 0), swap=None, **more):
        """Both feet stand. One of them gets these pitches, ten frames apart, at the same place or where `swap` puts it."""
        both = ["left-foot@ground", "right-foot@ground"]
        poses = [{"frame": 10*i, "support": both, "pelvis": {"position": [0, .95, .05]}, "leftFoot": {"position": [.1, 0, 0], "yawDegrees": 0},
                  "rightFoot": dict(position=list(at if swap is None else swap(v)), yawDegrees=0, pitchDegrees=v)} for i, v in enumerate(turns)]
        return self.author(poses=poses, **more)

    def test_a_held_foot_turns_over_its_ball_or_heel(self):
        toe, ankle = solver.SIDES["right"]["toe"], LEG["right"][2]

        def heel(tracks):
            return tracks["posed_joints"][:, ankle]+solver.apply(tracks["global_rot_mats"][:, ankle], solver.SOLE[0])

        def tip(tracks):
            return tracks["posed_joints"][:, toe]+solver.apply(tracks["global_rot_mats"][:, toe], solver.TOE)
        under = lambda v: solver.rolled(-.1, 0., 0., 0., v)  # noqa: E731
        flat = lambda v: (under(v)[0], 0., under(v)[2])  # noqa: E731
        held = [dict(joint="right-foot", startFrame=0, endFrame=31)]
        for swap, more in ((None, {}), (under, {}), (flat, {}), (None, dict(contacts=held)), (under, dict(contacts=held))):
            result, data, tracks = self.heels(0, 50, 72, 0, swap=swap, **more)
            keys = result["keys"]
            self.assertTrue(keys["passed"], keys)
            self.assertFalse([w for w in keys["warnings"] if "misses" in w or "below" in w], keys["warnings"])
            np.testing.assert_allclose(tracks["posed_joints"][:, toe], np.tile(tracks["posed_joints"][0, toe], (31, 1)), atol=.0015)
            np.testing.assert_allclose(heel(tracks)[[0, 10, 20, 30], 1], [0., .151, .192, 0.], atol=.004)
            self.assertGreater(tip(tracks)[:, 1].min(), -.002)
            self.assertGreater(keys["minFootHeightMetres"], -.002)
            row = next(c for c in keys["contacts"] if c["joint"] == "right-foot")
            self.assertEqual((row["pivot"], row["startFrame"], row["endFrame"]), ("ball", 0, 31))
        # Toes up: the heel stays.
        result, _, tracks = self.heels(0, -25, 0)
        np.testing.assert_allclose(heel(tracks), np.tile(heel(tracks)[0], (21, 1)), atol=.0015)
        self.assertGreater(tip(tracks)[10, 1], .06)
        self.assertEqual(next(c for c in result["keys"]["contacts"] if "pivot" in c)["pivot"], "heel")
        poses = [{"frame": 10*i, "support": ["right-foot@ground"], "pelvis": {"position": [0, .95, .05]},
                  "rightFoot": {"position": [-.1, 0, 0], "yawDegrees": yaw, "pitchDegrees": v}} for i, (yaw, v) in enumerate(((0, 0), (25, -25), (25, 0)))]
        result, _, tracks = self.author(poses=poses)
        self.assertTrue(result["keys"]["passed"], result["keys"])
        self.assertLess(next(c for c in result["keys"]["contacts"] if "pivot" in c)["maxDriftMetres"], .002)
        np.testing.assert_allclose(heel(tracks), np.tile(heel(tracks)[0], (21, 1)), atol=.0015)
        self.assertAlmostEqual(Rotation.from_matrix(tracks["global_rot_mats"][20, ankle]).as_euler("YXZ", degrees=True)[0], 25., delta=.1)
        # A foot that stands a little above the floor stays at that height.
        high = self.heels(0, 40, 0, at=(-.1, .012, 0))[2]
        np.testing.assert_allclose(heel(high)[[0, 20], 1], .012, atol=.001)
        np.testing.assert_allclose(np.ptp(high["posed_joints"][:, toe], axis=0), 0., atol=.002)
        # From a raised heel down to a flat foot, and a real step stays a step.
        result, _, tracks = self.heels(50, 0, at=under(50))
        self.assertLess(np.ptp(tracks["posed_joints"][:, toe], axis=0).max(), .002)
        self.assertAlmostEqual(heel(tracks)[-1, 1], 0., delta=.002)
        stepped = self.heels(0, 50, swap=lambda v: (-.1, 0, .004*v))[2]
        self.assertGreater(np.ptp(stepped["posed_joints"][:, toe], axis=0).max(), .05)

    def crouched(self, down, ahead=0., *, foot=None, low=None, **more):
        """Up, down and up again on two feet that stay. foot is what every pose writes of them besides their place, low what the low one adds."""
        feet = lambda extra: {side+"Foot": dict(position=[x, 0, 0], **extra) for side, x in (("left", .1), ("right", -.1))}  # noqa: E731
        poses = [dict(frame=f, support=["left-foot", "right-foot"], pelvis=dict(position=[0, .93-d, a]), **feet(dict(foot or {}, **extra)))
                 for f, d, a, extra in ((0, 0., 0., {}), (25, down, ahead, low or {}), (49, 0., 0., {}))]
        return {**dict(frames=50, layers=dict(alive=0), poses=poses), **more}

    def crouch(self, *how, **more):
        return self.author(**self.crouched(*how, **more))

    def ankles(self, tracks, side="left"):
        _, knee, ankle = LEG[side]
        shin = tracks["posed_joints"][:, ankle]-tracks["posed_joints"][:, knee]
        return solver.bent_up(solver.apply(solver.inv(tracks["global_rot_mats"][:, ankle].astype(float)), shin))

    def soles(self, tracks, side="left"):
        """Degrees that the sole is tipped (+ has the heel up), the joint of the toes, their tip, and degrees that the toes are tipped."""
        ankle, toe = LEG[side][2], solver.SIDES[side]["toe"]
        tipped = lambda joint: np.degrees(np.arcsin(np.clip(-tracks["global_rot_mats"][:, joint, 1, 2], -1., 1.)))  # noqa: E731
        ball = tracks["posed_joints"][:, toe]
        return tipped(ankle), ball, ball+solver.apply(tracks["global_rot_mats"][:, toe], solver.TOE), tipped(toe)

    def test_a_heel_comes_up_before_the_ankle_bends_too_far(self):
        """Hips 30 cm lower bent the ankles by 60 degrees, 45 lower and 10 ahead by 88, and both takes passed."""
        for down, ahead in ((.30, 0.), (.45, .10)):
            with self.subTest(down=down, ahead=ahead):
                result, _, tracks = self.crouch(down, ahead)
                keys = result["keys"]
                self.assertTrue(keys["passed"], keys)
                for side in ("left", "right"):
                    bend, (heel, ball, tip, toes) = self.ankles(tracks, side), self.soles(tracks, side)
                    self.assertLess(bend.max(), 45.6)
                    self.assertGreater(bend.max(), 40.)                                        # Only as much as it takes.
                    self.assertGreater(heel[25], 15.)
                    np.testing.assert_allclose(ball, np.tile(ball[0], (50, 1)), atol=.0015)    # What stands is the ball, and the toes lie flat.
                    np.testing.assert_allclose(tip, np.tile(tip[0], (50, 1)), atol=.0015)
                    np.testing.assert_allclose(toes, 0., atol=.5)
                    # Up and down without a jerk, and the foot lies flat before and after.
                    self.assertLess(np.abs(np.diff(heel, n=2)).max(), 3.)
                    self.assertGreater(heel.min(), -.1)
                    np.testing.assert_allclose(heel[[0, 49]], 0., atol=.01)
                # At its limit for a second it is a strain, but nobody has to repair it.
                self.assertEqual([row["severity"] for row in keys["interaction"]["worst"] if row["kind"] == "joint_ankle" and row["severity"] != "note"], [])
                self.assertTrue([text for text in keys["warnings"] if "heel comes up" in text], keys["warnings"])
                self.assertEqual({row.get("pivot") for row in keys["contacts"]}, {"ball"})
                for row in keys["targets"]:
                    self.assertEqual("heelRaisedDegrees" in row, row["frame"] == 25)

    def test_a_heel_leaves_a_folded_leg_its_place(self):
        """Hips so low that the knees are folded: a heel that comes up all the way would push the hips up. It comes up as far as there is room, and does not
        go up and down on the way."""
        result, _, tracks = self.crouch(.55, .05)
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        heel, ball, _, _ = self.soles(tracks)
        self.assertGreater(heel[25], 8.)
        self.assertLess(heel.max()-heel[25], 8.)
        np.testing.assert_allclose(ball, np.tile(ball[0], (50, 1)), atol=.006)
        self.assertEqual(result["keys"]["interaction"]["worst"][0]["kind"], "joint_ankle")        # And the ankle is told.

    def test_a_foot_that_a_contact_holds_stands_on_its_ball_then(self):
        held = [dict(joint=side+"-foot", startFrame=0, endFrame=50) for side in ("left", "right")]
        result, _, tracks = self.crouch(.40, contacts=held)
        self.assertTrue(result["keys"]["passed"], result["keys"])
        self.assertLess(self.ankles(tracks).max(), 45.6)
        for row in result["keys"]["contacts"]:
            self.assertEqual((row["pivot"], row["declared"]), ("ball", "contact"))
            self.assertLess(row["maxDriftMetres"], .002)
        # On a board that goes up and ahead with the feet on it.
        board = dict(name="board", keys=[dict(frame=0, position=[0, 0, 0]), dict(frame=49, position=[0, .1, .3])])
        poses = [dict(frame=f, support=["left-foot@board", "right-foot@board"], pelvis=dict(position=[0, h, z]),
                      **{side+"Foot": dict(space="board", position=[x, 0, 0]) for side, x in (("left", .1), ("right", -.1))}) for f, h, z in ((0, .93, 0), (25, .60, .15), (49, 1.03, .3))]
        result, _, tracks = self.author(frames=50, layers=dict(alive=0), objects=[board], poses=poses)
        self.assertTrue(result["keys"]["passed"], result["keys"])
        self.assertLess(self.ankles(tracks).max(), 45.6)
        self.assertGreater(self.soles(tracks)[0][25], 10.)

    def test_a_heel_does_not_push_the_knee_into_a_thing(self):
        """A bar just over the shins. The heel that comes up all the way took the knees 3 cm into it, and the take failed for that."""
        for low, near, least in ((.16, .53, 20.), (.19, .44, 0.)):
            bar = dict(name="bar", boxMin=[-.6, low, near], boxMax=[.6, low+.06, near+.2])
            result, _, tracks = self.crouch(.45, .10, obstacles=[bar])
            self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
            self.assertEqual(result["keys"]["clearance"], [])
            self.assertGreaterEqual(self.soles(tracks)[0].max(), least-.1)
            self.assertIn("joint_ankle", [row["kind"] for row in result["keys"]["interaction"]["worst"]])

    def test_a_foot_on_its_way_points_its_toes_as_well(self):
        """Lifted behind the body flat as it stood, the foot bent its ankle by 86 degrees. The toes keep the way that they had."""
        way = lambda **extra: dict(frames=46, layers=dict(alive=0), poses=[  # noqa: E731
            dict(frame=0, support=["left-foot", "right-foot"], pelvis=dict(position=[0, .97, 0]), leftFoot=dict(position=[.1, 0, 0]), rightFoot=dict(position=[-.1, 0, 0])),
            dict(frame=22, support=["left-foot"], pelvis=dict(position=[0, .97, 0]), rightFoot=dict(position=[-.1, .45, -.30], **extra)),
            dict(frame=45, support=["left-foot", "right-foot"], pelvis=dict(position=[0, .97, 0]), rightFoot=dict(position=[-.1, 0, 0]))])
        flat = self.author(**way(pitchDegrees=0))
        self.assertGreater(self.ankles(flat[2], "right").max(), 70.)
        result, _, tracks = self.author(**way())
        self.assertTrue(result["keys"]["passed"], result["keys"])
        self.assertLess(self.ankles(tracks, "right").max(), 45.6)
        np.testing.assert_allclose(self.soles(tracks, "right")[1], self.soles(flat[2], "right")[1], atol=.004)
        np.testing.assert_allclose(self.soles(tracks)[0], 0., atol=.01)                         # The other foot stands.
        self.assertLess(np.abs(np.diff(self.soles(tracks, "right")[0], n=2)).max(), 6.5)

    def test_an_ankle_within_its_limit_lets_the_heel_down(self):
        result, data, tracks = self.crouch(.12)
        self.assertGreater(self.ankles(tracks).max(), 25.)
        np.testing.assert_allclose(self.soles(tracks)[0], 0., atol=.01)
        self.assertFalse([text for text in result["keys"]["warnings"] if "heel comes up" in text])
        self.assertNotIn("heelRaisedDegrees", str(result["keys"]["targets"]))
        with motion_rules.by(3):
            _, saved, _ = self.crouch(.12)
        for name in ("local_rot_mats", "root_positions", "foot_contacts"):
            np.testing.assert_array_equal(data[name], saved[name])

    def test_two_foot_contacts_keep_their_own_pivots(self):
        holds = [dict(joint="left-foot", startFrame=a, endFrame=b) for a, b in ((0, 31), (40, 71))]
        poses = [dict(frame=f, pelvis=dict(position=[0, height, 0]),
                      leftFoot=dict(position=[.1, 0, 0], **({"pitchDegrees": 0} if f < 40 else {})))
                 for f, height in ((0, .93), (15, .60), (30, .93), (40, .93), (55, .60), (70, .93))]
        result, data, tracks = self.author(poses=poses, contacts=holds, layers=dict(alive=0))
        first, second = result["keys"]["contacts"]
        self.assertNotIn("pivot", first)
        self.assertEqual(second["pivot"], "ball")
        self.assertTrue(first["passed"] and second["passed"])
        heel = self.soles(tracks)[0]
        np.testing.assert_allclose(heel[:31], 0., atol=.01)
        self.assertGreater(heel[55], 10.)
        motion_keys.verify(data, dict(poses=poses, contacts=holds, layers=dict(alive=0)), result, new=True)

    def test_a_heel_pivot_stays_planted_in_a_turn(self):
        args = self.crouched(.38, .05)
        for row in args["poses"]:
            row["leftFoot"].update(pivot="heel", yawDegrees=15 if row["frame"] == 25 else 0)
        result, _, tracks = self.author(**args)
        ankle = LEG["left"][2]
        heel = tracks["posed_joints"][:, ankle]+solver.apply(tracks["global_rot_mats"][:, ankle], solver.SOLE[0])
        self.assertLess(np.ptp(heel, axis=0).max(), .001)
        self.assertGreater(self.soles(tracks, "right")[0][25], 20.)
        self.assertEqual({row["joint"]: row["pivot"] for row in result["keys"]["contacts"]}, {"left-foot": "heel", "right-foot": "ball"})

    def test_heel_lift_stops_at_flight_and_body_space_poses(self):
        args = self.crouched(.38, .05, ballistic=[dict(startFrame=15, endFrame=29)])
        for row in args["poses"]:
            row.pop("support")
        args["poses"][1]["frame"] = 15
        _, _, tracks = self.author(**args)
        heel = self.soles(tracks)[0]
        self.assertGreater(heel[:15].max(), 5.)
        np.testing.assert_allclose(heel[16:29], 0., atol=.01)
        args = self.crouched(.38, .05)
        args["poses"][1]["leftFoot"].update(space="pelvis", position=[.1, -.55, -.05])
        _, _, tracks = self.author(**args)
        self.assertAlmostEqual(self.soles(tracks)[0][25], 0., delta=.01)

    def test_a_heel_that_a_pose_writes_down_stays_down_and_the_ankle_is_told(self):
        for foot in (dict(pitchDegrees=0), dict(pitchDegrees=0., yawDegrees=4)):
            result, _, tracks = self.crouch(.45, .10, foot=foot)
            np.testing.assert_allclose(self.soles(tracks)[0], 0., atol=.01)
            self.assertGreater(self.ankles(tracks).max(), 80.)
            told = result["keys"]["interaction"]["worst"][0]
            self.assertEqual((told["kind"], told["severity"]), ("joint_ankle", "error"))
            self.assertIn("bent up", told["text"])
            self.assertIn("Raise the", told["fix"])
        # Written in the low pose alone: flat there, and free to give way towards the others.
        _, _, tracks = self.crouch(.45, .10, low=dict(pitchDegrees=0))
        heel = self.soles(tracks)[0]
        self.assertLess(abs(heel[25]), .1)
        self.assertLess(np.abs(np.diff(heel, n=2)).max(), 6.)
        # A written height of the heel is kept as well.
        _, _, tracks = self.crouch(.45, .10, foot=dict(pitchDegrees=20))
        np.testing.assert_allclose(self.soles(tracks)[0], 20., atol=.2)

    def test_a_heel_comes_up_on_a_clip_only_where_the_edit_bends_the_ankle(self):
        _, clip, _ = self.author(frames=90, layers=dict(alive=0), poses=[dict(frame=0), dict(frame=89)])
        np.savez(self.home/"inbox/stands.npz", local_rot_mats=clip["local_rot_mats"], root_positions=clip["root_positions"])
        x, y, z = clip["root_positions"][45].tolist()
        result, data, tracks = self.author(base=dict(source="inbox/stands.npz"), layers=dict(alive=0), poses=[dict(frame=45, pelvis=dict(position=[x, y-.42, z]))])
        for side in ("left", "right"):
            self.assertLess(self.ankles(tracks, side).max(), 46.)
            heel, ball, tip, _ = self.soles(tracks, side)
            self.assertGreater(heel[45], 10.)
            np.testing.assert_allclose(ball, np.tile(ball[0], (90, 1)), atol=.003)
            self.assertLess(np.abs(np.diff(heel, n=2)).max(), 4.)
        changed = np.flatnonzero(np.abs(data["local_rot_mats"]-clip["local_rot_mats"]).max(axis=(1, 2, 3)) > 0)
        self.assertGreater(changed.min(), 20)
        self.assertLess(changed.max(), 70)

    def test_a_saved_crouch_still_verifies_with_its_heels_down(self):
        args = self.crouched(.45, .10)
        with motion_rules.by(3):
            old, data, tracks = self.author(**args)
        self.assertGreater(self.ankles(tracks).max(), 80.)
        self.assertEqual(old["keys"]["rules"], 3)
        self.assertEqual(motion_keys.verify(data, args, old)["passed"], old["keys"]["passed"])

    def test_a_heel_rises_before_and_after_planned_steps(self):
        toe, flat = solver.SIDES["right"]["toe"], lambda z, v=0: {"position": [-.1, 0, z], "yawDegrees": 0, "pitchDegrees": v}  # noqa: E731
        ankle = lambda z, v: dict(flat(z, v), position=list(solver.rolled(-.1, 0., z, 0., v)))  # noqa: E731
        both, up = ["left-foot@ground", "right-foot@ground"], lambda z, y=.97: {"position": [0, y, z]}  # noqa: E731
        for rise in (flat, ankle):
            walk = [{"frame": 24, "move": "walk", "support": both, "pelvis": up(0), "rightFoot": flat(0)}, {"frame": 84, "support": both, "pelvis": up(1.6)}]
            before = self.author(poses=[{"frame": 0, "support": both, "pelvis": up(0), "rightFoot": flat(0)},
                                        {"frame": 12, "support": both, "pelvis": up(0), "rightFoot": rise(0, 35)}, *walk])
            left = {"position": [.1, 0, 1.6], "yawDegrees": 0}
            after = self.author(poses=[{"frame": 0, "move": "walk", "support": both, "pelvis": up(0)},
                                       {"frame": 60, "support": both, "pelvis": up(1.6), "leftFoot": left, "rightFoot": flat(1.6)},
                                       {"frame": 75, "support": both, "pelvis": up(1.6), "leftFoot": left, "rightFoot": rise(1.6, 35)}])
            for (result, _, tracks), span, top in ((before, slice(0, 25), 12), (after, slice(60, 76), 75)):
                self.assertTrue(result["keys"]["passed"], result["keys"])
                self.assertLess(np.ptp(tracks["posed_joints"][span, toe], axis=0).max(), .004)
                self.assertGreater(tracks["posed_joints"][top, LEG["right"][2], 1], .12)

    def test_a_raised_heel_turns_about_the_ball_and_rides_along(self):
        toe, poses = solver.SIDES["right"]["toe"], lambda **more: [  # noqa: E731
            {"frame": 10*i, "support": ["right-foot@deck"], "pelvis": {"position": [0, .95, .05]}, "leftFoot": {"space": "pelvis", "position": [.1, -.6, -.2]},
             "rightFoot": dict(more, position=[-.1, 0, 0], yawDegrees=yaw, pitchDegrees=pitch)} for i, (yaw, pitch) in enumerate(((0, 0), (0, 45), (30, 45), (30, 0)))]
        result, _, tracks = self.author(poses=poses())
        self.assertTrue(result["keys"]["passed"], result["keys"])
        self.assertLess(np.ptp(tracks["posed_joints"][:, toe], axis=0).max(), .002)
        self.assertAlmostEqual(Rotation.from_matrix(tracks["global_rot_mats"][20, LEG["right"][2]]).as_euler("YXZ", degrees=True)[0], 30., delta=.1)
        deck = dict(name="deck", keys=[dict(frame=0, degrees=0, position=[0, 0, 0]), dict(frame=30, degrees=40, position=[.05, 0, .1])])
        result, _, tracks = self.author(poses=poses(space="deck"), objects=[deck])
        self.assertTrue(result["keys"]["passed"], result["keys"])
        turn, at = solver.object_tracks([deck], 31)["deck"]
        local = solver.apply(solver.inv(turn), tracks["posed_joints"][:, toe]-at)
        self.assertLess(np.ptp(local, axis=0).max(), .002)

    def test_a_held_foot_spins_past_half_a_turn_on_its_ball(self):
        toe, ankle = solver.SIDES["right"]["toe"], LEG["right"][2]
        poses = [{"frame": 12*i, "support": ["right-foot@ground"], "pelvis": {"position": [-.05, .95, .03], "yawDegrees": 70*i},
                  "leftFoot": {"space": "pelvis", "position": [.12, -.6, -.15]}, "rightFoot": {"position": [-.1, 0, 0], "yawDegrees": 70*i}}
                 for i in range(5)]
        result, _, tracks = self.author(poses=poses)
        self.assertTrue(result["keys"]["passed"], result["keys"])
        self.assertLess(np.ptp(tracks["posed_joints"][:, toe], axis=0).max(), .002)
        yaw = np.unwrap(Rotation.from_matrix(tracks["global_rot_mats"][:, ankle]).as_euler("YXZ", degrees=True)[:, 0], period=360.)
        np.testing.assert_allclose((yaw-yaw[0])[::12], 70.*np.arange(5), atol=.2)
        self.assertGreater(np.diff(yaw).min(), -.2)

    def test_a_supporting_foot_that_is_written_beside_its_place_is_told(self):
        def run(z, after):
            return " ".join(self.author(poses=[
                {"frame": 0, "support": ["left-foot@ground", "right-foot@ground"], "pelvis": {"position": [0, .95, 0]}},
                {"frame": 20, "support": after, "pelvis": {"position": [0, .95, .02]}, "rightFoot": {"position": [-.1, 0, z]}},
                {"frame": 40, "support": ["left-foot@ground", "right-foot@ground"], "pelvis": {"position": [0, .95, .02]},
                 "rightFoot": {"position": [-.1, 0, z]}}])[0]["keys"]["warnings"])
        both = ["left-foot@ground", "right-foot@ground"]
        text = run(.07, both)
        self.assertIn("The right foot is in support up to frame 20, but its place there is", text)
        near = [float(v) for v in re.search(r"write position \[([^\]]+)\]", text)[1].split(",")]
        self.assertNotIn("slides or hops", run(near[2], both))
        self.assertNotIn("slides or hops", run(.4, both))

    def test_a_lift_beside_the_place_is_told_with_its_height(self):
        both = ["left-foot@ground", "right-foot@ground"]
        for y, told in ((.08, True), (.25, False)):
            text = " ".join(self.author(poses=[{"frame": 20*i, "support": both, "pelvis": {"position": [0, .95, 0]},
                                                "rightFoot": {"position": [-.1, y*i, 0], "yawDegrees": 0}} for i in (0, 1)])[0]["keys"]["warnings"])
            self.assertEqual("slides or hops" in text, told, text)
            self.assertNotIn("0.00 m away", text)

    def test_a_standing_foot_turns_only_when_its_own_yaw_is_written(self):
        for more, goal in (({}, 0.), (dict(yawDegrees=0), 0.), (dict(yawDegrees=25), 25.)):
            _, _, tracks = self.author(poses=[
                {"frame": 20*i, "support": ["left-foot@ground", "right-foot@ground"], "pelvis": {"position": [0, .93, 0], "yawDegrees": turn},
                 **{side+"Foot": dict(dict(more) if i else {}, position=[x, 0, 0]) for side, x in (("left", .1), ("right", -.1))}}
                for i, turn in enumerate((0, 35, 0))])
            for side in ("left", "right"):
                yaw = Rotation.from_matrix(tracks["global_rot_mats"][:, LEG[side][2]]).as_euler("YXZ", degrees=True)[:, 0]
                self.assertAlmostEqual(yaw[20]-yaw[0], goal-(yaw[0] if goal or more else 0.), delta=1.)

    def test_a_foot_that_turns_on_its_ball_holds_until_it_lifts(self):
        both = ["left-foot@ground", "right-foot@ground"]
        foot = lambda x, z, yaw=180, y=0.: dict(position=[x, y, z], yawDegrees=yaw)  # noqa: E731
        body = lambda x, y, z, yaw: dict(position=[x, y, z], yawDegrees=yaw)  # noqa: E731
        keys = self.author(characterScale=1.135, poses=[
            dict(frame=0, support=both, pelvis=body(0, 1.128, 2.27, 180), leftFoot=foot(-.13, 2.3), rightFoot=foot(.13, 2.26)),
            dict(frame=12, support=["right-foot@ground"], pelvis=body(0, 1.1, 2.22, 208), leftFoot=foot(-.2, 2.1, 195, .07),
                 rightFoot=foot(.13, 2.26, 190)),
            dict(frame=18, support=both, pelvis=body(-.11, 1.07, 2.01, 218), leftFoot=foot(-.31, 1.84, 218), rightFoot=foot(.13, 2.26, 200)),
            dict(frame=26, support=["left-foot@ground"], pelvis=body(-.345, 1.1, 1.805, 225), leftFoot=foot(-.31, 1.84, 225),
                 rightFoot=foot(-.18, 1.77, 220, .09))])[0]["keys"]
        # The body leaves in the last frame of the hold. The pelvis gives way for that frame too.
        self.assertLess(max(c["maxDriftMetres"] for c in keys["contacts"]), .002)
        self.assertTrue(keys["passed"], keys)

    def test_an_arm_that_only_swings_along_is_never_out_of_reach(self):
        both = ["left-foot@ground", "right-foot@ground"]
        for start, end, twist in ((0, 0, 35), (-5, 35, 30)):
            keys = self.author(poses=[
                dict(frame=0, move="walk", support=both, pelvis=dict(position=[0, .98, 0]), spine=dict(leanDegrees=start, twistDegrees=twist)),
                dict(frame=30, support=both, pelvis=dict(position=[0, .98, 1.5]), spine=dict(leanDegrees=end, twistDegrees=twist))])[0]["keys"]
            self.assertFalse([w for w in keys["warnings"] if "Hand" in w], keys["warnings"])
            self.assertTrue(keys["passed"], keys)

    def test_a_hold_without_a_new_pitch_is_untouched_and_the_toes_count(self):
        same = self.heels(20, 20, 20)[0]["keys"]
        self.assertNotIn("pivot", str(same["contacts"]))
        low = self.author(poses=[{"frame": f, "support": ["left-foot@ground"], "pelvis": {"position": [0, .95, .05]},
                                  "rightFoot": {"position": [-.1, 0, .1275], "yawDegrees": 0, "pitchDegrees": 60}} for f in (0, 20)])[0]["keys"]
        self.assertAlmostEqual(low["minFootHeightMetres"], -.0106, delta=.0005)
        self.assertRegex(" ".join(low["warnings"]), r"The toes are 0\.011 m below the floor at frame \d+")

    def test_a_knee_that_turns_back_for_want_of_a_number_is_told(self):
        def poses(frames, **last):
            return [{"frame": 0, "leftFoot": {"position": [.1, 0, 0], "swivelDegrees": 40}},
                    {"frame": frames, "leftFoot": dict(last, position=[.1, 0, 0])}]
        for frames, last, told in ((6, {}, True), (6, dict(swivelDegrees=40), False), (6, dict(swivelDegrees=0), False), (40, {}, False)):
            text = " ".join(self.author(poses=poses(frames, **last))[0]["keys"]["warnings"])
            self.assertEqual("The left knee turns back by 40 degrees between frames 0 and 6" in text, told, text)

    def rolled(self, tracks, joint, end):
        along = SK.neutral_joints.numpy()[end]-SK.neutral_joints.numpy()[int(SK.joint_parents[end])]
        return np.degrees(roll(tracks["local_rot_mats"][:, joint].astype(float), along/np.linalg.norm(along)))

    def test_a_turned_palm_turns_the_forearm_and_not_the_wrist(self):
        result, _, tracks = self.author(frames=61, poses=[
            {"frame": 0, "leftHand": {"relax": True}, "rightHand": {"relax": True}},
            {"frame": 20, "leftHand": {"position": [.2, 1.1, .4], "palm": "up"}, "rightHand": {"position": [-.2, 1.1, .4], "palm": "up"}},
            {"frame": 40, "leftHand": {"position": [.25, 1.2, .4], "palm": "outward"}, "rightHand": {"position": [-.2, 1.3, .4], "palm": "forward"}},
            {"frame": 60, "leftHand": {"relax": True}, "rightHand": {"relax": True}}])
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        for _, lower, hand in ARM.values():
            self.assertLess(np.abs(self.rolled(tracks, hand, hand)[20:41]).max(), 1.)
            forearm = self.rolled(tracks, lower, hand)
            self.assertGreater(np.abs(forearm[20:41]).max(), 40.)
            # It never goes round the other way.
            self.assertLess(np.abs(np.diff(np.unwrap(forearm, period=360))).max(), 45.)
            self.assertLess(np.abs(np.unwrap(forearm, period=360)).max(), 180.)

    def test_the_knee_goes_along_with_a_foot_that_is_turned_out(self):
        turn = lambda **more: [{"frame": 0}, {"frame": 30, "leftFoot": dict(position=[.14, .25, .25], yawDegrees=75, **more)}, {"frame": 60}]  # noqa: E731
        free, fixed = (self.author(frames=61, poses=turn(**more)) for more in ({}, dict(swivelDegrees=0)))
        foot, knee = LEG["left"][2], LEG["left"][1]
        self.assertLess(np.abs(self.rolled(free[2], foot, foot)).max(), np.abs(self.rolled(fixed[2], foot, foot)).max()-15.)
        # The foot itself is where and how it was asked for, and a knee that the request names stays.
        np.testing.assert_allclose(free[2]["posed_joints"][:, foot], fixed[2]["posed_joints"][:, foot], atol=2e-3)
        np.testing.assert_allclose(free[2]["global_rot_mats"][:, foot], fixed[2]["global_rot_mats"][:, foot], atol=1e-4)
        self.assertGreater(np.linalg.norm(free[2]["posed_joints"][30, knee]-fixed[2]["posed_joints"][30, knee]), .05)
        self.assertGreater(free[2]["posed_joints"][30, knee, 0], fixed[2]["posed_joints"][30, knee, 0])
        # What the ankle cannot do must not go into the hip instead.
        hip = LEG["left"][0]
        for yaw in (75, 110):
            poses = turn()
            poses[1]["leftFoot"]["yawDegrees"] = yaw
            before = [dict(p, leftFoot=dict(p["leftFoot"], swivelDegrees=0)) if "leftFoot" in p else p for p in poses]
            now, then = (np.abs(self.rolled(self.author(frames=61, poses=p)[2], hip, knee)).max() for p in (poses, before))
            self.assertLess(now, max(then, solver.HIP)+1.)

    def knee_side(self, tracks, side):
        """Where the knee points about the line from hip to ankle, against the front of the pelvis, in degrees."""
        hip, knee, ankle = (tracks["posed_joints"][:, joint] for joint in LEG[side])
        along = (ankle-hip)/np.linalg.norm(ankle-hip, axis=1, keepdims=True)
        out, front = (v-along*(v*along).sum(axis=1, keepdims=True) for v in (knee-hip, tracks["global_rot_mats"][:, 0, :, 2]))
        return np.degrees(np.arctan2((along*np.cross(front, out)).sum(axis=1), (front*out).sum(axis=1)))

    def test_a_knee_does_not_jump_where_planned_steps_begin_or_end(self):
        stand = lambda z: dict(position=[.14, 0, z], yawDegrees=75)  # noqa: E731
        at = lambda frame, z, **more: dict(more, frame=frame, pelvis=dict(position=[0, .95, z]))  # noqa: E731
        for name, poses in dict(
                arrives=[at(0, 0, move="walk"), at(60, 1.5, leftFoot=stand(1.5)), at(120, 1.5)],
                leaves=[at(0, 0, leftFoot=stand(0)), at(40, 0, move="walk", leftFoot=stand(0)), at(100, 1.5), at(120, 1.5)]).items():
            with self.subTest(name):
                turned = self.knee_side(self.author(frames=121, poses=poses)[2], "left")
                self.assertGreater(np.ptp(turned), 30.)            # It does go along with the foot,
                self.assertLess(np.abs(np.diff(turned)).max(), 10.)  # over several frames.

    def test_a_written_knee_holds_until_the_next_key(self):
        foot = lambda *more: dict(position=[.14, .25, .25], yawDegrees=75, **dict(more))  # noqa: E731
        written = foot(("swivelDegrees", 0))
        crossing = dict(position=[.3, .12, .3])
        for name, span, poses in (
                ("after the last key", slice(20, 61), [{"frame": 20, "leftFoot": written}]),
                ("before the first key", slice(0, 21), [{"frame": 0, "leftFoot": written}, {"frame": 20, "leftFoot": written}, {"frame": 60, "leftFoot": foot()}]),
                ("between two keys", slice(10, 51), [{"frame": 10, "leftFoot": written}, {"frame": 50, "leftFoot": written}, {"frame": 60, "leftFoot": foot()}]),
                ("while legs cross", slice(0, 31), [{"frame": 0, "leftFoot": dict(position=[.09, 0, 0], swivelDegrees=0), "rightFoot": dict(position=[-.3, .12, -.3])},
                                                    {"frame": 30, "leftFoot": dict(position=[.09, 0, 0], swivelDegrees=0), "rightFoot": crossing}])):
            with self.subTest(name):
                tracks = self.author(frames=61, poses=poses if poses[0]["frame"] == 0 else [{"frame": 0}, *poses])[2]
                with patch.object(solver.Solver, "follow_feet", lambda self, plans: None), patch.object(solver.Solver, "part_legs", lambda self, plans: None):
                    alone = self.author(frames=61, poses=poses if poses[0]["frame"] == 0 else [{"frame": 0}, *poses])[2]
                np.testing.assert_allclose(self.knee_side(tracks, "left")[span], self.knee_side(alone, "left")[span], atol=.5)

    def test_a_written_knee_counts_at_every_key_of_a_standing_foot(self):
        def knee(*written):
            foot = dict(position=[.14, 0, .05], yawDegrees=75)
            return self.knee_side(self.author(frames=61, poses=[
                dict(frame=f, support=["left-foot@a", "right-foot@b"], pelvis=dict(position=[0, .75, 0]),
                     leftFoot=dict(foot, swivelDegrees=0) if f in written else foot) for f in (0, 30, 60)])[2], "left")
        free, last, middle, every = knee(), knee(60), knee(30), knee(0, 30, 60)
        self.assertGreater(np.abs(free-every).min(), 30.)
        np.testing.assert_allclose(every, every[0], atol=.5)
        np.testing.assert_allclose(last[:31], free[:31], atol=.5)
        np.testing.assert_allclose(last[[60]], every[[60]], atol=.5)
        np.testing.assert_allclose(middle[[0, 30, 60]], [free[0], every[30], free[60]], atol=.5)

    def test_no_part_of_a_leg_is_hidden_by_a_deeper_one(self):
        # The foot is in the box because the request puts it there. The knee must not follow it in.
        poses = [{"frame": 0, "pelvis": {"position": [0, .886, 0]}},
                 {"frame": 30, "pelvis": {"position": [0, .886, 0]}, "leftFoot": {"position": [.198, .15, .257], "yawDegrees": 71.5}}, {"frame": 60}]
        box = [dict(name="box", boxMin=[.281, .121, .144], boxMax=[.681, .706, .515])]

        def leg():
            keys = self.author(frames=61, poses=poses, obstacles=box)[0]["keys"]
            return {row["part"]: row["depthMetres"] for row in keys["clearance"]}
        with patch.object(solver.Solver, "follow_feet", lambda self, plans: None):
            before = leg()
        after = leg()
        self.assertIn("left-foot", before)
        for part, depth in after.items():
            self.assertLessEqual(depth, before.get(part, 0.)+.005, part)

    def legs_alone(self, **args):
        """The same request with the legs that it asks for and nothing of the solver's own."""
        with patch.object(solver.Solver, "follow_feet", lambda self, plans: None), patch.object(solver.Solver, "part_legs", lambda self, plans: None):
            return self.author(**args)

    def test_a_knee_never_fails_a_check_that_passed_without_its_turn(self):
        pose = lambda frame, pelvis, yaw=0, **more: dict(more, frame=frame, pelvis=dict(position=pelvis, yawDegrees=yaw))  # noqa: E731
        foot = lambda place, yaw=None, **more: dict(more, position=place, **({} if yaw is None else {"yawDegrees": yaw}))  # noqa: E731
        cases = {
            # The upper thigh touches first.
            "thigh": dict(frames=61, obstacles=[dict(name="b", boxMin=[.167, .173, .155], boxMax=[.217, .73, .382])], poses=[
                pose(0, [.093, .875, .062], -40, leftFoot=foot([-.079, .308, -.201], 7.8), rightFoot=foot([.043, 0, -.063])),
                pose(54, [.078, .86, .027], rightFoot=foot([-.243, 0, -.044], swivelDegrees=20))]),
            # The knee goes along with the foot, then out of the way of the other leg: two small steps over the limit.
            "two steps": dict(frames=16, obstacles=[dict(name="b", boxMin=[-.614, .35, -.01], boxMax=[-.214, .541, .396])], poses=[
                pose(0, [-.014, .873, .032], leftFoot=foot([-.082, 0, -.011], -15.1), rightFoot=foot([.046, 0, .121], 27.4, swivelDegrees=-15)),
                pose(3, [.018, .898, .017], leftFoot=foot([.235, .318, .05], -21.3, swivelDegrees=-15), ease="decelerate"),
                pose(8, [.056, .882, -.094], rightFoot=foot([-.256, 0, .082], -50)),
                pose(10, [.062, .902, -.081], -40, leftFoot=foot([.236, 0, -.168]), rightFoot=foot([.083, .301, .214]))])}
        for name, args in cases.items():
            with self.subTest(name):
                before, after = self.legs_alone(**args), self.author(**args)
                # The hands hang where they hang, and may brush the box.
                legs = lambda job: [row for row in job[0]["keys"]["clearance"] if row["part"].endswith(("leg", "foot"))]  # noqa: E731
                self.assertEqual(legs(before), [])
                self.assertEqual(legs(after), [])

    def test_a_knee_that_goes_along_stays_above_the_floor(self):
        foot = lambda place, **more: dict(more, position=place)  # noqa: E731
        for name, args in dict(
                side=dict(frames=61, poses=[
                    dict(frame=0, pelvis=dict(position=[.047, .475, .086]), leftFoot=foot([.338, .173, -.053]), rightFoot=foot([-.292, .105, -.287], swivelDegrees=20)),
                    dict(frame=52, pelvis=dict(position=[-.022, .516, -.093], yawDegrees=30), leftFoot=foot([.281, 0, .108], yawDegrees=6.7),
                         rightFoot=foot([-.274, .221, .353], swivelDegrees=0))]),
                # This one is low already and must not get lower.
                low=dict(frames=16, poses=[
                    dict(frame=0, pelvis=dict(position=[.022, .528, -.062], yawDegrees=-40), leftFoot=foot([-.012, 0, -.255], yawDegrees=34.5, pitchDegrees=-15)),
                    dict(frame=5, pelvis=dict(position=[.08, .485, -.037]), rightFoot=foot([-.2, .125, -.022], yawDegrees=-90)),
                    dict(frame=9, pelvis=dict(position=[.062, .492, .042], yawDegrees=-40), leftFoot=foot([.124, 0, -.215]))])).items():
            with self.subTest(name):
                before, after = (tracks["posed_joints"][:, [LEG[side][1] for side in LEG], 1] for *_, tracks in (self.legs_alone(**args), self.author(**args)))
                self.assertTrue((after >= np.minimum(before, .05)-1e-3).all(), (before.min(axis=0), after.min(axis=0)))

    def test_a_knee_does_not_go_into_the_other_leg(self):
        foot = lambda place, **more: dict(more, position=place)  # noqa: E731
        args = dict(frames=10, poses=[
            dict(frame=0, pelvis=dict(position=[.043, .693, .033]), leftFoot=foot([-.049, 0, .199], pitchDegrees=45), rightFoot=foot([.04, .054, .245]), ease="hold"),
            dict(frame=3, pelvis=dict(position=[.085, .645, -.089]), leftFoot=foot([.213, 0, .414], yawDegrees=-17.1), rightFoot=foot([-.15, 0, .167], swivelDegrees=-15))],
            obstacles=[dict(name="b", boxMin=[.148, .448, -.302], boxMax=[.548, .981, .283])])
        # The first pose itself has the shins crossed for two frames. Parting the legs must not add to it.
        alone = self.legs_alone(**args)[2]
        self.assertEqual([row["endFrame"] for row in motion_readback.crossed(alone, SK)], [2])
        self.assertEqual(motion_readback.crossed(self.author(**args)[2], SK, before=alone), [])

    def test_all_turns_of_a_knee_together_have_one_limit(self):
        asked = {}

        def follow(self, plans, done=solver.Solver.follow_feet):
            asked.update(plans)
            done(self, plans)

        def part(self, plans, done=solver.Solver.part_legs):
            done(self, plans)
            for side in plans:
                turned.append(np.degrees(np.abs(plans[side][2]-asked[side][2]).max()))
        foot, turned = (lambda place, yaw, **more: dict(more, position=place, yawDegrees=yaw)), []
        with patch.object(solver.Solver, "follow_feet", follow), patch.object(solver.Solver, "part_legs", part):
            for height in (.5, .7, .9):
                self.author(frames=31, poses=[dict(frame=f, pelvis=dict(position=[0, height, 0]), leftFoot=foot([-.05, .1, z], 80), rightFoot=foot([.05, .1, -z], -80))
                                              for f, z in ((0, .15), (15, 0), (30, -.15))])
        self.assertGreater(max(turned), 20.)
        self.assertLess(max(turned), solver.OUT+.1)

    def test_a_loop_has_no_seam_where_knees_go_along(self):
        ends = dict(pelvis=dict(position=[0, .9, 0]), leftFoot=dict(position=[-.084, .3, .28], yawDegrees=56.4), rightFoot=dict(position=[-.09, 0, 0]))
        tracks = self.author(frames=61, poses=[dict(ends, frame=0), dict(frame=30, leftFoot=dict(position=[.3, .15, -.2], yawDegrees=20)), dict(ends, frame=60)])[2]
        self.assertGreater(np.abs(np.diff(self.knee_side(tracks, "left"))).max(), .5)
        self.assertLess(solver.angles(tracks["local_rot_mats"][[0, -1]]).max(), .1)

    def test_a_knee_written_in_the_air_stays_the_authors_at_the_landing(self):
        args = dict(frames=61, ballistic=[dict(startFrame=15, endFrame=33)], poses=[
            dict(frame=0, pelvis=dict(position=[0, .75, 0])), dict(frame=15, pelvis=dict(position=[0, .95, 0])),
            dict(frame=24, leftFoot=dict(position=[.05, .42, .05], yawDegrees=90, swivelDegrees=-15)),
            dict(frame=33, pelvis=dict(position=[0, .95, .4])), dict(frame=50, pelvis=dict(position=[0, .8, .4]))])
        with patch.object(solver.Solver, "part_legs", lambda self, plans: None):
            own, alone = self.author(**args)[2], self.legs_alone(**args)[2]
        np.testing.assert_allclose(self.knee_side(own, "left")[24:], self.knee_side(alone, "left")[24:], atol=.5)

    def test_the_kept_legs_belong_to_one_request(self):
        still, away = ([dict(frame=0, position=[0, 0, 0]), dict(frame=30, position=[0, 0, z])] for z in (.001, 3.))
        request = lambda one, other: dict(  # noqa: E731
            frames=31, objects=[dict(name=one, keys=still), dict(name=other, keys=away)], obstacles=[dict(name="w", object="a", boxMin=[-.6, 0, -.2], boxMax=[-.17, .4, .12])],
            poses=[{"frame": 0, "leftFoot": {"position": [.09, 0, 0]}, "rightFoot": {"position": [-.3, .12, -.31]}},
                   {"frame": 30, "leftFoot": {"position": [.09, 0, 0]}, "rightFoot": {"position": [.3, .12, .3]}}])
        solver.PARTED.clear()
        alone = self.author(**request("b", "a"))[2]["posed_joints"]
        solver.PARTED.clear()
        self.author(**request("a", "b"))
        np.testing.assert_array_equal(self.author(**request("b", "a"))[2]["posed_joints"], alone)

    def test_the_report_does_not_look_for_a_way_around_again(self):
        poses = [{"frame": 0, "leftFoot": {"position": [.09, 0, 0]}, "rightFoot": {"position": [-.3, .12, -.31]}},
                 {"frame": 30, "leftFoot": {"position": [.09, 0, 0]}, "rightFoot": {"position": [.3, .12, .3]}}]
        raw = solver.Solver.parted
        states = set()

        def unique(body, plans, room):
            # Inside one solve spare_ankles can lift a heel, changing the ankle
            # and the avoidance problem. Snapshot the input before the search.
            inputs = tuple((x.shape, x.dtype.str, x.tobytes()) for side in solver.SIDES
                           for x in (*body.wished[side], *plans[side], *room[side]))
            key = json.dumps(body.args["poses"], sort_keys=True), inputs
            self.assertFalse(key in states, "Identical leg state searched twice")
            states.add(key)
            return raw(body, plans, room)

        # Exercise the last trial even on a busy host. It re-plans after a heel lift.
        with patch("motion_fixes.monotonic", return_value=0.), patch.object(
                solver.Solver, "parted", autospec=True, side_effect=unique) as looked:
            # Rule 6 also solves trial fixes with different knee angles. Each distinct pose
            # list needs its own search, but reading its report must never repeat that search.
            for request in (poses, [poses[0], dict(poses[1], rightFoot={"position": [.3, .12, .29]})]):
                self.author(poses=request)
                searched = [call.args[0].args["poses"] for call in looked.call_args_list]
                self.assertEqual(searched.count(request), 1)
                self.assertEqual(len(states), looked.call_count)
                # A report or repeated solve must never start a second solver
                # for one of those pose lists, even with different heel plans.
                self.assertEqual(len({json.dumps(row, sort_keys=True) for row in searched}),
                                 len({id(call.args[0]) for call in looked.call_args_list}))
        # Far obstacles are not measured.
        far = [dict(name=f"b{k}", boxMin=[3+k, 0, 0], boxMax=[3.5+k, 1, 1]) for k in range(3)]
        with patch.object(solver.Solver, "in_boxes", autospec=True, side_effect=solver.Solver.in_boxes) as measured:
            self.author(poses=poses, obstacles=far)
            self.assertTrue(measured.called)
            self.assertFalse(any(call.args[2] for call in measured.call_args_list))

    def test_a_swinging_leg_goes_around_the_standing_one(self):
        def swing(first, last):
            return [{"frame": f, "support": ["left-foot@a"], "leftFoot": {"position": [.09, 0, 0]}, "rightFoot": {"position": place}} for f, place in ((0, first), (30, last))]
        # From behind the standing foot to just past it: straight on goes through the shin, and neither end stands crossed.
        poses = swing([0., .12, -.35], [.15, .12, .3])
        with patch.object(solver.Solver, "part_legs", lambda self, plans: None):
            _, _, through = self.author(poses=poses)
        result, _, around = self.author(poses=poses)
        depth = lambda tracks: max([row["metres"] for row in motion_readback.crossed(tracks, SK)], default=0.)  # noqa: E731
        self.assertGreater(depth(through), .03)
        self.assertLess(depth(around), .5*depth(through))
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        # What the request names stays: the standing foot always, the other one at its keys.
        for side, frames in (("left", range(31)), ("right", (0, 30))):
            moved = solver.points(around, SK, side+"-foot")-solver.points(through, SK, side+"-foot")
            self.assertLess(np.abs(moved[list(frames)]).max(), 1e-4, side)
        self.assertEqual(motion_readback.legs_through(around, SK), [])
        # Standing cross-legged this far out has one thigh in the other even when held still. The solver leaves it so: its quick look at two thighs lets
        # them give way more than the skin does, though the standing knee turned out by 30 degrees would free them. Until it does, the take fails and says so.
        result, _, crossed = self.author(poses=swing([-.3, .12, -.3], [.3, .12, .3]))
        self.assertGreaterEqual(max(row["depthMetres"] for row in motion_readback.legs_through(crossed, SK)), .02)
        self.assertFalse(result["keys"]["passed"])
        self.assertRegex(result["keys"]["warnings"][0], r"^The (left|right) thigh is 0\.\d\d m inside the (left|right) thigh at frame \d+ .*The take fails for it\.$")

    def test_two_feet_step_one_after_the_other(self):
        result, _, tracks = self.author(frames=41, poses=[
            {"frame": 0}, {"frame": 40, "pose": {"preset": "stand"}, "pelvis": {"position": [.1, 1, .5]}}])
        feet = [solver.points(tracks, SK, side+"-foot") for side in LEG]
        speed = [np.linalg.norm(np.gradient(foot, axis=0), axis=1)*30 for foot in feet]
        self.assertFalse(((speed[0] > .5) & (speed[1] > .5)).any())
        self.assertGreater(min(foot[:, 1].max() for foot in feet), .04)
        self.assertGreaterEqual(result["keys"]["minFootHeightMetres"], -.002)
        long = self.author(frames=41, poses=[
            {"frame": 0}, {"frame": 40, "pose": {"preset": "stand"}, "pelvis": {"position": [0, 1, 1.4]}}])
        self.assertIn("in one step", " ".join(long[0]["keys"]["warnings"]))

    def test_contact_labels_are_pinned_or_measured(self):
        box = dict(name="box", keys=[dict(frame=0, position=[0, .3, .45]), dict(frame=40, position=[0, .3, .45]),
                                     dict(frame=59, position=[0, .3, .6])])
        _, data, _ = self.author(
            frames=60, objects=[box],
            poses=[{"frame": 0}, {"frame": 20, "rightFoot": {"space": "box", "position": [-.12, 0, 0]}}],
            contacts=[dict(joint="right-foot", startFrame=20, endFrame=60, object="box"),
                      dict(joint="left-foot", startFrame=0, endFrame=60)])
        labels = data["foot_contacts"]
        half = labels.shape[1]//2
        self.assertTrue(labels[1:59, 0].all())
        self.assertFalse(labels[9:17, half].any())
        # A raised floor is support while it stands still. A moving one is not a planted foot.
        self.assertTrue(labels[22:39, half].all())
        self.assertFalse(labels[46:54, half].any())
        seated = self.author(frames=20, poses=[
            {"frame": 0, "pose": {"preset": "seated"}, "leftFoot": {"position": [.1, .5, .6]},
             "rightFoot": {"position": [-.1, .5, .6]}}])
        self.assertFalse(seated[1]["foot_contacts"].any())
        self.assertTrue(seated[0]["keys"]["passed"])

    def test_a_take_that_2_2_made_on_a_fast_clip_is_still_right(self):
        """2.2 read 61 frames at 60 per second as 30, one too few. What it made is checked as it was made."""
        _, clip, _ = self.author(frames=61, layers=dict(alive=0), poses=[dict(frame=0), dict(frame=30, rightHand=dict(position=[-.2, 1.2, .4])), dict(frame=60)])
        np.savez(self.home/"inbox/fast.npz", local_rot_mats=clip["local_rot_mats"], root_positions=clip["root_positions"])
        args = dict(base=dict(source="inbox/fast.npz", sourceFps=60), layers=dict(alive=0), poses=[dict(frame=15, leftHand=dict(position=[.2, 1.2, .4]))])
        with compose.short_ends():
            older, before, _ = self.author(**args)
        newer, after, _ = self.author(**args)
        self.assertEqual((len(before["root_positions"]), len(after["root_positions"])), (30, 31))
        args = motion_keys.prepared(plugin.typed_arguments(args, plugin.TOOLS["motion_keyframe"]["inputSchema"]))
        for data, result in ((before, older), (after, newer)):
            self.assertEqual(motion_keys.verify(data, args, result)["passed"], result["keys"]["passed"])
        # The report says how many frames of the base were left out, so a request that names its length depends on it as well.
        for frames in (31, 30, 29, 20):
            asked = dict(args, frames=frames)
            _, data, _ = made = self.author(**asked)
            motion_keys.verify(data, asked, made[0], new=True)
            if frames < 31:
                with compose.short_ends():
                    result, data, _ = self.author(**asked)
                motion_keys.verify(data, asked, result)
                if frames < 30:
                    with self.assertRaisesRegex(ValueError, "does not match"):
                        motion_keys.verify(data, asked, result, new=True)
        with self.assertRaises(ValueError):
            motion_keys.verify({key: value[:-1] if len(value) == 31 else value for key, value in after.items()}, args, newer)

    def test_base_stays_bit_identical_outside_the_edit(self):
        source, r, p = self.walk()
        result, data, tracks = self.author(
            base=dict(source=source, blendFrames=10), layers=dict(breath={}, settle=True),
            poses=[{"frame": 25, "rightHand": {"position": [-.35, 1.2, .9]}},
                   {"frame": 35, "rightHand": {"position": [-.35, 1.25, 1.0]}}])
        self.assertEqual((result["frames"], result["keys"]["passed"]), (60, True), result["keys"])
        out = data["local_rot_mats"]
        outside = np.r_[0:15, 46:60]
        np.testing.assert_array_equal(out[outside], r[outside])
        rest = np.r_[0, 11:39, 67:77]
        np.testing.assert_array_equal(out[:, rest], r[:, rest])
        np.testing.assert_array_equal(data["root_positions"], p)
        self.assertGreater(np.abs(out[30, 40]-r[30, 40]).max(), .1)
        self.assertLess(rotation_steps(tracks["local_rot_mats"]).max(), 20.)
        self.assertEqual(result["clips"][0]["source"], source)
        # A pelvis edit keeps both feet on the path they had.
        _, _, moved = self.author(base=dict(source=source),
                                  poses=[{"frame": 30, "pelvis": {"position": [.06, .9, .6]}}])
        original = pose_tracks(r.astype(float), p.astype(float), SK, 30)["posed_joints"]
        for side in LEG:
            ankle = LEG[side][2]
            np.testing.assert_allclose(moved["posed_joints"][:, ankle], original[:, ankle], atol=.012)
        np.testing.assert_allclose(moved["root_positions"][30], [.06, .9, .6], atol=1e-5)

    def test_an_approved_frame_can_supply_the_joint_angles(self):
        source, r, p = self.walk()
        _, _, tracks = self.author(poses=[
            {"frame": 0},
            {"frame": 20, "pose": {"source": source, "frame": 12}, "pelvis": {"position": [.3, .95, 0], "yawDegrees": 90}},
            {"frame": 30, "pose": {"source": source, "frame": 40, "bodyPart": "right-arm"}}])
        local = tracks["local_rot_mats"]
        for j in (1, 12, 13, 40, 41):
            np.testing.assert_allclose(local[20, j], r[12, j], atol=1e-5)
        np.testing.assert_allclose(local[30, 41], r[40, 41], atol=1e-5)
        np.testing.assert_allclose(local[30, 13], r[12, 13], atol=1e-5)
        np.testing.assert_allclose(tracks["root_positions"][20], [.3, .95, 0], atol=.05)
        np.testing.assert_allclose(tracks["global_rot_mats"][20, 0, :, 2], [1, 0, 0], atol=1e-5)
        with self.assertRaisesRegex(ValueError, r"poses\[1\]\.pose\.frame is 400, the source has 60 frames"):
            self.author(poses=[{"frame": 0}, {"frame": 5, "pose": {"source": source, "frame": 400}}])
        robot, _, _ = self.walk(joints=34)
        with self.assertRaisesRegex(ValueError, "G1 robot"):
            self.author(poses=[{"frame": 0}], frames=10, base=dict(source=robot))

    def test_support_holds_a_part_until_a_pose_moves_it(self):
        both = ["left-foot@ground", "right-foot@ground"]
        poses = [{"frame": 0, "name": "Stand", "support": both},
                 {"frame": 20, "name": "Weight left", "support": ["left-foot@ground"],
                  "pelvis": {"position": [.08, .95, .1]}},
                 {"frame": 40, "support": ["left-foot@ground", "pelvis"], "pelvis": {"position": [.1, .9, .1]},
                  "rightFoot": {"position": [-.1, 0, .4]}},
                 {"frame": 60, "support": [*both, "pelvis"], "leftFoot": {"position": [.1, 0, .5]}},
                 {"frame": 80, "pelvis": {"position": [0, 1, .5]}}]
        result, data, tracks = self.author(poses=poses)
        rows = [(c["joint"], c["startFrame"], c["endFrame"], c["declared"]) for c in result["keys"]["contacts"]]
        self.assertEqual(rows, [("left-foot", 0, 41, "support")])
        self.assertTrue(result["keys"]["passed"])
        foot = solver.points(tracks, SK, "left-foot")
        self.assertLess(np.linalg.norm(foot[:41]-foot[0], axis=1).max(), .002)
        self.assertGreater(foot[60, 2]-foot[40, 2], .4)
        self.assertTrue(data["foot_contacts"][:40, 0].all())
        self.assertLess(np.ptp(tracks["root_positions"][40:61], axis=0).max(), .002)
        self.assertEqual(result["keys"]["poses"][0], dict(frame=0, name="Stand", support=both))
        # The explicit window decides, even where support says more.
        result, _, _ = self.author(poses=poses[:3], contacts=[dict(joint="left-foot", startFrame=0, endFrame=10)])
        rows = [(c["startFrame"], c["endFrame"], c["declared"]) for c in result["keys"]["contacts"]]
        self.assertEqual(rows, [(0, 10, "contact"), (20, 41, "support")])

    def test_offsets_arrive_late_but_never_at_a_contact(self):
        args = dict(frames=60, poses=[
            {"frame": 0}, {"frame": 20, "spine": {"leanDegrees": 30}, "rightHand": {"position": [-.3, 1.1, .6]}},
            {"frame": 50, "spine": {"leanDegrees": 0}, "rightHand": {"position": [-.4, 1.3, .4]}}])
        plain = self.author(**args)
        late = self.author(**args, offsets=[dict(part="spine", frames=3), dict(part="right-arm", frames=3)])
        lean = [np.degrees(np.arcsin(tracks["global_rot_mats"][:, 3, 2, 1])) for tracks in (plain[2], late[2])]
        self.assertGreater(lean[0][12]-lean[1][12], 1.)
        self.assertLess(np.abs(lean[0][14]-lean[1][17]), 1.5)
        self.assertTrue(late[0]["keys"]["passed"], late[0]["keys"])
        hands = [solver.points(tracks, SK, "right-hand") for tracks in (plain[2], late[2])]
        self.assertGreater(np.linalg.norm(hands[0][32]-hands[1][32]), .003)

    def test_layers_breathe_without_moving_contacts(self):
        args = dict(frames=180, poses=[{"frame": 0, "leftHand": {"position": [.3, 1.1, .45]}}],
                    contacts=[dict(joint="left-hand", startFrame=0, endFrame=180)])
        still = self.author(**args)
        alive = self.author(**args, layers=dict(breath=dict(amplitudeDegrees=2, periodSeconds=3)))
        self.assertLess(rotation_steps(still[2]["local_rot_mats"]).max(), 1e-3)
        chest = alive[2]["global_rot_mats"][:, 3]
        self.assertTrue(1. < np.degrees(Rotation.from_matrix(chest[0].T @ chest).magnitude()).max() < 3.)
        self.assertTrue(alive[0]["keys"]["passed"])
        np.testing.assert_array_equal(still[1]["root_positions"], alive[1]["root_positions"])
        _, _, tracks = self.author(frames=60, layers=dict(settle=True), poses=[
            {"frame": 0}, {"frame": 15, "spine": {"leanDegrees": 30}}])
        lean = np.degrees(np.arcsin(tracks["global_rot_mats"][:, 3, 2, 1]))
        self.assertAlmostEqual(lean[15], 30., delta=.2)
        self.assertTrue(.2 < lean[15:].max()-30. < 2.)
        self.assertAlmostEqual(lean[-1], 30., delta=.1)

    def test_same_request_gives_the_same_bytes(self):
        door = dict(name="door", origin=[.2, 0, .9], keys=[dict(frame=10, degrees=0), dict(frame=40, degrees=-45)])
        args = dict(frames=50, objects=[door], layers=dict(breath={}, settle=True),
                    poses=[{"frame": 0, "pose": {"preset": "relaxed"}},
                           {"frame": 10, "leftHand": {"space": "door", "position": [0, 1.1, -.45]}},
                           {"frame": 45, "pose": {"preset": "seated"}}])
        before = copy.deepcopy(args)
        first, second = self.author(**args), self.author(**args)
        self.assertEqual(args, before)
        for key, value in first[1].items():
            self.assertEqual(value.tobytes(), second[1][key].tobytes(), key)
        for result in (first[0], second[0]):
            for name in ("pins", "fewerPins"):                # Both name the job.
                result["keys"].pop(name)
        self.assertEqual(first[0], second[0])


class ContractTests(KeyTests):
    def test_notes_of_the_plan_are_accepted_and_change_nothing(self):
        bare = [{"frame": 0}, {"frame": 20, "leftHand": {"position": [.3, 1.2, .4]}}, {"frame": 29}]
        told = [dict(p, role="contact", purpose="Why this pose is here. "*8, name="What it shows, in a whole sentence. "*4) for p in bare]
        (one, a, _), (two, b, _) = self.author(poses=bare), self.author(poses=told)
        np.testing.assert_array_equal(a["local_rot_mats"], b["local_rot_mats"])
        self.assertEqual(one["keys"]["passed"], two["keys"]["passed"])

    def refuse(self, message, **args):
        with patch.object(plugin.subprocess, "Popen") as spawn, self.assertRaisesRegex(ValueError, message) as caught:
            plugin.call("motion_keyframe", args)
        self.assertLess(len(str(caught.exception)), 420)
        self.assertFalse(spawn.called)
        self.assertEqual(list((self.home / "jobs").iterdir()), [])

    def test_malformed_requests_get_one_actionable_line(self):
        hand, start = {"position": [0, 1, .4]}, [{"frame": 0}]
        still = [dict(frame=0, degrees=0)]

        def foot(a, b):
            return dict(joint="left-foot", startFrame=a, endFrame=b)
        for message, args in (
                (r"^poses\[1\]\.leftHand: Unknown field pos\. Allowed: position, anchor, offset, hover, space",
                 dict(poses=[{"frame": 0}, {"frame": 9, "leftHand": {"pos": [0, 1, 0]}}])),
                (r"^poses\[1\]: Unknown field contacts\. Contacts of a pose are for motion_plan", dict(poses=[{"frame": 0}, {"frame": 9, "contacts": []}])),
                (r"^request: poses is missing\. Write the key poses", {}),
                (r"^poses\[1\]: Unknown field rolle\. Allowed: frame, name", dict(poses=[{"frame": 0}, {"frame": 9, "rolle": "contact"}])),
                (r"poses\[1\]\.frame is 5\. Frames must increase", dict(poses=[{"frame": 5}, {"frame": 5}])),
                # One past the end is read as the end, and lookAt wins over angles (motion_slips). What could mean two things is refused.
                (r"poses\[1\]\.frame is 61 but the clip has 60 frames \(0 to 59\)",
                 dict(frames=60, poses=[{"frame": 0}, {"frame": 61}])),
                (r"poses\[0\]\.leftHand\.space is 'door'.*\(box\)",
                 dict(frames=9, poses=[{"frame": 0, "leftHand": dict(hand, space="door")}],
                      objects=[dict(name="box", keys=still)])),
                (r"poses\[0\]\.leftHand\.palm needs position",
                 dict(frames=9, poses=[{"frame": 0, "leftHand": {"palm": "down"}}])),
                (r"Y is up", dict(frames=9, poses=[{"frame": 0, "pelvis": {"position": [0, -.2, 1]}}])),
                (r"frames must be at least 2", dict(poses=start)),
                (r"objects\[0\]\.name 'world' is reserved",
                 dict(frames=9, poses=start, objects=[dict(name="world", keys=still)])),
                (r"contacts\[0\]\.endFrame is 30, the largest allowed value is 20",
                 dict(frames=20, poses=start, contacts=[foot(0, 30)])),
                (r"contacts\[1\] overlaps contacts\[0\] on left-foot",
                 dict(frames=40, poses=start, contacts=[foot(0, 20), foot(10, 30)])),
                (r"holds left-foot on the ground during the flight 10 to 20",
                 dict(frames=40, poses=start, ballistic=[dict(startFrame=10, endFrame=20)], contacts=[foot(0, 20)])),
                (r"poses\[0\]\.pose needs either preset or source", dict(frames=9, poses=[{"frame": 0, "pose": {}}])),
                (r"poses\[0\]\.support\[0\]", dict(frames=9, poses=[{"frame": 0, "support": ["tail@ground"]}])),
                (r"not a path inside the studio", dict(frames=9, poses=[{"frame": 0, "pose": {"source": "../a.npz"}}]))):
            with self.subTest(message):
                self.refuse(message, **args)
        with self.assertRaises(ValidationError) as caught:
            validate(dict(poses=[{"frame": 0, "ease": "bouncy"}]), plugin.TOOLS["motion_keyframe"]["inputSchema"])
        self.assertEqual(motion_keys.explain(caught.exception), "poses[0].ease: 'bouncy' is not one of "
                         "['smooth', 'hold', 'linear', 'accelerate', 'decelerate']")

    def test_each_finger_bends_alone(self):
        """Names keep their exact values. A number or three per finger decide the others, smoothly from pose to pose."""
        for side, spec in solver.SIDES.items():
            for shape in motion_keys.FINGERS:
                named = solver.finger_pose(side, shape)
                for same in (shape, {"shape": shape}, dict({"shape": shape}, spread=0)):
                    np.testing.assert_array_equal(solver.finger_joints(side, same), named)
            relaxed = solver.finger_pose(side, "relaxed")
            hand = solver.finger_joints(side, {"index": 0, "middle": [0, 1, 1]})
            changed = {NAMES[spec["fingers"][k]][len(side)+4:-1] for k in np.flatnonzero(np.abs(hand-relaxed).max(axis=(1, 2)))}
            self.assertEqual(changed, {"Index", "Middle"})
        shapes = ["relaxed", {"thumb": .3, "index": 0, "middle": 1, "ring": 1, "pinky": .8, "spread": .5}, "grip",
                  dict.fromkeys(motion_keys.DIGITS, 1), {"index": -.3, "thumb": [0, .5, 1]}, "open", {}]
        _, data, _ = self.author(poses=[dict(frame=12*i, leftHand=dict(fingers=s), rightHand=dict(fingers=s)) for i, s in enumerate(shapes)])
        local, mirror = data["local_rot_mats"].astype(float), np.diag([-1., 1., 1.])
        hands = [local[:, list(solver.SIDES[side]["fingers"])] for side in ("left", "right")]
        for i, shape in enumerate(shapes):
            for hand, side in zip(hands, ("left", "right")):
                np.testing.assert_allclose(hand[12*i], solver.finger_joints(side, shape), atol=2e-6)
        # A closing finger takes 12 frames for at most 110 degrees: no step stands out, and it never overshoots.
        for hand in hands:
            steps = rotation_steps(hand)
            self.assertLess(steps.max(), 1.6*110/12)
            self.assertLess(np.abs(np.diff(steps, axis=0)).max(), 6.)
        np.testing.assert_allclose(mirror @ hands[0][36] @ mirror, hands[1][36], atol=1e-6)

    def tips(self, spec, side="left"):
        """Joints of one hand in metres from the wrist: base, knuckles and the tip of each finger."""
        hand = NAMES.index(side.capitalize()+"Hand")
        local, rest, parents = solver.finger_joints(side, spec), SK.neutral_joints.numpy().astype(float), SK.joint_parents.tolist()
        world, at = {hand: np.eye(3)}, {hand: np.zeros(3)}
        for k, j in enumerate(solver.SIDES[side]["fingers"]):
            world[j], at[j] = world[parents[j]] @ local[k], at[parents[j]]+world[parents[j]] @ (rest[j]-rest[parents[j]])
        return {d: np.array([at[j] for j in at if NAMES[j].startswith(f"{side.capitalize()}Hand{d.capitalize()}")]) for d in motion_keys.DIGITS}

    def test_a_fist_closes_under_the_thumb_and_a_pinch_meets(self):
        for side, s in (("left", 1.), ("right", -1.)):
            fist = self.tips(dict.fromkeys(motion_keys.DIGITS, 1), side)
            for digit in motion_keys.DIGITS[1:]:
                base, knuckle, middle, end, tip = fist[digit]
                # The tips turn back to the palm, which is 0.02 m below the wrist.
                self.assertLess(s*tip[0], s*knuckle[0]-.015, digit)
                self.assertTrue(-.045 < tip[1] < -.012, (digit, tip))
            thumb, index, long = (fist[d] for d in ("thumb", "index", "middle"))
            # Its end lies outside of the bent fingers, across the index and towards the middle finger.
            self.assertLess(thumb[-1][1], long[2:4, 1].mean()-.012)
            self.assertLess(thumb[-1][2], index[2][2])
            self.assertTrue(s*long[3][0]-.01 < s*thumb[-1][0] < s*long[2][0]+.01)
            pinch = self.tips({"thumb": .6, "index": .6}, side)
            self.assertLess(np.linalg.norm(pinch["thumb"][-1]-pinch["index"][-1]), .01)
            flat, wide = self.tips(dict.fromkeys(motion_keys.DIGITS, 0), side), self.tips(dict(dict.fromkeys(motion_keys.DIGITS, 0), spread=1), side)

            def between(hand, *pair):
                a, b = (hand[d][-1]-hand[d][1] for d in pair)
                return np.degrees(np.arccos(a @ b/np.linalg.norm(a)/np.linalg.norm(b)))
            self.assertLess(between(flat, "index", "pinky"), 6.)
            self.assertTrue(40 < between(wide, "index", "pinky") < 50)
            self.assertGreater(between(wide, "thumb", "index"), 45.)
            # The thumb never lies inside the index on its way.
            for curl in np.linspace(0, 1, 11):
                hand = self.tips(dict.fromkeys(motion_keys.DIGITS, float(curl)), side)
                self.assertGreater(min(np.linalg.norm(a-b) for a in np.linspace(*hand["thumb"][-2:], 9) for k in (1, 2, 3)
                                       for b in np.linspace(*hand["index"][k:k+2], 9)), .006, curl)

    def test_fingers_are_refused_in_one_line(self):
        for fingers, message in (("fist", r"^poses\[0\]\.leftHand\.fingers: 'fist' is not one of"), ({"thump": 1}, r"fingers: Unknown field thump\. Allowed: shape, thumb"),
                                 ({"index": 1.4}, r"fingers\.index: 1\.4 is greater than the maximum of 1"), ({"index": [0, 1]}, r"fingers\.index: has 2 items, at least 3"),
                                 ({"ring": [0, 1, -2]}, r"fingers\.ring\[2\]: -2 is less than the minimum"), ({"spread": -1}, r"fingers\.spread: -1"),
                                 ({"index": "bent"}, r"fingers\.index: 'bent' is not number or array"), ({"thump": 1, "spread": 2}, r"fingers(\.spread: 2|: Unknown field thump)"),
                                 (3, r"fingers: 3 is not string or object")):
            with self.subTest(message):
                self.refuse(message, poses=[{"frame": 0, "leftHand": {"fingers": fingers}}], frames=9)

    def test_a_closed_hand_holds_however_it_is_written(self):
        from motion_readback import _closed
        for fingers, closed in (("grip", True), ("relaxed", False), ("point", False), (dict.fromkeys(motion_keys.DIGITS, 1), True), ({"index": 1, "thumb": 1}, False),
                                ({"shape": "grip", "thumb": .8}, True), ({"middle": [0, 1, 1], "ring": [0, 1, 1], "pinky": [0, 1, 1]}, True), ({"shape": "open"}, False), ({"shape": "point"}, False)):
            self.assertEqual(_closed(fingers), closed, fingers)

    def run_job(self, **request):
        """Admission in the server, then the real worker body in this process."""
        with patch.object(plugin.subprocess, "Popen", return_value=SimpleNamespace(pid=os.getpid())):
            job = self.home / "jobs" / plugin.call("motion_keyframe", request)["id"]
        with redirect_stderr(io.StringIO()):
            engine.work(job)
        return job, plugin.call("kimodo_status", dict(id=job.name))

    def test_receipt_binds_sources_and_flags_a_missed_contact(self):
        source, _, _ = self.walk()
        digest = link.sha256(self.home / source)
        # The wheel is 0.9 m ahead of a standing body: delivered, measured, and not passed.
        args = dict(frames=40, idempotencyKey="a"*32, expectedSources={source: digest},
                    poses=[{"frame": 0, "pose": {"source": source, "frame": 3}},
                           {"frame": 20, "leftHand": {"position": [.3, 1.2, 1.1]}}],
                    contacts=[dict(joint="left-hand", startFrame=20, endFrame=40)])
        schema = Draft202012Validator(json.loads(
            (Path(__file__).resolve().parents[1] / "docs/ruyi-hyperlink-v1.schema.json").read_text("utf8")))
        job, status = self.run_job(**args)
        self.assertEqual(status["state"], "done", status)
        manifest = status["rlink"]
        schema.validate(manifest)
        self.assertEqual((manifest["operation"], manifest["sourceHashes"]), ("motion_keyframe", {source: digest}))
        self.assertIn(manifest["timing"]["lane"], ("cpu", "serial"))
        self.assertIn(dict(name="effector_targets", status="failed"), manifest["checks"])
        self.assertFalse(status["result"]["keys"]["passed"])
        self.assertEqual(status["files"], [f"jobs/{job.name}/{name}" for name in ("edit.json", "face.json", "motion.npz", "view.json")])
        master = next(a for a in manifest["artifacts"] if a["role"] == "master")
        self.assertEqual((master["joints"], master["frames"], master["fidelity"], master["keys"]["failedContacts"]),
                         (77, 40, "untracked", 1))
        scoped = plugin.call("kimodo_status", dict(id=job.name, scope="masters"))
        schema.validate(scoped["rlink"])
        self.assertIn(dict(name="effector_targets", status="failed"), scoped["rlink"]["checks"])
        accepted = source_manifest(master["path"], {master["path"]: master["sha256"]}, self.home)
        self.assertEqual(accepted[master["path"]], master["sha256"])
        self.assertEqual(plugin.call("motion_keyframe", args)["state"], "done")
        with self.assertRaisesRegex(ValueError, "conflict"):
            plugin.call("motion_keyframe", dict(args, frames=41))
        # An estimated pose keeps its label, and a replaced source never reaches the solver.
        with patch.object(link, "source_fidelity", return_value="contains_estimated_pose"):
            _, status = self.run_job(**dict(args, idempotencyKey="b"*32))
        self.assertIn("contains_estimated_pose", [a.get("fidelity") for a in status["rlink"]["artifacts"]])
        for expected, error in (({"inbox/other.npz": digest}, "undeclared source"),
                                ({source: "0"*64}, "Source version changed")):
            with self.assertRaisesRegex(ValueError, error):
                self.run_job(**dict(args, idempotencyKey="c"*32, expectedSources=expected))
        with (job / "motion.npz").open("ab") as stream:
            stream.write(b"x")
        self.assertEqual(plugin.call("kimodo_status", dict(id=job.name))["code"], "motion.artifact_changed")

    def test_legs_out_of_reach_fail_the_receipt_without_a_target(self):
        far = [{"frame": 0}, {"frame": 39, "pelvis": {"position": [0, 1, 2.5]}}]
        job, status = self.run_job(poses=far)
        self.assertEqual(status["state"], "done", status)
        keys = status["result"]["keys"]
        self.assertFalse(keys["passed"] or keys["targets"] or keys["contacts"])
        self.assertIn(dict(name="limb_reach", status="failed"), status["rlink"]["checks"])
        Draft202012Validator(json.loads((Path(__file__).resolve().parents[1] / "docs/ruyi-hyperlink-v1.schema.json")
                                        .read_text("utf8"))).validate(status["rlink"])
        self.assertIn(dict(name="limb_reach", status="failed"),
                      plugin.call("kimodo_status", dict(id=job.name, scope="masters"))["rlink"]["checks"])
        # The asked places may be right while a leg is not.
        hand = [{**far[0], "leftHand": {"position": [.3, 1.1, .4]}}, far[1]]
        _, status = self.run_job(poses=hand)
        checks = {c["name"]: c["status"] for c in status["rlink"]["checks"]}
        self.assertEqual((checks["effector_targets"], checks["limb_reach"]), ("passed", "failed"))
        result, data, _ = self.author(poses=far)
        self.assertEqual(motion_keys.verify(data, dict(poses=far), result)["outOfReach"], 2)
        result["keys"]["passed"] = True
        with self.assertRaisesRegex(ValueError, "disagrees"):
            motion_keys.verify(data, dict(poses=far), result)

    def test_a_draft_is_quick_and_never_passes(self):
        table = dict(name="table", boxMin=[-1, 0, .2], boxMax=[1, .9, 1])
        poses = [{"frame": 0}, {"frame": 30, "rightHand": {"position": [-.2, 1.1, .4]}, "name": "reaches"}, {"frame": 59}]
        args = dict(poses=poses, obstacles=[table], layers=dict(alive=.6), draft=True)
        with patch.object(motion_keys, "overlaps", side_effect=AssertionError("measured")), patch.object(motion_keys, "crowded", side_effect=AssertionError("another round")):
            job, status = self.run_job(**args)
        self.assertEqual(status["state"], "done", status)
        keys = status["result"]["keys"]
        self.assertEqual((keys["draft"], keys["passed"]), (True, False))
        self.assertIn("draft", keys["warnings"][0])
        self.assertFalse({"interaction", "clearance", "pins", "fewerPins"} & keys.keys())
        self.assertEqual([row["name"] for row in keys["body"] if "name" in row] or ["reaches"], ["reaches"])
        checks = {c["name"]: c["status"] for c in status["rlink"]["checks"]}
        self.assertEqual({checks[name] for name in ("effector_targets", "limb_reach", "body_clearance")}, {"not_verified"})
        Draft202012Validator(json.loads((Path(__file__).resolve().parents[1] / "docs/ruyi-hyperlink-v1.schema.json").read_text("utf8"))).validate(status["rlink"])
        self.assertTrue(link.capabilities()["capabilities"]["draft"])
        # The same solve as the first one of the take, on the same file layout.
        data = engine.arrays(job/"motion.npz")
        whole = dict(plugin.read(job/"request.json")["args"])
        stepped, _, sourced = motion_keys.walked(whole, None, 60)
        np.testing.assert_allclose(data["local_rot_mats"][:, 20], solver.solve(stepped, None, 60, sourced)[0][:, 20], atol=1e-6)
        # Nobody can turn it into a take by hand, and no take into a draft.
        for change in (dict(passed=True), dict(draft=False), dict(warnings=[]), dict(targets=[dict(passed=True)])):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "[Dd]raft|disagrees|match"):
                motion_keys.verify(data, whole, dict(keys=dict(keys, **change)))
        with self.assertRaisesRegex(ValueError, "Draft does not match"):
            motion_keys.verify(data, {k: v for k, v in whole.items() if k != "draft"}, dict(keys=keys))
        for extra in ("unreal", "blender", "glb"):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, f"Leave out {extra}"):
                motion_keys.validate(dict(poses=poses, draft=True, **{extra: True}))
        motion_keys.validate(dict(poses=poses, draft=False, glb=True))

    def test_a_job_without_sources_is_a_native_master(self):
        _, status = self.run_job(poses=[{"frame": 0}, {"frame": 20, "pose": {"preset": "seated"}}], unreal=True)
        self.assertEqual(status["state"], "done", status)
        self.assertEqual({Path(f).name for f in status["files"]},
                         {"motion.npz", "view.json", "face.json", "edit.json", "motion.ue.json", "Import_Ruyi.py"})
        master = next(a for a in status["rlink"]["artifacts"] if a["role"] == "master")
        self.assertEqual((master["fidelity"], status["rlink"]["sourceHashes"]), ("native_skeleton", {}))
        self.assertNotIn("effector_targets", [c["name"] for c in status["rlink"]["checks"]])
        self.assertIn(dict(name="limb_reach", status="passed"), status["rlink"]["checks"])
        self.assertEqual(status["rlink"]["timeline"]["ranges"], [])

    def test_documented_example_runs_as_written(self):
        guide = Path(__file__).with_name("MOTION_2.md").read_text("utf8")
        section = guide.split("## 从关键姿态制作动作\n")[1].split("\n## ")[0]
        blocks = [json.loads(block.split("```")[0]) for block in section.split("```json\n")[1:]]
        has = lambda *keys: next(row for row in blocks if set(keys) <= row.keys())  # noqa: E731
        example, door, others, blow, ball, hybrid, onward = blocks[0], has("kits", "poses"), has("example"), has("hit"), has("flights"), has("segments"), has("continues")
        self.assertEqual(len(blocks), 7)
        validate(onward, plugin.TOOLS["motion_keyframe"]["inputSchema"])
        keys = self.author(**example)[0]["keys"]
        self.assertTrue(keys["passed"], keys)
        self.assertEqual(keys["warnings"], [])
        self.assertEqual([row["name"] for row in keys["poses"]], [row["name"] for row in example["poses"]])
        # The hand-off in the guide is what the report suggests, apart from the job id and the text.
        self.assertEqual(hybrid["pins"][0]["frames"], keys["fewerPins"][0]["frames"])
        self.assertEqual([row["seconds"] for row in hybrid["segments"]], [row["seconds"] for row in keys["segments"]])
        keys = self.author(**door)[0]["keys"]
        self.assertTrue(keys["passed"], keys["warnings"])
        self.assertEqual((keys["parts"][0]["by"], keys["parts"][0].get("flags")), ("left-hand", None))
        validate(others, plugin.TOOLS["motion_fit"]["inputSchema"])
        motion_fit.validate(others, plugin.TOOLS["motion_keyframe"]["inputSchema"], motion_keys.validate)
        # The two rows of a request fit into one that is otherwise simple.
        plain = dict(frames=100, poses=[dict(frame=0), dict(frame=30, rightHand=dict(position=[-.3, 1.2, .4])), blow, dict(frame=99)])
        validate(dict(plain, objects=[ball]), plugin.TOOLS["motion_keyframe"]["inputSchema"])
        motion_keys.validate(plain, 100)
        motion_keys.validate(dict(frames=100, poses=[dict(frame=0), dict(frame=99)], objects=[ball]), 100)

    def test_a_contact_between_two_poses_is_on_time_whatever_an_accent_does(self):
        """An accent changes the time between two poses. A contact that begins there still finds the hand in its place."""
        goal, both = [-.25, 1.15, .42], ["left-foot@ground", "right-foot@ground"]
        result, _, tracks = self.author(frames=60, contacts=[dict(joint="right-hand", startFrame=24, endFrame=40)], poses=[
            dict(frame=0, support=both), dict(frame=15, support=both, leftHand=dict(position=[.2, 1.3, .45]), accent=.8),
            dict(frame=32, support=both, rightHand=dict(position=goal)), dict(frame=59, support=both)])
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        self.assertLess(np.abs(solver.points(tracks, SK, "right-hand")[24:40]-goal).max(), .002)

    def test_a_hand_support_starts_where_the_pose_puts_the_hand(self):
        """At the first frame of the support the hand is still under way. A little nearer or farther must not change where it stands."""
        both = ["left-foot@ground", "right-foot@ground"]
        for before in (.02, .035, .2):
            goal = [.35, 1.1, .4]
            rows = [dict(frame=0, support=both, leftHand=dict(position=[.35, 1.1+before*4, .3])), dict(frame=16, support=[*both, "left-hand@wall"]),
                    dict(frame=20, support=[*both, "left-hand@wall"], leftHand=dict(position=goal)), dict(frame=40, support=[*both, "left-hand@wall"], leftHand=dict(position=goal))]
            with self.subTest(before):
                keys = self.author(poses=rows, layers={})[0]["keys"]
                self.assertTrue(keys["passed"], keys["warnings"])
                np.testing.assert_allclose(next(c["anchor"] for c in keys["contacts"] if c["joint"] == "left-hand"), goal, atol=.003)

    def test_a_palm_lies_the_way_it_is_told(self):
        """A direction for the palm, in the scene or on a thing that turns. Arm and wrist follow."""
        with patch.object(plugin, "submit", return_value=dict(state="running")) as submit:
            receipt = plugin.call("motion_keyframe", dict(poses=[dict(frame=0), dict(frame=9, leftHand=dict(position=[.2, 1, .4], palm=[0, 0, 1], wristDegrees=10))]))
            self.assertIn("wristDegrees", str(receipt["readAs"]))
            self.assertNotIn("wristDegrees", submit.call_args.args[1]["poses"][1]["leftHand"])
        self.refuse("palm must not be zero", poses=[dict(frame=0), dict(frame=9, leftHand=dict(position=[.2, 1, .4], palm=[0, 0, 0]))])
        door = dict(name="door", origin=[.7, 0, .42], keys=[dict(frame=0, degrees=0), dict(frame=20, degrees=0), dict(frame=40, degrees=15)])
        for hand, x in (("leftHand", .12), ("rightHand", -.12)):
            for palm in ([0, 0, 1], [0, -1, 0], [0, .3, 1]):
                with self.subTest(hand, palm=palm):
                    flat = dict(position=[x, 1.1, .42], palm=palm)
                    result, _, tracks = self.author(poses=[dict(frame=0), {"frame": 24, hand: flat}, dict(frame=40, **{hand: dict(relax=True)})])
                    row = result["keys"]["targets"][0]
                    self.assertTrue(row["passed"], row)
                    self.assertLess(row["palmDegrees"], 16)
        on = dict(space="door", position=[-.55, 1.1, 0], palm=[0, 0, 1])
        result, _, tracks = self.author(objects=[door], poses=[dict(frame=0), dict(frame=20, leftHand=on), dict(frame=40, pelvis=dict(position=[0, .98, .06]), leftHand=on)],
                                        contacts=[dict(joint="left-hand", object="door", startFrame=20, endFrame=41)])
        turned = tracks["global_rot_mats"][:, solver.SIDES["left"]["arm"][3]]
        for frame, degrees in ((20, 0), (40, 15)):
            way = -turned[frame][:, 1]
            self.assertGreater(way @ [np.sin(np.radians(degrees)), 0, np.cos(np.radians(degrees))], .9)

    def test_a_wrist_bends_while_the_palm_keeps_its_place(self):
        goal = {"left": [.55, 1.35, .25], "right": [-.55, 1.35, .25]}

        def flexion(tracks, side, frame):
            """Degrees from the forearm to the hand: towards the palm, and towards the thumb."""
            clavicle, upper, lower, hand = solver.SIDES[side]["arm"]
            x, turned = tracks["posed_joints"][frame], tracks["global_rot_mats"][frame, hand]
            arm, s = x[hand]-x[lower], solver.SIDES[side]["sign"]
            arm = turned.T @ (arm/np.linalg.norm(arm))          # the forearm as the hand sees it
            return np.degrees(np.arcsin(arm[1])), np.degrees(np.arcsin(-arm[2])), s*arm[0]
        for side in LEG:
            for palm in ({}, dict(palm="down")):
                rows = {}
                for flex, aside in ((0, 0), (60, 0), (-50, 0), (0, 20), (0, -30)):
                    spec = dict(position=goal[side], **palm, **({"wristDegrees": flex} if flex else {}), **({"wristSideDegrees": aside} if aside else {}))
                    result, data, tracks = self.author(poses=[dict(frame=0), {"frame": 30, side+"Hand": spec}, dict(frame=60, **{side+"Hand": dict(relax=True)})])
                    with self.subTest(side=side, flex=flex, aside=aside, **palm):
                        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
                        self.assertLess(result["keys"]["targets"][0]["errorMetres"], .005)
                        self.assertLess(rotation_steps(tracks["local_rot_mats"][:, list(ARM[side])]).max(), 30.)
                        rows[flex, aside] = np.array(flexion(tracks, side, 30)[:2])
                        np.testing.assert_allclose(rows[flex, aside]-rows[0, 0], [flex, aside], atol=4.)
                        self.assertLess(np.abs(np.array(flexion(tracks, side, 60)[:2])-flexion(tracks, side, 0)[:2]).max(), 1.)
        with self.assertRaisesRegex(ValueError, "wristDegrees needs position"):
            motion_keys.validate(dict(poses=[dict(frame=0), dict(frame=9, leftHand=dict(wristDegrees=20))]))

    def test_a_held_wrist_keeps_its_bend(self):
        spec = dict(position=[.3, 1.1, .45], palm="down", wristDegrees=40)
        result, _, tracks = self.author(poses=[dict(frame=0), dict(frame=20, leftHand=spec), dict(frame=50, leftHand=spec)],
                                        contacts=[dict(joint="left-hand", startFrame=20, endFrame=51)])
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        turned = tracks["global_rot_mats"][20:51, solver.SIDES["left"]["arm"][3]]
        self.assertLess(rotation_steps(turned[:, None]).max(), .5)
        bend = lambda tracks, frame: solver.wrist_angles(tracks, SK, "left", frame)[0]  # noqa: E731
        self.assertAlmostEqual(bend(tracks, 35), 40., delta=6.)
        # Held between two poses, without one in the window itself.
        args = dict(frames=45, poses=[{"frame": 0, "leftHand": spec}, dict(frame=40)], contacts=[dict(joint="left-hand", startFrame=20, endFrame=40)])
        result, data, tracks = self.author(**args)
        for frame in (0, 10, 20, 39):
            self.assertAlmostEqual(bend(tracks, frame), 40., delta=6.)
        self.assertAlmostEqual(result["keys"]["targets"][0]["wristDegrees"], 40., delta=6.)
        # Bent further while it holds.
        more = dict(poses=[dict(frame=0), dict(frame=20, leftHand=dict(spec, wristDegrees=0)), dict(frame=40, leftHand=dict(spec, wristDegrees=45)),
                           dict(frame=49)], contacts=[dict(joint="left-hand", startFrame=15, endFrame=46)])
        held, _, tracks = self.author(**more)
        self.assertTrue(held["keys"]["passed"], held["keys"]["warnings"])
        self.assertAlmostEqual(bend(tracks, 20), 0., delta=6.)
        self.assertAlmostEqual(bend(tracks, 40), 45., delta=8.)
        # A file that lost the bend is found out.
        plain, file, _ = self.author(**dict(args, poses=[{"frame": 0, "leftHand": {k: v for k, v in spec.items() if k != "wristDegrees"}}, dict(frame=40)]))
        with self.assertRaises(ValueError):
            motion_keys.verify(file, args, json.loads(json.dumps(result)))
        stepped, notes, sourced = motion_keys.walked(args, None, 45)
        keys = motion_keys.assess(args, stepped, notes, file, SK, None, sourced, [])
        self.assertTrue(any("wrist is at wristDegrees" in text for text in keys["warnings"]), keys["warnings"])

    def test_a_clip_that_is_never_upright_keeps_its_heading(self):
        up = lambda frame, **tilt: dict(frame=frame, pelvis=dict(position=[0., 1.2, 0.], **tilt))  # noqa: E731
        _, data, tracks = self.author(poses=[up(0, pitchDegrees=0), up(60, pitchDegrees=360)])
        np.savez(self.home/"inbox"/"over.npz", local_rot_mats=data["local_rot_mats"], root_positions=data["root_positions"])
        whole = tracks["global_rot_mats"][:, 0]
        for first, last in ((21, 40), (24, 36)):
            angles, _ = solver.attitude(whole[first:last])
            np.testing.assert_allclose(angles[:, [0, 2]], 0., atol=.1)
            self.assertTrue((angles[:, 1] > 90.).all() and (np.diff(angles[:, 1]) > 0.).all())
            # A key that repeats the pitch of the base changes nothing.
            key = dict(frame=5, pelvis=dict(pitchDegrees=float(angles[5, 1])))
            _, _, edited = self.author(base=dict(source="inbox/over.npz", startFrame=first, endFrame=last), poses=[key])
            self.assertLess(rotation_steps(np.stack((edited["global_rot_mats"][5, 0], whole[first+5]))[:, None]).max(), .2)
        # Lying on a side is no turn of the heading, however far it goes.
        for roll in (80., 90., 100., -100., 130.):
            read, flipped = solver.attitude(np.tile(solver.body(20., 0., roll), (5, 1, 1)))
            np.testing.assert_allclose(read, np.tile([20., 0., roll], (5, 1)), atol=1e-6)
            self.assertFalse(flipped.any())
        self.assertTrue(solver.turns_over(np.array([0., 0., -80.]), (0., 100.)))
        # A pose borrowed upside down is reached over the head, not around the side.
        _, _, lent = self.author(poses=[up(0), dict(up(30), pose=dict(source="inbox/over.npz", frame=30))])
        self.assertGreater(lent["global_rot_mats"][:, 0, 0, 0].min(), .99)

    def test_a_roll_turns_the_way_it_is_written(self):
        up = lambda frame, **tilt: dict(frame=frame, pelvis=dict(position=[0., 1.2, 0.], **tilt))  # noqa: E731
        for name in ("pitchDegrees", "rollDegrees"):
            for goal in (200, 270, -270, 360):
                for start in ({}, {name: 0}):
                    with self.subTest(name=name, goal=goal, start=start):
                        _, _, tracks = self.author(poses=[up(0, **start), up(60, **{name: goal})])
                        steps = rotation_steps(tracks["global_rot_mats"][:, [0]])
                        self.assertAlmostEqual(steps.sum(), abs(goal), delta=1.)
                        # Half way it is half round, on the side the sign says.
                        turned = tracks["global_rot_mats"][30, 0]
                        want = solver.body(**{name.replace("Degrees", ""): goal/2})
                        self.assertLess(np.abs(turned-want).max(), .02)

    def hands_stay_out(self, request, tracks):
        """No hand is deeper in a door than the engine lets it be. Measured here on every point of the skin."""
        plain = motion_keys.motion_kit.expand(request)
        homes = {row["name"]: solver.home_of(row) for row in plain["objects"]}
        placed = motion_solids.Placed(plain["obstacles"], solver.object_tracks(plain["objects"], len(tracks["root_positions"])), homes)
        leaves = [solid for solid in placed if solid.carrier == "door" and not solid.ghost]
        self.assertTrue(any(solid.name.startswith("door-leaf") for solid in leaves))
        for side in ("left", "right"):
            skin = motion_skin.all_of(side+"-hand", tracks["global_rot_mats"], tracks["posed_joints"])
            for solid in leaves:
                deep = -solid.distance(placed.local(solid, skin)).min(axis=1)
                self.assertLess(deep.max(), motion_clearance.hand_room(solid)+.001, f"{side} hand in {solid.name} at frame {deep.argmax()}")

    @unittest.skipUnless("shape" in motion_readback.OBSTACLES["items"]["properties"], "round limbs against upright boxes are too coarse for the opening of a car")
    def test_shipped_examples_are_clean_and_act_like_people(self):
        import motion_kit
        for name, hand in (("enter-driver-seat-car", 14), ("exit-driver-seat-car", 17), ("enter-high-car-climb-in", 14), ("exit-high-car-climb-down", 17),
                           ("enter-low-car-sit-first", 14), ("exit-low-car-both-feet", 17), ("enter-tight-gap", 14)):
            with self.subTest(name):
                request = plugin.call("motion_guide", dict(example=name))["example"]["request"]
                plan = plugin.call("motion_plan", {k: v for k, v in request.items() if k != "contacts"})
                self.assertEqual([gap for gap in plan["gaps"] if gap["must"]], [])
                self.assertEqual(plan["read"][:2], ["vehicle", "kits"])
                result, data, tracks = self.author(**request)
                keys, usual = result["keys"], name in ("enter-driver-seat-car", "exit-driver-seat-car")
                self.assertTrue(keys["passed"], keys["warnings"])
                self.assertFalse([w for w in keys["warnings"] if "sideways" in w or usual and ("rhythm" in w or " inside " in w or "newton" in w)], keys["warnings"])
                # Fewer than eleven beats give no reading. The gaps between the poses must be uneven all the same.
                self.assertGreater(keys.get("rhythm", {"spread": 1.})["spread"], .35)
                self.assertNotIn("even_timing", [gap["kind"] for gap in plan["gaps"]])
                self.assertTrue(motion_keys.verify(data, request, result)["passed"])
                # The left hand opens the door of a left-hand-drive car, and nothing else moves the door.
                self.assertIn("leftHand", next(p for p in request["poses"] if p["frame"] == hand))
                door = keys["parts"][0]
                self.assertEqual((door["name"], len(door["shutFrames"])), ("door", 1))
                self.assertFalse([flag for flag in door.get("flags", ()) if "by itself" in flag or "gets faster" in flag or "stops dead" in flag], door)
                self.assertTrue(.8 < door["edgeMetresPerSecond"] < 2.6 and door["handMetresPerSecond"] < 2.2, door)
                kit = motion_kit.Kit(request["kits"][0])
                sill, inner, high = kit.anchors["sill"]["position"], -kit.measures["sillInset"], kit.measures["sillHeight"]
                feet = {s: solver.points(tracks, SK, s+"-foot") for s in LEG}
                for foot in feet.values():
                    self.assertGreater(foot[(foot[:, 0] > inner) & (foot[:, 0] < sill[0]), 1].min(), high)
                inside = {s: np.flatnonzero(foot[:, 0] < inner) for s, foot in feet.items()}
                hips = np.flatnonzero(tracks["root_positions"][:, 0] < inner)
                # In: the inner foot, then the hips, the outer foot last. Who sits first keeps both feet outside. Out: the outer foot first.
                if name == "enter-low-car-sit-first":
                    self.assertTrue(hips[0] < inside["right"][0] < inside["left"][0])
                elif name.startswith("enter"):
                    self.assertTrue(inside["right"][0] < hips[0] < inside["left"][0])
                elif name == "exit-low-car-both-feet":
                    self.assertLess(max(foot[-1] for foot in inside.values()), hips[-1])       # Both feet stand outside before the hips leave the seat.
                else:
                    self.assertTrue(inside["left"][-1] < hips[-1] < inside["right"][-1])
                # The head comes under the roof edge after the hips, and has some air under the roof.
                head = tracks["posed_joints"][:, list(SK.bone_order_names).index("HeadEnd")]
                under = head[:, 0] < -kit.measures["roofEdgeInset"]
                self.assertGreater(kit.measures["roofHeight"]-head[under, 1].max(), .03)
                if name.startswith("enter"):
                    self.assertGreater(int(np.flatnonzero(under)[0]), int(hips[0]))
                # The skin of the hands holds the bar, the window frame or the top of the door, and does not sink into the leaf.
                self.hands_stay_out(request, tracks)
        known = ", ".join(sorted(p.stem for p in Path(__file__).with_name("guide").joinpath("examples").glob("*.json")))
        with self.assertRaisesRegex(ValueError, f"No example called '../method'. Known: {known}"):
            plugin.call("motion_guide", dict(example="../method"))

    @unittest.skipUnless("shape" in motion_readback.OBSTACLES["items"]["properties"], "round limbs against upright boxes are too coarse for the opening of a car")
    def test_the_whole_cycle_is_one_take_without_a_seam(self):
        parts = [plugin.call("motion_guide", dict(example=name))["example"]["request"] for name in ("enter-driver-seat-car", "exit-driver-seat-car", "car-full-cycle")]
        # The last pose of getting in is the first one of getting out, so the two can also be joined.
        one, two = parts[0]["poses"][-1], parts[1]["poses"][0]
        self.assertEqual({k: v for k, v in one.items() if k not in ("frame", "name")}, {k: v for k, v in two.items() if k not in ("frame", "name")})
        result, data, tracks = self.author(**parts[2])
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        self.assertEqual(len(result["keys"]["parts"][0]["shutFrames"]), 2)
        self.assertEqual(len(data["root_positions"]), parts[2]["frames"])
        # The cycle walks up to the car first.
        walk = parts[2]["poses"][1]["frame"]
        self.assertEqual((parts[2]["poses"][0]["move"], walk > 40), ("walk", True))
        self.hands_stay_out(parts[2], tracks)
        seam = walk+one["frame"]
        self.assertLess(np.abs(np.diff(tracks["root_positions"][seam-5:seam+20], n=2, axis=0)).max(), .004)
        self.assertLess(rotation_steps(data["local_rot_mats"].astype(float))[seam-5:seam+16].max(), 8.)

    @unittest.skipUnless("shape" in motion_readback.OBSTACLES["items"]["properties"], "round limbs against upright boxes are too coarse for the opening of a car")
    def test_the_cycles_of_a_low_and_a_high_car_keep_hands_and_wrists_in_bounds(self):
        import motion_bench
        for name in ("car-full-cycle-low", "car-full-cycle-high"):
            with self.subTest(name):
                request = plugin.call("motion_guide", dict(example=name))["example"]["request"]
                args = motion_keys.prepared(request)
                result, data, tracks = self.author(**args)
                self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
                self.hands_stay_out(request, tracks)
                told = motion_bench.wrists(motion_bench.stage_of(self.home/"jobs"/f"{self.count:032x}"/"motion.npz", args)[0])
                self.assertLess(told["degreesBeyond"], 6., told)

    def test_shipped_window_and_bicycle_stay_clear_and_turn_no_ankle(self):
        for name, part, box, top in (("climb-through-window", "left-foot", "sill", .8), ("get-on-bicycle", "right-foot", "saddle", .84)):
            with self.subTest(name):
                request = plugin.call("motion_guide", dict(example=name))["example"]["request"]
                self.assertEqual([gap for gap in plugin.call("motion_plan", request)["gaps"] if gap["must"]], [])
                result, data, tracks = self.author(**request)
                keys = result["keys"]
                self.assertTrue(keys["passed"], keys["warnings"])
                self.assertEqual(keys["clearance"], [])
                self.assertFalse([w for w in keys["warnings"] if any(t in w for t in (" inside ", "about its shin", "turns back", "shoots"))],
                                 keys["warnings"])
                self.assertTrue(motion_keys.verify(data, request, result)["passed"])
                # The last leg goes over the sill and the first one over the saddle, not through them.
                box = next(row for row in request["obstacles"] if row["name"] == box)
                foot = solver.points(tracks, SK, part)
                over = (foot[:, [0, 2]] > np.array(box["boxMin"])[[0, 2]]).all(axis=1) & (foot[:, [0, 2]] < np.array(box["boxMax"])[[0, 2]]).all(axis=1)
                self.assertGreater(foot[over | (np.abs(foot[:, 0]) < .03), 1].min() if name == "get-on-bicycle" else foot[over, 1].min(), top)

    def test_shipped_combat_roll_goes_over_the_shoulder_and_stands_up(self):
        request = plugin.call("motion_guide", dict(example="combat-roll-forward"))["example"]["request"]
        self.assertEqual([gap for gap in plugin.call("motion_plan", request)["gaps"] if gap["must"]], [])
        result, data, tracks = self.author(**request)
        keys = result["keys"]
        self.assertTrue(keys["passed"], keys["warnings"])
        self.assertFalse([w for w in keys["warnings"] if "wristDegrees" not in w], keys["warnings"])
        self.assertTrue(motion_keys.verify(data, request, result)["passed"])
        joints, names = tracks["posed_joints"], list(SK.bone_order_names)
        # Nothing sinks into the ground. One whole turn forward, and the head never carries the body.
        self.assertGreater(joints[:, :, 1].min(), -.03)
        head, hips = joints[:, names.index("HeadEnd")], tracks["root_positions"]
        self.assertGreater((hips[:, 1]-head[:, 1]).max(), .3)
        self.assertGreater(head[-1, 1], 1.5)
        self.assertGreater(hips[-1, 2]-hips[0, 2], 2.5)
        # He sinks before he tips over. The user saw a jump in the first frames of an earlier take.
        self.assertLess(hips[11, 1], hips[0, 1]-.04)
        # The right shoulder takes the ground while the head stays off it.
        shoulder = joints[44:56, names.index("RightArm"), 1]
        self.assertLess(shoulder.min(), joints[44:56, names.index("LeftArm"), 1].min())
        self.assertLess(np.abs(np.diff(hips[:30], n=2, axis=0)).max(), .02)

    def test_shipped_sword_stays_in_the_fist_and_cuts_with_the_step(self):
        request = plugin.call("motion_guide", dict(example="draw-sword-from-back"))["example"]["request"]
        self.assertEqual([gap for gap in plugin.call("motion_plan", request)["gaps"] if gap["must"]], [])
        result, data, tracks = self.author(**request)
        keys = result["keys"]
        self.assertTrue(keys["passed"], keys["warnings"])
        self.assertEqual(keys["warnings"], [])
        self.assertTrue(motion_keys.verify(data, request, result)["passed"])
        row = keys["held"][0]
        self.assertLess(max(row["handleToPalmMetres"], row["askewDegrees"]/100), .03)
        sword = engine.read(self.home/"jobs"/f"{self.count:032x}"/"objects.json")["objects"][0]
        blade = Rotation.from_quat(sword["quaternions"]).as_matrix()[:, :, 1]
        # Down the back, up in front, behind the head, then ahead.
        self.assertTrue(blade[0, 1] < -.8 and blade[78, 1] > .7 and blade[94, 2] < -.6 and blade[112, 2] > .85, blade[[0, 78, 94, 112]])

    def test_hands_at_rest_where_the_walk_ends_swing_until_then(self):
        def walk(**last):
            poses = [dict(frame=0, pelvis=dict(position=[0, 1, 0]), support=["left-foot@ground", "right-foot@ground"], move="walk"),
                     dict(last, frame=70, pelvis=dict(position=[0, 1, 2]), support=["left-foot@ground", "right-foot@ground"])]
            return self.author(poses=poses)
        plain, rest = walk(), walk(leftHand=dict(relax=True), rightHand=dict(relax=True, fingers="relaxed"))
        self.assertNotIn("hang still", " ".join(rest[0]["keys"]["warnings"]))
        np.testing.assert_allclose(rest[2]["posed_joints"][:, ARM["left"][2]], plain[2]["posed_joints"][:, ARM["left"][2]], atol=1e-5)
        # A hand that has something to do there does not swing.
        self.assertGreater(np.abs(walk(leftHand=dict(position=[.2, 1.2, 2.4]))[2]["posed_joints"][:, ARM["left"][2]]
                                  -plain[2]["posed_joints"][:, ARM["left"][2]]).max(), .2)

    def test_steps_by_hand_that_do_not_look_like_steps_are_named(self):
        # An agent left move out, let the foot jump back in four frames and kept the arms still. Nothing told it.
        both = ["left-foot@ground", "right-foot@ground"]
        back = [dict(frame=0, pelvis=dict(position=[0, .98, 0]), support=both),
                dict(frame=20, pelvis=dict(position=[0, .98, 0]), leftFoot=dict(position=[.1, 0, 0]), rightFoot=dict(position=[-.1, 0, 0])),
                dict(frame=23, leftFoot=dict(position=[.12, .06, -.1])), dict(frame=27, leftFoot=dict(position=[.14, .03, -.62])),
                dict(frame=30, pelvis=dict(position=[0, .95, -.22]), leftFoot=dict(position=[.14, 0, -.66])),
                dict(frame=59, pelvis=dict(position=[0, .95, -.24]))]
        keys = self.author(frames=60, poses=back)[0]["keys"]
        self.assertRegex(" ".join(keys["warnings"]), r"The left foot shoots 0\.\d\d m between frames 2\d and [23]\d: .* Or set move=walk")
        stiff = [dict(frame=0, pelvis=dict(position=[0, .98, 0]), leftFoot=dict(position=[.1, 0, 0]), rightFoot=dict(position=[-.1, 0, 0])),
                 dict(frame=8, leftFoot=dict(position=[.1, .06, .2]), rightFoot=dict(position=[-.1, 0, 0])),
                 dict(frame=16, pelvis=dict(position=[0, .97, .22]), leftFoot=dict(position=[.1, 0, .42]), rightFoot=dict(position=[-.1, 0, 0])),
                 dict(frame=24, leftFoot=dict(position=[.1, 0, .42]), rightFoot=dict(position=[-.1, .06, .2])),
                 dict(frame=32, pelvis=dict(position=[0, .98, .42]), rightFoot=dict(position=[-.1, 0, .42])), dict(frame=44, pelvis=dict(position=[0, .98, .44]))]
        self.assertIn("Both arms hang still while the person takes 2 steps", " ".join(self.author(frames=45, poses=stiff)[0]["keys"]["warnings"]))
        walk = [dict(frame=0, move="walk", pelvis=dict(position=[0, .98, 0])), dict(frame=59, pelvis=dict(position=[0, .98, 1.4]))]
        text = " ".join(self.author(frames=75, poses=walk)[0]["keys"]["warnings"])
        self.assertNotIn("shoots", text)
        self.assertNotIn("arms hang", text)

    def test_a_walk_placed_by_hand_is_offered_to_the_engine(self):
        def walk(count, turn=0., rise=0.):
            poses, at = [], dict(left=0., right=0.)
            for i in range(count+1):
                side = ("left", "right")[i % 2]
                poses.append(dict(frame=i*14, pelvis=dict(position=[0, .97+rise*i, .33*i], yawDegrees=turn), **{s+"Foot": dict(position=[x, rise*max(i-1, 0), at[s]]) for s, x in (("left", .1), ("right", -.1))}))
                poses.append(dict(frame=i*14+7, pelvis=dict(position=[0, .98+rise*i, .33*i+.16], yawDegrees=turn), **{side+"Foot": dict(position=[.1 if side == "left" else -.1, .1, at[side]+.33])}))
                at[side] = .33*(i+1)
            return " ".join(self.author(frames=poses[-2]["frame"]+1, poses=poses[:-1])[0]["keys"]["warnings"])
        self.assertRegex(walk(6), r"\d footsteps in frames \d+ to \d+ were placed by hand over \d\.\d m\. move=walk")
        self.assertNotIn("placed by hand", walk(2))
        self.assertNotIn("placed by hand", walk(6, turn=80.))
        self.assertNotIn("placed by hand", walk(6, rise=.05))
        own = [dict(frame=0, move="walk", pelvis=dict(position=[0, .98, 0])), dict(frame=89, pelvis=dict(position=[0, .98, 2.4]))]
        self.assertNotIn("placed by hand", " ".join(self.author(frames=90, poses=own)[0]["keys"]["warnings"]))

    def test_a_walk_on_bent_knees_is_named(self):
        def told(height, size=1., after=.99, ground=0.):
            poses = [dict(frame=0, move="walk", pelvis=dict(position=[0, ground+height*size, 0])),
                     dict(frame=60, pelvis=dict(position=[0, ground+height*size, 1.6*size])),
                     dict(frame=75, pelvis=dict(position=[0, ground+after*size, 1.6*size])),
                     dict(frame=199, pelvis=dict(position=[0, ground+after*size, 1.62*size]))]
            return " ".join(self.author(frames=200, poses=poses, characterScale=size, groundMetres=ground)[0]["keys"]["warnings"])
        self.assertRegex(told(.955), r"walk in frames 0 to 60 is done on bent knees \(\d\d degrees.* Write 1\.008 m")
        self.assertIn("Write 1.129 m", told(.955, 1.12, ground=.3))
        self.assertNotIn("bent knees", told(1.))
        self.assertNotIn("bent knees", told(.84))
        self.assertNotIn("bent knees", told(.84, 1.12, ground=2.))
        # The whole take is low: one note is enough.
        self.assertNotIn("bent knees", told(.95, after=.95))

    def test_receipt_cannot_claim_targets_the_file_misses(self):
        args = dict(frames=30, poses=[{"frame": 0, "leftHand": {"position": [.3, 1.1, .4]}}],
                    contacts=[dict(joint="left-foot", startFrame=0, endFrame=30)])
        result, data, _ = self.author(**args)
        self.assertTrue(motion_keys.verify(data, args, result)["passed"])
        for change in (lambda k: k["targets"][0].update(errorMetres=.5), lambda k: k.update(contacts=[]),
                       lambda k: k["contacts"][0].update(toleranceMetres=1.), lambda k: k.update(passed=False),
                       lambda k: k["contacts"][0].update(maxDriftMetres=-1.)):
            forged = copy.deepcopy(result)
            change(forged["keys"])
            with self.assertRaises(ValueError):
                motion_keys.verify(data, args, forged)

    def test_tool_is_advertised_and_runs_in_the_cpu_lane(self):
        facts = link.capabilities()
        self.assertTrue(facts["capabilities"]["keyframe"])
        self.assertIn("motion_keyframe", facts["operations"])
        self.assertTrue(link.cpu_task("motion_keyframe", {}))
        self.assertFalse(link.cpu_task("motion_keyframe", dict(blender=True)))
        Draft202012Validator.check_schema(plugin.TOOLS["motion_keyframe"]["inputSchema"])
        self.assertEqual(set(link.outputs("motion_keyframe", dict(blender=True, objects=[1]), dict(unreal=True))),
                         {"motion.npz", "edit.json", "objects.json", "motion.ue.json", "Import_Ruyi.py",
                          "skeleton.json", "source.fbx", "full.blend"})

    def test_suggested_pins_pass_the_generate_contract(self):
        from kimodo.constraints import load_constraints_lst
        from motion_revise import frame_count
        frames = [0, 40, 100]
        result, _, tracks = self.author(frames=335, poses=[
            {"frame": 0}, {"frame": 40, "pose": {"preset": "crouch"}}, {"frame": 100, "pose": {"preset": "seated"}}])
        keys = result["keys"]
        request = dict(pins=keys["pins"], segments=[dict(row, text="A person sits down on a chair.")
                                                    for row in keys["segments"]])
        validate(request, plugin.TOOLS["kimodo_generate"]["inputSchema"])
        self.assertEqual(sum(frame_count(s["seconds"], 30) for s in request["segments"]), 335)
        # Admission with a pretended model, up to the worker start.
        with patch.object(plugin, "ready_models", return_value=[plugin.DEFAULT]), \
                patch.object(plugin.subprocess, "Popen", side_effect=OSError("stop here")), \
                self.assertRaisesRegex(OSError, "stop here"):
            plugin.call("kimodo_generate", request)
        rows = engine.constraints(request, 335)
        self.assertEqual(rows[0]["frame_indices"], frames)
        for joints, ankle in ((30, compose.skeleton(30).bone_order_names.index("LeftFoot")), (77, 69)):
            pinned = load_constraints_lst(copy.deepcopy(rows), compose.skeleton(joints))[0].global_joints_positions
            np.testing.assert_allclose(pinned[:, 0].numpy(), tracks["root_positions"][frames], atol=1e-4)
            np.testing.assert_allclose(pinned[:, ankle].numpy(), tracks["posed_joints"][frames, 69], atol=.002)
        self.assertEqual(self.author(frames=20, poses=[{"frame": 0}])[0]["keys"]["pins"], [])


class HeldTests(KeyTests):
    FEET = ["left-foot@ground", "right-foot@ground"]

    def carried(self, result, name="sword"):
        row = next(o for o in engine.read(self.home/"jobs"/f"{self.count:032x}"/"objects.json")["objects"] if o["name"] == name)
        return Rotation.from_quat(row["quaternions"]).as_matrix(), np.array(row["positions"])

    def draw(self, size=1., **more):
        put = lambda *v: [size*x for x in v]  # noqa: E731
        sword = dict(name="sword", points=[0, 1, 0], axis=[0, 0, 1], keys=[dict(frame=0, position=put(-.17, 1.62, -.17), degrees=205)],
                     held=[dict(joint="chest", startFrame=0, endFrame=26), dict(joint="right-hand", startFrame=26, endFrame=80)])
        grip = lambda at, way, **kw: dict(position=put(*at), thumb=way, fingers="grip", **kw)  # noqa: E731
        return self.author(frames=100, characterScale=size, objects=[dict(sword, **more)], poses=[
            dict(frame=0, support=self.FEET),
            dict(frame=26, support=self.FEET, pelvis=dict(yawDegrees=20), rightHand=grip((0, 0, 0), [0, 1, 0], space="sword")),
            dict(frame=54, support=self.FEET, rightHand=grip((-.2, 1.2, .36), [.1, .9, .35]), leftHand=grip((0, -.13, 0), [0, 1, 0], space="sword")),
            dict(frame=76, support=self.FEET, rightHand=grip((-.05, 1.1, .36), [0, .8, .6]), leftHand=grip((0, -.13, 0), [0, 1, 0], space="sword")),
            dict(frame=99, support=self.FEET, rightHand=dict(relax=True), leftHand=dict(relax=True))])

    def test_letting_go(self):
        both, points = ["left-foot@ground", "right-foot@ground"], [0, 0, .4]
        take = dict(position=[-.2, 1., .35], thumb=points, fingers="grip")

        def warned(*later):
            poses = [dict(frame=0, support=both, pelvis=dict(position=[0, .98, 0]), rightHand=take),
                     dict(frame=10, ease="hold", support=both, pelvis=dict(position=[0, .98, 0]), rightHand=take), *later]
            keys = self.author(poses=poses, objects=[dict(name="wand", origin=[-.2, 1., .35], points=points, held=[
                dict(joint="right-hand", startFrame=5, endFrame=34)])])[0]["keys"]
            return [w for w in keys["warnings"] if "let go" in w or "put down" in w]
        up, back = dict(take, position=[-.3, 1.4, .3]), dict(frame=45, support=both, pelvis=dict(position=[0, .98, 0]))
        self.assertIn("still moves", "".join(warned(dict(frame=40, support=both, pelvis=dict(position=[0, .98, 0]), rightHand=up), dict(back, frame=50))))
        # Back where it came from and held still there.
        self.assertEqual(warned(dict(frame=25, ease="hold", support=both, pelvis=dict(position=[0, .98, 0]), rightHand=take),
                                dict(frame=35, support=both, pelvis=dict(position=[0, .98, 0]), rightHand=take), back), [])

    def test_edit_keeps_the_support_of_other_frames(self):
        labels, xyz = np.zeros((6, 4)), np.zeros((6, 77, 3))
        old = dict(foot_contacts=np.ones((8, 4)), posed_joints=np.zeros((8, 77, 3)))
        xyz[3, 5] = .1
        clip = dict(source="jobs/a/motion.npz", sourceFps=30, startFrame=1)
        with patch("motion_keys_solve.source"), patch("motion_keys_solve.arrays", return_value=old):
            kept = solver.kept_labels(labels, xyz, clip)
        self.assertEqual(kept[:, 0].tolist(), [1, 1, 1, 0, 1, 1])

    def test_a_thing_goes_with_the_back_then_with_the_hand_and_stays_where_it_is_let_go(self):
        for size in (1., 1.2):
            result, _, tracks = self.draw(size)
            self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
            turned, at = self.carried(result)
            chest = tracks["global_rot_mats"][:, 3]
            own = chest[:26].swapaxes(1, 2) @ turned[:26]
            np.testing.assert_allclose(own, np.tile(own[0], (26, 1, 1)), atol=1e-4)
            r, p = solver.carried_by(tracks, SK, size)("right-hand")
            own = r[26:80].swapaxes(1, 2) @ turned[26:80]
            # It lies in the fist and leans towards the fingers at most as far as a handle can, without a jump.
            blade = own[:, :, 1]
            # Taken from the back it lies up to 9 degrees askew, also with older rules, for any height of the pelvis but 1.0 m.
            self.assertLess(np.abs(blade[:, 1]).max(), .16)
            lean = np.degrees(np.arctan2(-blade[:, 0], blade[:, 2]))
            self.assertTrue(-11 < lean.min() and lean.max() < 51 and np.abs(np.diff(lean)).max() < 4, lean)
            np.testing.assert_allclose(at[26:80], p[26:80], atol=.002)
            np.testing.assert_allclose(at[80:], np.tile(at[79], (20, 1)), atol=1e-6)
            # No jump where one takes over from the other.
            self.assertLess(np.linalg.norm(np.diff(at, axis=0), axis=1).max(), .12*size)
            # The other hand stays on the handle meanwhile.
            q = solver.carried_by(tracks, SK, size)("left-hand")[1]
            np.testing.assert_allclose(solver.apply(turned[54:77].swapaxes(1, 2), q[54:77]-at[54:77]), np.tile([0, -.13*size, 0], (23, 1)), atol=.012)

    def test_an_aimed_fist_points_there_on_both_sides(self):
        for side, s in (("left", 1), ("right", -1)):
            for at, way in (([.2, 1.1, .4], [0, 1, 0]), ([.2, 1.1, .4], [-1, 0, 0]), ([.3, 1.5, .3], [0, .7, -.7]), ([.35, .85, .1], [0, -.3, 1])):
                at, way = [s*at[0], *at[1:]], [s*way[0], *way[1:]]
                result, _, tracks = self.author(layers=dict(upright=False), poses=[dict(frame=0, support=self.FEET), dict(frame=30, support=self.FEET, **{
                    side+"Hand": dict(position=at, thumb=way, fingers="grip")})])
                row = result["keys"]["targets"][0]
                turned, p = solver.carried_by(tracks, SK)(side+"-hand")
                self.assertGreater(turned[30][:, 2] @ way/np.linalg.norm(way), np.cos(np.radians(15.)), (side, at, way))
                self.assertLess(row["thumbDegrees"], 15.)
                np.testing.assert_allclose(p[30], at, atol=.005)

    def test_every_degree_of_an_asked_elbow_counts(self):
        elbows = []
        for swivel in (20, 28):
            tracks = self.author(poses=[dict(frame=0, support=self.FEET), dict(frame=30, support=self.FEET, rightHand=dict(
                position=[-.2, 1.1, .4], thumb=[0, 1, .3], fingers="grip", swivelDegrees=swivel))])[2]
            elbows.append(tracks["posed_joints"][30, ARM["right"][1]])
        self.assertGreater(np.linalg.norm(elbows[0]-elbows[1]), .01)

    def test_what_the_arm_cannot_aim_is_told_with_what_it_does(self):
        keys = self.author(poses=[dict(frame=0, support=self.FEET), dict(frame=30, support=self.FEET, rightHand=dict(
            position=[-.2, 1.1, .4], thumb=[0, 0, 1], fingers="grip"))])[0]["keys"]
        row = keys["targets"][0]
        self.assertGreater(row["thumbDegrees"], solver.AIM)
        self.assertIn(f"misses the asked direction by {row['thumbDegrees']:.0f} degrees", " ".join(keys["warnings"]))

    def test_a_grip_beside_the_thing_or_askew_is_told(self):
        def take(**hand):
            return " ".join(self.author(frames=60, objects=[dict(name="torch", points=[0, 1, 0], keys=[dict(frame=0, position=[-.2, 1.1, .4])],
                                                                 held=[dict(joint="right-hand", startFrame=30, endFrame=60)])],
                                        poses=[dict(frame=0, support=self.FEET), dict(frame=30, support=self.FEET, rightHand=dict(fingers="grip", **hand))]
                                        )[0]["keys"]["warnings"])
        self.assertIn("takes 'torch' at frame 30 from 0.10 m away", take(position=[-.2, 1.1, .5], thumb=[0, 1, 0]))
        self.assertNotIn("torch", take(position=[-.2, 1.3, .4], thumb=[0, 1, 0]))      # Further up on a long handle.
        self.assertIn("askew in the rightHand", take(position=[-.2, 1.1, .4], thumb=[1, 0, 0]))
        self.assertNotIn("torch", take(position=[0, 0, 0], space="torch", thumb=[0, 1, 0]))

    def test_a_palm_turns_evenly_to_the_other_side(self):
        # Straight across, two directions 150 degrees apart would swap within one frame.
        staff = dict(name="hammer", points=[0, 1, 0], held=[dict(joint="right-hand", startFrame=0, endFrame=40, snap=True)])
        grip = lambda f, x, z, t: dict(frame=f, support=self.FEET, rightHand=dict(position=[x, .915, z], thumb=t, fingers="grip"),  # noqa: E731
                                       leftHand=dict(space="hammer", position=[0, .1, 0], thumb=[0, 1, 0], fingers="grip"))
        _, _, tracks = self.author(frames=40, objects=[staff], poses=[
            grip(0, 0, .5, [0, -.966, .259]), grip(12, -.06, .375, [0, -.927, .375]), grip(16, -.1, .26, [0, -.829, .559]), grip(24, -.04, .15, [0, -.707, .707]), grip(39, -.04, .15, [0, -.707, .707])])
        lower = tracks["global_rot_mats"][:, solver.SIDES["left"]["arm"][2]]
        step = np.degrees(np.linalg.norm(solver.vector(solver.inv(lower[:-1]) @ lower[1:]), axis=1))
        self.assertLess(step.max(), 40, step.round())

    def test_a_palm_on_a_carried_box_turns_with_it(self):
        turn, front = np.radians(150.), dict(position=[0, .98, 0], yawDegrees=150)
        _, _, tracks = self.author(frames=90, objects=[dict(name="box", keys=[
            dict(frame=0, position=[0, 1.1, .4], degrees=0), dict(frame=80, position=[.4*np.sin(turn), 1.1, .4*np.cos(turn)], degrees=150)])],
            contacts=[dict(joint="left-hand", object="box", startFrame=0, endFrame=89)],
            poses=[dict(frame=0, support=self.FEET, leftHand=dict(position=[.15, 1.1, .4], palm="inward")), dict(frame=80, pelvis=front), dict(frame=89, pelvis=front)])
        hand = tracks["global_rot_mats"][:, solver.SIDES["left"]["arm"][3]]
        first, last = solver.matrix(np.array([0., turn, 0.])) @ hand[0][:, 1], hand[85][:, 1]
        self.assertLess(np.degrees(np.arccos(np.clip(first @ last, -1, 1))), 5)          # It was 70 degrees off.

    def test_a_hanging_bag_stays_upright_through_a_walk_and_another_hand(self):
        bag = dict(name="bag", held=[dict(joint="right-hand", startFrame=0, endFrame=100, snap=True, hangs=True), dict(joint="left-hand", startFrame=100, endFrame=140, hangs=True)])
        box = dict(name="bag body", object="bag", boxMin=[-.06, -.45, -.18], boxMax=[.06, -.03, .18])
        result, values, _ = self.author(frames=140, objects=[bag], obstacles=[box], poses=[
            dict(frame=0, support=self.FEET, move="walk", rightHand=dict(position=[-.32, .8, .05])), dict(frame=70, support=self.FEET, pelvis=dict(position=[0, 1., 1.6])),
            dict(frame=100, support=self.FEET, rightHand=dict(position=[-.08, 1.05, 1.95]), leftHand=dict(position=[0, 0, 0], space="bag")),
            dict(frame=130, support=self.FEET, leftHand=dict(position=[.33, .8, 1.65])), dict(frame=139, support=self.FEET)])
        sk = compose.skeleton(77)
        carrier = solver.carried_by(solver.replay(values, sk), sk)
        turned, at = solver.object_tracks([bag], 140, carrier)["bag"]
        np.testing.assert_allclose(turned[:, :, 1], np.tile([0., 1., 0.], (140, 1)), atol=1e-9)
        np.testing.assert_allclose(at[:100], carrier("right-hand")[1][:100], atol=1e-9)
        self.assertLess(np.linalg.norm(at[100:140]-carrier("left-hand")[1][100:140], axis=1).max(), .03)
        self.assertLess(np.degrees(np.arccos(np.clip((turned[1:, :, 2]*turned[:-1, :, 2]).sum(axis=1), -1, 1))).max(), 12.)
        self.assertTrue(all(row["hangs"] for row in result["keys"]["held"]))
        self.assertNotIn("askew", " ".join(result["keys"]["warnings"]))
        with self.assertRaisesRegex(ValueError, "with hangs needs a hand"):
            self.author(frames=40, objects=[dict(bag, held=[dict(joint="chest", startFrame=0, endFrame=30, hangs=True)], origin=[0, 1, 0])], poses=[dict(frame=0), dict(frame=39)])

    def test_a_staff_that_goes_the_long_way_round_is_told(self):
        staff = dict(name="staff", points=[0, .9, 0], held=[dict(joint="right-hand", startFrame=0, endFrame=60, snap=True)])
        turn = np.linspace(0., -270., 60)
        way = solver.matrix(np.radians(turn)[:, None]*[1., 0., 0.])
        with mock.patch.object(solver, "carried_by", lambda *_: lambda joint: (way, np.zeros((60, 3)))):
            told = [row[1] for row in solver.swung(dict(objects=[staff], poses=[dict(frame=0), dict(frame=59)]), dict(root_positions=np.zeros((60, 3))), None)]
            calm = solver.swung(dict(objects=[staff], poses=[dict(frame=f) for f in (0, 20, 40, 59)]), dict(root_positions=np.zeros((60, 3))), None)
        self.assertEqual(len(told), 1)
        self.assertIn("swings 270 degrees round between frames 0 and 59, though it points only 90", told[0])
        self.assertEqual(calm, [])

    def test_keys_after_the_last_hold_lead_the_thing_on(self):
        crate = dict(name="crate", keys=[dict(frame=0, position=[-.2, 1.1, .4]), dict(frame=70, position=[-.2, 1., .8]), dict(frame=80, position=[-.2, 1., 1.2])],
                     held=[dict(joint="right-hand", startFrame=10, endFrame=50)])
        result, values, _ = self.author(frames=90, objects=[crate], poses=[
            dict(frame=0, support=self.FEET), dict(frame=10, support=self.FEET, rightHand=dict(position=[0, 0, 0], space="crate")),
            dict(frame=50, support=self.FEET, rightHand=dict(position=[-.3, 1.2, .4])), dict(frame=89, support=self.FEET)])
        self.assertNotIn("is let go", " ".join(result["keys"]["warnings"]))
        sk = compose.skeleton(77)
        at = solver.object_tracks([crate], 90, solver.carried_by(solver.replay(values, sk), sk))["crate"][1]
        np.testing.assert_allclose(at[[70, 80, 89]], [[-.2, 1., .8], [-.2, 1., 1.2], [-.2, 1., 1.2]], atol=1e-6)
        self.assertLess(np.linalg.norm(np.diff(at[49:71], axis=0), axis=1).max(), .06)
        crate["keys"][1]["frame"] = 40
        with self.assertRaisesRegex(ValueError, "Until the last hold ends at 50"):
            self.author(frames=90, objects=[crate], poses=[dict(frame=0, support=self.FEET), dict(frame=89, support=self.FEET)])

    def test_a_key_right_after_the_hold_is_told_as_a_jump(self):
        def said(frame):
            crate = dict(name="crate", keys=[dict(frame=0, position=[-.2, 1.1, .4]), dict(frame=frame, position=[-.2, 1., .9])],
                         held=[dict(joint="right-hand", startFrame=10, endFrame=50)])
            return " ".join(self.author(frames=90, objects=[crate], poses=[
                dict(frame=0, support=self.FEET), dict(frame=10, support=self.FEET, rightHand=dict(position=[0, 0, 0], space="crate")),
                dict(frame=50, support=self.FEET, rightHand=dict(position=[-.3, 1.2, .4])), dict(frame=89, support=self.FEET)])[0]["keys"]["warnings"])
        for frame in (50, 51):
            self.assertIn(f"'crate' jumps when it is let go: its hold ends at frame 50 and its next key is at frame {frame}", said(frame))
        self.assertNotIn("jumps", said(70))

    def test_a_thrown_thing_goes_on_with_the_speed_of_the_hand(self):
        ball = dict(name="ball", keys=[dict(frame=0, position=[0, 1, 0]), dict(frame=40, position=[0, 1.5, 2.])], held=[dict(joint="right-hand", startFrame=0, endFrame=20)])
        n, way = 60, np.stack((0*np.arange(60.), 1+0*np.arange(60.), .1*np.arange(60.)), -1)
        at = solver.object_tracks([ball], n, lambda joint: (np.tile(np.eye(3), (n, 1, 1)), way))["ball"][1]
        step = np.diff(at, axis=0)
        np.testing.assert_allclose(at[40], [0, 1.5, 2.], atol=1e-9)
        self.assertLess(np.linalg.norm(step[19]-step[18]), .03)                 # It was .1: a full stop in the air.

    def test_a_box_far_from_what_the_hand_holds_is_refused(self):
        torch = dict(name="torch", points=[0, .5, 0], held=[dict(joint="right-hand", startFrame=0, endFrame=30, snap=True)])
        ask = lambda lo, hi: self.author(frames=30, objects=[torch], obstacles=[dict(name="flame", boxMin=lo, boxMax=hi, object="torch")],  # noqa: E731
                                         poses=[dict(frame=0, support=self.FEET), dict(frame=29, support=self.FEET)])
        with self.assertRaisesRegex(ValueError, r"lies 1\.\d\d m beside it.*the handle is at \[0\.0, 0\.0, 0\.0\] and the tip at \[0\.0, 0\.5, 0\.0\]"):
            ask([-.3, 1.6, .3], [-.2, 1.8, .4])
        ask([-.05, .5, -.05], [.05, .7, .05])

    def test_a_long_thing_through_the_body_is_told(self):
        staff = dict(name="staff", points=[0, 1, 0], held=[dict(joint="right-hand", startFrame=0, endFrame=40, snap=True)])
        told = lambda way: " ".join(self.author(frames=40, objects=[staff], poses=[  # noqa: E731
            dict(frame=f, support=self.FEET, rightHand=dict(position=[-.35, 1.15, .05], thumb=way, fingers="grip")) for f in (0, 39)])[0]["keys"]["warnings"])
        self.assertRegex(told([1, 0, 0]), "'staff' in the right hand goes .* deep through the torso")
        self.assertNotIn("goes", told([0, 0, 1]))

    def test_a_quick_cut_through_the_own_legs_is_told(self):
        sword = dict(name="sword", points=[0, .95, 0], held=[dict(joint="right-hand", startFrame=0, endFrame=60, snap=True)])

        def told(reach):
            hand = lambda way: dict(position=[-.1, .95, reach], thumb=way, fingers="grip")  # noqa: E731
            low, over = [.7, -.7, -.3], [-.75, -.6, -.3]
            return [text for text in self.author(frames=60, objects=[sword], poses=[
                dict(frame=f, support=self.FEET, pelvis=dict(position=[0, 1, 0]), rightHand=hand(way))
                for f, way in ((0, low), (16, low), (20, over), (59, over))])[0]["keys"]["warnings"] if "deep through" in text]
        self.assertRegex(" ".join(told(.3)), "'sword' in the right hand goes .* deep through the (left|right) (thigh|shin|leg)")
        self.assertEqual(told(.75), [])
        # A blade that goes to the belt slowly and touches the thigh for a moment is no cut.
        n = 20
        xyz = np.tile(solver.replay(dict(local_rot_mats=np.tile(np.eye(3), (n, 77, 1, 1)), root_positions=np.tile([0., 1, 0], (n, 1))), SK)["posed_joints"][:1], (n, 1, 1))
        knee = xyz[0, SK.bone_order_names.index("LeftLeg")]
        at = np.full((n, 1), .3)
        at[10] = .12
        for speed, count in ((1, 0), (9, 1)):
            tip = knee+[0, .15, 0]+np.concatenate((np.zeros((n, 2)), at-.12), 1)*speed/3+[.3, 0, 0]
            self.assertEqual(len(motion_readback.skewered(dict(posed_joints=xyz), SK, [("dagger", "right", tip-[.6, 0, 0], tip, 0, n)])[0]), count)

    def test_a_swing_that_an_ease_stalls_is_told(self):
        bat = dict(name="bat", points=[0, 0, .9], held=[dict(joint="right-hand", startFrame=0, endFrame=40, snap=True)])
        def told(ease):
            way = lambda f, x, z, **k: dict(k, frame=f, support=self.FEET, rightHand=dict(position=[x*.45, 1.2, .1+z*.35], thumb=[x, 0, z], fingers="grip"))  # noqa: E731
            return " ".join(self.author(frames=40, objects=[bat], poses=[way(0, -1, .1), way(10, -.9, .4), way(15, -.2, 1, ease=ease), way(20, .7, .6), way(39, .7, .6)])[0]["keys"]["warnings"])
        self.assertRegex(told("accelerate"), "'bat' loses its speed at frame 15 .* The pose at frame 15 has ease accelerate, which starts from rest")
        self.assertNotIn("loses its speed", told("smooth"))

    def test_an_arm_through_the_body_fails_the_take(self):
        ask = lambda z: self.author(frames=40, poses=[dict(frame=f, support=self.FEET, rightHand=  # noqa: E731
                                                          dict(position=[.0, 1.1, z])) for f in (0, 39)])[0]["keys"]
        through, fine = ask(.0), ask(.35)
        self.assertFalse(through["passed"])
        self.assertTrue(through["warnings"][0].endswith("The take fails for it."), through["warnings"])
        self.assertTrue(fine["passed"], fine["warnings"])

    def cup(self, *held, poses, frames=130):
        rows = [dict(joint=joint+"-hand", startFrame=a, endFrame=b) for joint, a, b in held]
        return self.author(frames=frames, objects=[dict(name="cup", points=[0, 1, 0], keys=[dict(frame=0, position=[-.2, 1.05, .4])], held=rows)],
                           poses=[dict(frame=0, support=self.FEET), *[dict(row, support=self.FEET) for row in poses]])

    def test_a_cup_goes_from_hand_to_hand_and_back(self):
        on = dict(position=[0, 0, 0], space="cup", thumb=[0, 1, 0], fingers="grip")
        there = lambda x: dict(position=[x, 1.2, .4], thumb=[0, 1, 0], fingers="grip")  # noqa: E731
        result, _, tracks = self.cup(("right", 20, 60), ("left", 60, 95), ("right", 95, 125), poses=[
            dict(frame=20, rightHand=on), dict(frame=60, rightHand=there(0), leftHand=on), dict(frame=76, rightHand=dict(relax=True)),
            dict(frame=95, leftHand=there(0.05), rightHand=on), dict(frame=120, leftHand=dict(relax=True), rightHand=there(-.2))])
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        self.assertEqual([row["handleToPalmMetres"] < .005 for row in result["keys"]["held"]], [True]*3)
        at = self.carried(result, "cup")[1]
        for side, a, b in (("right", 20, 60), ("left", 60, 95), ("right", 95, 125)):
            np.testing.assert_allclose(at[a:b], solver.carried_by(tracks, SK)(side+"-hand")[1][a:b], atol=.005)

    def test_a_cup_is_put_down_and_taken_again(self):
        on = dict(position=[0, 0, 0], space="cup", thumb=[0, 1, 0], fingers="grip")
        there = lambda *v: dict(position=list(v), thumb=[0, 1, 0], fingers="grip")  # noqa: E731
        result, _, tracks = self.cup(("right", 20, 50), ("right", 90, 125), poses=[
            dict(frame=20, rightHand=on), dict(frame=49, rightHand=there(-.3, 1.05, .35)), dict(frame=70, rightHand=dict(relax=True)),
            dict(frame=90, rightHand=on), dict(frame=120, rightHand=there(-.2, 1.2, .35))])
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        at, palm = self.carried(result, "cup")[1], solver.carried_by(tracks, SK)("right-hand")[1]
        np.testing.assert_allclose(at[50:90], np.tile(at[50], (40, 1)), atol=1e-6)
        np.testing.assert_allclose(at[90:125], palm[90:125], atol=.005)

    def test_a_thing_does_not_stop_where_it_changes_hands(self):
        result, _, tracks = self.author(frames=80, objects=[dict(name="pack", keys=[dict(frame=0, position=[0, 1.2, -.15])], held=[
            dict(joint="chest", startFrame=0, endFrame=40), dict(joint="pelvis", startFrame=40, endFrame=80)])],
            poses=[dict(frame=0, move="walk", pelvis=dict(position=[0, 1, 0]), support=self.FEET), dict(frame=79, pelvis=dict(position=[0, 1, 3]), support=self.FEET)])
        step = np.diff(self.carried(result, "pack")[1][:, 2])
        self.assertGreater(step[35:45].min(), .8*np.diff(tracks["root_positions"][:, 2])[35:45].min())

    def test_a_thumb_is_aimed_on_the_near_side_too(self):
        """The forearm starts to turn from a hanging hand, where it is close to half a turn away on either side."""
        for side, s in (("left", 1), ("right", -1)):
            for at, way, most in (([-.02, 1.26, .49], [0, -1, 0], 20.), ([.1, 1.3, .4], [0, -1, 0], 20.), ([.35, 1.5, .2], [0, 0, 1], 30.)):
                row = self.author(poses=[dict(frame=0, support=self.FEET), dict(frame=30, support=self.FEET, **{
                    side+"Hand": dict(position=[s*at[0], *at[1:]], thumb=way, fingers="grip")})])[0]["keys"]["targets"][0]
                self.assertLess(row["thumbDegrees"], most, (side, at, way))

    def test_boxes_of_held_things(self):
        stand = dict(frame=0, support=self.FEET)
        # The box is written where the thing would stand at its origin, also when the fist took the thing somewhere else.
        blade = dict(name="blade", object="gun", boxMin=[-.01, .1, -.01], boxMax=[.01, .5, .01])
        gun = dict(name="gun", points=[0, 1, 0], held=[dict(joint="right-hand", startFrame=0, endFrame=40, snap=True)])
        args = dict(frames=40, objects=[gun], obstacles=[blade], poses=[dict(stand, rightHand=dict(position=[-.12, 1.1, .3], thumb=[.35, .3, -.9], fingers="grip"))])
        self.assertIn("torso", {row["part"] for row in self.author(**args)[0]["keys"]["clearance"]})
        # What lies in the fist may touch it. Put down, the thing is in the way again.
        crate = dict(name="crate", keys=[dict(frame=0, position=[-.2, 1., .45])], held=[dict(joint="right-hand", startFrame=10, endFrame=40)])
        box = dict(name="crate", object="crate", boxMin=[-.35, .85, .3], boxMax=[-.05, 1.15, .6])
        rows = self.author(frames=110, objects=[crate], obstacles=[box], poses=[
            stand, dict(frame=10, support=self.FEET, rightHand=dict(position=[-.38, 1., .45])), dict(frame=39, support=self.FEET, rightHand=dict(position=[-.38, 1., .45])),
            dict(frame=60, support=self.FEET, rightHand=dict(relax=True)), dict(frame=90, support=self.FEET, rightHand=dict(position=[-.2, 1., .45]))])[0]["keys"]
        self.assertTrue(rows["clearance"] and all(row["startFrame"] >= 48 for row in rows["clearance"]), rows["clearance"])
        self.assertNotIn("floats beside", " ".join(rows["warnings"]))

    def test_a_hand_left_behind_with_a_thing_is_told_to_come_along(self):
        keys = self.author(frames=110, objects=[dict(name="cup", keys=[dict(frame=0, position=[-.2, 1.05, .4])], held=[dict(joint="right-hand", startFrame=20, endFrame=110)])],
                           poses=[dict(frame=0, support=self.FEET), dict(frame=20, support=self.FEET, move="walk", pelvis=dict(position=[0, 1, 0]), rightHand=dict(position=[0, 0, 0], space="cup", fingers="grip")),
                                  dict(frame=109, support=self.FEET, pelvis=dict(position=[0, 1, 2]))])[0]["keys"]
        self.assertIn("Give it a position with space chest", " ".join(keys["warnings"]))

    def test_snap_puts_the_handle_into_the_fist(self):
        result, _, tracks = self.author(frames=40, objects=[dict(name="gun", points=[0, 0, 1], held=[dict(joint="left-hand", startFrame=0, endFrame=40, snap=True)])],
                                        poses=[dict(frame=0, support=self.FEET, leftHand=dict(position=[.2, 1.3, .45], thumb=[0, 0, 1], fingers="grip"))])
        turned, at = self.carried(result, "gun")
        r, p = solver.carried_by(tracks, SK)("left-hand")
        np.testing.assert_allclose(at, p, atol=1e-4)
        self.assertGreater(turned[0, 2, 2], .97)

    def test_a_sword_goes_on_along_the_arm_and_a_pistol_as_well(self):
        # A fist alone cannot point along its forearm. What it holds can.
        reach = dict(position=[-.15, 1.35, .62], thumb=[0, 0, 1], fingers="grip")
        poses = [dict(frame=0, support=self.FEET, rightHand=dict(reach, position=[-.2, 1.2, .35], thumb=[0, .8, .6])), dict(frame=30, support=self.FEET, rightHand=reach)]
        for points, more, lean in (([0, 1, 0], {}, (0, 50)), ([0, 0, .2], dict(leanDegrees=90), (90, 90))):
            args = dict(frames=40, poses=poses, objects=[dict(name="thing", points=points, held=[
                dict(joint="right-hand", startFrame=0, endFrame=40, snap=True, **more)])])
            result, data, _ = self.author(**args)
            self.assertTrue(motion_keys.verify(data, args, json.loads(json.dumps(result)))["passed"])
            row = next(r for r in result["keys"]["targets"] if r["frame"] == 30)
            self.assertLess(row["thumbDegrees"], 25)
            self.assertTrue(lean[0] <= row["leansInFist"] <= lean[1], row)
            turned, _ = self.carried(result, "thing")
            way = turned[30] @ np.array(points)/np.linalg.norm(points)
            self.assertGreater(way[2], .9)
            with self.assertRaisesRegex(ValueError, "Leans does not match"):
                forged = copy.deepcopy(result["keys"])
                forged["leans"][0]["lean"][0][1] = 120.
                motion_keys.verify(data, args, dict(keys=forged))

    def test_where_it_points_is_measured_on_the_thing(self):
        feet = dict(support=self.FEET)
        up, ahead = dict(position=[0, 0, 0], space="sword", thumb=[0, 1, 0], fingers="grip"), dict(position=[-.15, 1.3, .55], thumb=[0, 0, 1], fingers="grip")
        sword = dict(name="sword", points=[0, 1, 0], keys=[dict(frame=0, position=[-.2, 1.05, .4])])
        # Taken two frames after the pose that takes it.
        args = dict(frames=60, objects=[dict(sword, held=[dict(joint="right-hand", startFrame=17, endFrame=60)])], poses=[
            dict(feet, frame=0), dict(feet, frame=15, ease="hold", rightHand=up), dict(feet, frame=50, rightHand=ahead)])
        result, data, _ = self.author(**args)
        row = next(r for r in result["keys"]["targets"] if r["frame"] == 50)
        turned, _ = self.carried(result)
        self.assertAlmostEqual(row["thumbDegrees"], np.degrees(np.arccos(np.clip(turned[50][2, 1], -1, 1))), delta=.2)
        self.assertLess(row["thumbDegrees"], 25)
        self.assertLess(np.degrees(np.linalg.norm(solver.vector(turned[:-1].swapaxes(1, 2) @ turned[1:]), axis=1)).max(), 12)
        # A report cannot say that it leans another way than the hand tells.
        self.assertTrue(motion_keys.verify(data, args, json.loads(json.dumps(result)))["passed"])
        forged = copy.deepcopy(result["keys"])
        forged["leans"][0]["lean"][-1][1] = 10.
        with self.assertRaisesRegex(ValueError, "Leans does not match"):
            motion_keys.verify(data, args, dict(keys=forged))
        # Two long things in one hand, and one that lies across it: the first two lean, the last stays and the thumb side is told.
        pair = [dict(sword, name=name, points=[0, .2, 0], held=[dict(joint="right-hand", startFrame=15, endFrame=60)]) for name in ("fork", "spoon")]
        args["objects"], args["poses"][1] = pair, dict(feet, frame=15, ease="hold", rightHand=dict(up, space="fork"))
        result, data, _ = self.author(**args)
        self.assertEqual(len(result["keys"]["leans"]), 2)
        self.assertTrue(motion_keys.verify(data, args, json.loads(json.dumps(result)))["passed"])
        args["objects"] = [dict(sword, name="fork", points=[.3, 0, 0], held=pair[0]["held"])]
        result, data, _ = self.author(**args)
        self.assertEqual(result["keys"]["leans"][0]["lean"], [])
        self.assertNotIn("leansInFist", next(r for r in result["keys"]["targets"] if r["frame"] == 50))
        self.assertTrue(motion_keys.verify(data, args, json.loads(json.dumps(result)))["passed"])
        # Without a thing a thumb that stays off is told, and nothing fails.
        keys = self.author(poses=[dict(feet, frame=0), dict(feet, frame=30, rightHand=dict(ahead, position=[-.15, 1.35, .6]))])[0]["keys"]
        self.assertTrue(keys["passed"], keys["warnings"])
        self.assertNotIn("misses its position", " ".join(keys["warnings"]))

    def test_the_arm_keeps_its_side_when_the_body_pushes_it_out(self):
        # A sword swung from behind the shoulder to ahead turned the fist upside down, because the second solution forgot the first.
        pose = lambda f, at, way: dict(frame=f, support=self.FEET, rightHand=dict(position=at, thumb=way, fingers="grip"))  # noqa: E731
        keys = self.author(poses=[pose(0, [.15, 1.2, .5], [-.1, -.35, -.93]), pose(6, [.18, 1.19, .6], [0, -.36, -.93]), pose(10, [-.24, 1.29, .43], [-.9, -.12, -.42]),
                                  pose(14, [-.06, 1.23, .51], [-.5, -.05, .86]), pose(18, [.17, 1.18, .48], [.26, -.05, .96]), pose(40, [-.01, 1.05, .34], [0, .3, .95])],
                           objects=[dict(name="sword", points=[0, 1, 0], held=[dict(joint="right-hand", startFrame=0, endFrame=41, snap=True)])])[0]["keys"]
        self.assertLess(max(row["thumbDegrees"] for row in keys["targets"]), 40, keys["targets"])

    def test_contradictions_about_who_holds_are_refused(self):
        pose, hold = dict(frame=0, support=self.FEET), dict(joint="right-hand", startFrame=10, endFrame=30)
        sword = dict(name="sword", points=[0, 1, 0], keys=[dict(frame=0, position=[0, 1, 0])], held=[hold])
        at = dict(position=[0, 0, 0], space="sword")
        for args, text in ((dict(objects=[dict(name="sword")]), "needs keys"),
                           (dict(objects=[dict(sword, held=[hold, dict(hold, joint="left-hand", startFrame=20)])]), "two holds"),
                           (dict(objects=[dict(sword, keys=[dict(frame=0, position=[0, 1, 0]), dict(frame=20, position=[0, 1, 1])])]), "holds 'sword' from frame 10"),
                           (dict(objects=[sword], poses=[pose, dict(frame=20, rightHand=at)]), "holds from frame 10 to 30"),
                           (dict(objects=[sword], contacts=[dict(joint="right-hand", object="sword", startFrame=10, endFrame=30)]), "follows the hand"),
                           (dict(objects=[dict(name="sword", held=[dict(hold, snap=True)])]), "with snap needs a hand and objects"),
                           (dict(objects=[sword, dict(sword, name="cup", held=[dict(hold, joint="left-hand")])],
                                 poses=[pose, dict(frame=20, rightHand=dict(at, space="cup"), leftHand=at)]), "Give one of them its place"),
                           (dict(objects=[dict(sword, held=[dict(hold, startFrame=32, endFrame=36), hold])]), "in the order of its frames"),
                           (dict(objects=[dict(name="sword", held=[dict(hold, joint="pelvis")])]), "says nowhere where 'sword' is"),
                           (dict(objects=[sword], poses=[pose, dict(frame=35, leftFoot=at)]), "Feet are placed before"),
                           (dict(poses=[dict(pose, rightHand=dict(position=[-.2, 1, .3], thumb=[0, 0, 0]))]), "thumb must not be zero"),
                           (dict(poses=[dict(pose, rightHand=dict(position=[-.2, 1, .3], thumb=[0, 1, 0], wristDegrees=10))]), "not both")):
            with self.subTest(text), self.assertRaisesRegex(ValueError, text):
                motion_keys.validate(dict(dict(frames=40, poses=[pose]), **args))


class ReviewSceneTests(unittest.TestCase):
    def test_the_preview_knows_where_boxes_and_objects_are(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest import mock
        import engine
        args = dict(characterScale=2., poses=[dict(frame=0)], obstacles=[
            dict(name="table", boxMin=[0, 0, 1], boxMax=[1, .8, 2]), dict(name="leaf", boxMin=[0, 0, 0], boxMax=[1, 2, .1], object="door")],
            objects=[dict(name="door", origin=[0, 0, 0], keys=[dict(frame=0, degrees=0), dict(frame=10, degrees=90)])])
        with tempfile.TemporaryDirectory() as d, mock.patch.object(engine, "HOME", Path(d)), mock.patch.object(plugin, "HOME", Path(d)):
            job = Path(d)/"jobs"/"a"
            job.mkdir(parents=True)
            self.assertIsNone(engine.review_scene("jobs/a/motion.npz", 11))
            for broken in ("{", "", "[]", '{"name": "motion_keyframe", "args": null}', '{"name": "motion_keyframe", "args": {"objects": [1]}}'):
                (job/"request.json").write_text(broken, encoding="utf-8")
                self.assertIsNone(engine.review_scene("jobs/a/motion.npz", 11))
            for name, request in (("motion_keyframe", args), ("motion_keyframe", dict(poses=[])), ("motion_compose", args)):
                (job/"request.json").write_text(json.dumps(dict(name=name, args=request)), encoding="utf-8")
                if request is not args or name != "motion_keyframe":
                    self.assertIsNone(engine.review_scene("jobs/a/motion.npz", 11))
                    continue
                scene = engine.review_scene("jobs/a/motion.npz", 11)
                self.assertEqual((scene["corners"].shape, scene["points"].shape), ((2, 11, 8, 3), (1, 11, 3)))
                # In the size of the clip, which is drawn before the character is scaled.
                np.testing.assert_allclose(scene["corners"][0, 5, 7], [.5, .4, 1.])
                np.testing.assert_allclose(scene["corners"][1, 0, 1], [.5, 0, 0], atol=1e-9)
                # + turns from +Z to +X, so a leaf along +X ends along -Z.
                np.testing.assert_allclose(scene["corners"][1, 10, 1], [0, 0, -.5], atol=1e-9)
            for other in ("inbox/a.npz", "motions/a/motion.json", None):
                self.assertIsNone(engine.review_scene(other, 11))


if __name__ == "__main__":
    unittest.main()
