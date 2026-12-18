"""Rig-relative gesture cues on known rotations and adversarial phase windows."""
import json
import unittest

import jsonschema
import numpy as np
from scipy.spatial.transform import Rotation

import motion_audition as audition
import motion_biomechanics as bio
import motion_gestures as gestures
import motion_hyperlink as link
import motion_intent as intent
from motion_quality import pose_tracks
import plugin
from test_motion_ik import pose


def align(neutral, targets):
    a = neutral / np.linalg.norm(neutral)
    b = targets / np.linalg.norm(targets, axis=1, keepdims=True)
    rotation = np.cross(a, b)
    length = np.linalg.norm(rotation, axis=1)
    return Rotation.from_rotvec(rotation * (np.arctan2(length, b @ a)/np.maximum(length, 1e-9))[:, None]).as_matrix()


def sequence(kind, side="right", n=77, *, frames=60, transform=False):
    sk, r, p = pose(n, frames=frames)
    rest = sk.neutral_joints.numpy().astype(float)
    t = np.linspace(0., 1., frames)
    ones, zero = np.ones_like(t), np.zeros_like(t)
    xyz = lambda x, y, z: np.column_stack([x*ones, y*ones, z*ones])
    if transform:
        p[:, 1] += .5*np.sin(t*6*np.pi)
        p[:, 0] += 2.*t
        r[:, 0] = Rotation.from_euler("yx", np.column_stack([t*5., t*.45])).as_matrix()
    if kind == "look-up":
        head = sk.bone_order_names.index("head" if n == 22 else "Head")
        r[:, head] = Rotation.from_euler("x", -32., degrees=True).as_matrix()
        return sk, r, p
    refs = bio._references(sk)
    for hand in gestures.HANDS:
        upper = lower = axis = xyz(.02, -1., .01)
        if hand == side:
            if kind in ("wave", "stop-hand", "twitch", "wrist-wave"):
                upper = xyz(0., -.6, .8)
                wave = .8*np.sin(5.*np.pi*t)
                lower = xyz(wave if kind == "wave" else zero, .9, .45)
                axis = xyz(wave if kind == "wrist-wave" else zero, 1., .1)
                if kind == "twitch":
                    lower[:, 0] = .025*np.sin(t*26.*np.pi)
            elif kind == "point":
                upper, lower, axis = xyz(.1, -.1, 1.), xyz(0., .1, 1.), xyz(.02, .1, 1.)
            elif kind == "lower-hand":
                angle = .5*np.pi*np.clip((t-.18)/.48, 0., 1.)
                upper = lower = axis = xyz(.02, -np.sin(angle), np.cos(angle))
            elif kind == "running":
                angle = .8*np.sin(t*9.*np.pi)
                upper = xyz(.02, -np.cos(angle), np.sin(angle))
                lower = axis = xyz(0., np.sin(angle), np.cos(angle))
        shoulder, elbow = refs[hand+"UpperArm"]
        wrist = refs[hand+"Forearm"][1]
        arm = align(rest[elbow]-rest[shoulder], upper)
        forearm = align(rest[wrist]-rest[elbow], lower)
        r[:, shoulder] = arm
        r[:, elbow] = arm.transpose(0, 2, 1) @ forearm
        if n != 22:
            tip = sk.bone_order_names.index(hand.title()+"HandMiddleEnd")
            r[:, wrist] = forearm.transpose(0, 2, 1) @ align(rest[tip]-rest[wrist], axis)
    return sk, r, p


def tracks(*args, **kwargs):
    sk, r, p = sequence(*args, **kwargs)
    return sk, pose_tracks(r, p, sk, 30.)


class GestureCues(unittest.TestCase):
    def test_mirrored_arm_gestures_follow_the_selected_hand_and_torso(self):
        for n in (22, 30, 77):
            for hand in gestures.HANDS:
                other = "left" if hand == "right" else "right"
                for kind in ("wave", "stop-hand", "point", "lower-hand"):
                    with self.subTest(n=n, hand=hand, kind=kind):
                        sk, data = tracks(kind, hand, n, transform=True)
                        match = gestures.measure(data, sk, 30., kind, hand=hand, start=300)
                        self.assertEqual(match["status"], "supported", match)
                        self.assertEqual(match["reason"], gestures.REASONS[kind])
                        self.assertTrue(300 <= match["metrics"]["peakFrame"] < 360)
                        if n == 22:
                            self.assertIsNone(match["metrics"]["handUp"])
                        wrong = gestures.measure(data, sk, 30., kind, hand=other)
                        self.assertEqual((wrong["status"], wrong["reason"]), ("conflict", "opposite_hand"), wrong)
                        json.dumps(match, allow_nan=False)
                        gestures.verify(match, dict(startFrame=300, endFrame=360, gesture=kind, hand=hand), False)

    def test_rigid_hand_rotation_can_wave_without_articulated_fingers(self):
        sk, data = tracks("wrist-wave")
        cue = gestures.measure(data, sk, 30., "wave")
        self.assertEqual(cue["status"], "supported", cue)
        self.assertGreaterEqual(cue["metrics"]["reversals"], 2)
        self.assertNotEqual(gestures.measure(data, sk, 30., "stop-hand")["status"], "supported")
        # Neither an animated finger alone nor a hand tip edited in a cache
        # can change the rigid wrist reference axis.
        tip = sk.bone_order_names.index("RightHandMiddleEnd")
        data["posed_joints"][:, tip] = 50.
        self.assertEqual(cue, gestures.measure(data, sk, 30., "wave"))

    def test_separate_raises_do_not_hide_a_shorter_wave_or_turn_pulses_into_a_wave(self):
        sk, hold, p = sequence("stop-hand", frames=90)
        _, rest, _ = sequence("rest", frames=90)
        _, wave, _ = sequence("wave", frames=30)
        hold[50:60] = rest[50:60]
        hold[60:] = wave
        cue = gestures.measure(pose_tracks(hold, p, sk, 30.), sk, 30., "wave", start=100)
        self.assertEqual(cue["status"], "supported", cue)
        self.assertTrue(160 <= cue["metrics"]["peakFrame"] < 190)
        for i in range(0, 80, 10):
            rest[i:i+5] = wave[5:10]
        cue = gestures.measure(pose_tracks(rest, p, sk, 30.), sk, 30., "wave")
        self.assertNotEqual(cue["status"], "supported", cue)

    def test_fast_swing_whole_body_tilt_and_one_frame_are_not_deliberate_gestures(self):
        for label in ("running", "rest"):
            sk, data = tracks(label, transform=True)
            for kind in gestures.KINDS:
                cue = gestures.measure(data, sk, 30., kind)
                self.assertNotEqual(cue["status"], "supported", (kind, label, cue))
        sk, data = tracks("twitch")
        self.assertNotEqual(gestures.measure(data, sk, 30., "wave")["status"], "supported")
        for kind in gestures.KINDS:
            sk, r, p = sequence(kind)
            _, down, _ = sequence("rest")
            down[17] = r[17]
            cue = gestures.measure(pose_tracks(down, p, sk, 30.), sk, 30., kind)
            self.assertNotEqual(cue["status"], "supported", (kind, cue))

    def test_look_up_needs_a_calibrated_rotation_not_a_head_position(self):
        for n in (30, 77):
            sk, data = tracks("look-up", n=n)
            cue = gestures.measure(data, sk, 30., "look-up")
            self.assertEqual(cue["status"], "supported", cue)
            self.assertIsNone(cue["hand"])
            self.assertGreater(cue["metrics"]["peakPitchDegrees"], 25.)
            data["global_rot_mats"] = None
            cue = gestures.measure(data, sk, 30., "look-up")
            self.assertEqual((cue["status"], cue["reason"], cue["metrics"]),
                             ("inconclusive", "head_orientation_unknown", {}))
        sk, data = tracks("look-up", n=22)
        self.assertEqual(gestures.measure(data, sk, 30., "look-up")["reason"], "head_orientation_unknown")
        sk, r, p = sequence("look-up")
        r[:, 0] = Rotation.from_euler("x", 45., degrees=True).as_matrix()
        downward = gestures.measure(pose_tracks(r, p, sk, 30.), sk, 30., "look-up")
        self.assertNotEqual(downward["status"], "supported", downward)

    def test_missing_or_untrusted_references_are_unknown(self):
        sk, data = tracks("wave")
        for changed, options, reason in ((data, dict(estimated=True), "estimated_source"),
                (dict(data, posed_joints=None), {}, "missing_reference"),
                ({k: v[:5] for k, v in data.items()}, {}, "insufficient_samples")):
            cue = gestures.measure(changed, sk, 30., "wave", **options)
            self.assertEqual((cue["status"], cue["reason"], cue["metrics"]), ("inconclusive", reason, {}))
        robot, _, _ = pose(34)
        self.assertEqual(gestures.measure(data, robot, 30., "stop-hand")["reason"], "unsupported_skeleton")
        data["posed_joints"][:, sk.bone_order_names.index("RightHand")] = np.nan
        self.assertEqual(gestures.measure(data, sk, 30., "wave")["reason"], "missing_reference")

    def test_gesture_input_does_not_accept_free_text_or_an_ambiguous_hand(self):
        schema = plugin.TOOLS["motion_audition"]["inputSchema"]
        base = dict(startFrame=15, endFrame=60)
        for options in (dict(gesture="smile"), dict(gesture="wave", hand="both"),
                        dict(gesture="look-up", hand="left"), dict(hand="right", intent="turn")):
            args = dict(motions=["inbox/a.npz"], phases=[dict(startFrame=0, endFrame=15, intent="walk"),
                                                         dict(base, **options)])
            with self.assertRaises(ValueError):
                audition.validate(args)
            with self.assertRaises(jsonschema.ValidationError):
                jsonschema.validate(args, schema)
        self.assertTrue(link.capabilities()["capabilities"]["phaseGestures"])


class StepBoundaries(unittest.TestCase):
    def setUp(self):
        self.sk, self.data = tracks("rest")
        labels = np.zeros((60, 4), bool)
        labels[:, 2:] = True  # stable opposite foot
        labels[12:20, :2] = True
        labels[30:42, :2] = True
        self.data["foot_contacts"] = labels
        self.data["posed_joints"] = self.data["posed_joints"].copy()
        for joint in self.sk.left_foot_joint_idx:
            self.data["posed_joints"][~labels[:, 0], int(joint), 1] += .05

    def window(self, start, end):
        partial = {k: v[start:end] for k, v in self.data.items()}
        return intent.step_events(partial, self.sk, source=self.data, offset=start)

    def test_every_partition_counts_each_event_once_at_the_first_supported_key(self):
        self.assertTrue(link.capabilities()["capabilities"]["phaseStepContext"])
        for split in range(5, 56):
            a, b = self.window(0, split), self.window(split, 60)
            self.assertEqual(a["stepFrames"]+b["stepFrames"], [12, 30], split)
            self.assertEqual(a["steps"]+b["steps"], 2)
            self.assertEqual(a["stepContext"], "source_2off_2on_v1")
            self.assertTrue(all(f < split for f in a["stepFrames"]))
            self.assertTrue(all(f >= split for f in b["stepFrames"]))

    def test_opening_stance_is_not_a_step_and_missing_source_edges_are_unknown(self):
        labels = self.data["foot_contacts"]
        labels[:, :2] = True
        self.assertEqual(self.window(0, 30)["steps"], 0)
        labels[0, :2] = False
        self.assertIsNone(self.window(0, 30)["steps"])
        self.assertIsNone(self.window(1, 30)["steps"])
        labels[-4:-1, :2] = False
        self.assertIsNone(self.window(30, 60)["steps"])
        self.assertEqual(self.window(30, 59)["steps"], 0)


if __name__ == "__main__":
    unittest.main()
