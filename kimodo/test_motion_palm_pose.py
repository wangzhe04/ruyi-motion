"""Optional palm-up carry. These checks use a small tray in a separate, level scene."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np

import motion_continue
import motion_fit
import motion_fit_solve
import motion_fixes
import motion_keys
import motion_mirror
import motion_rules


def tray(*, shift=0., length=.24):
    shape = dict(shape="open", thumb=-.22, spread=.045,
                 **{name:[-.25, .025, .01] for name in ("index", "middle", "ring", "pinky")})
    pose = dict(readyFrame=24, pitchDegrees=18., rollDegrees=6.,
                heading=[dict(frame=24, degrees=80.), dict(frame=50, degrees=95.)])
    span = dict(startFrame=26, endFrame=72, joint="left-hand")
    poses = []
    for f, x, y, z in ((0, 0., 0., 0.), (12, .29, 1.01, .18), (24, .212, 1.22, .208),
                       (30, .212, 1.22, .208), (50, .212, 1.285, .238), (71, .21, 1.28, .243)):
        hand = dict(position=[x, y+shift, z], fingers=deepcopy(shape)) if f else dict(relax=True)
        poses.append(dict(frame=f, pelvis=dict(position=[0., .99, -.125]), leftHand=hand,
                          leftFoot=dict(position=[.11, 0., -.12]), rightFoot=dict(position=[-.11, 0., -.12]),
                          support=["left-foot", "right-foot"]))
    return dict(frames=72, layers=dict(alive=0.), poses=poses,
                objects=[dict(name="tray", origin=[.149, 1.224, .213], held=[dict(span, hangs=True, level=True, palmPose=pose)])],
                obstacles=[dict(name="solid", object="tray", kind="body", boxMin=[.069, 1.224, .213-length/2],
                                boxMax=[.229, 1.329, .213+length/2])],
                taskChecks=dict(holds=[dict(span, object="tray")],
                                touches=[dict(span, object="tray", evidence="palmBelow", onSolid="solid")]))


def measured(args):
    import compose
    trial = motion_fixes.evidence(deepcopy(args), None, args["frames"], compose.skeleton(77), {}, False)
    return motion_keys.assess(*trial), trial[3]


def retimed(request, ratio):
    # Synthetic old and new travel magnitudes exercise the actual time map and its rounding.
    frames = request["frames"]
    xyz = np.arange(frames)[:, None, None]*np.ones((1, 5, 3))*.02
    names = ["Hips", "LeftHand", "RightHand", "LeftFoot", "RightFoot"]
    return motion_fit_solve.retimed(request, *(SimpleNamespace(xyz=xyz*k, names=names) for k in (1., ratio)))


class PalmPose(unittest.TestCase):
    def test_does_not_reinterpret_an_older_receipt(self):
        with motion_rules.by(43), self.assertRaisesRegex(ValueError, "requires rules 44"):
            motion_keys.validate(tray())

    def check_contact(self, args):
        report, data = measured(args)
        self.assertTrue(report["passed"], report["warnings"])
        self.assertTrue(report["task"]["geometryPassed"])
        self.assertTrue(report["task"]["declaredPassed"])
        row = report["task"]["checks"]["touches"][0]
        self.assertEqual(row["withinFrames"], row["endFrame"]-row["startFrame"])
        self.assertGreater(row["signedMetres"], 0.)
        np.testing.assert_allclose(np.linalg.det(data["local_rot_mats"]), 1., atol=1e-5)
        return data

    def test_guides_only_three_arm_joints(self):
        args = tray()
        copy = deepcopy(args)
        data = self.check_contact(args)
        self.assertEqual(copy, args)
        del copy["objects"][0]["held"][0]["palmPose"]
        original, old = measured(copy)
        self.assertFalse(original["task"]["declaredPassed"])
        np.testing.assert_array_equal(old["root_positions"], data["root_positions"])
        mask = np.ones(77, bool)
        mask[12:15] = False
        np.testing.assert_array_equal(old["local_rot_mats"][:, mask], data["local_rot_mats"][:, mask])

    def test_mirror_move_and_another_size(self):
        self.check_contact(motion_mirror.request(tray()))
        self.check_contact(motion_fit.moved(tray(), [1.23, .2, -.57], -50.))
        self.check_contact(tray(length=.16))

    def test_misses_are_reported(self):
        for dz in (-.018, .018):
            report, _ = measured(tray(shift=dz))
            self.assertFalse(report["task"]["declaredPassed"])
            row = report["task"]["checks"]["touches"][0]
            self.assertEqual(row["withinFrames"], 0)
            self.assertGreater(abs(row["signedMetres"]), row["toleranceMetres"])

    def test_retime_preserves_hold_and_rolls_back_collapsed_keys(self):
        for ratio in (.75, 1.5):
            source = tray()
            result, note = retimed(source, ratio)
            self.assertNotEqual(note["before"], note["after"])
            hold = result["objects"][0]["held"][0]
            pose = hold["palmPose"]
            for key, i in zip(pose["heading"], (2, 4)):
                self.assertEqual(result["poses"][i]["frame"], key["frame"])
            self.assertEqual(pose["readyFrame"], result["poses"][2]["frame"])
            self.assertEqual(hold["endFrame"], result["frames"])
            self.check_contact(result)
        # A compressed interval may map adjacent headings to the same frame.
        source = tray()
        pose = source["objects"][0]["held"][0]["palmPose"]
        pose["heading"] = [dict(frame=f, degrees=80.) for f in range(24, 45)]
        reverted, note = retimed(source, .75)
        self.assertEqual(note, {})
        self.assertEqual(reverted, source)

    def test_invalid_or_competing_controls(self):
        for hold_change in (dict(readyFrame=30), dict(readyFrame=0), dict(rollDegrees=60.),
                            dict(heading=[]), dict(heading=[dict(frame=3, degrees=0), dict(frame=3, degrees=1)])):
            args = tray()
            args["objects"][0]["held"][0]["palmPose"].update(hold_change)
            with self.assertRaisesRegex(ValueError, "palmPose"):
                motion_keys.validate(args)
        for conflict in (dict(thumb=[0., 1., 0.]), dict(swivelDegrees=0.), dict(wristDegrees=4.),
                         dict(space="pelvis"), dict(palm="outward")):
            args = tray()
            args["poses"][2]["leftHand"].update(conflict)
            with self.assertRaisesRegex(ValueError, "palmPose"):
                motion_keys.validate(args)

    def test_continuation_does_not_repeat_approach(self):
        source = tray()["objects"][0]
        state = dict(quaternions=[[0.,0.,0.,1.]]*72, positions=[[0.,1.,0.]]*72)
        still = motion_continue._still(source, state, 30, dict(frames=35))
        binding = still["held"][0]
        self.assertNotIn("palmPose", binding)
        self.assertTrue(binding["hangs"] and binding["level"])
        self.assertEqual((binding["startFrame"], binding["endFrame"]), (0, 35))
        self.assertIn("palmPose", source["held"][0])


if __name__ == "__main__":
    unittest.main()
