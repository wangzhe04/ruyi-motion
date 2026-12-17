"""Right-arm lineage, window and native comparison checks without starting the model or Godot."""
import copy
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from verify_motion_patch import ARM, channel_changes, check_span, native_check, subtree


class PatchReadback(unittest.TestCase):
    def setUp(self):
        self.spec = dict(bodyPart="right-arm", startFrame=15, endFrame=45, frames=60, strength=.8, blendFrames=5)
        self.source = dict(path="jobs/"+"a"*32+"/03/motion.npz", sha256="a"*64,
                           joints=77, frames=60, fps=30, skeleton="somaskel77")
        self.patch = dict(self.source, path="jobs/"+"b"*32+"/01/motion.npz", sha256="b"*64)
        path = self.source["path"]
        self.link = dict(replaceRange=dict(self.spec, source=path, generatedFrames=30, preservedFrames=30),
                         sources=[path], sourceHashes={path: self.source["sha256"]})

    def test_exact_parent_and_span_required(self):
        args = self.source, self.patch, self.link
        self.assertEqual(check_span(*args, False), self.spec)
        with self.assertRaises(ValueError):
            check_span(*args, True)
        for bad in (dict(self.link, sourceHashes={self.source["path"]: "c"*64}),
                    dict(self.link, sources=[self.patch["path"]]),
                    dict(self.link, replaceRange=dict(self.link["replaceRange"], bodyPart="right-hand")),
                    dict(self.link, replaceRange=dict(self.link["replaceRange"], endFrame=46))):
            with self.assertRaises(ValueError):
                check_span(self.source, self.patch, bad, False)

    def test_source_channels_are_compared_as_bytes(self):
        left = dict(root_positions=np.zeros((60, 3)), local_rot_mats=np.zeros((60, 3, 3, 3)))
        masks = {3: subtree(["Hips", "RightShoulder", "RightArm"], [-1, 0, 1])}
        right = copy.deepcopy(left)
        right["local_rot_mats"][23, 2] = 1
        report = channel_changes(left, right, masks, self.spec)
        self.assertEqual(report["local_rot_mats"]["changedWindow"], [23, 24])
        self.assertTrue(report["local_rot_mats"]["firstInnerKeyEqual"])
        self.assertTrue(report["local_rot_mats"]["lastInnerKeyEqual"])
        for key, loc in (("root_positions", (20, 0)), ("local_rot_mats", (22, 0)),
                         ("local_rot_mats", (15, 2)), ("local_rot_mats", (45, 2))):
            bad = copy.deepcopy(right)
            bad[key][loc] = -0.
            with self.assertRaises(ValueError):
                channel_changes(left, bad, masks, self.spec)

    @staticmethod
    def scene():
        names = ["Hips", "LeftHand", "Head"] + list(ARM) + [str(i) for i in range(14)]
        channels = {key: dict(all="a"*64, protected="b"*64, interpolation=1) for key in names + ["RootPosition"]}
        scene = dict(channels=channels, names=names, samples=[
            dict(rotations=[[0, 0, 0, 1] for _ in names], points=[[0., 0., 0.] for _ in range(22)]) for _ in range(270)])
        trace = dict(engine="fixture", Original=scene, Patched=copy.deepcopy(scene))
        patch = trace["Patched"]
        patch["channels"]["RightUpperArm"]["all"] = "c"*64
        patch["samples"][241]["rotations"][4] = Rotation.from_euler("z", 5., degrees=True).as_quat()
        patch["samples"][241]["points"][6][0] = .12
        return trace

    def test_measured_late_change_not_just_a_long_source(self):
        trace = self.scene()
        spec = dict(self.spec, startFrame=220, endFrame=250, frames=270)
        proof = native_check(trace, spec, True)
        self.assertEqual(proof["changedWindow"], [241, 242])
        self.assertEqual(proof["after8Seconds"]["framesChecked"], 30)
        self.assertEqual(proof["after8Seconds"]["maxWristMetres"], .12)
        self.assertAlmostEqual(proof["windowPeaks"]["Patched"]["wristSpeedMetresPerSecond"], 3.6)
        self.assertAlmostEqual(proof["windowPeaks"]["Patched"]["wristVelocityGapMetresPerSecond"], 7.2)
        self.assertEqual(proof["windowPeaks"]["Patched"]["wristSpeedFrames"], [240, 242])
        self.assertAlmostEqual(proof["windowPeaks"]["Patched"]["armAngularSpeedDegreesPerSecond"], 150.)
        self.assertEqual(proof["windowPeaks"]["Original"]["armAngularSpeedDegreesPerSecond"], 0.)
        changed = trace["Patched"]["samples"]
        changed[239], changed[241] = changed[241], changed[239]
        self.assertEqual(native_check(trace, spec)["after8Seconds"]["editedFrames"], 0)
        with self.assertRaises(ValueError):
            native_check(trace, spec, True)

    def test_changed_raw_anchor_or_unselected_track_is_rejected(self):
        trace = self.scene()
        spec = dict(self.spec, startFrame=220, endFrame=250, frames=270)
        for key, field in (("RightShoulder", "protected"), ("LeftHand", "all"), ("RootPosition", "all")):
            bad = copy.deepcopy(trace)
            bad["Patched"]["channels"][key][field] = "d"*64
            with self.assertRaises(ValueError):
                native_check(bad, spec)
        trace["Patched"]["samples"][243]["points"][2][2] = .001
        with self.assertRaises(ValueError):
            native_check(trace, spec)


if __name__ == "__main__":
    unittest.main()
