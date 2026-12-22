"""A take that goes on where another one stands: body, hands, doors and the things around."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from jsonschema import validate

import compose
import engine
import motion_continue
import motion_keys
import motion_keys_solve as solver
import plugin

GROUND = ["left-foot@ground", "right-foot@ground"]


def opening(**more):
    """Somebody stands at a door, takes the handle and pushes it open by 35 degrees."""
    feet = dict(leftFoot=dict(position=[.08, 0, -.46]), rightFoot=dict(position=[-.16, 0, -.30]))
    return dict(dict(kits=[dict(preset="house-door")], frames=40, poses=[
        dict(frame=0, name="stands", support=GROUND, pelvis=dict(position=[-.12, .99, -.46], yawDegrees=0), **feet),
        dict(frame=12, name="takes the handle", support=GROUND, pelvis=dict(position=[-.12, .985, -.45]), rightHand=dict(anchor="handle")),
        dict(frame=39, name="pushes", support=GROUND, pelvis=dict(position=[-.14, .965, -.27]), spine=dict(leanDegrees=10), rightHand=dict(anchor="handle"))],
        objects=[dict(name="door", drive=dict(strokes=[dict(to=16, startFrame=14, endFrame=39)]))]), **more)


class ContinueTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        for sub in ("jobs", "inbox", "motions"):
            (self.home/sub).mkdir()
        for module in (plugin, engine):
            self.enterContext(patch.object(module, "HOME", self.home))

    def job(self, letter, args):
        """The job as the server would run it: written out at admission, solved by the worker."""
        folder = self.home/"jobs"/(letter*32)
        folder.mkdir()
        validate(args, plugin.TOOLS["motion_keyframe"]["inputSchema"])
        authored = motion_keys.timed(motion_continue.expand(args, self.home))
        plain = motion_keys.prepared(authored)
        motion_keys.validate(plain)
        plugin.save(folder/"request.json", dict(name="motion_keyframe", args=plain, authored=authored))
        result = engine.execute(folder, "motion_keyframe", plain, lambda stage: None)
        return f"jobs/{folder.name}/motion.npz", authored, engine.arrays(folder/"motion.npz"), json.loads((folder/"objects.json").read_text("utf8")), result

    def test_body_hand_and_door_go_on(self):
        source, _, before, things, result = self.job("a", opening())
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        after = dict(continues=dict(source=source), frames=31, objects=[dict(name="door", drive=dict(strokes=[dict(to=24, startFrame=2, endFrame=26)]))], poses=[
            dict(frame=28, name="pushes on", support=GROUND, pelvis=dict(position=[-.14, .955, -.22]), rightHand=dict(anchor="handle"))])
        given = copy.deepcopy(after)
        _, authored, then, moved, result = self.job("b", after)
        self.assertEqual(after, given)
        self.assertNotIn("continues", authored)
        self.assertEqual(authored["kits"], [dict(preset="house-door")])
        first = authored["poses"][0]
        self.assertEqual((first["frame"], first["support"]), (0, GROUND))
        self.assertEqual([(c["joint"], c["object"], c["startFrame"], c["endFrame"]) for c in authored["contacts"]], [("right-hand", "door", 0, 29)])
        self.assertAlmostEqual(authored["objects"][0]["drive"]["at"], 16, delta=.6)
        # Frame 0 is the last frame of the take before. Only the arm that holds the handle is worked out anew, around the same palm.
        off, names = np.linalg.norm(then["posed_joints"][0]-before["posed_joints"][-1], axis=-1), list(compose.skeleton(77).bone_order_names)
        arm = np.array([name.startswith("Right") and ("Arm" in name or "Hand" in name) for name in names])
        self.assertLess(off[~arm].max(), .012)
        self.assertLess(off[arm].max(), .07)
        palms = [solver.points({k: data[k] for k in ("posed_joints", "global_rot_mats")}, compose.skeleton(77), "right-hand")[frame] for data, frame in ((before, -1), (then, 0))]
        self.assertLess(np.linalg.norm(palms[0]-palms[1]), .012)
        door = [next(row for row in table["objects"] if row["name"] == "door")["quaternions"] for table in (things, moved)]
        np.testing.assert_allclose(door[1][0], door[0][-1], atol=6e-3)
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])

    def test_a_frame_in_the_middle_and_what_is_asked_wrongly(self):
        source, _, before, _, _ = self.job("a", opening())
        made = motion_continue.expand(dict(continues=dict(source=source, frame=6), poses=[dict(frame=20, support=GROUND)]), self.home)
        # On its way to the handle the hand holds nothing yet, and the door is shut.
        self.assertNotIn("contacts", made)
        self.assertEqual(made["objects"], [dict(name="door", drive=dict(at=0.))])
        self.assertEqual(made["poses"][0]["pose"], dict(source=source, frame=6, place=True))
        for more, text in ((dict(continues=dict(source=source, frame=40)), "that take has the frames 0 to 39"),
                           (dict(continues=dict(source="jobs/"+"c"*32+"/motion.npz")), "is not there"),
                           (dict(continues=dict(source="../a/motion.npz")), "continues.source is jobs/<id>/motion.npz"),
                           (dict(continues=dict(source=source), base=dict(source=source)), "Give one of them"),
                           (dict(continues=dict(source=source), poses=[dict(frame=0, pelvis=dict(yawDegrees=0))]), r"poses\[0\] gives pelvis")):
            with self.subTest(text), self.assertRaisesRegex(ValueError, text):
                motion_continue.expand(dict(dict(poses=[dict(frame=9)]), **more), self.home)


if __name__ == "__main__":
    unittest.main()
