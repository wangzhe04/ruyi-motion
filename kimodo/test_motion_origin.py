"""What goes along when a finished motion is used again: the things around it and the places of its hands, whoever made it."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from jsonschema import validate
from scipy.spatial.transform import Rotation

import engine
import motion_around
import motion_bench
import motion_cast_files
import motion_hyperlink as link
import motion_interaction
import motion_keys
import motion_origin
import plugin

FLOOR = ["left-foot@ground", "right-foot@ground"]
HANDLE = dict(rightHand=dict(anchor="handle"))


def pose(frame, z=0., lean=0., **more):
    return dict(frame=frame, name=f"pose {frame}", support=FLOOR, pelvis=dict(position=[0, .98, z]), spine=dict(leanDegrees=lean), leftFoot=dict(position=[.1, 0, z]), rightFoot=dict(position=[-.1, 0, z]), **more)


def drawer():
    """Somebody pulls a drawer open."""
    return dict(kits=[dict(preset="drawer")], frames=80, layers=dict(alive=0), poses=[
        pose(0, -.60, 2), pose(18, -.56, 14, **HANDLE), pose(24, -.57, 12, **HANDLE), pose(48, -.66, 14, **HANDLE), pose(56, -.66, 14, **HANDLE), pose(79, -.62, 3)])


class OriginTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.home, cls.count = Path(tmp.name).resolve(), 0
        for sub in ("jobs", "inbox", "motions"):
            (cls.home/sub).mkdir()
        for module in (plugin, engine):
            patcher = patch.object(module, "HOME", cls.home)
            patcher.start()
            cls.addClassCleanup(patcher.stop)
        fitted = cls.job("motion_fit", dict(request=drawer(), kits=[dict(preset="drawer")], rounds=1))
        cls.fitted = fitted["result"]["takes"][0]["path"]
        stand = lambda **more: [dict(frame=0, name="stands", support=FLOOR, **more), dict(frame=59, name="stands on", support=FLOOR)]  # noqa: E731
        cup = dict(name="cup", held=[dict(joint="a.left-hand", startFrame=0, endFrame=60, snap=True)], points=[0, .1, 0])
        stick = dict(name="stick", held=[dict(joint="b.left-hand", startFrame=0, endFrame=60, snap=True)], points=[0, .3, 0])
        scene = cls.job("motion_scene", dict(frames=60, objects=[cup, stick], obstacles=[dict(name="mug", object="cup", boxMin=[-.03, 0, -.03], boxMax=[.03, .1, .03])], touches=[
            dict(who="a.right-hand", on="b.right-hand", startFrame=16, endFrame=40)], performers=dict(
                a=dict(place=dict(position=[0, 0, -.42]), characterScale=1.12, layers=dict(alive=0), poses=stand(leftHand=dict(space="chest", position=[.14, -.05, .3]))),
                b=dict(place=dict(position=[0, 0, .42], yawDegrees=180), layers=dict(alive=0), poses=stand(leftHand=dict(space="chest", position=[.14, -.05, .3]))))))
        cls.performer = scene["result"]["performers"][0]["path"]
        cls.table = cls.job("motion_keyframe", dict(frames=40, layers=dict(alive=0), poses=[pose(0), pose(39)], obstacles=[
            dict(name="table", boxMin=[-.5, .5, -.1], boxMax=[.5, .75, .4])]))
        cls.lone = f"jobs/{cls.table['id']}/motion.npz"

    @classmethod
    def job(cls, operation, args):
        """What plugin.call does before the worker starts, the worker's own work, and the receipt."""
        cls.count += 1
        schema = plugin.TOOLS[operation]["inputSchema"]
        validate(args, schema)
        args = plugin.typed_arguments(args, schema)
        if operation == "motion_keyframe":
            args = motion_keys.prepared(args)
        folder = cls.home/"jobs"/f"{cls.count:032x}"
        folder.mkdir()
        plugin.save(folder/"request.json", dict(name=operation, args=args, expectedSources={}))
        engine.work(folder)
        status = plugin.call("kimodo_status", dict(id=folder.name))
        assert status["state"] == "done", status.get("error")
        return status

    def tracks(self, path):
        return engine.arrays(self.home/path)["posed_joints"].astype(float)

    def master(self, status):
        return f"jobs/{status['id']}/motion.npz"

    def moved(self, one, other, joint, a, b):
        import compose
        k = list(compose.skeleton(77).bone_order_names).index(joint)
        return float(np.linalg.norm(self.tracks(one)[a:b, k]-self.tracks(other)[a:b, k], axis=1).max())

    def compose(self, path, **more):
        return self.job("motion_compose", dict(dict(clips=[dict(source=path)], blender=False, unreal=False), **more))

    def test_a_hand_on_a_handle_stays_there_however_the_take_comes(self):
        style = dict(style=dict(heavy=.8), blender=False, unreal=False)
        joined = self.compose(self.fitted, unreal=True)
        self.assertTrue([row for row in joined["result"]["hands"] if row["joint"] == "right-hand" and not row.get("body")])
        self.assertIn("hands", json.loads((self.home/"jobs"/joined["id"]/"motion.ue.json").read_text("utf8")))
        for source, joint, a, b in ((self.fitted, "RightHand", 20, 54), (self.master(joined), "RightHand", 20, 54), (self.performer, "RightHand", 18, 38)):
            with self.subTest(source):
                played = self.job("motion_perform", dict(source=source, **style))
                self.assertLess(self.moved(source, self.master(played), joint, a, b), .01)
                self.assertIn("right-hand", played["result"]["kept"])
                self.assertEqual({row["name"]: row["status"] for row in played["rlink"]["checks"]}["contacts_kept"], "passed")

    def test_nobody_vouches_for_hands_that_nobody_knows(self):
        np.savez(self.home/"inbox/walk.npz", **{k: v for k, v in engine.arrays(self.home/self.lone).items() if k in ("local_rot_mats", "root_positions")})
        args = dict(source="inbox/walk.npz", style=dict(proud=.4), blender=False, unreal=False)
        check = next(row for row in self.job("motion_perform", args)["rlink"]["checks"] if row["name"] == "contacts_kept")
        self.assertEqual(check["status"], "not_verified")
        self.assertIn("Name it in keep", check["reason"])
        told = self.job("motion_perform", dict(args, keep=[dict(joint="left-hand", startFrame=0, endFrame=10)]))
        self.assertEqual(next(row for row in told["rlink"]["checks"] if row["name"] == "contacts_kept")["status"], "passed")
        # A key-pose job says when a hand is on something. None there means none.
        self.assertTrue(motion_origin.of(self.lone).knows_hands())
        self.assertTrue(motion_origin.of(self.master(self.compose(self.lone))).knows_hands())
        self.assertFalse(motion_origin.of(self.master(self.compose("inbox/walk.npz"))).knows_hands())

    def test_solids_without_a_moving_thing_go_along(self):
        before = motion_around.of_source(self.lone, engine.arrays(self.home/self.lone))
        for operation, args in (("motion_compose", dict(clips=[dict(source=self.lone)])), ("motion_loop", dict(source=self.lone, loopMode="inPlace")), ("motion_perform", dict(source=self.lone, style=dict(tired=.2)))):
            with self.subTest(operation):
                status = self.job(operation, dict(args, blender=False, unreal=False))
                self.assertEqual(status["result"].get("warnings"), None)
                self.assertTrue(status["result"]["solids"])
                self.assertIn(f"jobs/{status['id']}/objects.json", status["files"])
                saved = json.loads((self.home/"jobs"/status["id"]/"objects.json").read_text("utf8"))
                self.assertEqual([row["name"] for row in saved["obstacles"]], ["table"])
                path = self.master(status)
                around = motion_around.of_source(path, engine.arrays(self.home/path))
                self.assertEqual([row["name"] for row in around.obstacles], [row["name"] for row in before.obstacles])

    def test_what_a_fist_holds_lies_where_the_take_has_it(self):
        """A fist lets a handle lean up to 50 degrees, to point where it is asked to. Only the report of the take says how far."""
        up = dict(position=[0, 0, 0], space="sword", thumb=[0, 1, 0], fingers="grip")
        for points, leans in (([0, 1, 0], True), ([.3, 0, 0], False)):
            with self.subTest(points=points):
                sword = dict(name="sword", points=points, keys=[dict(frame=0, position=[-.2, 1.05, .4])], held=[dict(joint="right-hand", startFrame=15, endFrame=50)])
                status = self.job("motion_keyframe", dict(frames=60, objects=[sword], poses=[
                    dict(frame=0, support=FLOOR), dict(frame=15, support=FLOOR, ease="hold", rightHand=up),
                    dict(frame=45, support=FLOOR, rightHand=dict(position=[-.15, 1.3, .55], thumb=[0, 0, 1], fingers="grip"))]))
                folder = self.home/"jobs"/status["id"]
                keys = plugin.read(folder/"edit.json")["keys"]
                self.assertEqual(max((abs(row[1]) for row in keys["leans"][0]["lean"]), default=0) > 20, leans)
                thing = plugin.read(folder/"objects.json")["objects"][0]
                shown = motion_around.of_source(self.master(status), engine.arrays(folder/"motion.npz"))
                measured, _ = motion_bench.stage_of(folder/"motion.npz", plugin.read(folder/"request.json")["args"])
                for stage in (shown, measured):
                    turned, at = stage.moving["sword"]
                    np.testing.assert_allclose(turned, Rotation.from_quat(thing["quaternions"]).as_matrix(), atol=2e-3)
                    np.testing.assert_allclose(at, thing["positions"], atol=1e-3)
                # An old take has no leans in its report, and damaged ones cost neither the scene nor the places.
                for broken in (dict(keys={k: v for k, v in keys.items() if k != "leans"}), dict(keys=dict(keys, leans=[dict(object="sword", startFrame=15)]))):
                    plugin.save(folder/"edit.json", broken)
                    old = motion_around.of_source(self.master(status), engine.arrays(folder/"motion.npz"))
                    np.testing.assert_array_equal(old.moving["sword"][0], shown.moving["sword"][0])
                # Without the file of the things the request alone says where they are.
                (folder/"objects.json").rename(folder/"gone.json")
                self.assertIn("sword", motion_around.of_source(self.master(status), engine.arrays(folder/"motion.npz")).moving)
                # Looked at again, the take is told the same as when it was made.
                again = motion_interaction.report(shown)
                self.assertEqual({key: again[key] for key in ("score", "scoreV2")}, {key: keys["interaction"][key] for key in ("score", "scoreV2")})

    def test_a_performer_brings_what_is_in_its_own_hands(self):
        result = self.compose(self.performer)["result"]
        self.assertEqual([row["name"] for row in result["objects"]], ["cup"])
        self.assertTrue(any("stick stayed behind" in text for text in result["warnings"]), result["warnings"])
        self.assertEqual([row["name"] for row in motion_cast_files.things_of(self.fitted)], ["drawer"])

    def test_a_performer_is_judged_at_its_size_with_its_own_things(self):
        # What the partner has is around as well, and marked as somebody else's.
        own = lambda stage: [row["name"] for row in stage.objects if not row.get("foreign")]  # noqa: E731
        around = motion_around.of_source(self.performer, engine.arrays(self.home/self.performer))
        self.assertEqual((around.size, own(around), len(around.objects), [row["name"] for row in around.obstacles]), (1.12, ["cup"], 2, ["mug"]))
        self.assertGreater(around.root[0, 1], 1.05)
        # The cup is in its hand, and the report knows the hand by its plain name.
        self.assertEqual(around.objects[0]["held"][0]["joint"], "left-hand")
        self.assertLess(np.linalg.norm(around.moving["cup"][1]-around.joint("LeftHand"), axis=1).max(), .16)
        self.assertIn(("right-hand", 16), [(row["joint"], row["startFrame"]) for row in around.contacts])
        self.assertTrue(around.poses)
        other = self.performer.replace("/01/", "/02/")
        around = motion_around.of_source(other, engine.arrays(self.home/other))
        self.assertEqual((around.size, own(around), len(around.objects)), (1., ["stick"], 2))
        # Joined, it is still that one person.
        joined = self.master(self.compose(self.performer))
        around = motion_around.of_source(joined, engine.arrays(self.home/joined))
        self.assertEqual((around.size, [row["name"] for row in around.objects]), (1.12, ["cup"]))
        self.assertIn("right-hand", [row["joint"] for row in around.contacts])

    def test_a_scene_for_the_report_is_held_to_the_rules(self):
        door = dict(name="door", origin=[0, 0, .5], keys=[dict(frame=5, degrees=0), dict(frame=30, degrees=80)])
        leaf = dict(name="leaf", object="door", boxMin=[-.9, 0, .5], boxMax=[0, 2, .54])
        with patch.object(plugin.subprocess, "Popen", side_effect=AssertionError("admitted")):
            ask = lambda **scene: plugin.call("motion_analyze", dict(source=self.lone, interaction=dict(scene=scene)))  # noqa: E731
            for scene, text in ((dict(obstacles=[dict(name="wall")]), "obstacles.0. "), (dict(objects=[door], obstacles=[dict(leaf, object="dor")]), "'dor' is not in objects"),
                                (dict(obstacles=[dict(name="b", boxMin=[1, 1, 1], boxMax=[-1, 0, -1])]), "obstacles.0."), (dict(objects=[dict(door, axis=[0, 0, 0])]), "axis must not be zero"),
                                (dict(objects=[dict(name="door", origin=[0, 0, .5], drive=dict(strokes=[dict(to=80, startFrame=5, endFrame=30)]))]), "write where it was in keys"),
                                (dict(contacts=[dict(joint="left-hand", object="dor", startFrame=0, endFrame=9)]), "contacts.0..object is 'dor'")):
                with self.subTest(text), self.assertRaisesRegex(ValueError, "interaction.scene.*"+text):
                    ask(**scene)
            with self.assertRaisesRegex(AssertionError, "admitted"):
                ask(objects=[door], obstacles=[leaf])
            with self.assertRaisesRegex(AssertionError, "admitted"):
                # A solid may sit on a thing that the take has itself.
                plugin.call("motion_analyze", dict(source=self.fitted, interaction=dict(scene=dict(obstacles=[dict(name="knob", object="drawer", boxMin=[0, 1, 0], boxMax=[.02, 1.02, .02])]))))

    def test_a_damaged_request_is_said_and_nothing_else_is(self):
        for text, said in (("{", True), (None, False)):
            path = self.compose(self.lone)
            file = self.home/"jobs"/path["id"]/"request.json"
            if text:
                file.write_text(text, "utf8")
            origin = motion_origin.of(self.master(path))
            self.assertEqual(bool(origin.complaint), said)
            self.assertEqual([row["name"] for row in origin.things()[1]], ["table"])
        for name in ("inbox/a.npz", "jobs/x/edit.json", "jobs/../motion.npz", "jobs/a/b/motion.npz", None):
            self.assertIsNone(motion_origin.of(name))


if __name__ == "__main__":
    unittest.main()
