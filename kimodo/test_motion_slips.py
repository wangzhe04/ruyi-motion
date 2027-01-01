"""Slips that can be meant in one way only are read that way and told."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import motion_hyperlink as rlink
import motion_slips as slips
import plugin


class Broken(dict):
    """A row that nobody foresaw."""
    def get(self, *_):
        raise TypeError("unhashable type: 'list'")


HAND = dict(position=[-.3, 1.2, .4])


def request(**more):
    return dict(frames=90, poses=[dict(frame=0), dict(frame=40, rightHand=dict(HAND)), dict(frame=89)]) | more


class Slips(unittest.TestCase):
    def test_a_request_without_a_slip_stays_as_it_is(self):
        args = request(objects=[dict(name="cup", keys=[dict(frame=0, position=[0, 1, 0]), dict(frame=89, position=[0, 1, 1])])], groundMetres=0)
        before = copy.deepcopy(args)
        self.assertEqual(slips.mend(args), (before, []))
        self.assertEqual(args, before)

    def test_the_last_frame_is_one_less(self):
        args = request(poses=[dict(frame=0), dict(frame=90)], objects=[dict(name="cup", keys=[dict(frame=0), dict(frame=90)]), dict(name="tray")])
        before = copy.deepcopy(args)
        read, said = slips.mend(args)
        self.assertEqual((read["poses"][-1]["frame"], read["objects"][0]["keys"][-1]["frame"], len(said)), (89, 89, 1))
        self.assertIn("poses, objects[0].keys", said[0])
        self.assertEqual(args, before)
        # Two poses would fall on one frame, one is far outside, or it is not the last one. That is no slip.
        for rows in ([0, 89, 90], [0, 95], [0, 90, 80]):
            args = request(poses=[dict(frame=f) for f in rows])
            self.assertEqual(slips.mend(args), (args, []))

    def test_what_excludes_each_other(self):
        aim = dict(lookAt=[0, 1, 2], yawDegrees=20)
        read, said = slips.mend(request(poses=[dict(frame=0, head=aim), dict(frame=20, leftHand=dict(HAND, relax=True), rightHand=dict(relax=True)), dict(frame=60, head=aim)]))
        self.assertEqual([row.get("head") for row in read["poses"]], [dict(lookAt=[0, 1, 2]), None, dict(lookAt=[0, 1, 2])])
        self.assertEqual((read["poses"][1]["leftHand"], read["poses"][1]["rightHand"]), (HAND, dict(relax=True)))
        self.assertIn("poses[1].leftHand", said[0])
        self.assertIn("poses[0].head, poses[2].head", said[1])

    def test_a_thing_that_only_has_an_origin_stands_there(self):
        args = request(objects=[dict(name="table", origin=[0, .7, .5]), dict(name="cup", origin=[0, .8, .5], held=[dict(joint="right-hand", startFrame=10, endFrame=50)]), dict(name="tray")])
        before = copy.deepcopy(args)
        read, said = slips.mend(args)
        self.assertEqual([row.get("keys") for row in read["objects"]], [[dict(frame=0, position=[0, .7, .5])], None, None])
        self.assertEqual(said, ["table in objects has an origin and nothing that moves it, so it stands there all the time."])
        self.assertEqual(args, before)
        # Where there are things already, the row may move one of them.
        for name in ("base", "continues", "sequence", "kits"):
            self.assertEqual(slips.mend(args | {name: {}})[1], [])

    def test_a_door_that_a_hand_drives_keeps_no_key(self):
        door = dict(name="door", origin=[-.2, 1., .5], axis=[0, 1, 0], drive=dict(strokes=[dict(to=60, startFrame=10, endFrame=60)]))
        args = dict(frames=90, poses=[dict(frame=0)], objects=[door])
        self.assertEqual(slips.mend(args), (args, []))

    def test_ease_on_a_limb_is_that_of_the_pose(self):
        args = request(poses=[dict(frame=0, rightHand=dict(HAND, ease="smooth"), leftHand=dict(HAND)), dict(frame=40, ease="smooth", pelvis=dict(position=[0, 1, 0], ease="smooth")), dict(frame=89)])
        before = copy.deepcopy(args)
        read, said = slips.mend(args)
        self.assertEqual(read["poses"], [dict(frame=0, ease="smooth", rightHand=HAND, leftHand=HAND), dict(frame=40, ease="smooth", pelvis=dict(position=[0, 1, 0])), dict(frame=89)])
        self.assertEqual(said, ["ease was read as that of the whole pose: poses[0], poses[1]. A single limb has none."])
        self.assertEqual(args, before)
        # Two hands that want different ones, or a pose that has another: nobody knows which.
        for pose in (dict(frame=0, rightHand=dict(HAND, ease="smooth"), leftHand=dict(HAND, ease="hold")), dict(frame=0, ease="hold", rightHand=dict(HAND, ease="smooth"))):
            self.assertEqual(slips.mend(request(poses=[pose, dict(frame=89)])), (request(poses=[pose, dict(frame=89)]), []))

    def test_numbers_that_came_as_text(self):
        read, said = slips.mend(request(groundMetres="0", characterScale="1.1"))
        self.assertEqual((read["groundMetres"], read["characterScale"], len(said)), (0, 1.1, 2))
        self.assertEqual(slips.mend(request(groundMetres="floor")), (request(groundMetres="floor"), []))

    def test_the_answer_says_how_it_was_read(self):
        wrong = request(poses=[dict(frame=0, name="stands", support=["left-foot@ground", "right-foot@ground"]),
                               dict(frame=90, name="ends", support=["left-foot@ground", "right-foot@ground"])])
        self.assertIn("read as 89", plugin.call("motion_plan", dict(wrong, frames="90", groundMetres="0"))["readAs"][2])
        with self.assertRaisesRegex(ValueError, "frames"):
            plugin.call("motion_plan", dict(wrong, frames="ninety"))
        seen = {}

        def submit(name, args, *rest):
            seen.update(name=name, args=args, digest=rest[-1])
            return dict(id="0"*32, state="running", stage="queued")
        wrong = request(frames="90", groundMetres="0", characterScale="1.1", poses=[dict(frame=0), dict(frame=90, rightHand=dict(HAND, relax=True))])
        with tempfile.TemporaryDirectory() as home, mock.patch.object(plugin, "HOME", Path(home)), mock.patch.object(plugin, "submit", submit):
            told = plugin.call("motion_keyframe", wrong)
        self.assertEqual((told["id"], len(told["readAs"])), ("0"*32, 5))
        self.assertEqual((seen["args"]["poses"][-1]["frame"], seen["args"]["frames"], seen["args"]["characterScale"]), (89, 90, 1.1))
        self.assertNotIn("relax", seen["args"]["poses"][-1]["rightHand"])
        self.assertNotIn("unmeasured", told)
        # The person who said yes saw the request as it was sent.
        self.assertEqual(seen["digest"], rlink.request_digest("motion_keyframe", wrong))

    def test_a_held_thing_without_a_body_is_named_at_once(self):
        cup = dict(name="cup", held=[dict(joint="right-hand", startFrame=9, endFrame=60)])
        self.assertIn('"object":"cup"', slips.told(request(objects=[cup]))["unmeasured"])
        self.assertEqual(slips.told(request(objects=[cup], obstacles=[dict(name="b", object="cup")])), {})
        self.assertEqual(slips.told(request(objects=[cup], kits=[dict(preset="cup")])), {})

    def test_a_thing_on_keys_is_checked_and_only_old_takes_say_that_it_was_not(self):
        from motion_between_request import unmeasured
        box = dict(name="box", keys=[dict(frame=0, position=[0, .2, .5]), dict(frame=60, position=[1, 1, 0])])
        table, body = dict(name="table", boxMin=[.8, 0, -.4], boxMax=[1.5, .9, .4]), dict(name="carton", object="box", boxMin=[0, 0, 0], boxMax=[1, 1, 1])
        poses = [dict(frame=0), dict(frame=20, leftHand=dict(space="box", position=[.2, 0, 0])), dict(frame=89)]
        self.assertEqual(slips.told(request(poses=poses, objects=[box], obstacles=[body, table])), {})
        self.assertIn('"object":"box"', slips.told(request(poses=poses, objects=[box], obstacles=[table]))["unmeasured"])
        self.assertIn("Nothing measures box against table on the way", unmeasured(request(poses=poses, objects=[box], obstacles=[body, table]), 63))
        # Held things are followed, a thing that nobody carries is none of it, one that stays goes nowhere, and without furniture there is nothing to run into.
        held = dict(box, held=[dict(joint="left-hand", startFrame=20, endFrame=60)])
        still = dict(box, keys=[dict(frame=0, position=[0, .2, .5]), dict(frame=60, position=[0, .2, .5])])
        # A drawer runs in its cabinet: along one level line, or with a mechanism.
        drawer = dict(box, keys=[dict(frame=0, position=[0, .2, .5]), dict(frame=30, position=[0, .2, .3]), dict(frame=60, position=[0, .2, .1])])
        door = dict(box, mechanism=dict(kind="slider"))
        for more in (dict(objects=[drawer], obstacles=[body, table]), dict(objects=[door], obstacles=[body, table]), dict(objects=[held], obstacles=[body, table]), dict(objects=[box], obstacles=[body, table], poses=[dict(frame=0), dict(frame=89)]),
                     dict(objects=[still], obstacles=[body, table]), dict(objects=[box], obstacles=[body])):
            self.assertIsNone(unmeasured(request(**dict(dict(poses=poses), **more)), 63))

    def test_an_odd_shape_is_named_and_shown_as_it_should_be(self):
        """motion_plan takes them, and then a sentence like "'int' object is not iterable" came back."""
        body = dict(name="b", object="cup", boxMin=[0, 0, 0], boxMax=[1, 1, 1])
        cup = dict(name="cup", held=[dict(joint="right-hand", startFrame=9, endFrame=60)])
        for more, told in ((dict(obstacles=5), r"obstacles is 5\. It has to be a list, for example \[{\"name\":\"table\""), (dict(obstacles=["table"]), r"obstacles\[0\] is 'table'"),
                           (dict(objects=[cup], obstacles=[dict(body, object=["cup", "lid"])]), r"obstacles\[0\]\.object is \['cup', 'lid'\]\. It has to be one name in quotes\. Write a solid for each"),
                           (dict(objects=dict(name="cup")), r"objects is {'name': 'cup'}"), (dict(objects=[dict(name=["cup"], held=[1])]), r"objects\[0\]\.name is \['cup'\]"),
                           (dict(objects=[dict(name="cup", keys=3)]), r"objects\[0\]\.keys is 3"), (dict(poses={}), r"poses is {}\. It has to be a list"),
                           (dict(poses=[3]), r"poses\[0\] is 3")):
            with self.subTest(more=more), self.assertRaisesRegex(ValueError, told):
                slips.told(request(**more))
        # Whatever else is odd ends in a sentence, too.
        with self.assertRaisesRegex(ValueError, "in a form that nobody can read .*motion_guide"):
            slips.told(request(objects=[dict(name="box", keys=[dict(frame=0, position=[0, 0, 0]), dict(frame=9, position=[1, 0, 0])])], poses=[dict(frame=0, leftHand=dict(space="box"))], obstacles=[dict(name={}, object="box")] and [Broken()]))
        self.assertEqual(slips.told(request(objects=[cup], obstacles=[body])), {})
        for more in (dict(continues=dict(source="x")), dict(kits=[dict(preset="cup")])):
            with self.assertRaisesRegex(ValueError, "obstacles is 5"):
                slips.told(request(obstacles=5, **more))
        poses = [dict(frame=f, name=str(f), support=["left-foot@ground", "right-foot@ground"]) for f in (0, 40)]
        with self.assertRaisesRegex(ValueError, "obstacles is 5"):
            plugin.call("motion_plan", dict(poses=poses, obstacles=5))

    def test_an_action_asked_for_as_an_example(self):
        import motion_recipes
        bare = next(row["id"] for row in motion_recipes.recipes() if "example" not in row and row["id"] not in motion_recipes.examples())
        told = plugin.call("motion_guide", dict(example=bare))
        self.assertIn("without a whole request", told["readAs"][0])
        self.assertIn(bare, str(told))
        named = next(row for row in motion_recipes.recipes() if "example" in row and row["id"] not in motion_recipes.examples())
        self.assertEqual(slips.example(dict(example=named["id"]))[0], dict(example=named["example"]))
        with self.assertRaisesRegex(ValueError, "No example called 'nothing-like-it'"):
            plugin.call("motion_guide", dict(example="nothing-like-it"))


if __name__ == "__main__":
    unittest.main()
