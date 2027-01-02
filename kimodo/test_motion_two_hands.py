"""Both hands on one thing: one body for the two of them, a small sway that counts as standing, and what is told when a hand is left out or inside the thing."""
import copy
import json
import re
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import motion_interaction
import motion_keys
import motion_recipes
import motion_rules
import motion_steps
import motion_ways as ways
from motion_solids import Solid
from test_motion_keys import SK, KeyTests, older_legs
from test_motion_steps import go, pose

EXAMPLE = json.loads(Path(__file__).with_name("guide").joinpath("examples", "box-to-other-table.json").read_text("utf8"))["request"]


def palms(half=.212, y=-.02):
    return {side+"Hand": dict(space="box", position=[sign*half, y, 0], palm=[-sign, 0, 0], fingers="open") for side, sign in (("left", 1), ("right", -1))}


def crate(low=.15, ahead=.5, up=1.05, near=.42):
    """A box from the floor or a table, lifted in front of the chest. Nothing about the body."""
    keys = [dict(frame=45, position=[0, low, ahead], degrees=0), dict(frame=80, position=[0, up, near], degrees=0)]
    return dict(frames=130, objects=[dict(name="box", origin=[0, low, ahead], keys=keys)],
                obstacles=[dict(name="crate", object="box", boxMin=[-.18, low-.15, ahead-.14], boxMax=[.18, low+.15, ahead+.14])],
                poses=[dict(frame=0, way="auto"), dict(frame=38, **palms()), dict(frame=45, **palms()), dict(frame=80, **palms()), dict(frame=95, **palms()),
                       dict(frame=125, leftHand=dict(relax=True), rightHand=dict(relax=True))])


def planned(args):
    """What is written for the ways, by pose, and the receipts."""
    args, feedback = motion_keys.prepared(copy.deepcopy(args)), []
    filled, rows = motion_keys.chosen(args, feedback=feedback)
    return {p["frame"]: p for p in filled["poses"]}, rows, feedback


DOWN = 45                     # degrees that pelvis and back are bent together for somebody who is down. A squat since rules 64 has 50 to 60, a bend more.


def bent(pose):
    return pose.get("pelvis", {}).get("pitchDegrees", 0.)+pose.get("spine", {}).get("leanDegrees", 0.)


class OneBody(unittest.TestCase):
    def test_the_body_goes_down_for_both_hands_and_comes_up_with_them(self):
        poses, rows, feedback = planned(crate())
        self.assertEqual([row["part"] for row in rows], ["both-hands"])
        self.assertTrue(rows[0]["done"] and feedback[0]["done"] and "partial" not in feedback[0])
        self.assertGreater(bent(poses[45]), DOWN)
        self.assertLess(bent(poses[80]), 30)
        self.assertEqual(bent(poses[125]), 0)

    def test_where_a_step_out_cannot_come_back_the_feet_stay(self):
        """Bending with a step and squatting cost the same. The step was chosen, found no way back to the written pelvis, and the body stayed upright, 0.7 m short."""
        keys = [dict(frame=50, position=[0, .16, .62], degrees=0), dict(frame=100, position=[0, 1.08, .42], degrees=0)]
        for half in (.23, .25, .27, .29):
            with self.subTest(half=half):
                poses, rows, _ = planned(dict(
                    frames=130, objects=[dict(name="box", origin=[0, .16, .62], keys=keys)], obstacles=[dict(name="crate", object="box", boxMin=[-.2, 0, .48], boxMax=[.2, .32, .76])],
                    poses=[dict(frame=0, way="auto"), dict(frame=34, **palms(half, 0)), dict(frame=50, **palms(half, 0)), dict(frame=100, pelvis=dict(position=[0, .99, -.02]), **palms(half, 0))]))
                self.assertTrue(rows[0]["done"], rows[0])
                self.assertGreater(bent(poses[50]), DOWN)
                # The reason is the way back, not that nothing else gets there.
                if half > .23:
                    self.assertIn("Bending down with a step came first, but from there the feet cannot get back to the pelvis that is written at frame 100. Write the steps back too, "
                                  "or leave that pelvis out", rows[0]["why"])
                self.assertNotIn("Nothing else that was tried", rows[0]["why"])

    def test_a_step_that_is_given_up_says_what_to_leave_out(self):
        far = dict(position=[-.15, .7, .9])
        args = dict(frames=100, poses=[dict(frame=0, way="auto"), dict(frame=20, rightHand=dict(relax=True)), dict(frame=45, rightHand=far), dict(frame=60, rightHand=far),
                                       dict(frame=68, rightHand=dict(relax=True), pelvis=dict(position=[0, .99, 0]))])
        why = "Bending down with a step came first, but from there the feet cannot get back to the pelvis that is written at frame 68. Write the steps back too, or leave that pelvis out, and the step is possible."
        row, = planned(args)[1]
        self.assertTrue(row["why"].endswith(why), row["why"])
        self.assertNotIn("steps", row)
        with motion_rules.by(63):
            self.assertNotIn("came first", planned(args)[1][0]["why"])
        del args["poses"][-1]["pelvis"]
        self.assertEqual(planned(args)[1][0].get("steps"), 1, "The advice holds.")
        self.assertIn("at frame 90 in time: that takes 1.2 s. Write that pelvis later", ways.given_up(dict(way="stand", needsSeconds=1.2), 90, (5, 60)))

    def test_hips_written_a_little_further_out_before_the_reach_are_no_walk(self):
        args = crate(ahead=.62)
        args["poses"].insert(1, dict(frame=18, pelvis=dict(position=[0, .99, .2])))
        args["poses"][4]["pelvis"] = dict(position=[0, .99, 0])
        poses, rows, _ = planned(args)
        self.assertTrue(rows[0]["done"], rows[0])
        self.assertGreater(bent(poses[45]), DOWN)
        self.assertEqual(poses[18]["pelvis"]["position"], [0, .99, .2])
        # Short legs of a walk go on and do not come back. The body is on its way there, and nothing is written into it.
        legs = crate()
        legs["frames"] = 200
        legs["poses"][4:] = [dict(frame=95, pelvis=dict(position=[0, .99, 0]), **palms()), dict(frame=125, **palms()), dict(frame=155, pelvis=dict(position=[0, .99, .33]), **palms())]
        self.assertEqual(bent(planned(legs)[0][125]), 0)
        # A real walk is still one.
        args["poses"][1]["pelvis"]["position"] = [0, .99, 1.]
        self.assertFalse(any(row["done"] and row["frame"] < 80 for row in planned(args)[1]))

    def test_rules_62_still_refuse_two_targets(self):
        with motion_rules.by(62):
            poses, rows, feedback = planned(crate())
        self.assertNotIn("both-hands", json.dumps(rows))
        self.assertIn("Both hands have targets.", json.dumps(feedback))
        self.assertNotIn("spine", poses[45])

    def test_a_hand_that_is_left_out_has_let_go(self):
        args = crate()
        for row in args["poses"][2:5]:
            del row["leftHand"], row["rightHand"]
        poses, rows, _ = planned(args)
        self.assertGreater(bent(poses[38]), DOWN)
        self.assertEqual([row["frame"] for row in rows], [38])
        self.assertEqual(bent(poses[45]), 0)                  # Nobody stays down with empty hands.

    def test_hands_far_apart_are_not_one_reach(self):
        args = crate(low=.8)
        args["poses"][1:5] = [dict(frame=f, leftHand=dict(position=[.6, 1., .3]), rightHand=dict(position=[-.6, 1., .3])) for f in (38, 45, 80, 95)]
        _, rows, feedback = planned(args)
        self.assertNotIn("both-hands", json.dumps(rows))
        self.assertIn("Both hands have targets.", json.dumps(feedback))

    def test_the_lower_hand_leads_where_the_other_only_rests(self):
        args = dict(frames=100, poses=[dict(frame=0, way="auto"), dict(frame=45, rightHand=dict(position=[-.18, .1, .36]), leftHand=dict(position=[.2, .6, .25])),
                                       dict(frame=60, rightHand=dict(position=[-.18, .1, .36])), dict(frame=95, leftHand=dict(relax=True), rightHand=dict(relax=True))])
        poses, rows, _ = planned(args)
        self.assertEqual([(row["part"], row["done"]) for row in rows], [("right-hand", True)]*len(rows))
        self.assertGreater(bent(poses[45]), DOWN)
        self.assertGreater(bent(poses[60]), DOWN)              # The other hand is on its way to its rest and no reason to give up.

    def test_where_the_feet_are_written_only_the_trunk_helps(self):
        poses, rows, _ = planned(EXAMPLE)
        self.assertTrue(all(row["done"] for row in rows))
        for frame, spot in ((58, [0, .99, -.06]), (102, [0, .99, -.1]), (150, [0, .99, -1.3])):
            self.assertEqual(poses[frame]["pelvis"]["position"], spot)
        table = poses[172]
        self.assertGreater(table["pelvis"]["pitchDegrees"], 15)
        self.assertGreater(table["spine"]["leanDegrees"], 15)
        self.assertNotIn("position", table["pelvis"])
        self.assertNotIn("move", poses[36])                  # The caller's own walk is the only one.

    def still(self, *poses, frames=120):
        """A box that stays on the floor."""
        thing = crate()
        return dict(frames=frames, obstacles=thing["obstacles"], objects=[dict(name="box", keys=[dict(frame=0, position=[0, .15, .5])])], poses=[dict(frame=0, way="auto"), *poses])

    def test_a_contact_that_begins_later_keeps_each_hand_at_its_own_place(self):
        rail = dict(leftHand=dict(position=[.2, .5, .35]), rightHand=dict(position=[-.2, .5, .35]))
        relax = dict(leftHand=dict(relax=True), rightHand=dict(relax=True))
        poses, rows, _ = planned(dict(frames=140, contacts=[dict(joint=side+"-hand", startFrame=35, endFrame=80) for side in ("left", "right")],
                                      poses=[dict(frame=0, way="auto"), dict(frame=30, **copy.deepcopy(rail)), dict(frame=60, head=dict(lookAt=[0, .5, 1])),
                                             dict(frame=90, **copy.deepcopy(rail)), dict(frame=130, **relax)]))
        self.assertTrue(rows[0]["done"])
        for side, x in (("left", .2), ("right", -.2)):
            self.assertEqual(poses[60][side+"Hand"]["position"], [x, .5, .35])

        with_look = planned(dict(frames=140, contacts=[dict(joint=side+"-hand", startFrame=35, endFrame=80) for side in ("left", "right")],
                                 poses=[dict(frame=0, way="auto"), dict(frame=30, **copy.deepcopy(rail)), dict(frame=60, head=dict(lookAt=[0, .5, 1])),
                                        dict(frame=90, **copy.deepcopy(rail)), dict(frame=130, **relax)]))[2]
        self.assertNotIn("relax", json.dumps(with_look))        # Nobody has to let go for a look.

    def test_a_contact_that_ends_first_keeps_its_hand_there(self):
        rail = dict(leftHand=dict(position=[.2, .5, .35]), rightHand=dict(position=[-.2, .5, .35]))
        args = dict(frames=140, contacts=[dict(joint="left-hand", startFrame=30, endFrame=60), dict(joint="left-hand", startFrame=60, endFrame=85), dict(joint="right-hand", startFrame=30, endFrame=95)],
                    poses=[dict(frame=0, way="auto"), dict(frame=30, **rail), dict(frame=120, leftHand=dict(relax=True), rightHand=dict(relax=True))])
        poses, rows, _ = planned(args)
        self.assertEqual(rows[0]["endFrame"], 95)
        self.assertEqual(poses[84]["leftHand"]["position"], [.2, .5, .35])
        self.assertNotIn("position", poses[94].get("rightHand", {}))                       # Its window began where the pose put it.

    def test_a_contact_or_an_ease_that_goes_on_keeps_the_body_down(self):
        rail, relax = dict(leftHand=dict(position=[.2, .45, .35]), rightHand=dict(position=[-.2, .45, .35])), dict(leftHand=dict(relax=True), rightHand=dict(relax=True))
        args = dict(frames=140, contacts=[dict(joint=side+"-hand", startFrame=40, endFrame=80) for side in ("left", "right")],
                    poses=[dict(frame=0, way="auto"), dict(frame=40, **rail), dict(frame=110, **relax)])
        poses, rows, _ = planned(args)
        self.assertEqual(rows[0]["endFrame"], 80)
        self.assertEqual(bent(poses[79]), bent(poses[40]))
        del args["contacts"]
        args["poses"][1]["ease"] = "hold"
        self.assertEqual(planned(args)[1][0]["endFrame"], 83)

    def test_the_second_hand_may_come_later_and_the_body_stays_for_both(self):
        both, relax = palms(), dict(leftHand=dict(relax=True), rightHand=dict(relax=True))
        poses, rows, _ = planned(self.still(dict(frame=25, rightHand=both["rightHand"]), dict(frame=40, leftHand=both["leftHand"]), dict(frame=55, **both), dict(frame=90, **relax)))
        self.assertEqual([(row["part"], row["done"]) for row in rows], [("right-hand", True), ("both-hands", True)])
        for frame in (25, 40, 55):
            self.assertGreater(bent(poses[frame]), DOWN)
        self.assertEqual(bent(poses[90]), 0)

    def test_one_hand_that_lets_go_does_not_pull_the_other_one_up(self):
        poses, rows, _ = planned(self.still(dict(frame=30, **palms()), dict(frame=60, leftHand=dict(relax=True)), dict(frame=100, head=dict(lookAt=[0, .2, .5]))))
        self.assertEqual([(row["part"], row["done"]) for row in rows], [("both-hands", True), ("right-hand", True)])
        for frame in (30, 60, 100):
            self.assertGreater(bent(poses[frame]), DOWN)

    def test_hips_that_turned_for_a_reach_turn_back(self):
        there = dict(leftHand=dict(position=[.65, .9, .2]), rightHand=dict(position=[.45, .9, .4]))
        args = dict(frames=130, poses=[dict(frame=0, way="auto"), dict(frame=40, **there), dict(frame=60, **there), dict(frame=100, leftHand=dict(relax=True), rightHand=dict(relax=True))])
        stand = dict(args, contacts=[dict(joint=side+"-foot", startFrame=0, endFrame=130) for side in ("left", "right")])
        poses, _, _ = planned(stand)
        self.assertNotEqual(poses[60]["pelvis"].get("yawDegrees", 0), 0)
        self.assertEqual(poses[100]["pelvis"]["yawDegrees"], 0)
        # Free feet turn along, and then he stays as he stands.
        poses, rows, _ = planned(args)
        self.assertEqual(rows[0]["turnDegrees"], 61)
        self.assertEqual({poses[f]["pelvis"]["yawDegrees"] for f in (40, 60, 100)}, {61})

    def test_what_the_pose_says_about_the_body_is_kept(self):
        args = crate()
        args["poses"][2]["spine"] = dict(leanDegrees=40)
        poses, _, _ = planned(args)
        self.assertEqual(poses[45]["spine"], dict(leanDegrees=40))
        self.assertEqual(poses[45].get("pelvis", {}).get("pitchDegrees", 0), 0)


class Counted(unittest.TestCase):
    def falls(self, **more):
        args, notes = go(pose(0, move="walk", **more), pose(70, z=2.05))
        return len(motion_steps.landings(args)), " ".join(notes)

    def test_three_steps_and_stop_close_the_feet_with_one_more(self):
        count, notes = self.falls(steps=3)
        self.assertEqual(count, 4)
        self.assertIn("4 steps between frames 0 and 70, not 3", notes)
        with motion_rules.by(62):
            self.assertEqual(self.falls(steps=3)[0], 3)

    def test_a_count_with_room_for_it_stays_exact(self):
        for count, z in ((2, .55), (3, 1.1), (4, 2.05), (5, 2.6)):
            args, _ = go(pose(0, move="walk", steps=count), pose(100, z=z))
            self.assertEqual(len(motion_steps.landings(args)), count, z)


class Told(KeyTests):
    def test_the_example_carries_the_box_over(self):
        keys = self.author(**copy.deepcopy(EXAMPLE))[0]["keys"]
        self.assertTrue(keys["passed"], keys["warnings"])
        self.assertEqual([row for row in keys["reach"] if row["maxShortfallMetres"] > .02], [])
        self.assertEqual([row["kind"] for row in keys["interaction"]["worst"] if row["severity"] != "note"], [])

    def test_the_shelf_example_goes_over_the_edge_and_takes_a_step_back(self):
        args = motion_recipes.example("lift-heavy-box-to-shelf")["request"]
        keys, _, tracks = self.told(args)
        self.assertEqual(keys["reach"], [])
        # Turned to the left, and the last step leads away from the shelf.
        hips = tracks["posed_joints"][:, 0]
        self.assertGreater(hips[250, 0]-hips[-1, 0], .2)

    def test_the_cup_example_is_level_on_the_way_and_tipped_at_the_lips(self):
        args = motion_recipes.example("cup-pick-drink-return")["request"]
        _, cup, tracks = self.told(args)
        up = Rotation.from_quat(cup["quaternions"]).as_matrix()[:, 1, 1]
        self.assertGreater(up[[*range(34, 72), *range(140, 183)]].min(), np.cos(np.radians(22)))
        self.assertLess(up[100:118].max(), np.cos(np.radians(50)))
        self.assertGreater(up[-1], .999)
        np.testing.assert_allclose(cup["positions"][-1], args["objects"][0]["origin"], atol=.005)
        # The rim stays near the face while the head tips back.
        head = tracks["posed_joints"][:, SK.bone_order_names.index("Head")]
        self.assertLess(np.linalg.norm(np.array(cup["positions"])[74:125]-head[74:125], axis=1).max(), .22)

    def test_the_cup_from_the_floor_stands_on_the_table(self):
        self.author(**copy.deepcopy(motion_recipes.example("floor-to-table")["request"]))
        cup = json.loads((self.home/"jobs"/f"{self.count:032x}"/"objects.json").read_text("utf8"))["objects"][0]
        up = Rotation.from_quat(cup["quaternions"]).as_matrix()[:, 1, 1]
        # It does not turn in the fist while it still stands on the floor.
        self.assertGreater(up[:69].min(), np.cos(np.radians(2)))
        self.assertGreater(up[165:].min(), np.cos(np.radians(6)))

    def told(self, args):
        """What a shipped example is told, its first thing over time and the body. It passes without a warning."""
        result, _, tracks = self.author(**copy.deepcopy(args))
        keys = result["keys"]
        self.assertTrue(keys["passed"], keys["warnings"])
        self.assertEqual(keys["warnings"], [])
        self.assertGreaterEqual(keys["interaction"]["scoreV2"], 95)
        return keys, json.loads((self.home/"jobs"/f"{self.count:032x}"/"objects.json").read_text("utf8"))["objects"][0], tracks

    def test_a_target_inside_the_thing_comes_with_the_one_to_write(self):
        args = crate()
        for row in args["poses"][1:5]:
            row.update(palms(.13))
        keys = self.author(**copy.deepcopy(args))[0]["keys"]
        self.assertFalse(keys["passed"])
        told = next(text for text in keys["warnings"] if text.startswith("left-hand is"))
        self.assertRegex(told, r"Write leftHand\.position \[0\.\d\d, -0\.0\d, .*\] in space 'box' at 38 and 45 and 80")
        self.assertLess(len(told), 300)
        spots = {side: json.loads(next(t for t in keys["warnings"] if t.startswith(f"{side}-hand is")).split(f"Write {side}Hand.position ")[1].split(" in space")[0]) for side in ("left", "right")}
        for row in args["poses"][1:5]:
            for side, spot in spots.items():
                row[side+"Hand"]["position"] = spot
        self.assertFalse([row for row in self.author(**args)[0]["keys"]["clearance"] if row["part"].endswith("hand")])

    @older_legs()                       # From a stand of today the left hand is deepest later, on the table.
    def test_the_way_out_of_an_approach_is_not_told_for_the_target(self):
        args = copy.deepcopy(EXAMPLE)
        for row in args["poses"]:
            for side, sign in (("left", 1), ("right", -1)):
                if row.get(side+"Hand", {}).get("space") == "box":
                    row[side+"Hand"]["position"] = [sign*.1, -.12, 0]
        keys = self.author(**args)[0]["keys"]
        crate = next(box for box in args["obstacles"] if box.get("object") == "box")
        origin = next(row for row in args["objects"] if row["name"] == "box")["origin"]
        early = min(row["frame"] for row in args["poses"] if "leftHand" in row and row["leftHand"].get("space") == "box")
        self.assertLess(next(row["peakFrame"] for row in keys["clearance"] if (row["part"], row["obstacle"]) == ("left-hand", crate["name"])), early)
        for text in keys["warnings"]:
            if "-hand is " in text and f"inside {crate['name']!r}" in text:
                self.assertFalse(text.startswith("left-hand") and "Write " in text, text)       # That hand is deepest on its way there.
                if "Write " in text:
                    spot = np.array(json.loads(text.split(".position ")[1].split(" in space")[0]))
                    self.assertGreater(float(Solid(crate).distance((spot+origin)[None])[0]), 0., text)

    def test_a_thing_that_flies_off_names_the_poses_without_hands(self):
        args = crate()
        for row in args["poses"][2:5]:
            del row["leftHand"], row["rightHand"]
        found = [row for row in self.author(**args)[0]["keys"]["interaction"]["worst"] if row["kind"] == "moves_alone"]
        self.assertTrue(found)
        self.assertIn("leftHand and rightHand are on box at frame 38 and left out after that", json.dumps(found))
        self.assertIn("again at 45, 80, 95", json.dumps(found))

    def test_a_load_that_tilts_in_one_wrist_is_told_to_go_its_own_way(self):
        hand = dict(space="pelvis", position=[-.2, .1, .35])
        args = dict(frames=60, objects=[dict(name="box", origin=[-.2, 1.1, .35], held=[dict(joint="right-hand", startFrame=0, endFrame=60, level=True)])],
                    obstacles=[dict(name="crate", object="box", boxMin=[-.18, 1., .25], boxMax=[.2, 1.2, .5])],
                    poses=[dict(frame=0, rightHand=dict(hand, palm=[1, 0, 0]), leftHand=dict(space="box", position=[.43, 0, 0])),
                           dict(frame=30, rightHand=dict(hand, palm=[.7, -.7, 0]), leftHand=dict(space="box", position=[.43, 0, 0])), dict(frame=59, rightHand=hand)])
        row = next(row for row in self.author(**copy.deepcopy(args))[0]["keys"]["interaction"]["worst"] if row["kind"] == "held_tilt")
        self.assertIn("box-to-other-table", json.dumps(row))
        # Who only takes it over does not carry it with two hands.
        over = copy.deepcopy(args)
        over["objects"][0]["held"] = [dict(joint="right-hand", startFrame=0, endFrame=45, level=True), dict(joint="left-hand", startFrame=45, endFrame=60)]
        row = next(row for row in self.author(**over)[0]["keys"]["interaction"]["worst"] if row["kind"] == "held_tilt")
        self.assertNotIn("box-to-other-table", json.dumps(row))
        for pose in args["poses"]:
            pose["leftHand"] = dict(relax=True)
        row = next(row for row in self.author(**args)[0]["keys"]["interaction"]["worst"] if row["kind"] == "held_tilt")
        self.assertNotIn("box-to-other-table", json.dumps(row))

    def test_a_grip_from_afar_names_the_skin_and_not_the_middle(self):
        args = dict(frames=40, objects=[dict(name="box", origin=[-.2, 1., .4], held=[dict(joint="right-hand", startFrame=20, endFrame=40)])],
                    obstacles=[dict(name="crate", object="box", boxMin=[-.4, .85, .25], boxMax=[0, 1.15, .55])],
                    poses=[dict(frame=0), dict(frame=20, rightHand=dict(position=[-.55, 1., .3])), dict(frame=39, rightHand=dict(position=[-.55, 1., .3]))])
        text = next(t for t in self.author(**args)[0]["keys"]["warnings"] if "takes 'box' at frame" in t)
        spot = np.array(json.loads(text.split('"position": ')[1].split(', "space"')[0]))
        self.assertAlmostEqual(float(Solid(args["obstacles"][0]).distance((spot+args["objects"][0]["origin"])[None])[0]), .03, delta=.011)
        # A hammer is taken at its handle, where nothing has a shape. A mug fits into a fist.
        for low, high in (([-.3, 1.2, .35], [-.1, 1.26, .45]), ([-.24, .95, .36], [-.16, 1.05, .44])):
            args["obstacles"][0].update(boxMin=low, boxMax=high)
            keys = self.author(**copy.deepcopy(args))[0]["keys"]
            self.assertIn('{"position": [0,0,0], "space": "box"}', next(t for t in keys["warnings"] if "takes 'box' at frame" in t))
            self.assertNotIn("skinAt", json.dumps(keys))

    def test_hands_on_each_others_side_are_told_once(self):
        def told(left, right, space="world", yaw=0):
            poses = [dict(frame=f, pelvis=dict(position=[0, 1, 0], yawDegrees=yaw), leftHand=dict(position=left, space=space), rightHand=dict(position=right, space=space)) for f in (0, 30, 59)]
            return [text for text in self.author(frames=60, poses=poses)[0]["keys"]["warnings"] if "look exchanged" in text]
        text, = told([-.2, 1., .4], [.2, 1., .4])
        self.assertIn("The person's own left is [1.0, 0, 0.0] there.", text)
        self.assertLess(len(text), 300)
        self.assertFalse(told([.2, 1., .4], [-.2, 1., .4]))
        self.assertFalse(told([-.2, 1., -.4], [.2, 1., -.4], yaw=180))
        self.assertFalse(told([-.15, .1, .25], [.15, .1, .25], space="chest"))                 # Folded arms.
        self.assertFalse(told([-.3, .9, .4], [-.12, 1.2, .25]))                               # A broom at the right side.
        self.assertFalse(told([-.2, .9, -.7], [.2, .9, -.7]))                                 # Behind: right for whoever turns round.
        with motion_rules.by(62):
            self.assertFalse(told([-.2, 1., .4], [.2, 1., .4]))

    def test_a_move_names_the_poses_that_it_is_for(self):
        body = dict(pelvis=dict(position=[0, .98, 0]), leftFoot=dict(position=[.1, 0, 0]), rightFoot=dict(position=[-.1, 0, 0]))
        cart = dict(name="cart", keys=[dict(frame=0, position=[-.7, .9, 1.]), dict(frame=20, position=[-.7, .9, 1.]), dict(frame=45, position=[.8, .9, 1.])])
        keys = self.author(frames=60, objects=[cart], poses=[dict(frame=f, rightHand=dict(position=[0, .1, 0], space="cart"), **copy.deepcopy(body)) for f in (0, 20, 45, 59)])[0]["keys"]
        text = next(text for text in keys["warnings"] if "out of reach" in text)
        self.assertRegex(text, r"in the poses at (0, 20|45, 59), or the target\.")

    def test_a_hand_that_stays_short_tells_the_move_for_both(self):
        def far(shift, **more):
            hands = dict(leftHand=dict(position=[.2, 1.1, 1.2]), rightHand=dict(position=[-.2, 1.1, 1.2]))
            body = dict(pelvis=dict(position=[0, 1, shift]), leftFoot=dict(position=[.1, 0, shift]), rightFoot=dict(position=[-.1, 0, shift]))
            keys = self.author(frames=60, poses=[dict(frame=f, **copy.deepcopy(hands), **copy.deepcopy(body)) for f in (0, 59)], **more)[0]["keys"]
            return [text for text in keys["warnings"] if "out of reach" in text]
        told = far(0.)
        moves = {text.split("ove the pelvis by ")[1].split("]")[0]+"]" for text in told}
        self.assertEqual(len(told), 2)
        self.assertEqual(len(moves), 1)                         # One body, one move.
        x, y, z = json.loads(moves.pop())
        self.assertLess(max(abs(x), abs(y)), .021)
        self.assertFalse(far(z))
        self.assertIn("in the poses at 0, 59, or the target.", told[0])
        table = [dict(name="table", boxMin=[-.6, 0, .35], boxMax=[.6, .7, 1.5])]
        self.assertTrue(all("ove the pelvis or the target." in text for text in far(0., obstacles=table)))
        with motion_rules.by(62):
            self.assertTrue(all("ove the pelvis or the target." in text for text in far(0.)))

    def test_a_move_that_would_not_help_is_not_told(self):
        def told(z=0., **hand):
            body = dict(pelvis=dict(position=[0, .98, z]), leftFoot=dict(position=[.1, 0, z]), rightFoot=dict(position=[-.1, 0, z]))
            return next((text for text in self.author(frames=26, poses=[dict(frame=0, **copy.deepcopy(body))]+[dict(frame=f, rightHand=copy.deepcopy(hand), **copy.deepcopy(body)) for f in (14, 22)])[0]["keys"]["warnings"]
                         if "out of reach" in text), "")
        low = told(position=[-.2, .05, .4])                       # Nobody gets there with the hips at 0.23 m on flat feet.
        self.assertRegex(low, r"ove the pelvis or the target\. Or leave pelvis, spine and feet out and write way auto")
        high = told(position=[-.2, 2.5, .9])
        x, y, z, down = map(float, re.search(r"Move the pelvis by \[(.*?), (.*?), (.*?)\] with a step for the feet in the poses at 14, 22 and the target (.*?) m lower: it takes both\.", high).groups())
        self.assertTrue(told(z=z, position=[-.2, 2.5, .9]))
        self.assertTrue(told(position=[-.2, 2.5-down, .9]))
        self.assertFalse(told(z=z, position=[-.2, 2.5-down, .9]))
        along = told(position=[-.2, .2, .95], space="chest")
        self.assertTrue(along.endswith("Move the target nearer. Its place goes along with the body."), along)

    def test_somebody_who_sits_is_not_sent_off_the_seat(self):
        poses = [dict(frame=f, support=["pelvis@chair"], pelvis=dict(position=[0, .55, 0]), leftFoot=dict(position=[.1, 0, 0]), rightFoot=dict(position=[-.1, 0, 0]),
                      rightHand=dict(position=[-.2, .9, .9])) for f in (0, 14, 25)]
        text = " ".join(self.author(frames=26, poses=poses)[0]["keys"]["warnings"])
        self.assertIn("the heel comes up", text)
        self.assertNotIn("move the pelvis back", text)
        self.assertNotIn("ove the pelvis by", text)

    def test_a_heel_that_has_to_be_up_is_not_told_to_go_down(self):
        def squat(back):
            poses = [dict(frame=0, pelvis=dict(position=[0, 1, 0])), dict(frame=45, pelvis=dict(position=[0, .52, .08-back]), spine=dict(leanDegrees=28+60*back)),
                     dict(frame=70, pelvis=dict(position=[0, .52, .08-back]), spine=dict(leanDegrees=28+60*back))]
            feet = {side+"Foot": dict(position=[x, 0, 0]) for side, x in (("left", .12), ("right", -.12))}
            return [text for text in self.author(frames=71, poses=[dict(row, **copy.deepcopy(feet)) for row in poses])[0]["keys"]["warnings"] if "the heel comes up" in text]
        told = squat(0.)
        self.assertRegex(told[0], r"Leave it up: with the foot flat the ankle would bend by [78]\d degrees, people reach about 45\. If it has to be flat, move the pelvis back by 0\.\d\d m")
        self.assertLess(len(told[0]), 300)
        raised = lambda rows: max((float(text.split("comes up by ")[1].split()[0]) for text in rows), default=0.)      # noqa: E731
        self.assertLess(raised(squat(float(told[0].split("back by ")[1].split()[0]))), .5*raised(told))
        with motion_rules.by(62):
            self.assertIn("Set pitchDegrees to 0", squat(0.)[0])

    def test_one_long_look_is_told_once_and_eyes_do_their_part(self):
        back = [2., 1.2, -2.]
        keys = self.author(frames=60, poses=[dict(frame=f, head=dict(lookAt=back)) for f in (0, 20, 40)])[0]["keys"]
        looks = [text for text in keys["warnings"] if "short of lookAt" in text]
        self.assertEqual(len(looks), 1)
        self.assertIn("(and at ", looks[0])
        with motion_rules.by(62):
            old = self.author(frames=60, poses=[dict(frame=f, head=dict(lookAt=back)) for f in (0, 20, 40)])[0]["keys"]["warnings"]
        self.assertEqual(len([text for text in old if "short of lookAt" in text]), 3)
        # Behind on the left, then behind on the right: one turn does not serve both.
        apart = self.author(frames=60, poses=[dict(frame=0, head=dict(lookAt=[3, 1.5, -1.5])), dict(frame=40, head=dict(lookAt=[-3, 1.5, -1.5]))])[0]["keys"]["warnings"]
        self.assertEqual(len([text for text in apart if "short of lookAt" in text and "(and at" not in text]), 2)
        near = self.author(frames=30, poses=[dict(frame=0, head=dict(lookAt=[0, .75, .6]))])[0]["keys"]["warnings"]
        self.assertFalse([text for text in near if "short of lookAt" in text])


for name in [name for name in dir(KeyTests) if name.startswith("test_")]:
    setattr(Told, name, None)                                  # Only its tools are wanted here.

if __name__ == "__main__":
    unittest.main()
