"""A hand that falls a little short: the trunk turns on, and the receipt says so in numbers that a pose can write."""
from copy import deepcopy
import json
import unittest

import numpy as np

import motion_findings
import motion_keys
import motion_reach
import motion_rules as rules
from test_motion_keys import SK, KeyTests

STAND = ["left-foot@ground", "right-foot@ground"]


def reaching(*places, gap=12, **more):
    """Standing, and the right hand sent to these places one after the other."""
    poses = [dict(frame=0, support=STAND, pelvis=dict(position=[0, 1., 0]))]
    poses += [dict(frame=30+gap*i, support=STAND, pelvis=dict(position=[0, 1., 0], pitchDegrees=5), spine=dict(leanDegrees=5), rightHand=dict(position=place)) for i, place in enumerate(places)]
    return dict(frames=poses[-1]["frame"]+40, poses=[*poses, dict(frame=poses[-1]["frame"]+30, support=STAND, pelvis=dict(position=[0, 1., 0], pitchDegrees=0), spine=dict(leanDegrees=0), rightHand=dict(position=[-.25, .95, .2]))], **more)


def merged(args, rows):
    """As an author writes the rows of the receipt into the request."""
    args, rows = deepcopy(args), {row["frame"]: row for row in rows}
    for pose in args["poses"]:
        for part in ("pelvis", "spine"):
            if part in rows.get(pose["frame"], {}):
                pose[part] = {**pose.get(part, {}), **rows[pose["frame"]][part]}
    return args


class ReachTests(KeyTests):
    NEAR, FAR = [-.2, 1.1, .78], [-.2, 1.1, 1.6]

    def refused(self, data, args, receipt):
        with self.assertRaises(ValueError):
            motion_keys.verify(data, args, receipt, new=True)

    def test_a_hand_that_falls_a_little_short_gets_there(self):
        args = reaching(self.NEAR)
        own, _, before = self.author(**args, layers=dict(reachLean=False))
        result, data, tracks = self.author(**args)
        self.assertFalse(own["keys"]["passed"])
        self.assertNotIn("reachLean", own["keys"])
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        told = result["keys"]["reachLean"]
        self.assertEqual([row["joint"] for row in told["hands"]], ["right-hand"])
        self.assertIn(30, [row["frame"] for row in told["poses"]])
        self.assertRegex(told["note"], r"^The trunk turns on, because rightHand was 0\.\d\d m short at frame \d+: .*Degrees -?\d+ at 30.*layers\.reachLean false keeps your own trunk\.$")
        self.assertTrue(motion_keys.verify(data, args, json.loads(json.dumps(result)), new=True)["passed"])
        # The hips and the feet stay, and so does the trunk of the poses that are far away.
        np.testing.assert_allclose(tracks["root_positions"][30, [0, 2]], before["root_positions"][30, [0, 2]], atol=.01)
        np.testing.assert_allclose(tracks["global_rot_mats"][-1, 3], before["global_rot_mats"][-1, 3], atol=.01)

    def test_the_degrees_of_the_receipt_give_the_same_take(self):
        args = reaching(self.NEAR, [-.15, 1.15, .78])
        result, data, _ = self.author(**args)
        again, same, _ = self.author(**merged(args, result["keys"]["reachLean"]["poses"]))
        self.assertNotIn("reachLean", again["keys"])
        np.testing.assert_array_equal(data["local_rot_mats"], same["local_rot_mats"])
        np.testing.assert_array_equal(data["root_positions"], same["root_positions"])

    def test_a_take_that_passes_is_left_alone(self):
        args = reaching([-.2, 1.1, .5])
        result, data, _ = self.author(**args)
        _, own, _ = self.author(**args, layers=dict(reachLean=False))
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        self.assertNotIn("reachLean", result["keys"])
        np.testing.assert_array_equal(data["local_rot_mats"], own["local_rot_mats"])

    def test_what_no_trunk_reaches_keeps_its_own_and_is_told(self):
        result, _, _ = self.author(**reaching(self.FAR))
        self.assertNotIn("reachLean", result["keys"])
        self.assertTrue(any(text.startswith("rightHand is") for text in result["keys"]["warnings"]))

    def test_older_rules_do_not_know_it(self):
        with rules.by(63):
            result, data, _ = self.author(**reaching(self.NEAR))
        self.assertFalse(result["keys"]["passed"])
        self.assertNotIn("reachLean", result["keys"])
        motion_keys.verify(data, reaching(self.NEAR), result)

    def test_a_receipt_cannot_claim_another_trunk(self):
        args = reaching(self.NEAR)
        result, data, _ = self.author(**args)
        for change in (lambda row: row.pop("reachLean"), lambda row: row["reachLean"]["poses"][0].update(frame=7), lambda row: row["reachLean"].update(note="Nothing."),
                       lambda row: row["reachLean"]["poses"][-1].setdefault("spine", {}).update(leanDegrees=60), lambda row: row["reachLean"]["poses"][0].update(rightHand={}),
                       lambda row: row["reachLean"]["poses"][0].setdefault("pelvis", {}).update(yawDegrees=5)):
            receipt = json.loads(json.dumps(result))
            change(receipt["keys"])
            self.refused(data, args, receipt)
        self.refused(data, dict(args, layers=dict(reachLean=False)), json.loads(json.dumps(result)))

    def test_a_receipt_cannot_bend_a_take_that_needs_nothing(self):
        """The file has a lean of 5 degrees and the request asks for 50, which reaches by itself. A receipt that calls the 5 a correction used to do."""
        args = reaching([-.2, 1.1, .5])
        result, data, _ = self.author(**args)
        args["poses"][1]["spine"]["leanDegrees"] = 50
        rows, hands = [dict(frame=30, spine=dict(leanDegrees=5))], [dict(joint="right-hand", frame=30, shortMetres=.05)]
        receipt = json.loads(json.dumps(result))
        receipt["keys"]["reachLean"] = dict(poses=rows, hands=hands, note=motion_reach.note(rows, hands))
        self.refused(data, args, receipt)

    def test_a_receipt_cannot_name_another_hand(self):
        args = reaching(self.NEAR)
        result, data, _ = self.author(**args)
        receipt = json.loads(json.dumps(result))
        told = receipt["keys"]["reachLean"]
        told["hands"][0].update(joint="left-hand", frame=999, shortMetres=9.99)
        told["note"] = motion_reach.note(told["poses"], told["hands"])
        self.refused(data, args, receipt)

    def test_no_trunk_spins_or_turns_by_more_than_25_degrees(self):
        """A pelvis that lies nearly flat reads as another roll after a small turn. It went from -40 to 45 degrees for a hand 3 cm away."""
        lying = reaching(self.NEAR)
        lying["poses"].insert(2, dict(frame=33, pelvis=dict(position=[0, .95, 0], pitchDegrees=85, rollDegrees=-40), spine=dict(leanDegrees=0, sideDegrees=0, twistDegrees=40), rightHand=dict(relax=True)))
        for args in (lying, reaching([-.4, 1.1, .84])):
            _, _, own = self.author(**args, layers=dict(reachLean=False))
            _, _, tracks = self.author(**args)
            for joint, most in ((0, 16.), (3, 25.5)):
                turned = own["global_rot_mats"][:, joint].swapaxes(1, 2) @ tracks["global_rot_mats"][:, joint]
                self.assertLess(np.degrees(np.arccos(np.clip((np.trace(turned, axis1=1, axis2=2)-1)/2, -1, 1))).max(), most)
        flat, none = [85., -40., 0., 0., 40.], 0
        for turn in np.concatenate((np.eye(3), -np.eye(3)))*.15:
            new = motion_reach.turned(flat, turn)
            none += new is None
            if new:
                self.assertLess(motion_reach.between(motion_reach.trunk(flat)[0], motion_reach.trunk(new)[0]), 8.)
        self.assertGreater(none, 0)

    def test_a_repair_is_tried_on_the_trunk_that_turned(self):
        """Also where `way` stands beside a body that is written, and where the engine found the body."""
        args = reaching(self.NEAR)
        args["poses"][1]["way"] = "auto"
        rows = [dict(frame=30, pelvis=dict(pitchDegrees=12), spine=dict(leanDegrees=14))]
        kept = motion_reach.kept(args, args, rows)["poses"][1]
        self.assertEqual((kept["way"], kept["pelvis"]["pitchDegrees"], kept["spine"]["leanDegrees"]), ("auto", 12, 14))
        bare = deepcopy(args)
        del bare["poses"][1]["pelvis"], bare["poses"][1]["spine"]
        kept = motion_reach.kept(bare, args, rows)["poses"][1]
        self.assertNotIn("way", kept)
        self.assertEqual(kept["pelvis"], dict(position=[0, 1., 0], pitchDegrees=12))

    def test_a_pose_that_the_engine_put_in_between_is_kept_too(self):
        """It finds a body for 30 and puts one at 41 before the hand lets go. That one turns on for the other hand."""
        args = dict(frames=100, poses=[dict(frame=0, way="auto"), dict(frame=30, rightHand=dict(position=[-.2, 1.1, .6])),
                                       dict(frame=50, pelvis=dict(position=[0, 1, 0], pitchDegrees=5), spine=dict(leanDegrees=5), rightHand=dict(relax=True), leftHand=dict(position=[.2, 1.1, .78])),
                                       dict(frame=80, leftHand=dict(relax=True))], contacts=[dict(joint="right-hand", startFrame=30, endFrame=42)])
        own = motion_keys.prepared(args)
        found, _ = motion_keys.chosen(own)
        rows = motion_reach.propose(found, SK)["poses"]
        more = {row["frame"] for row in rows}-{pose["frame"] for pose in own["poses"]}
        self.assertTrue(more)
        kept = motion_reach.kept(own, found, rows)
        again, _ = motion_keys.chosen(kept)
        self.assertEqual([pose["frame"] for pose in kept["poses"]], sorted(pose["frame"] for pose in kept["poses"]))
        said = {pose["frame"]: pose for pose in again["poses"]}
        for row in rows:
            for part in row.keys()-{"frame"}:
                self.assertEqual(row[part], {name: said[row["frame"]][part][name] for name in row[part]})

    def test_a_receipt_names_the_frame_itself(self):
        args = reaching(self.NEAR)
        result, data, _ = self.author(**args)
        receipt = json.loads(json.dumps(result))
        told = receipt["keys"]["reachLean"]
        told["hands"][0]["frame"] -= 1
        told["note"] = motion_reach.note(told["poses"], told["hands"])
        self.refused(data, args, receipt)

    def test_a_window_that_holds_the_hand(self):
        """It used to hear only that the window should end."""
        args = reaching(self.NEAR, self.NEAR, contacts=[dict(joint="right-hand", startFrame=30, endFrame=43)])
        own, _, _ = self.author(**args, layers=dict(reachLean=False))
        text = next(text for text in own["keys"]["warnings"] if text.startswith("rightHand is"))
        self.assertRegex(text, r"Lean towards it, the hips and feet can stay: write .*Degrees \d+.*Or let go: its contact window 30 to 43 holds it there\. End the window before it moves\.$")
        write = [pose for row in own["keys"]["reach"] for change in row.get("write", ()) for pose in change["poses"]]
        self.assertTrue(self.author(**merged(args, write))[0]["keys"]["passed"])
        self.assertTrue(self.author(**args)[0]["keys"]["passed"])

    def test_a_pose_that_only_moves_the_hand_on_a_walk_leaves_the_steps_alone(self):
        """A pelvis without a place would end the walk there. Only the spine turns in such a pose."""
        walk = [dict(frame=0, support=STAND, pelvis=dict(position=[0, 1., 0]), move="walk"), dict(frame=50, rightHand=dict(position=[-.2, 1.1, 1.75])),
                dict(frame=60, support=STAND, pelvis=dict(position=[0, 1., 1.3]), rightHand=dict(position=[-.2, 1.1, 1.75])), dict(frame=90, pelvis=dict(position=[0, 1., 1.3]), rightHand=dict(position=[-.25, .95, 1.5]))]
        trunk = motion_reach.Trunk(motion_keys.prepared(dict(frames=110, poses=walk)), SK)
        self.assertEqual(trunk.hips, [True, False, True, True])
        trunk.now = trunk.written()
        turns = np.zeros((4, 3))
        turns[1] = [.2, 0, 0]
        rows = {row["frame"]: row for row in trunk.rows(turns)}
        self.assertNotIn("pelvis", rows[50])
        self.assertGreater(rows[50]["spine"]["leanDegrees"], 8)
        self.assertIn("pelvis", rows[60])

    def test_no_twist_goes_into_a_walk(self):
        """A walk turns the chest against the hips by itself, until somebody writes a twist into it."""
        walk = [dict(frame=0, move="walk", support=STAND, pelvis=dict(position=[0, 1., 0])), dict(frame=45, move="walk", pelvis=dict(position=[0, 1., 1.])), dict(frame=90, pelvis=dict(position=[0, 1., 2.]))]
        args = dict(frames=160, poses=[*walk, dict(frame=110, pelvis=dict(position=[0, 1., 2.]), rightHand=dict(position=[-.1, 1.15, 2.8])),
                                       dict(frame=140, pelvis=dict(position=[0, 1., 2.]), rightHand=dict(relax=True))])
        result, _, tracks = self.author(**args)
        told = {row["frame"]: row for row in result["keys"]["reachLean"]["poses"]}
        self.assertIn("twistDegrees", told[110]["spine"])
        self.assertFalse([f for f in (0, 45, 90) if "twistDegrees" in told.get(f, {}).get("spine", {})])

    def test_a_hand_does_not_go_into_the_floor_for_it(self):
        """Fingers that point down at a place 3 cm high stand in the floor when the hand gets there."""
        def low(y):
            sits = dict(support=STAND, pelvis=dict(position=[.04, .525, .07], pitchDegrees=12), leftFoot=dict(position=[.12, 0, .23]), rightFoot=dict(position=[-.19, 0, .35]))
            bent = dict(sits, spine=dict(leanDegrees=62, sideDegrees=12, twistDegrees=16))
            hand = dict(position=[.47, y, .4], palm=[-1, 0, 0], thumb=[0, 0, 1])
            return dict(frames=80, poses=[dict(sits, frame=0, spine=dict(leanDegrees=20)), dict(bent, frame=40, leftHand=hand), dict(bent, frame=70)])
        down, above, edge = (self.author(**low(y))[0]["keys"] for y in (.03, .06, .05))
        self.assertIn("reachLean", above)
        self.assertNotIn("reachLean", down)
        self.assertTrue(any(text.startswith("leftHand is") for text in down["warnings"]), down["warnings"])
        # Fingers up to 4 cm in the floor get a sentence and fail nothing. The whole lean was thrown away for them.
        self.assertIn("reachLean", edge)
        self.assertTrue(edge["passed"])
        self.assertTrue(any("left hand is 0.03" in text for text in edge["warnings"]), edge["warnings"])

    def test_sizes_and_floors(self):
        for size, floor in ((.8, 0.), (1.2, .3)):
            with self.subTest(size=size):
                args = dict(reaching(self.NEAR), characterScale=size, groundMetres=floor)
                for pose in args["poses"]:
                    for part in ("pelvis", "rightHand"):
                        if part in pose:
                            x, y, z = pose[part]["position"]
                            pose[part]["position"] = [x*size, y*size+floor, z*size]
                result, data, _ = self.author(**args)
                self.assertIn("reachLean", result["keys"])
                self.assertTrue(motion_keys.verify(data, args, json.loads(json.dumps(result)), new=True)["passed"])

    def test_who_lies_or_rolls_beside_it_is_not_written_anew(self):
        """The pose after it says nothing of the pitch, which has come to 100 degrees there on its way to 200. No receipt may hold that."""
        args = reaching(self.NEAR)
        args["poses"][-1:] = [dict(frame=46, rightHand=dict(position=[-.2, 1.1, .6])), dict(frame=60, pelvis=dict(position=[0, .9, 0], pitchDegrees=200), rightHand=dict(relax=True))]
        result, data, _ = self.author(**args)
        for row in result["keys"].get("reachLean", {}).get("poses", ()):
            self.assertLessEqual(row["frame"], 30)
        motion_keys.verify(data, args, json.loads(json.dumps(result)), new=True)

    def test_the_finding(self):
        result, _, _ = self.author(**reaching(self.NEAR))
        row = next(row for row in motion_findings.poses(result["keys"], motion_findings.Left()) if row["code"] == "trunk_turns_on")
        self.assertIn("The trunk turns on", repr(row))

    def test_the_turn_has_its_limits(self):
        low, near, far = (motion_reach.allowed(away, 1.) for away in ([0, -.5, .5], [0, .3, .4], [0, .3, .9]))
        self.assertGreater(low, 80)
        self.assertLess(near, far)
        args = motion_keys.prepared(reaching(self.FAR))
        trunk = motion_reach.Trunk(args, SK)
        self.assertIsNone(trunk.propose())
        self.assertLessEqual(np.degrees(np.linalg.norm(trunk.turns, axis=1)).max(), motion_reach.MOST+.1)


if __name__ == "__main__":
    unittest.main()
