"""What each way requested, what the planner actually used, and what was left to the author."""
from copy import deepcopy
import json
import unittest

import numpy as np

import motion_keys
import motion_rules
from test_motion_keys import KeyTests, older_legs


LOW = dict(position=[-.17, .2, .35])
HIGH = dict(position=[-.17, 2.14, .24])


def fields(action):
    return {(field["frame"], field["field"]) for field in action.get("conflicts", ())}


class Requests(unittest.TestCase):
    def plan(self, poses, **options):
        args, feedback = motion_keys.prepared(dict(poses=poses, **options)), []
        motion_keys.validate(args)
        before = deepcopy(args)
        filled, rows = motion_keys.chosen(args, feedback=feedback)
        self.assertEqual(before, args)
        self.assertEqual((filled, rows), motion_keys.chosen(args))
        self.assertEqual(feedback, json.loads(json.dumps(feedback, allow_nan=False)))
        self.assertEqual([(r["frame"], r["way"]) for r in feedback], [(p["frame"], p["way"]) for p in before["poses"] if "way" in p])
        for request in feedback:
            actions = request["actions"]
            self.assertTrue(actions)
            self.assertEqual(request["done"], any(a["done"] for a in actions))
            for action in actions:
                if "wayIndex" in action:
                    self.assertEqual(action["done"], rows[action["wayIndex"]]["done"])
                if not action["done"]:
                    self.assertEqual(action["way"], "none")
                    self.assertTrue(action["why"] and action["fix"])
        return filled["poses"], rows, feedback

    def test_blocking_fields_are_distinct_from_kept_feet_and_free_angles(self):
        p = dict(frame=37, way="tiptoe", pelvis=dict(position=[0, .98, 0], yawDegrees=5), spine=dict(leanDegrees=0, twistDegrees=7),
                 leftFoot=dict(position=[.1, 0, 0], pitchDegrees=16), rightHand=HIGH, leftHand=[.35, 1.25, .25], head=dict(lookAt=[0, 2, .4]))
        _, _, (request,) = self.plan([dict(frame=0), p, dict(frame=69)])
        action, = request["actions"]
        self.assertEqual(fields(action), {(37, part) for part in ("pelvis.position", "spine.leanDegrees", "leftHand.position", "rightHand.position")})
        self.assertEqual(action["kept"], [dict(field="leftFoot.pitchDegrees", frame=37)])
        self.assertIn("relax", action["fix"])

    def test_previous_tilt_and_next_destination_have_their_own_frames(self):
        poses = [dict(frame=0, pelvis=dict(rollDegrees=10, position=[0, 1, 0]), spine=dict(sideDegrees=-12)),
                 dict(frame=50, way="squat", rightHand=LOW), dict(frame=97, pelvis=[0, 1, 1])]
        _, _, (request,) = self.plan(poses)
        self.assertEqual(fields(request["actions"][0]), {(0, "pelvis.rollDegrees"), (0, "spine.sideDegrees"), (0, "pelvis.position"), (97, "pelvis.position")})

    def test_kneel_needs_free_feet_but_one_support_does_not_hold_a_foot(self):
        start, reach = dict(frame=0), dict(frame=47, way="kneel", rightHand=LOW, support=["right-foot@floor"])
        _, _, (open_,) = self.plan([start, reach])
        self.assertTrue(open_["done"])
        for first, last, extra, expected in (
            (dict(start, support=reach["support"]), reach, {}, dict(frame=0, endFrame=48, field="support", joint="right-foot")),
            (start, dict(reach, leftFoot=[.1, 0, 0]), {}, dict(frame=47, field="leftFoot.position")),
            (start, reach, dict(contacts=[dict(joint="left-foot", startFrame=12, endFrame=30)]), dict(frame=12, endFrame=30, field="contacts", joint="left-foot")),
        ):
            with self.subTest(blocker=expected):
                _, _, (request,) = self.plan([first, last], **extra)
                self.assertEqual(request["actions"][0]["conflicts"], [expected])

    def test_tip_toes_keep_the_written_heel_pitch(self):
        poses = [dict(frame=0), dict(frame=45, way="tiptoe", rightHand=HIGH, leftFoot=dict(position=[.1, 0, 0], pitchDegrees=0))]
        filled, _, (request,) = self.plan(poses)
        self.assertTrue(request["done"])
        action, = request["actions"]
        self.assertIn(dict(frame=45, field="leftFoot.pitchDegrees"), action["kept"])
        self.assertEqual(filled[-1]["leftFoot"]["pitchDegrees"], 0)
        self.assertGreater(filled[-1]["rightFoot"]["pitchDegrees"], 0)
        self.assertIn("heel", action["fix"])

    def test_route_for_each_target_instead_of_only_the_hardest_one(self):
        poses = [dict(frame=0, way="auto"), dict(frame=45, rightHand=LOW), dict(frame=80, rightHand=LOW),
                 dict(frame=145, rightHand=[-.17, 1.3, .3]), dict(frame=195, rightHand=[-.17, 1.3, .3])]
        _, (row,), (request,) = self.plan(poses)
        down, up = request["actions"]
        self.assertEqual((down["way"], down["frames"], up["way"], up["frames"]), (row["way"], [45, 80], "stand", [145, 195]))
        self.assertNotEqual(row["way"], up["way"])
        self.assertEqual(down["wayIndex"], up["wayIndex"])
        poses[3]["way"] = "auto"
        _, _, (first, second) = self.plan(poses)
        self.assertEqual(first["actions"]+second["actions"], [down, up])

    def test_named_repeats_and_the_rise_refer_to_the_same_written_action(self):
        poses = [dict(frame=0, way="auto"), dict(frame=45, way="kneel", rightHand=LOW), dict(frame=70, way="kneel", rightHand=LOW),
                 dict(frame=118, way="stand", rightHand=dict(relax=True), head=dict(lookAt=[1, 1, 0]))]
        _, (reach, look), (auto, first, second, end) = self.plan(poses)
        self.assertFalse(auto["done"])
        self.assertEqual([p["actions"][0]["wayIndex"] for p in (first, second, end)], [0, 0, 0])
        self.assertTrue(second["actions"][0]["merged"])
        self.assertEqual([(a["way"], a["wayIndex"]) for a in end["actions"]], [("stand", 0), (look["way"], 1)])
        self.assertEqual(reach["wrote"][-1]["pelvis"]["pitchDegrees"], 0)

    def test_a_hand_hold_can_prevent_the_rise(self):
        poses = [dict(frame=0), dict(frame=45, way="kneel", rightHand=LOW), dict(frame=90, way="stand")]
        contact = dict(joint="right-hand", startFrame=45, endFrame=91)
        _, _, (first, end) = self.plan(poses, contacts=[contact])
        self.assertTrue(first["done"])
        self.assertEqual(end["actions"][0]["conflicts"], [dict(frame=45, endFrame=91, joint="right-hand", field="contacts")])
        _, _, (_, free) = self.plan(poses)
        self.assertTrue(free["done"] and free["actions"][0]["merged"])

    def test_a_gesture_on_a_walk_is_kept_and_auto_continues_at_the_next_target(self):
        poses = [dict(frame=0, move="walk", pelvis=[0, 1, 0]), dict(frame=30, way="auto", rightHand=LOW),
                 dict(frame=80, pelvis=[0, 1, 1.2]), dict(frame=140, rightHand=[-.17, .2, 1.55])]
        _, _, (request,) = self.plan(poses)
        self.assertTrue(request["partial"])
        on_walk, after = request["actions"]
        self.assertEqual(fields(on_walk), {(0, "move")})
        self.assertEqual((after["frame"], after["done"]), (140, True))
        poses[1]["way"] = "kneel"
        _, _, (request,) = self.plan(poses, draft=True)
        self.assertFalse(request["done"])

    def test_too_early_and_unreachable_are_never_reported_as_taken(self):
        for way, frame, text in (("kneel", 3, "frame 24"), ("stand", 45, "auto")):
            with self.subTest(way=way):
                _, _, (request,) = self.plan([dict(frame=0), dict(frame=frame, way=way, rightHand=LOW)])
                self.assertIn(text, request["actions"][0]["fix"])
                self.assertFalse(request["done"])

    def test_only_the_final_decisions_after_retry_are_returned(self):
        poses = [dict(frame=0, way="auto", pelvis=[0, 1, 0]), dict(frame=60, rightHand=[-.17, 1.3, 1.6]),
                 dict(frame=65, rightHand=dict(relax=True)), dict(frame=75, leftHand=[.17, 1.3, .35]),
                 dict(frame=200, leftHand=dict(relax=True), pelvis=[0, 1, 0])]
        _, rows, (request,) = self.plan(poses)
        self.assertEqual([r["done"] for r in rows], [False, True])
        self.assertEqual([(a["wayIndex"], a["done"]) for a in request["actions"]], [(0, False), (1, True)])
        self.assertTrue(request["partial"])


class Replay(KeyTests):
    @older_legs()
    def test_no_change_to_applied_ways_or_tracks_and_older_receipts_still_verify(self):
        args = dict(poses=[dict(frame=0), dict(frame=45, way="kneel", rightHand=LOW), dict(frame=90, way="stand")])
        result, data, _ = self.author(**args)
        self.assertTrue(result["keys"]["wayRequests"][1]["actions"][0]["merged"])
        motion_keys.verify(data, args, result, new=True)
        for version in (8, 9):
            with self.subTest(version=version):
                with motion_rules.by(version):
                    old, before, _ = self.author(**args)
                self.assertNotIn("wayRequests", old["keys"])
                self.assertEqual(old["keys"]["ways"], result["keys"]["ways"])
                for name in before:
                    np.testing.assert_array_equal(before[name], data[name])
                motion_keys.verify(before, args, old)

    def test_missing_or_edited_request_feedback_fails_even_without_a_ways_row(self):
        for draft in (False, True):
            with self.subTest(draft=draft):
                args = dict(poses=[dict(frame=0), dict(frame=30, way="stand", pelvis=dict(position=[0, 1, 0]))], draft=draft)
                result, data, _ = self.author(**args)
                self.assertNotIn("ways", result["keys"])
                motion_keys.verify(data, args, result, new=True)
                for tamper in (lambda keys: keys.pop("wayRequests"), lambda keys: keys["wayRequests"][0].update(done=True),
                               lambda keys: keys["wayRequests"][0]["actions"][0]["conflicts"][0].update(frame=12)):
                    forged = deepcopy(result)
                    tamper(forged["keys"])
                    with self.assertRaisesRegex(ValueError, "Draft|[Ww]ay[Rr]equests"):
                        motion_keys.verify(data, args, forged, new=True)


if __name__ == "__main__":
    unittest.main()
