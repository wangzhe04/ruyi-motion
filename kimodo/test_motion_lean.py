"""Leaning towards what the arm alone does not reach: the numbers get the hand there, and nothing is said where they would not."""
import json
import re
import unittest
from unittest import mock

import numpy as np

import motion_findings
import motion_keys
import motion_keys_solve as solver
import motion_lean
import motion_on_clip
import motion_rules
import motion_said
from test_motion_keys import SK, KeyTests

STAND = [{"frame": 0}, {"frame": 45, "leftHand": {"relax": True}}]


def pasted(poses, write):
    """What somebody does who follows the advice to the letter."""
    poses = {row["frame"]: row for row in json.loads(json.dumps(poses))}      # Not deepcopy: poses that share a dict would go on sharing it.
    for row in write:
        for part in ("pelvis", "spine"):
            if part in row:
                poses[row["frame"]].setdefault(part, {}).update(row[part])
    return [poses[frame] for frame in sorted(poses)]


class LeanTests(KeyTests):
    def reaching(self, *places, frames=60, **more):
        """Standing with the pelvis written down, and the right hand sent to these places."""
        poses = [{"frame": 0, "pelvis": {"position": [0, 1., 0]}}]
        poses += [{"frame": 20+12*i, "pelvis": {"position": [0, 1., 0]}, "rightHand": {"position": place}} for i, place in enumerate(places)]
        return poses, self.author(**{"frames": frames, "poses": poses, "layers": {"reachLean": False}, **more})

    def lean(self, keys, side="right"):
        text = next((text for text in keys["warnings"] if text.startswith(side+"Hand is ")), "")
        write = [pose for row in keys["reach"] if row["joint"] == side+"-hand" for change in row.get("write", ()) for pose in change["poses"]]
        return text, write

    def silent(self, result, side="right"):
        text, write = self.lean(result["keys"], side)
        self.assertRegex(text, "out of reach")
        self.assertNotIn("Lean", text)
        self.assertFalse(write)

    def trunk(self, tracks, frame):
        """Pitch of the pelvis, and lean, side and twist of the trunk, as they came out."""
        turned = tracks["global_rot_mats"][frame]
        twist, lean, side = motion_on_clip.reading((turned[0].T @ turned[3])[None])[0]
        return [solver.attitude(turned[:1])[0][0][1], lean, side, twist]

    def test_the_numbers_bring_the_hand_there_and_leave_hips_and_feet(self):
        poses, (result, _, before) = self.reaching([-.2, 1.1, .85])
        keys = result["keys"]
        self.assertFalse(keys["passed"])
        text, write = self.lean(keys)
        self.assertRegex(text, r"^rightHand is 0\.\d\d m out of reach at frame \d+ \(frames \d+ to \d+\)\. Lean towards it, the hips and feet can stay: write .*"
                               r"(pelvis\.pitchDegrees|spine\.leanDegrees) \d+.* in the pose at 20\. Or move the pelvis by \[[^]]+\] [^.]*, or the target\.")
        self.assertEqual([row["frame"] for row in write], [20])
        for part, name, value in re.findall(r"(pelvis|spine)\.(\w+) (-?\d+)", text):
            self.assertEqual(write[0][part][name], int(value))
        after, _, tracks = self.author(frames=60, poses=pasted(poses, write))
        self.assertTrue(after["keys"]["passed"], after["keys"]["warnings"])
        self.assertLess(after["keys"]["targets"][0]["errorMetres"], .02)
        np.testing.assert_allclose(tracks["root_positions"][20, [0, 2]], before["root_positions"][20, [0, 2]], atol=.03)

    def test_the_sentence_is_read_as_the_same_finding(self):
        _, (result, _, _) = self.reaching([-.2, 1.1, .85])
        text, _ = self.lean(result["keys"])
        self.assertEqual({key: motion_said.said(text)[key] for key in ("code", "part")}, {"code": "out_of_reach_note", "part": "right-hand"})
        left = motion_findings.Left()
        row = next(row for row in motion_findings.poses(result["keys"], left) if row["code"] == "out_of_reach")
        self.assertTrue(row["fix"].startswith("Lean towards it"), row)

    def test_neighbours_share_their_numbers(self):
        poses, (result, _, _) = self.reaching([-.2, 1.1, .85], [-.17, 1.12, .84], [-.2, 1.08, .85], frames=70)
        text, write = self.lean(result["keys"])
        self.assertIn("in the poses at 20, 32 and 44.", text)
        self.assertEqual(len({repr({k: v for k, v in row.items() if k != "frame"}) for row in write}), 1)
        after, _, _ = self.author(frames=70, poses=pasted(poses, write))
        self.assertTrue(after["keys"]["passed"], after["keys"]["warnings"])

    def test_nothing_is_promised_where_a_lean_does_not_do_it(self):
        for place in ([-.2, 1.2, 2.], [-.2, 2.6, .1], [-.2, 1.2, -1.2]):
            with self.subTest(place):
                _, (result, _, _) = self.reaching(place)
                text, write = self.lean(result["keys"])
                self.assertRegex(text, r"Move the (pelvis|target)")
                self.assertNotIn("Lean", text)
                self.assertFalse(write)

    def test_a_place_on_the_body_or_in_the_other_hand_is_no_reason_to_lean(self):
        stand = {"frame": 0, "pelvis": {"position": [0, 1., 0]}}
        for space, place in (("chest", [-.2, .1, .85]), ("pelvis", [-.2, .4, .9])):
            with self.subTest(space):
                result, _, _ = self.author(frames=60, poses=[stand, {"frame": 30, "pelvis": {"position": [0, 1., 0]}, "rightHand": {"position": place, "space": space}}])
                self.silent(result)
        box = {"name": "box", "shape": "box", "size": [.2, .2, .2], "path": [{"frame": 0, "position": [.1, 1.2, .35]}], "held": [{"joint": "left-hand", "startFrame": 0, "endFrame": 60}]}
        self.assertTrue(motion_lean.goes_along({"poses": [{"frame": 0, "rightHand": {"position": [0, 0, 0], "space": "box"}}], "objects": [box]}, "right", 5))
        self.assertIs(motion_lean.goes_along({"poses": [{"frame": 0, "rightHand": {"position": [0, 0, 0], "space": "box"}}], "objects": [{"name": "box"}]}, "right", 5), False)

    def test_a_turn_over_the_head_is_left_alone(self):
        result, _, _ = self.author(frames=90, poses=[{"frame": 0, "pelvis": {"position": [0, 1., 0]}},
                                                     {"frame": 60, "pelvis": {"position": [0, 1., 0], "pitchDegrees": 360}, "rightHand": {"position": [-.2, 1.1, .85]}}])
        self.silent(result)

    def test_only_poses_of_the_author_are_named(self):
        poses = [{"frame": 0, "rightHand": {"position": [-.2, 1.2, .62]}, "spine": {"leanDegrees": 2}},
                 {"frame": 60, "pelvis": {"position": [0, 1., .6]}, "rightHand": {"position": [-.2, 1.2, 1.35]}, "move": "walk", "spine": {"leanDegrees": 2}}]
        rows = [dict(row, auto="step") if row["frame"] in (16, 30) else row for row in poses+[{"frame": 16, "spine": {}}, {"frame": 30, "spine": {}}]]
        n, off = 61, np.tile([0., 0., .1], (61, 1))
        joints, turned = SK.neutral_joints.numpy().astype(float), np.tile(np.eye(3), (77, 1, 1))
        tracks = dict(posed_joints=np.tile(joints, (n, 1, 1)), global_rot_mats=np.tile(turned, (n, 1, 1, 1)))
        planned = motion_lean.plan(dict(poses=sorted(rows, key=lambda row: row["frame"])), tracks, solver.offsets_of(SK), {"right-hand": off})
        self.assertEqual(planned["given"], [0, 60])
        self.assertLessEqual(set(planned["rows"]), {0, 60})

    def test_a_hand_that_is_only_on_its_way_there_is_not_short(self):
        poses = [{"frame": 0, "pelvis": {"position": [0, 1., 0]}}, {"frame": 40, "pelvis": {"position": [0, 1., 0]}}, {"frame": 50, "pelvis": {"position": [0, 1., 0]}, "rightHand": {"position": [-.2, 1.1, .85]}}]
        result, _, _ = self.author(frames=70, poses=poses)
        _, write = self.lean(result["keys"])
        self.assertEqual([row["frame"] for row in write], [50])
        after, _, _ = self.author(frames=70, poses=pasted(poses, write))
        self.assertTrue(after["keys"]["passed"], after["keys"]["warnings"])

    def test_a_pose_whose_degrees_come_on_top_gets_no_final_numbers(self):
        for more in ({"pose": {"preset": "crouch"}}, {"way": "auto"}, {"pose": {"source": "a", "frame": 0}}, {"pose": {"source": "a", "frame": 0, "degrees": "added"}}):
            self.assertFalse(motion_lean.plain({"frame": 0, **more}), more)
        for more in ({}, {"pose": {"source": "a", "frame": 0, "degrees": "written"}}):
            self.assertTrue(motion_lean.plain({"frame": 0, **more}), more)

    def test_two_hands_get_one_set_of_numbers(self):
        stand = {"position": [0, 1., 0]}
        poses = [{"frame": 0, "pelvis": stand}, {"frame": 30, "pelvis": stand, "rightHand": {"position": [-.2, 1.1, .85]}, "leftHand": {"position": [.2, 1.2, .8]}}]
        result, _, _ = self.author(frames=60, poses=poses)
        (_, right), (_, left) = self.lean(result["keys"]), self.lean(result["keys"], "left")
        self.assertTrue(right)
        self.assertEqual(right, left)
        after, _, _ = self.author(frames=60, poses=pasted(poses, right+left))
        self.assertTrue(after["keys"]["passed"], after["keys"]["warnings"])

    def test_a_hand_behind_the_body_is_not_pulled_away_by_the_other_one(self):
        stand = {"position": [0, 1., 0]}
        result, _, _ = self.author(frames=60, poses=[{"frame": 0, "pelvis": stand}, {"frame": 30, "pelvis": stand, "rightHand": {"position": [-.2, 1.1, .85]},
                                                                                     "leftHand": {"position": [.3, 1.2, -.62]}}])
        text, write = self.lean(result["keys"])
        if write:                                     # Then it must hold for both.
            after, _, _ = self.author(frames=60, poses=pasted([{"frame": 0, "pelvis": stand}, {"frame": 30, "pelvis": stand, "rightHand": {"position": [-.2, 1.1, .85]},
                                                                                               "leftHand": {"position": [.3, 1.2, -.62]}}], write))
            self.assertTrue(after["keys"]["passed"], after["keys"]["warnings"])

    def test_the_next_pose_stands_up_again(self):
        stand = {"position": [0, 1., 0]}
        poses = [{"frame": 0, "pelvis": stand}, {"frame": 30, "pelvis": stand, "rightHand": {"position": [-.2, 1.1, .85]}}, {"frame": 60, "pelvis": stand, "rightHand": {"relax": True}}]
        result, _, before = self.author(frames=90, poses=poses)
        text, write = self.lean(result["keys"])
        self.assertRegex(text, r"in the pose at 30, and .* 0 again at 60\. Or move")
        self.assertEqual([row["frame"] for row in write], [30, 60])
        after, _, tracks = self.author(frames=90, poses=pasted(poses, write))
        self.assertTrue(after["keys"]["passed"], after["keys"]["warnings"])
        np.testing.assert_allclose(self.trunk(tracks, 60), self.trunk(before, 60), atol=1.)
        # A pose that writes the angle itself keeps its own.
        poses[2]["spine"], poses[2]["pelvis"] = {"leanDegrees": 7}, {"position": [0, 1., 0], "pitchDegrees": 3}
        result, _, _ = self.author(frames=90, poses=poses)
        for row in self.lean(result["keys"])[1]:
            if row["frame"] == 60:
                self.assertNotIn("leanDegrees", row.get("spine", {}))
                self.assertNotIn("pitchDegrees", row.get("pelvis", {}))

    def test_many_poses_are_counted_not_listed(self):
        self.assertEqual(motion_lean.at_frames([4]), "in the pose at 4")
        self.assertEqual(motion_lean.at_frames([4, 8]), "in the poses at 4 and 8")
        self.assertEqual(motion_lean.at_frames(list(range(20, 902, 6))), "in 147 poses from 20 to 896 (reach.write lists them)")

    def test_a_hopeless_take_costs_no_time(self):
        n, off = 1200, np.tile([0., 2., 0.], (1200, 1))
        joints, turned = SK.neutral_joints.numpy().astype(float), np.tile(np.eye(3), (77, 1, 1))
        tracks = dict(posed_joints=np.tile(joints, (n, 1, 1)), global_rot_mats=np.tile(turned, (n, 1, 1, 1)))
        poses = [{"frame": f, "rightHand": {"position": [0, 3., 0]}} for f in range(0, n, 4)]
        with mock.patch.object(motion_lean, "least", wraps=motion_lean.least) as solved:
            self.assertFalse(motion_lean.plan(dict(poses=poses), tracks, solver.offsets_of(SK), {"right-hand": off})["rows"])
        self.assertEqual(solved.call_count, 1)

    def test_an_older_report_keeps_its_words(self):
        with mock.patch.object(motion_rules, "NOW", 62), motion_rules.by(62):
            _, (result, _, _) = self.reaching([-.2, 1.1, .85])
        text, write = self.lean(result["keys"])
        self.assertIn("Move the pelvis or the target.", text)
        self.assertNotIn("Lean", text)
        self.assertFalse(write)


class ShoulderTests(KeyTests):
    def test_the_model_is_where_the_solver_puts_the_shoulders(self):
        """All angles at once, both shoulders, any heading, upright and nearly lying on the front and the back."""
        rng = np.random.default_rng(5)
        for pitch, step in ((12, [-9, 25, 12, -20]), (78, [-6, -14, -15, 14]), (86, [-5, 20, 14, 18]), (-80, [6, 18, -12, 16])):
            start, came = np.array([pitch, 6., -5., 8.]), []
            yaw, roll = float(round(rng.uniform(-170, 170))), float(round(rng.uniform(-12, 12)))
            for angles in (start, start+step):
                pose = {"pelvis": {"position": [0, 1., 0], "yawDegrees": yaw, "rollDegrees": roll, "pitchDegrees": float(angles[0])},
                        "spine": dict(zip(("leanDegrees", "sideDegrees", "twistDegrees"), angles[1:].tolist()))}
                came.append(self.author(frames=7, poses=[{"frame": 0, **pose}, {"frame": 6, **pose}])[2])
            with self.subTest(pitch=pitch, yaw=yaw):
                at, now = motion_lean.shoulders(came[0], 3, ["left", "right"])
                np.testing.assert_allclose(now, start, atol=.2)
                tops = [np.stack([tracks["posed_joints"][3, solver.SIDES[side]["arm"][1]] for side in ("left", "right")])-tracks["posed_joints"][3, 0] for tracks in came]
                np.testing.assert_allclose(at(now)[0]-came[0]["posed_joints"][3, 0], tops[0], atol=1e-6)
                self.assertGreater(np.linalg.norm(tops[1]-tops[0], axis=1).min(), .03)
                np.testing.assert_allclose(at(now+step)[0]-came[0]["posed_joints"][3, 0], tops[1], atol=.006)

    def test_hips_over_a_knee_on_the_ground_do_not_tip(self):
        joints, turned = SK.neutral_joints.numpy().astype(float), np.tile(np.eye(3), (77, 1, 1))
        rest, tracks = solver.offsets_of(SK), dict(posed_joints=joints[None].copy(), global_rot_mats=turned[None])
        _, upper, _, hand = solver.SIDES["right"]["arm"]
        off = joints[upper]+[0., -.05, np.linalg.norm(joints[hand]-joints[upper])+.12]-joints[hand]
        floor = float(joints[solver.SIDES["left"]["leg"][1], 1]-.05)
        standing = motion_lean.least(tracks, rest, 0, {"right": off}, ground=floor-1.)[0]
        self.assertIsNotNone(standing[0])
        kneeling = motion_lean.least(tracks, rest, 0, {"right": off}, ground=floor)[0]
        self.assertIsNone(kneeling[0])
        self.assertGreater(kneeling[1], standing[1] or 0)

    def test_a_lean_has_its_limits(self):
        """Forward up to MOST in all, sideways and twisted up to ASIDE. Just below it answers, just beyond it does not, though the angles would allow it."""
        joints, turned = SK.neutral_joints.numpy().astype(float), np.tile(np.eye(3), (77, 1, 1))
        rest, tracks = solver.offsets_of(SK), dict(posed_joints=joints[None].copy(), global_rot_mats=turned[None])
        for side, out in (("left", 1.), ("right", -1.)):
            _, upper, _, hand = solver.SIDES[side]["arm"]

            def ask(way, more):
                return motion_lean.least(tracks, rest, 0, {side: joints[upper]+np.array(way)*(np.linalg.norm(joints[hand]-joints[upper])+more)-joints[hand]})
            for way, near, far, limits in (([0., 0., 1.], .2, .25, dict(MOST=999.)), ([out, 0., 0.], .08, .1, dict(ASIDE=999.))):
                with self.subTest(side=side, way=way):
                    self.assertIsNotNone(ask(way, near))
                    self.assertIsNone(ask(way, far))
                    with mock.patch.multiple(motion_lean, **limits):
                        self.assertIsNotNone(ask(way, far))


if __name__ == "__main__":
    unittest.main()
