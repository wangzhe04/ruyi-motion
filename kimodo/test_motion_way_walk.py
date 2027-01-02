"""Automatic approaches and the hand that actually moves a prop."""
from copy import deepcopy

import numpy as np

import motion_keys
import motion_keys_solve as solver
import motion_rules
from test_motion_keys import KeyTests, SK


def reach(point, frame=130, **more):
    return dict(poses=[dict(frame=0, way="auto", rightHand=dict(relax=True)),
                       dict(frame=frame, rightHand=dict(position=point)),
                       dict(frame=frame+24, rightHand=dict(relax=True))], **more)


def table():
    return dict(name="desk", boxMin=[-2, .7, .45], boxMax=[1, .76, 1.2])


def across(frame):
    args = reach([-1.55, .86, .55], frame, obstacles=[table()])
    args["poses"][1:1] = [dict(frame=45, rightHand=dict(position=[.45, .86, .55])),
                          dict(frame=65, rightHand=dict(relax=True))]
    return args


class Approach(KeyTests):
    def test_follow_the_path_before_facing_the_cup(self):
        cabinet = dict(name="cabinet", boxMin=[-.8, 0, 1.15], boxMax=[.8, 1, 1.65])
        desk = dict(name="table", boxMin=[-.6, .71, 3.1], boxMax=[.6, .75, 3.7])
        args = reach([-.1, .82, 3.2], 170, obstacles=[cabinet, desk])
        args["poses"][0]["leftHand"] = dict(relax=True)
        args["poses"][1]["rightHand"]["fingers"] = "grip"
        result, data, _ = self.author(**args)
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        motion_keys.verify(data, args, result)

    def test_around_the_short_end(self):
        shelf = dict(name="shelf", boxMin=[-.65, 0, 1.1], boxMax=[1.2, 1, 1.65])
        args = reach([-.12, .86, 3.2], 165, obstacles=[shelf])
        with motion_rules.by(63):
            self.assertEqual(motion_keys.chosen(args)[1][0]["way"], "none")
        filled, rows = motion_keys.chosen(args)
        self.assertTrue(rows[0]["done"], rows)
        corners = [p["pelvis"]["position"] for p in filled["poses"] if p.get("move")]
        self.assertLessEqual(min(x for x, _, z in corners), -.89)
        self.assertGreaterEqual(len(corners), 3)
        result, _, tracks = self.author(**args, draft=True)
        path = tracks["root_positions"][:, [0, 2]]
        gap = np.maximum(0, np.maximum([-.65, 1.1]-path, path-[1.2, 1.65]))
        self.assertGreaterEqual(np.linalg.norm(gap, axis=1).min(), .24)

    def test_along_table(self):
        args = across(160)
        filled, rows = motion_keys.chosen(args)
        self.assertTrue(rows[1]["done"], rows)
        self.assertTrue(any(p.get("move") == "walk" and p["frame"] >= 65 for p in filled["poses"]))
        self.assertLess(next(p for p in filled["poses"] if p["frame"] == 160)["pelvis"]["position"][0], -1.)

    def test_late_second_reach(self):
        filled, rows = motion_keys.chosen(across(75))
        self.assertFalse(rows[1]["done"])
        self.assertGreater(rows[1]["needsSeconds"], 10/30)
        self.assertIn("frame", rows[1]["why"])
        self.assertFalse(any(p.get("move") for p in filled["poses"] if p["frame"] >= 65))

    def test_two_targets_without_a_relax_pose(self):
        args = across(160)
        args["poses"].pop(2)
        filled, rows = motion_keys.chosen(args)
        self.assertTrue(all(row["done"] for row in rows))
        self.assertTrue(any(p.get("move") == "walk" and p["frame"] >= 45 for p in filled["poses"]))

    def test_side(self):
        args = reach([-.75, .9, .05], 50)
        filled, rows = motion_keys.chosen(args)
        self.assertLess(rows[0].get("turnDegrees", 0), -40)
        self.assertIn(filled["poses"][0].get("move"), ("walk", "turn"))
        _, _, tracks = self.author(**args, draft=True)
        direction = np.array([-.75, .05])-tracks["root_positions"][50, [0, 2]]
        forward = tracks["global_rot_mats"][50, 0, [0, 2], 2]
        self.assertGreater(direction @ forward, .70*np.linalg.norm(direction))

    def test_leave_written_body_and_short_turn_alone(self):
        for change in (dict(pelvis=dict(yawDegrees=0)), dict(leftFoot=dict(position=[.1, 0, 0])),
                       dict(pelvis=dict(position=[0, .61, 0]), support=["pelvis"]), dict(frame=6)):
            args = reach([-.75, .9, .05], 50)
            args["poses"][1].update(change)
            filled, _ = motion_keys.chosen(args)
            self.assertFalse(any(p.get("move") == "turn" or p.get("pelvis", {}).get("yawDegrees") for p in filled["poses"]))
        args = across(160)
        args["poses"][2].update(move="walk", steps=3, pelvis=dict(position=[0, 1, 0]))
        args["poses"][3]["pelvis"] = dict(position=[-1.3, 1, 0])
        self.assertEqual(next(p for p in motion_keys.chosen(args)[0]["poses"] if p["frame"] == 65)["steps"], 3)

    def test_hands_still_busy(self):
        bag = dict(name="satchel", origin=[.2, .62, 0], held=[dict(joint="left-hand", startFrame=0, endFrame=70)])
        args = reach([-.18, .22, .5], 45, objects=[bag])
        args["poses"][1]["leftHand"] = dict(position=[.18, .22, .5])
        original = deepcopy(args)
        _, rows = motion_keys.chosen(args)
        self.assertIn("At frame 45 the left hand still holds 'satchel'. Put it down first or carry it with the other hand.", rows[0]["why"])
        self.assertEqual(args, original)
        bag["held"][0]["endFrame"] = 45
        self.assertNotIn("still holds", str(motion_keys.chosen(args)[1]))
        bag["held"][0].update(startFrame=45, endFrame=70)
        args["poses"].insert(2, dict(args["poses"][1], frame=55))
        self.assertNotIn("still holds", str(motion_keys.chosen(args)[1]))

    def test_approach_distance_to_wrist(self):
        for y, low, high in ((.86, .4, .55), (.65, .45, .6), (.12, .45, .6)):
            with self.subTest(height=y):
                _, _, tracks = self.author(**reach([-.15, y, 3.5], 145), draft=True)
                xyz = tracks["posed_joints"][145]
                delta = xyz[solver.SIDES["right"]["arm"][3]]-xyz[[69, 74]].mean(0)
                self.assertTrue(low <= np.linalg.norm(delta[[0, 2]]) <= high, delta)


def drawer(first=15):
    return dict(poses=[dict(frame=0, rightHand=dict(relax=True)),
                       dict(frame=first, rightHand=dict(position=[0, 0, 0], space="drawer")),
                       dict(frame=40, rightHand=dict(position=[0, 0, 0], space="drawer"))],
                objects=[dict(name="drawer", mechanism=dict(kind="slider"), origin=[-.2, 1., .55],
                              keys=[dict(frame=10, position=[-.2, 1., .55]), dict(frame=40, position=[-.2, 1., .32])])],
                contacts=[dict(object="drawer", joint="right-hand", startFrame=first, endFrame=41)])


class TakenBehindSomething(KeyTests):
    def test_who_walks_round_a_crate_can_lift_what_he_takes(self):
        """The walk was planned for a hand that stays where it arrives. With a lift after it the answer was that no way brings the hand there, 1.27 m short."""
        at, up = [-.15, .82, 2.42], [-.15, 1.05, 2.35]
        table, crate = dict(name="table", boxMin=[-.6, 0, 2.3], boxMax=[.6, .75, 2.9]), dict(name="crate", boxMin=[-.3, 0, .9], boxMax=[.3, .5, 1.4])
        grip = lambda place: dict(rightHand=dict(position=place, fingers="grip"))      # noqa: E731
        for held in (True, False):
            args = dict(obstacles=[table, crate], poses=[dict(frame=0, way="auto"), dict(frame=170, **grip(at)), dict(frame=180, **grip(at)), dict(frame=210, **grip(up)), dict(frame=240, **grip(up))],
                        **(dict(objects=[dict(name="cup", origin=at, points=[0, .05, 0], held=[dict(joint="right-hand", startFrame=175, endFrame=241)])]) if held else {}))
            with self.subTest(held=held):
                result, _, tracks = self.author(**motion_keys.prepared(args))
                keys = result["keys"]
                self.assertTrue(keys["ways"][0]["done"], keys["ways"][0])
                self.assertTrue(keys["passed"], keys["warnings"])
                self.assertNotIn("Put it down first", keys["ways"][0]["why"], "He lifts what he holds")
                self.assertNotIn("Both arms hang still", str(keys["warnings"]), "The engine drew them in itself")
                self.assertLess(max(row["errorMetres"] for row in keys["targets"] if row["joint"] == "right-hand"), .02)
                hips = tracks["root_positions"]
                beside = np.abs(hips[:, 0])[(hips[:, 2] > .9) & (hips[:, 2] < 1.4)]
                self.assertGreater(beside.min(), .4, "He goes round the crate and not through it")


class Arrival(KeyTests):
    def test_threshold_and_stationary_gaps(self):
        from motion_hand_arrival import missing
        path = np.array([[0, 0, 0], [0, 0, .02], [0, 0, .03], [0, 0, .04]])
        for gap in ([.1, .1, .1, 0], [.1, .1, 0, .1]):
            self.assertIsNone(missing("box", "left-hand", 0, path, np.array(gap), "delay"))
        self.assertEqual(missing("box", "left-hand", 0, path, np.ones(4), "delay")["frame"], 3)

    def test_anchored_door_measures_handle_and_preserves_rest_keys(self):
        from motion_hand_arrival import part
        args = drawer()
        obj = args["objects"][0]
        obj.update(mechanism=dict(kind="hinge"), keys=[dict(frame=f, degrees=d) for f, d in ((0, 0), (10, 0), (38, 45), (40, 45))])
        for p in args["poses"][1:]:
            p["rightHand"]["position"] = [.5, 0, 0]
        filled, _ = motion_keys.chosen(args)
        keys = filled["objects"][0]["keys"]
        self.assertEqual([k["frame"] for k in keys], [0, 10, 15, 38, 40])
        moving = solver.tracks_of(filled, 41)["drawer"]
        self.assertEqual(len(list(part(filled, obj, moving, dict(rightHand=np.zeros((41, 3)))))), 1)

    def test_unassigned_mechanism_only_warns(self):
        args = drawer()
        args.pop("contacts")
        args["poses"] = [dict(frame=0), dict(frame=40)]
        result, _, _ = self.author(**args)
        keys = result["keys"]
        self.assertTrue(keys["passed"], keys["warnings"])
        self.assertIn("No hand is assigned", str(keys["warnings"]))

    def test_wait_preserves_written_times_and_replays(self):
        args = drawer(18)
        old = deepcopy(args)
        filled, _ = motion_keys.chosen(args)
        at = solver.tracks_of(filled, 41)["drawer"][1]
        np.testing.assert_allclose(at[18], at[10])
        np.testing.assert_allclose(at[40], [-.2, 1., .32])
        self.assertEqual(old, args)
        result, data, _ = self.author(**args)
        self.assertIn("'drawer' waits from frame 10 to frame 18 for the right hand.", result["keys"]["warnings"])
        motion_keys.verify(data, args, result)

    def test_do_not_retime_dependencies(self):
        for first, extra in ((19, {}), (16, dict(tempo=100)), (15, dict(surfaceChecks=[dict(object="drawer")]))):
            args = dict(drawer(first), **extra)
            self.assertEqual(motion_keys.chosen(args)[0]["objects"], args["objects"])
        with motion_rules.by(63):
            self.assertEqual(motion_keys.chosen(drawer())[0]["objects"], drawer()["objects"])

    def test_a_drawer_does_not_leave_its_contents_behind(self):
        args = drawer(18)
        args["objects"].append(dict(name="socks", origin=[-.2, .95, .6], keys=[dict(frame=10, position=[-.2, .95, .6]), dict(frame=40, position=[-.2, .95, .37])]))
        self.assertEqual(motion_keys.chosen(args)[0]["objects"], args["objects"])
        # Something that moves at another time is no part of it.
        args["objects"][1]["keys"] = [dict(frame=40, position=[-.2, .95, .6]), dict(frame=41, position=[-.2, .9, .6])]
        self.assertIn("waits", motion_keys.chosen(args)[0])

    def test_motion_before_arrival_fails_unless_powered(self):
        args = drawer(29)
        for powered in (False, True):
            args["objects"][0]["mechanism"]["powered"] = powered
            result, data, _ = self.author(**args)
            keys = result["keys"]
            if powered:
                self.assertNotIn("unattended", keys)
            else:
                self.assertFalse(keys["passed"])
                row = keys["unattended"][0]
                self.assertEqual(row["object"], "drawer")
                self.assertGreater(row["movedMetres"], .03)
                self.assertGreater(row["gapMetres"], .03)
                self.assertIn("frame", row["why"])
                motion_keys.verify(data, args, result)

    def found(self, **args):
        """What the check says about a take, without the rest of it."""
        from motion_hand_arrival import check
        args = motion_keys.prepared(args)
        _, data, tracks = self.author(**args, draft=True)
        keys = dict(reviewFrames=[])
        palms = {side+"Hand": tracks["posed_joints"][:, spec["arm"][3]]+tracks["global_rot_mats"][:, spec["arm"][3]] @ spec["palm"] for side, spec in solver.SIDES.items()}
        check(keys, args, tracks, SK, palms)
        return keys.get("unattended", [])

    def test_a_ball_on_the_palm_is_held(self):
        """Its origin is its middle, one radius above the skin."""
        up = lambda f, y: dict(frame=f, rightHand=dict(position=[-.17, y, .36], palm="up", fingers="open"))  # noqa: E731
        ball = dict(name="ball", origin=[-.17, 1.1, .36], held=[dict(joint="right-hand", startFrame=0, endFrame=25)], flights=[dict(startFrame=25, radiusMetres=.04)])
        poses = [up(0, 1.06), up(24, 1.3), dict(frame=60, rightHand=dict(relax=True))]
        self.assertEqual(self.found(poses=poses, objects=[ball]), [])

    def test_a_cup_on_a_tray_goes_with_the_hand_under_the_tray(self):
        under = lambda f, y: dict(frame=f, leftHand=dict(position=[.2, y, .4], palm="up"))  # noqa: E731
        hold = [dict(joint="left-hand", startFrame=0, endFrame=41)]
        cup = dict(name="body", object="cup", boxMin=[.27, 1.04, .47], boxMax=[.33, 1.13, .53])
        args = dict(poses=[under(0, 1.), under(40, 1.3)], objects=[dict(name="tray", origin=[.2, 1.02, .4], held=hold), dict(name="cup", origin=[.3, 1.09, .5], held=hold)],
                    obstacles=[dict(name="plate", object="tray", boxMin=[0, 1.01, .2], boxMax=[.4, 1.04, .6]), cup])
        self.assertEqual(self.found(**args), [])
        # Beside the tray nothing carries it.
        cup.update(boxMin=[.57, 1.04, .47], boxMax=[.63, 1.13, .53])
        args["objects"][1]["origin"] = [.6, 1.09, .5]
        self.assertEqual([row["object"] for row in self.found(**args)], ["cup"])

    def test_the_size_of_a_thing_that_nobody_wrote_fails_nothing(self):
        sides = lambda f, y: dict(frame=f, leftHand=dict(position=[.2, y, .42], palm=[-1, 0, 0]), rightHand=dict(position=[-.2, y, .42], palm=[1, 0, 0]))  # noqa: E731
        args = dict(poses=[sides(0, .95), sides(40, 1.15)], objects=[dict(name="crate", origin=[0, .95, .42], held=[dict(joint="right-hand", startFrame=0, endFrame=41)])])
        result, _, _ = self.author(**args)
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        row, = result["keys"]["unattended"]
        self.assertIn("size", row["fix"])

    def test_a_hand_slides_along_the_leaf_it_pushes(self):
        from motion_hand_arrival import part
        door = dict(name="door", mechanism=dict(kind="hinge"), origin=[0, 0, 0], keys=[dict(frame=0, degrees=0), dict(frame=40, degrees=30)])
        args = dict(poses=[dict(frame=0, rightHand=dict(position=[.3, 1, 0], space="door")), dict(frame=40, rightHand=dict(position=[.7, 1, 0], space="door"))], objects=[door])
        turned, at = moving = solver.tracks_of(args, 41)["door"]
        palm = at+np.einsum("nij,nj->ni", turned, np.linspace([.3, 1, 0], [.7, 1, 0], 41))
        self.assertEqual(list(part(args, door, moving, dict(leftHand=palm+1., rightHand=palm))), [])
        self.assertEqual(len(list(part(args, door, moving, dict(leftHand=palm+1., rightHand=palm+[0, .1, 0])))), 1)

    def test_change_of_hands(self):
        args = dict(poses=[dict(frame=0, leftHand=[.3, 1, .35], rightHand=[-.3, 1, .35]),
                           dict(frame=35, leftHand=[.3, 1, .35], rightHand=[-.3, 1, .35])],
                    objects=[dict(name="parcel", origin=[.3, 1, .35],
                                  held=[dict(joint="left-hand", startFrame=0, endFrame=18, hangs=True),
                                        dict(joint="right-hand", startFrame=18, endFrame=36, hangs=True, snap=True)])])
        result, _, _ = self.author(**args)
        self.assertFalse(result["keys"]["passed"])
        self.assertEqual(result["keys"]["unattended"][0]["frame"], 18)
