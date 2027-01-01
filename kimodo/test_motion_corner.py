"""A thing in both hands that cuts a turn short is told with the key that leads it around (rules 64)."""
from copy import deepcopy
import json
import re
import unittest

import numpy as np

import motion_corner
import motion_keys
import motion_keys_solve as solver
import motion_rules
from motion_solids import turned
from test_motion_keys import KeyTests
from test_motion_two_hands import EXAMPLE

FAILS = motion_keys.motion_readback.FAILS


def turning(by, frames=101, first=30, last=70, walk=0.):
    """Hips that turn on the spot, and nothing else of a body."""
    yaw = np.interp(np.arange(frames), [first, last], [0., by])
    return dict(global_rot_mats=np.array([turned((0., y, 0.)) for y in yaw])[:, None], root_positions=np.stack([walk*np.arange(frames), np.full(frames, .95), 0.*yaw], axis=1))


def around(by, *middle, far=.45, both=True, first=30, last=70, walk=0.):
    """A box in front of the body before the turn and after it."""
    spot = lambda angle, f: [round(far*np.sin(np.radians(angle))+walk*f, 4), 1., round(far*np.cos(np.radians(angle)), 4)]  # noqa: E731
    keys = sorted([dict(frame=first, position=spot(0, first), degrees=0), *middle, dict(frame=last, position=spot(by, last), degrees=by)], key=lambda key: key["frame"])
    hands = {side: dict(space="box", position=[x, 0, 0]) for side, x in (("leftHand", .2), ("rightHand", -.2)[:2]) if both or side == "leftHand"}
    return dict(objects=[dict(name="box", origin=keys[0]["position"], keys=keys)], obstacles=[dict(name="crate", object="box", boxMin=[-.2, .9, .35], boxMax=[.2, 1.1, .55])],
                poses=[dict(frame=0), dict(frame=first, **hands), dict(frame=last, **hands), dict(frame=100)])


def cuts(args, by, rows=(), **more):
    return motion_corner.cuts(args, turning(by, **more), solver.tracks_of(args, 101, None), rows)


def way(args, by, **more):
    """The box as the body sees it: (metres from the hips, radians off its front, degrees between the front of the box and that of the body)."""
    tracks = turning(by, **more)
    turn, at = solver.tracks_of(args, 101, None)["box"]
    seen = motion_corner.Way(motion_corner.heading(tracks["global_rot_mats"]), tracks["root_positions"][:, [0, 2]], at)
    return seen.away, np.abs(seen.side), np.degrees(np.arccos(np.clip((turn[:, :, 2]*tracks["global_rot_mats"][:, 0, :, 2]).sum(axis=1), -1, 1)))


class Corner(unittest.TestCase):
    def test_the_keys_that_are_named_lead_around(self):
        for by in (180, -180, 150, 250, -250, 330):
            with self.subTest(by=by):
                row, = cuts(around(by), by)
                self.assertEqual((row["startFrame"], row["endFrame"], round(row["turnDegrees"])), (30, 70, by))
                args = around(by, *row["keys"])
                self.assertEqual(cuts(args, by), [])
                away, side, off = way(args, by)
                self.assertGreater(away[30:71].min(), .3)
                self.assertLess(side[30:71].max(), .6)
                self.assertLess(off.max(), 25)
        row, = cuts(around(180), 180)
        text, = motion_corner.said([row], FAILS)
        self.assertIn('Add {"frame": 50, "position": [0.45, 1.0, 0.0], "degrees": 90} to its keys.', text)
        self.assertTrue(text.endswith(FAILS), "It goes right through the middle of the trunk, measured or not.")

    def test_on_the_way_through_a_room(self):
        row, = cuts(around(180, walk=.01), 180, walk=.01)
        self.assertEqual(row["keys"][0]["position"], [.95, 1., 0.])

    def test_a_walk_that_ends_in_a_turn_needs_a_key_before_the_turn(self):
        tracks = turning(180, first=36, last=60)
        tracks["root_positions"][:, 2] = np.interp(np.arange(101), [0, 30], [0., 1.2])
        args = around(180, first=0, last=60)
        args["objects"][0]["keys"][1]["position"] = [0, 1, .75]
        row, = motion_corner.cuts(args, tracks, solver.tracks_of(args, 101, None))
        self.assertGreater(len(row["keys"]), 1)
        args["objects"][0]["keys"][1:1] = row["keys"]
        moving = solver.tracks_of(args, 101, None)
        self.assertEqual(motion_corner.cuts(args, tracks, moving), [])
        self.assertGreater(np.linalg.norm((moving["box"][1]-tracks["root_positions"])[:, [0, 2]], axis=1)[:61].min(), .33)

    def test_the_hips_of_who_walks_on_sway_and_the_box_does_not(self):
        """The keys for the walk after the turn had the sway of the gait in them: 176, 184, 176 degrees. A hand in the space of the box went into it there."""
        frames = np.arange(101)
        yaw = np.interp(frames, [10, 40], [0., 180.])+np.where(frames > 40, 5*np.sin((frames-40)*2*np.pi/24), 0.)
        hips = np.stack([0.*yaw, np.full(101, .95), -np.interp(frames, [40, 100], [0., 2.])], axis=1)
        tracks = dict(global_rot_mats=np.array([turned((0., y, 0.)) for y in yaw])[:, None], root_positions=hips)
        args = around(180, first=10, last=96)
        args["objects"][0]["keys"][1]["position"] = [0, 1, round(float(hips[96, 2])-.45, 3)]
        row, = motion_corner.cuts(args, tracks, solver.tracks_of(args, 101, None))
        later = [key for key in row["keys"] if key["frame"] > 38]
        self.assertTrue(later)
        self.assertEqual({key["degrees"] for key in later}, {180})

    def test_a_key_that_only_turns_it_is_no_place(self):
        args = around(180, dict(frame=50, degrees=90))
        row, = cuts(args, 180)
        self.assertEqual(row["keys"], [dict(frame=50, degrees=90, position=[.45, 1., 0.])])
        args["objects"][0]["keys"][1] = row["keys"][0]
        self.assertEqual(cuts(args, 180), [])

    def test_a_last_angle_that_is_a_full_turn_off(self):
        """Degrees are followed as they are written: from 160 to -120 the box would spin back through the hands."""
        args = around(240)
        args["objects"][0]["keys"] += [dict(frame=90, position=[0, 1, 1], degrees=-100)]
        args["objects"][0]["keys"][1]["degrees"] = -120
        row, = cuts(args, 240)
        self.assertEqual(row["last"], dict(frame=70, degrees=240, instead=-120, later=360))
        self.assertIn("Write degrees 240 instead of -120 at frame 70, and 360 more in every later key, or it spins back.", motion_corner.said([row], FAILS)[0])
        self.assertLess(way(around(240, *row["keys"]), 240)[2].max(), 25)
        for by in (179, 181, -181):
            args = around(by)
            args["objects"][0]["keys"][1]["degrees"] = 0
            row, = cuts(args, by)
            self.assertNotIn("last", row, "It keeps its angle in the room.")

    def test_an_axis_that_points_down_and_a_larger_body(self):
        args = around(-180)
        args["objects"][0]["axis"] = [0, -1, 0]
        for key in args["objects"][0]["keys"]:
            key["degrees"] *= -1
        row, = cuts(args, -180)
        self.assertEqual(row["keys"], [dict(frame=50, position=[-.45, 1., 0.], degrees=90)])
        args = dict(around(180), characterScale=1.6)
        for key in args["objects"][0]["keys"]:
            key["position"] = [1.6*v for v in key["position"]]
        self.assertEqual(cuts(args, 180)[0]["keys"], [dict(frame=50, position=[.72, 1.6, 0.], degrees=90)])

    def test_a_quarter_turn_needs_proof(self):
        """The straight way is short then, and stays well in front of a slim body. Only what was measured is told."""
        self.assertEqual(cuts(around(90), 90), [])
        hit = dict(part="torso", obstacle="crate", depthMetres=.05, startFrame=40, endFrame=60, peakFrame=52)
        # A hand in the box, and a body that is in it at a key already, have another cause. Their own advice stays.
        others = [dict(hit, part="left-hand"), dict(hit, startFrame=0, endFrame=101, peakFrame=0), dict(hit, startFrame=30), dict(hit, endFrame=71), dict(hit, obstacle="table"), dict(hit, startFrame=80, endFrame=90)]
        row, = cuts(around(100), 100, [hit, *others])
        self.assertEqual((row["rows"], row["frame"], len(row["keys"])), ([hit], 52, 1))
        self.assertTrue(motion_corner.said([row], FAILS)[0].endswith(FAILS))
        self.assertIn("0.05 m into the torso at frame 52", motion_corner.said([row], FAILS)[0])
        self.assertEqual(cuts(around(100), 100, others), [])
        arm = dict(hit, part="left-arm", depthMetres=.09)
        self.assertEqual(cuts(around(100), 100, [arm]), [], "A grip that is too narrow.")
        both, = cuts(around(100), 100, [arm, hit])
        self.assertEqual((both["part"], both["rows"]), ("torso", [arm, hit]))
        # The row says how deep it is. Without one the box goes through the middle of the body, and that is no small fault.
        from motion_between_request import faults
        self.assertEqual([size for _, size, _ in faults(dict(clearance=[hit], warnings=motion_corner.said([row], FAILS)))], [.05])
        self.assertEqual([size for _, size, _ in faults(dict(warnings=motion_corner.said(cuts(around(180), 180), FAILS)))], [9.])

    def test_over_the_head_and_around_the_waist(self):
        high = around(180)
        for key in high["objects"][0]["keys"]:
            key["position"][1] = 1.9
        self.assertEqual(cuts(high, 180), [])
        self.assertEqual(cuts(around(180, far=.05), 180), [], "A hoop.")

    def test_who_does_not_carry_it_around(self):
        self.assertEqual(cuts(around(180), 20), [], "The body hardly turns.")
        self.assertEqual(cuts(around(180, both=False), 180), [], "One hand is no carrying.")
        held = around(180)
        held["objects"][0]["held"] = [dict(joint="left-hand", startFrame=30, endFrame=70)]
        self.assertEqual(cuts(held, 180), [])
        gone = around(180)
        gone["poses"][2] = dict(frame=70, leftHand=dict(relax=True), rightHand=dict(relax=True))
        self.assertEqual(cuts(gone, 180), [])


class CornerOfATake(KeyTests):
    def test_the_example_without_its_middle_key(self):
        args = deepcopy(EXAMPLE)
        middle, = [key for key in args["objects"][0]["keys"] if key["frame"] == 80]
        args["objects"][0]["keys"].remove(middle)
        args.update(layers=dict(alive=0))
        result, data, _ = self.author(**args)
        keys = result["keys"]
        self.assertFalse(keys["passed"])
        told = [text for text in keys["warnings"] if text.startswith("'box' takes the short way from frame 58 to 102")]
        self.assertEqual(len(told), 1, keys["warnings"])
        self.assertTrue(told[0].endswith(FAILS))
        # It stands in place of the advice to move the pelvis.
        self.assertFalse([text for text in keys["warnings"] if "Move the pelvis path around it" in text])
        motion_keys.verify(data, args, result, new=True)
        # One key. A second one shortly before the last let the box rest there, and the body walked into it afterwards.
        added = json.loads(re.search(r"Add (\{.*?\}) to its keys", told[0])[1])
        args["objects"][0]["keys"] = sorted([*args["objects"][0]["keys"], added], key=lambda key: key["frame"])
        mended, _, _ = self.author(**args)
        self.assertTrue(mended["keys"]["passed"], mended["keys"]["warnings"])

    def test_the_example_with_no_key_between_the_lift_and_the_end(self):
        """Lift, turn around and walk on between two keys. The advice once had keys at 80 and 142 only, and the box set off a metre ahead of the body."""
        args = deepcopy(EXAMPLE)
        args["objects"][0]["keys"] = [key for key in args["objects"][0]["keys"] if not 36 < key["frame"] < 172]
        args.update(layers=dict(alive=0))
        result, _, _ = self.author(**args)
        told, = [text for text in result["keys"]["warnings"] if text.startswith("'box' takes the short way from frame 36 to 172")]
        added = [json.loads(found) for found in re.findall(r"\{[^{}]*\}", told.split(" to its keys.")[0])]
        args["objects"][0]["keys"] = sorted([*args["objects"][0]["keys"], *added], key=lambda key: key["frame"])
        mended, _, _ = self.author(**args)
        self.assertTrue(mended["keys"]["passed"], mended["keys"]["warnings"])

    def test_a_box_that_has_no_body(self):
        """Without obstacles nothing is measured. The middle of the box goes through the middle of the body all the same."""
        args = around(180)
        del args["obstacles"]
        turn = [dict(frame=f, pelvis=dict(position=[0, .95, 0], yawDegrees=y)) for f, y in ((0, 0), (30, 0), (70, 180), (100, 180))]
        args.update(frames=101, layers=dict(alive=0), poses=[dict(pose, **row) for pose, row in zip(args["poses"], turn)])
        result, _, _ = self.author(**args)
        self.assertTrue([text for text in result["keys"]["warnings"] if text.startswith("'box' takes the short way from frame 30 to 70")], result["keys"]["warnings"])
        self.assertFalse(result["keys"]["passed"])


if __name__ == "__main__":
    unittest.main()
