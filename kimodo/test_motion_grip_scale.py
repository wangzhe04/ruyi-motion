"""The solver stores origins in reference metres, while collision solids stay in scene metres."""
from copy import deepcopy
import json
import re

import numpy as np

import motion_keys
import motion_keys_solve as solver
import motion_mirror
import motion_rules
from motion_solids import Solid
from test_motion_keys import KeyTests, SK, older_legs


def ordinary(s, side="left", far=False, *, keyed=False):
    obj = dict(name="load", origin=[.26*s, 1.32*s, .23*s],
               held=[dict(joint="left-hand", startFrame=16, endFrame=32)])
    if keyed:
        obj["keys"] = [dict(frame=0, position=obj.pop("origin"))]
    args = dict(frames=32, characterScale=s, objects=[obj],
                obstacles=[dict(name="body", object="load", boxMin=[.18*s, 1.22*s, .17*s], boxMax=[.34*s, 1.35*s, .29*s])],
                poses=[dict(frame=0, support=["left-foot", "right-foot"]),
                       dict(frame=16, support=["left-foot", "right-foot"],
                            leftHand=dict(position=[.26*s, (1.05 if far else 1.215)*s, .23*s]))])
    return args if side == "left" else motion_mirror.request(args)


class RealUnits(KeyTests):
    def test_grip_proximity_in_world_metres(self):
        for s in (.85, 1., 1.25):
            for side in ("left", "right"):
                for far in (False, True):
                    args = ordinary(s, side, far, keyed=side == "right")
                    with self.subTest(size=s, side=side, far=far):
                        report, data, _ = self.author(**args)
                        keys = report["keys"]
                        carrier = solver.carried_by(solver.replay(data, SK), SK, s)
                        palm = carrier(side+"-hand")[1][16]
                        solid = Solid(args["obstacles"][0])
                        actual = solid.distance(palm[None])[0]
                        self.assertAlmostEqual(actual, (.17 if far else .005)*s, places=4)
                        row, = keys["held"]
                        self.assertEqual(row.get("palmOnSolid", False), actual < .06)
                        self.assertEqual("neither palm nor fingers touch it" in " ".join(keys["warnings"]), far)
                        self.assertEqual(motion_keys.verify(data, args, report, new=True)["passed"], not far)

    def test_a_thing_that_neither_palm_nor_fingers_touch_is_not_held(self):
        """A biscuit that hung 9 cm under the fist all the way passed, with a note that nobody reads after that."""
        at = lambda up, fingers: dict(position=[-.2, .8+up, .42], palm=[1, 0, 0], thumb=[0, 0, 1], fingers=fingers)  # noqa: E731
        for half, place in ((.012, [0, .02, 0]), (.05, [0, 0, 0])):
            up = .12+2*half
            args = dict(frames=70, layers=dict(alive=0), objects=[dict(name="biscuit", origin=[-.2, .8+half, .42], held=[dict(joint="right-hand", startFrame=36, endFrame=70)])],
                        obstacles=[dict(name="table", boxMin=[-.6, .76, .2], boxMax=[.3, .8, .7]),
                                   dict(name="body", object="biscuit", boxMin=[-.235, .8, .385], boxMax=[-.165, .8+2*half, .455])],
                        poses=[dict(frame=0, way="auto", rightHand=at(.4, "open")), dict(frame=20, way="auto", rightHand=at(up, "open")), dict(frame=34, way="auto", rightHand=at(up, "grip")),
                               dict(frame=42, way="auto", rightHand=at(up, "grip")), dict(frame=69, way="auto", rightHand=at(up+.25, "grip"))])
            with self.subTest(half=half):
                with motion_rules.by(63):
                    self.assertTrue(self.author(**deepcopy(args))[0]["keys"]["passed"])
                keys = self.author(**deepcopy(args))[0]["keys"]
                self.assertFalse(keys["passed"])
                told, = [text for text in keys["warnings"] if "neither palm nor fingers touch it" in text]
                self.assertTrue(told.endswith("The take fails for it."))
                self.assertGreater(keys["held"][0]["floatsMetres"], .05)
                # To the letter, and the lift by as much.
                row = json.loads(re.search(r"in that pose: (\{.*?\}), with", told)[1])
                self.assertEqual(row, dict(position=place, space="biscuit"))
                low = half+row["position"][1]
                for pose, height in zip(args["poses"][2:], (low, low, low+.25)):
                    pose["rightHand"]["position"][1] = .8+height
                mended = self.author(**deepcopy(args))[0]["keys"]
                self.assertTrue(mended["passed"], mended["warnings"])
                self.assertNotIn("floatsMetres", mended["held"][0])
                # A hook that is not drawn carries a bag.
                args["poses"][2:] = [dict(pose, rightHand=at(h, "grip")) for pose, h in zip(args["poses"][2:], (up, up, up+.25))]
                args["objects"][0]["held"][0]["hangs"] = True
                self.assertNotIn("floatsMetres", self.author(**deepcopy(args))[0]["keys"]["held"][0])

    def test_a_thing_that_rests_long_before_it_goes_slowly(self):
        """The hand lies on it for three seconds, opens, and then it rises by itself at 2.5 mm a frame, or turns where it is."""
        gaps, still = np.r_[np.zeros(100), np.full(60, .08)], np.tile(np.eye(3), (160, 1, 1))
        height, angle = np.r_[np.zeros(100), np.arange(60)*.0025], np.radians(np.r_[np.zeros(100), np.arange(60)*1.5])
        rises = np.stack([0*height, height, 0*height], axis=1)
        turns = np.stack([np.cos(angle), 0*angle, np.sin(angle), 0*angle, 1+0*angle, 0*angle, -np.sin(angle), 0*angle, np.cos(angle)], axis=1).reshape(-1, 3, 3)
        for name, at, turned, far in (("rises", rises, still, True), ("turns", 0*rises, turns, True), ("rests", 0*rises, still, False)):
            with self.subTest(name):
                self.assertEqual(solver.floats(gaps, at, turned) > solver.FLOATS, far)
                self.assertEqual(solver.floats(gaps*0, at, turned), 0.)

    def test_what_does_not_count_as_a_hand_on_it(self):
        """The empty middle of a ring, and fingers that come near only when they open again."""
        hand = lambda fingers: dict(position=[-.25, 1.12, .4], palm=[1, 0, 0], thumb=[0, 0, 1], fingers=fingers)  # noqa: E731
        poses = [dict(frame=0, rightHand=hand("grip")), dict(frame=55, rightHand=hand("grip")), dict(frame=59, rightHand=hand("open"))]
        held = [dict(joint="right-hand", startFrame=0, endFrame=60)]
        ring = dict(name="body", object="load", shape="ring", center=[-.25, 1.12, .4], axis=[1, 0, 0], radius=.2, thickness=.02)
        walls = [dict(name=f"wall{k}", object="load", boxMin=low, boxMax=high) for k, (low, high) in enumerate((([-.45, 1., .2], [-.43, 1.3, .6]), ([-.07, 1., .2], [-.05, 1.3, .6]), ([-.43, 1., .2], [-.07, 1.3, .22]), (
            [-.43, 1., .58], [-.07, 1.3, .6]), ([-.45, .98, .2], [-.05, 1., .6])))]
        low = dict(name="body", object="load", boxMin=[-.26, .99, .39], boxMax=[-.24, 1.035, .41])
        for name, origin, solids in (("ring", [-.25, 1.12, .4], [ring]), ("carton", [-.25, 1.15, .4], walls), ("opens", [-.25, 1.008, .4], [low])):
            args = dict(frames=60, layers=dict(alive=0), objects=[dict(name="load", origin=origin, held=held)], obstacles=solids, poses=poses)
            with self.subTest(name):
                keys = self.author(**deepcopy(args))[0]["keys"]
                self.assertFalse(keys["passed"])
                self.assertGreater(keys["held"][0]["floatsMetres"], .05)
                with motion_rules.by(63):
                    self.assertTrue(self.author(**deepcopy(args))[0]["keys"]["passed"])
        # The origin of an empty carton may lie a little above its rim. And a hand that was near before it took anything lifts nothing.
        flat = [dict(wall, boxMax=[wall["boxMax"][0], min(wall["boxMax"][1], 1.13), wall["boxMax"][2]]) for wall in walls]
        args = dict(frames=60, layers=dict(alive=0), objects=[dict(name="load", origin=[-.25, 1.15, .4], held=held)], obstacles=flat, poses=poses[:1])
        self.assertFalse(self.author(**deepcopy(args))[0]["keys"]["passed"])
        up = lambda y, fingers: dict(hand(fingers), position=[-.25, 1.12+y, .4])  # noqa: E731
        args = dict(frames=60, layers=dict(alive=0), objects=[dict(name="load", origin=[-.25, 1., .4], held=held)], obstacles=[dict(name="body", object="load", boxMin=[-.275, .988, .375], boxMax=[-.225, 1.012, .425])],
                    poses=[dict(frame=f, rightHand=up(y, fingers)) for f, y, fingers in ((0, 0, "open"), (30, 0, "open"), (36, .02, "grip"), (59, .18, "grip"))])
        self.assertFalse(self.author(**deepcopy(args))[0]["keys"]["passed"])
        # Near for one quick moment and then far away for a long slow one: it hangs in the air for two seconds.
        args.update(frames=90, poses=[dict(frame=f, rightHand=up(y, fingers)) for f, y, fingers in ((0, 0, "open"), (12, .1, "open"), (18, .1, "grip"), (89, .19, "grip"))])
        args["objects"] = [dict(args["objects"][0], origin=[-.25, 1.023, .4], held=[dict(held[0], endFrame=90)])]
        args["obstacles"] = [dict(name="body", object="load", boxMin=[-.275, 1.011, .375], boxMax=[-.225, 1.035, .425])]
        self.assertFalse(self.author(**deepcopy(args))[0]["keys"]["passed"])
        # A small person has a small carton, and a rim on a pail takes its handle from nobody.
        small = lambda v: [round(x*.5, 4) for x in v]  # noqa: E731
        args = dict(frames=60, characterScale=.5, layers=dict(alive=0), objects=[dict(name="load", origin=small([-.25, 1.15, .4]), held=held)], obstacles=[dict(wall, boxMin=small(wall["boxMin"]), boxMax=small(wall["boxMax"])) for wall in walls],
                    poses=[dict(pose, rightHand=dict(pose["rightHand"], position=small([-.25, 1.12, .4]))) for pose in poses[:1]])
        self.assertFalse(self.author(**deepcopy(args))[0]["keys"]["passed"])
        pail = [{"name": "pail", "object": "load", "shape": "cylinder", "from": [-.25, .75, .4], "to": [-.25, .99, .4], "radius": .2}, dict(ring, name="rim", center=[-.25, .99, .4], axis=[0, 1, 0], thickness=.024)]
        args = dict(frames=60, layers=dict(alive=0), objects=[dict(name="load", origin=[-.25, 1.12, .4], held=held)], obstacles=pail, poses=poses[:1])
        self.assertTrue(self.author(**deepcopy(args))[0]["keys"]["passed"])
        # Who does what the note says has the hand on the wall of the carton, and not in the middle of it again.
        args = dict(frames=60, layers=dict(alive=0), objects=[dict(name="load", origin=[-.25, 1.15, .4], held=held)], obstacles=walls, poses=deepcopy(poses[:1]))
        told = self.author(**deepcopy(args))[0]["keys"]["warnings"][0]
        place = json.loads(re.search(r"in that pose: (\{.*?\}), with", told)[1])["position"]
        args["poses"][0]["rightHand"]["position"] = (np.array(place)+[-.25, 1.15, .4]).tolist()
        self.assertNotIn("floatsMetres", self.author(**deepcopy(args))[0]["keys"]["held"][0])
        args = dict(frames=60, layers=dict(alive=0), objects=[dict(name="load", origin=[-.25, 1.008, .4], held=held)], obstacles=[low], poses=poses)
        # A handle that nobody drew lies outside of the head of a hammer, and the handle of a mug is a small ring.
        args["objects"][0]["origin"] = [-.25, 1.12, .4]
        self.assertTrue(self.author(**deepcopy(args))[0]["keys"]["passed"])
        args.update(obstacles=[dict(ring, radius=.03, thickness=.01), {"name": "cup", "object": "load", "shape": "cylinder", "from": [-.25, 1.07, .47], "to": [-.25, 1.17, .47], "radius": .04}])
        self.assertTrue(self.author(**deepcopy(args))[0]["keys"]["passed"])

    def test_the_place_for_the_hand_knows_what_comes_on_top_and_what_lies_under(self):
        """Who did what the note said had the fingers in the table: a grip offset moved the hand on, and a rod with points was no thin thing."""
        at = lambda up, fingers: dict(position=[-.2, .8+up, .42], palm=[1, 0, 0], thumb=[0, 0, 1], fingers=fingers)  # noqa: E731
        biscuit, rod = dict(boxMin=[-.235, .8, .385], boxMax=[-.165, .824, .455]), dict(boxMin=[-.206, .8, .36], boxMax=[-.194, .812, .6])
        for solid, half, hold, more, place in ((biscuit, .012, dict(gripOffsetMetres=[0, -.01, 0]), {}, [0, .03, 0]), (rod, .006, {}, dict(points=[0, 0, .18]), [0, .03, 0])):
            args = dict(frames=70, layers=dict(alive=0), objects=[dict(name="load", origin=[-.2, .8+half, .42], held=[dict(joint="right-hand", startFrame=36, endFrame=70, **hold)], **more)],
                        obstacles=[dict(name="table", boxMin=[-.6, .76, .2], boxMax=[.3, .8, .7]), dict(solid, name="body", object="load")],
                        poses=[dict(frame=0, way="auto", rightHand=at(.4, "open")), dict(frame=20, way="auto", rightHand=at(.16, "open")), dict(frame=36, way="auto", rightHand=at(.16, "grip")),
                               dict(frame=42, way="auto", rightHand=at(.16, "grip")), dict(frame=69, way="auto", rightHand=at(.41, "grip"))])
            with self.subTest(**more, **hold):
                told = next(text for text in self.author(**deepcopy(args))[0]["keys"]["warnings"] if "neither palm nor fingers touch it" in text)
                row = json.loads(re.search(r"in that pose: (\{.*?\}), with", told)[1])
                np.testing.assert_allclose(row["position"], place, atol=1e-9)
                for pose, height in zip(args["poses"][2:], (0., 0., .25)):
                    pose["rightHand"]["position"][1] = .8+half+place[1]+height
                mended = self.author(**deepcopy(args))[0]["keys"]
                self.assertTrue(mended["passed"], mended["warnings"])

    def test_a_thing_that_floats_is_told_whatever_else_is_wrong(self):
        """Ten sentences about a hand out of reach left no room for the one that says why the take fails."""
        far = lambda f: dict(position=[-.25, 1.12, 1.6] if f % 4 == 2 else [-.25, 1.12, .4], palm=[1, 0, 0], fingers="grip")  # noqa: E731
        args = dict(frames=60, layers=dict(alive=0), objects=[dict(name="load", origin=[.6, 1., .4], held=[dict(joint="right-hand", startFrame=f, endFrame=f+8) for f in range(0, 48, 8)])],
                    obstacles=[dict(name="body", object="load", boxMin=[.55, .95, .35], boxMax=[.65, 1.05, .45])], poses=[dict(frame=f, rightHand=far(f)) for f in range(0, 60, 2)])
        keys = self.author(**args)[0]["keys"]
        told = [text for text in keys["warnings"] if "neither palm nor fingers touch it" in text]
        self.assertEqual(len(told), 1)
        self.assertIn("at frame 0 (and at 8, 16, 24, 32, 40), but", told[0])

    @older_legs()
    def test_legacy_receipt_replays_with_its_own_rule(self):
        args = ordinary(1.25)
        with motion_rules.by(46):
            old, plain, _ = self.author(**deepcopy(args))
        new, fixed, _ = self.author(**deepcopy(args))
        self.assertNotIn("palmOnSolid", old["keys"]["held"][0])
        self.assertTrue(new["keys"]["held"][0]["palmOnSolid"])
        for key in ("local_rot_mats", "root_positions"):
            np.testing.assert_array_equal(plain[key], fixed[key])
        self.assertTrue(motion_keys.verify(plain, args, old)["passed"])
        tampered = deepcopy(new)
        del tampered["keys"]["held"][0]["palmOnSolid"]
        with self.assertRaises(ValueError):
            motion_keys.verify(fixed, args, tampered)
