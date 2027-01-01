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
from test_motion_keys import KeyTests, SK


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
                        self.assertEqual("floats beside" in " ".join(keys["warnings"]), far)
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
