"""The solver stores origins in reference metres, while collision solids stay in scene metres."""
from copy import deepcopy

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
                        self.assertTrue(motion_keys.verify(data, args, report, new=True)["passed"])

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
