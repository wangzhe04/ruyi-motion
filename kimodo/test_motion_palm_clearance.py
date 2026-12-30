"""Select an elbow path from the geometry of a real box carried on the palm."""
from copy import deepcopy
import unittest

import numpy as np

import motion_around
import motion_fit
import motion_fixes
import motion_mirror
import motion_rules
import motion_skin
from test_motion_palm_pose import retimed, tray


def lowering():
    """Two feasible wrist rotations can put the elbow on opposite sides of the load."""
    a = tray()
    fingers = dict(shape="open", thumb=-.3, spread=.15,
                   **{k:[-.3, .025, .01] for k in ("index", "middle", "ring", "pinky")})
    obj = a["objects"][0]
    obj["held"][0]["palmPose"].update(
        pitchDegrees=20., rollDegrees=2., heading=[dict(frame=f, degrees=d)
                   for f, d in ((24, 0.), (34, 0.), (42, 7.), (52, 29.), (66, 63.))])
    pos = [(12, .39, 1.28, .115), (24, .315, 1.91, .128), (30, .315, 1.91, .128),
           (42, .305, 1.55, .182), (50, .314, 1.405, .189), (58, .246, 1.285, .197), (71, .169, 1.214, .201)]
    first = a["poses"][0]
    a["poses"] = [first]
    for f, x, y, z in pos:
        a["poses"].append(dict(deepcopy(first), frame=f, leftHand=dict(position=[x,y,z], fingers=deepcopy(fingers)),
                               shoulders=dict(left=dict(raiseDegrees=0., forwardDegrees=5.)), spine=dict(twistDegrees=0.)))
    obj["origin"] = [.30354, 2.027074, .15365]
    a["obstacles"][0].update(boxMin=[.16354, 1.917074, .07365], boxMax=[.44354, 2.137074, .23365])
    return a


def replay(args, rule):
    from compose import skeleton
    with motion_rules.by(rule):
        requested = deepcopy(args)
        sk = skeleton(77)
        trial = motion_fixes.evidence(requested, None, args["frames"], sk, {}, False)
        data = trial[3]
        return motion_around.of_request(trial[0], data, sk)


def gaps(stage):
    hand, first = next((h["joint"], h["startFrame"]) for o in stage.objects for h in o["held"])
    solid = next(s for s in stage.placed if s.name == "solid")
    def minimum(part):
        skin = motion_skin.all_of(part, stage.turned, stage.xyz, stage.size)
        return solid.distance(stage.placed.local(solid, skin)[first:]).min()
    return minimum(hand.replace("-hand", "-arm")), minimum(hand)


class PalmClearance(unittest.TestCase):
    def test_keeps_the_carry_and_other_limbs(self):
        a = lowering()
        old, fixed = replay(a, 44), replay(a, 47)
        self.assertLess(gaps(old)[0], -.02)
        arm, hand = gaps(fixed)
        self.assertGreater(arm, .015)
        self.assertGreater(hand, 0.)
        self.assertLess(hand, .005)
        before, after = old.moving["tray"], fixed.moving["tray"]
        np.testing.assert_allclose(before[0], after[0], atol=1.e-6)
        # The elbow plane changes. The replayed origin must stay within 0.05 mm.
        self.assertLess(np.linalg.norm(before[1]-after[1], axis=1).max(), .00005)
        np.testing.assert_array_equal(old.root, fixed.root)
        untouched = np.ones(77, bool)
        untouched[12:15] = False
        np.testing.assert_array_equal(old.local[:, untouched], fixed.local[:, untouched])

    def test_other_side_origin_and_time(self):
        a = lowering()
        for request in (motion_mirror.request(a), motion_fit.moved(a, [1.23, .2, -.57], -50.),
                        retimed(a, 1.5)[0]):
            arm, hand = gaps(replay(request, 47))
            self.assertGreater(arm, .01)
            self.assertGreater(hand, 0.)
            self.assertLess(hand, .005)

    def test_scaled_load_far_from_world_origin(self):
        for size in (.85, 1.25):
            a = lowering()
            a["characterScale"] = size
            for row in a["poses"]:
                for name in ("pelvis", "leftHand", "leftFoot", "rightFoot"):
                    if "position" in row[name]:
                        row[name]["position"] = (np.array(row[name]["position"])*size).tolist()
            for key in ("boxMin", "boxMax"):
                box = a["obstacles"][0]
                box[key] = (np.array(box[key])*size).tolist()
            obj = a["objects"][0]
            obj["origin"] = (np.array(obj["origin"])*size).tolist()
            moved = motion_fit.moved(a, [2.8, .6, -4.], 38.)
            self.assertLess(gaps(replay(moved, 44))[0], -.02)
            arm, hand = gaps(replay(moved, 47))
            self.assertGreater(arm, .01)
            self.assertGreater(hand, 0.)
            self.assertLess(hand, .005)

    def test_no_change_to_a_clear_path_or_without_solid_load(self):
        for variant in ("tray", "absent", "unbound", "ghost", "impossible"):
            a = tray() if variant == "tray" else lowering()
            a.pop("taskChecks")
            box = a["obstacles"][0]
            if variant == "absent":
                a["obstacles"] = []
            elif variant == "unbound":
                box.pop("object")
            elif variant == "ghost":
                box["ghost"] = True
            elif variant == "impossible":
                box.update(boxMin=[-2.,-2.,-2.], boxMax=[2.,3.,2.])
            with self.subTest(case=variant):
                old, kept = replay(a, 44), replay(a, 47)
                np.testing.assert_array_equal(old.local, kept.local)
                np.testing.assert_array_equal(old.root, kept.root)


if __name__ == "__main__":
    unittest.main()
