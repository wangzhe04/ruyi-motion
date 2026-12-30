"""Pure input tests. Supply the Motion engine on PYTHONPATH before running."""

from copy import deepcopy
from pathlib import Path
import json
import unittest
import numpy as np
import motion_keys_solve as solve
import motion_palm_author as planner
import motion_mirror
import motion_fit


def fixture(name):
    return json.loads((Path(__file__).parent / "test_data" / "palm_pickup" / (name + ".json")).read_text("utf8"))


def load(a):
    return next(row for row in a["objects"] if row.get("held"))


def track(a):
    item = load(a)
    return solve.object_tracks([item], a["frames"])[item["name"]][1]


class PalmAuthor(unittest.TestCase):
    def propose(self, a, **kw):
        before = deepcopy(a)
        plan = planner.propose(a, load(a)["name"], **kw)
        self.assertEqual(a, before)
        json.dumps(plan, allow_nan=False)
        return plan

    def reject(self, a, frame=None, **kw):
        result = self.propose(a, **kw)
        self.assertFalse(result["planned"])
        self.assertNotIn("candidate", result)
        self.assertTrue(result["why"])
        if frame is not None:
            self.assertEqual(result["frame"], frame, result["why"])

    def check(self, a, **kw):
        result = self.propose(a, **kw)
        self.assertTrue(result["planned"], result)
        self.assertTrue(result["requiresSolve"])
        out = result["candidate"]
        self.assertEqual(a["frames"], out["frames"])
        self.assertEqual(a["taskChecks"], out["taskChecks"])
        hand = result["hand"]

        def controls(x):
            return {p["frame"]: {k: v for k, v in p.items() if k != hand} for p in x["poses"] if set(p) - {"frame", hand}}

        self.assertEqual(controls(a), controls(out))
        self.assertEqual(a["poses"][0], out["poses"][0])
        if not kw.get("moveStart", False):
            self.assertEqual(a["obstacles"], out["obstacles"])
            self.assertEqual(load(a).get("origin"), load(out).get("origin"))
        if not (kw.get("delayLift", False) or kw.get("newDraw", False)):
            self.assertEqual(load(a).get("keys"), load(out).get("keys"))
            self.assertFalse(result["edits"]["objectKeysChanged"])
        return result

    def test_paths_mirror_and_turn(self):
        for name, start, hold in (("rapid", 16, 23), ("early", 30, 45)):
            for right in (False, True):
                a = fixture(name)
                if right:
                    a = motion_mirror.request(a)
                for yaw in (0, -38.0 if right else 48.0):
                    with self.subTest(name=name, right=right, yaw=yaw):
                        b = motion_fit.moved(a, [0.72, 0.0, -0.52], yaw) if yaw else a
                        p = self.check(b)
                        self.assertEqual(p["contactFrom"], start)
                        self.assertEqual(p["holdFrame"], hold)
                        self.assertEqual(p["estimatedBinding"], name == "early")
                        self.assertEqual(p["hand"], "rightHand" if right else "leftHand")
                        self.assertEqual(p["edits"]["yawChangeDegrees"], 0.0)
                        pred = p["posture"]["predicted"]
                        for k in ("gapMm", "shelfMm", "translationMm", "palmAndSlabMm"):
                            self.assertGreater(pred[k], 0.0)
                        self.assertLess(pred["largestGapMm"], 5.0)

    def test_observed_centre_is_not_the_animated_origin(self):
        a = fixture("rapid")
        p = track(a)
        self.reject(a, observed=p)
        self.reject(a, 23, observed=p[:-1])
        p = np.array(fixture("rapid-centres"), float)
        self.assertAlmostEqual(p[0, 1] - track(a)[0, 1], 0.018, places=6)
        old = p.copy()
        result = self.check(a, observed=p)
        self.assertTrue(result["observed"])
        np.testing.assert_allclose(old, p)
        p[13, 0] += 0.001
        self.reject(a, 13, observed=p)
        p[0, 1] = np.nan
        self.reject(a, 23, observed=p)

    def test_permissions_are_independent(self):
        a = fixture("stationary")
        self.reject(a, 0)
        self.reject(a, 0, newDraw=True)
        self.reject(a, 0, moveStart=True)
        self.reject(a, 0, delayLift=True)
        for k in ("newDraw", "moveStart", "delayLift"):
            self.reject(a, 0, **{k: "false"})
        plan = self.check(a, newDraw=True, moveStart=True, keep="finalHand")
        self.assertGreater(plan["centreMovedMm"], 0.0)
        self.assertNotEqual(plan["edits"]["yawChangeDegrees"], 0.0)
        self.assertEqual(plan["originalCentre"], plan["proposedAtGrip"])
        supported = fixture("supported")
        keep = self.check(supported, newDraw=True)
        self.assertEqual(keep["originalCentre"], keep["proposedCentre"])
        self.assertEqual(keep["edits"]["yawChangeDegrees"], 0.0)
        for kw in (dict(newDraw=True), dict(moveStart=True), dict(keep="finalHand")):
            self.reject(fixture("rapid"), 0, **kw)

    def test_delayed_vertical_only(self):
        for right in (False, True):
            a = fixture("lifting")
            if right:
                a = motion_mirror.request(a)
            self.reject(a, 21)
            result = self.check(a, delayLift=True)
            self.assertTrue(result["liftDelayed"])
            before, after = track(a), track(result["candidate"])
            np.testing.assert_allclose(before[:, ::2], after[:, ::2], atol=1.0e-7)
            np.testing.assert_allclose(before[[0, 20, 38, -1]], after[[0, 20, 38, -1]], atol=1.0e-7)
            self.assertGreater(np.max(before[:, 1] - after[:, 1]), 0.004)
        self.assertFalse(self.check(fixture("rapid"), delayLift=True)["liftDelayed"])

    def test_existing_acceptance_is_never_weakened(self):
        a = fixture("lifting")
        a["taskChecks"]["places"] = [dict(object="box", frame=33, position=track(a)[33].tolist(), toleranceMetres=0.001)]
        self.reject(a, 33, delayLift=True)
        a = fixture("early")
        a["taskChecks"]["supports"][0]["endFrame"] = 46
        self.reject(a)
        a = fixture("stationary")
        a["taskChecks"]["places"] = [dict(object="box", frame=0, position=track(a)[0].tolist(), toleranceMetres=0.001)]
        self.reject(a, 0, newDraw=True, moveStart=True)
        a = fixture("rapid")
        a["taskChecks"]["places"] = [dict(joint="left-hand", frame=16, position=[0.2, 1.388, 0.404], toleranceMetres=0.001)]
        self.reject(a, 16)

    def test_structural_controls_are_rejected(self):
        for name in ("braced", "segmented", "dense"):
            self.reject(fixture(name))
        for k in ("via", "togetherWith"):
            a = fixture("early")
            a["taskChecks"]["supports"][0][k] = ["shelf_leg_l"]
            self.reject(a, 0)
        a = fixture("rapid")
        self.reject(a, 0, support="unknown")
        load(a)["keys"][-1]["position"][0] += 0.04
        self.reject(a)
        a = fixture("rapid")
        load(a)["keys"][1]["position"][1] += 0.001
        first = int(np.flatnonzero(np.abs(track(a)[:, 1] - track(a)[0, 1]) > 1.0e-6)[0])
        self.reject(a, first, delayLift=True)
        a = fixture("early")
        load(a)["held"][0].pop("palmPose")
        self.reject(a, 45)
        a = fixture("lifting")
        load(a)["held"][0]["level"] = False
        self.reject(a, 38)
        a = fixture("rapid")
        load(a)["keys"][-1]["degrees"] = 25.0
        self.reject(a, 0)

    def test_proposal_does_not_alias_input(self):
        a = fixture("rapid")
        before = deepcopy(a)
        result = self.check(a)
        for k in ("poses", "obstacles", "taskChecks", "objects"):
            result["candidate"][k].clear()
        result["posture"]["hand"].clear()
        self.assertEqual(a, before)
        self.assertEqual(self.check(a)["posture"]["hand"]["shape"], "open")


if __name__ == "__main__":
    unittest.main()
