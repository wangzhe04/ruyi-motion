"""Bindings, intersections and surface evidence must remain distinguishable."""
from copy import deepcopy
import unittest

import numpy as np
from jsonschema import validate as schema_check

import motion_findings
import motion_grasp
import motion_keys
import motion_picture_issues
import motion_rules
import motion_skin
import motion_task
import plugin
from test_motion_interaction import stage, standing
from test_motion_keys import KeyTests


def scene(dy, ghost=False, held=True):
    n = len(dy)
    skin = stage(*standing(n))
    hand = motion_skin.all_of("left-hand", skin.turned[:1], skin.xyz[:1])[0]
    y = float(hand[:, 1].min())
    pos = np.zeros((n, 3))
    pos[:, 1] = dy
    spin = np.tile(np.eye(3), (n, 1, 1))
    thing = dict(name="prop")
    if held:
        thing["held"] = [dict(joint="left-hand", startFrame=1, endFrame=n//2),
                         dict(joint="right-hand", startFrame=n//2, endFrame=n)]
    solids = [dict(name="base", object="prop", boxMin=[-2., y-.3, -2.], boxMax=[2., y, 2.], ghost=ghost),
              dict(name="shade", object="prop", boxMin=[-2., y-.3, -2.], boxMax=[2., y+.2, 2.], ghost=True)]
    return stage(*standing(n), moving={"prop": (spin, pos)}, homes={"prop": np.zeros(3)},
                 objects=[thing], obstacles=solids)


def touch(a=1, b=5):
    return dict(joint="left-hand", object="prop", startFrame=a, endFrame=b)


class Evidence(unittest.TestCase):
    def test_locked_hands_use_the_same_skin_without_claiming_a_binding(self):
        st = scene([0., 0., .03, -.02, .001, 0., 0., 0., 0., 0.], held=False)
        st.contacts = [touch(), touch(), dict(touch(5, 9), strike=True)]
        with motion_rules.by(32):
            self.assertIsNone(motion_task.physical(st, {}, {}))
            self.assertEqual(motion_picture_issues.grasps(st), [])
        keys = {}
        study = motion_task.physical(st, keys, {})
        anchor, = keys["grasp"]["anchors"]
        self.assertEqual(keys["grasp"]["holds"], [])
        self.assertEqual((anchor["deepFrames"], anchor["separatedFrames"], anchor["withinFrames"]), (1, 1, 2))
        self.assertAlmostEqual(anchor["peak"]["signedMetres"], -.03)
        self.assertIn("frame 2", anchor["fix"])
        task = motion_task.report(st, keys, dict(holds=[touch()]), {}, study)
        self.assertFalse(task["checks"]["holds"][0]["passed"])
        self.assertEqual(task["review"][0]["kind"], "handDepth")
        self.assertEqual(motion_picture_issues.grasps(st)[0]["frame"], 2)
        self.assertIn("grasp_distance", [r["code"] for r in motion_findings.poses(keys, motion_findings.Left())])

    def test_same_interval_is_not_counted_twice_and_unknowns_stay_unknown(self):
        st = scene([0.]*10)
        st.contacts = [touch()]
        self.assertNotIn("anchors", motion_grasp.Study(st).report())
        ghost = scene([0.]*10, ghost=True, held=False)
        ghost.contacts = [touch()]
        study = motion_grasp.Study(ghost, window=(2, 4))
        row, = study.report()["anchors"]
        self.assertEqual((row["startFrame"], row["endFrame"]), (2, 4))
        self.assertIn("unmeasured", row)
        self.assertNotIn("withinFrames", row)
        self.assertIsNone(motion_grasp.Study(ghost, window=(6, 9)).report())

    def test_observed_contact_and_deep_or_detached_are_separate(self):
        st = scene([0., 0., .03, -.02, .001, 0., 0., 0., 0., 0.])
        study = motion_grasp.Study(st)
        report = study.report()
        row = report["holds"][0]
        self.assertEqual(row["deepFrames"], 1)
        self.assertEqual(row["separatedFrames"], 1)
        self.assertEqual(row["withinFrames"], 2)
        self.assertAlmostEqual(row["peak"]["signedMetres"], -.03)
        self.assertEqual(row["peak"]["frame"], 2)
        self.assertEqual(row["peak"]["solid"], "base")
        self.assertLess(0., row["maxDeepShare"])
        self.assertGreaterEqual(row["nearFrames"], 2)
        self.assertTrue(row["peak"]["bone"].startswith("Left"))
        self.assertEqual(report["transfers"][0]["frame"], 5)
        row = study.test(touch())
        self.assertFalse(row["passed"])
        self.assertTrue(study.test(dict(touch(), toleranceMetres=.031))["passed"])
        result = dict(grasp=report)
        goals = dict(touches=[touch()], holds=[touch()])
        result["task"] = motion_task.report(st, result, goals, {}, study)
        self.assertTrue(result["task"]["checks"]["holds"][0]["passed"])
        self.assertFalse(result["task"]["declaredPassed"])
        self.assertEqual(result["task"]["review"][0]["kind"], "handDepth")
        self.assertIn("grasp_distance", [r["code"] for r in motion_findings.poses(result, motion_findings.Left())])
        self.assertEqual(motion_picture_issues.grasps(st)[0]["frame"], 2)

    def test_repairs_preserve_the_supporting_hand_and_sole(self):
        from motion_fixes import _kept_evidence
        good = dict(grasp=motion_grasp.Study(scene([0.]*10)).report())
        self.assertTrue(_kept_evidence(good, deepcopy(good)))
        for dy in ([0., 0., -.04]+[0.]*7, [0., .03]+[0.]*8):
            bad = dict(grasp=motion_grasp.Study(scene(dy)).report())
            self.assertFalse(_kept_evidence(good, bad))
        slide = dict(joint="left-foot", surface="step", startFrame=0, endFrame=10, driftMetres=.11)
        self.assertFalse(_kept_evidence(good, dict(good, soleMotion=[slide])))
        self.assertTrue(_kept_evidence(dict(good, soleMotion=[slide]), good))

    def test_ghosts_and_missing_props_cannot_prove_contact(self):
        t = touch()
        st = scene([0.]*10, ghost=True)
        goals = dict(touches=[t, dict(t, object="missing")])
        observed = motion_task.report(st, {}, goals, {})
        self.assertIsNone(observed["declaredPassed"])
        self.assertEqual(observed["unmeasured"], 2)
        self.assertIn("unmeasured", motion_grasp.Study(st).report()["transfers"][0])

    def test_supporting_hand_does_not_need_an_attachment(self):
        st = scene([0.]*10, held=False)
        t = touch()
        trial = motion_task.report(st, {}, dict(touches=[t], holds=[t]), {})
        self.assertTrue(trial["checks"]["touches"][0]["passed"])
        self.assertFalse(trial["checks"]["holds"][0]["passed"])
        self.assertIsNone(motion_grasp.Study(st).report())

    def test_absolute_windows_and_versioned_opt_in(self):
        st = scene([0.]*10)
        handover = motion_grasp.Study(st, window=(5, 6)).report()
        self.assertEqual(len(handover["holds"]), 1)
        self.assertEqual(handover["holds"][0]["startFrame"], 5)
        self.assertEqual(handover["holds"][0]["endFrame"], 6)
        self.assertNotIn("beforeReleaseMetres", handover["transfers"][0])
        self.assertFalse(motion_grasp.Study(st, window=(1, 5)).report()["transfers"])
        with motion_rules.by(14):
            self.assertIsNone(motion_task.physical(st, {}, {}))
            with self.assertRaisesRegex(ValueError, "15"):
                motion_task.validate(dict(taskChecks=dict(touches=[touch()])))
        for invalid in (dict(joint="head"), dict(object=""), dict(toleranceMetres=True), dict(toleranceMetres=.101)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                motion_task.validate(dict(taskChecks=dict(touches=[dict(touch(), **invalid)])), 10)


class Delivery(KeyTests):
    def test_actual_delivery_includes_recomputable_hand_skin(self):
        from motion_recipes import example
        data_in = deepcopy(example("pick-up-cup")["request"])
        obj = next(thing for thing in data_in["objects"] if thing.get("held"))
        held = obj["held"][0]
        t = {k: held[k] for k in ("joint", "startFrame", "endFrame")}
        data_in.update(taskChecks=dict(touches=[dict(t, object=obj["name"])]))
        schema_check(data_in, plugin.TOOLS["motion_keyframe"]["inputSchema"])
        result, data, _ = self.author(**data_in)
        row = result["keys"]["grasp"]["holds"][0]
        self.assertEqual(row["object"], obj["name"])
        self.assertNotIn("unmeasured", row)
        motion_keys.verify(data, data_in, result, new=True)
        row["peak"]["signedMetres"] += .1
        with self.assertRaisesRegex(ValueError, "Grasp"):
            motion_keys.verify(data, data_in, result, new=True)


if __name__ == "__main__":
    unittest.main()
