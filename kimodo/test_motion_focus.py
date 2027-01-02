"""Summaries keep job verification and the full status independent of presentation."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import motion_focus as view
import plugin


def job():
    name = "2"*32
    source = f"jobs/{name}/motion.npz"
    return dict(id=name, state="done", result=dict(frames=60, fps=30, keys=dict(passed=True)),
                rlink=dict(operation="motion_keyframe", request="a"*64, checks=[], artifacts=[dict(role="master", path=source)]))


class Views(unittest.TestCase):
    def test_binding_and_load_overlap_do_not_certify_skin_contact(self):
        status = job()
        hold = dict(joint="left-hand", object="crate", startFrame=6, endFrame=43)
        keys = status["result"]["keys"]
        checks = dict(holds=[dict(hold, passed=True)])
        keys.update(task=dict(declaredPassed=True, checks=checks), grasp=dict(holds=[dict(hold, deepFrames=37)]),
                    loadClearance=[dict(object="crate", peakFrame=11, depthMetres=.04)])
        before = deepcopy(status)
        out = self.poll(status, view="focus")
        self.assertEqual(before, status)
        self.assertTrue(out["task"]["declaredPassed"])
        self.assertIn("taskChecks.touches", out["task"]["gripNote"])
        self.assertIn("loadClearance", out["task"]["gripNote"])
        self.assertEqual(out["loadClearance"][0]["peakFrame"], 11)
        checks["touches"] = [dict(hold, passed=False)]
        self.assertNotIn("gripNote", self.poll(status, view="focus")["task"])
        checks["touches"][0]["startFrame"] += 1
        self.assertIn("gripNote", self.poll(status, view="focus")["task"])
        keys["grasp"]["holds"][0]["deepFrames"] = 0
        self.assertNotIn("gripNote", self.poll(status, view="focus")["task"])

    def test_pelvis_in_prop_supports_is_not_a_verified_seat(self):
        status = job()
        row = dict(object="chair-seat", surface="ground", via=["pelvis"], passed=None,
                   why="missingShape", frame=12, startFrame=10, endFrame=60)
        status["result"]["keys"]["task"] = dict(declaredPassed=None, unmeasured=1, checks=dict(supports=[row]))
        original = deepcopy(status)
        out = self.poll(status, view="focus")
        self.assertEqual(out["supportHint"]["frame"], 12)
        self.assertIn("pelvis@seat", out["supportHint"]["note"])
        self.assertEqual(out["unmet"], [dict(row, test="supports")])
        self.assertIsNone(out["task"]["declaredPassed"])
        self.assertEqual(status, original)
        self.assertLessEqual(view.size(out), view.LIMIT)
        row.update(via=["pedestal"])
        self.assertNotIn("supportHint", self.poll(status, view="focus"))
        row.update(via=["pelvis"], passed=True)
        self.assertNotIn("supportHint", self.poll(status, view="focus"))

    def poll(self, original, **args):
        with tempfile.TemporaryDirectory() as folder, patch.object(plugin, "HOME", Path(folder)):
            root = Path(folder)/"jobs"/original["id"]
            root.mkdir(parents=True)
            (root/"status.json").write_text(json.dumps(original), encoding="utf8")
            with patch.object(plugin.rlink, "checked_status", return_value=original) as checked:
                answer = plugin.call("kimodo_status", dict(job=original["id"], **args))
                checked.assert_called_once_with(root, original, masters=False)
                return answer

    def test_original_and_host_receipt_unmodified(self):
        status = job()
        original = deepcopy(status)
        reply = self.poll(status)
        self.assertEqual({k: reply[k] for k in original}, original)
        self.assertEqual(reply["shortId"], "222222")
        report = self.poll(status, view="focus")
        self.assertNotIn("rlink", report)
        self.assertTrue(report["geometryPassed"])
        self.assertIsNone(report["task"]["declaredPassed"])
        self.assertEqual(report["preview"]["source"], original["rlink"]["artifacts"][0]["path"])
        self.assertEqual(status, original)
        reply = self.poll(status)
        self.assertEqual({k: reply[k] for k in original}, original)
        self.assertEqual(reply["shortId"], "222222")

    def test_near_but_crossing_is_a_disjoint_count(self):
        status = job()
        row = dict(joint="right-hand", part="right-ankle", evidence="thumbAndFinger", passed=False,
                   startFrame=10, endFrame=40, missingFrame=16, missingEndFrame=18, withinFrames=12,
                   handCrossFrames=14, forearmCrossFrames=13, thumbAndFingerFrames=26, skinNearFrames=29)
        status["result"]["keys"]["task"] = dict(declaredPassed=False, checks=dict(bodyTouches=[row]))
        before = deepcopy(status)
        report = self.poll(status, view="focus")
        summary, = report["bodyContact"]
        self.assertEqual((summary["missingEvidenceFrames"], summary["nearButCrossingFrames"], summary["withinFrames"]), (4, 14, 12))
        self.assertEqual(summary["reference"]["example"], "ankle-wrap")
        self.assertEqual(summary["missingFrame"], 16)
        self.assertIn("firstStep", summary)
        self.assertEqual(status, before)
        self.assertEqual(report["unmet"][0], dict(row, test="bodyTouches"))
        self.assertLessEqual(view.size(report), view.LIMIT)

    def test_contact_counts_use_the_requested_evidence_only(self):
        row = dict(joint="left-hand", part="right-ankle", passed=False, startFrame=0, endFrame=8,
                   handCrossFrames=0, forearmCrossFrames=0, withinFrames=2, skinNearFrames=2)
        self.assertEqual(len(list(view.body_contact([row]))), 1)
        for part, kind in (("left-knee", "palm"), ("right-ankle", "thumbAndFinger")):
            ref, = view.body_contact([dict(row, part=part, evidence=kind, palmNearFrames=2, thumbAndFingerFrames=2)])
            self.assertEqual(ref["missingEvidenceFrames"], 6)
            self.assertNotIn("reference", ref)
            self.assertNotIn("firstStep", ref)
        for change in (dict(passed=None), dict(passed=True), dict(evidence="palm"), dict(withinFrames=None),
                       dict(endFrame=0), dict(handCrossFrames=8), dict(skinNearFrames=7)):
            self.assertEqual(list(view.body_contact([dict(row, **change)])), [])

    def test_secondary_warnings_do_not_hide_contact_windows(self):
        status = job()
        rows = [dict(joint="left-hand", part="left-ankle", evidence=kind, passed=False, startFrame=10, endFrame=40,
                     withinFrames=0, handCrossFrames=25, forearmCrossFrames=25, skinNearFrames=25,
                     palmNearFrames=18, thumbAndFingerFrames=16, fix="x"*390) for kind in ("thumbAndFinger", "palm", "skin")]
        status["result"]["keys"]["task"] = dict(declaredPassed=False, checks=dict(bodyTouches=rows))
        warnings = [dict(status="warning", code="note", text="x"*1050) for _ in range(4)]
        with patch.object(view.motion_findings, "build", return_value=dict(findings=warnings, findingsInfo=dict(complete=True))):
            report = self.poll(status, view="focus")
        self.assertEqual(len(report["unmet"]), 3)
        self.assertEqual([b["nearButCrossingFrames"] for b in report["bodyContact"]], [16, 18, 25])
        self.assertGreater(report["omitted"]["other"], 0)
        self.assertFalse(report["findingsComplete"])
        self.assertLessEqual(view.size(report), view.LIMIT)

    def test_a_score_on_a_base_edit_has_a_scope_and_never_hides_failures(self):
        status = job()
        k = status["result"]["keys"]
        k["interaction"] = dict(score=92, scoreV2=100, counts={})
        self.assertNotIn("scoreScope", self.poll(status, view="focus"))
        status["result"]["clips"] = [dict(startFrame=0, endFrame=60)]
        baseline = deepcopy(status)
        report = self.poll(status, view="focus")
        self.assertEqual(report["scoreScope"]["basis"], "baseEdit")
        self.assertIn("inherited", report["scoreScope"]["note"])
        self.assertEqual(status, baseline)
        with patch.object(view, "LIMIT", view.size(report)-1):
            compact = self.poll(status, view="focus")
        self.assertEqual(compact, {key: value for key, value in report.items() if key != "scoreScope"})
        k.pop("interaction")
        self.assertNotIn("scoreScope", self.poll(status, view="focus"))

    def test_no_evidence_is_not_success(self):
        status = job()
        keys = status["result"]["keys"]
        keys["task"] = dict(checked=0, unmeasured=1, declaredPassed=None, geometryPassed=True,
                            checks=dict(supports=[dict(object="phone", passed=None, why="Unknown support.")]))
        keys["wayRequests"] = [dict(way="bend", actions=[dict(frame=8, part="right-hand", done=False, why="Already keyed.",
                              conflicts=[dict(frame=7, field="pelvis.position")], fix="Leave the pelvis free.")])]
        report = self.poll(status, view="focus")
        self.assertIsNone(report["task"]["declaredPassed"])
        self.assertEqual(report["unmet"][0]["test"], "supports")
        self.assertEqual(report["way"][0]["conflicts"][0], dict(frame=7, field="pelvis.position"))
        self.assertEqual(report["way"][0]["requested"], "bend")
        self.assertEqual(report["way"][0]["frame"], 8)

    def test_bounded_examples_keep_more_than_one_category(self):
        status = job()
        keys = status["result"]["keys"]
        keys["surfaceChecks"] = dict(passed=True, checks=[dict(part="left-hand", surface="ground", startFrame=10, endFrame=20,
                      passed=True, trace=dict(palm=dict(withHandFrames=0, medianMetres=.03)))])
        keys["soleMotion"] = [dict(joint="left-foot", surface="floor", startFrame=3, endFrame=25, peakFrame=12,
                                   driftMetres=.15, fix="Check the ankle.") for _ in range(55)]
        report = self.poll(status, view="focus")
        self.assertLessEqual(view.size(report),view.LIMIT)
        self.assertEqual(report["surface"][0]["palm"]["withHandFrames"], 0)
        self.assertTrue(report["omitted"]["soleMotion"])
        self.assertFalse(report["findingsComplete"])

    def test_all_or_none_for_each_alternative(self):
        status = job()
        keys = status["result"]["keys"]
        edits = [dict(frame=i, field="rightHand", was=[0.,.6,0.], now=[1.,0.,0.]) for i in range(140)]
        keys["graspFit"] = dict(tested=True, recommended=False, why="Unsafe.", edits=[dict(frame=55)])
        keys["surfaceFit"] = dict(tested=True, recommended=True, edits=edits)
        focus = self.poll(status, view="focus")
        self.assertEqual(focus["getEdits"]["view"], "edits")
        offered = self.poll(status, view="edits")
        self.assertEqual(offered["baseRequest"], "a"*64)
        self.assertEqual(offered["alternatives"]["surfaceFit"]["edits"], edits)
        self.assertNotIn("edits", offered["alternatives"]["graspFit"])

    def test_scope_and_forged_receipt(self):
        status = job()
        with self.assertRaisesRegex(ValueError, "scope"):
            plugin.call("kimodo_status", dict(id=status["id"], scope="masters", view="focus"))
        with tempfile.TemporaryDirectory() as folder, patch.object(plugin, "HOME", Path(folder)):
            root = Path(folder)/"jobs"/status["id"]
            root.mkdir(parents=True)
            (root/"status.json").write_text(json.dumps(status),encoding="utf8")
            with patch.object(plugin.rlink, "checked_status", side_effect=ValueError("Missing evidence")):
                with self.assertRaisesRegex(ValueError, "Missing evidence"):
                    plugin.call("kimodo_status", dict(id=status["id"], view="focus"))

    def test_drafts_partial_and_running(self):
        status = job()
        for state, draft in (("partial", False), ("done",True)):
            status["state"] = state
            status["result"]["keys"]["draft"] = draft
            report = self.poll(status,view="focus")
            self.assertNotIn("source",report)
            if draft:
                self.assertIsNone(report["geometryPassed"])
        for state in ("running","failed","cancelled"):
            status["state"]=state
            self.assertIs(view.show(status, "focus"), status)
