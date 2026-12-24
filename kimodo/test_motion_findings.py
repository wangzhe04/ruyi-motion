"""The list of what is wrong with a job: from recorded answers, from every form of report, and through the connection. No solver."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import engine
import motion_findings as findings
import motion_rules
import plugin
import test_hyperlink

HERE = Path(__file__).resolve().parent
ASKS = {"ruyi.hyperlink/host": {"findings": [1]}}


def status(operation="motion_keyframe", *, checks=(), artifacts=(), seams=(), link=None, **result):
    return dict(id="a"*32, state="done", files=[], result=result, rlink=dict(operation=operation, checks=list(checks), artifacts=list(artifacts), seams=list(seams), **(link or {})))


def finding(k, severity="warning", **more):
    return dict(kind="clipping", category="clearance", severity=severity, frames=[k, k+2], frame=k, text=f"Finding {k}", value=.1, expected=[0, .02], unit="m", part="left-hand", **more)


class ListTests(unittest.TestCase):
    def rows(self, answer):
        told = findings.build(answer)
        self.assertEqual(set(told), {"schema", "rules", "rows", "more", "complete"})
        for row in told["rows"]:
            self.assertRegex(row["code"], "^[a-z][a-z0-9_.-]{0,47}$")
            self.assertRegex(row["group"], "^[a-z][a-z0-9_.-]{0,47}$")
            self.assertIn(row["status"], findings.ORDER)
            self.assertTrue(row["text"])
            self.assertLessEqual(set(row), {"code", "group", "status", "text", "frames", "frame", "value", "limit", "unit", "part", "take", "fix"})
            if "frames" in row:
                self.assertLess(*row["frames"])
        order = [findings.ORDER.index(row["status"]) for row in told["rows"]]
        self.assertEqual(order, sorted(order))
        json.dumps(told, allow_nan=False)
        return told

    def test_every_check_of_a_recorded_answer_that_did_not_pass_is_in_the_list(self):
        recorded = json.loads((HERE/"frozen_2_2_answers.json").read_text("utf8"))["answers"]
        seen = 0
        for name, row in recorded.items():
            answer = row["answer"]
            if "rlink" not in answer:
                self.assertIs(findings.beside(answer), answer)
                continue
            with self.subTest(name):
                before = json.dumps(answer)
                rows = self.rows(answer)["rows"]
                missed = {check["name"] for check in answer["rlink"]["checks"] if check["status"] != "passed"}
                seen += len(missed)
                self.assertLessEqual(missed, {one["code"] for one in rows})
                # Nobody wrote down the rules of these, and they are not guessed.
                self.assertIsNone(findings.build(answer)["rules"])
                found = findings.beside(answer)
                self.assertEqual(json.dumps(answer), before)
                self.assertEqual({k: v for k, v in found["rlink"].items() if k != "findings"}, answer["rlink"])
        self.assertGreater(seen, 12)
        codes = lambda name: [one["code"] for one in findings.build(recorded[name]["answer"])["rows"]]  # noqa: E731
        self.assertLessEqual({"clipping", "never_looks"}, set(codes("judge what stands around")))
        self.assertLessEqual({"target_error_metres", "max_root_step_metres", "left_thigh_swing"}, set(codes("measure everything")))
        self.assertLessEqual({"scene_avoid", "scene_contact", "space_inside", "space_reach", "left_thigh_swing"}, set(codes("judge an edit")))
        self.assertIn("seam_slide", codes("join"))

    def test_a_key_pose_report(self):
        keys = dict(rules=3, targets=[dict(frame=4, joint="left-hand", errorMetres=.05, toleranceMetres=.02, passed=False), dict(frame=5, joint="left-hand", errorMetres=.001, passed=True)],
                    contacts=[dict(joint="left-hand", startFrame=2, endFrame=9, toleranceMetres=.02, maxDriftMetres=.03, driftFrame=6, passed=False)],
                    reach=[dict(joint="right-hand", startFrame=1, endFrame=3, maxShortfallMetres=.2, peakFrame=2), dict(joint="right-hand", startFrame=1, endFrame=3, maxShortfallMetres=.0001, peakFrame=2)],
                    clearance=[dict(part="head", obstacle="roof", startFrame=3, endFrame=8, peakFrame=5, depthMetres=.07)],
                    interaction=dict(counts=dict(error=1, warning=2, note=4), worst=[finding(7, "error", fix="Move it.")], next=[dict(category="selfClipping", severity="warning", frame=9, text="Two")]),
                    warnings=["'door' is late at frame 12.", "Look at the whole.", "Finding 7"])
        told = self.rows(status(checks=[dict(name="limb_reach", status="failed"), dict(name="ue_asset_reload", status="not_verified"), dict(name="artifact_integrity", status="passed")], keys=keys))
        by = {row["code"]: row for row in told["rows"]}
        self.assertEqual(sorted(by), ["clipping", "contact_drifts", "limb_reach", "out_of_reach", "overlap", "self_clipping_more", "target_missed", "ue_asset_reload", "warning"])
        self.assertEqual((len(told["rows"]), told["more"], told["complete"], told["rules"]), (9, 5, False, 3))
        self.assertEqual(by["clipping"], dict(code="clipping", group="clearance", status="failed", text="Finding 7", frames=[7, 9], frame=7, value=.1, limit=.02, unit="m", part="left-hand", fix="Move it."))
        self.assertEqual((by["target_missed"]["frames"], by["target_missed"]["limit"]), ([4, 5], .02))
        self.assertEqual((by["warning"]["frames"], by["ue_asset_reload"]["status"]), ([12, 13], "unknown"))
        self.assertEqual(findings.code("joint_kneeTurn"), "joint_knee_turn")

    def test_several_takes_people_and_a_film(self):
        audition = status("motion_audition", candidates=[dict(index=2, issueCount=5, issues=[dict(metric="speedMin", value=.1, limit=.5, frames=None)]), dict(index=1, issues=[], issueCount=0)])
        told = self.rows(audition)
        self.assertEqual([(row["code"], row["take"]) for row in told["rows"]], [("speed_min", 2)])
        self.assertEqual((told["more"], told["complete"]), (4, False))
        fit = self.rows(status("motion_fit", takes=[dict(take=3, worst=[{k: v for k, v in finding(5).items() if k in ("kind", "severity", "frame", "text")}]), dict(take=4)]))
        self.assertEqual([(row["code"], row["take"], row["frame"]) for row in fit["rows"]], [("clipping", 3, 5)])
        # Three rows of a summary are not all, and it does not say of how many.
        self.assertEqual((fit["more"], fit["complete"]), (0, False))
        scene = self.rows(status("motion_scene", performers=[dict(name="a", interaction=dict(worst=[finding(3)])), dict(name="b", missedTargets=[dict(frame=4, joint="left-foot", errorMetres=.3, passed=False)])],
                                 touches=[dict(who="a.left-hand", on="b.chest", passed=False, startFrame=1, endFrame=4, why="Too far"), dict(who="a.left-hand", on="b.chest", passed=True)],
                                 between=[dict(parts=["a.head", "b.chest"], metres=.1, peakFrame=8)]))
        self.assertEqual([(row["code"], row.get("take")) for row in scene["rows"]], [("target_missed", 2), ("touch_missed", None), ("bodies_overlap", None), ("clipping", 1)])
        film = self.rows(status("motion_follow", look=[dict(kind="hidden-hand", side="left", frame=4, startFrame=2, endFrame=8, text="Where is it?")], lookCount=9))
        self.assertEqual([(row["code"], row["group"], row["status"]) for row in film["rows"]], [("look_hidden-hand", "review", "note")])
        self.assertEqual(film["more"], 8)

    def test_a_long_list_keeps_the_worst_and_says_how_many_are_missing(self):
        many = [finding(k, "note" if k % 2 else "error") for k in range(200)]
        told = self.rows(status("motion_analyze", interaction=dict(findings=many, counts=dict(error=100, warning=0, note=100))))
        self.assertEqual((len(told["rows"]), told["more"], told["complete"]), (findings.ROWS, 200-findings.ROWS, False))
        self.assertEqual({row["status"] for row in told["rows"]}, {"failed"})
        wide = [dict(finding(k), text=str(k)+"字"*500) for k in range(60)]
        told = self.rows(status("motion_analyze", interaction=dict(findings=wide, counts=dict(warning=60))))
        self.assertLessEqual(len(json.dumps(told, ensure_ascii=False).encode()), findings.BYTES+300)
        self.assertEqual(len(told["rows"])+told["more"], 60)

    def test_rules_are_told_or_unknown_but_never_guessed(self):
        rules = lambda answer: findings.build(answer)["rules"]  # noqa: E731
        self.assertEqual(rules(status("motion_analyze", link=dict(rules=3))), 3)
        self.assertEqual(rules(status(keys=dict(interaction=dict(score=1, scoreV2=1)))), 2)
        self.assertEqual(rules(status(keys=dict(interaction=dict(score=1)))), 1)
        self.assertIsNone(rules(status(keys=dict(rules=motion_rules.NOW+1))))
        self.assertIsNone(rules(status("motion_analyze", interaction=dict(score=1, scoreV2=1, counts={}))))

    def test_a_report_that_cannot_be_read_costs_the_list_and_not_the_job(self):
        for broken in (status(keys=dict(targets=[dict(passed=False)])), status(keys=dict(interaction=dict(worst=[dict(severity="new", text="x")]))), status(keys=5), dict(status(), rlink={})):
            self.assertIs(findings.beside(broken), broken)
        for other in (None, [], dict(state="running"), dict(id="a", state="failed", error="no"), dict(status(), result=None)):
            self.assertIs(findings.beside(other), other)

    def test_only_a_clear_wish_counts(self):
        self.assertTrue(findings.asked(ASKS))
        self.assertTrue(findings.asked({"ruyi.hyperlink/host": {"findings": [2, 1]}}))
        for meta in (None, {}, [], "x", {"ruyi.hyperlink/host": 1}, *({"ruyi.hyperlink/host": dict(findings=wish)} for wish in (True, 1, [], [2], ["1"], [True], {"1": 1}))):
            with self.subTest(meta):
                self.assertFalse(findings.asked(meta))

    def test_it_needs_no_numbers_library(self):
        code = "import sys, motion_findings as f; f.build(dict(rlink=dict(operation='motion_compose', checks=[], artifacts=[]), result={})); raise SystemExit('numpy' in sys.modules)"
        self.assertEqual(subprocess.run([sys.executable, "-B", "-c", code], cwd=HERE).returncode, 0)


class ConnectionTests(unittest.TestCase):
    setUp = test_hyperlink.HyperLinkTests.setUp

    def ask(self, name, arguments, meta=None, client="somebody"):
        lines = b"".join(json.dumps(row).encode()+b"\n" for row in (
            dict(id=1, method="initialize", params=dict(protocolVersion="2025-11-25", clientInfo=dict(name=client))),
            dict(id=2, method="tools/call", params=dict(name=name, arguments=arguments, **({"_meta": meta} if meta else {})))))
        with patch.object(plugin.sys, "stdin", SimpleNamespace(buffer=io.BytesIO(lines))), redirect_stdout(io.StringIO()) as out, \
                patch.object(plugin.subprocess, "Popen", return_value=SimpleNamespace(pid=os.getpid())):
            plugin.serve()
        return out.getvalue().splitlines()[1]

    def test_the_list_goes_to_who_asks_and_is_never_saved(self):
        self.ask("motion_compose", self.options)
        engine.work(self.job)
        path, query = self.job/"status.json", dict(id=self.key)
        sealed = path.read_bytes()
        plain = self.ask("kimodo_status", query)
        saved = json.loads(plain)["result"]["structuredContent"]
        self.assertNotIn("findings", saved["rlink"])
        # Not by its name: a released Ruyi has no use for it.
        self.assertEqual(self.ask("kimodo_status", query, client="ruyi"), plain)
        self.assertEqual(self.ask("kimodo_status", query, {"ruyi.hyperlink/host": {"findings": [9]}}), plain)
        for name, arguments in (("kimodo_status", query), ("motion_compose", self.options)):
            with self.subTest(name):
                reply = json.loads(self.ask(name, arguments, ASKS))["result"]
                told = reply["structuredContent"]
                self.assertEqual(json.loads(reply["content"][0]["text"]), told)
                self.assertEqual(told["rlink"].pop("findings"), findings.build(saved))
                self.assertEqual(told, saved)
        self.assertEqual(findings.build(saved)["rules"], motion_rules.NOW)
        import jsonschema
        schema = json.loads((HERE.parent/"docs/ruyi-hyperlink-v1.schema.json").read_text("utf8"))
        whole = findings.beside(saved)["rlink"]
        self.assertTrue(whole["findings"]["rows"])
        jsonschema.validate(whole, schema)
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(dict(whole, findings=dict(whole["findings"], rows=[dict(whole["findings"]["rows"][0], status="passed")])), schema)
        self.assertEqual(path.read_bytes(), sealed)
        # The other answers stay as they are.
        for name, arguments in (("kimodo_info", {}), ("kimodo_status", dict(id="0"*32))):
            clean = lambda text: re.sub(r'\\?"(freeVramGiB|updated|free|at)\\?": [^,}]+', "", text)  # noqa: E731
            self.assertEqual(clean(self.ask(name, arguments, ASKS)), clean(self.ask(name, arguments)))


if __name__ == "__main__":
    unittest.main()
