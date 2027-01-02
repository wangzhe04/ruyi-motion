"""The list of what did not pass in a job: from recorded answers, from every form of report, and through the connection. No solver."""
import ast
from contextlib import redirect_stdout
import io
import json
import math
import os
from pathlib import Path
import random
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
import ruyi_compute
import test_hyperlink

HERE = Path(__file__).resolve().parent
ASKS = {"ruyi.hyperlink/host": {"findings": [1]}}
NAME = re.compile(r"[a-z][a-z0-9_.-]{0,47}")
RECORDED = {name: row["answer"] for name, row in json.loads((HERE/"frozen_2_2_answers.json").read_text("utf8"))["answers"].items() if "rlink" in row["answer"]}
CLIP = dict(path="jobs/a/motion.npz", type="motion.clip", role="master", frames=100)
# What the recorded answers have: rows, what is known to be left out, the parts that nobody can count.
LISTS = {"join": (3, 0, []), "join and repair": (1, 0, []), "judge an edit": (17, 0, []), "for unreal": (1, 0, []), "measure": (1, 0, []), "measure everything": (23, 0, []), "judge what stands around": (4, 0, []),
         "choose": (16, 7, ["candidates.biomechanics"]), "choose beside a reference": (1, 0, []), "choose by phases": (4, 0, []), "advice on a stop": (3, 0, []), "a style": (1, 0, [])}
# Fields inside of what the readers take, in functions that also make results. A new name belongs into READ or PLAIN of motion_findings, or here if no list would miss it.
INNER = set("""actions args authored candidate clearance contacts edits eventFrames expectedSources failedContacts failedTargets feet findings foot foot_contacts generatedFrames generationConfig generationFingerprint heldTilt
    instead kind local_rot_mats localPeaks marker maxContactDriftMetres maxTargetErrorMetres missedTargets more moreWarnings newFrames num_samples origin outOfReach outputSha256 overlaps part partners people performer positions
    pelvis preservedFrames propSupport quaternionOrder quaternions reach reason root_positions sample severity share sourceJob standardTPose surfaceChecks surfaceFit handPath loadClearance task text to tried unit up verificationJobs wayRequests withPartners worst
    grasp graspFit gripOffsets soleMotion phrasing repairTrials _writtenTwists""".split())


def status(operation="motion_keyframe", *, checks=(), artifacts=(CLIP,), seams=(), link=None, **result):
    return dict(id="a"*32, state="done", files=[], result=result, rlink=dict(operation=operation, checks=list(checks), artifacts=list(artifacts), seams=list(seams), **(link or {})))


def finding(k, severity="warning", **more):
    return dict(dict(kind="clipping", category="clearance", severity=severity, frames=[k, k+2], frame=k, text=f"Finding {k}", value=.1, expected=[0, .02], unit="m", part="left-hand"), **more)


def level(one):
    """The grade behind a word of the workbench."""
    return one.get("level", one["status"])


class Rows(unittest.TestCase):
    def rows(self, answer):
        """The list of an answer, after every limit of the workbench (docs/components/findings-v1 there) was checked."""
        made = findings.build(answer)
        rows, info = made["findings"], made["findingsInfo"]
        self.assertEqual((set(made), set(info)), ({"findings", "findingsInfo"}, {"schema", "rules", "more", "missing", "complete"}))
        self.assertIs(type(rows), list)
        self.assertLessEqual(len(rows), 64)
        self.assertLessEqual(len(json.dumps(rows, ensure_ascii=False, allow_nan=False).encode()), 24*1024)
        for row in rows:
            with self.subTest(row):
                self.assertLessEqual({"code", "status", "text"}, set(row))
                self.assertLessEqual(set(row), {"code", "group", "status", "level", "text", "of", "source", "frames", "seconds", "at", "value", "limit", "before", "unit", "args", "fix", "tried"})
                if "tried" in row:
                    self.assertIn("fix", row)
                    if row["tried"] is not False:
                        self.assertEqual(set(row["tried"]), {"from", "to", "unit"})
                        self.assertLessEqual(3*row["tried"]["to"], 2*row["tried"]["from"])
                self.assertRegex(row["code"], NAME)
                self.assertRegex(row["group"], NAME)
                self.assertTrue(NAME.fullmatch(row["code"]) and NAME.fullmatch(row["group"]))
                self.assertIn(row["status"], ("passed", "failed", "inconclusive", "measured"))
                self.assertTrue("level" not in row or row["status"] == "measured" and row["level"] in ("warning", "note"))
                for text in (row["text"], row.get("fix", "x")):
                    self.assertTrue(0 < len(text) <= 300 and text == " ".join(text.split()) and text.isprintable(), text)
                for key in {"value", "limit", "before"} & set(row):
                    self.assertTrue(type(row[key]) in (int, float) and math.isfinite(row[key]))
                self.assertLessEqual(len(row.get("unit", "")), 12)
                if "of" in row:
                    self.assertEqual(answer["rlink"]["artifacts"][row["of"]]["type"], "motion.clip")
                self.assertFalse({"of", "source"} <= set(row))
                if "source" in row:
                    self.assertTrue(type(row["source"]) is int and 0 <= row["source"] < len(answer["rlink"]["sources"]))
                self.assertLessEqual("frames" in row, "of" in row or "source" in row)
                self.assertLessEqual("at" in row, "frames" in row)
                if "frames" in row:
                    first, last = row["frames"]
                    self.assertTrue(type(first) is type(last) is int and 0 <= first <= last, row)
                    if "of" in row:
                        self.assertLess(last, answer["rlink"]["artifacts"][row["of"]]["frames"])
                    self.assertTrue(first <= row.get("at", first) <= last)
                args = row.get("args", {})
                self.assertNotIn("level", args)
                self.assertLessEqual(len(args), 6)
                for key, value in args.items():
                    self.assertTrue(NAME.fullmatch(key) and (type(value) in (int, float) and math.isfinite(value) or type(value) is str and len(value) <= 80), args)
        told = rows if info["complete"] else rows[:-1]
        order = [("failed", "inconclusive", "measured", "warning", "note").index(level(row)) for row in told]
        self.assertEqual(order, sorted(order))
        # Whatever is left out is said to programs and to people.
        self.assertEqual(info["complete"], not info["more"] and not info["missing"])
        self.assertEqual([row["code"] for row in rows].count("not_everything"), 0 if info["complete"] else 1)
        if not info["complete"]:
            self.assertEqual((rows[-1]["code"], rows[-1]["status"]), ("not_everything", "inconclusive"))
        return told, info

    def by(self, answer):
        rows, info = self.rows(answer)
        return {row["code"]: row for row in rows}, info


class RecordedTests(Rows):
    def test_every_check_that_did_not_pass_is_in_the_list(self):
        seen = 0
        for name, answer in RECORDED.items():
            with self.subTest(name):
                before = json.dumps(answer)
                rows, info = self.rows(answer)
                missed = {check["name"] for check in answer["rlink"]["checks"] if check["status"] != "passed"}
                seen += len(missed)
                self.assertLessEqual(missed, {row["code"] for row in rows})
                # Nobody wrote down the rules of these, and they are not guessed.
                self.assertIsNone(info["rules"])
                found = findings.beside(answer)
                self.assertEqual(json.dumps(answer), before)
                self.assertEqual({k: v for k, v in found["rlink"].items() if k not in ("findings", "findingsInfo")}, answer["rlink"])
        self.assertGreater(seen, 12)

    def test_the_list_says_truly_whether_it_is_everything(self):
        for name, answer in RECORDED.items():
            with self.subTest(name):
                rows, info = self.rows(answer)
                self.assertEqual((len(rows)+(not info["complete"]), info["more"], info["missing"]), LISTS.get(name, (0, 0, [])))
                result, codes = answer["result"], [row["code"] for row in rows]
                cut = 0
                for one in [result, *result.get("candidates", ())]:
                    if "craft" in one:
                        # A candidate has the first four.
                        saved = len(one["craft"].get("findings", range(one["craft"]["findingCount"])))
                        cut += one["craft"]["findingCount"]-saved
                        notes = [row for row in rows if row["group"] == "craft" and row["status"] == "measured" and row.get("args", {}).get("take") == one.get("index")]
                        self.assertEqual(len(notes), saved)
                for row in result.get("biomechanics", {}).get("limits", []) + result.get("biomechanics", {}).get("hints", []):
                    if row["status"] != "passed":
                        self.assertIn(findings.code(row["metric"]), codes)
                counted = sum(one["issueCount"] for one in result.get("candidates", ()))
                shown = len([row for row in rows if row["group"] == "numbers"])
                self.assertEqual(shown+info["more"]-cut, max(shown, counted))

    def test_what_the_recorded_answers_say(self):
        edit, _ = self.by(RECORDED["judge an edit"])
        self.assertLessEqual({"scene_avoid", "scene_contact", "space_inside", "space_reach", "left_thigh_swing", "scene_repair_rejected", "stop_and_go"}, set(edit))
        self.assertEqual((edit["scene_avoid"]["of"], edit["scene_avoid"]["frames"], edit["scene_avoid"]["at"], edit["scene_avoid"]["status"]), (1, [0, 60], 15, "failed"))
        # Nobody asked for bent knees. The activity lets the engine expect it, and the value is how far the knee moves.
        self.assertEqual((level(edit["left_knee_flexion"]), edit["left_knee_flexion"]["limit"]), ("warning", 10.))
        self.assertRegex(edit["left_knee_flexion"]["text"], "bends and stretches by only 0 degrees.* The activity 'walk' .*the request has no limit")
        self.assertNotIn("asked", edit["left_knee_flexion"]["text"])
        join, _ = self.by(RECORDED["join"])
        # The check is inconclusive, but the slide was measured.
        self.assertEqual((level(join["seam_sliding"]), round(join["seam_sliding"]["value"], 2), join["seam_sliding"]["args"]["part"], join["seam_sliding"]["frames"]), ("warning", .23, "right-foot", [55, 58]))
        self.assertTrue(join["seam_sliding"]["fix"].startswith("Join where that foot is in the air"))
        self.assertEqual(join["seam_slide"]["args"]["part"], "left-foot")
        # An analysis measures a file that was handed in. It is not among the artifacts but among the sources.
        everything, _ = self.by(RECORDED["measure everything"])
        step = everything["max_root_step_metres"]
        self.assertEqual((step["source"], step["frames"], "args" in step), (0, [38, 39], False))
        self.assertEqual({row.get("source") for row in everything.values()}, {0})
        self.assertEqual(everything["max_contact_step_metres"]["status"], "inconclusive")
        phases, _ = self.rows(RECORDED["choose by phases"])
        self.assertEqual([(row["code"], level(row), row.get("args", {}).get("take"), row.get("source"), row.get("frames")) for row in phases],
                         [("intent_conflict", "warning", 1, 0, [30, 60]), ("intent_conflict", "warning", 2, 1, [0, 29]), ("nothing_recommended", "warning", None, None, None), ("intent_weak", "note", 1, 0, [0, 29])])
        around, _ = self.by(RECORDED["judge what stands around"])
        self.assertEqual((around["score"]["value"], around["score"]["status"], around["score"]["args"]), (71, "measured", dict(rules=1)))

    def test_no_field_of_a_result_is_forgotten(self):
        """The words of 2.2 and those that came since. A field that nobody has looked at makes every list that has it incomplete, so this finds it first."""
        frozen = json.loads((HERE/"frozen_2_2.json").read_text("utf8"))
        names = {row.split(" ", 1)[1] for row in (*frozen["words"]["result"], *frozen["added"]["result"])}
        self.assertEqual(names-findings.READ-findings.PLAIN-findings.QUIET-INNER, set())
        self.assertEqual(INNER & (findings.READ | findings.PLAIN), set())
        # The solver makes the first half of a key pose report.
        made = next(node for node in ast.parse((HERE/"motion_keys_solve.py").read_text("utf8")).body if isinstance(node, ast.FunctionDef) and node.name == "report").body[-1]
        names = {word.arg for node in ast.walk(made) if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "dict" for word in node.keywords if word.arg}
        self.assertLessEqual({"targets", "reach", "surface"}, names)
        self.assertEqual(names-findings.READ-findings.PLAIN-INNER, set())
        rows, info = self.rows(status("motion_compose", novelty=dict(status="failed", reason="too_new"), other=5))
        self.assertEqual([(row["code"], row["status"]) for row in rows], [("novelty_failed", "failed")])
        self.assertEqual(info["missing"], ["result.novelty", "result.other"])


class ReportTests(Rows):
    def slide_report(self, metres, interval=(5, 24), window=(0, 30)):
        import numpy as np
        from scipy.spatial.transform import Rotation
        import motion_interaction as judge
        from motion_quality import analyze_tracks, pose_tracks
        from test_motion_interaction import NAMES, SK, Stage, standing
        r, p = standing(30, "stand", (0., 1.044, 0.))
        r[:, NAMES.index("RightLeg")] = Rotation.from_euler("x", -60., degrees=True).as_matrix()
        p[:, 0] = np.interp(np.arange(30), interval, [0., metres])
        data = pose_tracks(r, p, SK, 30)
        report = analyze_tracks({key: track[slice(*window)] for key, track in data.items()}, SK, 30, dict(source="inbox/a.npz"), window[0])
        report["interaction"] = judge.report(Stage(data, SK), every=True, window=window)
        return report

    def test_skate_and_clipped_slide_each_have_one_finding(self):
        for metres, interval, window, kind, distance in ((.2, (10, 12), (0, 30), "foot_skate", .2), (.55, (5, 24), (8, 29), "foot_slide", .4632)):
            with self.subTest(kind=kind):
                report = self.slide_report(metres, interval, window)
                self.assertEqual(report["footSlide"]["metres"], distance)
                rows, info = self.rows(status("motion_analyze", **report))
                self.assertTrue(info["complete"])
                slides = [row for row in rows if row["code"] in ("foot_skate", "foot_slide")]
                self.assertEqual([(row["code"], row["value"], row.get("args", {}).get("part")) for row in slides], [(kind, metres, "left-foot")])
                self.assertEqual(slides[0]["frames"], [max(interval[0], window[0]), interval[1]])

    def test_matching_distance_on_the_other_foot_is_separate(self):
        report = self.slide_report(.55)
        slide, = [one for one in report["interaction"]["findings"] if one["kind"] == "foot_slide"]
        slide["part"] = "right-foot"
        rows, _ = self.rows(status("motion_analyze", **report))
        self.assertEqual(sorted(row["args"]["part"] for row in rows if row["code"] == "foot_slide"), ["left-foot", "right-foot"])

    def test_only_travel_relative_to_a_moving_board_counts(self):
        import numpy as np
        from motion_quality import analyze_tracks, pose_tracks
        from test_motion_interaction import SK, standing
        r, p = standing(90, "stand", (0., 1.044, 0.))
        way = np.zeros_like(p)
        way[:, 2] = 1.6*np.clip((np.arange(90)-10)/50., 0., 1.)
        board = dict(name="board", origin=[0, 0, 0], keys=[dict(frame=10, position=[0, 0, 0], ease="linear"), dict(frame=60, position=[0, 0, 1.6])])
        contacts = [dict(joint=s+"-foot", startFrame=0, endFrame=90, object="board") for s in ("left", "right")]
        for slip, start, end in ((0., 0, 90), (.12, 0, 90), (0., 20, 56), (.12, 20, 56)):
            with self.subTest(slip=slip, start=start):
                own = slip*np.clip((np.arange(90)-40)/12., 0., 1.)
                data = pose_tracks(r, p+way+own[:, None]*[1., 0., 0.], SK, 30)
                args = dict(source="inbox/a.npz", startFrame=start, endFrame=end, interaction=dict(all=True, scene=dict(objects=[board], contacts=contacts)))
                with patch.object(plugin, "source"), patch.object(engine, "arrays", return_value=data):
                    report = analyze_tracks({key: track[start:end] for key, track in data.items()}, SK, 30, args, start)
                rows, _ = self.rows(status("motion_analyze", **report))
                self.assertEqual([row.get("value") for row in rows if row["code"] == "foot_slide"], [slip, slip] if slip else [])
                self.assertEqual(report["footSlide"]["metres"], slip)
                self.assertEqual(report["metrics"]["footSlideMetres"], slip)
                self.assertEqual(report["metrics"]["footSlideFrames"], [40, 53] if slip else None)

    def test_slide_rounding_keeps_only_the_matching_foot(self):
        report = self.slide_report(.55051)
        self.assertEqual(report["footSlide"]["metres"], .5505)
        rows, _ = self.rows(status("motion_analyze", **report))
        self.assertEqual([(one["status"], one["value"], one.get("args", {}).get("part")) for one in rows if one["code"] == "foot_slide"],
                         [("failed", .551, "left-foot")])

    def test_slide_summary_defers_to_the_matching_foot(self):
        report = self.slide_report(.55)

        def slides():
            rows, _ = self.rows(status("motion_analyze", **report))
            return [one for one in rows if one["code"] == "foot_slide"]
        self.assertEqual(report["footSlide"]["metres"], .55)
        found = slides()
        self.assertEqual(len(found), 1)
        self.assertEqual((found[0]["status"], found[0]["args"]["part"]), ("failed", "left-foot"))
        report["footSlide"]["metres"] = .56
        self.assertEqual(len(slides()), 2)
        report["footSlide"]["metres"] = .55
        report["footSlide"]["framesExclusive"] = [6, 25]
        self.assertEqual(len(slides()), 2)

    def test_audition_keeps_the_neck_segment_and_bound(self):
        from motion_audition import _compact
        from motion_quality import analyze_tracks, pose_tracks
        from scipy.spatial.transform import Rotation
        from test_motion_ik import pose
        sk, r, p = pose(77)
        r[4:9, 5] = Rotation.from_euler("x", 120., degrees=True).as_matrix()
        args = dict(source="inbox/a.npz", biomechanics=dict(limits=[dict(metric="neckSwing", kind="hard", maxDegrees=65.)]))
        report = analyze_tracks(pose_tracks(r, p, sk, 30), sk, 30, args, 0, probe=lambda *_: {})
        take = _compact(report, {}, 0, "b"*64)
        rows, _ = self.rows(status("motion_audition", candidates=[take]))
        neck, = [one for one in rows if one["code"] == "neck_swing"]
        self.assertIn("Neck2", neck["text"])
        self.assertEqual((neck["args"]["part"], neck["unit"]), ("Neck2", "degrees"))

    def test_low_foot_motion_is_separate_from_planted_drift(self):
        import numpy as np
        from compose import skeleton
        import motion_quality
        sk, name = skeleton(77), "inbox/a.npz"
        turns = np.tile(np.eye(3), (30, 77, 1, 1))
        way = np.tile([0., 1., 0.], (30, 1))

        def read(x):
            way[:, 0] = x
            data = motion_quality.pose_tracks(turns, way, sk, 30)
            report = motion_quality.analyze_tracks(data, sk, 30, dict(source=name), 100)
            rows, info = self.rows(status("motion_analyze", artifacts=[dict(type="motion.report", sourceSha256="a"*64)],
                                          link=dict(sources=[name], sourceHashes={name: "a"*64}), **report))
            self.assertTrue(info["complete"])
            return report["footSlide"], rows

        t = np.arange(30)
        slide, rows = read(np.interp(t, [5, 24], [0., .55]))
        self.assertEqual((slide["metres"], slide["framesExclusive"]), (.55, [105, 125]))
        self.assertEqual(len(rows), 1)
        one = rows[0]
        self.assertEqual((one["code"], one["status"], one["level"], one["source"], one["frames"]), ("foot_slide", "measured", "warning", 0, [105, 124]))
        self.assertEqual((one["value"], one["unit"], one["fix"]), (.55, "m", slide["note"]))
        unknown, rows = read(.03*t)
        self.assertEqual((rows[0]["status"], rows[0]["text"]), ("inconclusive", unknown["note"]))
        self.assertEqual(read(0.)[1], [])

    def test_score_scope_for_an_edit_keeps_the_original_measurement(self):
        for fields in [dict(score=92), dict(scoreV2=100, score=92)]:
            keys = dict(rules=3, interaction=dict(counts={}, **fields))
            def read(clips):
                rows, _ = self.rows(status(keys=keys, clips=clips))
                return next(r for r in rows if r["code"] == "score")
            fresh, edited = read([]), read([dict(startFrame=12, endFrame=52)])
            self.assertIn("inherited", edited["text"])
            self.assertNotIn("inherited", fresh["text"])
            self.assertEqual(fresh, dict(edited, text=fresh["text"]))

    def test_a_key_pose_report(self):
        keys = dict(rules=3, targets=[dict(frame=4, joint="left-hand", errorMetres=.05, toleranceMetres=.02, passed=False), dict(frame=5, joint="left-hand", errorMetres=.001, passed=True)],
                    contacts=[dict(joint="left-hand", startFrame=2, endFrame=9, toleranceMetres=.02, maxDriftMetres=.03, driftFrame=6, passed=False)],
                    reach=[dict(joint="right-hand", startFrame=1, endFrame=3, maxShortfallMetres=.2, peakFrame=2), dict(joint="right-hand", startFrame=1, endFrame=3, maxShortfallMetres=.0001, peakFrame=2)],
                    interaction=dict(score=50, scoreV2=40, counts=dict(error=1, warning=2, note=4), worst=[finding(7, "error", fix="Move it.")], next=[dict(category="flow", severity="warning", frame=9, text="Two")]),
                    warnings=["'door' is late at frame 12.", "Look at the whole.", "Finding 7", "It goes wrong at frame 3. The take fails for it.", "4 more warnings are left out, the next ones show when these are solved."])
        by, info = self.by(status(checks=[dict(name="limb_reach", status="failed"), dict(name="ue_asset_reload", status="not_verified"), dict(name="artifact_integrity", status="passed")], keys=keys))
        self.assertEqual(sorted(by), ["clipping", "contact_drifts", "flow_more", "limb_reach", "out_of_reach", "score", "target_missed", "ue_asset_reload", "warning"])
        # 7 findings, 2 of them told, and 4 warnings.
        self.assertEqual((info["more"], info["missing"], info["complete"], info["rules"]), (9, [], False, 3))
        self.assertEqual(by["clipping"], dict(code="clipping", group="clearance", status="failed", text="Finding 7", of=0, frames=[7, 8], at=7, seconds=[.233, .3], value=.1, limit=.02, unit="m", fix="Move it.", args=dict(part="left-hand")))
        self.assertEqual((by["target_missed"]["frames"], by["target_missed"]["limit"], by["ue_asset_reload"]["status"]), ([4, 4], .02, "inconclusive"))
        self.assertEqual((by["score"]["value"], by["score"]["args"]["rules"]), (40, 3))
        rows, _ = self.rows(status(keys=keys))
        # Also what names no frame, and what fails the take although no check says so.
        self.assertEqual([(row["text"].split(".")[0], level(row), row.get("frames")) for row in rows if row["code"] == "warning"],
                         [("It goes wrong at frame 3", "failed", [3, 3]), ("'door' is late at frame 12", "warning", [12, 12]), ("Look at the whole", "warning", None)])
        self.assertEqual(findings.code("joint_kneeTurn"), "joint_knee_turn")
        import motion_readback
        self.assertEqual(motion_readback.FAILS.strip(), findings.FAILS)

    def test_the_job_s_own_warnings_are_there(self):
        for texts in (["scene.glb could not be made"], ["The clip is short.", "Nothing moves at frame 4."]):
            rows, info = self.rows(status("motion_compose", warnings=texts))
            self.assertEqual(([row["text"] for row in rows], info["complete"]), (texts, True))
        rows, info = self.rows(status("motion_compose", warnings=["9 more notes about things are left out."]))
        self.assertEqual((rows, info["more"]), ([], 9))
        # "frames 60" is a length, and a frame of a source is none of the take.
        rows, _ = self.rows(status("motion_compose", warnings=["frames 60 leaves out the last 30 frames of base.", "Clip 2 ends at frame 50 of its source."]))
        self.assertFalse([row for row in rows if "frames" in row])

    def test_a_report_that_was_cut_without_a_word_is_not_everything(self):
        missing = lambda *a, **k: self.rows(status(*a, **k))[1]["missing"]  # noqa: E731
        texts = [f"Sentence {k}." for k in range(12)]
        self.assertEqual((missing(keys=dict(warnings=texts[:9])), missing(keys=dict(warnings=texts[:10])), missing(keys=dict(warnings=[*texts[:3], "7 more warnings are left out, the next ones show."]))),
                         ([], ["keys.warnings"], ["keys.warnings"]))
        far = [dict(joint="left-hand", startFrame=k, endFrame=k+1, maxShortfallMetres=.006, peakFrame=k) for k in range(24)]
        self.assertEqual((missing(keys=dict(reach=far[:23])), missing(keys=dict(reach=far))), ([], ["keys.reach"]))
        # Both in one report, as the solver cuts them, and not a number anywhere.
        rows, info = self.rows(status(keys=dict(reach=far, warnings=texts[:10])))
        self.assertEqual((info["complete"], info["more"], info["missing"], len(rows)), (False, 0, ["keys.reach", "keys.warnings"], 10))
        leaps = [dict(metric="rootLeapMetres", value=2., limit=.5, frames=[k, k+2]) for k in range(6)]
        self.assertEqual((missing("motion_analyze", artifacts=[], issues=leaps[:5]), missing("motion_analyze", artifacts=[], issues=leaps)), ([], ["issues"]))
        person, through = dict(name="a", passed=True, warnings=[]), ["'staff' of a goes through b's chest at frame 5.", "'cup' floats 0.10 m from a's left hand.", "'rope' of a goes right through b's head at frame 9."]
        self.assertEqual((missing("motion_scene", performers=[person], warnings=through[:2]), missing("motion_scene", performers=[person], warnings=through)), ([], ["result.warnings"]))

    def test_verified_repair_context_is_read_only_in_keys(self):
        item = finding(14, fix="Open the hand here.")
        test = dict(worstIndex=0, trialState="unverified", **{k: item[k] for k in ("frame", "part", "kind", "category")})
        keys = dict(rules=57, repairTrials=[test],
                    interaction=dict(worst=[item], counts=dict(error=0, warning=1, note=0)))
        rows, info = self.rows(status(keys=keys))
        self.assertEqual(info["missing"], [])
        self.assertTrue(rows[0]["fix"].startswith("Unverified option."), rows)
        self.assertEqual(item["fix"], "Open the hand here.")
        # A stale index must stay visible, as must a field in the wrong report.
        test["frame"] += 1
        self.assertIn("keys.repairTrials", self.rows(status(keys=keys))[1]["missing"])
        self.assertIn("result.repairTrials", self.rows(status(repairTrials=[test]))[1]["missing"])

    def test_one_overlap_is_told_once(self):
        """As in the benchmark report of the low supercar, which had it as a measurement, twice as a finding and as a sentence."""
        hole = lambda k, thing="sill", **more: dict(dict(part="left-leg", where="left thigh", obstacle=thing, startFrame=k-5, endFrame=k+6, peakFrame=k, depthMetres=.1), **more)  # noqa: E731
        text = "The left thigh is 10 cm inside sill at frame 40 (frames 35 to 45)."
        interaction = dict(counts=dict(error=3, warning=1, note=0), worst=[finding(40, "error", frames=[35, 46], text=text, part="left-leg"), finding(40, kind="hand_through", category="grip", text=text, part="left-leg")],
                           next=[dict(category="clearance", severity="error", frame=70, text="The left thigh is 10 cm inside post at frame 70 (frames 65 to 75).")])
        keys = dict(clearance=[hole(40), hole(70, "post"), hole(120)], interaction=interaction,
                    warnings=["left-leg is 0.10 m inside 'sill' at frame 40 (frames 35 to 45). The shortest way out is 0.10 m up.", "left-leg is 0.10 m inside 'roof' at frame 40 (frames 35 to 45). Another thing."])
        long = [dict(CLIP, frames=200)]
        rows, info = self.rows(status(checks=[dict(name="body_clearance", status="failed")], artifacts=long, keys=keys))
        self.assertEqual([(row["code"], row.get("at")) for row in rows], [("body_clearance", None), ("clipping", 40), ("clipping", 70), ("clipping", 120), ("thing_inside", 40)])
        self.assertEqual((rows[1]["text"], rows[1]["fix"], rows[1]["limit"], rows[1]["status"]), (text, "The shortest way out is 0.10 m up.", .02, "failed"))
        self.assertEqual(rows[3]["text"], "The left thigh is 10 cm inside sill at frame 120 (frames 115 to 125).")
        # Three findings of four are told, and the fourth is the overlap at frame 120.
        self.assertEqual((info["more"], info["complete"]), (0, True))
        # In an edit the findings leave out what the clip had before, so nobody knows whether it is that one.
        self.assertEqual(self.rows(status(artifacts=long, keys=keys, clips=[{}]))[1]["more"], 1)
        # The report has at most 24 overlaps.
        self.assertEqual(self.rows(status(keys=dict(clearance=[hole(50, f"bar{k}") for k in range(24)])))[1]["missing"], ["keys.clearance"])

    def test_one_place_out_of_reach_is_told_once(self):
        missed = [dict(frame=k, joint="left-hand", errorMetres=.05, toleranceMetres=.02, passed=False) for k in (4, 6, 40)]
        keys = dict(targets=missed, reach=[dict(joint="left-hand", startFrame=2, endFrame=9, maxShortfallMetres=.2, peakFrame=5)],
                    contacts=[dict(joint="left-hand", startFrame=3, endFrame=8, maxDriftMetres=.2, driftFrame=5, passed=False)], warnings=["leftHand is 0.20 m out of reach at frame 5 (frames 2 to 8). Move the pelvis."])
        rows, info = self.rows(status(keys=keys))
        self.assertEqual([(row["code"], row["at"]) for row in rows], [("out_of_reach", 5), ("target_missed", 40)])
        self.assertRegex(rows[0]["text"], "so it misses 2 places there and does not stay on what it holds")
        self.assertEqual((rows[0]["fix"], info["complete"]), ("Move the pelvis.", True))

    def test_a_limb_is_measured_by_the_rules_of_its_report(self):
        keys = lambda far, **more: dict(reach=[dict(joint="left-hand", startFrame=2, endFrame=9, maxShortfallMetres=far, peakFrame=5)], **more)  # noqa: E731
        codes = lambda report: [row["code"] for row in self.rows(status(keys=report))[0]]  # noqa: E731
        self.assertEqual((codes(keys(.021, rules=3)), codes(keys(.03, rules=3)), codes(keys(.0199, rules=3))), (["out_of_reach"], ["out_of_reach"], []))
        with patch.dict(motion_rules.TABLE["values"]["reach.target"], before={"2": .05}):
            self.assertEqual((codes(keys(.03, rules=2)), codes(keys(.03, rules=3)), codes(keys(.06, rules=2))), ([], ["out_of_reach"], ["out_of_reach"]))
        # A newer engine has rules that nobody knows here.
        self.assertEqual(self.rows(status(keys=keys(.03, rules=motion_rules.NOW+1)))[1]["missing"], ["keys.rules"])

    def test_grades(self):
        limits = [dict(metric=name, kind=kind, bound="maxDegrees", limit=5, value=value, peakFrame=9, status=word, action="review_angle") for name, kind, value, word in (
            ("neckSwing", "soft", 9., "failed"), ("leftThighSwing", "hard", 9., "failed"), ("trunkLean", "hard", None, "inconclusive"), ("neckTwist", "soft", 1., "passed"))]
        by, _ = self.by(status("motion_compose", biomechanics=dict(activity="walk", status="failed", limits=limits, hints=[])))
        self.assertEqual({code: level(row) for code, row in by.items()}, dict(left_thigh_swing="failed", trunk_lean="inconclusive", neck_swing="warning"))
        slide = lambda foot, own: dict(foot=foot, startFrame=5, endFrame=9, metres=.2, inSource=own)  # noqa: E731
        seams = [dict(feet=dict(slides=[slide("left", True), slide("right", False)]))]
        check = dict(name="seam_sliding", status="inconclusive", reason="The right foot slides 0.20 m while it is down, frames 5 to 9. Do this.")
        rows, _ = self.rows(status("motion_compose", checks=[check], seams=seams))
        self.assertEqual([(row["code"], level(row), row["args"]["part"], row.get("fix")) for row in rows], [("seam_sliding", "warning", "right-foot", "Do this."), ("seam_slide", "note", "left-foot", None)])
        self.assertEqual(level(self.rows(status("motion_compose", checks=[check], seams=[dict(feet=dict(slides=[slide("left", True)]))]))[0][0]), "note")
        self.assertEqual(self.rows(status("motion_compose", checks=[dict(check, reason="Not measured: no foot stands still near a join.")]))[0][0]["status"], "inconclusive")
        quality = dict(acceptedCount=2, targetAccepted=4, totalSamples=16, passed=False, attempts=[dict(passed=False)])
        rows, info = self.rows(status("kimodo_generate", checks=[dict(name="numerical_quality", status="partial")], quality=quality, candidates=[]))
        self.assertEqual([(row["status"], row["value"], row["limit"], info["complete"]) for row in rows], [("failed", 2, 4, True)])
        rows, _ = self.rows(status("motion_audition", checks=[dict(name="audition_constraints", status="inconclusive")], candidates=[dict(index=1, status="measured", issues=[], issueCount=0)]))
        self.assertEqual([level(row) for row in rows], ["note"])
        for word, reason, says in (("failed", "regression", "it made max root step worse"), ("inconclusive", "missing_evidence", "could not be measured")):
            rows, _ = self.rows(status("motion_compose", checks=[dict(name="time_map_guard", status=word)], timeMap=dict(status="reverted", reason=reason, regressions=["maxRootStepMetres"]),
                                       warnings=["Nothing was retimed: the timeMap was reverted. Change the keys and try again."]))
            self.assertEqual([(row["code"], row["status"], row["fix"]) for row in rows], [("time_map_guard", "failed", "Change the keys and try again.")])
            self.assertIn(says, rows[0]["text"])
        rows, _ = self.rows(status("motion_perform", checks=[dict(name="contacts_kept", status="failed", maxMetres=.05)], kept={"left-foot": .05, "right-foot": 0.}))
        self.assertEqual((rows[0]["value"], rows[0]["limit"], rows[0]["args"]["part"]), (.05, .01, "left-foot"))

    def test_fits(self):
        """One take that is not possible, without a finding of its own, as fits are saved: three findings and three warnings, and the rest only counted."""
        clips = [dict(CLIP, candidate=k, keys=dict(failedTargets=k, failedContacts=0, outOfReach=1, overlaps=0)) for k in (1, 2)]
        lone = {k: v for k, v in finding(5).items() if k in ("kind", "severity", "frame", "text")}
        takes = [dict(take=1, kit="sedan", passed=False, verdict="not possible", reason="the head still goes 0.05 m into 'roof' at frame 9", score=40, counts={}, worst=[], warnings=[]),
                 dict(take=2, kit="van", passed=True, verdict="passed", score=80, scoreV2=70, counts=dict(error=1, warning=19), worst=[lone], warnings=["One.", "Two.", "Three."])]
        check = dict(name="fit_takes", status="inconclusive", reason="1 of 2 kits passed.")
        rows, info = self.rows(status("motion_fit", checks=[check], artifacts=clips, takes=takes, passed=1, count=3, notMade=[dict(kit="bus", reason="It has no door")]))
        self.assertEqual([(row["code"], row["status"], row.get("of"), row.get("args", {}).get("take")) for row in rows][:6],
                         [("fit_takes", "failed", None, None), ("take_failed", "failed", 0, 1), ("kit_not_made", "failed", None, None), ("score", "measured", 0, 1), ("score", "measured", 1, 2), ("clipping", "measured", 1, 2)])
        self.assertIn("goes 0.05 m into 'roof'", rows[1]["text"])
        self.assertEqual((rows[5]["frames"], rows[4]["value"], rows[4]["args"]["rules"]), ([5, 5], 80, 1))
        # 19 findings, 1 target and 1 limb of the first take, 2 and 1 of the second. The second may have more than three warnings.
        self.assertEqual((info["more"], info["missing"]), (19+2+3, ["takes.warnings"]))
        lost = status("motion_fit", artifacts=[], takes=[dict(takes[0])])
        self.assertEqual(self.rows(lost)[1]["missing"], ["takes.targets"])
        self.assertEqual(findings.build(lost)["findings"][-1]["text"], "This list is not everything: nobody can tell how much is missing from the targets of the takes.")

    def test_a_scene_as_its_summary_tells_it(self):
        from motion_cast_files import summary
        hole = lambda k: dict(part="head", where="head", obstacle=f"bar{k}", startFrame=k, endFrame=k+1, peakFrame=k, depthMetres=.1)  # noqa: E731
        good = dict(passed=True, targets=[], warnings=[])
        bad = dict(passed=False, targets=[dict(frame=k, joint="left-foot", errorMetres=.3, toleranceMetres=.02, passed=False) for k in range(12)], clearance=[hole(k) for k in range(9)],
                   warnings=[f"Sentence {k}." for k in range(11)], interaction=dict(score=20, scores={}, scoreV2=10, worst=[finding(3)]))
        person = lambda name, keys: dict(name=name, number="ab".index(name)+1, path=f"jobs/x/{'ab'.index(name)+1}/motion.npz", characterScale=1., start=None, keys=keys)  # noqa: E731
        saved = dict(schema="x", passed=False, fps=30, frames=100, performers=[person("a", good), person("b", bad)], looks=[], reactions=[], reviewFrames=[], rounds=1,
                     touches=[dict(who="a.left-hand", on="b.chest", passed=False, startFrame=1, endFrame=4, why="a.left-hand stops 0.10 m away from b.chest at frame 1.", missMetres=.1), dict(who="a.left-hand", on="b.chest", passed=True)],
                     between=[dict(parts=["b.left-hand", "a.chest"], metres=.1, startFrame=6, endFrame=9, peakFrame=8)],
                     warnings=["touches[0]: a.left-hand stops 0.10 m away from b.chest at frame 1.", "b's left hand is 0.10 m inside a's chest at frame 8 (frames 6 to 8). Move it.", "scene.glb could not be made"])
        clips = [dict(CLIP, performer="b"), dict(CLIP, performer="a")]
        missed = [dict(name="effector_targets", status="failed")]
        rows, info = self.rows(status("motion_scene", checks=missed, artifacts=clips, **json.loads(json.dumps(summary(saved, {})))))
        codes = [row["code"] for row in rows]
        self.assertEqual({code: codes.count(code) for code in codes}, dict(effector_targets=1, target_missed=8, clipping=7, touch_missed=1, bodies_overlap=1, score=1, warning=6, file_not_made=1))
        # The frames of a row belong to the motion of that person. A row about two of them goes to the first.
        # A touch was missed too, so nobody can say whose fault the check is, and the file of the scene is nobody's.
        owner = lambda row: (row.get("of"), row.get("args", {}).get("performer"))  # noqa: E731
        self.assertEqual({row["code"]: owner(row) for row in rows if row["code"] not in ("warning", "file_not_made")},
                         dict(effector_targets=(None, None), target_missed=(0, "b"), clipping=(0, "b"), touch_missed=(1, "a"), bodies_overlap=(0, "b"), score=(0, "b")))
        self.assertEqual({owner(row) for row in rows if row["code"] in ("warning", "file_not_made")}, {(0, "b"), (None, None)})
        self.assertEqual([owner(row) for row in rows if "scene.glb" in row["text"]], [(None, None)])
        self.assertEqual(next(row for row in rows if row["code"] == "bodies_overlap")["fix"], "Move it.")
        self.assertEqual((info["more"], info["missing"]), (5, ["performers.missedTargets", "performers.clearance", "performers.warnings", "performers.contacts"]))
        # Three findings are the most that a summary has. One warning alone is all there was.
        for worst, more in (([finding(3)], []), ([finding(3, "error")], ["performers.interaction"]), ([finding(k, category="cba"[k]) for k in range(3)], ["performers.interaction"])):
            saved["performers"] = [person("a", dict(good, interaction=dict(score=1, scores={}, worst=worst)))]
            self.assertEqual(self.rows(status("motion_scene", artifacts=clips, **json.loads(json.dumps(summary(saved, {})))))[1]["missing"], more)

    def test_a_check_of_a_scene_is_not_blamed_on_whoever_comes_first(self):
        clips = [dict(CLIP, performer="anna"), dict(CLIP, performer="ben")]
        checks = [dict(name=name, status="failed") for name in ("effector_targets", "limb_reach", "body_clearance")]+[dict(name="ue_asset_reload", status="not_verified")]
        hole = dict(part="head", obstacle="bar", startFrame=1, endFrame=3, peakFrame=1, depthMetres=.1)
        anna, ben = dict(name="anna", passed=True, warnings=[]), dict(name="ben", passed=False, warnings=[], missedTargets=[dict(frame=4, joint="left-foot", errorMetres=.3, passed=False)])
        whose = lambda *people, **more: {row["code"]: (row.get("of"), row.get("args", {}).get("performer")) for row in self.rows(  # noqa: E731
            status("motion_scene", checks=checks, artifacts=clips, performers=list(people), warnings=["scene.glb could not be made"], **more))[0]}
        nobody, bens = (None, None), (1, "ben")
        self.assertEqual(whose(anna, ben), dict(effector_targets=bens, limb_reach=bens, body_clearance=nobody, ue_asset_reload=nobody, target_missed=bens, file_not_made=nobody))
        self.assertEqual(whose(anna, dict(ben, clearance=[hole]))["body_clearance"], bens)
        # Two who did not pass, a touch that was missed, and one body in the other are the fault of nobody alone.
        both = whose(dict(anna, passed=False), dict(ben, clearance=[hole]))
        self.assertEqual((both["effector_targets"], both["limb_reach"], both["body_clearance"]), (nobody, nobody, bens))
        self.assertEqual(whose(anna, ben, touches=[dict(who="anna.left-hand", on="ben.chest", passed=False)])["effector_targets"], nobody)
        self.assertEqual(whose(anna, dict(ben, clearance=[hole]), between=[dict(parts=["ben.head", "anna.chest"], metres=.1, peakFrame=2)])["body_clearance"], nobody)
        # A name can be a word. It counts where the engine writes a name, and not in every "a".
        for text, name in (("a's left foot slides 0.10 m while it is down.", "a"), ("b is 0.40 m away from where scene 1 left b.", "b"), ("The files of b for Unreal or Blender could not be made.", "b"),
                           ("The life of a and b has no room.", "a"), ("touches[0]: b.left-hand is near.", "b"), ("Not all files beside a motion could be made.", None), ("a.glb could not be made.", None)):
            row, = self.rows(status("motion_scene", artifacts=[dict(CLIP, performer="a"), dict(CLIP, performer="b")], performers=[dict(name=name, passed=True) for name in "ab"], warnings=[text]))[0]
            self.assertEqual((row.get("args", {}).get("performer"), "of" in row), (name, name is not None), text)

    def test_a_film(self):
        look = [dict(kind="hidden-hand", side="left", shot=2, frame=54, startFrame=52, endFrame=58, text="Where is it?"),
                dict(kind="camera", shot=2, frame=50, startFrame=50, endFrame=80, text="The camera of this shot moves."), dict(kind="unseen", shot=2, frame=60, startFrame=60, endFrame=62, text="The feet are outside.")]
        shots = [dict(shot=2, startFrame=50, endFrame=80, takeStart=0)]
        film = dict(rules=1, shots=[dict(shot=2, cameraDegrees=20., legsOutsideSeconds={}, otherPersonFrames=[])])
        check = dict(name="follow_review", status="not_verified", reason="9 places to compare with the pictures, see result.look.")
        rows, info = self.rows(status("motion_follow", checks=[check], link=dict(film=film), shots=shots, look=look, lookCount=9, notFitted=[1], notesNotUsed=[{}, {}]))
        # Shot 2 is the first of the take, so frame 54 of the film is frame 4 of the motion.
        self.assertEqual([(row["code"], level(row), row.get("frames"), row.get("at")) for row in rows],
                         [("follow_review", "inconclusive", None, None), ("look_unseen", "inconclusive", [10, 11], 10), ("look_camera", "warning", [0, 29], 0), ("shots_not_fitted", "warning", None, None),
                          ("look_hidden-hand", "note", [2, 7], 4), ("notes_not_used", "note", None, None)])
        self.assertEqual((info["more"], info["missing"]), (6, []))
        # Whether the camera moved could not be seen: the sentence as motion_follow writes it.
        import numpy as np
        from motion_follow import travel_rows
        lost = SimpleNamespace(followed=np.zeros(9, bool), went=None, path=None, size=(480, 854), steady=np.tile(np.eye(3), (9, 1, 1)), at=np.arange(9), start=50, end=80, count=30)
        (camera,), degrees = travel_rows(lost, 1000.)
        self.assertIsNone(degrees)
        rows, _ = self.rows(status("motion_follow", link=dict(film=dict(rules=1, shots=[dict(shot=2, cameraDegrees=None, backgroundLost=True)])), shots=shots, look=[dict(camera, shot=2)], lookCount=1))
        self.assertEqual([(row["code"], row["status"], "level" in row, row["frames"]) for row in rows], [("look_camera", "inconclusive", False, [0, 29])])

    def test_a_review_and_a_generation(self):
        film = dict(path="motions/a/sheet.png", type="image", role="preview", sourceSha256="0"*64)
        hashes, shown = {"jobs/c/motion.npz": "2"*64, "jobs/b/motion.npz": "0"*64}, dict(performers=["a", "b"], problems=[dict(frame=7, text="The left thigh is inside sill.")])
        rows, info = self.rows(status("kimodo_review", artifacts=[film], link=dict(sources=list(hashes), sourceHashes=hashes), **shown))
        self.assertEqual(([(row["code"], level(row), row["source"], row["frames"], "args" in row) for row in rows], info["missing"]), ([("problem", "warning", 1, [7, 7], False)], ["problems"]))
        # Only where the answer does not list the file do the sentence and args name it and its frames.
        for link, args in ((dict(sources=["jobs/c/motion.npz"], sourceHashes=hashes), dict(source="jobs/b/motion.npz", first=7, last=7)), (dict(sources=[]), dict(first=7, last=7))):
            row, = self.rows(status("kimodo_review", artifacts=[film], link=link, **shown))[0]
            self.assertEqual((row["args"], row["text"], {"of", "source", "frames"} & set(row)), (args, "The left thigh is inside sill (frame 7).", set()))
        rows, _ = self.rows(status("motion_editor_import", artifacts=[dict(path="a/editor.json", type="editor.report", role="metadata")], link=dict(sources=["jobs/b/motion.npz"], sourceHashes={"jobs/b/motion.npz": "0"*64}),
                                   frames=60, hands=[dict(joint="left-hand", on="body", frames=5, missedFrames=2, peakFrame=31, passed=False)]))
        self.assertEqual([(row["status"], row["source"], row["frames"], row["at"], row["args"]) for row in rows], [("failed", 0, [31, 31], 31, dict(part="left-hand"))])
        take = lambda k, **more: dict(dict(candidate=k, sha256="0"*64, metrics={}, profile={}, generationFingerprint="1"*64, seed=1, batch=1, sample=k, batchSize=2, sceneSummary=dict(status="passed")), **more)  # noqa: E731
        bio = dict(activity="walk", status="measured", softWarnings=5, hardFailures=0, unknownCount=0, highlights=[dict(metric="airFraction", kind="soft", status="failed", value=.4, limit=.25, action="review_support", peakFrame=None)]*4)
        rows, info = self.rows(status("kimodo_generate", artifacts=[dict(CLIP, candidate=1), dict(CLIP, candidate=2)], candidates=[take(1), take(2, biomechanics=bio)], samples=2, model="x", device="cpu", seed=1,
                                      warnings=["Candidate 2: The character teleports in frames 38 to 39."]))
        self.assertEqual([(row["code"], row["of"], row["args"]["take"], row.get("frames")) for row in rows], [("air_fraction", 1, 2, None)]*4+[("warning", 1, 2, [38, 39])])
        self.assertEqual((rows[-1]["text"], info["more"], info["missing"]), ("The character teleports in frames 38 to 39.", 1, []))

    def test_a_long_list_keeps_the_worst_and_says_how_many_are_missing(self):
        many = [finding(k, "note" if k % 2 else "error") for k in range(200)]
        clip = [dict(CLIP, frames=300)]
        rows, info = self.rows(status(artifacts=clip, interaction=dict(findings=many, counts=dict(error=100, warning=0, note=100))))
        # The last of the 64 says that there is more.
        self.assertEqual((len(rows), info["more"], {row["status"] for row in rows}), (63, 200-63, {"failed"}))
        wide = [dict(finding(k), text=str(k)+"字"*299, fix="字"*299) for k in range(60)]
        rows, info = self.rows(status(artifacts=clip, interaction=dict(findings=wide, counts=dict(warning=60))))
        self.assertGreater(len(rows), 8)
        self.assertEqual(len(rows)+info["more"], 60)
        long = "One thing is wrong here. "+"Then it goes on and on. "*30
        row, = self.rows(status("motion_compose", warnings=[long]))[0]
        self.assertTrue(row["text"].endswith(".") and row["fix"].startswith("Then it goes on"))

    def test_rules_are_told_or_unknown_but_never_guessed(self):
        rules = lambda answer: findings.build(answer)["findingsInfo"]["rules"]  # noqa: E731
        self.assertEqual(rules(status("motion_analyze", link=dict(rules=3))), 3)
        self.assertEqual(rules(status(keys=dict(interaction=dict(score=1, scoreV2=1)))), 2)
        self.assertEqual(rules(status(keys=dict(interaction=dict(score=1)))), 1)
        self.assertIsNone(rules(status(keys=dict(rules=motion_rules.NOW+1))))
        self.assertIsNone(rules(status("motion_analyze", interaction=dict(score=1, scoreV2=1, counts={}))))

    def test_what_cannot_be_read_costs_itself_and_is_told(self):
        check = [dict(name="limb_reach", status="failed")]
        for keys, missing in ((dict(targets=[dict(passed=False)]), "keys.targets"), (dict(interaction=dict(worst=[dict(severity="new", text="x")])), "keys.interaction"), (5, "keys"), (dict(warnings=7), "keys.warnings")):
            with self.subTest(keys):
                rows, info = self.rows(status(checks=check, keys=keys))
                self.assertEqual([row["code"] for row in rows], ["limb_reach"])
                self.assertIn(missing, info["missing"])
        # The others of the same report stay.
        rows, info = self.rows(status(interaction=dict(findings=[finding(3), finding(4, "new"), finding(5)], counts=dict(warning=3))))
        self.assertEqual(([row["at"] for row in rows], info["missing"]), ([3, 5], ["interaction"]))
        self.assertEqual(self.rows(dict(status(), rlink={}))[1]["missing"], ["checks"])
        for broken in (dict(status(), rlink=dict(checks=3, artifacts=4, seams=5)), status(performers=3, candidates="x", takes=[None], look=[1])):
            self.assertFalse(self.rows(broken)[1]["complete"])
        for other in (None, [], dict(state="running"), dict(id="a", state="cancelled", error="no"), dict(status(), result=None), {k: v for k, v in status().items() if k != "result"}):
            self.assertIs(findings.beside(other), other)

    def test_a_damaged_answer_costs_at_most_the_list(self):
        """Numbers that no float can hold, wrong kinds of values and missing fields, thousands of them, always the same ones."""
        huge, chance = 10**400, random.Random(23)
        rows, info = self.rows(status(checks=[dict(name="limb_reach", status="failed")], keys=dict(targets=[dict(frame=4, joint="left-hand", errorMetres=huge, passed=False), dict(frame=5, joint="left-hand", errorMetres=.05, passed=False)])))
        self.assertEqual(([row["code"] for row in rows], info["missing"]), (["limb_reach", "target_missed"], ["keys.targets"]))
        self.assertEqual(self.rows(status(interaction=dict(findings=[], counts=dict(error=huge))))[1]["missing"], ["interaction"])
        # The sentence of a finding is good without its number.
        row, = self.rows(status(interaction=dict(findings=[finding(3, value=huge)], counts=dict(warning=1))))[0]
        self.assertEqual((row["text"], {"value", "limit", "unit"} & set(row)), ("Finding 3", set()))
        with patch.object(findings, "build", side_effect=RecursionError):
            answer = status(keys={})
            found = findings.beside(answer)
        self.assertEqual({k: v for k, v in found["rlink"].items() if k not in ("findings", "findingsInfo")}, answer["rlink"])
        self.assertEqual((found["rlink"]["findingsInfo"]["missing"], found["rlink"]["findingsInfo"]["complete"], [row["code"] for row in found["rlink"]["findings"]]), (["everything"], False, ["not_everything"]))
        values = huge, -huge, None, "x", "", [], {}, 0, -1, .5, float("nan"), True, [None], dict(status="failed"), "at frame 7", 10**20

        def places(node):
            for key, value in list(node.items() if isinstance(node, dict) else enumerate(node)):
                yield node, key
                if isinstance(value, (dict, list)):
                    yield from places(value)
        # Without what is only big: the measurements.
        small = [json.dumps({k: {n: v for n, v in answer[k].items() if n not in ("metrics", "profile", "timing", "analysis", "audition")} if k in ("rlink", "result") else v for k, v in answer.items()}) for answer in (
            *RECORDED.values(), status(keys=dict(clearance=[dict(part="head", obstacle="bar", startFrame=1, endFrame=3, peakFrame=1, depthMetres=.1)], interaction=dict(score=3, counts=dict(error=1), worst=[finding(3)]))),
            status("motion_scene", performers=[dict(name="a", passed=False, warnings=["x"])], touches=[dict(who="a.left-hand", on="b.chest", passed=False)], between=[dict(parts=["a.head", "b.chest"], metres=.1, peakFrame=2)]))]
        for _ in range(1500):
            answer = json.loads(chance.choice(small))
            for _ in range(chance.randint(1, 3)):
                node, key = chance.choice([*places(answer["result"]), *places(answer["rlink"])])
                if chance.random() < .2:
                    node.pop(key)
                else:
                    node[key] = chance.choice(values)
            made = findings.build(answer)["findings"]
            self.assertTrue(len(made) <= 64 and len(json.dumps(made, allow_nan=False)) and all(row["text"] and len(row["text"]) <= 300 for row in made))

    def test_only_a_clear_wish_counts(self):
        self.assertTrue(findings.asked(ASKS))
        self.assertTrue(findings.asked({"ruyi.hyperlink/host": {"findings": [2, 1]}}))
        for meta in (None, {}, [], "x", {"ruyi.hyperlink/host": 1}, *({"ruyi.hyperlink/host": dict(findings=wish)} for wish in (True, 1, [], [2], ["1"], [True], {"1": 1}))):
            with self.subTest(meta):
                self.assertFalse(findings.asked(meta))

    def test_it_needs_no_numbers_library(self):
        code = "import sys, motion_findings as f; f.build(dict(rlink=dict(operation='motion_keyframe', checks=[], artifacts=[]), result=dict(keys=dict(reach=[])))); raise SystemExit('numpy' in sys.modules)"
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
                self.assertEqual({key: told["rlink"].pop(key) for key in ("findings", "findingsInfo")}, findings.build(saved))
                self.assertEqual(told, saved)
        self.assertEqual(findings.build(saved)["findingsInfo"]["rules"], motion_rules.NOW)
        import jsonschema
        schema = json.loads((HERE.parent/"docs/ruyi-hyperlink-v1.schema.json").read_text("utf8"))
        whole = findings.beside(saved)["rlink"]
        self.assertTrue(whole["findings"])
        jsonschema.validate(whole, schema)
        for right in (dict(status="measured", level="note"), dict(source=0, frames=[1, 2], at=1), dict(of=0, frames=[1, 2])):
            jsonschema.validate(dict(whole, findings=[dict(dict(code="a", text="b", status="failed"), **right)]), schema)
        for wrong in (dict(status="warning"), dict(text="x"*301), dict(value="3"), dict(frames=[1, 2]), dict(args=dict(camelCase=1)), dict(level="note"), dict(status="measured", level="bad"), dict(of=0, source=0)):
            with self.subTest(wrong), self.assertRaises(jsonschema.ValidationError):
                jsonschema.validate(dict(whole, findings=[dict(dict(code="a", text="b", status="failed"), **wrong)]), schema)
        self.assertEqual(path.read_bytes(), sealed)
        # The short view has no result, so it has no list either.
        masters = dict(query, scope="masters")
        self.assertEqual(self.ask("kimodo_status", masters, ASKS), self.ask("kimodo_status", masters))
        # The other answers stay as they are.
        for name, arguments in (("kimodo_info", {}), ("kimodo_status", dict(id="0"*32))):
            clean = lambda text: re.sub(r'\\?"(freeVramGiB|updated|free|at)\\?": [^,}]+', "", text)  # noqa: E731
            self.assertEqual(clean(self.ask(name, arguments, ASKS)), clean(self.ask(name, arguments)))


class CodeTests(Rows):
    """Code, time and data beside a sentence. test_motion_said has the sentences themselves."""

    def test_the_list_carries_code_and_data_beside_the_sentence(self):
        sentence = "The pelvis was lowered 0.12 m at frame 30, because the body moves on while the left foot still stands at frame 20."
        unknown = "Something that no table knows."
        rows = findings.build(status(warnings=[sentence, unknown]))["findings"]
        self.assertEqual([(row["code"], row["text"]) for row in rows], [("pelvis_lowered", sentence), ("warning", unknown)])
        self.assertEqual((rows[0]["value"], rows[0]["unit"], rows[0]["seconds"], rows[0]["frames"]), (.12, "m", [1., 1.033], [30, 30]))
        self.assertNotIn("seconds", rows[1])
        thing = findings.build(status(warnings=["left-hand is 0.050 m inside 'table' (frames 30 to 59), and no pose says that it carries the body."]))["findings"][0]
        self.assertEqual((thing["code"], thing["args"]["part"], thing["args"]["object"], thing["seconds"]), ("thing_inside", "left-hand", "table", [1., 2.]))
        # What is no fault of the size that a number has: the sentence keeps it, and no program takes it for the size.
        for sentence, more in (("The feet are above the floor at 0 m in all of the take, so it counts as one leap.", {}), ("2 of 5 accents do not stop on their frame.", dict(value=2, args=dict(total=5))),
                               ("The leftHand wrist is at wristDegrees 40 at frame 12, not at 10. What the hand holds keeps it.", dict(value=40, unit="degrees", args=dict(part="left-wrist", asked=10)))):
            row, = self.rows(status("motion_perform", warnings=[sentence]))[0]
            self.assertEqual({key: row[key] for key in ("value", "limit", "unit", "args") if key in row}, more, sentence)

    def test_a_joint_that_snaps_is_not_called_a_thing(self):
        """The two sentences that the rule for a held thing caught, although they are about the body."""
        rows, _ = self.rows(status(keys=dict(warnings=["LeftForeArm turns 95 degrees from frame 12 to 13. Look at it. Give the move more frames or a pose between.",
                                                       "One knee passes through the other between frames 0 and 40, because the body turns by 90 degrees while it walks and has no time to turn on the spot. Give both about 60 frames."])))
        self.assertEqual([(row["code"], row.get("value"), row.get("args")) for row in rows], [("joint_snaps", 95, dict(part="left-forearm")), ("legs_cross_in_steps", None, None)])

    def test_people_and_what_does_not_fit(self):
        clips, people = [dict(CLIP, performer=name) for name in ("anna", "ben")], [dict(name=name, passed=True, warnings=[]) for name in ("anna", "ben")]
        texts = ["ben's left hand is 0.05 m inside anna's head at frame 5 (frames 3 to 9). Move ben at least 0.20 m towards front, or anna the other way, with place or the pelvis.",
                 "'sword' of ben goes 0.10 m deep through anna's left leg at frame 15 (frames 14 to 18). Move anna out of its way or turn the hand of ben with thumb.",
                 "The motion of ben could not be judged, so it does not count as passed (ValueError: x)."]
        rows, _ = self.rows(status("motion_scene", artifacts=clips, performers=people, warnings=texts))
        self.assertEqual([(row["code"], row["of"], row["args"]) for row in rows], [
            ("people_overlap", 1, dict(part="left-hand", other="head", performer="ben", partner="anna")), ("held_through_partner", 1, dict(part="left-leg", object="sword", performer="ben", partner="anna")),
            ("performer_not_judged", 1, dict(performer="ben"))])
        # A note on a touch does not name who touches. Its row does, and in the same words as every other sentence.
        note = "It lands with only 3.0 m/s, a punch has 5 to 9. Give right hand a pose 5 or 6 frames before frame 15 that is farther back on the same line, and no pose in between."
        touch = dict(who="ben.right-hand", on="anna.head", passed=True, startFrame=15, endFrame=18, note=note)
        rows, _ = self.rows(status("motion_scene", artifacts=clips, performers=people, touches=[touch, dict(touch, note="Something that no table knows.")], warnings=["touches[0]: "+note]))
        self.assertEqual([(row["code"], row["of"], row.get("value"), row["args"]) for row in rows], [("touch_weak", 1, 3, dict(part="right-hand", performer="ben")), ("touch_note", 1, None, dict(part="ben.right-hand", performer="ben"))])
        # Six is the most that a row may have. The place in the file stays.
        rows, _ = self.rows(status("motion_scene", artifacts=[], performers=people, warnings=texts[1:2]))
        self.assertEqual(rows[0]["args"], dict(part="left-leg", object="sword", performer="ben", partner="anna", first=15, last=15))
        crowded = findings.Clock(status("motion_analyze", artifacts=[]), findings.Left()).told(findings.row("a", "b", "note", "Text.", frames=[3, 5], part="p", object="o", take=1, rules=1, args=dict(asked=1, total=2)))
        self.assertEqual(crowded["args"], dict(part="p", take=1, rules=1, total=2, first=3, last=4))

    def test_seconds_count_in_the_file_that_the_row_is_about(self):
        """A film of 60 frames a second is half as long as one of 30 with as many frames."""
        source, name = "0"*64, "inbox/a.npz"
        given = dict(sources=[name], sourceHashes={name: source})
        report = dict(path="jobs/a/report.json", type="motion.report", role="metadata", sourceSha256=source)
        leap = dict(metric="rootLeapMetres", value=1.2, limit=.15, frames=[59, 61], action="review_root")
        for rate, seconds in ((60, [.983, 1.017]), (30, [1.967, 2.033]), (24, [2.458, 2.542]), (None, None)):
            with self.subTest(rate):
                known = {} if rate is None else dict(fps=rate)
                row, = self.rows(status("motion_analyze", artifacts=[report], link=given, issues=[leap], sourceEnd=120, **known))[0]
                self.assertEqual((row["code"], row["source"], row["frames"], row.get("seconds")), ("root_leap_metres", 0, [59, 60], seconds))
                take = dict(index=1, sha256=source, frames=120, status="failed", issues=[leap], issueCount=1, **known)
                row, = self.rows(status("motion_audition", artifacts=[], link=given, candidates=[take]))[0]
                self.assertEqual((row["source"], row["frames"], row.get("seconds")), (0, [59, 60], seconds))
                film = dict(path="motions/a/problems.png", type="image", role="preview", sourceSha256=source)
                known = {} if rate is None else dict(sourceFps=rate, fps=30)
                row, = self.rows(status("kimodo_review", artifacts=[film], link=given, problems=[dict(frame=59, text="The left thigh is inside sill.")], **known))[0]
                self.assertEqual((row["frames"], row.get("seconds")), ([59, 59], seconds and [seconds[0], round(60/rate, 3)]))
        # Two files at two rates in one answer.
        takes = [dict(index=k, sha256=str(k)*64, frames=120, fps=rate, status="failed", issues=[leap], issueCount=1) for k, rate in ((1, 60), (2, 30))]
        link = dict(sources=["inbox/a.npz", "inbox/b.npz"], sourceHashes={"inbox/a.npz": "1"*64, "inbox/b.npz": "2"*64})
        self.assertEqual([row["seconds"] for row in self.rows(status("motion_audition", artifacts=[], link=link, candidates=takes))[0]], [[.983, 1.017], [1.967, 2.033]])
        # What the engine made itself has 30, or what its receipt says.
        text = "The pelvis was lowered 0.12 m at frame 60, because the body moves on."
        for clip, seconds in ((CLIP, [2., 2.033]), (dict(CLIP, fps=30), [2., 2.033]), (dict(CLIP, fps=20), [3., 3.05])):
            self.assertEqual(self.rows(status("motion_compose", artifacts=[clip], warnings=[text]))[0][0]["seconds"], seconds)

    def test_the_rate_of_a_file_as_the_engine_reports_it(self):
        """The real report of an analysis, not one that is written here."""
        import numpy as np
        from compose import skeleton
        import motion_quality
        turns, way = np.tile(np.eye(3), (120, 77, 1, 1)).astype(np.float32), np.tile([0, .93, 0], (120, 1)).astype(np.float32)
        way[60:, 0] += 1.2                                   # one second after the beginning, at 60 frames a second
        sk = skeleton(77)
        report = motion_quality.analyze_tracks(motion_quality.pose_tracks(turns, way, sk, 60, None), sk, 60, {}, 0)
        report["issues"], report["status"] = motion_quality.leaps(way, 60, 0)+report["issues"], "failed"
        name = "inbox/a.npz"
        row = next(row for row in findings.build(status("motion_analyze", artifacts=[dict(path="a", type="motion.report", role="metadata", sourceSha256="0"*64)],
                                                        link=dict(sources=[name], sourceHashes={name: "0"*64}), **json.loads(json.dumps(report))))["findings"] if row["code"] == "root_leap_metres")
        self.assertEqual((report["fps"], row["frames"], row["seconds"]), (60, [59, 60], [.983, 1.017]))

    def test_the_reason_of_a_failed_job(self):
        def cause(error, **more):
            answer = dict(dict(id="a"*32, state="failed", error=error), **more)
            made = findings.beside(dict(answer))
            self.assertEqual({key: value for key, value in made.items() if key != "cause"}, answer)
            return made["cause"]
        self.assertEqual(cause("GPU preflight: 1800 MiB free, 2048 + 512 MiB required. Close other GPU apps or request device=cpu."),
                         dict(code="gpu_memory", value=1800, limit=2560, unit="MiB"))
        for error, code in (("GPU busy. Retry later or request CPU.", "gpu_busy"), ("GPU queue full", "gpu_queue_full"), ("CUDA requested but unavailable", "cuda_unavailable"),
                            ("CUDA out of memory. Tried to allocate 20.00 MiB", "gpu_out_of_memory"), ("[Errno 28] No space left on device: motion.npz", "disk_full"),
                            ("Motion did not meet the numerical thresholds within the requested budget.", "quality_rejected"), ("Worker startup failed", "worker_not_started"),
                            ("Prompt batch failed. Inspect the local job log.", "prompt_batch_failed"), (ruyi_compute.BUSY, "gpu_queue_busy"),
                            ("GPU preflight: None MiB free, 2048 + 512 MiB required. Close other GPU apps or request device=cpu.", "gpu_memory_unknown"), ("anything else", "job_failed")):
            self.assertEqual(cause(error)["code"], code, error)
        self.assertEqual(cause(plugin.NOT_STARTED, code="motion.worker_stopped")["code"], "worker_never_started")
        self.assertEqual(cause("Worker stopped before it finished, for example because the computer was restarted.", code="motion.worker_stopped")["code"], "worker_stopped")
        self.assertEqual(cause("Prompt batch exceeded its time budget.", code="motion.prompt_batch_timeout")["code"], "prompt_batch_timeout")
        self.assertEqual(cause("An artifact is missing or changed. Inspect the original job before reuse.", code="motion.artifact_changed")["code"], "artifact_changed")
        # The engine's own words when its worker stopped because the drive is full.
        with patch.object(plugin.shutil, "disk_usage", return_value=SimpleNamespace(free=12*1024**2)):
            self.assertEqual(cause(plugin.stopped(HERE/"no such job"), code="motion.worker_stopped")["code"], "disk_full")
        self.assertEqual(cause(plugin.stopped(HERE/"no such job"), code="motion.worker_stopped")["code"], "worker_stopped")


if __name__ == "__main__":
    unittest.main()
