"""Exercise short and full trial requests at normal plugin boundaries."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from jsonschema import validate

import motion_focus
import motion_rules
import motion_trial_request as ref
import plugin


def status():
    uid = "e" * 32
    ground = ["left-foot@ground", "right-foot@ground"]
    proposal = dict(frames=13, poses=[dict(frame=i, support=ground) for i in (0, 12)])
    fit = dict(tested=True, recommended=True, candidate=proposal, edits=[dict(frame=0)], mode="pinch")
    return dict(
        state="done",
        id=uid,
        result=dict(keys=dict(rules=motion_rules.NOW, graspFit=fit)),
        rlink=dict(
            operation="motion_keyframe",
            rules=motion_rules.NOW,
            request="c" * 64,
            sources=[],
            artifacts=[dict(path=f"jobs/{uid}/motion.npz", role="master")],
        ),
    )


class TrialRequest(unittest.TestCase):
    def setUp(self):
        self.s = status()
        self.keys = self.s["result"]["keys"]
        self.fit = self.keys["graspFit"]
        self.candidate = self.fit["candidate"]
        self.short = ref.short(self.s)
        self.phrase = self.short["sequence"]["example"]

    def lookup(self, ident):
        self.assertEqual(ident, "e" * 32)
        return self.s

    def test_compact_copy_matches_preflight_and_fresh_admission(self):
        self.assertEqual(len(self.phrase), 80)
        keep = deepcopy(self.s)
        note = motion_focus.suggestions(self.s, self.keys)["alternatives"]["graspFit"]
        self.assertEqual(note["shortRequest"], self.short)
        self.assertNotIn("planNeedsSupport", note)
        for action in ("motion_keyframe", "motion_plan"):
            validate(self.short, plugin.TOOLS[action]["inputSchema"])
        with patch.object(plugin, "_trial_status", side_effect=self.lookup), patch.object(plugin, "ready_models", return_value=[]):
            self.assertEqual(plugin.call("motion_plan", self.short), plugin.call("motion_plan", self.candidate))
            with patch.object(plugin, "submit", return_value=dict(state="done")) as run:
                plugin.call("motion_keyframe", dict(self.short, priority="background", wait=2))
                short = run.call_args.args
                plugin.call("motion_keyframe", self.candidate)
                whole = run.call_args.args
                self.assertEqual(short[1:3], whole[1:3])
                self.assertNotIn("sequence", short[1])
                self.assertEqual(short[4], "background")
                self.assertEqual(short[-2], plugin.rlink.asked(self.short))
                self.assertEqual(short[-1], plugin.rlink.request_digest("motion_keyframe", self.short))
                self.assertNotEqual(short[-1], whole[-1])
        self.assertEqual(self.s, keep)
        result = ref.expand(dict(self.short, idempotencyKey="1" * 32), self.lookup)
        result["poses"][0]["frame"] = 9
        self.assertEqual(self.s, keep)
        self.assertEqual(result["idempotencyKey"], "1" * 32)

    def test_cannot_replace_part_of_a_short_request(self):
        for change in (
            dict(frames=13),
            dict(poses=[dict(frame=0, support=[])]),
            dict(expectedSources={"source": "9" * 64}),
            dict(sequence=dict(example=self.phrase, side="left")),
        ):
            with self.subTest(adding=list(change)), self.assertRaisesRegex(ValueError, "full candidate"):
                ref.expand(dict(self.short, **change), lambda _: self.fail())
        for phrase in (self.phrase[:-1], self.phrase + "x", "fit-../test", "fit-" + "z" * 76):
            with self.assertRaisesRegex(ValueError, "shortRequest"):
                ref.expand(dict(self.short, sequence=dict(example=phrase)), lambda _: self.fail())
        ordinary = dict(sequence=dict(example="ground-slide"))
        self.assertIs(ref.expand(ordinary, lambda _: self.fail()), ordinary)

    def test_requires_current_full_verified_recommendation(self):
        for owner, changes in [
            (self.s, [dict(state="partial"), dict(id="")]),
            (self.keys, [dict(draft=True), dict(rules=motion_rules.NOW - 1)]),
            (
                self.s["rlink"],
                [dict(artifacts=[]), dict(operation="motion_follow"), dict(rules=1), dict(request=""), dict(sources=["x"])],
            ),
            (self.fit, [dict(edits=[]), dict(recommended=False), dict(tested=False), dict(candidate=None)]),
            (
                self.candidate,
                [
                    dict(sequence={"example": "other"}),
                    dict(poses=[dict(pose=dict(source="test"))]),
                    dict(graspFit="pinch"),
                    dict(surfaceFit="palm"),
                    dict(wait=1),
                    dict(base={}),
                ],
            ),
        ]:
            for fields in changes:
                with self.subTest(change=list(fields)), patch.dict(owner, fields):
                    self.assertIsNone(ref.short(self.s))
                    with self.assertRaises(ValueError):
                        ref.expand(self.short, self.lookup)
        with motion_rules.by(60):
            self.assertIsNone(ref.short(self.s))

    def test_bound_to_full_numbers_and_original_request(self):
        for field, changes in [
            (self.candidate["poses"][0], dict(pelvis=dict(position=[0.0001, 1.0, 0.0]))),
            (self.s["rlink"], dict(request="0" * 64)),
        ]:
            with patch.dict(field, changes):
                self.assertNotEqual(self.short, ref.short(self.s))
                with self.assertRaisesRegex(ValueError, "changed"):
                    ref.expand(self.short, self.lookup)

    def test_cannot_bypass_contract_or_approval(self):
        with patch.object(plugin, "_trial_status", side_effect=self.lookup), patch.object(plugin, "submit") as run:
            with self.assertRaises(plugin.NotApproved):
                plugin.call("motion_keyframe", self.short, {plugin.JOB: dict(request="0" * 64)})
            with patch.dict(self.candidate, dict(frames=-1)):
                with self.assertRaisesRegex(ValueError, "contract"):
                    plugin.call("motion_keyframe", ref.short(self.s))
            run.assert_not_called()

    def test_plan_needs_real_support_never_inferred_from_timing(self):
        poses = [dict(frame=0), dict(frame=11, support=[]), dict(frame=20), dict(frame=21, way="auto"), dict(frame=45)]
        self.candidate.update(poses=poses, frames=46)
        before = deepcopy(poses)
        note = motion_focus.suggestions(self.s, self.keys)["alternatives"]["graspFit"]["planNeedsSupport"]
        self.assertEqual((note["frames"], note["count"], note["field"]), ([0, 20], 2, "poses[0].support"))
        brief = ref.planning(self.candidate, brief=True)["planNeedsSupport"]
        self.assertNotIn("frames", brief)
        self.assertEqual(brief["count"], 2)
        self.assertEqual(poses, before)

    def test_lookup_does_not_poll_or_mark_pending_jobs(self):
        with TemporaryDirectory() as work, patch.object(plugin, "HOME", Path(work).resolve()):
            uid = self.s["id"]
            job = plugin.HOME / "jobs" / uid
            with self.assertRaises(ValueError):
                plugin._trial_status(uid)
            job.mkdir(parents=True)
            for state in ("running", "partial", "failed"):
                (job / "status.json").write_text(json.dumps(dict(id=uid, state=state, stage="queued")), "utf8")
                with self.assertRaises(ValueError):
                    plugin._trial_status(uid)
                self.assertFalse((job / "cancel").exists())
            (job / "status.json").write_text(json.dumps(self.s), "utf8")
            self.assertEqual(plugin._trial_status(uid)["state"], "failed")
            with self.assertRaises(ValueError):
                plugin._trial_status("../" + uid)
