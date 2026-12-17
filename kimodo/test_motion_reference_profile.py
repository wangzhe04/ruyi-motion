"""Reference style stays local, optional and weaker than explicit feasibility checks."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import jsonschema
import numpy as np
from scipy.spatial.transform import Rotation

import engine
import motion_audition as audition
import motion_biomechanics as bio
import motion_hyperlink as link
import motion_reference_profile as style
from motion_quality import pose_tracks
import plugin
from test_motion_biomechanics import twist
from test_motion_ik import pose


def gesture(n=77, *, frames=97, lag=0., yaw=0., start=(0, 0, 0), speed=.7, amplitude=30.):
    sk, r, p = pose(n, frames=frames, height=.9)
    t = np.linspace(0., 1., frames)
    p[:, 2] += speed*3.2*t
    if n != 34:
        for side, offset in (("left", .0), ("right", .5)):
            wave = np.sin((t-lag+offset)*2.*np.pi)
            twist(sk, r, side+"UpperArm", wave*amplitude)
            knee = bio._references(sk)[side+"Shin"][0]
            r[:, knee] = Rotation.from_euler("x", (1.+wave[:, None])*amplitude, degrees=True).as_matrix()
    rotate = Rotation.from_euler("y", yaw, degrees=True)
    r[:, 0] = rotate.as_matrix() @ r[:, 0]
    p = rotate.apply(p)+start
    return sk, r, p


def measured(n=77, *, fps=30., estimated=False, **kw):
    sk, r, p = gesture(n, **kw)
    return style.measure(pose_tracks(r, p, sk, fps), sk, fps, estimated=estimated)


class ReferenceFeatures(unittest.TestCase):
    def test_world_heading_and_start_offset_do_not_change_relative_motion(self):
        for joints in (22, 30, 77):
            with self.subTest(joints=joints):
                ref = measured(joints)
                shifted = measured(joints, yaw=166., start=(100., 0., -12.))
                result = style.compare(ref, shifted)
                self.assertEqual((result["status"], result["phaseOffsetFraction"], result["score"]),
                                 ("compared", 0., 100.))
                self.assertLess(style.compare(ref, measured(joints, speed=-.7))["components"]["tempo"], 100)
                summary = style.describe(ref, "1"*64)
                names = {r["metric"] for r in summary["angles"]}
                self.assertIn("leftKneeFlexion", names)
                if joints == 22:
                    self.assertNotIn("leftWristTwist", names)
                self.assertTrue(summary["advisoryOnly"])
                self.assertNotIn("curve", json.dumps(summary, allow_nan=False))

    def test_duration_normalization_and_bounded_phase_preserve_tempo(self):
        ref = measured()
        sampled = style.compare(ref, measured(frames=193, fps=60.))
        slower = style.compare(ref, measured(frames=193, fps=30.))
        self.assertGreater(sampled["score"], 99.)
        self.assertGreater(slower["components"]["pose"], 99.)
        self.assertLess(slower["components"]["tempo"], sampled["components"]["tempo"])
        self.assertLess(slower["components"]["dynamics"], sampled["components"]["dynamics"])
        late = style.compare(ref, measured(lag=4./48))
        early = style.compare(ref, measured(lag=-4./48))
        self.assertAlmostEqual(late["phaseOffsetFraction"], 4./48, places=5)
        self.assertAlmostEqual(early["phaseOffsetFraction"], -4./48, places=5)
        far = style.compare(ref, measured(lag=.38))
        self.assertLessEqual(abs(far["phaseOffsetFraction"]), .125)
        self.assertLess(far["components"]["phase"], late["components"]["phase"])
        rigid = style.compare(ref, measured(amplitude=3.))
        self.assertLess(rigid["components"]["dynamics"], 80.)

    def test_signed_percentiles_cross_branch_and_omit_missing_tracks(self):
        grid = np.linspace(0., 1., 49)
        values = bio._wrap(np.linspace(170., 190., 101))
        track = style._track("leftUpperArmTwist", values, 1., grid)
        p = track["row"]
        self.assertEqual((p["p05Degrees"], p["p95Degrees"], p["spanDegrees"]), (171., -171., 18.))
        self.assertAlmostEqual(track["speed"], 20.)
        values[50] = np.nan
        self.assertIsNone(style._track("leftUpperArmTwist", values, 1., grid))
        self.assertIsNone(style._track("shoulderPelvisYaw", np.linspace(0., 480., 101), 1., grid))

    def test_missing_support_has_no_artificial_bonus_or_penalty(self):
        sk, r, p = gesture()
        data = pose_tracks(r, p, sk, 30.)
        data["foot_contacts"][:] = False
        data["foot_contacts"][:50, 0] = True
        ref = style.measure(data, sk, 30.)
        data["foot_contacts"] = np.roll(data["foot_contacts"], 2, axis=1)
        wrong = style.compare(ref, style.measure(data, sk, 30.))
        self.assertLess(wrong["components"]["support"], 80.)
        for labels in (None, np.zeros_like(data["foot_contacts"]), np.eye(len(p), 4)):
            data["foot_contacts"] = labels
            result = style.compare(ref, style.measure(data, sk, 30.))
            self.assertIsNone(result["components"]["support"])
            self.assertEqual(result["score"], 100.)

    def test_scale_and_shape_checks_and_frozen_translation(self):
        ref = measured()
        sk, r, p = gesture()
        data = pose_tracks(r, p, sk, 30.)
        with patch.object(style, "_body", return_value=(style._body(sk)[0]*1.5, ref["proportions"])):
            scaled = style.measure(dict(data, root_positions=p*1.5, posed_joints=data["posed_joints"]*1.5), sk, 30.)
        self.assertEqual(style.compare(ref, scaled)["score"], 100.)
        scaled["proportions"] = scaled["proportions"].copy()
        scaled["proportions"][7] *= 1.25
        self.assertEqual(style.compare(ref, scaled)["reason"], "skeleton_mismatch")
        for other, reason in ((measured(30), "skeleton_mismatch"), (measured(estimated=True), "estimated_source"),
                              (measured(amplitude=0.), "static_motion"), (measured(frames=4), "insufficient_evidence")):
            status = style.compare(ref, other)
            self.assertIsNone(status["score"])
            self.assertEqual(status["reason"], reason)
            self.assertEqual(status["status"], "inconclusive")
        for invalid in (measured(34), measured(estimated=True), measured(amplitude=0.)):
            self.assertEqual(style.compare(invalid, ref)["reason"], "reference_unavailable")
            self.assertEqual(style.describe(invalid, "a"*64)["angles"], [])

    def test_hard_tiers_precede_advisory_similarity_and_unknown_never_scores(self):
        rows = []
        for index, state, base, score in [(1, "failed", 100., 100.), (2, "passed", 5., 6.),
                                          (3, "inconclusive", None, 100.), (4, "passed", 100., None)]:
            item = dict(status=state, score=base, index=index)
            comparison = dict(status="compared", score=score) if score is not None else style.unavailable("static_motion")
            rows.append(style.attach(item, comparison))
        self.assertEqual([r["index"] for r in sorted(rows, key=audition._rank)], [2, 4, 3, 1])
        self.assertAlmostEqual(rows[1]["selectionScore"], 5.35)
        self.assertIsNone(rows[3]["reference"]["score"])
        self.assertEqual(rows[3]["score"], rows[3]["selectionScore"])


class ReferenceAudition(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        for folder in ("inbox", "jobs", "motions"):
            (self.home/folder).mkdir()
        for component in (engine, plugin):
            self.enterContext(patch.object(component, "HOME", self.home))
        self.count = 0
        self.ref = self.write("chosen")
        self.clips = [self.write("mismatch", n=30), self.write("slow", speed=.12, amplitude=8.),
                      self.write("close", speed=.69), self.write("frozen", amplitude=0.)]
        self.digest = link.sha256(self.home/self.ref)

    def write(self, stem, **kw):
        _, r, p = gesture(**kw)
        name = "inbox/"+stem+".npz"
        # Auxiliary positions are intentionally stale.
        np.savez(self.home/name, local_rot_mats=r, root_positions=p, posed_joints=np.zeros(r.shape[:2]+(3,)))
        return name

    def work(self, args, *, expected=None, success=True):
        self.count += 1
        self.job = self.home/"jobs"/f"{self.count:032x}"
        self.job.mkdir()
        hashes = {name: link.sha256(self.home/name) for name in link.sources(args)}
        if expected is None:
            expected = hashes
        jsonschema.validate(dict(args, expectedSources=expected), plugin.TOOLS["motion_audition"]["inputSchema"])
        plugin.save(self.job/"request.json", dict(name="motion_audition", args=args, expectedSources=expected))
        with patch.object(engine, "generate", side_effect=AssertionError("Unexpected model call")):
            engine.work(self.job)
        raw = plugin.call("kimodo_status", dict(id=self.job.name))
        if not success:
            self.assertEqual(raw["state"], "failed", raw)
            self.assertNotIn("rlink", raw)
            return raw
        self.assertEqual(raw["state"], "done", raw)
        report = raw["result"]
        self.assertEqual(report, raw["rlink"]["audition"])
        self.assertEqual(raw["rlink"]["sources"], list(hashes))
        self.assertEqual(raw["rlink"]["sourceHashes"], hashes)
        self.assertEqual(len(raw["rlink"]["artifacts"]), 1)
        if "reference" in report:
            reference = report["reference"]
            self.assertEqual(reference["schema"], style.VERSION)
            self.assertEqual(reference["angleCount"], len(reference["angles"]))
            self.assertEqual(len({r["metric"] for r in reference["angles"]}), reference["angleCount"])
        self.assertEqual(plugin.read(self.job/"audition.json"), report)
        self.assertNotIn("inbox/", json.dumps(report, allow_nan=False))
        self.assertFalse((self.job/"analysis.json").exists())
        for name, digest in hashes.items():
            self.assertEqual(link.sha256(self.home/name), digest)
        return report

    def test_optional_source_order_score_and_independent_feasibility(self):
        args = dict(motions=self.clips, criteria=dict(framesMin=8))
        plain = self.work(args)
        self.assertNotIn("reference", plain)
        self.assertTrue(all("selectionScore" not in row for row in plain["candidates"]))
        report = self.work(dict(args, reference=self.ref), expected={self.ref: self.digest})
        self.assertEqual((report["recommendedIndex"], report["eligibleCount"]), (3, 4))
        self.assertEqual(report["reference"]["sourceSha256"], self.digest)
        self.assertEqual(report["reference"]["angleCount"], 40)
        rows = {row["index"]: row for row in report["candidates"]}
        self.assertEqual(rows[1]["reference"]["reason"], "skeleton_mismatch")
        self.assertIsNone(rows[1]["selectionScore"])
        self.assertEqual(rows[4]["reference"]["reason"], "static_motion")
        self.assertGreater(rows[3]["selectionScore"], rows[2]["selectionScore"])
        for row in plain["candidates"]:
            enriched = {k: v for k, v in rows[row["index"]].items() if k not in ("reference", "selectionScore")}
            self.assertEqual(enriched, row)
        limited = self.work(dict(args, reference=self.ref, criteria=dict(speedMax=.5)))
        self.assertEqual((limited["status"], limited["eligibleCount"], limited["recommendedIndex"]), ("passed", 1, 2))
        rejected = next(row for row in limited["candidates"] if row["index"] == 3)
        self.assertFalse(rejected["eligible"])
        self.assertGreater(rejected["selectionScore"], limited["candidates"][0]["selectionScore"])

    def test_inconclusive_reference_preserves_order_and_does_not_claim_hard_pass(self):
        args = dict(motions=self.clips[:3], biomechanics=dict(activity="walk"))
        plain = self.work(args)
        frozen = self.work(dict(args, reference=self.clips[3]))
        self.assertEqual((frozen["status"], frozen["reference"]["reason"]), ("inconclusive", "static_motion"))
        self.assertEqual(frozen["recommendedIndex"], plain["recommendedIndex"])
        for row, original in zip(frozen["candidates"], plain["candidates"]):
            self.assertEqual((row["index"], row["selectionScore"]), (original["index"], original["score"]))
            self.assertEqual(row["reference"]["reason"], "reference_unavailable")
        out = self.work(dict(args, reference=self.ref, targets=[dict(frame=98, joint="left-hand",
                                                                    position=[0, 0, 0], toleranceMetres=.1)]))
        self.assertIsNone(out["recommendedIndex"])
        self.assertTrue(all(r["reference"]["reason"] == "insufficient_evidence" for r in out["candidates"]))

    def test_reference_requires_pinning_and_cannot_select_itself(self):
        alias = "inbox/alias.npz"
        shutil.copyfile(self.home/self.ref, self.home/alias)
        self.assertTrue(link.capabilities()["capabilities"]["referenceProfile"])
        with self.assertRaises(jsonschema.ValidationError):
            plugin.call("motion_audition", dict(motions=self.clips, reference=self.ref))
        for ref, motions, expected, error in [
                (self.ref, self.clips, {}, "expectedSources"),
                (self.ref, self.clips, {self.ref: "f"*64}, "changed"),
                (self.ref, [alias], {self.ref: self.digest}, "duplicate content"),
                (self.ref, [self.ref], {self.ref: self.digest}, "separate"),
                (self.ref, self.clips, {self.ref: self.digest, alias: self.digest}, "undeclared")]:
            with self.subTest(expected=expected), self.assertRaisesRegex(ValueError, error):
                plugin.call("motion_audition", dict(motions=motions, reference=ref, expectedSources=expected))
        self.assertFalse(any((self.home/"jobs").iterdir()))

    def test_worker_rechecks_changed_source_and_candidate_switch_after_queueing(self):
        args = dict(motions=self.clips, reference=self.ref)
        expected = {self.ref: self.digest}
        link.verify_inputs(args, expected, plugin.source)
        shutil.copyfile(self.home/self.ref, self.home/self.clips[0])
        with patch("traceback.print_exc"):
            changed = self.work(args, expected=expected, success=False)
            self.assertIn("duplicate content", changed["error"])
            shutil.copyfile(self.home/self.clips[1], self.home/self.ref)
            changed = self.work(args, expected=expected, success=False)
            self.assertIn("changed", changed["error"])
            self.assertIn("expectedSources", self.work(args, expected={}, success=False)["error"])
        self.assertEqual(link.snapshots, {})

    def test_twelve_candidates_plus_reference_and_identity_check(self):
        clips = [self.write("v"+str(i), speed=.11+i*.07) for i in range(12)]
        args = dict(motions=clips, reference=self.ref, criteria=dict(framesMin=6))
        data = self.work(args)
        self.assertEqual(data["count"], 12)
        self.assertEqual(len(data["candidates"]), 12)
        hashes = {name: link.sha256(self.home/name) for name in link.sources(args)}
        self.assertEqual(list(hashes), clips+[self.ref])
        self.assertNotIn(self.digest, {r["sha256"] for r in data["candidates"]})
        schema = Path(__file__).resolve().parents[1]/"docs/ruyi-hyperlink-v1.schema.json"
        if schema.is_file():
            receipt = plugin.call("kimodo_status", dict(id=self.job.name))["rlink"]
            validator = jsonschema.Draft202012Validator(json.loads(schema.read_text("utf8")))
            validator.validate(receipt)
            without_ref = dict(receipt["audition"])
            del without_ref["reference"]
            self.assertFalse(validator.is_valid(dict(receipt, audition=without_ref)))
            self.assertFalse(validator.is_valid(dict(receipt, sources=clips+[self.ref, "inbox/extra.npz"])))
            self.assertFalse(validator.is_valid(dict(receipt, sources=[self.ref])))
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(dict(args, motions=clips+["inbox/more.npz"]),
                                plugin.TOOLS["motion_audition"]["inputSchema"])
        data["reference"]["sourceSha256"] = hashes[clips[0]]
        with self.assertRaisesRegex(ValueError, "identity"):
            link.describe(self.job, "motion_audition", args, data, hashes)
        data["reference"]["sourceSha256"] = self.digest
        data["candidates"][0]["sha256"] = self.digest
        with self.assertRaisesRegex(ValueError, "receipt"):
            link.describe(self.job, "motion_audition", args, data, hashes)


if __name__ == "__main__":
    unittest.main()
