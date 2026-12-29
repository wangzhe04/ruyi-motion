"""Source-rate analysis and audition of synthetic, in-memory masters."""
import io
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import compose
import motion_audition
import motion_findings
import motion_hyperlink
import motion_interaction
import motion_join
import motion_phases
import motion_quality as quality
from test_motion_join import SK, stand, still
from test_motion_interaction import stage


def clip(n=30, joints=77):
    return np.tile(np.eye(3), (n, joints, 1, 1)), np.tile([0., .85, 0.], (n, 1))


def analyze(r, p, fps=30, **args):
    data = quality.pose_tracks(r, p, SK, fps)
    return quality.analyze_tracks(data, SK, fps, dict(source="inbox/clip.npz", **args), 0)


def audition(*clips, **args):
    files = {}
    for i, (r, p) in enumerate(clips):
        data = io.BytesIO()
        np.savez(data, local_rot_mats=r, root_positions=p)
        files[f"{i}.npz"] = data.getvalue()
    request = dict(motions=list(files), **args)

    def read(path):
        with np.load(io.BytesIO(files[path.name]), allow_pickle=False) as data:
            return dict(data)

    with patch("plugin.source", side_effect=lambda name, ext: Path(name)), \
            patch("compose.source", side_effect=lambda name, ext: Path(name)), \
            patch("compose.arrays", side_effect=read), \
            patch("motion_hyperlink.sha256", return_value="0"*64), patch("plugin.save"):
        report = motion_audition.audition(Path("."), request, lambda _: None)
        if "phases" in args:
            motion_phases.verify(request, report)
        return report


class QualityChecks(unittest.TestCase):
    def test_jump_cannot_win_on_input_order(self):
        r, p = clip()
        p[15:, 2] += 3
        result = audition((r, p), clip(), criteria=dict(framesMin=20))
        self.assertEqual((result["recommendedIndex"], result["eligibleCount"]), (2, 1))
        bad = result["candidates"][1]
        self.assertEqual((bad["status"], bad["eligible"], bad["issueCount"]), ("failed", False, 1))
        self.assertEqual(bad["issues"], analyze(r, p)["issues"])
        self.assertEqual(bad["issues"][0]["frames"], [14, 16])

    def test_abrupt_root_travel_at_source_rate(self):
        for fps in (30, 60, 120):
            r, p = clip(fps+1)
            start, steps = fps//3, fps//15
            p[:, 2] = 6*np.clip((np.arange(len(p))-start)/steps, 0, 1)
            report = analyze(r, p, fps, limits=dict(peakRotationDegrees=15))
            result = audition((r, p), sourceFps=fps, criteria=dict(framesMin=20))
            with self.subTest(fps=fps):
                self.assertEqual((report["status"], result["recommendedIndex"]), ("failed", None))
                self.assertEqual(report["issues"][0]["frames"], [start, start+steps+1])
                self.assertEqual(result["candidates"][0]["issues"], report["issues"])

    def test_three_step_jump_at_low_source_rates(self):
        r, p = clip(31)
        p[:, 2] = 2*np.clip(np.arange(31)-10, 0, 3)
        for fps in (24, 25, 29.97, 30):
            with self.subTest(fps=fps):
                report = analyze(r, p, fps, limits=dict(peakRotationDegrees=15))
                result = audition((r, p), sourceFps=fps, criteria=dict(framesMin=20))
                self.assertEqual((report["status"], result["recommendedIndex"]), ("failed", None))
                self.assertEqual(report["issues"][0]["frames"], [10, 14])
                self.assertEqual(result["candidates"][0]["issues"], report["issues"])

    def test_sprint_and_fast_travel(self):
        for fps in (30, 60):
            r, p = clip(fps+1)
            p[:, 2] = np.arange(fps+1)*9/fps
            with self.subTest(fps=fps):
                self.assertEqual(analyze(r, p, fps)["status"], "measured")
                self.assertEqual(quality.leap_warning(p, fps, ""), [])
                p[:, 2] *= 1.5
                fast = analyze(r, p, fps)
                self.assertEqual(fast["status"], "measured")
                self.assertIn("m/s", fast["warnings"][0])
                self.assertNotIn("teleport", quality.leap_warning(p, fps, "")[0])
                result = audition((r, p), sourceFps=fps, criteria=dict(speedMax=12))
                self.assertEqual(result["candidates"][0]["issues"][0]["metric"], "speedMax")
                self.assertIsNone(result["recommendedIndex"])
                self.assertEqual(analyze(r, p, fps, limits=dict(maxRootStepMetres=.1))["status"], "failed")
                p[15:, 2] += 3
                self.assertEqual(analyze(r, p, fps)["issues"][0]["frames"], [14, 16])

    def test_bounded_burst_and_steady_sprint(self):
        limits = dict(peakRotationDegrees=15)
        for fps, steps in ((29.97, 4), (30, 4), (59.94, 6), (60, 6), (120, 18)):
            with self.subTest(fps=fps):
                r, p = clip(40)
                p[:, 2] = 6*np.clip((np.arange(40)-10)/steps, 0, 1)
                report = analyze(r, p, fps, limits=limits)
                result = audition((r, p), sourceFps=fps, limits=limits)
                self.assertEqual((report["status"], result["recommendedIndex"]), ("failed", None))
                jump, = report["issues"]
                self.assertEqual((jump["metric"], jump["frames"]), ("rootLeapMetres", [10, 11+steps]))
                self.assertAlmostEqual(jump["value"], 6/steps)
                p[:, 2] = np.arange(40)*10/fps
                sprint = audition((r, p), sourceFps=fps, limits=limits)
                self.assertEqual(sprint["recommendedIndex"], 1)
                self.assertIn("10.00 m/s", sprint["warnings"][0])

    def test_long_fast_travel_between_two_stands_is_no_teleport(self):
        for fps in (24, 30, 60):
            with self.subTest(fps=fps):
                n = round(10*fps)
                r, p = clip(n+3)
                p[:, 2] = np.clip(np.arange(n+3)-1, 0, n)*20/fps
                report = analyze(r, p, fps, limits=dict(peakRotationDegrees=15))
                self.assertEqual((report["status"], report["issues"]), ("passed", []))
                self.assertIn("20.00 m/s", report["warnings"][0])

    def test_planted_right_foot_cannot_clear_left_slide(self):
        for z, metres in ((np.linspace(-.275, .275, 30), .55),
                          (np.clip(np.linspace(-.42, .42, 30), -.275, .275), .55),
                          (np.r_[np.linspace(-.15, .15, 16), np.linspace(.13, -.15, 15)], .30)):
            places = still(len(z), (.1, 0), (-.1, 0))
            places[:, 0, 1] = z
            r, p = stand(places, root=[0, 0])
            limits = dict(maxContactDriftMetres=.01)
            with self.subTest(frames=len(z), start=z[0], next=z[1]):
                result = analyze(r, p, limits=limits)
                self.assertEqual(result["status"], "inconclusive")
                self.assertEqual(result["footSlide"]["status"], "suspected")
                self.assertAlmostEqual(result["footSlide"]["metres"], metres, places=3)
                self.assertEqual(result["issues"][0]["frames"], result["footSlide"]["framesExclusive"])
                self.assertEqual(result["metrics"]["maxContactDriftMetres"], 0.)
                if z[0] != z[1]:
                    self.assertIn("left 0% (no standing baseline)", result["footSlide"]["note"])
                self.assertIsNone(audition((r, p), limits=limits)["recommendedIndex"])
                self.assertEqual(audition((r, p), intent="slide", limits=limits)["eligibleCount"], 1)
                what = stage(r, p)
                rows = motion_interaction.feet(motion_interaction.Scene(what), motion_interaction.Request(what))
                self.assertEqual([(row["kind"], row["part"]) for row in rows], [("foot_slide", "left-foot")])

    def test_skate_between_stands_at_different_heights(self):
        places = still(40, (.1, 0), (-.1, 0))
        stationary = stand(places, root=[0, 0])
        t = np.clip((np.arange(40)-15)/4, 0, 1)
        places[:, 0, 1] = t*.24
        lifts = np.zeros((40, 2))
        lifts[:, 0] = .018*(t < 1)
        skate = stand(places, lifts, root=[0, 0])
        limits = dict(maxContactDriftMetres=.05)
        report = analyze(*skate, limits=limits)
        result = audition(skate, stationary, limits=limits)
        self.assertEqual((report["footSlide"]["metres"], result["recommendedIndex"]), (.24, 2))
        self.assertEqual(report["footSlide"]["framesExclusive"], [15, 20])
        self.assertEqual(result["candidates"][1]["status"], "inconclusive")
        for height in (.03, .10):
            lifts[17, 0] = height
            with self.subTest(height=height):
                self.assertEqual(analyze(*stand(places, lifts, root=[0, 0]))["footSlide"]["metres"], 0.)

    def test_airborne_edges_do_not_count_at_a_seam_or_in_interaction(self):
        places = still(30, (.1, 0), (-.1, 0))
        places[10:14, 0, 1] = [0, .160, .167, 0]
        lifts = np.zeros((30, 2))
        lifts[[10, 13], 0] = .06
        r, p = stand(places, lifts, root=[0, 0])
        (joined, root), seam = compose.stitch((r[:19], p[:19]), (r[7:], p[7:]), 12)
        np.testing.assert_array_equal(joined, r)
        with self.subTest(check="join"):
            self.assertEqual(motion_hyperlink.sliding([seam])["status"], "passed", seam["feet"])
        with self.subTest(check="remeasure"):
            tracks = quality.pose_tracks(joined, root, SK, 30)
            self.assertEqual(motion_join.remeasure(seam["feet"], tracks, SK, 7, 19)["slides"], [])
        with self.subTest(check="interaction"):
            what = stage(r, p)
            self.assertEqual(motion_interaction.feet(motion_interaction.Scene(what), motion_interaction.Request(what)), [])
        places[12, 0, 1] = .220
        what = stage(*stand(places, lifts, root=[0, 0]))
        row, = motion_interaction.feet(motion_interaction.Scene(what), motion_interaction.Request(what))
        self.assertEqual(row["frames"], [11, 13])
        self.assertAlmostEqual(row["value"], .06)

    def test_lift_off_does_not_extend_ground_travel(self):
        places = still(30, (.1, 0), (-.1, 0))
        places[11:, 0, 1] = .004
        places[12:, 0, 1] = .008
        places[13:, 0, 1] = .108
        lifts = np.zeros((30, 2))
        lifts[13:, 0] = .05
        take = stand(places, lifts, root=[0, 0])
        limits = dict(maxContactDriftMetres=.05)
        report = analyze(*take, limits=limits)
        result = audition(take, limits=limits)
        self.assertAlmostEqual(report["metrics"]["maxContactDriftMetres"], .004)
        self.assertEqual(report["footSlide"]["metres"], 0.)
        self.assertEqual((report["status"], result["recommendedIndex"]), ("passed", 1))

    def test_slide_at_lift_off_and_landing(self):
        limits = dict(maxContactDriftMetres=.05)
        for path, metres, status in (([0, .06, .12, .13], .12, "inconclusive"),
                                     ([0, .01, .02, .14], 0., "passed")):
            places = still(30, (.1, 0), (-.1, 0))
            places[:, 0, 1] = np.pad(path, (10, 16), mode="edge")
            for height in (.03, .05):
                lifts = np.zeros((30, 2))
                lifts[13:, 0] = height
                r, p = stand(places, lifts, root=[0, 0])
                backwards = r[::-1].copy(), p[::-1].copy()
                for take, span in (((r, p), [10, 13]), (backwards, [17, 20])):
                    with self.subTest(path=path, height=height, span=span):
                        report = analyze(*take, limits=limits)
                        result = audition(take, limits=limits)
                        self.assertEqual(report["footSlide"]["metres"], metres)
                        self.assertEqual(report["footSlide"]["framesExclusive"], span if metres else None)
                        self.assertEqual((report["status"], result["candidates"][0]["status"]), (status, status))
                        if metres:
                            self.assertEqual(report["issues"][0]["frames"], span)

    def test_skate_at_lift_off_keeps_only_contiguous_ground_travel(self):
        foot = np.zeros((30, 2, 3))
        foot[:, :, 2] = np.pad([0, .06, .12, .26], (10, 16), mode="edge")[:, None]
        foot[13:, :, 1] = .03
        self.assertEqual(motion_join.slides(foot, fps=60, evidence=True), [])
        self.assertEqual(motion_join.drags(foot, None, 0., 60, evidence=True), [(10, 12, .12)])
        foot[11, :, 1] = .02
        self.assertEqual(motion_join.drags(foot, None, 0., 60, evidence=True), [])

    def test_a_foot_on_its_way_up_is_no_stand(self):
        foot = np.zeros((30, 2, 3))
        foot[16:, :, 2] = .24
        foot[17:, :, 2] = .26
        foot[16:20, :, 1] = np.array([.018, .030, .035, .060])[:, None]
        foot[20:, :, 1] = .060
        for fps in (30, 60):
            with self.subTest(fps=fps):
                self.assertEqual(motion_join.drags(foot, np.zeros(2), 0., fps, evidence=True), [])

    def test_skate_out_of_a_stand_on_a_raised_toe(self):
        # The foot stands with its toe up, comes down and travels at the height of the stand it reaches.
        foot = np.zeros((30, 2, 3))
        foot[:, :, 2] = np.r_[np.zeros(10), .04, .08, .12, .16, np.full(16, .18)][:, None]
        foot[:, 1, 1] = np.r_[np.full(10, .025), np.full(20, .018)]
        for take, span in ((foot, (10, 14)), (foot[::-1], (15, 19))):
            with self.subTest(span=span):
                (a, b, way), = motion_join.drags(take, np.zeros(2), 0., 60, evidence=True)
                self.assertEqual((a, b), span)
                self.assertAlmostEqual(way, .14)

    def test_a_foot_that_slides_on_after_its_support_ended(self):
        ground = np.zeros((90, 2, 3))
        ground[:, :, 2] = (np.clip(np.arange(90)-10, 0, 50)*.032)[:, None]
        for last, expected in ((52, [(52, 60, .256)]), (58, []), (89, [])):   # the rest of a step at the end of a contact is no slide
            on = np.arange(90) <= last
            halts = np.maximum(0., ground-ground[last])   # the support stops there, and the foot goes on
            for name, own, want in (("halts", halts, expected), ("goes on with the foot", np.zeros_like(ground), [])):
                rows, _ = motion_join.supported_drags(ground, np.zeros(2), 0., [(on, own)], evidence=True)
                with self.subTest(last=last, support=name):
                    self.assertEqual([(a, b, round(way, 3)) for a, b, way, *_ in rows if way > motion_join.SLIDE], want)

    def test_short_slide_with_and_without_holds(self):
        for before, after in ((0, 0), (10, 14)):
            places = still(before+6+after, (.1, 0), (-.1, 0))
            places[:, 0, 1] = np.pad(np.linspace(0, .035, 6), (before, after), mode="edge")
            take = stand(places, root=[0, 0])
            limits = dict(maxContactDriftMetres=.01)
            with self.subTest(before=before):
                report = analyze(*take, limits=limits)
                self.assertEqual(report["status"], "inconclusive")
                self.assertEqual(report["issues"][0]["frames"], [before, before+6])
                self.assertNotEqual(report["footSlide"]["status"], "suspected")
                self.assertIsNone(audition(take, limits=limits)["recommendedIndex"])
                self.assertEqual(analyze(*take, limits=dict(maxContactDriftMetres=.04))["status"], "passed")

    def test_ground_requires_a_flat_track_and_a_lifted_foot_stays_clear(self):
        feet = np.zeros((30, 2, 2, 3))
        feet[..., 1] = [.07, .02]
        feet[..., 2] = np.linspace(0., .55, 30)[:, None, None]
        self.assertIsNone(motion_join.worst_feet(feet, 30)["footSlideMetres"])
        self.assertEqual(motion_join.worst_feet(feet, 30, ground=0.)["footSlideMetres"], .55)
        feet[..., 1] += .08*np.sin(np.linspace(0., np.pi, 30))[:, None, None]
        self.assertIsNone(motion_join.worst_feet(feet, 30, ground=0.)["footSlideMetres"])
        feet[:, 1] = feet[0, 1]
        feet[:, 0, :, 1] += .1
        self.assertEqual(motion_join.worst_feet(feet, 30, ground=0.)["footSlideMetres"], 0.)

    def test_phase_drift_uses_the_moving_foot_and_absolute_frames(self):
        places = still(30, (.1, 0), (-.1, 0))
        places[:, 0, 1] = np.linspace(-.275, .275, 30)
        take = stand(places, root=[0, 0])
        phases = [dict(startFrame=i, endFrame=i+15, limits=dict(maxContactDriftMetres=.01)) for i in (0, 15)]
        phases[0]["intent"] = "slide"
        first, second = audition(take, phases=phases)["candidates"][0]["phases"]
        self.assertEqual((first["status"], second["status"]), ("passed", "inconclusive"))
        self.assertEqual(second["issues"][0]["frames"], [15, 30])

    def test_excursion_between_stands_with_coincident_endpoints(self):
        foot = np.zeros((15, 2, 3))
        foot[4:11, :, 2] = np.array([.05, .1, .15, .2, .15, .1, .05])[:, None]
        self.assertAlmostEqual(motion_join.slides(foot)[0][2], .2)
        foot[:11, :, 1] = .018
        self.assertAlmostEqual(motion_join.drags(foot, np.zeros(2), 0.)[0][2], .2)

    def test_full_source_analysis_budget(self):
        for n in (3601, 9600):
            with self.subTest(n=n):
                result = audition(clip(n, 22), criteria=dict(framesMin=n))
                self.assertEqual(result["recommendedIndex"], 1)
                self.assertEqual(result["candidates"][0]["frames"], n)
        r, p = clip(3601, 22)
        with patch("compose.source", return_value=Path("clip.npz")), \
                patch("compose.arrays", return_value=dict(local_rot_mats=r, root_positions=p)):
            with self.assertRaisesRegex(ValueError, "3600"):
                compose.load_clip(dict(source="clip.npz"))

    def test_long_pose_pin_source(self):
        key = dict(type="fullbody", sourceFrame=3600, targetFrame=3600, maxDistanceMetres=0, maxRotationDegrees=0)
        result = audition(clip(3601), criteria=dict(pinTargets=dict(source="0.npz", keys=[key])))
        self.assertEqual(result["recommendedIndex"], 1)
        self.assertEqual(result["pinTargets"]["frames"], 3601)

    def test_long_approved_clip(self):
        result = audition(clip(3601), criteria=dict(framesMin=20), craft=dict(types=["everyday"], approved="0.npz"))
        self.assertIn("versusApproved", result["candidates"][0]["craft"])

    def test_over_budget_candidate_is_local(self):
        phases = [dict(startFrame=i, endFrame=i+15, criteria=dict(framesMin=10)) for i in (0, 15)]
        for checks in (dict(criteria=dict(framesMin=20)), dict(phases=phases)):
            with self.subTest(checks=checks):
                result = audition(clip(9601, 22), clip(), **checks)
                self.assertEqual(result["recommendedIndex"], 2)
                bad = result["candidates"][1]
                self.assertEqual((bad["status"], bad["eligible"]), ("inconclusive", False))
                self.assertEqual(bad["issues"][0]["limit"], 9600)
                status = dict(rlink=dict(operation="motion_audition", checks=[]), result=result)
                row, = motion_findings.build(status)["findings"]
                self.assertEqual((row["code"], row["args"]["take"]), ("analysis_frame_limit", 1))
                self.assertEqual((row["value"], row["limit"], row["unit"]), (9601, 9600, "frames"))
                self.assertIn("analysis limit of 9600", row["text"])

    def test_requested_frame_limit_is_a_criterion(self):
        result = audition(clip(), criteria=dict(framesMax=20))
        status = dict(rlink=dict(operation="motion_audition", checks=[]), result=result)
        row, = motion_findings.build(status)["findings"]
        self.assertEqual(row["code"], "frames_max")
        self.assertIn("at most 20 was asked for", row["text"])

    def test_audition_rate_units(self):
        from test_motion_biomechanics import twist
        r, p = clip()
        twist(SK, r[10:], "rightUpperArm", 12.)
        rule = dict(metric="rightUpperArmTwist", kind="hard", maxSpeedDegreesPerSecond=300)
        key = dict(type="fullbody", sourceFrame=9, targetFrame=9, maxDistanceMetres=0, maxRotationDegrees=0,
                   join=dict(order="source_then_target", maxVelocityGapMetresPerSecond=1000,
                             maxAngularGapDegreesPerSecond=300))
        result = audition((r, p), biomechanics=dict(limits=[rule]),
                          criteria=dict(pinTargets=dict(source="0.npz", keys=[key])))
        issues = result["candidates"][0]["issues"]
        self.assertEqual([issue["metric"] for issue in issues], ["rightUpperArmTwist", "pinTargets"])
        status = dict(rlink=dict(operation="motion_audition", checks=[]), result=result)
        findings = motion_findings.build(status)["findings"]
        for code in ("right_upper_arm_twist", "pin_targets"):
            with self.subTest(code=code):
                row, = [finding for finding in findings if finding["code"] == code]
                self.assertEqual(row.get("unit"), "degrees/s")
                self.assertIn("360 degrees/s", row["text"])

    def test_angular_speed_is_a_rate(self):
        r, p = clip()
        r[10:, 5] = Rotation.from_euler("x", 12, degrees=True).as_matrix()
        report = analyze(r, p, limits=dict(peakAngularSpeedDegrees=300))
        row, = motion_findings.issues(report["issues"], motion_findings.Left())
        self.assertEqual(row["unit"], "degrees/s")
        self.assertIn("360 degrees/s", row["text"])
        self.assertEqual(motion_findings.unit_of("peakRotationDegrees"), "degrees")
        self.assertEqual(motion_findings.unit_of("maxRootAcceleration"), "m/s²")
        for key in ("speedMin", "speedMax", "startSpeedMin", "endSpeedMax", "maxLoopVelocityGap",
                    "averageSpeedMetresPerSecond", "rootVelocityGapMetresPerSecond"):
            self.assertEqual(motion_findings.unit_of(key), "m/s")


if __name__ == "__main__":
    unittest.main()
