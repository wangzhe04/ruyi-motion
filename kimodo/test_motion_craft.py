"""Craft notes on built poses with known faults. Good force must survive, bad habits must be named."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import jsonschema
import numpy as np
from scipy.spatial.transform import Rotation

import compose
import engine
import motion_audition as audition
import motion_biomechanics as bio
import motion_craft as craft
import motion_hyperlink as link
from motion_quality import pose_tracks, target_points
import plugin

FPS = 30


def ease(t, start, length):
    """Bell-shaped speed from 0 to 1, like a voluntary reach."""
    x = np.clip((np.asarray(t, float)-start)/length, 0., 1.)
    return x**3*(10.-15.*x+6.*x*x)


def slam(t, start, length):
    """Accelerate all the way and stop dead. The last frame is the hit."""
    return np.clip((np.asarray(t, float)-start)/length, 0., 1.)**2


class Actor:
    """Small pose builder on the canonical rig. All channels are per-frame degrees or shares.

    Time always counts 30 fps frames. A rate of 2 samples the same motion at 60 fps.
    """

    def __init__(self, frames=60, joints=77, seed=5, rate=1):
        self.fps, frames = FPS*rate, (frames-1)*rate+1
        self.sk, self.n = compose.skeleton(joints), frames
        self.names, self.t = self.sk.bone_order_names, np.arange(frames)/rate
        self.r = np.tile(np.eye(3), (frames, joints, 1, 1))
        if joints == 77:
            self.r[:] = self.sk.relaxed_hands_rest_pose.numpy()
        self.p = np.tile([0., .958, 0.], (frames, 1))
        for side, sign in (("Left", -1.), ("Right", 1.)):
            self.turn(side+"Arm", z=sign*(68.+4.*(sign > 0)))
            self.turn(side+"ForeArm", y=sign*18.)
        self.noise = np.random.default_rng(seed)

    def turn(self, name, x=0., y=0., z=0.):
        angles = np.stack([np.broadcast_to(np.asarray(v, float), self.n) for v in (x, y, z)], axis=1)
        i = self.names.index(name)
        self.r[:, i] = Rotation.from_euler("YXZ", angles[:, [1, 0, 2]], degrees=True).as_matrix() @ self.r[:, i]
        return self

    def alive(self, size=1.):
        """Breath and sway at unrelated rates, so clean builds are not accidentally frozen."""
        t = self.t/FPS
        self.turn("Chest", x=size*.9*np.sin(1.6*t+.3), y=size*.8*np.sin(.9*t+1.))
        self.turn("Head", x=size*.8*np.sin(1.1*t+2.), y=size*1.2*np.sin(.7*t))
        self.turn("LeftArm", z=size*1.*np.sin(1.3*t+.5))
        self.turn("RightArm", z=size*1.2*np.sin(1.1*t+1.7))
        self.lean(size*.012*np.sin(1.2*t+.4), size*.008*np.sin(.8*t))
        return self

    def lean(self, side, front=0.):
        """Shift the hips over planted feet with both ankles."""
        side, front = (np.broadcast_to(np.asarray(v, float), self.n) for v in (side, front))
        self.p[:, 0] += side
        self.p[:, 2] += front
        height = .93
        for leg in ("Left", "Right"):
            self.turn(leg+"Leg", z=np.degrees(np.arctan2(-side, height))*-1., x=np.degrees(np.arctan2(front, height)))
            self.turn(leg+"Foot", z=np.degrees(np.arctan2(-side, height)), x=-np.degrees(np.arctan2(front, height)))
        return self

    def squat(self, depth):
        """Fold hip, knee and ankle so the feet stay where they are."""
        depth = np.broadcast_to(np.asarray(depth, float), self.n)
        thigh, shin = .433, .421
        reach = np.clip(thigh+shin-depth, .2, thigh+shin)
        knee = np.pi-np.arccos(np.clip((thigh**2+shin**2-reach**2)/(2*thigh*shin), -1., 1.))
        hip = np.arctan2(shin*np.sin(knee), thigh+shin*np.cos(knee))
        for leg in ("Left", "Right"):
            self.turn(leg+"Leg", x=-np.degrees(hip)).turn(leg+"Shin", x=np.degrees(knee))
            self.turn(leg+"Foot", x=-np.degrees(knee-hip))
        self.p[:, 1] -= depth
        return self

    def tracks(self, ground=None):
        return pose_tracks(self.r, self.p, self.sk, self.fps, ground)

    def review(self, *types, frames=None, **options):
        keys = ("ground", "scene", "seams", "mode", "offset")
        outer = {k: options.pop(k) for k in keys if k in options}
        if frames is not None:
            outer.update(start=frames[0], end=frames[1])
        return craft.review(self.tracks(outer.get("ground")), self.sk, self.fps, dict(types=list(types), **options),
                            **outer)


def punch(frames=64, *, wind=True, lag=2., stop="sharp", settle=True, seed=5, rate=1):
    """Right straight: hips, chest, upper arm, forearm. The hit lands on frame 33."""
    a = Actor(frames, seed=seed, rate=rate)
    t = a.t
    begin = 25.
    draw = ease(t, 10, 12) if wind else np.zeros(a.n)
    hit = begin+3.*lag+4.
    def go(order, length):
        start = begin+order*lag
        if stop == "soft":
            return ease(t, start, length*4.)
        return slam(t, start, hit-start) if order == 3 else ease(t, start, length)
    home = ease(t, hit+6, 16) if settle else 0.
    for name, low, high, order, length in (("Hips", -14., 18., 0, 8.), ("Chest", -20., 30., 1, 7.)):
        a.turn(name, y=draw*low+go(order, length)*(high-low*wind)-home*high*.8)
    reach = go(2, 6.)*(1.-.75*home)
    guard = Rotation.from_euler("YXZ", [10., 0., 62.], degrees=True)
    out = Rotation.from_euler("YXZ", [86., 0., 2.], degrees=True)
    path = (out*guard.inv()).as_rotvec()
    i = a.names.index("RightArm")
    a.r[:, i] = (Rotation.from_rotvec(np.outer(reach-.28*draw*(1.-reach), path))*guard).as_matrix()
    a.r[:, a.names.index("RightForeArm")] = np.eye(3)
    a.turn("RightForeArm", y=118.-108.*go(3, 4.)*(1.-.8*home))
    a.turn("LeftForeArm", y=-70.).turn("LeftArm", x=-20.-14.*ease(t, begin, 10)+10.*home)
    a.squat(.05+.05*draw-.03*go(0, 8.))
    if settle:
        rest = np.clip(t-hit, 0., None)/FPS
        a.turn("Spine2", x=4.*np.sin(13.*rest)*np.exp(-4.*rest)*(t > hit))
        a.alive(.6)
    return a


def kinds(report):
    return {note["kind"] for part in (report["general"], *report["checks"]) for note in part["findings"]}


def check(report, name):
    return next(row for row in report["checks"] if row["type"] == name)


def between(frames=45, start=8, length=26, shape=None, rate=1):
    """One pose morphing into another on a single curve: the classic machine-made move."""
    a, b = Actor(frames, rate=rate), Actor(frames, rate=rate)
    b.turn("RightArm", x=-35., y=40., z=-55.).turn("RightForeArm", y=50.).turn("LeftArm", x=12., y=-20., z=22.)
    b.turn("LeftForeArm", y=-40.).turn("Chest", x=14., y=18.).turn("Head", y=-24., x=8.).turn("Hips", y=10.)
    w = shape(a.t, start, length) if shape else np.clip((a.t-start)/length, 0., 1.)
    delta = Rotation.from_matrix((b.r @ a.r.swapaxes(-1, -2)).reshape(-1, 3, 3)).as_rotvec().reshape(a.n, -1, 3)
    a.r = Rotation.from_rotvec((delta*w[:, None, None]).reshape(-1, 3)).as_matrix().reshape(a.r.shape) @ a.r
    return a


def jump(gravity=9.81, crouch=.22, absorb=.2, height=.35):
    """Leave the ground on frame 30 and land after the time that this gravity needs."""
    air = int(round(2.*np.sqrt(2.*height/gravity)*FPS))
    a = Actor(30+air+30)
    s = (a.t-30.)/air
    flying = np.clip(s, 0., 1.)
    a.p[:, 1] += 4.*height*flying*(1.-flying)
    load = crouch*ease(a.t, 5, 14)*(1.-slam(a.t, 22, 8))
    land = absorb*np.clip((a.t-30.-air)/6., 0., 1.)*(1.-.8*ease(a.t, 36+air, 20))
    return a.squat(.02+load+land).alive(.5)


class SharedChecks(unittest.TestCase):
    def test_a_living_stand_draws_no_notes_but_is_not_approved(self):
        report = Actor(90).alive().review("everyday", "functional")
        self.assertEqual(kinds(report)-{"nothing_reads"}, set())
        report = Actor(90).alive().review("everyday")
        self.assertEqual(report["findingCount"], 0)
        self.assertIn("not an approval", report["reading"])
        self.assertTrue(report["advisoryOnly"] and report["reviewRequired"])
        self.assertTrue(all(row["needsEyes"] and row["coverage"] == "partial" for row in report["checks"]))

    def test_linear_morph_between_two_poses(self):
        found = kinds(between().review("transition"))
        self.assertLessEqual({"moves_in_lockstep", "constant_speed_move", "dead_hold"}, found)

    def test_easing_alone_does_not_hide_synchronous_joints(self):
        found = kinds(between(shape=ease).review("transition"))
        self.assertIn("moves_in_lockstep", found)
        self.assertNotIn("constant_speed_move", found)

    def test_floaty_jump_and_honest_jump(self):
        bad = jump(gravity=2.5)
        report = bad.review("functional", ground=None)
        self.assertIn("floaty_flight", kinds(report))
        note = next(n for n in report["general"]["findings"] if n["kind"] == "floaty_flight")
        self.assertAlmostEqual(note["value"], 2.5/9.81, delta=.06)
        good = jump().review("functional")
        self.assertFalse(kinds(good) & {"floaty_flight", "snapped_flight", "stiff_landing", "jump_without_push"}, good)
        self.assertAlmostEqual(good["general"]["facts"]["flights"][0]["gravityRatio"], 1., delta=.15)
        stiff = kinds(jump(crouch=0., absorb=0.).review("functional"))
        self.assertLessEqual({"stiff_landing", "jump_without_push"}, stiff)

    def test_hovering_is_not_called_a_slow_jump(self):
        a = Actor(80).alive()
        a.p[:, 1] += .12*ease(a.t, 10, 10)*(1.-ease(a.t, 55, 10))
        found = kinds(a.review("transition"))
        self.assertIn("hovers", found)
        self.assertNotIn("floaty_flight", found)

    def test_joints_and_legs_that_no_person_has(self):
        def wrung(size):
            return Actor(60).alive().turn("RightHand", x=size*ease(a.t, 10, 12)*(1.-ease(a.t, 40, 12)))
        a = Actor(60)
        report = wrung(75.).review("everyday")
        note = next(n for n in report["general"]["findings"] if n["kind"] == "wrist_wrung")
        self.assertEqual((note["parts"], note["unit"]), (["right-arm"], "degrees"))
        self.assertAlmostEqual(abs(note["value"]), 75., delta=4.)
        self.assertTrue(report["advisoryOnly"] and report["status"] == "review")
        self.assertNotIn("failed", json.dumps(report))
        self.assertNotIn("wrist_wrung", kinds(wrung(25.).review("everyday")))
        self.assertIn("ankle_wrung", kinds(Actor(60).alive().turn("LeftFoot", y=70.*ease(a.t, 10, 12)).review("everyday")))
        note = next(n for n in Actor(60).alive().turn("LeftLeg", z=-13.*ease(a.t, 10, 12)).review("everyday")["general"]["findings"]
                    if n["kind"] == "legs_through")
        self.assertEqual((note["parts"], note["unit"]), (["left-leg", "right-leg"], "m"))

    def test_mirrored_arms(self):
        def arms(lag):
            a = Actor(60).alive(.3)
            a.turn("LeftArm", z=45.*ease(a.t, 10, 18)).turn("RightArm", z=-(45.-.8*lag)*ease(a.t, 10+lag, 18)-4.)
            return kinds(a.review("everyday"))
        self.assertIn("mirrored_arms", arms(0))
        self.assertNotIn("mirrored_arms", arms(6))

    def test_single_frame_pop_names_the_joint_and_frame(self):
        a = punch()
        a.turn("LeftForeArm", y=np.where(a.t == 50, 25., 0.))
        note = next(n for n in a.review("burst")["general"]["findings"] if n["kind"] == "single_frame_pop")
        self.assertEqual((note["parts"], note["frames"]), (["left-arm"], [49, 52]))

    def test_balance(self):
        self.assertIn("static_imbalance", kinds(Actor(60).alive(.2).lean(0., .32).review("everyday")))
        self.assertNotIn("static_imbalance", kinds(Actor(60).alive(.2).lean(0., .04).review("everyday")))

    def test_flat_hands_need_finger_joints(self):
        a = Actor(60).alive()
        ids = [i for i, name in enumerate(a.names) if "Hand" in name and name[-1].isdigit()]
        a.r[:, ids] = np.eye(3)
        self.assertIn("flat_hands", kinds(a.review("everyday")))
        self.assertEqual(Actor(60, joints=30).alive().review("everyday")["general"]["facts"]["fingers"], "not_in_rig")


class TypeChecks(unittest.TestCase):
    def test_a_strong_strike_is_kept(self):
        report = punch().review("burst", impactFrame=34)
        self.assertEqual(kinds(report), set())
        facts = check(report, "burst")["facts"]
        self.assertEqual(facts["effector"], "right-hand")
        self.assertGreater(facts["windUp"]["drawBackMetres"], .1)
        lags = [row["lagFrames"] for row in facts["chain"]]
        self.assertEqual(lags, sorted(lags))
        self.assertLessEqual(facts["stopFrames"], 2)
        self.assertIn("Do not smooth", report["keep"][0]["why"])

    def test_each_missing_part_of_a_strike(self):
        for expected, options in (("no_wind_up", dict(wind=False)), ("force_all_at_once", dict(lag=0.)),
                                  ("no_snap", dict(stop="soft")), ("freezes_on_the_hit", dict(settle=False))):
            self.assertIn(expected, kinds(punch(**options).review("burst")), expected)
        self.assertIn("peak_misses_impact", kinds(punch().review("burst", impactFrame=40)))
        self.assertIn("no_release", kinds(punch(frames=37).review("burst")))

    def test_a_burst_without_a_strike_gets_one_note(self):
        swing = Actor(60).alive()
        swing.turn("RightForeArm", y=40.*np.sin(np.pi*np.clip((swing.t-15)/30., 0., 1.))**2)
        for actor in (Actor(60).alive(), swing):
            report = actor.review("burst")
            row = check(report, "burst")
            self.assertEqual([note["kind"] for note in row["findings"]], ["no_accent"])
            self.assertIn("Drop burst", row["findings"][0]["try"])
            self.assertEqual(report["keep"], [])
            self.assertEqual(craft.accents(report), [])
            # An absent hit excuses nothing. The shared checks read the clip as if burst was not declared.
            self.assertEqual(report["general"], actor.review("everyday")["general"])
        self.assertLess(check(swing.review("burst"), "burst")["facts"]["peakSpeedMetresPerSecond"], 2.)

    def test_function_timing(self):
        a = Actor(80).alive(.3)
        a.turn("RightArm", z=-70.*ease(a.t, 30, 12)).turn("RightForeArm", y=45.*ease(a.t, 33, 12))
        row = check(a.review("functional", cueFrame=10), "functional")
        self.assertIn("slow_response", {n["kind"] for n in row["findings"]})
        self.assertGreater(row["facts"]["responseSeconds"], .6)
        prompt = check(a.review("functional", cueFrame=28), "functional")
        self.assertEqual(prompt["findings"], [])
        self.assertLess(prompt["facts"]["responseSeconds"], .3)
        self.assertIn("nothing_reads", kinds(Actor(60).alive(.1).review("functional")))
        passing = Actor(60).alive(.3)
        passing.turn("RightArm", z=-70.*ease(passing.t, 10, 10)*(1.-ease(passing.t, 20, 10)))
        self.assertIn("key_pose_not_held", kinds(passing.review("functional")))

    def test_everyday_frozen_and_noisy(self):
        self.assertLessEqual({"too_still", "no_motion"}, kinds(Actor(60).review("everyday")))
        a = Actor(60).alive()
        a.turn("RightArm", z=a.noise.normal(0., .35, a.n)).turn("Chest", x=a.noise.normal(0., .35, a.n))
        self.assertIn("tremor", kinds(a.review("everyday")))

    def test_sliding_body_without_a_planted_foot(self):
        a = Actor(60).alive()
        a.p[:, 2] += 1.2*a.t/FPS
        self.assertLessEqual({"no_planted_foot", "gliding_body"}, kinds(a.review("locomotion")))

    def test_loop_seam_and_accent(self):
        a = Actor(61)
        phase = 2.*np.pi*a.t/60.
        a.turn("Chest", x=3.*np.sin(phase), y=2.*np.sin(phase+1.)).turn("RightArm", z=4.*np.sin(phase+2.))
        a.lean(.015*np.sin(phase))
        good = a.review("loop", mode="inPlace")
        self.assertFalse(kinds(good) & {"open_loop", "seam_kick", "accent_repeats"}, good)
        self.assertTrue(check(good, "loop")["facts"]["endsOnCopyOfFirstPose"])
        a.turn("Head", y=45.*ease(a.t, 20, 5)*(1.-ease(a.t, 27, 5)))
        self.assertIn("accent_repeats", kinds(a.review("loop", mode="inPlace")))
        a.turn("LeftArm", z=40.*ease(a.t, 5, 50))
        self.assertIn("open_loop", kinds(a.review("loop", mode="inPlace")))

    def test_interaction_reads_scene_contacts(self):
        a = Actor(70).alive(.2)
        a.turn("RightArm", z=-60.*ease(a.t, 5, 20)*(1.-ease(a.t, 50, 15)))
        spot = target_points(a.tracks(), a.sk, "right-hand")[35]
        rule = dict(joint="right-hand", mode="contact", position=spot.tolist(), startFrame=26, endFrame=48,
                    toleranceMetres=.03)
        report = a.review("interaction", scene=[rule])
        self.assertEqual(check(report, "interaction")["findings"], [])
        self.assertEqual(check(report, "interaction")["facts"]["contacts"][0]["requestedFrames"], 22)
        far = dict(rule, position=[1.5, 1.5, 0.])
        self.assertIn("never_touches", kinds(a.review("interaction", scene=[far])))
        early = dict(rule, startFrame=5, endFrame=64)
        self.assertEqual(check(a.review("interaction", scene=[early]), "interaction")["facts"]["contacts"][0]["index"], 1)
        bare = check(a.review("interaction"), "interaction")
        self.assertEqual((bare["coverage"], bare["findings"]), ("not_covered", []))
        self.assertIn("scene", bare["reason"])

    def test_real_crossfade_is_checked_per_part(self):
        a = between(90, 30, 12)
        a.alive()
        a.turn("LeftArm", z=np.where((a.t >= 44) & (a.t < 47), 26., 0.))
        report = a.review("transition", seams=[dict(startFrame=38, frames=12)])
        self.assertTrue(any(n["kind"] == "seam_jolt" and n["parts"] == ["left-arm"]
                            for n in check(report, "transition")["findings"]), report)

    def reading(self, actor, others, *types, **options):
        """Unit review with the named clips served from memory."""
        def load(name, fps, ground=None, *, frame=None):
            data = others[name].tracks(ground)
            return (data if frame is None else {k: v[frame:frame+1] for k, v in data.items()}), actor.sk
        with patch.object(craft, "_load", load):
            return actor.review(*types, **options)

    def test_neighbouring_clips(self):
        a, other = Actor(60).alive(.3), Actor(60).alive(.3)
        same = self.reading(a, {"b.npz": a}, "transition", next="b.npz")
        self.assertFalse(kinds(same) & {"exit_pose_gap", "exit_speed_gap"}, same)
        other.turn("RightArm", z=-60.+25.*ease(other.t, 0, 4)).turn("LeftArm", z=30.*np.clip(other.t/6., 0., 1.))
        report = self.reading(a, {"b.npz": other}, "transition", next="b.npz")
        note = next(n for n in check(report, "transition")["findings"] if n["kind"] == "exit_pose_gap")
        self.assertEqual((note["parts"], note["frames"]), (["right-arm"], [59, 60]))
        self.assertIn("exit_speed_gap", kinds(report))

    def test_additive_on_base_poses(self):
        wave, stand, fold = Actor(40), Actor(5), Actor(5)
        wave.turn("RightForeArm", y=85.*ease(wave.t, 5, 20)).turn("Hips", x=6.*ease(wave.t, 5, 20))
        fold.turn("RightForeArm", y=80.)
        report = self.reading(wave, {"a.npz": stand, "b.npz": fold}, "additive", weights=[.5, 1.],
                              bases=[dict(source="a.npz"), dict(source="b.npz", frame=2)])
        rows = check(report, "additive")["facts"]["trials"]
        self.assertEqual([(r["base"], r["weight"]) for r in rows], [(1, .5), (1, 1.), (2, .5), (2, 1.)])
        self.assertGreater(rows[1]["footMovesMetres"], 1.6*rows[0]["footMovesMetres"])
        self.assertGreater(rows[3]["overRangeDegrees"], 20.)
        self.assertEqual(rows[1]["overRangeDegrees"], 0.)
        self.assertLessEqual({"additive_moves_feet", "additive_over_range"}, kinds(report))
        still = self.reading(Actor(40), {"a.npz": stand}, "additive", bases=[dict(source="a.npz")])
        self.assertIn("empty_delta", kinds(still))
        self.assertEqual(check(Actor(40).alive().review("additive"), "additive")["coverage"], "not_covered")

    def test_partner_reaction_order(self):
        place = dict(position=[0., 0., .72], yawDegrees=180)
        def hit(start):
            b = Actor(64).alive(.2)
            b.turn("Chest", x=-28.*ease(b.t, start, 7)).turn("Head", x=-15.*ease(b.t, start+1, 7))
            b.lean(0., -.10*ease(b.t, start+2, 10))
            report = self.reading(punch(), {"b.npz": b}, "multi", partner="b.npz", partnerAt=place,
                                  impactFrame=34)
            return kinds(report) & {"no_reaction", "reacts_before_the_cause", "late_reaction"}
        self.assertEqual([hit(35), hit(22), hit(50), hit(200)],
                         [set(), {"reacts_before_the_cause"}, {"late_reaction"}, {"no_reaction"}])

    def test_approved_version_is_compared_never_replaced(self):
        old, new = punch(wind=False), punch()
        new.turn("LeftForeArm", y=np.where(new.t == 50, 25., 0.))
        row = self.reading(new, {"old.npz": old}, "burst", approved="old.npz", impactFrame=34)["versusApproved"]
        self.assertEqual(row["decision"], "keep_approved_until_a_person_decides")
        self.assertEqual((row["fixes"], row["introduces"]), (["no_wind_up"], ["single_frame_pop"]))
        self.assertIn("right-arm", [part["part"] for part in row["changed"]])
        # Losing the hit altogether must not read as having fixed its wind-up.
        lost = self.reading(punch(stop="soft", wind=False), {"old.npz": punch(wind=False)}, "burst", approved="old.npz")
        self.assertIn("no_accent", lost["versusApproved"]["introduces"])
        self.assertNotIn("no_wind_up", lost["versusApproved"]["fixes"])
        shorter = self.reading(punch(), {"old.npz": punch(frames=60)}, "burst", approved="old.npz", impactFrame=34)
        self.assertEqual((shorter["versusApproved"]["introduces"], shorter["versusApproved"]["changed"]), ([], None))

    def test_phase_window_keeps_the_neighbouring_frames(self):
        a = punch()
        report = a.review("burst", frames=(24, 60))
        self.assertTrue(all(24 <= row["frame"] < 60 for row in report["look"]))
        self.assertEqual(check(report, "burst")["facts"]["peakFrame"], 34)
        with self.assertRaisesRegex(ValueError, "Per phase"):
            a.review("loop", frames=(10, 60))
        with self.assertRaisesRegex(ValueError, "lie in the phase"):
            a.review("burst", frames=(24, 60), impactFrame=10)

    def test_merged_types_keep_their_own_notes_and_bounds(self):
        report = between(90).review("functional", "everyday", "transition", "loop", "locomotion")
        self.assertEqual({row["type"] for row in report["checks"]},
                         {"functional", "everyday", "transition", "loop", "locomotion"})
        for row in (report["general"], *report["checks"]):
            self.assertLessEqual(len(row["findings"]), craft.MAX_NOTES)
            for note in row["findings"]:
                self.assertLessEqual({"kind", "frames", "value", "unit", "why", "try"}, note.keys())
        self.assertLessEqual(len(report["look"]), craft.MAX_LOOK)
        self.assertLess(len(json.dumps(report)), 14000)
        self.assertLess(len(json.dumps(craft.compact(report))), 2600)

    def test_unmeasured_is_never_quiet_approval(self):
        a = Actor(60).alive()
        for report in (craft.review(a.tracks(), a.sk, FPS, dict(types=["everyday"]), estimated=True),
                       Actor(6).review("everyday"), a.review("burst", impactFrame=200)):
            self.assertEqual(report["status"], "unavailable")
            self.assertTrue(report["reason"] and all(r["coverage"] == "not_covered" for r in report["checks"]))
            self.assertIn("Not measured", craft.finish(report, "passed")["reading"])
        robot = compose.skeleton(34)
        n = np.tile(np.eye(3), (20, 34, 1, 1))
        data = pose_tracks(n, np.zeros((20, 3)), robot, FPS)
        self.assertEqual(craft.review(data, robot, FPS, dict(types=["burst"]))["reason"], "unsupported_human_skeleton")

    def test_request_errors_say_what_to_change(self):
        for spec, text in ((dict(types=[]), "craft.types"), (dict(types=["punch"]), "burst"),
                           (dict(types=["loop"], cueFrame=3), "only read by type functional or burst"),
                           (dict(types=["burst"], cueFrame=9, impactFrame=3), "must not be later"),
                           (dict(types=["burst"], typo=1), "Unknown craft option"),
                           (dict(types=["multi"], partnerAt=dict(yawDegrees=1)), "needs craft.partner"),
                           (dict(types=["additive"], weights=[.5]), "need craft.bases"),
                           (dict(types=["transition"], next="inbox/a.fbx"), "NPZ")):
            with self.assertRaisesRegex(ValueError, text):
                craft.validate(spec)

    def test_rules_are_at_least_as_strict_as_the_published_options(self):
        """Other tools publish only the types, so validate() must refuse whatever the full schema refuses."""
        clip = "inbox/a.npz"
        good = dict(types=list(craft.TYPES), cueFrame=1, keyFrame=20, impactFrame=30, effector="left-foot", partner=clip,
                    partnerAt=dict(position=[0, .5, -1.], yawDegrees=-180., startFrame=-4), approved=clip, previous=clip,
                    next=clip, bases=[dict(source=clip, frame=3), dict(source=clip)], weights=[.5, 1], referenceFrame=0)
        self.assertEqual(good.keys(), craft.SCHEMA["properties"].keys())
        checker = jsonschema.Draft202012Validator(craft.SCHEMA)
        checker.validate(good)
        craft.validate(good)
        junk = (None, True, 0, -1, 1.5, 9600, -9600, 20000, 361., -1e9, "", "x", "burst", [], {}, [[]], [None], [True], [0],
                [2.], [.1]*4, [0, 0], [0, 0, 1e9], ["burst", "burst"], ["punch"], [clip]*3, dict(x=1), [dict(x=1)],
                [dict(frame=1)], [dict(source=clip, x=1)], [dict(source=clip, frame=-1)], [dict(source=clip, frame=True)],
                [dict(source=clip)]*3, [dict(source=5)], dict(position=[0, 0]), dict(position=[0, "a", 0]),
                dict(position=[0, 0, 2e4]), dict(position=5), dict(yawDegrees="a"), dict(yawDegrees=400),
                dict(startFrame=.5), dict(startFrame=99999), dict(yawDegrees=1, x=1))
        refused = 0
        for key in good:
            for value in junk:
                spec = dict(good, **{key: value})
                try:
                    craft.validate(spec)
                    self.assertTrue(checker.is_valid(spec), (key, value))
                except ValueError as exc:
                    refused += 1
                    self.assertRegex(str(exc), r"^(craft|Unknown craft)")
                    self.assertLess(len(str(exc)), 200)
        self.assertGreater(refused, 400)
        for spec in (None, [], "burst", {}, dict(good, x=1)):
            with self.assertRaisesRegex(ValueError, "^(craft|Unknown craft)"):
                craft.validate(spec)


class ReviewedDefects(unittest.TestCase):
    """One test for each defect that an independent review reproduced."""

    def test_bodily_checks_at_source_rate(self):
        for fps in (24, 25, 30, 48, 50, 60):
            with self.subTest(fps=fps):
                a = Actor(3*fps)
                a.fps = fps
                t = a.t/fps
                beats = np.floor(t/.75)+ease(t % .75, 0., .5)
                a.turn("LeftFoot", y=120.).turn("RightArm", y=60.*beats).turn("LeftLeg", z=-13.)
                report = a.review("everyday", offset=10)
                self.assertTrue({"ankle_wrung", "legs_through", "stop_and_go"} <= kinds(report), kinds(report))
                note = next(n for n in report["general"]["findings"] if n["kind"] == "ankle_wrung")
                self.assertEqual(note["frames"], [10, 10+a.n])
                stops = next(n for n in report["general"]["findings"] if n["kind"] == "stop_and_go")
                # At 30 fps the slowing arm falls below the rest threshold at frame 13.
                self.assertEqual(stops["frames"][0], 10+round(13*fps/30))
                clean = Actor(3*fps)
                clean.fps = fps
                clean.t *= FPS/fps
                self.assertFalse(kinds(clean.alive().review("everyday")))

    def test_twist_duration_and_first_frame_use_source_samples(self):
        for length in (5, 6):
            a = Actor(60)
            a.fps = 60
            a.turn("LeftFoot", y=np.where((a.t >= 11) & (a.t < 11+length), 120., 0.))
            report = a.review("everyday", offset=10)
            self.assertEqual([n["frames"] for n in report["general"]["findings"] if n["kind"] == "ankle_wrung"],
                             [[21, 27]] if length == 6 else [])

    def test_missed_contact_and_inferred_floor(self):
        a = Actor(30)
        a.p[:, 1] += .35
        row = dict(joint="left-foot", mode="contact", position=[0., 0., 0.])
        self.assertIn("hovers", kinds(a.review("everyday", ground=0., scene=[row])))
        self.assertTrue(a.review("everyday")["general"]["facts"]["groundInferred"])
        self.assertFalse(a.review("everyday", ground=0.)["general"]["facts"]["groundInferred"])

    def test_unmeasured_palm_without_rotations(self):
        actor = Actor(30)
        data = actor.tracks()
        data.pop("global_rot_mats")
        hand = dict(joint="right-hand", mode="contact", position=[1., 2., 3.])
        foot = dict(hand, joint="left-foot")
        body = craft.prepare(data, actor.sk, FPS)
        spec = dict(types=["interaction"])
        with self.subTest(check="balance"):
            np.testing.assert_array_equal(craft._carried(body, [hand]), craft._carried(body, []))
        with self.subTest(check="touch"):
            result = craft._interaction(body, 0, 30, spec, dict(scene=[hand, foot]))
            self.assertEqual([row["index"] for row in result["facts"]["contacts"]], [2])
        with self.subTest(check="combined"):
            report = craft.review(data, actor.sk, FPS, dict(types=["functional", "interaction"]), scene=[hand, foot])
            self.assertEqual(check(report, "functional")["coverage"], "not_covered")
            self.assertEqual(check(report, "interaction")["facts"]["contacts"][0]["joint"], "left-foot")
        report = craft.review(data, actor.sk, FPS, spec, scene=[hand])
        interaction = check(report, "interaction")
        self.assertEqual(interaction["coverage"], "not_covered")
        self.assertIn("rotations", interaction["facts"]["unavailableChecks"])
        self.assertNotIn("never_touches", kinds(report))

    def test_foot_support_only_while_on_the_box(self):
        a = Actor(40)
        a.p[:, 1] += .35
        a.p[20:, 1] += .08
        h = a.tracks()["posed_joints"][0, a.names.index("LeftFoot"), 1]-.03
        box = dict(joint="left-foot", mode="contact", boxMin=[-1., 0., -1.], boxMax=[1., h, 1.],
                   startFrame=10, endFrame=50, radiusMetres=.03)
        report = a.review("everyday", ground=0., offset=10, scene=[box])
        self.assertEqual([n["frames"] for n in report["general"]["findings"] if n["kind"] == "hovers"], [[30, 50]])

    def test_interaction_ground_override(self):
        import motion_interaction as interaction
        data = Actor(30).tracks()
        for scene, expected in (({}, .35), (dict(groundMetres=.2), .2)):
            args = dict(groundMetres=.35, interaction=dict(scene=scene))
            with patch.object(interaction, "report", return_value={}) as report:
                interaction.of_file("inbox/test.npz", data, args)
            self.assertEqual(report.call_args.args[0].ground, expected)

    def test_invalid_numbers_end_as_an_unread_clip(self):
        a = Actor(60).alive(.2)
        head = a.names.index("Head")
        for key, at, bad in (("posed_joints", (30, head, 0), np.nan), ("root_positions", (30, 1), np.nan),
                             ("foot_contacts", (30, 0), np.nan), ("posed_joints", (30, head, 0), np.inf),
                             ("posed_joints", (30, head, 0), 1e6)):
            data = {name: np.array(value, float) for name, value in a.tracks().items()}
            data[key][at] = bad
            for kind in ("everyday", "functional", "locomotion", "loop", "burst"):
                report = craft.review(data, a.sk, FPS, dict(types=[kind]))
                self.assertEqual((report["status"], report["reason"]), ("unavailable", "invalid_motion_values"))
                json.dumps(craft.finish(report, "passed"), allow_nan=False)
        self.assertEqual(craft._plain(dict(a=[np.nan, np.float64(1.5)], b=(np.int64(2), -np.inf))),
                         dict(a=[None, 1.5], b=[2, None]))

    def test_given_floor_exposes_a_hovering_body(self):
        def actor(lift, travel=0.):
            a = Actor(120).alive(.2)
            a.p[:, 1] += .05+lift
            a.p[:, 2] += travel*a.t/FPS
            return a
        self.assertNotIn("hovers", kinds(actor(0.).review("everyday", ground=0.)))
        for travel in (0., 1.):
            found = kinds(actor(.5, travel).review("everyday", "locomotion", ground=0.))
            self.assertIn("hovers", found)
            # Nothing is planted up there, so nothing may be judged as a planted foot.
            self.assertFalse(found & {"weight_never_shifts", "no_planted_foot"}, found)
        for joint, excused in (("pelvis", True), ("left-foot", True), ("right-hand", False), ("right-hand", True)):
            a = actor(.5)
            if joint == "right-hand" and excused:
                a.turn("RightArm", z=-150.)
            spot = target_points(a.tracks(), a.sk, joint)[0]
            rule = dict(joint=joint, mode="contact", position=spot.tolist(), toleranceMetres=.02, startFrame=0, endFrame=120)
            self.assertEqual("hovers" not in kinds(a.review("everyday", ground=0., scene=[rule])), excused, joint)
            rule["position"] = [0., 1.5, 0.]
            if joint != "pelvis":
                self.assertIn("hovers", kinds(a.review("everyday", ground=0., scene=[rule])))

    def test_a_raised_foot_is_not_a_support(self):
        a = Actor(90).alive(.2).turn("RightLeg", x=-50.).turn("RightShin", x=80.)
        for ground in (None, -.05):
            b = craft.prepare(a.tracks(ground), a.sk, FPS, ground=ground)
            self.assertLess(abs(b.clear[:, :2]).max(), .03)
            self.assertGreater(b.clear[:, 2:].min(), .1)
        self.assertIn("static_imbalance", kinds(a.review("everyday")))

    def test_contact_uses_the_requested_tolerance(self):
        import motion_scene
        a = Actor(70).alive(.2)
        data = a.tracks()
        hand = target_points(data, a.sk, "right-hand")[35]
        for tolerance in (.005, .02):
            rule = dict(joint="right-hand", mode="contact", position=(hand+[.008, 0., 0.]).tolist(), startFrame=26,
                        endFrame=48, toleranceMetres=tolerance)
            hard = motion_scene.measure(data, a.sk, [rule])["status"]
            report = craft.review(data, a.sk, FPS, dict(types=["interaction"]), scene=[rule])
            held = check(report, "interaction")["facts"]["contacts"][0]["heldFrames"]
            self.assertEqual((hard, held), ("failed", 0) if tolerance < .01 else ("passed", 22))
            self.assertEqual("never_touches" in kinds(report), hard == "failed")

    def test_wrong_impact_frame_does_not_hide_the_strike(self):
        for frame in (10, 32, 33, 37, 49):
            report = punch().review("burst", impactFrame=frame)
            self.assertEqual(kinds(report), {"peak_misses_impact"}, frame)
            self.assertEqual(check(report, "burst")["facts"]["peakFrame"], 34)
            self.assertIn("Do not smooth", report["keep"][0]["why"])
        # The text promises the hit frame and two frames before it. The check must accept exactly that.
        self.assertIn("up to 2 frames before", check(report, "burst")["findings"][0]["try"])
        for frame in (34, 35, 36):
            self.assertEqual(kinds(punch().review("burst", impactFrame=frame)), set(), frame)
        self.assertIn("no_accent", kinds(Actor(60).alive().review("burst", impactFrame=30)))

    def test_cue_only_binds_the_frames_it_belongs_to(self):
        for types in (["functional", "multi"], ["functional", "interaction"]):
            craft.validate(dict(types=types, cueFrame=10, keyFrame=50, impactFrame=5))
            with self.assertRaisesRegex(ValueError, "must not be later"):
                craft.validate(dict(types=types, cueFrame=10, keyFrame=9, impactFrame=50))
        with self.assertRaisesRegex(ValueError, "must not be later"):
            craft.validate(dict(types=["functional", "burst"], cueFrame=10, keyFrame=50, impactFrame=5))

    def test_weight_shift_does_not_depend_on_heading(self):
        seen = []
        for yaw in (0, 30, 45, 60, 90, 200):
            a = Actor(120).alive(.02)
            # A small square. World axes measure it 1.4 times wider once it is turned by 45 degrees.
            corner = np.interp(a.t, [0, 30, 60, 90, 119], [0., 1., 1., 0., 0.])
            a.lean(.007*corner, .007*np.interp(a.t, [0, 30, 60, 90, 119], [0., 0., 1., 1., 0.]))
            turn = Rotation.from_euler("y", yaw, degrees=True).as_matrix()
            a.r[:, 0], a.p = turn @ a.r[:, 0], a.p @ turn.T
            report = a.review("everyday")
            seen.append((check(report, "everyday")["facts"]["weightShiftMetres"], "weight_never_shifts" in kinds(report)))
        self.assertEqual(len(set(seen)), 1, seen)

    def test_60_fps_source_reads_like_its_30_fps_twin(self):
        def flick(rate):
            a = punch(rate=rate)
            # One 30 fps frame out and back, exactly as an engine shows it after resampling.
            return a.turn("LeftForeArm", y=np.interp(a.t, [54, 55, 56], [0., 16., 0.]))
        def kick(rate):
            a = Actor(61, rate=rate)
            a.turn("Chest", y=12.*np.sin(2.*np.pi*a.t/60.)).turn("RightArm", z=14.*np.sin(2.*np.pi*a.t/60.))
            return a.turn("LeftArm", z=45.*np.sin(np.pi*a.t/60.))
        def snap(rate):
            a = Actor(60, rate=rate).alive(.3)
            return a.turn("RightForeArm", y=np.interp(a.t, [20, 23], [80., -18.]))
        cases = ((lambda rate: between(60, rate=rate), ("everyday",), "moves_in_lockstep"),
                 (flick, ("everyday",), "single_frame_pop"), (kick, ("loop",), "seam_kick"),
                 (snap, ("everyday",), "limb_snap"), (lambda rate: punch(rate=rate), ("burst",), None),
                 (lambda rate: punch(rate=rate, wind=False), ("burst",), "no_wind_up"),
                 (lambda rate: punch(rate=rate, lag=0.), ("burst",), "force_all_at_once"))
        for build, types, expected in cases:
            slow, fast = (build(rate).review(*types) for rate in (1, 2))
            self.assertEqual(kinds(slow), kinds(fast), types)
            if expected:
                a, b = (next(n for part in (r["general"], *r["checks"]) for n in part["findings"] if n["kind"] == expected)
                        for r in (slow, fast))
                self.assertEqual(a["unit"], b["unit"])
                self.assertNotIn("per frame", a["unit"])
                if a["unit"] != "frames":
                    self.assertLess(abs(a["value"]-b["value"]), .2*abs(a["value"])+.02, (a, b))

    def test_60_fps_contact_release_and_reaction(self):
        def release(rate):
            a = Actor(60, rate=rate).alive(.2)
            a.turn("RightForeArm", y=70.*np.interp(a.t, [0, 20, 40, 46], [1., 0., 0., 1.]))
            data = a.tracks()
            hand = target_points(data, a.sk, "right-hand")[30*rate].tolist()
            return a.review("interaction", scene=[dict(joint="right-hand", mode="contact", position=hand, toleranceMetres=.03,
                                                       startFrame=20*rate, endFrame=41*rate)])
        slow, fast = release(1), release(2)
        self.assertIn("snaps_off_target", kinds(slow))
        self.assertEqual(kinds(slow), kinds(fast))
        def answer(rate, start):
            b = Actor(64, rate=rate).alive(.2)
            b.turn("Chest", x=-28.*ease(b.t, start, 7)).turn("Head", x=-15.*ease(b.t, start+1, 7))
            with patch.object(craft, "_load", return_value=(b.tracks(), b.sk)):
                report = punch(rate=rate).review("multi", partner="b.npz", impactFrame=34*rate,
                                                 partnerAt=dict(position=[0., 0., .72], yawDegrees=180))
            return kinds(report) & {"no_reaction", "reacts_before_the_cause", "late_reaction"}
        for start in (22, 35, 50, 200):
            self.assertEqual(answer(1, start), answer(2, start), start)

    def test_named_frames_stay_inside_the_clip(self):
        a = Actor(61)
        a.turn("Head", y=70.*np.interp(a.t, [56, 60], [0., 1.]))
        report = a.review("loop")
        self.assertIn("accent_repeats", kinds(report))
        early = Actor(64)
        early.turn("Chest", x=-28.*ease(early.t, 1, 5)).turn("Head", x=-15.*ease(early.t, 1, 5))
        with patch.object(craft, "_load", return_value=(early.tracks(), early.sk)):
            multi = punch().review("multi", partner="b.npz", impactFrame=1, offset=0,
                                   partnerAt=dict(position=[0., 0., 1.], startFrame=-10))
        self.assertIn("reacts_before_the_cause", kinds(multi))
        self.assertEqual(check(multi, "multi")["facts"]["reactionFrame"], 0)
        self.assertLess(check(multi, "multi")["facts"]["reactionSeconds"], -.1)
        for row, end in ((report, 61), (multi, 64)):
            for note in [n for part in (row["general"], *row["checks"]) for n in part["findings"]]+row["keep"]:
                self.assertTrue(0 <= note["frames"][0] < note["frames"][1] <= end, note)

    def test_seams_and_windows_share_one_frame_count(self):
        a = Actor(90).alive()
        a.turn("LeftArm", z=np.where(a.t >= 31, 14., 0.))
        rows = [check(a.review("transition", offset=offset, seams=[dict(startFrame=28+offset, frames=12)]),
                      "transition")["findings"] for offset in (0, 100)]
        self.assertEqual([row["kind"] for row in rows[0]], ["seam_jolt"])
        self.assertEqual([dict(row, frames=[f+100 for f in row["frames"]]) for row in rows[0]], rows[1])

    def test_long_clips_stay_light_and_exact(self):
        import tracemalloc
        a = Actor(3600).alive()
        a.turn("LeftLeg", x=25.*np.sin(.21*a.t)).turn("RightLeg", x=-25.*np.sin(.21*a.t))
        data = a.tracks()
        tracemalloc.start()
        b = craft.prepare(data, a.sk, FPS)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        self.assertLess(peak, 120e6)
        facts, notes = {}, []
        craft._repeats(b, 0, 600, facts, notes, loop=False)
        pose = craft._stack(b, 0, 600)[0]
        size = np.linalg.norm(pose-pose.mean(axis=0), axis=-1).mean(axis=0).sum()
        error = [np.linalg.norm(pose[lag:]-pose[:-lag], axis=-1).mean(axis=0).sum()/(1.414*size) for lag in range(10, 301)]
        first = next(i for i in range(1, 290) if error[i] < error[i-1] and error[i] <= error[i+1] and error[i] < .22)
        self.assertEqual(facts["innerCycleSeconds"], round((first+10)/FPS, 2))
        self.assertAlmostEqual(notes[0]["value"], error[first], 3)
        # A body lying down has no heading. It keeps the nearest one, the earlier of two equally near.
        flip = Actor(41)
        flip.turn("Hips", z=np.where((flip.t > 10) & (flip.t < 30), 90., 0.), y=np.where(flip.t < 20, 0., 60.))
        yaw = craft.prepare(flip.tracks(), flip.sk, FPS).yaw
        self.assertTrue(np.allclose(yaw[:21], yaw[0], atol=1.) and np.allclose(yaw[21:], yaw[-1], atol=1.))
        self.assertAlmostEqual(abs(yaw[-1]-yaw[0]), 60., 0)

    def test_additive_angles_match_the_biomechanics_report(self):
        a = punch()
        data = a.tracks()
        full, short = bio._angles(data, a.sk), craft._bends(data["posed_joints"], craft.prepare(data, a.sk, FPS).joint)
        self.assertEqual(len(short), 5)
        for name, values in short.items():
            np.testing.assert_allclose(values, full[name], atol=1e-9)


class GeneratedClips(unittest.TestCase):
    """The sample clips that ship with Kimodo. Generated motion must not drown in notes."""

    def test_matched_types_stay_quiet(self):
        import kimodo
        folder = Path(kimodo.__file__).parent / "assets/demo/examples/kimodo-soma-rp"
        files = sorted(folder.glob("*/motion.npz"))
        if not files:
            self.skipTest("Kimodo sample clips are not installed")
        total = 0
        for path in files:
            with np.load(path) as clip:
                world, points = clip["global_rot_mats"].astype(float), clip["posed_joints"].astype(float)
            sk = compose.skeleton(world.shape[1])
            local = np.stack([world[:, j] if p < 0 else world[:, p].swapaxes(-1, -2) @ world[:, j]
                              for j, p in enumerate(sk.joint_parents.tolist())], axis=1)
            data = pose_tracks(local, points[:, 0], sk, FPS)
            report = craft.review(data, sk, FPS, dict(types=["everyday", "locomotion"]))
            self.assertLessEqual(report["findingCount"], 2, (path.parent.name, kinds(report)))
            total += report["findingCount"]
        self.assertLessEqual(total, len(files))


class StyleScore(unittest.TestCase):
    def score(self, actor, *types):
        data = actor.tracks()
        windows = craft.accents(craft.review(data, actor.sk, FPS, dict(types=list(types)))) if types else ()
        return bio.evaluate(data, actor.sk, FPS, dict(style="neutral"), detail=True, fk=True, accents=windows)

    def test_declared_hit_is_not_roughness(self):
        sharp = punch()
        # A rebound is part of a hard hit. The old score counted it as a fault.
        sharp.turn("RightForeArm", y=np.interp(sharp.t, [33, 34, 35, 37], [0., 14., 4., 0.]))
        plain, declared = self.score(sharp), self.score(sharp, "burst")
        self.assertGreater(declared["score"], plain["score"]+3.)
        self.assertNotIn("accentFrames", plain)
        self.assertEqual(len(declared["accentFrames"]), 1)
        self.assertEqual(plain["angles"], declared["angles"])

    def test_a_declared_burst_does_not_hide_noise_elsewhere(self):
        noisy = punch()
        noisy.turn("LeftForeArm", y=np.where(noisy.t == 55, 22., 0.))
        result = self.score(noisy, "burst")
        self.assertEqual(result["hints"][0]["peakFrame"], 55)
        self.assertGreater(result["deductions"]["reversals"], 5.)
        calm = Actor(60).alive()
        self.assertEqual(self.score(calm), self.score(calm, "burst"))


class Delivery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        for folder in ("inbox", "jobs", "motions"):
            (self.home / folder).mkdir()
        for component in (engine, plugin):
            self.enterContext(patch.object(component, "HOME", self.home))
        self.count = 0
        self.clips = {}
        for name, actor in (("punch", punch()), ("limp", punch(stop="soft", wind=False)), ("idle", Actor(64).alive())):
            self.clips[name] = f"inbox/{name}.npz"
            np.savez(self.home / self.clips[name], local_rot_mats=actor.r, root_positions=actor.p,
                     posed_joints=np.zeros((actor.n, 77, 3)))
        schema = Path(__file__).resolve().parents[1] / "docs/ruyi-hyperlink-v1.schema.json"
        self.schema = json.loads(schema.read_text("utf8")) if schema.is_file() else None

    def run_job(self, operation, **args):
        jsonschema.validate(args, plugin.TOOLS[operation]["inputSchema"])
        self.count += 1
        job = self.home / "jobs" / f"{self.count:032x}"
        job.mkdir()
        expected = args.pop("expectedSources", {})
        plugin.save(job / "request.json", dict(name=operation, args=args, expectedSources=expected))
        with patch.object(engine, "generate", side_effect=AssertionError("Unexpected inference")):
            engine.work(job)
        status = plugin.call("kimodo_status", dict(id=job.name))
        self.assertEqual(status["state"], "done", status)
        if self.schema:
            jsonschema.validate(status["rlink"], self.schema)
        return status["result"], status["rlink"]

    def test_analysis_receipt_is_advisory(self):
        source = self.clips["limp"]
        plain, before = self.run_job("motion_analyze", source=source, limits=dict(maxRootAcceleration=.001))
        report, receipt = self.run_job("motion_analyze", source=source, limits=dict(maxRootAcceleration=.001),
                                       craft=dict(types=["burst"]))
        notes = report.pop("craft")
        self.assertEqual(report, plain)
        self.assertEqual((plain["status"], notes["hardStatus"]), ("failed", "failed"))
        self.assertTrue(notes["reading"].startswith("Hard checks are failed"))
        self.assertEqual([row["kind"] for row in check(notes, "burst")["findings"]], ["no_accent"])
        rows = {row["name"]: row["status"] for row in receipt["checks"]}
        self.assertEqual(rows.pop("craft_review"), "not_verified")
        self.assertEqual(rows, {row["name"]: row["status"] for row in before["checks"]})

    def test_window_is_compared_with_the_same_window_of_the_approved_clip(self):
        a = Actor(90).alive()
        a.turn("LeftForeArm", y=np.where(a.t == 80, 22., 0.))
        name = "inbox/popped.npz"
        np.savez(self.home / name, local_rot_mats=a.r, root_positions=a.p, posed_joints=np.zeros((90, 77, 3)))
        for start, end in ((0, 60), (20, 60), (0, 90)):
            report, _ = self.run_job("motion_analyze", source=name, startFrame=start, endFrame=end,
                                     craft=dict(types=["everyday"], approved=name))
            versus = report["craft"]["versusApproved"]
            self.assertEqual((versus["fixes"], versus["introduces"], versus["changed"]), ([], [], []), (start, end))
        self.assertIn("single_frame_pop", versus["unchanged"])
        short = "inbox/short.npz"
        np.savez(self.home / short, local_rot_mats=a.r[:30], root_positions=a.p[:30], posed_joints=np.zeros((30, 77, 3)))
        report, _ = self.run_job("motion_analyze", source=name, startFrame=40, endFrame=80,
                                 craft=dict(types=["everyday"], approved=short))
        self.assertIn("ends before this frame window", report["craft"]["reason"])

    def test_audition_order_and_eligibility_ignore_the_notes(self):
        motions = [self.clips[n] for n in ("limp", "idle", "punch")]
        request = dict(motions=motions, criteria=dict(framesMin=60))
        plain, _ = self.run_job("motion_audition", **request)
        spec = dict(types=["burst", "transition"], impactFrame=34, approved=self.clips["punch"])
        report, receipt = self.run_job("motion_audition", craft=spec, **request)
        counts = {row["index"]: row["craft"]["findingCount"] for row in report["candidates"]}
        self.assertGreater(counts[1], counts[3])
        self.assertEqual([{k: v for k, v in row.items() if k != "craft"} for row in report["candidates"]],
                         plain["candidates"])
        for key in ("status", "recommendedIndex", "eligibleCount"):
            self.assertEqual(report[key], plain[key])
        self.assertEqual(report["recommendedIndex"], 1)
        versus = next(row["craft"]["versusApproved"] for row in report["candidates"] if row["index"] == 1)
        self.assertEqual(versus["decision"], "keep_approved_until_a_person_decides")
        self.assertIn("no_accent", versus["introduces"])
        self.assertLess(len(json.dumps(report["candidates"])), 12000)
        self.assertEqual(len(receipt["sources"]), 3)

    def test_declared_burst_moves_only_the_soft_score(self):
        """Gates and eligibility stay. The soft score may rise, and the audition orders equal candidates by it."""
        soft = punch(stop="soft")
        soft.turn("LeftForeArm", y=2.*(soft.t % 6 == 0))
        np.savez(self.home / "inbox/soft.npz", local_rot_mats=soft.r, root_positions=soft.p,
                 posed_joints=np.zeros((soft.n, 77, 3)))
        request = dict(motions=["inbox/soft.npz", self.clips["punch"]], biomechanics=dict(activity="general", limits=[
            dict(metric="leftKneeFlexion", kind="hard", maxDegrees=170.)]))
        # The drawn punch turns its feet together with the hips. Only the craft score is under test here.
        with patch("motion_join.worst", return_value=dict(footSlideMetres=0., footSlideFrames=None)):
            plain, _ = self.run_job("motion_audition", **request)
            declared, _ = self.run_job("motion_audition", craft=dict(types=["burst"]), **request)
        rows = [{row["index"]: row for row in report["candidates"]} for report in (plain, declared)]
        for index in (1, 2):
            before, after = (row[index] for row in rows)
            self.assertEqual((before["status"], before["eligible"]), (after["status"], after["eligible"]))
            self.assertGreaterEqual(after["score"], before["score"])
        self.assertEqual((plain["status"], plain["eligibleCount"]), (declared["status"], declared["eligibleCount"]))
        # The sharp punch no longer loses to the weak one for stopping hard.
        self.assertEqual((plain["recommendedIndex"], declared["recommendedIndex"]), (1, 2), rows)

    def test_extra_clips_are_bound_and_counted(self):
        spec = dict(types=["multi"], partner=self.clips["idle"],
                    partnerAt=dict(position=[0., 0., .65], yawDegrees=180))
        report, receipt = self.run_job("motion_analyze", source=self.clips["punch"], craft=spec)
        self.assertEqual(receipt["sources"], [self.clips["punch"], self.clips["idle"]])
        facts = check(report["craft"], "multi")["facts"]
        self.assertEqual(facts["facingDegrees"][1] < 30, True, facts)
        self.assertIn("no_reaction", kinds(report["craft"]))
        args = dict(motions=[f"inbox/{i}.npz" for i in range(12)], craft=spec)
        with self.assertRaisesRegex(ValueError, "at most 12 clips"):
            audition.validate(args)
        audition.validate(dict(args, motions=args["motions"][:11]))
        with self.assertRaises((OSError, ValueError)):
            plugin.submit("motion_analyze", dict(source=self.clips["punch"], craft=dict(spec, partner="inbox/none.npz")),
                          {}, self.home / "jobs" / ("f"*32))

    def test_phase_notes(self):
        phases = [dict(startFrame=0, endFrame=24, craft=dict(types=["everyday"])),
                  dict(startFrame=24, endFrame=60, craft=dict(types=["burst"], impactFrame=34)),
                  dict(startFrame=60, endFrame=90, craft=dict(types=["transition"]))]
        report, receipt = self.run_job("motion_audition", motions=[self.clips["punch"]], phases=phases,
                                       biomechanics=dict(activity="general"))
        rows = report["candidates"][0]["phases"]
        self.assertEqual([row["craft"]["status"] for row in rows], ["review", "review", "unavailable"])
        self.assertEqual(rows[2]["status"], "inconclusive")
        self.assertNotIn("_accents", rows[1])
        self.assertIn(dict(name="craft_review", status="not_verified", reason="Advisory notes. Watch the clip."),
                      receipt["checks"])
        schema = plugin.TOOLS["motion_audition"]["inputSchema"]
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(dict(motions=["inbox/a.npz"], phases=[
                dict(startFrame=0, endFrame=24, craft=dict(types=["loop"])), phases[1]]), schema)

    def test_every_tool_gives_the_same_short_error(self):
        clip = self.clips["punch"]
        requests = dict(motion_analyze=dict(source=clip), motion_audition=dict(motions=[clip]),
                        motion_compose=dict(clips=[dict(source=clip)]), motion_loop=dict(source=clip, loopMode="inPlace"))
        def ask(name, spec, phase=False):
            args = dict(requests[name])
            if phase:
                args["phases"] = [dict(startFrame=0, endFrame=24, craft=spec), dict(startFrame=24, endFrame=60, intent="idle")]
            else:
                args["craft"] = spec
            with self.assertRaises(ValueError) as caught:
                plugin.call(name, args)
            return str(caught.exception)
        for spec in (dict(types=["punch"]), dict(types=["burst"], effector="head"), dict(types=["burst"], impact=3),
                     dict(types=["multi"], partner=clip, partnerAt="here"), dict(types=["burst"], cueFrame=3.5),
                     dict(types=["additive"], bases=[dict(source=clip)], weights=[2]), dict(types="burst"), "burst"):
            errors = {ask(name, spec) for name in requests}
            self.assertEqual(len(errors), 1, errors)
            self.assertLess(len(errors.pop()), 200)
        self.assertIn("Set those on the whole clip", ask("motion_audition", dict(types=["loop"]), True))
        self.assertIn("craft.types needs", ask("motion_audition", dict(types=["punch"]), True))
        self.assertIn("must lie in the phase", ask("motion_audition", dict(types=["burst"], impactFrame=40), True))
        # 34.0 is a valid JSON integer. Tools that list only the types still hand a frame to the worker.
        for name in requests:
            with patch.object(plugin, "submit", side_effect=lambda name, args, *rest: args):
                kept = plugin.call(name, dict(requests[name], craft=dict(types=["burst"], impactFrame=34.)))
            self.assertIs(type(kept["craft"]["impactFrame"]), int)

    def test_tool_list_stays_small(self):
        tools = copy.deepcopy(list(plugin.TOOLS.values()))
        whole = json.dumps(tools)
        found = []
        for tool in tools:
            props = tool["inputSchema"]["properties"]
            for owner in (props, props.get("phases", {}).get("items", {}).get("properties", {})):
                if "craft" in owner:
                    found.append(owner.pop("craft"))
        self.assertEqual(len(found), 5)
        self.assertLess(len(whole)-len(json.dumps(tools)), 4096)
        self.assertNotIn("$ref", json.dumps(found))
        for schema in found:
            jsonschema.Draft202012Validator.check_schema(schema)
            self.assertEqual(schema["type"], "object")
            validator = jsonschema.Draft202012Validator(schema)
            self.assertFalse(validator.is_valid({}))
            self.assertTrue(validator.is_valid(dict(keyFrame=10)))
            self.assertTrue(validator.is_valid(dict(types=["functional"])))

    def test_compose_reports_real_seams_and_loops(self):
        spec = dict(types=["transition", "burst"], approved=self.clips["punch"])
        report, receipt = self.run_job("motion_compose", clips=[dict(source=self.clips[n]) for n in ("punch", "idle")],
                                       blender=False, unreal=False, craft=spec, biomechanics=dict(activity="general"))
        self.assertEqual(check(report["craft"], "transition")["facts"]["seamsChecked"], 1)
        self.assertEqual(report["craft"]["hardStatus"], "measured")
        self.assertEqual(receipt["settings"]["craft"], spec)
        master = next(a for a in receipt["artifacts"] if a["role"] == "master")
        self.assertLess(len(json.dumps(master["craft"])), 3000)
        self.assertEqual(len(report["biomechanics"]["accentFrames"]), 1)
        loop, _ = self.run_job("motion_loop", source=self.clips["idle"], loopMode="inPlace", blender=False, unreal=False,
                               craft=dict(types=["loop", "everyday"]))
        self.assertTrue(check(loop["craft"], "loop")["facts"]["endsOnCopyOfFirstPose"])
        plain, _ = self.run_job("motion_loop", source=self.clips["idle"], loopMode="inPlace", blender=False, unreal=False)
        self.assertNotIn("craft", plain)

    def test_timed_source_can_be_its_own_approved_version(self):
        from motion_time_map import validate
        name = self.clips["punch"]
        args = dict(clips=[dict(source=name)], groundMetres=0., timeMap=dict(startFrame=20, endFrame=40, keys=[
            dict(frame=30, sourceFrame=31.)]), craft=dict(types=["burst"], approved=name))
        validate(args, {name: "0"*64})
        with self.assertRaisesRegex(ValueError, "only name the timed source"):
            validate(dict(args, craft=dict(types=["burst"], approved=self.clips["idle"])), {name: "0"*64})

    def test_unusable_comparison_clip_does_not_lose_the_edit(self):
        np.savez(self.home / "inbox/robot.npz", local_rot_mats=np.tile(np.eye(3), (20, 34, 1, 1)),
                 root_positions=np.zeros((20, 3)), posed_joints=np.zeros((20, 34, 3)))
        for spec in (dict(types=["multi"], partner="inbox/robot.npz"),
                     dict(types=["burst"], approved="inbox/robot.npz"),
                     dict(types=["additive"], bases=[dict(source=self.clips["idle"], frame=500)])):
            report, receipt = self.run_job("motion_compose", clips=[dict(source=self.clips["punch"])], blender=False,
                                           unreal=False, craft=spec)
            self.assertEqual(report["craft"]["status"], "unavailable")
            self.assertTrue(report["craft"]["reason"].startswith("other_clip_unusable: craft."), report["craft"])
            self.assertEqual([a["role"] for a in receipt["artifacts"] if a["role"] == "master"], ["master"])

    def test_capability_and_forged_notes(self):
        self.assertTrue(link.capabilities()["capabilities"]["motionCraft"])
        spec = dict(types=["burst"])
        report = craft.finish(punch().review("burst"), "measured")
        craft.verify(spec, report, "measured")
        for change in (dict(advisoryOnly=False), dict(reviewRequired=False), dict(status="passed"), dict(types=["loop"])):
            with self.assertRaises(ValueError):
                craft.verify(spec, dict(copy.deepcopy(report), **change))
        with self.assertRaisesRegex(ValueError, "longer than its bound"):
            craft.verify(spec, dict(report, look=[dict(frame=i, why="x") for i in range(9)]))
        craft.verify(spec, craft.compact(report), "measured")
        with self.assertRaises(ValueError):
            craft.verify(spec, None)


if __name__ == "__main__":
    unittest.main()
