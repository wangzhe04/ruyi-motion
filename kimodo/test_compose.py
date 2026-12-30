"""Run with the bundled Python. Synthetic clips only, no model downloads."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from jsonschema import ValidationError
from scipy.spatial.transform import Rotation, Slerp

import compose
import compose_objects
import engine
import install
import motion_hyperlink
import motion_keys
import motion_keys_solve as solver
import plugin
import unreal_import as ue

SK = compose.skeleton(77)


def idle(count, n=77):
    return np.tile(np.eye(3), (count, n, 1, 1)), np.tile([0., 1., 0.], (count, 1))


class MotionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "inbox").mkdir()
        home = patch.object(plugin, "HOME", self.root)
        home.start()
        self.addCleanup(home.stop)

    def clip(self, n, frames=12):
        r, p = idle(frames, n)
        path = self.root / "inbox" / f"{n}.npz"
        np.savez(path, local_rot_mats=r, root_positions=p)
        return dict(source="inbox/" + path.name)

    def run_job(self, clips, **options):
        return compose.compose(self.root, dict(clips=clips, blender=False, **options), lambda msg: None)

    def test_ue_independent_root_trim_retime_and_export(self):
        r, p = idle(8)
        track = np.arange(8)[:, None] * [.01, .12, -.03]
        file = self.root / "inbox/walk.npz"
        np.savez(file, local_rot_mats=r, root_positions=p, ue_root_xy_yaw=track)
        spec = dict(source="inbox/walk.npz", startFrame=2, endFrame=7, speed=.5)
        result = self.run_job([spec])
        self.assertEqual(result["ueRoot"]["frames"], 9)
        with np.load(self.root / "motion.npz") as out:
            expected = np.arange(9)[:, None] * [.005, .06, -.015]
            np.testing.assert_allclose(out["ue_root_xy_yaw"], expected)
        packet = json.loads((self.root / "motion.ue.json").read_text())
        np.testing.assert_allclose(packet["rootXYCmYaw"], expected*[100, 100, 1])
        self.run_job([spec], rootMotion="inPlace")
        self.assertNotIn("rootXYCmYaw", json.loads((self.root / "motion.ue.json").read_text()))
        joined = self.run_job([spec, spec])
        self.assertNotIn("ueRoot", joined)
        self.assertTrue(any("UE travel" in warning for warning in joined["warnings"]))

    def test_the_pelvis_of_an_unreal_clip_goes_along_with_its_root(self):
        r, p = idle(8)
        extra = dict(ue_root_xy_yaw=np.zeros((8, 3)), ue_pelvis_xyz=np.arange(8)[:, None]*[.01, 0., .02],
                     ue_elbow_roll=np.arange(8)[:, None]*[.1, -.1])
        np.savez(self.root / "inbox/walk.npz", local_rot_mats=r, root_positions=p, **extra)
        spec = dict(source="inbox/walk.npz", startFrame=2, endFrame=7, speed=.5)
        self.run_job([spec])
        packet = json.loads((self.root / "motion.ue.json").read_text())
        at = 2+np.arange(9)[:, None]*.5
        np.testing.assert_allclose(packet["pelvisOffsetCm"], at*[1., 0., 2.], atol=1e-3)
        np.testing.assert_allclose(packet["elbowRoll"], at*[.1, -.1], atol=1e-5)
        self.run_job([spec, spec])
        self.assertFalse({"pelvisOffsetCm", "elbowRoll"} & json.loads((self.root / "motion.ue.json").read_text()).keys())
        np.savez(self.root / "inbox/walk.npz", local_rot_mats=r, root_positions=p, **dict(extra, ue_pelvis_xyz=np.zeros((7, 3))))
        with self.assertRaisesRegex(ValueError, "ue_pelvis_xyz"):
            self.run_job([spec])

    def test_clips_join_by_the_way_they_travel(self):
        t = np.arange(60)/30.
        def walk(way, hips, name, speed=1.3):
            """Goes this way while its hips point elsewhere, as they do in every step."""
            r, p = idle(60, 77)
            r[:, 0] = Rotation.from_euler("y", hips, degrees=True).as_matrix()
            p[:, [0, 2]] = speed*t[:, None]*[np.sin(np.radians(way)), np.cos(np.radians(way))]
            np.savez(self.root / f"inbox/{name}.npz", local_rot_mats=r, root_positions=p)
            return dict(source=f"inbox/{name}.npz")
        first = walk(0, 0, "first")
        for way, hips, speed, turned, by in ((0, 14, 1.3, 0., "travel"), (30, 40, 1.3, -30., "travel"),
                                             (0, 14, .1, -14., "body"), (90, 0, 1.3, 0., "body")):
            with self.subTest(way=way, hips=hips, speed=speed):
                report = self.run_job([first, walk(way, hips, "second", speed)], unreal=False)
                seam, = report["seams"]
                self.assertAlmostEqual(seam["headingDeltaDegrees"], turned, delta=.1)
                self.assertEqual(seam["headingAlignedBy"], by)
                self.assertEqual(any("was turned by" in w for w in report.get("warnings", [])), abs(turned) > 5)

    def test_a_wrong_range_names_the_clip_and_its_length(self):
        clip = self.clip(77, 12)
        with self.assertRaisesRegex(ValueError, r"inbox/77\.npz has 12 frames.*endFrame 40.*0 to 12"):
            self.run_job([dict(clip, endFrame=40)])

    def test_invalid_ue_root(self):
        r, p = idle(4)
        for track in (np.zeros((3, 3)), np.full((4, 3), np.inf), np.zeros((4, 3), dtype=int)):
            np.savez(self.root / "inbox/walk.npz", local_rot_mats=r, root_positions=p, ue_root_xy_yaw=track)
            with self.assertRaisesRegex(ValueError, "UE planar root"):
                self.run_job([dict(source="inbox/walk.npz")])

    def test_short_clips(self):
        clip = self.clip(77, 4)
        for count in (3, 4):
            self.assertEqual(self.run_job([dict(clip, endFrame=count)])["frames"], count)
            with np.load(self.root / "motion.npz") as data:
                self.assertTrue(all(len(data[k]) == count for k in data.files))
        self.assertEqual(self.run_job([clip, clip])["frames"], 5)
        with self.assertRaises(ValueError):
            self.run_job([clip, clip, clip])
        with self.assertRaises(ValueError):
            self.run_job([dict(clip, startFrame=3, endFrame=1)])

    def test_joint_continuity(self):
        for size, overlap, slope, start, limit in [(16, 12, 1, 174, 26), (100, 90, 4, 176, 10)]:
            r, p = idle(size)
            v = r.copy()
            v[:, 12] = Rotation.from_euler("x", start+slope*np.arange(size)[:, None], degrees=True).as_matrix()
            (mixed, root), _ = compose.stitch((r, p), (v, p), overlap, stabilize=False)
            angle = Rotation.from_matrix(mixed[1:, 12] @ mixed[:-1, 12].transpose(0, 2, 1)).magnitude()
            self.assertLess(float(np.degrees(angle.max())), limit)
            np.testing.assert_allclose(mixed[-1], v[-1], atol=1e-6)
            np.testing.assert_allclose(root, idle(2*size-overlap)[1], atol=1e-6)

    def test_turn_and_finger(self):
        a, pa = idle(32)
        b, pb = idle(32)
        pa[:, 2] = np.arange(32)*.05
        pb[:, 0] = 100 + np.arange(32)*.05
        b[:, 0] = Rotation.from_euler("y", 90, degrees=True).as_matrix()
        b[:, 16] = Rotation.from_euler("x", 12, degrees=True).as_matrix()
        (r, p), _ = compose.stitch((a, pa), (b, pb), 10)
        np.testing.assert_allclose(p[:, 2], np.arange(len(p))*.05, atol=1e-5)
        np.testing.assert_allclose(p[:, 0], 0, atol=1e-5)
        np.testing.assert_allclose(r[-1, 16], b[-1, 16])
        np.testing.assert_allclose(np.linalg.det(r), 1, atol=1e-6)

    def test_mixed_and_resampled(self):
        a, b = self.clip(22), self.clip(77)
        result = self.run_job([dict(a, sourceFps=60), b], blendFrames=3)
        self.assertEqual((result["frames"], result["joints"]), (15, 77))
        packet = json.loads((self.root / "motion.ue.json").read_text())
        self.assertEqual(np.array(packet["rotations"]).shape, (15, 77, 4))
        with self.assertRaisesRegex(ValueError, "G1"):
            self.run_job([b, self.clip(34)])
        with self.assertRaisesRegex(ValueError, "UE humanoid"):
            self.run_job([self.clip(34)], unreal=True)
        self.assertFalse(self.run_job([self.clip(34)])["unreal"])

    def test_a_fast_clip_keeps_its_end(self):
        """Counting by rounding left out the last moment of 61 frames at 60 per second, and a closed loop came out open."""
        turn = lambda n: (np.tile(np.eye(3), (n, 2, 1, 1)), np.c_[np.arange(n, dtype=float), np.zeros((n, 2))])  # noqa: E731
        for rate in (60, 72, 90, 100, 120, 144, 240):
            for speed in (1, .5, 1.3, 2):
                for n in (*range(6, 400), 600):
                    if not 3 <= round(n*30/rate/speed) <= 3000 or n < rate*speed/10:
                        continue
                    r, p = compose.resample(*turn(n), rate, speed)
                    left = (n-1-p[-1, 0])*30/(rate*speed)              # Frames of the result that the clip would still have.
                    self.assertLess(left, 1.-1e-6, (rate, speed, n, len(p)))
        for rate, n, count in ((60, 61, 31), (120, 121, 31), (120, 241, 61), (60, 60, 30)):
            r, p = compose.resample(*turn(n), rate)
            self.assertEqual((len(p), p[-1, 0]), (count, min(n-1, (count-1)*rate/30)))
        # Everything up to 50 per second was right and stays as it is.
        for rate in (24, 25, 29.97, 50):
            for n in range(6, 601):
                today = compose.resample(*turn(n), rate)
                with compose.short_ends():
                    before = compose.resample(*turn(n), rate)
                self.assertEqual(len(before[1]), round(n*30/rate))
                np.testing.assert_array_equal(today[1], before[1])

    def test_a_length_that_an_older_engine_gave_is_still_accepted(self):
        r, p = idle(61, 22)
        np.savez(self.root/"inbox/fast.npz", local_rot_mats=r, root_positions=p)
        clip = dict(source="inbox/fast.npz", sourceFps=60)
        self.assertEqual([self.run_job([clip], **more)["frames"] for more in ({}, dict(expectedFrames=31), dict(expectedFrames=30))], [31, 31, 30])
        with self.assertRaisesRegex(ValueError, "Expected 29 frames after blending, got 31"):
            self.run_job([clip], expectedFrames=29)

    def test_invalid_input(self):
        spec = self.clip(22)
        r, p = idle(12, 22)
        for value in (float("nan"), -1.0, 0.):
            r[1, 2, 0, 0] = value
            np.savez(self.root / spec["source"], local_rot_mats=r, root_positions=p)
            with self.assertRaises(ValueError):
                self.run_job([spec])
        with self.assertRaises(ValueError):
            plugin.call("motion_compose", dict(clips=[dict(source="../unsafe.npz")]))

    def test_rotation_unwrap(self):
        q = np.radians(178)
        for degrees in range(179, 539):
            q = ue.unwrapped(np.radians(degrees % 360), q)
            self.assertAlmostEqual(np.degrees(q), degrees)

    def test_preflight_bad_registration(self):
        # preflight reads the toolbox home at call time, while install caches its registry at import time.
        registry = self.root / "components"
        registry.mkdir()
        (registry / "motion-reference.json").write_text("invalid")
        with patch.dict("os.environ", RUYI_TOOLBOX_HOME=str(self.root)), patch.object(install, "REGISTRY", registry), patch.object(install, "selfcheck"):
            with self.assertRaisesRegex(ValueError, "motion-reference"):
                install.register()
        self.assertFalse((registry / "kimodo.json").exists())


def planted_foot(frames=61):
    """A clip in which the left foot stands on one point while the hip swings over it. The foot is planted exactly."""
    sk = compose.skeleton(77)
    rest = sk.neutral_joints.numpy()
    leg, foot = rest[69]-rest[67], np.array([.1, .08, 0.])
    swing = Rotation.from_rotvec(np.stack([.5*np.sin(np.arange(frames)*np.pi/30), 0*np.arange(frames), 0*np.arange(frames)], -1)).as_matrix()
    r = np.tile(np.eye(3), (frames, 77, 1, 1))
    r[:, 67], r[:, 69] = swing, swing.transpose(0, 2, 1)
    return r, foot-(rest[67]-rest[0])-np.einsum("nij,j->ni", swing, leg), foot


class SpeedTests(unittest.TestCase):
    setUp, clip, run_job = MotionTests.setUp, MotionTests.clip, MotionTests.run_job

    def moving(self, frames=61, name="inbox/a.npz"):
        r, p = idle(frames)
        r[:, 12] = Rotation.from_euler("x", np.linspace(0, 80, frames)[:, None], degrees=True).as_matrix()
        r[:, 16] = Rotation.from_euler("y", np.linspace(0, 40, frames)[:, None]**1.2, degrees=True).as_matrix()
        p[:, 2] = np.linspace(0, 1.5, frames)**2
        np.savez(self.root / name, local_rot_mats=r, root_positions=p)
        return dict(source=name), r, p

    def saved(self):
        with np.load(self.root / "motion.npz") as data:
            return {key: data[key] for key in data.files}

    def test_frames_and_exact_sample_times(self):
        clip, r, p = self.moving()
        for speed in (.25, .8, 1.2, 1.5, 4):
            report = self.run_job([dict(clip, speed=speed)])
            count = round(60/speed)+1
            self.assertEqual((report["frames"], report["clips"][0]["frames"], report["clips"][0]["speed"]), (count, count, speed))
            out = self.saved()
            self.assertTrue(all(len(value) == count for value in out.values()))
            at = np.minimum(np.arange(count)*speed, 60)
            first = np.floor(at).astype(int)
            wanted = Rotation.from_matrix(r[first, 12]).as_rotvec()
            step = np.minimum(first+1, 60)
            for k in range(count):
                slerp = Slerp([0, 1], Rotation.from_matrix(np.stack((r[first[k], 12], r[step[k], 12]))))
                np.testing.assert_allclose(out["local_rot_mats"][k, 12], slerp(at[k]-first[k]).as_matrix(), atol=2e-6)
            np.testing.assert_allclose(out["root_positions"][:, 2], np.interp(at, np.arange(61), p[:, 2]), atol=2e-6)
            self.assertEqual(wanted.shape, (count, 3))
        for speed in (.2, 4.5, "2", True):
            with self.assertRaisesRegex(ValueError, "speed"):
                self.run_job([dict(clip, speed=speed)])
        with self.assertRaisesRegex(ValueError, "Change speed"):
            self.run_job([dict(clip, endFrame=6, speed=4)])

    def test_speed_one_is_the_same_as_no_speed(self):
        clip, _, _ = self.moving()
        for extra in (dict(), dict(startFrame=5, endFrame=40), dict(sourceFps=60.)):
            plain = self.run_job([dict(clip, **extra)])
            before = self.saved()
            same = self.run_job([dict(clip, speed=1, **extra)])
            after = self.saved()
            self.assertEqual(plain, same)
            self.assertTrue(all(np.array_equal(before[key], after[key]) for key in before))

    def test_works_with_selection_clips_and_transitions(self):
        a, _, _ = self.moving(61, "inbox/a.npz")
        b, _, _ = self.moving(41, "inbox/b.npz")
        report = self.run_job([dict(a, startFrame=10, endFrame=51, speed=2), dict(b, speed=.5, blendFrames=6)])
        # 41 frames at speed 2 are 21, 41 frames at speed .5 are 81, and 6 frames are shared.
        self.assertEqual([c["frames"] for c in report["clips"]], [21, 81])
        self.assertEqual((report["frames"], report["seams"][0]["startFrame"]), (96, 15))
        self.assertEqual(motion_hyperlink.timeline(report)["ranges"][1]["speed"], .5)
        self.assertEqual(motion_hyperlink.timeline(report)["ranges"][0]["speed"], 2)
        # A resampled clip is cut first and retimed second: 60 fps frames 20..60 are 41 frames at 30 fps.
        report = self.run_job([dict(a, startFrame=20, endFrame=61, sourceFps=60., speed=2)])
        self.assertEqual(report["frames"], round(20/2)+1)
        with self.assertRaisesRegex(ValueError, "Search first"):
            self.run_job([dict(a, speed=2)], loopMode="travel", searchFrames=3)

    def test_a_closed_loop_repeats_exactly(self):
        t = np.linspace(0, 2*np.pi, 25)
        r, p = idle(25)
        r[:, 12] = Rotation.from_euler("x", 30*np.sin(t)[:, None], degrees=True).as_matrix()
        r[:, 0] = Rotation.from_euler("y", 20*np.sin(t)[:, None], degrees=True).as_matrix()
        r[-1] = r[0]
        p[:, 2] = np.linspace(0, .9, 25)
        p[:, 1] += .02*np.sin(t)
        np.savez(self.root/"inbox/loop.npz", local_rot_mats=r, root_positions=p)
        clip = dict(source="inbox/loop.npz")
        report = self.run_job([dict(clip, repeat=3)], unreal=False)
        self.assertEqual((report["frames"], report["clips"][0]["repeat"]), (73, 3))
        self.assertNotIn("warnings", report)
        self.assertEqual(motion_hyperlink.timeline(report)["ranges"][0]["repeat"], 3)
        out = self.saved()
        for k in range(3):
            np.testing.assert_allclose(out["local_rot_mats"][24*k:24*k+25], r, atol=1e-6)
            np.testing.assert_allclose(out["root_positions"][24*k:24*k+25]-[0, 0, .9*k], p, atol=1e-5)
        self.assertEqual(self.run_job([dict(clip, repeat=3, speed=1.5)], unreal=False)["frames"], 49)
        faded = self.run_job([clip, clip, clip], blendFrames=3, unreal=False)
        self.assertEqual(sum("repeat plays" in w for w in faded["warnings"]), 1)
        with self.assertRaisesRegex(ValueError, "motion_loop first"):
            self.run_job([dict(clip, repeat=3, endFrame=16)])
        for wrong in (1.5, 0, 21):
            with self.assertRaisesRegex(ValueError, "2 to 20"):
                self.run_job([dict(clip, repeat=wrong)])

    def test_joins_that_push_drag_or_mix_walks_say_what_to_do(self):
        seam = dict(startFrame=10, frames=10, sourceHorizontalAcceleration=5., feet=dict(slides=[
            dict(foot="left", startFrame=12, endFrame=16, metres=.24, inSource=False), dict(foot="right", startFrame=12, endFrame=16, metres=.3, inSource=True)]))
        root = np.zeros((40, 3))
        root[15:, 2] = .06
        text, = compose.rough(dict(root_positions=root), [seam], {})
        for part in ("54 m/s2", "left foot slides 24 cm", "repairSeams=true", "phaseSearchFrames=10"):
            self.assertIn(part, text)
        self.assertNotIn("right foot", text)
        text, = compose.rough(dict(root_positions=root), [seam], dict(repairSeams=True, phaseSearchFrames=10))
        self.assertNotIn("repairSeams", text)
        self.assertEqual(compose.rough(dict(root_positions=0*root), [dict(seam, feet=dict(slides=[]))], {}), [])
        r, p = idle(30)
        np.savez(self.root/"inbox/a.npz", local_rot_mats=r, root_positions=p)
        np.savez(self.root/"inbox/b.npz", local_rot_mats=r, root_positions=p+np.arange(30)[:, None]*[0, 0, .05])
        clips = [dict(source="inbox/a.npz"), dict(source="inbox/b.npz")]
        self.assertFalse(any("on the spot" in w for w in self.run_job(clips, unreal=False).get("warnings", ())))
        with patch("motion_join.on_the_spot", lambda feet, root: 1.6):
            self.assertTrue(any("on the spot (1) are joined with clips that travel (2)" in w for w in self.run_job(clips, unreal=False)["warnings"]))
        self.assertTrue(any("frames, not seconds" in w for w in self.run_job([dict(clips[0], endFrame=4)], unreal=False)["warnings"]))
        p[15:, 2] = 3.8
        np.savez(self.root/"inbox/a.npz", local_rot_mats=r, root_positions=p)
        self.assertTrue(any("teleports" in w for w in self.run_job(clips[:1], unreal=False)["warnings"]))

    def test_a_foot_that_slides_is_told_with_the_way_out(self):
        import motion_rules
        from test_motion_join import stand
        places = np.zeros((41, 2, 2))
        places[:, :, 0] = [.1, -.1]
        places[:, 0, 1] = .1*np.clip((np.arange(41)-12)/12, 0, 1)
        r, p = stand(places, np.zeros((41, 2)), root=[0, 0])
        p[:, 1] += .35
        np.savez(self.root/"inbox/drag.npz", local_rot_mats=r, root_positions=p)
        clip = [dict(source="inbox/drag.npz")]
        note, = self.run_job(clip, unreal=False, groundMetres=.29)["warnings"]
        self.assertIn("The left foot slides 10 cm over the floor while it is down, frames 12 to 24. lockFeet=true", note)
        self.assertNotIn("warnings", self.run_job(clip, unreal=False, groundMetres=.29, lockFeet=True))
        with motion_rules.by(6):
            self.assertNotIn("warnings", self.run_job(clip, unreal=False, groundMetres=.29))
        lifts = np.zeros((41, 2))
        lifts[:, 1] = .15
        r, p = stand(places, lifts, root=[0, 0])
        p[:, 1] += .35
        np.savez(self.root/"inbox/hop.npz", local_rot_mats=r, root_positions=p)
        note, = self.run_job([dict(source="inbox/hop.npz")], unreal=False, groundMetres=.29, lockFeet=True)["warnings"]
        self.assertIn("lockFeet left it, because the other foot does not stand there. It is in the clip itself, so another blendFrames", note)

    def test_planted_foot_stays_planted(self):
        r, p, foot = planted_foot()
        np.savez(self.root / "inbox/plant.npz", local_rot_mats=r, root_positions=p)
        for speed in (1, 1.3, 2.5):
            self.run_job([dict(source="inbox/plant.npz", speed=speed)])
            out = self.saved()
            # The foot is at one point in the source. A straight resample may bend the arc a little, never slide it.
            self.assertLess(np.abs(out["posed_joints"][:, 69]-foot).max(), .001)
            self.assertLess(np.abs(out["posed_joints"][:, 70]-out["posed_joints"][0, 70]).max(), .001)
            self.assertTrue(out["foot_contacts"][:, :2].all())

    def test_what_is_written_in_source_frames_follows_the_speed(self):
        status = dict(result=dict(hands=[dict(joint="left-hand", startFrame=30, endFrame=51)]))
        (self.root / "jobs" / "timed").mkdir(parents=True)
        (self.root / "jobs" / "timed" / "status.json").write_text("{}", "utf8")
        clip = dict(source="jobs/timed/motion.npz", startFrame=10, endFrame=90, sourceFps=30., speed=2, frames=41)
        with patch.object(motion_hyperlink, "checked_status", return_value=status):
            row, = compose.carried_hands({}, [clip], [], 41)
            slow, = compose.carried_hands({}, [dict(clip, speed=.5, frames=161)], [], 161)
        # Output frame k shows source frame 10+2k: 30 is first reached at 10 and 50 is last reached before 20.
        self.assertEqual((row["startFrame"], row["endFrame"]), (10, 21))
        self.assertEqual((slow["startFrame"], slow["endFrame"]), (40, 82))
        with self.assertRaisesRegex(ValidationError, "maximum of 4"):
            plugin.call("motion_compose", dict(clips=[dict(source="inbox/a.npz", speed=9)]))

    def test_time_map_refuses_speed_and_says_why(self):
        from motion_time_map import validate
        args = dict(clips=[dict(source="inbox/a.npz", speed=2)], timeMap=dict(startFrame=0, endFrame=30, keys=[dict(frame=10, sourceFrame=5)]),
                    groundMetres=0.)
        with self.assertRaisesRegex(ValueError, "use speed in a separate"):
            validate(args)


FEET = ["left-foot@ground", "right-foot@ground"]


class CarriedThingTests(unittest.TestCase):
    """A key-pose job's sword (chest, then right hand, then in the air) and crate (in the world) go on into composed jobs."""
    clip = MotionTests.clip

    def setUp(self):
        MotionTests.setUp(self)
        self.enterContext(patch.object(engine, "HOME", self.root))

    def keyed(self, travel=False):
        grip = lambda at, way, **kw: dict(position=at, thumb=way, fingers="grip", **kw)  # noqa: E731
        sword = dict(name="sword", points=[0, 1, 0], axis=[0, 0, 1], keys=[dict(frame=0, position=[-.17, 1.62, -.17], degrees=205)],
                     held=[dict(joint="chest", startFrame=0, endFrame=26), dict(joint="right-hand", startFrame=26, endFrame=80)])
        crate = dict(name="crate", origin=[1, 0, 1], keys=[dict(frame=0, position=[1, 0, 1], degrees=0)])
        poses = [dict(frame=0, support=FEET),
                 dict(frame=26, support=FEET, pelvis=dict(yawDegrees=20), rightHand=grip((0, 0, 0), [0, 1, 0], space="sword")),
                 dict(frame=54, support=FEET, rightHand=grip((-.2, 1.2, .36), [.1, .9, .35]), leftHand=grip((0, -.13, 0), [0, 1, 0], space="sword")),
                 dict(frame=76, support=FEET, rightHand=grip((-.05, 1.1, .36), [0, .8, .6]), leftHand=grip((0, -.13, 0), [0, 1, 0], space="sword")),
                 dict(frame=99, support=FEET, rightHand=dict(relax=True), leftHand=dict(relax=True))]
        if travel:
            poses[0], poses[-1] = dict(frame=0, pelvis=dict(position=[0, .95, 0])), dict(frame=99, pelvis=dict(position=[0, .95, 1.2]))
        schema = plugin.TOOLS["motion_keyframe"]["inputSchema"]
        args = plugin.typed_arguments(dict(frames=100, characterScale=1., objects=[sword, crate], poses=poses), schema)
        motion_keys.validate(args)
        job = self.root / "jobs" / f"{1+travel:032x}"
        job.mkdir(parents=True)
        motion_keys.keyframe(job, args, lambda stage: None)
        plugin.save(job / "request.json", dict(name="motion_keyframe", args=args))
        return f"jobs/{job.name}/motion.npz"

    def compose(self, clips, **options):
        self.out = self.root / "jobs" / f"{9+len(list((self.root / 'jobs').iterdir())):032x}"
        self.out.mkdir()
        report = compose.compose(self.out, dict(clips=clips, blender=False, unreal=False, **options), lambda stage: None)
        plugin.save(self.out / "request.json", dict(name="motion_compose", args=dict(clips=clips)))
        return report

    def in_hand(self, folder, name, joint, frames):
        """The thing in the frame of the hand: where its origin is and how it is turned."""
        hand, at = solver.carried_by(solver.replay(engine.arrays(folder / "motion.npz"), SK), SK)(joint)
        row = next(o for o in engine.read(folder / "objects.json")["objects"] if o["name"] == name)
        turned, put = Rotation.from_quat(row["quaternions"]).as_matrix(), np.array(row["positions"])
        return (np.einsum("nji,nj->ni", hand, put-at)[frames], np.einsum("nji,njk->nik", hand, turned)[frames])

    def test_a_thing_in_the_hand_stays_in_that_hand_through_speed_cut_and_loop(self):
        name = self.keyed()
        source = self.root / name
        for options in (dict(speed=1.25, startFrame=10, endFrame=91), dict(speed=.5), dict(speed=1)):
            report = self.compose([dict(source=name, **options)])
            self.assertEqual(report["objects"][0]["name"], "sword")
            self.assertIn("objects.json", list(motion_hyperlink.outputs("motion_compose", {}, report)))
            speed, first = options.get("speed", 1), options.get("startFrame", 0)
            # Output frames that show exactly one source frame while the right hand holds the sword.
            t = np.array([k for k in range(report["frames"]) if abs(first+k*speed-round(first+k*speed)) < 1e-9 and 28 <= round(first+k*speed) < 78])
            self.assertGreaterEqual(len(t), 10)
            s = np.round(first+t*speed).astype(int)
            (op, orot), (sp, srot) = (self.in_hand(self.out, "sword", "right-hand", t), self.in_hand(source.parent, "sword", "right-hand", s))
            self.assertLess(np.linalg.norm(op-sp, axis=1).max(), .002)
            angle = Rotation.from_matrix(np.einsum("nji,njk->nik", orot, srot)).magnitude()
            self.assertLess(np.degrees(angle).max(), 1.)
            self.assertNotIn("warnings", report)
        # A loop changes the body to close it. The sword keeps its place in the hand.
        report = self.compose([dict(source=name)], loopMode="travel")
        t = np.arange(28, 78)
        (op, orot), (sp, srot) = self.in_hand(self.out, "sword", "right-hand", t), self.in_hand(source.parent, "sword", "right-hand", t)
        self.assertLess(np.linalg.norm(op-sp, axis=1).max(), .002)
        self.assertLess(np.degrees(Rotation.from_matrix(np.einsum("nji,njk->nik", orot, srot)).magnitude()).max(), 1.)

    def test_a_sword_that_two_clips_hold_with_another_roll_does_not_flip_at_the_seam(self):
        name = self.keyed()
        folder = (self.root / name).parent
        other = self.root / "jobs" / f"{7:032x}"
        shutil.copytree(folder, other)
        saved = engine.read(folder / "objects.json")
        source = Rotation.from_quat(saved["objects"][0]["quaternions"])
        clips = [dict(source=name, endFrame=60), dict(source=f"jobs/{other.name}/motion.npz", startFrame=40)]
        steady = placed = None
        for axis, degrees in (([0, 1, 0], 0), ([0, 1, 0], 51), ([0, 1, 0], -120), ([1, 0, 0], 40)):
            saved["objects"][0]["quaternions"] = (source*Rotation.from_rotvec(np.radians(degrees)*np.array(axis, float))).as_quat().tolist()
            plugin.save(other / "objects.json", saved)
            report = self.compose(clips, blendFrames=8)
            seam = report["seams"][0]["startFrame"]+4
            turned = Rotation.from_matrix(self.in_hand(self.out, "sword", "right-hand", slice(seam-3, seam+30))[1])
            steps = np.degrees((turned[:-1].inv()*turned[1:]).magnitude())
            said = " ".join(report.get("warnings", ()))
            if axis == [1, 0, 0]:
                self.assertRegex(said, r"sword turns by 4\d degrees in the right-hand at frame")
                continue
            self.assertNotIn("sword turns by", said)
            steady = steps.max() if steady is None else steady
            self.assertLess(steps.max(), steady+8)
            # Let go, it lies as the second clip has it.
            end = Rotation.from_quat(engine.read(self.out / "objects.json")["objects"][0]["quaternions"][-1])
            want = Rotation.from_quat(saved["objects"][0]["quaternions"][-1])
            moved = want*end.inv()
            placed = moved if placed is None else placed
            self.assertLess(np.degrees((placed.inv()*moved).magnitude()), .5)
            # A second after the seam it lies in the hand as the second clip has it, so that the other hand finds its grip.
            at = slice(report["seams"][0]["startFrame"]+36, report["seams"][0]["startFrame"]+37)
            there = Rotation.from_matrix(self.in_hand(self.out, "sword", "right-hand", at)[1])
            own = Rotation.from_matrix(self.in_hand(other, "sword", "right-hand", slice(76, 77))[1])
            self.assertLess(np.degrees((there.inv()*own).magnitude()).max(), 1.)

    def test_an_edit_of_a_base_keeps_what_the_hands_hold(self):
        name = self.keyed()
        source = self.root / "jobs" / name.split("/")[1]
        job = self.root / "jobs" / f"{77:032x}"

        def edit(**args):
            if job.exists():
                shutil.rmtree(job)
            job.mkdir()
            args = plugin.typed_arguments(dict(base=dict(source=name), poses=[dict(frame=50, head=dict(pitchDegrees=25))], **args),
                                          plugin.TOOLS["motion_keyframe"]["inputSchema"])
            motion_keys.validate(args)
            self.report = motion_keys.keyframe(job, args, lambda stage: None)
            plugin.save(job / "request.json", dict(name="motion_keyframe", args=args))
            with np.load(job / "motion.npz", allow_pickle=False) as data:      # as the receipt does it: a hint about the source is no fault of the take
                motion_keys.verify(dict(data), args, self.report, new=True)
            return " ".join(self.report["keys"]["warnings"])

        said = edit()
        self.assertEqual({row["name"] for row in self.report["objects"]}, {"sword", "crate"})     # The receipt names its file for it.
        with patch.object(engine, "HOME", self.root):
            self.assertIsNotNone(engine.review_scene(f"jobs/{job.name}/motion.npz", 100))
        self.assertNotIn("left out", said)
        t = np.arange(28, 78)
        (op, orot), (sp, srot) = self.in_hand(job, "sword", "right-hand", t), self.in_hand(source, "sword", "right-hand", t)
        self.assertLess(np.linalg.norm(op-sp, axis=1).max(), .002)
        self.assertLess(np.degrees(Rotation.from_matrix(np.einsum("nji,njk->nik", orot, srot)).magnitude()).max(), 1.)
        hold = [dict(joint="right-hand", startFrame=30, endFrame=70, snap=True)]
        said = edit(objects=[dict(name="sword", points=[0, 1, 0], held=hold)])
        self.assertRegex(said, "base already holds 'sword'")
        self.assertRegex(said, "also has 'crate', which this job leaves out")

    def test_a_join_that_snaps_a_joint_is_told(self):
        name = self.keyed()
        # The arms are up in one clip and down in the other. A long blend turns them, a short one snaps them.
        clips = [dict(source=name, endFrame=70), dict(source=name, endFrame=24)]
        told = lambda n: " ".join(self.compose(clips, blendFrames=n).get("warnings", ()))  # noqa: E731
        self.assertRegex(told(3), r"At the join at frame 67 \w+ turns \d+ degrees in one frame, at frame \d+\. That shows as a jump")
        self.assertNotIn("shows as a jump", told(16))
        self.assertEqual(compose.jerks(np.tile(np.eye(3), (1, 77, 1, 1)), [], SK), [])

    def test_a_lantern_that_hangs_does_not_count_as_turned_when_the_wrist_turns(self):
        turned = lambda *degrees: Rotation.from_euler("xyz", degrees, degrees=True).as_matrix()  # noqa: E731
        wrist = np.stack([turned(0, 0, 0), turned(40, 0, 0), turned(40, 0, 0)])
        lantern = dict(name="lantern", points=[0, 1, 0], held=[dict(joint="right-hand", startFrame=0, endFrame=3, hangs=True)])
        for held, told in ((lantern["held"], 0), ([dict(joint="right-hand", startFrame=0, endFrame=3)], 1)):
            rows, notes, thing = {}, [], dict(lantern, held=held)
            who = np.array(["right-hand"]*3, dtype=object)
            here = lambda joint: (wrist, np.zeros((3, 3)))  # noqa: E731
            upright = np.stack([np.eye(3)]*3)
            compose_objects.put_down(rows, "lantern", 0, upright[:1], np.zeros((1, 3)), who[:1], thing, np.zeros(3), 0, notes, here)
            compose_objects.put_down(rows, "lantern", 1, upright[:2], np.zeros((2, 3)), who[:2], thing, np.zeros(3), 1, notes, here)
            self.assertEqual((len(rows), len(notes)), (1, told))
        self.assertTrue(compose_objects.written(dict(rows["lantern"], hanging={"right-hand"}), 3)["held"][0]["hangs"])

    def test_a_door_that_stands_otherwise_in_the_next_take_is_told(self):
        shut, none = np.tile(np.eye(3), (4, 1, 1)), np.zeros((4, 3))
        free, thing, here = np.full(4, ""), dict(name="door", points=[[0, 0, 0], [1, 0, 0]]), np.zeros((4, 3))
        for degrees, count in ((0, 0), (3, 0), (40, 1)):
            with self.subTest(degrees):
                rows, notes = {}, []
                open_ = np.tile(Rotation.from_euler("y", degrees, degrees=True).as_matrix(), (4, 1, 1))
                compose_objects.put_down(rows, "door", 0, open_, none, free, thing, np.zeros(3), 0, notes, here)
                compose_objects.put_down(rows, "door", 1, shut, none, free, thing, np.zeros(3), 4, notes, here)
                self.assertEqual((list(rows), len(rows["door"]["p"]), len(notes)), (["door"], 8, count), notes)
                self.assertTrue(not count or "door jumps by 40 degrees at frame 4, where clip 2 takes over" in notes[0], notes)

    def test_things_in_the_world_stay_while_the_body_does_and_a_warning_says_when_not(self):
        name = self.keyed()
        report = self.compose([dict(source=name, startFrame=20, endFrame=100)])
        saved = engine.read(self.out / "objects.json")
        crate = next(o for o in saved["objects"] if o["name"] == "crate")
        np.testing.assert_allclose(crate["positions"], [[1, 0, 1]]*80, atol=1e-6)
        self.assertNotIn("warnings", report)
        moving = self.keyed(travel=True)
        report = self.compose([dict(source=moving)], loopMode="inPlace")
        self.assertEqual(len([w for w in report["warnings"] if "to and fro" not in w]), 1)
        self.assertRegex(report["warnings"][0], "crate stands in the world .* place it again with scene")
        self.assertEqual(saved["objects"][0]["name"], "sword")
        self.assertEqual([o["name"] for o in engine.read(self.out / "objects.json")["objects"]], ["sword", "crate"])

    def test_clips_with_their_own_things_and_a_foreign_clip(self):
        name = self.keyed()
        plain = self.clip(77, 30)
        report = self.compose([dict(source=name, endFrame=60), dict(source=name, startFrame=40), plain], blendFrames=8)
        saved = engine.read(self.out / "objects.json")
        names = [o["name"] for o in saved["objects"]]
        # The hand has the sword on both sides of the seam and the crate did not move, so there is one of each.
        self.assertEqual(names, ["sword", "crate"])
        sword, crate = saved["objects"]
        second = report["seams"][0]["startFrame"]+report["seams"][0]["frames"]//2
        own = report["seams"][1]["startFrame"]+report["seams"][1]["frames"]//2
        self.assertEqual((sword["ownFrames"], crate["ownFrames"]), ([0, own], [0, own]))
        self.assertEqual([h["joint"] for h in sword["held"]], ["chest", "right-hand"])
        self.assertEqual(len([w for w in report["warnings"] if "belong to a part of the motion" in w]), 1)
        # In the second clip it is held where the source holds it.
        inside = np.arange(second+4, second+30)
        (op, _), (sp, _) = (self.in_hand(self.out, "sword", "right-hand", inside),
                            self.in_hand((self.root / name).parent, "sword", "right-hand", inside-report["seams"][0]["startFrame"]+40))
        self.assertLess(np.linalg.norm(op-sp, axis=1).max(), .002)
        # In the hand at the end of one clip and on the back at the start of the next: that is another sword.
        report = self.compose([dict(source=name, endFrame=60), dict(source=name)], blendFrames=8)
        rows = {row["name"]: row for row in engine.read(self.out / "objects.json")["objects"]}
        # The second clip is turned to the heading of the first one, and its crate with it.
        self.assertEqual(list(rows), ["sword", "crate", "sword-2", "crate-2"])
        self.assertEqual(rows["sword-2"]["ownFrames"][0], rows["sword"]["ownFrames"][1])
        self.assertEqual([r["clip"] for r in report["objects"]], [1, 1, 2, 2])
        # Another body in front of the clip changes its frames and not its things.
        report = self.compose([self.clip(22, 30), dict(source=name)])
        self.assertEqual([r["frames"] for r in report["objects"]][:1], [[report["seams"][0]["startFrame"]+report["seams"][0]["frames"]//2, report["frames"]]])

    def test_a_composed_job_hands_its_things_on(self):
        name = self.keyed()
        self.compose([dict(source=name, speed=1.25)])
        once = self.out
        held = engine.read(once / "objects.json")["objects"][0]["held"]
        for options in (dict(), dict(loopMode="inPlace")):
            self.compose([dict(source=f"jobs/{once.name}/motion.npz")], **options)
            saved = engine.read(self.out / "objects.json")
            self.assertEqual(saved["objects"][0]["held"], held)                  # No hold gets shorter on the way.
            t = np.arange(held[1]["startFrame"], held[1]["endFrame"])
            (op, _), (sp, _) = self.in_hand(self.out, "sword", "right-hand", t), self.in_hand(once, "sword", "right-hand", t)
            self.assertLess(np.linalg.norm(op-sp, axis=1).max(), .002)

    def test_a_damaged_file_costs_the_things_and_not_the_motion(self):
        name = self.keyed()
        file = (self.root / name).with_name("objects.json")
        for text in (file.read_text("utf8")[:400], json.dumps(dict(objects=[dict(name="sword", positions=[[0, 0, 0]])]))):
            file.write_text(text, "utf8")
            report = self.compose([dict(source=name)])
            self.assertRegex(report["warnings"][0], "things of clip 1 were left out because .*objects.json is damaged")
            self.assertTrue((self.out / "motion.npz").is_file())
            self.assertNotIn("objects", report)

    def test_the_review_can_draw_the_things_of_a_composed_job(self):
        name = self.keyed()
        report = self.compose([dict(source=name, speed=2)])
        scene = engine.review_scene(f"jobs/{self.out.name}/motion.npz", report["frames"])
        self.assertEqual((scene["points"].shape, scene["corners"].shape, scene["carried"].shape),
                         ((2, report["frames"], 3), (1, report["frames"], 8, 3), (1, report["frames"], 3)))
        saved = engine.read(self.out / "objects.json")
        np.testing.assert_allclose(scene["points"][0], saved["objects"][0]["positions"], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
