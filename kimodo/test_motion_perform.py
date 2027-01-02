"""A finished take gets a style, a life or the beat of a music and keeps what it stands on and holds."""
import json
import unittest

import numpy as np
from scipy.io import wavfile

import engine
import motion_hyperlink as link
import motion_listen as listen
import motion_perform as perform
import plugin
import test_motion_keys
from motion_quality import pose_tracks
from test_motion_alive import stand
from test_motion_timeline import pose

SK, NAMES = test_motion_keys.SK, list(test_motion_keys.NAMES)
FEET = list(perform.FEET.values())


def beat(bpm, seconds, first=.4):
    """A drum on every beat, a tick between them."""
    rate = listen.RATE
    out, t = np.zeros(int(rate*seconds)), np.arange(int(.2*rate))/rate
    drum, tick = np.sin(2*np.pi*(55+80*np.exp(-t*30))*t)*np.exp(-t*16), np.sin(2*np.pi*6000*t)*np.exp(-t*90)
    at, k = first, 0
    while at < seconds-.25:
        i, j = int(at*rate), int((at+30/bpm)*rate)
        out[i:i+len(drum)] += drum*(1. if k % 4 == 0 else .7)
        out[j:j+len(tick)] += .2*tick[:max(0, len(out)-j)]
        at, k = at+60/bpm, k+1
    return out


class TakeTests(test_motion_keys.KeyTests):
    def take(self, poses, **more):
        """A finished job with its receipt: only that says which hand is on what."""
        self.count += 1
        job = self.home / "jobs" / f"{self.count:032x}"
        job.mkdir()
        args = plugin.typed_arguments(dict(poses=poses, **more), plugin.TOOLS["motion_keyframe"]["inputSchema"])
        plugin.save(job / "request.json", dict(name="motion_keyframe", args=args, expectedSources={}))
        engine.work(job)
        status = plugin.call("kimodo_status", dict(id=job.name))
        self.assertEqual(status["state"], "done", status.get("error"))
        data = engine.arrays(job / "motion.npz")
        return f"jobs/{job.name}/motion.npz", data, pose_tracks(data["local_rot_mats"].astype(float), data["root_positions"].astype(float), SK, 30)

    def play(self, name, **args):
        perform.validate(args)
        self.count += 1
        job = self.home / "jobs" / f"{self.count:032x}"
        job.mkdir()
        result = perform.perform(job, dict(args, source=name), lambda stage: None)
        # A receipt with loop makes every file of the take a closed cycle. Only motion_loop closes one.
        self.assertNotIn("loop", result)
        data = engine.arrays(job / "motion.npz")
        return result, data, pose_tracks(data["local_rot_mats"].astype(float), data["root_positions"].astype(float), SK, 30), job

    def test_a_style_bends_the_body_around_its_contacts(self):
        wall = dict(position=[-.35, 1.25, .42], palm="forward")
        poses = [stand(0), stand(30, rightHand=wall), stand(80, rightHand=wall), stand(110)]
        name, _, before = self.take(poses, contacts=[dict(joint="right-hand", startFrame=30, endFrame=81)])
        for style in ("tired", "proud", "heavy", "nervous", "exaggerated"):
            with self.subTest(style=style):
                result, _, after, _ = self.play(name, style={style: 1.}, alive=.6)
                a, b = after["posed_joints"], before["posed_joints"]
                self.assertLess(np.abs(a[:, FEET]-b[:, FEET]).max(), .004)
                self.assertLess(np.abs(a[30:81, 42]-b[30:81, 42]).max(), .006)
                self.assertLess(max(result["kept"].values()), .006)
                turned = lambda t, j: t["global_rot_mats"][:, j]  # noqa: E731
                self.assertLess(np.abs(turned(after, FEET[0])-turned(before, FEET[0])).max(), .01)
                self.assertGreater(np.linalg.norm(a[30:81, 6]-b[30:81, 6], axis=1).max(), .01)
        self.assertNotIn("warnings", result)

    def test_a_walk_keeps_its_steps(self):
        walk = [dict(pose(frame=0), move="walk"), pose(frame=75, pelvis=dict(position=[0, .98, 1.9], yawDegrees=0))]
        name, _, before = self.take(walk)
        _, _, after, _ = self.play(name, style=dict(tired=1.))
        self.assertLess(np.abs(after["posed_joints"][:, FEET]-before["posed_joints"][:, FEET]).max(), .006)
        lean = lambda t: np.degrees(np.arctan2(t["global_rot_mats"][:, 3, 2, 1], t["global_rot_mats"][:, 3, 1, 1])).mean()  # noqa: E731
        self.assertGreater(lean(after), lean(before)+10.)

    def test_a_head_that_nobody_moved_looks_around(self):
        yaw = lambda t: np.degrees(np.arctan2(t["global_rot_mats"][:, 6, 0, 2], t["global_rot_mats"][:, 6, 2, 2]))  # noqa: E731
        still, _, _ = self.take([stand(0), stand(150)], layers={})
        self.assertGreater(np.ptp(yaw(self.play(still, alive=.6)[2])), 8.)
        # What somebody did with the head stays as it was, but for a breath.
        acted, _, before = self.take([stand(0), stand(40, head=dict(yawDegrees=30)), stand(110, head=dict(yawDegrees=30)), stand(150)], layers={})
        self.assertLess(np.abs(yaw(self.play(acted, alive=.6)[2])-yaw(before))[45:105].max(), 5.)

    def test_the_floor_of_the_source_is_the_floor(self):
        high = lambda f: stand(f, pelvis=dict(position=[0, 3, 0]), leftFoot=dict(position=[.12, 2, .04], yawDegrees=8), rightFoot=dict(position=[-.12, 2, -.03], yawDegrees=-9))  # noqa: E731
        name, data, before = self.take([high(0), high(60)], groundMetres=2., layers={})
        result, after, moved, _ = self.play(name, style=dict(tired=1.))
        _, _, written, _ = self.play(name, style=dict(tired=1.), groundMetres=2.)
        np.testing.assert_allclose(moved["posed_joints"], written["posed_joints"], atol=1e-6)
        self.assertGreater(np.linalg.norm(moved["posed_joints"][30, 6]-before["posed_joints"][30, 6]), .1)
        self.assertGreater(after["foot_contacts"].sum(), .9*data["foot_contacts"].sum())
        self.assertNotIn("warnings", result)
        # A wrong floor is told, not swallowed.
        self.assertIn("one leap", " ".join(self.play(name, style=dict(tired=1.), groundMetres=0.)[0]["warnings"]))

    def test_what_lies_outside_the_take_is_told(self):
        name, _, _ = self.take([stand(0), stand(60)], layers={})
        result, *_ = self.play(name, accents=[dict(frame=30), dict(frame=90)], keep=[dict(joint="left-hand", startFrame=70, endFrame=80)])
        self.assertIn("accents at 90, keep at 70", " ".join(result["warnings"]))
        self.assertIn("tempo moved nothing", " ".join(self.play(name, tempo=dict(bpm=120), alive=.3)[0]["warnings"]))

    def test_who_sits_stays_seated(self):
        name, _, before = self.take([dict(frame=f, pose=dict(preset="seated"), support=["pelvis@chair"]) for f in (0, 60)])
        _, _, after, _ = self.play(name, style=dict(tired=1.), alive=1.)
        self.assertLess(np.abs(after["root_positions"]-before["root_positions"]).max(), 1e-3)

    def test_loose_parts_and_face_leave_the_motion_alone(self):
        name, data, _ = self.take([stand(0), stand(40)])
        result, after, _, job = self.play(name, chains=[dict(name="hair", kind="hair")], face=True)
        rest = [j for j in range(77) if j not in (8, 9, 10)]
        np.testing.assert_allclose(after["local_rot_mats"][:, rest], data["local_rot_mats"][:, rest], atol=1e-5)
        self.assertTrue((job / "chains.json").is_file() and (job / "face.json").is_file())
        self.assertTrue({"motion.npz", "edit.json", "chains.json", "face.json"} <= set(link.outputs("motion_perform", {}, result)))
        self.assertEqual(result["kept"], {})

    def test_hits_move_onto_the_beat(self):
        arm = lambda x, y: dict(position=[x, y, .3], space="chest")  # noqa: E731
        times = (0, 18, 41, 58, 84, 100, 125)
        poses = [stand(0, rightHand=arm(-.2, -.2))]+[stand(f, rightHand=arm(-.5, .4) if k % 2 == 0 else arm(-.15, -.25), accent=1) for k, f in enumerate(times[1:-1])]+[stand(times[-1])]
        name, _, tracks = self.take(poses)
        found = [row["frame"] for row in perform.hits(tracks["posed_joints"], NAMES)]
        for f in times[1:-1]:
            self.assertLessEqual(min(abs(f-g) for g in found), 2, (f, found))
        result, data, after, _ = self.play(name, tempo=dict(bpm=87.), accents=[dict(frame=f, strength=1.) for f in times[1:-1]])
        step = 60/87*30
        for row in result["accents"]:
            self.assertAlmostEqual((row["frame"]/step) % 1 if (row["frame"]/step) % 1 < .5 else (row["frame"]/step) % 1-1, 0., delta=.03)
            self.assertLessEqual(row["stopsAfterFrames"], 2)
        # The feet go through the same change of time, so they stand as they stood.
        self.assertLess(np.abs(after["posed_joints"][:, FEET]-tracks["posed_joints"][:1, FEET]).max(), .004)
        with self.assertRaisesRegex(ValueError, "times as fast"):
            self.play(name, tempo=dict(bpm=87.), accents=[dict(frame=18, beat=4)])

    def test_a_request_says_what_to_change(self):
        for args, message in (({}, "Say what to change"), (dict(accents=[dict(frame=9), dict(frame=11)]), "at least 4 frames"), (dict(accents=[dict(frame=9, beat=2)]), "need tempo"),
                              (dict(alive=1, keep=[dict(joint="left-hand", startFrame=9, endFrame=9)]), "ends before it starts")):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                perform.validate(args)


class ListenTests(unittest.TestCase):
    def test_beats_are_found_to_the_millisecond(self):
        for bpm in (76., 104., 128.):
            with self.subTest(bpm=bpm):
                heard = listen.hear(beat(bpm, 12.))
                self.assertAlmostEqual(heard["bpm"], bpm, delta=.3)
                self.assertGreater(heard["confidence"], .5)
                true = .4+np.arange(40)*60/bpm
                self.assertLess(max(np.abs(true-b).min() for b in heard["beats"]), .015)
                self.assertGreater(len(heard["beats"]), .8*(12-.65)*bpm/60)

    def test_the_beat_is_on_the_kick_and_not_on_the_hat_between(self):
        """A quiet hat on the off-beat fills more of the spectrum than the kick and used to take the beat, with a confidence of 1."""
        rate, rng = listen.RATE, np.random.default_rng(3)
        t, tick = np.arange(int(.16*rate))/rate, np.arange(int(.04*rate))/rate
        kick = np.sin(2*np.pi*(50+90*np.exp(-t*30))*t)*np.exp(-t*22)
        for bpm, hat, given in ((100., .12, None), (100., .12, 100.), (100., .4, None), (84., .12, None), (128., .4, 128.), (128., .03, None)):
            with self.subTest(bpm=bpm, hat=hat, given=given):
                sound = np.zeros(int(13*rate))
                for k in range(int(12*bpm/60)):
                    i, j = int((.3+k*60/bpm)*rate), int((.3+(k+.5)*60/bpm)*rate)
                    sound[i:i+len(kick)] += (.8 if k % 4 == 0 else .5)*kick[:max(0, len(sound)-i)]
                    if j+len(tick) < len(sound):
                        sound[j:j+len(tick)] += hat*rng.uniform(-1, 1, len(tick))*np.exp(-tick*90)
                heard = listen.hear(sound, bpm=given)
                self.assertAlmostEqual(heard["bpm"], bpm, delta=.3)
                true = .3+np.arange(60)*60/bpm
                self.assertLess(max(np.abs(true-b).min() for b in heard["beats"]), .02)
                other = heard.get("otherPhase")
                if hat > .1:
                    # What happens between the beats is told, as the first beat that tempo would need for it.
                    self.assertLess(np.abs(true+30/bpm-other["firstBeatSeconds"]).min() if other["firstBeatSeconds"] > .3 else abs(.3-30/bpm-other["firstBeatSeconds"]), .02)
                self.assertTrue((heard["confidence"] < .9) == (hat > .3), heard["confidence"])
                strongest = sorted(heard["accents"], key=lambda row: -row["strength"])[:3]
                self.assertLess(max(np.abs(true-row["seconds"]).min() for row in strongest), .03)

    def test_noise_has_no_beat_and_words_have_stress(self):
        self.assertLess(listen.hear(np.random.default_rng(1).normal(0, .1, listen.RATE*6))["confidence"], .3)
        t = np.arange(int(1.8*listen.RATE))/listen.RATE
        loud = .1+.7*((t > .7) & (t < 1.))
        voice = np.sin(2*np.pi*np.cumsum(120+60*((t > .7) & (t < 1.)))/listen.RATE)*loud*(t % .6 < .45)
        words = [dict(text=w, startMs=a, endMs=a+420) for w, a in (("one", 0), ("two", 600), ("three", 1200))]
        rows = listen.hear(voice, words=words)["words"]
        self.assertEqual(max(rows, key=lambda row: row["stress"])["text"], "two")
        self.assertTrue(660 <= rows[1]["stressMs"] <= 800, rows)

    def test_a_sound_that_cannot_be_used_says_why(self):
        import struct
        import tempfile
        import tracemalloc
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.wav"
            wavfile.write(path, 8000, np.zeros(8000, np.uint8))
            listen.load(path)
            wavfile.write(path, 8000, np.zeros(8000*700, np.uint8))
            tracemalloc.start()
            with self.assertRaisesRegex(ValueError, "longer than 10 minutes"):
                listen.load(path)
            self.assertLess(tracemalloc.get_traced_memory()[1], 8e6)            # It is not turned into numbers first.
            tracemalloc.stop()
            loud = np.zeros(16000, np.float32)
            loud[5], loud[9] = np.inf, np.nan
            wavfile.write(path, 16000, loud)
            self.assertTrue(np.isfinite(listen.load(path)).all())
            for body in (b"RIFF"+struct.pack("<I", 4)+b"WAVE", b"RIFF"+struct.pack("<I", 44)+b"WAVEfmt "+struct.pack("<IHHIIHH", 16, 1, 0, 8000, 0, 0, 16)+b"data"+struct.pack("<I", 8)+bytes(8)):
                path.write_bytes(body)
                with self.assertRaisesRegex(ValueError, "not a WAV that can be read|some sound"):
                    listen.load(path)

    def test_the_job_reads_a_wav_of_the_studio(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp).resolve()
            (home / "inbox").mkdir()
            (home / "jobs/a").mkdir(parents=True)
            wavfile.write(home / "inbox/drums.wav", 44100, (np.repeat(beat(120., 6.), 2)*20000).astype(np.int16))
            (home / "inbox/no.wav").write_bytes(b"RIFF nothing")
            with patch.object(plugin, "HOME", home), patch.object(engine, "HOME", home):
                result = listen.listen(home / "jobs/a", dict(source="inbox/drums.wav"), lambda stage: None)
                self.assertAlmostEqual(result["bpm"], 120., delta=.3)
                self.assertEqual(json.loads((home / "jobs/a/listen.json").read_text("utf8"))["source"], "inbox/drums.wav")
                with self.assertRaisesRegex(ValueError, "not a WAV"):
                    listen.listen(home / "jobs/a", dict(source="inbox/no.wav"), lambda stage: None)
        self.assertEqual(link.kind("listen.json", {}), ("sound.report", "metadata"))


if __name__ == "__main__":
    unittest.main()
