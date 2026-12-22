"""Words get gestures, glances, blinks and a mouth. What the author keys himself stays."""
import json
import unittest
from pathlib import Path

import numpy as np
from jsonschema import validate
from scipy.spatial.transform import Rotation

import motion_chains
import motion_face as face
import motion_hyperlink as link
import motion_keys
import motion_perform
import motion_speech as speech
import motion_timeline as timeline
import plugin
import test_motion_keys
from test_motion_timeline import pose


def said(text, start=0, word=280, pause=520):
    """Words of a sentence with even times and a pause after every sign."""
    rows, at = [], start
    for part in text.split():
        long = word if len(part) > 3 else word*.6
        rows.append(dict(text=part, startMs=at, endMs=at+long))
        at += long+(pause if part[-1] in ",.:?!" else 0)
    return rows


LIST = "Today I will show you three things: speed, weight, and timing."


class PlanTests(unittest.TestCase):
    def test_phrases_stress_and_counts(self):
        words = said(LIST)
        self.assertEqual([len(ids) for ids, _ in speech.phrases(words)], [7, 1, 1, 2])
        weight = speech.stresses(words)
        self.assertGreater(weight[5], weight[4])                                # three, you
        self.assertGreater(weight[-1], weight[-2])                              # timing, and
        self.assertEqual({words[i]["text"]: n for i, n in speech.counted(words).items()}, {"three": 3, "speed,": 1, "weight,": 2, "timing.": 3})
        self.assertEqual({words[i]["text"]: n for words in [said("First we look. Second we act.")] for i, n in speech.counted(words).items()}, {"First": 1, "Second": 2})
        self.assertEqual(speech.stresses([dict(text="the", startMs=0, endMs=9, stress=.9)]), [.9])

    def test_meaning_in_two_languages(self):
        for text, kind in (("Welcome", "open"), ("you", "offer"), ("huge!", "wide"), ("never", "away"), ("\u6b22\u8fce", "open"), ("\u5168\u90e8", "wide"), ("\u5feb", "swipe"), ("table", "beat")):
            self.assertEqual(speech.meaning(dict(text=text), "."), kind, text)
        self.assertEqual(speech.meaning(dict(text="table"), "?"), "ask")

    def test_strokes_land_on_words_with_room_between(self):
        words = said(LIST+" Are you ready?")
        rows = speech.chosen(dict(words=words), .8)
        self.assertGreaterEqual(min(b[1]-a[1] for a, b in zip(rows, rows[1:])), speech.CLOSEST-4)
        for i, frame, *_ in rows:
            self.assertAlmostEqual(frame/30, timeline.stressed_ms(words[i])/1000, delta=.018)
        self.assertGreater(len(speech.chosen(dict(words=words), 1.)), len(speech.chosen(dict(words=words), .2)))

    def test_own_keys_win(self):
        args = dict(poses=[pose(frame=0), pose(frame=45, rightHand=dict(position=[-.3, 1.2, .3]))], speech=dict(words=said(LIST), gestures=1.), frames=150)
        self.assertIs(speech.perform(dict(args, speech=dict(words=args["speech"]["words"]))).get("frames"), 150)
        rows = speech.perform(args)["poses"]
        self.assertEqual(rows[0], dict(rows[0], **args["poses"][0]))
        mine = next(p for p in rows if p["frame"] == 45)
        self.assertEqual(mine["rightHand"], args["poses"][1]["rightHand"])
        self.assertFalse([p["frame"] for p in rows if "auto" in p and "rightHand" in p and abs(p["frame"]-45) <= speech.NEAR])
        self.assertTrue(all(b["frame"] > a["frame"] for a, b in zip(rows, rows[1:])))
        self.assertTrue(all(p["support"] for p in rows))

    def test_a_clip_is_as_long_as_the_speech(self):
        words = said(LIST)
        self.assertGreaterEqual(speech.perform(dict(poses=[pose(frame=0)], speech=dict(words=words, gestures=.6)))["frames"], words[-1]["endMs"]/1000*30+20)


class VoiceTests(test_motion_keys.KeyTests):
    def test_a_timings_file_brings_words_signs_and_mouth(self):
        line = lambda n, who, text, words: dict(line=n, speaker=who, text=text, startMs=words[0][1], endMs=words[-1][2], words=[dict(index=i, text=w, startMs=a, endMs=b) for i, (w, a, b) in enumerate(words)])  # noqa: E731
        (self.home / "inbox/a").mkdir()
        (self.home / "inbox/a/timings.json").write_text(json.dumps(dict(schema="ruyi.voice.timings.v1", lines=[
            line(1, "A", "\u4f60\u597d\uff0c\u51c6\u5907\u597d\u4e86\u5417\uff1f", [("\u4f60\u597d", 100, 500), ("\u51c6\u5907", 800, 1200), ("\u597d\u4e86", 1200, 1500), ("\u5417", 1500, 1700)]),
            line(2, "B", "Yes, I am.", [("Yes", 2300, 2600), ("I", 2800, 2900), ("am", 2900, 3200)])])), "utf8")
        (self.home / "inbox/a/mouth.json").write_text(json.dumps(dict(schema="ruyi.voice.mouth.v1", keys=[[0, 100, "rest", 0], [100, 300, "open", .8], [2300, 2500, "mid", .7]])), "utf8")
        args = speech.read(dict(speech=dict(source="inbox/a/timings.json", speaker="A", gestures=.5)))
        self.assertEqual([w["text"][-1] for w in args["speech"]["words"]], ["\uff0c", "\u5907", "\u4e86", "\uff1f"])
        self.assertEqual(speech.phrases(args["speech"]["words"])[-1][1], "?")
        self.assertEqual(args["speech"]["mouth"]["keys"], [[100, 300, "open", .8]])
        self.assertNotIn("source", args["speech"])
        # The words are in the request from here on, so a pin of the file is checked and used up now.
        from motion_hyperlink import sha256
        pins = {name: sha256(self.home / name) for name in ("inbox/a/timings.json", "inbox/a/mouth.json")}
        asked = dict(speech=dict(source="inbox/a/timings.json", speaker="A"), expectedSources=dict(pins, **{"inbox/b.npz": "f"*64}))
        self.assertEqual(speech.read(asked)["expectedSources"], {"inbox/b.npz": "f"*64})
        for name in pins:
            with self.subTest(name), self.assertRaisesRegex(ValueError, "Source version changed: "+name):
                speech.read(dict(asked, expectedSources=dict(pins, **{name: "0"*64})))
        # While the other one speaks, A looks there and nods at the end.
        self.assertEqual(args["speech"]["heard"], [dict(startMs=2300, endMs=3200)])
        rows = speech.perform(dict(poses=[pose(frame=0)], speech=dict(args["speech"], listeners=[[0, 1.5, 2]])))["poses"]
        nod = min((p for p in rows if "lookAt" in p.get("head", {})), key=lambda p: p["head"]["lookAt"][1])
        self.assertAlmostEqual(nod["frame"], 100, delta=2)
        self.assertEqual(speech.signed([dict(text="Yes"), dict(text="I"), dict(text="am")], "Yes, I am.")[0]["text"], "Yes,")
        for more, message in ((dict(source="inbox/a/timings.json", speaker="C"), "Speakers: A, B"), (dict(source="inbox/a/mouth.json"), "not a timings.json"), (dict(source="inbox/a/timings.json", words=[]), "not both")):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                speech.read(dict(speech=more))
        with self.assertRaisesRegex(ValueError, "speech needs words"):
            timeline.check(dict(speech={}))


class FaceTests(unittest.TestCase):
    def test_lips_close_and_vowels_open(self):
        words = [dict(text="mama", startMs=500, endMs=1300, stress=1.)]
        mouth = face.mouth(dict(words=words), 60)
        jaw = mouth["jawOpen"]
        self.assertLess(jaw[:13].max(), 1e-6)
        self.assertGreater(jaw.max(), .4)
        shut = mouth["mouthPressLeft"]
        self.assertEqual(int((np.diff((shut > .2).astype(int), prepend=0) > 0).sum()), 2)
        self.assertLess(jaw[shut.argmax()], .12)
        # The track of the voice tool wins over the spelling.
        track = dict(keys=[[0, 300, "rest", 0], [300, 700, "open", 1.], [700, 760, "closed", 1.]])
        self.assertGreater(face.mouth(dict(words=words, mouth=track), 60)["jawOpen"][15], .5)
        with self.assertRaisesRegex(ValueError, "keys\\[0\\]"):
            face.validate(dict(speech=dict(words=words, mouth=dict(keys=[[0, 9, "smile", 1.]]))))

    def test_eyes_are_there_before_the_head(self):
        yaw = np.interp(np.arange(90), [30, 42], [0, 40])
        head = test_motion_keys.Rotation.from_euler("y", yaw[:, None], degrees=True).as_matrix()
        eyes, jumps = face.looks(head, np.zeros((90, 3)), [])
        self.assertTrue(any(abs(a-28) <= 4 and size > 30 for a, size in jumps), jumps)
        self.assertGreater(eyes[31:36, 0].mean(), 18.)
        self.assertLess(np.abs(eyes[55:, 0]).max(), 6.)
        self.assertLessEqual(np.abs(eyes).max(), face.SIDE+4.)

    def test_blinks_come_at_uneven_times(self):
        shut = face.blinks(900, [(200, 40.)])
        starts = np.flatnonzero(np.diff((shut > .8).astype(int), prepend=0) > 0)
        self.assertTrue(5 <= len(starts) <= 14, starts)
        self.assertTrue(any(abs(s-200) <= 2 for s in starts))
        self.assertGreater(np.std(np.diff(starts)), 8.)


class SpeechTests(test_motion_keys.KeyTests):
    def test_one_pose_and_a_sentence_make_a_speaker(self):
        words = said("Welcome everyone. "+LIST, start=300)
        args = motion_keys.prepared(dict(poses=[pose(frame=0)], speech=dict(words=words, gestures=.8), chains=[dict(name="hair", kind="hair")]))
        self.count += 1
        job = self.home / "jobs" / f"{self.count:032x}"
        job.mkdir()
        motion_keys.validate(args)
        result = motion_keys.keyframe(job, args, lambda stage: None)
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        hits = result["keys"]["accents"]
        self.assertGreaterEqual(len(hits), 5)
        # Strokes are at rest on their words, never after them.
        self.assertLessEqual(max(abs(row["framesBesideWord"]) for row in hits), 1.)
        self.assertLessEqual(max(row["stopsAfterFrames"] for row in hits), 2)
        data = np.load(job / "motion.npz")
        jaw = np.degrees(test_motion_keys.Rotation.from_matrix(data["local_rot_mats"][0, 8].T @ data["local_rot_mats"][:, 8]).magnitude())
        self.assertGreater(jaw.max(), 5.)
        saved = json.loads((job / "face.json").read_text("utf8"))
        self.assertEqual((saved["schema"], saved["frames"]), (face.SCHEMA_ID, len(jaw)))
        self.assertTrue({"jawOpen", "eyeBlinkLeft", "eyeLookOutRight", "mouthPressLeft"} <= saved["channels"].keys())
        self.assertTrue(result["face"]["speaks"])
        self.assertTrue({"face.json", "chains.json"} <= set(link.outputs("motion_keyframe", args, result)))
        self.assertTrue(motion_keys.verify(data, args, json.loads(json.dumps(result)))["passed"])


class OrdinaryTests(test_motion_keys.KeyTests):
    """Somebody who talks also walks, holds a cup, is a child, stands on a stage or was animated already."""
    WORDS = said("Welcome everybody, today we show three big things and it is very fast indeed, thank you", start=300)

    def keys(self, **args):
        args = motion_keys.prepared(plugin.typed_arguments(args, plugin.TOOLS["motion_keyframe"]["inputSchema"]))
        motion_keys.validate(args)
        self.count += 1
        job = self.home/"jobs"/f"{self.count:032x}"
        job.mkdir()
        result = motion_keys.keyframe(job, args, lambda stage: None)
        with np.load(job/"motion.npz") as data:
            return args, result["keys"], {key: data[key].astype(float) for key in ("posed_joints", "root_positions")}

    def test_talking_does_not_stop_the_feet(self):
        for move, way, frames in (("walk", 3., 100), ("run", 9., 90), ("walk", 6., 200)):
            with self.subTest(move=move, way=way):
                asked = dict(poses=[dict(frame=0, move=move, pelvis=dict(position=[0, 1, 0])), dict(frame=frames, pelvis=dict(position=[0, 1, way]))])
                _, plain, _ = self.keys(**asked)
                args, told, _ = self.keys(**asked, speech=dict(words=self.WORDS, gestures=.8))
                self.assertGreater(len(plain["steps"]), 4)
                strip = lambda rows: [{k: v for k, v in row.items() if k in ("foot", "side", "frame", "place", "land", "lift", "position")} for row in rows]  # noqa: E731
                self.assertEqual(strip(told["steps"]), strip(plain["steps"]))
                self.assertTrue(told["passed"], told["warnings"])
                # And the hands do speak on the way.
                self.assertGreater(sum("accent" in p for p in args["poses"] if p["frame"] < frames), 1)
                self.assertFalse(any("spine" in p or "pelvis" in p for p in args["poses"] if "auto" in p and 0 < p["frame"] < frames))
                self.assertFalse(any("lookAt" in text or "No steps" in text or "accents do not stop" in text for text in told["warnings"]), told["warnings"])
                self.assertTrue(all(row["part"] in ("head", "leftHand", "rightHand") for row in told["accents"]))

    def test_a_hand_that_holds_something_is_taken(self):
        mug = dict(name="mug", points=[0, .08, 0], held=[dict(joint="right-hand", startFrame=0, endFrame=130, snap=True)])
        grip = dict(position=[-.2, 1.05, .35], thumb=[0, 1, 0], fingers="grip")
        words = said("One, two, three things are big and welcome everybody to the whole world, thank you.", start=300)
        args, keys, _ = self.keys(poses=[pose(frame=0, rightHand=grip)], objects=[mug], speech=dict(words=words, gestures=.8), frames=150)
        own = [p for p in args["poses"] if "auto" in p and "rightHand" in p and p["frame"] < 130]
        self.assertEqual(own, [])
        self.assertTrue(any("leftHand" in p and "accent" in p for p in args["poses"]))
        self.assertTrue(keys["passed"], keys["warnings"])
        job = self.home/"jobs"/f"{self.count:032x}"
        row = json.loads((job/"objects.json").read_text("utf8"))["objects"][0]
        up = Rotation.from_quat(row["quaternions"]).as_matrix()[:130, :, 1]
        self.assertGreater(up[:, 1].min(), np.cos(np.radians(25)))

    def test_hands_with_work_leave_the_words_to_the_other_one_or_to_the_head(self):
        table = dict(position=[.25, .95, .4], palm="down")
        both = ["left-foot@ground", "right-foot@ground"]
        one = speech.perform(dict(poses=[pose(frame=0, support=[*both, "left-hand@table"], leftHand=table)], speech=dict(words=self.WORDS, gestures=.8)))
        self.assertFalse(any("leftHand" in p for p in one["poses"][1:]))
        self.assertTrue(any("rightHand" in p and "accent" in p for p in one["poses"]))
        two = speech.perform(dict(poses=[pose(frame=0)], contacts=[dict(joint=f"{s}-hand", startFrame=0, endFrame=400) for s in ("left", "right")], speech=dict(words=self.WORDS, gestures=.8)))
        self.assertFalse(any("leftHand" in p or "rightHand" in p for p in two["poses"][1:]))
        self.assertTrue(any("head" in p and "accent" in p for p in two["poses"]))
        # A contact that ends gives the hand back.
        later = speech.perform(dict(poses=[pose(frame=0)], contacts=[dict(joint="right-hand", startFrame=0, endFrame=60)], speech=dict(words=self.WORDS, gestures=.8)))
        self.assertTrue(any("rightHand" in p for p in later["poses"][1:]))
        self.assertGreater(min(p["frame"] for p in later["poses"][1:] if "rightHand" in p), 66)

    def test_words_do_not_break_a_handshake(self):
        import motion_cast
        say = dict(words=self.WORDS, gestures=.8)
        scene = motion_cast.prepared(dict(frames=200, touches=[dict(who="a.right-hand", on="b.right-hand", startFrame=30, endFrame=120)], objects=[
            dict(name="cup", held=[dict(joint="b.left-hand", startFrame=0, endFrame=200)])], performers=dict(a=dict(poses=[pose(frame=0)], speech=say), b=dict(poses=[pose(frame=0)], speech=say))))
        at = lambda who, hand: [p["frame"] for p in scene["performers"][who]["poses"][1:] if hand in p]  # noqa: E731
        self.assertFalse([f for who in "ab" for f in at(who, "rightHand") if 18 <= f < 128])
        self.assertTrue([f for f in at("a", "leftHand") if 30 < f < 120])
        self.assertEqual(at("b", "leftHand"), [])
        self.assertNotIn("busy", scene["performers"]["a"])

    def test_children_and_stages(self):
        say = dict(speech=dict(words=self.WORDS, gestures=.8))
        for more in (dict(characterScale=.5), dict(characterScale=1.5), dict(groundMetres=.3), dict(groundMetres=2.), dict(characterScale=.6, groundMetres=1.)):
            with self.subTest(**more):
                _, plain, still = self.keys(poses=[dict(frame=0)], frames=120, **more)
                _, told, tracks = self.keys(poses=[dict(frame=0)], **say, **more)
                self.assertTrue(told["passed"], told["warnings"])
                self.assertEqual([row for row in told["reach"] if row["maxShortfallMetres"] > .02], [])
                # The body stands as high as without words, but for bent knees.
                height = np.abs(tracks["root_positions"][:, 1]-np.median(still["root_positions"][:, 1])).max()
                self.assertLess(height, .07)
                self.assertGreater(np.ptp(tracks["posed_joints"][:, 42, 1]), .1)

    def test_a_base_keeps_its_length_and_its_place(self):
        base = [pose(frame=0, pelvis=dict(position=[2, 1, 3]), leftFoot=dict(position=[2.12, 0, 3]), rightFoot=dict(position=[1.88, 0, 3])),
                pose(frame=109, pelvis=dict(position=[2, 1, 3]), leftFoot=dict(position=[2.12, 0, 3]), rightFoot=dict(position=[1.88, 0, 3]))]
        self.author(poses=base, layers={})
        source = f"jobs/{self.count:032x}/motion.npz"
        args, keys, tracks = self.keys(base=dict(source=source), poses=[dict(frame=0)], speech=dict(words=self.WORDS, gestures=.8))
        self.assertNotIn("frames", args)
        self.assertEqual(len(tracks["root_positions"]), 110)
        self.assertLess(np.linalg.norm(tracks["root_positions"]-[2, 1, 3], axis=1).max(), .05)
        self.assertTrue(keys["passed"], keys["warnings"])
        self.assertGreater(np.ptp(tracks["posed_joints"][:, 42, 1]), .1)
        short, _, tracks = self.keys(base=dict(source=source, startFrame=10, endFrame=80), poses=[dict(frame=0)], speech=dict(words=self.WORDS, gestures=.8))
        self.assertEqual((len(tracks["root_positions"]), max(p["frame"] for p in short["poses"]) < 70), (70, True))


class ExampleTests(test_motion_keys.KeyTests):
    def test_the_documented_requests_run_as_written(self):
        for name, title in (("MOTION_2.md", "## \u8868\u6f14"), ("MOTION_2_EN.md", "## Performance")):
            text = Path(__file__).with_name(name).read_text("utf8")
            blocks = [block.split("```")[0] for block in text.split(title)[1].split("\n## ")[0].split("```json\n")[1:]]
            with self.subTest(name):
                counted, chains, performed = json.loads(blocks[0]), json.loads("{"+blocks[1]+"}"), json.loads(blocks[2])
                args = motion_keys.prepared(plugin.typed_arguments(counted, plugin.TOOLS["motion_keyframe"]["inputSchema"]))
                motion_keys.validate(args)
                self.assertEqual([p["frame"] for p in args["poses"] if p["frame"] % 15 == 0], [0, 15, 120])
                validate(chains, dict(type="object", properties=plugin.TOOLS["motion_keyframe"]["inputSchema"]["properties"]))
                motion_chains.validate(chains["chains"])
                validate(dict(performed, source="jobs/a/motion.npz"), plugin.TOOLS["motion_perform"]["inputSchema"])
                motion_perform.validate(performed)

    def test_the_shipped_scenes_pass_and_land_on_time(self):
        for name, hits, files in (("dance-two-eights", 11, ("face.json",)), ("present-three-things", 5, ("face.json",)), ("read-bad-news", 2, ("face.json", "objects.json")), ("turn-with-cape", 0, ("chains.json", "face.json"))):
            with self.subTest(name):
                request = plugin.call("motion_guide", dict(example=name))["example"]["request"]
                plan = plugin.call("motion_plan", {k: v for k, v in request.items() if k != "contacts"}) if name != "present-three-things" else dict(gaps=[])
                self.assertEqual([gap for gap in plan["gaps"] if gap["must"]], [])
                args = motion_keys.prepared(plugin.typed_arguments(request, plugin.TOOLS["motion_keyframe"]["inputSchema"]))
                motion_keys.validate(args)
                self.count += 1
                job = self.home / "jobs" / f"{self.count:032x}"
                job.mkdir()
                result = motion_keys.keyframe(job, args, lambda stage: None)
                keys = result["keys"]
                self.assertTrue(keys["passed"], keys["warnings"])
                self.assertFalse([w for w in keys["warnings"] if " inside " in w or "accent" in w], keys["warnings"])
                rows = keys.get("accents", [])
                self.assertGreaterEqual(len(rows), hits)
                self.assertTrue(all(row["stopsAfterFrames"] <= 1 for row in rows), rows)
                if name == "dance-two-eights":
                    self.assertTrue(all(abs(row["framesBesideBeat"]) <= .5 for row in rows), rows)
                self.assertTrue(set(files) <= {p.name for p in job.iterdir()})


if __name__ == "__main__":
    unittest.main()
