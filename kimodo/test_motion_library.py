"""Tiny recordings made here. Admission, a worker and the published receipt run without a model or editor."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import zlib

from jsonschema import ValidationError
import numpy as np
from scipy.spatial.transform import Rotation

import engine
import motion_credits
import motion_hyperlink as link
import motion_library as library
import plugin

NAME = "real/pick-1"
CREDIT = dict(title="Studio", by="A. Walker", licence="CC BY 4.0", url="https://example.org/one")


def recording():
    frames = 60
    root = np.tile([0., .95, 0.], (frames, 1))
    root[:, 2] = np.linspace(0., .57, frames)
    q = np.zeros((77, 4), dtype="<i2")
    q[:, 3] = 32767
    motion = Rotation.from_euler("y", np.linspace(0., .4, frames)[:, None])
    head = json.dumps(dict(frames=frames, joints=[0])).encode()

    def planes(values):
        delta = np.diff(values, axis=0, prepend=np.zeros_like(values[:1]))
        return np.frombuffer(delta.T.tobytes(), np.uint8).reshape(-1, values.itemsize).T.tobytes()

    payload = q.tobytes()+planes(np.rint(motion.as_quat()*32767).astype("<i2"))+planes(np.rint(root*10000).astype("<i4"))
    local = np.tile(np.eye(3), (frames, 77, 1, 1))
    local[:, 0] = motion.as_matrix()
    return local, root, len(head).to_bytes(2, "little")+head+zlib.compress(payload)


class Library(unittest.TestCase):
    def setUp(self):
        engine.light_package()
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        for sub in ("inbox", "jobs", "motions"):
            (self.home/sub).mkdir()
        for module in (plugin, engine):
            self.enterContext(patch.object(module, "HOME", self.home))
        self.enterContext(patch.object(library, "PACK", self.home/"samples.zip"))
        self.local, self.root, self.blob = recording()
        self.row = dict(id="pick-1", name="从地上捡起杯子", words="捡起 杯子 地上", frames=60, source="one")
        self.pack()

    def pack(self, *rows, version=0, blob=None, families=None):
        book = dict(schema=f"ruyi.real.v{version}", fps=30, skeleton="somaskel77", changes="retargeted", sources=dict(one=CREDIT), clips=rows or [self.row],
                    **({} if families is None else dict(families=families)))
        with zipfile.ZipFile(library.PACK, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("index.json", json.dumps(book))
            for row in book["clips"]:
                archive.writestr("clips/"+row["id"]+".rmc", self.blob if blob is None else blob)
            archive.writestr("clips/unlisted.rmc", self.blob)

    def test_master_and_cache(self):
        from compose import derive, skeleton
        import torch
        expected = derive(self.local, self.root, skeleton(77), 0., torch.float32)
        path = plugin.source(NAME, {".npz"})
        self.assertIn(hashlib.sha256(self.blob).hexdigest(), path.name)
        actual = engine.arrays(path)
        self.assertEqual({k: v.dtype for k, v in actual.items()}, {k: v.numpy().dtype for k, v in expected.items()})
        self.assertLess(np.linalg.norm(expected["posed_joints"].numpy()-actual["posed_joints"], axis=-1).max(), .001)
        digest = link.sha256(path)
        with patch.object(library, "_decode", side_effect=AssertionError):
            self.assertEqual(plugin.source(NAME, {".npz"}), path)
        for file in (path, path.with_suffix(".sha256")):
            file.write_bytes(b"0"*64)
            self.assertEqual(link.sha256(plugin.source(NAME, {".npz"})), digest)
            self.assertEqual(path.with_suffix(".sha256").read_text(), digest)

    def test_snapshot_and_binding(self):
        path = plugin.source(NAME, {".npz"})
        args, expected = dict(source=NAME), {NAME: link.sha256(path)}
        with self.assertRaisesRegex(ValueError, "version changed"):
            link.verify_inputs(args, {NAME: "0"*64}, plugin.source)
        with link.capture_inputs(self.home/"jobs", args, expected, plugin.source) as hashes:
            path.write_bytes(b"broken")
            self.assertEqual(hashes, expected)
            self.assertEqual(link.sha256(plugin.source(NAME, {".npz"})), expected[NAME])
        self.assertFalse(link.snapshots)
        self.assertEqual(plugin.patched_master(NAME, expected), dict(frames=60, fps=30, joints=77))
        with self.assertRaisesRegex(ValueError, "version changed"):
            plugin.patched_master(NAME, {NAME: "0"*64})

    def test_bad_names_formats_and_damage(self):
        for name in ("real/..", "real/../pick-1", "real/other", "real/unlisted", "real//pick-1", "real/pick-1.npz", "real/A", "real/a--b", "real/pick-1\n"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                plugin.source(name, {".npz"})
        with self.assertRaisesRegex(ValueError, "takes"):
            plugin.source(NAME, {".wav"})
        import motion_continue
        for name in ("real/Pick-1", "real/pick-1.npz", "real/pick-1/motion.npz"):
            for ask in (lambda: plugin.source(name, {".npz"}), lambda: motion_continue.expand(dict(continues=dict(source=name), poses=[]), self.home)):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "motion_find"):
                    ask()
        self.pack(version=7)
        with self.assertRaisesRegex(ValueError, "index"):
            library.index()
        self.pack(dict(self.row, id="bad.."))
        with self.assertRaisesRegex(ValueError, "index"):
            library.index()
        n = 2+int.from_bytes(self.blob[:2], "little")
        for damaged in (b"!", self.blob[:-1], self.blob[:n]+zlib.compress(bytes(100000)), self.blob[:n].replace(b"60", b"61")+self.blob[n:]):
            self.pack(blob=damaged)
            with self.assertRaisesRegex(ValueError, "damaged"):
                plugin.source(NAME, {".npz"})

    def interleaved(self, second):
        """The second writer starts when the first has a complete NPZ and neither has published yet."""
        publish = library._replace
        other = []

        def replace(tmp, target):
            if not other:
                with patch.object(library, "_replace", publish):
                    other.append(second())
            publish(tmp, target)

        with patch.object(library, "_replace", replace):
            path = plugin.source(NAME, {".npz"})
        self.assertEqual(link.sha256(path), other[0])
        self.assertEqual(path.with_suffix(".sha256").read_text(), other[0])
        self.assertEqual(len(list((self.home/"cache"/"real").iterdir())), 2)

    def test_interleaved_writers(self):
        self.interleaved(lambda: link.sha256(plugin.source(NAME, {".npz"})))

    @unittest.skipIf(os.getenv("RUYI_SINGLE_PROCESS"), "Requires a second Python process")
    def test_two_processes(self):
        code = ("import sys, engine, motion_library as m, motion_hyperlink as link; engine.light_package(); m.PACK=m.Path(sys.argv[1]); "
                "print(link.sha256(m.path(m.PACK.parent, 'pick-1')))")
        self.interleaved(lambda: subprocess.check_output([sys.executable, "-B", "-X", "utf8", "-c", code, str(library.PACK)],
                                                         cwd=Path(__file__).parent, text=True, timeout=90).strip())

    def admit(self, operation, **args):
        before = set((self.home/"jobs").iterdir())
        expected = {NAME: link.sha256(plugin.source(NAME, {".npz"}))}
        with patch.object(plugin.subprocess, "Popen", side_effect=OSError("test worker")), self.assertRaisesRegex(OSError, "test worker"):
            plugin.call(operation, dict(args, expectedSources=expected))
        folder, = set((self.home/"jobs").iterdir())-before
        return folder, expected

    def job(self, operation, **args):
        folder, expected = self.admit(operation, **args)
        with patch.object(engine, "acquire_worker", lambda *_: None):
            engine.work(folder)
        status = plugin.read(folder/"status.json")
        self.assertEqual(status["state"], "done", status.get("error"))
        self.assertEqual(link.checked_status(folder, status)["state"], "done")
        self.assertEqual(status["rlink"]["sourceHashes"], expected)
        return folder, status["rlink"]

    def test_model_admission(self):
        with patch.object(plugin, "ready_models", return_value=[plugin.DEFAULT]):
            for seconds, spec in [(2, dict(pins=[dict(source=NAME, frames=[0], type="fullbody")])),
                                  (2, dict(edit=dict(source=NAME, frame=30, joint="pelvis", position=[0., 1., 0.]))),
                                  (1, dict(replaceRange=dict(source=NAME, startFrame=15, endFrame=45, blendFrames=5)))]:
                folder, expected = self.admit("kimodo_generate", segments=[dict(text="A person turns.", seconds=seconds)], **spec)
                request = plugin.read(folder/"request.json")
                self.assertEqual(request["expectedSources"], expected)
                self.assertEqual(request["creditDigest"], link.delivery_digest(motion_credits.gather(self.home, "kimodo_generate", spec)))

    def test_scene_and_pose(self):
        _, manifest = self.job("motion_scene", performers={key: dict(source=NAME, place=dict(position=[i*2, 0, 0])) for i, key in enumerate("ab")})
        self.assertEqual([r["author"] for r in manifest["credits"]], [CREDIT["by"]])
        _, manifest = self.job("motion_keyframe", poses=[dict(frame=k, pose=dict(source=NAME, frame=k)) for k in (0, 20)])
        self.assertEqual([r["author"] for r in manifest["credits"]], [CREDIT["by"]])

    def test_changed_credit_stops_queued_job(self):
        folder, _ = self.admit("motion_compose", clips=[dict(source=NAME)], blender=False, unreal=False)
        with patch.dict(CREDIT, by="Another person"):
            self.pack()
        with patch.object(engine, "acquire_worker"), patch.object(engine, "execute") as execute, patch.object(engine.traceback, "print_exc"):
            engine.work(folder)
        execute.assert_not_called()
        self.assertIn("Credits changed", plugin.read(folder/"status.json")["error"])

    def test_sources_and_credits(self):
        self.job("motion_analyze", source=NAME)
        jobs = [self.job("motion_compose", clips=[dict(source=NAME)], blender=False, unreal=False),
                self.job("motion_keyframe", base=dict(source=NAME), poses=[dict(frame=10, spine=dict(leanDegrees=4))])]
        for folder, manifest in jobs:
            credit, = manifest["credits"]
            self.assertEqual(credit, dict(title="Studio", author=CREDIT["by"], license=CREDIT["licence"], url=CREDIT["url"],
                                          changes=["retargeted", motion_credits.DONE[manifest["operation"]]]))
            self.assertEqual(motion_credits.of(self.home, f"jobs/{folder.name}/motion.npz"), [credit])
            self.assertIn(CREDIT["by"], (folder/"CREDITS.txt").read_text("utf8"))
            # A recording that was cut or edited can have a part made again, as the recording itself can.
            name = f"jobs/{folder.name}/motion.npz"
            self.assertEqual(plugin.patched_master(name, {name: link.sha256(folder/"motion.npz")})["fidelity"], "retargeted")

    def test_review_audition_loop_and_export(self):
        self.job("kimodo_review", source=NAME, viewOnly=True)
        self.job("motion_audition", motions=[NAME])
        self.job("motion_loop", source=NAME, loopMode="travel", blender=False, unreal=False)
        _, manifest = self.job("kimodo_convert", source=NAME, to="glb", credits=[dict(title="Other")])
        self.assertIn(CREDIT["by"], [r.get("author") for r in manifest["credits"]])

    def test_nested_sources(self):
        import motion_audition
        import motion_continue
        import motion_craft
        import motion_time_map
        motion_audition.validate(dict(motions=["inbox/a.npz"], reference=NAME))
        motion_audition.validate(dict(motions=["inbox/a.npz"], criteria=dict(pinTargets=dict(source=NAME, keys=[
            dict(type="left-foot", sourceFrame=0, targetFrame=1, maxDistanceMetres=.1)]))))
        motion_craft.validate(dict(types=["additive"], bases=[dict(source=NAME)]))
        motion_time_map.validate(dict(clips=[dict(source=NAME)], groundMetres=0, timeMap=dict(startFrame=0, endFrame=30, keys=[dict(frame=8, sourceFrame=9)])))
        pose = motion_continue.expand(dict(continues=dict(source=NAME), poses=[]), self.home)
        self.assertEqual(pose["poses"][0]["pose"]["frame"], 59)
        for args in (pose, dict(base=dict(source=NAME)), dict(edit=dict(source=NAME)), dict(pins=[dict(source=NAME)]),
                     dict(performers=dict(a=dict(source=NAME))), dict(request=pose)):
            self.assertEqual(link.sources(args), [NAME])
            self.assertEqual(motion_credits.gather(self.home, "kimodo_generate", args)[0]["author"], CREDIT["by"])

    def test_missing(self):
        with patch.object(library, "PACK", self.home/"missing.zip"):
            with self.assertRaisesRegex(ValueError, "not installed"):
                plugin.source(NAME, {".npz"})
            row, = plugin.call("motion_find", dict(want=["pick up a cup from the floor"]))["results"]
            self.assertFalse(row["clips"])
            self.assertIn("pick-up-cup", row["guide"][0])

    def test_ways_of_saying_it(self):
        families = dict(pick=dict(name="捡起来", nameEn="pick up from the floor", say=["从地上拾起东西", "grab something off the ground"]),
                        sit=dict(name="坐下", nameEn="sit down on a chair", say=["在椅子上落座", "take a seat"]),
                        wave=dict(name="挥手", nameEn="wave a hand", say=["跟朋友打招呼", "greet a friend"]))
        rows = [dict(self.row, id=f"{key}-{i}", family=key, name=row["name"], words="") for key, row in families.items() for i in range(3)]
        rows[4]["name"] = "慢慢坐下"
        self.pack(*rows, version=1, families=families)
        for sentence, key in (("弯腰拾起地上的硬币", "pick"), ("she grabbed it off the ground", "pick"), ("在椅子上落座", "sit"), ("taking a seat", "sit"), ("跟人打招呼", "wave"),
                              ("greeting two friends", "wave"), ("坐", "sit")):
            with self.subTest(sentence=sentence):
                row, = plugin.call("motion_find", dict(want=[sentence], count=1))["results"]
                first, = row["clips"]
                self.assertTrue(first.startswith(f"real/{key}-0 "+families[key]["nameEn" if sentence.isascii() else "name"]), first)
                self.assertIn(f"{key}-1 {key}-2", first)
        # Little of the request in common: marked. Nothing worth saying: left out.
        row, = plugin.call("motion_find", dict(want=["挥动网球拍把球打到对面场地"], count=3))["results"]
        self.assertTrue(all(line.endswith("≈") for line in row["clips"]), row)
        # Full-width letters and traditional characters say the same.
        for sentence, key in (("ＴＡＫＥ　Ａ　ＳＥＡＴ", "sit"), ("撿起來", "pick"), ("揮揮手", "wave"), ("请 wave", "wave")):
            row, = plugin.call("motion_find", dict(want=[sentence], count=1))["results"]
            self.assertTrue(row["clips"] and row["clips"][0].startswith("real/"+key), row)
        self.assertIn("pick up from the floor", str(plugin.call("motion_find", dict(want=["请 grab something off the ground"], count=1))))

    def test_what_the_recording_does_decides_between_two_of_an_action(self):
        family = dict(turn=dict(name="原地转身", nameEn="turn around on the spot", say=["turn left", "turn right", "向左转", "向右转"]),
                      walk=dict(name="走路", nameEn="walk", say=["walk forward", "往前走"]), back=dict(name="倒退着走", nameEn="walk backwards", say=["walk while facing forward", "面朝前往后走"]))
        rows = [dict(self.row, id=f"turn-{k}", family="turn", name="原地转身", words="", facts=dict(turnDegrees=k, inPlace=True)) for k in (169, 182, 90)]
        rows.append(dict(self.row, id="turn-left", family="turn", name="原地转身", words="", facts=dict(turnDegrees=180, inPlace=True)))
        rows[1]["facts"]["turnDegrees"] = -182
        rows += [dict(self.row, id=key+"-1", family=key, name=family[key]["name"], words="", facts=dict(aheadMetres=metres, inPlace=False)) for key, metres in (("back", -2.), ("walk", 2.))]
        self.pack(*rows, version=1, families=family)
        for sentence, first, weak in (("原地转身90度", "turn-90", False), ("向右转180度", "turn-182", False), ("turn left 180 degrees", "turn-left", False), ("180-degree left turn in place", "turn-left", None), ("turn around on the spot 90-degree", "turn-90", None), ("向左轉180度", "turn-left", None), ("原地转身45度", "turn-", True),
                                      ("walk forward", "walk-1", False), ("往前走", "walk-1", False), ("walk backwards", "back-1", False)):
            with self.subTest(sentence=sentence):
                line = plugin.call("motion_find", dict(want=[sentence], count=1))["results"][0]["clips"][0]
                self.assertTrue(line.startswith("real/"+first), line)
                if weak is not None:
                    self.assertEqual(line.endswith("≈"), weak, line)

    def test_a_request_that_goes_somewhere_or_sits_is_not_sure_of_one_that_stands(self):
        family = dict(talk=dict(name="站着打电话", nameEn="stand and talk on the phone", say=["打手机", "phone"]), stroll=dict(name="边走边打电话", nameEn="walk and talk on the phone", say=["走着打手机"]),
                      lean=dict(name="身体前倾", nameEn="lean forward", say=[]))
        rows = [dict(self.row, id=key+"-1", family=key, name=family[key]["name"], words="", facts=facts) for key, facts in
                (("talk", dict(inPlace=True)), ("stroll", dict(inPlace=False, aheadMetres=3.)), ("lean", dict(startsStanding=True, endsStanding=True)))]
        self.pack(*rows, version=1, families=family)
        for sentence, first, weak in (("路人走着打手机", "stroll", None), ("walk and phone", "stroll", None), ("打手机", "talk", False), ("坐着身体前倾", "lean", True), ("身体前倾", "lean", False)):
            with self.subTest(sentence=sentence):
                lines = plugin.call("motion_find", dict(want=[sentence]))["results"][0]["clips"]
                self.assertTrue(lines[0].startswith("real/"+first), lines)
                self.assertTrue(first == "talk" or all(line.endswith("≈") for line in lines if "talk-1" in line), lines)
                if weak is not None:
                    self.assertEqual(lines[0].endswith("≈"), weak, lines)

    def test_traditional_characters_have_the_words_of_the_simplified_ones(self):
        for one, two in (("揮手", "挥手"), ("撿起來", "捡起来"), ("讓殭屍朝玩家走來", "让僵尸朝玩家走来"), ("向後轉", "向后转"), ("爬樓梯", "爬楼梯"), ("𠀋開門", "𠀋开门")):
            self.assertEqual(library._terms(one), library._terms(two))

    def test_the_list_of_all_actions(self):
        family = dict(walk=dict(name="走路", nameEn="walk", say=["go"]), sit=dict(name="坐下", nameEn="sit down", say=[]))
        rows = [dict(self.row, id=key, family=key[:-2], name=name, words="", group=group) for key, name, group in (("walk-0", "走路", "walk"), ("walk-1", "走路", "walk"), ("sit-0", "坐下", "sit"))]
        self.pack(*rows, version=1, families=family)
        for language, walk, sit in (("en", "walk-0 walk", "sit-0 sit down"), ("zh", "walk-0 走路", "sit-0 坐下")):
            answer = plugin.call("motion_find", dict(all=language))
            self.assertEqual(answer["actions"], dict(walk=walk, sit=sit))
            self.assertEqual(answer["use"], "real/<id>")
        for args in ({}, dict(want=["坐下"], all="zh")):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, "want or all"):
                plugin.call("motion_find", args)
        self.assertIn('{"all":"zh"}', plugin.call("motion_find", dict(want=["开飞机去火星"]))["results"][0].get("message", '{"all":"zh"}'))
        library.PACK.unlink()
        self.assertIn("motion library", plugin.call("motion_find", dict(all="zh"))["message"])

    def test_a_fact_is_whole_or_left_out(self):
        line = library._line(dict(self.row, facts=dict(textEn="x"*98+" 123.4 m")), "walk", True, False)
        self.assertNotIn("1", line.split(" s", 1)[1])

    def test_a_recording_with_the_names_of_its_action_competes_with_them(self):
        family = dict(stand=dict(name="叉腰站着", nameEn="stand with hands on hips", say=["hands on hips"]))
        rows = [dict(self.row, id="stand-0", family="stand", name="叉腰站着", words=""), dict(self.row, id="stand-1", family="stand", name="端着手站", nameEn="stand with hands held in front", words="")]
        self.pack(*rows, version=1, families=family)
        for sentence, first in (("stand with hands on hips", "stand-0"), ("stand with hands held in front", "stand-1")):
            line, = plugin.call("motion_find", dict(want=[sentence], count=1))["results"][0]["clips"]
            self.assertTrue(line.startswith(f"real/{first} {sentence}"), line)

    def test_damaged_words(self):
        good = dict(pick=dict(name="捡", nameEn="pick", say=["grab"]))
        for families in (dict(pick=dict(name="", nameEn="a", say=[])), dict(pick=dict(name="a", nameEn="a", say=[3])), dict(pick=dict(name="a")), [1], dict(pick=dict(good["pick"], say="grab")),
                         dict(pick=dict(good["pick"], say=dict(grab=1))), dict(pick=dict(good["pick"], say=["a"]*65)), {"Bad id": good["pick"]}):
            self.pack(version=1, families=families)
            with self.subTest(families=families), self.assertRaisesRegex(ValueError, "damaged or unsupported"):
                plugin.call("motion_find", dict(all="zh"))
        for change in (dict(family=[]), dict(family=None), dict(name="  "), dict(nameEn=3)):
            self.pack(dict(self.row, **change), version=1, families=good)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "damaged or unsupported"):
                plugin.call("motion_find", dict(all="zh"))

    def test_a_damaged_pack_costs_the_recordings_and_not_the_guide(self):
        raw = library.PACK.read_bytes()
        for damaged in (b"", raw[:len(raw)//2], raw[:-20], b"PK"):
            library.PACK.write_bytes(damaged)
            with self.subTest(size=len(damaged)):
                answer = plugin.call("motion_find", dict(want=["pick up a cup from the floor"]))
                self.assertIn("pick-up-cup", answer["results"][0]["guide"][0])
                self.assertFalse(answer["results"][0]["clips"])
                self.assertIn("library/real-motions.zip", answer["message"])
                with self.assertRaisesRegex(ValueError, "damaged"):
                    plugin.source(NAME, {".npz"})
        library.PACK.write_bytes(raw)
        self.assertNotIn("message", plugin.call("motion_find", dict(want=["捡起 杯子"])))

    def test_another_pack_of_the_same_size(self):
        self.assertIn(CREDIT["by"], str(motion_credits.of(self.home, NAME)))
        stat = library.PACK.stat()
        raw = library.PACK.read_bytes()
        with patch.dict(CREDIT, by="B. Walker"):
            self.pack()
        self.assertEqual(library.PACK.stat().st_size, len(raw))
        os.utime(library.PACK, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        self.assertIn("B. Walker", str(motion_credits.of(self.home, NAME)))

    def test_a_change_far_from_the_end_of_the_directory(self):
        seen = []
        for name in ("AAA", "BBB"):
            self.pack(dict(self.row, name=name))
            with zipfile.ZipFile(library.PACK, "a") as archive:
                for i in range(3700):
                    archive.writestr(zipfile.ZipInfo(f"more/{i:05}{'x'*150}"), b"")
            os.utime(library.PACK, ns=(10**18, 10**18))
            seen.append((library.PACK.stat().st_size, library.index()[self.row["id"]]["name"]))
        self.assertEqual(seen[0][0], seen[1][0])
        self.assertEqual([name for _, name in seen], ["AAA", "BBB"])

    def test_the_guide_gives_the_exact_entry_first(self):
        for sentence, key in (("get in the car", "enter-driver-seat-car"), ("get into bed", "lie-down-on-bed"), ("read-bad-news", "read-bad-news"),
                              ("get out of a high car and walk to its rear", "exit-high-car-to-rear")):
            first = plugin.call("motion_find", dict(want=[sentence]))["results"][0]["guide"][0]
            self.assertIn(f'"{key}"', first)
            self.assertFalse(first.startswith("≈"))
            self.assertTrue(first.isascii(), first)
        for sentence in ("下高车后走向车尾", "从越野车下来走到车后面", "climb out of an SUV and go to its trunk"):
            self.assertIn('"exit-high-car-to-rear"', plugin.call("motion_find", dict(want=[sentence]))["results"][0]["guide"][0])

    def test_a_recording_is_not_decoded_for_an_input_that_takes_none(self):
        with patch.object(library, "path", side_effect=AssertionError), self.assertRaisesRegex(ValueError, "takes .wav"):
            plugin.source(NAME, {".wav"})

    def test_find(self):
        for tools in (plugin.LISTED, plugin.shorter().shown, plugin.hosted().shown):
            self.assertNotIn("motion_find", list(tools)[:4])
            tool = tools["motion_find"]
            self.assertEqual(tool["_meta"]["ruyi.hyperlink/tool"]["role"], "info")
            self.assertLess(len(json.dumps(tool)), 6000)
        facts = dict(text="原地弯腰", textEn="Bends in place", startsStanding=True, endsStanding=True, seconds=2, inPlace=True)
        others = "坐下 站起来 开门 挥手 走路 跑步 跳高 转身 推车 躺下 跪地 踢球".split()
        self.pack(*[dict(self.row, name="弯腰捡杯子"+str(k), words=f"cup {k} pick up from the floor", id=f"take-{k}", facts=facts) for k in range(6)],
                  *[dict(self.row, name=name, words="", id=f"other-{k}") for k, name in enumerate(others)], version=1)
        for sentence in ("弯腰从地上捡起杯子", "pick up a cup from the floor"):
            answer = plugin.call("motion_find", dict(want=[sentence], count=5))
            row, = answer["results"]
            self.assertEqual(len(row["clips"]), 5)
            self.assertIn(facts["textEn" if sentence.isascii() else "text"], str(row))
            self.assertIn("pick-up-cup", row["guide"][0])
            self.assertLessEqual(len(row["guide"]), 2)
            self.assertLess(len(json.dumps(answer, ensure_ascii=False)), 1000)
        four = plugin.call("motion_find", dict(want=["捡起杯子", "pick up", "飞往木星", "teleport to Jupiter"]))["results"]
        self.assertEqual([len(row["clips"]) for row in four], [3, 3, 0, 0])
        self.assertTrue(all("message" in row and not row["guide"] for row in four[2:]))
        self.assertFalse((self.home/"cache").exists())
        self.assertFalse(list((self.home/"jobs").iterdir()))
        for want, count in (([], 2), ([" "], 1), (["walk"]*5, 3), (["jump"], 0), (["jump"], 6)):
            with self.assertRaises(ValidationError):
                plugin.call("motion_find", dict(want=want, count=count))
