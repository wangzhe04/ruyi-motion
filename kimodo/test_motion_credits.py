"""Whose work a motion is goes along with everything that is made of it, through the whole way of a job. Invented characters, no model, no Blender."""
import json
import os
import struct
import unittest
from itertools import permutations
from unittest.mock import patch

import numpy as np
from jsonschema import validate, ValidationError

import engine
import motion_asset
import motion_credits as credits
import motion_editor
import motion_film
import motion_findings
import motion_glb
import motion_hyperlink as link
import plugin
from test_asset_mend import acted, turn
from test_asset_told import Studio

WALK = dict(author="A. Walker", title="Walk 7", license="CC BY 4.0", url="https://example.org/walks", changes="cut to one step")
STEPS = [({"Spine": turn("x", k % 5)}, (0., -.02*k, 0.)) for k in range(24)]


class Credits(Studio):
    def setUp(self):
        super().setUp()
        swap = patch.object(credits, "_now", [])
        swap.start()
        self.addCleanup(swap.stop)

    def test_a_shared_title_does_not_assign_a_licence(self):
        rows = [dict(title="Jump", author="X"), dict(title="Jump", author="Y"), dict(title="Jump", license="CC0", url="https://example.org/jump")]
        for order in permutations(rows):
            with self.subTest(order=order):
                self.assertEqual(credits.merged(*([row] for row in order)), list(order))

    def test_a_long_copyright_survives_inspection_import_and_reuse(self):
        name = "inbox/long.gltf"
        notice = "x"*513+"\nAll  rights reserved."
        plugin.save(self.home/name, dict(asset=dict(version="2.0", copyright=notice)))
        data = plugin.read(self.home/self.file("sample.ruyi.json", acted(STEPS)))
        data["meta"] = {}
        inventory = motion_asset._inventory(data)
        inventory["actions"][0]["slot"] = 0
        for operation, sample in (("motion_asset_inspect", inventory), ("motion_asset_import", data)):
            with self.subTest(operation=operation), patch.object(motion_asset, "_blender", return_value=sample):
                job, status = self.run_job(operation, dict(source=name, **({"glb": True} if operation == "motion_asset_import" else {})))
                rows = status["rlink"]["credits"]
                self.assertIn(notice, credits.line(rows[0]))
                if operation == "motion_asset_import":
                    self.assertEqual(credits.of(self.home, self.source(job)), rows)
                    self.assertIn(notice, (job/"CREDITS.txt").read_text("utf8"))
                    (self.home/"inbox/back.glb").write_bytes((job/"motion.glb").read_bytes())
                    self.assertEqual(credits.of(self.home, "inbox/back.glb"), rows)
        plugin.save(self.home/name, dict(asset=dict(version="2.0", copyright="x"*credits.BUDGET)))
        with self.assertRaisesRegex(ValueError, "256 KiB"):
            credits.gather(self.home, "motion_asset_import", dict(source=name))

    def test_unfinished_fit_keeps_verified_credits_with_the_readings(self):
        name = "inbox/film.mp4"
        (self.home/name).write_bytes(b"film")
        plugin.save(self.home/(name+".credits.json"), WALK)

        def read(command, **kwargs):
            np.savez(command[command.index("read")+2], count=30, fps=30)

        for state, error in (("cancelled", InterruptedError), ("failed", ValueError)):
            with self.subTest(state=state), patch.object(motion_film, "facts", return_value=(1., 30., (640, 480))), \
                    patch("motion_child.run", read), patch("motion_follow.load", side_effect=error):
                job, status = self.run_job("motion_follow", dict(source=name), state=state)
                path = status["ready"][0]["path"]
                rows = credits.gather(self.home, "motion_follow", dict(source=path))
                self.assertEqual(rows, [dict(WALK, changes=[WALK["changes"], credits.DONE["motion_follow"]])])
                record = job/(motion_film.NAME+".credits.json")
                saved = plugin.read(record)
                plugin.save(record, dict(saved, credits=[dict(author="changed")]))
                with self.assertRaisesRegex(ValueError, "no longer match"):
                    credits.of(self.home, path)
                plugin.save(record, saved)
                (job/motion_film.NAME).write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "no longer match"):
                    credits.of(self.home, path)

    def test_equivalent_paths_and_a_removed_credit_in_a_stamped_receipt(self):
        job = self.home/"jobs"/("c"*32)
        job.mkdir()
        (job/"motion.npz").write_bytes(b"motion")
        path = self.source(job)
        item = dict(path=path, **link.fingerprint(job, path))
        rows = [dict(author="A")]
        status = dict(id=job.name, state="done", rlink=dict(credits=rows, artifacts=[item]))
        plugin.save(job/"status.json", status)
        plugin.save(job/"delivery.json", dict(sha256=link.delivery_digest(status)))
        for name in (path, path.replace("/", "//"), path.replace("/", "/./")):
            with self.subTest(name=name):
                self.assertEqual(credits.of(self.home, name, plugin.source(name, {".npz"})), rows)
        del status["rlink"]["credits"]
        plugin.save(job/"status.json", status)
        with self.assertRaisesRegex(ValueError, "no longer match"):
            credits.of(self.home, path)

    def test_they_go_through_every_step_and_stand_once_in_each_place(self):
        name = self.file("walk.ruyi.json", acted(STEPS))
        job, status = self.run_job("motion_asset_import", dict(source=name, credits=[WALK], glb=True))
        moved = credits.DONE["motion_asset_import"]
        want = dict(WALK, changes=["cut to one step", moved])
        self.assertEqual(status["result"]["credits"], [want])
        self.assertEqual(status["rlink"]["credits"], [want])
        self.assertEqual(plugin.read(job/"edit.json")["credits"], [want])
        self.assertNotIn("result.credits", motion_findings.beside(status)["rlink"]["findingsInfo"]["missing"])
        said = (job/"CREDITS.txt").read_text("utf8")
        self.assertEqual(said.count("A. Walker"), 1)
        for word in ("Walk 7", "CC BY 4.0", "https://example.org/walks", "cut to one step", moved):
            self.assertIn(word, said)
        self.assertIn(f"jobs/{job.name}/CREDITS.txt", status["files"])
        doc, _ = motion_glb.read((job/"motion.glb").read_bytes())
        self.assertIn('"Walk 7" by A. Walker, CC BY 4.0', doc["asset"]["copyright"])
        self.assertEqual(doc["extras"]["credits"], [want])
        # An edit, a loop, a blend with another work, and a pose on top of that.
        other = self.file("wave.ruyi.json", acted([{"Spine": turn("z", k)} for k in range(24)]))
        plugin.save(self.home/(other+".credits.json"), dict(author="B. Waver", license="CC0"))
        second, status = self.run_job("motion_asset_import", dict(source=other))
        self.assertEqual([row["author"] for row in status["rlink"]["credits"]], ["B. Waver"])
        third, status = self.run_job("motion_compose", dict(clips=[dict(source=self.source(job)), dict(source=self.source(second)), dict(source=self.source(job))], blendFrames=5, blender=False))
        self.assertEqual([row["author"] for row in status["rlink"]["credits"]], ["A. Walker", "B. Waver"])
        self.assertEqual(status["rlink"]["credits"][0]["changes"], ["cut to one step", moved, credits.DONE["motion_compose"]])
        fourth, status = self.run_job("motion_loop", dict(source=self.source(third), blender=False, unreal=False))
        self.assertEqual(len(status["rlink"]["credits"]), 2)
        fifth, status = self.run_job("kimodo_convert", dict(source=self.source(fourth), to="glb"))
        doc, _ = motion_glb.read((fifth/"motion.glb").read_bytes())
        self.assertEqual([row["author"] for row in doc["extras"]["credits"]], ["A. Walker", "B. Waver"])
        self.assertIn("B. Waver", (fifth/"CREDITS.txt").read_text("utf8"))
        # A GLB of this engine that comes back brings the same list, also without its job.
        (self.home/"inbox/back.glb").write_bytes((fifth/"motion.glb").read_bytes())
        self.assertEqual(credits.of(self.home, "inbox/back.glb"), status["rlink"]["credits"])

    def test_a_plain_file_beside_a_format_that_has_no_room_for_them(self):
        job, _ = self.run_job("motion_asset_import", dict(source=self.file("walk.ruyi.json", acted(STEPS)), credits=[WALK]))
        other, status = self.run_job("kimodo_convert", dict(source=self.source(job), to="soma-bvh"))
        self.assertEqual({name.split("/")[-1] for name in status["files"]}, {"motion.bvh", "CREDITS.txt"})
        # That file goes to somebody else and comes back without its job.
        (self.home/"inbox/plain.bvh").write_bytes((other/"motion.bvh").read_bytes())
        _, status = self.run_job("kimodo_convert", dict(source="inbox/plain.bvh", to="kimodo", credits=[dict(title="Walk 7")]))
        self.assertEqual(status["rlink"]["credits"], [dict(title="Walk 7")])

    def test_a_film_has_its_own_copy(self):
        job, film = self.home/"jobs"/("a"*32), self.home/"motions"/("a"*32)
        for folder in (job, film):
            folder.mkdir()
        (film/"review.mp4").write_bytes(b"film")
        manifest = link.credited(job, dict(artifacts=[dict(path=f"motions/{film.name}/review.mp4")]), [dict(author="A")])
        self.assertEqual([item["path"] for item in manifest["artifacts"]], [f"motions/{film.name}/review.mp4", f"motions/{film.name}/CREDITS.txt"])
        self.assertIn("A", (film/"CREDITS.txt").read_text("utf8"))
        self.assertFalse((job/"CREDITS.txt").exists())

    def test_a_changed_sidecar_stops_a_queued_import(self):
        name = self.file("walk.ruyi.json", acted(STEPS))
        sidecar = self.home/(name+".credits.json")
        plugin.save(sidecar, WALK)
        job = self.home/"jobs"/("f"*32)
        with patch.object(plugin.subprocess, "Popen") as start:
            start.return_value.pid = os.getpid()
            plugin.submit("motion_asset_import", dict(source=name), {}, job)
        plugin.save(sidecar, dict(author="B"))
        with patch.object(engine, "acquire_worker"), patch.object(engine, "execute") as execute:
            engine.work(job)
        execute.assert_not_called()
        self.assertIn("Credits changed", plugin.read(job/"status.json")["error"])

    def test_a_cancelled_job_does_not_leave_credits_for_the_next_one(self):
        name = self.file("walk.ruyi.json", acted(STEPS))
        with patch.object(engine, "execute", side_effect=InterruptedError):
            self.run_job("motion_asset_import", dict(source=name, credits=[WALK]), state="cancelled")
        self.assertEqual(credits.now(), [])

    def test_verified_editor_reports_can_be_used_with_their_credits(self):
        job = self.home/"jobs"/("d"*32)
        job.mkdir()
        report = dict(project="test", asset="Ruyi_"+job.name, tracks=22, frames=30, targetRig=dict(profile="body"), bytes=100, sha256="a"*64)
        plugin.save(job/"editor.json", report)
        source = "jobs/"+job.name+"/editor.json"
        item = dict(path=source, type="editor.report", **link.fingerprint(job, source))
        manifest = link.credited(job, dict(operation="motion_editor_import", schema=link.SCHEMA, profile="motion", editor=report, artifacts=[item]), [dict(author="A")])
        status = dict(id=job.name, state="done", rlink=manifest, files=[row["path"] for row in manifest["artifacts"]])
        plugin.save(job/"status.json", status)
        plugin.save(job/"delivery.json", dict(sha256=link.delivery_digest(status)))
        args = dict(project="test", actions=[dict(name=n, asset=report["asset"], source=source) for n in ("one", "two")])
        with patch.object(motion_editor, "check_asset"):
            bound = motion_editor.bound_actions(args, {source: item["sha256"]}, self.home, dict(engine="godot", write=True, rig=dict(profile="body")))
        self.assertEqual(len(bound), 2)
        (job/"editor.json").write_text("{}", "utf8")
        with self.assertRaisesRegex(ValueError, "no longer match"):
            credits.of(self.home, source)

    def test_a_scene_has_those_of_all_its_people(self):
        jobs = [self.run_job("motion_asset_import", dict(source=self.file(f"{who}.ruyi.json", acted(STEPS)), credits=[dict(author=who)]))[0] for who in ("Ann", "Ben")]
        job, status = self.run_job("motion_scene", dict(performers={who: dict(source=self.source(one), place=dict(position=[k, 0., 0.])) for k, (who, one) in enumerate(zip("ab", jobs))}))
        self.assertEqual([row["author"] for row in status["rlink"]["credits"]], ["Ann", "Ben"])
        self.assertEqual(plugin.read(job/"scene.json")["credits"], status["rlink"]["credits"])
        self.assertTrue((job/"CREDITS.txt").is_file())

    def test_without_credits_nothing_is_new(self):
        job, status = self.run_job("motion_asset_import", dict(source=self.file("walk.ruyi.json", acted(STEPS)), glb=True))
        self.assertNotIn("credits", status["result"])
        self.assertNotIn("credits", status["rlink"])
        self.assertFalse((job/"CREDITS.txt").exists())
        self.assertNotIn("copyright", motion_glb.read((job/"motion.glb").read_bytes())[0]["asset"])

    def test_the_line_of_a_foreign_glb_is_read(self):
        doc = json.dumps(dict(asset=dict(version="2.0", copyright="2021 Some Studio"))).encode()
        doc += b" "*(-len(doc) % 4)
        (self.home/"inbox/hero.glb").write_bytes(struct.pack("<4sIII4s", b"glTF", 2, 20+len(doc), len(doc), b"JSON")+doc)
        data = plugin.read(self.home/self.file("sample.ruyi.json", acted(STEPS)))
        data["meta"] = {}
        with patch("motion_asset._blender", return_value=data):
            job, status = self.run_job("motion_asset_import", dict(source="inbox/hero.glb"))
        self.assertEqual(status["rlink"]["credits"], [dict(author="2021 Some Studio", changes=[credits.DONE["motion_asset_import"]])])
        self.assertNotIn('"0"', (job/"CREDITS.txt").read_text("utf8"))

    def test_more_than_24_credits_survive_another_job(self):
        names = []
        for k in range(4):
            name = self.file(f"{k}.ruyi.json", acted(STEPS))
            plugin.save(self.home/(name+".credits.json"), [dict(title=f"Take {k}.{i}") for i in range(8)])
            names.append(self.source(self.run_job("motion_asset_import", dict(source=name))[0]))
        job, status = self.run_job("motion_compose", dict(clips=[dict(source=s) for s in names], blendFrames=5, blender=False))
        self.assertEqual(len(status["rlink"]["credits"]), 32)
        self.assertEqual((job/"CREDITS.txt").read_text("utf8").count("Take "), 32)
        self.assertEqual(credits.of(self.home, self.source(job)), status["rlink"]["credits"])

    def test_a_list_that_cannot_be_read_stops_the_job_before_it_begins(self):
        name = self.file("walk.ruyi.json", acted(STEPS))
        (self.home/(name+".credits.json")).write_text("{", "utf8")
        with self.assertRaisesRegex(ValueError, "must not get lost"):
            plugin.call("motion_asset_import", dict(source=name))
        self.assertEqual(list((self.home/"jobs").iterdir()), [])
        for bad in (dict(credits=[dict(license="CC0")]), dict(credits=[]), dict(credits=[dict(author="")]), dict(credits=[dict(author="A", mail="a@b")])):
            with self.assertRaises(ValidationError):
                validate(dict(source=name, **bad), plugin.TOOLS["motion_asset_import"]["inputSchema"])

    def test_two_of_one_work_are_one(self):
        rows = credits.merged([dict(author="A", changes=["x"])], [dict(author="a", changes=["y", "x"])], [dict(author="A", title="T")])
        self.assertEqual(rows, [dict(author="A", title="T", changes=["x", "y"])])
        self.assertEqual(credits.merged([dict(author=WALK["author"], title=WALK["title"])], credits.clean([WALK])), credits.clean([WALK]))
        self.assertEqual(len(credits.merged([dict(author="A", title="X"), dict(author="A", title="Y")])), 2)
        self.assertEqual(credits.clean([dict(author="A\nB\u0000 C")]), [dict(author="A B C")])


if __name__ == "__main__":
    unittest.main()
