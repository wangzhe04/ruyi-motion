"""Local, receipt-bound selection. All files and simulated jobs live under a new temporary root."""
import copy
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import motion_hyperlink as link
import verify_motion_five as five
from verify_motion_selection import SCHEMA, Selection, direct, parse_manifest


class SelectionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="Ruyi 选片 ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.studio = self.root / "studio"
        self.path = self.root / "selection.json"
        self.actions = []
        self.jobs = []
        for number, (operation, count) in enumerate((("kimodo_generate", 3), ("motion_compose", 1),
                                                     ("motion_loop", 1)), 1):
            job = self.studio / "jobs" / (str(number)*32)
            self.jobs.append(job)
            items = []
            for candidate in range(1, count+1):
                source = (job / f"{candidate:02}" if count > 1 else job) / "motion.npz"
                source.parent.mkdir(parents=True)
                name = five.NAMES[len(self.actions)]
                source.write_bytes(name.encode())
                item = dict(path=source.relative_to(self.studio).as_posix(), type="motion.clip", role="master",
                            frames=60, fps=30, joints=77, skeleton="somaskel77", up="Y", unit="m",
                            representation="local_rotation_matrices", fidelity="generated", sha256=five.digest(source),
                            bytes=source.stat().st_size)
                if count > 1:
                    item.update(candidate=candidate)
                items.append(item)
                self.actions.append(dict(name=name, path=item["path"], sha256=item["sha256"]))
            self.seal(job, dict(state="done", id=job.name, result=dict(samples=count),
                                files=[a["path"] for a in items], rlink=dict(schema=link.SCHEMA,
                                    operation=operation, profile="motion", artifacts=items, checks=[])))
        self.data = dict(schema=SCHEMA, actions=list(reversed(self.actions)))
        five.save(self.path, self.data)

    @staticmethod
    def seal(job, status):
        five.save(job / "status.json", status)
        five.save(job / "delivery.json", {"sha256": link.delivery_digest(status)})

    def select(self):
        return Selection(self.path, self.studio, five.NAMES)

    def test_ordered_mixed_selection_retains_evidence_without_local_paths(self):
        initial = five.snapshot(p for p in self.root.rglob("*") if p.is_file())
        self.path.write_bytes(b"\xef\xbb\xbf" + self.path.read_bytes())
        initial.update(five.snapshot([self.path]))
        selected = self.select()
        stage = self.root / "test"
        sources, facts = selected.stage(stage)
        self.assertEqual(list(sources), [f"inbox/{name}.npz" for name in five.NAMES])
        self.assertEqual([row["candidate"] for row in facts["selection"]["actions"]], [1, 2, 3, None, None])
        self.assertEqual(facts["selection"]["manifestSha256"], five.digest(self.path))
        self.assertNotIn("jobs/", json.dumps(facts))
        self.assertNotIn(self.root.name, json.dumps(facts, ensure_ascii=False))
        for path, expected in sources.items():
            self.assertEqual(five.digest(stage / "studio" / path), expected)
        self.assertEqual(initial, five.snapshot(initial))
        selected.check()

    def test_duplicate_or_extra_manifest_fields(self):
        raw = json.dumps(self.data)
        for invalid in (raw.replace('"name":', '"name": "x", "name":', 1),
                        raw.replace('"schema":', '"schema": "x", "schema":'),
                        json.dumps(dict(self.data, output="elsewhere")), json.dumps(dict(self.data, schema="v2")),
                        json.dumps(dict(self.data, actions=self.actions[:-1])), " " * 65537 + raw):
            with self.assertRaises(ValueError):
                parse_manifest(invalid.encode(), five.NAMES)

    def test_unknown_name_duplicate_action_duplicate_source_or_wrong_hash(self):
        for change in (dict(name="idle"), dict(name="Walk"), dict(path=self.actions[1]["path"]),
                       dict(source="guess"), dict(sha256="0"*64), dict(sha256="A"*64),
                       dict(sha256=["0"*64]), dict(sha256=self.actions[1]["sha256"])):
            rows = copy.deepcopy(self.actions)
            rows[0].update(change)
            five.save(self.path, dict(self.data, actions=rows))
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.select()

    def test_absolute_escape_and_noncanonical_master_paths_rejected_before_access(self):
        raw = self.actions[0]["path"]
        for value in ("/"+raw, "C:/"+raw, "D:"+raw, "//server/share/"+raw, "../"+raw, "./"+raw,
                      raw.replace("/", "\\"), raw.replace("jobs/", "jobs//"), raw + ":ads", raw + "\0",
                      raw.replace("/01/", "/../"), raw.replace("/01/", "/09/"), raw.replace("/01/", "/1/"),
                      raw.replace("/01/", "/001/"), raw.replace("motion.npz", "preview.mp4"), raw.upper()):
            rows = copy.deepcopy(self.actions)
            rows[0].update(path=value)
            with self.subTest(path=value), self.assertRaises(ValueError):
                parse_manifest(json.dumps(dict(self.data, actions=rows)).encode(), five.NAMES)

    def test_directory_indirection_refused(self):
        alias = self.root / "redirect"
        if sys.platform == "win32":
            import _winapi
            _winapi.CreateJunction(str(self.studio), str(alias))
        else:
            alias.symlink_to(self.studio, target_is_directory=True)
        with self.assertRaises(ValueError):
            direct(alias / self.actions[0]["path"])
        with self.assertRaises(ValueError):
            Selection(self.path, alias, five.NAMES)

    def test_missing_invalid_or_partial_receipt(self):
        job = self.jobs[0]
        stamp = job / "delivery.json"
        stamp.unlink()
        with self.assertRaises(OSError):
            self.select()
        five.save(stamp, dict(sha256="0"*64))
        with self.assertRaises(ValueError):
            self.select()
        data = json.loads((job / "status.json").read_text("utf8"))
        self.seal(job, dict(data, state="partial"))
        with self.assertRaises(ValueError):
            self.select()

    def test_candidate_identity_and_format_bound_even_with_fresh_stamp(self):
        job = self.jobs[0]
        data = json.loads((job / "status.json").read_text("utf8"))
        for change in (dict(candidate=2), dict(candidate=True), dict(role="proxy"), dict(fps=24),
                       dict(up="Z"), dict(unit="cm"), dict(frames=0), dict(joints=34, skeleton="g1skel34"),
                       dict(skeleton="smplx22"), dict(fidelity="other"), dict(representation="xyz")):
            invalid = copy.deepcopy(data)
            invalid["rlink"]["artifacts"][0].update(change)
            self.seal(job, invalid)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.select()

    def test_detects_changed_source_manifest_or_receipt_during_review(self):
        selected = self.select()
        for source in selected.frozen:
            original = source.read_bytes()
            source.write_bytes(original+b" ")
            with self.subTest(path=source.name), self.assertRaises(ValueError):
                selected.check()
            source.write_bytes(original)
            selected.check()

    def test_changed_bytes_during_copy_and_existing_inbox(self):
        selected = self.select()
        with patch("verify_motion_selection.shutil.copyfileobj", side_effect=lambda src, dest: dest.write(b"x")):
            with self.assertRaises(ValueError):
                selected.stage(self.root / "broken")
        existing = self.root / "old" / "studio" / "inbox" / "Idle.npz"
        existing.parent.mkdir(parents=True)
        existing.write_bytes(b"Keep")
        with self.assertRaises(FileExistsError):
            selected.stage(self.root / "old")
        self.assertEqual(existing.read_bytes(), b"Keep")
        with self.assertRaises(ValueError):
            selected.stage(self.studio / "forbidden")
        self.assertFalse((self.studio / "forbidden").exists())

    def rejected_cli(self, *args):
        argv = ["verify_motion_five.py", "--editor", sys.executable, *map(str, args)]
        with patch.object(sys, "argv", argv), patch.object(five, "produce") as launch:
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                five.main()
            launch.assert_not_called()

    def test_cli_rejects_output_aliases_and_incomplete_bindings_before_launch(self):
        options = ("--selection", self.path, "--source-root", self.studio)
        for target in (self.root, self.studio / "out", self.path, self.root / "child" / ".." / "out"):
            self.rejected_cli(*options, "--output", target)
        self.rejected_cli("--selection", self.path, "--output", self.root / "out")
        self.rejected_cli(*options, "--batch", self.jobs[0], "--output", self.root / "out")
        self.assertFalse((self.root / "out").exists())

    def test_cli_preserves_estimated_pose_restriction(self):
        job = self.jobs[0]
        data = json.loads((job / "status.json").read_text("utf8"))
        data["rlink"]["artifacts"][0].update(fidelity="contains_estimated_pose")
        self.seal(job, data)
        self.rejected_cli("--selection", self.path, "--source-root", self.studio, "--foot-lock", "--output",
                          self.root / "out")


if __name__ == "__main__":
    unittest.main()
