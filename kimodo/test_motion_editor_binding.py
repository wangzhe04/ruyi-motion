"""Validate both loading directions between Godot builds, including an unbound negative control."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from verify_motion_five import BASE, HIDDEN, check_engine

EDITORS = [Path(v) for name in ("RUYI_TEST_GODOT", "RUYI_TEST_GODOT_SECONDARY") if (v := os.getenv(name))]


@unittest.skipUnless(EDITORS, "Set RUYI_TEST_GODOT and optionally RUYI_TEST_GODOT_SECONDARY")
class BindingTests(unittest.TestCase):
    def test_serialized_and_live_mesh_binding(self):
        checks = ["--script", BASE / "test_motion_editor_binding.gd"]
        for author in EDITORS:
            with tempfile.TemporaryDirectory() as temp:
                stage = Path(temp)
                (stage / "project.godot").write_text("config_version=5\n[threading]\nworker_pool/max_threads=1\n")
                subprocess.run([author, "--headless", "--path", stage, "--script",
                                BASE / "test_motion_editor_character.gd"], cwd=stage,
                               creationflags=HIDDEN, timeout=60, check=True)
                path = stage / "Walker.tscn"
                raw = path.read_text("utf8")
                expected = 'skeleton = NodePath("../../CharacterRig")'
                self.assertEqual(raw.count(expected), 1)
                for reader in EDITORS:
                    with self.subTest(author=author.name, reader=reader.name):
                        path.write_text(raw, "utf8")
                        check_engine(reader, stage, checks, "Character skin binding verified")
                        path.write_text(raw.replace(expected, 'skeleton = NodePath("")'), "utf8")
                        with self.assertRaisesRegex(ValueError, "no active skin binding"):
                            check_engine(reader, stage, checks, "Character skin binding verified")
