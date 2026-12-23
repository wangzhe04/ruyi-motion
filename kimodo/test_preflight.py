"""What is said before anything starts, and the address of the timeline."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import preflight


class PreflightTests(unittest.TestCase):
    def test_a_folder_in_which_the_engine_cannot_work_is_named_first(self):
        for name, words in ((r"D:\动作引擎", "English letters"), (r"C:\Users\Zoë\RM", "English letters"), ("D:\\"+"x"*100, "too long")):
            with self.subTest(name):
                chinese, english = preflight.place(name)
                self.assertIn(r"D:\RM", chinese)
                self.assertIn(words, english)
                self.assertTrue(english.isascii())
        for name in (r"D:\RM\RuyiMotion", r"C:\Program Files\Ruyi Motion"):
            self.assertIsNone(preflight.place(name))
        # The path comes before everything else, because nothing else can be put right there.
        with patch.object(preflight, "system", side_effect=AssertionError):
            self.assertIn("English letters", preflight.problem(Path(r"D:\动作"))[1])

    def test_missing_files_and_missing_parts_of_windows_are_told_apart(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(preflight, "place", return_value=None):
            base = Path(tmp)
            with patch.object(preflight, "loads", return_value=False):
                self.assertIn("VC_redist.x64.exe", preflight.problem(base)[1])
            with patch.object(preflight, "loads", side_effect=lambda *names: "mfplat.dll" not in names), patch.object(preflight, "version", return_value=(14, 44)):
                self.assertIn("Media Feature Pack", preflight.problem(base)[1])
            with patch.object(preflight, "loads", return_value=True):
                with patch.object(preflight, "version", return_value=(14, 29)):
                    self.assertIn("too old", preflight.problem(base)[1])
                with patch.object(preflight, "version", return_value=(14, 44)):
                    self.assertIn("models.json", preflight.problem(base)[1])
                    (base/"models/hub").mkdir(parents=True)
                    for name in ("models.json", "plugin.py", "install.py"):
                        (base/name).touch()
                    self.assertIsNone(preflight.problem(base))
                    self.assertEqual(sorted(path.name for path in base.iterdir()), ["install.py", "models", "models.json", "plugin.py"])
                    # The installation without models has an empty list of them, and nothing is missing.
                    (base/"models/hub").rmdir()
                    self.assertIn("models/hub", preflight.problem(base)[1])
                    (base/"models.json").write_text("{}", "utf8")
                    self.assertIsNone(preflight.problem(base))
                    with patch.object(Path, "mkdir", side_effect=PermissionError):
                        self.assertIn("No permission", preflight.problem(base)[1])

    @unittest.skipUnless(sys.platform == "win32", "asks Windows")
    def test_the_version_of_a_system_library_is_read(self):
        self.assertGreaterEqual(preflight.version("kernel32.dll"), (6, 0))
        self.assertEqual(preflight.version("no-such-library.dll"), (0, 0))


class EditorTests(unittest.TestCase):
    def test_the_browser_goes_where_the_timeline_really_is(self):
        """Viser takes the next port when another program has 7860. The browser must not show that one."""
        import editor
        started, opened = [], []

        class Demo:
            def __init__(self, default_model_name):
                self.server = SimpleNamespace(get_port=lambda: 7863)

            def run(self):
                started.append(True)
        parts = {name: ModuleType(name) for name in ("kimodo", "kimodo.demo", "kimodo.model", "kimodo.model.registry", "kimodo.viz")}
        parts["kimodo.demo"].app = SimpleNamespace(Demo=Demo, Character=object)
        parts["kimodo.model.registry"].resolve_model_name = lambda name, kind: name
        parts["kimodo.viz"].viser_utils = SimpleNamespace(load_example_cases=lambda folder: {})
        parts.update({"imageio": ModuleType("imageio"), "imageio.v3": ModuleType("imageio.v3")})
        parts["imageio"].v3 = parts["imageio.v3"]
        with patch.dict(sys.modules, parts), patch.dict("os.environ"), patch.object(editor.webbrowser, "open", opened.append), contextlib.redirect_stdout(io.StringIO()) as said:
            __import__("os").environ.pop("RUYI_KIMODO_NO_BROWSER", None)
            editor.launch()
        self.assertEqual((opened, said.getvalue().strip(), started), (["http://127.0.0.1:7863/"], "http://127.0.0.1:7863/", [True]))
        self.assertIs(parts["imageio.v3"].imwrite, editor.film)

    def test_without_models_the_timeline_says_what_is_missing(self):
        import editor
        import plugin
        with patch.object(plugin, "MODELS", []), self.assertRaisesRegex(SystemExit, "Install.cmd"):
            editor.launch()

    def test_a_film_of_the_timeline_needs_no_library_of_ffmpeg_in_this_process(self):
        import editor
        frames = [np.full((64, 96, 3), k*8, np.uint8) for k in range(24)]
        # As Kimodo asks for it.
        made = editor.film("<bytes>", frames, extension=".mp4", fps=24., codec="h264", plugin="pyav")
        self.assertEqual(made[4:8], b"ftyp")
        self.assertGreater(len(made), 800)
        self.assertNotIn("av", sys.modules)
        self.assertNotRegex((Path(__file__).parent/"requirements-win.txt").read_text("utf8"), r"(?m)^av==")
        for wrong in (dict(extension=".gif"), dict(frames=[np.zeros((63, 95, 3), np.uint8)])):
            with self.subTest(**{k: str(type(v)) for k, v in wrong.items()}), self.assertRaisesRegex((ValueError, RuntimeError), "saves films as|not be encoded"):
                editor.film("<bytes>", **{"frames": frames, **wrong})


if __name__ == "__main__":
    unittest.main()
