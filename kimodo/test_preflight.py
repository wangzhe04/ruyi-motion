"""What is said before anything starts, and the address of the timeline."""
import ast
import contextlib
import io
import json
import os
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

    def test_another_copy_that_is_still_registered_is_named_before_anything_is_downloaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            old, new, registry = Path(tmp)/"Old/RuyiMotion", Path(tmp)/"New/RuyiMotion", Path(tmp)/"registry/components"
            (old/"runtime").mkdir(parents=True)
            registry.mkdir(parents=True)
            write = lambda folder: (registry/"kimodo.json").write_text(json.dumps(dict(run=dict(command=str(folder/"runtime/python.exe")))), "utf-8-sig")  # noqa: E731
            with patch.dict(os.environ, RUYI_TOOLBOX_HOME=str(registry.parent)):
                self.assertIsNone(preflight.occupied(new))
                write(old)
                self.assertIsNone(preflight.occupied(new))                          # That folder is gone.
                (old/"runtime/python.exe").touch()
                for text in preflight.occupied(new):
                    self.assertIn(str(old), text)
                    self.assertIn("Unregister.cmd", text)
                self.assertIsNone(preflight.occupied(old))                          # It is this one.
                if sys.platform == "win32":
                    import _winapi
                    _winapi.CreateJunction(str(old.parent), str(Path(tmp)/"Other name"))
                    other = Path(tmp)/"Other name/RuyiMotion"
                    self.assertIsNone(preflight.occupied(other))                    # So is this, by another name.
                    import install
                    with patch.object(install, "REGISTRY", registry), patch.object(sys, "executable", str(other/"runtime/python.exe")), contextlib.redirect_stdout(io.StringIO()):
                        install.register(remove=True)
                    self.assertFalse((registry/"kimodo.json").exists())             # And it can take itself back by either.
                    write(old)
                # The registration says it, too, and before it has checked gigabytes of models.
                import install
                with patch.object(install, "BASE", new), patch.object(install, "REGISTRY", registry), patch.object(install, "selfcheck", side_effect=AssertionError("too late")), \
                        self.assertRaisesRegex(SystemExit, "Unregister.cmd"):
                    install.register()
                for broken in ("", "{}", "[]", '{"run": 5}'):
                    (registry/"kimodo.json").write_text(broken, "utf8")
                    self.assertIsNone(preflight.occupied(new))

    @unittest.skipUnless(sys.platform == "win32", "asks Windows")
    def test_the_version_of_a_system_library_is_read(self):
        self.assertGreaterEqual(preflight.version("kernel32.dll"), (6, 0))
        self.assertEqual(preflight.version("no-such-library.dll"), (0, 0))


class RegistrationTests(unittest.TestCase):
    """What the two components say about themselves to a workbench."""

    def said(self, *models):
        import install
        with patch.object(install, "MODELS", list(models)), patch.object(install, "ready_models", return_value=list(models)):
            return {item["id"]: item for _, item in install.entries()}

    def test_the_statement_fits_the_contract_of_the_workbench(self):
        rows = self.said("Kimodo-SOMA-RP-v1.2", "Kimodo-SMPLX-RP-v1")
        self.assertEqual(set(rows), {"kimodo", "motion-reference"})
        old = {"schema", "id", "kind", "name", "version", "run", "registeredAt"}
        self.assertEqual(set(rows["kimodo"]), old | {"mcp", "storesText", "sendsOut", "needs", "licences", "triggers", "rules", "readOnly"})
        self.assertEqual(set(rows["motion-reference"]), old | {"protocol", "storesText", "sendsOut", "licences"})
        # A workbench version here would stop the whole engine in every older Ruyi.
        self.assertEqual(rows["kimodo"]["needs"], dict(contract=[1, 1]))
        for item in rows.values():
            self.assertEqual((item["storesText"], item["sendsOut"]), (True, False))
            # As install.py writes it. A larger file counts as not installed in every workbench.
            self.assertLess(len(json.dumps(item, ensure_ascii=False, indent=2).encode()), 24*1024)
            self.assertEqual([row["part"] for row in item["licences"]].count("code"), 1)
            for row in item["licences"]:
                self.assertEqual(set(row), {"part", "name", "licence"})
                self.assertIn(row["part"], ("code", "library", "embedded", "weights"))
                # Longer texts are cut there.
                self.assertTrue(0 < len(row["name"]) <= 80 and 0 < len(row["licence"]) <= 160, row)

    def test_words_rules_and_reading_tools_keep_the_limits_of_the_workbench(self):
        """registration-v2 of the workbench. A field with a single fault is not used at all there."""
        import plugin
        item = self.said("Kimodo-SOMA-RP-v1.2")["kimodo"]
        calls, first = item["triggers"], item["triggers"]["first"]
        # One letter is enough in pairs only, where another word has to follow.
        lists = [(calls["words"], 64, 2), *([(first["words"], 64, 2)] if "words" in first else []), *((case["words"], 32, 2) for case in first["cases"]), *((pair[side], 12, 1) for pair in calls["pairs"] for side in ("first", "then"))]
        for words, most, least in lists:
            self.assertTrue(0 < len(words) <= most, words)
            self.assertEqual(len({word.lower() for word in words}), len(words), words)
            self.assertEqual([word for word in words if not least <= len(word) <= 32 or word != word.strip()], [])
        self.assertLessEqual(len(calls["pairs"]), 4)
        self.assertTrue(all(1 <= pair["within"] <= 40 for pair in calls["pairs"]))
        self.assertLessEqual(len(first["cases"]), 4)
        for tools in (first["tools"], *(case["tools"] for case in first["cases"])):
            self.assertLessEqual(len(tools), 8)
            self.assertLessEqual(set(tools), set(plugin.TOOLS))
        self.assertLessEqual(len(item["rules"]), 3)
        for tongue in ("zh", "en"):
            self.assertTrue(all(0 < len(rule[tongue]) <= 2000 and rule[tongue].isprintable() for rule in item["rules"]))
            self.assertLessEqual(sum(len(rule[tongue]) for rule in item["rules"]), 4000)
        self.assertLessEqual({rule["when"] for rule in item["rules"] if "when" in rule}, set(plugin.TOOLS))
        # Asking for the reading level is for tools that start nothing, stop nothing and need no card.
        roles = {name: plugin.TOOLS[name]["_meta"]["ruyi.hyperlink/tool"] for name in item["readOnly"]}
        self.assertEqual({row["role"] for row in roles.values()} | {row.get("gpu", False) for row in roles.values()}, {"info", "status", False})
        self.assertNotIn("motion_editor_inspect", item["readOnly"])      # It looks into the project of another program.

    def test_licences_name_only_the_models_that_are_there(self):
        weights = lambda *models: [row["name"].split()[0] for row in self.said(*models)["kimodo"]["licences"] if row["part"] == "weights"]  # noqa: E731
        self.assertEqual(weights(), [])
        self.assertEqual(set(self.said()), {"kimodo"})
        self.assertEqual(weights("Kimodo-G1-RP-v1"), ["Kimodo", "Meta"])
        self.assertEqual(weights("Kimodo-G1-RP-v1", "Kimodo-SMPLX-RP-v1"), ["Kimodo", "Kimodo-SMPLX-RP-v1", "Meta"])
        named = lambda *models: next((row["name"] for row in self.said(*models)["kimodo"]["licences"] if "Open Model" in row["licence"]), None)  # noqa: E731
        self.assertEqual([named(*models) for models in (("Kimodo-G1-RP-v1",), ("Kimodo-SOMA-RP-v1.2", "Kimodo-G1-RP-v1", "TMR-SOMA-RP-v1"), ("TMR-SOMA-RP-v1",), ("Kimodo-SMPLX-RP-v1",))], [
            "Kimodo for the G1 skeleton (NVIDIA)", "Kimodo for the SOMA and G1 skeletons, TMR (NVIDIA)", "TMR (NVIDIA)", None])
        for row in self.said("Kimodo-G1-RP-v1", "Kimodo-SMPLX-RP-v1")["kimodo"]["licences"]:
            self.assertEqual("Non-commercial" in row["licence"], "SMPLX" in row["name"])

    def test_nothing_that_runs_opens_a_connection(self):
        """sendsOut=false stands on this. The setup downloads, but it is no part of the component."""
        from runtime_payload import RUNTIME
        here = Path(preflight.__file__).resolve().parent
        files = [here/name for name in RUNTIME if name.endswith(".py") and name not in ("prepare_runtime.py", "install.py")]
        files += sorted((here.parent/"motion-reference/ruyi_motion_reference").glob("*.py"))
        self.assertGreater(len(files), 80)
        online = {"socket", "ssl", "http", "urllib.request", "ftplib", "smtplib", "requests", "httpx", "aiohttp", "websocket", "websockets", "huggingface_hub"}
        found = []
        for path in files:
            for node in ast.walk(ast.parse(path.read_text("utf8"))):
                names = [row.name for row in node.names] if isinstance(node, ast.Import) else [node.module, *(f"{node.module}.{row.name}" for row in node.names)] if isinstance(
                    node, ast.ImportFrom) and node.module else []
                found += [f"{path.name}: {name}" for name in names if name in online or name.split(".")[0] in online]
        self.assertEqual(found, [])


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
