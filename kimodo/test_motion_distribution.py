"""Local package contract. No model, installed registration or network access."""
import ast
import base64
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import tomllib
import unittest
import zipfile

from runtime_payload import COMMANDS, RUNTIME, version

HERE = Path(__file__).resolve().parent


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class Distribution(unittest.TestCase):
    def test_only_the_reviewed_video_reference_wheel_can_replace_the_old_seed(self):
        build = module("motion_public", HERE / "public/build.py")
        project = tomllib.loads((build.REFERENCE / "pyproject.toml").read_text("utf8"))["project"]
        registry = ast.parse((HERE / "install.py").read_text("utf8"))
        versions = [ast.literal_eval(s.value) for s in registry.body if isinstance(s, ast.Assign)
                    and getattr(s.targets[0], "id", None) == "REFERENCE_VERSION"]
        self.assertEqual(versions, [project["version"]])
        self.assertIn("ruyi_motion_reference-" + project["version"] + "-py3-none-any.whl", build.WHEELS)
        self.assertFalse(any("reference-0.1.0" in name for name in build.WHEELS))
        info = "ruyi_motion_reference-" + project["version"] + ".dist-info/"
        files = {"ruyi_motion_reference/" + p.name: p.read_bytes()
                 for p in (build.REFERENCE / "ruyi_motion_reference").glob("*.py")}
        files[info + "WHEEL"] = b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        metadata = (f"Name: {project['name']}\nVersion: {project['version']}\n" +
                    "".join("Requires-Dist: " + dep + "\n" for dep in project["dependencies"]))
        files[info + "METADATA"] = metadata.encode()
        files[info + "licenses/LICENSE"] = (build.REFERENCE / "LICENSE").read_bytes()

        def build_wheel(changes=None, bad_record=False):
            data = io.BytesIO()
            with zipfile.ZipFile(data, "w") as z:
                lines = []
                for name, raw in {**files, **(changes or {})}.items():
                    z.writestr(name, raw)
                    digest = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=").decode("ascii")
                    lines.append(f"{name},sha256={digest},{len(raw)}\n")
                lines.append(info + "RECORD,,\n")
                z.writestr(info + "RECORD", "".join(lines[1:] if bad_record else lines))
            return data.getvalue()

        build.verify_reference(build_wheel())
        for overrides in ({"ruyi_motion_reference/identity.py": b"# stale"},
                          {"../escape.py": b""}, {"ruyi_motion_reference/.env": b""},
                          {info + "licenses/LICENSE": b"All rights reserved"},
                          {info + "METADATA": metadata.replace(project["version"], "0.1.0").encode()}):
            with self.assertRaises(ValueError):
                build.verify_reference(build_wheel(overrides))
        with self.assertRaises(ValueError):
            build.verify_reference(build_wheel(bad_record=True))
        del files[info + "licenses/LICENSE"]
        with self.assertRaises(ValueError):
            build.verify_reference(build_wheel())

    def test_no_name_is_given_twice_in_one_module(self):
        """A second function with the name of a first takes its place, for all who call the first."""
        twice = []
        for path in sorted(Path(__file__).parent.glob("*.py")):
            level = [(path.name, ast.parse(path.read_text(encoding="utf-8")))]
            while level:
                where, node = level.pop()
                names = [row.name for row in node.body if isinstance(row, (ast.FunctionDef, ast.ClassDef)) and not row.decorator_list]
                twice += [f"{where}: {name}" for name in set(names) if names.count(name) > 1]
                level += [(f"{where} {row.name}", row) for row in node.body if isinstance(row, ast.ClassDef)]
        self.assertEqual(twice, [])

    def test_runtime_is_complete_and_source_only(self):
        self.assertEqual(version(), "2.5.0-preview.1")
        for name in ("MOTION_2.md", "MOTION_2_EN.md", "public/Prepare.cmd"):
            self.assertIn("Motion Engine "+".".join(version().split(".")[:2]), (HERE/name).read_text("utf8")[:900], name)
        self.assertEqual(len(RUNTIME), len(set(s.lower() for s in RUNTIME)))
        self.assertIn("motion_library.py", RUNTIME)
        self.assertIn("motion_text.py", RUNTIME)
        # A pack that lies in the checkout stays out of the public package.
        self.assertFalse([entry for entry in RUNTIME if entry.startswith("library/")])
        names = {p.stem: p.name for p in HERE.glob("*.py")}
        for entry in RUNTIME:
            file = HERE / entry
            self.assertTrue(file.is_file() and not file.is_symlink(), entry)
            if entry.startswith("guide/"):
                self.assertRegex(entry, r"^guide/((actions|examples)/)?[a-z0-9-]+\.json$")
                json.loads(file.read_text("utf8"))
                continue
            self.assertEqual(file.name, entry)
            self.assertTrue(file.suffix in (".py", ".gd", ".txt", ".md") or entry in ("motion_rules.json", "motion_prices.json", "registration.json"), entry)
            if file.suffix != ".py":
                continue
            tree = ast.parse(file.read_text("utf8"))
            for node in ast.walk(tree):
                uses = []
                if isinstance(node, ast.Import):
                    uses = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    uses = [node.module]
                elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.endswith(".gd"):
                    self.assertIn(node.value, RUNTIME)
                for name in uses:
                    if name.split(".")[0] in names:
                        self.assertIn(names[name.split(".")[0]], RUNTIME, f"{entry}: {name}")
        for name in ("motion_quality.py", "motion_edit.py", "motion_editor_rig.gd", "motion_hyperlink.py"):
            self.assertIn(name, RUNTIME)
        self.assertNotIn("test_motion_editor_character.gd", RUNTIME)

    def test_no_module_of_the_engine_runs_in_the_process_of_blender(self):
        """bpy is GPL. What runs beside it is Apache-2.0, down to the last import, and stands in LICENSING.md. The engine talks to it through files."""
        free = set(re.findall(r"`(?:kimodo|acceptance)/(\w+)\.py`", "".join(line for line in (HERE.parent/"LICENSING.md").read_text("utf8").splitlines() if "| Apache-2.0" in line)))
        # motion-reference is Apache-2.0 as a whole.
        files = [path for path in HERE.parent.rglob("*.py") if path.relative_to(HERE.parent).parts[0] != "motion-reference"]
        own, blender, loads = {path.stem for path in files}, set(), {}
        for path in files:
            used = {name.split(".")[0] for node in ast.walk(ast.parse(path.read_text("utf8"))) for name in (
                [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) and not node.level else [])}
            loads[path.name] = used
            if "bpy" in used:
                blender.add(path.stem)
                self.assertIn(path.stem, free, "imports bpy")
                self.assertLessEqual(used & own, free, path.name)
        self.assertLessEqual({"bake", "motion_picture_blender", "motion_cast_picture_blender", "motion_cast_blend", "motion_editor_blender", "motion_asset_blender", "native_blender"}, blender)
        # And nothing of the engine takes one of them into its own process.
        self.assertEqual({name: used & blender for name, used in loads.items() if used & blender and Path(name).stem not in free and not name.startswith("test_")}, {})

    def test_the_installation_without_models_has_every_package_that_its_jobs_load(self):
        """Run in a process of its own, so that only what these jobs load is there."""
        script = """if True:
            import importlib.metadata, json, sys, tempfile
            from pathlib import Path
            import engine, plugin
            home = Path(tempfile.mkdtemp()).resolve()
            for name in ("jobs", "inbox", "motions"):
                (home/name).mkdir()
            plugin.HOME = engine.HOME = home
            made = f"jobs/{1:032x}/motion.npz"
            for number, tool, args in ((1, "motion_keyframe", dict(poses=[dict(frame=0), dict(frame=20)])), (2, "motion_analyze", dict(source=made, interaction={})), (3, "motion_loop", dict(source=made)),
                                       *((k, "kimodo_convert", dict(source=made, to=kind)) for k, kind in enumerate(("soma-bvh", "glb"), 4))):
                job = home/"jobs"/f"{number:032x}"
                job.mkdir()
                plugin.save(job/"request.json", dict(name=tool, args=args, expectedSources={}))
                plugin.save(job/"status.json", dict(id=job.name, state="running", stage="queued"))
                engine.work(job)
                status = plugin.read(job/"status.json")
                assert status["state"] == "done", (tool, args, status.get("error"))
            owners = importlib.metadata.packages_distributions()
            print(json.dumps(sorted({owner.lower().replace("_", "-").replace(".", "-") for name in list(sys.modules) if "." not in name for owner in owners.get(name, ())})))
        """
        done = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", script], cwd=HERE, capture_output=True, text=True, encoding="utf8", errors="replace", env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual(done.returncode, 0, done.stderr[-1500:])
        loaded = set(json.loads(done.stdout.strip().splitlines()[-1]))
        listed = {line.split("==")[0].strip().lower().replace("_", "-").replace(".", "-") for line in (HERE/"requirements-light.txt").read_text("utf8").splitlines() if "==" in line}
        self.assertLessEqual({"bvhio", "pyglm", "spatial-transform", "numpy"}, loaded)
        # These come as wheels of their own, and torch takes opt-einsum only where it is there.
        self.assertLessEqual(loaded-listed, {"opt-einsum", "torch", "kimodo", "viser", "py-soma-x", "motion-correction", "ruyi-motion-reference", "pip", "setuptools"})

    def test_nothing_that_may_not_be_passed_on_is_installed_or_packed(self):
        names = {line.split("==")[0].strip().lower() for line in (HERE/"requirements-win.txt").read_text("utf8").splitlines()}
        # smplx is for non-commercial research and may not be passed on, cholespy has GPL parts of CHOLMOD inside. Nothing here imports them.
        self.assertFalse(names & {"smplx", "cholespy"})
        for path in HERE.glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text("utf8"))):
                used = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) and not node.level else []
                self.assertFalse({name.split(".")[0] for name in used} & {"smplx", "cholespy"}, path.name)
        build = module("motion_public", HERE/"public/build.py")
        folder, info = "kimodo/assets/skeletons/smplx22/", "kimodo-1.0.0.dist-info/"
        inside = {folder+"beta.npy": b"shape", folder+"mean_hands.npy": b"hands", folder+"joints.p": b"joints", "kimodo/__init__.py": b"", info+"WHEEL": b"Wheel-Version: 1.0\n"}

        def wheel(files):
            data = io.BytesIO()
            with zipfile.ZipFile(data, "w") as z:
                for name, raw in files.items():
                    z.writestr(name, raw)
                z.writestr(info+"RECORD", "".join(f"{name},sha256=x,{len(raw)}\n" for name, raw in files.items())+info+"RECORD,,\n")
            return data.getvalue()
        for name in ("beta.npy", "mean_hands.npy"):
            with self.assertRaisesRegex(ValueError, name):
                build.public_wheel("kimodo", wheel({folder+name: b"x"}))
        clean = build.public_wheel("kimodo", build.without_body_data(wheel(inside)))
        with zipfile.ZipFile(io.BytesIO(clean)) as z:
            self.assertIsNone(z.testzip())
            listed = [line.split(",")[0] for line in z.read(info+"RECORD").decode().splitlines()]
            self.assertEqual(sorted(listed), sorted(z.namelist()))
            self.assertEqual(set(z.namelist()), {folder+"joints.p", "kimodo/__init__.py", info+"WHEEL", info+"RECORD"})
        plain = wheel({"viser/__init__.py": b""})
        self.assertIs(build.without_body_data(plain), plain)

    def test_the_guide_of_a_public_package_describes_the_public_package(self):
        for name in ("README.md", "README_EN.md"):
            text = (HERE/name).read_text("utf8")
            for gone in ("Setup.exe", "Motion.zip", "内部研究包", "internal research package"):
                self.assertNotIn(gone, text, name)
            for there in ("Install.cmd", "Prepare.cmd", "Register.cmd", "D:\\RM"):
                self.assertIn(there, text, name)

    def test_every_start_file_says_what_to_do_in_an_incomplete_folder(self):
        for name, script in COMMANDS.items():
            lines = script.splitlines()
            self.assertEqual(lines[2], 'if not exist "runtime\\python.exe" goto unpack', name)
            self.assertEqual("preflight.py" in script, name != "Unregister")            # Whoever moves the folder has to get rid of the old entry first.
            self.assertTrue("Prepare.cmd" in script and "chcp 65001" in script and lines[-1] == "exit /b 1", name)
        prepare = (HERE/"public/Prepare.cmd").read_text("utf8")
        self.assertLess(prepare.index("goto unpack"), prepare.index("tools\\uv.exe python install"))
        self.assertIn("tools\\prepare.py %REGISTER% %LIGHT% ||", prepare)                  # Install.cmd says there that the engine is to run here.
        # What is typed behind it, in any order. Only these four words count.
        for word in ("register", "light", "login", "unattended"):
            self.assertEqual(prepare.count(f'if /I "%%~A"=="{word}" set '), 1)

    @unittest.skipUnless(sys.platform == "win32", "runs cmd")
    def test_the_start_files_pass_on_what_is_to_be_installed(self):
        prepare = (HERE/"public/Prepare.cmd").read_text("utf8")
        # In place of uv something that writes down how it was called.
        script = prepare.replace("tools\\uv.exe python install --no-config --no-bin --no-registry 3.11.15 || goto fail", "rem").replace(
            'set "RUN=tools\\uv.exe run --no-config --no-project --managed-python --python 3.11.15 --with huggingface-hub==1.26.1"', 'set "RUN=call "%~dp0note.cmd""').replace(
            "RuyiMotion\\runtime\\python.exe -I -X utf8 RuyiMotion\\install.py register", 'call "%~dp0note.cmd" registered')
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home/"tools").mkdir()
            (home/"tools/uv.exe").touch()
            (home/"note.cmd").write_text('@echo %*>>"%~dp0said.txt"\r\n')
            for name, text in dict(Prepare=script, Install='@echo off\n"%~dp0Prepare.cmd" register', Light='@echo off\n"%~dp0Prepare.cmd" register light').items():
                (home/f"{name}.cmd").write_bytes(text.strip().replace("\r\n", "\n").replace("\n", "\r\n").encode("utf8")+b"\r\n")
            for call, told, about in ((["Install.cmd"], ["register", "registered"], b"about 32 GB"), (["Light.cmd"], ["register light", "registered"], b"about 1 GB"), (["Prepare.cmd", "light"], ["light"], b"about 1 GB"),
                                      (["Prepare.cmd", "LIGHT", "unattended"], ["light"], b"about 1 GB"), (["Prepare.cmd"], [""], b"about 32 GB")):
                (home/"said.txt").unlink(missing_ok=True)
                done = subprocess.run(["cmd", "/d", "/c", str(home/call[0]), *call[1:]], cwd=tmp, stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
                said = [line.strip().removeprefix("python -I -X utf8 -u tools\\prepare.py").strip() for line in (home/"said.txt").read_text("utf8").splitlines()]
                with self.subTest(call=call):
                    self.assertEqual((done.returncode, said), (0, told), done.stdout.decode("utf8", "replace"))
                    self.assertIn(about, done.stdout)

    @unittest.skipUnless(sys.platform == "win32", "runs cmd")
    def test_a_start_file_that_is_opened_from_a_network_path_says_so(self):
        with tempfile.TemporaryDirectory() as tmp:
            scripts = dict(COMMANDS, Prepare=(HERE/"public/Prepare.cmd").read_text("utf8"))
            for name, script in scripts.items():
                (Path(tmp)/f"{name}.cmd").write_bytes(script.replace("cd /d \"%~dp0\"", "cd /d \"%~dp0missing\"").strip().replace("\n", "\r\n").encode()+b"\r\n")
                done = subprocess.run(["cmd", "/d", "/c", str(Path(tmp)/f"{name}.cmd")], cwd=tmp, stdin=subprocess.DEVNULL, capture_output=True)
                self.assertEqual(done.returncode, 1, name)
                self.assertIn("This cannot run from a network path", done.stdout.decode("utf8", "replace"), name)

    @unittest.skipUnless(sys.platform == "win32", "runs cmd")
    def test_nobody_is_asked_for_a_key_where_nobody_sits(self):
        script = (HERE/"public/Prepare.cmd").read_text("utf8").replace("\r\n", "\n")
        with tempfile.TemporaryDirectory() as tmp:
            for text, last in ((script, b"run this file in the extracted folder."), (script.replace("cd /d \"%~dp0\"", "cd /d \"%~dp0missing\""), b"and run this again.")):
                (Path(tmp)/"Prepare.cmd").write_bytes(text.strip().replace("\n", "\r\n").encode("utf8")+b"\r\n")
                for words, quiet in ((("unattended",), True), (("light", "unattended"), True), (("light",), False), ((), False)):
                    done = subprocess.run(["cmd", "/d", "/c", str(Path(tmp)/"Prepare.cmd"), *words], cwd=tmp, stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
                    with self.subTest(words=words, last=last):
                        # What `pause` says comes after everything else.
                        self.assertEqual((done.returncode, done.stdout.rstrip().endswith(last)), (1, quiet), done.stdout[-300:])

    def test_unreviewed_seed_and_installed_tree_are_refused(self):
        motion = module("motion_public", HERE / "public/build.py")
        host = module("hyperlink_public", HERE.parent / "hyperlink/public/build.py")
        self.assertEqual(host.VERSION, version())
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            seed = root / "seed.zip"
            for filename in ("RuyiMotion/studio/jobs/proof.json", "tools/runtime/python.exe",
                             "tools/.env", "../outside", "tools/models/snapshot.pt", "tools/Gated/asset"):
                with zipfile.ZipFile(seed, "w") as z:
                    z.writestr("Prepare.cmd", "fixture")
                    z.writestr(filename, "fixture")
                with self.assertRaises(ValueError):
                    motion.verified_dependencies(seed)
                with zipfile.ZipFile(root / "out.zip", "w") as z, self.assertRaises(ValueError):
                    host.copy_zip(z, seed, "Online/Motion", ["Prepare.cmd"], set())

    def test_master_receipts_cannot_hide_auxiliary_files_or_omit_proof(self):
        import jsonschema
        schema = json.loads((HERE.parent / "docs/ruyi-hyperlink-v1.schema.json").read_text("utf8"))
        validator = jsonschema.Draft202012Validator(schema)
        validator.check_schema(schema)
        stamp = hashlib.sha256(b"sample").hexdigest()
        asset = dict(path="jobs/" + "2"*32 + "/01/motion.npz", type="motion.clip", role="master",
                     sha256=stamp, bytes=123, frames=60, fps=30, joints=77, candidate=1)
        receipt = dict(schema="ruyi.hyperlink.v1", profile="motion", operation="kimodo_generate", sources=[],
                       sourceHashes={}, artifacts=[asset], seams=[], checks=[dict(name="artifact_integrity", status="passed")])
        validator.validate(receipt)
        scoped = dict(receipt, scope="masters", originDigest=stamp, checks=receipt["checks"] + [
            dict(name="master_integrity", status="passed"), dict(name="auxiliary_integrity", status="not_verified")])
        validator.validate(scoped)
        for change in (lambda d: d.pop("originDigest"), lambda d: d.pop("scope"),
                       lambda d: d["checks"].pop(), lambda d: d["checks"][1].update(status="failed"),
                       lambda d: d["artifacts"][0].update(role="preview"), lambda d: d.update(artifacts=[]),
                       lambda d: d.update(operation="kimodo_review"),
                       lambda d: d["artifacts"][0].update(candidate=0),
                       lambda d: d["artifacts"][0].update(path="jobs/" + "2"*32 + "/script.py")):
            altered = copy.deepcopy(scoped)
            change(altered)
            self.assertFalse(validator.is_valid(altered), altered)


if __name__ == "__main__":
    unittest.main()
