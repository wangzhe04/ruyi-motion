"""Set RUYI_WORKBENCH_ZIP to a trusted 2.0 Workbench Full zip for the native JS bridge tests."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
import zipfile

import build
import workbench_motion as bridge


def fixture():
    files, modules = {}, []
    line = 1
    for file, anchors in bridge._rules():
        body = "".join("// " + before + "\n" for before, _ in anchors).encode()
        files["app/src/" + file] = body
        end = line + body.count(b"\n")
        modules.append(dict(file=file, startLine=line, endLine=end))
        line = end + 1
    files[bridge.SERVER] = b"\n".join(files.values())
    files[bridge.MODULES] = json.dumps(dict(modules=modules)).encode()
    files[bridge.BUILD] = json.dumps(dict(serverSha256=hashlib.sha256(files[bridge.SERVER]).hexdigest(),
                                          standaloneSha256="b"*64)).encode()
    return files


class WorkbenchMotion(unittest.TestCase):
    def test_zip_only_replaces_known_modules_and_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dest = Path(tmp) / "base.zip", Path(tmp) / "out.zip"
            original = fixture()
            with zipfile.ZipFile(src, "w") as z:
                for path, body in original.items():
                    z.writestr(path, body)
            with zipfile.ZipFile(dest, "w") as z:
                build.copy_zip(z, src, "Offline/Workbench", [bridge.SERVER], set())
            with zipfile.ZipFile(src) as z:
                self.assertEqual(z.read(bridge.SERVER), original[bridge.SERVER])
            with zipfile.ZipFile(dest) as z:
                upgraded = {name: z.read("Offline/Workbench/" + name) for name in original}
            self.assertEqual(upgraded[bridge.MODULES], original[bridge.MODULES])
            self.assertEqual(bridge.adapt(upgraded.__getitem__), {})
            meta = json.loads(upgraded[bridge.BUILD])
            self.assertEqual(meta["serverSha256"], hashlib.sha256(upgraded[bridge.SERVER]).hexdigest())
            self.assertEqual(meta["standaloneSha256"], "b"*64)
            for name in bridge.JOBS:
                self.assertIn(name.encode(), upgraded[bridge.SERVER])

    def test_reject_stale_and_mixed_inputs(self):
        files = fixture()
        for name, body in [(bridge.SERVER, b"unexpected"), (bridge.MODULES, b'{"modules":[]}')]:
            with self.assertRaises(ValueError):
                bridge.adapt({**files, name: body}.__getitem__)
        for replacement in (b"unsupported", b"motion_guide|motion_compose"):
            partial = {k: v.replace(b"|motion_compose)$", b"|" + replacement + b")$") for k, v in files.items()}
            with self.assertRaises(ValueError):
                bridge.adapt(partial.__getitem__)

    def test_a_manifest_without_line_numbers_is_as_good(self):
        files = fixture()
        modules = json.loads(files[bridge.MODULES])["modules"]
        bare = json.dumps(dict(modules=[dict(file=m["file"], note="what it is for") for m in modules])).encode()
        self.assertEqual(bridge.adapt({**files, bridge.MODULES: bare}.__getitem__), bridge.adapt(files.__getitem__))
        # The order and the server still have to fit, and numbers that are there have to be right.
        turned = json.dumps(dict(modules=[dict(file=m["file"]) for m in modules[::-1]])).encode()
        for wrong in ({bridge.MODULES: turned}, {bridge.MODULES: bare, bridge.SERVER: files[bridge.SERVER] + b"\n"},
                      {bridge.MODULES: json.dumps(dict(modules=[dict(modules[0], endLine=modules[0]["endLine"]+1), *modules[1:]])).encode()}):
            with self.assertRaises(ValueError):
                bridge.adapt({**files, **wrong}.__getitem__)

    def test_native_support_stays_as_it_is(self):
        files = fixture()
        guide = b"// const assetGuide = 1; args.query==='assets'"
        tools = " ".join(repr(name) for name in bridge.JOBS).encode()
        body = {"app/src/04k-hyperlink.js": guide + tools + b"\n", "app/src/04-permission-runtime.js": b"// " + tools + b"\n"}
        # Same rows as before, so the manifest stays valid.
        for name, text in body.items():
            files[name] = text + b"//\n" * (files[name].count(b"\n") - 1)
        order = ["app/src/" + m["file"] for m in json.loads(files[bridge.MODULES])["modules"]]
        files[bridge.SERVER] = b"\n".join(files[name] for name in order)
        self.assertEqual(bridge.adapt(files.__getitem__), {})
        # One tool missing: neither native nor a known older source.
        files["app/src/04-permission-runtime.js"] = files["app/src/04-permission-runtime.js"].replace(b"'motion_asset_ue'", b"'another_tool'")
        files[bridge.SERVER] = b"\n".join(files[name] for name in order)
        with self.assertRaises(ValueError):
            bridge.adapt(files.__getitem__)
        # A source with HyperLink modules reads the engine's own tool list. It names no tool in these places any more.
        name = "app/src/04ja-hyperlink-modules.js"
        for line, known in ((bridge.CONTRACT, True), ("const RUYI_HYPERLINK_CONTRACT = 2;", False)):
            files[name] = line.encode() + b"\n"
            modules, start = [], 1
            for path in [name, *order]:
                end = start + files[path].count(b"\n")
                modules.append(dict(file=path.rsplit("/", 1)[1], startLine=start, endLine=end))
                start = end + 1
            files[bridge.MODULES] = json.dumps(dict(modules=modules)).encode()
            files[bridge.SERVER] = b"\n".join(files[path] for path in [name, *order])
            if known:
                self.assertEqual(bridge.adapt(files.__getitem__), {})
            else:
                with self.assertRaises(ValueError):
                    bridge.adapt(files.__getitem__)

    def test_a_page_with_a_missing_script_is_noticed(self):
        page = {"app/public/js/a.js": b"import {b} from './b.js';\nconst c = () => import(\"../js/c.js\");", "app/public/js/b.js": b"// see import {d} from './d.js'\nexport const b = 1;"}
        for more, gone in (({}, ["app/public/js/c.js"]), ({"app/public/js/c.js": b""}, [])):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "page.zip"
                with zipfile.ZipFile(path, "w") as z:
                    for name, body in {**page, **more}.items():
                        z.writestr(name, body)
                with zipfile.ZipFile(path) as z:
                    self.assertEqual(bridge.absent(z), gone)

    @unittest.skipUnless(os.environ.get("RUYI_WORKBENCH_ZIP"), "provide trusted RUYI_WORKBENCH_ZIP")
    def test_real_bridge(self):
        with zipfile.ZipFile(os.environ["RUYI_WORKBENCH_ZIP"]) as z, tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            changes = bridge.archive_changes(z)
            modules = json.loads(z.read(bridge.MODULES))["modules"]
            names = [bridge.SERVER, bridge.MODULES, "app/build.js"] + ["app/src/"+m["file"] for m in modules]
            for name in names:
                path = stage / name
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(z.read(name))
            for name, body in bridge.adapt(lambda name: (stage / name).read_bytes()).items():
                (stage / name).write_bytes(body)
            for name in names:
                self.assertEqual((stage / name).read_bytes(), changes.get(name, z.read(name)))
            subprocess.run(["node", "app/build.js", "--check"], cwd=stage, check=True)


if __name__ == "__main__":
    unittest.main()
