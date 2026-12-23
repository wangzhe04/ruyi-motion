"""Regression tests for the public release. No network or real weights needed."""
import hashlib
import json
import os
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import httpx

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "public"))
import prepare
from stage_models import manifest, stage


class PreparationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(tmp.name)
        self.root = Path(tmp.name)
        self.gated = self.root / "gated"
        patchers = [patch.object(prepare, "TOOLS", self.root), patch.object(prepare, "GATED", self.gated),
                    patch("huggingface_hub.get_token", return_value=None),
                    patch("huggingface_hub.hf_hub_download", side_effect=AssertionError("network access")),
                    patch("stage_models.subprocess.run", side_effect=AssertionError("network access"))]
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)
        self.data = b"fixture"
        self.spec = [len(self.data), hashlib.sha256(self.data).hexdigest()]
        self.model = "nvidia/Kimodo-SMPLX-RP-v1"
        self.lock = {self.model: dict(rev="v1", restricted=True, files={"model.safetensors": self.spec})}
        Path("models.json").write_text(json.dumps(self.lock), "utf8")

    def test_optional_import(self):
        self.assertEqual(prepare.select_models(), {})
        self.gated.mkdir()
        (self.gated / "token").write_text("ignored")
        file = self.gated / "model.safetensors"
        file.write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            prepare.select_models()
        file.write_bytes(self.data)
        self.assertEqual(prepare.select_models(), self.lock)
        self.assertFalse(list(Path("models").rglob("token")))
        self.gated.rename("removed")
        self.assertEqual(prepare.select_models(), self.lock)

    def test_the_installation_without_models_loads_no_weights_and_no_cuda(self):
        import contextlib
        import io
        base = self.root/"RuyiMotion"
        base.mkdir()
        client = base/"runtime/Lib/site-packages/viser/client/build"
        client.mkdir(parents=True)
        (client/"index.html").touch()
        with patch.multiple(prepare, BASE=base, RUNTIME=base/"runtime", PYTHON=base/"runtime/python.exe", SITE=base/"runtime/Lib/site-packages", ready=lambda here: None), \
                patch.object(prepare, "fetch") as fetch, patch.object(prepare.subprocess, "run") as run, patch.object(prepare, "select_models", side_effect=AssertionError("models")), \
                patch.object(prepare, "stage", side_effect=AssertionError("weights")), contextlib.redirect_stdout(io.StringIO()) as said:
            for arguments in (["light"], ["register", "light"]):
                with patch.object(sys, "argv", ["prepare.py", *arguments]):
                    prepare.main()
                self.assertEqual(json.loads((base/"models.json").read_text("utf8")), {})
                self.assertIn("READY, without models", said.getvalue())
            names = [str(part) for call in run.call_args_list for part in call.args[0]]
            self.assertTrue(any(name.endswith("requirements-light.txt") for name in names))
            self.assertFalse([name for name in names if name.endswith("requirements-win.txt") or "cu128" in name])
            (file, url, size, sha), = {call.args for call in fetch.call_args_list}
            self.assertEqual((file.name, url), ("torch-2.9.1+cpu-cp311-cp311-win_amd64.whl", "https://download-r2.pytorch.org/whl/cpu/torch-2.9.1%2Bcpu-cp311-cp311-win_amd64.whl"))
            self.assertLess(size, 200*1024**2)
            self.assertRegex(sha, "^[0-9a-f]{64}$")
            # A folder that has models keeps them.
            (base/"models/hub").mkdir(parents=True)
            (base/"models.json").write_text(json.dumps(self.lock), "utf8")
            with patch.object(sys, "argv", ["prepare.py", "light"]), self.assertRaisesRegex(SystemExit, "has models already"):
                prepare.main()
            self.assertEqual(json.loads((base/"models.json").read_text("utf8")), self.lock)

    def test_what_stops_the_engine_is_told_before_the_download(self):
        import contextlib
        import io
        import preflight
        lacks = ("缺少媒体组件", "The Media Feature Pack is missing")
        with patch.object(prepare, "BASE", self.root), patch.object(prepare, "fetch") as fetch, patch.object(prepare, "select_models", side_effect=InterruptedError) as models:
            for wrong in ("place", "writable"):
                with patch.object(preflight, wrong, return_value=lacks), self.assertRaisesRegex(SystemExit, "Media Feature Pack"):
                    prepare.main()
            fetch.assert_not_called()
            fine = dict(place=lambda base: None, writable=lambda base: None)
            with patch.multiple(preflight, **fine, system=lambda: lacks):
                # Install.cmd stops, and the file that the message may name is there by then.
                with patch.object(sys, "argv", ["prepare.py", "register"]), self.assertRaisesRegex(SystemExit, "Media Feature Pack"):
                    prepare.main()
                self.assertEqual([call.args[0].name for call in fetch.call_args_list], ["VC_redist.x64.exe"])
                models.assert_not_called()
                # Prepare.cmd may work for another computer, so it says so and goes on.
                with patch.object(sys, "argv", ["prepare.py"]), contextlib.redirect_stdout(io.StringIO()) as said, self.assertRaises(InterruptedError):
                    prepare.main()
                self.assertIn("Media Feature Pack", said.getvalue())
            with patch.multiple(preflight, **fine, system=lambda: None), patch.object(sys, "argv", ["prepare.py", "register"]), self.assertRaises(InterruptedError):
                prepare.main()

    def test_public_model_list(self):
        with patch.object(prepare, "TOOLS", SRC):
            entries = prepare.select_models()
        self.assertEqual(sum(name.startswith("nvidia/Kimodo-") for name in entries), 8)
        self.assertNotIn(self.model, entries)
        for _, spec, where in manifest(entries):
            if spec:
                self.assertTrue(where[0].startswith("https://"))

    def test_resume_verified_download(self):
        dest = self.root / "download.bin"
        dest.with_suffix(".bin.part").write_bytes(self.data)
        stage((dest, self.spec, ("https://example.invalid", dest.name)), False)
        self.assertEqual(dest.read_bytes(), self.data)

    def test_server_declines_resume(self):
        dest = self.root / "download.bin"
        part = self.root / "download.bin.part"
        for status, body in [(33, b"200"), (22, b"416")]:
            part.write_bytes(self.data[:3])

            def transfer(command, **kwargs):
                if "-C" in command:
                    return subprocess.CompletedProcess(command, status, stdout=body)
                self.assertFalse(part.exists())
                part.write_bytes(self.data)
                return subprocess.CompletedProcess(command, 0)

            with patch("stage_models.subprocess.run", side_effect=transfer) as run:
                stage((dest, self.spec, ("https://example.invalid", dest.name)), False)
                self.assertEqual(run.call_count, 2)
            self.assertEqual(dest.read_bytes(), self.data)
            dest.unlink()

    def test_a_lost_connection_goes_on(self):
        dest, part, where = self.root / "download.bin", self.root / "download.bin.part", ("https://example.invalid", "download.bin")
        sizes = iter(range(1, len(self.data)+1))

        def transfer(command, **kwargs):
            self.assertEqual("-C" in command, part.exists())
            got = next(sizes)
            part.write_bytes(self.data[:got])
            return subprocess.CompletedProcess(command, 0 if got == len(self.data) else 56, stdout=b"206")

        with patch("stage_models.subprocess.run", side_effect=transfer) as run, patch("stage_models.time.sleep"):
            stage((dest, self.spec, where), False)
            # More breaks than tries: each of them brought data.
            self.assertEqual(run.call_count, len(self.data))
        self.assertEqual(dest.read_bytes(), self.data)
        dest.unlink()
        # Nothing arrives, the server refuses, or it keeps refusing to resume while the connection keeps breaking.
        for start, codes, calls in ((b"", [56], 5), (self.data[:2], [28], 5), (self.data[:2], [22], 1), (self.data[:2], [33, 56], 5)):
            with self.subTest(codes=codes), patch("stage_models.time.sleep"):
                part.unlink(missing_ok=True)
                if start:
                    part.write_bytes(start)
                count = []

                def broken(command, **kwargs):
                    count.append(1)
                    code = codes[0] if "-C" in command or len(codes) == 1 else codes[1]
                    if code == 56 and len(codes) > 1:
                        part.write_bytes(self.data[:1])
                    return subprocess.CompletedProcess(command, code, stdout=b"")

                with patch("stage_models.subprocess.run", side_effect=broken), self.assertRaises(subprocess.CalledProcessError):
                    stage((dest, self.spec, where), False)
                self.assertEqual(len(count), calls)

    def test_signed_in_and_reuse(self):
        def download(**kwargs):
            self.assertIs(kwargs["token"], True)
            self.assertEqual(kwargs["endpoint"], "https://huggingface.co")
            self.assertEqual(kwargs["revision"], "v1")
            self.assertEqual(kwargs["repo_id"], self.model)
            dest = kwargs["local_dir"]
            dest.mkdir(parents=True)
            (dest / kwargs["filename"]).write_bytes(self.data)
            (dest / "token").write_text("never copy")

        with patch("huggingface_hub.get_token", return_value="fake"), \
                patch("huggingface_hub.hf_hub_download", side_effect=download) as hub:
            self.assertEqual(prepare.select_models(), self.lock)
            self.assertEqual(prepare.select_models(), self.lock)
            hub.assert_called_once()
        self.assertFalse(list(Path("models").rglob("token")))

    def test_denied_and_transient_errors(self):
        from huggingface_hub.errors import GatedRepoError
        denied = httpx.Response(403, request=httpx.Request("GET", "https://huggingface.co"))
        with patch("huggingface_hub.get_token", return_value="fake"), \
                patch("huggingface_hub.hf_hub_download", side_effect=GatedRepoError("denied", response=denied)) as hub:
            self.assertEqual(prepare.select_models(), {})
            hub.side_effect = TimeoutError("sensitive URL")
            with self.assertRaises(RuntimeError) as error:
                prepare.select_models()
            self.assertNotIn("sensitive", str(error.exception))

    def test_signed_redirect_and_resume(self):
        url = "https://huggingface.co/example"

        def handler(req):
            if str(req.url) == url:
                self.assertEqual(req.headers["Authorization"], "Bearer fake")
                return httpx.Response(302, headers={"Location": "https://cdn.example/download"})
            self.assertNotIn("Authorization", req.headers)
            self.assertEqual(req.headers["Range"], "bytes=0-6")
            return httpx.Response(206, headers={"Content-Range": "bytes 0-6/7"}, content=self.data)

        dest = self.root / "weight.safetensors"
        with patch("httpx.Client", return_value=httpx.Client(transport=httpx.MockTransport(handler))):
            prepare.fetch_weight(url, "fake", dest, *self.spec)
        self.assertEqual(dest.read_bytes(), self.data)
        (self.root / self.spec[1] / "0.part").write_bytes(self.data)
        with patch("httpx.Client") as client:
            prepare.fetch_weight(url, "fake", dest, *self.spec)
            client.return_value.__enter__.return_value.stream.assert_not_called()
        self.assertEqual(dest.read_bytes(), self.data)
        with self.assertRaises(ValueError):
            prepare.fetch_weight("https://example.invalid", "fake", dest, *self.spec)

    def test_denied_weight_or_missing_ranges(self):
        for status, error in [(403, prepare.HubAccessDenied), (200, prepare.RangeUnsupported)]:
            transport = httpx.MockTransport(lambda req: httpx.Response(status))
            with patch("httpx.Client", return_value=httpx.Client(transport=transport)):
                with self.assertRaises(error):
                    prepare.fetch_weight("https://huggingface.co/example", "fake", self.root / "file", *self.spec)


if __name__ == "__main__":
    unittest.main()
