"""Local package contract. No model, installed registration or network access."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from runtime_payload import RUNTIME, version

HERE = Path(__file__).resolve().parent


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class Distribution(unittest.TestCase):
    def test_runtime_is_complete_and_source_only(self):
        self.assertEqual(version(), "2.0.0")
        self.assertEqual(len(RUNTIME), len(set(s.lower() for s in RUNTIME)))
        names = {p.stem: p.name for p in HERE.glob("*.py")}
        for entry in RUNTIME:
            file = HERE / entry
            self.assertEqual(file.name, entry)
            self.assertTrue(file.is_file() and not file.is_symlink(), entry)
            self.assertIn(file.suffix, (".py", ".gd", ".txt", ".md"))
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
