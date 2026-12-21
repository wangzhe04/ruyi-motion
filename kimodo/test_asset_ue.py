"""UE reader contract tests. verify_asset_ue.py runs the native editor separately."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import motion_asset_ue as reader
import motion_asset_unreal as worker


class AssetUE(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.editor, self.project = self.base / "UnrealEditor-Cmd.exe", self.base / "A B.uproject"
        self.editor.touch()
        self.project.touch()
        self.path = self.base / "clip.ruyi.json"

    def invoke(self, **kwargs):
        return reader.invoke(self.editor, self.project, **dict(dict(assets=["/Game/Walk"], outputs=[self.path]), **kwargs))

    def test_root_axes_scale_yaw_wrap_and_cadence(self):
        import numpy as np
        from motion_asset_rig import ue_trajectory
        args = dict(rootMotion="travel", mapping=dict(hips="pelvis"), facing="auto", scale=2,
                    sourceForward=[0., -1., 0.], warnings=[])
        frames = [[[i, 1-i, 0, 0, 0, -np.sin(a), np.cos(a)]]
                  for i, a in enumerate(np.deg2rad([85, -90, -85]))]
        data = dict(meta=dict(format="ue"), parents=[-1], names=["root"], frames=frames, fps=15)
        actual = ue_trajectory(data, args, 5)
        np.testing.assert_allclose(actual, np.arange(5)[:, None]*[1, 1, np.pi/36])
        near = ue_trajectory(data, dict(args, sourceForward=[.0005, -1., 0.]), 5)
        np.testing.assert_array_equal(near, actual)
        for override in (dict(rootMotion="inPlace"), dict(facing="X"), dict(mapping=dict(hips="root"))):
            self.assertIsNone(ue_trajectory(data, dict(args, **override), 5))
        self.assertEqual(len(args["warnings"]), 1)
        self.assertIn("facing", args["warnings"][0])
        self.assertIsNone(ue_trajectory(dict(data, meta=dict(format="blend")), args, 5))

    def test_reject_before_launch(self):
        with patch.object(reader, "_command") as run:
            for name in ("/Game/A/../B", "/Game//A", "/Game/Root.A", "/Game", "/Engine/B", "Walk",
                         "/Game/assets\\B", "/Game/B\n", "/Game/B -script=x", "C:/foo.uasset"):
                with self.assertRaises(ValueError):
                    self.invoke(assets=[name])
            self.assertEqual(reader.asset_name("/Game/跑步/Run_01"), "/Game/跑步/Run_01")
            for bad in (dict(fps=0), dict(fps=float("nan")), dict(start=2, end=2), dict(start=-2),
                        dict(folder="/Game/Clips"), dict(outputs=[self.base / "a.txt"]),
                        dict(assets=["/Game/A", "/Game/B"], outputs=[self.path, self.path])):
                with self.assertRaises(ValueError):
                    self.invoke(**bad)
            self.path.write_text("existing")
            with self.assertRaises(ValueError):
                self.invoke()
            self.assertEqual(self.path.read_text(), "existing")
            run.assert_not_called()

    def test_only_publish_matching_response(self):
        def run(editor, project, root, request, progress):
            (root / "0.json").write_text("test", "utf8")
            return [dict(asset="/Game/Other")], False
        with patch.object(reader, "_command", run), self.assertRaises(RuntimeError):
            self.invoke()
        self.assertFalse(self.path.exists())

    def editor_says(self, error, response, folder=None):
        """The editor writes this response and then ends with this error."""
        def run(command, *, cwd, env, **options):
            self.env = env
            (cwd / "0.json").write_text("test", "utf8")
            if response is not None:
                (cwd / "response.json").write_text(response, "utf8")
            raise error
        self.path.unlink(missing_ok=True)
        with patch.object(reader.motion_child, "run", run):
            return self.invoke(**(dict(folder=folder, assets=(), outputs=()) if folder else {}))

    def test_a_noisy_project_keeps_its_complete_result(self):
        noisy = subprocess.CalledProcessError(1, "UE")
        good = json.dumps(dict(result=[dict(asset="/Game/Walk", warnings=["one"])]))
        row, = self.editor_says(noisy, good)
        self.assertEqual(self.path.read_text("utf8"), "test")
        self.assertEqual(row["warnings"][0], "one")
        self.assertIn("logged errors", row["warnings"][1])
        self.assertEqual(self.editor_says(noisy, '{"result": ["/Game/Walk"]}', folder="/Game"), ["/Game/Walk"])
        with self.assertRaisesRegex(ValueError, "no tracks"):
            self.editor_says(noisy, '{"error": "no tracks"}')
        for error, response in ((noisy, None), (noisy, good[:-9]), (noisy, "{}"), (noisy, "[]"),
                                (subprocess.TimeoutExpired("UE", 900), good)):
            with self.subTest(error=error, response=response), self.assertRaises(RuntimeError):
                self.editor_says(error, response)
            self.assertFalse(self.path.exists())

    def test_cancellation_is_no_editor_failure_and_secrets_stay_here(self):
        with patch.dict(os.environ, MY_API_KEY="1", UE_PYTHONPATH="x", PYTHONPATH="x", KEEP_ME="1"), \
                self.assertRaises(InterruptedError):
            self.editor_says(InterruptedError(), None)
        self.assertFalse(self.env.keys() & {"MY_API_KEY", "UE_PYTHONPATH", "PYTHONPATH"})
        self.assertTrue(self.env.keys() >= {"KEEP_ME", "RUYI_ASSET_UE_REQUEST", "RUYI_ASSET_UE_SCRIPT"})

    def test_frame_window(self):
        self.assertEqual(worker.sampling(45, 1.5, dict(start=0, end=None)), (30, 0, 46, 30, 46))
        self.assertEqual(worker.sampling(45, 1.5, dict(start=2, end=17, fps=60)), (30, 2, 17, 60, 29))
        self.assertEqual(worker.sampling(60, 1.001, dict(start=0, end=None))[4], 61)
        for end in (2, 47):
            with self.assertRaises(ValueError):
                worker.sampling(45, 1.5, dict(start=0, end=end))

    def test_reflection(self):
        def values(*v):
            return SimpleNamespace(to_tuple=lambda: v)
        t = SimpleNamespace(translation=values(150, 200, 50), rotation=values(.5, .5, .5, .5),
                            scale3d=values(1, 1, 1))
        self.assertEqual(worker.component(t), ([1.5, -2, .5, -.5, .5, -.5, .5], False))
        t.scale3d = values(1, 2, 1)
        self.assertTrue(worker.component(t)[1])
        for scale in (-1, 0, float("nan")):
            t.scale3d = values(1, scale, 1)
            with self.assertRaises(ValueError):
                worker.component(t)
