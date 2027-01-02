"""Motion worker resource ownership and preflight, without torch or CUDA."""
import ctypes
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import engine
import ruyi_compute as compute


class MotionGPU(unittest.TestCase):
    def setUp(self):
        area = tempfile.TemporaryDirectory()
        self.addCleanup(area.cleanup)
        self.cuda = Mock()
        self.cuda.is_available.return_value = True
        self.cuda.mem_get_info.return_value = 12000 << 20, 16000 << 20
        for item in (patch.dict(os.environ, RUYI_COMPUTE_HOME=area.name, RUYI_GPU_RESERVE_MIB="512",
                                RUYI_MOTION_ESTIMATE_MIB="2048", TEXT_ENCODER_DEVICE="cuda"),
                     patch.dict(sys.modules, torch=Mock(cuda=self.cuda))):
            item.start()
            self.addCleanup(item.stop)

    def test_auto_falls_back_to_cpu_encoder(self):
        result = engine.run_model({}, print, lambda device: {"active": compute.snapshot()["owner"]})
        self.assertEqual(result["active"], "motion")
        self.assertEqual(result["compute"]["encoderFallback"], "cpu")
        self.assertEqual(result["compute"]["device"], "cuda")
        self.assertTrue(result["compute"]["fits"])
        self.cuda.empty_cache.assert_called_once()
        self.assertEqual(compute.snapshot()["state"], "idle")

    def test_drawing_budgets_one_layer_beside_the_motion_model(self):
        for free, bf16, expected in ((4608, True, "cuda"), (4607, True, "cpu"), (12000, False, "cpu")):
            with self.subTest(free=free, bf16=bf16):
                os.environ["TEXT_ENCODER_DEVICE"] = "cuda"
                self.cuda.mem_get_info.return_value = free << 20, 16000 << 20
                self.cuda.is_bf16_supported.return_value = bf16
                args = dict(device="cuda", segments=[dict(text="Walk.")])
                result = engine.run_model(args, print, lambda device: {})["compute"]
                self.assertEqual(result["device"], "cuda")
                self.assertEqual(result["encoder"], expected)
                self.assertEqual(result["estimateMiB"], 4096 if expected == "cuda" else 2048)

    def test_vram_limit_fails_before_load(self):
        self.cuda.mem_get_info.return_value = 1600 << 20, 16000 << 20
        with self.assertRaisesRegex(RuntimeError, "GPU preflight"):
            engine.run_model({}, print, lambda device: self.fail())
        self.assertEqual(compute.snapshot()["state"], "idle")

    def test_what_another_program_holds_counts(self):
        """On Windows torch does not see it (measured: 15019 MiB by torch, 10969 by the driver). Invented readings."""
        class Library:
            def __getattr__(self, name):
                def call(*args):
                    if name == "nvmlDeviceGetCount_v2":
                        args[0]._obj.value = 1
                    if name == "nvmlDeviceGetMemoryInfo":
                        args[1]._obj.free, args[1]._obj.total = 1800 << 20, 16303 << 20
                    return 0
                return call
        self.cuda.mem_get_info.return_value = 12000 << 20, 16303 << 20
        sys.modules["torch"].version.cuda, sys.modules["torch"].version.hip = "12.8", None
        loader = "WinDLL" if os.name == "nt" else "CDLL"
        with patch.object(compute, "_card", None, create=True), patch.object(ctypes, loader, lambda path: Library()), \
                self.assertRaisesRegex(RuntimeError, "1800 MiB free"):
            engine.run_model({}, print, lambda device: self.fail())
        self.assertEqual(compute.snapshot()["state"], "idle")

    def test_a_driver_that_fails_does_not_cost_the_reading_of_torch(self):
        """It raises instead of returning an error number. Then the job was refused with "None MiB free"."""
        self.cuda.mem_get_info.return_value = 12000 << 20, 16303 << 20
        sys.modules["torch"].version.cuda, sys.modules["torch"].version.hip = "12.8", None
        for where in ("_whole_card", "card_free_mib"):
            with self.subTest(where), patch.object(compute, where, side_effect=OSError("access violation")):
                self.assertEqual((compute.preflight(sys.modules["torch"], 2048)["freeMiB"], compute.preflight(sys.modules["torch"], 2048)["fits"]), (12000, True))

    def test_cpu_bypasses_queue_even_when_gpu_busy(self):
        ticket = compute.Lease("asr").acquire(1)
        self.addCleanup(ticket.release)
        result = engine.run_model({"device": "cpu"}, print, lambda device: {})
        self.assertEqual(result["compute"]["device"], "cpu")
        self.assertEqual(result["compute"]["encoder"], "cpu")
        self.cuda.mem_get_info.assert_not_called()
        self.assertEqual(compute.snapshot()["owner"], "asr")

    def test_cancel_before_load(self):
        ticket = compute.Lease("asr").acquire(1)
        self.addCleanup(ticket.release)
        with self.assertRaises(InterruptedError):
            engine.run_model({}, Mock(side_effect=InterruptedError), lambda device: self.fail())
        self.assertEqual(compute.snapshot()["waiting"], 0)
        self.assertEqual(compute.snapshot()["owner"], "asr")


class QueueFolder(unittest.TestCase):
    """A folder that only its maker may open shuts the same person out when the maker was a run as administrator."""

    def setUp(self):
        area = tempfile.TemporaryDirectory()
        self.addCleanup(area.cleanup)
        self.area = Path(area.name)/"plain"
        os.mkdir(self.area)

    @unittest.skipUnless(os.name == "nt", "access lists of Windows")
    def test_it_has_the_rights_of_the_folder_around_it(self):
        def rights(folder):
            # The name alone, because the output has the code page of the console and the whole path may not fit into it.
            return subprocess.run(["icacls", folder.name], cwd=folder.parent, capture_output=True, check=True).stdout.replace(folder.name.encode(), b"").split()
        os.mkdir(self.area/"plain")
        with compute._gate(self.area/"queue"):
            pass
        self.assertEqual(rights(self.area/"queue"), rights(self.area/"plain"))

    @unittest.skipUnless(os.name == "nt", "a run as administrator on Windows")
    def test_a_refusal_says_what_to_do(self):
        with patch.object(compute.os, "open", side_effect=PermissionError(13, "Permission denied")), self.assertRaisesRegex(PermissionError, "ran as administrator.*delete that folder") as caught:
            with compute._gate(self.area/"queue"):
                self.fail()
        self.assertIn(str(self.area/"queue"), str(caught.exception))

    def test_a_link_is_still_refused_as_one(self):
        with patch.object(compute, "_check", side_effect=PermissionError("GPU queue must be private and not a link")), self.assertRaisesRegex(PermissionError, "not a link"):
            with compute._gate(self.area/"queue"):
                self.fail()


if __name__ == "__main__":
    unittest.main()
