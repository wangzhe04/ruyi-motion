"""The shipped examples of the first published 2.1.0 (commit 8ec24e3), byte for byte. Whoever wrote a request then sends the same words
today, so these copies are never edited to fit the engine. The examples in guide/examples are the ones that may improve."""
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from jsonschema import validate

import engine
import motion_keys
import motion_readback
import plugin

FOLDER = Path(__file__).with_name("published")
# What the published engine delivered for these requests has the same faults: its own files, measured with the checks of today, show them at the
# same frames and about as deep. It looked at round limbs and whole frames only. The motion has not become worse, the look at it has become sharper, and
# such a fault is told and not waved through. Every other fault in an old request is one of the engine. guide/examples has these two repaired.
SEEN_NOW = {
    "get-on-bicycle": (r"right-leg is 0\.04 m inside 'saddle' at frame 51 ", r"right-hand is 0\.0[57] m inside 'saddle' at frame 4 "),
    # Since 2.1.1 a hand on a door leaf has 2 cm and not 5. The fingers pass through its upper edge between two frames.
    "enter-driver-seat-car": (r"The right foot is 0\.0[34] m inside the left thigh at frame 9[5-7] ", r"left-hand is 0\.0[56] m inside 'door-leaf' at frame 7[23] ")}


class PublishedTests(unittest.TestCase):
    def test_every_request_of_the_published_examples_still_passes(self):
        names = sorted(path.stem for path in FOLDER.glob("*.json"))
        self.assertEqual(len(names), 6)
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp).resolve()
            with patch.object(plugin, "HOME", home), patch.object(engine, "HOME", home):
                for k, name in enumerate(names):
                    with self.subTest(name):
                        request = json.loads((FOLDER/(name+".json")).read_text("utf8"))["request"]
                        validate(request, plugin.TOOLS["motion_keyframe"]["inputSchema"])
                        args = motion_keys.prepared(plugin.typed_arguments(request, plugin.TOOLS["motion_keyframe"]["inputSchema"]))
                        motion_keys.validate(args)
                        job = home/"jobs"/f"{k:032x}"
                        job.mkdir(parents=True)
                        keys = motion_keys.keyframe(job, args, lambda stage: None)["keys"]
                        self.assertFalse([row for row in (*keys["targets"], *keys["contacts"]) if not row["passed"]])
                        if not keys["passed"]:
                            failing = [text for text in keys["warnings"] if text.endswith(motion_readback.FAILS)]+motion_readback.warn(keys.get("clearance", []))
                            self.assertTrue(failing, keys["warnings"])
                            self.assertFalse([text for text in failing if not any(re.match(known, text) for known in SEEN_NOW.get(name, ()))])


if __name__ == "__main__":
    unittest.main()
