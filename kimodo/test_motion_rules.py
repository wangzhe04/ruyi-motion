"""One table says by which numbers a motion is judged, and everybody reads it there."""
import hashlib
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import motion_interaction as judge
import motion_keys
import motion_rules as rules
import plugin
from runtime_payload import RUNTIME

HERE = Path(__file__).resolve().parent
SOURCES = {name: (HERE/name).read_text("utf8") for name in RUNTIME if name.endswith(".py")}


class Table(unittest.TestCase):
    def test_every_number_is_explained_and_somebody_reads_it(self):
        asked = {name for text in SOURCES.values() for name in re.findall(r'(?:rules\.at\(|")(\w+\.\w+)"', text) if name in rules.TABLE["values"]}
        self.assertEqual(asked, set(rules.TABLE["values"]))
        for name in {name for text in SOURCES.values() for name in re.findall(r'rules\.at\("([^"]+)"\)', text)}:
            self.assertIn(name, rules.TABLE["values"])
        for name, row in rules.TABLE["values"].items():
            with self.subTest(name=name):
                self.assertTrue(row["means"].endswith(".") and row["unit"] and row["for"])
                self.assertLessEqual(set(row["for"]), {"solver", "passed", "repair", "scores"})
                self.assertTrue(set(row.get("before", {})) <= {str(k) for k in range(1, rules.NOW)})
        self.assertEqual(set(rules.TABLE["versions"]), {str(k) for k in range(1, rules.NOW+1)})

    def test_the_limits_of_a_copied_film_stand_in_the_table_too(self):
        film, text = rules.TABLE["film"], SOURCES["motion_follow.py"]+SOURCES["motion_follow_room.py"]
        self.assertEqual(set(re.findall(r'"([a-zA-Z]+(?:\.[a-zA-Z]+)?)"', "".join(re.findall(r'limit\(([^()]*(?:\([^()]*\))?[^()]*)\)', text)))), set(film["values"]))
        for name, row in film["values"].items():
            with self.subTest(name=name):
                self.assertTrue(row["means"].endswith(".") and row["unit"])
                self.assertEqual(rules.film(name), row["value"])
        # Whoever changes one of them changes the number of the version as well, and this line.
        self.assertEqual((film["version"], rules.told()["version"], hashlib.sha256(json.dumps({name: row["value"] for name, row in sorted(film["values"].items())}).encode()).hexdigest()[:12]), (3, 61, "9cd6c69cd99b"))

    def test_every_finding_has_its_row_and_no_limit_stands_in_the_code(self):
        text = SOURCES["motion_interaction.py"]
        told = set(re.findall(r'find\("(\w+)", ', text)) | {"foot_slide", "foot_skate", "joint_*"} | {kind for kind, row in rules.FINDINGS.items() if "severity" in row or kind == "single_frame_pop"}
        self.assertEqual(told, set(rules.FINDINGS))
        for kind, row in rules.FINDINGS.items():
            with self.subTest(kind=kind):
                self.assertIn(row.category, rules.SCORE.categories)
                self.assertTrue(row.means.endswith("."))
        for severity in re.findall(r'find\((?:"\w+"|kind), (.*?), \(', text):
            self.assertNotRegex(re.sub(r'\[f?-?1?\]|speed\[f-1\]', "", severity), r"\d", severity)
        self.assertNotRegex(text, r"expected=\[\d*\.\d")

    def test_another_program_gets_the_same_score_from_the_table(self):
        table = json.loads((HERE/"motion_rules.json").read_text("utf8"))
        found = [dict(category="clearance", severity="error"), dict(category="clearance", severity="warning"), dict(category="joints", severity="note"), dict(category="joints", severity="note")]
        points = {name: 1. for name in ("clearance", "selfClipping", "joints", "support")}
        for row in found:
            points[row["category"]] *= 1-table["score"]["lost"][row["severity"]]
        points = {name: round(100*left) for name, left in points.items()}
        self.assertEqual(points, dict(clearance=55, selfClipping=100, joints=90, support=100))
        total = round(table["score"]["mean"]*sum(points.values())/len(points)+table["score"]["least"]*min(points.values()))

        class Scene:
            touches, declared = (), ()

            class stage:
                moving, objects, obstacles = {}, (), [1]
        mine, all_of = judge.scores(Scene, found)
        self.assertEqual({k: mine[k] for k in points}, points)
        self.assertEqual(mine["grip"], None)
        self.assertEqual(all_of, round(.6*sum(v for v in mine.values() if v is not None)/sum(v is not None for v in mine.values())+.4*55))
        self.assertLess(total, all_of)                          # Categories without a finding count with 100.

    def test_an_older_take_is_judged_by_the_numbers_of_its_time(self):
        self.assertEqual(rules.at("hand.onSurface"), .022)
        with rules.by(rules.OLD):
            self.assertEqual(rules.at("hand.onSurface"), .05)
            self.assertEqual(rules.at("hand.aroundBar"), .05)
        self.assertEqual([rules.of(keys) for keys in ({}, dict(interaction=dict(score=90)), dict(interaction=dict(score=90, scoreV2=80)), dict(rules=1), dict(rules=2))], [1, 1, 2, 1, 2])
        for wrong in (0, rules.NOW+1, 2., "2", True):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, "version"):
                rules.of(dict(rules=wrong))

    def test_a_report_and_the_engine_name_the_table(self):
        with tempfile.TemporaryDirectory() as home, patch.object(plugin, "HOME", Path(home)):
            for name in ("jobs", "inbox", "motions"):
                (Path(home)/name).mkdir()
            told = plugin.info()["rules"]
        self.assertEqual((told["version"], told["schema"], Path(told["file"])), (rules.NOW, "ruyi.motion.rules.v1", HERE/"motion_rules.json"))
        self.assertRegex(told["sha256"], "^[0-9a-f]{64}$")
        self.assertIn("motion_rules.json", RUNTIME)
        self.assertEqual((motion_keys.TARGET, motion_keys.PIN), (.02, .01))


if __name__ == "__main__":
    unittest.main()
