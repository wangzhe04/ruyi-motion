"""The words by which the workbench calls this engine, and the short rules that a model gets with it. dev/words.js tries the same sentences with the workbench's own code."""
import json
from pathlib import Path
import re
import unittest

import plugin

HERE = Path(__file__).resolve().parent
SAID = json.loads((HERE/"registration.json").read_text("utf8"))
TRIGGERS = SAID["triggers"]


def literal(word):
    """registration-v2: case does not count, and where a word begins or ends with a Latin letter or a digit no other one may touch that end."""
    edge = r"[A-Za-z\u00c0-\u024f0-9]"
    return (f"(?<!{edge})" if re.match(edge, word[0]) else "")+re.escape(word)+(f"(?!{edge})" if re.match(edge, word[-1]) else "")


def has(words, text):
    return re.search("|".join(map(literal, words)), text, re.I)


def called(text):
    return bool(has(TRIGGERS["words"], text) or any(
        re.search(f"(?:{'|'.join(map(literal, pair['first']))}).{{0,{pair['within']}}}(?:{'|'.join(map(literal, pair['then']))})", text, re.I) for pair in TRIGGERS["pairs"]))


def first(text):
    """The tools that stand ready when somebody says this."""
    row = TRIGGERS["first"]
    return next((case for case in row["cases"] if has(case["words"], text)), row)["tools"] if called(text) else []


class Words(unittest.TestCase):
    def test_words_in_context(self):
        for text in ("make the tests run faster", "have a dry run of the deployment", "别让客户抱怨交期", "a keyframedata file"):
            self.assertEqual(first(text), [], text)
        for text in ("keyframed", "retargets", "一个人抱着箱子", "Make the kid wave", "let the character sit", "jobs/abc/motion.npz"):
            self.assertIn("motion_keyframe", first(text), text)
        for text in ("脚滑怎么修", "the foot slides", "motion_compose"):
            self.assertEqual(first(text)[:1], ["motion_compose"], text)
        self.assertIn("motion_asset_import", first("motion_asset_import"))

    def test_people_do_not_have_to_say_motion(self):
        said = json.loads((HERE.parent/"dev/fixtures/sentences.json").read_text("utf8"))
        self.assertEqual([text for text in said["bench"] if not first(text)], [])
        self.assertGreaterEqual(sum(bool(first(text)) for text in said["asked"]), 50, "of 78")
        # A sentence about something else costs the contracts of four tools, once in a conversation.
        self.assertLessEqual(sum(bool(first(text)) for text in said["talk"]), 4, "of 85")

    def test_the_first_tools_fit_the_question(self):
        for text, tools in (("让他先坐下", ["motion_keyframe", "motion_compose", "kimodo_generate", "motion_guide"]),
                            ("这个人走路的时候脚在地上滑，帮我修一下", ["motion_compose", "motion_keyframe", "motion_loop", "motion_guide"]),
                            ("把 knight.fbx 里的 Walk 导进来", ["motion_asset_inspect", "motion_asset_import", "motion_compose", "motion_guide"]),
                            ("把这段动作导出成 glb", ["kimodo_convert", "motion_compose", "motion_keyframe", "kimodo_generate"]),
                            ("make a walk cycle", ["motion_keyframe", "kimodo_generate", "motion_loop", "motion_guide"]), ("把会议纪要整理成表格", [])):
            with self.subTest(text=text):
                self.assertEqual(first(text), tools)
        rows = [TRIGGERS["first"]["tools"], *(case["tools"] for case in TRIGGERS["first"]["cases"])]
        self.assertEqual(rows[0], list(plugin.TOOLS)[:4])      # The same four stand first in the list of the engine.
        for tools in rows:
            self.assertEqual((len(tools), set(tools)-set(plugin.TOOLS)), (4, set()))
            self.assertNotIn("kimodo_info", tools)
            self.assertNotIn("motion_plan", tools)


class Rules(unittest.TestCase):
    def test_they_are_short_and_name_tools_that_exist(self):
        self.assertEqual([rule.get("when") for rule in SAID["rules"]], [None, "motion_asset_inspect"])
        for tongue, most in (("zh", 400), ("en", 950)):
            self.assertLessEqual(sum(len(rule[tongue]) for rule in SAID["rules"]), most)
        for rule in SAID["rules"]:
            for tongue in ("zh", "en"):
                self.assertEqual(set(re.findall(r"\b(?:motion|kimodo)_\w+", rule[tongue]))-set(plugin.TOOLS), set())
                for args in re.findall(r"motion_guide (\{.*?\})", rule[tongue]):
                    self.assertTrue(plugin.call("motion_guide", json.loads(args)))
        # The first one goes along with every conversation that has a tool of the engine. It says which tool does what. The second one is about files.
        for tongue in ("zh", "en"):
            for name in list(plugin.TOOLS)[:4]:
                self.assertIn(name, SAID["rules"][0][tongue])
            for name in ("motion_asset_inspect", "motion_asset_import", "motion_asset_ue"):
                self.assertIn(name, SAID["rules"][1][tongue])


if __name__ == "__main__":
    unittest.main()
