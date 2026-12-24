"""The short list of tools: what a model reads, what hosts still find in it, and that nothing else changes."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from jsonschema import Draft202012Validator

import motion_short as short
import plugin

HERE = Path(__file__).resolve().parent
FULL, SHORT = plugin.LISTED, plugin.shorter()


def requests(value):
    """Requests in the guide, as (tool, arguments)."""
    if isinstance(value, dict):
        tool, args = value.get("tool") or value.get("name"), value.get("arguments") or value.get("args") or value.get("request")
        if tool in FULL and isinstance(args, dict):
            yield tool, args
        for row in value.values():
            yield from requests(row)
    elif isinstance(value, list):
        for row in value:
            yield from requests(row)


class ShortList(unittest.TestCase):
    def test_it_is_short_and_leaves_no_field_out(self):
        self.assertEqual(list(SHORT.shown), [short.ASK, *FULL])
        whole = short.size(list(SHORT.shown.values()))
        self.assertLess(whole, 90000)
        self.assertLess(short.size(SHORT.shown["motion_keyframe"]), 22000)
        self.assertLess(whole, .6*short.size(list(FULL.values())))
        for name, tool in FULL.items():
            with self.subTest(tool=name):
                mine, props = SHORT.shown[name], SHORT.shown[name]["inputSchema"]["properties"]
                Draft202012Validator.check_schema(mine["inputSchema"])
                self.assertEqual(props.keys(), tool["inputSchema"]["properties"].keys())
                self.assertEqual(mine["inputSchema"]["required"], list(tool["inputSchema"].get("required", ())))
                self.assertEqual(mine.get("_meta"), tool.get("_meta"))
                self.assertEqual([key for key, row in props.items() if not {"type", "enum", "anyOf"} & row.keys()], [])
                stack = [mine["inputSchema"]]
                while stack:                                   # Some hosts refuse an array that does not say of what.
                    row = stack.pop()
                    if isinstance(row, dict):
                        self.assertFalse(row.get("type") == "array" and "items" not in row or row.get("anyOf") == [], row)
                        stack += row.values()
                    elif isinstance(row, list):
                        stack += row

    def test_a_host_still_sees_a_motion_2_engine(self):
        """As the workbench decides it: a tool with a key takes idempotencyKey and expectedSources, and the audition names its phases and criteria."""
        for name, tool in FULL.items():
            role = tool["_meta"]["ruyi.hyperlink/tool"]
            props = SHORT.shown[name]["inputSchema"]["properties"]
            if role["role"] == "submit":
                self.assertTrue(role["key"] and {"idempotencyKey", "expectedSources"} <= props.keys(), name)
                # What a call cannot do without has its words here, too.
                self.assertEqual("description" in props["expectedSources"], "expectedSources" in FULL[name]["inputSchema"].get("required", ()), name)
        mine, whole = (tools["motion_audition"]["inputSchema"]["properties"] for tools in (SHORT.shown, FULL))
        for key in ("phases", "criteria"):
            inner = lambda row: (row.get("items") or row)["properties"]  # noqa: E731
            self.assertEqual(inner(mine[key]).keys(), inner(whole[key]).keys())
        self.assertEqual(inner(mine["phases"])["criteria"]["properties"].keys(), inner(whole["phases"])["criteria"]["properties"].keys())

    def test_every_request_of_the_guide_is_allowed_by_it(self):
        seen = 0
        for file in sorted((HERE/"guide").rglob("*.json")):
            for tool, args in requests(json.loads(file.read_text("utf8"))):
                if not list(Draft202012Validator(FULL[tool]["inputSchema"]).iter_errors(args)):
                    seen += 1
                    self.assertEqual([error.message[:120] for error in Draft202012Validator(SHORT.shown[tool]["inputSchema"]).iter_errors(args)], [], f"{file.name} {tool}")
        from motion_recipes import example, examples
        for name in examples():
            shipped = example(name)
            tool = shipped.get("tool", "motion_keyframe")
            Draft202012Validator(SHORT.shown[tool]["inputSchema"]).validate(shipped["request"])
            seen += 1
        self.assertGreater(seen, 25)

    def test_the_whole_contract_is_one_question_away(self):
        ask = SHORT.contract
        hand = ask(dict(tool="motion_keyframe", fields=["poses.leftHand"]))["fields"]["poses.leftHand"]
        self.assertEqual(hand, plugin.TOOLS["motion_keyframe"]["inputSchema"]["properties"]["poses"]["items"]["properties"]["leftHand"])
        self.assertEqual(ask(dict(tool="kimodo_status"))["contract"], plugin.TOOLS["kimodo_status"]["inputSchema"])
        self.assertIn("draft", ask(dict(tool="motion_keyframe"))["overview"])
        self.assertIn("rules", ask(dict(tool="motion_compose", fields=["repairBiomechanics"])))
        self.assertEqual(ask(dict(tool="motion_keyframe", fields="poses[].hit"))["fields"].keys(), {"poses[].hit"})
        # The poses of a performer are those of motion_keyframe, which the list shows only there.
        self.assertIn("position", ask(dict(tool="motion_scene", fields=["performers.poses.leftHand"]))["fields"]["performers.poses.leftHand"]["properties"])
        for name in plugin.TOOLS:
            for args in (dict(tool=name), dict(tool=name, fields=list(plugin.TOOLS[name]["inputSchema"]["properties"]))):
                self.assertLess(short.size(ask(args)), 60000, name)
        for wrong, text in ((dict(tool="motion_key"), "There is no tool 'motion_key'"), (dict(tool="motion_keyframe", fields=["poses.leftHnd"]), "poses has no field 'leftHnd'. It has: .*leftHand"),
                            ({}, "Write"), (dict(tool="motion_keyframe", field=["x"]), "Write"), (dict(tool="motion_keyframe", fields=[1]), "Write")):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, text):
                ask(wrong)

    def test_a_refusal_says_where_to_read_on(self):
        for name, args, text, field in (("motion_keyframe", dict(poses=[dict(frame=0, leftHand=dict(positon=[0, 0, 0]))]), "positon", "poses.leftHand"),
                                        ("motion_analyze", dict(sourc="x"), "sourc", None)):
            try:
                plugin.call(name, args)
                self.fail("was accepted")
            except Exception as error:                         # noqa: BLE001 - whatever the engine raises is what a program reads
                said = SHORT.refused(name, error)
            with self.subTest(name=name):
                self.assertIn(text, said)
                self.assertTrue(said.endswith(f"See motion_contract {json.dumps(dict(tool=name, **(dict(fields=[field]) if field else {})))}."), said)
        self.assertIsNone(SHORT.refused("motion_keyframe", ValueError("There is no file inbox/a.npz")))
        # What no schema can say begins with its field.
        self.assertIn('See motion_contract {"tool": "motion_keyframe", "fields": ["offsets"]}.', SHORT.refused("motion_keyframe", ValueError("offsets names the same part twice.")))
        # A whole request inside another one has its contract at the tool that it belongs to.
        with self.assertRaises(ValueError) as caught:
            plugin.call("motion_fit", dict(request=dict(poses=[dict(frame=0, leftHand=dict(positoin=[0, 1, 0]))]), kits=[dict(preset="suv")]))
        self.assertIn('See motion_contract {"tool": "motion_keyframe", "fields": ["poses.leftHand"]}.', SHORT.refused("motion_fit", caught.exception))


class Server(unittest.TestCase):
    def talk(self, *flags, client="other", **environment):
        """One session: the list, a contract, a refusal."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as home:
            code = f"import sys,runpy; sys.argv=['plugin.py','serve',*{list(flags)!r}]; sys.path.insert(0,{str(HERE)!r}); import motion_warm; motion_warm.Ready=lambda *a: type('R',(),dict(close=lambda s:None,prepare=lambda s:None))(); runpy.run_path({str(HERE/'plugin.py')!r}, run_name='__main__')"
            lines = [dict(id=1, method="initialize", params=dict(protocolVersion="2025-06-18", clientInfo=dict(name=client, version="1"))), dict(id=2, method="tools/list"),
                     dict(id=3, method="tools/call", params=dict(name="motion_contract", arguments=dict(tool="kimodo_status"))),
                     dict(id=4, method="tools/call", params=dict(name="motion_analyze", arguments=dict(sourc="x")))]
            done = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", code], input="".join(json.dumps(dict(jsonrpc="2.0", **row))+"\n" for row in lines).encode(), capture_output=True, cwd=home,
                                  env={**{k: v for k, v in os.environ.items() if k != "RUYI_MOTION_TOOLS"}, **environment}, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr[-800:])
        return [json.loads(line)["result"] for line in done.stdout.decode("utf8").splitlines()]

    def test_it_is_an_option_and_the_workbench_keeps_the_full_list(self):
        _, listed, contract, refused = self.talk()
        self.assertEqual([tool["name"] for tool in listed["tools"]], list(FULL))
        self.assertIn("There is no tool 'motion_contract'", contract["content"][0]["text"])
        self.assertNotIn("motion_contract", refused["content"][0]["text"])
        for flags, environment in ((("--short",), {}), ((), dict(RUYI_MOTION_TOOLS="short"))):
            with self.subTest(flags=flags):
                _, listed, contract, refused = self.talk(*flags, **environment)
                self.assertEqual(listed["tools"][0]["name"], "motion_contract")
                self.assertLess(short.size(listed["tools"]), 90000)
                self.assertEqual(contract["structuredContent"]["tool"], "kimodo_status")
                self.assertIn("See motion_contract", refused["content"][0]["text"])
        _, listed, contract, _ = self.talk("--short", client="ruyi")
        self.assertEqual(listed["tools"], list(json.loads(json.dumps(list(FULL.values())))))
        self.assertTrue(contract["isError"])


if __name__ == "__main__":
    unittest.main()
