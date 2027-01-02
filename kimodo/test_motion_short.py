"""The short list of tools: what a model reads, what hosts still find in it, and that nothing else changes."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from jsonschema import Draft202012Validator

import motion_short as short
import plugin

HERE = Path(__file__).resolve().parent
FULL, SHORT = plugin.LISTED, plugin.shorter()


# What motion_keyframe takes without a word although it is wrong: how the full contract says it, and how the short list does.
FACTS = (
    ("which way it faces", r"faces \+Z, \+X is its left", r"faces \+Z, \+X is its left"),
    ("Y up, metres", r"World is Y up, metres", r"World is Y up, metres"),
    ("standing and seated", r"People stand at 1\.008, .*Seated is about 0\.55", r"y is 1\.008 standing and about 0\.55 seated"),
    ("pelvis yaw", r"Yaw 0 faces \+Z, 90 faces \+X", r"pelvis yawDegrees 0 faces \+Z, 90 faces \+X"),
    ("pelvis pitch and roll", r"pitch \+ tips forward, roll \+ to the left", r"pitchDegrees \+ tips forward, rollDegrees \+ leans to the left"),
    ("spine", r"\+ is forward, to the left, turned left", r"spine leanDegrees \+ is forward, sideDegrees \+ to the left, twistDegrees \+ turns left"),
    ("head", r"\+ is left, down, left", r"head yawDegrees \+ turns left, pitchDegrees \+ looks down, rollDegrees \+ tilts left"),
    ("hand is the palm", r"position is the centre of the palm", r"hand position is the centre of the palm"),
    ("foot is the sole", r"position is the sole under the ankle.*its y equals groundMetres", r"foot position the sole under the ankle: on the floor its y is groundMetres"),
    ("space left out", r"world \(default\), pelvis, chest or an object name", r"space is world unless given"),
    ("order in a body space", r"measure \[left, up, forward\] from the joint", r"pelvis and chest measure \[left, up, forward\]"),
    ("elbow and knee", r"elbow or knee outwards \(\+\)", r"swivelDegrees \+ turns an elbow or knee outwards"),
    ("wrist", r"\+ bends the hand towards its palm", r"wristDegrees \+ bends the hand towards its palm"),
    ("finger curl", r"0 straight, 1 closed", r"0 straight, 1 closed"),
    ("an idle hand", r"For a hand that has nothing to do", r"nothing to do gets relax: true, not a target"),
    ("who places the steps", r"the engine places the footsteps.*give only the pelvis at both ends", r"the engine places the steps, so write the pelvis at both ends"),
    ("sums of places", r"x away from the used side", r"x away from the used side, y up, z to its front"),
    ("end of a hold", r"endFrame is the first frame without the hold", r"held\.endFrame is the first frame without the hold"),
    ("door sign", r"\+ turns from \+Z to \+X", r"keys\.degrees \+ turns from \+Z to \+X"),
    ("drive counts from shut", r"Numbers count from shut", r"counted from shut and not from the stroke before"),
    ("a solid on a thing", r"still given in world metres", r"still written in world metres"),
    ("left out is not 0", r"is not 0", r"is not 0"),
)
# The same for the other tools whose numbers have a direction: tool, field and what has to be read there.
SAID = (
    ("motion_keyframe", "poses", r"wristSideDegrees \+ towards the thumb"), ("motion_keyframe", "poses", r"move stands on the pose where the way starts"),
    ("motion_scene", "performers", r"as if alone at the origin facing \+Z"), ("motion_scene", "touches", r"endFrame is the first frame without the touch"),
    ("motion_scene", "touches", r"offset is \[left, up, forward\] of the partner"), ("motion_follow", "cameras", r"pitch above 0 looks up"),
    ("motion_follow", "notes", r"0 faces the camera, 90 the right edge"), ("motion_follow", "notes", r"nearer to the camera \(\+\) or farther \(-\) than the shoulder or hip"),
    ("kimodo_review", "views", r"yawDegrees 0 looks at the front of someone who faces \+Z, 90 stands at \+X"), ("kimodo_generate", "segments", r"text is English"),
)


def words(value):
    """A contract or a list as one text, the quotes as they are read."""
    return json.dumps(value, ensure_ascii=False).replace('\\"', '"')


def named(schema):
    """The names inside a contract."""
    found = set(schema.get("properties", ()))
    for row in (*schema.get("properties", {}).values(), *schema.get("anyOf", ()), *(schema[k] for k in ("items", "additionalProperties") if isinstance(schema.get(k), dict))):
        found |= named(row)
    return found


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
    def test_job_alias_is_visible_and_usable(self):
        for name in ("kimodo_status", "kimodo_cancel"):
            for tools in (FULL, SHORT.shown):
                schema = tools[name]["inputSchema"]
                self.assertIn("id", schema["properties"]["job"]["description"])
                for key in ("job", "id"):
                    Draft202012Validator(schema).validate({key: "f"*32})
            self.assertNotIn("job", plugin.hosted().shown[name]["inputSchema"]["properties"])

    def test_default_list_depends_on_client(self):
        for client in (None, "other", *short.KNOWS):
            with self.subTest(client=client):
                expected = plugin.hosted().shown if client in short.KNOWS else SHORT.shown
                self.assertEqual(plugin.client_tools(client).shown, expected)
                self.assertIsNone(plugin.client_tools(client, full=True))

    def test_wait_is_a_call_option_on_every_submission(self):
        for name in plugin.rlink.SUBMIT:
            with self.subTest(tool=name):
                for tools in (FULL, SHORT.shown):
                    schema = tools[name]["inputSchema"]
                    self.assertNotIn("wait", schema["required"])
                    wait = schema["properties"]["wait"]
                    self.assertIn("Seconds", wait["description"])
                    self.assertEqual((wait["type"], wait["minimum"], wait["maximum"]), ("integer", 0, 50))
                self.assertNotIn("wait", plugin.hosted().shown[name]["inputSchema"]["properties"])
                self.assertNotIn("wait", plugin.hosted().rules(name)["properties"])
        self.assertEqual(FULL["kimodo_status"]["inputSchema"]["properties"]["wait"]["maximum"], 50)
        self.assertEqual(plugin.hosted().shown["kimodo_status"]["inputSchema"]["properties"]["wait"]["maximum"], 15)

    def test_it_is_short_and_leaves_no_field_out(self):
        self.assertEqual(list(SHORT.shown), [short.ASK, *FULL])
        whole = short.size(list(SHORT.shown.values()))
        self.assertLessEqual(whole, 80000)
        self.assertLessEqual(short.size(SHORT.shown["motion_keyframe"]), 14000)
        self.assertLess(whole, .6*short.size(list(FULL.values())))
        for name, tool in FULL.items():
            with self.subTest(tool=name):
                mine, props = SHORT.shown[name], SHORT.shown[name]["inputSchema"]["properties"]
                Draft202012Validator.check_schema(mine["inputSchema"])
                self.assertEqual(props.keys(), tool["inputSchema"]["properties"].keys())
                self.assertEqual(mine["inputSchema"]["required"], list(tool["inputSchema"].get("required", ())))
                self.assertEqual(mine.get("_meta"), tool.get("_meta"))
                for key, row in props.items():
                    if not {"type", "enum", "anyOf"} & row.keys():
                        self.assertEqual(name, "motion_plan")
                        self.assertEqual(set(tool["inputSchema"]["properties"][key]), {"description"})
                        self.assertIn("motion_keyframe", row["description"])
                stack = [mine["inputSchema"]]
                while stack:                                   # Some hosts refuse an array that does not say of what.
                    row = stack.pop()
                    if isinstance(row, dict):
                        self.assertFalse(row.get("type") == "array" and "items" not in row or row.get("anyOf") == [], row)
                        stack += row.values()
                    elif isinstance(row, list):
                        stack += row

    def test_what_no_refusal_would_tell_is_in_both_lists(self):
        for name, key in (("motion_analyze", "craft"), ("motion_analyze", "space"), ("motion_keyframe", "draft"),
                          ("motion_keyframe", "characterScale"), ("motion_compose", "alignHeading"), ("kimodo_generate", "promptBatch")):
            with self.subTest(tool=name, field=key):
                self.assertIn(FULL[name]["inputSchema"]["properties"][key]["description"],
                              SHORT.shown[name]["inputSchema"]["properties"][key]["description"])
        full, mine = words(plugin.TOOLS["motion_keyframe"]["inputSchema"]), words(SHORT.shown["motion_keyframe"])
        self.assertEqual(len(FACTS), 22)
        for name, there, here in FACTS:
            with self.subTest(fact=name):
                self.assertRegex(full, there)
                self.assertRegex(mine, here)
        for tool, key, text in SAID:
            with self.subTest(tool=tool, field=key, says=text):
                self.assertRegex(SHORT.shown[tool]["inputSchema"]["properties"][key]["description"], text)

    def test_a_host_still_sees_a_motion_2_engine(self):
        """A host that tells the engine by its list gets the full one: there a tool with a key takes idempotencyKey and expectedSources, and the audition
        names its phases and criteria. A model with the short list still reads those names, and writes the same fields into a submission."""
        for name, tool in FULL.items():
            role = tool["_meta"]["ruyi.hyperlink/tool"]
            if role["role"] == "submit":
                for props in (tool["inputSchema"]["properties"], SHORT.shown[name]["inputSchema"]["properties"]):
                    self.assertTrue(role["key"] and {"idempotencyKey", "expectedSources"} <= props.keys(), name)
                # What a call cannot do without has its words in the short list, too.
                mine = SHORT.shown[name]["inputSchema"]["properties"]["expectedSources"]
                self.assertEqual("description" in mine, "expectedSources" in tool["inputSchema"].get("required", ()), name)
        whole, mine = (tools["motion_audition"]["inputSchema"]["properties"] for tools in (FULL, SHORT.shown))
        inner = lambda row: (row.get("items") or row)["properties"]  # noqa: E731
        self.assertTrue({"intent", "startFrame", "endFrame", "criteria"} <= inner(whole["phases"]).keys())
        self.assertEqual(inner(whole["phases"])["criteria"]["properties"].keys() - inner(whole["criteria"]).keys(), set())
        for key in ("phases", "criteria"):
            self.assertNotIn("properties", mine[key].get("items", mine[key]))
            self.assertEqual([name for name in inner(whole[key]) if not re.search(rf"\b{name}\b", mine[key]["description"])], [], key)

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

    def test_contract_can_describe_itself(self):
        schema = SHORT.shown[short.ASK]["inputSchema"]
        self.assertEqual(SHORT.contract(dict(tool=short.ASK))["contract"], schema)
        self.assertEqual(plugin.call("motion_guide", dict(contract=short.ASK))["contract"], schema)
        self.assertEqual(SHORT.contract(dict(tool=short.ASK, fields=["tool"]))["fields"]["tool"], schema["properties"]["tool"])
        with self.assertRaisesRegex(ValueError, "There is no tool"):
            plugin.call("motion_guide", dict(contract=short.ASK), workbench=True)

    def test_fit_wait_belongs_on_the_outer_call(self):
        for tools in (FULL, SHORT.shown):
            with self.subTest(short=tools is SHORT.shown):
                self.assertIn("wait", tools["motion_fit"]["inputSchema"]["properties"]["request"]["description"])
        with self.assertRaises(ValueError) as caught:
            plugin.call("motion_fit", dict(request=dict(poses=[dict(frame=0), dict(frame=60)], wait=5), kits=[dict(preset="chair")]))
        self.assertRegex(str(caught.exception), r"request\.wait.*outer motion_fit")
        self.assertIn('See motion_contract {"tool": "motion_fit", "fields": ["request"]}.', SHORT.refused("motion_fit", caught.exception))

    def test_discovery_returns_call_ready_queries_without_guessing_a_tool(self):
        schema = Draft202012Validator(SHORT.shown[short.ASK]["inputSchema"])
        schema.validate({})
        self.assertFalse(schema.is_valid({"fields": ["poses"]}))
        index = SHORT.contract({})
        self.assertTrue(index["readOnly"])
        self.assertEqual(index["tools"], list(SHORT.shown))
        self.assertLess(short.size(index), 1800)
        self.assertEqual({args["tool"] for args in index["ask"]}, {"motion_plan", "motion_keyframe", "kimodo_status", "kimodo_review"})
        for args in index["ask"]:
            schema.validate(args)
            self.assertEqual(list(SHORT.contract(args)["fields"]), args["fields"])
        with self.assertRaisesRegex(ValueError, "Write"):
            SHORT.guide({})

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
        # One question for the three large fields of key poses is answered whole.
        three = ask(dict(tool="motion_keyframe", fields=["poses", "objects", "kits"]))
        self.assertEqual(set(three), {"tool", "fields", "note"})
        self.assertEqual(three["note"], short.SHORTENED)
        fields = plugin.TOOLS["motion_keyframe"]["inputSchema"]["properties"]
        for key in ("poses", "objects", "kits"):
            self.assertEqual(named(three["fields"][key]), named(fields[key]), key)
        # Only the poses are written shorter, where the right hand and foot are as the left ones.
        self.assertEqual([key for key in three["fields"] if three["fields"][key] != fields[key]], ["poses"])
        for name in plugin.TOOLS:
            for args in (dict(tool=name), dict(tool=name, fields=list(plugin.TOOLS[name]["inputSchema"]["properties"]))):
                self.assertLess(short.size(ask(args)), 60000, name)
        self.assertIn("poses.leftHand", ask(dict(tool="motion_keyframe", fields=["poses.leftHnd"]))["fields"])
        for wrong, text in ((dict(tool="motion_key"), "There is no tool 'motion_key'"), (dict(tool="motion_keyframe", fields=["poses.leftWing"]), "poses has no field 'leftWing'. It has: .*leftHand"),
                            (dict(fields=["poses"]), "Write"), (dict(tool="motion_keyframe", field=["x"]), "Write"), (dict(tool="motion_keyframe", fields=[1]), "Write")):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, text):
                ask(wrong)

    def test_a_refusal_says_where_to_read_on(self):
        for name, args, text, field in (("motion_keyframe", dict(poses=[dict(frame=0, leftHand=dict(position=[0]))]), "position", "poses.leftHand.position"),
                                        ("motion_analyze", dict(source=7), "source", "source")):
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
            plugin.call("motion_fit", dict(request=dict(poses=[dict(frame=0, leftHand=dict(position=[0]))]), kits=[dict(preset="suv")]))
        self.assertIn('See motion_contract {"tool": "motion_keyframe", "fields": ["poses.leftHand.position"]}.', SHORT.refused("motion_fit", caught.exception))


class Server(unittest.TestCase):
    def talk(self, *flags, client="other", **environment):
        """One session: the list, a contract, a refusal."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as home:
            code = f"import sys,runpy; sys.argv=['plugin.py','serve',*{list(flags)!r}]; sys.path.insert(0,{str(HERE)!r}); import motion_warm; motion_warm.Ready=lambda *a: type('R',(),dict(close=lambda s:None,prepare=lambda s:None))(); runpy.run_path({str(HERE/'plugin.py')!r}, run_name='__main__')"
            lines = [dict(id=1, method="initialize", params=dict(protocolVersion="2025-06-18", clientInfo=dict(name=client, version="1"))), dict(id=2, method="tools/list"),
                     dict(id=3, method="tools/call", params=dict(name="motion_contract", arguments=dict(tool="kimodo_status"))),
                     dict(id=4, method="tools/call", params=dict(name="motion_analyze", arguments={})),
                     dict(id=5, method="tools/call", params=dict(name="motion_guide", arguments=dict(contract="kimodo_status"))),
                     dict(id=6, method="tools/call", params=dict(name="motion_guide", arguments=dict(contract="motion_keyframe", fields=["poses.leftHand"])))]
            done = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", code], input="".join(json.dumps(dict(jsonrpc="2.0", **row))+"\n" for row in lines).encode(), capture_output=True, cwd=home,
                                  env={**{k: v for k, v in os.environ.items() if k != "RUYI_MOTION_TOOLS"}, **environment}, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr[-800:])
        replies = [json.loads(line)["result"] for line in done.stdout.decode("utf8").splitlines()]
        guide = replies.pop()
        self.assertEqual(guide["structuredContent"], json.loads(guide["content"][0]["text"]))
        self.assertEqual(guide["structuredContent"]["fields"]["poses.leftHand"], short.at(plugin.TOOLS["motion_keyframe"]["inputSchema"], "poses.leftHand"))
        status = replies.pop()["structuredContent"]["contract"]["properties"]
        listed = next(t for t in replies[1]["tools"] if t["name"] == "kimodo_status")["inputSchema"]["properties"]
        self.assertEqual(status.keys(), listed.keys())
        self.assertEqual(status["wait"]["maximum"], listed["wait"]["maximum"])
        return replies

    def test_short_by_default_and_the_workbench_gets_its_own_list(self):
        for flags, environment in (((), {}), (("--short",), {}), ((), dict(RUYI_MOTION_TOOLS="short"))):
            with self.subTest(flags=flags):
                _, listed, contract, refused = self.talk(*flags, **environment)
                self.assertEqual(listed["tools"], json.loads(json.dumps(list(SHORT.shown.values()))))
                self.assertLessEqual(short.size(listed["tools"]), 80000)
                self.assertEqual(contract["structuredContent"]["tool"], "kimodo_status")
                self.assertIn("See motion_contract", refused["content"][0]["text"])
        for client, flags in (("ruyi", ()), ("win-claude-workbench", ("--short",))):
            with self.subTest(client=client):
                _, listed, contract, refused = self.talk(*flags, client=client)
                self.assertEqual(listed["tools"], json.loads(json.dumps(list(plugin.hosted().shown.values()))))
                self.assertTrue(contract["isError"])           # There motion_guide has the contracts.
                self.assertIn('See motion_guide {"contract": "motion_analyze"}.', refused["content"][0]["text"])
        for client, flags, environment in (("other", ("--full",), {}), ("other", (), dict(RUYI_MOTION_TOOLS="full")),
                                           ("ruyi", ("--full",), {}), ("ruyi", (), dict(RUYI_MOTION_TOOLS="full")),
                                           ("other", ("--short",), dict(RUYI_MOTION_TOOLS="full"))):
            with self.subTest(client=client, full=True):
                _, listed, contract, refused = self.talk(*flags, client=client, **environment)
                self.assertEqual(listed["tools"], json.loads(json.dumps(list(FULL.values()))))
                self.assertIn("There is no tool 'motion_contract'", contract["content"][0]["text"])
                self.assertNotIn("See motion_", refused["content"][0]["text"])


if __name__ == "__main__":
    unittest.main()
