"""The list of tools for the Ruyi workbench: short enough to be shown whole, true to the full contracts, and with examples that run."""
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import unittest
from unittest import mock

from jsonschema import Draft202012Validator

import motion_contracts as contracts
import motion_short as short
import plugin
from test_motion_short import named, requests, words

HERE = Path(__file__).resolve().parent
FULL, LISTED, SHOWN = plugin.BASE_TOOLS, plugin.LISTED, plugin.hosted().shown
# Host additions from offer in 04k-hyperlink.js and 04kb-motion-module.js. dev/open.js checks the workbench itself.
WAITS = " HyperLink waits on submit. Resume pending IDs via kimodo_status with rlinkWait. Never resubmit."
WAIT = dict(rlinkWait=dict(type="integer", minimum=0, maximum=300, description="Host wait seconds, 0 returns immediately. Defaults to 120 for submit, 0 for status."))
BRIEF = dict(rlinkBrief=dict(type="object", description="Exact ticket from hyperlink brief. Keep its arguments unchanged."))
BRIEFED = "kimodo_generate", "kimodo_review", "motion_compose", "motion_audition", "kimodo_status"
FIRST = (" First use hyperlink action=brief. Check constraints, reuse and budget. Call only its next step. Only pins returned by motion_keyframe go here directly.")
TOO_LONG = ("Whoever opens this tool in Ruyi would get a cut contract. Say it shorter in motion_contracts, or leave it to the full contract, which motion_guide has.")
# Every field that a request accepted on the bench of 27 December 2026 used: three models, ten sentences, 36 requests.
USED = """
base base.blendFrames base.source contacts contacts.endFrame contacts.joint contacts.startFrame draft frames kits kits.name kits.position kits.preset kits.side kits.yawDegrees layers layers.alive
layers.breath layers.breath.amplitudeDegrees layers.breath.periodSeconds layers.settle objects objects.drive objects.drive.strokes objects.drive.strokes.endFrame objects.drive.strokes.startFrame
objects.drive.strokes.style objects.drive.strokes.to objects.held objects.held.endFrame objects.held.joint objects.held.startFrame objects.name objects.origin obstacles obstacles.boxMax
obstacles.boxMin obstacles.from obstacles.kind obstacles.name obstacles.object obstacles.radius obstacles.shape obstacles.to poses poses.frame poses.head poses.head.lookAt poses.head.pitchDegrees
poses.head.rollDegrees poses.head.yawDegrees poses.leftFoot poses.leftFoot.pitchDegrees poses.leftFoot.position poses.leftFoot.yawDegrees poses.leftHand poses.leftHand.fingers
poses.leftHand.fingers.index poses.leftHand.fingers.middle poses.leftHand.fingers.pinky poses.leftHand.fingers.ring poses.leftHand.fingers.thumb poses.leftHand.palm poses.leftHand.position
poses.leftHand.relax poses.leftHand.space poses.move poses.name poses.pelvis poses.pelvis.anchor poses.pelvis.offset poses.pelvis.pitchDegrees poses.pelvis.position poses.pelvis.rollDegrees
poses.pelvis.yawDegrees poses.rightFoot poses.rightFoot.position poses.rightFoot.swivelDegrees poses.rightFoot.yawDegrees poses.rightHand poses.rightHand.anchor poses.rightHand.fingers
poses.rightHand.fingers.index poses.rightHand.fingers.middle poses.rightHand.fingers.pinky poses.rightHand.fingers.ring poses.rightHand.fingers.shape poses.rightHand.fingers.spread
poses.rightHand.fingers.thumb poses.rightHand.hover poses.rightHand.palm poses.rightHand.position poses.rightHand.relax poses.rightHand.space poses.rightHand.swivelDegrees poses.rightHand.thumb
poses.spine poses.spine.leanDegrees poses.spine.sideDegrees poses.spine.twistDegrees poses.steps poses.support""".split()
# What the engine takes without a word although it is wrong: signs, units, what a number counts from. Tool, field, and how it is said there.
SAID = (
    ("motion_keyframe", None, r"Metres, degrees, 30 fps, Y up"), ("motion_keyframe", None, r"facing \+Z without base, \+X is their left, their right is negative x"),
    ("motion_keyframe", "poses.pelvis", r"y 1\.008 standing, 0\.55 seated"), ("motion_keyframe", "poses.pelvis", r"yawDegrees 0 faces \+Z, 90 \+X"),
    ("motion_keyframe", "poses.pelvis", r"pitchDegrees \+ tips forward; rollDegrees \+ leans left"), ("motion_keyframe", "poses.spine", r"leanDegrees \+ forward, sideDegrees \+ left, twistDegrees \+ left"),
    ("motion_keyframe", "poses.head", r"yawDegrees \+ left, pitchDegrees \+ down, rollDegrees \+ left"), ("motion_keyframe", "poses.leftHand", r"position: centre of the palm"),
    ("motion_keyframe", "poses.leftHand", r"swivelDegrees \+ elbow out, wristDegrees \+ to the palm"), ("motion_keyframe", "poses.leftHand.space", r"world if left out; pelvis, chest: \[left, up, forward\]"),
    ("motion_keyframe", "poses.leftHand.fingers", r"0 straight, 1 closed"), ("motion_keyframe", "poses.leftHand.relax", r"Idle"),
    ("motion_keyframe", "poses.leftFoot", r"sole under the ankle \(floor y is groundMetres\); yawDegrees 0 is \+Z; pitchDegrees \+ heel up"),
    ("motion_keyframe", "poses.move", r"The way starts here.*pelvis at both ends and no feet, the engine places the steps"), ("motion_keyframe", "objects.held", r"endFrame\*: first frame without"),
    ("motion_keyframe", "objects.drive", r"from shut"), ("motion_keyframe", "obstacles", r"World metres.*object: moves with it, given as at 0 degrees"),
    ("motion_keyframe", "poses.leftHand.palm", r"\[x,y,z\]: in space"), ("motion_keyframe", "ballistic", r"startFrame\*: last on the ground, endFrame\*: landing"),
    ("motion_scene", "performers", r"alone at the origin facing \+Z, \+X to their left"), ("motion_scene", "performers.place", r"yawDegrees: 0 faces \+Z, 90 \+X"),
    ("motion_scene", "touches", r"Left and right are each person's own"), ("motion_scene", "touches.offset", r"partner's \[left, up, forward\]"),
    ("motion_scene", "touches.as", r"shake \(same hand of both\)"), ("motion_scene", "reactions", r"one of \{direction: .*\} or \{by: "),
    ("motion_follow", "notes", r"Left and right are the person's own"), ("motion_follow", "notes.pelvis", r"0 faces the camera, 90 the right edge of the picture, 180 away, -90 the left edge"),
    ("motion_follow", "notes.limb", r"nearer to the camera \(\+\) or farther \(-\) than the shoulder or hip"), ("motion_follow", "notes.points", r"y down"),
    ("motion_follow", "read.cuts", r"from the beginning of the film even with start"), ("motion_follow", "read.crop", r"count from its corner"), ("motion_keyframe", "poses", r"written again in the next pose"),
)


# Inside the six fields that most requests need: what only the full contract tells. A new field belongs into the words of motion_contracts, or here.
LEFT_OUT = dict(
    poses="accent bodyPart count degrees forwardDegrees frames joltDegrees kind leadFrames mirrorX nth part pauseFrames purpose raiseDegrees recoilMetres right role text word",
    base="sourceFps",
    objects="axis bounce brace ease friction gravity kilograms kind latch leanDegrees lengthMetres limit mechanism path powered radiusMetres spinAxis spinDegreesPerSecond stick stops turning velocity",
    kits="anchors axis engine grip mechanism origin out palm part parts pitchDegrees points row sockets solids steering thick thumb without",
    obstacles="axis center ghost points thickness turn", contacts="toleranceMetres", between="frame trunk")


def counted(tool):
    """Characters as the workbench counts them: JSON without blanks."""
    return len(tool["description"])+short.size(tool["inputSchema"])


def offered(name, tool):
    """The tool as the workbench shows it to a model."""
    text, schema, role = tool["description"], tool["inputSchema"], tool["_meta"]["ruyi.hyperlink/tool"]["role"]
    tracked = role in ("submit", "status")
    if tracked and name in contracts.SMALL:
        text += " Full schema via kimodo_info schemaTool."
    if tracked:
        schema = dict(schema, properties={**schema["properties"], **(BRIEF if name in BRIEFED else {}), **WAIT})
        text += WAITS+(FIRST if name == "kimodo_generate" else "")
    return text, schema


def descriptions(value, path="", schema=None):
    """(path, text, the part of the contract that the text is about)"""
    if isinstance(value, dict):
        for key, row in value.items():
            if key == "description" and isinstance(row, str):
                yield path, row, value
            else:
                yield from descriptions(row, f"{path}.{key}")
    elif isinstance(value, list):
        for i, row in enumerate(value):
            yield from descriptions(row, f"{path}[{i}]")


def groups(text):
    """What stands in the {…} of a text, one inside of another left in its place."""
    depth = 0
    for i, sign in enumerate(text):
        if sign == "{":
            if not depth:
                begun = i+1
            depth += 1
        elif sign == "}":
            depth -= 1
            if not depth:
                yield text[begun:i]


def noted(group):
    """(name, what stands inside of it) for {a*: what, b, c: [{d, e}]}, as the words of a contract write it."""
    depth, piece, pieces = 0, "", []
    for sign in group+",":
        depth += (sign in "[{(")-(sign in "]})")
        if sign in ",;" and not depth:
            pieces.append(piece.strip())
            piece = ""
        else:
            piece += sign
    for piece in pieces:
        found = re.match(r"(?!e\.g\.)([A-Za-z]\w*)", piece)
        if found:
            yield found[1], list(groups(piece))


def level(schema):
    """The parts one step inside, through lists, maps and forms."""
    out = dict(schema.get("properties", {}))
    for row in (*schema.get("anyOf", ()), *(schema[key] for key in ("items", "additionalProperties") if isinstance(schema.get(key), dict))):
        out = {**level(row), **out}
    return out


def unknown(schema, text, path):
    """Names in the {…} of a text that this part of the contract does not have."""
    for group in groups(text):
        for name, deeper in noted(group):
            if name not in level(schema):
                yield f"{path}: {name} in {{{group}}}"
            else:
                for inner in deeper:
                    yield from unknown(level(schema)[name], "{"+inner+"}", f"{path}.{name}")


def stricter(shown, full, path=""):
    """Where the shown contract would refuse a value that the full one takes."""
    for key, low in (("minimum", True), ("maximum", False)):
        if key in shown and (key not in full or (shown[key] > full[key] if low else shown[key] < full[key])):
            yield f"{path}: {key}"
    if "enum" in shown and not ("enum" in full and set(full["enum"]) <= set(shown["enum"])):
        yield f"{path}: enum"
    if "type" in shown and shown["type"] != full.get("type"):
        yield f"{path}: type"
    if set(shown.get("required", ()))-set(full.get("required", ())):
        yield f"{path}: required"
    if shown.get("additionalProperties") is False or {"minItems", "maxItems", "pattern", "minLength", "maxLength", "const", "not", "if"} & shown.keys():
        yield f"{path}: a rule of its own"
    for name, row in shown.get("properties", {}).items():
        yield from stricter(row, full["properties"][name], f"{path}.{name}")
    for key in ("items", "additionalProperties"):
        if isinstance(shown.get(key), dict) and isinstance(full.get(key), dict):
            yield from stricter(shown[key], full[key], f"{path}.{key}")
    if "anyOf" in shown:
        forms = full.get("anyOf") or [full]
        yield from (f"{path}: no form for {short.size(form)} characters" for form in forms if all(list(stricter(row, form)) for row in shown["anyOf"]))


def examples(tool):
    """What is written out in the words of a contract: (tool, request), or (None, value, the field that it is a value of)."""
    read = json.JSONDecoder()
    for path, text, part in (("", tool["description"], None), *descriptions(tool["inputSchema"])):
        at = 0
        while (at := text.find('{"', at)) >= 0:
            args, more = read.raw_decode(text[at:])
            before = re.search(r"(\w+) $", text[:at])
            if before and before[1] in FULL:
                yield before[1], args, None
            elif part is None or args.keys() & tool["inputSchema"]["properties"].keys():
                yield tool["name"], args, None
            else:
                yield None, args, part
            at += more


class Contracts(unittest.TestCase):
    def test_every_tool_is_shown_whole(self):
        for name, tool in SHOWN.items():
            with self.subTest(tool=name):
                self.assertLessEqual(counted(tool), contracts.LIMIT, TOO_LONG)
                text, schema = offered(name, tool)
                self.assertLessEqual(len(text), contracts.OPENED["description"], TOO_LONG)
                self.assertLessEqual(short.size(schema), contracts.OPENED["parameters"], TOO_LONG)
                if name in contracts.SMALL:
                    self.assertEqual([(path, len(row)) for path, row, _ in descriptions(tool["inputSchema"]) if len(row) > contracts.CUT], [], TOO_LONG)
        self.assertLess(sum(map(counted, SHOWN.values())), 75000)

    def test_it_names_the_same_tools_and_fields_as_the_full_list(self):
        self.assertEqual(list(SHOWN), list(LISTED))
        self.assertEqual(set(SHOWN), set(FULL))
        for name, tool in SHOWN.items():
            full, mine = FULL[name]["inputSchema"], tool["inputSchema"]
            with self.subTest(tool=name):
                Draft202012Validator.check_schema(mine)
                self.assertEqual(mine["properties"].keys(), full["properties"].keys())
                extra = {"job"} if name in ("kimodo_status", "kimodo_cancel") else set()
                if name in plugin.rlink.SUBMIT:
                    extra.add("wait")
                self.assertEqual(mine["properties"].keys() | extra, LISTED[name]["inputSchema"]["properties"].keys())
                self.assertEqual(mine["required"], list(full.get("required", ())))
                self.assertEqual(tool["_meta"], FULL[name]["_meta"])
                for key, row in mine["properties"].items():
                    if {"type", "enum", "anyOf"} & full["properties"][key].keys():
                        self.assertTrue({"type", "enum", "anyOf"} & row.keys(), key)
                stack = [mine]
                while stack:                                   # Some hosts refuse an array that does not say of what.
                    row = stack.pop()
                    if isinstance(row, dict):
                        self.assertFalse(row.get("type") == "array" and "items" not in row or row.get("anyOf") == [], row)
                        stack += row.values()
                    elif isinstance(row, list):
                        stack += row

    def whole(self, name, tools=FULL):
        """The contract that requests of this tool are held to."""
        schema = tools[name]["inputSchema"]
        return dict(schema, properties={**schema["properties"], **plugin.motion_cast.FULL["properties"]}) if name == "motion_scene" else schema

    def test_it_never_says_no_where_the_full_contract_says_yes(self):
        for shown, tools in ((SHOWN, FULL), (plugin.client_tools(None).shown, plugin.TOOLS)):
            for name in tools:
                with self.subTest(tool=name, workbench=shown is SHOWN):
                    self.assertEqual(list(stricter(shown[name]["inputSchema"], self.whole(name, tools))), [])
        # The check itself sees a choice, a range and a type that are too narrow.
        full = dict(type="object", properties=dict(a=dict(type="string", enum=["x", "y"]), b=dict(type="number"), c=dict(anyOf=[dict(type="string"), dict(type="number")])))
        for row in (dict(a=dict(type="string", enum=["x"])), dict(b=dict(type="number", minimum=0)), dict(b=dict(type="integer")), dict(c=dict(type="string")), dict(c=dict(anyOf=[dict(type="string")]))):
            self.assertTrue(list(stricter(dict(type="object", properties=row), full)), row)

    def test_planning_can_leave_export_undecided(self):
        draft = dict(poses=[dict(frame=i, name=str(i), support=["left-foot@ground", "right-foot@ground"],
                                 pelvis=[0, 1, 0]) for i in (0, 60)], blender=None)
        self.assertTrue(plugin.call("motion_plan", draft)["ready"])
        for listing in (SHOWN, plugin.client_tools(None).shown):
            Draft202012Validator(listing["motion_plan"]["inputSchema"]).validate(draft)

    def test_base_edit_names_the_angle_mode(self):
        base = short.at(SHOWN["motion_keyframe"]["inputSchema"], "base")
        self.assertIn("degrees", base["description"])
        self.assertIn("added", base["description"])

    def test_video_guidance_follows_the_installed_reader(self):
        shown, full = SHOWN["motion_follow"], FULL["motion_follow"]
        self.assertIn(full["description"], shown["description"])
        sizes = short.at(shown["inputSchema"], "proportions")["properties"]
        for key, value in short.at(full["inputSchema"], "proportions")["properties"].items():
            self.assertEqual(sizes[key]["type"], value["type"])
            if "description" in value:
                self.assertEqual(sizes[key]["description"], short.first(value["description"], contracts.CUT))

    def test_contract_hints_are_calls(self):
        for name, row in SHOWN.items():
            with self.subTest(tool=name):
                self.assertNotIn("motion_guide {contract}", row["description"])
                if name in contracts.SMALL:
                    self.assertIn('motion_guide {"contract"', row["description"])

    def test_no_words_for_a_field_that_does_not_exist(self):
        for name, rows in contracts.WORDS.items():
            schema = self.whole(name)
            for path, text in rows.items():
                with self.subTest(tool=name, field=path):
                    field = path.removesuffix("[]").removesuffix(".*")
                    part = short.at(schema, field)
                    if not text or "e.g. {" in text:
                        continue
                    if not level(part) and "." in field:       # A plain value of a row: the text names what goes with it in the same row.
                        part = short.at(schema, field.rpartition(".")[0])
                    if name == "motion_follow" and field in ("notes.points", "notes.pelvis"):
                        part = short.at(schema, "notes")
                    if level(part):                            # The form of a file is no part of the contract.
                        self.assertEqual(list(unknown(part, text, path)), [])
        part = short.at(FULL["motion_keyframe"]["inputSchema"], "poses.leftHand")
        for text in ("{yawDegrees: 100}", "{position: centre of the palm, wristBogus + right}", "{fingers: {thumb, sixth}}"):
            self.assertTrue(list(unknown(part, text, "")), text)

    def test_what_is_left_out_is_left_out_on_purpose(self):
        self.assertIn("palmPose", short.at(SHOWN["motion_keyframe"]["inputSchema"], "objects.held")["description"])
        self.assertIn("{at,", short.at(SHOWN["motion_keyframe"]["inputSchema"], "objects.drive")["description"])
        self.assertIn("mechanism:{opens}", SHOWN["motion_keyframe"]["inputSchema"]["properties"]["objects"]["items"]["description"])
        full = FULL["motion_keyframe"]["inputSchema"]["properties"]
        for key, names in LEFT_OUT.items():
            with self.subTest(field=key):
                shown = words(SHOWN["motion_keyframe"]["inputSchema"]["properties"][key])
                self.assertEqual([name for name in sorted(named(full[key])) if not re.search(rf"\b{name}\b", shown) and name not in names.split()], [],
                                 "Nobody who opens motion_keyframe can know this field.")

    def test_what_a_workbench_looks_for_inside(self):
        """Ruyi reads these names before it offers a sequence, steps, gestures or pins (supports in 04jyd-motion-sequence.js), and which models there are."""
        props = SHOWN["motion_audition"]["inputSchema"]["properties"]
        phase, bounds = props["phases"]["items"]["properties"], {"stepsMin", "stepsMax", "maxSixPointPenetrationMetres"}
        full = FULL["motion_audition"]["inputSchema"]["properties"]
        self.assertLessEqual(bounds | {"pinTargets"}, props["criteria"]["properties"].keys())
        self.assertLessEqual(bounds, phase["criteria"]["properties"].keys())
        self.assertLessEqual({"startFrame", "endFrame"}, phase.keys())
        for key in ("intent", "gesture", "hand"):
            self.assertEqual(phase[key]["enum"], full["phases"]["items"]["properties"][key]["enum"])
        make = SHOWN["kimodo_generate"]["inputSchema"]["properties"]
        self.assertEqual({k: v for k, v in make["model"].items() if k != "description"}, {k: v for k, v in FULL["kimodo_generate"]["inputSchema"]["properties"]["model"].items() if k != "description"})
        self.assertIn("cpu", make["device"]["enum"])
        self.assertTrue("replaceRange" in make and "timeMap" in SHOWN["motion_compose"]["inputSchema"]["properties"] and "suggestTimeMap" in props)
        for name, tool in SHOWN.items():
            if tool["_meta"]["ruyi.hyperlink/tool"]["role"] == "submit":
                self.assertLessEqual({"idempotencyKey", "expectedSources"}, tool["inputSchema"]["properties"].keys(), name)

    def test_what_is_wrong_without_a_word_is_said(self):
        for name, path, text in SAID:
            with self.subTest(tool=name, field=path, says=text):
                part = short.at(SHOWN[name]["inputSchema"], path) if path else SHOWN[name]
                self.assertRegex(part["description"], text)

    def test_every_field_that_was_used_is_there(self):
        self.assertEqual(len(USED), 102)
        shown = SHOWN["motion_keyframe"]["inputSchema"]
        for path in USED:
            with self.subTest(field=path):
                short.at(FULL["motion_keyframe"]["inputSchema"], path)
                parts, schema = path.replace("poses.right", "poses.left").split("."), shown
                while parts and (inner := short.inside(schema, parts[0])) is not None:
                    schema = inner
                    parts.pop(0)
                self.assertEqual([name for name in parts if not re.search(rf"\b{name}\b", words(schema))], [])

    def test_the_four_that_are_needed_first_stand_first(self):
        first = ["motion_keyframe", "motion_compose", "kimodo_generate", "motion_guide"]
        for tools in (FULL, LISTED, SHOWN):
            self.assertEqual(list(tools)[:4], first)
        for name in ("kimodo_info", "motion_plan"):
            self.assertNotRegex(FULL[name]["description"], r"(?i)start here|call first|\bfirst\b")
        for tools in (FULL, SHOWN):
            text = tools["kimodo_generate"]["description"]
            self.assertRegex(text, r"props.*contact.*positions.*step counts.*motion_keyframe")
            self.assertIn("motion_compose", text)
        for name in first:
            self.assertLessEqual(len(re.split(r"(?<=[.:]) ", SHOWN[name]["description"])[0]), 130, name)

    def test_what_the_guide_asks_is_allowed(self):
        """A contract that says less must not say no more often."""
        seen = 0
        for file in sorted((HERE/"guide").rglob("*.json")):
            for name, args in requests(json.loads(file.read_text("utf8"))):
                if not list(Draft202012Validator(LISTED[name]["inputSchema"]).iter_errors(args)):
                    seen += 1
                    self.assertEqual([error.message[:120] for error in Draft202012Validator(SHOWN[name]["inputSchema"]).iter_errors(args)], [], f"{file.name} {name}")
        from motion_recipes import example, examples as shipped
        for name in shipped():
            row = example(name)
            Draft202012Validator(SHOWN[row.get("tool", "motion_keyframe")]["inputSchema"]).validate(row["request"])
            seen += 1
        self.assertGreater(seen, 25)


class Examples(unittest.TestCase):
    """What stands in a contract as an example goes through the same door as the request of a model."""

    def setUp(self):
        held = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(held.cleanup)
        self.home = Path(held.name)
        for name in ("jobs", "inbox", "motions"):
            (self.home/name).mkdir()
        patched = mock.patch.object(plugin, "HOME", self.home)
        patched.start()
        self.addCleanup(patched.stop)

    def test_every_example_is_accepted(self):
        """Up to the point where a worker would start: every check of an admission is behind it then."""
        seen = []
        (self.home/"inbox/walk.npz").write_bytes(b"clip")
        with mock.patch.object(plugin.subprocess, "Popen", side_effect=OSError("held back")), mock.patch.object(plugin, "ready_models", return_value=[plugin.DEFAULT]):
            for tools in (SHOWN, LISTED):
                for tool in tools.values():
                    for name, args, part in examples(tool):
                        with self.subTest(tool=tool["name"], calls=name, args=args):
                            if name is None:
                                forms = [part, *(part[key] for key in ("items", "additionalProperties") if isinstance(part.get(key), dict))]
                                self.assertTrue(any(Draft202012Validator(form).is_valid(args) for form in forms))
                            elif name in plugin.rlink.SUBMIT:
                                with self.assertRaisesRegex(OSError, "held back"):
                                    plugin.call(name, args)
                            else:
                                self.assertTrue(plugin.call(name, args))
                            seen.append((tool["name"], name))
        for tool, calls in (("motion_keyframe",)*2, ("motion_keyframe", "motion_guide"), ("motion_compose",)*2, ("kimodo_generate",)*2, ("motion_scene",)*2):
            self.assertIn((tool, calls), seen)

    def made(self, name):
        """The example of a tool, carried out in this process."""
        import engine
        args, before = next(args for tool, args, _ in examples(SHOWN[name]) if tool == name), set((self.home/"jobs").iterdir())
        with mock.patch.object(plugin.subprocess, "Popen", side_effect=OSError("held back")), self.assertRaisesRegex(OSError, "held back"):
            plugin.call(name, args)
        job, = set((self.home/"jobs").iterdir())-before
        with mock.patch.object(engine, "HOME", self.home), mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES="-1"):
            engine.work(job)
        status = json.loads((job/"status.json").read_text("utf8"))
        self.assertEqual(status["state"], "done", status.get("error"))
        return args, job, status["result"]

    def test_the_examples_run(self):
        """motion_keyframe: it passes with nothing to mend, and the cup is where the hand carried it. motion_compose: that take, slower."""
        import numpy as np
        args, job, result = self.made("motion_keyframe")
        self.assertTrue(result["keys"]["passed"], result["keys"].get("warnings"))
        self.assertEqual(result["keys"]["interaction"]["worst"], [])
        cup = json.loads((job/"objects.json").read_text("utf8"))["objects"][0]
        end = args["poses"][-1]["rightHand"]["position"]
        self.assertLess(np.linalg.norm(np.array(cup["positions"][-1])-end), .03, cup["name"])
        shutil.copyfile(job/"motion.npz", self.home/"inbox/walk.npz")
        clip = next(args for tool, args, _ in examples(SHOWN["motion_compose"]) if tool == "motion_compose")
        self.assertFalse(plugin.rlink.bakes("motion_compose", clip))
        _, job, result = self.made("motion_compose")
        self.assertEqual(len(np.load(job/"motion.npz")["posed_joints"]), 76)


class Asked(unittest.TestCase):
    def test_the_guide_has_the_whole_contract(self):
        hand = plugin.call("motion_guide", dict(contract="motion_keyframe", fields=["poses.leftHand"]))
        self.assertEqual(hand["fields"]["poses.leftHand"], FULL["motion_keyframe"]["inputSchema"]["properties"]["poses"]["items"]["properties"]["leftHand"])
        self.assertTrue(hand["readOnly"])
        whole = plugin.call("motion_guide", dict(contract="motion_loop"), workbench=True)
        self.assertEqual((whole["contract"], whole["tool"]), (FULL["motion_loop"]["inputSchema"], "motion_loop"))
        self.assertEqual(plugin.call("motion_guide", dict(contract="kimodo_review"))["description"], FULL["kimodo_review"]["description"])
        both = plugin.call("motion_guide", dict(contract="kimodo_status", topics=["engine"]), workbench=True)
        self.assertEqual((both["contract"], both["topics"][0]["topic"]), (FULL["kimodo_status"]["inputSchema"], "engine"))
        for name in ("motion_loop", "kimodo_status", "kimodo_cancel", "motion_guide"):
            public = plugin.call("motion_guide", dict(contract=name))
            self.assertEqual(public["contract"], plugin.TOOLS[name]["inputSchema"])
        with self.assertRaisesRegex(ValueError, "There is no tool 'motion_key'"):
            plugin.call("motion_guide", dict(contract="motion_key"))
        with self.assertRaisesRegex(ValueError, 'tool name.*"contract"'):
            plugin.call("motion_guide", dict(fields=["poses"]))

    def test_a_refusal_says_where_to_read_on(self):
        with self.assertRaises(ValueError) as caught:
            plugin.call("motion_keyframe", dict(poses=[dict(frame=0, leftHand=dict(position="there")), dict(frame=30)]))
        said = plugin.hosted().refused("motion_keyframe", caught.exception)
        at = said.index("See motion_guide ")
        self.assertIn("leftHand.position", said[:at])
        answer = plugin.call("motion_guide", json.loads(said[at+len("See motion_guide "):-1]))
        self.assertIn("position", answer["fields"]["poses.leftHand"]["properties"])

    def test_a_shortened_answer_says_which_part_is_short(self):
        answer = plugin.call("motion_guide", dict(contract="motion_scene", fields=["performers"]))
        self.assertEqual((answer["shorter"], answer["note"]), (["performers"], short.SHORTENED))
        self.assertNotIn("shorter", plugin.call("motion_guide", dict(contract="motion_scene", fields=["performers.poses"])))


if __name__ == "__main__":
    unittest.main()
