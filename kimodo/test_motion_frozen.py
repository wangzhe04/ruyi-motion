"""From 2.3 on the old fields of an answer say only what engine 2.2 said.

A released Ruyi (3.1, 3.2) calls a finished job invalid when an old field holds a word that it does not know. So whatever is new goes into a field
of its own, and frozen_2_2.json lists the words of 2.2. A new word turns this test red. If it is wanted all the same, it gets a line under "added"
with the reason. Two halves, because neither sees everything:

  Words    what the source can say, collected without running it. This also covers the tools that need a solver, a model or an editor.
  Answers  what small jobs really say, field by field, beside the answers that 2.2 gave to the same requests.

Tools without a recorded answer stand under "notRecorded" with the reason. For them only the first half speaks.

  python test_motion_frozen.py record ENGINE      the words and answers of another engine (its folder kimodo), written into the two files beside this
  python test_motion_frozen.py compare OLD NEW    two studios with the same job ids, for example of one benchmark run by two engines

No solver, no model, no graphics card."""
import ast
from contextlib import redirect_stderr
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

HERE = Path(__file__).resolve().parent
FROZEN, ANSWERS = HERE/"frozen_2_2.json", HERE/"frozen_2_2_answers.json"
WORD = re.compile(r"[A-Za-z][\w.-]{0,59}")
HEX = re.compile(r"[a-f0-9]{32,64}")
# Fields of an answer that hold one of a few words. A host or a model decides by them.
FIELDS = "status", "state", "code", "stage", "kind", "fidelity", "schema", "action", "metric", "reason"
# Where the tools that cannot be asked here put their results together. The names that are written down in these functions are the fields.
RESULTS = {"motion_follow.py": ("follow",), "motion_keys.py": ("keyframe", "extras", "drafted", "assess", "read_back", "_verified"), "motion_fit_solve.py": ("fit", "take", "judged"),
           "motion_cast_files.py": ("deliver", "summary"), "motion_interaction.py": ("report", "of_file", "public", "worst"), "motion_asset.py": ("execute",),
           "motion_editor.py": ("deliver", "deliver_playback"), "engine.py": ("generate", "_publish_generated", "film", "_score")}
# Shipped programs that never write an answer of a job.
TOOLS = "install.py", "preflight.py", "prepare_runtime.py", "test_offline.py", "verify_editors.py", "editor.py"


# The words of the source ---------------------------------------------------------------------------------------------------------------------

def shipped(folder=HERE):
    from runtime_payload import RUNTIME
    return {name: (folder/name).read_text("utf8") for name in RUNTIME if name.endswith(".py") and "/" not in name and name not in TOOLS}


def constants(node, around=()):
    """The words that this expression can be. What is put together while running stands as it is written, so that a change shows."""
    if isinstance(node, ast.Constant):
        return {node.value} if isinstance(node.value, str) else set()
    if isinstance(node, ast.IfExp):
        return constants(node.body, around) | constants(node.orelse, around)
    if isinstance(node, ast.BoolOp):
        return set().union(*(constants(value, around) for value in node.values))
    if isinstance(node, ast.Name):
        for loop in around:                                    # for name in ("effector_targets", "limb_reach")
            for step in getattr(loop, "generators", [loop]):
                if isinstance(step.target, ast.Name) and step.target.id == node.id and isinstance(step.iter, (ast.Tuple, ast.List)):
                    return set().union(*(constants(value, around) for value in step.iter.elts))
    return {ast.unparse(node)}


def walk(node, around=()):
    """Every node with the loops around it, the nearest first."""
    yield node, around
    if isinstance(node, (ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp, ast.For)):
        around = (node, *around)
    for child in ast.iter_child_nodes(node):
        yield from walk(child, around)


def pairs(node):
    """The names and values of a dict that is written down here."""
    if isinstance(node, ast.Call):
        return {word.arg: word.value for word in node.keywords if word.arg}
    return {key.value: value for key, value in zip(node.keys, node.values) if isinstance(key, ast.Constant)} if isinstance(node, ast.Dict) else {}


def named(node):
    """The fields that this piece of code writes."""
    if isinstance(node, ast.Assign):
        return {target.slice.value for target in node.targets if isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant) and isinstance(target.slice.value, str)}
    if isinstance(node, ast.Call) and ast.unparse(node.func) != "dict" and getattr(node.func, "attr", "") != "update":
        return set()                                           # The names of the arguments of any other function.
    return set(pairs(node))


def collect(sources):
    """Field -> words, from the text of the engine's files."""
    found = {name: set() for name in (*FIELDS, "check", "review", "file", "setting", "rlink", "artifact", "progress", "result", "look")}
    for name, text in sources.items():
        for node, around in walk(ast.parse(text)):
            row = pairs(node)
            if isinstance(node, ast.FunctionDef) and node.name in RESULTS.get(name, ()):
                found["result"] |= {f"{name[:-3]} {key}" for part in ast.walk(node) for key in named(part)}
            if name == "motion_follow.py" and "kind" in row:
                found["look"] |= set(row)
            for field in FIELDS:
                if field in row:
                    found[field] |= {word for word in constants(row[field], around) if WORD.fullmatch(word)} if not isinstance(row[field], ast.Name) else set()
            if "name" in row and "status" in row and name in ("motion_hyperlink.py", "motion_cast_files.py", "engine.py", "plugin.py"):
                found["check"] |= constants(row["name"], around)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and re.fullmatch(r"review_[a-z_]+|[a-z]+_evidence", node.value):
                found["review"].add(node.value)
            if isinstance(node, ast.Call) and node.args and "progress" in ast.unparse(node.func):
                found["progress"] |= {word for word in constants(node.args[0], around) if word != ast.unparse(node.args[0])}
            if name in ("motion_hyperlink.py", "motion_cast_files.py", "engine.py"):
                receipt(node, row, found)
    return {field: sorted(words) for field, words in found.items()}


def receipt(node, row, found):
    """The names of the fields of a receipt and of its files, the kinds of files, and the settings."""
    if "schema" in row and ast.unparse(row["schema"]).endswith("SCHEMA") and "artifacts" in row:
        found["rlink"] |= set(row)
        if isinstance(settings := row.get("settings"), ast.DictComp):
            found["setting"] |= set().union(*map(constants, settings.generators[0].iter.elts))
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant):
                owner, key = ast.unparse(target.value), target.slice.value
                if owner in ("manifest", "item"):
                    found["rlink" if owner == "manifest" else "artifact"].add(key)
                if owner == "manifest['settings']":
                    found["setting"].add(key)
                if (owner, key) == ("manifest", "settings"):
                    found["setting"] |= set().union(*map(constants, node.value.generators[0].iter.elts)) if isinstance(node.value, ast.DictComp) else set(pairs(node.value))
            elif isinstance(target, ast.Name) and target.id == "item":
                found["artifact"] |= set(row_of(node.value))
    if isinstance(node, ast.Call) and ast.unparse(node.func) == "item.update":
        found["artifact"] |= set(pairs(node))
        for part in node.args:
            if isinstance(part, ast.DictComp):
                found["artifact"] |= set().union(*map(constants, part.generators[0].iter.elts)) if isinstance(part.generators[0].iter, ast.Tuple) else set()
    if isinstance(node, ast.FunctionDef) and node.name == "kind":
        found["file"] |= {" ".join(ast.unparse(part).strip("'") for part in told.value.elts) for told in ast.walk(node) if isinstance(told, ast.Return)}
    if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "KINDS" and isinstance(node.value, ast.Dict):
        found["file"] |= {" ".join(ast.literal_eval(value)) for value in node.value.values}


def row_of(node):
    return pairs(node) if isinstance(node, (ast.Call, ast.Dict)) else {}


def spoken():
    """What the running engine knows by itself: its operations, what it tells a host that it can do, and the kinds of findings."""
    import motion_craft
    import motion_hyperlink as rlink
    import motion_rules
    offered = rlink.capabilities()
    return dict(operation=sorted(rlink.SUBMIT), capability=sorted(offered["capabilities"]), limit=sorted(offered["limits"]),
                finding=sorted(motion_rules.FINDINGS), category=sorted(motion_rules.SCORE["categories"]), craft=sorted(motion_craft.TYPES))


def words(folder=HERE):
    return dict(collect(shipped(folder)), **spoken())


def news(found, frozen):
    """Words that 2.2 did not have and that nobody has given a reason for."""
    return [f"{field}: {word}" for field, rows in found.items() for word in rows
            if word not in frozen["words"].get(field, ()) and word not in frozen["added"].get(field, {})]


# The answers of small jobs -------------------------------------------------------------------------------------------------------------------

def shape(node, at=""):
    """Where -> what stands there: kinds of values, and words as they are. No numbers, no sentences, no digests. A name that is a path or a digest
    is data and counts as *."""
    found = {}

    def add(place, what):
        found.setdefault(place, set()).add(what)

    def look(node, at):
        if isinstance(node, dict):
            add(at, "an object")
            for key, value in node.items():
                look(value, f"{at}.*" if "/" in key or HEX.fullmatch(key) else f"{at}.{key}")
        elif isinstance(node, list):
            add(at, "a list")
            for value in node:
                look(value, at+"[]")
        elif node is None or isinstance(node, bool):
            add(at, {None: "nothing", True: "yes or no", False: "yes or no"}[node])
        elif isinstance(node, str):
            add(at, f"'{node}'" if WORD.fullmatch(node) and not HEX.fullmatch(node) else "text")
        else:
            add(at, "a number")
    look(node, at)
    return found


def differences(old, new, added=()):
    """What an old field says in another way than before. Whole new fields of the receipt are fine if somebody wrote down why they are there."""
    was, now = shape(old), shape(new)
    fine = tuple(f".rlink.{name}" for name in added)
    is_new = lambda at: at.startswith(fine) and re.match(r"[.\[]|$", at[max(len(row) for row in fine if at.startswith(row)):])  # noqa: E731
    rows = [f"{at} is gone" for at in was if at not in now]
    rows += [f"{at} is new" for at in now if at not in was and not (fine and is_new(at))]
    return sorted(rows+[f"{at} says {what}" for at in now if at in was for what in now[at]-was[at]])


def clip(frames=61, speed=0., cycles=0, arm=None):
    """Somebody who stands or walks with straight legs. arm turns the right arm: degrees per frame."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    t, turned = np.arange(frames)/30, np.tile(np.eye(3), (frames, 77, 1, 1))
    root = np.tile([0., .93, 0.], (frames, 1))
    root[:, 2] = speed*t
    if cycles:
        for joint, sign in ((67, 1.), (72, -1.)):              # LeftLeg, RightLeg
            turned[:, joint] = Rotation.from_euler("x", (sign*.35*np.sin(2*np.pi*cycles*np.arange(frames)/(frames-1)))[:, None]).as_matrix()
    if arm is not None:
        turned[:, 40] = Rotation.from_euler("z", arm(np.arange(frames))[:, None], degrees=True).as_matrix()
    return dict(local_rot_mats=turned, root_positions=root)


def requests():
    """Name -> tool and arguments. Together they fill as many fields as jobs without a solver, a model or an editor can."""
    walk, stand, wave_, sound = "inbox/walk.npz", "inbox/stand.npz", "inbox/wave.npz", "inbox/beat.wav"
    plain = dict(blender=False, unreal=False)
    room = [dict(mode="inside", joint="body", boxMin=[-2, -1, -2], boxMax=[2, 3, .4], radiusMetres=.05), dict(mode="reach", joint="left-hand", position=[0, 1.2, .4])]
    things = [dict(joint="left-foot", mode="avoid", boxMin=[-1, -1, .3], boxMax=[1, 1, .6]), dict(joint="right-hand", mode="contact", position=[-.4, 1., .2])]
    joints = dict(activity="walk", style="neutral", limits=[dict(metric="leftThighSwing", kind="hard", maxDegrees=5), dict(metric="neckSwing", kind="soft", maxDegrees=2)])
    hand = [dict(joint="left-hand", frame=12, position=[.6, 1.3, .2])]
    limits = dict(maxRootStepMetres=.001, peakRotationDegrees=1, maxContactStepMetres=.001, maxContactDriftMetres=.001)
    return {
        "join": ("motion_compose", dict(plain, clips=[dict(source=walk), dict(source=stand)], blendFrames=8, stabilizeFeet=True)),
        "join and repair": ("motion_compose", dict(plain, clips=[dict(source=walk, endFrame=40, speed=1.2), dict(source=stand, blendFrames=10)], repairSeams=True,
                                                   repair=True, groundMetres=0, lockFeet=True, targets=hand, glb=True)),
        "judge an edit": ("motion_compose", dict(plain, clips=[dict(source=walk)], space=room, scene=things, repairScene=True, biomechanics=joints, repairBiomechanics=True, craft=dict(types=["locomotion"]),
                                                 groundMetres=0)),
        "for unreal": ("motion_compose", dict(clips=[dict(source=wave_)], unreal=True, blender=False, rootMotion="inPlace")),
        "new timing": ("motion_compose", dict(plain, clips=[dict(source=wave_, sourceFps=30)], groundMetres=0, expectedFrames=61,
                                              timeMap=dict(startFrame=5, endFrame=55, keys=[dict(frame=25, sourceFrame=27), dict(frame=35, sourceFrame=33)]))),
        "loop": ("motion_loop", dict(plain, source=walk, loopMode="travel", blendFrames=8, searchFrames=4, groundMetres=0, repair=True)),
        "measure": ("motion_analyze", dict(source=walk)),
        "measure everything": ("motion_analyze", dict(source=walk, groundMetres=0, loopMode="travel", limits=limits, targets=hand, space=room, scene=things, biomechanics=joints,
                                                      craft=dict(types=["functional", "locomotion"]))),
        "judge what stands around": ("motion_analyze", dict(source=wave_, interaction=dict(all=True, scene=dict(obstacles=[
            dict(name="post", boxMin=[-.75, 0, -.1], boxMax=[-.35, 1.4, .1])])))),
        "choose": ("motion_audition", dict(motions=[walk, stand], intent="walk", groundMetres=0, limits=limits, criteria=dict(speedMin=.5, displacementMinMetres=1), space=room, scene=things,
                                           biomechanics=joints, craft=dict(types=["locomotion"]), briefId="f"*64)),
        "choose beside a reference": ("motion_audition", dict(motions=[walk, stand], reference=wave_, criteria=dict(framesMin=60))),
        "choose by phases": ("motion_audition", dict(motions=[walk, stand], phases=[dict(startFrame=0, endFrame=30, intent="walk"), dict(startFrame=30, endFrame=61, intent="idle", criteria=dict(framesMin=31))])),
        "advice on a stop": ("motion_audition", dict(motions=["inbox/stop.npz"], groundMetres=0, suggestTimeMap=dict(startFrame=0, endFrame=90, maxRootOffsetMetres=.5), phases=[
            dict(startFrame=0, endFrame=60, intent="stop", criteria=dict(endSpeedMax=.55)), dict(startFrame=60, endFrame=90, criteria=dict(framesMin=30))])),
        "a file for the player": ("kimodo_review", dict(source=walk, viewOnly=True, others=[stand])),
        "a GLB": ("kimodo_convert", dict(source=walk, to="glb")),
        "a BVH": ("kimodo_convert", dict(source=walk, to="soma-bvh")),
        "listen": ("motion_listen", dict(source=sound, words=[dict(text="one", startMs=500, endMs=800)])),
        "a style": ("motion_perform", dict(plain, source=wave_, style=dict(tired=.6), alive=.5, face=True, chains=[dict(name="tail", kind="tail")])),
        "too short": ("motion_compose", dict(plain, clips=[dict(source=walk)], expectedFrames=7)),
    }


class Studio:
    """A folder with a few clips, and jobs that are worked off in this process."""

    def __init__(self, engine_folder=HERE):
        if str(engine_folder) != sys.path[0]:
            sys.path.insert(0, str(engine_folder))
        import engine
        import plugin
        if Path(plugin.__file__).resolve().parent != Path(engine_folder).resolve():
            raise RuntimeError("Another engine is loaded already")
        self.engine, self.plugin = engine, plugin

    def __enter__(self):
        import numpy as np
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.home = Path(self.folder.name).resolve()
        for sub in ("jobs", "inbox", "motions"):
            (self.home/sub).mkdir()
        self.patches = [patch.object(module, "HOME", self.home) for module in (self.plugin, self.engine)]
        for row in self.patches:
            row.start()
        from test_motion_time_suggestion import approach
        stop = dict(zip(("local_rot_mats", "root_positions"), approach()))
        for name, data in dict(walk=clip(speed=.9, cycles=2), stand=clip(), wave=clip(arm=lambda f: 70*np.tanh((f-30)/6)), stop=stop).items():
            np.savez(self.home/"inbox"/(name+".npz"), **data)
        t = np.arange(16000*4)/16000
        beat = np.sin(2*np.pi*110*t)*np.exp(-(t % .5)*18)
        with wave.open(str(self.home/"inbox/beat.wav"), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(16000)
            out.writeframes((beat*20000).astype("<i2").tobytes())
        return self

    def __exit__(self, *_):
        for row in reversed(self.patches):
            row.stop()
        self.folder.cleanup()

    def ask(self, name, tool, args, **more):
        from motion_hyperlink import sha256, sources
        args = dict(args, idempotencyKey=hashlib.sha256(name.encode()).hexdigest()[:32], expectedSources={path: sha256(self.home/path) for path in sources(args)})
        with patch.object(self.plugin.subprocess, "Popen", return_value=SimpleNamespace(pid=os.getpid())):
            job = self.home/"jobs"/self.plugin.call(tool, args, **more)["id"]
        with redirect_stderr(io.StringIO()):
            self.engine.work(job)                              # The worker's part, in this process.
        return self.plugin.call("kimodo_status", dict(id=job.name))


def still(answer):
    """An answer without what is different every time."""
    if isinstance(answer, dict):
        return {key: still(value) for key, value in answer.items() if key not in ("timing", "log")}
    return [still(value) for value in answer] if isinstance(answer, list) else answer


def record(folder):
    """Write down the words and the answers of the engine in this folder."""
    with Studio(folder) as studio:
        if hasattr(studio.plugin.rlink, "request_digest"):
            raise SystemExit("This engine is newer than 2.2 and must not say what 2.2 said")
        frozen = dict(json.loads(FROZEN.read_text("utf8")), engine=studio.plugin.VERSION, words=words(folder))
        rows = {name: dict(tool=tool, answer=still(studio.ask(name, tool, args))) for name, (tool, args) in requests().items()}
    text = lambda rows: ",\n".join(f"  {json.dumps(name)}: {json.dumps(row, ensure_ascii=False)}" for name, row in rows.items())  # noqa: E731
    parts = [f" {json.dumps(key)}: "+("{\n"+text(value)+"\n }" if isinstance(value, dict) and value else json.dumps(value, ensure_ascii=False)) for key, value in frozen.items()]
    FROZEN.write_text("{\n"+",\n".join(parts)+"\n}\n", "utf8", newline="\n")
    ANSWERS.write_text(f'{{"engine": {json.dumps(frozen["engine"])}, "answers": {{\n{text(rows)}\n}}}}\n', "utf8", newline="\n")


class Words(unittest.TestCase):
    def setUp(self):
        self.frozen = json.loads(FROZEN.read_text("utf8"))

    def test_the_source_has_no_new_word_for_an_old_field(self):
        found = words()
        self.assertEqual(news(found, self.frozen), [], "New words belong into a new field. See the head of this file.")
        # A search that finds nothing would never complain. What 2.2 could say is still there, or somebody has written down that it is gone.
        gone = [f"{field}: {word}" for field, rows in self.frozen["words"].items() for word in rows if word not in found[field] and word not in self.frozen["gone"].get(field, {})]
        self.assertEqual(gone, [])
        self.assertTrue(all(len(reason) > 20 for rows in (*self.frozen["added"].values(), *self.frozen["gone"].values(), self.frozen["notRecorded"]) for reason in (rows.values() if isinstance(rows, dict) else [rows])))

    def test_every_kind_of_new_word_is_seen(self):
        """Each line below is what a careless change would look like."""
        sources = shipped()
        for name, line, seen in (
                ("motion_hyperlink.py", 'checks.append(dict(name="skin_steady", status="inconclusive"))', "check: skin_steady"),
                ("motion_hyperlink.py", 'checks += [dict(name=name, status="passed") for name in ("limb_reach", "wrist_total")]', "check: wrist_total"),
                ("motion_cast_files.py", 'checks.append(dict(name=key+"_steady", status="passed"))', "check: key + '_steady'"),
                ("motion_quality.py", 'issues.append(dict(metric="skinLeapMetres", value=1., limit=0., action="review_root"))', "metric: skinLeapMetres"),
                ("motion_quality.py", 'FOUND = {"skin": "review_skin"}', "review: review_skin"),
                ("motion_follow.py", 'look.append(dict(kind="other-person", frame=1))', "kind: other-person"),
                ("engine.py", 'save(status, dict(id="", state="paused"))', "state: paused"),
                ("engine.py", 'done.update(state="partial", code="motion.incomplete")', "code: motion.incomplete"),
                ("engine.py", 'manifest["score"] = 1', "rlink: score"),
                ("motion_hyperlink.py", 'item["skin"] = 1', "artifact: skin"),
                ("motion_hyperlink.py", 'item.update(skin=1)', "artifact: skin"),
                ("motion_hyperlink.py", 'manifest["settings"]["unity"] = True', "setting: unity"),
                ("motion_hyperlink.py", 'def kind(name, args):\n    return "motion.findings", "metadata"', "file: motion.findings metadata"),
                ("motion_follow.py", 'look.append(dict(kind="unseen", seconds=2.))', "look: seconds"),
                ("motion_follow.py", 'def follow(job, args, progress):\n    return dict(film=dict(rules=1))', ["result: motion_follow film", "result: motion_follow rules"]),
                ("motion_keys.py", 'def assess():\n    keys["base"] = 1', "result: motion_keys base"),
                ("motion_follow.py", 'progress("reading the film")', "progress: reading the film")):
            with self.subTest(seen):
                self.assertEqual(news(collect({name: sources[name]+"\n"+line+"\n"}), self.frozen), seen if isinstance(seen, list) else [seen])
        found = spoken()
        for field in found:
            with self.subTest(field):
                self.assertEqual(news({field: [*found[field], "unity"]}, self.frozen), [field+": unity"])


class Answers(unittest.TestCase):
    def test_a_change_of_an_old_field_is_seen(self):
        old = dict(state="done", files=["jobs/a/b"], rlink=dict(checks=[dict(name="limb_reach", status="passed")], sourceHashes={"inbox/a.npz": "a"*64}, artifacts=[dict(frames=3, start=None)]))

        def after(change):
            new = json.loads(json.dumps(old))
            change(new)
            return differences(old, new, ("request",))
        self.assertEqual(after(lambda a: None), [])
        self.assertEqual(after(lambda a: a["rlink"].update(request="b"*64, sourceHashes={"inbox/b.npz": "c"*64})), [])
        self.assertEqual(after(lambda a: a["rlink"].update(requests=1)), [".rlink.requests is new"])
        self.assertEqual(after(lambda a: a["rlink"]["checks"].append(dict(name="skin", status="passed"))), [".rlink.checks[].name says 'skin'"])
        self.assertEqual(after(lambda a: a["rlink"]["checks"][0].update(rules=3)), [".rlink.checks[].rules is new"])
        self.assertEqual(after(lambda a: a["rlink"]["artifacts"][0].update(frames="3 frames")), [".rlink.artifacts[].frames says text"])
        self.assertEqual(after(lambda a: a["rlink"]["artifacts"][0].pop("start")), [".rlink.artifacts[].start is gone"])
        self.assertEqual(after(lambda a: a.update(rules=3)), [".rules is new"])

    def test_small_jobs_answer_as_2_2_did(self):
        frozen, recorded = json.loads(FROZEN.read_text("utf8")), json.loads(ANSWERS.read_text("utf8"))
        self.assertEqual(recorded["engine"], frozen["engine"])
        asked = requests()
        self.assertEqual({name: tool for name, (tool, _) in asked.items()}, {name: row["tool"] for name, row in recorded["answers"].items()})
        # Every tool has an answer to compare with, or a reason why not.
        self.assertEqual({row["tool"] for row in recorded["answers"].values()} | set(frozen["notRecorded"]), set(frozen["words"]["operation"]))
        with Studio() as studio:
            for name, (tool, args) in asked.items():
                with self.subTest(name):
                    self.assertEqual(differences(recorded["answers"][name]["answer"], still(studio.ask(name, tool, args)), frozen["added"].get("rlink", ())), [])


if __name__ == "__main__":
    if sys.argv[1:2] == ["record"]:
        record(Path(sys.argv[2]).resolve())
    elif sys.argv[1:2] == ["compare"]:
        allowed = json.loads(FROZEN.read_text("utf8"))["added"].get("rlink", ())
        found, read = [], lambda path: still(json.loads(path.read_text("utf8")))
        jobs = [(path, Path(sys.argv[3])/"jobs"/path.parent.name/"status.json") for path in sorted(Path(sys.argv[2]).glob("jobs/*/status.json"))]
        both = [(old, new) for old, new in jobs if new.is_file()]
        for old, new in both:
            found += [f"{old.parent.name}: {row}" for row in differences(read(old), read(new), allowed)]
        print("\n".join(found), f"{len(both)} jobs compared, {len(jobs)-len(both)} without a partner, {len(found)} differences", sep="\n")
        raise SystemExit(bool(found) or not both)
    else:
        unittest.main()
