"""From 2.3 on the old fields of an answer say only what engine 2.2 said.

A released Ruyi (3.1, 3.2) calls a finished job invalid when an old field holds a word that it does not know. So whatever is new goes into a field
of its own, and frozen_2_2.json lists the words of 2.2. A new word turns this test red. If it is wanted all the same, it gets a line under "added"
with the reason. Two halves, because neither sees everything:

  Words    what the source can say, collected without running it. This also covers the tools that need a solver, a model or an editor.
           A name is followed to what its function assigns to it, a call to the returns of a function of the same file. CARELESS changes
           today's source in memory and proves that this still sees it.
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
FIELDS = "status", "state", "code", "stage", "kind", "fidelity", "schema", "action", "metric", "reason", "reasons", "unit", "role", "type", "source"
# The contracts of requests are full of type and role words, and of sources that only describe an argument. These three count where answers are written.
ONLY = dict.fromkeys(("role", "type", "source"), ("engine.py", "motion_hyperlink.py", "motion_cast_files.py", "motion_quality.py", "motion_biomechanics.py"))
# What the editor bridge grants is narrower than what motion_compose takes: a host knows only travel and inPlace for a character.
SCOPES = ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda
# Where the tools that cannot be asked here put their results together. The names that are written down in these functions are the fields.
RESULTS = {"motion_follow.py": ("follow",), "motion_keys.py": ("keyframe", "extras", "drafted", "assess", "describe", "read_back", "_verified"), "motion_fit_solve.py": ("fit", "take", "judged"),
           "motion_cast_files.py": ("deliver", "summary"), "motion_interaction.py": ("report", "of_file", "public", "worst"), "motion_asset.py": ("execute",),
           "motion_editor.py": ("deliver", "deliver_playback"), "engine.py": ("generate", "_publish_generated", "film", "_score")}
# Whatever is measured of a motion gets its name in these files. The names stand in tables and tuples there, not only beside the word metric.
MEASURES = "motion_biomechanics.py", "motion_quality.py", "motion_scene.py", "motion_space.py", "motion_audition.py", "motion_edit.py", "motion_join.py"
MEASURE = re.compile(r"[a-z]+[A-Z]\w*(?:Metres|Degrees|Seconds|Fraction|PerSecond|Flexion|Swing|Twist|Yaw|Frames|Steps)|[a-z]+(?:Metres|Degrees|Fraction)")
# Shipped programs that never write an answer of a job.
TOOLS = "install.py", "preflight.py", "prepare_runtime.py", "test_offline.py", "verify_editors.py", "editor.py"


# The words of the source ---------------------------------------------------------------------------------------------------------------------

# It writes rlink.findings and nothing else: a field that only hosts get that ask for it, with words of its own. test_motion_findings holds them against its form.
APART = "motion_findings.py", "motion_said.py"                  # motion_said names the sentences for that list only.


def shipped(folder=HERE):
    from runtime_payload import RUNTIME
    return {name: (folder/name).read_text("utf8") for name in RUNTIME if name.endswith(".py") and "/" not in name and name not in (*TOOLS, *APART)}


class Text(str):
    """What nobody can tell from the text alone: it stands as it is written."""


def written_as(node):
    return {Text(ast.unparse(node))}


def constants(node, around=(), seen=frozenset()):
    """The words that this expression can be. A name is followed to what its function gives it, a call to what a function of the same file returns."""
    of = lambda *nodes: set().union(*(constants(part, around, seen) for part in nodes))  # noqa: E731
    if isinstance(node, ast.Constant):
        return {node.value} if isinstance(node.value, str) else set()
    if isinstance(node, ast.IfExp):
        return of(node.body, node.orelse)
    if isinstance(node, ast.BoolOp):
        return of(*node.values)
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return of(*node.elts)
    if isinstance(node, ast.Starred):
        return of(node.value)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add) and any(isinstance(side, (ast.List, ast.Tuple)) for side in (node.left, node.right)):
        return of(node.left, node.right)                      # Two lists. Two strings put together stay text.
    if isinstance(node, (ast.ListComp, ast.GeneratorExp, ast.SetComp)):
        return constants(node.elt, (node, *around), seen)
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
        return of(node.value)
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Dict):
        return of(*node.value.values)
    if isinstance(node, ast.Call):
        if ast.unparse(node.func) == "next" and node.args:
            return of(*node.args)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "get" and isinstance(node.func.value, ast.Dict):
            return of(*node.func.value.values, *node.args[1:])
        returns = returned(node, around, seen)
        return written_as(node) if returns is None else set().union(*(constants(value, inside, then) for value, inside, then in returns))
    if isinstance(node, ast.Name):
        return name_words(node.id, around, seen)
    return written_as(node)


def name_words(name, around, seen):
    for loop in around:                                        # for name in ("effector_targets", "limb_reach")
        for step in getattr(loop, "generators", [loop] if isinstance(loop, ast.For) else []):
            targets = step.target.elts if isinstance(step.target, ast.Tuple) else [step.target]
            for place, target in enumerate(targets):
                if isinstance(target, ast.Name) and target.id == name:
                    if not isinstance(step.iter, (ast.Tuple, ast.List)):
                        return {Text(name)}
                    return set().union(*(taken(value, place if isinstance(step.target, ast.Tuple) else None, around[1:], seen) for value in step.iter.elts))
    scopes = [node for node in around if isinstance(node, SCOPES)]
    for k, scope in enumerate(scopes):
        given = {arg.arg for arg in ast.walk(scope.args) if isinstance(arg, ast.arg)} if hasattr(scope, "args") else set()
        rows = bindings(scope, tuple(scopes[k+1:])).get(name)
        if rows is None and name not in given:
            continue
        if (scope, name) in seen:                              # reasons = reasons[:2] + ["weak_cues"]
            return set()
        found = {Text(name)} if name in given else set()
        return found.union(*({Text(name)} if value is None else taken(value, place, inside, seen | {(scope, name)}) for value, place, inside in rows or ()))
    return {Text(name)}


def taken(value, place, around, seen):
    """What a name gets from this expression, or from this place of it when a row of names takes it apart."""
    if place is None:
        return constants(value, around, seen)
    if isinstance(value, (ast.Tuple, ast.List)) and place < len(value.elts):
        return constants(value.elts[place], around, seen)
    if isinstance(value, ast.IfExp):
        return taken(value.body, place, around, seen) | taken(value.orelse, place, around, seen)
    returns = returned(value, around, seen) if isinstance(value, ast.Call) else None
    return written_as(value) if returns is None else set().union(*(taken(part, place, inside, then) for part, inside, then in returns))


def bindings(scope, outer):
    """Name -> everything that this function, or the file itself, gives it: (expression, place in it, what stands around)."""
    if not hasattr(scope, "bound"):
        scope.bound = {}

        def bind(target, value, inside, place=None):
            if isinstance(target, ast.Name):
                scope.bound.setdefault(target.id, []).append((value, place, inside))
            elif isinstance(target, (ast.Tuple, ast.List)):
                for k, part in enumerate(target.elts):
                    if isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == len(target.elts):
                        bind(part, value.elts[k], inside)
                    else:
                        bind(part, value, inside, k)

        for node, inside in walk(scope, outer):
            if next((part for part in inside if isinstance(part, SCOPES)), None) is not scope:
                continue
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)) and node.value is not None:
                for target in getattr(node, "targets", None) or [node.target]:
                    bind(target, node.value, inside)
            elif isinstance(node, ast.For):
                bind(node.target, None, inside)
            elif isinstance(node, ast.Call) and getattr(node.func, "attr", "") in ("append", "extend") and isinstance(node.func.value, ast.Name) and node.args:
                scope.bound.setdefault(node.func.value.id, []).append((node.args[0], None, inside))
    return scope.bound


def returned(call, around, seen):
    """(value, what stands around, seen) of every return of the function of this file that is called here. None if there is no such function."""
    name = call.func.id if isinstance(call.func, ast.Name) else call.func.attr if isinstance(call.func, ast.Attribute) and ast.unparse(call.func.value) == "self" else None
    module = around[-1] if around else None
    if not isinstance(module, ast.Module):
        return None
    if not hasattr(module, "defs"):
        module.defs = {}
        for node, inside in walk(module):
            if isinstance(node, ast.FunctionDef):
                module.defs.setdefault(node.name, []).append((node, inside))
    found = []
    for function, outer in module.defs.get(name, ()):
        if function in seen:
            return []
        for node, inside in walk(function, outer):
            if isinstance(node, ast.Return) and node.value is not None and next(part for part in inside if isinstance(part, SCOPES)) is function:
                found.append((node.value, inside, seen | {function}))
    return found or None


def walk(node, around=()):
    """Every node with the loops, functions and the file around it, the nearest first."""
    yield node, around
    if isinstance(node, (ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp, ast.For, *SCOPES)):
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
    found = {name: set() for name in (*FIELDS, "check", "review", "file", "setting", "rlink", "artifact", "progress", "result", "look", "measure", "editorRootMotion", "unclear")}
    for name, text in sources.items():
        for node, around in walk(ast.parse(text)):
            row = pairs(node)
            if isinstance(node, ast.FunctionDef) and node.name in RESULTS.get(name, ()):
                found["result"] |= {f"{name[:-3]} {key}" for part in ast.walk(node) for key in named(part)}
            if name == "motion_follow.py" and "kind" in row:
                found["look"] |= set(row)
            written = {**row, **{key: node.value for key in (named(node) if isinstance(node, ast.Assign) else ())}}
            said = [(field, value) for field, value in written.items() if field in FIELDS and name in ONLY.get(field, (name,))]
            said += [("reasons", value) for value in listed(node, "reasons")]
            if name.startswith("motion_editor"):
                said += [("editorRootMotion", value) for value in (*([written["rootMotion"]] if "rootMotion" in written else []), *granted(node))]
            for field, value in said:
                for word in constants(value, around):
                    plain = not isinstance(word, Text) and WORD.fullmatch(word)
                    # What nobody can tell from the text alone is written down as it stands there. Whoever adds such a place has to say what it can be.
                    found[field if plain else "unclear"].add(word if plain else f"{name[:-3]} {field}: {' '.join(word.split())[:80]}")
            if name in MEASURES:                               # metrics.update(heelLiftMetres=1.)
                found["measure"] |= {key for key in named(node) if isinstance(key, str) and MEASURE.fullmatch(key)}
            if name in MEASURES and isinstance(node, ast.Constant) and isinstance(node.value, str) and MEASURE.fullmatch(node.value):
                found["measure"].add(node.value)
            if "name" in row and "status" in row and name in ("motion_hyperlink.py", "motion_cast_files.py", "engine.py", "plugin.py"):
                found["check"] |= constants(row["name"], around)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and re.fullmatch(r"review_[a-z_]+|[a-z]+_evidence", node.value):
                found["review"].add(node.value)
            if isinstance(node, ast.Call) and node.args and "progress" in ast.unparse(node.func):
                found["progress"] |= {word for word in constants(node.args[0], around) if not isinstance(word, Text)}
            if name in ("motion_hyperlink.py", "motion_cast_files.py", "engine.py"):
                receipt(node, row, found)
    return {field: sorted(words) for field, words in found.items()}


def listed(node, field):
    """What goes into a list of this name after it was made: reasons = [...], reasons.append(...), row["reasons"] += [...]."""
    is_it = lambda part: isinstance(part, ast.Name) and part.id == field or isinstance(part, ast.Subscript) and getattr(part.slice, "value", None) == field  # noqa: E731
    if isinstance(node, (ast.Assign, ast.AugAssign)):
        return [node.value] if any(map(is_it, getattr(node, "targets", None) or [node.target])) else []
    return node.args[:1] if isinstance(node, ast.Call) and getattr(node.func, "attr", "") in ("append", "extend") and is_it(node.func.value) else []


def granted(node):
    """The words of root motion that the editor bridge takes: what it compares with, falls back on, or offers on the command line."""
    about = lambda part: re.search("root_?[Mm]otion", ast.unparse(part))  # noqa: E731
    if isinstance(node, ast.Compare) and about(node.left):
        return node.comparators
    if isinstance(node, ast.BoolOp) and isinstance(node.values[0], (ast.Name, ast.Subscript)) and about(node.values[0]):
        return node.values[1:]
    if isinstance(node, ast.Call) and node.args and getattr(node.args[0], "value", None) == "--root-motion":
        return [word.value for word in node.keywords if word.arg in ("choices", "default")]
    return []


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
                if owner == "item":
                    found["artifact"].add(key)
                if is_receipt(owner):
                    found["rlink"].add(key)
                if owner == "manifest['settings']":
                    found["setting"].add(key)
                if (owner, key) == ("manifest", "settings"):
                    found["setting"] |= set().union(*map(constants, node.value.generators[0].iter.elts)) if isinstance(node.value, ast.DictComp) else set(pairs(node.value))
            elif isinstance(target, ast.Name) and target.id == "item":
                found["artifact"] |= set(row_of(node.value))
    # The same fields by other ways: dict(manifest, film=...), {**manifest, ...}, manifest.update(film=...), |= and setdefault.
    base = node.args[0] if isinstance(node, ast.Call) and ast.unparse(node.func) == "dict" and node.args else \
        next((value for key, value in zip(node.keys, node.values) if key is None), None) if isinstance(node, ast.Dict) else None
    if base is not None and is_receipt(ast.unparse(base)):
        found["rlink"] |= set(pairs(node))
    if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "update" and is_receipt(ast.unparse(node.func.value)):
        found["rlink"] |= set(pairs(node)).union(*(pairs(part) for part in node.args))
    if isinstance(node, ast.Call) and ast.unparse(node.func) == "manifest.setdefault" and isinstance(node.args[0], ast.Constant):
        found["rlink"].add(node.args[0].value)
    if isinstance(node, ast.AugAssign) and isinstance(node.op, ast.BitOr) and ast.unparse(node.target) == "manifest":
        found["rlink"] |= set(pairs(node.value))
    if isinstance(node, ast.Call) and ast.unparse(node.func) == "item.update":
        found["artifact"] |= set(pairs(node))
        for part in node.args:
            if isinstance(part, ast.DictComp):
                found["artifact"] |= set().union(*map(constants, part.generators[0].iter.elts)) if isinstance(part.generators[0].iter, ast.Tuple) else set()
    if isinstance(node, ast.FunctionDef) and node.name == "kind":
        found["file"] |= {" ".join(ast.unparse(part).strip("'") for part in told.value.elts) for told in ast.walk(node) if isinstance(told, ast.Return)}
    if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "KINDS" and isinstance(node.value, ast.Dict):
        found["file"] |= {" ".join(ast.literal_eval(value)) for value in node.value.values}


def is_receipt(owner):
    return owner == "manifest" or owner.endswith("['rlink']")


def row_of(node):
    return pairs(node) if isinstance(node, (ast.Call, ast.Dict)) else {}


def spoken():
    """What the running engine knows by itself: its operations, what it tells a host that it can do, and the kinds of findings."""
    import motion_biomechanics
    import motion_craft
    import motion_editor
    import motion_hyperlink as rlink
    import motion_rules
    import plugin
    offered, choices = rlink.capabilities(), lambda tool, name: plugin.TOOLS[tool]["inputSchema"]["properties"][name]  # noqa: E731
    return dict(editor=sorted(motion_editor.TYPES), rootMotion=sorted(choices("motion_compose", "rootMotion")["enum"]), bodyMetric=sorted(motion_biomechanics.METRICS),
                bound=sorted(choices("motion_analyze", "limits")["properties"]), operation=sorted(rlink.SUBMIT), capability=sorted(offered["capabilities"]), limit=sorted(offered["limits"]),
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


# Advisory floor observations and coverage of the craft checks. Only these exact subtrees may be added.
# shortId stands beside id, for a reader who has to copy it. Hosts go on using id. verdict says in words what the fields have.
REVIEW_FIELDS = (".shortId", ".verdict", ".result.bodyFloor", ".rlink.analysis.bodyFloor", *(
    f"{root}.{field}" for root in (".result.loop", ".result.loop.before", ".result.loop.after", ".rlink.analysis.loop", ".rlink.artifacts[].loop.before", ".rlink.artifacts[].loop.after")
    for field in ("poseGapMetres", "sidewaysDriftMetres")), *(
    f"{root}.craft.general.facts.{field}" for root in (".result", ".rlink.analysis")
    for field in ("groundInferred", "groundMetres")), *(
    # Whether a fix was tried. A released Ruyi hands these rows on as they are and decides nothing by them.
    f"{root}.interaction.findings[].tried" for root in (".result", ".rlink.analysis")), *(
    # Hand coordinates and wrist error are measurements. Only the palm has a verdict. Artifact targets retain the old fields.
    f"{root}.targets[].{field}" for root in (".result", ".rlink.analysis") for field in ("position", "wrist")))


def differences(old, new, added=()):
    """What an old field says in another way than before. Whole new fields of the receipt are fine if somebody wrote down why they are there."""
    was, now = shape(old), shape(new)
    fine = tuple(f".rlink.{name}" for name in added)+REVIEW_FIELDS
    is_new = lambda at: at.startswith(fine) and re.match(r"[.\[]|$", at[max(len(row) for row in fine if at.startswith(row)):])  # noqa: E731
    rows = [f"{at} is gone" for at in was if at not in now]
    rows += [f"{at} is new" for at in now if at not in was and not (fine and is_new(at))]
    return sorted(rows+[f"{at} says {what}" for at in now if at in was for what in now[at]-was[at]])


JUDGED = "status", "state", "passed", "eligible", "recommendedIndex", "limit", "score", "selectionScore", "code", "phaseIntentStatus", "ranking", "reasons"


def verdicts(node, at=""):
    """Where -> verdict, for every single row. shape() puts the rows of a list together, so a check that goes from failed to passed would not show."""
    if isinstance(node, dict):
        own = {f"{at}.{key}": value for key, value in node.items() if key in JUDGED and not isinstance(value, (dict, list))}
        own.update({f"{at}.{key}[{k}]": part for key, value in node.items() if key in JUDGED and isinstance(value, list)
                    for k, part in enumerate(value) if not isinstance(part, (dict, list))})
        name = node.get("name") if isinstance(node.get("name"), str) else ""
        own = {f"{key} ({name})" if name else key: value for key, value in own.items()}
        return own | {place: value for key, part in node.items() for place, value in verdicts(part, f"{at}.{key}").items()}
    return {place: value for k, part in enumerate(node) for place, value in verdicts(part, f"{at}[{k}]").items()} if isinstance(node, list) else {}


def turned(old, new):
    """Verdicts that are not what they were. Numbers may differ in the last digits from one computer to another."""
    was, now = verdicts(old), verdicts(new)
    same = lambda a, b: abs(a-b) <= 1e-4*max(1., abs(a)) if type(a) in (int, float) and type(b) in (int, float) else a == b and type(a) is type(b)  # noqa: E731
    return [f"{at}: {was.get(at, 'not there')} -> {now.get(at, 'not there')}" for at in dict.fromkeys((*was, *now)) if at not in was or at not in now or not same(was[at], now[at])]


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


# What a review changed in the source while the test stayed green: module, old text, new text, what has to be reported.
CARELESS = (
    # A new value of a variable, or of what a function returns, where the field only names it.
    ("motion_quality.py", 'status = "no_support" if not supported', 'status = "one_foot" if not supported', "status: one_foot"),
    ("motion_quality.py", 'status = ("measured" if not limits', 'status = ("glanced" if not limits', "status: glanced"),
    ("motion_biomechanics.py", 'else "inconclusive" if not finite.all() else "passed"', 'else "inconclusive" if not finite.all() else "borderline"', "status: borderline"),
    ("motion_biomechanics.py", 'reason = "displacement_limit"', 'reason = "too_far"', "reason: too_far"),
    ("motion_scene.py", 'return "displacement_limit"', 'return "too_far"', "reason: too_far"),
    ("motion_audition.py", 'return "inconclusive"', 'return "undecided"', "status: undecided"),
    ("motion_hyperlink.py", 'status = "passed" if hard else "measured"', 'status = "passed" if hard else "guessed"', "status: guessed"),
    # Fields that hold words beside the status.
    ("motion_intent.py", 'reasons.append("slowing")', 'reasons.append("off_beat")', "reasons: off_beat"),
    ("motion_hyperlink.py", 'return "motion.sampled", "source"', 'return "motion.lens", "sidecar"', "type: motion.lens"),
    ("motion_hyperlink.py", 'return "motion.sampled", "source"', 'return "motion.lens", "sidecar"', "role: sidecar"),
    ("motion_hyperlink.py", 'item["frameAligned"] = False', 'item["unit"] = "cm"', "unit: cm"),
    # A measure as a keyword.
    ("motion_audition.py", 'metrics.update(report["measurements"])', 'metrics.update(heelLiftMetres=1.)', "measure: heelLiftMetres"),
    # A new field of the receipt.
    ("motion_hyperlink.py", 'manifest["ranking"] = result["ranking"]', 'manifest = dict(manifest, skin=1)', "rlink: skin"),
    ("motion_hyperlink.py", 'manifest["ranking"] = result["ranking"]', 'manifest = {**manifest, "skin": 1}', "rlink: skin"),
    ("motion_hyperlink.py", 'manifest["ranking"] = result["ranking"]', 'done["rlink"]["skin"] = 1', "rlink: skin"),
    # motion_compose takes pelvis, the editor bridge does not.
    ("motion_editor.py", 'rootMotion=rig["rootMotion"], skinnedMeshes', 'rootMotion="pelvis", skinnedMeshes', "editorRootMotion: pelvis"),
    ("motion_editor.py", 'root_motion or "travel"', 'root_motion or "pelvis"', "editorRootMotion: pelvis"),
    ("motion_editor_rig.py", 'root_motion not in ("travel", "inPlace")', 'root_motion not in ("travel", "inPlace", "pelvis")', "editorRootMotion: pelvis"),
)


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

    def test_a_change_inside_of_the_source_is_seen(self):
        """Each row of CARELESS changes a line that is there today, in memory only. A row whose old text is gone has to be written anew."""
        sources = shipped()
        for name, old, new, seen in CARELESS:
            with self.subTest(f"{name}: {new}"):
                self.assertIn(old, sources[name])
                self.assertIn(seen, news(collect({name: sources[name].replace(old, new, 1)}), self.frozen))

    def test_every_kind_of_new_word_is_seen(self):
        """Each line below is what a careless change would look like."""
        sources = shipped()
        for name, line, seen in (
                ("motion_hyperlink.py", 'checks.append(dict(name="skin_steady", status="inconclusive"))', "check: skin_steady"),
                ("motion_hyperlink.py", 'checks += [dict(name=name, status="passed") for name in ("limb_reach", "wrist_total")]', "check: wrist_total"),
                ("motion_cast_files.py", 'checks.append(dict(name=key+"_steady", status="passed"))', "check: key + '_steady'"),
                ("motion_quality.py", 'issues.append(dict(metric="skinLeapMetres", value=1., limit=0., action="review_root"))', ["metric: skinLeapMetres", "measure: skinLeapMetres"]),
                ("motion_quality.py", 'FOUND = {"skin": "review_skin"}', "review: review_skin"),
                ("motion_follow.py", 'look.append(dict(kind="other-person", frame=1))', "kind: other-person"),
                ("engine.py", 'save(status, dict(id="", state="paused"))', "state: paused"),
                ("engine.py", 'done.update(state="partial", code="motion.incomplete")', "code: motion.incomplete"),
                ("engine.py", 'manifest["score"] = 1', "rlink: score"),
                ("motion_hyperlink.py", 'item["skin"] = 1', "artifact: skin"),
                ("motion_hyperlink.py", 'item.update(skin=1)', "artifact: skin"),
                ("motion_hyperlink.py", 'manifest["settings"]["unity"] = True', "setting: unity"),
                ("motion_hyperlink.py", 'def kind(name, args):\n    return "motion.findings", "metadata"', ["type: motion.findings", "file: motion.findings metadata"]),
                ("motion_follow.py", 'look.append(dict(kind="unseen", seconds=2.))', "look: seconds"),
                ("motion_follow.py", 'def follow(job, args, progress):\n    return dict(skin=dict(steady=1))', ["result: motion_follow skin", "result: motion_follow steady"]),
                ("motion_keys.py", 'def assess():\n    keys["base"] = 1', "result: motion_keys base"),
                ("motion_follow.py", 'progress("reading the film")', "progress: reading the film"),
                ("motion_biomechanics.py", 'expectation = ("slideHeightMetres", 1., .1, True)', "measure: slideHeightMetres"),
                ("motion_quality.py", 'issues += [dict(metric=name, value=1.) for name in ("kneeTurnDegrees", "ankleTurnDegrees")]',
                 ["metric: ankleTurnDegrees", "metric: kneeTurnDegrees", "measure: ankleTurnDegrees", "measure: kneeTurnDegrees"]),
                ("motion_quality.py", 'issues.append(dict(metric=f"{side}SinkMetres", value=1.))', "unclear: motion_quality metric: f'{side}SinkMetres'"),
                ("motion_hyperlink.py", 'checks.append(dict(name="limb_reach", status=outcome_of_mine))', "unclear: motion_hyperlink status: outcome_of_mine"),
                ("engine.py", 'row["status"] = "polished"', "status: polished"),
                ("engine.py", 'row["action"] = "review_skin_twist"', ["action: review_skin_twist", "review: review_skin_twist"]),
                ("engine.py", 'manifest.update(skin=1)', "rlink: skin"),
                ("engine.py", 'manifest |= dict(skin=1)', "rlink: skin"),
                ("engine.py", 'manifest.setdefault("skin", 1)', "rlink: skin")):
            with self.subTest(seen):
                self.assertEqual(news(collect({name: sources[name]+"\n"+line+"\n"}), self.frozen), seen if isinstance(seen, list) else [seen])
        found = spoken()
        for field in found:
            with self.subTest(field):
                self.assertEqual(news({field: [*found[field], "unity"]}, self.frozen), [field+": unity"])


class Answers(unittest.TestCase):
    def test_a_verdict_that_turns_is_seen(self):
        old = dict(state="done", rlink=dict(checks=[dict(name="limb_reach", status="passed"), dict(name="seams", status="failed")]), result=dict(recommendedIndex=1, takes=[dict(eligible=True, score=70.), dict(
            eligible=False, score=40., limits=[dict(limit=.05, passed=False)])]))

        def after(change):
            new = json.loads(json.dumps(old))
            change(new)
            self.assertEqual(differences(old, new), [])                                      # The kinds of values are the same, so that half says nothing.
            return turned(old, new)
        self.assertEqual(after(lambda a: a["result"]["takes"][0].update(score=70.0001)), [])
        self.assertEqual(after(lambda a: a["rlink"]["checks"][1].update(status="passed")), [".rlink.checks[1].status (seams): failed -> passed"])
        self.assertEqual(after(lambda a: a["result"].update(recommendedIndex=0)), [".result.recommendedIndex: 1 -> 0"])
        # Two candidates that swap their verdicts, and an order that turns round, look the same when the rows of a list are put together.
        old["result"].update(ranking=[1, 0], candidates=[dict(phaseIntentStatus="conflict"), dict(phaseIntentStatus="supported")])
        self.assertEqual(after(lambda a: a["result"]["candidates"].reverse()), [".result.candidates[0].phaseIntentStatus: conflict -> supported", ".result.candidates[1].phaseIntentStatus: supported -> conflict"])
        self.assertEqual(after(lambda a: a["result"]["ranking"].reverse()), [".result.ranking[0]: 1 -> 0", ".result.ranking[1]: 0 -> 1"])
        self.assertEqual(after(lambda a: a["result"]["takes"][1].update(eligible=True)), [".result.takes[1].eligible: False -> True"])
        self.assertEqual(after(lambda a: a["result"]["takes"][1]["limits"][0].update(limit=.06, passed=True)), [".result.takes[1].limits[0].limit: 0.05 -> 0.06", ".result.takes[1].limits[0].passed: False -> True"])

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
        unseen = set(REVIEW_FIELDS)
        with Studio() as studio:
            for name, (tool, args) in asked.items():
                with self.subTest(name):
                    was, now = recorded["answers"][name]["answer"], still(studio.ask(name, tool, args))
                    if args.get("lockFeet"):
                        import motion_rules
                        with motion_rules.by(6), patch.object(motion_rules, "NOW", 6):
                            previous = still(studio.ask(name+" rule 6", tool, args))
                        self.assertEqual(differences(was, previous, frozen["added"].get("rlink", ())), [])
                        self.assertEqual(turned(was, previous), [])
                        # Rule 7 adds one diagnostic row to this clip. Check it separately in both copies,
                        # then compare every pre-existing field and verdict at its original index.
                        master, = [item for item in now["rlink"]["artifacts"] if "repair" in item]
                        for report in (now["result"], master):
                            stages = report["repair"]["stages"]
                            index = next(i for i, row in enumerate(stages) if row["stage"] == "foot_lock")
                            step = stages.pop(index+1)
                            self.assertEqual((step["stage"], step["status"]), ("foot_step", "skipped"))
                            self.assertTrue(step["carries"])
                            self.assertEqual(step["runs"], [])
                    unseen.difference_update(shape(now).keys() - shape(was).keys())
                    self.assertEqual(differences(was, now, frozen["added"].get("rlink", ())), [])
                    self.assertEqual(turned(was, now), [])
        self.assertEqual(unseen, set(), "Only register new fields that occur in these jobs.")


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
