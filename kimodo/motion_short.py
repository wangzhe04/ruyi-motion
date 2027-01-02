"""The same tools as a short list, for programs that carry the whole list through a conversation.

plugin.py lists every field with its contract. This shows names, types and one line for each field, and one more tool returns the whole contract
of a tool or of single fields when needed. Requests are held to the full contracts. Use `plugin.py serve --full` for the detailed list.
The Ruyi workbench loads contracts on demand by itself and gets a list of its own, see motion_contracts. Standard library only."""
import json
import re

ASK = "motion_contract"
# These hosts open one tool at a time and truncate long schemas.
KNOWS = "ruyi", "win-claude-workbench"
# Hosts write these into a submission, and tell by them that this is a Motion 2 engine. A model rarely needs them, so they are listed without a word.
BY_HOSTS = "priority", "idempotencyKey", "expectedSources"
LINE = 320                                     # characters of prose for one field
# Keep directions, frame conventions and defaults that can change a valid request.
ENTIRE = "poses", "draft", "characterScale", "craft", "space", "alignHeading", "feet", "promptBatch"
INSIDE = 1500                                  # characters for the names inside one field
WHOLE = 36000                                  # a longer answer of motion_contract is an overview first. poses, objects and kits of motion_keyframe fit into one.
EACH = "items", "additionalProperties"         # the contract of every row of a list, or of every name of a map
# What the engine takes without a word although it is wrong: signs, units, what a number counts from, which frame still counts. A refusal tells the rest.
FACTS = {
    "motion_keyframe": dict(
        versions="2–8 checked takes and sheet. glb adds single files and a set.",
        blender="Add full.blend and source.fbx for Blender or Godot.",
        glb="Add skinned motion.glb with props for three.js, Unity or Godot.",
        continues="Start at a frame of another job.",
        offsets="Delay 1–4 frames except contacts and hand targets.",
        base="Edit a clip. Angles final unless added. Omit swivelDegrees to keep turns.",
        chains="Hair and props follow skin and gravity.",
        style="Mix 0–1. Preserve timing and contacts. Recheck clearance.",
        tempo="Use beat or count for frame. See result.keys.accents.",
        speech="Timed words or file. word for frame.",
        face="Gaze, blinks, lips and jaw with speech.",
        surface="Default true. Push pelvis/chest-space hands out to the skin and turn the forearm out.",
        taskChecks="[startFrame,endFrame). declaredPassed differs from geometry. seats tests skin. relative uses start/current axes.",
        graspFit="Trials. pinch for opposed fingers. pickup keeps keys. delayLift retimes Y. draw adds keys. restage may move start. view=edits.",
        surfaceChecks="Ground or obstacle contact. Sliding OK.",
        surfaceFit="insert adds hand keys, palm tries flatter fingers.",
        poses="Not refused if wrong: metres and degrees, 30 fps. pelvis position y is 1.008 standing and about 0.55 seated, above the floor. pelvis yawDegrees 0 faces +Z, 90 faces +X; "
              "pitchDegrees + tips forward, rollDegrees + leans to the left. spine leanDegrees + is forward, sideDegrees + to the left, twistDegrees + turns left. head yawDegrees + "
              "turns left, pitchDegrees + looks down, rollDegrees + tilts left. A hand position is the centre of the palm, a foot position the sole under the ankle: on the floor its "
              "y is groundMetres. space is world unless given; pelvis and chest measure [left, up, forward] from that joint, an object name from its origin, turning with it. "
              "swivelDegrees + turns an elbow or knee outwards, wristDegrees + bends the hand towards its palm, wristSideDegrees + towards the thumb, foot pitchDegrees + raises "
              "the heel, 0 flat, omit for auto lift. Foot yawDegrees is world yaw, 0 is +Z. fingers: 0 straight, 1 closed. A hand with nothing to do gets relax: true, not a target. support names what carries weight, e.g. left-foot@ground, [] in "
              "the air. move stands on the pose where the way starts; with walk, turn or run the engine places the steps, so write the pelvis at both ends and no feet. With kits a "
              "position may be a sum of places, [\"sill+0.3\", \"ground\", \"seat-0.1\"]: then all three numbers are in the axes of the kit, x away from the used side, y up, z to "
              "its front, as for offset. anchor names one place instead of position; a hand gets palm and fingers with it. hit marks the pose in which a blow lands.",
        objects="held.endFrame is the first frame without the hold. Start palm at grip origin. points from grip to tip. "
                "snap to palm. keys.degrees + turns from +Z to +X. strokes.to counted from shut and not from the stroke before. First stroke sets hinge sign. "
                "flights.startFrame = prior hold endFrame. palmPose for underhand carry. gripApproach pinch needs gripOffsetMetres.",
        obstacles="Attached solids are still written in world metres at initial origin, zero angle. turn follows pelvis [pitch,yaw,roll].",
        kits="motion_guide kit=suv. side is object's own (left default). yawDegrees 0 faces +Z, 90 +X."),
    "motion_analyze": dict(
        interaction="For the full checks use motion_contract with tool motion_analyze and fields [\"interaction.taskChecks\"]."),
    "motion_scene": dict(
        performers="Not refused if wrong: poses have the units and signs of motion_keyframe. With place, write each person as if alone at the origin facing +Z, +X on their left. "
                   "place.yawDegrees 0 faces +Z, 90 faces +X. Things, obstacles, places on partners and space \"scene\" stay in metres of the scene. Places on a partner, for space "
                   "or lookAt: b.left-shoulder, b.head, b.right-hand.",
        touches="Not refused if wrong: who is the hand or foot that goes there, on the place where it goes, e.g. a.right-hand on b.left-shoulder; left and right are each person's "
                "own. endFrame is the first frame without the touch. as: shake, clap, hold and clasp meet in the middle; rest is a palm on the skin; grip closes round an arm or a "
                "leg; strike arrives at full speed at startFrame; take: the thing goes over to the hand in who. offset is [left, up, forward] of the partner."),
    "motion_follow": dict(
        read="Not refused if wrong: start and cuts are seconds from the beginning of the film, cuts also with a start. crop is [x, y, width, height] in pixels, and from then on "
             "points notes count from its corner.",
        cameras="pitch above 0 looks up, height is metres above the floor.",
        notes="Not refused if wrong: left and right are the person's own. pelvis and chest: 0 faces the camera, 90 the right edge of the picture, 180 away, -90 the left edge. points "
              "are pixels of the picture that was read, y down; after read.crop or --crop, of the part that was cut out. depth: middle (elbow or knee) and end (wrist or ankle) are metres "
              "nearer to the camera (+) or farther (-) than the shoulder or hip. endFrame is exclusive."),
    "kimodo_review": dict(
        views="A camera of your own: yawDegrees 0 looks at the front of someone who faces +Z, 90 stands at +X; pitchDegrees above 0 stands higher than what it looks at. "
              "Give position and target, or leave position out and orbit."),
    "kimodo_generate": dict(segments="text is English."),
}
CONTRACT = dict(
    name=ASK,
    description='Read-only. {} lists tools. {"tool":"motion_keyframe","fields":["poses.leftHand","objects.drive"]} gives full rules. * required, ... shortened. '
                'Ask before motion_keyframe, motion_scene or motion_audition and after a refusal.',
    inputSchema=dict(type="object", required=[], dependentRequired={"fields": ["tool"]}, additionalProperties=False, properties=dict(
        tool=dict(type="string", description="Name of a tool in this list."),
        fields=dict(type="array", items=dict(type="string"), description="With tool, use dotted paths without indexes or custom names. Omit for the whole tool."))),
    _meta={"ruyi.hyperlink/tool": dict(role="info")})
SHORTENED = "Fields as in ...: the same part of the named field or tool. Ask for it there, or here by its full path."


def size(value):
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


# ---------------------------------------------------------------- one field in few words

def first(text, limit=LINE):
    """The whole sentences that fit. Dots at the end say that there is more to read."""
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    ends = [m.end(1) for m in re.finditer(r"(?<!e\.g)(?<!i\.e)([.!?])(?= )", text) if m.end(1) <= limit-4]
    return (text[:ends[-1]] if ends else text[:limit-4].rpartition(" ")[0].rstrip(",;:. "))+" ..."


def forms(schema):
    """Whether anyOf says what the value may be. Beside a type it only says which fields go together."""
    return "anyOf" in schema and "type" not in schema and "properties" not in schema


def written(schema, depth=9, separator=", "):
    """A contract the way one would jot it down: {position:[x,y,z], space:scene|pelvis, hover:num}. A star marks what must be there."""
    if "const" in schema:
        return json.dumps(schema["const"], ensure_ascii=False)
    if "enum" in schema:
        return "|".join(map(str, schema["enum"]))
    if forms(schema):
        return " or ".join(dict.fromkeys(written(row, depth, separator) for row in schema["anyOf"]))
    kind = schema.get("type")
    if isinstance(kind, list):
        return " or ".join(written(dict(schema, type=t), depth, separator) if t != "array" else "[x,y,z]" for t in kind)
    if kind == "object" or "properties" in schema:
        props = schema.get("properties")
        if not props:
            same = re.match(r"Fields as in ([\w.]+?)\.?(?: |$)", schema.get("description", ""))
            each = schema.get("additionalProperties")
            return "as "+same[1] if same else "{any name:"+written(each, depth-1, separator)+"}" if depth and isinstance(each, dict) else "{}"
        if not depth:
            return "{...}"
        need = schema.get("required", ())
        return "{"+separator.join(k+("*" if k in need else "")+":"+written(v, depth-1, separator) for k, v in props.items())+"}"
    if kind == "array":
        item = schema.get("items")
        if isinstance(item, dict) and schema.get("minItems") == schema.get("maxItems") == 3 and "properties" not in item:
            return "[x,y,z]"
        return "["+(written(item, depth, separator) if isinstance(item, dict) else "")+"]"
    return {"string": "text", "number": "num", "integer": "int", "boolean": "bool"}.get(kind, "any")


def noted(schema):
    """As much of the names inside as fits, the outer levels first."""
    return next((text for text in (written(schema, depth, separator=",") for depth in range(9, 0, -1)) if len(text) <= INSIDE), "")


def loose(schema):
    """Only what a host needs to pass the value on. Some refuse an array without items or a field without a type."""
    if "enum" in schema:
        return {k: schema[k] for k in ("type", "enum") if k in schema}
    if forms(schema):
        rows = []
        for row in map(loose, schema["anyOf"]):
            if row not in rows:
                rows.append(row)
        return dict(anyOf=rows) if len(rows) > 1 else rows[0]
    kind = schema.get("type") or ("object" if "properties" in schema else None)
    if kind == "array" or isinstance(kind, list) and "array" in kind:
        return dict(type=kind, items=loose(schema["items"]) if isinstance(schema.get("items"), dict) else dict(type="object"))
    return {k: v for k, v in dict(type=kind, minimum=schema.get("minimum"), maximum=schema.get("maximum")).items() if v is not None}


def skeleton(schema, depth):
    """Fields, types and choices without a word, so many levels deep."""
    if depth and schema.get("type") == "array" and isinstance(schema.get("items"), dict):
        return dict(type="array", items=skeleton(schema["items"], depth))
    if depth and "properties" in schema:
        return dict(type="object", properties={k: skeleton(v, depth-1) for k, v in schema["properties"].items()}, **({"required": list(schema["required"])} if schema.get("required") else {}))
    out = loose(schema)
    return {k: v for k, v in out.items() if k not in ("minimum", "maximum")} if "type" in out else out


def nested(schema):
    if forms(schema):
        return any(map(nested, schema["anyOf"]))
    return bool(schema.get("properties")) or any(isinstance(schema.get(k), dict) and nested(schema[k]) for k in EACH)


def field(schema, limit=LINE, facts=""):
    out, text = loose(schema), first(schema.get("description"), limit)
    if "default" in schema and "default" not in text.lower():
        text = f"{text} Default {json.dumps(schema['default'])}."
    text = f"{text} {facts}"
    if nested(schema) and not re.search(r"Fields as (?:in|kits of) \w+\.", schema.get("description", "")):
        text += " "+noted(schema)
    return dict(out, description=text.strip()) if text.strip() else out


def between(schema):
    """The rules between the fields of a tool."""
    return {k: v for k, v in schema.items() if k not in ("type", "properties", "required", "additionalProperties")}


def overview(schema):
    return " ".join(filter(None, (first(schema.get("description"), 240), written(schema, 2) if nested(schema) else written(schema))))


# ---------------------------------------------------------------- the way into a contract

def inside(schema, name):
    """The contract of a named part, through lists, through the names of a map and through forms of which one has it."""
    if name in schema.get("properties", {}):
        return schema["properties"][name]
    rows = [schema[k] for k in EACH if isinstance(schema.get(k), dict)]+list(schema.get("anyOf", ()))
    return next((got for got in (inside(row, name) for row in rows) if got is not None), None)


def parts(schema):
    """Names that can follow this one."""
    names = list(schema.get("properties", {}))
    for row in [schema[k] for k in EACH if isinstance(schema.get(k), dict)]+list(schema.get("anyOf", ())):
        names += parts(row)
    return list(dict.fromkeys(names))


def at(schema, path):
    done = ""
    for name in path.replace("[]", "").split("."):
        got = inside(schema, name)
        if got is None:
            raise ValueError(f"{done or 'This tool'} has no field {name!r}. It has: {', '.join(parts(schema)) or 'nothing inside'}")
        schema, done = got, f"{done}.{name}" if done else name
    return schema


class Short:
    """The short list of these tools, and what stands behind it. tools are the full contracts, listed is what plugin.py shows of them, whole are
    contracts that a tool is held to although the list shows less, by its name."""

    def __init__(self, tools, listed, whole=()):
        self.tools, self.listed, self.whole = {ASK: CONTRACT, **tools}, {ASK: CONTRACT, **listed}, dict(whole)
        self.shown = {ASK: CONTRACT, **{name: self.tool(name, row) for name, row in listed.items()}}

    def tool(self, name, row, limit=165):
        schema, props = row["inputSchema"], {}
        for key, value in schema["properties"].items():
            if key in BY_HOSTS and key not in schema.get("required", ()):
                props[key] = skeleton(value, 0)
            else:
                facts = FACTS.get(name, {}).get(key, "")
                if name == "motion_keyframe" and facts and key != "poses":
                    value = dict(value, description="")  # FACTS already explains this field. Keep all the inner names.
                props[key] = field(value, 10**6 if key in ENTIRE else limit, facts)
        if name == "kimodo_review":
            from motion_contracts import DESCRIPTIONS
            row = dict(row, description="Use source=jobs/<id>/motion.npz for a finished job. "+DESCRIPTIONS[name])
        return dict(row, inputSchema=dict(type="object", properties=props, required=list(schema.get("required", ()))), description=" ".join([row["description"].rstrip(), *self.more(name)]))

    def more(self, name):
        if name == "motion_keyframe":
            return [f"Optional wait: 0-50 seconds. See {ASK}."]
        if between(self.tools[name]["inputSchema"]) or any(map(nested, self.listed[name]["inputSchema"]["properties"].values())):
            return [f"See {ASK}."]
        return []

    def see(self, name, *fields):
        """Where to read on, for the end of a refusal."""
        return f"See {ASK} {json.dumps(dict(tool=name, **(dict(fields=list(fields)) if fields else {})))}."

    def rules(self, name):
        schema = self.tools[name]["inputSchema"]
        return dict(schema, properties={**schema["properties"], **self.whole[name]}) if name in self.whole else schema

    def guide(self, args):
        """Include any tool description omitted from the list in motion_guide."""
        out = self.contract(args, mark_shorter=True)
        name = out["tool"]
        if not args.get("fields") and self.shown[name]["description"] != self.tools[name]["description"]:
            out = dict(dict(tool=name, description=self.tools[name]["description"]), **out)
        return out

    def contract(self, args, *, mark_shorter=False):
        """motion_contract: a tool, or parts of it."""
        if isinstance(args, dict) and not args and not mark_shorter:
            # Some clients open an unfamiliar tool with {}. No file access,
            # generation or fabricated defaults. Only advertise tools present.
            examples = {"motion_plan": ["poses.support"], "motion_keyframe": ["poses.leftHand", "taskChecks"],
                        "kimodo_status": ["id"], "kimodo_review": ["source", "views"]}
            return dict(readOnly=True, tools=list(self.shown),
                        ask=[dict(tool=k, fields=v) for k, v in examples.items() if k in self.shown],
                        next="Call motion_contract with one ask entry. Omit fields for the whole tool.")
        if isinstance(args, dict) and isinstance(args.get("fields"), str):
            args = dict(args, fields=[args["fields"]])
        if not isinstance(args, dict) or not isinstance(args.get("tool"), str) or args.keys()-{"tool", "fields"} or not (
                isinstance(args.get("fields", []), list) and all(isinstance(path, str) for path in args.get("fields", []))):
            raise ValueError("Write {\"tool\": \"motion_keyframe\", \"fields\": [\"poses\"]}. fields may be left out.")
        name = args["tool"]
        if name not in self.tools:
            raise ValueError(f"There is no tool {name!r}. The tools are {', '.join(self.tools)}.")
        full, listed = self.rules(name), self.listed[name]["inputSchema"]
        out, left = dict(tool=name), WHOLE
        if not args.get("fields"):
            if size(full) <= WHOLE:
                return dict(out, contract=full)
            if size(listed) <= WHOLE:
                return dict(out, contract=listed, note=SHORTENED+" Large fields are without their ranges here: ask for them with fields.")
            out["rules"] = {k: v for k, v in full.items() if k not in ("type", "properties")}
            out["overview"] = {k: overview(v) for k, v in listed["properties"].items()}
            return dict(out, next=f"This tool is large. Ask again with fields, e.g. {json.dumps(list(full['properties'])[:2])} or a part as poses.leftHand.")
        if between(full):
            out["rules"] = between(full)
        out["fields"], short = {}, []
        from motion_fields import spelling
        got = {}
        for path in dict.fromkeys(args["fields"]):
            if path == "objects.position" and inside(full, "objects") and inside(inside(full, "objects"), "keys"):
                path = "objects.keys.position"
                out.setdefault("readAs", []).append("Read objects.position as objects.keys.position. Use objects.origin for the pivot.")
            schema, fixed = full, []
            for part in path.replace("[]", "").split("."):
                if inside(schema, part) is None:
                    key = spelling(part, parts(schema))
                    if not key:
                        break
                    out.setdefault("readAs", []).append(f"Read {part} as {key}.")
                    part = key
                    path = ".".join([*fixed, key, *path.split(".")[len(fixed)+1:]])
                fixed.append(part)
                schema = inside(schema, part)
            got[path] = at(full, path)
        # The listed form names a part that repeats another one instead of writing it out again. The largest first, until all of them fit.
        for path in sorted(got, key=lambda path: -size(got[path])):
            if sum(map(size, got.values())) <= WHOLE:
                break
            try:
                less = at(listed, path)
            except ValueError:
                continue
            if less != got[path]:
                got[path], out["note"] = less, SHORTENED
                if mark_shorter:
                    out.setdefault("shorter", []).append(path)
        for path, schema in got.items():
            if size(schema) > left:
                schema = dict(overview=overview(schema))
                short.append(path)
            out["fields"][path] = schema
            left = max(0, left-size(schema))
        if short:
            out["next"] = f"Only named here, for length: {', '.join(short)}. Ask for them alone or for a part of them."
        return out

    def refused(self, name, exc):
        """The engine's own words about a request that its contract does not allow, and where to read on. None if it was about something else."""
        from jsonschema import ValidationError
        broken = exc if isinstance(exc, ValidationError) else exc.__cause__ or exc.__context__
        text = str(exc)
        if not isinstance(broken, ValidationError):
            # A rule that no schema can say begins with the field that it is about. Anything else, like a missing file, has nothing to do with the contract.
            word = re.match(r"[A-Za-z]\w*", text)
            if type(exc) is not ValueError or name not in self.tools or not word or word[0] not in self.rules(name).get("properties", {}):
                return None
            return (text if "\n" in text else text[:700]).rstrip(". ")+". "+self.see(name, word[0])
        if exc is broken:
            where = "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in exc.absolute_path).lstrip(".") or "request"
            text = f"{where}: {exc.message[:300]}"
            if set(map(str, exc.absolute_schema_path)) & {"if", "then", "else", "not", "allOf", "dependentSchemas", "dependentRequired"} or exc.validator in ("anyOf", "oneOf"):
                rule = json.dumps(exc.schema, ensure_ascii=False)
                if len(rule) > 500:                    # a whole field list: only what was broken in it
                    rule = json.dumps({exc.validator: exc.validator_value}, ensure_ascii=False)
                text += f". The rule: {rule if len(rule) <= 500 else rule[:500]+' (cut)'}"
        if name == "motion_fit" and text.startswith("request."):
            name = "motion_keyframe"                   # motion_fit only says that it is a whole request of that tool.
        return (text if "\n" in text else text[:700]).rstrip(". ")+". "+self.see(name, *self.path(name, broken))

    def path(self, name, error):
        """The field that a refusal is about, as motion_contract takes it."""
        schema, known = self.rules(name), []
        for part in error.absolute_path:
            if isinstance(part, int):
                schema = schema.get("items", {}) if isinstance(schema, dict) else {}
                continue
            got = next((row["properties"][part] for row in (schema, *schema.get("anyOf", ())) if part in row.get("properties", {})), None)
            if got is None:                            # a name that the caller chose
                schema = schema["additionalProperties"] if isinstance(schema.get("additionalProperties"), dict) else {}
                continue
            schema = got
            known.append(part)
        return [".".join(known)] if known else []
