"""The same tools as a short list, for programs that carry the whole list through a conversation.

plugin.py lists every field with its contract. This shows names, types and one line for each field, and one more tool returns the whole contract
of a tool or of single fields when it is needed. Requests are the same and are held to the full contracts. It is an option: `plugin.py serve --short`.
The Ruyi workbench loads contracts on demand by itself and always gets the full list. Standard library only."""
import json
import re

ASK = "motion_contract"
# A host that knows the engine by itself. It shows a model one tool at a time and reads the full contracts for that.
KNOWS = "ruyi",
# Hosts write these into a submission, and tell by them that this is a Motion 2 engine. A model rarely needs them, so they are listed without a word.
BY_HOSTS = "priority", "idempotencyKey", "expectedSources"
# Names inside these fields tell a host what this engine can check.
READ_BY_HOSTS = {"motion_audition": ("phases", "criteria")}
LINE = 320                                     # characters of prose for one field
ENTIRE = "poses",                              # says which way the character faces: without it left and right change places unnoticed
INSIDE = 1500                                  # characters for the names inside one field
WHOLE = 20000                                  # a longer answer of motion_contract is an overview first
EACH = "items", "additionalProperties"         # the contract of every row of a list, or of every name of a map
CONTRACT = dict(
    name=ASK,
    description="Read-only. The list of tools here is short: names, types and a few words for each field. * marks what is required, ... what was cut. This returns the whole contract "
                "with ranges, defaults, rules and what each field does. Ask before the first motion_keyframe, motion_scene or motion_audition of a conversation, and when a request is "
                "refused. Name fields to keep the answer short, e.g. {\"tool\": \"motion_keyframe\", \"fields\": [\"poses.leftHand\", \"objects.drive\"]}.",
    inputSchema=dict(type="object", required=["tool"], additionalProperties=False, properties=dict(
        tool=dict(type="string", description="Name of a tool in this list."),
        fields=dict(type="array", items=dict(type="string"), description="Names with dots for what is inside, without indexes and without names that you chose. Left out: the whole tool."))),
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


def written(schema, depth=9):
    """A contract the way one would jot it down: {position:[x,y,z], space:scene|pelvis, hover:num}. A star marks what must be there."""
    if "const" in schema:
        return json.dumps(schema["const"], ensure_ascii=False)
    if "enum" in schema:
        return "|".join(map(str, schema["enum"]))
    if forms(schema):
        return " or ".join(dict.fromkeys(written(row, depth) for row in schema["anyOf"]))
    kind = schema.get("type")
    if kind == "object" or "properties" in schema:
        props = schema.get("properties")
        if not props:
            same = re.match(r"Fields as in ([\w.]+?)\.?(?: |$)", schema.get("description", ""))
            each = schema.get("additionalProperties")
            return "as "+same[1] if same else "{any name:"+written(each, depth-1)+"}" if depth and isinstance(each, dict) else "{}"
        if not depth:
            return "{...}"
        need = schema.get("required", ())
        return "{"+", ".join(k+("*" if k in need else "")+":"+written(v, depth-1) for k, v in props.items())+"}"
    if kind == "array":
        item = schema.get("items")
        if isinstance(item, dict) and schema.get("minItems") == schema.get("maxItems") == 3 and "properties" not in item:
            return "[x,y,z]"
        return "["+(written(item, depth) if isinstance(item, dict) else "")+"]"
    return {"string": "text", "number": "num", "integer": "int", "boolean": "bool"}.get(kind, "any")


def noted(schema):
    """As much of the names inside as fits, the outer levels first."""
    return next((text for text in (written(schema, depth) for depth in range(9, 0, -1)) if len(text) <= INSIDE), "")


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
    if kind == "array":
        return dict(type="array", items=loose(schema["items"]) if isinstance(schema.get("items"), dict) else dict(type="object"))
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


def field(schema, limit=LINE):
    out, text = loose(schema), first(schema.get("description"), limit)
    if "default" in schema and "default" not in text.lower():
        text = f"{text} Default {json.dumps(schema['default'])}."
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
        self.tools, self.listed, self.whole = tools, listed, dict(whole)
        self.shown = {ASK: CONTRACT, **{name: self.tool(name, row) for name, row in listed.items()}}

    def tool(self, name, row, limit=LINE):
        schema, props = row["inputSchema"], {}
        keys = self.listed.get("motion_keyframe", {}).get("inputSchema", {}).get("properties", {})
        for key, value in schema["properties"].items():
            if key in BY_HOSTS and key not in schema.get("required", ()):
                props[key] = skeleton(value, 0)
            elif key in READ_BY_HOSTS.get(name, ()):
                props[key] = dict(skeleton(value, 2), description=first(value.get("description"), limit))
            else:
                props[key] = field(value, 10**6 if key in ENTIRE else limit)
                if not {"type", "enum", "anyOf"} & props[key].keys():
                    # motion_plan takes the fields of motion_keyframe and says so. Their types save a request that cannot work.
                    props[key] = {**loose(keys.get(key, {})), **props[key]}
        more = [f"Fields in full: {ASK}."] if any(map(nested, schema["properties"].values())) else []
        if between(self.tools[name]["inputSchema"]):
            more = [f"Some fields go only with others: {ASK} has the rules and all fields in full."]
        return dict(row, inputSchema=dict(type="object", properties=props, required=list(schema.get("required", ()))), description=" ".join([row["description"].rstrip(), *more]))

    def rules(self, name):
        schema = self.tools[name]["inputSchema"]
        return dict(schema, properties={**schema["properties"], **self.whole[name]}) if name in self.whole else schema

    def contract(self, args):
        """motion_contract: a tool, or parts of it."""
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
        for path in dict.fromkeys(args["fields"]):
            schema = at(full, path)
            if size(schema) > left:
                # The listed form names a part that repeats another one instead of writing it out again.
                try:
                    schema = at(listed, path)
                    out["note"] = SHORTENED
                except ValueError:
                    pass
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
        broken = exc if isinstance(exc, ValidationError) else exc.__context__
        text = str(exc)
        if not isinstance(broken, ValidationError):
            # A rule that no schema can say begins with the field that it is about. Anything else, like a missing file, has nothing to do with the contract.
            word = re.match(r"[A-Za-z]\w*", text)
            if type(exc) is not ValueError or name not in self.tools or not word or word[0] not in self.rules(name).get("properties", {}):
                return None
            return text[:700].rstrip(". ")+f". See {ASK} {json.dumps(dict(tool=name, fields=[word[0]]))}."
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
        return text[:700].rstrip(". ")+f". See {ASK} {json.dumps(dict(tool=name, **self.path(name, broken)))}."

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
        return dict(fields=[".".join(known)]) if known else {}
