"""What the list of tools shows of each contract. Requests are held to the full contracts in plugin.TOOLS. A chat model pays for every
word of this list with every tool that it opens, so what one tool explains the others only name, and rare fields keep their names and
values without the prose. A refusal explains the rest. Standard library only."""

SHARED = dict(
    priority="Waiting order in this studio. Default normal.",
    idempotencyKey="Unique key of this request. Use it again only to repeat the identical call.",
    expectedSources="{path: SHA-256} of sources that must not have changed.")
# Where a field is explained, and the tools that only name it.
ELSEWHERE = {
    "motion_analyze": (("biomechanics", "space"), ("kimodo_generate", "motion_compose", "motion_loop", "motion_audition")),
    "motion_keyframe": (("chains", "speech", "tempo", "face", "obstacles"), ("motion_perform", "motion_scene")),
}
_KEPT = "type", "enum", "const", "required", "properties", "items", "anyOf", "minItems", "maxItems", "additionalProperties"


def names(schema):
    """The fields, types and choices of a contract without a word about them."""
    out = {k: schema[k] for k in _KEPT if k in schema}
    if "properties" in out:
        out["properties"] = {k: names(v) for k, v in out["properties"].items()}
        out.pop("additionalProperties", None)
    elif isinstance(out.get("additionalProperties"), dict):
        out["additionalProperties"] = names(out["additionalProperties"])
    if isinstance(out.get("items"), dict):
        out["items"] = names(out["items"])
        if out.get("type") == "array" and out["items"] == dict(type="number") and out.get("minItems") == out.get("maxItems") == 3:
            return dict(type="array", items=dict(type="number"), minItems=3, maxItems=3)
    if "anyOf" in out:
        out["anyOf"] = [names(row) for row in out["anyOf"]]
    if not isinstance(out.get("items"), dict) or "properties" in out.get("items", {}):
        out.pop("minItems", None)
        out.pop("maxItems", None)
    return out


def named(schema, text):
    return dict(names(schema), description=text)


def shown(tools):
    """The same tools with contracts that are quick to read."""
    out = {name: dict(tool, inputSchema=dict(tool["inputSchema"], properties=dict(tool["inputSchema"]["properties"]))) for name, tool in tools.items()}
    fields = {name: tool["inputSchema"]["properties"] for name, tool in out.items()}
    for props in fields.values():
        for key, text in SHARED.items():
            if key in props:
                props[key] = named(props[key], text) if key != "expectedSources" else dict(type="object", description=text)
    for home, (keys, others) in ELSEWHERE.items():
        for name in others:
            for key in keys:
                if home in fields and key in fields.get(name, ()) and key in fields[home]:
                    first = fields[name][key].get("description", "").partition(". ")[0].rstrip(".")
                    props = dict(type=fields[name][key].get("type", "object")) if home == "motion_analyze" else names(fields[name][key])
                    fields[name][key] = dict(props, description=(first+". " if first else "")+f"Fields as in {home}.")
    if "motion_audition" in fields:
        props = fields["motion_audition"]
        for key, text in (("phases", None), ("criteria", None), ("scene", "Fields as in motion_analyze.")):
            if key in props:
                props[key] = named(props[key], text or props[key].get("description", ""))
    if "motion_analyze" in fields and "interaction" in fields["motion_analyze"]:
        row = dict(fields["motion_analyze"]["interaction"])
        row["properties"] = dict(row["properties"], scene=dict(type="object", description=row["properties"]["scene"]["description"]+" objects, obstacles, contacts, supports, groundMetres, characterScale.",
                                                              properties={k: dict(type=v.get("type", "object")) for k, v in row["properties"]["scene"]["properties"].items()}))
        fields["motion_analyze"]["interaction"] = row
    if "motion_keyframe" in fields:
        props = fields["motion_keyframe"]
        pose = dict(props["poses"]["items"]["properties"])
        for limb in ("Hand", "Foot"):
            left = pose["left"+limb]
            pose["right"+limb] = dict(type=left["type"], items=left["items"], description=f"Fields as in left{limb}.")
        props["poses"] = dict(props["poses"], items=dict(props["poses"]["items"], properties=pose))
        if "between" in props:
            props["between"] = named(props["between"], props["between"]["description"])
        if "kits" in props:
            kit = dict(props["kits"]["items"]["properties"])
            for key in ("anchors", "parts", "sockets"):
                kit[key] = named(kit[key], kit[key]["description"])
            props["kits"] = dict(props["kits"], items=dict(props["kits"]["items"], properties=kit))
        speech = dict(props["speech"]["properties"]) if "speech" in props else {}
        for key in ("heard", "mouth"):
            if key in speech:
                speech[key] = dict(type=speech[key]["type"], description=speech[key]["description"])
        if speech:
            props["speech"] = dict(props["speech"], properties=speech)
    return out
