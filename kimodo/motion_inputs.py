"""Read MCP container fields and studio job references before validation."""
from difflib import SequenceMatcher
from functools import cached_property
import json
import re


def from_text(value, schema, fields, path="", *extra):
    """Follow container shapes only. Free text, including JSON in a prompt, stays literal."""
    forms = []
    for row in (schema, *extra):
        if isinstance(row, dict):
            forms.extend([row] if "type" in row else row.get("anyOf", [row]))

    def takes(row, kind):
        types = row.get("type", ())
        return kind == types if isinstance(types, str) else kind in types

    if isinstance(value, str):
        kind = {"[": "array", "{": "object"}.get(value.lstrip()[:1])
        if kind and any(takes(form, kind) for form in forms):
            try:
                value = json.loads(value)
            except ValueError:
                return value
            fields.append(path or "arguments")
    if isinstance(value, list):
        items = [r["items"] for r in forms if "items" in r]
        if items:
            return [from_text(item, items[0], fields, f"{path}[{i}]", *items[1:])
                    for i, item in enumerate(value)]
    if isinstance(value, dict):
        props = {}
        more = None
        for form in forms:
            for key, rule in form.get("properties", {}).items():
                if key in value:
                    props.setdefault(key, []).append(rule)
            if isinstance(form.get("additionalProperties"), dict):
                more = form["additionalProperties"]
        read = {}
        for k, v in value.items():
            rules = props.get(k, [more] if more else [])
            read[k] = from_text(v, rules[0], fields, f"{path}.{k}" if path else k, *rules[1:]) if rules else v
        return read
    return value


def rows(value):
    if isinstance(value, list):
        for i, row in enumerate(value):
            if isinstance(row, dict):
                yield i, row


def craft(spec, path, said):
    from motion_craft import OWNERS, WHOLE_CLIP
    types = spec.get("types", [])
    if not isinstance(types, list) or not all(isinstance(t, str) for t in types):
        return
    missing = [k for k in ("keyFrame", "cueFrame", "effector") if k in spec and set(OWNERS[k]).isdisjoint(types)]
    if not missing:
        return
    common = set.intersection(*(set(OWNERS[k]) for k in missing))
    if path.startswith("phases["):
        common.difference_update(WHOLE_CLIP)
    if len(common) != 1:
        if missing == ["effector"]:
            raise ValueError(f'{path}.effector needs burst or multi. Write {path}.types as ["burst"] for a strike or ["multi"] for a partner.')
        choices = ", ".join(f"{path}.{key} needs {' or '.join(OWNERS[key])}" for key in missing)
        raise ValueError(f"{choices}. Choose the intended types in {path}.types.")
    kind, = common
    spec["types"] = [*types, kind]
    said.append(f"Added {kind} to {path}.types for {', '.join(missing)}.")


def controls(args, said, prefix="", *, scene=False):
    from difflib import get_close_matches
    from motion_plan import ROLES
    palms, looks = {}, []
    for i, pose in rows(args.get("poses")):
        path = f"{prefix}poses[{i}]"
        role = pose.get("role")
        if isinstance(role, str) and role not in ROLES:
            near = get_close_matches(role.lower(), ROLES, n=1, cutoff=.8)
            if near:
                pose["role"] = near[0]
            else:
                del pose["role"]
            said.append(f"{path}.role {role!r} was "+(f"read as {near[0]}." if near else "left out."))
        for name in ("leftHand", "rightHand"):
            hand = pose.get(name)
            if isinstance(hand, dict) and ("thumb" in hand or isinstance(hand.get("palm"), list)):
                dropped = sorted(hand.keys() & {"wristDegrees", "wristSideDegrees"})
                if dropped:
                    for field in dropped:
                        del hand[field]
                    palms.setdefault(("thumb" if "thumb" in hand else "palm", ", ".join(dropped)), []).append(f"{path}.{name}")
        head = pose.get("head")
        if scene and isinstance(head, dict) and "lookAt" in head and head.keys() & {"yawDegrees", "pitchDegrees"}:
            head.pop("yawDegrees", None)
            head.pop("pitchDegrees", None)
            looks.append(f"{path}.head")
    for (aim, dropped), where in palms.items():
        places = ", ".join(where) if len(where) <= 3 else f"{where[0]} through {where[-1]} ({len(where)} hands)"
        said.append(f"Used {aim} and left out {dropped} in {places}.")
    if looks:
        said.append(f"Used lookAt and left out yaw and pitch in {', '.join(looks)}. Roll stays.")


def guesses(name, args, said, faults):
    if name == "motion_analyze" and isinstance(args.get("interaction"), dict):
        import motion_fields
        motion_fields.checks(args["interaction"], said)
    if name == "motion_fit" and isinstance(args.get("request"), dict):
        guesses("motion_keyframe", args["request"], said, faults)
    if name in ("motion_keyframe", "motion_plan"):
        import motion_fields
        motion_fields.checks(args, said)
        if args.get("draft") is True and args.get("glb") is True:
            del args["glb"]
            said.append("Left out glb for the draft. Ask for glb with the take.")
        controls(args, said)
    elif name == "motion_scene" and isinstance(args.get("performers"), dict):
        ways = []
        for who, person in args["performers"].items():
            if not isinstance(person, dict):
                continue
            prefix = f"performers.{who}."
            controls(person, said, prefix, scene=True)
            for i, pose in rows(person.get("poses")):
                if "way" in pose:
                    del pose["way"]
                    ways.append(f"{prefix}poses[{i}].way")
        if ways:
            faults.append(f"way is not for scenes. Write pelvis.position, spine.leanDegrees and foot positions instead of {', '.join(ways)}.")
    elif name == "motion_compose":
        for i, clip in rows(args.get("clips")):
            if type(clip.get("repeat")) in (int, float) and clip["repeat"] == 1:
                del clip["repeat"]
                said.append(f"Read clips[{i}].repeat 1 as playing once.")
            if i == 0 and "blendFrames" in clip:
                del clip["blendFrames"]
                said.append("Left out clips[0].blendFrames because the first clip has no incoming transition.")


def plan_shapes(args, contract):
    """The planner borrows nested fields, but accepts incomplete ideas and xyz shorthand."""
    from jsonschema import Draft202012Validator
    from motion_keys import explain
    from motion_slips import odd
    odd(args)
    faults = []
    for error in Draft202012Validator(contract).iter_errors(args):
        path = list(error.path)
        if len(path) < 2 or path[0] == "ballistic":
            continue
        if path[0] == "poses" and len(path) == 3 and path[2] in ("pelvis", "leftHand", "rightHand", "leftFoot", "rightFoot", "hit"):
            continue
        if path[-1] == "lookAt" and isinstance(error.instance, str):
            continue                                            # For one person of a scene it names a place on the partner.
        required = path[0] in ("speech", "tempo", "kits") and error.validator == "required"
        if required or error.validator in ("type", "anyOf", "minItems", "maxItems"):
            faults.append(explain(error))
    if faults:
        raise ValueError("\n".join(dict.fromkeys(faults)))


def receipt(result, fields, said=()):
    if fields or said:
        notes = [*result.get("readAs", ())]
        if fields:
            notes.append(f"Read {', '.join(fields)} from text as JSON.")
        return {"readAs": [*notes, *said], **{k: v for k, v in result.items() if k != "readAs"}}
    return result


def answer(status, full=None):
    """Put observations before the job payload, including in a waited submission."""
    full = full or status
    result = full.get("result") or {}
    if status.get("state") != "done":
        return status
    intro = {}
    if "versions" in result and "verdict" in result:
        intro.update({key: result[key] for key in ("verdict", "versions", "measured") if key in result})
    loop = result.get("loop") or result.get("loopCheck")
    if not isinstance(loop, dict):
        loop = {}
    evidence = loop.get("after", loop)
    if isinstance(evidence, dict) and "sidewaysDriftMetres" in evidence:
        gap = max(evidence["rootGapMetres"], evidence["footGapMetres"], evidence.get("poseGapMetres", 0.))
        angle, drift = evidence["rotationGapDegrees"], evidence["sidewaysDriftMetres"]
        mode = "In place" if evidence["mode"] == "inPlace" else "Travel"
        measured = "unknown" if drift is None else f"{drift*100:.1f} cm"
        summary = f"{mode}. Ends differ by {gap*100:.1f} cm and {angle:.1f} degrees. Sideways drift of planted feet is {measured}."
        if gap > .02 or angle > 5:
            verdict = "Does not loop. "+summary+" Choose matching start and end poses with motion_loop."
        elif drift is None:
            verdict = "Loop unverified. "+summary+" Choose a window with planted feet."
        elif drift > .03:
            verdict = "Does not loop cleanly. "+summary+" Choose a straighter stride with less sideways drift."
        else:
            analysis = full.get("rlink", {}).get("operation") == "motion_analyze" or "sourceStart" in result
            failed = (result.get("passed") is False or result.get("status") in ("failed", "inconclusive")
                      or any(c.get("status") == "failed" for c in full.get("rlink", {}).get("checks", ())))
            verdict = ("The loop closes, but another check failed. " if failed else "The loop closes. " if analysis else f'The loop closes (FINAL {full["id"]}). ')+summary
            if not failed:
                verdict += " Not checked: whether this is what was asked."
        intro = dict(verdict=verdict, **intro)
    if depths := result.get("softDepths"):
        intro["soft"] = " ".join(f"The body sinks {depth*100:.1f} cm into the {name} because you wrote soft." for name, depth in depths.items())
    if notes := result.get("idleHands"):
        intro["posture"] = " ".join(note["text"]+" "+note["fix"] for note in notes)
    if result.get("readAs") and "readAs" not in status:
        intro["readAs"] = result["readAs"]
    if "verdict" in status:
        intro = {"verdict": status["verdict"], **intro}
    return {**intro, **status}


FILES = {"source", "previous", "cameraPath", "constraintFile", "restSource", "buffers",
         "others", "motions", "reference", "partner", "approved", "next"}
FULL = re.compile("[a-f0-9]{32}")


class Jobs:
    """One directory snapshot per call. Suggestions never select a job."""
    def __init__(self, folder):
        self.folder = folder

    @cached_property
    def ids(self):
        if not self.folder.is_dir():
            return set()
        return {p.name for p in self.folder.iterdir() if FULL.fullmatch(p.name) and p.is_dir()}

    def short(self, ident):
        for n in range(6, 32):
            if not any(other != ident and other.startswith(ident[:n]) for other in self.ids):
                return ident[:n]
        return ident

    def resolve(self, value):
        value = value.lower()
        if FULL.fullmatch(value) and (self.folder/value).exists():
            return value                                        # Without a look at all the other jobs.
        matches = sorted(i for i in self.ids if i.startswith(value))
        if len(matches) == 1 and len(value) >= 6:
            return matches[0]
        if len(value) < 6:
            why = "Give at least 6 hex digits of a job ID."
        elif matches:
            why = "Ambiguous job ID. Give more digits."
        else:
            why = "No job has this ID. Nothing was submitted under it."
        if self.ids:
            if not matches:
                pattern = value[:32]

                def rank(ident):
                    return -SequenceMatcher(None, pattern, ident[:len(pattern)]).ratio(), ident

                matches = sorted(self.ids, key=rank)
            why += " Closest jobs: " + ", ".join(self.short(i) for i in matches[:3])
        raise ValueError(why)

    def expand(self, value, faults, field="", path=""):
        def lookup(token):
            try:
                return self.resolve(token)
            except ValueError as error:
                faults.append(f"{path}: {error}")
                return token

        if isinstance(value, str):
            if field in ("id", "job", "verifyOnlyId", "samePersonAs") and path == field:
                return lookup(value)
            if field in FILES and value.startswith("jobs/"):
                token, slash, rest = value[5:].partition("/")
                if slash and token and token not in (".", "..") and "\\" not in token and ":" not in token:
                    return f"jobs/{lookup(token)}/{rest}"
            if path == "sequence.example" and (match := re.fullmatch(r"fit-([^-]+)-([A-Za-z0-9_-]{43})", value)):
                if not FULL.fullmatch(match[1]):
                    return f"fit-{lookup(match[1])}-{match[2]}"
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                here = f"{path}.{key}" if path else key
                if field == "expectedSources":
                    key = self.expand(key, [], "source", here)
                    if key in result:
                        faults.append(f"{here}: duplicate source after expanding job IDs.")
                result[key] = self.expand(item, faults, key, here)
            return result
        if isinstance(value, list):
            return [self.expand(item, faults, field, f"{path}[{i}]") for i, item in enumerate(value)]
        return value
