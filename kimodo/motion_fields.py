"""Read spelling slips against the full local contract. Never rename user-defined keys."""
from difflib import SequenceMatcher
import re


# Requests that describe a movement, and the question how far one is. Everywhere else an unknown or empty field is refused: an import with verifyOnlyId null
# would not only look but import, and a field that grants or pins something must never be left out in silence.
DRAWN = {"motion_keyframe", "motion_plan", "motion_scene", "motion_perform", "motion_fit", "motion_loop", "kimodo_status"}


def word(name):
    return re.sub("[-_]", "", name).lower()


def _close(a, b):
    if min(len(a), len(b)) < 4 or abs(len(a)-len(b)) > 1:
        return False
    if len(a) > len(b):
        a, b = b, a
    i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), len(a))
    if len(a) < len(b):
        return a[i:] == b[i+1:]
    return a[i+1:] == b[i+1:] or a[i:i+2] == b[i:i+2][::-1] and a[i+2:] == b[i+2:]


def aside(key):
    """A name by which its author says that it is no part of the movement."""
    return word(key).endswith(("ignore", "ignored", "dummy", "fix", "note", "placeholder"))


def spelling(key, known):
    name = word(key)
    if aside(key):
        return None
    aliases = {"pos": "position", "loopblendframes": "blendFrames", "easing": "ease", "hips": "pelvis", "leftfeet": "leftFoot", "rightfeet": "rightFoot"}
    if aliases.get(name) in known:
        return aliases[name]
    candidates = {k: word(k) for k in known}
    for match in (lambda s: name == s,
                  lambda s: name+"s" == s or name == s+"s" or name == s+"es"
                  or any(s == name+unit for unit in ("degrees", "metres", "seconds")),
                  lambda s: _close(name, s)):
        found = [k for k, v in candidates.items() if match(v)]
        if found:
            return found[0] if len(found) == 1 else None


def _wish(value):
    if isinstance(value, list):
        return any(map(_wish, value))
    if isinstance(value, dict):
        return any(k in ("position", "anchor", "place", "space") or _wish(v) for k, v in value.items())
    return value is True or type(value) in (float, int) or isinstance(value, str) and (
        len(value.split()) > 3 or re.search(r"[\d@]|seat|ground|world|door|floor|table|hand|foot", value, re.I))


LEFT_OUT = "Left out unknown fields: ", "Check these omitted movement requests: "


def omitted(notes):
    return [line for line in notes if line.startswith(LEFT_OUT)]


def _line(rows):
    return ", ".join(rows[:5])+(f" and {len(rows)-5} more" if len(rows) > 5 else "")+"."


def _merge(first, later):
    if first == later:
        return first
    if isinstance(first, dict) and isinstance(later, dict):
        out = dict(first)
        for key, value in later.items():
            out[key] = _merge(out[key], value) if key in out else value
        for group in ({"relax", "position", "by", "anchor"}, {"lookAt", "pitchDegrees"}, {"lookAt", "yawDegrees"}):
            if len(group & out.keys()) > 1:
                raise ValueError
        return out
    raise ValueError


def _frames(rows, path, said):
    seen, result = {}, []
    for row in rows:
        frame = row.get("frame") if isinstance(row, dict) else None
        if type(frame) is int:
            if frame in seen:
                try:
                    result[seen[frame]] = _merge(result[seen[frame]], row)
                    said.append(f"Merged {path} at frame {frame}.")
                except ValueError:
                    result[seen[frame]] = row
                    said.append(f"Used the later entry in {path} at frame {frame} because the two disagree.")
                continue
            seen[frame] = len(result)
        result.append(row)
    return result


def read(name, args, shapes, extra, said):
    from motion_slips import HANDS
    dropped, wishes, renamed = [], [], []

    def visit(value, rules, path, field):
        forms = [form for rule in rules for form in (rule, *rule.get("anyOf", ()))]
        if isinstance(value, list):
            items = [r["items"] for r in forms if "items" in r]
            if not items:
                return value
            rows = [visit(v, items, f"{path}[{i}]", "") for i, v in enumerate(value)]
            if field in ("poses", "keys") and (field == "poses" or "objects[" in path):
                return _frames(rows, path, said)
            if field in ("support", "contacts"):
                for i, text in enumerate(rows):
                    if isinstance(text, str):
                        part, sep, rest = text.partition("@")
                        fixed = spelling(part, ("left-foot", "right-foot", "left-hand", "right-hand", "pelvis"))
                        if fixed and fixed != part:
                            rows[i] = fixed+sep+rest
                            renamed.append(f"{text} as {rows[i]}")
            return rows
        if not isinstance(value, dict):
            return value
        props = {}
        for rule in forms:
            for k, v in rule.get("properties", {}).items():
                props.setdefault(k, []).append(v)
        more = [r["additionalProperties"] for r in forms if isinstance(r.get("additionalProperties"), dict)]
        required = set().union(*(r.get("required", ()) for r in forms))
        out = {}
        for key, v in value.items():
            here = f"{path}.{key}" if path else key
            if key not in props and not more and any(r.get("additionalProperties") is False for r in forms):
                if (key == "ease" and field in (*HANDS, "pelvis") or key == "way" and name == "motion_scene"
                        or name == "motion_fit" and field == "request" and key == "wait"
                        or key == "versions" and name == "motion_keyframe"):
                    out[key] = v
                    continue
                dest = spelling(key, props)
                if dest and dest not in value and dest not in out:
                    renamed.append(f"{here} as {dest}")
                    key = dest
                else:
                    if props and _wish(v) and not aside(key):
                        near = max(props, key=lambda s: SequenceMatcher(None, word(key)[:80], word(s)).ratio())
                        wishes.append(f"{here} (nearest {near})")
                    else:
                        dropped.append(here)
                    continue
            if key == "craft":
                out[key] = v                                     # Has words of its own for what is wrong in it, the same for every tool.
                continue
            child = props.get(key, more)
            if child and field != "expectedSources":
                v = visit(v, child, here, key)
                # Empty support means flight. Empty option objects can explicitly start a check.
                empty = v == {} and key != "versions" and (key in (*HANDS, "pelvis", "spine", "head", "shoulders", "taskChecks", "pose")
                                     or any(r.get("required") or r.get("minProperties") for r in child)
                                     or not any("object" in str(r.get("type", ())) or "anyOf" in r for r in child))
                if key in props and key not in required and (v is None or v == [] and key != "support" or empty):
                    continue
            out[key] = v
        return out

    rules = [dict(properties=shapes, additionalProperties=False, required=extra.get("required", ()))]
    if name == "motion_plan":
        rules.append(extra)
    result = visit(args, rules, "", "")
    if dropped:
        said.append(LEFT_OUT[0]+_line(dropped))
    if wishes:
        said.append(LEFT_OUT[1]+_line(wishes))
    if renamed:
        said.append("Read "+_line(renamed))
    return result


def anchors(args, said):
    if not args.get("kits") or not args.get("poses"):
        return
    from motion_kit import Scene, KITS, _held_to
    names = None
    for row in args["poses"]:
        for field in ("pelvis", "leftHand", "rightHand", "leftFoot", "rightFoot"):
            spec = row.get(field)
            if not isinstance(spec, dict) or not isinstance(spec.get("anchor"), str):
                continue
            if names is None:
                _held_to(KITS, args["kits"], "kits")
                names = Scene(args).anchors
            place = spec["anchor"]
            if place not in names:
                matches = [key for key in names if key.endswith("-"+place)]
                if len(matches) == 1:
                    spec["anchor"] = matches[0]
                    line = f"Read {place} as {matches[0]}, the only matching kit place."
                    if line not in said:
                        said.append(line)


def held_origin(args, said):
    """With snap the palm coincides with the origin. An independent world key can locate it.

    During other holds the current transform depends on the hand. A pickup pose or an old
    object origin gives no world position for that later frame.
    """
    from motion_inputs import rows
    for _, thing in rows(args.get("objects")):
        if not thing.get("keys") or len(thing.get("held", ())) != 1 or thing.get("flights"):
            continue
        hold = thing["held"][0]
        if not hold.get("snap") or "gripOffsetMetres" in hold or hold["joint"] not in ("left-hand", "right-hand"):
            continue
        hand = hold["joint"][:-5]+"Hand"
        for index, pose in rows(args.get("poses")):
            spec, frame = pose.get(hand), pose.get("frame")
            if not isinstance(spec, dict) or spec.get("space") != thing["name"] or spec.get("position") != [0, 0, 0]:
                continue
            if not hold["startFrame"] < frame < hold["endFrame"] or "thumb" in spec or isinstance(spec.get("palm"), list):
                continue
            key = next((k for k in thing.get("keys", ()) if k["frame"] == frame and set(k) == {"frame", "position"}), None)
            if key:
                spec.update(space="world", position=key["position"])
                thing["keys"].remove(key)
                if not thing["keys"]:
                    del thing["keys"]
                said.append(f"Used {thing['name']}'s world key for poses[{index}].{hand} because snap puts its origin in the palm.")


def checks(args, said):
    from motion_inputs import rows
    from motion_surface_check import PARTS
    frames = args.get("frames")
    if frames is None and not {"base", "sequence", "continues"} & args.keys() and isinstance(args.get("poses"), list) and args["poses"]:
        last = args["poses"][-1]
        if isinstance(last, dict) and type(last.get("frame")) is int and "holdFrames" not in last:
            frames = last["frame"]+1
    base = args.get("base")
    if frames is None and isinstance(base, dict) and base.get("sourceFps", 30) == 30:
        if type(base.get("startFrame", 0)) is int and type(base.get("endFrame")) is int:
            frames = base["endFrame"]-base.get("startFrame", 0)
    clipped, support, off_ground, parts = [], [], [], []

    def clip(row, path):
        if type(frames) is int and frames > 1:
            for k, end in (("frame", frames-1), ("endFrame", frames)):
                if row.get(k) == end+1 and type(row.get("startFrame", 0)) is int and row.get("startFrame", 0) < frames:
                    row[k] = end
                    clipped.append(path+"."+k)

    if isinstance(args.get("taskChecks"), dict):
        for key, group in args["taskChecks"].items():
            for i, row in rows(group):
                clip(row, f"taskChecks.{key}[{i}]")
    scene = args.get("scene")
    obstacles = [box.get("name") for _, box in rows((scene if isinstance(scene, dict) else args).get("obstacles"))]
    for i, row in rows(args.get("surfaceChecks")):
        path = f"surfaceChecks[{i}]"
        clip(row, path)
        if "solid" in row and "part" in row:
            wall, surface = row["solid"], row.get("surface")
            if row["part"] in PARTS and surface != "ground" and (surface in obstacles or surface == "top" and wall in obstacles or args.get("kits")):
                if surface == "top" and surface not in obstacles:
                    row.update(surface=wall, face="top")
                del row["solid"]
                parts.append(f"{path}.part on {row['surface']}")
            elif surface == "ground" and wall in obstacles and row["part"] not in PARTS:
                del row["part"]
                said.append(f"Used {path}.solid because only the obstacle is known.")
            elif surface == "ground" and row["part"] in PARTS and wall not in obstacles and "kits" not in args:
                del row["solid"]
                said.append(f"Used {path}.part because no obstacle is named {wall!r}.")
            else:
                raise ValueError(f"{path} needs part on a named surface or solid on ground, in separate checks.")
        if row.get("part") in PARTS[:-1] and row.get("surface") == "ground" and "support" not in row:
            row["support"] = True
            support.append(path)
        elif "support" in row and (row.get("surface") != "ground" or "solid" in row):
            del row["support"]
            off_ground.append(path+".support")
    if parts:
        said.append("A solid can only be checked against ground. Used "+_line(parts))
    if off_ground:
        said.append("Support only counts for a limb on ground. Left out "+_line(off_ground))
    if support:
        said.append("Used support=true on ground for "+_line(support))
    if clipped:
        said.append("Cut checks at the end of the clip: "+_line(clipped))


def pins(args, said):
    from motion_hyperlink import sources
    expected = args.get("expectedSources")
    if not isinstance(expected, dict):
        return
    try:
        names = set(sources(args))
        if isinstance(args.get("continues"), dict):
            names.add(args["continues"].get("source"))
    except (AttributeError, KeyError, TypeError, ValueError):
        return  # The contract will explain the malformed source.
    if names-expected.keys() and expected.keys()-names:
        return  # A source is used that has no pin, and another one is pinned. Perhaps that is the file that was meant, so it is refused.
    for source, digest in list(expected.items()):
        if source not in names or isinstance(digest, str) and re.fullmatch("[A-Za-z_-]{1,32}", digest):
            why = "is undeclared" if source not in names else "needs a 64-digit SHA-256 hash"
            said.append(f"Left out expectedSources entry for {source} because it {why}.")
            del expected[source]
    if not expected:
        del args["expectedSources"]
