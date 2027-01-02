"""Slips in a request that can be meant in one way only.

Agents spend a call on each refusal, and they have few. In trials with small models one call in six went to one of these. So they are read as they are
meant, and the answer says how, once for all places. Anything that could mean two things is still refused."""
import re

NUMBERS = ("frames", "groundMetres", "characterScale")
ALREADY = {"base", "continues", "sequence", "kits"}            # There are things already, and a row may only change one of them.
HANDS = ("leftHand", "rightHand", "leftFoot", "rightFoot")


def check_edits(args):
    extra = ("contacts", "objects", "ballistic", "offsets", "flow", "style", "tempo", "chains", "face", "speech")
    common = {"frame", "name", "ease", "role", "purpose", "support", "spine", "head"}
    layers = args.get("layers", {})
    simple = layers.keys() <= {"alive"} and any(p.get("head") or p.get("spine") for p in args["poses"])
    if layers and not simple or any(args.get(k) for k in extra) or any(
            k not in (*HANDS, "pelvis") or not isinstance(p[k], dict) or set(p[k]) != {"by"}
            for p in args["poses"] for k in p.keys()-common):
        raise ValueError("Edit the base with by alone first, then use that motion.npz as base for the other changes.")


def two_edits(args, base, frames):
    """Match the float32 channels read by an edit of the first edit's NPZ."""
    import motion_keys_solve as solver
    shifted = solver.shifted(args, base, frames)
    after = tuple(channel.astype("float32").astype(float) for channel in shifted[:2])
    changes = [{k: v for k, v in pose.items() if k not in (*HANDS, "pelvis")} for pose in args["poses"]]
    return solver.solve(dict(args, poses=changes), after, frames, {})


def _last(rows, frames, where, said):
    """A clip of 90 frames ends at 89. Many write 90 for its last pose."""
    if not isinstance(rows, list) or not rows or not isinstance(rows[-1], dict) or rows[-1].get("frame") != frames:
        return rows
    before = rows[-2].get("frame") if len(rows) > 1 and isinstance(rows[-2], dict) else -1
    if type(before) is not int or before >= frames-1:
        return rows
    said.append(where)
    return [*rows[:-1], dict(rows[-1], frame=frames-1)]


def mend(args):
    """The request as it is meant, and what was read differently. What needs no change is returned as it is."""
    args, said = dict(args), []
    for name in NUMBERS:
        if isinstance(args.get(name), str) and re.fullmatch(r"-?\d+(\.\d+)?", args[name].strip()):
            value = float(args[name])
            args[name] = int(value) if value.is_integer() else value
            said.append(f"{name} was read as the number {args[name]}.")
    frames, late = args.get("frames"), []
    if type(frames) is int and frames > 1:
        if "poses" in args:
            args["poses"] = _last(args["poses"], frames, "poses", late)
        if isinstance(args.get("objects"), list):
            args["objects"] = [dict(row, keys=_last(row["keys"], frames, f"objects[{i}].keys", late)) if isinstance(row, dict) and "keys" in row else row
                               for i, row in enumerate(args["objects"])]
    if late:
        said.append(f"The last frame of {', '.join(late)} was read as {frames-1}. A clip of {frames} frames ends there, the first is 0.")
    still = [row for row in args["objects"] if isinstance(row, dict) and isinstance(row.get("origin"), list) and not {"keys", "held", "flights", "track", "mechanism", "drive"} & row.keys()
             ] if isinstance(args.get("objects"), list) and not ALREADY & args.keys() else []
    if still:
        # A table, a jar that a hand only leans on. In an edit it could move a thing that is there already.
        args["objects"] = [dict(row, keys=[dict(frame=0, position=row["origin"])]) if any(row is one for one in still) else row for row in args["objects"]]
        said.append(f"{', '.join(str(row.get('name')) for row in still)} in objects has an origin and nothing that moves it, so it stands there all the time.")
    if isinstance(args.get("poses"), list):
        poses, placed, looks, eased = [], [], [], []
        for i, row in enumerate(args["poses"]):
            if isinstance(row, dict):
                for key in HANDS:
                    if isinstance(row.get(key), dict) and {"relax", "position"} <= row[key].keys():
                        row = dict(row, **{key: {k: v for k, v in row[key].items() if k != "relax"}})
                        placed.append(f"poses[{i}].{key}")
                eases = {str(row[key]["ease"]): row[key]["ease"] for key in (*HANDS, "pelvis") if isinstance(row.get(key), dict) and "ease" in row[key]}
                if len(eases) == 1 and row.get("ease", *eases.values()) == next(iter(eases.values())):
                    row = {key: {k: v for k, v in value.items() if k != "ease"} if key in (*HANDS, "pelvis") and isinstance(value, dict) else value for key, value in row.items()}
                    row["ease"] = next(iter(eases.values()))
                    eased.append(f"poses[{i}]")
                head = row.get("head")
                if isinstance(head, dict) and "lookAt" in head and {"pitchDegrees", "yawDegrees"} & head.keys():
                    row = dict(row, head={k: v for k, v in head.items() if k not in ("pitchDegrees", "yawDegrees")})
                    looks.append(f"poses[{i}].head")
            poses.append(row)
        if placed:
            said.append(f"relax was left out where a position is given: {', '.join(placed)}. A limb takes one of them.")
        if looks:
            said.append(f"Yaw and pitch were left out where lookAt is given: {', '.join(looks)}. Roll stays.")
        if eased:
            said.append(f"ease was read as that of the whole pose: {', '.join(eased)}. A single limb has none.")
        if placed or looks or eased:
            args["poses"] = poses
    return args, said


FORM = 'Each is a list of {...}. See motion_guide {"contract":"motion_keyframe","fields":["objects","obstacles","poses"]}.'
ROWS = dict(poses='{"frame":0}', objects='{"name":"cup","keys":[{"frame":0,"position":[x,y,z]}]}', obstacles='{"name":"table","boxMin":[x,y,z],"boxMax":[x,y,z]}')


def odd(args):
    """Refuse what motion_plan lets through and nobody can read: a number for a list, a list for a name. The sentence says how it is written."""
    def shown(value):
        text = repr(value)
        return text if len(text) <= 60 else text[:57]+"..."
    for name, row in ROWS.items():
        if name not in args:
            continue
        if not isinstance(args[name], list):
            raise ValueError(f"{name} is {shown(args[name])}. It has to be a list, for example [{row}].")
        for i, one in enumerate(args[name]):
            if not isinstance(one, dict):
                raise ValueError(f"{name}[{i}] is {shown(one)}. It has to look like {row}.")
            for field in ("name", "object"):
                if name != "poses" and field in one and not isinstance(one[field], str):
                    raise ValueError(f"{name}[{i}].{field} is {shown(one[field])}. It has to be one name in quotes."+(" Write a solid for each object that has it." if field == "object" else ""))
            if name == "objects" and "keys" in one and not (isinstance(one["keys"], list) and all(isinstance(key, dict) for key in one["keys"])):
                raise ValueError(f'objects[{i}].keys is {shown(one["keys"])}. It has to be a list, for example [{{"frame":0,"position":[x,y,z]}}].')


def told(args):
    """What the answer to a submission says about it at once."""
    from motion_between_request import unmeasured
    said = mend(args)[1]
    odd(args)
    # A kit or an earlier take may bring the body along. Then the finished take says it.
    if {"kits", "continues", "sequence"} & args.keys():
        return {"readAs": said} if said else {}
    try:
        bare = unmeasured(args)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"objects, obstacles or poses are written in a form that nobody can read ({type(error).__name__}). {FORM}") from error
    return {**({"readAs": said} if said else {}), **({"unmeasured": bare} if bare else {})}


def example(args):
    """A recipe asked for as an example. It has poses to adapt, or names the whole request that belongs to it."""
    import motion_recipes
    name = args.get("example")
    if not isinstance(name, str) or name == "list" or name in motion_recipes.examples():
        return args, []
    recipe = next((row for row in motion_recipes.recipes() if row["id"] == name), None)
    if recipe is None:
        return args, []
    rest = {k: v for k, v in args.items() if k != "example"}
    if "example" in recipe:
        return dict(rest, example=recipe["example"]), [f"{name} is an action. This is the whole request that belongs to it, {recipe['example']}."]
    return dict(rest, actions=[name, *(one for one in rest.get("actions", ()) if one != name)]), [
        f"{name} is an action without a whole request. These are its poses. Adapt them."]
