"""What a request says about the movement between its poses. Standard library only: the server reads it before a job exists."""
import json
import math
from pathlib import Path

import motion_said

SAMPLES, SEED = 2, 42
WEIGHTS = Path(__file__).resolve().parent/"models"/"trunk.npz"      # Not part of the public package.
SMALL, TARGET = .05, .02                                           # Metres. Poses whose faults are all smaller than SMALL get their drawing, too. They still do not pass. TARGET is that of motion_keys.
LONG, SHORT = 300, 30                                              # Frames of one sentence that the model takes.
SCHEMA = dict(
    type="object", additionalProperties=False,
    description="Natural movement between the poses. {\"text\":\"A person waves with the right hand.\"} is enough. A model draws the way between them, and the take keeps "
                "every written place, all steps and what hands hold. If that fails a check, the take of the poses alone is kept and keys.between says why. Takes minutes. "
                "source puts a clip from kimodo_generate on the poses instead.",
    properties=dict(
        text=dict(description="English. For several actions a list of {frame, text}.", anyOf=[dict(type="string", maxLength=512),
                         dict(type="array", minItems=1, maxItems=32, items=dict(
                             type="object", additionalProperties=False, required=["frame", "text"],
                             properties=dict(frame=dict(type="integer", minimum=0, maximum=9599), text=dict(type="string", maxLength=512))))]),
        source=dict(type="string", minLength=1, maxLength=400, description="As long as this take, drawn with result.keys.fewerPins. Half of it is used, as of any drawing."),
        samples=dict(type="integer", minimum=1, maximum=4, description="Drawings to choose from. Default 2."),
        seed=dict(type="integer", minimum=0, maximum=4294967295)))
if WEIGHTS.is_file():
    SCHEMA["properties"]["trunk"] = dict(type="boolean", description="Gives the trunk a tilt, lean and turn like recorded people have, in poses with a placed hand that say nothing "
                                                                     "about it. Written angles stay. On with text unless false. true alone needs no text and takes seconds.")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


SAME = "The poses pass, and between them the take still moves stiffly. When you are content with the poses, send the same request once more with "
NEAR = "{count} left, none over 5 cm. Correct what matters. The drawing works all the same, and between the poses the take still moves stiffly: send the same request once more with "
KEPT = " Hands, feet, steps and held things keep their places. If that fails a check, you get this take again."
KEEP = ("Keep between in the request whenever you change a pose or anything else. Without it you get the stiff way between the poses again.")
LOOK = "hand_in_air", "cup_not_at_lips"                            # Reminders that fail nothing. An agent that stops at passed would not read them.
FIRST = "Read the first of warnings before you stop: it breaks no limit, and whoever watches will see it. "
DRAWN = "between {\"text\":\"<what the person does, in English>\"}"
NEXT = SAME+DRAWN+". A model draws natural movement between them, which takes a few minutes."+KEPT
QUICK = (SAME+"between {\"trunk\":true}. In seconds the trunk goes along with the hands as it does in people. Where arms or a walk still look stiff, use "+DRAWN
         + " instead. It does the same, and a model draws movement between the poses, which takes a few minutes."+KEPT)


def _open(poses):
    """Whether some pose places a hand in the world and says nothing about the trunk. motion_trunk decides it for good, on the solved poses."""
    place = lambda hand: isinstance(hand, list) or isinstance(hand, dict) and "position" in hand and hand.get("space", "world") == "world"  # noqa: E731
    return any((place(row.get("leftHand")) or place(row.get("rightHand"))) and isinstance(row.get("pelvis"), dict)
               and not {"spine", "pose", "way"} & row.keys() and not {"pitchDegrees", "rollDegrees"} & row["pelvis"].keys() for row in poses if isinstance(row, dict))


def faults(keys):
    """What keeps a take from passing: rows of what is at fault, by how many metres, and in which frames.

    What no length tells, such as a palm that faces the wrong way or an arm inside the trunk, counts as metres."""
    from motion_findings import FAILS
    grave, rows = 9., []

    def measured(text):
        """Has a row with its depth already? What comes out on the other side of a board is more than its depth says."""
        code = motion_said.said(text).get("code")
        return code == "load_inside" and "comes out on the other side" not in text or code == "load_cuts_corner" and " m into the " in text
    for name in ("clearance", "loadClearance", "contacts", "targets", "reach"):
        for row in keys.get(name) or ():
            if row.get("passed") is True or name == "reach" and row["maxShortfallMetres"] <= TARGET:
                continue
            size = next((row[key] for key in ("depthMetres", "maxDriftMetres", "errorMetres", "maxShortfallMetres") if key in row), grave)
            if name in ("contacts", "targets") and size <= row["toleranceMetres"]:
                size = grave
            rows.append(((name, row.get("part") or row.get("joint"), row.get("obstacle") or row.get("object")), size,
                         (row["frame"]-2, row["frame"]+3) if "frame" in row else (row["startFrame"], row["endFrame"])))
    return rows+[(("warning", text, None), grave, None) for text in keys.get("warnings") or () if text.endswith(FAILS) and not measured(text)]


OWN_WAY = 64                                   # From these rules on a thing on keys of its own is measured against what stands around it.


def unmeasured(args, rules=OWN_WAY):
    """What passed does not cover, in a sentence or two: things without a body, and in a take of older rules things that hands carry along keys of their own."""
    return " ".join(text for text in (_bodiless(args), _unchecked(args) if rules < OWN_WAY else None) if text) or None


def _carried(args):
    """The rows of things that a hand carries along keys of their own."""
    if not isinstance(args.get("objects"), list) or not isinstance(args.get("poses"), list):
        return []
    carried = {pose[hand]["space"] for pose in args["poses"] if isinstance(pose, dict) for hand in ("leftHand", "rightHand") if isinstance(pose.get(hand), dict) and isinstance(pose[hand].get("space"), str)}
    return [row for row in args["objects"] if isinstance(row, dict) and row.get("name") in carried and not row.get("held") and isinstance(row.get("keys"), list)
            and any(isinstance(key, dict) and key.get("position") != row["keys"][0].get("position") for key in row["keys"][1:] if isinstance(row["keys"][0], dict))]


def _slides(row):
    """A drawer goes along one level line and does not turn. It runs in its cabinet, and that is no fault."""
    spots = [key["position"] for key in row["keys"] if isinstance(key, dict) and isinstance(key.get("position"), list) and len(key["position"]) == 3]
    if row.get("mechanism") or any(isinstance(key, dict) and key.get("degrees") for key in row["keys"]):
        return bool(row.get("mechanism"))
    x, y, z = max(([b-a for a, b in zip(spots[0], spot)] for spot in spots), key=lambda way: math.hypot(*way))
    far = math.hypot(x, y, z)
    return abs(y) < .05*far and all(math.hypot(*(b-a-sum((q-p)*w for p, q, w in zip(spots[0], spot, (x, y, z)))/far**2*way for a, b, way in zip(spots[0], spot, (x, y, z)))) < .01 for spot in spots)


def _unchecked(args):
    """Up to rules 63 motion_load_clearance follows only what is held. A thing with keys of its own goes where they say, also through a table."""
    names = [row["name"] for row in _carried(args) if not _slides(row)]
    others = [row.get("name") for row in args.get("obstacles") or () if isinstance(row, dict) and row.get("object") not in names and isinstance(row.get("name"), str)]
    if not names or not others:
        return None
    return (f"Nothing measures {', '.join(names[:3])} against {', '.join(others[:3])} on the way, because {'it moves' if len(names) == 1 else 'they move'} by keys. "
            "Have it above the edge before the body gets there, and look at the pictures.")


def _bodiless(args):
    """What is held or carried and has no body. Nothing was measured against it, so passed says little about it."""
    if not isinstance(args.get("objects"), list):
        return None
    solid = {row.get("object") for row in args.get("obstacles") or () if isinstance(row, dict)}
    # A part of a kit brings its body along. Its row has nothing but the keys.
    own = [id(row) for row in _carried(args) if "kits" not in args or "origin" in row]
    names = [row["name"] for row in args["objects"] if isinstance(row, dict) and (row.get("held") or id(row) in own) and row.get("name") not in solid and isinstance(row.get("name"), str)]
    if not names:
        return None
    return (f"{', '.join(names[:4])} {'has' if len(names) == 1 else 'have'} no body. Nothing is measured against it, a hand may hang beside it, and the pictures show no more than a line. Add to obstacles "
            f'{{"name":"{names[0]}Body","object":"{names[0]}","kind":"body","boxMin":[x,y,z],"boxMax":[x,y,z]}}, in metres from its own origin.')


def offer(status, jobs, drawn):
    """Says in the answer, not in the file, what is left to do for a take of poses that pass, or nearly. An agent stops at passed: true."""
    result = status.get("result") if status.get("state") == "done" else None
    keys = result.get("keys") if isinstance(result, dict) else None
    if not isinstance(keys, dict) or type(keys.get("passed")) is not bool or keys.get("draft"):
        return
    more = {}
    try:
        request = json.loads((jobs/status["id"]/"request.json").read_text("utf-8"))
        args = request["args"]
        if request["name"] != "motion_keyframe":
            return
        if bare := unmeasured(args, keys.get("rules") or 1):
            more["unmeasured"] = bare
        if "between" in args:
            more["next"] = KEEP
        left = [] if keys["passed"] else faults(keys)
        near = keys["passed"] or left and max(size for _, size, _ in left) <= SMALL
        if near and "between" not in keys and not {"base", "partners"} & args.keys() and status["result"]["frames"] >= SHORT and drawn():
            said = QUICK if WEIGHTS.is_file() and _open(args.get("poses", ())) else NEXT
            more["next"] = said if keys["passed"] else said.replace(SAME, NEAR.format(count="One small fault is" if len(left) == 1 else f"{len(left)} small faults are"))
        if keys["passed"] and any(motion_said.said(text).get("code") in LOOK for text in keys.get("warnings") or () if isinstance(text, str)):
            more["next"] = FIRST+more.get("next", "")
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if not more:
        return
    rows = dict(keys)
    keys.clear()
    for key, value in rows.items():
        keys[key] = value
        if key == "passed":
            keys.update(more)


def validate(args, frames):
    spec = args["between"]
    _require("base" not in args, "between needs a take of its own poses. Leave out base, or leave out between.")
    _require(not args.get("partners"), "between works for one person alone. Leave it out here.")
    _require(not {"text", "source"} <= spec.keys() and ({"text", "source"} & spec.keys() or spec.get("trunk")),
             'between needs text, what the person does, or source, a clip that was drawn already. For example {"text":"A person waves."}.')
    _require("text" in spec or not {"samples", "seed"} & spec.keys(), "between.samples and between.seed belong to text. Nothing is drawn without it.")
    _require(not spec.get("trunk") or WEIGHTS.is_file(), "between.trunk needs a file of weights that is not part of this installation. Leave trunk out.")
    _require(frames is None or frames >= SHORT, f"between needs at least {SHORT} frames.")
    if isinstance(spec.get("text"), list) and frames is not None:
        at = [row["frame"] for row in spec["text"]]
        _require(at[0] == 0 and all(b-a >= SHORT for a, b in zip(at, [*at[1:], frames])),
                 f"between.text: the first part starts at frame 0, and each part lasts at least {SHORT} frames. The take has {frames}.")
