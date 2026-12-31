"""What a request says about the movement between its poses. Standard library only: the server reads it before a job exists."""
import json
from pathlib import Path

SAMPLES, SEED = 2, 42
WEIGHTS = Path(__file__).resolve().parent/"models"/"trunk.npz"      # Not part of the public package.
LONG, SHORT = 300, 30                                              # Frames of one sentence that the model takes.
SCHEMA = dict(
    type="object", additionalProperties=False,
    description="Natural movement between poses that pass, for example {\"text\":\"A person waves with the right hand.\"}. A model draws the way between them, and the take keeps "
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
KEPT = " Hands, feet, steps and held things keep their places. If that fails a check, you get this take again."
DRAWN = "between {\"text\":\"<what the person does, in English>\"}"
NEXT = SAME+DRAWN+". A model draws natural movement between them, which takes a few minutes."+KEPT
QUICK = (SAME+"between {\"trunk\":true}. In seconds the trunk goes along with the hands as it does in people. Where arms or a walk still look stiff, use "+DRAWN
         + " instead. It does the same, and a model draws movement between the poses, which takes a few minutes."+KEPT)


def _open(poses):
    """Whether some pose places a hand in the world and says nothing about the trunk. motion_trunk decides it for good, on the solved poses."""
    place = lambda hand: isinstance(hand, list) or isinstance(hand, dict) and "position" in hand and hand.get("space", "world") == "world"  # noqa: E731
    return any((place(row.get("leftHand")) or place(row.get("rightHand"))) and isinstance(row.get("pelvis"), dict)
               and not {"spine", "pose", "way"} & row.keys() and not {"pitchDegrees", "rollDegrees"} & row["pelvis"].keys() for row in poses if isinstance(row, dict))


def offer(status, jobs, drawn):
    """Says in the answer, not in the file, what is left to do for a take of poses that pass. An agent stops at passed: true."""
    result = status.get("result") if status.get("state") == "done" else None
    keys = result.get("keys") if isinstance(result, dict) else None
    if not isinstance(keys, dict) or keys.get("passed") is not True or keys.get("draft") or "between" in keys:
        return
    try:
        request = json.loads((jobs/status["id"]/"request.json").read_text("utf-8"))
        args = request["args"]
        if request["name"] != "motion_keyframe" or {"base", "partners"} & args.keys() or status["result"]["frames"] < SHORT or not drawn():
            return
    except (OSError, ValueError, KeyError, TypeError):
        return
    rows = dict(keys)
    keys.clear()
    for key, value in rows.items():
        keys[key] = value
        if key == "passed":
            keys["next"] = QUICK if WEIGHTS.is_file() and _open(args.get("poses", ())) else NEXT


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
