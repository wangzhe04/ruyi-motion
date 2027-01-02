"""The code and the data of every sentence in which the engine says what it found: a real example of each, held against the source. No solver."""
import ast
from pathlib import Path
import re
import unittest

import motion_craft
import motion_findings as findings
import motion_rules
import motion_said
import motion_space
from runtime_payload import RUNTIME

HERE = Path(__file__).resolve().parent
# Modules that write sentences for the warnings of a result.
SAID_IN = """compose compose_objects motion_asset motion_asset_blender motion_asset_mend motion_asset_rig motion_asset_unreal motion_carry motion_cast_check motion_cast_files motion_cast_join motion_cast_solve
    motion_child motion_corner motion_drive motion_flight motion_hand_arrival motion_hits motion_idle motion_keys motion_keys_solve motion_on_clip motion_own_times motion_perform motion_picture motion_quality motion_readback motion_reminders motion_seat_approach motion_steps motion_timeline""".split()
# Modules with lists of these names, too, and why none of their sentences needs a code of the table.
NOT_SAID = dict(
    motion_inputs="admission receipts", plugin="admission receipts", motion_versions="what a version changed", motion_cast="touch receipts", motion_views="picture receipts",
    motion_cast_picture="frame receipts", motion_findings="structured rows",
    engine="hands on what motion_quality says", motion_asset_ue="hands on what motion_child says", motion_editor="hands on what motion_child says", motion_phases="hands on what motion_craft says",
    motion_glb="writes the notes of the file, which are no warnings", motion_take="writes the notes of view.json", motion_view="writes the notes of view.json", motion_craft="its notes have a kind",
    motion_interaction="its findings have a kind", motion_follow="its places have a kind", motion_follow_room="its camera warnings become look rows with a kind",
    motion_biomechanics="its rows have a metric", motion_fit="says what a kit does instead, a row of its own", motion_fit_solve="hands on the warnings of its takes", motion_hyperlink="hands on what motion_keys says",
    motion_audition="prefixes warnings from compose and motion_quality with the candidate number", motion_follow_solve="reads the notes of the request", motion_fixes="compares the warnings of a trial with those of the take",
    motion_seat_back="its list named notes holds measured rows of the gap to a backrest, not sentences")
# Texts in functions of SAID_IN that are no warning: pieces of a sentence, and what a tool or a picture says. Beginnings, and each has to be needed.
PIECES = """Who stands has the pelvis|Life added to what the take|Words that this take is speaking|the body does not walk through|the body is pushed with|the guards could not measure|Look at the source clips and at the joins|This clip does not travel. Its root stays|Read asset.json for|Check rig.ready and|Check the range of the source
    Move \0 at least \0 m towards|Move the \0Hand of|Set the feet of|Give them more room:|Look at it: kimodo_review| jobs/\0/view.json is there|\0 is missing. Write the key poses|Unknown field \0. Contacts|to carry on the same way round
    Its contact window \0 to|The poses \0 to \0 list|the \0 foot slides|lockFeet left it, because|It is in the clip itself, so|lockFeet could not turn|lockFeet=true turns a slide|pelvis \0 high at|Turn the knee the same way|Let the forearm turn, up|Turn the palm less far, or|Place the feet farther apart, let|Start the next weight shift|Raise the hand, or bend
    Bring the receiving hand to the grip|Put the hand on the grip before|Give points or a solid in|Idle \0. Use contacts to keep|\0 hand at \0 \0 followed the shoulder|\0 From where they were written|Raise the pelvis, or bend|the weight is \0|the torso stays upright|a crouch at frame|in the crouch pelvis|the hands behind the hips|the knees are still bent|frame \0 with the pelvis|the body does not sink|The checks found nothing|NOT CHECKED for clipping
    its trunk leans|a bone of its spine|its hips face|The rest pose of this file is no standing body: \0. Set restSource|No foot stands long enough|The feet were left as they are|This is the skeleton of the engine|This clip goes back to its own
    Estimated pose. Check a native motion instead.|No finger joints. Hand depth uses the wrist only.|Blue left   orange right
    The left ankle stays to the right of the right ankle|The left foot is mostly on the right side of the right one|Walk up facing the seat, turn there|Check the chair's yawDegrees. The approach starts
    \0 more notes about things|\0 more warnings are left out|\0 (\0: \0). The motions are delivered""".replace("\n    ", "|").split("|")
QUIET = "_require", "progress", "ValueError", "RuntimeError", "compile", "match", "search", "sub", "fullmatch", "ask", "tool", "register"


def rendered(node):
    """The strings that this expression can be, with \\0 for everything that is filled in, or [] if it is no string that is written out here."""
    if isinstance(node, ast.Constant):
        return [node.value] if isinstance(node.value, str) else []
    if isinstance(node, ast.JoinedStr):
        return ["".join(part.value if isinstance(part, ast.Constant) else "\0" for part in node.values)]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = rendered(node.left), rendered(node.right)
        return [a+b for a in left or ["\0"] for b in right or ["\0"]] if left or right else []
    return rendered(node.body)+rendered(node.orelse) if isinstance(node, ast.IfExp) else []


def written(name):
    """(line, sentence) of all that the functions of a module write out, and of what stands ready under a name. Not what is raised or refused, and no text about the code."""
    def walk(node):
        for child in ast.iter_child_nodes(node):
            called = getattr(child, "func", None)
            if isinstance(child, ast.Raise) or getattr(called, "attr", getattr(called, "id", "")) in QUIET or isinstance(child, ast.Expr) and isinstance(child.value, ast.Constant) or getattr(child, "arg", "") == "description":
                continue
            texts = rendered(child)
            yield from ((child.lineno, text) for text in texts) if texts else walk(child)
    body = ast.parse((HERE/f"{name}.py").read_text("utf8")).body
    ready = [(node.lineno, text) for node in body if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") != "DESCRIPTION" for text in rendered(node.value)]
    return [(line, text) for line, text in (*ready, *(row for node in body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) for row in walk(node))) if len(text) > 28 and text.count(" ") > 3]


def fits(template, sentence):
    """Is this sentence the one of the source with something in its gaps? In place of its full stop it may go on."""
    at = 0
    for words in template.rstrip(". ").split("\0"):
        found = sentence.find(words, at)
        if found < 0:
            return False
        at = found+len(words)
    return True


def S(text, code, value=None, unit=None, **more):
    """A sentence and all that is read from it. What is neither part, object, person nor limit is in args."""
    own = {key: more.pop(key) for key in ("part", "object", "person", "limit") if key in more}
    return text, dict(code=code, **({} if value is None else dict(value=float(value))), **(dict(unit=unit) if unit else {}), **own, **(dict(args=more) if more else {}))


SAMPLES = [
    S("The steps end in a seated pose on 'chair' at frame 49. The feet may land under the seat. "
      "End the walk standing in front, turn there, then lower the pelvis with both feet planted. See seatApproach in motion_guide with kit 'chair'.",
      "seat_walk_in", object="chair"),
    S("At frame 53 the pelvis faces the back of 'seat', 180 degrees from the seat's forward direction. "
      "For a forward sit, finish the turn facing yawDegrees 90.0 before lowering the hips.", "seat_facing_back", 180, "degrees", object="seat"),
    S("At frame 78 the pelvis faces the back of 'bench', 172 degrees from the seat's forward direction. "
      "Check the chair's yawDegrees. The approach starts behind its back.", "seat_facing_back", 172, "degrees", object="bench"),
    S("The left thigh is 0.04 m inside the right shin at frame 12 (frames 10 to 14), measured on the skin. "
      "The left ankle stays to the right of the right ankle throughout the take. Check the targets of leftFoot and rightFoot before widening the stance. "
      "Facing +Z, the person's left is +X. Facing -Z, it is -X. The take fails for it.", "legs_through", .04, "m", part="left-thigh", other="right-shin"),
    S("The right thigh is 0.06 m inside the left thigh at frame 165 (frames 58 to 261), measured on the skin. "
      "The left foot is mostly on the right side of the right one. If the hips turned there, write move=turn on the pose before. "
      "Else check whether leftFoot and rightFoot are exchanged. At frame 165 the person's own left is [0.0, 0, -1.0]. The take fails for it.", "legs_through", .06, "m", part="right-thigh", other="left-thigh"),
    # Reach, hands and feet
    S("leftHand and rightHand look exchanged: in every pose that places both, the left palm is on the person's right of the right one, by 0.40 m at frame 16. "
      "The person's own left is [1.0, 0, 0.0] there. Exchange the two places, unless the arms are meant to cross.", "hands_exchanged", .4, "m"),
    S("leftHand is 0.20 m out of reach at frame 5 (frames 2 to 8). Move the pelvis or the target.", "out_of_reach_note", .2, "m", part="left-hand"),
    S("leftHand is 0.20 m out of reach at frame 5 (frames 2 to 8). Move the pelvis by [0.0, 0.0, 0.26] with a step for the feet, or the target.", "out_of_reach_note", .2, "m", part="left-hand"),
    S("leftHand is 0.20 m out of reach at frame 5 (frames 2 to 8). Move the pelvis by [0.0, 0.0, 0.54] with a step for the feet and the target 0.50 m lower: it takes both.", "out_of_reach_note", .2, "m", part="left-hand"),
    S("leftHand is 0.20 m out of reach at frame 5 (frames 2 to 8). Move the target 0.30 m lower.", "out_of_reach_note", .2, "m", part="left-hand"),
    S("leftHand is 0.20 m out of reach at frame 5 (frames 2 to 8). Move the target nearer. Its place goes along with the body.", "out_of_reach_note", .2, "m", part="left-hand"),
    S("leftHand is 0.20 m out of reach at frame 5 (frames 2 to 8). Lean towards it, the hips and feet can stay: write pelvis.pitchDegrees 12, spine.leanDegrees 20 in the poses at 4, 5 and 7. "
      "Or move the pelvis or the target.", "out_of_reach_note", .2, "m", part="left-hand"),
    S("leftHand is 0.20 m out of reach at frame 5 (frames 2 to 8). Lean towards it, the hips and feet can stay: write spine.leanDegrees 20 in the pose at 5. Or move the pelvis or the target. "
      "Or leave pelvis, spine and feet out and write way auto: then the engine finds the body.", "out_of_reach_note", .2, "m", part="left-hand"),
    S("leftHand is 0.20 m out of reach at frame 5 (frames 2 to 8). Move the pelvis or the target. Or leave pelvis, spine and feet out and write way auto: then the engine finds the body.",
      "out_of_reach_note", .2, "m", part="left-hand"),
    S("rightHand is 0.02 m out of reach at frame 132 (frames 99 to 132). Lean towards it, the hips and feet can stay: write pelvis.pitchDegrees 5 in the pose at 126. "
      "Or move the pelvis by [0.01, 0.0, 0.05] in the poses at 108, 126, or the target. Or let go: its contact window 90 to 133 holds it there. End the window before it moves.",
      "out_of_reach_note", .02, "m", part="right-hand"),
    S("The pelvis moved 0.062 m in frames 13 to 47. The left hand miss fell from 0.052 to 0.002 m.",
      "pelvis_followed", .062, "m", part="left-hand", before=.052, after=.002),
    S("The pelvis stayed on its track because the feet could slide. Try a step or another clip.", "pelvis_held"),
    S("rightFoot is 0.20 m out of reach at frame 5 (frames 2 to 8). The poses 2 to 8 list right-foot in support at the same place, which holds it there. Leave it out of the pose where it lifts, or move the pelvis.",
      "out_of_reach_note", .2, "m", part="right-foot"),
    S("leftHand is too close to the shoulder by 0.06 m: the elbow cannot fold further, so it stops 0.21 m from it at frame 5 (frames 2 to 8). It holds 'cup' and stays at its last place while the body goes on. "
      "Give it a position with space chest or pelvis there, so that it comes along.", "too_close_to_fold", .06, "m", part="left-hand"),
    S("leftHand at frame 12 misses its position by 0.08 m. Its contact window holds it somewhere else.", "position_missed", .08, "m", part="left-hand"),
    S("rightFoot at frame 12 misses its position by 0.08 m.", "position_missed", .08, "m", part="right-foot"),
    S("The leftHand wrist is at wristDegrees 40 at frame 12, not at -10. What the hand holds or a fast move keeps it. Ask for less, or let go first.", "wrist_off", 40, "degrees", part="left-wrist", asked=-10.),
    S("The leftHand palm faces 50 degrees away from the asked direction at frame 12 (and at 20 (44)), it faces [0.0, 1.0, 0.0]. Its place comes first, and a forearm turns about 85 degrees. Take what it faces, another "
      "swivelDegrees, or turn the body.", "palm_off", 50, "degrees", part="left-hand"),
    S("The rightHand palm faces 75.2 degrees away from the asked direction at frame 10 during contact. Adjust swivelDegrees or turn the body.",
      "palm_off", 75.2, "degrees", part="right-hand"),
    S("What the rightHand holds points 30 degrees off at frame 12, and its tip is 0.31 m from where that direction puts it. If the tip has to hit something there, move or turn the hand until tipMissMetres is small.",
      "held_tip_off", 30, "degrees", part="right-hand"),
    S("What the rightHand holds misses the asked direction by 30 degrees at frame 12, it points to [0.0, 1.0, 0.0]. It lies as it stood when the hand took it at frame 12. Turn it there with its keys, let the hold snap, or "
      "take it with space 'sword' and thumb = its points.", "direction_missed", 30, "degrees", part="right-hand"),
    S("The thumb side of the leftHand misses the asked direction by 30 degrees at frame 12, it points to [0.0, 1.0, 0.0]. That is the nearest that elbow, forearm and wrist come to it at this place. Move the hand away from "
      "the shoulder or to the side that it points to, or turn the body.", "direction_missed", 30, "degrees", part="left-hand"),
    S("left-hand drifts 0.031 m at frame 12 while it should stay on table.", "contact_drift", .031, "m", part="left-hand", object="table"),
    S("left-foot drifts 0.031 m at frame 12 while it should stay on world.", "contact_drift", .031, "m", part="left-foot"),
    S("The left foot steps between frames 10 and 60, so it cannot stay in its contact 0 to 90. End the left-foot contact by frame 14 and start a new one at frame 60.", "contact_cannot_stay", part="left-foot"),
    S("The right foot steps between frames 10 and 60, so it cannot stay in its contact 30 to 90. Start the right-foot contact at frame 60, where it has arrived.", "contact_cannot_stay", part="right-foot"),
    S("The right foot steps between frames 10 and 60, so it cannot stay in its contact 30 to 50. Leave the contact out, or let the steps end before it.", "contact_cannot_stay", part="right-foot"),
    S("The left foot is in support up to frame 30, but its place there is 0.12 m away from where it stands, so it slides or hops. To keep it, write position [0.100, 0.080, 0.200] there: a foot turns over its ball, so a raised "
      "heel or a new yawDegrees moves the place under the ankle. If it should step, leave it out of support while it moves.", "foot_slips", .12, "m", part="left-foot"),
    S("On the left foot, the heel comes up by 29 degrees at frame 25 (frames 5 to 45) to ease the ankle. Set pitchDegrees to 0 to keep the foot flat.", "heel_raised", 29., "degrees", part="left-foot"),
    S("On the left foot, the heel comes up by 29 degrees at frame 25 (frames 5 to 45) to ease the ankle. Leave it up: with the foot flat the ankle would bend by 74 degrees, people reach about 45. If it has to be flat, move the pelvis back by 0.23 m there and lean the trunk forward to balance it.", "heel_raised", 29., "degrees", part="left-foot"),
    S("The left foot turns on its ball, so at frame 30 it stands 0.09 m from the place that the pose writes, at [0.1, 0.08, 0.2]. Write that place in the poses from there on, give pivot heel, or let the foot step.",
      "foot_pivot_off", .09, "m", part="left-foot"),
    S("The left foot travels 1.40 m in one step between frames 30 and 40. Add poses with shorter steps.", "long_step", 1.4, "m", part="left-foot"),
    S("The left knee turns back by 25 degrees between frames 30 and 40, because the leftFoot key at frame 40 has no swivelDegrees, which means 0. Repeat 25 to keep the knee.", "knee_turns_back", 25, "degrees", part="left-knee"),
    S("The left foot stays planted while the pelvis faces 77 degrees away from it at frame 40. Add a leftFoot key with a new place and yawDegrees.", "leg_twisted", 77, "degrees", part="left-foot"),
    S("The head stops 20 degrees short of lookAt at frame 40. The point lies 100 degrees to the left of the chest, the neck reaches 80. Turn the pelvis or spine 20 degrees towards it, or choose a point nearer to where the chest "
      "faces.", "head_short_of_look", 20, "degrees", part="head"),
    S("'sword' swings 250 degrees round between frames 30 and 40, though it points only 60 degrees further there. If that is not meant, the hand took the long way: add a pose between them with thumb on the short way, or turn "
      "palm or swivelDegrees.", "long_way_round", 250, "degrees", object="sword", needed=60.),
    # Pelvis and floor
    S("The pelvis position at frame 40 is 0.10 m off, because gravity decides the path inside a flight: it is at [0.0, 1.0, 0.0]. Leave it out there, or move the take-off, the landing or their frames.", "pelvis_off_in_flight", .1, "m"),
    S("The pelvis slides 0.15 m on its support between frames 30 and 40. Repeat the position if the person should sit still.", "pelvis_slides", .15, "m"),
    S("The pelvis was lowered 0.12 m at frame 30, because the body moves on while the left foot still stands at frame 20. Let it step earlier, shorten the step or lower the pelvis key.", "pelvis_lowered", .12, "m"),
    S("The pelvis was lowered 0.12 m at frame 30, because the body moves on while the left foot still stands at frame 20. Its contact window 0 to 30 holds it there. End the window before it moves, or lower the pelvis key.",
      "pelvis_lowered", .12, "m"),
    S("The pelvis sinks 0.12 m at frame 30, because the planned steps reach far there. An ordinary walk takes 0.02 to 0.05 m. Place the feet nearer to the body, or give the way more frames.", "pelvis_sinks", .12, "m"),
    S("The pelvis moves at 5.2 m/s at frame 30. A fast walk reaches 2. Use more frames, or mark the flights of a run, jump or fall in ballistic.", "pelvis_too_fast", 5.2, "m/s"),
    S("The pelvis moves at 14.0 m/s at frame 30. No person is that fast. Use more frames.", "pelvis_too_fast", 14, "m/s"),
    S("pitchDegrees goes from 190 back to -20 through upright between frames 30 and 40, as written. Write 340 to carry on over the head.", "turn_goes_back"),
    S("rollDegrees goes from 190 back to -20 through upright between frames 30 and 40, as written. Write 340 to carry on the same way round.", "turn_goes_back"),
    S("The toes are 0.020 m below the floor at frame 30, because a raised heel turns over the ball. Raise that foot position by 0.020 m, or list the foot in support with its flat place in the poses around it and change only "
      "pitchDegrees.", "toes_below_floor", .02, "m"),
    S("A foot is 0.02 m below the floor at frame 30. Raise its position or set groundMetres.", "foot_below_floor", .02, "m"),
    S("The left hand is 0.02 m below the floor at frame 5 (frames 4 to 8). Raise the hand, or bend it back with negative wristDegrees so that the palm lies flat.", "below_floor", .02, "m", part="left-hand"),
    S("The torso is 0.06 m below the floor at frame 5 (frames 4 to 8). Raise the pelvis, or bend the body so that this part lies on the floor.", "below_floor", .06, "m", part="torso"),
    S("The body slides 0.30 m over the floor between frames 1 and 9, fastest at frame 4. A body that rolls turns over the spot that touches. Let the pelvis travel as far as the turn carries it, unless it is meant to slide.",
      "slides_on_floor", .3, "m"),
    # Bodies, limbs and things
    S("right-foot goes right through 'door' at frame 4 (frames 3 to 9): it is 0.20 m past the side where it went in. The way back is 0.20 left. Move its target to this side, or add a pose that goes around.", "thing_through", .2, "m",
      part="right-foot", object="door"),
    S("left-hand is 0.05 m inside 'table' at frame 4 (frames 3 to 9). The shortest way out is 0.05 up. Raise or move its target, or add a pose that goes around.", "thing_inside", .05, "m", part="left-hand", object="table"),
    S("left-hand is 0.05 m inside 'driver's seat' at frame 4 (frames 3 to 9). The shortest way out is 0.05 up. Raise or move its target, or add a pose that goes around.", "thing_inside", .05, "m", part="left-hand", object="driver's seat"),
    S("'box' takes the short way from frame 58 to 102: the body turns by 180 degrees, and between two of its keys it goes straight, 0.21 m into the torso at frame 80. It needs a key in between, in front of the body. "
      'Add {"frame": 80, "position": [0.4, 1.08, -0.08], "degrees": 90} to its keys. The take fails for it.', "load_cuts_corner", 180, "degrees", object="box"),
    S("'box' takes the short way from frame 58 to 102: the body turns by 180 degrees, and between two of its keys it goes straight, right past the hips at frame 80. It needs keys in between, in front of the body. "
      'Add {"frame": 70, "position": [0.4, 1.08, -0.08], "degrees": 60} and {"frame": 90, "position": [0.4, 1.08, -0.3], "degrees": 120} to its keys.', "load_cuts_corner", 180, "degrees", object="box"),
    S("'box' takes the short way from frame 30 to 70: the body turns by 240 degrees, and between two of its keys it goes straight, right past the hips at frame 50. It needs a key in between, in front of the body. "
      'Add {"frame": 50, "position": [0.4, 1.0, -0.2], "degrees": 120} to its keys. Write degrees 240 instead of -120 at frame 70, or it spins back.', "load_cuts_corner", 240, "degrees", object="box"),
    S("'box' takes the short way from frame 30 to 70: the body turns by 240 degrees, and between two of its keys it goes straight, right past the hips at frame 50. It needs a key in between, in front of the body. "
      'Add {"frame": 50, "position": [0.4, 1.0, -0.2], "degrees": 120} to its keys. Write degrees 240 instead of -120 at frame 70, and 360 more in every later key, or it spins back.', "load_cuts_corner", 240, "degrees", object="box"),
    S("The left hand stays 0.05 m over the thigh in frames 40 to 99 while the person sits, with nothing under it. Lower it by that much: at frame 72 the palm would be at [0.12, 0.60, 0.31]. Or layers.lapFit \"left\" lays it down.",
      "hand_in_air", .05, "m", part="left-hand"),
    S("The request says 'drinks', but 'cup' comes no nearer than 0.14 m to the lips. The nearest is frame 62, where the lips are at [0.00, 1.47, 0.18]. Add [0.02, 0.11, -0.06] to rightHand.position, which is written in chest space, at frame 60.", "cup_not_at_lips", .14, "m", object="cup"),
    S("The request says '喝', but 'cup' comes no nearer than 0.14 m to the lips. The nearest is frame 62, where the lips are at [0.00, 1.47, 0.18]. Add [0.02, 0.11, -0.06] to the position of cup in its keys there.", "cup_not_at_lips", .14, "m", object="cup"),
    S("The request says 'drinks', but 'cup' comes no nearer than 0.14 m to the lips. The nearest is frame 62, where the lips are at [0.00, 1.47, 0.18]. Move the right hand by [0.02, 0.11, -0.06] there.", "cup_not_at_lips", .14, "m", object="cup"),
    S("The request says 'sips', but no hand comes nearer than 0.31 m to the lips. The nearest is frame 62, where the lips are at [0.00, 1.47, 0.18]. Bring the right hand there, or give it a cup to drink from.", "cup_not_at_lips", .31, "m"),
    S("'crate' on 'box' is 0.14 m inside 'table-a' at frame 64 (frames 60 to 71), on the way of its own keys. Have box at a height of 1.11 or more, the second number of position, from frame 60 to 71: add a key at 60 and one at 71. "
      "The take fails for it.", "load_inside", .14, "m", object="box"),
    S("'vessel' on 'pot' is 0.04 m inside 'upper' at frame 41 (frames 40 to 45), while the right hand carries it. Pull the whole of pot past the edge of upper before changing height. Add a low or high hand key near frame 41. "
      "The take fails for it.", "load_inside", .04, "m", object="pot"),
    S("torso is 0.05 m inside 'seat' (frames 3 to 9), and no pose says that it carries the body. If the person sits or lies on it, write \"support\": [\"pelvis@seat\"] in those poses and keep the height: a seat may give way. Do not "
      "raise the body or bend the back for it.", "thing_inside", .05, "m", part="torso", object="seat"),
    S("torso is 0.05 m inside 'seat' (frames 3 to 9), and no pose says that it carries the body. If the person sits or lies on it, write \"support\": [\"pelvis@seat\"] in those poses. Set soft only for a surface that compresses.",
      "thing_inside", .05, "m", part="torso", object="seat"),
    S("The left thigh is 0.04 m inside the right shin at frame 12 (frames 10 to 14), measured on the skin. Place the feet farther apart, let the moving foot go around the other leg with one more pose, or turn a knee out with "
      "swivelDegrees. In a turn the foot on that side opens first and the other goes around its toes. move=turn places both. The take fails for it.", "legs_through", .04, "m", part="left-thigh", other="right-shin"),
    S("The left thigh is 0.04 m inside the right shin (frames 10 to 14, most at 12). Place the feet farther apart, let the moving foot go around the other leg with one more pose, or turn a knee out with swivelDegrees.", "legs_through",
      .04, "m", part="left-thigh", other="right-shin"),
    S("The right forearm is 0.03 m inside the belly at frame 12 (frames 10 to 14). Place the hand further out, or give its place in pelvis or chest space, which keeps it on the skin.", "hand_in_torso", .03, "m", part="right-forearm",
      other="belly"),
    S("The left upper arm is 0.05 m inside the right forearm at frame 12 (frames 10 to 14). Move one of them, turn its elbow or knee with swivelDegrees, or add a pose that goes around.", "limbs_through", .05, "m",
      part="left-upper-arm", other="right-forearm"),
    S("The left forearm is 0.09 m inside the torso at frame 12 (frames 10 to 14). Move one of them, turn its elbow or knee with swivelDegrees, or add a pose that goes around. The take fails for it.", "limbs_through", .09, "m",
      part="left-forearm", other="torso"),
    S("'stick' in the right hand goes 0.10 m deep through the head at frame 5 (frames 4 to 8). Point it past the body with thumb, hold the hand further out, or add a pose that leads it around.", "held_through_body", .1, "m", part="head",
      object="stick", hand="right-hand"),
    S("'stick' in the right hand goes 0.10 m deep through the left leg at frame 5 (frames 4 to 8). Point it past the body with thumb, hold the hand further out, or add a pose that leads it around.", "held_through_body", .1, "m",
      part="left-leg", object="stick", hand="right-hand"),
    S("LeftForeArm turns 95 degrees from frame 12 to 13. Look at it. Give the move more frames or a pose between.", "joint_snaps", 95, "degrees", part="left-forearm"),
    S("Hips turns 95 degrees from frame 12 to 13. Look at it. Give the move more frames or a pose between.", "joint_snaps", 95, "degrees", part="pelvis"),
    S("The left foot is turned 50 degrees about its shin, an ankle has about 30 (frames 3 to 9, most at 5). Turn the knee the same way with leftFoot.swivelDegrees, turn the pelvis, or bring yawDegrees of the foot closer to where the "
      "knee points.", "ankle_wrung", 50, "degrees", part="left-foot"),
    S("The left foot is turned 74 degrees about its shin (frames 111 to 116, 3.70 to 3.87 s, most at 113). Try leftFoot.yawDegrees 130 at frame 113 with position [0.1, 0.0, 2.45].", "ankle_wrung", 74, "degrees", part="left-foot"),
    S("The left foot is turned 74 degrees about its shin in the clip already (frames 111 to 116, 3.70 to 3.87 s, most at 113). Try leftFoot.yawDegrees 130 at frame 113.", "ankle_wrung_in_clip", 74, "degrees", part="left-foot"),
    S("leftFoot is 0.03 m out of reach at frame 30 (frames 28 to 36, 0.93 to 1.20 s). On a clip the pelvis follows its track. At frame 30 try leftFoot.pitchDegrees 10 with position [0.1, 0.0, 0.5], or "
      "pelvis.position [0.0, 0.91, 0.58], or endFrame 28 for its contact 10 to 37. See write for all frames.", "out_of_reach_note", .03, "m", part="left-foot"),
    S("rightHand is 0.12 m out of reach at frame 45 (frames 45 to 45, 1.50 s). On a clip the pelvis follows its track. At frame 45 try rightHand.position [-0.2, 0.1, 0.55] in space chest.",
      "out_of_reach_note", .12, "m", part="right-hand"),
    S("leftHand is too close to the shoulder by 0.13 m: the elbow cannot fold further, at frame 45 (frames 45 to 45, 1.50 s). On a clip the pelvis follows its track. At frame 45 try leftHand.position [0.37, 1.13, 0.27], or "
      "pelvis.position [-0.14, 0.84, -0.05].", "too_close_to_fold", .13, "m", part="left-hand"),
    S("left-foot drifts 0.011 m at frame 100 while it should stay on world. On a clip the pelvis follows its track. At frame 100 try pelvis.position [0.0, 1.0, 2.27].", "contact_drift", .011, "m",
      part="left-foot"),
    S("left-foot drifts 0.011 m at frame 100 while it should stay on table. On a clip the pelvis follows its track. At frame 100 try pelvis.position [0.0, 1.0, 2.27].", "contact_drift", .011, "m",
      part="left-foot", object="table"),
    S("The left hand is turned 50 degrees about its forearm in the wrist, which has almost no such turn (frames 3 to 9, most at 5). Let the forearm turn, up to 85 degrees, and the upper arm for the rest. Bones that a tool solves do so "
      "by themselves.", "wrist_wrung", 50, "degrees", part="left-hand"),
    S("The right hand is turned 110 degrees about its forearm, a forearm reaches about 85 (frames 3 to 9, most at 5). Turn the palm less far, or move the right elbow with swivelDegrees so that the whole arm helps.", "wrist_wrung", 110,
      "degrees", part="right-hand"),
    S("anna and ben stand in each other from frame 3 to 9: anna's torso is in ben's head at frame 5. Move anna at least 0.20 m towards front, or ben the other way, with place or the pelvis.", "people_in_each_other", person="anna",
      partner="ben"),
    S("anna's left hand goes through ben's head between the frames 3 and 9, too fast to be seen in either of them. Move anna at least 0.20 m towards front, or ben the other way, with place or the pelvis, let it pass beside, or write "
      "a touch as strike if it should hit.", "people_pass_through", part="left-hand", person="anna", other="head", partner="ben"),
    S("anna's left hand is 0.05 m inside ben's head at frame 5 (frames 3 to 9). Move anna at least 0.20 m towards front, or ben the other way, with place or the pelvis, bend that limb around the other body, or write a touch if they "
      "should meet there.", "people_overlap", .05, "m", part="left-hand", person="anna", other="head", partner="ben"),
    S("anna's left leg is 0.05 m inside ben's right leg at frame 5 (frames 3 to 9). Set the feet of anna and ben farther apart or beside each other by about 0.06 m, or write a touch if they should meet there.", "people_overlap", .05,
      "m", part="left-leg", person="anna", other="right-leg", partner="ben"),
    S("'sword' of anna goes 0.10 m deep through ben's left leg at frame 5 (frames 4 to 8). Move ben out of its way or turn the hand of anna with thumb.", "held_through_partner", .1, "m", part="left-leg", object="sword", person="anna",
      partner="ben"),
    # Holding and letting go
    S("snap pulls 'cup' 0.30 m into the leftHand within frame 30. Start the hold where the clip starts, or leave snap out and put the hand on the thing: {\"position\": [0,0,0], \"space\": \"cup\"}.", "snap_pulls", .3, "m",
      part="left-hand", object="cup"),
    S("The leftHand takes 'cup' at frame 30 from 0.12 m away, and it floats beside the palm from then on. Put the hand on it in that pose: {\"position\": [0,0,0], \"space\": \"cup\"}, or let the hold start when the hand is there. A big "
      "thing that is held at its side is fine: give it a box in obstacles.", "taken_from_afar", .12, "m", part="left-hand", object="cup"),
    S("The leftHand takes 'cup' at frame 30 (and at 50), but neither palm nor fingers touch it: it floats 0.12 m from them while it is held. Put the hand on it in that pose: {\"position\": [0,0,0], \"space\": \"cup\"}, with fingers "
      "\"grip\", and move the later places of this hand by as much. Or let the hold start when the hand is there. The take fails for it.", "taken_from_afar", .12, "m", part="left-hand", object="cup"),
    S("'sword' lies 40 degrees askew in the rightHand from frame 30 on. In the pose that takes it give the hand space 'sword' and thumb = its points, or the opposite for a reversed grip.", "askew_in_hand", 40, "degrees",
      part="right-hand", object="sword"),
    S("\"driver's cup\" lies 40 degrees askew in the rightHand from frame 30 on. In the pose that takes it give the hand space \"driver's cup\" and thumb = its points, or the opposite for a reversed grip.", "askew_in_hand", 40, "degrees",
      part="right-hand", object="driver's cup"),
    S("'sword' lies the other way round in the rightHand from frame 30 on: its tip leaves the fist at the little finger, so thumb points its other end. That is right for a reversed grip. If it is not meant, turn 'sword' around where it "
      "is taken, or take it with space 'sword' and thumb = its points.", "other_way_round", part="right-hand", object="sword"),
    S("At frame 21 'drawer' has moved 0.0331 m without the right hand. The hand is 0.168 m away. Reach the handle before it starts moving, or delay the opening keys.", "moves_without_hand", .0331, "m",
      part="right-hand", object="drawer", away=.168),
    S("No hand is assigned to 'door'. At frame 12 the nearest palm (left-hand) is 0.640 m from the part. Add a hand contact or set mechanism.powered if it moves on its own.", "no_hand_assigned", .64, "m",
      part="left-hand", object="door"),
    S('No steps from frame 0 to 90, although the body travels 2.0 m: the feet stay where they stand. Write "move":"walk" in the pose at frame 0, and the steps are made for it.', "steps_missing", 2., "m"),
    S("People usually take 4.0 seconds to walk from rest to rest between frames 0 and 80.", "walk_hurried", 4., "s"),
    S("The left hand was taken for idle at frame 40 and hangs 0.22 m from its place. Write fingers or a contact for it. The take fails for it.", "hand_taken_for_idle", .22, "m", part="left-hand"),
    S('The left elbow stands above the shoulder at frame 30. If the placement is optional, use "leftHand":{"relax":true} to let the arm hang.', "elbow_above_shoulder", part="left-elbow"),
    S("'drawer' waits from frame 10 to frame 18 for the right hand.", "part_waits", part="right-hand", object="drawer"),
    S("'ball' jumps when it is let go: its hold ends at frame 30 and its next key is at frame 31, 0.40 m away. Give that key a later frame, or a position nearer to where the leftHand lets it go, [0.0, 1.0, 0.0].", "jumps_when_let_go", .4,
      "m", object="ball"),
    S("'cup' is let go at frame 30 while the leftHand still moves 0.6 m/s, so it stays in the air at [0.0, 1.0, 0.0]. Keep the hand there for a pose with ease hold, end the hold in it, and move the hand away after that. If it is thrown, "
      "this is right: the game flies it on from here.", "let_go_moving", .6, "m/s", part="left-hand", object="cup"),
    S("'cup' is put down at frame 30 0.08 m beside where it was taken, tilted by 20 degrees. To bring it back, give the leftHand position [0.0, 1.0, 0.0] in space world in the pose at frame 30.", "put_down_beside", .08, "m", object="cup",
      tilted=20.),
    S("'sword' is put down at frame 30 0.08 m beside where it was taken, tilted by 20 degrees. To bring it back, give the leftHand position [0.0, 1.0, 0.0] and thumb [0.0, 1.0, 0.0] in space world in the pose at frame 30.",
      "put_down_beside", .08, "m", object="sword", tilted=20.),
    S("'ball' ends 0.30 m below the floor. Give its flight a `to` above it, or leave endFrame and to out: then it falls, bounces and lies on the floor. The take fails for it.", "thing_ends_below_floor", .3, "m", object="ball"),
    S("'ball' leaves the leftHand at frame 30 with 3.1 m/s, but that hand has 0.2. It looks as if the thing flew off by itself. Put the hand on the line of the flight: about [0.0, 1.0, 0.0] 4 frames before, and [0.0, 1.0, 0.0] 3 frames "
      "after it, or give the flight more frames.", "thing_flies_off", 3.1, "m/s", part="left-hand", object="ball"),
    S("'ball' leaves the leftHand at frame 30 with 3.1 m/s, but that hand has 2.2 and goes 50 degrees beside that way. It looks as if the thing flew off by itself. Put the hand on the line of the flight: about [0.0, 1.0, 0.0] 4 frames "
      "before, and [0.0, 1.0, 0.0] 3 frames after it, or give the flight more frames.", "thing_flies_off", 3.1, "m/s", part="left-hand", object="ball"),
    S("'cup' floats 0.30 m from anna's left hand when its hold begins at frame 5. The palm is at [0.000, 1.000, 0.000]. Move the thing by [0.000, 0.300, 0.000] there, its boxes too, or put the hand on it in that pose: space 'cup'.",
      "thing_floats", .3, "m", part="left-hand", object="cup", person="anna"),
    S("'trunk' floats 0.10 m from anna's left hand when its hold begins at frame 5. The palm is at [0.000, 1.000, 0.000]. Move that hand by [0.000, 0.000, 0.130] in the scene there and in the later poses, or draw the handle that it holds as a box of 'trunk'.",
      "thing_floats", .1, "m", part="left-hand", object="trunk", person="anna"),
    S("The base already holds 'cup', 'plate'. Written here again it is placed anew and may lie differently in the hand. Leave objects out to keep it as it is.", "base_things_again"),
    S("The base also has 'cup', which this job leaves out because it has objects of its own. Add it here, or leave objects out.", "base_things_left_out"),
    # Doors, drawers and other parts that move
    S("'door' moves by itself from frame 30: no hand is on it. Start the contact earlier or the movement later. A drive does that by itself.", "moves_alone", object="door"),
    S("'door' moves by itself from frame 30, before a hand is on it at frame 34. Start the contact earlier or the movement later. A drive does that by itself.", "moves_alone", object="door"),
    S("'door' gets faster at frame 30 (10 to 40 degrees per second) while nobody is on it. Keep the hand on it until it has its speed, or use drive.", "moves_alone", object="door"),
    S("'drawer' stops dead at frame 30, 0 m open, and nothing is there to stop it. Let it run out, name a stop in mechanism, or keep the hand on it.", "stops_dead", object="drawer"),
    S("'door' drags the left hand along with 3.2 m/s in frames 30 to 39. Give it more frames, or let go earlier.", "hand_flies", 3.2, "m/s", part="left-hand", object="door"),
    S("'door' takes 240 N of the left hand at frame 30. Somebody who sits gives about 100. Give that movement 1.7 times the frames.", "too_heavy", 240, "N", part="left-hand", object="door"),
    S("'door' takes 240 N of the hand at frame 30. Somebody who stands and leans into it gives about 200. Give that movement 1.2 times the frames.", "too_heavy", 240, "N", object="door"),
    S("'door' ends 3.0 degrees open and is not shut. Close it to 0.", "part_not_shut", 3, "degrees", object="door"),
    S("'drawer' ends 0.1 m open and is not shut. Close it to 0.", "part_not_shut", .1, "m", object="drawer"),
    S("'door' comes to its latch at frame 30 with only 0.2 m/s at the edge, and would not click shut. The last part of closing is the fastest.", "part_does_not_latch", .2, "m/s", object="door"),
    # Blows, accents and rhythm
    S("The blow at frame 30 lands with 2.0 m/s, and right-hand was fastest at frame 24 with 7.1. It has spent itself before it meets the target. Give the pose before it a place farther back, on one line with the target, or take out a "
      "pose between that and frame 30.", "blow_spent", 2, "m/s", part="right-hand"),
    S("The blow at frame 30 lands with 2.0 m/s, and chest was fastest at frame 24 with 7.1. It has spent itself before it meets the target. Give the pose before it a place farther back, on one line with the target, or take out a pose "
      "between that and frame 30.", "blow_spent", 2, "m/s", object="chest"),
    S("The blow at frame 30 should go through, but sword has only 1.0 m/s after it, because the next pose is near or asks for another direction. Let the next pose lie farther on in the direction of the blow, or write stop.",
      "blow_stops_short", 1, "m/s", object="sword"),
    S("The blow at frame 30 lands with 2.0 m/s, which is a touch. A punch has 6 to 9, a kick 10 or more, the tip of a blade 20 or more. Let it come from farther back or in fewer frames than 12.", "blow_is_a_touch", 2, "m/s"),
    S("The tip of 'sword' loses its speed at frame 30 in the middle of its swing: 9.0 m/s at frame 27, 2.0 there, 9.0 at frame 33. The pose at frame 30 has ease hold, which starts from rest. Write smooth there, so that the swing goes "
      "through.", "swing_loses_speed", object="sword"),
    S("The tip of 'sword' loses its speed at frame 30 in the middle of its swing: 9.0 m/s at frame 27, 2.0 there, 9.0 at frame 33. The pose at frame 24 has ease decelerate, which comes to rest at frame 30. Write smooth there, so that "
      "the swing goes through.", "swing_loses_speed", object="sword"),
    S("2 of 5 accents do not stop on their frame. At frame 30 the left hand goes on for 9 frames. Keep the pose with holdFrames 4 to 8, or let the next pose come later.", "accents_run_on", 2, total=5.),
    S("The accent at frame 30 moves nothing faster than 0.4 m/s, so nobody sees a hit. Put a pose that goes the other way 6 to 10 frames before it.", "accent_weak", .4, "m/s"),
    S("The accent at frame 30 is 4 frames after the word now. Write word instead of frame in that pose.", "accent_off_beat", 4, "frames", way="after"),
    S("The rhythm may be too even: 8 beats, one every 15 frames, spread .10. The body is slowest at frames 3, 18. Lively acting has .45 or more. Bring some of these closer together, so that a decisive move is quick, and others farther "
      "apart, so that a move settles slowly. Do not add full stops for it. Ignore this for walking, waving, hammering and other moves that repeat.", "rhythm_even"),
    # Steps
    S("No steps from frame 10 to 60, although the body travels 2.1 m. move says how the body leaves a pose. Put move=walk on frame 10, where the way starts, and frame 60 keeps its own.", "steps_missing", 2.1, "m"),
    S("No steps from frame 10 to 60, although the body travels 2.1 m. move says how the body leaves a pose. Put move=walk on frame 10, where the way starts.", "steps_missing", 2.1, "m"),
    S("No steps between frames 10 and 60: every pose of a walk or turn needs pelvis.position.", "steps_need_pelvis"),
    S("No steps between frames 10 and 60: a flight lies inside.", "steps_flight_inside"),
    S("No steps between frames 10 and 60: the pelvis neither travels nor turns there. Give it the place where the steps lead.", "steps_no_way"),
    S("7 steps do not fit between frames 10 and 60 (4.0 m, 90 degrees). Give it about 90 frames.", "steps_do_not_fit", 7, "steps", needed=90.),
    S("5 steps between frames 10 and 60, not 3: the way is too long for so few. Shorten it, or take the number that it has.", "step_count_differs", 5, "steps", asked=3.),
    S("2 steps between frames 10 and 60, not 1: after one step a foot still stands behind, and the last pose needs both. Let it stand on one foot there, or take the number that it has.", "step_count_differs", 2, "steps", asked=1.),
    S("5 steps between frames 10 and 60, not 9: there is no room for more. Give it more frames, or take the number that it has.", "step_count_differs", 5, "steps", asked=9.),
    S("6 running steps between frames 10 and 60, not 9. Give it more way and frames, or take the number that it has.", "step_count_differs", 6, "steps", asked=9.),
    S("steps counts the whole way between frames 10 and 60, so it belongs on the pose at frame 10. To count a part on its own, let the body stand for a moment between.", "steps_count_misplaced"),
    S("The running steps between frames 10 and 60 do not come down on the left foot at frame 30 as asked. A step has 10 frames here: move that pose by some frames, or name the other foot.", "step_on_other_foot", part="left-foot"),
    S("The steps between frames 10 and 60 pass frame 30 on the right foot, not on the left one as asked. Place that foot there, or move the pose by about half a step.", "step_on_other_foot", part="left-foot"),
    S("One knee passes through the other between frames 0 and 40, because the body turns by 90 degrees while it walks and has no time to turn on the spot. Give both about 60 frames.", "legs_cross_in_steps"),
    S("One leg passes through the other between frames 0 and 40, because the body turns while it travels another way. Turn on the spot first with move=turn, then walk where it faces.", "legs_cross_in_steps"),
    S("The run between frames 10 and 14 is too short for a step: it is under way at both ends and has 4 frames. No steps were placed there. Give it 8 frames or more, or write the feet of these poses.", "run_too_short", 4, "frames"),
    S("The run between frames 10 and 60 reaches 11.0 m/s. Fast people sprint 7 to 9. Give it about 80 frames.", "run_too_fast", 11, "m/s"),
    S("The run between frames 10 and 60 has only 1.4 m/s, the pace of a walk. A jog has 2.2 to 3, a run 3.5 to 5. Use fewer frames or a longer way, or write move=walk.", "run_too_slow", 1.4, "m/s"),
    S("The run between frames 10 and 60 speeds up or slows down by 9 m/s in a second. Legs give 3 to 5. Give the start or the stop more frames, or say that it is under way: one foot in support there, or flow.", "run_push_hard", 9, "m/s2"),
    # How it moves
    S("The left foot shoots 0.90 m between frames 3 and 9: 6.0 m/s at its fastest while the hips move at 1.0. Give the swing 10 or more frames with the foot half way in the middle one, and let the hips travel during it. Or set move=walk on "
      "the pose before: it places the steps. Keep it if it is a kick, a run or a slide that is meant.", "foot_shoots", .9, "m", part="left-foot"),
    S("The body walks sideways for 1.5 m between frames 3 and 90: it faces left but goes towards front. People turn first and then walk where they face. Set pelvis.yawDegrees to the way it goes, or take it "
      "backwards. Keep it only for a guard stance or a side step that is meant.", "walks_sideways", 1.5, "m"),
    S("Both arms hang still while the person takes 6 steps between frames 3 and 90. Let each arm swing with the opposite leg: move=walk on the pose before does it and places the steps, "
      "also for two or three of them, unless the poses give the hands a place. Ignore this if both hands carry something.", "arms_hang_still", steps=6.),
    S("The person never stands up: while on their feet even the straighter knee is bent by 44 degrees most of the time, people have 5 to 20. Raise the pelvis to about 0.95 m in upright poses. Keep it "
      "only for sneaking, a fighting stance or a heavy load.", "never_stands_up", 44, "degrees"),
    S("The walk in frames 3 to 90 is done on bent knees (41 degrees in the straighter one, people have 5 to 20), because the pelvis is low. Write 0.95 m above the floor for the pelvis at both ends of the walk: "
      "the engine lowers it in each step by itself. Keep it only for sneaking or a heavy load.", "walk_crouched", 41, "degrees"),
    S("4 footsteps in frames 3 to 90 were placed by hand over 2.0 m. move=walk on the pose at the start of the walk places them, rolls the feet and swings the free arms: keep that pose and the one where the walk ends, and drop the poses and "
      "feet between them unless the path bends or a hand does something there. Keep your own feet where exact spots matter, as in a dance.", "steps_by_hand", 4, "steps"),
    S("The whole body comes to rest 3 times between moves, at frames 3 to 9, 30 to 40, 60 to 66. It reads as one command after the other. Start the next weight shift or look before the hand is done.", "stop_and_go", 3, "times"),
    S("The jump from frame 3 to 30 looks stiff: the body does not sink after the landing. Write: frame 36 with the pelvis 0.70 m above the floor, leaning forward. The recipe jump-vertical-land has all poses. Keep it only where stiffness is "
      "meant.", "jump_stiff"),
    S("The flight 30 to 60 rises 1.20 m. People reach about 0.3 to 0.5 m. Shorten the window.", "flight_high", 1.2, "m", limit=.5),
    S("The body turns 360 degrees in the flight 30 to 60 by its keys, and its turning force is 4 times as strong in one frame as in another. In the air it stays the same: fast in the tuck, slow when stretched. Write \"turn\": \"free\" in that "
      "window. Then only the attitude at the take-off and at the landing count, and the poses between say how the body folds.", "flight_turn_uneven", 4, "times", turned=360.),
    S("pelvis.pitchDegrees goes from 350 to 10 in the flight 30 to 60. That is read as 20 degrees the short way, like 350 to 10. For a flip write \"turn\": \"free\" in this ballistic window, or a pose half way with pitchDegrees 180.",
      "flight_turn_short_way"),
    S("The character teleports: its root moves 1.20 m in one frame, in frames 3 to 4. Review this jump before using the clip. Look at the source clips and at the joins there.", "teleport", 1.2, "m"),
    S("Root speed reaches 13.50 m/s in frames 3 to 4. Check travel and sourceFps.", "root_speed_high", 13.5, "m/s"),
    S("9601 frames exceed the analysis limit of 9600. Supply a shorter motion.", "analysis_frame_limit", 9601, "frames", limit=9600),
    # Joins, loops and clips
    S("At the join at frame 55 LeftForeArm turns 61 degrees in one frame, at frame 57. That shows as a jump. Use a longer blendFrames, or join where the two clips have a similar pose.", "join_turn", 61, "degrees", part="left-forearm"),
    S("At the join at frame 55 left_hip_yaw_skel turns 61 degrees in one frame, at frame 57. That shows as a jump. Use a longer blendFrames, or join where the two clips have a similar pose.", "join_turn", 61, "degrees", part="left-hip"),
    S("Rough joins: at frame 60 the body is pushed with 14 m/s2 (its clips have 3) and the left foot slides 9 cm while it is down, frames 60 to 66. Try repairSeams=true, a longer blendFrames, or cut the clips where the same foot stands.",
      "joins_rough"),
    S("The left foot slides 10 cm over the floor while it is down, frames 12 to 24. lockFeet=true turns a slide into a step while the other foot stands. Leave it as it is for skating.", "foot_slides", 10, "cm", part="left-foot"),
    S("Nothing was retimed: the timeMap was reverted because the guards could not measure the result, and this motion is the unchanged clip (see result.timeMap). Change the keys and try again. To make a whole clip faster or slower use speed "
      "on the clip instead, for example 1.2 for 20 % faster.", "time_map_reverted"),
    S("expectedFrames names the length that engines up to 2.2 gave, so the last frame of a clip of more than 30 frames per second is left out as they did. Without expectedFrames, or with the new length, the clip keeps its end.",
      "expected_frames_old"),
    S("Kept the saved frame count to fit this edit. 变速后沿用原帧数，以保留剪辑。", "saved_frame_count"),
    S("Clips that walk on the spot (1) are joined with clips that travel (2), counted from 1. The body stops or starts dead where they meet. Take versions that all travel, or make the others stay in place too with motion_loop and "
      "loopMode inPlace.", "walk_and_spot_joined"),
    S("Clip 2 takes only 4 frames of its source. startFrame and endFrame are frames, not seconds: one second is 30.", "clip_short", 4, "frames"),
    S("Clip 2 plays the closed loop of clip 1 again through a fade, which costs frames and lets it drift. One clip with repeat plays the rounds exactly.", "loop_played_again"),
    S("Clip 2 was turned by 40 degrees about the vertical, to go on in the direction of the clip before it. alignHeading=false keeps the direction it has.", "clip_turned", 40, "degrees"),
    S("Multi-clip, loop, time map or root edit. UE travel will be derived from the edited pelvis.", "root_dropped"),
    S("A set facing drops the separate UE root of the source. UE travel will be derived from the pelvis.", "root_dropped"),
    S("The loop ends where it starts, but the body moves up to 0.30 m to and fro in between, because the source does not travel at an even pace. Choose a steadier window.", "loop_sways", .3, "m"),
    S("frames 60 leaves out the last 30 frames of base. Leave frames out to keep the whole clip.", "frames_left_out", 30, "frames"),
    S("'ball' ends 1.20 m away from where it begins, so it jumps when the loop starts again. Cut the loop where it is in the same place, or bring it back.", "loop_end_apart", 1.2, "m", object="ball"),
    S("'ball' ends 20.0° from its starting angle. Repeat eases it back. 'ball' 首尾朝向相差 20.0°，重复时会逐渐转回。", "loop_end_turned", 20, "degrees", object="ball"),
    S("This is a draft: solved once, not given room and not measured. Hands, feet and body may be beside their places or inside things. Send the same request without draft for the take.", "draft"),
    # Scenes of several people
    S("touches[0]: anna.right-hand is 0.30 m away from its place on cup at frame 9. Let ben hold it out farther, bring anna nearer, or lean and turn the spine.", "touch_off", .3, "m", part="right-hand", person="anna", object="cup"),
    S("touches[0]: anna.right-hand stops 0.30 m away from ben.left-cheek at frame 9. Bring anna nearer by that much (pelvis or place), turn the spine into it, or let it hit later.", "touch_short", .3, "m", part="right-hand", person="anna",
      other="left-cheek", partner="ben"),
    S("touches[0]: anna.right-hand is already there at frame 5, 10 frames before the blow. Keep the hand back longer: a pose with the fist at the chin 4 or 5 frames before 15.", "strike_too_early", 10, "frames", part="right-hand", person="anna"),
    S("It lands with only 3.0 m/s, a punch has 5 to 9. The arm is straight before it is there, which stops it. Bring anna 0.1 to 0.15 m nearer.", "touch_weak", 3, "m/s"),
    S("touches[0]: It lands with only 3.0 m/s, a punch has 5 to 9. Give right hand a pose 5 or 6 frames before frame 15 that is farther back on the same line, and no pose in between.", "touch_weak", 3, "m/s"),
    S("touches[0]: anna's hand is 0.300 m away from its place at frame 9. Bring anna nearer to ben, lean or turn the spine, or choose a place on the side that faces anna.", "touch_hand_off", .3, "m", person="anna"),
    S("anna's hand is 0.300 m away from its place at frame 9. anna is too close for the arm to fold that far. Move anna away from ben by 0.1 m or more, or choose a place farther off.", "touch_hand_off", .3, "m", person="anna"),
    S("ben's hand is 0.300 m away from its place at frame 9. Bring both nearer to each other, lean one spine forward, or write meetAt closer to the one who cannot reach.", "touch_hand_off", .3, "m", person="ben"),
    S("'ball' changes its speed by 4.0 m/s in one frame when it changes hands at frame 9. Let both hands rest there for a few frames.", "thing_handover_jerks", 4, "m/s", object="ball"),
    S("Scene 2 was moved by 1.10 m and turned by -30 degrees, everybody alike, to go on where scene 1 ended.", "scene_moved", 1.1, "m", turned=-30.),
    S("ben is 0.40 m away from where scene 1 left ben, and glides there within 12 frames. End one scene and begin the next with the same distance between the performers.", "performer_glides", .4, "m", person="ben"),
    S("anna's left foot slides 0.10 m while it is down at the join at frame 60. Let it stand in the same place at the end of one scene and the start of the next, or step there.", "foot_slides_at_join", .1, "m", part="left-foot", person="anna"),
    S("anna travels 0.20 m more or less than the others within the loop, which is spread over all its frames. Choose a window in which the performers keep their distance.", "travel_uneven", .2, "m", person="anna"),
    S("What stands in the world of scene 2 was left out, because that scene was moved: table.", "scene_things_lost"),
    S("The finished takes go on to frame 1700, and a scene has at most 1500 frames. The rest was left out. For a longer scene, make parts.", "scene_too_long"),
    S("The life of anna and ben has no room in some frames, and holding it back further did not change that. The warnings of these performers say where. Give them more room there, or write layers: {alive: 0} for them.", "no_room_for_life"),
    S("The performers still move by 3.2 mm from round to round. Two of them wait for each other: let one of the two lead with a place in the scene.", "performers_unsettled", 3.2, "mm"),
    S("Touches and bodies in each other could not be measured, so nobody knows whether they are right (ValueError: x). The motions are delivered without that. The job's log.txt has the details.", "scene_not_measured"),
    S("The motion of anna could not be judged, so it does not count as passed (ValueError: x). The motions are delivered without that. The job's log.txt has the details.", "performer_not_judged", person="anna"),
    S("The eyes and mouth of anna could not be made (ValueError: x). The motions are delivered without that. The job's log.txt has the details.", "face_not_made", person="anna"),
    S("The face and the loose parts of anna could not be saved (ValueError: x). The motions are delivered without that. The job's log.txt has the details.", "extras_not_saved", person="anna"),
    # Performances, things and files beside them
    S("The take has the frames 0 to 99. Left out: accents at 120.", "frames_of_take_left_out"),
    S("No hit was found in this take, so tempo moved nothing. Name the frames that belong on beats in accents.", "no_hit_found"),
    S("The feet are above the floor at 0 m in all of the take, so it counts as one leap: styles hardly move it and it has no foot contacts. Write groundMetres if it stands higher.", "feet_off_floor"),
    S("The left hand is up to 0.05 m from where it was, because the limb does not reach there any more. Use a weaker style, or keep less.", "limb_out_of_reach_styled", .05, "m", part="left-hand"),
    S("2 of 5 hits have no beat of their own near them and keep their place. Name their beat in accents to insist.", "hits_without_beat", 2, total=5.),
    S("What the hands hold was left out: objects.json is damaged", "held_left_out"),
    S("What the hands of the base hold was left out: objects.json is damaged", "held_left_out"),
    S("Things held in a hand were left out because the output is not the 77 joint body of a key-pose job. Compose that job alone, or with other 77 joint clips.", "held_things_left_out"),
    S("Things that belong to a part of the motion rest where they are before and after it: cup (frames 0 to 60) and more.", "things_rest_outside"),
    S("sword turns by 40 degrees in the right-hand at frame 60, where clip 2 takes over. Let both clips hold it alike, or blend where it is hard to see.", "thing_turns_at_join", 40, "degrees", part="right-hand", object="sword"),
    S("sword turns by 40 degrees about its long side within 6 frames from frame 60, because clip 2 soon lets it go. Let both clips hold it alike, or start clip 2 earlier.", "thing_turns_at_join", 40, "degrees", object="sword"),
    S("sword changes its place in the right-hand by 0.08 m at frame 60, where clip 2 takes over. Let both clips hold it alike, or blend where it is hard to see.", "thing_shifts_at_join", .08, "m", part="right-hand", object="sword"),
    S("table jumps by 40 degrees at frame 60, where clip 2 takes over: it stands otherwise at the end of the clip before. Cut where both have it alike, or let the second take begin with it as the first one leaves it.",
      "thing_jumps_at_join", 40, "degrees", object="table"),
    S("The request of clip 2 is not beside it, so its things are placed in the world, not in a hand.", "things_in_world"),
    S("Clip 2 is one performer of a scene. cup stayed behind, because others have it in their hands.", "performer_things_stay"),
    S("The things of clip 2 were left out: characterScale 1.1 differs from 1 of the first clip with things. Give the clips one characterScale.", "things_scale_differs"),
    S("The things of clip 2 were left out. Match characterScale to 1. 第 2 段的物体未合入。请将角色比例统一为 1。", "things_scale_differs"),
    S("The clips have different sizes. Using characterScale 1 from clip 1. 角色大小不同，沿用第一段的比例 1。", "clips_scale_differs"),
    S("Cannot read characterScale for clip 2. Using 1. 第 2 段的角色比例无法读取，按 1 处理。", "character_scale_unread"),
    S("table of clip 2 stands 0.50 m from where an earlier clip has it, so the clips do not meet in one scene. It stays where it was first. Let clip 2 begin where the one before it ends: the same pelvis and feet in the same scene, and "
      "alignHeading=false.", "things_apart", .5, "m", object="table"),
    S("What stands in the world of clip 2 was left out because the body does not walk through the scene as in the source or the clip was moved: table, door and more. Place it again with scene.", "things_world_lost"),
    S("The things of clip 2 were left out because jobs/a/objects.json is damaged. Solve that job again.", "things_damaged"),
    S("The thing cup stands in the world while the body does not walk through the scene as in the source. It keeps the place it has in the source, so check it, or place it again with scene.", "thing_in_world", object="cup"),
    S("Only the first 8 of 11 loose parts were kept.", "loose_parts_kept_first", 8, total=11.),
    S("The face and the loose parts were left out, because the output is not the 77 joint body.", "face_and_loose_left_out"),
    S("The loose parts of clip 2 were left out: characterScale 1.1 differs from 1 of the first clip that has some.", "loose_scale_differs"),
    S("Skipped loose parts from clip 2. Match characterScale to 1. 第 2 段的附属物未合入。请将角色比例统一为 1。", "loose_scale_differs"),
    S("The face of clip 2 was left out, because face.json beside it is damaged or belongs to another motion.", "face_damaged"),
    S("The loose parts of clip 2 were left out, because chains.json beside it does not say how they were made. Give them again to motion_perform.", "loose_origin_unknown"),
    S("ponytail is made differently in clip 2. It stays as it was in the first clip that has it.", "loose_made_differently", object="ponytail"),
    S("The files of anna for Unreal or Blender could not be made (ValueError: x). The motions are delivered without that. The job's log.txt has the details.", "file_not_made", person="anna"),
    S("Not all files beside the motions could be made (ValueError: x). The motions are delivered without that. The job's log.txt has the details.", "file_not_made"),
    S("scene.glb could not be made", "file_not_made", object="scene.glb"),
    S("problems.png could not be put together (ValueError). problems lists what it would have shown. views.png is complete.", "file_not_made", object="problems.png"),
    # Imports
    S("The project logged errors of its own while UE was open. The result is complete. See Saved/Logs.", "project_errors"),
    S("Scripts disabled. Bake rigs that depend on Python drivers or add-ons before import.", "scripts_disabled"),
    S("FBX animation layers are separate Actions. Bake layers before import to combine them.", "layers_not_combined"),
    S("BVH has no unit metadata. Check the estimated body scale and axis settings.", "scale_guessed"),
    S("12 FBX bones use default transforms without explicit bind matrices. Check the reference pose. Export a skinned FBX if the defaults contain animation.", "bones_without_bind", 12),
    S("Armature keeps location of Root of the previously active Action Idle, because Run does not key them. This can turn or move the whole clip. Check facing and travel, or save the file with the wanted Action active.", "action_before_shows"),
    S("Armature in rest display. Enabled pose evaluation on the temporary copy.", "rest_display"),
    S("Non-uniform object scale. Rotations may be approximate. Bake with applied scale.", "scale_not_uniform"),
    S("Spine roles taken from the bones between hips and arms. Check spine, spine2 and chest.", "spine_guessed"),
    S("Unmapped spine bones: spine_03. Their bend is spread over the mapped ones. Check the mapping.", "spine_unmapped"),
    S("Anatomy inferred from rest positions. Check left/right and limb mapping.", "bones_guessed"),
    S("Unmapped finger joints use SOMA's relaxed hand pose.", "fingers_unmapped"),
    S("No toes were recognised for the left foot, though it has a bone below it: ball_l. If that is the toes, name it as lefttoes in mapping.", "toes_unknown", part="left-foot"),
    S("The rest pose does not stand: its head is not above its hips or its feet are not below. Check the up axis of the file.", "rest_pose_lies"),
    S("The rest pose of this file is no standing body: its trunk leans 54 degrees. The clip was measured from frame 142. Check the head and hands for rotation or set restSource to a plain stand. 请检查头和手的转向，或用 restSource 指定自然站姿。", "rest_pose_replaced", 142),
    S("Sole tilt was adjusted by up to 20 degrees. Check the feet or use soles=source. 请检查脚底，或用 soles=source 保留原倾角。", "soles_levelled", 20, "degrees"),
    S("The legs of the rest pose are 20 degrees from upright, and no frame shows whether its feet are tilted with them. Look at the soles.", "soles_unsure", 20, "degrees"),
    S("The spine bone Spine2 is turned 180 degrees against its neighbours in 100% of the clip. No person can do that, so the bones beside it carry its part.", "spine_bone_turned", 180, "degrees", object="Spine2"),
    S("The bones Hips and Spine are turned 178 degrees against each other in most of the clip. Look at the trunk.", "trunk_bones_apart", 178, "degrees", object="Hips"),
    S("The file turns the left hand 60 degrees farther about its forearm than a person can. It was turned back by that much. Look at the palm.", "hand_turned_back", 60, "degrees", part="left-hand"),
    S("A standing foot drifts 0.08 m after the hold attempt. It drifted 0.10 m before. Check the feet. 脚仍在滑动，请检查。", "foot_not_held", .08, "m"),
    S("The foot hold was reduced to avoid a leg jump. Check rig.feet. 为避免腿部跳动，已减弱锁脚。", "foot_hold_limited"),
    S("The upright stance is 0.08 m above the estimated floor. Check the ground height. 站姿高于估计地面，请核对高度。", "floor_height_unsure", .08, "m"),
    S("Floor contact was adjusted. Check rig.floorContact. 已调整触地姿势，请核对。", "floor_contact_adjusted"),
    S("A foot is 0.05 m below the floor at frame 12. The floor is where this person stands. groundOffsetMetres raises the whole clip.", "foot_below_floor", .05, "m"),
    S("Unusual leg length. Check units and travel scale.", "leg_length_unusual"),
    S("Virtual bones outside the raw skeleton omitted.", "virtual_bones_left_out"),
    S("Source key timing preserved. UE playback Rate Scale was not applied.", "rate_scale_left_out"),
    S("Bone scale affects sampled positions. Scale channels are not retained.", "bone_scale_left_out"),
    S("This clip does not travel: its root path is about zero and it walks on the spot. The floor runs back under the feet at 1.2 m/s in the size of the master, so the game or the scene has to move the character that fast. Do not join it with a "
      "clip that travels.", "clip_on_the_spot", 1.2, "m/s"),
    S("Back on its own skeleton this clip differs from the source by up to 5 degrees at LeftArm and 3.2 cm at Head. See poseDifference.", "import_differs", 5, "degrees", cm=3.2),
]


# Admission lists these alongside other faults. They never appear in a take's warnings.
REFUSALS = ("obstacles[1].name 'desk' is used twice", "obstacles[2].object 'cup' is not in objects",
            'poses[1].support[0] needs a body part, for example "right-foot@ground" or "right-hand@ground".', "contacts[0] matches two choices. Give only one.",
            "Give performers.a and performers.b with poses or source, or use motion_keyframe for one person.")


class Sentences(unittest.TestCase):
    def test_agent_answers_have_examples(self):
        # These describe input or measurements. They are not warnings with a finding code.
        import motion_inputs
        import motion_summary as summary
        examples = (
            "Geometry passed (FINAL 012345). Interaction scored 48/100. The lowest mark was joints at 26/100.",
            "Give at least 6 hex digits of a job ID.",
            "Ambiguous job ID. Give more digits.",
            "No job has this ID. Nothing was submitted under it. Closest jobs: 012345, 123456",
            "expectedSources.jobs/012345/motion.npz: duplicate source after expanding job IDs.",
            "Read objects, obstacles from text as JSON.",
            "Used palm and left out wristDegrees in poses[0].leftHand.",
            "Left out glb for the draft. Ask for glb with the take.",
            "Against the last sound take (FINAL 0123456789abcdef0123456789abcdef, 3 minutes ago): right hand 4 cm lower at frame 60, 1 finding fewer.",
            "A part of the request was not understood and is missing in it: poses[1].chest (nearest accent). Write that with fields of the contract, or leave it out for good. ",
            "Used lookAt and left out yaw and pitch in performers.b.poses[7].head. Roll stays.",
            "way is not for scenes. Write pelvis.position, spine.leanDegrees and foot positions instead of performers.d.poses[4].way.",
            "Read clips[0].repeat 1 as playing once.",
            "Left out clips[0].blendFrames because the first clip has no incoming transition.",
            "In place. Ends differ by 0.0 cm and 0.0 degrees. Sideways drift of planted feet is 4.1 cm.",
            "Does not loop. In place. Choose matching start and end poses with motion_loop.",
            "Loop unverified. In place. Choose a window with planted feet.",
            "Does not loop cleanly. In place. Choose a straighter stride with less sideways drift.",
            "The body sinks 3.2 cm into the stool because you wrote soft.",
            "The loop closes, but another check failed. In place.",
            "The loop closes (FINAL 0123456789abcdef0123456789abcdef). In place. Not checked: whether this is what was asked.",
            "The body is sound: reach, feet, balance, nothing gone through (FINAL 0123456789abcdef0123456789abcdef). Not checked: whether this is what was asked. "
            "Compare the lines below with the request, then hand it in or change it.",
            "You left the trunk to me: the back is bent 65 degrees forward and the knees 123 from frame 33 to 80.",
            "They sit on the stool, 0.35 m high, and sink 2.3 cm into it.",
            "The last pose is 2.5 cm away from the first (left hip), hips 2.3 cm, although both are written alike.",
            "The last pose is another than the first: the right hand is 40 cm away from where it began.",
            "The left hand holds and touches nothing.",
            "Of your taskChecks 7 of 8 held. Missed: supports cup on table.",
            "Of your taskChecks 2 of 2 held: solids shelf, places box at frame 211.",
            "Nothing else was found that would make it look better.",
            "Optional review of the first warning may help spot a visible issue.",
            "The poses pass. For an optional variation, repeat with between.",
            "Keep between in the request whenever you change a pose during optional edits.",
            "After a pass, edits in result.keys.interaction are optional.",
            "Optional after passing, repeat with between.",
            "Optional manual alternative to between.",
            "They moved 1.9 m straight ahead.",
            "They moved 1.9 m straight back.",
            "They moved 1.4 m 45 degrees to the right of their starting direction.",
            "They began facing 35 degrees to the right of scene forward.",
            "Footfalls (2) were right, left.",
            "Footfalls (14) were 7 left and 7 right, left first.",
            "The right hand touched the drawer for 1.63 s, frames 10 to 58.",
            "The left hand tracked the cup for 1 s, frames 10 to 39.",
            "The book ends on the left thigh, 6 cm from the right thigh at (0.00, 0.62, 0.15) m.",
            "The book ends on both thighs at (0.00, 0.62, 0.15) m.",
            "The book ends on desk at (0.00, 0.62, 0.15) m.",
            "The book ends at (0.00, 0.62, 0.15) m.",
            "The cup ends on table at (0.00, 0.62, 0.15) m, tilted 12 degrees.",
            "The back is bent 35 degrees forward from frame 20 to 31.",
            "The last pose is the first again.",
            "Not needed if the lines fit: The torso stays stiff for 0.9 s.",
        )
        for name in ("motion_inputs", "motion_summary"):
            for line, template in written(name):
                self.assertTrue(any(fits(template, example) for example in examples), (name, line, template))
        self.assertIn(motion_inputs.receipt({}, ["objects", "obstacles"])["readAs"][0], examples)
        for rests, gaps in (([], [0., .06]), ([], [0., .001]), (["desk"], []), ([], [])):
            self.assertIn(summary.ending("book", [0, .62, .15], rests, gaps), examples)

    def test_every_sentence_of_the_source_has_an_example(self):
        needed, missing, seen = set(), [], 0
        for name in SAID_IN:
            for line, text in written(name):
                piece = next((k for k, begin in enumerate(PIECES) if text.startswith(begin)), None)
                if piece is not None:
                    needed.add(piece)
                    continue
                seen += 1
                if not any(fits(text, sample) for sample, _ in SAMPLES) and not any(fits(text, sample) for sample in REFUSALS):
                    missing.append(f"{name}:{line} {text!r}")
        self.assertEqual(missing, [])
        self.assertGreater(seen, 180)
        self.assertEqual([begin for k, begin in enumerate(PIECES) if k not in needed], [])

    def test_no_module_is_forgotten(self):
        """A shipped module that hands on warnings or notes is looked at above, or somebody has written down why it need not be."""
        found = set()
        for name in RUNTIME:
            if name.endswith(".py"):
                tree = ast.parse((HERE/name).read_text("utf8"))
                lists = [node.func.value for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("append", "extend")]
                lists += [node.target for node in ast.walk(tree) if isinstance(node, ast.AugAssign)]+[target for node in ast.walk(tree) if isinstance(node, ast.Assign) for target in node.targets]
                if any(re.search(r"\b(warnings|notes)\b", ast.unparse(target)) for target in lists):
                    found.add(name[:-3])
        self.assertEqual(found-set(SAID_IN)-set(NOT_SAID), set())
        self.assertEqual(set(NOT_SAID)-found, set())

    def test_code_and_data(self):
        for text, wanted in SAMPLES:
            with self.subTest(text):
                self.assertEqual(motion_said.said(text), wanted)
                # The same sentence about a take that somebody handed in, or one of several.
                for beside in ("Take jobs/0/motion.npz: ", "Candidate 2: "):
                    if not text.startswith("touches"):
                        self.assertEqual(motion_said.said(beside+text), wanted)
        self.assertEqual({wanted["code"] for _, wanted in SAMPLES}, set(motion_said.CODES))
        # In the middle of another sentence they mean nothing.
        self.assertEqual(motion_said.said("It is said that the left foot travels 1.40 m in one step between frames 30 and 40."), {})

    def test_a_part_is_one_of_the_named_ones_and_a_limit_is_a_limit(self):
        parts = {value for _, wanted in SAMPLES for value in (wanted.get("part"), *(wanted.get("args", {}).get(key) for key in ("other", "hand"))) if value}
        self.assertGreater(len(parts), 15)
        self.assertEqual(parts-motion_said.PARTS, set())
        self.assertEqual({code for code, pattern, _ in motion_said.RULES if "l" in pattern.groupindex}, {"flight_high", "analysis_frame_limit"})
        for text, wanted in SAMPLES:
            if "limit" in wanted:
                self.assertGreater(wanted["value"], wanted["limit"], text)
        # What the skeletons call their bones, and what the reports call a part.
        from motion_cast import PLACES
        from motion_skin import PARTS, spot_of
        from compose import skeleton
        self.assertEqual([name for name in (*PLACES, *PARTS) if motion_said.part(name) != name], [])
        bones = [name for joints in (22, 30, 34, 77) for name in skeleton(joints).bone_order_names]
        self.assertEqual([name for name in (*bones, *map(spot_of, skeleton(77).bone_order_names)) if motion_said.part(name) not in motion_said.PARTS], [])
        self.assertEqual([motion_said.part(name) for name in ("leftHand", "left hand", "left-hand", "LeftArm", "left arm", "sword", "left")], ["left-hand"]*3+["left-upper-arm", "left-arm", None, None])


def constants(name, wanted):
    """The strings for which `wanted` (a node of this module -> nodes) finds a constant."""
    return {one.value for node in ast.walk(ast.parse((HERE/f"{name}.py").read_text("utf8"))) for one in wanted(node) if isinstance(one, ast.Constant) and isinstance(one.value, str)}


def calls(name, function, place):
    """What the calls of this function in a module pass in one place, both ways of a condition."""
    def given(node):
        if not (isinstance(node, ast.Call) and getattr(node.func, "id", "") == function and len(node.args) > place):
            return ()
        found = node.args[place]
        return (found.body, found.orelse) if isinstance(found, ast.IfExp) else (found,)
    return constants(name, given)


class Codes(unittest.TestCase):
    """Every code that a row or a failed job can have stands in the tables of both languages, and nothing else stands there."""

    def tables(self, name):
        """code -> its columns, and the text around the tables."""
        text = (HERE/name).read_text("utf8")
        text = text[text.index("## Codes of the conclusions" if name.endswith("EN.md") else "## 结论代号"):]
        text = text[:text.index("\n## ", 5)]
        found = {}
        for code, *more in re.findall(r"^\| `([^`]+)` \| ([^|]+)(?: \| ([^|]+))? \|$", text, re.M):
            found.setdefault(code, []).append(more)
        return found, text

    def expected(self):
        craft = calls("motion_craft", "_note", 1) | {kind for kind in constants("motion_craft", lambda node: node.comparators if isinstance(node, ast.Compare) and getattr(node.left, "id", "") == "kind" else ())
                                                     if kind in ("pose_jump", "single_frame_pop")}
        craft |= constants("motion_readback", lambda node: node.value.elts[:1] if isinstance(node, ast.Yield) and isinstance(node.value, ast.Tuple) else ())
        craft |= {f"{end}_{what}" for end in ("entry", "exit") for what in ("mid_swing", "pose_gap", "speed_gap")}
        look = constants("motion_follow", lambda node: [word.value for word in node.keywords if word.arg == "kind"] if isinstance(node, ast.Call) and {"kind", "text"} <= {word.arg for word in node.keywords} else ())
        own = {findings.code(name) for name in calls("motion_findings", "row", 0)} | {f"{cue}_{word}" for cue in ("intent", "gesture") for word in ("conflict", "weak", "inconclusive")}
        rules = {"scene_avoid", "scene_contact", *(f"space_{mode}" for mode in motion_space.SPACE["items"]["properties"]["mode"]["enum"])}
        self.assertTrue(len(craft) > 55 and len(look) > 14 and len(own) > 22 and {"limb_snap", "static_imbalance", "floaty_flight", "stop_and_go"} <= craft, (len(craft), len(look), len(own)))
        import json
        frozen = json.loads((HERE/"frozen_2_2.json").read_text("utf8"))["words"]
        parts = dict(said=motion_said.CODES, checks=findings.CHECKS, findings=set(motion_rules.FINDINGS)-{"joint_*"}, joints={findings.code("joint_"+name) for name in motion_rules.JOINTS}, craft=craft,
                     look={"look_"+kind for kind in look}, own=own, rules=rules, metrics=map(findings.code, frozen["metric"]), causes=findings.CAUSES, notes={"notes_not_used", "notes_no_longer_given", "warning", "problem", "touch_note", "not_everything"})
        self.assertEqual(set(frozen["finding"])-set(motion_rules.FINDINGS), set())
        return {name: set(codes) for name, codes in parts.items()}

    def test_the_tables_are_complete_in_both_languages(self):
        expected = self.expected()
        for name in ("MOTION_2.md", "MOTION_2_EN.md"):
            with self.subTest(name):
                found, _ = self.tables(name)
                self.assertEqual({part: sorted(codes-set(found)) for part, codes in expected.items() if codes-set(found)}, {})
                self.assertEqual(set(found)-set().union(*expected.values()), set())

    def test_the_tables_say_what_comes_with_a_code(self):
        carried = {}
        for code, pattern, unit in motion_said.RULES:
            row = carried.setdefault(code, [])
            row += [name for name in motion_said.carries(pattern, unit) if name not in row]
        for name in ("MOTION_2.md", "MOTION_2_EN.md"):
            found, text = self.tables(name)
            told = {code: next(data for _, data in rows if data) for code, rows in found.items() if code in motion_said.CODES}
            self.assertEqual({code: [] if data == "–" else [part.replace("`", "") for part in data.split(", ")] for code, data in told.items()}, carried)
            # Names that are made by a rule, and those of the parts of a body.
            from motion_audition import _RULES
            from motion_biomechanics import METRICS
            from motion_quality import LIMITS
            ruled = [findings.code(word) for word in (*LIMITS, *_RULES, *METRICS, *(category+"_more" for category in motion_rules.SCORE["categories"]))]
            sides = {part.partition("-")[2] if part.startswith(("left-", "right-")) else part for part in motion_said.PARTS}
            self.assertEqual([word for word in (*ruled, *sorted(sides), *findings.WORDS) if f"`{word}`" not in text], [])


if __name__ == "__main__":
    unittest.main()
