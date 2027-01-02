"""Author a motion from key poses. Admission uses only the standard library, workers load the solver."""
from contextlib import suppress
import inspect
import json
import math
import re
from time import monotonic
from types import SimpleNamespace

import motion_alive
import motion_carry
import motion_chains
import motion_drive
import motion_face
import motion_hits
import motion_continue
import motion_idle
import motion_kit
from motion_library import npz
import motion_pins
import motion_readback
import motion_rules
import motion_sequence
import motion_speech
import motion_steps
import motion_surface_check
import motion_task
import motion_timeline
import motion_throw

SCHEMA_ID = "ruyi.motion.keys.v1"
MAX_FRAMES, MAX_POSES = motion_timeline.MAX_FRAMES, 160
PRESETS = ("stand", "relaxed", "seated", "crouch")
EASES = ("smooth", "hold", "linear", "accelerate", "decelerate")
PARTS = ("fullbody", "upper-body", "lower-body", "head", "left-arm", "right-arm", "left-leg", "right-leg",
         "left-hand", "right-hand")
PALMS = ("down", "up", "inward", "outward", "forward", "backward")
FINGERS = ("relaxed", "open", "grip", "point")
DIGITS = ("thumb", "index", "middle", "ring", "pinky")
OFFSETS = ("spine", "head", "left-arm", "right-arm")
HOLDERS = "left-hand", "right-hand", "chest", "pelvis"
LIMBS = {"leftHand": "left-hand", "rightHand": "right-hand", "leftFoot": "left-foot", "rightFoot": "right-foot"}
SPACES = ("world", "pelvis", "chest")
DEGREES = "written", "added"
WAYS = "auto", "stand", "tiptoe", "bend", "squat", "kneel"
# Measured tolerances of the delivered file. A target is the palm centre or the sole under the ankle.
TARGET, PIN = motion_rules.at("reach.target"), motion_rules.at("reach.contact")
FACE = .3                                     # metres. A hand this close to the head belongs to it, as in a salute.


def _number(low, high, kind="number", **more):
    return dict(type=kind, minimum=low, maximum=high, **more)


def _object(required=(), description=None, **properties):
    row = dict(type="object", additionalProperties=False, properties=properties)
    if required:
        row["required"] = list(required)
    if description:
        row["description"] = description
    return row


def _list(item, count, description):
    return dict(type="array", items=item, minItems=1, maxItems=count, description=description)


XYZ = dict(type="array", minItems=3, maxItems=3, items=_number(-1000, 1000), description="[x,y,z] metres")
FRAME = _number(0, MAX_FRAMES-1, "integer")
SOURCE = dict(type="string", minLength=1, maxLength=512)
NAME = dict(type="string", pattern="^[A-Za-z][A-Za-z0-9_-]{0,31}$")
SPACE = dict(type="string", maxLength=32, description="world (default), pelvis, chest or an object name. The "
             "point follows that space. pelvis and chest measure [left, up, forward] from the joint. The chest joint is 1.20 "
             "high in a stand. From it the lips are at [0, 0.39, 0.13], so a mug at the mouth has the right palm at [-0.06, 0.36, 0.20]. "
             "An object measures from its origin at 0 degrees.")
# How far a foot on the ground or on a thing tips. In the space of the body it may go any way round.
TIPS = -60, 75
SWIVEL = _number(-120, 120, description="Turn the elbow or knee outwards (+) or inwards (-). 0 is neutral. Omit to keep the base turn. Without a base, repeat the value to keep it.")
KNEE = dict(SWIVEL, description="Turn the knee outwards (+) or inwards (-). 0 is neutral. Omit to keep the base turn. Without a base the knee can follow the foot by up to 40 degrees. "
                                "Write a value at both ends to control the turn between them.")
# One number bends a whole finger. Three are its knuckle, middle and end joint, for the thumb its base, middle and end.
CURL = dict(anyOf=[_number(-.3, 1), dict(type="array", minItems=3, maxItems=3, items=_number(-.3, 1))])
HAND = _object(
    description="position is the centre of the palm. Left is +X at yaw 0, so leftHand has the larger x. Offset it from solid handles to leave room for skin. See grip-lift. Not nearer to its own shoulder than 0.2 m, an "
                "elbow folds no further. Standing at the origin, a phone at the right ear is [-0.13, 1.60, 0.05] with palm inward.",
    position=motion_kit.PLACE, anchor=motion_kit.ANCHOR, offset=motion_kit.OFFSET, hover=motion_kit.HOVER, space=SPACE, swivelDegrees=SWIVEL, palm=dict(anyOf=[dict(type="string", enum=list(PALMS)), XYZ],
                                                             description="Where the palm faces: a word, seen from the pelvis, or a direction in the axes of `space` for a "
                                                             "hand that lies on something. [0,0,1] pushes a door that is ahead. The engine turns arm and wrist for it."),
    thumb=dict(XYZ, description="Instead of palm and wristDegrees. Direction in which the thumb side of the fist points, the way a held blade or torch points, in "
                                "the axes of `space`: [0,1,0] holds a sword upright, [0,0,1] points it ahead. The engine finds palm, elbow and "
                                "wrist for it. palm and swivelDegrees beside it are only wishes."),
    fingers=dict(anyOf=[dict(type="string", enum=list(FINGERS)), _object(
        shape=dict(type="string", enum=list(FINGERS), description="For the fingers left out. Default relaxed."),
        **{name: CURL for name in DIGITS},
        spread=_number(0, 1, description="Fans the fingers out, about 45 degrees from index to pinky. Bent ones less."))],
        description="A shape, or a curl per finger: 0 straight, 1 closed, down to -0.3 bent back. Or a list [knuckle, "
                    "middle, end] of such curls. 1 is 80, 100 and 50 degrees. The thumb goes from stretched away (0) to "
                    "across the fist (1). Fist: all five 1. Pinch: thumb and index 0.6, they touch."),
    wristDegrees=_number(-70, 80, description="+ bends the hand towards its palm, so it droops when the palm faces down. "
                                              "- bends it back, as in a stop sign. 0 is straight. Omit to keep the base angle."),
    wristSideDegrees=_number(-35, 25, description="+ towards the thumb, - towards the little finger."),
    relax=dict(type="boolean", const=True, description="For a hand that has nothing to do. Let go and return to the base motion or hang down even when bending."))
FOOT = _object(
    description="position is the sole under the ankle. On the ground its y equals groundMetres. Left is +X at yaw 0: leftFoot stands at x 0.1, rightFoot at x -0.1.",
    position=motion_kit.PLACE, anchor=dict(motion_kit.ANCHOR, description="A named place of a kit instead of position: floor, foot-rest, pedal-gas, step, tread3."),
    offset=motion_kit.OFFSET, space=SPACE, swivelDegrees=KNEE,
    yawDegrees=_number(-720, 720, description="Toe direction. 0 is +Z, 90 is +X. Defaults to the base heading relative to the pelvis, or slightly outwards."),
    pitchDegrees=_number(-180, 180, description="+ raises the heel, - raises the toes, -60 to 75. A held "
                         "foot turns over its ball or heel, which stays in place. Omit to allow automatic heel lift past 45 degrees of upward ankle bend. Set 0 for a flat foot. "
                         "In pelvis or chest space any angle: 0 is the foot of a standing body, -90 the toes up along straight legs held "
                         "forward. Such a foot turns with a pelvis that tips over, but yawDegrees stays a direction in the world there."),
    pivot=dict(type="string", enum=["ball", "heel"], description="For a standing foot that turns: what stays in place. Default ball, so the ankle swings round it. heel keeps the place under the ankle nearly."))
SHOULDER = _object(raiseDegrees=_number(-15, 35), forwardDegrees=_number(-25, 30))
POSE = _object(
    frame=dict(FRAME, description="When, at 30 fps. Or beat, count or word instead."),
    name=dict(type="string", minLength=1, maxLength=160, description="What this pose shows. Echoed in the report."), **motion_timeline.PLACE,
    **{k: dict(type="string", maxLength=400, description="Belongs to motion_plan. Ignored here.") for k in ("role", "purpose")},
    support=dict(type="array", maxItems=9, uniqueItems=True, items=dict(
        type="string", pattern="^((left-foot|right-foot|left-hand|right-hand|pelvis)(@[^@]{1,40})?|(left|right)-(knee|elbow)@ground)$"),
        description="Parts that carry weight here, e.g. left-foot@ground, pelvis@seat. [] in the air. A part that two "
                    "consecutive poses list with the same place does not slide between them, if their positions agree too. contacts go first."),
    move=dict(type="string", enum=["walk", "turn", "run", "jump", "slide", "fall", "ride"],
              description="How the body gets to the next pose. walk, turn and run: the engine places the footsteps and swings "
                          "free arms, give only the pelvis at both ends, also sideways or backwards. Turn with turn, about 30 frames for 90 degrees, or planted feet twist. A run starts from a stand and stops in one: about 3 to 5 m/s, 35 frames to get there. "
                          "With one foot in support at an end, or a flight or jump beside it, it is under way there. Write a pose with one foot in support where that foot has to come down, before a jump for example. "
                          "If you write the feet of the steps yourself, run is only a note, like the others."),
    steps=_number(1, 24, "integer", description="With move walk, turn or run, on the pose where the way starts: this many footfalls until it ends, the one that "
                                                "closes the feet included. If a leg would overreach, the feet close with one more. Left out, the engine takes as many as the way needs."),
    pose=_object(description="Sets every body part at this key, other fields then override it. Use a preset, or "
                             "the joint angles of one frame of an approved NPZ.",
                 preset=dict(type="string", enum=list(PRESETS)), source=SOURCE, frame=_number(0, 9599, "integer"),
                 place=dict(type="boolean", description="With source: the body also stands where it stood in that frame. For a take that goes on where another one ends: give its last frame and place true on frame 0. Default false: only "
                            "its attitude, at the place of this pose."),
                 bodyPart=dict(type="string", enum=list(PARTS)),
                 degrees=dict(type="string", enum=list(DEGREES), description="With source, overrides base.degrees for this pose.")),
    way=dict(type="string", enum=list(WAYS), description="auto, here and in all later poses: place one hand, both hands on one thing, or a look, and leave out pelvis, spine and feet. Where a walk starts or ends pelvis.position alone is fine. The engine "
             "does it as a person would: stretch, go up on the toes, bend, squat, kneel, with steps or a turn. A named way is for this pose only. "
             "What you write counts. See result.keys.wayRequests for each request, skipped fields and fixes. ways lists the actions. Not with base."),
    pelvis=_object(description="People stand at 1.008, and 0.985 to 1.0075 is taken as that. 0.98 bends the knees 30 degrees, 0.96 40, which looks like a crouch. "
                               "Seated is about 0.55. Yaw 0 faces +Z, 90 faces +X. 0 to 360 is a full turn, 350 to 10 "
                               "is 20 degrees. pitch + tips forward, roll + to the left, both count on like yaw: a forward "
                               "roll is 0, 90, 180, 270, 360, a backward one goes down to -360. Degrees turn as written, "
                               "95 to -90 goes back through upright.",
                   position=motion_kit.PLACE, anchor=dict(motion_kit.ANCHOR, description="A named place of a kit instead of position: seat. It brings yaw and pitch along."),
                   offset=motion_kit.OFFSET, yawDegrees=_number(-720, 720), pitchDegrees=_number(-720, 720), rollDegrees=_number(-720, 720)),
    spine=_object(description="Whole torso relative to the pelvis. + is forward, to the left, turned left.",
                  leanDegrees=_number(-40, 80), sideDegrees=_number(-45, 45), twistDegrees=_number(-60, 60)),
    head=_object(description="Either lookAt a point, the name of an object, which the eyes then follow, or a place of a kit, or angles relative to the chest. + is left, down, left.",
                 lookAt=dict(anyOf=[motion_kit.PLACE, NAME]), yawDegrees=_number(-80, 80), pitchDegrees=_number(-60, 60),
                 rollDegrees=_number(-45, 45)),
    shoulders=_object(description="Beyond what they do by themselves or in a base: up as in a shrug, in cold or fear, ahead in a slump. For a dance one after the other.",
                      left=SHOULDER, right=SHOULDER),
    leftHand=HAND, rightHand=HAND, leftFoot=FOOT, rightFoot=FOOT, hit=motion_hits.SCHEMA,
    ease=dict(type="string", enum=list(EASES), description="Way from this pose to the next. smooth passes through "
              "keys without stopping. hold waits here for 60 percent of the interval. accelerate starts from rest, so it belongs after a stop, "
              "decelerate ends at rest. In the middle of one swing both stall it."))
for _part in (*LIMBS, "pelvis"):
    POSE["properties"][_part] = dict(POSE["properties"][_part], type=["object", "array"],
                                     items=XYZ["items"], minItems=3, maxItems=3)
    POSE["properties"][_part]["properties"]["by"] = dict(XYZ, description="Base offset [x,y,z] metres. Head and spine follow.")
PROPERTIES = dict(
    sequence=motion_sequence.SCHEMA,
    frames=_number(2, MAX_FRAMES, "integer", description="Length at 30 fps. Default ends at the last pose or base."),
    base=_object(["source"], description="Edit a clip. Spine, head and wrist angles set the final pose by default. Use added for offsets. Omit swivelDegrees to keep elbow and knee turns. "
                 "A missed hand or foot target can move the pelvis. Set the pelvis or spine in that pose to prevent this. "
                 "List all foot placements together. Omit startFrame, endFrame and frames to keep the full clip. Omit objects to carry base props. Check keys.baseEdit.",
                 source=SOURCE, startFrame=_number(0, 9599, "integer"), endFrame=_number(3, 9600, "integer"),
                 sourceFps=_number(1, 240), degrees=dict(type="string", enum=list(DEGREES), description="written sets final angles. added bends farther by the given degrees."),
                 blendFrames=_number(1, 60, "integer", description="Ease in and out of the edit. Default 10.")),
    continues=motion_continue.SCHEMA,
    kits=motion_kit.KITS,
    objects=_list(_object(
        ["name"], name=NAME, origin=XYZ, mechanism=motion_drive.MECHANISM, drive=motion_drive.DRIVE,
        points=dict(XYZ, description="Where its long side points at 0 degrees, from the handle (the origin) to the tip, in metres. The preview draws it that long. The origin is where the hand closes, in the middle of a staff too: points is then the part above the hand, and a box in obstacles with object = its name shows the rest. "
                                "Only for what a fist closes around. Leave it out for a tray, a box or a ball: held then keeps it as it lay when it was taken, at any side of the hand."),
        held=_list(_object(["joint", "startFrame", "endFrame"], joint=dict(type="string", enum=list(HOLDERS)), startFrame=FRAME,
                           endFrame=_number(1, MAX_FRAMES, "integer"),
                           gripOffsetMetres=dict(XYZ, description="Optional local palm adjustment in prop axes, length at most 0.02 m. Keep the prop trajectory."),
                           gripApproach=dict(type="string", enum=["pinch"],
                               description="Optional on one rigid terminal hand offset. Arrive earlier and adjust a free elbow for joint limits. Retain wrist orientation."),
                           palmPose=_object(["readyFrame", "heading"],
                               description="Optional palm-up carry through the final frame. One hand, hangs and level true, no snap. "
                                           "Start with relax at frame 0, then position in world space by readyFrame (2 through startFrame) and optional fingers. "
                                           "Positive pitch lifts fingertips. Positive roll raises the thumb side. Check palmBelow contact and palmProjection separately.",
                               readyFrame=FRAME, pitchDegrees=_number(-35, 35), rollDegrees=_number(-35, 35),
                               heading=_list(_object(["frame", "degrees"], frame=FRAME, degrees=_number(-720, 720)),
                                             MAX_POSES, "Long fingers from outward (0) toward forward (90), relative to starting body direction.")),
                           level=dict(type="boolean", description="Warn if local +Y tilts over 5 degrees from upright during a hold."),
                           snap=dict(type="boolean", const=True, description="Put the origin into the palm and `points` along the thumb side. For a "
                                     "thing that is already in the hand when the clip starts. Without it the thing stays as it lies when taken."),
                           leanDegrees=_number(-10, 100, description="How `points` lies in the fist: 0 straight out at the thumb side, 90 on along the "
                                               "fingers as the barrel of a pistol does. Leave it out for a handle, which then leans 0 to 50 as the arm needs."),
                           hangs=dict(type="boolean", const=True, description="It hangs down from the hand by its own weight: a bag, a bucket, a lantern, a "
                                      "suitcase. It stays upright whatever the wrist does and only turns with the hand. Put its origin at the handle and "
                                      "its body below that with a box in obstacles. No points and no thumb are needed. With snap its +Z side lies along the thumb.")),
                   8, "endFrame is the first frame without the hold, so end it one frame after the pose in which it still has to be there. The object follows this hand, the chest (worn on the back) or the pelvis (at the belt), turning freely with it. Sorted. One "
                      "hold may follow another: from the back into the hand. Between and after them it stays where it was let go. Steer the hand with "
                      "position and thumb, and put the other hand on it with space = this object. No contact is needed for the holding hand."),
        axis=dict(XYZ, description="Turning axis for degrees. Default [0,1,0]."),
        keys=_list(_object(["frame"], frame=FRAME, degrees=_number(-3600, 3600), position=XYZ,
                           ease=dict(type="string", enum=list(EASES))), MAX_FRAMES,
                   "Sorted. With held these keys may move the thing before the first hold and after the last one. degrees turns about origin, position moves the origin there. + turns from +Z "
                   "to +X: a door in front whose leaf runs from its hinge to the character's right (-X) opens towards the character with -, one that "
                   "runs to the left with +."),
        flights=_list(motion_throw.SCHEMA, 8, motion_throw.DESCRIPTION)),
        8, "Rigid things: a door or a box that moves by its keys, a sword or a cup that a hand holds. Needs keys, drive or held. A part of a kit is listed only to give it drive or keys. The preview marks their origin."),
    poses=_list(POSE, MAX_POSES, "Sorted key poses. Hands, feet and pelvis take [x,y,z] for position or, with base, {by:[x,y,z]} alone for world offsets. "
                          "An omitted angle interpolates and is not 0. Without base start standing at the origin. World is Y up, metres, character faces +Z, +X is its left. "
                          "Repeat a hand in the next pose to keep it still."),
    obstacles=motion_readback.OBSTACLES,
    surfaceChecks=motion_surface_check.SCHEMA,
    graspFit=dict(type="string", enum=["suggest", "offset", "pickup", "delayLift", "draw", "restage", "pinch"],
                  description="Read-only trials. suggest adjusts grip fingers, offset tests a local grip shift. pinch tries opposed finger patches on a rigid held box, "
                              "including explicit finger edits and optional gripOffsetMetres with gripApproach. For one level box on a shelf with a terminal palmPose, "
                              "pickup keeps existing object keys. delayLift also allows delaying vertical lift. With no object keys, draw allows adding a pull, "
                              "restage also allows shifting the initial box. All four may change the receiving hand and fingers. "
                              "Review the geometry and trade-offs. kimodo_status view=edits returns a verified alternative for a fresh submission."),
    surfaceFit=dict(type="string", enum=["suggest", "insert", "palm"],
                    description="Trial edits for surfaceChecks. insert may add hand keys. palm tries flatter contact using finger bends and hand height on existing keys. See keys.surfaceFit.edits. Never changes this take."),
    taskChecks=motion_task.SCHEMA,
    contacts=_list(_object(
        ["joint", "startFrame", "endFrame"], joint=dict(type="string", enum=list(LIMBS.values())),
        startFrame=FRAME, endFrame=_number(1, MAX_FRAMES, "integer"), object=NAME,
        toleranceMetres=_number(.001, .1)),
        24, "Keep a hand or foot fixed to the world or to a moving object in [startFrame,endFrame), a foot also at endFrame if the pose there writes the same place. Windows of one joint do not overlap. No foot on a thing that the body carries."),
    ballistic=_list(_object(["startFrame", "endFrame"], startFrame=FRAME, endFrame=FRAME,
                            turn=dict(type="string", enum=["asked", "free"], description="For flips, twists and falls. free: the body turns as its folding makes it, fast in the tuck and slow when "
                                      "stretched. The pelvis angles of the poses at both ends count, those between are not used, and their hands and feet belong in pelvis or chest space. asked (default): it turns by the keys."),
                            about=dict(type="string", enum=["mass", "pelvis"], description="What flies on the curve. Default mass, as in real life: the hips move against arms and legs that fold.")), 8,
                    "Free flight. startFrame is the last frame on the ground, endFrame the landing."),
    offsets=_list(_object(["part", "frames"], part=dict(type="string", enum=list(OFFSETS)),
                          frames=_number(1, 4, "integer")), 4,
                  "Let a part arrive 1 to 4 frames later. Contacts and hand targets keep their timing."),
    flow=_object(description="A clip begins and ends at rest. true for a piece out of a longer movement, such as a run that goes on, so that "
                             "it is under way in its first or last frame and joins without a hitch.",
                 start=dict(type="boolean"), end=dict(type="boolean")),
    layers=_object(
        breath=_object(amplitudeDegrees=_number(0, 5), periodSeconds=_number(1, 12)),
        phrasing=_number(0, 1, description="0 to 1, default 0. With tired, heavy or nervous style, vary effort between free keys and settle after sitting. Keeps authored times."),
        bracedSteps=dict(type="boolean", description="Try to clear a tread with one leg while both hands brace. Check keys.bracedSteps for the outcome. Default false."),
        panelReach=dict(type="boolean", description="Try to route a free hand around a hinged panel edge before and after contact. See keys.panelReach. Default false."),
        protectTouches=dict(type="boolean", description="Ease added sway, breathing and style on the trunk and reaching arm around hand windows "
                            "in taskChecks.bodyTouches, taskChecks.touches or surfaceChecks. Default false. Keeps authored targets. Check the measured contact."),
        lapFit=dict(enum=[False, "left", "right", "both"], description="One or both palms on the same-side thigh through the last second of a stable sit. Use world hand positions, palm down and no wrist angles. Keeps finger poses and hand targets unless combined with seatFit linkedHands. See keys.lapFit."),
        seatFit=dict(enum=[False, True, "linkedHands"], description="Adjust a terminal sit on a level soft box. True keeps explicit hand targets. linkedHands also permits free hand edits. See keys.seatFit."),
        passageFit=dict(type="boolean", description="With taskChecks.passages, try a shoulder turn and small hip shifts on a standalone walk. "
                         "Default false. keys.passageFit lists retained edits, including generated step poses. The checks alone never edit a motion."),
        reachLean=dict(type="boolean", description="false keeps the trunk as written where a hand falls short. Otherwise it turns on up to 25 degrees. See keys.reachLean."),
        upright=dict(type="boolean", description="false keeps a pelvis at the written 0.985 to 1.0075 instead of 1.008. See keys.upright."),
        settle=dict(type="boolean", description="Small damped follow-through where a movement stops."), alive=motion_alive.ALIVE),
    style=motion_alive.STYLE, tempo=motion_timeline.TEMPO, chains=motion_chains.SCHEMA, face=motion_face.SCHEMA,
    speech=dict(motion_timeline.SPEECH, properties=dict(motion_timeline.SPEECH["properties"], gestures=motion_speech.GESTURES, listeners=motion_speech.LISTENERS, heard=motion_speech.HEARD, mouth=motion_face.MOUTH)),
    surface=dict(type="boolean", description="Default true: a hand placed in pelvis or chest space that would end inside the "
                                             "trunk is put on its skin, and the elbow turns the forearm out of it. result.keys.surface says "
                                             "by how much. false takes every place as written. Places in the world or on an object always count."),
    characterScale=_number(.4, 2.5, description="Leg length of the target character relative to the reference, from "
                                                "motion_editor_inspect or an import result. Default 1. Positions stay in real metres of the scene."),
    groundMetres=_number(-1000, 1000, description="Height of the floor. Default 0."),
    blender=dict(type="boolean", description="Default false. true adds full.blend and source.fbx, which Blender "
                                             "and Godot imports need."),
    unreal=dict(type="boolean", description="Default false. true adds the UE bundle."),
    glb=dict(type="boolean", description="Default false. true adds motion.glb with a skinned figure and the objects, for Godot, Unity, three.js and Blender."),
    between=dict(type="object"),                               # motion_between.SCHEMA, below
    draft=dict(type="boolean", description="true solves once and stops: a first look at poses and timing within seconds. A draft never passes. Leave it out for the take."),
    rootMotion=dict(type="string", enum=["travel", "inPlace", "pelvis"], description="UE only."))
DESCRIPTION = ("Author full skeleton motion at 30 fps with key poses, contacts and moving objects. "
               "Start with one hand: {\"poses\":[{\"frame\":0,\"way\":\"auto\"},{\"frame\":45,\"rightHand\":[-0.2,0.1,0.4]},{\"frame\":60,\"rightHand\":[-0.2,0.1,0.4]},"
               "{\"frame\":110,\"rightHand\":{\"relax\":true}}]}. way auto bends, squats, kneels, steps and turns for it. Leave out pelvis, spine, feet. "
               "Kits have named places for cars, doors, chairs, ladders. "
               "State props, steps and places in taskChecks, sliding contact in surfaceChecks. "
               "Poll kimodo_status. In result.keys check task, wayRequests, warnings, interaction, body, where. Look with kimodo_review. "
               "After a pass, between {text: what the person does} is optional.")


import motion_between_request  # noqa: E402
PROPERTIES["between"] = motion_between_request.SCHEMA


def explain(error):
    """One line a chat model can act on, instead of a schema dump."""
    while error.context:
        # Of several allowed forms, the one that was meant: an object does not want to be one of the names.
        others = {e.relative_schema_path[0] for e in error.context if e.validator == "type" and not e.relative_path}
        meant = [e for e in error.context if e.relative_schema_path[0] not in others]
        if not meant:
            break
        branch = meant[0].relative_schema_path[0]
        chosen = [e for e in meant if e.relative_schema_path[0] == branch]
        if len(chosen) > 1:
            return "\n".join(dict.fromkeys(map(explain, chosen)))
        error = chosen[0]
    path = ""
    for part in error.absolute_path:
        path += f"[{part}]" if isinstance(part, int) else ("." if path else "") + str(part)
    message, size = error.message, error.validator_value
    if error.validator == "pattern" and ".support[" in path:
        return f'{path} needs a body part, for example "right-foot@ground" or "right-hand@ground".'
    if error.validator == "oneOf" and not error.context:
        return f"{path or 'request'} matches two choices. Give only one."
    if path == "performers" and error.validator == "minProperties":
        return "Give performers.a and performers.b with poses or source, or use motion_keyframe for one person."
    if error.validator == "required":
        gone = ", ".join(name for name in size if name not in error.instance)
        message = f"{gone} is missing." + (
            ' Write the key poses you plan, {"poses": [{"frame": 0, "name": "stands"}, ...]}. motion_guide has recipes to start from.'
            if gone == "poses" else "")
    if error.validator == "anyOf" and all("type" in form for form in size):
        message = f"{error.instance!r} is not {' or '.join(str(form['type']) for form in size)}"
    if error.validator in ("maxItems", "minItems", "maxLength", "minLength"):
        message = (f"has {len(error.instance)} {'items' if 'Items' in error.validator else 'characters'}, "
                   f"{'at most' if error.validator.startswith('max') else 'at least'} {size}")
    if error.validator == "additionalProperties" and isinstance(error.instance, dict):
        allowed = error.schema.get("properties", {})
        extra = set(error.instance)-set(allowed)
        message = (f"Unknown field {', '.join(sorted(extra))}. " + (
            "Contacts of a pose are for motion_plan. Here they are windows beside poses: contacts: [{joint, object, startFrame, endFrame}]. "
            if "contacts" in extra and path.startswith("poses[") else "") + f"Allowed: {', '.join(allowed)}")
    return f"{path or 'request'}: {message[:300]}"


def timed(args):
    """Every pose with its frame: beats, counts and words worked out, repeated poses written out."""
    args = motion_sequence.expand(args)
    return motion_timeline.expand(motion_speech.read(motion_kit.positions(args))) if isinstance(args.get("poses"), list) else args


def prepared(args):
    """What a caller may leave to the engine, written out: beats and words as frames, repeated poses, places of a kit as numbers,
    what a hand does to a door, the gestures of a speech, and the life of a new clip.

    The stored request says it all, so an older one is read as it was meant then."""
    return acted(motion_kit.expand(timed(args))) if isinstance(args.get("poses"), list) else args


def acted(args):
    """The gestures of a speech among the poses, and the life and the face of a clip that says nothing about them."""
    args = motion_speech.perform(meant(args))
    if "base" not in args:
        switches = {"bracedSteps", "panelReach"} if motion_rules.rule() >= 24 else {"bracedSteps"}
        if motion_rules.rule() >= 27:
            switches.add("passageFit")
        if motion_rules.rule() >= 46:
            switches.add("seatFit")
        if motion_rules.rule() >= 54:
            switches.add("lapFit")
        if motion_rules.rule() >= 31:
            switches.add("protectTouches")
        if motion_rules.rule() >= 64:
            switches |= {"upright", "reachLean"}
        if motion_rules.rule() >= 21 and args.get("layers") and args["layers"].keys() <= switches:
            args = dict(args, layers=dict(alive=.6, **args["layers"]))
        args = dict(dict(layers=dict(alive=.6)), **args)
        if args["layers"].get("alive"):
            args.setdefault("face", True)
    return args


def meant(args, stored=None):
    """Record angle semantics on submission. When fitting a saved job, keep each borrowed pose's stored choice."""
    saved = {row["frame"]: row["pose"].get("degrees", "added") for row in stored.get("poses", ()) if "source" in row.get("pose", {})} if stored else {}
    usual = stored.get("base", {}).get("degrees", "added") if stored else "written"
    if "base" in args:
        usual = args["base"].get("degrees", usual)
        args = dict(args, base=dict(args["base"], degrees=usual))
    poses = []
    for row in args["poses"]:
        pose = row.get("pose", {})
        if "source" in pose and "degrees" not in pose and (row.get("spine") or row.get("head", {}).keys()-{"lookAt"} or any(
                {"wristDegrees", "wristSideDegrees"} & row.get(hand, {}).keys() for hand in ("leftHand", "rightHand"))):
            row = dict(row, pose=dict(pose, degrees=saved.get(row["frame"], usual)))
        poses.append(row)
    return dict(args, poses=poses)


def sources(args):
    """Every declared file, in receipt order. Called before validation on untrusted arguments."""
    names = []
    if isinstance(args.get("base"), dict) and "source" in args["base"]:
        names.append(args["base"]["source"])
    for row in args.get("poses", ()):
        pose = row.get("pose") if isinstance(row, dict) else None
        if isinstance(pose, dict) and "source" in pose:
            names.append(pose["source"])
    if isinstance(args.get("between"), dict) and "source" in args["between"]:
        names.append(args["between"]["source"])
    return names


def supports(row):
    """Part to place of one pose. A missing place counts as the same unnamed one."""
    return dict((*item.split("@", 1), "")[:2] for item in row.get("support", ()))


def shared(poses, i):
    """Supports that pose i and the next one keep in the same place."""
    here, there = supports(poses[i]), supports(poses[i+1])
    return {part: place for part, place in here.items() if there.get(part) == place}


def implied(args):
    """Pose pairs whose shared support asks a hand or foot to stay. An explicit contact always decides instead."""
    poses, objects = args["poses"], [row["name"] for row in args.get("objects", ())]
    gaits = list(args.get("gait", ()))
    for i in range(len(poses)-1):
        a, b = poses[i]["frame"], poses[i+1]["frame"]
        if gaits and gaits[0]["startFrame"] <= a < gaits[0]["endFrame"]:
            # A planned journey knows to the frame how long each foot lies flat.
            if a == gaits[0]["startFrame"]:
                yield from (dict(row, object="world") for row in gaits[0]["holds"] if not any(
                    c["joint"] == row["joint"] and c["startFrame"] < row["endFrame"] and row["startFrame"] < c["endFrame"]
                    for c in args.get("contacts", ())))
            if b >= gaits[0]["endFrame"]:
                gaits.pop(0)
            continue
        for part, place in shared(poses, i).items():
            foot = part.endswith("foot")
            if part not in LIMBS.values() or any(c["joint"] == part and c["startFrame"] <= b and a < c["endFrame"]
                                       for c in args.get("contacts", ())):
                continue
            if not foot or not any(f["startFrame"] < b and a < f["endFrame"] for f in args.get("ballistic", ())):
                yield dict(joint=part, startFrame=a, endFrame=b+1, object=place if place in objects else "world")


def sound(targets, contacts, reach):
    """Every asked place is met, and no limb gave up more than the tolerance anywhere, asked or not."""
    return (all(row["passed"] for row in (*targets, *contacts))
            and all(row["maxShortfallMetres"] <= TARGET for row in reach))


def fit(args):
    """The same scene seen by the reference skeleton. Importing multiplies the motion by the character's scale."""
    size = args.get("characterScale", 1.)
    if size == 1:
        return args

    def small(value):
        return [v/size for v in value]

    def limb(row):
        return dict(row, position=small(row["position"])) if "position" in row else row
    poses = []
    for pose in args["poses"]:
        pose = {k: limb(v) if k in LIMBS or k == "pelvis" else v for k, v in pose.items()}
        if not isinstance(pose.get("head", {}).get("lookAt", ""), str):        # The name of a partner's place has no size.
            pose["head"] = dict(pose["head"], lookAt=small(pose["head"]["lookAt"]))
        poses.append(pose)
    args = dict(args, poses=poses)
    if "objects" in args:
        args["objects"] = [dict(row, keys=[limb(key) for key in row.get("keys", ())], **(
            {"origin": small(row["origin"])} if "origin" in row else {})) for row in args["objects"]]
        if any("flights" in row for row in args["objects"]):
            args["fitted"] = size                   # What flies does so in real metres, see motion_flight.launch.
    if "groundMetres" in args:
        args["groundMetres"] = args["groundMetres"]/size
    if "partners" in args:
        # Tracks of others that a scene has put in.
        from motion_cast_solve import shrunk
        args = shrunk(args, size)
    return args


def length(args):
    """Output frames, or None while only the base clip knows."""
    if "frames" in args:
        return args["frames"]
    return None if "base" in args else args["poses"][-1]["frame"]+1


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _ordered(rows, where, frames, *, _require=_require):
    last = -1
    for i, row in enumerate(rows):
        frame = row["frame"]
        _require(frame > last, f"{where}[{i}].frame is {frame}. Frames must increase, the previous one is {last}.")
        _require(frames is None or frame < frames, f"{where}[{i}].frame is {frame} but the clip has {frames} frames "
                 f"(0 to {(frames or 1)-1}). Lower it or raise frames.")
        last = frame


def _windows(rows, where, frames, *, exclusive, _require=_require):
    for i, row in enumerate(rows):
        a, b = row["startFrame"], row["endFrame"]
        _require(b >= a+2, f"{where}[{i}] needs endFrame at least 2 after startFrame, got {a} to {b}.")
        limit = None if frames is None else frames if exclusive else frames-1
        _require(limit is None or b <= limit, f"{where}[{i}].endFrame is {b}, the largest allowed value is {limit}.")


def _grip(args, i, row, frames, *, _require=_require):
    """Who holds an object when, and that nothing else says where it is meanwhile."""
    where, held = f"objects[{i}]", row.get("held", [])
    _require(held or row.get("keys") or row.get("flights"), f"{where} needs keys that place it, held or flights.")
    _require(math.hypot(*row.get("points", (0, 1, 0))) > 1e-6, f"{where}.points must not be zero.")
    _windows(held, where+".held", frames, exclusive=True, _require=_require)
    for a, b in zip(held, held[1:]):
        _require(a["startFrame"] < b["startFrame"], f"{where}.held must be in the order of its frames, got {a['startFrame']} before {b['startFrame']}.")
        _require(a["endFrame"] <= b["startFrame"], f"{where}.held: frame {b['startFrame']} belongs to two holds. One part holds it at a time, the "
                 f"other hand goes onto it with space {row['name']!r}.")
    for hold in held:
        _require("snap" not in hold or ("points" in row or "hangs" in hold) and hold["joint"].endswith("hand"),
                 f"{where}.held with snap needs a hand and {where}.points, the way from the handle to the tip.")
        _require("hangs" not in hold or hold["joint"].endswith("hand") and "leanDegrees" not in hold,
                 f"{where}.held with hangs needs a hand, and no leanDegrees: its weight says how it points.")
    if not held:
        return
    _require("keys" in row or "origin" in row or held[0].get("snap"), f"{where} says nowhere where {row['name']!r} is before it is held. Give it keys or "
             "origin, or snap when a hand holds it.")
    first = held[0]["startFrame"]
    last = held[-1]["endFrame"]
    late = next((key["frame"] for key in row.get("keys", ()) if first < key["frame"] < last), None)
    _require(late is None, f"{where}.keys has frame {late}, but {held[0]['joint']} holds {row['name']!r} from frame {first} on. Until the last hold ends at {last} "
             "the body moves it. Keys from there on lead it further.")
    for j, pose in enumerate(args["poses"]):
        for hold in held:
            side = hold["joint"][:-5]
            if hold["joint"].endswith("hand") and hold["startFrame"] < pose["frame"] < hold["endFrame"]:
                _require(pose.get(side+"Hand", {}).get("space") != row["name"],
                         f"poses[{j}].{side}Hand.space is {row['name']!r}, which that hand holds from frame {hold['startFrame']} to {hold['endFrame']}. "
                         "Place the hand in world, chest or pelvis and give thumb. The object follows.")
        for side in ("left", "right"):
            _require(pose["frame"] <= first or pose.get(side+"Foot", {}).get("space") != row["name"],
                     f"poses[{j}].{side}Foot.space is {row['name']!r}, which the body carries from frame {first} on. Feet are placed before that is known. "
                     "Write the world position.")
    for j, touch in enumerate(args.get("contacts", ())):
        _require(touch.get("object") != row["name"] or all(
            touch["joint"] != hold["joint"] or touch["endFrame"] <= hold["startFrame"]+1 or touch["startFrame"] >= hold["endFrame"] for hold in held),
            f"contacts[{j}] pins {touch['joint']} to {row['name']!r}, which it holds in those frames. Leave the contact out, the object follows the hand.")
        _require(touch.get("object") != row["name"] or not touch["joint"].endswith("foot") or touch["endFrame"] <= first+1,
                 f"contacts[{j}] pins {touch['joint']} to {row['name']!r}, which the body carries from frame {first} on. Feet are placed before that is known.")


def _boxed(args):
    """A box of a thing in a hand is written around the place of the thing. One in the axes of the scene swings far off."""
    rows = {row["name"]: row for row in args.get("objects", ()) if any(hold["joint"].endswith("hand") for hold in row.get("held", ()))}
    if not any(box.get("object") in rows for box in args.get("obstacles", ())):
        return                                    # The solver takes long to load, and most requests need nothing of it here.
    import numpy as np
    from motion_solids import Solid
    from motion_throw import home_of
    for i, box in enumerate(args.get("obstacles", ())):
        if box.get("object") not in rows:
            continue
        row = rows[box["object"]]
        home = home_of(row)
        line = home+np.linspace(0., 1., 41)[:, None]*np.array(row.get("points", (0., 0., 0.)), float)
        gap = float(Solid(box).distance(line).min())
        _require(gap <= .3*args.get("characterScale", 1.), f"obstacles[{i}] {box['name']!r} moves with {row['name']!r} but lies {gap:.2f} m beside it, and would swing around "
                 f"at that distance. Write it where the thing stands at 0 degrees in its first place: the handle is at {home.round(2).tolist()}" +
                 (f" and the tip at {line[-1].round(2).tolist()}." if "points" in row else ". If it hangs from the hand, write hangs in its hold and the box below the handle. On a long chain also give points from the handle to it."))


def _crossed_hands(args):
    """Each hand cannot wait for the place of the other."""
    if len({hold["joint"] for row in args.get("objects", ()) for hold in row.get("held", ()) if hold["joint"].endswith("hand")}) < 2:
        return
    from motion_throw import waits
    # One after the other is a hand-over. Only both at the same time has no beginning.
    lives = {side: [(a, b) for a, b, _, frame in waits(args, side, other) if frame < b] for side, other in (("left", "right"), ("right", "left"))}
    _require(not any(a < d and c < b for a, b in lives["left"] for c, d in lives["right"]),
             "The left hand is placed on what the right one holds and the right hand on what the left one holds. Give one of them its place in world or chest.")


def relative(args):
    return any("by" in pose.get(key, {}) for pose in args["poses"] for key in (*LIMBS, "pelvis"))


def _grip_offsets(args):
    return any("gripOffsetMetres" in h or "gripApproach" in h for obj in args.get("objects", ()) for h in obj.get("held", ()))


def _palm_pose(args):
    return any("palmPose" in h for obj in args.get("objects", ()) for h in obj.get("held", ()))


def limb_controls(poses, _require):
    """Check independent control conflicts even when another field failed the schema."""
    for i, pose in enumerate(poses):
        if not isinstance(pose, dict):
            continue
        for key in LIMBS:
            limb = pose.get(key)
            if not isinstance(limb, dict):
                continue
            aimed = "thumb" if "thumb" in limb else "a palm direction" if isinstance(limb.get("palm"), list) else None
            _require(aimed is None or not {"wristDegrees", "wristSideDegrees"} & limb.keys(),
                     f"poses[{i}].{key} takes {aimed} or wrist degrees, not both. {'thumb' if aimed == 'thumb' else 'It'} works the wrist itself.")


def validate(args, frames=None):
    """Refuse contradictions before a job exists. Reach problems are measured and reported later."""
    if "versions" in args:
        import motion_versions
        motion_versions.validate(args)
    args = motion_kit.expand(motion_sequence.expand(args))
    frames = length(args) if frames is None else frames
    faults = []

    def _require(condition, message):
        if not condition:
            faults.append(message)

    def check(function, *values, **options):
        try:
            function(*values, **options)
        except ValueError as error:
            faults.append(str(error))

    check(motion_surface_check.validate, args, frames)
    check(motion_task.validate, args, frames)
    if "between" in args:
        import motion_between_request
        check(motion_between_request.validate, args, frames)
    if _palm_pose(args):
        _require(motion_rules.rule() >= 44, "objects.held.palmPose requires rules 44 or later.")
        import motion_palm_pose
        check(motion_palm_pose.validate, args, frames)
    if "protectTouches" in args.get("layers", {}):
        _require(motion_rules.rule() >= 31 and type(args["layers"]["protectTouches"]) is bool,
                 "Use boolean layers.protectTouches under rules 31 or later.")
        _require(not args["layers"]["protectTouches"] or any(motion_alive.hand_windows(args)),
                 "layers.protectTouches needs a hand window in taskChecks.bodyTouches, taskChecks.touches or surfaceChecks.")
    if "lapFit" in args.get("layers", {}) or "lapFitReport" in args:
        side = args.get("layers", {}).get("lapFit")
        _require(motion_rules.rule() >= 54 and (side is False or side in ("left", "right", "both")),
                 "Use left, right, both or false for layers.lapFit under rules 54 or later.")
        seat = args["layers"].get("seatFit")
        _require(not side or not args.get("draft") and (not seat or motion_rules.rule() >= 58 and seat == "linkedHands"),
                 "Use a full take. Combining lapFit with seatFit requires linkedHands and rules 58 or later.")
        _require(not {"lapFitReport", "seatFitReport", "pelvisShift", "_panelReach", "eased"} & args.keys(),
                 "Remove internal hand traces and use layers.lapFit.")
    if "seatFit" in args.get("layers", {}) or "seatFitReport" in args:
        mode = args.get("layers", {}).get("seatFit")
        _require(motion_rules.rule() >= 46 and (type(mode) is bool or mode == "linkedHands"),
                 "Use true, false or linkedHands for layers.seatFit under rules 46 or later.")
        _require(not mode or not args.get("draft"), "Use a full take for a seat fit.")
        _require(not {"seatFitReport", "pelvisShift", "_panelReach", "eased"} & args.keys(),
                 "Remove internal seat traces and use layers.seatFit.")
    if "passageFit" in args.get("layers", {}):
        _require(motion_rules.rule() >= 27 and type(args["layers"]["passageFit"]) is bool,
                 "Use boolean layers.passageFit under rules 27 or later.")
        _require(not args["layers"]["passageFit"] or args.get("taskChecks", {}).get("passages") and not args.get("draft"),
                 "layers.passageFit needs taskChecks.passages and a full take. Remove draft.")
    if "panelReach" in args.get("layers", {}):
        _require(motion_rules.rule() >= 24 and type(args["layers"]["panelReach"]) is bool,
                 "Use boolean layers.panelReach under rules 24 or later.")
        _require(not args["layers"]["panelReach"] or not args.get("draft"),
                 "layers.panelReach needs a full take. Remove draft.")
    if "bracedSteps" in args.get("layers", {}):
        _require(motion_rules.rule() >= 21 and type(args["layers"]["bracedSteps"]) is bool,
                 "Use boolean layers.bracedSteps under rules 21 or later.")
        _require(not args["layers"]["bracedSteps"] or not args.get("draft"),
                 "layers.bracedSteps needs a full take. Remove draft.")
    if "phrasing" in args.get("layers", {}):
        share = args["layers"]["phrasing"]
        _require(motion_rules.rule() >= 18 and type(share) in (float, int) and 0 <= share <= 1,
                 "Use layers.phrasing from 0 to 1 under rules 18 or later.")
        _require(not share or any(args.get("style", {}).get(k) for k in ("tired", "heavy", "nervous")),
                 "layers.phrasing needs tired, heavy or nervous in style.")
    if "surfaceFit" in args:
        _require(motion_rules.rule() >= 11 and (args["surfaceFit"] in ("suggest", "insert") or
                 args["surfaceFit"] == "palm" and motion_rules.rule() >= 14),
                 "Use surfaceFit suggest or insert under rules 11 or later, palm under rules 14 or later.")
        _require(args.get("surfaceChecks") and not args.get("draft"), "surfaceFit needs surfaceChecks and a full take. Remove draft.")
    if "graspFit" in args:
        _require(motion_rules.rule() >= 16 and (args["graspFit"] == "suggest" or
                 args["graspFit"] == "offset" and motion_rules.rule() >= 17 or
                 args["graspFit"] == "pinch" and motion_rules.rule() >= 59 or
                 args["graspFit"] in ("pickup", "draw", "restage", "delayLift") and motion_rules.rule() >= 56) and not args.get("draft"),
                 "Use graspFit suggest under rules 16 or later, offset under rules 17 or later, pickup, delayLift, draw or restage under rules 56 or later, pinch under rules 59 or later. Remove draft.")
    ground = args.get("groundMetres", 0.)
    asked = [name for name in ("unreal", "blender", "glb") if args.get("draft") and args.get(name)]
    _require(not asked, f"draft is only for looking at poses and timing. Leave out {', '.join(asked)}, and ask for it with the take.")
    _require(frames is None or frames >= 2, "frames must be at least 2. Add a later pose or set frames.")
    objects = args.get("objects", [])
    names = [row["name"] for row in objects]
    for i, row in enumerate(objects):
        _require(row["name"] not in SPACES and names.count(row["name"]) == 1,
                 f"objects[{i}].name {row['name']!r} is reserved or used twice.")
        _require(math.hypot(*row.get("axis", (0, 1, 0))) > 1e-6, f"objects[{i}].axis must not be zero.")
        _ordered(row.get("keys", ()), f"objects[{i}].keys", frames, _require=_require)
        for j, key in enumerate(row.get("keys", ())):
            _require("degrees" in key or "position" in key, f"objects[{i}].keys[{j}] needs degrees or position.")
        _grip(args, i, row, frames, _require=_require)
    known = ", ".join(names) or "none"
    poses = args["poses"]
    _ordered(poses, "poses", frames, _require=_require)
    limb_controls(poses, _require)
    if relative(args):
        from motion_slips import check_edits
        check(check_edits, args)
    for i, row in enumerate(poses):
        where = f"poses[{i}]"
        _require("steps" not in row or row.get("move") in ("walk", "turn", "run"), f"{where}.steps counts footfalls and needs move walk, turn or run on the same pose.")
        pose, head, pelvis = row.get("pose"), row.get("head", {}), row.get("pelvis", {})
        if pose is not None:
            _require(("preset" in pose) != ("source" in pose), f"{where}.pose needs either preset or source.")
            _require("source" in pose or not {"frame", "bodyPart", "place"} & pose.keys(),
                     f"{where}.pose.frame, bodyPart and place belong to source, not to a preset.")
            _require("source" in pose or "degrees" not in pose, f"{where}.pose.degrees belongs to source. Degrees beside a preset are added to it.")
            _require(not pose.get("place") or pose.get("bodyPart", "fullbody") == "fullbody", f"{where}.pose.place needs the whole body. Leave bodyPart out.")
            _require("source" not in pose or npz(pose["source"]),
                     f"{where}.pose.source must be a Kimodo NPZ.")
        _require("lookAt" not in head or head.keys() <= {"lookAt", "rollDegrees"}, f"{where}.head takes lookAt or angles, not both.")
        _require(not isinstance(head.get("lookAt"), str) or head["lookAt"] in names, f"{where}.head.lookAt is {head.get('lookAt')!r}. Write [x,y,z] or an object name ({', '.join(names) or 'none'}).")
        _require("position" not in pelvis or pelvis["position"][1] > ground,
                 f"{where}.pelvis.position y is {pelvis.get('position', [0, 0])[1]}, at or below the floor. "
                 "Y is up, standing height is about 1.008.")
        for key in LIMBS:
            limb = row.get(key)
            if limb is None:
                continue
            _require(limb, f"{where}.{key} is empty. Give position, or leave it out.")
            extra = sorted({"space", "swivelDegrees", "palm", "thumb", "yawDegrees", "pitchDegrees", "wristDegrees", "wristSideDegrees"} & limb.keys())
            _require("position" in limb or not extra, f"{where}.{key}.{(extra or [''])[0]} needs position.")
            _require("relax" not in limb or "position" not in limb, f"{where}.{key} takes relax or position, not both.")
            _require("thumb" not in limb or math.hypot(*limb["thumb"]) > 1e-6, f"{where}.{key}.thumb must not be zero.")
            _require("thumb" in limb or not isinstance(limb.get("palm"), list) or math.hypot(*limb["palm"]) > 1e-6, f"{where}.{key}.palm must not be zero.")
            space = limb.get("space", "world")
            _require(space in SPACES or space in names,
                     f"{where}.{key}.space is {space!r}. Use world, pelvis, chest or an object name ({known}).")
            _require(not key.endswith("Foot") or space in SPACES[1:] or TIPS[0] <= limb.get("pitchDegrees", 0) <= TIPS[1],
                     f"{where}.{key}.pitchDegrees is {limb.get('pitchDegrees')}, allowed are {TIPS[0]} to {TIPS[1]}. "
                     "For a foot in the air of a body that rolls over, use space pelvis.")
    check(_crossed_hands, args)
    contacts = args.get("contacts", [])
    _windows(contacts, "contacts", frames, exclusive=True, _require=_require)
    _windows(args.get("ballistic", []), "ballistic", frames, exclusive=False, _require=_require)
    flights = sorted((row["startFrame"], row["endFrame"]) for row in args.get("ballistic", []))
    _require(all(a[1] < b[0]+1 for a, b in zip(flights, flights[1:])), "ballistic windows overlap.")
    for i, row in enumerate(contacts):
        _require("object" not in row or row["object"] in names,
                 f"contacts[{i}].object is {row.get('object')!r}. Known objects: {known}.")
        for j, other in enumerate(contacts[:i]):
            _require(row["joint"] != other["joint"] or row["startFrame"] >= other["endFrame"]
                     or other["startFrame"] >= row["endFrame"],
                     f"contacts[{i}] overlaps contacts[{j}] on {row['joint']}.")
        if row["joint"].endswith("foot") and "object" not in row:
            for a, b in flights:
                _require(row["endFrame"] <= a+1 or row["startFrame"] >= b,
                         f"contacts[{i}] holds {row['joint']} on the ground during the flight {a} to {b}. "
                         f"End it at {a+1} or start it at {b}.")
    check(motion_hits.validate, args, frames)
    check(motion_throw.validate, args, frames)
    check(motion_readback.validate, args.get("obstacles", ()), names)
    if not faults:  # Solid geometry depends on valid objects, holds and shapes.
        check(_boxed, args)
    parts = [row["part"] for row in args.get("offsets", [])]
    _require(len(parts) == len(set(parts)), "offsets names the same part twice.")
    _require("base" not in args or not any("way" in row for row in poses), "way chooses the body of a new motion. With base write pelvis or spine yourself.")
    base = args.get("base", {})
    _require(base.get("startFrame", 0) < base.get("endFrame", 9600), "base.endFrame must be after startFrame.")
    check(motion_timeline.check, args)
    if _grip_offsets(args):
        _require(motion_rules.rule() >= 17 and not args.get("draft"), "gripOffsetMetres needs a full take under rules 17 or later.")
        for obj in objects:
            for hold in obj.get("held", ()):
                if "gripApproach" in hold:
                    _require(motion_rules.rule() >= 59 and hold["gripApproach"] == "pinch" and "gripOffsetMetres" in hold,
                             "gripApproach pinch needs gripOffsetMetres on the same hold under rules 59 or later.")
                if "gripOffsetMetres" in hold:
                    delta = hold["gripOffsetMetres"]
                    _require(isinstance(delta, list) and len(delta) == 3 and all(type(v) in (int, float) and math.isfinite(v) for v in delta)
                             and math.hypot(*delta) <= .02+1.e-12, "gripOffsetMetres needs three local coordinates within 0.02 m.")
        import motion_grasp_offset
        check(motion_grasp_offset.validate, args)
    check(motion_face.validate, args)
    if "chains" in args:
        check(motion_chains.validate, args["chains"])
    if faults:
        raise ValueError("\n".join(dict.fromkeys(faults)))


def pins(name, args, frames):
    """Fullbody pins at the key frames, with segment lengths that cover exactly this clip."""
    if frames < 30:
        return [], []
    count = math.ceil(frames/300)
    share = [frames//count + (i < frames % count) for i in range(count)]
    seconds = [math.ceil(n/30*1e4)/1e4 for n in share]
    return ([dict(source=f"jobs/{name}/motion.npz", type="fullbody", frames=[row["frame"] for row in args["poses"] if "auto" not in row])],
            [dict(text="", seconds=s) for s in seconds])


def fewer(rows, args, tracks, sk):
    """The same pins farther apart, so that the model has room between them: dense where the motion is fast, and rather where something is taken or let go."""
    # A contact ends after its last pose, a thing in the hand often with the pose that lets it go.
    touched = [f for c in (*args.get("contacts", ()), *(hold for thing in args.get("objects", ()) for hold in thing.get("held", ()))) for f in (c["startFrame"], c["endFrame"]-1, c["endFrame"])]
    fast = motion_pins.fast_parts(tracks, list(sk.bone_order_names), args.get("characterScale", 1.)) if rows else ()
    return [dict(row, frames=motion_pins.spread(row["frames"], fast, touched)) for row in rows]


def chosen(args, *, told=True, feedback=None, _retry=True):
    """The request with the body wherever a pose leaves it to the engine by `way`, and what a body would do in the other places. That is asked once, before
    any step is planned. told=False: only what the poses ask for, while a change is tried."""
    if motion_rules.rule() >= 64 and args.get("objects"):
        import motion_own_times
        args = motion_own_times.wait(args)
    if motion_rules.rule() < 8 or "base" in args or not told and not any("way" in pose for pose in args["poses"]):
        return args, None
    import motion_ways
    small, own, auto, known = fit(args), [], False, False
    mine = {row["frame"] for row in motion_speech.aside(small["poses"])[0]}
    for row in small["poses"]:
        auto = auto or row.get("way") == "auto"
        if row["frame"] in mine:                               # What a pose on a walk says holds behind the walk, too.
            own.append(dict(row, way="auto") if auto and not known and "way" not in row else row)
            known = known or own[-1].get("way") == "auto"
    options = {}
    if feedback is not None and motion_rules.rule() >= 10 and any("way" in row for row in small["poses"]):
        options = dict(feedback=feedback, requested=small["poses"])
    rows = motion_ways.advise(dict(small, poses=own), args.get("characterScale", 1.), **options)
    if _retry and rows and any("delayFrames" in row for row in rows):
        import motion_way_walk
        if later := motion_way_walk.retime(args, rows, feedback):
            return later
    if rows and motion_rules.rule() >= 11:
        import motion_way_path
        rows = motion_way_path.guard(args, rows, feedback)
    return (motion_ways.fill(args, rows), rows) if rows else (args, None)


STANDING, ABOUT = 1.008, (.985, 1.0075)        # pelvis heights of the reference person: who stands upright, and what requests write for it


def upright(args):
    """The request in reference size with the height of people who stand upright. The manual used to say 1.0 for it, which bends the knees by 17 degrees, and
    agents write .985 to 1.0. uprightReport tells where. Who stands has both feet on the ground and does not bend over. In steps that somebody wrote foot by foot
    the other foot would come off, and both ends of a turn on the spot keep their height, or the body bobs between its short steps.
    A stand of the engine is one, too: a preset, or a first pose that says nothing of the pelvis. In an edit of a clip only the preset is. Its row gets `standing`, metres above the ground. Every
    raised row says in `lifted` by how much, and where a planted foot needs it the solver takes that back. What the engine has put between the poses, as the weight that changes legs in a speech, goes up by as much as they do.
    A pelvis at a place of a kit counts like a written one. Only seat-approach and seat-stand, where somebody stands before a chair, have a height like that, and the seat
    of the pickup, 1.005: with pelvis@seat in support it stays, without it goes up by 3 mm."""
    based = "base" in args
    if motion_rules.rule() < 64 or args.get("layers", {}).get("upright") is False or based and not any("preset" in pose.get("pose", {}) for pose in args["poses"]):
        return args
    import motion_keys_solve as solver
    rows, ground, tilt, feet, parts, yaw, more, known = args["poses"], args.get("groundMetres", 0.), {}, {}, None, 0., {}, []
    flights = [(row["startFrame"], row["endFrame"]) for row in args.get("ballistic", ())]
    turns = [i for i, pose in enumerate(rows) if "turn" in (pose.get("move"), i and rows[i-1].get("move"))]
    for i, pose in enumerate(rows):
        pelvis, lent = pose.get("pelvis", {}), pose.get("pose", {} if i or based else dict(preset="stand"))
        if lent:
            tilt = {} if lent.get("preset") in ("stand", "relaxed") else dict(pitchDegrees=90.)
        if lent or rows[i-1].get("move"):
            feet = {}
        tilt = {**tilt, **{key: abs(row[key]) for row in (pelvis, pose.get("spine", {})) for key in ("pitchDegrees", "rollDegrees", "leanDegrees", "sideDegrees") if key in row}}
        yaw = pelvis.get("yawDegrees", yaw)
        parts = [part.split("@")[0] for part in pose["support"]] if "support" in pose else parts
        for side in ("left", "right"):
            if "position" in (foot := pose.get(side+"Foot", {})):
                feet = {s: place for s, place in feet.items() if s != side}
                if foot.get("space", "world") == "world":
                    feet[side] = foot["position"]
                elif side+"-foot@ground" not in pose.get("support", ()):
                    feet[side] = 0., math.inf, 0.               # Written from the body or on a thing. Nobody knows that it stands on the ground.
        high = (pelvis["position"][1]-ground if "position" in pelvis else solver.preset(lent["preset"])["height"] if "preset" in lent and "anchor" not in pelvis else 0.)
        if "auto" in pose or not ("position" in pelvis or "anchor" in pelvis or lent):
            continue
        known.append(i)
        if not ABOUT[0]-1e-6 <= high <= ABOUT[1]+1e-6:
            if not high or ABOUT[0]-.05 < high < ABOUT[0]:
                more[i] = 0.                                    # Nearly upright, or wherever a seat or a clip has it. Who crouches is on the way there anyhow.
            continue
        more[i] = 0.
        if (not (based and "position" in pelvis) and i not in turns and max(tilt.values(), default=0.) <= 20 and all(place[1]-ground < .03 for place in feet.values())
                and (parts is None or {"left-foot", "right-foot"} <= {*parts} and "pelvis" not in parts) and not any(a <= pose["frame"] <= b for a, b in flights)):
            (x, _, z), turn, leg = pelvis.get("position", (0., 0., 0.)), math.radians(yaw), .854
            # A leg that reaches to the side or ahead does not reach as far down.
            wide = max((math.hypot(x+s*.1*math.cos(turn)-feet[side][0], z-s*.1*math.sin(turn)-feet[side][2]) for side, s in (("left", 1), ("right", -1))
                        if side in feet and "position" in pelvis), default=0.)
            more[i] = max(0., STANDING-leg+math.sqrt(max(0., leg**2-max(0., wide-.03)**2))-high)
    # Next to a pose that keeps its height the body does not hop up. 5 cm a second is slower than breathing in.
    for order in (1, -1):
        for i, last in zip(known[::order][1:], known[::order]):
            if i in more and last in more:
                more[i] = min(more[i], more[last]+.05/30*abs(rows[i]["frame"]-rows[last]["frame"]))
    more = {i: up for i, up in more.items() if up > 1e-4}
    if not more:
        return args
    ups = [(rows[i]["frame"], more.get(i, 0.)) for i in known]

    def up_at(i):
        """By how much this pose goes up."""
        pose = rows[i]
        if "auto" not in pose:
            return more.get(i, 0.)
        before, after = (next((row for row in order if (row[0]-pose["frame"])*sign >= 0), None) for order, sign in ((ups[::-1], -1), (ups, 1)))
        if i in turns or "position" not in pose.get("pelvis", {}) or not before:
            return 0.
        (a, low), (b, top) = before, after or before
        return low+(top-low)*(pose["frame"]-a)/max(1, b-a)

    def raised(pose, up):
        pelvis = pose.get("pelvis", {})
        if "position" not in pelvis:
            return dict(pose, standing=round(solver.preset(pose.get("pose", {}).get("preset", "stand"))["height"]+up, 6), lifted=up)
        x, y, z = pelvis["position"]
        return dict(pose, pelvis=dict(pelvis, position=[x, round(y+up, 6), z]), lifted=up)
    poses = [raised(pose, up) if (up := up_at(i)) > 1e-4 else pose for i, pose in enumerate(rows)]
    args, size, wrote = dict(args, poses=poses), args.get("characterScale", 1.), [i for i in sorted(more) if "position" in rows[i].get("pelvis", {})]
    if not wrote:
        return args
    old, new = ([round(size*pick(row[i]["pelvis"]["position"][1]-ground for i in wrote), 4) for pick in (min, max)] for row in (rows, poses))
    return dict(args, uprightReport=dict(frames=[rows[i]["frame"] for i in wrote], writtenMetres=old, usedMetres=new, note=(
        f"Who stands has the pelvis at {new[1]} m here, not at {old[0]} m as written, which bends the knees. layers.upright false keeps the written height.")))


def walked(args, base, frames, *, loaded=None):
    """The request in reference size with its footsteps, the notes on them, and the poses it takes from clips."""
    import motion_keys_solve as solver
    args = fit(args)
    if motion_rules.rule() >= 64 and "_writtenTwists" in args:
        # The trunk pass supplies all three angles. Its gestures must not
        # claim the twist of a walk when they are merged back into the poses.
        way, quiet = motion_speech.aside(args["poses"])
        inside = {p["frame"] for p in quiet if any(a.get("move") == "walk" and a["frame"] < p["frame"] < b["frame"]
                                                    for a, b in zip(way, way[1:]))}
        args = dict(args, poses=[
            dict(p, spine={k: v for k, v in p["spine"].items() if k != "twistDegrees"})
            if "twistDegrees" in p.get("spine", {}) and p["frame"] not in args["_writtenTwists"]
            and (p["frame"] in inside or p["spine"]["twistDegrees"] == 0) else p
            for p in args["poses"]])
    own, gestures = motion_speech.aside(args["poses"])
    wrote = dict(args, poses=own) if gestures else args
    args = upright(wrote)

    def sources(request):
        if loaded is None:
            return solver.read_poses(request)
        return {i: loaded[row["frame"]] for i, row in enumerate(request["poses"]) if "source" in row.get("pose", {})}

    written = [p for p in gestures if "auto" not in p] if motion_rules.rule() >= 6 else []
    while True:
        sourced = sources(args)
        stepped, notes = motion_steps.expand(args, lambda: solver.scene(args, base, frames, sourced), written)
        if "pivot" not in stepped:
            break
        # Walking and turning apart from each other. Every turn is only split once, so this comes to an end.
        pivot = stepped["pivot"]
        if motion_rules.rule() >= 64:
            i = next(i for i, row in enumerate(wrote["poses"]) if row["frame"] == pivot["start"])
            x, _, z = pivot["pose"]["pelvis"]["position"]
            high = sum(row["pelvis"]["position"][1] for row in wrote["poses"][i:i+2])/2
            pivot = dict(pivot, pose=dict(pivot["pose"], pelvis=dict(pivot["pose"]["pelvis"], position=[x, high, z])))
        wrote = motion_steps.pivoted(wrote, pivot)
        args = upright(wrote)
    if "_approaches" in stepped:
        import motion_way_walk
        motion_way_walk.swings(stepped)
    turns = {}
    if motion_rules.rule() >= 64 and gestures:
        # Merge after among(), so a generated twist cannot be mistaken for
        # an authored one and cancel the other turns of this walk.
        turns = {p["frame"]: p["spine"] for p in stepped["poses"] if "auto" in p and p.get("spine", {}).keys() == {"twistDegrees"}}
    stepped = motion_idle.hanging(motion_speech.among(stepped, gestures), frames)
    at = {row["frame"]: i for i, row in enumerate(stepped["poses"])}
    for gesture in written:
        # A landing and a hand key can share one frame. Measure only the part that was written.
        row = stepped["poses"][at[gesture["frame"]]]
        if "spine" in gesture and row["frame"] in turns:
            row["spine"] = {**turns[row["frame"]], **gesture["spine"]}
        if "auto" in row:
            row["gesture"] = gesture
    return stepped, notes, {at[args["poses"][i]["frame"]]: pose for i, pose in sourced.items()}


def leaning(args, leans):
    """The same request with how far each held thing leans in the fist, as the solver found it."""
    if not leans:
        return args
    known = {(row["object"], row["startFrame"]): row["lean"] for row in leans}
    return dict(args, objects=[dict(row, held=[
        dict(hold, lean=known[row["name"], hold["startFrame"]]) if (row["name"], hold["startFrame"]) in known else hold
        for hold in row["held"]]) if "held" in row else row for row in args["objects"]])


def known_leans(args, stated, tracks, sk):
    """The leans a report claims, if a fist can do them where the request asks for a direction. Targets measure what came of them."""
    import motion_keys_solve as solver
    known = [(thing["name"], hold["startFrame"]) for thing in args.get("objects", ()) if "points" in thing for hold in thing.get("held", ())]
    rows = stated.get("leans", [])
    _require(all((row["object"], row["startFrame"]) in known for row in rows), "Leans does not match the delivered motion")
    # A lean follows from how the hand is turned, so the file tells it. Where things are given in the space of one that is carried,
    # the last round of the solver leaves a little.
    claimed = leaning(args, rows)
    spaces = solver.object_tracks(claimed.get("objects", ()), len(tracks["root_positions"]), solver.carried_by(tracks, sk))
    spaces["pelvis"], spaces["chest"] = (tracks["global_rot_mats"][:, 0],), (tracks["global_rot_mats"][:, 3],)
    carried = {row["name"] for row in args.get("objects", ()) if "held" in row}
    loose = {p["frame"] for p in args["poses"] for hand in ("leftHand", "rightHand") if p.get(hand, {}).get("space") in carried}
    for side in solver.SIDES:
        turned = tracks["global_rot_mats"][:, solver.SIDES[side]["arm"][3]]
        for hold, lean in solver.leans_at(claimed, side, turned, spaces.get):
            # None at all is said of a thing that lies across the hand, and then it is rebuilt and measured like that.
            _require("lean" in hold and (not hold["lean"] or len(hold["lean"]) == len(lean) and all(
                a[0] == b[0] and abs(a[1]-b[1]) < (5. if a[0] in loose else .5) for a, b in zip(hold["lean"], lean))), "Leans does not match the delivered motion")
    return rows


def surface_advice(original, keys):
    if motion_rules.rule() >= 30:
        import motion_scene_layout
        if tips := motion_scene_layout.advice(original):
            keys["sceneNotes"] = tips
    if _grip_offsets(original):
        keys["gripOffsets"] = [dict(object=o["name"], joint=h["joint"], startFrame=h["startFrame"],
                                    endFrame=h["endFrame"], gripOffsetMetres=list(h["gripOffsetMetres"]),
                                    **({"gripApproach": h["gripApproach"]} if "gripApproach" in h else {}))
                               for o in original["objects"] for h in o.get("held", ()) if "gripOffsetMetres" in h]
    if "graspFit" in original:
        if motion_rules.rule() >= 56 and original["graspFit"] in ("pickup", "draw", "restage", "delayLift"):
            import motion_palm_fit
            keys["graspFit"] = motion_palm_fit.propose(original)
        elif original["graspFit"] == "pinch" and motion_rules.rule() >= 59:
            import motion_grasp_pinch
            keys["graspFit"] = motion_grasp_pinch.propose(original)
        elif original["graspFit"] == "offset":
            import motion_grasp_offset
            keys["graspFit"] = motion_grasp_offset.propose(original)
        else:
            import motion_grasp_fit
            keys["graspFit"] = motion_grasp_fit.propose(original)
    if "surfaceFit" in original:
        import motion_surface_fit
        rounds = 6 if any("solid" in window for window in original["surfaceChecks"]) else 4
        keys["surfaceFit"] = motion_surface_fit.propose(original, rounds=rounds, insert=original["surfaceFit"] == "insert")


def keyframe(job, args, progress, *, close=None):
    """Solve, measure the saved channels, then publish the same layout as motion_compose."""
    if "versions" in args:
        import motion_versions
        return motion_versions.make(job, args, progress)
    import numpy as np
    import torch
    from compose import FPS, ROOT_DROPPED, derive, export, skeleton
    from engine import arrays, timed
    from kimodo.exports.motion_io import save_kimodo_npz
    from motion_quality import evidence, motion_profile
    from plugin import save
    import motion_keys_solve as solver
    progress("reading key poses")
    asked = args
    args, native = motion_kit.expand(args), {}
    selection = {}
    base, clip = solver.read_base(args, native, selection=selection)
    frames = length(args) if base is None else args.get("frames", len(base[1]))
    _require(base is None or frames <= len(base[1]),
             f"base has {clip and clip['frames']} frames, frames asks for {frames}. A base is edited, not made longer. To go on after "
             "its end, key a new clip whose first pose is pose:{source, frame: its last one}, then join both with motion_compose. "
             "To use a part of it, give base.startFrame and base.endFrame.")
    cut = args.get("base", {}).get("startFrame", 0)
    if base is not None and args["poses"][-1]["frame"] >= frames and ("startFrame" in args["base"] or "endFrame" in args["base"]):
        raise ValueError(f"poses frame {args['poses'][-1]['frame']} lies outside the {frames} frames that base.startFrame and base.endFrame cut out. "
                         f"Frame 0 is frame {cut} of the source. To edit a detail and keep the whole clip, leave startFrame and endFrame out of base.")
    validate(args, frames)
    original, started = args, monotonic()
    feedback = []
    args, ways = chosen(args, feedback=feedback)
    if base is None and any("delayedFrom" in row for row in ways or ()):
        frames = length(args)
    sk, ground = skeleton(77), args.get("groundMetres", 0.)/args.get("characterScale", 1.)
    beside = bool(clip) and motion_carry.has(clip["source"])
    told = []
    old = motion_carry.faces([clip], [], frames, told) if beside and args.get("face") is not False else None
    written = original["poses"]                                    # The ways fill in what nobody wrote, and the summary says which is which.

    def made(args, name="motion.npz"):
        """The solved take of this request as a file, and what it reaches and misses. take.judge() goes on to the whole report, where nobody has yet."""
        stepped, notes, sourced = walked(args, base, frames)
        progress("solving bodies, hands and contacts")
        args, stepped, (r, p, contacts, detours, leans) = solved(args, stepped, base, frames, sourced, sk, progress)
        args, stepped = leaning(args, leans), leaning(stepped, leans)
        # An edit keeps the face and the loose parts of its base, unless it makes them anew.
        r = motion_face.calm(r, args) if beside and args.get("face") else r
        r, face = motion_face.act(r, p, args, sk, seen(args, r, p, sk))
        face = motion_face.over(old, face, args)
        if close:
            r, p, face = close(r, p, face)
        progress("rebuilding joint and contact tracks")
        motion = derive(r, p, sk, ground, torch.float32)
        labels = solver.contact_labels(stepped, {k: v.numpy() for k, v in motion.items()}, sk, contacts)
        if clip:
            labels = solver.kept_labels(labels, motion["posed_joints"].numpy(), clip, feet=sk if relative(args) else None)
        motion["foot_contacts"] = torch.as_tensor(labels, dtype=motion["foot_contacts"].dtype)
        kept = native and frames == len(base[1]) and np.allclose(p, base[1], rtol=0., atol=1e-6)
        if kept:
            motion.update({key: torch.from_numpy(track) for key, track in native.items()})
        with timed(progress, "exportMs"):
            save_kimodo_npz(str(job / name), motion)
        values, details, readout, rest = arrays(job / name), [], dict(written=written), []
        keys = (drafted(args, solver.replay(values, sk), sk, ways) if args.get("draft") else
                assess(args, stepped, notes, values, sk, base, sourced, detours, details, ways, selection=selection, readout=readout if "between" not in args else None,
                       rest=rest if motion_reach.wanted(args) else None))
        return SimpleNamespace(judge=lambda: rest and rest.pop()(), args=args, stepped=stepped, notes=notes, sourced=sourced, contacts=contacts, detours=detours, leans=leans, face=face, motion=motion, kept=kept,
                               values=values, keys=keys, details=details, readout=readout)
    import motion_reach
    take, lent = made(args), None
    if motion_reach.short(args, take.keys):
        if found := motion_reach.propose(args, sk):
            other = made(motion_reach.merged(args, found["poses"]), "reach.npz")
            if motion_reach.helped(take, other) and not motion_reach.sunk(*(solver.replay(one.values, sk) for one in (take, other)), args, sk):
                take, lent, original = other, found, motion_reach.kept(original, args, found["poses"])
                (job / "reach.npz").replace(job / "motion.npz")
            else:
                (job / "reach.npz").unlink()
    take.judge()
    args, stepped, notes, sourced, contacts, detours, leans = take.args, take.stepped, take.notes, take.sourced, take.contacts, take.detours, take.leans
    face, motion, kept, values, keys, details, readout = take.face, take.motion, take.kept, take.values, take.keys, take.details, take.readout
    if not args.get("draft"):
        if lent:
            keys[motion_reach.SWITCH] = lent
        if motion_rules.rule() >= 6 and (details or "ways" in keys):
            import motion_fixes
            loaded, seconds = {stepped["poses"][i]["frame"]: pose for i, pose in sourced.items()}, monotonic()-started
            # A seat proposal already has two full assessments. A skipped layer
            # must not suppress ordinary diagnostics or leave untried way edits.
            seat = stepped.get("seatFitReport") or stepped.get("lapFitReport", {})
            if motion_rules.rule() >= 58 and "lapFitReport" in stepped and not (seat.get("kept") or seat.get("attempts")):
                seat = stepped["lapFitReport"]
            if motion_rules.rule() >= 57:
                states = motion_fixes.review(original, keys, details, base, frames, sk, loaded=loaded, calm=beside,
                                             edits=bool(details and not (seat.get("kept") or seat.get("attempts"))))
                if states:
                    keys["repairTrials"] = states
            elif details and not (seat.get("kept") or seat.get("attempts")):
                motion_fixes.check(original, keys, details, base, frames, sk, seconds, loaded=loaded, calm=beside)
            if motion_rules.rule() < 57 and "ways" in keys:
                motion_fixes.ways(original, keys, details, base, frames, sk, seconds, loaded=loaded, calm=beside)
        keys["pins"], keys["segments"] = pins(job.name, args, frames)
        keys["fewerPins"] = fewer(keys["pins"], args, solver.replay(values, sk), sk)
        if leans:
            keys["leans"] = leans
        if "eased" in stepped:
            keys["eased"] = stepped["eased"]
        surface_advice(original, keys)
    drawing = []
    if args.get("between") and not args.get("draft"):
        import motion_between
        if motion_rules.rule() >= 64 and any(p.get("move") == "walk" for p in args["poses"]):
            args = dict(args, _writtenTwists=[p["frame"] for p in original["poses"] if "twistDegrees" in p.get("spine", {})])
        motion, values, keys, drawing = motion_between.perform(
            job, original, args, stepped, notes, sourced, detours, ways, motion, values, keys, details, contacts, sk, ground, progress, asked, feedback)
    if feedback:
        keys["wayRequests"] = feedback
    unreal = args.get("unreal", False)
    inputs = sorted({kind for _, _, kind in sourced.values()} | ({clip["input"]} if clip else set()))
    report = dict(skeleton=sk.name, joints=77, fps=FPS, frames=frames, clips=[clip] if clip else [], seams=[],
                  inputs=inputs,
                  rootMotion=args.get("rootMotion", "travel"), unreal=unreal,
                  metrics=evidence(values, sk, ground=ground, contact_source="authored_and_measured"),
                  profile=motion_profile(values, sk, FPS), keys=keys)
    readout.pop("written", None)
    report.update(readout)
    # First of all what the engine changed in the times that were written.
    moved = [row["why"] for row in ways or () if "delayedFrom" in row]+list(args.get("waits", ()))
    if "between" in args and not keys.get("draft"):
        # A between-pose pass can replace the motion after assessment. Read only the delivered tracks.
        import motion_landings
        import motion_summary
        from motion_around import of_request
        stage = of_request(args, solver.replay(values, sk), sk, keys.get("parts"))
        import motion_findings
        motion_findings.finished(report, args, stage, keys)
        if summary := motion_summary.measure(stage, keys, motion_landings.measure(stage), written):
            report["measured"] = summary
    if "measured" in report:
        import motion_ways
        report["measured"] = [*moved, *keys.get("supportNotes", ()), *motion_ways.with_trunk(report["measured"], ways), *([keys["idle"]] if "idle" in keys else [])]
    if hands := hand_windows(stepped, keys["contacts"], values, sk):
        report["hands"] = hands
    inherited, things = things_of_base(args, clip, values, sk, job)
    keys["warnings"] = inherited+keys["warnings"]
    if native and not kept:
        keys["warnings"].append(ROOT_DROPPED)
    if things:
        report["objects"] = things
    elif "objects" not in args and (job / "objects.json").is_file():
        report["solids"] = True
    report.update(extras(job, args, values, sk, face))
    if beside and "chains" not in args:
        report.update(motion_carry.along(job, [clip], [], values, sk, told, face=False))
    keys["warnings"] += told
    keys["warnings"] += drawing
    if heard := [*inherited, *([ROOT_DROPPED] if native and not kept else []), *told, *drawing]:
        keys["notes"] = heard                                  # What only this job can know: it is no measurement, so the check sets it aside.
    if "objects" in args:
        save(job / "objects.json", solver.object_report(args["objects"], frames, solver.carried_by(solver.replay(values, sk), sk, args.get("characterScale", 1.)), solver.motion_flight.floors(args)))
    export(job, motion, sk, report, progress, unreal=unreal, blender=args.get("blender", False))
    return report


def seen(args, r, p, sk):
    """Where the things are that a pose looks at by their name, in metres."""
    import motion_keys_solve as solver
    names = {row["head"]["lookAt"] for row in args["poses"] if isinstance(row.get("head", {}).get("lookAt"), str)}
    if not names:
        return {}
    turned, at = solver.forward(r, p, sk, solver.offsets_of(sk))
    tracks = dict(local_rot_mats=r, root_positions=p, posed_joints=at, global_rot_mats=turned)
    moving = solver.tracks_of(args, len(p), solver.carried_by(tracks, sk, args.get("characterScale", 1.)))
    return {name: moving[name][1] for name in names}


def extras(job, args, values, sk, face):
    """Loose parts and the face beside the motion, and what to say about them in the report."""
    import motion_keys_solve as solver
    from plugin import save
    found = {}
    if "chains" in args:
        document, found["chains"] = motion_chains.report(args["chains"], solver.replay(values, sk), sk, size=args.get("characterScale", 1.), ground=args.get("groundMetres", 0.))
        save(job / "chains.json", document)
    if face is not None:
        document, found["face"] = motion_face.document(face, len(values["root_positions"]))
        save(job / "face.json", document)
    return found


def bodies(stepped, found, base, frames, sourced, sk):
    """The solved tracks, and how many metres every hand and foot stays short of its place."""
    import motion_keys_solve as solver
    turned, at = solver.forward(found[0], found[1], sk, solver.offsets_of(sk))
    tracks = dict(local_rot_mats=found[0], root_positions=found[1], posed_joints=at, global_rot_mats=turned)
    trace = solver.trace(leaning(stepped, found[4]), base, frames, sourced, tracks, found[3])
    return tracks, {joint: short*stepped.get("characterScale", 1.) for joint, short in trace["clamps"].items()}


# How much of the life and the style is left where the body has no room, and how many frames around it, one attempt after the other.
YIELDS = (.45, 6), (.15, 6), (0., 6), (0., 45)


def crowded(now, eased, tracks, short, written, sk, frames, share, room, gait=(), plain=None):
    """`eased` with the frames in which life or style brings the body into an obstacle, a hand into the body, or a hand or foot
    out of reach of its place. The same rows again if there are none. short and written are the metres that each limb stays off, with
    the life and from the poses alone. plain are the tracks of the poses alone: what these do by themselves is no reason either."""
    import numpy as np
    from motion_keys_solve import ranges
    if plain is None:
        import motion_selfclip
        motion_selfclip.prefetch(tracks, sk, now)
    known = overlaps(now, plain, sk) if plain is not None else ()
    tight = [(row["startFrame"], row["endFrame"]) for row in overlaps(now, tracks, sk) if not row.get("seat") and not any(
        old["part"] == row["part"] and old["obstacle"] == row["obstacle"] and old["startFrame"] < row["endFrame"] and row["startFrame"] < old["endFrame"]
        and row["depthMetres"] < old["depthMetres"]+.01 for old in known)]
    texts, peaks = motion_readback.tangled(tracks, sk, planned=[(g["startFrame"], g["endFrame"]) for g in gait],
                                           before=None if plain is None else plain["posed_joints"], **sized(motion_readback.tangled, now))
    # Whatever makes a take fail, and what looks wrong on a hand. Life is no reason for either.
    tight += [(peak-3, peak+4) for text, peak in zip(texts, peaks) if text.endswith(motion_readback.FAILS) or " hand is " in text or "forearm is " in text or "the head" in text]
    tight += [(row["startFrame"], row["endFrame"]) for row in motion_readback.legs_through(tracks, sk, before=plain, **sized(motion_readback.legs_through, now))]
    for joint, row in short.items():
        own = written.get(joint, 0.*row)
        # A little more than the poses is let pass, but not where that little goes beyond the limit.
        tight += [(a, b) for a, b, _ in ranges(np.where((row > own+.2*PIN) | (row > TARGET) & (own <= TARGET), row, 0.), .8*PIN)]
    gain = motion_alive.relief(eased, frames)
    # What is left where nothing moves by itself any more is up to the author, or an elbow still follows from the poses before.
    tight = [(a, b) for a, b in tight if room > 6 or gain[max(0, a):b].max(initial=0.) > share+1e-6]
    return motion_alive.crowded(tight, eased, share, frames, room) if tight else eased


def plainly(stepped, frames, sourced, sk):
    """The tracks of the poses alone, without life and style, and what they stay short of."""
    import motion_keys_solve as solver
    plain = dict(stepped, eased=[dict(startFrame=0, endFrame=frames, share=0.)])
    return bodies(plain, solver.solve(plain, None, frames, sourced), None, frames, sourced, sk)


def joint_excess(tracks, sk):
    """Degrees over each limit, for both the clip edit and the key pose measurements."""
    import numpy as np
    import motion_feet
    import motion_interaction
    from motion_around import Stage
    past, _ = motion_feet.beyond(tracks["local_rot_mats"], sk)
    for (name, _), angles in motion_interaction.angles(Stage(tracks, sk)).items():
        low, high = motion_rules.JOINTS[name]["limit"]
        yield np.maximum(0., np.maximum(low-angles, angles-high))
    yield from past.T


def reach_windows(args, trace, frames):
    """Independent fades for missed placements. A relative shift leaves the clip's own path intact."""
    import numpy as np
    import motion_keys_solve as solver
    import motion_on_clip as clip
    size, fade = args.get("characterScale", 1.), args["base"].get("blendFrames", 10)
    busy = np.zeros(frames, bool)
    for span in (*args.get("ballistic", ()), *args.get("gait", ())):
        busy[span["startFrame"]:span["endFrame"]+1] = True
    poses = args["poses"]
    for i, pose in enumerate(poses):
        f = pose["frame"]
        if ("pelvis" in pose or "spine" in pose or "pelvis" in supports(pose)
                or "pose" in pose and pose["pose"].get("bodyPart", "fullbody") in ("fullbody", "upper-body")):
            busy[f] = True
        if i and "pelvis" in shared(poses, i-1):
            busy[poses[i-1]["frame"]:f+1] = True

    carried = {"pelvis", "chest", *(o["name"] for o in args.get("objects", ()) if "held" in o)}
    candidates = []
    for key, joint in LIMBS.items():
        if joint not in trace["clamps"]:
            continue
        short = trace["clamps"][joint]*size
        if round(float(short.max()), 4) <= TARGET:
            continue
        # Fade from authored placements and their holds. The hand's own fade is already part of the measured miss.
        placed = np.zeros(frames, bool)
        for p in poses:
            if "auto" not in p and "position" in p.get(key, {}) and p[key].get("space") not in carried:
                placed[p["frame"]] = True
        for hold in trace["contacts"]:
            span = slice(hold["startFrame"], hold["endFrame"])
            if hold["joint"] == joint and placed[span].any():
                placed[span] = True
        for a, b, peak in solver.ranges(short, .005):
            at = np.flatnonzero(placed[a:b])+a
            if len(at) and round(float(short[peak]), 4) > TARGET:
                candidates.append((short[peak], joint, int(at[0]), int(at[-1]), peak))

    shift, windows = np.zeros((frames, 3)), []
    for _, joint, first, last, peak in sorted(candidates, key=lambda row: -row[0]):
        lo, hi = max(0, first-fade), min(frames, last+fade+1)
        if not lo <= peak < hi or busy[lo:hi].any():
            continue
        delta = clip.hips_for(joint, trace["astray"][joint][peak])
        if np.min(trace["path"][first:last+1, 1])+delta[1] <= args.get("groundMetres", 0.):
            continue
        # As for Keys.rows, hold to an edge too near for a full fade.
        t = np.arange(lo, hi)
        weight = np.ones(len(t))
        if first >= fade:
            weight *= clip.ease((t-lo)/fade)
        if last+fade < frames:
            weight *= clip.ease((hi-1-t)/fade)
        shift[lo:hi] = weight[:, None]*delta
        busy[lo:hi] = True
        windows.append((joint, lo, hi))
    return shift, windows


def worse(args, sk, base, old, new, windows):
    """Compare both solves on the channels that will be saved."""
    import numpy as np
    import motion_feet as feet
    import motion_repose as edit
    import motion_keys_solve as solver
    size = args.get("characterScale", 1.)
    (before, first, one), (after, second, two) = old, new
    inside = np.zeros(len(before["root_positions"]), bool)
    for _, lo, hi in windows:
        inside[lo:hi] = True
    for name in ("local_rot_mats", "root_positions"):
        if not np.array_equal(before[name][~inside], after[name][~inside]):
            return "other frames change"
    for name, short in second["clamps"].items():
        if np.any(short*size > np.maximum(TARGET, first["clamps"].get(name, 0.)*size+.0001)):
            return "a reach gets worse"
    for part, field in (("targets", "errorMetres"), ("contacts", "maxDriftMetres")):
        if len(one[part]) != len(two[part]):
            return "contacts change"
        for a, b in zip(one[part], two[part]):
            if (a["passed"] and not b["passed"]) or b[field] > max(b["toleranceMetres"], a[field]+.0001):
                return "a target or hold is lost"
            if part == "contacts" and math.dist(a["anchor"], b["anchor"]) > a["toleranceMetres"]:
                return "a contact point moves"
    ground = [0., args.get("groundMetres", 0.)/size, 0.]
    legs = [feet.Legs(t["local_rot_mats"], t["root_positions"]-ground, sk) for t in (before, after)]

    def jump(p):
        return np.linalg.norm(np.diff(p, n=2, axis=0), axis=1)*solver.FPS

    for i, side in enumerate(("left", "right")):
        free = np.zeros(len(inside), bool)
        for joint, lo, hi in windows:
            if joint == side+"-foot":
                free[lo:hi] = True
        for start, end in feet.footing(legs[0], i):
            free[start:end] = False
        for a, b in zip(legs[0].places[i][1:], legs[1].places[i][1:]):
            if np.any(jump(b)-jump(a) > edit.BAD["jump"]):
                return "a leg would jerk"
        for a, b in zip(legs[0].places[i][2:], legs[1].places[i][2:]):
            if np.any(np.linalg.norm((b-a)[~free], axis=1)*size > .001):
                return "a foot leaves its track"
    ruler = feet._ruler(legs[0])
    for a, b, c in zip(feet.sliding(legs[0], ruler), feet.sliding(legs[1], ruler), feet.sliding(legs[1])):
        if b is None or c is None or (max(b, c)-a)*size > .001:
            return "the feet could slide"
    if any((b-a)[inside].max() > edit.BAD["joint"] for a, b in zip(joint_excess(before, sk), joint_excess(after, sk))):
        return "a joint bends too far"
    at = np.flatnonzero(inside)
    clip = solver.replay(dict(local_rot_mats=base[0][at], root_positions=base[1][at]), sk)
    if any((edit.beside(b-ground, sk.bone_order_names)-edit.beside(a-ground, sk.bone_order_names))*size > edit.BEYOND
           for a, b in zip(clip["posed_joints"], after["posed_joints"][inside])):
        return "the weight shifts too far"
    known = overlaps(leaning(args, one["leans"]), before, sk, limit=None)
    for hit in overlaps(leaning(args, two["leans"]), after, sk, limit=None):
        if not any(a["part"] == hit["part"] and a["obstacle"] == hit["obstacle"] and a["startFrame"] <= hit["startFrame"]
                   and hit["endFrame"] <= a["endFrame"] and a["depthMetres"] >= hit["depthMetres"] for a in known):
            return "an obstacle is in the way"
    if (motion_readback.legs_through(after, sk, before=before, scale=size)
            or motion_readback.pressed(after, sk, before=before, scale=size)[0]
            or motion_readback.sinks(before, after, sk, scale=size, ground=args.get("groundMetres", 0.))
            or any(t.endswith(motion_readback.FAILS) for t in motion_readback.tangled(after, sk, before=before["posed_joints"], scale=size)[0])):
        return "the body loses clearance"


def along(args, stepped, base, frames, sourced, sk, progress, found):
    """Try disjoint corrections together, keeping the first solve if any correction fails."""
    import numpy as np
    import motion_keys_solve as solver
    size = args.get("characterScale", 1.)

    def measured(request, result):
        data = dict(local_rot_mats=result[0].astype(np.float32), root_positions=result[1].astype(np.float32))
        tracks, request = solver.replay(data, sk), leaning(request, result[4])
        trace = solver.trace(request, base, frames, sourced, tracks, result[3])
        targets, contacts = solver.measure(request, data, sk, trace["contacts"], tracks, trace)
        return tracks, trace, dict(targets=targets, contacts=contacts, leans=result[4])

    old = measured(stepped, found)
    shift, windows = reach_windows(stepped, old[1], frames)
    if not windows:
        return args, stepped, found
    progress("giving the body room")
    trial = dict(stepped, pelvisShift=shift)
    again = solver.solve(trial, base, frames, sourced)
    new = measured(trial, again)
    distance = np.linalg.norm(new[0]["root_positions"]-old[0]["root_positions"], axis=1)*size
    notes, blocked = [], None
    for joint, lo, hi in windows:
        before, after = (float(v[1]["clamps"][joint][lo:hi].max())*size for v in (old, new))
        if after > TARGET:
            blocked = "the gain is too small"
        notes.append(dict(joint=joint, startFrame=lo, endFrame=hi, pelvisMetres=round(float(distance[lo:hi].max()), 4),
                          beforeMetres=round(before, 4), afterMetres=round(after, 4)))
    blocked = blocked or worse(args, sk, base, old, new, windows)
    for note in notes:
        note["kept"] = not blocked
        if blocked:
            note.update(blockedBy=blocked, triedPelvisMetres=note["pelvisMetres"], triedShortfallMetres=note["afterMetres"],
                        pelvisMetres=0., afterMetres=note["beforeMetres"])
    if len(notes) > 1:
        notes[0]["others"] = notes[1:]
    return args, dict(stepped if blocked else trial, along=notes[0]), found if blocked else again


def solved(args, stepped, base, frames, sourced, sk, progress):
    """Apply optional detail passes without changing the whole-body solve cache."""
    if relative(stepped) and any("head" in p or "spine" in p for p in stepped["poses"]):
        from motion_slips import two_edits
        return args, stepped, two_edits(stepped, base, frames)
    if (motion_rules.rule() >= 58 and args.get("layers", {}).get("lapFit") and
            args["layers"].get("seatFit") == "linkedHands"):
        import motion_geometry_cache
        motion_geometry_cache.reserve(seatFit=3, lapFit=4, oppositeHands=3)
    arms = None
    if (motion_rules.rule() >= 43 and base is None and stepped.get("obstacles") and not sourced
            and not any(stepped.get(k) for k in ("objects", "partners", "hovers", "speech", "rides", "tempo", "continues", "ballistic"))
            and not any(args.get("layers", {}).get(k) for k in ("bracedSteps", "panelReach", "passageFit", "phrasing"))
            and not _grip_offsets(args)):
        arms = {}
    if "_idlePoses" in stepped and motion_alive.wanted(args):
        # Keep the easing chosen for the working hand, feet and props.
        # Otherwise moving the idle arm can move a contact on the other side.
        import motion_keys_solve as solver
        written = dict(stepped, poses=stepped["_idlePoses"])
        for field in ("_idlePoses", "_idlePaths", "_idleFrom", "_idlePace", "idleReport"):
            del written[field]
        args, written, _ = _solved(args, written, base, frames, sourced, sk, progress)
        if "eased" in written:
            stepped = dict(stepped, eased=written["eased"])
        result = solver.solve(stepped, base, frames, sourced, soft_arms=arms)
    else:
        args, stepped, result = _solved(args, stepped, base, frames, sourced, sk, progress, soft_arms=arms)
    if arms:
        import motion_arm_clearance
        result = (motion_arm_clearance.finish(stepped, arms, sk, *result[:2]), *result[1:])
    if motion_rules.rule() >= 21 and args.get("layers", {}).get("bracedSteps"):
        import motion_braced_steps
        stepped, result = motion_braced_steps.select(args, stepped, base, frames, sourced, sk, result)
    if motion_rules.rule() >= 24 and args.get("layers", {}).get("panelReach"):
        import motion_panel_reach
        stepped, result = motion_panel_reach.select(args, stepped, base, frames, sourced, sk, result)
    if motion_rules.rule() >= 27 and args.get("layers", {}).get("passageFit"):
        import motion_passage_fit
        stepped, result = motion_passage_fit.select(args, stepped, base, frames, sourced, sk, result)
    if motion_rules.rule() >= 18 and args.get("layers", {}).get("phrasing"):
        import motion_phrasing
        r, p, report = motion_phrasing.adjust(stepped, *result[:2], sk, sourced=sourced, detours=result[3])
        stepped = dict(stepped, phraseReport=report)
        result = (r, p, *result[2:])
    if motion_rules.rule() >= 17 and _grip_offsets(args):
        import motion_grasp_offset
        r = motion_grasp_offset.adjust(args, result[0].copy(), result[1], sk)
        result = (r, *result[1:])
    if motion_rules.rule() >= 44 and _palm_pose(args):
        import motion_palm_pose
        result = motion_palm_pose.adjust(stepped, base, frames, sourced, sk, result)
    if motion_rules.rule() >= 46 and args.get("layers", {}).get("seatFit"):
        import motion_seat_fit
        original = args, stepped, result
        args, stepped, result = motion_seat_fit.select(args, stepped, base, frames, sourced, sk, result, progress)
        if motion_rules.rule() >= 58 and args["layers"].get("lapFit") and args["layers"]["seatFit"] == "linkedHands":
            import motion_lap_link
            return motion_lap_link.select(original, (args, stepped, result), sk, progress)
    if motion_rules.rule() >= 54 and args.get("layers", {}).get("lapFit"):
        import motion_lap_fit
        args, stepped, result = motion_lap_fit.select(args, stepped, base, frames, sourced, sk, result, progress)
    if motion_rules.rule() >= 64 and base is None:
        for gait in stepped.get("gait", ()):
            if gait.get("walking"):
                motion_steps.extend(gait, *result[:2], sk)
    return args, stepped, result


def _bend_jump(before, after):
    """Compare the same frame before and after easing, never the speed of the authored move."""
    import numpy as np
    from motion_keys_solve import SIDES
    bend, end = motion_rules.at("ease.bendTravel"), motion_rules.at("ease.endTravel")
    for side in SIDES.values():
        for limb in ("arm", "leg"):
            a, b, c = side[limb][-3:]
            middle = np.linalg.norm(after[:, b]-before[:, b], axis=1)
            first = np.linalg.norm(before[:, a]-before[:, b], axis=1)
            last = np.linalg.norm(before[:, c]-before[:, b], axis=1)
            far = middle > bend*np.minimum(first, last)
            if far.any():
                near = end*middle[far]
                if ((np.linalg.norm(after[far, a]-before[far, a], axis=1) < near) &
                        (np.linalg.norm(after[far, c]-before[far, c], axis=1) < near)).any():
                    return True
    return False


def _solved(args, stepped, base, frames, sourced, sk, progress, *, soft_arms=None):
    """The solved motion. Where life or style has no room, they hold back around it and it is solved again."""
    import motion_keys_solve as solver
    found, written, plain = solver.solve(stepped, base, frames, sourced, soft_arms=soft_arms), None, None
    if (base is not None and args.get("base", {}).get("degrees") and not args.get("partners") and not args.get("draft")
            and any("position" in p.get(key, {}) for p in args["poses"] for key in LIMBS)):
        return along(args, stepped, base, frames, sourced, sk, progress, found)
    if not motion_alive.wanted(args) or base is not None or args.get("draft"):
        return args, stepped, found
    for share, room in YIELDS:
        tracks, short = bodies(stepped, found, base, frames, sourced, sk)
        before = stepped.get("eased", ())
        ask = lambda: crowded(leaning(args, found[4]), before, tracks, short, written or {}, sk, frames, share, room, stepped.get("gait", ()), plain)  # noqa: B023,E731
        eased = ask()
        if eased is not before and plain is None:
            # Something is in the way. Is it the life, or do the poses put it there?
            plain, written = plainly(stepped, frames, sourced, sk)
            eased = ask()
        if eased is before:
            break
        progress("giving the body room")
        proposal = dict(stepped, eased=eased)
        alternative = {} if soft_arms is not None else None
        candidate = solver.solve(proposal, base, frames, sourced, soft_arms=alternative)
        if motion_rules.rule() >= 37:
            # A tiny change in the ends of a folded limb can select the
            # opposite bend. Do not widen that correction into adjacent poses.
            _, after = solver.forward(candidate[0], candidate[1], sk, solver.offsets_of(sk))
            if _bend_jump(tracks["posed_joints"], after):
                break
        args, stepped, found = dict(args, eased=eased), proposal, candidate
        if soft_arms is not None:
            soft_arms.clear()
            soft_arms.update(alternative)
    return args, stepped, found


def things_of_base(args, clip, values, sk, job):
    """Keep what the hands of the base hold, as joining does. Returns what to say about it and what was kept."""
    import motion_origin
    origin = motion_origin.of(clip["source"]) if clip else None
    if not origin or not origin.surrounded():
        return [], None
    if "objects" not in args:
        from compose_objects import carry
        notes = []
        try:
            return notes, carry([clip], [], values, sk, notes, job)
        except (OSError, ValueError, LookupError, TypeError) as exc:
            return notes+[f"What the hands of the base hold was left out: {exc}"], None
    named = {row["name"] for row in args["objects"]}
    try:
        had = [row["name"] for row in origin.things()[0]]
    except (OSError, ValueError, LookupError, TypeError):
        return [], None
    again, gone = [name for name in had if name in named], [name for name in had if name not in named]
    return [f"The base already holds {', '.join(map(repr, again))}. Written here again it is placed anew and may lie differently in the hand. "
            "Leave objects out to keep it as it is."]*bool(again)+[
            f"The base also has {', '.join(map(repr, gone))}, which this job leaves out because it has objects of its own. Add it here, or leave objects out."]*bool(gone), None


def hand_windows(args, contacts, data, sk):
    """Frames in which a hand has a place: in the scene, or with `body` on the own body, whatever size that has.

    An arm that the engine swings along by itself has none."""
    import numpy as np
    from motion_quality import target_points
    rows = [{k: row[k] for k in ("joint", "startFrame", "endFrame")} for row in contacts if row["joint"].endswith("hand")]
    xyz, names = data["posed_joints"], sk.bone_order_names
    for key, joint in LIMBS.items():
        if not joint.endswith("hand"):
            continue
        last = None
        for row in args["poses"]:
            frame, spec = row["frame"], row.get(key, {})
            if not spec and "pose" not in row:
                continue
            kind = None
            if ("position" in spec or "by" in spec) and not spec.get("swings"):
                space = spec.get("space", "world")
                head, hand = xyz[frame, names.index("Head")], target_points(data, sk, joint, frame)
                kind = "body" if space in ("pelvis", "chest") or space == "world" and np.linalg.norm(head-hand) < FACE else "scene"
            if last and last["kind"] == kind and "base" not in args:
                last["endFrame"] = frame+1                              # The hand travels from one place to the next.
            elif kind:
                last = dict(joint=joint, startFrame=frame, endFrame=frame+1, kind=kind)
                rows.append(last)
            else:
                last = None
        if last and "base" not in args:
            last["endFrame"] = len(xyz)                                 # Nothing calls it back.
    return [dict({k: row[k] for k in ("joint", "startFrame", "endFrame")}, **({"body": True} if row.get("kind") == "body" else {}))
            for row in rows]


DRAFT = ("This is a draft: solved once, not given room and not measured. Hands, feet and body may be beside their places or inside things. "
         "Send the same request without draft for the take.")


def drafted(args, tracks, sk, ways=None):
    """All that is said about a draft: where the body is at its poses, and that nobody has checked anything. The same form as a report, and never passed."""
    rows = [row for row in args["poses"] if "auto" not in row]
    keys = dict(schema=SCHEMA_ID, draft=True, passed=False, rules=motion_rules.rule(), targets=[], contacts=[], reach=[], reviewFrames=sorted({row["frame"] for row in rows})[:24], warnings=[DRAFT])
    describe(keys, args, tracks, sk)
    if (motion_rules.rule() >= 64 and ways and args.get("obstacles") and any(p.get("way") == "auto" for p in rows)
            and any(p[h]["position"][1]-args.get("groundMetres", 0.) < .55*args.get("characterScale", 1.)
                    for p in rows for h in ("leftHand", "rightHand") if "position" in p.get(h, {}) and p[h].get("space", "world") == "world")):
        keys["warnings"] += motion_readback.warn([hit for hit in overlaps(args, tracks, sk) if hit["part"] == "head"])
    return dict(keys, ways=ways) if ways else keys


def assess(asked, args, notes, data, sk, base, sourced, detours, details=None, ways=None, *, selection=None, solved=None, readout=None, rest=None):
    """The whole report, from the request and the delivered file alone. verify builds it again and compares. With a list `rest` it ends when it is
    known what is reached and what is missed, and puts into the list what goes on. That may add faults, but it takes none away and changes no row of those."""
    import motion_keys_solve as solver
    from motion_edit import placement
    tracks = solver.replay(data, sk)
    if base is None:
        import motion_selfclip
        motion_selfclip.prefetch(tracks, sk, args, published=True)
    # Between two poses a drawn take goes its own way. What was out of reach shows on the way that was solved.
    trace = solver.trace(args, base, len(data["root_positions"]), sourced, tracks if solved is None else solved, detours)
    keys = solver.report(args, data, sk, trace)

    def go_on(notes=notes):
        if "phraseReport" in args:
            keys["phrasing"] = args["phraseReport"]
        if "uprightReport" in args:
            keys["upright"] = args["uprightReport"]
        if "idleReport" in args:
            motion_idle.judge(keys, asked, args, tracks)
        if "bracedStepsReport" in args:
            keys["bracedSteps"] = args["bracedStepsReport"]
        if "panelReachReport" in args:
            keys["panelReach"] = args["panelReachReport"]
        if "passageFitReport" in args:
            keys["passageFit"] = args["passageFitReport"]
        if motion_rules.rule() >= 46 and "seatFitReport" in args:
            keys["seatFit"] = args["seatFitReport"]
        if motion_rules.rule() >= 54 and "lapFitReport" in args:
            keys["lapFit"] = args["lapFitReport"]
        if note := args.get("along"):
            keys["along"] = note
            if note["kept"]:
                notes = notes+[f"The pelvis moved {row['pelvisMetres']:.3f} m in frames {row['startFrame']} to {row['endFrame']-1}. "
                               f"The {row['joint'].replace('-', ' ')} miss fell from {row['beforeMetres']:.3f} to {row['afterMetres']:.3f} m."
                               for row in (note, *note.get("others", ()))]
            else:
                notes = notes+[f"The pelvis stayed on its track because {note['blockedBy']}. Try a step or another clip."]
        if motion_rules.rule() >= 64:
            load_clearance(keys, asked, tracks, sk)
        read_back(keys, asked, args, notes, tracks, sk, base, selection=selection)
        if motion_rules.rule() >= 13 and keys.get("clearance"):
            import motion_hand_path
            if guidance := motion_hand_path.diagnose(asked, keys):
                keys["handPath"] = guidance
        if 12 <= motion_rules.rule() < 64:
            load_clearance(keys, asked, tracks, sk)
        if spot := placement(data["root_positions"], args.get("characterScale", 1.)):
            keys["placement"] = spot
        keys["interaction"], keys["rules"] = interaction(asked, tracks, sk, base, keys, details, readout=readout), motion_rules.rule()
        if ways:
            keys["ways"] = ways
        if trace["detours"]:
            # Here an arm swings over directly, because the straight way of its hand would whirl it around.
            keys["detours"] = trace["detours"]
    if rest is None:
        go_on()
    else:
        rest.append(go_on)
    return keys


def corners(asked, tracks, sk, rows, warnings):
    """The sentences with those about a thing in both hands that cut a turn short, and the overlaps that this does not explain."""
    import motion_keys_solve as solver
    if motion_rules.rule() < 64 or asked.get("partners") or not any(len(row.get("keys", ())) > 1 for row in asked.get("objects", ())):
        return warnings, rows
    import motion_corner
    moving = solver.tracks_of(asked, len(tracks["root_positions"]), solver.carried_by(tracks, sk, asked.get("characterScale", 1.)))
    found = motion_corner.cuts(asked, tracks, moving, rows)
    known = {id(row) for one in found for row in one["rows"]}
    return motion_corner.said(found, motion_readback.FAILS)+warnings, [row for row in rows if id(row) not in known]


def load_clearance(keys, asked, tracks, sk):
    if asked.get("objects") and asked.get("obstacles"):
        import motion_load_clearance
        if hits := motion_load_clearance.measure(asked, tracks, sk):
            keys["loadClearance"] = hits


def interaction(args, tracks, sk, base, keys, details=None, *, readout=None):
    """How the take reads to an animator: scores, and the worst three things with what to write. It never fails a take."""
    import motion_interaction
    from motion_around import Stage, foreign, of_request
    import motion_keys_solve as solver
    if args.get("partners"):
        args = dict(args, objects=foreign(args.get("objects", ()), args.get("contacts", ())))
    before = None
    if base is not None:
        old = solver.replay(dict(local_rot_mats=base[0], root_positions=base[1]), sk)
        before = Stage(old, sk, size=args.get("characterScale", 1.), ground=args.get("groundMetres", 0.))
    stage = of_request(args, tracks, sk, keys.get("parts"))
    if motion_rules.rule() >= 10 and args.get("surfaceChecks"):
        keys["surfaceChecks"] = motion_surface_check.report(stage, args["surfaceChecks"])
    if base is None:
        import motion_reminders
        if texts := motion_reminders.told(stage):
            # Behind what fails the take and before how it looks.
            keys["warnings"] = sorted([*texts, *keys["warnings"]], key=lambda text: not decisive(text))
    judged = motion_interaction.report(stage, overlaps=keys.get("clearance"), before=before, details=details)
    if motion_rules.rule() >= 10:
        goals = args.get("taskChecks", {})
        study = motion_task.physical(stage, keys, goals)
        measured = motion_task.soles(stage, keys)
        keys["task"] = motion_task.report(stage, keys, goals, judged.get("propSupport", {}), study, measured,
                                          scan_seats=motion_rules.rule() >= 40)
        if readout is not None:
            import motion_findings
            motion_findings.finished(readout, args, stage, keys)
        if readout is not None and measured is not ...:
            import motion_summary
            if summary := motion_summary.measure(stage, keys, measured, readout.get("written")):
                readout["measured"] = summary
    return judged


def sized(function, args):
    """The character's size, for a readback that asks for it."""
    return dict(scale=args.get("characterScale", 1.)) if "scale" in inspect.signature(function).parameters else {}


def overlaps(args, tracks, sk, *, limit=24, brushes=None):
    import motion_keys_solve as solver
    if "obstacles" not in args:
        return []
    objects = args.get("objects", ())
    moving = solver.tracks_of(args, len(tracks["root_positions"]), solver.carried_by(tracks, sk, args.get("characterScale", 1.)))
    homes = {row["name"]: solver.home_of(row) for row in objects}
    rows = motion_readback.clearance(real(args, tracks), sk, args["obstacles"], args["poses"], moving, homes=homes,
                                     fists=[(row["name"], hold["joint"].split("-")[0], hold["startFrame"], hold["endFrame"])
                                            for row in objects for hold in row.get("held", ()) if hold["joint"].endswith("hand")],
                                     touches=handled(args, tracks, sk, moving, homes), ground=args.get("groundMetres", 0.),
                                     brushes=brushes, **sized(motion_readback.clearance, args))
    return rows[:limit]


CLEARED = .01                                  # metres that a corrected target keeps from the solid


def clear_targets(asked, tracks, sk, rows):
    """For a hand whose own target lies inside a solid, the target to write: by (part, obstacle, peak frame). Whoever is told only a direction in the scene has to
    turn it into the space of the thing, and mostly gets the sign wrong. Nothing where the hand holds that solid, misses its target anyway or is only passing."""
    import numpy as np
    import motion_keys_solve as solver
    size, found, moving, hands = asked.get("characterScale", 1.), {}, None, {}
    carried = {box["name"]: box.get("object") for box in asked.get("obstacles", ()) if "name" in box}
    for row in rows:
        if row["part"] not in ("left-hand", "right-hand"):
            continue
        key, thing = row["part"].split("-")[0]+"Hand", carried.get(row["obstacle"])
        if any(obj["name"] == thing and any(h["joint"] == row["part"] and h["startFrame"] <= row["peakFrame"] < h["endFrame"] for h in obj.get("held", ())) for obj in asked.get("objects", ())):
            continue
        if moving is None:
            moving = solver.tracks_of(asked, len(tracks["root_positions"]), solver.carried_by(tracks, sk, size))
        poses = [p for p in asked["poses"] if "position" in p.get(key, {}) and row["startFrame"] <= p["frame"] < row["endFrame"] and p[key].get("space", "world") in ("world", *moving)]
        if not poses:
            continue
        # The way out was measured at the peak. It is the way out for a target only if the hand is at that target there, and not on its way to it.
        frame = row["peakFrame"]
        palm = hands.setdefault(key, solver.points(tracks, sk, row["part"])*size)[frame]

        def lies(p):
            """Turn, middle and target of this pose at the peak, and how far the palm is from it."""
            name, place = p[key].get("space", "world"), np.array(p[key]["position"], float)
            r, middle = (np.eye(3), np.zeros(3)) if name == "world" else (moving[name][0][frame], np.asarray(moving[name][1][frame], float))
            return float(np.linalg.norm(r @ place+middle-palm)), r, name, place
        off, turned, space, spot = min((lies(p) for p in poses), key=lambda one: one[0])
        if off > .03*size:
            continue
        way = np.array(row["moveMetres"], float)
        there = spot+turned.T @ (way*(1+CLEARED/max(np.linalg.norm(way), 1e-9)))
        same = [p["frame"] for p in poses if p[key].get("space", "world") == space and np.allclose(p[key]["position"], spot, atol=1e-6)]
        text = "["+", ".join(f"{v+0.:.2f}" for v in there.round(2)+0.)+"]"
        found[row["part"], row["obstacle"], row["peakFrame"]] = (
            f"Write {key}.position {text}{'' if space == 'world' else f' in space {space!r}'} at {' and '.join(map(str, same[:3]))}{' and so on' if len(same) > 3 else ''}")
    return found


def handled(args, tracks, sk, moving, homes):
    """(thing, side, first, end) of the frames in which the poses put a hand on something: a solid, an object, or None for a contact with the world."""
    import motion_keys_solve as solver
    from motion_solids import Placed
    size, rows = args.get("characterScale", 1.), []
    placed = Placed(args.get("obstacles", ()), moving, homes)
    for side in ("left", "right"):
        palm, last = solver.points(tracks, sk, side+"-hand")*size, {}
        near = {solid.name: solid.distance(placed.local(solid, palm[:, None]))[:, 0] for solid in placed if not solid.ghost}
        for pose in args["poses"]:
            f, spec = pose["frame"], pose.get(side+"Hand", {})
            here = {part.partition("@")[2] for part in pose.get("support", ()) if part.partition("@")[0] == side+"-hand"}
            if "position" in spec and spec.get("space") not in SPACES[1:]:
                here |= {name for name, gap in near.items() if gap[f] < motion_rules.at("hand.nearThing")} | {spec.get("space", "world")}
            for name in here:
                last[name] = (last[name][0], f+1) if name in last and last[name][2] else (f, f+1)
                last[name] = (*last[name][:2], True)
            for name in [name for name in last if name not in here and spec]:
                rows.append((name, side, *last.pop(name)[:2]))
        rows.extend((name, side, *row[:2]) for name, row in last.items())
        rows.extend((c.get("thing", c.get("object")), side, c["startFrame"], c["endFrame"]) for c in args.get("contacts", ()) if c["joint"] == side+"-hand")
    return rows


def long_things(args, tracks, sk):
    """(name, side, handle, tip, startFrame, endFrame) of every long thing in a hand, its two ends in every frame."""
    import motion_keys_solve as solver
    n, rows = len(tracks["root_positions"]), []
    held = [row for row in args.get("objects", ()) if "points" in row and any(hold["joint"].endswith("hand") for hold in row.get("held", ()))]
    moving = solver.tracks_of(dict(args, objects=held), n, solver.carried_by(tracks, sk, args.get("characterScale", 1.))) if held else {}
    for row in held:
        turned, at = moving[row["name"]]
        rows.extend((row["name"], hold["joint"][:-5], at, at+turned @ row["points"], hold["startFrame"], min(n, hold["endFrame"]))
                    for hold in row["held"] if hold["joint"].endswith("hand"))
    return rows


def landing(args, tracks, sk):
    """What deals each blow, and the way of it: the tip of a long thing, the palm or the sole."""
    import motion_keys_solve as solver
    size, body = args.get("characterScale", 1.), solver.scene(args, n=len(tracks["root_positions"]))
    long = {(row[0], row[1]): row[3] for row in long_things(args, tracks, sk)}

    def tips(row):
        by, part = body.dealt(row), row["part"]
        tip = next((way for (name, _), way in long.items() if name == part), None)
        return part, solver.points(tracks, sk, by[0])*size if tip is None else tip
    return tips


def stalled(args, tracks, sk):
    """Swings that stop on the way, because an ease in their middle starts or ends at rest."""
    import numpy as np
    notes = []
    for name, _, _, tip, a, b in long_things(args, tracks, sk):
        way = np.gradient(tip, axis=0)*30
        speed = np.linalg.norm(way, axis=1)
        for before, row, after in zip(args["poses"], args["poses"][1:], args["poses"][2:]):
            f = row["frame"]
            if "hit" in before or "hit" in row:
                continue
            if not (a < f < b-1) or not (before.get("ease") == "decelerate" or row.get("ease") in ("accelerate", "hold")):
                continue
            one, two = (lo+int(speed[lo:hi].argmax()) for lo, hi in ((max(a, f-10, before["frame"]), f), (f+1, min(b, f+11, after["frame"]+1))))
            slow = float(speed[f-1:f+2].min())
            # The same way on both sides of the pose. A swing is round, so its two fastest frames may point far apart. Then both have to be fast: what
            # sinks on slowly after a cut has landed is no swing.
            same = lambda i, k: way[i] @ way[k] > .5*speed[i]*speed[k]  # noqa: B023,E731
            along = same(one, two) or same(max(one, f-2), min(two, f+2)) and min(speed[one], speed[two]) > .5*max(speed[one], speed[two])
            if min(speed[one], speed[two]) > 3. and slow < .6*min(speed[one], speed[two]) and along:
                ease = row["ease"] if row.get("ease") in ("accelerate", "hold") else "decelerate"
                notes.append(f"The tip of {name!r} loses its speed at frame {f} in the middle of its swing: {speed[one]:.1f} m/s at frame {one}, {slow:.1f} there, "
                             f"{speed[two]:.1f} at frame {two}. " + (f"The pose at frame {before['frame']} has ease decelerate, which comes to rest at frame {f}" if ease == "decelerate" else
                                                                 f"The pose at frame {f} has ease {ease}, which starts from rest") +
                             ". Write smooth there, so that the swing goes through.")
    return notes[:2]


def real(args, tracks):
    """Joint positions as the character has them in the scene."""
    size = args.get("characterScale", 1.)
    return tracks if size == 1 else dict(tracks, posed_joints=tracks["posed_joints"]*size)


_MISSED = re.compile(r"(left|right)(Hand|Foot) .*(out of reach|too close to the|misses its position)|\S+ (is [\d.]+ m inside|goes right through) '")


def decisive(text):
    """Does this sentence say why a take fails?"""
    return text.endswith(motion_readback.FAILS) or bool(_MISSED.match(text))


def let_go(asked, tracks, sk):
    """Things that a hand lets go while it still moves, or puts back beside the place where they stood."""
    import numpy as np
    import motion_keys_solve as solver
    n, notes = len(tracks["root_positions"]), []
    moving = solver.tracks_of(asked, n, solver.carried_by(tracks, sk, asked.get("characterScale", 1.)))
    for row in asked.get("objects", ()):
        holds, (turned, at) = row.get("held", ()), moving[row["name"]]
        for k, hold in enumerate(holds):
            end, side = hold["endFrame"], hold["joint"].split("-")[0]+"Hand"
            if end >= n or not hold["joint"].endswith("hand") or k+1 < len(holds) and holds[k+1]["startFrame"] == end or any(
                    flight["startFrame"] == end for flight in row.get("flights", ())) or hold.get("passed"):
                continue
            late = [key["frame"] for key in row.get("keys", ()) if key["frame"] >= end and "position" in key]
            if any(key["frame"] >= end for key in row.get("keys", ())):
                # The keys say where it goes from here. Nothing but a jump can be wrong.
                way = np.diff(at[max(0, end-3):late[0]+1], axis=0)*30 if late else np.zeros((0, 3))
                push = np.linalg.norm(np.diff(way, axis=0), axis=1)
                if len(push) and push.max() > 3.:
                    notes.append(f"{row['name']!r} jumps when it is let go: its hold ends at frame {end} and its next key is at frame {late[0]}, "
                                 f"{np.linalg.norm(at[late[0]]-at[end-1]):.2f} m away. Give that key a later frame, or a position nearer to where the {side} lets it go, "
                                 f"{at[end-1].round(2).tolist()}.")
                continue
            speed = float(np.linalg.norm(at[end-1]-at[max(0, end-3)]))*30/max(1, end-1-max(0, end-3))
            # As it was when it was taken. How far it rolled about its own length is nothing that a pose could ask for.
            first = max(0, holds[0]["startFrame"]-bool(holds[0].get("snap")))
            long = np.array(row.get("points", [0., 1., 0.]), float) if "points" in row else turned[first].T @ [0., 1., 0.]
            ways = [turned[f] @ long/np.linalg.norm(long) for f in (first, end)]
            far, tilt = float(np.linalg.norm(at[end]-at[first])), float(np.degrees(np.arccos(np.clip(ways[0] @ ways[1], -1., 1.))))
            low = min(at[end][1], (at[end]+turned[end] @ np.array(row.get("points", [0., 0., 0.]), float))[1])-asked.get("groundMetres", 0.)
            if speed > .25:
                notes.append(f"{row['name']!r} is let go at frame {end} while the {side} still moves {speed:.1f} m/s, {'so it stops dead at' if low < .06 else 'so it stays in the air at'} "
                             f"{at[end].round(2).tolist()}. Keep the hand there for a pose with ease hold, end the hold in it, and move the hand away after that. If it is "
                             "thrown, this is right: the game flies it on from here.")
            elif holds[0]["startFrame"] and far < .25 and (far > .02 or tilt > 15):
                palm = solver.points(tracks, sk, hold["joint"])[end]*asked.get("characterScale", 1.)
                home = at[first]+turned[first] @ (turned[end].T @ (palm-at[end]))
                notes.append(f"{row['name']!r} is put down at frame {end} {far:.2f} m beside where it was taken, tilted by {tilt:.0f} degrees. To bring it back, give "
                             f"the {side} position {home.round(2).tolist()}" + (f" and thumb {ways[0].round(2).tolist()}" if "points" in row else "") +
                             f" in space world in the pose at frame {end}.")
    return notes


def moving_parts(args, tracks, sk, contacts):
    """How doors and drawers move, and whether the hands on them can have done it."""
    import numpy as np
    import motion_keys_solve as solver
    if not any("mechanism" in row for row in args.get("objects", ())):
        return [], []
    size = args.get("characterScale", 1.)
    moving = solver.object_tracks(args["objects"], len(tracks["root_positions"]), solver.carried_by(tracks, sk, size))
    limbs = {joint: solver.points(tracks, sk, joint)*size for joint in LIMBS.values()}
    seated = np.zeros(len(tracks["root_positions"]), bool)
    for a, b in zip(args["poses"], [*args["poses"][1:], None]):
        if any(text.startswith("pelvis") for text in a.get("support", ())):
            seated[a["frame"]:b["frame"] if b else None] = True
    return motion_drive.report(args["objects"], moving, limbs, [row for row in contacts if row.get("object") in moving], seated)


def clip_feet(args):
    """Keep new and inherited ankle turns separate for clip edits with an explicit angle mode."""
    return dict(changed=[], inherited=[]) if args.get("base", {}).get("degrees") else None


def twisted_feet(args, tracks, sk, feet):
    """Report the worst new and inherited ankle turn on each side."""
    import motion_keys_solve as solver
    import motion_on_clip
    rows, size = [], args.get("characterScale", 1.)
    for group, own in ((feet["changed"], False), (feet["inherited"], True)):
        for side in ("left", "right"):
            if worst := max((row for row in group if row["side"] == side), key=lambda row: abs(row["degrees"]), default=None):
                peak, ahead = worst["peakFrame"], tracks["global_rot_mats"][worst["peakFrame"], solver.SIDES[side]["leg"][2]][:, 2]
                written = any(pose["frame"] == peak and "position" in pose.get(side+"Foot", {}) for pose in args["poses"])
                # A scene has already transformed the performer's local coordinates.
                yaw = None if args.get("partners") else math.degrees(math.atan2(ahead[0], ahead[2]))
                text = motion_on_clip.twisted(side, worst["degrees"], worst["startFrame"], worst["endFrame"]-1, peak, yaw,
                                              None if written or yaw is None else solver.points(tracks, sk, side+"-foot")[peak]*size, own)
                rows.append((text+motion_readback.FAILS*(not own and abs(worst["degrees"]) > motion_rules.at("self.ankleTurn")), peak))
    return [text for text, _ in rows], [peak for _, peak in rows]


def describe(keys, asked, tracks, sk):
    """Use the same saved palm and sole positions for the words and the copyable world coordinates."""
    import motion_keys_solve as solver
    rows, size = [row for row in asked["poses"] if "auto" not in row], asked.get("characterScale", 1.)     # Gestures that the engine added need no words.
    frames = [row["frame"] for row in rows]
    points = {}
    if not keys.get("draft") or motion_rules.rule() >= 6:
        points = {key: solver.points(tracks, sk, joint)*size for key, joint in LIMBS.items()}
    keys["body"] = motion_readback.describe(real(asked, tracks), sk, frames, ground=asked.get("groundMetres", 0.),
        soles={s: points[s+"Foot"] for s in ("left", "right")} if points else None,
        palms={s: points[s+"Hand"] for s in ("left", "right")} if points else None, supports=[row.get("support") for row in rows])
    if motion_rules.rule() >= 6:
        points["pelvis"] = tracks["root_positions"]*size
        last = len(points["pelvis"])-1
        count = min(12, len(frames))
        while True:
            at = [frames[round(i*(len(frames)-1)/max(1, count-1))] for i in range(count)]
            if not at or at[-1] != last:
                at.append(last)
            where = dict(frame=at, **{key: (xyz[at].round(3)+0.).tolist() for key, xyz in points.items()})
            if count <= 2 or len(json.dumps(where, separators=(",", ":"))) <= 1500:
                keys["where"] = where
                break
            count -= 1
    return points


def _on_floor(asked, points):
    """Where the lowest sole confirms the floor, excluding flights and support on other surfaces."""
    import numpy as np
    knee = motion_rules.at("floor.knee")
    if not knee:
        return None
    low = np.minimum(points["leftFoot"][:, 1], points["rightFoot"][:, 1])
    mask = np.abs(low-asked.get("groundMetres", 0.)) <= knee["sole"]*asked.get("characterScale", 1.)
    named = [row for row in asked["poses"] if "support" in row]
    for i, row in enumerate(named):
        feet = [place for part, place in supports(row).items() if part.endswith("-foot")]
        if not feet or any(place and place != "ground" for place in feet):
            mask[row["frame"]:named[i+1]["frame"] if i+1 < len(named) else None] = False
    for row in asked.get("contacts", ()):
        if row.get("object") and row["joint"].endswith("-foot"):
            mask[row["startFrame"]:row["endFrame"]] = False
    for row in asked.get("ballistic", ()):
        mask[row["startFrame"]:row["endFrame"]] = False
    return mask


def read_back(keys, asked, args, notes, tracks, sk, base=None, *, selection=None):
    """Say where the body is, where it runs into things and which steps it takes."""
    import motion_keys_solve as solver
    size = asked.get("characterScale", 1.)
    points = describe(keys, asked, tracks, sk)
    if motion_rules.rule() >= 64:
        import motion_ground
        motion_ground.describe(keys, asked, tracks, sk, points)
    keys["steps"] = [dict(foot=side, frame=frame) for side, frame in motion_steps.landings(args)]
    parts, moved = moving_parts(asked, tracks, sk, keys["contacts"])
    if parts:
        keys["parts"] = parts
    warnings, told = notes+moved+let_go(asked, tracks, sk), keys["warnings"]
    if motion_rules.rule() >= 64 and asked.get("objects"):
        import motion_hand_arrival
        warnings = motion_hand_arrival.check(keys, asked, tracks, sk, points)+warnings
    if "obstacles" in args:
        brushes = []
        keys["clearance"] = overlaps(asked, tracks, sk, brushes=brushes)
        if brushes:
            keys["allowedTouch"] = max(brushes)[1]
        warnings, plain = corners(asked, tracks, sk, keys["clearance"], warnings)
        targets = clear_targets(asked, tracks, sk, keys["clearance"]) if motion_rules.rule() >= 63 else None
        if motion_rules.rule() >= 64:
            import motion_inside
            targets.update(motion_inside.advice(asked, tracks, sk, plain, targets))
        warnings = warnings+motion_readback.warn(plain, targets=targets)
        keys["passed"] = keys["passed"] and not keys["clearance"]
        keys["reviewFrames"] = sorted({*keys["reviewFrames"], *(row["peakFrame"] for row in keys["clearance"][:4])})
    else:
        warnings, _ = corners(asked, tracks, sk, [], warnings)
    if motion_rules.rule() >= 64 and keys.get("loadClearance"):
        import motion_load_clearance
        # The sentences that fail the take do the rest further down.
        warnings = warnings+motion_load_clearance.said(keys["loadClearance"], asked)
        keys["reviewFrames"] = sorted({*keys["reviewFrames"], *(row["peakFrame"] for row in keys["loadClearance"][:4])})
    old = None if base is None else solver.replay(dict(local_rot_mats=base[0], root_positions=base[1]), sk)
    if old is not None and selection and motion_rules.rule() >= 25:
        import motion_base_edit
        keys["baseEdit"] = motion_base_edit.compare(asked, tracks, old, sk, selection)
    tangles, peaks = motion_readback.tangled(
        tracks, sk, planned=[(g["startFrame"], g["endFrame"]) for g in args.get("gait", ())],
        before=None if old is None else old["posed_joints"], **sized(motion_readback.tangled, args))
    planned = [(g["startFrame"], g["endFrame"]) for g in args.get("gait", ())]
    feet = clip_feet(args)
    bodily, odd = motion_readback.bodily(tracks, sk, planned=planned, before=old, clip_feet=feet, **sized(motion_readback.bodily, args))
    if feet is not None:
        turns, peaks_at = twisted_feet(asked, tracks, sk, feet)
        bodily, odd = turns+bodily, peaks_at+odd
    crossed = motion_readback.crossed(tracks, sk, planned=planned, before=old)
    legs, knots = motion_readback.legged(motion_readback.legs_through(tracks, sk, before=old, **sized(motion_readback.legs_through, args)), tracks, sk)
    if legs:
        # The skin says it more exactly than the round limbs, and it decides.
        bodily = [text for text in bodily if not re.match(r"The left \w+ is [\d.]+ m inside the right ", text)]
        warnings, odd = warnings+legs, [*odd, *knots]
    # The same crossing is told once.
    tangles = [text for text, peak in zip(tangles, peaks) if not (
        text.count(" thigh")+text.count(" shin")+text.count(" foot") > 1 and any(row["startFrame"] <= peak < row["endFrame"] for row in crossed))]
    deep, spots = motion_readback.pressed(tracks, sk, scale=size, before=old)
    sunk, low = motion_readback.grounded(tracks, sk, before=old, ground=asked.get("groundMetres", 0.), on_floor=_on_floor(asked, points),
                                         **sized(motion_readback.grounded, args))
    # What the skin itself says about a hand or forearm replaces the estimate.
    warnings = warnings+deep+[text for text in tangles if not any(text.split(" is ")[0] == more.split(" is ")[0] and "the torso" in text for more in deep)]
    warnings = warnings+sunk+bodily
    stuck, pierced = motion_readback.skewered(real(asked, tracks), sk, long_things(asked, tracks, sk), **sized(motion_readback.skewered, args))
    # A box of the thing has told it already.
    warnings = warnings+[text for text, peak in zip(stuck, pierced) if not any(
        row["startFrame"] <= peak < row["endFrame"] and row["part"].replace("-", " ") in text for row in keys.get("clearance", ()))]
    odd = [*odd, *pierced]
    grave = [text for text in warnings if text.endswith(motion_readback.FAILS)]
    if grave:
        keys["passed"], warnings = False, grave+[text for text in warnings if text not in grave]
    if base is not None and len(tracks["root_positions"]) < len(base[1]):
        warnings = warnings+[f"frames {len(tracks['root_positions'])} leaves out the last {len(base[1])-len(tracks['root_positions'])} frames of base. "
                             "Leave frames out to keep the whole clip."]
    warnings = warnings+stalled(asked, tracks, sk)
    if not any("relax" in line for line in warnings):
        if hint := motion_idle.advice(args, tracks):
            warnings.append(hint)
    if any("flights" in row for row in asked.get("objects", ())):
        n = len(tracks["root_positions"])
        keys["flights"], thrown = solver.motion_flight.told(asked, solver.tracks_of(asked, n, solver.carried_by(tracks, sk, size)))
        lost = [text for text in thrown if text.endswith(motion_readback.FAILS)]
        keys["passed"], warnings = keys["passed"] and not lost, lost+warnings+[text for text in thrown if text not in lost]
    if found := motion_hits.rows(asked):
        keys["hits"], blows = motion_hits.report(found, landing(asked, tracks, sk))
        warnings = warnings+blows
    keys["reviewFrames"] = sorted({*keys["reviewFrames"], *peaks, *spots, *low, *odd})
    def loaded(a, b):
        """Measured only when the note would be written. A binding says who moves the thing, not where the hands are."""
        from motion_around import foreign, of_request
        import motion_grasp
        seen = dict(asked, objects=foreign(asked.get("objects", ()), asked.get("contacts", ()))) if asked.get("partners") else asked
        return motion_grasp.both_hands(of_request(seen, tracks, sk, keys.get("parts")), a, b)

    def quiet(a, b):
        """Arms that the engine itself draws in between two things, or that carry something."""
        return (any(g["startFrame"] <= b and a <= g["endFrame"] and g["startFrame"] in args.get("_approaches", ()) for g in args.get("gait", ())) or
                bool(asked.get("objects") and asked.get("obstacles")) and loaded(a, b))

    notes, beat = motion_readback.acting(tracks, sk, runs=[(g["startFrame"], g["endFrame"]) for g in args.get("gait", ()) if g.get("run")],
                                         loaded=quiet if motion_rules.rule() >= 64 else loaded if motion_rules.rule() >= 63 and asked.get("objects") and asked.get("obstacles") else None,
                                         **sized(motion_readback.acting, args))
    if base is None:
        notes = motion_readback.by_hand(tracks, sk, planned=planned, **sized(motion_readback.by_hand, args))+notes
    if not any("never stands up" in text for text in notes):
        notes = notes+motion_readback.crouched(tracks, sk, planned=[(g["startFrame"], g["endFrame"]) for g in args.get("gait", ()) if not g.get("run")], ground=asked.get("groundMetres", 0.),
                                               **sized(motion_readback.crouched, args))
    notes = notes+motion_readback.jumps(tracks, sk, asked, **sized(motion_readback.jumps, asked))
    if hits := motion_timeline.landed(tracks, sk, asked, size):
        keys["accents"] = hits
        warnings = warnings+motion_timeline.advise(hits)
    # The music or the voice says when, not the taste for uneven beats. A dancer steps sideways on bent knees, and a tired body stands like that too.
    meant = [*(("rhythm", "comes to rest", "walks sideways", "never stands up") if "tempo" in asked else ("rhythm", "comes to rest") if "speech" in asked else ()),
             *(("never stands up",) if max(asked.get("style", {}).get(name, 0.) for name in ("tired", "heavy")) > .3 else ())]
    warnings, notes = ([text for text in lines if not any(words in text for words in meant)] for lines in (warnings, notes))
    if beat:
        keys["rhythm"] = beat
    if 2*sum(g["endFrame"]-g["startFrame"] for g in args.get("gait", ())) > len(tracks["root_positions"]):
        # Steps are even by nature. Nobody should hurry some of them.
        notes = [text for text in notes if "rhythm" not in text]
    # What fails the take comes first, or the list is cut off before anybody knows why. Then what misses its place, then how it looks.
    told = sorted(warnings+told+notes, key=lambda text: not decisive(text))
    keys["warnings"] = told if len(told) <= 12 else told[:11]+[f"{len(told)-11} more warnings are left out, the next ones show when these are solved. targets has every place and direction."]


_NUMBERS = re.compile(r"(-?\d+\.\d+)")


def alike(a, b):
    """Equal, apart from the last digit of a rounded number, also inside a sentence."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(alike(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(map(alike, a, b))
    if isinstance(a, float) or isinstance(b, float):
        return all(type(v) in (int, float) for v in (a, b)) and abs(a-b) <= 1.1e-4
    if isinstance(a, str) and isinstance(b, str) and a != b:
        a, b = _NUMBERS.split(a), _NUMBERS.split(b)
        return len(a) == len(b) and a[::2] == b[::2] and all(
            len(x.partition(".")[2]) == len(y.partition(".")[2]) and
            abs(float(x)-float(y)) < 1.1*10**-len(x.partition(".")[2]) for x, y in zip(a[1::2], b[1::2]))
    return type(a) is type(b) and a == b


def _same_edits(expected, shown):
    """Executable requests must match exactly. A tolerance for measurements cannot authorize a different edit."""
    def snapshot(row):
        fields = {k: row[k] for k in ("candidate", "edits", "write", "wrote") if k in row}
        return json.dumps(fields, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return isinstance(shown, dict) and snapshot(expected) == snapshot(shown)


def verify(data, args, result, *, new=False):
    """Build the report again from the published file and the request. A receipt cannot claim what the NPZ misses.

    A report of an older engine is checked by the rules of that one. new says that this engine has just made the take: then only the rules of today
    count, and a report that goes by older and milder ones is refused."""
    rules = motion_rules.of(result["keys"])
    if new and rules != motion_rules.NOW:
        raise ValueError("Interaction does not match the delivered motion: the report goes by the rules of an older engine")
    with motion_rules.by(rules):
        try:
            return _verified(data, args, result)
        except ValueError:
            if new or "base" not in args:
                raise
            # Engines up to 2.2 read some fast clips one frame shorter, and their report counts the frames of the clip.
            from compose import short_ends
            with short_ends(), suppress(ValueError):
                return _verified(data, args, result)
            raise


def _verified(data, args, result):
    import motion_keys_solve as solver
    from compose import skeleton
    args = motion_kit.expand(args)
    stated, frames, sk = json.loads(json.dumps(result["keys"])), len(data["root_positions"]), skeleton(77)
    original = args
    if {"surfaceFit", "graspFit"} & args.keys() or _grip_offsets(args) or _palm_pose(args) or "seatFitReport" in args or "lapFitReport" in args or {"bracedSteps", "panelReach", "passageFit", "seatFit", "lapFit", "protectTouches", "phrasing"} & args.get("layers", {}).keys():
        validate(args, frames)
    if {"surfaceChecks", "taskChecks"} & args.keys():
        _require(motion_rules.rule() >= 10, "These checks require rules 10 or later.")
        motion_surface_check.validate(args, frames)
        motion_task.validate(args, frames)
    for note in stated.pop("notes", ()):
        _require(note in stated["warnings"], "notes are not among the warnings")
        stated["warnings"].remove(note)
    feedback = []
    args, ways = chosen(args, feedback=feedback)
    if args.get("draft") or stated.get("draft"):
        keys = json.loads(json.dumps(drafted(args, solver.replay(data, sk), sk, ways)))
        if feedback:
            keys["wayRequests"] = feedback
        # It may have more to say than this, about loose parts for example, but nothing else about the motion.
        _require(bool(args.get("draft")) and keys.keys() == stated.keys() and DRAFT in stated["warnings"]
                 and all(alike(keys[name], stated[name]) for name in keys if name != "warnings"), "Draft does not match the delivered motion")
        return dict(schema=SCHEMA_ID, draft=True, passed=False, poses=len(args["poses"]), overlaps=None, targets=0, failedTargets=0, contacts=0, failedContacts=0, outOfReach=None,
                    maxTargetErrorMetres=None, maxContactDriftMetres=None)
    selection, lent = {}, stated.get("reachLean")
    if lent is not None:
        import motion_reach
        # The trunk that the engine turned on. The take is measured against the request with these degrees in it.
        rows = motion_reach.check(lent, args, sk)
        original, args = motion_reach.kept(original, args, rows), motion_reach.merged(args, rows)
    base, _ = solver.read_base(args, selection=selection)
    stepped, notes, sourced = walked(args, base, frames)
    seat_fit = motion_rules.rule() >= 46 and bool(args.get("layers", {}).get("seatFit"))
    lap_fit = motion_rules.rule() >= 54 and bool(args.get("layers", {}).get("lapFit"))
    # Never accept a supplied ease interval as a starting condition for either adjustment.
    seat_fit = seat_fit or lap_fit
    if "eased" in stated and not seat_fit:
        eased = [dict(startFrame=int(row["startFrame"]), endFrame=int(row["endFrame"]), share=float(row["share"])) for row in stated["eased"]]
        _require(motion_alive.wanted(args) and all(0 <= row["startFrame"] < row["endFrame"] <= frames and 0 <= row["share"] < 1 for row in eased), "Eased does not match the delivered motion")
        args, stepped = dict(args, eased=eased), dict(stepped, eased=eased)
    offsets = _grip_offsets(args)
    phrase = bool(args.get("layers", {}).get("phrasing"))
    braced = bool(args.get("layers", {}).get("bracedSteps"))
    panel = bool(args.get("layers", {}).get("panelReach"))
    passage = bool(args.get("layers", {}).get("passageFit"))
    protect = bool(args.get("layers", {}).get("protectTouches"))
    palm = _palm_pose(args)
    drawn = None
    if "between" in args:
        import motion_between
        motion_between.check(stated.get("between"), args)
        if stated["between"]["kept"]:
            # The file is measured like any other. Only what was out of reach shows on the take under the drawing, so that one is solved again.
            args, stepped, drawn = motion_between.under(args, stepped, frames, sourced, sk)
    else:
        _require("between" not in stated, "between does not match the request")
    if drawn is None and (seat_fit or "along" in stated or offsets or phrase or braced or panel or passage or protect or palm):
        import numpy as np
        rebuilt, stepped, found = solved(args, stepped, base, frames, sourced, sk, lambda stage: None)
        if "loop" in result:
            import motion_versions
            found = motion_versions.close(found[0], found[1], None)
        if seat_fit:
            args = rebuilt
            _require(("eased" in stepped) == ("eased" in stated) and stepped.get("eased") == stated.get("eased"),
                     "Seat fit easing does not match the unmodified request")
            _require(stepped.get("seatFitReport") == stated.get("seatFit"), "Seat fit does not match the unmodified request")
            if lap_fit:
                _require(stepped.get("lapFitReport") == stated.get("lapFit"), "Lap fit does not match the unmodified request")
        # Eyes and jaw can be animated after the solve.
        joints = [j for j in solver.BODY if j not in (*motion_face.EYES, motion_face.JAW)]
        if seat_fit:
            joints = [j for j in range(found[0].shape[1]) if j not in (*motion_face.EYES, motion_face.JAW)]
        if palm:
            joints = sorted(set(joints).union(*(solver.SIDES[h["joint"][:-5]]["fingers"] for obj in args["objects"]
                                               for h in obj.get("held", ()) if "palmPose" in h)))
        if offsets and motion_rules.rule() >= 59:
            for obj in args["objects"]:
                for hold in obj.get("held", ()):
                    if hold.get("gripApproach") == "pinch":
                        joints = sorted(set(joints).union(solver.SIDES[hold["joint"][:-5]]["fingers"]))
        _require(("along" in stepped or (seat_fit or offsets or phrase or braced or panel or passage or protect or palm) and "along" not in stated)
                 and np.allclose(found[1].astype(np.float32), data["root_positions"], atol=1e-6, rtol=0)
                 and np.allclose(found[0][:, joints].astype(np.float32), data["local_rot_mats"][:, joints], atol=1e-6, rtol=0),
                 ("Lap fit" if lap_fit else "Seat fit" if seat_fit else "Palm pose" if palm else "Grip offset" if offsets else "Phrasing" if phrase else "Panel reach" if panel else "Braced step" if braced else
                  "Passage fit" if passage else "Touch protection" if protect else "Pelvis movement")+" does not match the delivered motion")
    leans = known_leans(args, stated, solver.replay(data, sk), sk)
    args, stepped = leaning(args, leans), leaning(stepped, leans)
    details = []
    keys = assess(args, stepped, notes, data, sk, base, sourced, stated.get("detours", []), details, ways, selection=selection, solved=drawn)
    if "between" in stated:
        keys["between"] = stated["between"]
    if lent is not None:
        keys["reachLean"] = lent
    surface_advice(original, keys)
    if feedback:
        keys["wayRequests"] = feedback
    if motion_rules.rule() >= 6 and "interaction" in stated:
        import motion_fixes
        states = motion_fixes.verify(args, stated["interaction"], details)
        if states:
            keys["repairTrials"] = states
    if "ways" in keys:
        import motion_ways
        motion_ways.verify(stated.get("ways"), keys)
    if leans:
        keys["leans"] = leans
    if "eased" in stated:
        keys["eased"] = stepped["eased"] if seat_fit else eased
    for row in (*stated.get("pins", ()), *stated.get("fewerPins", ())):
        # The job is not known here, the rest of a pin is.
        _require(re.fullmatch(r"jobs/[^/]+/motion\.npz", row.pop("source", "")), "pins do not name the delivered motion")
    keys["pins"], keys["segments"] = pins("", args, frames)
    for row in keys["pins"]:
        row.pop("source")
    keys["fewerPins"] = fewer(keys["pins"], args, solver.replay(data, sk), sk)
    keys = json.loads(json.dumps(keys))
    if motion_rules.rule() >= 58:
        for name in ("graspFit", "surfaceFit"):
            if name in keys:
                _require(_same_edits(keys[name], stated.get(name)), f"{name} edits do not match the verified proposal")
        for row, given in zip(keys.get("ways", ()), stated.get("ways", ())):
            _require(_same_edits(row, given), "Ways poses do not match the verified proposal")
    for name in ("interaction", "rules", "fewerPins", "allowedTouch"):
        if name not in stated:
            keys.pop(name, None)                               # Written by an engine that did not know it yet.
    # `passed` comes last, so that an edited report names the edited part.
    for name in sorted({*keys, *stated}, key=lambda name: (name == "passed", name != "clearance", name)):
        if name not in keys or name not in stated or not alike(keys[name], stated[name]):
            raise ValueError("Key pose summary disagrees with its measurements" if name == "passed" else
                             f"{name.capitalize()} does not match the delivered motion")
    targets, contacts = keys["targets"], keys["contacts"]
    scores = {"score": keys["interaction"]["score"]} if "interaction" in keys else {}
    if "scoreV2" in keys.get("interaction", {}):
        scores["scoreV2"] = keys["interaction"]["scoreV2"]
    return dict(schema=SCHEMA_ID, passed=keys["passed"], **scores,
                poses=len(args["poses"]), overlaps=len(keys.get("clearance", ())),
                targets=len(targets), failedTargets=sum(not row["passed"] for row in targets), contacts=len(contacts),
                failedContacts=sum(not row["passed"] for row in contacts),
                outOfReach=sum(row["maxShortfallMetres"] > TARGET for row in keys["reach"]),
                maxTargetErrorMetres=max((row["errorMetres"] for row in targets), default=None),
                maxContactDriftMetres=max((row["maxDriftMetres"] for row in contacts), default=None))
