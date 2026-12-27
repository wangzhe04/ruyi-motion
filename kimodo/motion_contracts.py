"""The contracts that the Ruyi workbench shows to a model, each short enough to be shown whole.

Ruyi gives a model one tool at a time. Its tool_open shows 1,200 characters of a description and the parameters as they are up to 6,000 characters; from
longer ones it leaves sixteen names with sixty characters each. It adds a few words of its own, and in four large tools it cuts every description of a
field after 150 characters. So here every tool has at most LIMIT characters, description and parameters together, and those four are written in small
pieces, each at the field that it is about.

Only words are written here. Types, choices and what is required come from the contracts in plugin.py, and requests are held to those as before. A field
without words here shows as motion_short writes it, a part of a field is named with the whole. The full contract is one question away: motion_guide with
contract. Standard library only."""
import json

from motion_short import BY_HOSTS as PLAIN, EACH, Short, at, first, loose, size

LIMIT = 6000                                   # characters of one tool, description and parameters as JSON without blanks
CUT = 150                                      # Ruyi cuts longer descriptions of fields in these tools
SMALL = "motion_keyframe", "motion_scene", "motion_follow", "motion_asset_import"
OPENED = dict(description=1200, parameters=6000)    # characters that tool_open shows, with what Ruyi adds: some words for every tool that starts a job

DESCRIPTIONS = {
    "motion_keyframe":
        "Make a motion from key poses or change a finished one (base): things in hands, places, steps, furniture, cars. Metres, degrees, 30 fps, Y up. The person stands "
        "at the origin facing +Z without base, +X is their left, their right is negative x. * is required. Takes a cup: "
        "{\"objects\":[{\"name\":\"cup\",\"origin\":[-0.2,1,0.45],\"held\":[{\"joint\":\"right-hand\",\"startFrame\":30,\"endFrame\":61}]}],\"poses\":[{\"frame\":0},"
        "{\"frame\":30,\"rightHand\":{\"position\":[-0.2,1,0.45],\"thumb\":[0,1,0]}},{\"frame\":60,\"rightHand\":{\"position\":[-0.2,1.3,0.35]}}]}. "
        "More: motion_guide {\"contract\":\"motion_keyframe\",\"fields\":[\"poses.leftHand\"]}.",
    "kimodo_generate":
        "Make one person move from an English sentence, one for each segment. A sentence cannot make the person hold or touch a thing, meet a place, take a number of "
        'steps or repair a finished clip: use motion_keyframe for the first three, motion_compose for a clip. Example: {"segments":[{"text":"A person waves with the '
        'right hand.","seconds":3}]}. samples makes several versions, pins keep poses, hands or feet of an earlier take. 30 fps, metres, Y up. Poll kimodo_status.',
    "motion_compose":
        "Join, cut, slow down, speed up or export finished clips. Slower, with feet that stay where they stand: "
        '{"clips":[{"source":"inbox/walk.npz","speed":0.8}],"lockFeet":true}. Leave lockFeet off for skating. Use the original motion.npz when possible. Clips overlap '
        "and fade into each other. Source frames count from 0. endFrame is the first frame left out. Set speed on a clip from 0.25 to 4. At 30 fps and without repeat its new "
        "length is round((frames-1)/speed)+1 frames. Omit speed with timeMap. Output is motion.npz at 30 fps. Use jobs/<id>/scene.json to cut and join everyone together. Before "
        "importing into a project, set unreal=true for Unreal or blender=true for Blender. G1 clips combine only with G1 and cannot export to Unreal. Poll kimodo_status "
        "and check result.warnings.",
    "motion_scene":
        "Make people shake hands, pass a cup, fight or carry a box together. Give each person poses or a clip. Metres, degrees, 30 fps. * is required. Two shake hands: "
        '{"performers":{"a":{"place":{"position":[0,0,-0.45]},"poses":[{"frame":0},{"frame":75}]},"b":{"place":{"position":[0,0,0.45],"yawDegrees":180},'
        '"poses":[{"frame":0},{"frame":75}]}},"touches":[{"who":"a.right-hand","on":"b.right-hand","as":"shake","startFrame":25,"endFrame":55}]}. '
        "An object needs keys, held or flights. A hold ends just before endFrame. You get one motion.npz per person with a shared clock and origin. Use jobs/<id>/scene.json "
        "in kimodo_review, motion_compose or motion_loop for everyone together. Poll kimodo_status. Check result.touches, result.between and warnings. Examples in "
        "motion_guide topic multi.",
    "motion_loop":
        "Make a motion repeat smoothly at 30 fps. Use one motion.npz or jobs/<id>/scene.json for everyone together. The last frame of the source window becomes the "
        "first pose of the next round. End the window on a frame that repeats the first pose. If none does, use searchFrames with one 30 fps motion.npz. Set loopMode to "
        "travel to keep horizontal movement or inPlace to remove it. The loop includes the closing pose, so periodFrames is one less than the window length. To play "
        "several rounds, use repeat on the clip in motion_compose. Poll kimodo_status.",
    "motion_follow":
        "Copy a person's movements from a film onto a skeleton with 77 joints. One visible person per shot. Read motion_guide topic video first. Allow minutes per shot. "
        "Poll kimodo_status. You get motion.npz and the camera in lens.json. Check the frames in result.look. Fit again with readings.npz as source, previous and all "
        "notes. * is required.",
    "motion_asset_import":
        "Turn one inspected humanoid clip into an editable motion. You get motion.npz on the SOMA skeleton with 77 joints at 30 fps. If several clips match, copy "
        "action, slot and armature exactly from the inspection. Blender and Unreal exports are off by default. Poll kimodo_status, then check the motion with "
        "kimodo_review.",
    "kimodo_review":
        "Check a motion in still pictures or watch it as a film. For a motion.npz with things in it, give views or set problems=true. In seconds you see the real skin "
        "and every solid. Red means too deep, purple means inside but allowed, green means touching. Without either you get a film, which takes minutes. A film of one person "
        "has at most 240 frames, so up to 10 seconds. Use start and seconds to pick a window. If you cannot open review.mp4, read sheet.png. It shows 12 frames with source "
        "numbers from 0 at 30 fps. Give frames to pick up to 16 instead. Set view to front, side, back or top for the right half of the film. Use follow to turn with the "
        "body. jobs/<id>/scene.json from motion_scene shows everybody and their things, as a film without views and problems. Then view sets the angle on the left, and "
        "closeups.png shows touches and overlaps. A source can also be motion.json or a video file (mp4, mov, mkv, webm). view has no effect on video sources.",
}
# Name of the field, with dots for what is inside; name[] is one row of a list, name.* everything inside. {a*: what, b} are the fields of that part, * is required.
# "" shows type and choices without a word, None only the type.
WORDS = {
    "motion_keyframe": {
        "poses": "In order, only what each decides, the rest flows on. A hand that stays is written again in the next pose.",
        "poses[]": "{frame or beat, name, holdFrames, like: repeats that pose, mirror: true, hit: through|stop|bounce, ease, shoulders}",
        "poses.support": "Carries weight: left-foot@ground, pelvis@seat; [] in the air. The same place and position twice in a row: it stays.",
        "poses.move": "The way starts here. walk, turn, run: the pelvis at both ends and no feet, the engine places the steps.",
        "poses.steps": "With walk, turn, run: so many footfalls, the closing one too.",
        "poses.pelvis": "{position: y 1.0 standing, 0.55 seated; yawDegrees 0 faces +Z, 90 +X; pitchDegrees + tips forward; rollDegrees + leans left; anchor, offset}",
        "poses.spine": "{leanDegrees + forward, sideDegrees + left, twistDegrees + left}",
        "poses.head": "{lookAt: [x,y,z] or a name} or {yawDegrees + left, pitchDegrees + down, rollDegrees + left}",
        "poses.leftHand": "{position: centre of the palm, anchor: place of a kit instead, offset, hover, swivelDegrees + elbow out, wristDegrees + to the palm, wristSideDegrees}",
        "poses.leftHand.space": "world if left out; pelvis, chest: [left, up, forward] from it; or an object, turning with it.",
        "poses.leftHand.palm": "Words: from the pelvis. [x,y,z]: in space.",
        "poses.leftHand.thumb": "Or where the thumb side points, in space: [0,1,0] for a cup, a sword.",
        "poses.leftHand.fingers": "Or {thumb, index, middle, ring, pinky: 0 straight, 1 closed; spread, shape}",
        "poses.leftHand.relax": "Idle: the arm hangs.",
        "poses.rightHand": "As leftHand.",
        "poses.leftFoot": "{position: sole under the ankle (floor y is groundMetres); yawDegrees 0 is +Z; pitchDegrees + heel up; swivelDegrees + knee out; space, anchor, pivot}",
        "poses.rightFoot": "As leftFoot.",
        "poses.pose": "Whole body: {preset: stand|relaxed|seated|crouch} or {source, frame}",
        "base": "A finished clip, what no pose writes stays: {source*, blendFrames, startFrame and endFrame: deliver only this part}",
        "objects": "Things in a hand or that move. In both hands: held by chest, both hands with space = its name.",
        "objects[]": "{name*, origin: where it lies and a hand closes, points: from there to the tip of a blade, keys: [{frame*, position, degrees}], flights}",
        "objects.held": "{joint*: left-hand|right-hand|chest|pelvis, startFrame*: the hand is at it, endFrame*: first frame without, snap: true with points or hangs, hangs}",
        "objects.drive": "A hand on it opens it: {strokes: [{to*: degrees or metres from shut, startFrame*, endFrame, style: gentle|normal|brisk|slam}]}",
        "kits": "Poses name its places as anchor: seat, pull. yawDegrees: where its front points.",
        "kits[]": "{preset*: chair|stool|house-door|cupboard|drawer|ladder|motorbike|sedan|compact|sports|suv|pickup|van|supercar|custom, name, position, side, measures}",
        "obstacles": "World metres: {name*, boxMin, boxMax, kind, soft} or {name*, shape: capsule|cylinder, from, to, radius}; object: moves with it, given as at 0 degrees",
        "contacts": "Keeps a hand or foot still: {joint*, startFrame*, endFrame*, object}. Not the hand on what it holds.",
        "frames": "",
        "continues": "Go on from {source*, frame}.",
        "ballistic": "Free flight: {startFrame*: last on the ground, endFrame*: landing}",
        "layers": "{alive: 0 to 1, settle, breath: {amplitudeDegrees, periodSeconds}}",
        "style": "{tired, heavy, proud, nervous, exaggerated: 0 to 1}",
        "draft": "Quick look, unmeasured.",
        "tempo": "Music: {bpm}",
        "speech": "",
        "chains": "Hair, cape, tail.",
        "offsets": "",
        "flow": "",
        "surface": "",
        "face": "",
        "groundMetres": "Default 0.",
        "characterScale": "",
        "glb": "",
        "blender": "",
        "unreal": "",
        "rootMotion": None,
    },
    "motion_scene": {
        "performers": "Map each short name (a, b) to one person. With place, write each as if alone at the origin facing +Z, +X to their left.",
        "performers[]": "{sourceStart, sourceEnd, contacts, ballistic, offsets, layers, surface, characterScale, style, tempo, speech, chains, face}",
        "performers.place": "Sets their place: {position: [x,y,z], yawDegrees: 0 faces +Z, 90 +X}. Objects, obstacles, places on partners and space 'scene' stay in scene metres.",
        "performers.poses": "As in motion_keyframe, same units and signs. For space or lookAt you can use b.left-shoulder, b.head, b.right-hand.",
        "performers.kit": "Instead of place: the kit this person uses, poses as if it stood at the origin. For a car with sides both left or right, car-left if it is named car.",
        "performers.mirror": "true: the poses are written for the left side of the kit, and this person is on its right one.",
        "performers.source": "A finished motion.npz instead of poses. With both, poses edit it.",
        "performers.startFrame": "With source: the scene frame where it starts. Its first pose waits until then, its last one stays.",
        "touches": "Left and right are each person's own. No hand position needed during a touch. {pumps: shake only, swivelDegrees: + out, tip, toleranceMetres}",
        "touches[]": "{who*: hand or foot that moves, e.g. a.right-hand, on*: target, e.g. b.left-shoulder, startFrame*, endFrame*: first frame without the touch}",
        "touches.as": "shake (same hand of both), clap, hold, clasp meet in the middle. rest: palm on the skin. grip: round an arm or leg. strike: full speed at startFrame.",
        "touches.on": "For take, name the thing. The hand in who touches it at startFrame and takes it a few frames later in objects.held. The giver stays until endFrame.",
        "touches.offset": "Metres along the partner's [left, up, forward].",
        "touches.meetAt": "Where hands meet at startFrame, in scene metres.",
        "touches.reaction": "Response to a blow. Strength (0.5 is a solid hit) or {strength, step, kind: hit|push|pull|bump, direction}.",
        "reactions": "A blow without a touch: {performer*, frame*, part*, strength, step, kind} and one of {direction: of the force} or {by: the hand or foot that hits}",
        "objects": "{name*, origin, keys, drive, held: [{joint*: a.right-hand, startFrame*, endFrame*, snap, leanDegrees, hangs}], points, flights, mechanism, axis}",
        "obstacles": "Solids as in motion_keyframe: {name*, boxMin, boxMax, object, shape, turn, center, axis, radius, thickness, points, soft, kind, ghost, from, to}",
        "kits": "{preset*, name, position, yawDegrees, side, row, steering, measures, anchors, parts, solids, without, sockets; sides: both instead of side for a car}",
        "frames": "Length for everyone. Default: the last pose, or the end of the longest source.",
        "tempo": "{bpm, firstBeatSeconds, countsPerPhrase; beats: seconds of each beat instead of bpm}. Poses use beat or count instead of frame.",
        "groundMetres": "",
        "unreal": "",
        "rootMotion": "Unreal only.",
        "glb": "",
        "blender": "",
    },
    "motion_follow": {
        "source": "inbox/film.mp4 (mp4, mov, mkv, webm, up to 128 MiB), jobs/<id>/readings.npz or inbox/readings.npz.",
        "read": "Only with a film: {start: seconds from the beginning of the film, seconds: how much of it}. Frame 0 of the readings is at start.",
        "read.cuts": "New shots in seconds from the beginning of the film even with start. Omit to find cuts, [] for none.",
        "read.crop": "[x, y, width, height] in pixels, at least 16 wide and high. Points notes then count from its corner.",
        "previous": "jobs/<id>/solution.npz from the same readings. Refit shots with new notes or cameras and drafts that now need a final fit.",
        "shots": "Fit only these shots, counting from 0. With previous, keep the others as they were.",
        "notes": "Send all notes even with previous. Left and right are the person's own.",
        "notes[]": "{kind*, why}. Add only that kind's fields. All except facing and points need {startFrame*, endFrame*: first frame without the note}.",
        "notes.kind": "",
        "notes.pelvis": "facing {frame*, pelvis*, chest*}. Degrees for both: 0 faces the camera, 90 the right edge of the picture, 180 away, -90 the left edge.",
        "notes.points": "points {frame*, points*: {leftWrist: [x,y]}}. Names as in joints. Image pixels, y down. After read.crop or --crop use pixels of the crop.",
        "notes.reading": "sides {reading*: right (left and right were read correctly) or changed (they were swapped), part: arms|legs|both}",
        "notes.side": "hand {side*, place*}. air {side*, height*: minimum metres off the floor}. stand {side*, on}. No air and stand together for the same foot.",
        "notes.place": "Where the hand rests.",
        "notes.on": "What stays planted. Start a new stand note after the foot turns flat on the floor.",
        "notes.limb": "depth {limb*, middle*: elbow or knee, end*: wrist or ankle}: metres nearer to the camera (+) or farther (-) than the shoulder or hip.",
        "notes.joints": "sure {joints*}. Trust these readings.",
        "notes.limbs": "ignore {limbs*, as: standing}. Ignore these readings. Give as only for legs cut off by the picture when the person stands.",
        "cameras": "One row per shot. Omit shot for a row covering all others. The fit finds missing values.",
        "cameras[]": "{shot, focalPixels, pitch: degrees, + looks up, roll, height: metres above the floor, distance: metres to the person}",
        "cameraPath": "jobs/<id>/lens.json for the same film or a file like it. One row per frame at 30 fps: {frame, eye, look, roll, fov}. Metres, Y up, floor at 0.",
        "proportions": "{leg, arm, shoulders, hips, neck} relative to the engine's body. 1 is the same size.",
        "starts": "Try different starts and keep the best. Default 2, or 1 with previous or draft.",
        "effort": "Use draft to see which notes are missing. Default final.",
    },
    "motion_asset_import": {
        "source": "Relative path from kimodo_info to the inspected clip.",
        "action": "Action name or FBX take.",
        "slot": "Action slot identifier.",
        "armature": "Armature object name.",
        "scene": "Use the evaluated Blender scene including NLA instead of choosing an Action.",
        "startFrame": "First source frame to use, counting from 0 within the clip.",
        "endFrame": "First source frame to leave out, counting from 0 within the clip.",
        "sourceFps": "Sampling rate for glTF (default 30) or override the source rate. Omit for UE JSON.",
        "buffers": "External glTF .bin files, e.g. inbox/hero.bin.",
        "bvhUp": "",
        "bvhForward": "",
        "facing": "",
        "scale": "Use 1 to keep the original metres. Default 1 for UE, otherwise the ratio of leg lengths.",
        "mapping": "Override by role, e.g. {hips: Pelvis}. Use null to disable an optional mapping.",
        "rootMotion": "",
        "groundOffsetMetres": "",
        "blender": "",
        "unreal": "",
        "glb": "Adds motion.glb for Godot, Unity and three.js.",
    },
    "kimodo_generate": {
        "segments": "In order. [{text*: one sentence in English, seconds*: 1 to 10}]. An empty text only with constraints.",
    },
    "motion_compose": {
        "clips": "In order. [{source*, startFrame, endFrame, speed, repeat: a closed loop so many times, blendFrames: overlap with the clip before, sourceFps}]",
        "blendFrames": "Overlap of two clips. Default 12, less for very short ones. Longer if feet slide in the join.",
    },
    # The workbench looks for the names inside phases and criteria before it offers phases, gestures, steps, pins and the clearance of the feet.
    "motion_audition": {
        "criteria": "Hard bounds over the whole clip: metres, m/s, degrees. Path and displacement are horizontal, rise is the end minus the start. The Loop bounds need loopMode, "
                    "maxSixPointPenetrationMetres needs groundMetres. Steps count new supports of a foot, both feet together once.",
        "criteria.*": "",
        "phases": "Windows [startFrame,endFrame) in order, not over each other, at least 3 frames each, all frames count from the start of the source. Up to 24 phases times clips. Not with intent.",
        "phases[]": "{limits, targets, scene, space, craft}: as beside phases, for this window. craft has no loop, additive or multi here.",
        "phases.startFrame": "",
        "phases.endFrame": "",
        "phases.intent": "step needs stepsMin and stepsMax, both 1.",
        "phases.gesture": "",
        "phases.hand": "For stop-hand, wave, lower-hand and point. Default right.",
        "phases.criteria": "As criteria, without the Loop bounds and pinTargets.",
        "phases.criteria.stepsMin": "",
        "phases.criteria.stepsMax": "",
        "phases.criteria.maxSixPointPenetrationMetres": "",
    },
}


def plain(schema):
    """Type and choices. Ranges are left to the refusal and to the full contract."""
    def bare(row):
        return {k: [bare(r) for r in v] if k == "anyOf" else bare(v) if k == "items" else v for k, v in row.items() if k not in ("minimum", "maximum")}
    return bare(loose(schema))


def told(schema, words, path):
    """A field with its words, and inside it the parts that have words of their own."""
    def said(row, text):
        return dict({"type": row.pop("type")} if "type" in row else {}, **({"description": text} if text else {}), **row)
    names = list(dict.fromkeys(key[len(path)+1:].split(".")[0] for key in words if key.startswith(path+".")))
    names = list(schema["properties"]) if names == ["*"] else names
    if not names and not words.get(path+"[]"):
        return dict(type=schema["type"]) if words.get(path, "") is None else said(plain(schema), words.get(path))
    out = row = dict(type=schema.get("type", "object"))
    if each := next((key for key in EACH if isinstance(schema.get(key), dict) and "properties" in schema[key]), None):
        out[each] = row = said(dict(type="object"), words.get(path+"[]"))
    if names:
        row["properties"] = {name: told(at(schema, name), words, f"{path}.{name}") for name in names}
    return said(out, words.get(path))


class Shown(Short):
    """The same tools as Short for a host that opens them one by one. There is no tool more: motion_guide has the full contracts."""

    asked = "motion_guide {contract}"

    def __init__(self, tools, listed, whole=()):
        self.tools, self.listed, self.whole = tools, listed, dict(whole)
        self.shown = {name: self.tool(name, row) for name, row in listed.items()}

    def tool(self, name, row):
        """Fields with words here first, in that order. The others show with as many of their own words as there is room for."""
        words, schema = WORDS.get(name, {}), row["inputSchema"]
        fields = schema["properties"]
        order = list(dict.fromkeys([key for key in words if key in fields]+list(fields)))
        whole = {key: told(fields[key], words, key) for key in order if key in words}
        text = DESCRIPTIONS.get(name) or row["description"].rstrip()
        if "motion_guide {\"contract\"" not in text:
            text = " ".join([text, *self.more(name)])
        rest = dict(row, inputSchema=dict(schema, properties={key: fields[key] for key in order if key not in words}))
        for limit in (320, 240, 160, 110, 70, 0):
            less = super().tool(name, rest, limit)["inputSchema"]["properties"]
            props = {key: whole.get(key) or (dict(type=fields[key]["type"]) if key in PLAIN and key not in schema.get("required", ()) else self.cut(name, fields[key], less[key])) for key in order}
            made = dict(row, description=text, inputSchema=dict(type="object", properties=props, required=list(schema.get("required", ()))))
            if len(text)+size(made["inputSchema"]) <= LIMIT:
                break
        return made

    def cut(self, name, schema, short):
        """A field without words here: not stricter than its contract, and not longer than the workbench shows."""
        if not {"type", "enum", "anyOf"} & schema.keys():
            # motion_plan takes the fields of motion_keyframe without checking them. The borrowed type is only a hint for a host.
            return {k: v for k, v in short.items() if k in ("type", "items", "description")} if "type" in short else short
        return dict(short, description=first(schema.get("description"), CUT)) if name in SMALL and len(short.get("description", "")) > CUT else short

    def see(self, name, *fields):
        return f"See motion_guide {json.dumps(dict(contract=name, **(dict(fields=list(fields)) if fields else {})))}."

    def contract(self, args):
        out = super().contract(args)
        name = out["tool"]
        if not args.get("fields") and self.shown[name]["description"] != self.tools[name]["description"]:
            out = dict(dict(tool=name, description=self.tools[name]["description"]), **out)
        return out
