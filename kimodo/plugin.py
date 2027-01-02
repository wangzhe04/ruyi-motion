"""Ruyi Motion Engine. stdio stays light. Each heavy operation runs in a private directory."""
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid

BASE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(BASE))
import motion_between_request
import motion_slips
import motion_contracts
import motion_credits
import motion_film
import motion_findings
import motion_hyperlink as rlink
import motion_library
import motion_listing
import motion_inputs
from motion_quality import LIMITS, quality_policy, requirements
import motion_rules
import motion_short
import motion_views
import ruyi_compute as compute

# An upgraded installation may point its entire studio at the previous data directory.
# Resolve only that trusted root. Jobs and artifacts beneath it still reject aliases.
HOME = (BASE / "studio").resolve()
HUB = BASE / "models/hub"
LOCK = json.loads((BASE / "models.json").read_text("utf8"))
MODELS = [k.split("/")[1] for k in LOCK if k.startswith("nvidia/Kimodo-")]
WITHOUT = ("This is the installation without models: motion_keyframe, motion_fit, motion_scene, reviews and deliveries work. "
           "For motion from a sentence, its scores and for reading films run Install.cmd of the public package.")
DEFAULT = "Kimodo-SOMA-RP-v1.2"
VERSION = "2.5.0-preview.1"
TOOLS = {}


def offline():
    for name in ("HF_TOKEN", "HF_TOKEN_PATH", "HUGGING_FACE_HUB_TOKEN", "CHECKPOINT_DIR", "HF_MODE",
                 "TRANSFORMERS_CACHE", "HF_ENDPOINT", "TEXT_ENCODER_URL", "TEXT_ENCODERS_DIR",
                 "HUGGINGFACE_CACHE_DIR", "HUGGINGFACE_HUB_CACHE",
                 # Everything is read from this disk. Kimi Code starts its servers with [::1] in NO_PROXY, on which httpx stops before a model is loaded.
                 *(name for proxy in ("NO_PROXY", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY") for name in (proxy, proxy.lower()))):
        os.environ.pop(name, None)
    os.environ.update(HF_HOME=str(HUB.parent), HF_HUB_CACHE=str(HUB), LOCAL_CACHE="true",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", GRADIO_ANALYTICS_ENABLED="False",
                      TEXT_ENCODER_MODE="local", TEXT_ENCODER="llm2vec", SERVER_NAME="127.0.0.1",
                      SERVER_PORT="7860", GRADIO_SERVER_NAME="127.0.0.1",
                      TOKENIZERS_PARALLELISM="false", kimodo_EMBED_CACHE_DIR=str(HOME / "embeddings"),
                      TEXT_ENCODER_DEVICE=os.getenv("RUYI_KIMODO_ENCODER", "cpu"))


def save(path, obj):
    # A host and its worker may publish the same file. Each process stages its own copy.
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), "utf8")
    # Windows readers can briefly hold the target without FILE_SHARE_DELETE.
    for attempt in range(50):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(.02)


def read(path):
    # Windows may deny a status read briefly while another process replaces the file.
    # Retry only this error, and surface persistent access problems to the caller.
    for attempt in range(10):
        try:
            return json.loads(path.read_text("utf8"))
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.02)


READERS = {
    **dict.fromkeys((".fbx", ".blend", ".glb", ".gltf"), "Look into it with motion_asset_inspect, then make a motion.npz of it with motion_asset_import."),
    ".bvh": "motion_asset_inspect and motion_asset_import read it. A BVH of the SOMA skeleton goes to kimodo_convert.",
    ".csv": "kimodo_convert reads a G1 .csv.",
    ".wav": "motion_listen reads the beat and the stressed words of a .wav.",
    ".npz": "It is a motion already: use motion_analyze, motion_compose, motion_loop or kimodo_review.",
    ".json": "motion_asset_import reads a sampled UE clip (.ruyi.json).",
    **dict.fromkeys((".mkv", ".mov", ".mp4", ".webm"), "kimodo_review shows the movement of a film, motion_follow copies the person in it."),
    ".bin": "It belongs to a .gltf: name it in buffers of motion_asset_inspect and motion_asset_import.",
    ".vrm": "A .vrm holds a character. Take its clip as .fbx, .glb or .bvh.",
}


def source(name, extensions, limit=64):
    real = motion_library.real(name)
    if (not isinstance(name, str) or not (real or name.startswith(("inbox/", "jobs/", "motions/")))
            or "\\" in name or ":" in name or ".." in name.split("/")):
        motion_library.meant(name)
        raise ValueError(f"{name!r} is not a path inside the studio. Copy the file into the folder inbox of the studio (root in kimodo_info) "
                         "and call it inbox/<file>. Results are jobs/<job id>/motion.npz.")
    if match := re.match(r"jobs/([a-fA-F0-9]{6,31})/", name):
        ident = motion_inputs.Jobs(HOME / "jobs").resolve(match[1])
        name = f"jobs/{ident}/"+name[match.end():]
    root = HOME.resolve()
    if name in rlink.snapshots:
        path = rlink.snapshots[name]
    elif real and ".npz" not in extensions:
        raise ValueError(f"{name} is a motion NPZ. This input takes {', '.join(sorted(extensions))}.")
    elif real:
        if __name__ == "__main__":
            # Admission needs skeletons only. Workers choose their own package before taking snapshots.
            from engine import light_package
            light_package()
        path = motion_library.path(root, name[5:])
    else:
        path = (root / name).resolve()
        if not path.exists() and path.is_relative_to(root):
            job = root / "jobs" / name.split("/")[1]
            state = {}
            try:
                state = json.loads((job / "status.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
            state = state if isinstance(state, dict) else {}
            if name.startswith("jobs/") and job != root / "jobs" and job.is_dir():
                raise FileNotFoundError(f"{name} does not exist. The job is {state.get('state', 'queued')}. " + (
                    "Wait for it with kimodo_status, then ask again." if state.get("state", "queued") in ("queued", "running")
                    else "Its kimodo_status names the files that it left."))
            raise FileNotFoundError(f"{name} does not exist. Results are jobs/<job id>/motion.npz, reviews motions/<review id>/.")
    cached = real and path.parent == root/"cache"/"real"
    if not path.is_relative_to(root) or not cached and path.relative_to(root).parts[0] not in ("inbox", "jobs", "motions"):
        raise ValueError(f"{name} leads out of the studio. Copy the file itself into inbox.")
    kind, takes = path.suffix.lower(), f"This input takes {', '.join(sorted(extensions))}."
    if path.is_dir():
        raise ValueError(f"{name} is a folder. {takes}")
    if kind not in extensions:
        raise ValueError(f"{name} is a {kind or 'nameless'} file. {takes} {READERS.get(kind, 'No tool of this engine reads it.')}")
    if not 0 < path.stat().st_size <= limit * 1024**2:
        raise ValueError(f"{name} is empty." if not path.stat().st_size else
                         f"{name} has {path.stat().st_size/1024**2:.0f} MiB. This input takes up to {limit} MiB.")
    return path


def ready_models():
    return [m for m in MODELS if any((HUB / ("models--nvidia--" + m)).glob("snapshots/*/model.safetensors"))]


def tool(name, description, props, required=()):
    if name in rlink.SUBMIT:
        props.update(
            priority=dict(type="string", enum=["interactive", "normal", "background"],
                          description="Queue priority, normally normal. Cannot change an existing job."),
            idempotencyKey=dict(type="string", minLength=1, maxLength=128, pattern=r"\S", description="Short name. Reuse only for identical retries."),
            expectedSources=dict(type="object", maxProperties=65, propertyNames=dict(maxLength=512),
                                 additionalProperties=dict(type="string", pattern="^[a-f0-9]{64}$"),
                                 description="Bind any declared source path to its expected SHA-256."))
    TOOLS[name] = dict(name=name, description=description, inputSchema={
        "type": "object", "properties": props, "required": list(required), "additionalProperties": False})


def enum(*values):
    return dict(type="string", enum=list(values))


def number(low, high, kind="integer"):
    return dict(type=kind, minimum=low, maximum=high)


def array(item, count):
    return dict(type="array", items=item, minItems=1, maxItems=count)


def string(description):
    return dict(type="string", description=description, minLength=1, maxLength=512)


BOOL = {"type": "boolean"}
REPAIR = dict(BOOL, description="Guarded root spike correction and floor lift with groundMetres. Does not "
              "enable foot locking or horizontal seam repair. Inspect accepted, skipped and rejected stages.")
FOOT_LOCK = dict(BOOL, default=False, description="Hold planted human feet. Step over slides if the other foot stands. Off for skating.")
FILE = string("Studio path, e.g. inbox/a.npz or jobs/<id>/motion.npz, or real/<id>.")
STUDIO_FILE = string("Path relative to the studio in kimodo_info.")
ID = {"type": "string", "pattern": "^[a-f0-9]{32}$"}
JOB_REF = dict(type="string", pattern="^[a-fA-F0-9]{6,32}$")
WAIT = number(0, 50)
TYPES = ("root2d", "fullbody", "left-hand", "right-hand", "left-foot", "right-foot", "end-effector")
FORMATS = ("kimodo", "soma-bvh", "g1-csv", "amass")
SOURCE_CLIP = dict(source=FILE, startFrame=number(0, 9599), endFrame=number(3, 9600),
                   sourceFps=number(1, 240, "number"))
GLB = dict(BOOL, description="Default false. true adds motion.glb for Godot, Unity, three.js and Blender: skeleton, a plain skinned figure, the clip and the things of the "
           "scene. Written without Blender in about a second.")
CLIP_NAME = dict(type="string", pattern="^[A-Za-z][A-Za-z0-9 _-]{0,47}$")
OTHERS = dict(array(FILE, 7), description="More motions that play at the same time in the same world, e.g. the partner of a fight. Each becomes a character of its own.")
TARGETS = array(dict(type="object", required=["joint", "frame", "position"], additionalProperties=False,
                     properties=dict(joint=enum("left-hand", "right-hand", "left-foot", "right-foot"),
                                     frame=number(0, 9599),
                                     position=dict(type="array", minItems=3, maxItems=3,
                                                   items=number(-10000, 10000, "number")),
                                     toleranceMetres=number(0, 10, "number"), falloffFrames=number(1, 120))), 32)
GROUND = number(-10000, 10000, "number")
LOOP_MODE = enum("travel", "inPlace")
tool("kimodo_info", "What is installed here: models, the studio folder, its inbox and recent jobs, UE sequence aliases, and the tools by task in rlink.agent.routes. "
     "Not needed before a motion. motion_guide topics engine, assets and delivery have examples.", {})
tool("kimodo_generate", "Describe one person's motion in English, one sentence per segment. For props, precise contact, positions or step counts use motion_keyframe. "
     "Edit clips with motion_compose or motion_keyframe with base. "
     "Returns a job id. Poll kimodo_status. NPZ + demo examples + skeleton-specific export. "
     "Use pins to preserve key poses or hands/feet from previous NPZ. 30 fps, metres, Y up.", {
         "model": enum(*MODELS) if MODELS else dict(type="string", description="None is installed here."),
         "device": enum("auto", "cuda", "cpu"),
         "segments": array(dict(type="object", properties={
             "text": dict(type="string", maxLength=512, description="English. Empty for constraints only."),
             "seconds": number(1, 10, "number")},
             required=["text", "seconds"], additionalProperties=False), 32),
         "samples": number(1, 8), "seed": number(0, 4294967295), "steps": number(1, 1000),
         "promptBatch": dict(type="object", additionalProperties=False,
             description="Opt in with {} for 2–8 independent segments in one model load. One clip per prompt, "
                         "same seed, no constraints or transitions. Optional single strict quality pass. "
                         "maxSeconds is a cooperative budget including queue time.",
             properties=dict(maxSeconds=dict(number(1, 3600), default=900))),
         "transition": number(1, 29), "postprocess": BOOL, "standardTPose": BOOL,
         "feet": dict(enum("held", "model"), description="SOMA only. held reduces sliding where feet are planted. Uncertain slide distances are null in candidates[].feet. "
                                                       "Use model for skating or to keep the original model output. The default is held with postprocessing and model without it."),
         "heading": number(-6.284, 6.284, "number"), "rootMargin": number(0, 1, "number"),
         "guidance": enum("nocfg", "regular", "separated"),
         "weights": array(number(0, 30, "number"), 2),
         "constraints": array(dict(type="object", description="Kimodo constraints.json item. "
                                   "root2d uses frame_indices and smooth_root_2d [[x,z],...]."), 128),
         "constraintFile": STUDIO_FILE,
         "pins": array(dict(type="object", properties={
             "source": FILE, "type": enum(*TYPES[1:-1]), "frames": array(number(0, 9599), 9600),
             "targetFrames": array(number(0, 9599), 9600)}, required=["source", "type", "frames"],
             additionalProperties=False), 64),
         "quality": dict(type="object", additionalProperties=False,
             description="Strict batches by default. per_candidate keeps passed samples and refills only the deficit. "
                         "A partial result requires explicit selection. Missing evidence fails a requested limit.",
             properties={"mode": enum("strict", "per_candidate"), "attempts": number(1, 4),
                         "targetAccepted": number(1, 8), "maxTotalSamples": number(1, 32),
                         "maxSeconds": number(1, 86400, "number"), "groundMetres": number(-10000, 10000, "number"),
                         **{k: number(0, upper, "number") for k, upper in LIMITS.items()}},
             minProperties=1),
         "replaceRange": dict(type="object", additionalProperties=False,
             description="Regenerate just this span of a matched master, bind expectedSources. Prompt duration must equal the interval at 30 fps, minimum 1s (center trimmed for shorter edits). Pins are relative to the span.",
             properties=dict(source=FILE, startFrame=number(0, 9599), endFrame=number(1, 9600), blendFrames=number(2, 120),
                             bodyPart=enum("fullbody", "upper-body", "lower-body", "head",
                                           "left-arm", "right-arm", "left-leg", "right-leg", "left-hand", "right-hand"),
                             strength=number(.01, 1, "number")),
             required=["source", "startFrame", "endFrame"]),
         "edit": dict(type="object", additionalProperties=False, required=["source", "frame", "joint", "position"],
             description="Move one joint at least 15 frames from both ends of the clip. The engine pins the surrounding motion and can retry a poor result. "
                         "For a second edit, use the first result as the source. Check edit.earlier for missed targets. "
                         "candidates[0].edit says whether it arrived, and in fix what to do if not. bind expectedSources. segments: one, with the sentence of the clip and its length in seconds, at most 10. "
                         "SOMA models only.",
             properties=dict(source=FILE, frame=number(0, 9599), joint=enum("pelvis", "left-hand", "right-hand", "left-foot", "right-foot"),
                             position=dict(type="array", minItems=3, maxItems=3, items=number(-10000, 10000, "number"), description="World metres, Y up, of the pelvis joint, palm centre or ankle."))),
         "review": BOOL,
         "reviewCandidate": dict(number(1, 8), description="With review=true, preview this published 1-based candidate. Default 1.")}, ["segments"])
tool("kimodo_convert", "Convert Kimodo NPZ to/from SOMA BVH, G1 MuJoCo CSV or SMPL-X AMASS. "
     "to glb makes motion.glb of any motion.npz as it is, with the things of its job, for Godot, Unity, three.js and Blender. Poll status.", {
         "source": FILE, "from": enum(*FORMATS), "to": enum(*FORMATS, "glb"), "sourceFps": number(1, 240, "number"),
         "credits": motion_credits.SCHEMA, "zUp": BOOL, "mujocoRestZero": BOOL, "standardTPose": BOOL, "others": dict(OTHERS, description=OTHERS["description"]+" Only with to glb."),
         "clipName": dict(CLIP_NAME, description="Only with to glb: what editors call the animation, e.g. walk. A loop gets -loop at its end, which Godot understands."),
         "clips": dict(array(dict(type="object", properties=dict(source=FILE, name=CLIP_NAME), required=["source", "name"], additionalProperties=False), 23),
                       description="Only with to glb: more motions of the same character in the same file, each an animation with its name. A set of moves for a game: idle, walk, run, jump.")},
     ["source", "to"])
tool("kimodo_review", "Look at a take. TO JUDGE A MOTION WITH THINGS IN IT write views (or problems): within seconds one sheet of still pictures shows the real skin "
     "and every solid with its shape, see-through where it hides the body, red where the body is too deep in it, purple where it is in it and let pass, green only where it touches. "
     "For an MP4 preview of a human NPZ without Blender, set quick=true and film=true. "
     "The default film uses Blender and takes minutes. "
     "retarget video (mp4, mov, mkv, webm), motion.json or Kimodo NPZ with Blender. Produces .blend, review.mp4, "
     "motion.json and report.json. At most 240 output frames, so 10 seconds need fps 24, which is taken if you leave fps out. NPZ sources can be up to 9600 frames. "
     "start and seconds select a time window (frame / sourceFps), a longer clip is cut off there. The film of an NPZ shows the same frame from two sides, the side on the left "
     "and three quarters from the front on the right, with the real skin (left limbs blue, right orange) and, for a motion_keyframe job or what was joined from one, its obstacles and objects. "
     "A robot or a request with rig gets a 15 point figure. The film is motions/<id>/review.mp4. "
     "Next to it is sheet.png, named as an artifact of the job: 12 frames spread over the film in a grid, each with its source frame number (frame 0 first, sourceFps defaults to 30), "
     "from both sides. It is for agents that cannot open a video. frames: up to 16 source frames to show instead, as the solver's report names them. After the end of the clip the last one is shown. Between samples of the film the nearest wins. "
     "view picks the right side of the film: front (default, three quarters), side, back, top, or follow, which goes round with the body's heading, smoothed, so a turn does not hide the hands. "
     "view does not apply to video sources and is not needed with views. "
     "jobs/<id>/scene.json of a motion_scene job shows everybody, each in an own colour, with their things: view is then the left half of every cell and another side the right half, "
     "and closeups.png shows every touch, and every place where one is inside another, from four sides. Look at both.", {
         "source": FILE, "seconds": number(.1, 10, "number"), "start": number(0, 3600, "number"),
         "fps": {"type": "integer", "enum": [24, 25, 30, 60]}, "sourceFps": number(1, 120, "number"),
         "rig": enum("reference", "hero", "compact"), "facing": enum("auto", "front", "back"),
         "description": string("Label"), "passes": number(0, 3), "step": number(1, 60),
         "focusSeconds": number(0, 10, "number"), "view": enum("front", "side", "back", "top", "follow"),
         "frames": dict(type="array", items=number(0, 10000000), minItems=1, maxItems=9600,
                        description="Source frames. Shows up to 16, evenly chosen to fit 36 pictures across views."),
         "viewOnly": dict(BOOL, description="Default false. true makes no film: only view.json, the file of the 3D player, for a whole motion.npz within a second or two. "
                                            "New masters bring theirs along, so this is for older ones, for files in inbox and for several motions together."),
         "others": dict(OTHERS, description=OTHERS["description"]+" Only with viewOnly."),
         "quick": dict(BOOL, description="Human NPZ only. Return views or problems as MCP images. Add film=true for MP4 + sheet, no .blend. Offscreen GPU or software."),
         "views": motion_views.VIEWS, "keyMoments": motion_views.MOMENTS, "problems": motion_views.PROBLEMS, "film": motion_views.FILM}, ["source"])
tool("kimodo_score", "Rank SOMA NPZ samples by cosine similarity to an English prompt using local TMR. Poll status.",
     {"text": string("One motion description"), "motions": array(FILE, 32),
      "device": enum("auto", "cuda", "cpu")}, ["text", "motions"])
XYZ = dict(type="array", minItems=3, maxItems=3, items=number(-10000, 10000, "number"))
SCENE = dict(array(dict(
    type="object", required=["joint", "mode"], additionalProperties=False,
    properties=dict(joint=enum("left-hand", "right-hand", "left-foot", "right-foot", "pelvis"),
                    mode=enum("contact", "avoid"), startFrame=number(0, 9599), endFrame=number(1, 9600),
                    position=XYZ, boxMin=XYZ, boxMax=XYZ, radiusMetres=number(0, .25, "number"),
                    toleranceMetres=number(0, .25, "number")),
    oneOf=[{"required": ["boxMin", "boxMax"], "not": {"required": ["position"]}},
           {"required": ["position"], "properties": {"mode": {"const": "contact"}, "radiusMetres": {"const": 0}},
            "not": {"anyOf": [{"required": ["boxMin"]}, {"required": ["boxMax"]}]}}]), 24),
    description="Static Y-up metres. Contact a world position, or contact/avoid a box with an optional joint "
                "radius. Zero-based [startFrame,endFrame) on the source for analysis or output for editing. "
                "Tests named joint points or spheres including linear motion between adjacent source samples. "
                "Inspect scene_constraints even for a completed job.")
REPAIR_SCENE = dict(BOOL, default=False, description="Try bounded human palm/ankle IK for scene constraints. "
                    "Corrections up to 8 cm. Pelvis and G1 are diagnostic only. Existing target keys take priority.")
tool("motion_analyze", "Measure a Kimodo NPZ without changing it. CPU only. Optional limits, loop closure and "
     "palm/ankle target checks (metres, Y up, absolute source frames). Wrist errors in targets[].wrist. Poll kimodo_status. "
     "For foot sliding report result.footSlide (low moving feet, end exclusive) separately from planted drift. "
     "With groundMetres, check bodyFloor advice on human clips even when limits pass. interaction.scene.groundMetres overrides groundMetres for interaction. "
     "interaction: {} judges grips, doors, effort, support, joints, flow and eyes of any human take with a score and the worst three things to fix. "
     "A done report may contain failed or inconclusive checks.", {
         **SOURCE_CLIP, "loopMode": LOOP_MODE, "groundMetres": GROUND, "targets": TARGETS, "scene": SCENE,
         "limits": dict(type="object", minProperties=1, additionalProperties=False,
                        properties={k: number(0, upper, "number") for k, upper in LIMITS.items()})}, ["source"])
TOOLS["motion_analyze"]["inputSchema"]["properties"]["limits"]["properties"]["maxPenetrationMetres"]["description"] = (
    "Maximum foot joint (ankle or toe) depth below groundMetres. Other body parts are advisory in motion_analyze.")
tool("motion_loop", "Create a 30 fps loop from one Kimodo NPZ. Matches endpoint poses and velocities. "
     "Includes one terminal closure key. inPlace removes horizontal drift. travel keeps it. "
     "Optional source window search at 30 fps only. The last frame of the source window becomes the first pose of the "
     "next round, so end the window on the frame that repeats the first. A clip that is a closed loop already stays "
     "whole. Without such a frame use searchFrames. To play or show several cycles give the result to motion_compose "
     "with repeat in its clip. periodFrames is always one less than the window. A key-pose job's held things "
     "go on into the loop (objects.json). jobs/<id>/scene.json as source closes a motion_scene for everybody at once. Poll kimodo_status.", {
         **SOURCE_CLIP, "loopMode": LOOP_MODE, "groundMetres": GROUND,
         "scene": SCENE, "repairScene": REPAIR_SCENE,
         "repair": REPAIR, "lockFeet": FOOT_LOCK,
         "blendFrames": number(3, 120), "searchFrames": number(0, 60), "expectedFrames": number(6, 3600),
         "unreal": dict(BOOL, description="Also writes a package for Unreal. Default true for a human skeleton: give false when nobody asked for it."), "blender": BOOL, "glb": GLB, "rootMotion": enum("travel", "inPlace", "pelvis")}, ["source", "loopMode"])
tool("motion_compose", "Full skeleton export or stitch clips in order. Prefer original Kimodo motion.npz "
     "over 15-point motion.json from kimodo_review (video pose estimate). One clip exports, 2+ crossfade "
     "with quaternion blending. Source frames zero-based, endFrame exclusive. Output motion.npz at 30 fps, "
     "blender=true writes both full.blend and source.fbx and reloads them (result.exportReadback). "
     "UE project writeback REQUIRES unreal=true even when no separate UE file was requested. "
     "Set blender=true for Blender project writeback. For native assets use motion_editor_import after local authorization. "
     "G1 only combines with G1, without UE. A clip's speed (0.25 to 4, 1.2 is 20 % faster) retimes the whole selected "
     "clip. At 30 fps without repeat it has round((frames-1)/speed)+1 frames before blending. A timeMap cannot shorten a clip. Things held in a hand "
     "by a motion_keyframe job go on into objects.json. Clips whose source is jobs/<id>/scene.json join whole motion_scene results: everybody is cut, faded "
     "and moved alike and stays in touch. Check result.warnings. Poll kimodo_status.", {
         "clips": array(dict(type="object", properties={
             "source": FILE, "startFrame": number(0, 9599), "endFrame": number(3, 9600),
             "sourceFps": number(1, 240, "number"),
             "speed": dict(number(.25, 4, "number"), description="Playback speed of this clip after startFrame and endFrame. "
                           "Not with timeMap. Frames you write in targets, scene and craft count in the output."),
             "repeat": dict(number(1, 20), description="1 plays once. Higher values repeat a closed loop without a fade. "
                            "For the whole motion.npz of motion_loop, not with timeMap. (frames-1)*repeat+1 frames."),
             "blendFrames": dict(number(3, 120), description="Overlap into this clip after resampling. Ignored on the first clip.")},
             required=["source"], additionalProperties=False), 24),
         "blendFrames": number(3, 120), "stabilizeFeet": BOOL,
         "alignHeading": dict(BOOL, default=True, description="Turn each clip to go on where the one before it was heading: by the "
                              "direction of travel if both move near the join, else by the hips. See seams[].headingDeltaDegrees. "
                              "false keeps every clip's own direction."),
         "phaseSearchFrames": dict(number(0, 30), description="Search within the overlap for a better fade phase. Preserves length."),
         "scene": SCENE, "repairScene": REPAIR_SCENE,
         "repair": REPAIR, "lockFeet": FOOT_LOCK,
         "repairSeams": dict(BOOL, default=False, description="Explicitly reduce excess horizontal acceleration "
                             "inside overlaps. May change root position up to 0.20 m. Protects target windows and support."),
         "targets": dict(TARGETS, description="Human palm and ankle IK targets. Output frames at 30 fps. "
                         "World coordinates in metres, Y up. Inspect final errors and effector_targets."),
         "groundMetres": GROUND,
         "loopMode": LOOP_MODE, "loopBlendFrames": number(3, 120),
         "expectedFrames": dict(number(3, 3600), description="Reject if the output duration changes (30 fps)."),
         "unreal": dict(BOOL, description="Required for UE project writeback. Defaults true for human skeletons."), "blender": BOOL, "glb": GLB,
         "rootMotion": dict(enum("travel", "inPlace", "pelvis"),
                            description="UE only: moving root (default), stationary, or pelvis travel (default of an in-place loop: "
                                        "the root stands still and the sway of the body is on the pelvis).")}, ["clips"])
if (BASE / "motion_scene.py").is_file():
    TOOLS["kimodo_generate"]["inputSchema"]["properties"]["scene"] = SCENE
if (BASE / "motion_space.py").is_file():
    from motion_space import SPACE
    for operation in ("kimodo_generate", "motion_compose", "motion_loop", "motion_analyze"):
        TOOLS[operation]["inputSchema"]["properties"]["space"] = SPACE
if (BASE / "motion_biomechanics.py").is_file():
    from motion_biomechanics import SCHEMA as BIOMECHANICS
    for operation in ("kimodo_generate", "motion_compose", "motion_loop", "motion_analyze"):
        TOOLS[operation]["inputSchema"]["properties"]["biomechanics"] = BIOMECHANICS
    for operation in ("motion_compose", "motion_loop"):
        schema = TOOLS[operation]["inputSchema"]
        schema["properties"]["repairBiomechanics"] = dict(
            BOOL, default=False, description="Explicitly try bounded edits for hard limb angle or isolated "
                                            "speed violations, protecting targets, support and scene windows.")
        schema["allOf"] = [{"if": {"required": ["repairBiomechanics"],
                                   "properties": {"repairBiomechanics": {"const": True}}},
                            "then": {"required": ["biomechanics"],
                                     "properties": {"biomechanics": {"required": ["limits"],
                                         "properties": {"limits": {"contains": {
                                             "properties": {"kind": {"const": "hard"}}}}}}}}}]
if (BASE / "motion_craft.py").is_file():
    from motion_craft import BRIEF as CRAFT_TYPES, SCHEMA as CRAFT
    # A client may validate before calling. Keep the internal craft contract strict.
    CRAFT_INPUT = {k: v for k, v in CRAFT.items() if k != "required"}
    CRAFT_INPUT["anyOf"] = [dict(required=fields) for fields in (["types"], ["keyFrame"], ["cueFrame", "effector"])]
    for operation in ("motion_compose", "motion_loop", "motion_analyze"):
        TOOLS[operation]["inputSchema"]["properties"]["craft"] = CRAFT_INPUT if operation == "motion_analyze" else CRAFT_TYPES
TOOLS["kimodo_generate"]["inputSchema"].update({
    "if": {"not": {"anyOf": [dict(required=[k]) for k in ("space", "scene", "biomechanics")]}},
    "then": {"properties": {"quality": {"anyOf": [dict(required=[k]) for k in LIMITS]}}}})
if "motion_audition" in rlink.SUBMIT:
    from motion_audition import CRITERIA
    audition_inputs = {k: value for k, value in TOOLS["motion_analyze"]["inputSchema"]["properties"].items()
                       if k not in ("source", "startFrame", "endFrame", "priority", "idempotencyKey", "expectedSources")}
    if "craft" in audition_inputs:
        audition_inputs["craft"] = CRAFT_TYPES
    if rlink.audition_support("referenceProfile"):
        audition_inputs["reference"] = dict(
            FILE, description="Optional separate approved NPZ on the same rig and sourceFps. Bind its SHA-256 "
                              "in expectedSources. Advisory style comparison only, never a hard gate or edit.")
    if rlink.audition_support("motionIntent"):
        from motion_intent import ACTIVITIES
        audition_inputs["intent"] = dict(enum(*ACTIVITIES), description="Optional movement evidence for ranking. "
                                         "Only explicit criteria are hard requirements. Always review the clip.")
    if rlink.audition_support("motionPhases") and "space" in audition_inputs:
        from motion_phases import schema as phase_schema
        audition_inputs["phases"] = phase_schema(audition_inputs, CRITERIA)
    if "phases" in audition_inputs and rlink.audition_support("suggestTimeMap"):
        from motion_time_suggestion import SCHEMA as TIME_SUGGESTION
        audition_inputs["suggestTimeMap"] = TIME_SUGGESTION
    tool("motion_audition", "Compare 1–12 existing Kimodo NPZ clips on CPU, without inference or edits. "
         "Use the same analysis requirements for all clips. Poll kimodo_status. Check audition_constraints "
         "before selecting a clip.", dict(audition_inputs, motions=array(FILE, 12), criteria=CRITERIA,
         briefId=dict(type="string", pattern="^[a-f0-9]{64}$")), ["motions"])
    if "reference" in audition_inputs:
        TOOLS["motion_audition"]["inputSchema"]["dependentRequired"] = {"reference": ["expectedSources"]}
    if "phases" in audition_inputs:
        TOOLS["motion_audition"]["inputSchema"]["not"] = {"required": ["phases", "intent"]}
    if "suggestTimeMap" in audition_inputs:
        TOOLS["motion_audition"]["inputSchema"]["dependentSchemas"] = {
            "suggestTimeMap": {"required": ["groundMetres", "expectedSources", "phases"],
                               "properties": {"motions": {"maxItems": 1}, "sourceFps": {"const": 30},
                                              "expectedSources": {"minProperties": 1, "maxProperties": 3},
                                              "phases": {"minContains": 1, "maxContains": 1,
                                                         "contains": {"required": ["intent"],
                                                                      "properties": {"intent": {"const": "stop"}}}}}}}
TOOLS["motion_analyze"]["inputSchema"]["properties"]["interaction"] = motion_views.INTERACTION       # after the audition took its copy
for operation in ("motion_compose", "motion_loop"):
    TOOLS[operation]["inputSchema"].update({
        "if": {"required": ["repairScene"], "properties": {"repairScene": {"const": True}}},
        "then": {"required": ["scene"]}})
if (BASE / "motion_time_map.py").is_file():
    from motion_time_map import SCHEMA as TIME_MAP, ALLOWED as TIME_MAP_OPTIONS
    schema = TOOLS["motion_compose"]["inputSchema"]
    schema["properties"]["timeMap"] = TIME_MAP
    schema["dependentSchemas"] = {
        "timeMap": {"required": ["groundMetres", "expectedSources"],
                    "propertyNames": {"enum": [*TIME_MAP_OPTIONS, "expectedSources", "idempotencyKey", "priority"]},
                    "properties": {"expectedSources": {"minProperties": 1, "maxProperties": 1},
                                   "clips": {"maxItems": 1,
                                             "items": {"propertyNames": {"enum": ["source", "sourceFps"]},
                                                       "properties": {"sourceFps": {"const": 30}}}}}}}
if rlink.ASSETS:
    import motion_asset
    motion_asset.register(tool, STUDIO_FILE, number, string, enum, BOOL)
if "motion_keyframe" in rlink.SUBMIT:
    import motion_continue
    import motion_keys
    import motion_versions
    tool("motion_keyframe", motion_keys.DESCRIPTION+" "+motion_contracts.PLAN_FIRST, dict(motion_keys.PROPERTIES, versions=motion_versions.SCHEMA), ["poses"])
if "motion_scene" in rlink.SUBMIT:
    import motion_cast
    tool("motion_scene", motion_cast.DESCRIPTION, dict(motion_cast.PROPERTIES), ["performers"])
if "motion_perform" in rlink.SUBMIT:
    import motion_listen
    import motion_perform
    tool("motion_perform", motion_perform.DESCRIPTION, dict(motion_perform.PROPERTIES), ["source"])
    tool("motion_listen", motion_listen.DESCRIPTION, dict(motion_listen.PROPERTIES), ["source"])
if "motion_fit" in rlink.SUBMIT:
    import motion_fit
    tool("motion_fit", motion_fit.DESCRIPTION, motion_fit.properties(FILE), ["kits"])
if "motion_follow" in rlink.SUBMIT:
    import motion_follow
    tool("motion_follow", motion_follow.DESCRIPTION, dict(motion_follow.PROPERTIES), ["source"])
STATUS = ("Poll by id or unique prefix (6+ digits). Wait up to {seconds} s. "
          "Use view=focus to see missed goals, conflicts, frames and next edits first. Use view=edits for complete proposed edit sets. "
          "Omit view for the full verified receipt. "
          "Only for recovery, scope=masters derives a separate receipt for all motion NPZ masters. Other outputs "
          "remain unverified. Rebuild previews using kimodo_review with expectedSources.")
tool("kimodo_status", STATUS.format(seconds=15),
     {"id": JOB_REF, "wait": number(0, 15), "scope": enum("masters"), "view": enum("focus", "edits")}, ["id"])
tool("kimodo_cancel", "Request cancellation of one running job.", {"id": JOB_REF}, ["id"])
PROJECT = {"type": "string", "pattern": "^[a-z][a-z0-9_-]{0,31}$"}
if rlink.planner():
    import motion_plan
    tool("motion_plan", "Check timing and poses. Give frame, support and pelvis or use way auto. "
         "Read-only. Full checks in motion_keyframe.",
         motion_plan.SCHEMA, ["poses"])
    tool("motion_guide", "Use actions for the index or named poses, example for a whole request, contract for the full tool schema. Read-only. "
         "For tool selection and examples ask topics=['engine']; for FBX, Blender, "
         "BVH, glTF or UE inputs ['assets']; for review, HyperLink and project handoff ['delivery']. "
         "topics: short craft knowledge, what to key, starting values, how to check, what to "
         "accept. motion_plan names the topics worth reading.", motion_plan.GUIDE_SCHEMA)
tool("motion_find", "Find recordings and motion_guide recipes or examples by action. Use real/<id> as an NPZ source. "
     "≈ marks unsure matches. With all it lists every recorded action. Recorded fingers do not move. Read-only, no job.", {
         "want": dict(array(dict(string("One action."), pattern=r"\S"), 4), description="1–4 Chinese or English sentences, one action each."),
         "count": dict(number(1, 5), default=3, description="Clips per sentence."),
         "all": dict(enum("zh", "en"), description="Instead of want: the names of all recorded actions, to choose by meaning.")}, [])
tool("motion_editor_inspect", "List locally granted editors. Supply project alias to read project revision, "
     "target and recent imported assets. Optionally supply asset to recheck a delivered asset's current bytes. "
     "No editor launched.", {"project": PROJECT, "asset": {"type": "string", "pattern": "^Ruyi(?:Set)?_[0-9a-f]{32}$"}})
tool("motion_editor_import", "WRITE to a locally authorized Blender/Godot/UE project. Create a NEW native "
     "asset, reload it in a second process and check poses. Source must be jobs/<id>/motion.npz from "
     "motion_compose, motion_loop, motion_perform, motion_asset_import, motion_scene or motion_keyframe. Join a take of motion_fit with motion_compose first. Pin its SHA-256 in expectedSources. First call motion_editor_inspect for revision. "
     "The final master must have unreal=true for UE or blender=true for Blender. Poll kimodo_status. "
     "Check result.rootReadback and nativeFeet for UE, projectRelativePath for Blender. "
     "For recovery inspect the current revision, then use verifyOnlyId and a new "
     "request key to verify an existing import without creating a second asset.", {
         "project": PROJECT, "expectedRevision": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
         "verifyOnlyId": dict(JOB_REF, description="Original motion_editor_import job id, requires editorVerifyOnly capability."),
         "source": STUDIO_FILE}, ["source", "expectedSources", "project", "expectedRevision"])
tool("motion_editor_playback", "WRITE a new action set into a locally granted Godot project. Supply 2–24 "
     "imported animations in playback order and bind each editor.json to its SHA-256 using expectedSources. "
     "First call motion_editor_inspect for revision. Poll kimodo_status.", {
         "project": PROJECT, "expectedRevision": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
         "actions": dict(type="array", minItems=2, maxItems=24, items=dict(
             type="object", additionalProperties=False, required=["name", "asset", "source"], properties={
                 "name": {"type": "string", "pattern": "^[A-Za-z][A-Za-z0-9_-]{0,47}$"},
                 "asset": {"type": "string", "pattern": "^Ruyi_[a-f0-9]{32}$"},
                 "source": {"type": "string", "pattern": r"^jobs/[a-f0-9]{6,32}/editor\.json$"}})),
         "blendFrames": dict(number(0, 120), default=6)},
     ["project", "expectedRevision", "actions", "expectedSources"])


def offered():
    """What this installation can do. Without models that is nothing of what a model makes."""
    found = rlink.capabilities()
    if not MODELS:
        found["capabilities"].update(dict.fromkeys(("localRegeneration", "promptBatch", "generationFingerprint", "reviewCandidate"), False))
        found["agent"]["routes"].pop("textOrPins", None)
    return found


def info():
    sequences = []
    if rlink.ASSETS:
        from motion_asset_access import registered
        sequences = registered()
    return dict(engine="Ruyi Motion Engine", version=VERSION, root=str(HOME), models=ready_models(), **({} if MODELS else {"default": None, "installation": "without models: motion_keyframe, motion_fit, motion_scene, reviews and deliveries. No kimodo_generate, no kimodo_score, no film as source of kimodo_review or motion_follow"}), **({"default": DEFAULT} if MODELS else {}),
                rlink=offered(), rules=motion_rules.told(), compute=compute.snapshot(), assetSequences=sequences,
                editor=str(BASE / "Editor.cmd") if MODELS else None, smplxUse="Internal non-commercial research only",
                ruyiLibrary=str(HOME / "motions"),
                inbox=[p.name for p in (HOME / "inbox").iterdir() if p.is_file()][:80],
                recent=[p.name for p in sorted((HOME / "jobs").iterdir(),
                        key=lambda p: p.stat().st_mtime, reverse=True)
                        if p.is_dir() and re.fullmatch(ID["pattern"], p.name)][:15],
                constraints=TYPES, example={"segments": [{"text": "A person walks forward.", "seconds": 3}],
                    "constraints": [{"type": "root2d", "frame_indices": [0, 89],
                                     "smooth_root_2d": [[0, 0], [0, 3]]}], "review": True},
                workflow="Start with rlink.agent.routes and the tools exposed by your host. For a source file "
                         "inspect it before generating. To copy a person in a film name the film as source of motion_follow. "
                         "Use relative paths under this root. For editing use pins or demo constraints. "
                         "Default exports SOMA BVH, G1 CSV or SMPL-X AMASS. Review covers first 8 s of reviewCandidate (default 1). "
                         "For other samples/intervals use kimodo_review. Keep NPZ for reuse. "
                         "Use motion_analyze for diagnosis and motion_loop to close one original NPZ. "
                         "For stitching, palm/ankle targets, Blender or UE5 call motion_compose on original NPZ files. "
                         "For Godot, Unity or three.js files call kimodo_convert with to=glb. "
                         "Foot locks and enhanced seam repair are separate opt-ins. "
                         "Poll kimodo_status with the existing id. Inspect checks and fidelity before reusing the master. "
                         "Use rlinkWait only on a HyperLink bridge that explicitly exposes it.")


def film_fps(args):
    """A film has at most 240 frames. What is longer than 8 seconds gets fewer of them per second."""
    return args.get("fps") or (24 if args.get("seconds", 0) > 8 else 30)


def review_times(args, count):
    """Film samples in source frames. Round off arithmetic noise at frame boundaries."""
    fps, rate, start = film_fps(args), args.get("sourceFps", 30), args.get("start", 0)
    seconds = args.get("seconds", min(8, 240 / fps))
    times = []
    for k in range(round(fps * seconds)):
        t = (start + k / fps) * rate
        if abs(t-round(t)) < 1e-9:
            t = round(t)
        if t >= count:
            break
        times.append(min(t, count-1))
    return times


def review_window(args, count, *, times=None):
    """First and last source frame a review of a clip of `count` frames shows."""
    if times is None:
        times = review_times(args, count)
    first = math.ceil(args.get("start", 0) * args.get("sourceFps", 30) - 1e-6)
    return first, math.floor(times[-1]) if times else first-1


def check_sheet_frames(args, count, *, times=None, notes=None):
    """Select the nearest film sample. A tie goes to the earlier picture. A frame after the end of the clip is its last one.

    A frame that the clip has and the film does not is refused: another picture under its name would be judged in its place."""
    if "frames" not in args:
        return
    if times is None:
        times = review_times(args, count)
    first, last = review_window(args, count, times=times)
    indices = set()
    for n in sorted(set(args["frames"])):
        if not len(times):
            raise ValueError(f"Frame {n} is not in the film. Change start and seconds to include source frames 0 to {count-1}.")
        if n < first and n < times[0] or n < count and n >= times[-1]+args.get("sourceFps", 30)/film_fps(args):
            raise ValueError(f"Frame {n} is not in the film. It shows frames {first} to {last}. Ask for frames in that range, or change start and seconds.")
        k = min(range(len(times)), key=lambda i: abs(times[i]-n))
        if notes is not None and times[k] != n:
            notes.append(f"Used film sample {times[k]:g} for frame {n}.")
        indices.add(k)
    picked = sorted(indices)
    args["frames"] = [round(times[k]) for k in picked]
    return picked


def review_request(args, notes):
    """Resolve only an unambiguous single master. Never substitute a pinned scene."""
    if (args.get("quick") and args["source"].endswith(".npz") and not motion_views.stills(args)
            and not args.get("viewOnly") and not args.get("film")):
        args["views"] = [args.get("view", "side")]
        notes.append("Used a sheet of stills for quick review.")
    match = re.fullmatch(r"jobs/([0-9a-f]{32})/(scene\.json|(?:[0-9]{2}/)?motion\.npz)", args["source"])
    count = None
    if match:
        job = HOME / "jobs" / match[1]
        if job.resolve() != HOME.resolve() / "jobs" / match[1]:
            raise ValueError("Invalid job")
        if match[2] == "scene.json":
            if (job / "scene.json").exists() or args["source"] in args.get("expectedSources", {}):
                motion_views.scene(args, notes)
                if args["source"].endswith(".npz"):
                    return review_request(args, notes)
                return motion_views.fit(args, notes)
            masters = [job / "motion.npz"] if (job / "motion.npz").is_file() else list(job.glob("[0-9][0-9]/motion.npz"))
            if len(masters) > 1:
                raise ValueError("This job has several takes. Choose one motion.npz from kimodo_status.")
            if not masters:
                return motion_views.fit(args, notes)
            relative = masters[0].relative_to(job).as_posix()
            args["source"] = f"jobs/{match[1]}/{relative}"
            notes.append(f"This job has no scene.json. Used {relative}.")
        folder = (HOME / args["source"]).parent
        if "frames" in args and folder.resolve() == folder:
            for file in ("edit.json", "report.json"):
                report = folder / file
                if report.is_file() and report.resolve().parent == folder:
                    count = read(report).get("frames")
                    if type(count) is int:
                        break
    if type(count) is int and count > 0:
        args["frames"] = sorted(set(args["frames"]))
        if motion_views.stills(args):
            motion_views.check_frames(args, count, notes)
        elif not args.get("viewOnly"):
            long = count/args.get("sourceFps", 30)
            beyond = [n for n in args["frames"] if len(review_times(args, count)) <= n < count]
            if beyond and long <= 10 and not {"start", "seconds", "fps", "sourceFps"} & args.keys():
                args["seconds"] = long
                notes.append(f"The film shows all {long:g} seconds of the clip, because you asked for frame {beyond[-1]}.")
            check_sheet_frames(args, count, notes=notes)
    motion_views.fit(args, notes)


def typed_arguments(value, schema):
    """JSON Schema accepts 3.0 as an integer. Normalize validated frame and count fields."""
    kind = schema.get("type")
    if isinstance(kind, list):                      # A place is an object or [x, y, z].
        kind = "array" if isinstance(value, list) else "object" if isinstance(value, dict) else None
    if kind == "integer" and isinstance(value, float) and value.is_integer():
        return int(value)
    if kind == "array" and "items" in schema and isinstance(value, list):
        return [typed_arguments(item, schema["items"]) for item in value]
    if kind == "object" and isinstance(value, dict):
        props, more = schema.get("properties", {}), schema.get("additionalProperties")
        return {k: typed_arguments(v, props[k]) if k in props else typed_arguments(v, more) if isinstance(more, dict) else v for k, v in value.items()}
    return value


def checked_craft(args, said):
    """Most tools list only the craft types. All of them meet the full rules and answer with the same short errors."""
    from motion_craft import validate as validate_craft
    def checked(row, phase=None, path="craft"):
        if not isinstance(row, dict) or "craft" not in row:
            return row
        spec = typed_arguments(row["craft"], CRAFT)
        if isinstance(spec, dict):
            motion_inputs.craft(spec, path, said)
        validate_craft(spec, phase=phase)
        return dict(row, craft=spec)
    args = checked(args)
    if isinstance(args, dict) and isinstance(args.get("phases"), list):
        # Real phase bounds are checked with the phases themselves.
        args = dict(args, phases=[checked(row, (0, 9600), f"phases[{i}].craft") for i, row in enumerate(args["phases"])])
    return args


# What a host sends along in _meta of a submission: {"request": the digest of the request that somebody said yes to}.
JOB = "ruyi.hyperlink/job"


class NotApproved(ValueError):
    """A refusal that a host can tell from others without reading the sentence."""
    why = "request_changed"


def approved(meta):
    """The digest of the approved request, or None if the host sent none, as every host before Ruyi 3.4."""
    said = meta.get(JOB) if isinstance(meta, dict) else meta
    if said is None:
        return None
    digest = said.get("request") if isinstance(said, dict) else None
    if not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest):
        raise NotApproved(f"The approval in _meta {JOB} cannot be read. It is an object with the field request, 64 lowercase hexadecimal characters. Nothing was submitted.")
    return digest


CHANGED = ("This is not the request that was approved: its arguments are different, or this engine judges by other rules than the one that proposed it. "
           "Nothing was submitted. Propose the step again.")
ANOTHER = "A job with this idempotencyKey was made from another request than the approved one. It was left as it is, and nothing was submitted."


def require_tool(name):
    if name not in TOOLS:
        raise ValueError(f"There is no tool {name!r}. The tools are {', '.join(TOOLS)}. Start with kimodo_info or motion_guide.")


def call(name, args, meta=None, *, workbench=False, full=False, closed=None):
    """meta is what came with the call beside its arguments. Only an approval in it counts, and only for a submission."""
    from jsonschema import Draft202012Validator, ValidationError, validate
    import motion_fields
    require_tool(name)
    schema = TOOLS[name]["inputSchema"]
    fields, faults = [], []
    jobs = motion_inputs.Jobs(HOME / "jobs")
    shapes = dict(schema["properties"])
    if name == "motion_scene":
        shapes.update(motion_cast.FULL["properties"])
    if name == "motion_fit":
        shapes["request"] = BASE_TOOLS["motion_keyframe"]["inputSchema"]
    if "craft" in shapes:
        shapes["craft"] = CRAFT
        if "phases" in shapes:
            phase = shapes["phases"]["items"]
            shapes["phases"] = dict(shapes["phases"], items=dict(phase, properties={**phase["properties"], "craft": CRAFT}))
    if name == "motion_guide":
        shapes.update(action=shapes["actions"], topic=shapes["topics"])
    if name == "motion_find":
        shapes.update(query=shapes["want"], text=shapes["want"])
    extra = TOOLS["motion_keyframe"]["inputSchema"] if name == "motion_plan" and "motion_keyframe" in TOOLS else None
    args = motion_inputs.from_text(args, dict(type="object", properties=shapes), fields, "", extra)
    json.dumps(args, allow_nan=False)
    notes, original, changed = [], None, False
    if isinstance(args, dict):
        original = jobs.expand(args, []) if name in rlink.SUBMIT else None
        if name == "motion_keyframe" and "motion_plan" in TOOLS:
            shapes = {**motion_plan.SCHEMA, **shapes}
        if name in motion_fields.DRAWN:
            args = motion_fields.read(name, args, shapes, extra or schema, notes)
        args = jobs.expand(args, faults)
        changed = original is not None and original != args
        if name in motion_fields.DRAWN:
            motion_fields.pins(args, notes)
        motion_inputs.guesses(name, args, notes, faults)
        key = args.get("idempotencyKey")
        if valid_key(key) and not motion_inputs.FULL.fullmatch(key):
            notes.append(f"Hashed idempotencyKey to job {job_id(key)}. Reuse the same key for an identical retry.")
    if name == "kimodo_status" and isinstance(args, dict) and args.get("view") and "scope" in args:
        faults.append("scope=masters is a recovery receipt. Omit scope for view=focus or view=edits.")
    craft_error = False
    if "craft" in schema["properties"]:
        try:
            args = checked_craft(args, notes)
        except ValueError as exc:
            craft_error = True
            faults.append(str(exc))
    if name == "motion_keyframe" and "motion_plan" in TOOLS and isinstance(args, dict):
        # motion_plan takes the same request. What only it reads is no mistake here.
        if "versions" in args:
            args = motion_versions.keep_side(args)
        args = {k: v for k, v in args.items() if k in schema["properties"] or k not in motion_plan.SCHEMA}
    if name == "motion_plan" and isinstance(args, dict) and "wait" in args:
        # A copied keyframe request may include a wait. Validate it, but never advertise waiting on a read-only plan.
        args = args.copy()
        try:
            validate(args.pop("wait"), WAIT)
        except ValidationError as exc:
            faults.append("wait: "+exc.message)
    if name == "motion_find" and isinstance(args, dict):
        # A single search has no ordering ambiguity. Keep the normal validation for conflicting fields.
        terms = args.keys() & {"want", "query", "text", "all"}
        if len(terms) == 1 and "all" not in terms:
            field = next(iter(terms))
            if isinstance(args[field], str) or field in fields and isinstance(args[field], list):
                args = {**{k: v for k, v in args.items() if k != field}, "want": [args[field]] if isinstance(args[field], str) else args[field]}
    if name == "motion_guide" and isinstance(args, dict):
        # One of them is often asked for as a word instead of a list.
        for one, many in (("action", "actions"), ("topic", "topics")):
            if one in args and many not in args:
                args = {many if k == one else k: v for k, v in args.items()}
            if isinstance(args.get(many), str):
                args = dict(args, **{many: [args[many]]})
    checked = motion_slips.mend(args)[0] if name in ("motion_keyframe", "motion_plan") and isinstance(args, dict) else args
    if name == "motion_plan" and isinstance(checked, dict) and "ballistic" in checked:
        # The planner reads only complete flights. Unfinished windows still belong to keyframe validation.
        checked = dict(checked, ballistic=motion_plan._flights(checked))
    errors = [e for e in Draft202012Validator(schema).iter_errors(checked) if not (craft_error and "craft" in e.path)]
    if name == "motion_keyframe" and any(e.path and e.path[0] == "versions" for e in errors):
        raise ValueError(motion_versions.HELP)
    if name == "motion_scene" and isinstance(args, dict):
        schema = motion_cast.FULL
        errors.extend(Draft202012Validator(schema).iter_errors({k: v for k, v in args.items() if k in schema["properties"]}))
    if errors or faults:
        faults[:0] = motion_fields.omitted(notes)
    if errors:
        if len(errors) == 1 and not faults:
            exc = errors[0]
            if name in ("kimodo_status", "kimodo_cancel") and exc.validator == "anyOf":
                raise ValidationError("请填写任务 ID。Give the job ID as id or job.") from None
            if exc.validator != "oneOf" and name not in ("motion_keyframe", "motion_scene", "motion_perform", "motion_listen", "motion_fit", "motion_follow", "motion_plan", "motion_guide"):
                raise exc
        from motion_keys import explain
        for exc in errors:
            if name == "motion_plan" and exc.validator == "type" and list(exc.path) in (["objects"], ["obstacles"]):
                try:
                    motion_slips.odd({exc.path[0]: exc.instance})
                except ValueError as problem:
                    faults.append(str(problem))
                    continue
            if name == "motion_plan" and list(exc.path) == ["face"] and exc.instance in ("true", "false"):
                faults.append(f"Write face as {exc.instance} without quotes, or give a face object.")
                continue
            faults.append(explain(exc)+(motion_cast.longer(exc) if name == "motion_scene" else ""))
        if name == "motion_keyframe" and isinstance(checked, dict) and isinstance(checked.get("poses"), list):
            motion_keys.limb_controls(checked["poses"], lambda ok, message: None if ok else faults.append(message))
        if name == "motion_scene":
            faults.extend(motion_cast.other_faults(args, errors))
        raise ValueError("\n".join(dict.fromkeys(faults))) from errors[0]
    args = typed_arguments(args, schema)
    if name == "motion_scene" and faults:
        try:
            motion_cast.validate(motion_cast.prepared(args, notes))
        except ValueError as exc:
            faults.extend(str(exc).splitlines())
    if faults:
        raise ValueError("\n".join(dict.fromkeys(faults)))
    if name == "motion_plan" and extra:
        motion_inputs.plan_shapes(checked, extra)
    if name in ("motion_plan", "motion_keyframe"):
        motion_fields.anchors(args, notes)
    if name == "kimodo_review":
        review_request(args, notes)
    if name == "motion_find":
        if ("want" in args) == ("all" in args):
            raise ValueError('Give want or all, for example {"want":["pick up a cup"]} or {"all":"en"}.')
        return motion_inputs.receipt(motion_library.everything(args["all"]) if "all" in args else motion_library.find(**args), fields, notes)
    if name == "motion_guide":
        if "fields" in args and "contract" not in args:
            raise ValueError('Give the tool name with fields. 请同时写出工具名。'
                             '{"contract":"motion_keyframe","fields":["poses.leftHand"]}')
        if "contract" not in args:
            args, said = motion_slips.example(args)
            return motion_inputs.receipt(dict(motion_plan.guide(args), **({"readAs": said} if said else {})), fields, notes)
        query = dict(tool=args.pop("contract"), fields=args.pop("fields", []))
        if full:
            require_tool(query["tool"])
        found = (hosted() if workbench else shorter()).guide(query)
        reply = motion_plan.guide(args) if args else dict(schema="ruyi.motion.guide.v1", readOnly=True)
        return motion_inputs.receipt(reply | found, fields, notes)
    # Waiting belongs to this call alone. Keep it out of the request, approval and admission lock.
    seconds = args.pop("wait", 0) if name in rlink.SUBMIT else 0
    view = args.get("view") if name == "kimodo_status" else None
    try:
        result = dispatch(name, args, schema, meta, closed, notes=notes, original=original if notes or changed else None)
    except ValueError as exc:
        if left := motion_fields.omitted(notes) if notes else ():
            raise ValueError("\n".join([*left, str(exc)])) from exc
        raise
    if name in rlink.SUBMIT and notes and "id" in result and (left := [line for line in motion_fields.omitted(notes) if line.startswith(motion_fields.LEFT_OUT[1])]):
        # Whoever asks for the finished take later has to hear it as well. The receipt alone is soon forgotten.
        save(HOME / "jobs" / result["id"] / "omitted.json", left)
    said = motion_slips.told(args) if name in ("motion_keyframe", "motion_plan") else {}
    if name == "kimodo_status" and "scope" not in args:
        motion_between_request.offer(result, HOME / "jobs", lambda: DEFAULT in ready_models())
    if seconds and result["state"] == "running":
        result = poll(result, seconds, meta, closed)
    if name == "kimodo_info" and result.get("recent"):
        result["shortIds"] = [jobs.short(ident) for ident in result["recent"]]
    if "id" in result and "scope" not in args:
        import motion_summary
        if name in rlink.SUBMIT:
            jobs = motion_inputs.Jobs(HOME / "jobs")  # Admission may have added another matching prefix.
        result = motion_inputs.answer(motion_summary.answer(result, jobs, view), result)
    return motion_inputs.receipt(dict(result, **said) if said else result, fields, notes)


def poll(receipt, seconds, meta, closed):
    """A failed status check leaves the submission in effect."""
    ident = receipt["id"]
    try:
        result = call("kimodo_status", dict(id=ident, wait=seconds), meta, closed=closed)
        return dict(result, readAs=receipt["readAs"]) if "readAs" in receipt else result
    except Exception as exc:
        return dict(receipt, pollError=reason(exc), next=f'Check kimodo_status {{"id": "{ident}"}}. Do not resubmit.')


def _trial_status(ident):
    """A read-only lookup. Never poll, mark a queued job stopped or request cancellation."""
    if not re.fullmatch(ID["pattern"], ident):
        raise ValueError("Invalid trial ID.")
    job = HOME / "jobs" / ident
    record = job / "status.json"
    if record.resolve() != HOME.resolve() / "jobs" / ident / "status.json" or not record.is_file():
        motion_inputs.Jobs(HOME / "jobs").resolve(ident)
        raise ValueError("No completed trial here. Open the original studio or submit the complete candidate.")
    status = read(record)
    if status.get("id") != ident or status.get("state") != "done":
        raise ValueError("Use the shortRequest of a completed trial in this studio.")
    return rlink.checked_status(job, status)


def dispatch(name, args, schema, meta, closed=None, *, notes=None, original=None):
    written = typed_arguments(original, schema) if original is not None else args
    authored, asked = args, rlink.asked(written)
    request, given = (rlink.request_digest(name, written), approved(meta)) if name in rlink.SUBMIT else (None, None)
    if name in ("motion_keyframe", "motion_plan"):
        # After the digest, which is that of the request as it was sent and approved.
        args = motion_slips.mend(args)[0]
    if name in ("motion_keyframe", "motion_plan") and args.get("sequence"):
        import motion_trial_request
        expanded = motion_trial_request.expand(args, _trial_status)
        if expanded is not args:
            from jsonschema import validate, ValidationError
            contract = BASE_TOOLS["motion_keyframe"]["inputSchema"]
            try:
                validate(expanded, contract)
            except ValidationError as exc:
                raise ValueError("The stored trial no longer meets the keyframe contract. "+exc.message[:200]) from None
            args = typed_arguments(expanded, contract)
            motion_keys.validate(args)
    if name == "motion_keyframe":
        # What a caller wrote with beats, words and names of places, first with its frames and then with all of its numbers.
        import motion_sequence
        args = motion_sequence.expand(args)
        authored = motion_keys.timed(motion_continue.expand(args, HOME))
        if notes is not None:
            from motion_fields import held_origin
            held_origin(authored, notes)
        args = motion_keys.prepared(authored)
        if notes is not None and motion_keys.relative(args) and any(p.get("head") or p.get("spine") for p in args["poses"]):
            notes.append("Applied by to the base first, then the head and spine changes.")
    if name == "motion_scene":
        args = motion_cast.prepared(args, notes)
    if name == "motion_perform":
        args = motion_perform.prepared(args)
    if name == "motion_plan":
        from motion_kit import positions
        import motion_speech
        import motion_timeline
        import motion_sequence
        args = motion_timeline.expand(motion_speech.read(positions(motion_sequence.expand(args))))
    if name == "kimodo_info":
        return info()
    if name == "motion_plan":
        return motion_plan.plan(args, bool(ready_models()))
    if name == "motion_editor_inspect":
        from motion_editor import inspect_project
        return inspect_project(args.get("project"), args.get("asset"))
    if name in ("kimodo_status", "kimodo_cancel"):
        if "job" in args and "id" in args and args["job"] != args["id"]:
            raise ValueError("The values of job and id disagree. Give one job ID. 两个任务 ID 不同，请只填一个。")
        masters = name == "kimodo_status" and args.get("scope") == "masters"
        job = HOME / "jobs" / (args.get("id") or args["job"])
        if not re.fullmatch(ID["pattern"], job.name) or job.resolve() != HOME.resolve() / "jobs" / job.name:
            raise ValueError("invalid job")
        end = time.monotonic() + args.get("wait", 0)
        if not job.exists():
            raise ValueError("No job has this ID. Nothing was submitted under it.")
        if not (job / "status.json").exists():
            if time.time() - job.stat().st_mtime > 30:
                raise ValueError(NOT_STARTED)
            # Its admission is under way. The worker looks for a cancellation before it starts.
            if name == "kimodo_cancel":
                (job / "cancel").touch()
                return dict(id=job.name, state="cancelling")
            return dict(id=job.name, state="running", stage="queued")
        while True:
            status = read(job / "status.json")
            if status.get("id") != job.name:
                raise ValueError("Job identity mismatch")
            if status["state"] != "running":
                return rlink.checked_status(job, status, masters=masters)
            if (job / "process.json").is_file():
                import psutil
                owner = read(job / "process.json")
                try:
                    alive = psutil.Process(owner["pid"]).create_time() == owner["created"]
                except psutil.NoSuchProcess:
                    alive = False
                if not alive:
                    status = read(job / "status.json")
                    if status["state"] == "running":
                        ready = status.get("ready") or []
                        return dict(id=job.name, state="failed", code="motion.worker_stopped", error=stopped(job, ready), **({"ready": ready} if ready else {}))
                    return rlink.checked_status(job, status, masters=masters)
            elif name == "kimodo_status" and time.time() - (job / "status.json").stat().st_mtime > 30:
                if status.get("stage") != "queued":
                    raise ValueError("Submission outcome unknown. Inspect the existing job before retrying.")
                # Each worker registers itself first. A late one finds the cancellation and stops.
                (job / "cancel").touch()
                return dict(id=job.name, state="failed", code="motion.worker_stopped", error=NOT_STARTED)
            if name == "kimodo_cancel":
                (job / "cancel").touch()
                return {"id": job.name, "state": "cancelling"}
            remaining = end - time.monotonic()
            if remaining <= 0:
                return status
            delay = min(.25, remaining)
            if closed is None:
                time.sleep(delay)
            elif closed.wait(delay):
                return status
    args = dict(args)
    key = args.pop("idempotencyKey", None)
    priority = args.pop("priority", "normal")
    expected = args.pop("expectedSources", {})
    if key is None:
        if given not in (None, request):
            raise NotApproved(CHANGED)
        return submit(name, args, expected, HOME / "jobs" / uuid.uuid4().hex, priority, authored, asked, request)

    from filelock import FileLock
    if not valid_key(key):
        raise ValueError("Invalid idempotencyKey")
    # One short lock per studio covers admission only. A crashed server can never
    # silently resubmit a partially accepted operation with the same key.
    token = job_id(key)
    job = HOME / "jobs" / token
    from filelock import Timeout
    lock = FileLock(str(HOME / "submission.lock"))
    try:
        lock.acquire(timeout=15)
    except Timeout:
        raise ValueError("Other requests are being accepted. Nothing was submitted. "
                         "Repeat this call with the same idempotencyKey in a few seconds.") from None
    try:
        if never_started(job):
            if given not in (None, request):
                raise NotApproved(CHANGED)
            (job / "cancel").unlink(missing_ok=True)  # meant for the attempt that never started
            return submit(name, args, expected, job, priority, authored, asked, request)
        if job.resolve() != HOME.resolve() / "jobs" / token:
            raise ValueError("Invalid job")
        if not (job / "request.json").exists() or not (job / "status.json").exists():
            raise ValueError("Submission outcome unknown. Inspect the existing job before retrying.")
        original = read(job / "request.json")
        original.pop("priority", None)
        original.pop("authored", None)
        # An approval belongs to the job as admitted, even if the rules have changed.
        if given not in (None, original.pop("request", None) or request):
            raise NotApproved(ANOTHER)
        if original.get("name") != name:
            raise ValueError("idempotencyKey conflicts with an existing request")
        # Match the caller's words first, then saved jobs without a digest or with untyped numbers.
        if original.pop("asked", None) != asked and rlink.asked(
                dict(original.get("args", {}), expectedSources=original.get("expectedSources", {}))) != asked:
            original["args"] = typed_arguments(original["args"], schema)
            requested = dict(name=name, args=args, expectedSources=expected)
            if json.dumps(original, sort_keys=True) != json.dumps(requested, sort_keys=True):
                raise ValueError("idempotencyKey conflicts with an existing request")
    finally:
        lock.release()
    # Checking a completed delivery may read every output file.
    return call("kimodo_status", dict(id=token))


NOT_STARTED = "This job never started. Nothing was computed or written. Send the request again as a new job."


def job_id(key):
    return hashlib.sha256(("ruyi.hyperlink.v1/motion/" + key).encode()).hexdigest()[:32]


def valid_key(key):
    return isinstance(key, str) and 1 <= len(key) <= 128 and bool(key.strip())


def turned_down(params):
    """No job exists under the key of a failed submission, so its host need not look for one."""
    args = params.get("arguments") if isinstance(params, dict) and params.get("name") in rlink.SUBMIT else None
    key = args.get("idempotencyKey") if isinstance(args, dict) else None
    return valid_key(key) and not (HOME / "jobs" / job_id(key)).exists()


def reason(exc):
    """An operating system error carries full local paths. The file's name is enough for the caller."""
    if isinstance(exc, OSError) and exc.strerror:
        return exc.strerror + (": " + Path(str(exc.filename)).name if exc.filename else "")
    return str(exc) if isinstance(exc, ValueError) and "\n" in str(exc) else str(exc)[:800]


def never_started(job):
    """The log is opened before the worker. Without it an interrupted admission left only its request."""
    return not any((job / name).exists() for name in ("log.txt", "status.json", "process.json"))


def no_room(certain=False):
    """What to say if the drive of the studio is full, else nothing. certain: something could not be written there already."""
    free = shutil.disk_usage(next(place for place in (HOME, *HOME.parents) if place.exists())).free   # the folder may not be there yet
    if certain or free < 50*1024**2:
        return f"The drive of the studio has {free/1024**2:.0f} MB left, so it could write nothing more. Free some space before sending anything again. "
    return ""


def stopped(job, ready=()):
    """Tell the caller what is left of a job whose worker vanished, and what to do next. ready are the results that were finished before."""
    text = "Worker stopped before it finished, for example because the workbench or the computer was restarted. "
    if full := no_room():
        text = "Worker stopped before it finished. "+full
    try:
        name = read(job / "request.json")["name"]
    except (OSError, KeyError, TypeError, ValueError):
        name = ""
    if name in ("motion_editor_import", "motion_editor_playback"):
        return text + ("The project may already hold its asset. Call motion_editor_inspect" +
                       (f" with asset Ruyi_{job.name}" if name == "motion_editor_import" else "") +
                       " before importing again.")
    if ready and name == "motion_follow":
        return text + motion_film.again(ready[0]["path"])
    if ready:
        return text + "These results were finished before that and can be used: " + ", ".join(f"{row['path']} ({row['kit']})" if "kit" in row else row["path"] for row in ready) + ". Send a new job for what is missing only."
    return text + "Nothing was delivered. Send the request again as a new job."


def patched_master(origin, expected):
    """The recorded clip of this studio that a part is made again of, checked against its digest."""
    if origin in expected and motion_library.real(origin):
        if rlink.sha256(source(origin, {".npz"})) != expected[origin]:
            raise ValueError("Source version changed. Refresh the artifact before editing.")
        return dict(joints=77, fps=30, frames=motion_library.lookup(origin[5:])["frames"])
    if origin not in expected or not re.fullmatch(r"jobs/[a-f0-9]{32}/(?:[0-9]{2}/)?motion\.npz", origin):
        raise ValueError("A hash-bound Motion Engine master is required")
    source(origin, {".npz"})
    master = rlink.source_artifact(HOME, origin, expected[origin]) or {}
    if (master.get("role") != "master" or master.get("type") != "motion.clip"
            or master.get("fidelity") not in ("generated", "native_skeleton", "retargeted")):
        raise ValueError("Patch requires a recorded full skeleton")
    return master


def submit(name, args, expected, job, priority="normal", authored=None, asked=None, digest=None):
    faults = []
    for i, row in enumerate(() if name in rlink.ASSETS else args.get("scene", ())):
        start, end = row.get("startFrame", 0), row.get("endFrame", 9600)
        if start >= end:
            faults.append(f"scene[{i}].startFrame is {start} and endFrame is {end}. "
                          "Set endFrame above startFrame. The end is exclusive.")
        if "boxMin" in row:
            for axis, (low, high) in enumerate(zip(row["boxMin"], row["boxMax"])):
                if low >= high:
                    faults.append(f"scene[{i}].boxMin[{axis}] is {low} and boxMax[{axis}] is {high}. "
                                  f"Set the lower {'XYZ'[axis]} bound below the upper bound.")
    if faults:
        raise ValueError("\n".join(faults))
    if "space" in args:
        from motion_space import validate as validate_space
        validate_space(args["space"])
    if "biomechanics" in args:
        from motion_biomechanics import validate as validate_biomechanics
        validate_biomechanics(args["biomechanics"])
    if "craft" in args:
        from motion_craft import sources as craft_sources, validate as validate_craft
        validate_craft(args["craft"])
        for path in craft_sources(args["craft"]):
            source(path, {".npz"})
    if name in ("motion_compose", "motion_loop", "kimodo_review") and rlink.staged(args):
        from motion_cast_files import admit
        admit(name, args)
    elif name == "kimodo_generate":
        samples = args.get("samples", 1)
        if "promptBatch" in args:
            from motion_prompt_batch import validate
            validate(args)
            samples = len(args["segments"])
        if "quality" in args:
            settings = quality_policy(args["quality"], samples, external=bool(requirements(args)))
            samples = max(samples, settings["targetAccepted"])
        if requirements(args):
            from motion_quality import generation_preflight
            generation_preflight(args, args.get("model", DEFAULT))
        if "reviewCandidate" in args and (not args.get("review") or args["reviewCandidate"] > samples):
            raise ValueError("reviewCandidate requires review=true and a requested sample index")
        if args.get("model", DEFAULT) not in ready_models():
            raise ValueError(f"The model {args.get('model', DEFAULT)} is not installed. "+(
                WITHOUT if not MODELS else f"Installed are {', '.join(ready_models()) or 'none'}. Run Prepare.cmd of the public package again."))
        if args.get("feet") == "held" and "-SOMA-" not in args.get("model", DEFAULT):
            raise ValueError("Only feet of the SOMA models can be held. Leave feet out for this model.")
        mode = args.get("guidance")
        if len(args.get("weights", [])) != {"regular": 1, "separated": 2}.get(mode, 0):
            raise ValueError("regular needs one weight, separated needs two, otherwise omit weights")
        if "edit" in args:
            if "-SOMA-" not in args.get("model", DEFAULT):
                raise ValueError("edit works with the SOMA models")
            master = patched_master(args["edit"]["source"], expected)
            if master.get("joints") not in (30, 77) or master.get("fps") != 30:
                raise ValueError("edit needs a 30 fps clip with a SOMA skeleton")
            from motion_repose import validate as validate_edit
            validate_edit(args, master["frames"])
        if "replaceRange" in args:
            span = args["replaceRange"]
            master = patched_master(span["source"], expected)
            model = args.get("model", DEFAULT)
            family = (34,) if "-G1-" in model else (22,) if "-SMPLX-" in model else (30, 77)
            if master.get("joints") not in family or master.get("fps") != 30:
                raise ValueError("Patch requires a 30 fps source and a model from the same skeleton family")
            if "-G1-" in model and span.get("bodyPart") == "head":
                raise ValueError("G1 has no independent head joints")
            from motion_quality import generation_window
            generation_window(args, master["frames"])
            from motion_revise import frames_of, window
            if span["endFrame"] > master["frames"]:
                raise ValueError("Patch interval exceeds the recorded master duration")
            window(span, master["frames"], sum(frames_of(args["segments"], 30, max(30, span["endFrame"]-span["startFrame"]))))
        if args.get("constraintFile"):
            source(args["constraintFile"], {".json"}, 32)
        for pin in args.get("pins", []):
            source(pin["source"], {".npz"})
    elif name == "motion_editor_import":
        if "verifyOnlyId" in args and not rlink.capabilities()["capabilities"]["editorVerifyOnly"]:
            raise ValueError("This editor cannot perform verification-only recovery")
        from motion_editor import authorize, check_companions
        rlink.refuse_drafts(name, args, HOME)                  # Before anybody is told to make the files for the editor out of it.
        check_companions(args, authorize(args, expected, HOME))
    elif name == "motion_editor_playback":
        if not rlink.capabilities()["capabilities"]["editorPlayback"]:
            raise ValueError("Playback requires an updated editor")
        from motion_editor import authorize_playback
        authorize_playback(args, expected, HOME)
    elif name in ("kimodo_score", "motion_audition"):
        if name == "kimodo_score" and not MODELS:
            raise ValueError("kimodo_score compares motions with a sentence, and the model for that is not installed. "+WITHOUT)
        for path in args["motions"]:
            source(path, {".npz"})
        if name == "motion_audition":
            from motion_audition import validate
            if "reference" in args:
                source(args["reference"], {".npz"})
            pins = args.get("criteria", {}).get("pinTargets") if isinstance(args.get("criteria"), dict) else None
            if isinstance(pins, dict) and isinstance(pins.get("source"), str):
                source(pins["source"], {".npz"})
            if "maxPenetrationMetres" in args.get("limits", {}) and "groundMetres" not in args:
                raise ValueError("Supply groundMetres to measure penetration")
            validate(args)
    elif name in ("motion_analyze", "motion_loop"):
        if name == "motion_analyze" and args["source"].endswith("/scene.json"):
            raise ValueError("Analyze one performer at a time. Use "+args["source"][:-len("scene.json")]+"01/motion.npz for the first.")
        source(args["source"], {".npz"})
        if scene := args.get("interaction", {}).get("scene"):
            import motion_origin
            origin = motion_origin.of(args["source"])
            motion_views.check_scene(scene, [row["name"] for row in origin.things()[0]] if origin and origin.surrounded() else ())
        if args.get("searchFrames") and args.get("sourceFps", 30) != 30:
            raise ValueError("searchFrames requires a 30 fps source")
        if "maxPenetrationMetres" in args.get("limits", {}) and "groundMetres" not in args:
            raise ValueError("Supply groundMetres to measure penetration")
    elif name == "motion_compose":
        if "timeMap" in args:
            from motion_time_map import validate as validate_time_map
            validate_time_map(args, expected)
        if args.get("repairSeams") and len(args["clips"]) < 2:
            raise ValueError("repairSeams requires at least one transition")
        if args.get("loopBlendFrames") and "loopMode" not in args:
            raise ValueError("loopBlendFrames requires a loopMode")
        if "blendFrames" in args["clips"][0]:
            raise ValueError("First clip has no incoming transition")
        for clip in args["clips"]:
            path = source(clip["source"], {".npz", ".json"})
            if path.suffix.lower() == ".json" and "sourceFps" in clip:
                raise ValueError("motion.json carries its own frame rate")
    elif name in rlink.ASSETS:
        motion_asset.validate(name, args)
    elif name == "motion_keyframe":
        motion_keys.validate(args)
        for path in motion_keys.sources(args):
            source(path, {".npz"})
    elif name == "motion_scene":
        motion_cast.validate(args)
        for path in motion_cast.sources(args):
            source(path, {".npz"})
    elif name == "motion_perform":
        motion_perform.validate(args)
        source(args["source"], {".npz"})
    elif name == "motion_listen":
        motion_listen.validate(args)
        source(args["source"], {".wav"}, 256)
    elif name == "motion_fit":
        if "versions" in args.get("request", {}):
            raise ValueError("Use versions directly in motion_keyframe, outside motion_fit.")
        motion_fit.validate(args, BASE_TOOLS["motion_keyframe"]["inputSchema"], motion_keys.validate)
        if "source" in args:
            source(args["source"], {".npz"})
    elif name == "motion_follow":
        motion_follow.validate(args)
        if motion_film.is_film(args["source"]):
            motion_film.admit(args, source, HOME, "" if MODELS else WITHOUT)
        else:
            source(args["source"], {".npz", *motion_film.FILMS})
            if "previous" in args:
                source(args["previous"], {".npz"})
        if "cameraPath" in args:
            motion_follow.path_file(args["cameraPath"])           # Whether it fits the readings shows when there are some. The rest is told now.
    elif rlink.light(name, args):
        if name == "kimodo_review":
            motion_views.validate(args, ".npz")
        elif extra := sorted({"from", "outputFps", "zUp", "mujocoRestZero", "standardTPose"} & args.keys()):
            raise ValueError(f"{', '.join(extra)} belongs to the other formats. A GLB has the axes and the rest pose that its own format says.")
        clips = args.get("clips", ())
        for path in (args["source"], *args.get("others", ()), *(clip["source"] for clip in clips)):
            source(path, {".npz"}, 128)
        names = [args.get("clipName", ""), *(clip["name"] for clip in clips)]
        if clips and ("others" in args or len({text.lower() for text in names}) < len(names) or not names[0]):
            raise ValueError("clips needs clipName for the motion in source, a name of its own for every clip, and no others.")
    elif name in ("kimodo_review", "kimodo_convert") and any(key in args for key in ("others", "clips", "clipName")):
        raise ValueError("others belongs to viewOnly=true of kimodo_review and to glb of kimodo_convert, clips and clipName to glb alone. A film shows one person.")
    elif name == "kimodo_review":
        path = source(args["source"], {".json", ".npz", *motion_film.FILMS}, 128)
        if motion_film.is_film(path.name) and not MODELS:
            raise ValueError("The component that reads a film is not installed. "+WITHOUT)
        motion_views.validate(args, path.suffix.lower())
        report = path.parent / "report.json"
        if path.name == "motion.npz" and args.get("start") and report.is_file():
            long, rate = read(report).get("frames"), args.get("sourceFps", 30)
            if type(long) is int and args["start"]*rate >= long:
                seconds = args["start"]/rate
                retry = f"{seconds:.2f}" if round(seconds, 2) == seconds else str(seconds)
                raise ValueError(f"start is in seconds and the clip has {long/rate:.1f} of them. "
                                 f"Frame {args['start']:g} is start {retry}.")
        if motion_views.stills(args):
            motion_views.check_frames(args, read(report).get("frames") if path.name == "motion.npz" and report.is_file() else None)

        fps = film_fps(args)
        if round(args.get("seconds", 2) * fps) > 240 and (args.get("film") or not motion_views.stills(args)):
            raise ValueError(f"At most 240 frames: with fps {fps} a film has up to {240/fps:g} seconds. Leave fps out, or film the rest with start.")
    else:
        source(args["source"], {".npz", ".bvh", ".csv"})
    if rlink.draws(name, args) and DEFAULT not in ready_models():
        raise ValueError("between needs the motion model, and it is not installed. "+WITHOUT+" Leave between out for the take of the poses alone.")
    if job.parent.resolve() != HOME.resolve() / "jobs":
        raise ValueError("Invalid job directory")
    rlink.refuse_drafts(name, args, HOME)
    rlink.verify_inputs(args, expected, source)
    owed = motion_credits.gather(HOME, name, args)
    job.mkdir(exist_ok=never_started(job))
    if job.resolve() != HOME.resolve() / "jobs" / job.name:
        raise ValueError("Invalid job directory")
    request = dict(name=name, args=args, expectedSources=expected)
    if owed:
        request["creditDigest"] = rlink.delivery_digest(owed)
    if priority != "normal":
        request["priority"] = priority
    if authored and "kits" in authored:
        # Written against the names of a kit. The next car starts from these poses and not from their numbers.
        request["authored"] = {k: v for k, v in authored.items() if k not in ("idempotencyKey", "priority", "expectedSources")}
    if asked:
        request["asked"] = asked
    if digest:
        request["request"] = digest
    save(job / "request.json", request)
    initial = dict(id=job.name, state="running", stage="queued")
    save(job / "status.json", initial)
    environment = None
    if rlink.host_task(name, args):
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    elif rlink.cpu_task(name, args):
        if ACCELERATOR:
            ACCELERATOR.prepare(name, args)
        environment = cpu_environment()
    try:
        with (job / "log.txt").open("wb") as log:
            proc = (READY.take(job.name) if READY and rlink.cpu_task(name, args) else None) or subprocess.Popen(
                [sys.executable, "-I", "-X", "utf8", __file__, "worker", job.name],
                cwd=job, env=environment, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if READY:
            READY.follow(proc)
    except OSError:
        save(job / "status.json", dict(id=job.name, state="failed", error="Worker startup failed"))
        raise
    import psutil
    try:
        save(job / "process.json", dict(pid=proc.pid, created=psutil.Process(proc.pid).create_time()))
    except psutil.NoSuchProcess:
        if read(job / "status.json")["state"] == "running":
            save(job / "status.json", dict(id=job.name, state="failed", error="Worker startup failed"))
            raise RuntimeError("Worker startup failed")
    return initial


READY = None                                  # The worker that waits for the next short job. Only the server program has one.
ACCELERATOR = None


def solves_next(params):
    """Who plans or looks at a motion solves one next."""
    return isinstance(params, dict) and params.get("name") != "motion_find" and str(params.get("name", "")).startswith(("motion_", "kimodo_review"))


def cpu_environment():
    """What a worker without a model sees: no GPU, and one thread. Its arrays are small, so a second thread saves nothing, and on a busy
    machine the first one waits seconds for it at every bone. The numbers are the same to the bit."""
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    if ACCELERATOR:
        environment.update(ACCELERATOR.worker())
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        environment.setdefault(key, "1")
    return environment


# What most conversations need stands first in every list.
FIRST = "motion_keyframe", "motion_compose", "kimodo_generate", "motion_guide"
TOOLS = {name: TOOLS[name] for name in FIRST if name in TOOLS} | TOOLS
# How a workbench treats each tool: wait for a job of it, ask it, or just read its answer. Only tools that load a model need the card.
ROLES = dict(kimodo_status=dict(role="status", id="id", wait="wait"), kimodo_cancel=dict(role="cancel", id="id"))
for _name, _tool in TOOLS.items():
    _role = ROLES.get(_name) or (dict(role="submit", key="idempotencyKey") if _name in rlink.SUBMIT else dict(role="info"))
    if _name in ("kimodo_generate", "kimodo_score"):
        _role = dict(_role, gpu=True, cpu=dict(argument="device", value="cpu"))
    _tool["_meta"] = {"ruyi.hyperlink/tool": _role}


def public_tools(tools):
    """Add call options after building the workbench contracts and the schemas embedded in other requests."""
    out = dict(tools)
    for name in rlink.SUBMIT:
        schema = tools[name]["inputSchema"]
        props = dict(schema["properties"], wait=dict(WAIT, description="Seconds, 0-50. 等待秒数。"))
        out[name] = dict(tools[name], inputSchema=dict(schema, properties=props))
    schema = out["motion_compose"]["inputSchema"]
    if "timeMap" in schema.get("dependentSchemas", {}):
        timing = schema["dependentSchemas"]["timeMap"]
        allowed = timing["propertyNames"]["enum"]
        schema["dependentSchemas"] = dict(schema["dependentSchemas"], timeMap=dict(timing, propertyNames=dict(enum=[*allowed, "wait"])))
    for name in ("kimodo_status", "kimodo_cancel"):
        schema = tools[name]["inputSchema"]
        props = dict(schema["properties"], job=dict(JOB_REF, description="Alias for id."))
        if name == "kimodo_status":
            props["wait"] = WAIT
        out[name] = dict(tools[name], inputSchema=dict(schema, properties=props, required=[],
                                                       anyOf=[dict(required=["id"]), dict(required=["job"])]))
    out["kimodo_status"]["description"] = STATUS.format(seconds=WAIT["maximum"])
    return out


BASE_TOOLS = TOOLS
TOOLS = public_tools(BASE_TOOLS)
LISTED = motion_listing.shown(TOOLS)


def local_cli(command, options):
    """Expose exactly the same validated tool contracts to local shell pipelines."""
    if options == ["--help"]:
        print(json.dumps(LISTED[command], indent=2))
        return
    if options:
        raise SystemExit("Supply one JSON argument object on standard input or use --help")
    raw = sys.stdin.buffer.read(8 * 1024**2 + 1)
    if len(raw) > 8 * 1024**2:
        raise SystemExit("Request exceeds 8 MiB")
    payload = call(command, json.loads(raw) if raw.strip() else {})
    print(json.dumps(payload, allow_nan=False, ensure_ascii=False), flush=True)


MAX_WAITS = 32


# The poses of a scene appear in the list only under motion_keyframe.
WHOLE = {"motion_scene": motion_cast.FULL["properties"]} if "motion_scene" in TOOLS else {}


@functools.lru_cache(1)
def shorter():
    """The short list of the tools, see motion_short."""
    return motion_short.Short(TOOLS, LISTED, WHOLE)


@functools.lru_cache(1)
def hosted():
    """The list for the workbench, which opens one tool at a time, see motion_contracts."""
    return motion_contracts.Shown(BASE_TOOLS, motion_listing.shown(BASE_TOOLS), WHOLE)


def client_tools(client, full=False):
    """The workbench opens one tool at a time. Other clients get motion_contract with a short list."""
    if full:
        return None
    if client in motion_short.KNOWS:
        return hosted() if "motion_guide" in LISTED else None
    return shorter()


def image_blocks(payload):
    """Only completed review and version sheets, at fixed paths and with matching measured digests."""
    if not isinstance(payload, dict) or payload.get("state") != "done":
        return []
    result, ident = payload.get("result"), payload.get("id")
    if not isinstance(result, dict) or not ("quick" in result or "versions" in result) or not isinstance(ident, str) or not re.fullmatch("[0-9a-f]{32}", ident):
        return []
    import base64
    blocks, left = [], 4*1024*1024
    try:
        root = HOME.resolve()
        request = root/"jobs"/ident/"request.json"
        if request.resolve() != request:
            return []
        source = read(request)
        versions = source.get("name") == "motion_keyframe" and "versions" in source.get("args", {})
        if not versions and (source.get("name") != "kimodo_review" or source.get("args", {}).get("quick") is not True):
            return []
        artifacts = payload.get("rlink", {}).get("artifacts", ())
        for file in ("views.png", "problems.png", "sheet.png"):
            rel = f"jobs/{ident}/{file}" if versions else f"motions/{ident}/{file}"
            entry = next((a for a in artifacts if a.get("type") == "image" and a.get("path") == rel), None)
            if not entry or file not in result["files"]:
                continue
            path = root/rel
            if path.resolve() != path or not path.is_file() or path.stat().st_size > left:
                continue
            with path.open("rb") as stream:
                raw = stream.read(left+1)
            if len(raw) > left or not raw.startswith(b"\x89PNG\r\n\x1a\n") or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                continue
            left -= len(raw)
            blocks.append({"type": "image", "mimeType": "image/png", "data": base64.b64encode(raw).decode("ascii")})
    except (OSError, LookupError, AttributeError, TypeError, ValueError, RuntimeError):
        pass  # The receipt and the local artifacts are still the answer.
    return blocks


def serve(full=False):
    """One connection carries every session of a host. A waiting call must not hold up the others."""
    closed = threading.Event()
    try:
        _serve(full, closed)
    finally:
        closed.set()


def _serve(full, closed):
    structured, brief = False, client_tools(None, full)
    output = threading.Lock()
    waits = threading.BoundedSemaphore(MAX_WAITS)

    def send(reply):
        with output:
            print(json.dumps({"jsonrpc": "2.0", **reply}), flush=True)

    def run(params, structured, request=None, receipt=None):
        try:
            name, args = params["name"], params.get("arguments", {})
            if receipt is not None:
                payload = poll(receipt, args["wait"], params.get("_meta"), closed)
            elif name == motion_short.ASK and brief and name in brief.shown:
                fields = []
                args = motion_inputs.from_text(args, motion_short.CONTRACT["inputSchema"], fields)
                payload = motion_inputs.receipt(brief.contract(args), fields)
            elif name == "motion_guide":
                payload = call(name, args, params.get("_meta"), workbench=isinstance(brief, motion_contracts.Shown), full=full)
            elif request is not None and waiting(params):
                # Admit in stream order so the next cancel or retry sees this job. Only polling can run ahead.
                if name != "kimodo_status":
                    receipt = call(name, dict(args, wait=0), params.get("_meta"))
                    params = dict(params, arguments=dict(wait=args["wait"]))
                if (receipt is None or receipt["state"] == "running") and waits.acquire(blocking=False):
                    try:
                        threading.Thread(target=wait, args=(request["id"], params, structured, receipt)).start()
                        return None
                    except RuntimeError:
                        waits.release()
                # No wait available. A submission already has its answer.
                payload = receipt if receipt is not None else call(name, dict(args, wait=0), params.get("_meta"))
            else:
                payload = call(name, args, params.get("_meta"), closed=closed)
            if motion_findings.asked(params.get("_meta")):
                payload = motion_findings.beside(payload)
            result = {"content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}]}
            if name in ("kimodo_review", "kimodo_status", "motion_keyframe"):
                result["content"].extend(image_blocks(payload))
            if structured:
                result["structuredContent"] = payload
        except Exception as exc:
            said = brief and isinstance(params, dict) and params.get("name") in TOOLS and brief.refused(params["name"], exc) or reason(exc)
            result = {"isError": True, "content": [{"type": "text", "text": said}]}
            if structured and turned_down(params):
                result["structuredContent"] = dict(code="motion.refused", executed=False, error=said, **({"why": exc.why} if isinstance(exc, NotApproved) else {}))
        return result

    def wait(ident, params, structured, receipt):
        try:
            send({"id": ident, "result": run(params, structured, receipt=receipt)})
        except OSError:
            pass  # the host is gone
        finally:
            waits.release()

    def waiting(params):
        if not isinstance(params, dict) or params.get("name") not in ("kimodo_status", *rlink.SUBMIT):
            return False
        args = params.get("arguments")
        seconds = args.get("wait") if isinstance(args, dict) else None
        return type(seconds) in (int, float) and 0 < seconds <= WAIT["maximum"] and int(seconds) == seconds

    for line in sys.stdin.buffer:
        request = {}
        try:
            if len(line) > 8 * 1024**2:
                raise ValueError("Use constraintFile for large inputs")
            request = json.loads(line)
            if not isinstance(request, dict) or "id" not in request:
                continue
            method = request.get("method")
            params = request.get("params", {})
            if method == "initialize":
                version = params.get("protocolVersion")
                result = dict(protocolVersion=version if version in (
                    "2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25") else "2025-06-18",
                    capabilities={"tools": {}}, serverInfo={"name": "ruyi-kimodo", "version": VERSION},
                    instructions="motion_keyframe makes or changes a motion with things, places and steps. "
                    f"{motion_contracts.PLAN_FIRST} motion_compose joins, cuts and slows down finished clips. "
                    "kimodo_generate makes one person move from an English sentence. motion_guide has recipes, whole examples and the full contract of every tool, "
                    "topics engine for tool selection, assets for animation inputs, "
                    "delivery for review, HyperLink and editor handoff. kimodo_info says what is installed. Prefer existing masters to video proxies. "
                    "If running, poll kimodo_status with the same id. 收到 running 后用原 id 查进度。 A done job can still require review.")
                structured = result["protocolVersion"] in ("2025-06-18", "2025-11-25")
                client = (params.get("clientInfo") or {}).get("name")
                brief = client_tools(client, full)
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": list((brief.shown if brief else LISTED).values())}
            elif method == "tools/call":
                result = run(params, structured, request)
                if result is None:
                    continue
            else:
                raise KeyError(method)
            reply = {"id": request["id"], "result": result}
        except Exception as exc:
            reply = {"id": request.get("id") if isinstance(request, dict) else None,
                     "error": {"code": -32601 if isinstance(exc, KeyError) else -32700, "message": str(exc)[:200]}}
        send(reply)
        if READY and "result" in reply and solves_next(request.get("params")):
            READY.prepare()


if __name__ == "__main__":
    offline()
    for sub in ("jobs", "inbox", "motions"):
        (HOME / sub).mkdir(exist_ok=True, parents=True)
    if sys.argv[1] == "serve":
        from motion_acceleration import Host
        from motion_warm import Ready
        ACCELERATOR = Host()
        READY = Ready(Path(__file__).resolve(), cpu_environment)
        try:
            serve(full="--full" in sys.argv[2:] or os.getenv("RUYI_MOTION_TOOLS") == "full")
        finally:
            READY.close()
            ACCELERATOR.close()
    elif sys.argv[1] == "worker":
        if not re.fullmatch(ID["pattern"], sys.argv[2]):
            raise ValueError("job id")
        own = HOME / "jobs" / sys.argv[2]
        # The host can disappear between starting this process and recording it.
        import psutil
        save(own / "process.json", dict(pid=os.getpid(), created=psutil.Process().create_time()))
        from engine import work
        work(own)
    elif sys.argv[1] == "ready":
        import motion_warm
        own = motion_warm.wait_for_job(HOME, lambda name: re.fullmatch(ID["pattern"], name))
        import psutil
        save(own / "process.json", dict(pid=os.getpid(), created=psutil.Process().create_time()))
        from engine import work
        work(own)
    elif sys.argv[1] == "demo":
        from editor import launch
        from engine import run_model
        run_model({}, print, lambda device: launch() or {}, role="editor")
    elif sys.argv[1] == "cli":
        # Manual use only. Never accept CLI options or executable names from MCP.
        import runpy
        command = sys.argv[2]
        sys.argv = sys.argv[2:]
        if command in TOOLS:
            local_cli(command, sys.argv[1:])
        elif command in ("generate", "motion_convert", "run_text_encoder_server"):
            runpy.run_module("kimodo.scripts." + command, run_name="__main__")
        elif command in ("create_benchmark", "generate_eval", "embed_folder", "evaluate_folder", "parse_folder"):
            runpy.run_path(str(BASE / "benchmark" / (command + ".py")), run_name="__main__")
        else:
            raise SystemExit("Unknown Kimodo command")
