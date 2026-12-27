"""Inspect a source rig or import a selected animation. Keep numerical imports out of MCP discovery."""
import codecs
import json
from pathlib import Path
import subprocess
import sys
import tempfile

EXTENSIONS = {".fbx", ".blend", ".glb", ".gltf", ".bvh", ".json"}
OPERATIONS = ("motion_asset_inspect", "motion_asset_import", "motion_asset_ue")
SELECTION = ("armature", "action", "slot", "scene", "startFrame", "endFrame")
READER = ("sourceFps", "bvhUp", "bvhForward")


def register(tool, file, number, string, enum, boolean):
    axes = dict(bvhUp=enum("Y", "Z"), bvhForward=enum("X", "-X", "Y", "-Y", "Z", "-Z"))
    from motion_credits import SCHEMA as CREDITS
    common = dict(source=file, **axes,
                  restPose=dict(enum("auto", "file"), description="Use file to trust a bent bind pose. 自动判断，或用 file 保留弯曲的静止姿势。"),
                  soles=dict(enum("auto", "source"), description="Use source to skip sole tilt correction. 用 source 保留脚底倾角。"),
                  restSource=dict(file, description="Another clip of the same skeleton in which the person stands upright, e.g. inbox/stand.bvh. Only for a file whose rest pose is no standing body: "
                                  "the error or the warning asks for it."), credits=CREDITS,
                  buffers=dict(type="array", minItems=1, maxItems=16, uniqueItems=True, items=file,
                               description="External glTF .bin inputs, e.g. inbox/hero.bin."),
                  sourceFps=dict(number(1, 240, "number"), description="glTF sampling fps (default 30) or override source cadence. Omit for UE JSON."),
                  facing=enum("auto", "X", "-X", "Y", "-Y"),
                  scale=dict(number(.000001, 10000, "number"), description="Set 1 to keep original metres. Default 1 for UE, leg-length ratio otherwise."),
                  mapping=dict(type="object", maxProperties=64, propertyNames=dict(maxLength=64),
                               additionalProperties=dict(type=["string", "null"], minLength=1, maxLength=512),
                               description="Overrides by role, e.g. hips:Pelvis. null disables an optional mapping."))
    span = dict(startFrame=number(0, 1048574), endFrame=number(1, 1048575))
    tool("motion_asset_inspect", "Inspect trusted FBX, Blender (local trust required), GLB/glTF, BVH or sampled UE .ruyi.json. "
         "Read actions, slots, bone names, mapping and missing roles before motion_asset_import. "
         "Use motion_guide topics=['assets']. Poll kimodo_status.", common.copy(), ["source"])
    tool("motion_asset_import", "Retarget one inspected humanoid clip to editable SOMA 77 motion.npz, 30 fps. "
         "Use exact action, slot and armature from inspection for ambiguous matches. "
         "Source frame range is clip-relative [startFrame,endFrame). Optional blender/unreal exports default off. "
         "Poll kimodo_status. result.cameIn says in facts what came in: how long, what the body does from where to where, where feet stand, what is missing. Then review the master with "
         "kimodo_review.", dict(common, **span,
         action=string("Action name or FBX take"), slot=string("Action slot identifier"), armature=string("Armature object name"),
         scene=dict(boolean, description="Use evaluated Blender scene including NLA instead of selecting an Action."),
         feet=dict(enum("held", "source"), description="held (default): feet that stand stay where they stand, because another skeleton makes them slide. source leaves them as they come: for skating, "
                   "for a moonwalk, or if a hold looks wrong. See result.asset.rig.feet."),
         rootMotion=enum("travel", "inPlace"), groundOffsetMetres=number(-100, 100, "number"),
         blender=boolean, unreal=boolean, glb=dict(boolean, description="Adds motion.glb for Godot, Unity and three.js.")), ["source"])
    tool("motion_asset_ue", "Read one locally registered UE Animation Sequence via its trusted project. "
         "Get alias and sha256 from kimodo_info.assetSequences. No project saves. Poll kimodo_status, "
         "then use the resulting sequence.ruyi.json with motion_asset_import. For local batch export see ASSET_UE.md.",
         dict(alias=dict(type="string", pattern="^[a-z][a-z0-9_-]{0,31}$"),
              assetSha256=dict(type="string", pattern="^[a-f0-9]{64}$"), **span, fps=number(1, 240, "number")),
         ["alias", "assetSha256"])


def validate(operation, args):
    from plugin import source
    from motion_asset_access import check_blend, check_ue
    if args.get("startFrame", 0) >= args.get("endFrame", 1048575):
        raise ValueError("Use a nonempty frame range, endFrame exclusive")
    if operation == "motion_asset_ue":
        record = check_ue(args["alias"])
        if record["files"]["asset"]["sha256"] != args["assetSha256"]:
            raise ValueError("UE asset differs from the requested version")
        return record
    path = source(args["source"], EXTENSIONS, 128)
    ext = path.suffix.lower()
    if ext == ".json":
        if not args["source"].lower().endswith(".ruyi.json") or any(k in args for k in (*READER, *SELECTION[:3])):
            raise ValueError("Use sampled .ruyi.json, which has its own rate and action. For motion.json use motion_compose.")
    if ext == ".blend":
        check_blend(path)
    if args.get("scene") and (ext != ".blend" or "action" in args or "slot" in args):
        raise ValueError("Use scene=true only for Blender, without action or slot")
    if ext != ".bvh" and any(k in args for k in ("bvhUp", "bvhForward")):
        raise ValueError("Axis overrides apply to BVH only")
    if "restSource" in args:
        if args.get("restPose") == "file":
            raise ValueError("Choose restPose=file or restSource. 两者只能选一个。")
        other = source(args["restSource"], EXTENSIONS, 128)
        if other.suffix.lower() == ".blend":
            check_blend(other)
    if "buffers" in args:
        if ext not in (".gltf", ".glb"):
            raise ValueError("buffers apply to glTF only")
        total = path.stat().st_size + sum(source(name, {".bin"}, 128).stat().st_size for name in args["buffers"])
        if total > 128 * 1024**2:
            raise ValueError("glTF including sidecars exceeds 128 MiB")
    return path


def _skeleton(data):
    from motion_editor_rig import order
    names, parents = data.get("names"), data.get("parents")
    if (not isinstance(names, list) or not 1 <= len(names) <= 512 or
            not all(isinstance(n, str) and 0 < len(n) <= 512 for n in names)
            or len(set(names)) != len(names) or not isinstance(parents, list) or len(parents) != len(names)):
        raise ValueError("Expected 1–512 unique named bones with parents")
    order(parents)
    _transforms([data.get("rest")], len(names))


def _transforms(rows, joints):
    import numpy as np
    values = np.asarray(rows)
    if (values.shape != (len(rows), joints, 7) or values.dtype.kind not in "fiu"
            or not np.isfinite(values).all() or np.max(np.abs(values.astype(float))) > 1e7
            or np.max(abs(np.linalg.norm(values[..., 3:], axis=-1)-1)) > .01):
        raise ValueError("Expected finite Z-up world positions and unit xyzw quaternions")


def samples(data):
    if (not isinstance(data, dict) or data.get("schema") != "ruyi.asset.v1"
            or type(data.get("fps")) not in (int, float) or not 1 <= data["fps"] <= 240):
        raise ValueError("Expected ruyi.asset.v1 with 1–240 fps")
    _skeleton(data)
    meta, warnings = data.get("meta", {}), data.get("warnings", [])
    if (not isinstance(meta, dict) or not isinstance(warnings, list) or not all(isinstance(w, str) for w in warnings)
            or len(json.dumps([meta, warnings], allow_nan=False)) > 65536):
        raise ValueError("Invalid sample metadata")
    frames = data.get("frames")
    if (not isinstance(frames, list) or not 1 <= len(frames) <= 9600 or
            len(frames)*len(data["names"]) > 1_000_000):
        raise ValueError("Use up to 9600 samples and one million joint transforms")
    _transforms(frames, len(data["names"]))
    return data


def _blender(job, path, args, inspect, progress=None, poses=False):
    import motion_child
    from plugin import save, source, read
    with tempfile.TemporaryDirectory(dir=job) as tmp:
        directory = Path(tmp)
        if path.suffix.lower() in (".glb", ".gltf"):
            from motion_asset_gltf import stage
            path = stage(path, directory, args, source)
        elif path.suffix.lower() == ".bvh":
            # Blender takes a byte order mark for a part of the first keyword.
            with path.open("rb") as stream:
                if stream.read(3) == codecs.BOM_UTF8:
                    path = directory / "input.bvh"
                    path.write_bytes(stream.read())
        request = {k: args[k] for k in (*SELECTION, *READER) if k in args}
        save(directory / "request.json", dict(request, source=str(path), inspect=inspect, **({"poses": True} if poses else {})))
        command = [sys.executable, "-I", "-B", "-X", "utf8", Path(__file__).with_name("motion_asset_blender.py"), "request.json"]
        try:
            motion_child.run(command, cwd=directory, stdin=subprocess.DEVNULL, timeout=600, progress=progress)
        except subprocess.SubprocessError as exc:
            raise RuntimeError("Blender asset reader stopped or timed out. Check the job log and the source version.") from exc
        out = directory / "result.json"
        if out.resolve(strict=True) != out or out.stat().st_size > 256*1024**2:
            raise ValueError("Asset sample is too large. Select a shorter range.")
        result = read(out)
        if "error" in result:
            raise ValueError(result["error"])
        return result


def _inventory(data):
    meta = data.get("meta", {})
    rig = dict(names=data["names"], parents=data["parents"], rest=data["rest"], meta=meta)
    return dict(armatures=[dict(rig, name=meta.get("skeleton", "Skeleton"))],
                actions=[dict(name=meta.get("action", "Animation"), frames=len(data["frames"]))],
                fps=data["fps"], meta=meta, warnings=data.get("warnings", []))


def next_import(job, inventory, args):
    """Only suggest a complete MCP call for an unambiguous rig and action."""
    from motion_hyperlink import sha256
    from plugin import source
    if "alias" in args:
        sample = job / "sequence.ruyi.json"
        name = f"jobs/{job.name}/{sample.name}"
        request = dict(source=name, expectedSources={name: sha256(sample)})
    else:
        names = [args["source"], *args.get("buffers", []), *([args["restSource"]] if "restSource" in args else [])]
        request = dict(args, expectedSources={name:sha256(source(name, EXTENSIONS | {".bin"}, 128)) for name in names})
    rigs = inventory["armatures"]
    actions = inventory["actions"]
    if len(rigs) != 1 or not rigs[0]["rig"]["ready"] or len(actions) != 1:
        return dict(tool="motion_asset_import", needsSelection=True, common=request,
                    note="Check rig.ready and pick the intended armature, action and slot from asset.json before importing.")
    if not request["source"].lower().endswith(".json"):
        request.update(armature=rigs[0]["name"], action=actions[0]["name"], slot=actions[0]["slot"])
    return dict(tool="motion_asset_import", arguments=request)


def _poses(job, path, args, chosen, progress=None):
    """Poses from all over a file, for a rest pose that is no standing body: names, rows and where each one is."""
    from plugin import read
    if path.suffix.lower() == ".json":
        data = samples(read(path))
        some = sorted({round(k*(len(data["frames"])-1)/599) for k in range(600)})
        return data["names"], [data["frames"][i] for i in some], [dict(frame=i) for i in some]
    data = _blender(job, path, dict({k: v for k, v in args.items() if k not in SELECTION}, **chosen), False, progress, poses=True)
    return data["names"], data["poses"], data["posesAt"]


def looked_up(job, path, rig, args, chosen, progress=None):
    """This skeleton with poses of the whole file, or of the clip that restSource names, if its rest pose is crooked or may have tilted feet. Else as it is."""
    from motion_asset_rig import inspect_rig
    from plugin import source
    state = inspect_rig({k: v for k, v in rig.items() if k != "frames"}, args).get("restPose", {})
    if "crooked" not in state and ("soles" not in state or args.get("soles") == "source"):
        return rig
    if progress:
        progress("looking for a frame in which the person stands")
    other = args.get("restSource")
    if other:
        # Its own axes, if it is of another kind than the clip.
        args = {k: v for k, v in args.items() if k not in ("buffers", *(("bvhUp", "bvhForward") if not other.lower().endswith(".bvh") else ()))}
        names, rows, at = _poses(job, source(other, EXTENSIONS, 128), dict(args, source=other), {}, progress)
        at = [dict(row, source=other) for row in at]
    else:
        names, rows, at = _poses(job, path, args, chosen, progress)
    if missing := [name for name in rig["names"] if name not in names]:
        raise ValueError(f"restSource has another skeleton: it has no bone {', '.join(missing[:4])}. Name a clip of the same character.")
    order = [names.index(name) for name in rig["names"]]
    return dict(rig, poses=[[row[k] for k in order] for row in rows], posesAt=at)


def _inspect(job, inventory, args, path=None, progress=None):
    from motion_asset_rig import inspect_rig
    from plugin import save
    for number, rig in enumerate(inventory["armatures"]):
        _skeleton(rig)
        if path is not None and number < 4:
            rig = dict(rig, **{k: v for k, v in looked_up(job, path, rig, args, dict(armature=rig["name"]), progress).items() if k in ("poses", "posesAt")})
        inventory["armatures"][number]["rig"] = inspect_rig(rig, args)
        del inventory["armatures"][number]["rest"]
    inventory["next"] = next_import(job, inventory, args)
    save(job / "asset.json", inventory)
    # Keep status and MCP replies bounded even for libraries of clips.
    summary = dict(inventory, armatures=inventory["armatures"][:4], actions=inventory["actions"][:40],
                   armatureCount=len(inventory["armatures"]), actionCount=len(inventory["actions"]))
    if len(json.dumps(summary)) > 96000 or summary["armatureCount"] > 4 or summary["actionCount"] > 40:
        summary.update(armatures=[dict(name=r["name"], ready=r["rig"]["ready"], missing=r["rig"]["missing"])
                                  for r in inventory["armatures"][:16]], actions=inventory["actions"][:12],
                       truncated=True, note="Read asset.json for the complete inventory and mapping.")
    return summary


def execute(job, operation, args, progress):
    from plugin import read
    source = validate(operation, args)
    if operation == "motion_asset_ue":
        from motion_asset_ue import invoke
        progress("reading UE Animation Sequence")
        out = job / "sequence.ruyi.json"
        row, = invoke(source["editor"], source["project"], assets=[source["asset"]], mesh=source["mesh"],
                      start=args.get("startFrame", 0), end=args.get("endFrame"), fps=args.get("fps"), outputs=[out],
                      progress=progress)
        if validate(operation, args) != source:
            raise ValueError("UE grant changed during extraction")
        inventory = _inventory(samples(read(out)))
        inventory.update(alias=args["alias"], assetSha256=args["assetSha256"], warnings=row["warnings"])
        return _inspect(job, inventory, args)
    inspect = operation == "motion_asset_inspect"
    progress("reading animation asset")
    if source.suffix.lower() == ".json":
        data = samples(read(source))
        if inspect:
            return _inspect(job, _inventory(data), args, source, progress)
        data = looked_up(job, source, data, args, {}, progress)
        start, end = args.get("startFrame", 0), args.get("endFrame", len(data["frames"]))
        if not 0 <= start < end <= len(data["frames"]):
            raise ValueError("Range outside the sampled clip")
        data["frames"] = data["frames"][start:end]
    else:
        data = _blender(job, source, args, inspect, progress)
        if inspect:
            return _inspect(job, data, args, source, progress)
        samples(data)
        data = looked_up(job, source, data, args, {k: data["meta"][k] for k in ("armature", "action", "slot", "scene") if data["meta"].get(k)}, progress)
    progress("retargeting source skeleton to SOMA 77")
    return _master(job, data, args, progress)


def _master(job, data, args, progress):
    import numpy as np
    import torch
    from compose import derive, export, skeleton
    from motion_asset_told import facts
    from kimodo.exports.motion_io import save_kimodo_npz
    from plugin import read, save
    from motion_asset_rig import retarget, ue_difference, ue_tracks
    from motion_join import on_the_spot
    from motion_quality import evidence, foot_indices, leap_warning, motion_profile
    local, root, rig = retarget(data, args)
    sk = skeleton(77)
    progress("rebuilding joint and contact tracks")
    motion = derive(local, root, sk, 0., torch.float32)
    motion.update({key: torch.from_numpy(track) for key, track in (ue_tracks(data, rig, len(root)) or {}).items()})
    save_kimodo_npz(str(job / "motion.npz"), motion)
    values = {k: v.numpy() for k, v in motion.items()}
    start = args.get("startFrame", 0)
    clip = dict(source=args["source"], input="asset", sourceFps=data["fps"], startFrame=start,
                endFrame=start+len(data["frames"]), frames=len(root))
    report = dict(skeleton=sk.name, joints=77, fps=30, frames=len(root), clips=[clip], seams=[],
                  rootMotion=rig["rootMotion"], unreal=args.get("unreal", False),
                  asset=dict(meta=data.get("meta", {}), bones=len(data["names"]), rig=rig),
                  warnings=rig["warnings"], metrics=evidence(values, sk, ground=0.),
                  profile=motion_profile(values, sk, 30))
    place = values["root_positions"][:, [0, 2]]
    report["travel"] = dict(metres=round(float(np.linalg.norm(place[-1]-place[0])), 3), reachMetres=round(float(np.linalg.norm(np.ptp(place, axis=0))), 3))
    pace = on_the_spot(values["posed_joints"][:, foot_indices(sk)].reshape(-1, 2, 2, 3), values["root_positions"])
    if pace:
        report["travel"]["onTheSpotMetresPerSecond"] = round(pace, 2)
        report["warnings"].append(
            f"This clip does not travel: its root path is about zero and it walks on the spot. The floor runs back under the feet at {pace:.1f} m/s in "
            "the size of the master, so the game or the scene has to move the character that fast. Do not join it with a clip that travels.")
    elif report["travel"]["reachMetres"] < .1:
        report["travel"]["note"] = "This clip does not travel. Its root stays in place."
    report["warnings"] += leap_warning(values["root_positions"], 30, "Check the range of the source for a cut or a reset.")
    report["cameIn"] = facts(data, rig, values, sk)
    export(job, motion, sk, report, progress, unreal=report["unreal"], blender=args.get("blender", False))
    if report["unreal"] and (difference := ue_difference(data, read(job / "motion.ue.json"))):
        # Back on the skeleton it came from. Told, because no check of the delivery compares it with the source.
        report["poseDifference"] = difference
        bones = difference["bones"]
        if bones["maxDegrees"] > 3. or bones["maxMetres"] > .02:
            report["warnings"].append(
                f"Back on its own skeleton this clip differs from the source by up to {bones['maxDegrees']:.0f} degrees at {bones['degreesAt']} "
                f"and {bones['maxMetres']*100:.1f} cm at {bones['metresAt']}. See poseDifference.")
        save(job / "edit.json", report)
    return report
