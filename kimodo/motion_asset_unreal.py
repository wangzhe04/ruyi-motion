"""UE Python commandlet for motion_asset_ue.py. No asset modifications or saves."""
import json
import math
import os
from pathlib import Path


def component(transform):
    """Reflect UE (cm, X forward, Y right) across Y, in metres. Quaternions are axial."""
    x, y, z = transform.translation.to_tuple()
    a, b, c, d = transform.rotation.to_tuple()
    scale = transform.scale3d.to_tuple()
    if not all(math.isfinite(v) for v in (x, y, z, a, b, c, d, *scale)):
        raise ValueError("Non-finite pose")
    if min(scale) <= 0 or abs(a*a + b*b + c*c + d*d - 1) > .002:
        raise ValueError("Mirrored, zero-scale or invalid bone transform. Bake transforms before sampling.")
    row = (x / 100, -y / 100, z / 100, -a, b, -c, d)
    return [round(v, 8) for v in row], any(abs(v - 1) > .001 for v in scale)


def hierarchy(ue, sequence, pose, mesh):
    """UE skeleton paths use raw bones. A supplied mesh can have fewer bones or different parents."""
    names, parents, indices = [], [], {}
    if mesh:
        component_mesh = ue.SkeletalMeshComponent()
        component_mesh.set_skeletal_mesh_asset(mesh)
    for bone in ue.AnimPoseExtensions.get_bone_names(pose):
        name = str(bone)
        if mesh:
            parent = str(component_mesh.get_parent_bone(bone))
            if parent == "None":
                parent = None
        else:
            chain = ue.AnimationLibrary.find_bone_path_to_root(sequence, bone)
            if not chain or str(chain[0]) != name:
                raise ValueError("Cannot read skeleton hierarchy. Specify --mesh.")
            parent = str(chain[1]) if len(chain) > 1 else None
        # The raw skeleton has one root. Virtual bones do not have a raw bone path.
        if parent is None and names:
            continue
        if name in indices or parent is not None and parent not in indices:
            raise ValueError("Inconsistent hierarchy at " + name)
        indices[name] = len(names)
        names.append(name)
        parents.append(indices[parent] if parent else -1)
    if not 2 <= len(names) <= 512:
        raise ValueError("Need a 2–512 bone skeleton. Try --mesh with a simplified character.")
    return names, parents


def sampling(intervals, seconds, request):
    """Requested frame bounds always refer to native UE keys, even when resampling."""
    start = request["start"]
    end = request["end"] if request["end"] is not None else intervals + 1
    if not 0 <= start < end <= intervals + 1:
        raise ValueError(f"Choose keys inside [0,{intervals+1}) with --start-frame/--end-frame")
    if not seconds > 0 or not 1 <= intervals / seconds <= 240.001:
        raise ValueError("Expected a source rate of 1–240 fps")
    source = intervals / seconds
    if abs(source - round(source)) < .0001:
        source = float(round(source))
    rate = request.get("fps") or source
    count = math.floor((end - start - 1) * rate / source + .0001) + 1
    if not 3 <= count <= 9600:
        raise ValueError("Choose a window that produces 3–9600 output samples")
    return source, start, end, rate, count


def export(ue, request, path, destination):
    seq = ue.load_asset(path)
    if not isinstance(seq, ue.AnimSequence) or not seq.get_editor_property("skeleton"):
        raise ValueError("Expected an Animation Sequence with a skeleton at " + path)
    lib = ue.AnimationLibrary
    tracks = lib.get_animation_track_names(seq)
    if not tracks:
        raise ValueError("No bone tracks in " + path)
    # UE's frame count measures intervals between keys. Include the final key.
    intervals, seconds = lib.get_num_frames(seq), seq.get_play_length()
    source, start, end, rate, count = sampling(intervals, seconds, request)
    options = ue.AnimPoseEvaluationOptions()
    options.should_retarget = True
    options.extract_root_motion = False
    options.incorporate_root_motion_into_pose = True
    options.retrieve_additive_as_full_pose = True
    mesh = None
    if request["mesh"]:
        mesh = ue.load_asset(request["mesh"])
        if (not isinstance(mesh, ue.SkeletalMesh)
                or mesh.get_editor_property("skeleton") != seq.get_editor_property("skeleton")):
            raise ValueError("--mesh must point to a Skeletal Mesh using this exact skeleton")
        options.optional_skeletal_mesh = mesh
    pose = seq.get_anim_pose_at_frame(start, options)
    names, parents = hierarchy(ue, seq, pose, mesh)
    if count * len(names) > 1_000_000:
        raise ValueError("Over one million joint samples. Select a shorter window.")
    warnings = []
    extension = ue.AnimPoseExtensions
    if len(names) != len(extension.get_bone_names(pose)):
        warnings.append("Virtual bones outside the raw skeleton omitted.")
    scaled = False

    def sample(pose, getter):
        nonlocal scaled
        if not pose.is_valid():
            raise ValueError("UE returned an invalid pose")
        rows = []
        for name in names:
            row, has_scale = component(getter(pose, name, ue.AnimPoseSpaces.WORLD))
            scaled |= has_scale
            rows.append(row)
        return rows

    meta = dict(format="ue", asset=path, mesh=request["mesh"], action=seq.get_name(),
                skeleton=seq.get_editor_property("skeleton").get_name(),
                engine=ue.SystemLibrary.get_engine_version().split("-")[0], tracks=len(tracks),
                sourceFps=source, startFrame=start, endFrame=end, sourceFrames=intervals + 1,
                rateScale=lib.get_rate_scale(seq), rootMotion=lib.is_root_motion_enabled(seq),
                forceRootLock=lib.is_root_motion_lock_forced(seq),
                additive=str(lib.get_additive_animation_type(seq)))
    if abs(meta["rateScale"] - 1) > .0001:
        warnings.append("Source key timing preserved. UE playback Rate Scale was not applied.")
    header = dict(schema="ruyi.asset.v1", fps=rate, names=names, parents=parents,
                  rest=sample(pose, extension.get_ref_bone_pose), meta=meta)
    # Keep memory bounded on long captures.
    def encode(data):
        return json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":"))

    with destination.open("x", encoding="utf8") as out:
        out.write(encode(header)[:-1] + ',"frames":[')
        for i in range(count):
            if i:
                if source == rate:
                    pose = seq.get_anim_pose_at_frame(start + i, options)
                else:
                    time = min(seconds, (end-1) / source, start / source + i / rate)
                    pose = seq.get_anim_pose_at_time(time, options)
                out.write(",")
            out.write(encode(sample(pose, extension.get_bone_pose)))
        if scaled:
            warnings.append("Bone scale affects sampled positions. Scale channels are not retained.")
        out.write('],"warnings":' + encode(warnings) + "}")
    return dict(asset=path, fps=rate, frames=count, bones=len(names), warnings=warnings)


def execute():
    import unreal as ue
    root = Path(os.environ["RUYI_ASSET_UE_REQUEST"]).parent
    request = json.loads((root / "request.json").read_text("utf8"))
    try:
        if folder := request["list"]:
            registry = ue.AssetRegistryHelpers.get_asset_registry()
            registry.scan_paths_synchronous([folder])
            result = sorted(str(a.package_name) for a in registry.get_assets_by_path(folder, recursive=True)
                            if str(a.asset_class_path.asset_name) == "AnimSequence")
        else:
            result = [export(ue, request, path, root / f"{i}.json")
                      for i, path in enumerate(request["assets"])]
        response = dict(result=result)
    except Exception as exc:
        response = dict(error=str(exc) or type(exc).__name__)
    (root / "response.json").write_text(json.dumps(response, allow_nan=False), "utf8")


if __name__ == "__main__":
    execute()
