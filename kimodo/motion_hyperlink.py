"""Ruyi HyperLink v1 motion metadata. Only workers import numerical packages."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

SCHEMA = "ruyi.hyperlink.v1"
SUBMIT = ("kimodo_generate", "kimodo_review", "kimodo_convert", "kimodo_score", "motion_compose", "motion_analyze",
          "motion_editor_import", "motion_loop", "motion_editor_playback")
if Path(__file__).with_name("motion_audition.py").is_file():
    SUBMIT += ("motion_audition",)
if all(Path(__file__).with_name(name).is_file() for name in ("motion_keys.py", "motion_keys_solve.py",
                                                              "motion_readback.py", "motion_steps.py", "motion_surface.py")):
    SUBMIT += ("motion_keyframe",)
if all(Path(__file__).with_name(name).is_file() for name in ("motion_follow.py", "motion_follow_solve.py", "motion_keys.py", "motion_keys_solve.py",
                                                              "motion_surface.py")):
    SUBMIT += ("motion_follow",)
ASSETS = ()
if all(Path(__file__).with_name("motion_asset" + suffix + ".py").is_file()
       for suffix in ("", "_blender", "_rig", "_access", "_gltf", "_ue", "_unreal")):
    from motion_asset import OPERATIONS as ASSETS
    SUBMIT += ASSETS
INPUTS = {".json", ".npz", ".bvh", ".csv", ".webm", ".mp4", ".fbx", ".gltf", ".glb", ".blend", ".bin"}
SKELETONS = {22: "smplx22", 30: "somaskel30", 34: "g1skel34", 77: "somaskel77"}

# Each worker owns exactly one job and one private copy of its named inputs.
snapshots = {}


def cpu_task(operation, args):
    """Only isolated, non-model, non-editor workers qualify for the separate CPU queue."""
    return operation in ("motion_analyze", "motion_audition", "motion_follow") or (
        operation in ("motion_compose", "motion_loop", "motion_keyframe") and not bakes(operation, args))


def host_task(operation, args):
    """Blender, previews, editors and conversions: no model and no GPU memory, so a generation may run beside one of them."""
    return operation in ASSETS or operation in ("kimodo_review", "kimodo_convert", "motion_editor_import", "motion_editor_playback") or (
        operation in ("motion_compose", "motion_loop", "motion_keyframe") and bakes(operation, args))


def bakes(operation, args):
    """Blocking passes skip the Blender bake unless they ask for it. Finished edits include it."""
    return args.get("blender", operation not in ("motion_keyframe", "motion_asset_import"))


def audition_support(key):
    dependencies = {"carriedBox": ("motion_carried_box.py", "motion_space.py"),
                    "referenceProfile": ("motion_reference_profile.py", "motion_biomechanics.py"),
                    "trajectoryXZ": ("motion_trajectory.py",),
                    "pinTargets": ("motion_pose_pins.py",),
                    "motionPhases": ("motion_phases.py", "motion_intent.py", "motion_scene.py", "motion_space.py"),
                    "suggestTimeMap": ("motion_time_map.py", "motion_time_suggestion.py", "motion_phases.py",
                                       "motion_intent.py", "motion_scene.py", "motion_space.py"),
                    "phaseGestures": ("motion_phases.py", "motion_gestures.py", "motion_intent.py",
                                      "motion_scene.py", "motion_space.py"),
                    "singleStepIntent": ("motion_phases.py", "motion_step.py", "motion_intent.py",
                                         "motion_scene.py", "motion_space.py"),
                    "motionCraft": ("motion_craft.py", "motion_biomechanics.py", "motion_scene.py", "motion_intent.py",
                                    "motion_readback.py", "motion_edit.py"),
                    "motionIntent": ("motion_intent.py",)}
    return "motion_audition" in SUBMIT and all(Path(__file__).with_name(name).is_file()
                                               for name in dependencies[key])


def planner():
    """Planning needs its two modules and the guide files together."""
    here = Path(__file__).parent
    return all((here / name).exists() for name in ("motion_plan.py", "motion_recipes.py", "guide/actions"))


def agent_routes():
    """Small discovery hints for both the MCP server and a HyperLink bridge."""
    ready = planner() and all((Path(__file__).parent / "guide" / (t + ".json")).is_file()
                             for t in ("engine", "assets", "delivery"))
    routes = {
        "animationFile": ["motion_asset_inspect", "motion_asset_import"],
        "ueSequence": ["motion_asset_ue", "motion_asset_import"],
        "somaBvhAmassG1": ["kimodo_convert"],
        "video": ["motion_follow"],
        "existingClips": ["motion_analyze", "motion_audition"],
        "keyPosesOrProps": ["motion_plan", "motion_keyframe"],
        "textOrPins": ["kimodo_generate"],
        "spliceOrRepair": ["motion_compose"],
        "cycle": ["motion_loop"],
        "review": ["kimodo_review"],
        "writeProject": ["motion_editor_inspect", "motion_editor_import"],
    }
    available = set(SUBMIT) | {"motion_editor_inspect"}
    if planner():
        available.add("motion_plan")
    return dict(start="kimodo_info", guide="motion_guide" if ready else None,
                topics=["engine", "assets", "delivery"] if ready else [],
                routes={k: v for k, v in routes.items() if available.issuperset(v)},
                wait="kimodo_status", master="motion.clip", preview="motion.proxy")


def capabilities():
    import motion_editor
    scene = Path(__file__).with_name("motion_scene.py").is_file()
    return dict(schema=SCHEMA, profile="motion", operations=list(SUBMIT), agent=agent_routes(),
                capabilities=dict(idempotencyKey=True, expectedSources=True, artifactHashes="sha256",
                                  seamEvidence=True, preserveDuration=True, localRegeneration=True, qualityAttempts=4,
                                  reviewCandidate=True, contactChannelPairs=True, perCandidate=True, bodyPart=True,
                                  motionAnalysis=True, phaseSearch=True, motionLoop=True, masterIntegrity=True,
                                  timeMap=Path(__file__).with_name("motion_time_map.py").is_file(),
                                  suggestTimeMap=audition_support("suggestTimeMap"),
                                  effectorTargets=True, footLock=True, motionRepair=True, seamRepair=True,
                                  timing=True, cpuLane=True, motionV2=True, candidateProfile=True,
                                  workerPriority=True,
                                  motionPlan=planner(),
                                  promptBatch=Path(__file__).with_name("motion_prompt_batch.py").is_file(),
                                  generationFingerprint=True, contactEvidence=True,
                                  sceneConstraints=scene, sceneRepair=scene,
                                  sceneSweep=scene and Path(__file__).with_name("motion_space.py").is_file(),
                                  reachSweep=Path(__file__).with_name("motion_space.py").is_file(),
                                  gripSweep="motion_audition" in SUBMIT,
                                  spaceConstraints=Path(__file__).with_name("motion_space.py").is_file(),
                                  biomechanics=Path(__file__).with_name("motion_biomechanics.py").is_file(),
                                  biomechanicsRepair=Path(__file__).with_name("motion_biomechanics.py").is_file(),
                                  motionCraft=audition_support("motionCraft"),
                                  motionAudition="motion_audition" in SUBMIT,
                                  carriedBox=audition_support("carriedBox"),
                                  referenceProfile=audition_support("referenceProfile"),
                                  motionIntent=audition_support("motionIntent"),
                                  directionalTravel=audition_support("motionIntent"),
                                  stepEvents=audition_support("motionIntent"),
                                  motionPhases=audition_support("motionPhases"),
                                  phaseStepContext=audition_support("motionPhases"),
                                  singleStepIntent=audition_support("singleStepIntent"),
                                  footClearance=Path(__file__).with_name("motion_footprint.py").is_file(),
                                  pinTargets=audition_support("pinTargets"),
                                  phaseGestures=audition_support("phaseGestures"),
                                  trajectoryXZ=audition_support("trajectoryXZ"),
                                  keyframe="motion_keyframe" in SUBMIT,
                                  follow="motion_follow" in SUBMIT, assetImport=bool(ASSETS),
                                  assetFormats=["fbx-binary", "blend", "glb", "gltf", "bvh", "ruyi.asset.v1"] if ASSETS else [],
                                  ueSequenceRead="local-grant" if ASSETS else False,
                                  editorVerifyOnly=getattr(motion_editor, "VERIFY_ONLY", False),
                                  editorPlayback=all(hasattr(motion_editor, name) for name in
                                                     ("authorize_playback", "deliver_playback", "check_playback")),
                                  verifyUnrealAsset=False, editorReload=["ue", "godot", "blender"],
                                  editorGrants="local", cancel="cooperative"),
                limits=dict(composeFrames=3600, reviewFrames=240, reviewSourceFrames=9600,
                            samples=8, promptBatch=8, clips=24, scene=24, space=24, audition=12,
                            phases=8, phaseEvaluations=24, keyPoses=64, keyframeFrames=900, followFrames=3600, followShots=64),
                timeline=dict(fps=30, frameBase=0, endExclusive=True))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sources(args):
    names = [args[key] for key in ("source", "previous", "constraintFile") if key in args]
    names.extend(args.get("buffers", []))
    names.extend(args.get("motions", []))
    criteria = args.get("criteria")
    if isinstance(criteria, dict) and isinstance(criteria.get("pinTargets"), dict) and "source" in criteria["pinTargets"]:
        # After the candidates and before a reference, which receipts keep last.
        names.append(criteria["pinTargets"]["source"])
    if "craft" in args:
        from motion_craft import sources as craft_sources
        names.extend(name for name in craft_sources(args["craft"]) if name != args.get("reference"))
    if "reference" in args:
        names.append(args["reference"])
    if "replaceRange" in args:
        names.append(args["replaceRange"]["source"])
    for group in ("clips", "pins", "actions"):
        names.extend(item["source"] for item in args.get(group, []))
    if "poses" in args:
        from motion_keys import sources as pose_sources
        names.extend(pose_sources(args))
    return list(dict.fromkeys(names))


def verify_inputs(args, expected, source):
    if expected.keys() - set(sources(args)):
        raise ValueError("expectedSources contains an undeclared source")
    if "timeMap" in args:
        from motion_time_map import validate
        validate(args, expected)
    if "suggestTimeMap" in args:
        from motion_time_suggestion import validate as validate_suggestion
        validate_suggestion(args, expected)
    reference = args.get("reference")
    if reference is not None and (reference not in expected or reference in args["motions"]):
        raise ValueError("Bind a separate reference NPZ in expectedSources")
    pins = args.get("criteria", {}).get("pinTargets") if isinstance(args.get("criteria"), dict) else None
    if pins is not None and pins.get("source") not in expected:
        raise ValueError("Bind the pose pin source NPZ in expectedSources")
    for name, digest in expected.items():
        path = source(name, INPUTS, 128)
        if sha256(path) != digest:
            raise ValueError("Source version changed. Refresh the artifact before editing.")
    if reference is not None:
        # Recheck on the worker's immutable copies too. This catches aliases,
        # hard links and a candidate replaced after admission.
        for name in args["motions"]:
            if (expected.get(name) or sha256(source(name, {".npz"}))) == expected[reference]:
                raise ValueError("A reference cannot also be a candidate, including duplicate content")


@contextmanager
def capture_inputs(job, args, expected, source):
    """Check the exact bytes used after queueing, even if an inbox file is replaced."""
    hashes = {}
    with tempfile.TemporaryDirectory(dir=job) as tmp:
        try:
            for index, name in enumerate(sources(args)):
                path = source(name, INPUTS, 128)
                local = Path(tmp) / (str(index) + path.suffix.lower())
                shutil.copyfile(path, local)
                snapshots[name] = local
            verify_inputs(args, expected, source)
            for name, local in snapshots.items():
                hashes[name] = expected.get(name) or sha256(local)
            yield hashes
        finally:
            snapshots.clear()


def fingerprint(job, relative):
    root = job.parent.parent.resolve()
    name = Path(relative)
    path = root / name
    if (name.is_absolute() or name.drive or len(name.parts) < 3 or ".." in name.parts
            or name.parts[0] not in ("jobs", "motions") or name.parts[1] != job.name
            or name.as_posix() != relative or ":" in relative or path.resolve(strict=True) != path
            or not path.is_file() or path.stat().st_size <= 0):
        raise ValueError("Invalid artifact")
    return dict(bytes=path.stat().st_size, sha256=sha256(path))


def delivery_digest(status):
    # Independent checksum for accidental edits to status, roles and timeline.
    # This is not a signature or a trust boundary against a local writer.
    payload = json.dumps(status, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf8")).hexdigest()


def master_receipt(job, status, digest):
    """A separate proof over all masters. Never replace the original full receipt."""
    manifest = status["rlink"]
    items = [a for a in manifest["artifacts"] if a["role"] == "master"]
    if manifest["operation"] == "kimodo_generate":
        count = status["result"]["samples"]
        if type(count) is not int or not 1 <= count <= 8:
            raise ValueError("Invalid master count")
        files = [f"jobs/{job.name}/{i:02d}/motion.npz" for i in range(1, count+1)]
    elif manifest["operation"] in ("motion_compose", "motion_loop", "motion_keyframe", "motion_follow", "kimodo_convert", "motion_asset_import"):
        files = [f"jobs/{job.name}/motion.npz"]
    else:
        raise ValueError("This job has no motion master")
    if [a["path"] for a in items] != files:
        raise ValueError("Missing master")
    for i, a in enumerate(items):
        if (a["type"] != "motion.clip" or a.get("candidate", i+1) != i+1
                or fingerprint(job, a["path"]) != dict(bytes=a["bytes"], sha256=a["sha256"])):
            raise ValueError("Master changed")
    checks = [c for c in manifest["checks"] if c["name"] in (
        "seam_sliding", "numerical_quality", "outside_unchanged", "unselected_unchanged", "effector_targets",
        "limb_reach", "body_clearance", "preview_unavailable", "scene_constraints", "space_constraints", "biomechanics_limits", "time_map_guard")]
    checks.extend([dict(name="artifact_integrity", status="passed"),
                   dict(name="master_integrity", status="passed"),
                   dict(name="auxiliary_integrity", status="not_verified")])
    view = dict(manifest, scope="masters", originDigest=digest, artifacts=items, checks=checks)
    return dict(id=job.name, state=status["state"], scope="masters", rlink=view, files=files,
                code="motion.partial" if status["state"] == "partial" else "motion.master_verified")


def checked_status(job, status, *, masters=False):
    """A delivered file may have been edited outside the engine. Never attest stale bytes."""
    if status["state"] not in ("done", "partial"):
        return status
    try:
        stamp = job / "delivery.json"
        if not masters and not stamp.exists() and "rlink" not in status:
            request = job / "request.json"
            if not request.exists() or "expectedSources" not in json.loads(request.read_text("utf8")):
                # Completed by a pre-HyperLink engine. Do not invent a receipt.
                return status
        digest = delivery_digest(status)
        if (status["id"] != job.name or stamp.resolve(strict=True) != stamp
                or json.loads(stamp.read_text("utf8")) != {"sha256": digest}):
            raise ValueError("Delivery receipt changed")
        manifest = status["rlink"]
        items = manifest["artifacts"]
        if (manifest["schema"] != SCHEMA or manifest["profile"] != "motion"
                or not items and manifest["operation"] != "kimodo_score"
                or [item["path"] for item in items] != status["files"]):
            raise ValueError("Artifact list changed")
        if masters:
            return master_receipt(job, status, digest)
        for item in items:
            if fingerprint(job, item["path"]) != dict(bytes=item["bytes"], sha256=item["sha256"]):
                raise ValueError("Artifact changed")
        if manifest["operation"] == "motion_editor_import":
            from motion_editor import check_asset
            check_asset(manifest["editor"], job.name)
        elif manifest["operation"] == "motion_editor_playback":
            from motion_editor import check_playback
            check_playback(manifest["editor"])
    except (OSError, KeyError, TypeError, ValueError):
        failure = dict(id=job.name, state="failed", code="motion.artifact_changed",
                       error="An artifact is missing or changed. Inspect the original job before reuse.")
        if masters:
            failure.update(scope="masters", error="No complete set of verified motion masters for this job.")
        return failure
    return status


def seam_evidence(data, sk, seams, *, ground=None):
    from motion_quality import evidence
    result = []
    for seam in seams:
        start = seam["startFrame"]
        end = start + seam["frames"]
        row = dict(startFrame=start, endExclusive=end,
                   contactCorrectionMetres=seam["contactCorrectionMetres"],
                   **evidence(data, sk, start, end, ground=ground))
        if "phase" in seam:
            row["phase"] = seam["phase"]
        if "feet" in seam:
            from motion_join import remeasure
            row["feet"] = remeasure(seam["feet"], data, sk, start, end)
        if "sourceHorizontalAcceleration" in seam:
            row["sourceHorizontalAcceleration"] = seam["sourceHorizontalAcceleration"]
        # Check the two transition boundaries as well as the interior overlap.
        edge = evidence(data, sk, max(0, start-1), min(len(data["root_positions"]), end+1), ground=ground)
        row["boundary"] = {k: edge[k] for k in ("maxRootAcceleration", "accelerationFrame", "peakPair",
                                               "maxRootStepMetres", "peakRotationDegrees", "rotationPeakPair")}
        result.append(row)
    return result


def sliding(seams):
    """One verdict over all joins: does a foot that is down travel over the floor?

    Never "failed": a workbench drops the whole result for a failed check it does not know.
    """
    if not all("feet" in seam for seam in seams):
        return dict(name="seam_sliding", status="inconclusive",
                    reason="Not measured: no foot stands still near a join, stabilizeFeet is off, or this is "
                           "a robot. Look at the join.")
    rows = [(seam, row) for seam in seams for row in seam["feet"]["slides"]]
    if not rows:
        return dict(name="seam_sliding", status="passed")
    _, row = max(rows, key=lambda item: (not item[1]["inSource"], item[1]["metres"]))
    where = f"The {row['foot']} foot slides {row['metres']:.2f} m while it is down, frames {row['startFrame']} to {row['endFrame']}. "
    if row["inSource"]:
        return dict(name="seam_sliding", status="inconclusive",
                    reason=where+"The source clip already does this. Use another version, or cut the clip before it.")
    return dict(name="seam_sliding", status="inconclusive",
                reason=where+"Join where that foot is in the air: try blendFrames 18 to 30 with phaseSearchFrames, "
                             "or end the first clip on the step that leads into the next.")


def outputs(operation, args, result):
    """Publish only declared outputs. No lock files, logs, scratch files or commands."""
    if operation == "kimodo_generate":
        model = result["model"]
        suffix = "g1-csv.csv" if "-G1-" in model else "amass.npz" if "-SMPLX-" in model else "soma-bvh.bvh"
        for index in range(result["samples"]):
            for name in ("motion.npz", "meta.json", "constraints.json", "motion_" + suffix):
                yield f"{index+1:02d}/{name}"
    elif operation in ("motion_asset_inspect", "motion_asset_ue"):
        yield "asset.json"
        if operation == "motion_asset_ue":
            yield "sequence.ruyi.json"
    elif operation in ("motion_compose", "motion_loop", "motion_keyframe", "motion_asset_import"):
        yield from ("motion.npz", "edit.json")
        if "objects" in args or result.get("objects"):
            yield "objects.json"
        if result["unreal"]:
            yield from ("motion.ue.json", "Import_Ruyi.py")
        if bakes(operation, args):
            yield from ("skeleton.json", "source.fbx", "full.blend")
    elif operation == "motion_follow":
        yield from ("motion.npz", "follow.json", "lens.json", "solution.npz", "drawn.npz")
    elif operation in ("motion_editor_import", "motion_editor_playback"):
        yield "editor.json"
    elif operation == "motion_analyze":
        yield "analysis.json"
    elif operation == "motion_audition":
        yield "audition.json"
    elif operation == "kimodo_convert":
        from engine import EXT
        yield "motion" + EXT[result["format"]]


def kind(name, args):
    if name == "sequence.ruyi.json":
        return "motion.sampled", "source"
    if name == "asset.json":
        return "report", "metadata"
    if name == "audition.json":
        return "motion.audition", "metadata"
    if name == "editor.json":
        return "editor.report", "metadata"
    if name == "motion.npz" and args.get("to", "kimodo") == "kimodo":
        return "motion.clip", "master"
    if name == "solution.npz":
        return "motion.solution", "metadata"
    if name == "drawn.npz":
        return "motion.drawn", "metadata"
    if name == "full.blend":
        return "blender", "export"
    if name == "animation.blend":
        return "blender", "proxy"
    if name == "motion.ue.json":
        return "unreal.bundle", "export"
    if name == "Import_Ruyi.py":
        return "unreal.script", "export"
    if name == "motion.json":
        return "motion.proxy", "proxy"
    if name == "review.mp4":
        return "video", "preview"
    if name == "sheet.png":
        return "image", "preview"
    if name in ("report.json", "edit.json", "analysis.json", "follow.json"):
        return "report", "metadata"
    if name.endswith(".json"):
        return "metadata", "metadata"
    return "motion.export", "export"


def source_artifact(home, name, digest):
    """Only inherit properties from a matching parent output, never a path alone."""
    relative = Path(name)
    if len(relative.parts) < 3 or relative.parts[0] != "jobs":
        return None
    status_path = home / "jobs" / relative.parts[1] / "status.json"
    try:
        if status_path.resolve(strict=True) != status_path or status_path.stat().st_size > 4 * 1024**2:
            return None
        status = json.loads(status_path.read_text("utf8"))
        stamp = status_path.with_name("delivery.json")
        if stamp.resolve(strict=True) != stamp or json.loads(stamp.read_text("utf8")) != {"sha256": delivery_digest(status)}:
            return None
        if (status["state"] in ("done", "partial") and status["id"] == relative.parts[1]
                and status["rlink"]["schema"] == SCHEMA):
            for item in status["rlink"]["artifacts"]:
                if item["path"] == name and item["sha256"] == digest:
                    return item
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return None


def source_fidelity(home, name, digest):
    if Path(name).suffix.lower() == ".json":
        return "contains_estimated_pose"
    value = (source_artifact(home, name, digest) or {}).get("fidelity")
    if value in ("contains_estimated_pose", "retargeted", "generated", "native_skeleton"):
        return value
    return "untracked"


def timeline(result):
    """Keep both source mappings in overlap regions. Frame ends are exclusive."""
    ranges = []
    for i, clip in enumerate(result["clips"]):
        start = result["seams"][i-1]["startFrame"] if i else 0
        ranges.append(dict(source=clip["source"], sourceStart=clip["startFrame"], sourceEnd=clip["endFrame"],
                           sourceFps=clip["sourceFps"], startFrame=start, endExclusive=start+clip["frames"],
                           **{key: clip[key] for key in ("speed", "repeat") if key in clip}))
    info = dict(fps=result["fps"], frameBase=0, endExclusive=True, blend="smoothstep", ranges=ranges)
    requested = [c["requestedRange"] for c in result["clips"] if "requestedRange" in c]
    if requested:
        info["requestedRanges"] = requested
    return info

def describe(job, operation, args, result, hashes):
    home = job.parent.parent
    prompt_batch = None
    if operation == "kimodo_generate" and "promptBatch" in args:
        from motion_prompt_batch import check_candidate, checked_summary
        prompt_batch = checked_summary(args, result)
    paths = [job / rel for rel in outputs(operation, args, result)]
    review = result if operation == "kimodo_review" else result.get("review")
    if review:
        paths.extend(home / "motions" / job.name / filename for filename in
                     ("animation.blend", "review.mp4", "sheet.png", "motion.json", "report.json"))
    checks = []
    items, seams = [], []
    # Clips that craft only looks at add no data to the output, so they cannot change its fidelity.
    edited = sources({k: v for k, v in args.items() if k != "craft"})
    inherited = {source_fidelity(home, path, digest) for path, digest in hashes.items() if path in edited}
    patched = args.get("replaceRange", {}).get("source")
    has_estimated_patch = patched in hashes and source_fidelity(home, patched, hashes[patched]) == "contains_estimated_pose"
    for path in sorted(paths, key=lambda p: p.as_posix()):
        relative = path.relative_to(home).as_posix()
        typ, role = kind(path.name, args)
        item = dict(path=relative, type=typ, role=role, **fingerprint(job, relative))
        if "exportReadback" in result and path.name in ("motion.npz", "source.fbx", "full.blend"):
            proof = result["exportReadback"]
            expected = proof["masterSha256"] if path.name == "motion.npz" else proof["files"][path.name]["sha256"]
            if item["sha256"] != expected:
                raise ValueError(f"{path.name} changed after Blender readback")
        if operation == "kimodo_generate" and path.parent.parent == job:
            item["candidate"] = int(path.parent.name)
        if operation == "motion_analyze":
            item.update(sourceSha256=hashes[args["source"]], metrics=result["metrics"])
        if typ in ("motion.clip", "motion.export"):
            if operation == "kimodo_generate":
                item["fidelity"] = "contains_estimated_pose" if has_estimated_patch else "generated"
            elif operation == "motion_asset_import":
                item["fidelity"] = "retargeted"
            elif operation == "motion_follow" or "contains_estimated_pose" in inherited:
                item["fidelity"] = "contains_estimated_pose"
            elif ("retargeted" in inherited or "smplx22" in result.get("inputs", ())
                  or len({c["input"] for c in result.get("clips", [])}) > 1):
                item["fidelity"] = "retargeted"
            elif "untracked" in inherited or operation == "kimodo_convert":
                item["fidelity"] = "untracked"
            else:
                item["fidelity"] = "native_skeleton"
        if typ == "motion.clip":
            import numpy as np
            from engine import arrays
            data = arrays(path)
            rotations = data["local_rot_mats"]
            frames, joints = rotations.shape[:2]
            expected_frames = (prompt_batch["frames"][item["candidate"]-1] if prompt_batch
                               else result.get("frames", frames))
            if (not frames or rotations.shape != (frames, joints, 3, 3)
                    or data["root_positions"].shape != (frames, 3)
                    or frames != expected_frames or joints != result.get("joints", joints)
                    or not np.isfinite(rotations).all() or not np.isfinite(data["root_positions"]).all()):
                raise ValueError("Invalid motion artifact")
            item.update(skeleton=SKELETONS[joints], joints=joints, frames=frames, fps=result.get("fps", 30),
                        unit="m", up="Y", representation="local_rotation_matrices")
            if operation == "kimodo_generate":
                index = item["candidate"]
                if result.get("candidates"):
                    candidate = result["candidates"][index-1]
                    if (candidate["candidate"] != index
                            or candidate.get("sha256", item["sha256"]) != item["sha256"]):
                        raise ValueError("Generated sample identity changed")
                    if prompt_batch:
                        check_candidate(path.parent, item, candidate)
                    item.update({k: candidate[k] for k in ("seed", "batch", "sample", "batchSize", "metrics")})
                    item.update({k: candidate[k] for k in ("profile", "generationFingerprint", "biomechanics",
                                                          "sceneSummary", "spaceSummary") if k in candidate})
            if operation in ("motion_compose", "motion_loop"):
                from compose import skeleton
                item.update(metrics=result["metrics"], profile=result["profile"])
                if "timeMap" in args:
                    from motion_time_map import verify
                    outcome = verify(data, result.get("timeMap"), args, hashes)
                    item.update(timeMap=result["timeMap"], sourceSha256=hashes[args["clips"][0]["source"]])
                    checks.extend([dict(name="outside_unchanged", status="passed"),
                                   dict(name="time_map_guard", status=outcome)])
                elif "timeMap" in result:
                    raise ValueError("Unexpected time map")
                if "warnings" in result:
                    item["warnings"] = result["warnings"]
                if "scene" in result:
                    item["scene"] = result["scene"]
                if "space" in result:
                    item["space"] = result["space"]
                if "biomechanics" in result:
                    from motion_biomechanics import compact
                    item["biomechanics"] = compact(result["biomechanics"])
                if "craft" in result:
                    from motion_craft import compact as compact_craft
                    item["craft"] = compact_craft(result["craft"])
                if "loop" in result:
                    item["loop"] = result["loop"]
                if "repair" in result:
                    item["repair"] = result["repair"]
                if "targets" in result:
                    item["targets"] = result["targets"]
                    passed = all(row["passed"] for row in result["targets"])
                    checks.append(dict(name="effector_targets", status="passed" if passed else "failed"))
                seams = seam_evidence(data, skeleton(joints), result["seams"], ground=args.get("groundMetres"))
            if operation == "motion_asset_import":
                item.update(metrics=result["metrics"], profile=result["profile"], sourceSha256=hashes[args["source"]])
                checks.append(dict(name="retarget_review", status="not_verified",
                                   reason="Inspect root, handedness, fingers and contacts on the target rig."))
            if operation == "motion_follow":
                item.update(metrics=result["metrics"], profile=result["profile"])
                # Never "passed" or "failed": only a person or an agent who looks at the pictures can say whether it is the same movement.
                checks.append(dict(name="follow_review", status="not_verified",
                                   reason=f"{result['lookCount']} places to compare with the pictures, see result.look."))
            if operation == "motion_keyframe":
                from motion_keys import verify as verify_keys
                outcome = verify_keys(data, args, result)
                item.update(metrics=result["metrics"], profile=result["profile"], keys=outcome)
                if outcome["targets"] or outcome["contacts"]:
                    missed = outcome["failedTargets"]+outcome["failedContacts"]
                    checks.append(dict(name="effector_targets", status="failed" if missed else "passed"))
                checks.append(dict(name="limb_reach", status="failed" if outcome["outOfReach"] else "passed"))
                if "obstacles" in args:
                    checks.append(dict(name="body_clearance", status="failed" if outcome["overlaps"] else "passed"))
        elif review and role in ("proxy", "preview"):
            item.update(frames=review["frameCount"], fps=review["fps"],
                        skeleton="ruyi.motion.v1", joints=15, fidelity="proxy")
            if operation == "kimodo_generate":
                index = args.get("reviewCandidate", 1)
                master = next(a for a in items if a["role"] == "master" and a["candidate"] == index)
                digest = master["sha256"]
                item["candidate"] = index
            else:
                digest = hashes[args["source"]]
                master = source_artifact(home, args["source"], digest) or {}
                if master.get("role") == "master" and "candidate" in master:
                    item["candidate"] = master["candidate"]
            if digest != review.get("sourceSha256"):
                raise ValueError("Preview source differs from the reviewed input")
            item["sourceSha256"] = digest
            if "sourceStart" in review:
                item.update({k: review[k] for k in ("sourceStart", "sourceEnd", "sourceFps", "frameAligned")})
                if master.get("fps", item["sourceFps"]) != item["sourceFps"]:
                    item["frameAligned"] = False
        items.append(item)
    if items:
        checks.append(dict(name="artifact_integrity", status="passed"))
    if seams:
        checks.append(sliding(seams))
    if result.get("unreal"):
        checks.append(dict(name="ue_asset_reload", status="not_verified"))
    manifest = dict(schema=SCHEMA, profile="motion", operation=operation, sources=list(hashes), sourceHashes=hashes,
                    artifacts=items, checks=checks, seams=seams)
    if operation == "motion_asset_ue":
        manifest["sequence"] = dict(alias=args["alias"], assetSha256=args["assetSha256"])
    if operation in ("motion_compose", "motion_loop", "motion_keyframe", "motion_follow", "motion_asset_import"):
        manifest["timeline"] = timeline(result)
    if operation == "motion_analyze":
        manifest["analysis"] = result
        numeric_status = result.get("numericStatus", result["status"])
        if numeric_status != "measured":
            checks.append(dict(name="analysis_limits", status=numeric_status))
    if operation == "motion_audition":
        motions = args["motions"]
        rows = sorted(result["candidates"], key=lambda row: row["index"])
        if (result["status"] not in ("passed", "failed", "inconclusive") or list(hashes) != sources(args)
                or result["count"] != len(motions) or [row["index"] for row in rows] != list(range(1, len(motions)+1))
                or any(row["sha256"] != hashes[name] for row, name in zip(rows, motions))
                or ("reference" in args) != ("reference" in result)):
            raise ValueError("Invalid audition receipt")
        # The summary must follow from the rows: a forged row status cannot be hidden behind it.
        accepted = [row for row in rows if row["eligible"] is True]
        if (any(row["eligible"] != (row["status"] in ("passed", "measured")) for row in rows)
                or result["eligibleCount"] != len(accepted)
                or result["recommendedIndex"] is not None
                and result["recommendedIndex"] not in [row["index"] for row in accepted]
                or not accepted and result["recommendedIndex"] is not None
                or result["status"] == "passed" and not any(row["status"] == "passed" for row in accepted)
                or result["status"] == "failed" and (accepted or any(r["status"] == "inconclusive" for r in rows))):
            raise ValueError("Audition summary disagrees with its candidates")
        if "maxSixPointPenetrationMetres" in args.get("criteria", {}):
            from motion_footprint import verify_candidates
            verify_candidates(args, rows)
        if "pinTargets" in args.get("criteria", {}):
            from motion_pose_pins import verify as verify_pins
            verify_pins(args, result, hashes)
        elif "pinTargets" in result or any("pinTargets" in row["metrics"] for row in rows):
            raise ValueError("Unexpected pose pin evidence")
        if "reference" in args:
            digest = hashes[args["reference"]]
            if (result["reference"]["sourceSha256"] != digest or args["reference"] in motions
                    or any(row["sha256"] == digest or "reference" not in row for row in rows)):
                raise ValueError("Invalid reference identity")
        if args.get("intent") != result.get("intent"):
            raise ValueError("Invalid audition intent")
        if "intent" in args:
            from motion_intent import ORDER
            if any(row["intent"]["activity"] != args["intent"] or row["intent"]["status"] not in ORDER
                   for row in rows):
                raise ValueError("Missing intent evidence")
            recommended = next((r["index"] for r in result["candidates"] if r["eligible"]
                                and r["intent"]["status"] != "conflict"), None)
            if result["recommendedIndex"] != recommended:
                raise ValueError("Audition recommendation conflicts with movement evidence")
        if "phases" in args:
            from motion_phases import verify as verify_phases
            verify_phases(args, result)
        elif ("phaseCount" in result or "phasesSha256" in result
              or any("phases" in row or "phaseIntentStatus" in row or "phaseGestureStatus" in row for row in rows)):
            raise ValueError("Unexpected audition phase evidence")
        if "suggestTimeMap" in args:
            from motion_time_suggestion import verify as verify_suggestion
            verify_suggestion(args, rows[0], result.get("timeMapSuggestion"))
        elif "timeMapSuggestion" in result:
            raise ValueError("Unexpected timing advice")
        manifest["audition"] = result
        checks.append(dict(name="audition_constraints", status=result["status"]))
    if operation in ("motion_analyze", "motion_compose", "motion_loop", "kimodo_generate"):
        generating = operation == "kimodo_generate"
        masters = [item for item in items if item["role"] == "master"]
        for key in ("scene", "space"):
            if key not in args:
                continue
            if generating:
                if not masters or any(m[key+"Summary"]["status"] != "passed" for m in masters):
                    raise ValueError(f"Unverified generated {key} constraint")
                status = "passed"
            else:
                status = result[key]["status"]
                if len(result[key]["constraints"]) != len(args[key]) or status not in ("passed", "failed", "inconclusive"):
                    raise ValueError(f"Missing {key} constraint measurements")
            checks.append(dict(name=key+"_constraints", status=status))
        if "biomechanics" in args:
            hard = any(row["kind"] == "hard" for row in args["biomechanics"].get("limits", ()))
            if generating:
                from motion_biomechanics import ranking
                status = "passed" if hard else "measured"
                if not masters or any(not m["biomechanics"]["eligible"] or m["biomechanics"]["status"] != status
                                      for m in masters):
                    raise ValueError("Unverified generated joint limits")
                if not prompt_batch:
                    if result["ranking"] != ranking(masters):
                        raise ValueError("Generated ranking does not identify the measured candidates")
                    manifest["ranking"] = result["ranking"]
            else:
                status = result["biomechanics"]["status"]
            if hard:
                if status not in ("passed", "failed", "inconclusive"):
                    raise ValueError("Missing hard joint limit measurements")
                checks.append(dict(name="biomechanics_limits", status=status))
    if operation in ("motion_analyze", "motion_compose", "motion_loop", "motion_audition"):
        rows = result["candidates"] if operation == "motion_audition" else [result]
        if "craft" in args:
            from motion_craft import verify as verify_craft
            for row in rows:
                hard = row.get("status") if operation in ("motion_analyze", "motion_audition") else None
                verify_craft(args["craft"], row.get("craft"), hard)
        elif any("craft" in row for row in rows):
            raise ValueError("Unexpected craft notes")
        if "craft" in args or any("craft" in phase for phase in args.get("phases", ())):
            # Never "passed": the notes are for a person or agent who still has to watch the clip.
            checks.append(dict(name="craft_review", status="not_verified", reason="Advisory notes. Watch the clip."))
    if operation in ("motion_editor_import", "motion_editor_playback"):
        manifest["editor"] = result
        checks.append(dict(name="editor_asset_reload", status="passed"))
    if prompt_batch:
        manifest["promptBatch"] = prompt_batch
    if operation == "kimodo_generate" and "quality" in result:
        manifest["quality"] = result["quality"]
        checks.append(dict(name="numerical_quality", status="passed" if result["quality"]["passed"] else "partial"))
    if result.get("reviewUnavailable"):
        failure = result["reviewUnavailable"]
        has_master = any(a["role"] == "master" and a.get("candidate") == failure["candidate"] for a in items)
        if (operation != "kimodo_generate" or not args.get("review") or review
                or failure["candidate"] != args.get("reviewCandidate", 1)
                or failure["reason"] != ("preview_failed" if has_master else "candidate_not_accepted")):
            raise ValueError("Preview failure does not match the requested candidate")
        checks.append(dict(name="preview_unavailable", status="not_verified", **failure))
    if operation == "kimodo_generate" and "replaceRange" in result:
        manifest["replaceRange"] = result["replaceRange"]
        checks.append(dict(name="outside_unchanged", status="passed"))
        if result["replaceRange"].get("bodyPart", "fullbody") != "fullbody":
            checks.append(dict(name="unselected_unchanged", status="passed"))
    if operation in ("motion_compose", "motion_loop", "motion_keyframe", "motion_asset_import"):
        manifest["settings"] = {k: args[k] for k in ("alignHeading", "stabilizeFeet", "rootMotion", "blender",
                                                     "phaseSearchFrames", "groundMetres", "loopMode",
                                                     "loopBlendFrames", "blendFrames", "searchFrames",
                                                     "expectedFrames", "targets", "lockFeet", "repair",
                                                     "repairSeams", "scene", "repairScene", "space",
                                                     "biomechanics", "repairBiomechanics", "timeMap", "craft") if k in args}
        if operation == "motion_asset_import":
            # 'scene' here selects Blender NLA. HyperLink's scene key denotes spatial constraints.
            manifest["settings"] = dict(rootMotion=result["rootMotion"], blender=args.get("blender", False))
        manifest["settings"]["unreal"] = result["unreal"]
    return manifest
