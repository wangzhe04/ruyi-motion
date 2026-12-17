"""Local editor grants and guarded HyperLink project delivery. No CLI paths come from MCP."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

BASE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(BASE))
import motion_hyperlink as rlink

GRANTS = BASE / "editor-projects"  # Outside the MCP studio.
VERIFY_ONLY = True
JOB = re.compile("[0-9a-f]{32}")
ALIASES = re.compile("[a-z][a-z0-9_-]{0,31}")
SOURCE = re.compile(r"jobs/([0-9a-f]{32})/motion\.npz")
TYPES = {"ue": ".uasset", "godot": ".tscn", "blender": ".blend"}
MESH = re.compile(r"/Game/(?:[A-Za-z0-9_]+/)*[A-Za-z0-9_]+")


def read(path):
    for attempt in range(10):
        try:
            return json.loads(path.read_text(encoding="utf-8-sig"))
        except PermissionError:
            # Transient Windows sharing violations around status and claim publication.
            if attempt == 9:
                raise
            time.sleep(.02)


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")), "utf8")


def direct(path):
    """Forbid redirects including Windows directory junctions and broken symlinks."""
    if path.resolve() != path or os.path.lexists(path) and not path.exists():
        raise ValueError("Redirected editor path")
    return path


def grant_file(alias):
    if not ALIASES.fullmatch(alias):
        raise ValueError("Invalid project alias")
    return direct(GRANTS / ("project-" + alias + ".json"))


def journal_file(ident):
    """The ownership evidence lives with the local grant, outside the editable studio."""
    if not isinstance(ident, str) or not JOB.fullmatch(ident):
        raise ValueError("Invalid original editor job ID")
    return direct(GRANTS / "deliveries" / (ident + ".json"))


def journal(ident, record, *, create=False):
    """Claim the name before creating a native asset. Never replace a partial claim."""
    path = journal_file(ident)
    path.parent.mkdir(exist_ok=True)
    tmp = path if create else path.with_name(uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("x", encoding="utf8") as stream:
            json.dump(dict(record=record, sha256=rlink.delivery_digest(record)), stream, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        if not create:
            for attempt in range(50):
                try:
                    tmp.replace(path)
                    break
                except PermissionError:
                    if attempt == 49:
                        raise
                    time.sleep(.02)
    finally:
        if not create:
            tmp.unlink(missing_ok=True)


def claim_for(ident, alias, grant):
    value = read(journal_file(ident))
    claim = value["record"]
    if (value.get("sha256") != rlink.delivery_digest(claim) or claim.get("id") != ident
            or claim.get("project") != alias or claim.get("target") != target_revision(grant)):
        raise ValueError("Editor grant, target or ownership record changed")
    return claim


def fingerprint_asset(path):
    path = direct(path)
    if not path.is_file() or path.stat().st_size <= 0 or path.stat().st_nlink != 1:
        raise ValueError("Missing or redirected editor asset")
    return dict(bytes=path.stat().st_size, sha256=rlink.sha256(path))


def validate(grant):
    marker = direct(Path(grant["marker"]))
    engine = grant["engine"]
    if (not marker.is_absolute() or not marker.is_file() or
            not (engine == "godot" and marker.name == "project.godot"
                 or engine == "ue" and marker.suffix.lower() == ".uproject"
                 or engine == "blender" and marker.suffix.lower() == ".blend")):
        raise ValueError("Please grant a project.godot, .uproject or .blend file")
    if engine != "blender" and grant["write"]:
        binary = direct(Path(grant["binary"]))
        if (not binary.is_absolute() or not binary.is_file() or
                (engine == "ue" and binary.name.lower() != "unrealeditor-cmd.exe") or
                (engine == "godot" and not re.fullmatch(r"godot[\w.-]*\.exe", binary.name, re.I)) or
                rlink.sha256(binary) != grant["binarySha"]):
            raise ValueError("Invalid or changed editor binary. Regrant locally.")
        # The small Windows console executable delegates to its sibling binary.
        if engine == "godot" and binary.name.lower().endswith("_console.exe"):
            main = direct(binary.with_name(binary.name[:-12] + ".exe"))
            if not main.is_file() or rlink.sha256(main) != grant.get("godotSha"):
                raise ValueError("Godot executable changed or not pinned. Regrant locally.")
    directory = marker.parent
    if engine == "ue":
        if not MESH.fullmatch(grant["mesh"]):
            raise ValueError("Please grant a /Game/.../SKM_Manny mesh path without extension")
        directory /= "Content"
        mesh = direct(directory / (grant["mesh"][6:] + ".uasset"))
        if not mesh.is_file():
            raise ValueError("Granted mesh unavailable")
    if "rig" in grant:
        import motion_editor_rig as character
        if engine != "godot" or not grant["write"]:
            raise ValueError("Target character requires a writable Godot grant")
        character.validate(marker, grant["rig"])
    return direct(directory / "RuyiMotion")


def bind(alias, engine, marker, *, binary=None, mesh=None, writable=False, character=None,
         skeleton=None, mapping=None, root_motion=None):
    """Only invoked by the owner's local CLI, never routed from MCP."""
    path = grant_file(alias)
    if path.exists():
        raise FileExistsError("Alias exists. Revoke locally before replacing a grant.")
    grant = dict(marker=str(marker.resolve(strict=True)), engine=engine, write=writable, nonce=uuid.uuid4().hex)
    if engine == "ue":
        grant["mesh"] = mesh or "/Game/Characters/Mannequins/Meshes/SKM_Manny"
    if engine != "blender" and writable:
        if not binary:
            raise ValueError("Use --editor with a trusted local editor executable")
        exe = binary.resolve(strict=True)
        grant.update(binary=str(exe), binarySha=rlink.sha256(exe))
        if engine == "godot" and exe.name.lower().endswith("_console.exe"):
            grant["godotSha"] = rlink.sha256(direct(exe.with_name(exe.name[:-12] + ".exe")))
    validate(grant)
    if character is not None:
        import motion_editor_rig as rig
        if engine != "godot" or not writable:
            raise ValueError("Grant a trusted writable Godot character")
        marker = Path(grant["marker"])
        source = rig.project_path(marker, character)
        if source.suffix.lower() not in (".tscn", ".scn", ".glb", ".gltf"):
            raise ValueError("Choose an imported Godot character scene")
        if skeleton and (skeleton != "." and (":" in skeleton or "\\" in skeleton
                                             or any(p in ("", "..", ".") for p in skeleton.split("/")))):
            raise ValueError("Expected a skeleton path relative to the character root")
        before = (rlink.sha256(marker), rlink.sha256(source))
        with tempfile.TemporaryDirectory(prefix="ruyi-rig-") as directory:
            result = invoke(Path(directory), dict(character=character, skeleton=skeleton or ""), grant, "probe")
        if before != (rlink.sha256(marker), rlink.sha256(source)):
            raise ValueError("Character changed during profile capture")
        grant["rig"] = rig.profile(marker, character, result, {} if mapping is None else mapping,
                                   root_motion or "travel")
        validate(grant)
    elif any(v is not None for v in (skeleton, mapping, root_motion)):
        raise ValueError("Specify --character for Godot retargeting")
    path.parent.mkdir(exist_ok=True)
    with path.open("x", encoding="utf8") as stream:
        json.dump(grant, stream)


def target_revision(grant):
    """Hash grant nonce and target contents independently of unrelated asset additions."""
    marker = Path(grant["marker"])
    stamp = dict(grant=grant, marker=rlink.sha256(marker))
    if grant["engine"] == "ue":
        stamp["mesh"] = rlink.sha256(marker.parent / "Content" / (grant["mesh"][6:] + ".uasset"))
    return rlink.delivery_digest(stamp)


def project_state(alias, grant, ignore=None):
    folder = validate(grant)
    engine = grant["engine"]
    stamp = dict(target=target_revision(grant))
    pattern = re.compile(r"Ruyi_[0-9a-f]{32}" + re.escape(TYPES[engine]))
    files = []
    if folder.exists():
        for path in folder.iterdir():
            if pattern.fullmatch(path.name) and path != ignore and direct(path).is_file():
                stat = path.stat()
                files.append((stat.st_mtime_ns, path.name, stat.st_size))
    stamp["outputs"] = sorted(files, reverse=True)
    result = dict(project=alias, engine=engine, writable=grant["write"], revision=rlink.delivery_digest(stamp),
                  target=grant.get("mesh", TYPES[engine]), count=len(files),
                  recent=[dict(asset=Path(name).stem, bytes=size) for _, name, size in stamp["outputs"][:16]])
    if "rig" in grant:
        rig = grant["rig"]
        result["targetRig"] = dict(profile=rig["profile"], mapped=len(rig["mapping"]),
                                   rootMotion=rig["rootMotion"], skinnedMeshes=rig["skinnedMeshes"])
    return result


def inspect_project(alias, asset=None):
    try:
        if alias is None:
            if asset is not None:
                raise ValueError("Supply the project alias for this asset")
            rows = []
            for path in sorted(GRANTS.glob("project-*.json"))[:128]:
                name = path.stem[8:]
                if ALIASES.fullmatch(name):
                    grant = read(grant_file(name))
                    rows.append(dict(project=name, engine=grant["engine"], writable=grant["write"]))
            return {"projects": rows}
        grant = read(grant_file(alias))
        state = project_state(alias, grant)
        if asset is not None:
            from plugin import HOME
            if not re.fullmatch("Ruyi_[a-f0-9]{32}", asset):
                raise ValueError("Invalid asset")
            ident = asset[5:]
            claim = claim_for(ident, alias, grant) if journal_file(ident).exists() else None
            # A verification retry has its own job ID. Never rewrite the failed job's status.
            for job_id in dict.fromkeys([ident, *(claim or {}).get("verificationJobs", [])]):
                if not job_id or not JOB.fullmatch(job_id):
                    continue
                job = direct(HOME / "jobs" / job_id)
                path = direct(job / "status.json")
                if not path.is_file():
                    continue
                status = read(path)
                report = status.get("rlink", {}).get("editor", {})
                if (status.get("id") == job.name and report.get("project") == alias
                        and report.get("asset") == asset and status.get("state") == "done"
                        and rlink.checked_status(job, status).get("state") == "done"):
                    state["verifiedAsset"] = report
                    return state
            if not claim or not grant["write"]:
                raise ValueError("No current verified delivery for this project and asset")
            output = direct(validate(grant) / (asset + TYPES[grant["engine"]]))
            if "created" not in claim:
                # An orphan observed after a crash is not proof of ownership.
                state["recovery"] = dict(state="unknown" if output.exists() else "not_written", canVerify=False)
            elif fingerprint_asset(output) != claim["file"]:
                raise ValueError("Editor asset changed. Inspect manually.")
            else:
                state["recovery"] = dict(state="written_unverified", canVerify=True, verifyOnlyId=ident,
                                         source=claim["source"], expectedSources=claim["expectedSources"],
                                         expectedRevision=state["revision"], project=alias)
        return state
    except (OSError, KeyError) as e:
        raise ValueError("Unknown or unavailable editor project") from e


def authorize(args, expected, home):
    data = inspect_project(args["project"])
    if not data["writable"] or data["revision"] != args["expectedRevision"]:
        raise ValueError("Project read-only or changed. Inspect the authorized project before editing.")
    hashes = source_manifest(args["source"], expected, home)
    if "verifyOnlyId" in args:
        verify_claim(args, expected, hashes, read(grant_file(args["project"])))
    return hashes


def source_manifest(path, expected, home):
    match = SOURCE.fullmatch(path)
    if not match or set(expected) != {path}:
        raise ValueError("Pin exactly one jobs/<id>/motion.npz in expectedSources")
    directory = direct(home / "jobs" / match[1])
    try:
        status = rlink.checked_status(directory, read(direct(directory / "status.json")))
        link = status.get("rlink", {})
        if (status["id"] != directory.name or status["state"] != "done" or
                link.get("operation") not in ("motion_compose", "motion_loop") or not any(
                    x["path"] == path and x["sha256"] == expected[path] and x["type"] == "motion.clip"
                    for x in link["artifacts"])):
            raise ValueError("Expected an intact motion_compose or motion_loop job matching the pinned SHA-256.")
        return {x["path"]: x["sha256"] for x in link["artifacts"]}
    except (OSError, KeyError) as e:
        raise ValueError("Invalid source job") from e


def verify_claim(args, expected, hashes, grant):
    ident = args["verifyOnlyId"]
    claim = claim_for(ident, args["project"], grant)
    if ("created" not in claim or not grant["write"] or claim["source"] != args["source"]
            or claim["expectedSources"] != expected or claim["manifest"] != rlink.delivery_digest(hashes)):
        raise ValueError("Missing or mismatched creation evidence. Inspect the original job.")
    output = validate(grant) / ("Ruyi_" + ident + TYPES[grant["engine"]])
    if fingerprint_asset(output) != claim["file"]:
        raise ValueError("Editor asset changed. Do not verify altered output.")
    return claim


def check_asset(editor, ident):
    original = editor.get("verifyOnlyId", ident)
    if not JOB.fullmatch(ident) or not JOB.fullmatch(original) or editor["asset"] != "Ruyi_" + original:
        raise ValueError("Invalid editor asset")
    grant = read(grant_file(editor["project"]))
    folder = validate(grant)
    if (grant["engine"] != editor["engine"] or not grant["write"] or
            "targetRevision" in editor and editor["targetRevision"] != target_revision(grant)):
        raise ValueError("Editor grant changed")
    path = direct(folder / (editor["asset"] + TYPES[grant["engine"]]))
    if not editor["reloaded"] or fingerprint_asset(path) != dict(bytes=editor["bytes"], sha256=editor["sha256"]):
        raise ValueError("Editor asset changed")


def inspection_frames(data, status):
    """Cover the clip, seam peaks, contact transitions and rapid rotations in <=12 samples."""
    import numpy as np
    frames = len(data["local_rot_mats"])
    picks = [0, frames // 2, frames - 1]
    seams = status["rlink"].get("seams", [])
    for seam in sorted(seams, key=lambda s: s.get("maxRootStepMetres", 0), reverse=True)[:2]:
        picks.extend(seam.get("peakPair", ()))
    if "foot_contacts" in data:
        contact = data["foot_contacts"] > .5
        flips = np.flatnonzero(np.any(contact[1:] != contact[:-1], axis=1)) + 1
        if len(flips):
            picks.extend([int(flips[0]), int(flips[-1])])
    rot = data["local_rot_mats"]
    velocity = np.sum((rot[1:] - rot[:-1]) ** 2, axis=(2, 3))
    if velocity.max() > 1e-8:
        peak = int(np.argmax(velocity.max(axis=1)))
        picks.extend([peak, peak + 1])
    for s in seams[:2]:
        picks.extend([s["startFrame"], s["endExclusive"] - 1])
    picks.extend([frames // 4, 3 * frames // 4])
    return sorted(list(dict.fromkeys(i for i in picks if type(i) is int and 0 <= i < frames))[:12])


def prepare(tmp, request, hashes, master, job, grant):
    import numpy as np
    from engine import arrays

    def snapshot(name):
        src = direct(job.parent / request["sourceJob"] / name)
        expected = hashes.get("jobs/" + request["sourceJob"] + "/" + name)
        if not expected:
            raise ValueError("Re-export via motion_compose with " +
                             ("unreal=true" if name.endswith(".ue.json") else "blender=true"))
        shutil.copyfile(src, tmp / name)
        if rlink.sha256(tmp / name) != expected:
            raise ValueError("Companion artifact changed")

    data = arrays(master)
    frames, joints = data["local_rot_mats"].shape[:2]
    if not 3 <= frames <= 3600 or joints not in rlink.SKELETONS:
        raise ValueError("Invalid master dimensions")
    status = read(direct(job.parent / request["sourceJob"] / "status.json"))
    request.update(frames=frames, joints=joints, samples=inspection_frames(data, status))
    if request["engine"] == "ue":
        snapshot("motion.ue.json")
        return
    snapshot("skeleton.json")
    sk = read(tmp / "skeleton.json")
    if "rig" in grant:
        import motion_editor_rig as character
        rig = grant["rig"]
        if joints == 34:
            raise ValueError("Cannot retarget G1 to a humanoid character")
        result = character.retarget(data, sk, rig, request["samples"])
        request.update(character=rig["character"], skeleton=rig["skeleton"])
        write(tmp / "retarget.json", result)
        return
    posed = data["posed_joints"][request["samples"]]
    if request["engine"] == "blender":
        snapshot("full.blend")
        posed = posed[..., [0, 2, 1]] * [1, -1, 1]
    else:
        from scipy.spatial.transform import Rotation
        q = Rotation.from_matrix(data["local_rot_mats"].reshape(-1, 3, 3)).as_quat()
        sk.update(rotations=q.reshape(frames, joints, 4).tolist(), origin=data["root_positions"].tolist())
        write(tmp / "skeleton.json", sk)
    request["expected"] = posed.tolist()


def invoke(tmp, request, grant, mode):
    request = dict(request, phase=mode)
    write(tmp / "input.json", request)
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith(("PYTHON", "HF_", "HUGGINGFACE", "UE_PYTHON"))
           and not re.search("KEY|AUTH|PASSWORD|TOKEN|SECRET|CREDENTIAL", k.upper())}
    env["RUYI_EDITOR_REQUEST"] = str(tmp / "input.json")
    if grant["engine"] == "blender":
        command = [sys.executable, "-I", "-X", "utf8", BASE / "motion_editor_blender.py"]
    elif grant["engine"] == "godot":
        script = "motion_editor_rig.gd" if "character" in request else "motion_editor_godot.gd"
        command = [grant["binary"], "--headless", "--path", Path(grant["marker"]).parent,
                   "--script", BASE / script]
    else:
        command = [grant["binary"], grant["marker"], "-run=pythonscript",
                   "-script=" + str(BASE / "motion_editor_ue.py"), "-stdout", "-nullrhi",
                   "-unattended", "-nosplash", "-nop4", "-NoSound", "-nosourcecontrol"]
    try:
        subprocess.run(command, cwd=tmp, stdin=subprocess.DEVNULL, env=env, check=True, timeout=600,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        result = read(tmp / (mode + ".json"))
        if mode == "probe" and result.get("phase") == mode:
            return result
        if (result["phase"] != mode or not 1 <= result["tracks"] <= 4096 or
                int(result["tracks"]) != result["tracks"] or result["frames"] != request["frames"]):
            raise ValueError("Invalid editor response")
        if "rig" in grant:
            check_rig_report(grant["rig"], result)
        return result
    except (OSError, KeyError, ValueError, TypeError, subprocess.SubprocessError) as e:
        raise RuntimeError(f"Editor {mode} failed. Inspect project before retrying. See the local job log.") from e


def check_rig_report(rig, result):
    evidence = result["targetRig"]
    if (not all(rig[key] == evidence[key] for key in ("profile", "skinnedMeshes", "rootMotion"))
            or not 0 < evidence["mapped"] == result["tracks"] - 1 <= len(rig["mapping"])
            or not math.isfinite(evidence["scale"]) or evidence["scale"] <= 0
            or not 0 <= evidence["maxPositionErrorMetres"] <= .002
            or not 0 <= evidence["maxRotationErrorDegrees"] <= .25):
        raise ValueError("Target rig verification failed")
    for name in ("mapped", "skinnedMeshes"):
        evidence[name] = int(evidence[name])


def deliver(job, args, progress):
    from plugin import source

    alias, path = args["project"], args["source"]
    home = job.parent.parent
    master = source(path, {".npz"}, 128)
    expected = {path: rlink.sha256(master)}
    grant = read(grant_file(alias))
    hashes = authorize(args, expected, home)
    verify_only = "verifyOnlyId" in args
    ident = args.get("verifyOnlyId", job.name)
    engine, asset = grant["engine"], "Ruyi_" + ident
    folder = validate(grant)
    output = direct(folder / (asset + TYPES[engine]))
    if not verify_only and output.exists():
        raise ValueError("Destination is occupied")
    request = dict(sourceJob=SOURCE.fullmatch(path)[1], marker=grant["marker"], mesh=grant.get("mesh"),
                   engine=engine, asset=asset, output=str(output))

    def unchanged():
        if (read(grant_file(alias)) != grant or
                project_state(alias, grant, ignore=None if verify_only else output)["revision"] != args["expectedRevision"]):
            raise ValueError("Editor grant or target changed")

    with tempfile.TemporaryDirectory(dir=job) as work:
        tmp = Path(work)
        prepare(tmp, request, hashes, master, job, grant)
        if verify_only:
            claim = verify_claim(args, expected, hashes, grant)
            if claim["samples"] != request["samples"]:
                raise ValueError("Editor sampling changed. Review the original asset manually.")
            created = claim["created"]
            # UE compares the reloaded poses with those measured during the original creation.
            write(tmp / "create.json", created)
        else:
            progress("creating editor asset")
            unchanged()
            folder.mkdir(exist_ok=True)
            if direct(output).exists():
                raise ValueError("Destination is occupied")
            claim = dict(id=ident, project=alias, target=target_revision(grant), revision=args["expectedRevision"],
                         source=path, expectedSources=expected, manifest=rlink.delivery_digest(hashes),
                         samples=request["samples"])
            journal(ident, claim, create=True)
            created = invoke(tmp, request, grant, "create")
            unchanged()
            if not created or created.get("posesVerified") is not True:
                raise ValueError("Editor did not verify native animation")
            # Record the actual bytes before any interruptible progress update or second launch.
            claim.update(created=created, file=fingerprint_asset(output))
            journal(ident, claim)
        progress("reloading editor asset")
        unchanged()
        if fingerprint_asset(output) != claim["file"]:
            raise ValueError("Editor asset changed before reload")
        reloaded = invoke(tmp, request, grant, "reload")
        if created["tracks"] != reloaded["tracks"] or reloaded.get("posesVerified") is not True:
            raise ValueError("Editor did not verify native animation")
    unchanged()
    if source_manifest(path, expected, home) != hashes:
        raise ValueError("Motion source changed during editor delivery")
    editor = dict(project=alias, engine=engine, asset=asset, **claim["file"], targetRevision=claim["target"],
                  frames=request["frames"], fps=30, tracks=int(reloaded["tracks"]), reloaded=True,
                  revision=project_state(alias, grant)["revision"], sampledFrames=request["samples"])
    if verify_only:
        editor["verifyOnlyId"] = ident
    if "rig" in grant:
        editor["targetRig"] = reloaded["targetRig"]
    check_asset(editor, job.name)
    write(job / "editor.json", editor)
    if verify_only:
        # Preserve a previous verified result if this job stops before publishing status.json.
        journal(ident, dict(claim, verificationJobs=[job.name, *claim.get("verificationJobs", [])][:8]))
    return editor


def main():
    parser = argparse.ArgumentParser(description="Authorize only trusted, closed editor projects. "
                                     "Editor startup may execute their plugins and scripts.")
    sub = parser.add_subparsers(dest="action", required=True)
    grant = sub.add_parser("grant")
    grant.add_argument("alias")
    grant.add_argument("engine", choices=tuple(TYPES))
    grant.add_argument("marker", type=Path)
    grant.add_argument("--editor", type=Path)
    grant.add_argument("--mesh")
    grant.add_argument("--character", help="Godot res:// scene containing the existing skinned character")
    grant.add_argument("--skeleton", help="Skeleton3D path relative to the root of the character scene")
    grant.add_argument("--mapping", type=Path, help="Local JSON object overriding role-to-bone matching")
    grant.add_argument("--root-motion", choices=["travel", "inPlace"])
    grant.add_argument("--trust-and-write", action="store_true", help="Allow local editor execution and new assets")
    sub.add_parser("revoke").add_argument("alias")
    sub.add_parser("list")
    export = sub.add_parser("mapping", help="Print the role-to-bone map for a locally granted character")
    export.add_argument("alias")
    export.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "grant":
        bind(args.alias, args.engine, args.marker, binary=args.editor, mesh=args.mesh, writable=args.trust_and_write,
             character=args.character, skeleton=args.skeleton, mapping=read(args.mapping) if args.mapping else None,
             root_motion=args.root_motion)
    elif args.action == "revoke":
        grant_file(args.alias).unlink()
    elif args.action == "mapping":
        data = read(grant_file(args.alias))
        if "rig" not in data:
            parser.error("No target character bound to that alias")
        payload = json.dumps(data["rig"]["mapping"], ensure_ascii=False, indent=2)
        if args.output:
            with args.output.open("x", encoding="utf8") as stream:
                stream.write(payload + "\n")
        print(payload)
        return
    print(json.dumps(inspect_project(None), indent=2))


if __name__ == "__main__":
    main()
