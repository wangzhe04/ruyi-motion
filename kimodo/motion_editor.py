"""Local editor grants and guarded HyperLink project delivery. No CLI paths come from MCP."""
import argparse
from contextlib import contextmanager, suppress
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
import motion_child as child
import motion_hyperlink as rlink

GRANTS = BASE / "editor-projects"  # Outside the MCP studio.
VERIFY_ONLY = True
JOB = re.compile("[0-9a-f]{32}")
ALIASES = re.compile("[a-z][a-z0-9_-]{0,31}")
SOURCE = re.compile(r"jobs/([0-9a-f]{32})((?:/[0-9]{2})?)/motion\.npz")    # with a number: one performer of a scene
REPORT = re.compile(r"jobs/([0-9a-f]{32})/editor\.json")
NOT_GRANTED = ("The editor project {!r} is unknown or its files are not there. motion_editor_inspect without arguments lists the granted ones. "
               "The owner grants another on this computer: motion_editor.py grant <alias> ue|godot|blender <project file> "
               "--editor <program> --trust-and-write. See EDITORS.md.")
TYPES = {"ue": ".uasset", "godot": ".tscn", "blender": ".blend"}
MESH = re.compile(r"/Game/(?:[A-Za-z0-9_]+/)*[A-Za-z0-9_]+")
CHANGED = ("The project changed since expectedRevision was read. Nothing was written. Call motion_editor_inspect "
           "again and repeat the request with its new revision.")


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


def journal_file(ident, collection=False):
    """The ownership evidence lives with the local grant, outside the editable studio."""
    if not isinstance(ident, str) or not JOB.fullmatch(ident):
        raise ValueError("Invalid original editor job ID")
    return direct(GRANTS / ("collections" if collection else "deliveries") / (ident + ".json"))


def journal(ident, record, *, create=False, collection=False):
    """Claim the name before creating a native asset. Never replace a partial claim."""
    path = journal_file(ident, collection)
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


def claim_for(ident, alias, grant, collection=False, target=None):
    value = read(journal_file(ident, collection))
    claim = value["record"]
    if (value.get("sha256") != rlink.delivery_digest(claim) or claim.get("id") != ident
            or claim.get("project") != alias or claim.get("target") != (target or target_revision(grant))):
        raise ValueError("Editor grant, target or ownership record changed")
    return claim


@contextmanager
def delivery_lock(ident, *, collection=False):
    """Single writer per native destination, across MCP workers and local CLI invocations."""
    from filelock import FileLock, Timeout
    path = direct(journal_file(ident, collection).with_suffix(".lock"))
    path.parent.mkdir(exist_ok=True)
    if path.exists() and (not path.is_file() or path.stat().st_nlink != 1):
        raise ValueError("Redirected delivery lock")
    lock = FileLock(str(path))
    try:
        lock.acquire(timeout=0)
    except Timeout as e:
        raise ValueError("Editor delivery in progress. Inspect its status before retrying.") from e
    try:
        yield
    finally:
        lock.release()


def invoke_creation(tmp, request, grant, output, claim, *, collection=False):
    """Called under delivery_lock. Only a confirmed pre-write failure can reopen an intent."""
    ident, alias = claim["id"], claim["project"]
    initial = not journal_file(ident, collection).exists()
    if not initial:
        prior = claim_for(ident, alias, grant, collection)
        # A crash, an unowned output or a previously fingerprinted file that
        # later disappeared must never be treated as an invitation to create.
        if prior.pop("noOutput", None) is not True or prior != claim:
            raise FileExistsError("Existing delivery has no confirmed pre-write failure. Inspect the project.")
    if direct(output).exists():
        raise ValueError("Destination is occupied")
    journal(ident, claim, create=initial, collection=collection)
    try:
        return invoke(tmp, request, grant, "assemble" if collection else "create")
    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
        # invoke is synchronous and waits for the child to exit. An interrupted
        # worker (no return) leaves the original unconfirmed intent intact.
        # The Godot console launcher may still have a live child after a timeout.
        if any(isinstance(e, (InterruptedError, subprocess.TimeoutExpired)) for e in (exc, exc.__cause__)):
            raise
        # If confirmation fails, leave the protected intent and preserve the editor error.
        with suppress(OSError, ValueError, KeyError):
            try:
                direct(output).lstat()
            except FileNotFoundError:
                if read(grant_file(alias)) == grant and claim_for(ident, alias, grant, collection) == claim:
                    journal(ident, dict(claim, noOutput=True), collection=collection)
        raise


def pending_recovery(output, claim):
    if output.exists():
        return dict(state="unknown", canVerify=False)
    result = dict(state="not_written", canVerify=False)
    if claim.get("noOutput") is True:
        result["canRetryCreate"] = True
    return result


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
         skeleton=None, mapping=None, root_motion=None, foot_lock=False, cycle_closure=False):
    """Only invoked by the owner's local CLI, never routed from MCP."""
    path = grant_file(alias)
    if path.exists():
        raise FileExistsError("Alias exists. Revoke locally before replacing a grant.")
    if type(foot_lock) is not bool or foot_lock and (
            engine != "godot" or not character or not writable or root_motion not in (None, "travel")):
        raise ValueError("Foot lock requires a writable Godot character with travel root motion")
    if type(cycle_closure) is not bool or cycle_closure and (
            engine != "godot" or not character or not writable or root_motion not in (None, "travel") or foot_lock):
        raise ValueError("Cycle closure requires a separate writable Godot travel profile without foot lock")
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
                                   root_motion or "travel", foot_lock=foot_lock, cycle_closure=cycle_closure)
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


def project_stamp(grant, ignore=None):
    """The contents behind a revision: the target and every Ruyi asset in the project, newest first."""
    folder = validate(grant)
    engine = grant["engine"]
    stamp = dict(target=target_revision(grant))
    pattern = re.compile(r"Ruyi(?:Set)?_[0-9a-f]{32}" + re.escape(TYPES[engine]))
    files, sets = [], []
    if folder.exists():
        for path in folder.iterdir():
            if pattern.fullmatch(path.name) and path != ignore and direct(path).is_file():
                stat = path.stat()
                items = sets if path.name.startswith("RuyiSet_") else files
                items.append((stat.st_mtime_ns, path.name, stat.st_size))
    stamp["outputs"] = sorted(files, reverse=True)
    if sets:
        stamp["sets"] = sorted(sets, reverse=True)
    return stamp


def unchanged_since(alias, grant, revision, ignore=None):
    """Only finished or running deliveries of other jobs may have been added since the caller looked.

    Each of them has a name of its own, so parallel work on one project does not conflict. A changed target,
    a changed or missing asset and an asset without a local delivery record still do. Sizes are compared here,
    contents where an asset is used.
    """
    stamp = project_stamp(grant, ignore)
    if rlink.delivery_digest(stamp) == revision:
        return True

    def recorded(rows, collection):
        """How many of the newest assets are deliveries as their records describe them."""
        for count, (_, name, size) in enumerate(rows[:64]):
            try:
                claim = claim_for(Path(name).stem.rpartition("_")[2], alias, grant, collection, stamp["target"])
                if claim.get("file") and claim["file"]["bytes"] != size:
                    return count
            except (OSError, KeyError, TypeError, ValueError):
                return count
        return min(len(rows), 64)
    files, sets = stamp["outputs"], stamp.pop("sets", [])
    additions, collections = recorded(files, False), recorded(sets, True)
    for newer in range(additions + 1):
        for more in range(collections + 1):
            earlier = dict(stamp, outputs=files[newer:], **(dict(sets=sets[more:]) if sets[more:] else {}))
            if rlink.delivery_digest(earlier) == revision:
                return True
    return False


def project_state(alias, grant, ignore=None):
    stamp = project_stamp(grant, ignore)
    engine = grant["engine"]
    files, sets = stamp["outputs"], stamp.get("sets", [])
    result = dict(project=alias, engine=engine, writable=grant["write"], revision=rlink.delivery_digest(stamp),
                  target=grant.get("mesh", TYPES[engine]), count=len(files),
                  recent=[dict(asset=Path(name).stem, bytes=size) for _, name, size in stamp["outputs"][:16]])
    if "rig" in grant:
        rig = grant["rig"]
        result["targetRig"] = dict(profile=rig["profile"], mapped=len(rig["mapping"]),
                                   rootMotion=rig["rootMotion"], skinnedMeshes=rig["skinnedMeshes"])
        if size := character_scale(rig):
            result["characterScale"] = size
        if rig.get("footLock"):
            result["targetRig"]["footLockEnabled"] = True
        if rig.get("cycleClosure"):
            result["targetRig"]["cycleClosureEnabled"] = True
        result["collections"] = [Path(name).stem for _, name, _ in stamp.get("sets", [])[:16]]
    return result


def character_scale(rig):
    """Leg length against the 77-joint reference, so a motion can be authored to this character's size."""
    from motion_editor_rig import REFERENCE_LEG, frame, indices, rest_pose
    try:
        leg = frame(rest_pose(rig)[0], indices(rig["names"], rig["parents"], rig["mapping"]), rig.get("up", (0., 1., 0.)))[1]
        return round(float(leg) * float(rig.get("metresPerUnit", 1.)) / REFERENCE_LEG, 4)
    except (KeyError, ValueError, TypeError, IndexError):
        return None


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
            if re.fullmatch("RuyiSet_[0-9a-f]{32}", asset):
                return inspect_collection(state, grant, asset)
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
                # A damaged status cannot attest the asset. Also do not let it
                # hide an independent recovery receipt or the local creation record.
                try:
                    status = read(path)
                    manifest = status["rlink"]
                    report = manifest["editor"]
                except (KeyError, TypeError, ValueError):
                    continue
                if (status.get("id") == job.name and manifest.get("operation") == "motion_editor_import"
                        and isinstance(report, dict) and report.get("project") == alias
                        and report.get("asset") == asset and status.get("state") == "done"
                        and rlink.checked_status(job, status).get("state") == "done"):
                    state["verifiedAsset"] = report
                    return state
            if not claim or not grant["write"]:
                raise ValueError("No current verified delivery for this project and asset")
            output = direct(validate(grant) / (asset + TYPES[grant["engine"]]))
            if "created" not in claim:
                # An orphan observed after a crash is not proof of ownership.
                state["recovery"] = pending_recovery(output, claim)
            elif fingerprint_asset(output) != claim["file"]:
                raise ValueError("Editor asset changed. Inspect manually.")
            else:
                state["recovery"] = dict(state="written_unverified", canVerify=True, verifyOnlyId=ident,
                                         source=claim["source"], expectedSources=claim["expectedSources"],
                                         expectedRevision=state["revision"], project=alias)
        return state
    except (OSError, KeyError) as e:
        raise ValueError(NOT_GRANTED.format(alias)) from e


def authorize(args, expected, home):
    data = inspect_project(args["project"])
    if not data["writable"]:
        raise ValueError("This project is granted read-only. Importing needs a writable grant from the owner.")
    if not unchanged_since(args["project"], read(grant_file(args["project"])), args["expectedRevision"]):
        raise ValueError(CHANGED)
    hashes = source_manifest(args["source"], expected, home)
    if "verifyOnlyId" in args:
        verify_claim(args, expected, hashes, read(grant_file(args["project"])))
    return hashes


def check_companions(args, hashes):
    """Say at admission what the import would only find after waiting for its turn behind other work."""
    engine = read(grant_file(args["project"]))["engine"]
    needed = {"ue": ["motion.ue.json"], "godot": ["skeleton.json"], "blender": ["skeleton.json", "full.blend"]}[engine]
    missing = [name for name in needed if Path(args["source"]).with_name(name).as_posix() not in hashes]
    if missing:
        raise ValueError(f"This master has no {missing[0]}. Re-export it via motion_compose with "
                         + ("unreal=true" if engine == "ue" else "blender=true") + ", then import that job.")


def source_manifest(path, expected, home):
    match = SOURCE.fullmatch(path)
    if not match or set(expected) != {path}:
        raise ValueError("Pin exactly one jobs/<id>/motion.npz in expectedSources. Of a scene that is jobs/<id>/01/motion.npz for its first performer.")
    directory = direct(home / "jobs" / match[1])
    try:
        status = rlink.checked_status(directory, read(direct(directory / "status.json")))
        link = status.get("rlink", {})
        if (status["id"] != directory.name or status["state"] != "done" or
                link.get("operation") not in ("motion_compose", "motion_loop", "motion_keyframe", "motion_perform", "motion_asset_import", "motion_scene") or not any(
                    x["path"] == path and x["sha256"] == expected[path] and x["type"] == "motion.clip"
                    for x in link["artifacts"])):
            raise ValueError("Expected an intact motion_compose, motion_loop, motion_perform, motion_asset_import, motion_scene or motion_keyframe job "
                             "matching the pinned SHA-256.")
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
    owner, _, performer = request["sourceJob"].partition("/")
    status = read(direct(job.parent / owner / "status.json"))
    if performer:
        # What the job says of this one performer stands beside its motion.
        snapshot("edit.json")
        status = dict(status, result=read(tmp / "edit.json"))
    request.update(frames=frames, joints=joints, samples=inspection_frames(data, status))
    if request["engine"] == "ue":
        snapshot("motion.ue.json")
        if difference := status.get("result", {}).get("poseDifference"):
            request["poseDifference"] = difference
        return
    snapshot("skeleton.json")
    sk = read(tmp / "skeleton.json")
    if "rig" in grant:
        import motion_editor_rig as character
        from motion_editor_comparison import Comparison
        rig = grant["rig"]
        if joints == 34:
            raise ValueError("Cannot retarget G1 to a humanoid character")
        if rig.get("cycleClosure"):
            from motion_editor_cycle import check_source
            snapshot("edit.json")
            stamp = read(direct(job.parent / owner / "delivery.json"))
            check_source(status, request["sourceJob"], hashes, stamp, read(tmp / "edit.json"))
        result = character.retarget(data, sk, rig, request["samples"], source=status)
        comparison = Comparison(data, sk, rig, result)
        comparison.foot_lock = result.pop("footLock", None)
        comparison.hands = result.pop("hands", None)
        comparison.cycle = result.pop("cycleClosure", None)
        comparison.cycle_expected, comparison.cycle_original = result.pop("cycleEdges", (None, None))
        if comparison.cycle_expected is not None:
            request["cycleBones"] = [item["index"] for item in result["tracks"]]
        request.update(character=rig["character"], skeleton=rig["skeleton"], comparisonBones=comparison.bones)
        write(tmp / "retarget.json", result)
        return comparison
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
    env = child.environment(RUYI_EDITOR_REQUEST=str(tmp / "input.json"))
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
        noisy = False
        try:
            child.run(command, cwd=tmp, stdin=subprocess.DEVNULL, env=env, timeout=600,
                      shared_helpers=grant["engine"] == "ue", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.CalledProcessError:
            # UE also exits with 1 when the project logged an error of its own. The response is written last,
            # and deliver() checks the asset and its poses again in a second process.
            if grant["engine"] != "ue" or not (tmp / (mode + ".json")).is_file():
                raise
            noisy = True
        result = read(tmp / (mode + ".json"))
        if mode in ("probe", "assemble", "playback") and result.get("phase") == mode:
            return result
        if (result["phase"] != mode or not 1 <= result["tracks"] <= 4096 or
                int(result["tracks"]) != result["tracks"] or result["frames"] != request["frames"]):
            raise ValueError("Invalid editor response")
        if "rig" in grant:
            check_rig_report(grant["rig"], result)
        if noisy:
            result["projectErrors"] = True
        return result
    except (OSError, KeyError, ValueError, TypeError, subprocess.SubprocessError) as e:
        target = " for " + request["asset"] if "asset" in request else ""
        raise RuntimeError(f"Editor {mode} failed{target}. Inspect project before retrying. See the local job log.") from e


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
    if "supportFrames" in evidence or "metresPerUnit" in rig:
        count = evidence.get("supportFrames", -1)
        if (type(count) not in (float, int) or not 0 <= count <= result["frames"] or int(count) != count
                or not math.isfinite(evidence.get("heightOffsetMetres", math.nan))
                or count and not 0 <= evidence.get("supportHeightP95Metres", math.nan) < math.inf):
            raise ValueError("Invalid target support evidence")
        evidence["supportFrames"] = int(count)


def start_placement(master, size=1., facing=0.):
    """Read the start position only. Masters without a root track have none to report."""
    import numpy as np
    from motion_edit import placement
    try:
        with np.load(master, allow_pickle=False) as data:
            return placement(data["root_positions"], size, facing) if "root_positions" in data.files else None
    except (OSError, ValueError):
        return None


def _publish_credits(folder, asset):
    import motion_credits
    if owed := motion_credits.now():
        motion_credits.publish(direct(folder / f"{asset}.{motion_credits.FILE}"), owed)


def deliver(job, args, progress):
    from plugin import source

    alias, path = args["project"], args["source"]
    home = job.parent.parent
    master = source(path, {".npz"}, 128)
    expected = {path: rlink.sha256(master)}
    if (rlink.source_artifact(home, path, expected[path]) or {}).get("keys", {}).get("draft"):
        raise ValueError("This motion is a draft: solved once and not checked. Send its request again without draft and deliver that take.")
    grant = read(grant_file(alias))
    hashes = authorize(args, expected, home)
    verify_only = "verifyOnlyId" in args
    ident = args.get("verifyOnlyId", job.name)
    engine, asset = grant["engine"], "Ruyi_" + ident
    folder = validate(grant)
    output = direct(folder / (asset + TYPES[engine]))
    if not verify_only and output.exists():
        raise ValueError("Destination is occupied")
    request = dict(sourceJob="".join(SOURCE.fullmatch(path).groups()), marker=grant["marker"], mesh=grant.get("mesh"),
                   engine=engine, asset=asset, output=str(output))

    def unchanged():
        if (read(grant_file(alias)) != grant or
                not unchanged_since(alias, grant, args["expectedRevision"], ignore=None if verify_only else output)):
            raise ValueError("Editor grant or target changed")

    with delivery_lock(ident), tempfile.TemporaryDirectory(dir=job) as work:
        tmp = Path(work)
        comparison = prepare(tmp, request, hashes, master, job, grant)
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
            created = invoke_creation(tmp, request, grant, output, claim)
            unchanged()
            if not created or created.get("posesVerified") is not True:
                raise ValueError("Editor did not verify native animation")
            # Record the actual bytes before any interruptible progress update or second launch.
            claim.update(created=created, file=fingerprint_asset(output))
            journal(ident, claim)
        _publish_credits(folder, asset)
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
        if created.get("projectErrors") or reloaded.get("projectErrors"):
            editor["warnings"] = [child.PROJECT_ERRORS]
        if engine == "blender":
            editor["projectRelativePath"] = "RuyiMotion/" + output.name
        elif engine == "ue":
            editor["package"] = "/Game/RuyiMotion/" + asset
            if "rootReadback" in reloaded:
                import numpy as np
                from motion_join import worst_feet
                feet = np.asarray(reloaded["feetCm"], dtype=float).reshape(request["frames"], 2, 2, 3)
                if not np.isfinite(feet).all():
                    raise ValueError("Invalid reloaded UE foot positions")
                editor["rootReadback"] = reloaded["rootReadback"]
                editor["nativeFeet"] = worst_feet(feet[..., [0, 2, 1]]/100., 30)
            if "poseDifference" in request:
                # Measured when the clip was imported. The reload only proves that this pose was saved.
                editor["poseDifference"] = request["poseDifference"]
        # Only these two importers fit the motion to the character and subtract the first root position.
        size = reloaded.get("targetRig", {}).get("scale") or reloaded.get("scale")
        if size and (engine == "ue" or "rig" in grant):
            size = float(size) * float(grant.get("rig", {}).get("metresPerUnit", 1.))
            editor["characterScale"] = round(float(size), 4)
            facing = reloaded.get("targetRig", {}).get("facingDegrees", 0.)
            if spot := start_placement(master, float(size), facing):
                editor["placement"] = dict(spot, note="Put the actor here (Y up, same origin as the objects). This asset "
                                                      "starts at the actor." + ("" if "yawDegrees" not in spot else
                                           " Turn it by yawDegrees about Y: the character stands turned in its own scene.")
                                           + ("" if abs(size-1) < .03 else
                                           f" The character is {size:.2f} times the reference. Touching objects of fixed "
                                           f"size needs a master authored with characterScale {size:.2f}."))
        if verify_only:
            editor["verifyOnlyId"] = ident
        if "rig" in grant:
            editor["targetRig"] = reloaded["targetRig"]
            points = reloaded.pop("comparisonPoints", None)
            editor["targetRig"]["comparison"] = comparison.report(points)
            if getattr(comparison, "hands", None):
                reloaded["hands"] = comparison.hand_errors(points)
            if comparison.foot_lock is not None:
                from motion_editor_foot_lock import verify
                editor["targetRig"]["footLock"] = verify(comparison.foot_lock, editor["targetRig"]["comparison"])
            if comparison.cycle is not None:
                from motion_editor_cycle import verify
                editor["targetRig"]["cycleClosure"] = verify(
                    comparison.cycle, comparison.cycle_expected, comparison.cycle_original,
                    reloaded.pop("cyclePoints", None))
        if hands := reloaded.get("hands"):
            # Palms against the places they touch, hold or rest on in the master, as the engine plays them.
            # A hand that nobody asked for, only found on the body, is told and not judged.
            editor["hands"] = [dict(row, **({} if row.get("found") else {"passed": row["missedFrames"] == 0})) for row in hands]
        check_asset(editor, job.name)
        write(job / "editor.json", editor)
        if verify_only:
            # Preserve a previous verified result if this job stops before publishing status.json.
            journal(ident, dict(claim, verificationJobs=[job.name, *claim.get("verificationJobs", [])][:8]))
    return editor


def bound_actions(args, expected, home, grant):
    """Bind each action to an intact, project-specific native delivery and its report."""
    if grant.get("engine") != "godot" or "rig" not in grant or not grant["write"]:
        raise ValueError("A writable Godot character grant is required")
    names, sources, bound = {"RuyiSequence"}, set(), []
    for action in args["actions"]:
        asset, source, name = action["asset"], action["source"], action["name"]
        match = REPORT.fullmatch(source)
        if not match or name in names or not re.fullmatch("[A-Za-z][A-Za-z0-9_-]{0,47}", name):
            raise ValueError("Name each action once and pin its editor delivery report")
        names.add(name)
        sources.add(source)
        job = direct(home / "jobs" / match[1])
        status = rlink.checked_status(job, read(direct(job / "status.json")))
        manifest = status.get("rlink", {})
        files = [item for item in manifest.get("artifacts", []) if item["type"] == "editor.report"]
        editor = manifest.get("editor", {})
        if (status.get("state") != "done" or status["id"] != job.name
                or manifest.get("operation") != "motion_editor_import" or len(files) != 1
                or files[0]["path"] != source
                or files[0]["sha256"] != expected.get(source)
                or editor.get("project") != args["project"] or editor.get("asset") != asset
                or editor.get("targetRig", {}).get("profile") != grant["rig"]["profile"]
                or editor != read(direct(job / "editor.json"))):
            raise ValueError("Use intact verified editor reports for the same project and character")
        bound.append(dict(name=name, asset=asset, frames=editor["frames"], tracks=editor["tracks"],
                          bytes=editor["bytes"], sha256=editor["sha256"]))
    if sources != set(expected):
        raise ValueError("Pin exactly the referenced editor reports")
    validate_clips(bound, args.get("blendFrames", 6))
    return bound


def authorize_playback(args, expected, home):
    grant = read(grant_file(args["project"]))
    if not unchanged_since(args["project"], grant, args["expectedRevision"]):
        raise ValueError(CHANGED)
    return bound_actions(args, expected, home, grant)


def deliver_playback(job, args, progress):
    from plugin import source
    expected = {a["source"]: rlink.sha256(source(a["source"], {".json"})) for a in args["actions"]}
    home = job.parent.parent
    bound = authorize_playback(args, expected, home)
    recipe = dict(actions=args["actions"], expectedSources=expected)
    labels = [a["name"] + "=" + a["asset"] for a in args["actions"]]
    result = playback(args["project"], labels, args.get("blendFrames", 6), progress=progress,
                      expected_revision=args["expectedRevision"], bound=bound, recipe=recipe)
    if bound_actions(args, expected, home, read(grant_file(args["project"]))) != bound:
        raise ValueError("Editor reports changed during playback")
    check_playback(result)
    write(job / "editor.json", result)
    return result


def validate_clips(clips, blend_frames):
    if not 2 <= len(clips) <= 24 or type(blend_frames) is not int or not 0 <= blend_frames <= 120:
        raise ValueError("Use 2–24 named assets and a 0–120 frame blend")
    if (any(c["frames"] < 2 or c["frames"] <= blend_frames or c["tracks"] != clips[0]["tracks"] for c in clips)
            or any(c["frames"] < blend_frames * 2 for c in clips[1:-1])):
        raise ValueError("Incompatible tracks or overlapping transitions. Use a shorter blend.")


def validate_runtime(result, clips, blend_frames, frames, meshes):
    """Validate all runtime evidence, including exact (zero-based, half-open) overlap windows."""
    def integer(name, expected=None):
        value = result.get(name)
        if (type(value) not in (float, int) or not math.isfinite(value) or value != int(value)
                or (expected is not None and value != expected)):
            raise ValueError("Invalid runtime count")
        result[name] = int(value)
        return result[name]

    def measurements(item):
        for key, limit in (("maxRootStepMetres", math.inf), ("peakRotationDegrees", 180.001)):
            value = item.get(key)
            if type(value) not in (int, float) or not 0 <= value < limit or value > result[key]:
                raise ValueError("Invalid runtime movement measurement")

    integer("framesChecked", frames)
    integer("skinnedMeshes", meshes)
    integer("transitions", len(clips) - 1)
    if (result.get("phase") != "playback" or result.get("names") != [c["name"] for c in clips]
            or len(result.get("seams", [])) != len(clips) - 1
            or not 0 <= integer("rootPeakFrame") < frames
            or not 0 <= integer("rotationPeakFrame") < frames):
        raise ValueError("Godot did not verify the animation library and runtime poses")
    measurements(result)
    end = clips[0]["frames"]
    for marker, following in zip(result["seams"], clips[1:]):
        if (marker.get("name") != following["name"] or marker.get("startFrame") != end - blend_frames
                or marker.get("endFrame") != end):
            raise ValueError("Invalid runtime transition boundary")
        measurements(marker)
        end += following["frames"] - blend_frames


def inspect_collection(state, grant, asset):
    alias = state["project"]
    if "rig" not in grant or not grant.get("write"):
        raise ValueError("Invalid collection grant")
    claim = claim_for(asset[8:], alias, grant, collection=True)
    output = direct(validate(grant) / (asset + ".tscn"))
    if not claim.get("file"):
        state["recovery"] = pending_recovery(output, claim)
    elif fingerprint_asset(output) != claim["file"]:
        raise ValueError("Animation library changed. Inspect manually.")
    elif claim.get("playback"):
        state["verifiedCollection"] = dict(asset=asset, **claim["file"], **claim["playback"])
    else:
        state["recovery"] = dict(state="written_unverified", canVerify=True, project=alias,
                                 expectedRevision=state["revision"], blendFrames=claim["spec"]["blendFrames"],
                                 names=[c["name"] + "=" + c["asset"] for c in claim["spec"]["clips"]],
                                 **claim.get("recipe", {}))
    return state


def check_playback(report):
    if (not re.fullmatch(r"RuyiSet_[0-9a-f]{32}", report["asset"]) or report["engine"] != "godot"
            or report.get("reloaded") is not True):
        raise ValueError("Invalid animation library report")
    alias = report["project"]
    grant = read(grant_file(alias))
    if grant.get("rig", {}).get("profile") != report["profile"]:
        raise ValueError("Animation library target changed")
    info = inspect_collection(dict(project=alias, revision=report["revision"]), grant, report["asset"])
    actual = info.get("verifiedCollection", {})
    if not actual or any(report.get(k) != v for k, v in actual.items()):
        raise ValueError("Animation library could not be verified")


def playback(alias, labels, blend_frames, *, expected_revision=None, bound=None, recipe=None, progress=lambda _: None):
    """Create a named Godot animation library and replay it in an independent process."""
    import motion_editor_rig as character
    grant = read(grant_file(alias))
    if "rig" not in grant or not grant["write"] or grant["engine"] != "godot":
        raise ValueError("A writable Godot character grant is required")
    if not 2 <= len(labels) <= 24 or type(blend_frames) is not int or not 0 <= blend_frames <= 120:
        raise ValueError("Use 2–24 named assets and a 0–120 frame blend")
    rig = grant["rig"]
    folder = validate(grant)
    base = project_state(alias, grant)["revision"]
    if expected_revision is not None and not unchanged_since(alias, grant, expected_revision):
        raise ValueError("Project changed before assembly")
    clips, seen = [], {"RuyiSequence"}
    for spec in labels:
        match = re.fullmatch(r"([A-Za-z][A-Za-z0-9_-]{0,47})=(Ruyi_[a-f0-9]{32})", spec)
        if not match or match[1] in seen:
            raise ValueError("Provide distinct Name=Ruyi_<id> clips. RuyiSequence is reserved.")
        name, asset = match.groups()
        seen.add(name)
        info = inspect_project(alias, asset)
        report = info.get("verifiedAsset", {})
        if (info["revision"] != base or report.get("targetRig", {}).get("profile") != rig["profile"]
                or report.get("asset") != asset or not report.get("reloaded")):
            raise ValueError("Use verified assets from the same target character and grant")
        clips.append(dict(name=name, asset=asset, frames=report["frames"], sha256=report["sha256"],
                          tracks=report["tracks"], bytes=report["bytes"]))
    validate_clips(clips, blend_frames)
    if bound is not None and bound != clips:
        raise ValueError("Editor reports changed before assembly")
    frames = sum(c["frames"] for c in clips) - (len(clips) - 1) * blend_frames
    spec = dict(format=1, clips=clips, blendFrames=blend_frames, target=target_revision(grant))
    ident = rlink.delivery_digest(spec)[:32]
    asset = "RuyiSet_" + ident
    output = direct(folder / (asset + ".tscn"))
    request = dict(asset=asset, character=rig["character"], skeleton=rig["skeleton"],
                   frames=frames, skinnedMeshes=rig["skinnedMeshes"], **character.playback_axes(rig), **spec)
    revision = project_state(alias, grant, ignore=output)["revision"]
    if project_state(alias, grant)["revision"] != base:
        raise ValueError("Project changed while preparing assembly")

    def unchanged():
        if (read(grant_file(alias)) != grant or project_state(alias, grant, ignore=output)["revision"] != revision
                or any(fingerprint_asset(folder / (clip["asset"] + ".tscn")) !=
                       dict(sha256=clip["sha256"], bytes=clip["bytes"]) for clip in clips)):
            raise ValueError("Target or source changed. Inspect the character again.")

    with delivery_lock(ident, collection=True), tempfile.TemporaryDirectory(prefix="ruyi-playback-") as directory:
        tmp = Path(directory)
        unchanged()
        if output.exists():
            # Repeating the same sequence only verifies. Never adopt an unowned existing file.
            claim = claim_for(ident, alias, grant, collection=True)
            if claim.get("spec") != spec or claim.get("file") != fingerprint_asset(output):
                raise ValueError("Stored sequence changed or ownership is uncertain.")
        else:
            progress("creating animation library " + asset)
            unchanged()
            claim = dict(id=ident, project=alias, target=spec["target"], spec=spec, recipe=recipe or {})
            assembled = invoke_creation(tmp, request, grant, output, claim, collection=True)
            if assembled.get("frames") != frames or assembled.get("tracks") != clips[0]["tracks"]:
                raise ValueError("Invalid sequence creation")
            unchanged()
            claim.update(file=fingerprint_asset(output))
            journal(ident, claim, collection=True)
        _publish_credits(folder, asset)
        progress("reloading animation library " + asset)
        unchanged()
        if fingerprint_asset(output) != claim["file"]:
            raise ValueError("Animation library changed before playback")
        result = invoke(tmp, request, grant, "playback")
        unchanged()
        if fingerprint_asset(output) != claim["file"]:
            raise ValueError("Animation library changed during playback")
        validate_runtime(result, clips, blend_frames, frames, rig["skinnedMeshes"])
        journal(ident, dict(claim, playback=result), collection=True)
    return dict(asset=asset, project=alias, engine="godot", resource="res://RuyiMotion/" + output.name,
                profile=rig["profile"], sourceAssets=[dict(asset=c["asset"], sha256=c["sha256"]) for c in clips],
                revision=project_state(alias, grant)["revision"], reloaded=True,
                blendFrames=blend_frames, **claim["file"], **result)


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
    optional = grant.add_mutually_exclusive_group()
    optional.add_argument("--foot-lock", action="store_true",
                          help="Opt in to bounded contact stabilization on a traveling Godot character")
    optional.add_argument("--cycle-closure", action="store_true",
                          help="Opt in to precise torso rotation closure for verified Godot loops")
    grant.add_argument("--trust-and-write", action="store_true", help="Allow local editor execution and new assets")
    sub.add_parser("revoke").add_argument("alias")
    sub.add_parser("list")
    export = sub.add_parser("mapping", help="Print the role-to-bone map for a locally granted character")
    export.add_argument("alias")
    export.add_argument("--output", type=Path)
    assemble = sub.add_parser("playback", help="Create or verify a named animation set on a granted Godot character")
    assemble.add_argument("alias")
    assemble.add_argument("clips", nargs="+", metavar="Name=Ruyi_<id>")
    assemble.add_argument("--blend-frames", type=int, default=6)
    args = parser.parse_args()
    if args.action == "grant":
        bind(args.alias, args.engine, args.marker, binary=args.editor, mesh=args.mesh, writable=args.trust_and_write,
             character=args.character, skeleton=args.skeleton, mapping=read(args.mapping) if args.mapping else None,
             root_motion=args.root_motion, foot_lock=args.foot_lock, cycle_closure=args.cycle_closure)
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
    elif args.action == "playback":
        print(json.dumps(playback(args.alias, args.clips, args.blend_frames), ensure_ascii=False, indent=2))
        return
    print(json.dumps(inspect_project(None), indent=2))


if __name__ == "__main__":
    main()
