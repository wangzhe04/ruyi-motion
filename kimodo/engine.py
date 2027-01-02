"""Fixed operations for isolated Motion Studio workers."""
from contextlib import ExitStack, contextmanager
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile

import motion_credits
from motion_film import FILMS
import motion_hyperlink as rlink
import motion_rules
import ruyi_compute as compute
from plugin import DEFAULT, HOME, LOCK, TYPES, VERSION, check_sheet_frames, film_fps, read, save, source

EXT = {"kimodo": ".npz", "amass": ".npz", "g1-csv": ".csv", "soma-bvh": ".bvh", "glb": ".glb"}


class PromptBatchTimeout(TimeoutError):
    """Cooperative deadline, checked on queue, diffusion, export and publication boundaries."""


class JobProgress:
    """Monotonic spans for one isolated worker. Start-up precedes this process's timer."""

    def __init__(self, job):
        self.job = job
        self.start = time.perf_counter_ns()
        self.deadline = None
        try:
            startup = max(0, time.time_ns() - (job / "request.json").stat().st_mtime_ns)
        except OSError:
            startup = 0
        self.lane = "worker"
        self.priority = "normal"
        self.placement = None
        self.totals = dict(startupMs=startup, workerQueueMs=0, gpuQueueMs=0, modelLoadMs=0,
                           inferenceMs=0, exportMs=0, previewMs=0, analysisMs=0, editorMs=0, validationMs=0)
        self.rounds = []
        self.active = {}
        self.ready = []                           # Results that can be used while the job goes on.
        self.kept = ""                            # What to do with them if the job does not get to its end.

    def snapshot(self, preview=False):
        now = time.perf_counter_ns()
        total = round((now-self.start+self.totals["startupMs"])/1e6, 3)
        spans = {name: round((elapsed+now-self.active.get(name, now))/1e6, 3)
                 for name, elapsed in self.totals.items()}
        return dict(schema="ruyi.motion.timing.v1", lane=self.lane, priority=self.priority, **spans, totalMs=total,
                    firstPreviewMs=total if preview else None, rounds=list(self.rounds))

    def check_cancel(self):
        if (self.job / "cancel").exists():
            raise InterruptedError()
        if self.deadline is not None and time.perf_counter_ns() >= self.deadline:
            raise PromptBatchTimeout("Prompt batch exceeded its soft time budget.")

    def __call__(self, stage):
        self.check_cancel()
        if self.placement is not None:
            self.placement()
        status = self.job / "status.json"
        try:
            save(status, dict(id=self.job.name, state="running", stage=stage, timing=self.snapshot(), **self.left()))
        except PermissionError as error:
            # An external reader can still hold the old status after all replace retries.
            # Omit only a transient heartbeat. Publication and new deliverables remain strict.
            if (getattr(error, "winerror", None) not in (5, 32, 33) or self.ready or
                    not error.filename2 or Path(error.filename2) != status):
                raise
            prior = read(status)
            if not isinstance(prior, dict) or prior.get("id") != self.job.name or prior.get("state") != "running":
                raise
            self.check_cancel()

    def left(self):
        """The results that can be used already, whatever becomes of the job."""
        return {"ready": list(self.ready)} if self.ready else {}


@contextmanager
def timed(progress, key, **detail):
    """Allow normal progress callbacks in library callers, including tests."""
    if not isinstance(progress, JobProgress):
        yield
        return
    progress.active[key] = time.perf_counter_ns()
    try:
        yield
    finally:
        elapsed = time.perf_counter_ns()-progress.active.pop(key)
        progress.totals[key] += elapsed
        if detail:
            progress.rounds.append(dict(**detail, inferenceMs=round(elapsed/1e6, 3)))


def arrays(path):
    import numpy as np
    with zipfile.ZipFile(path) as archive:
        items = archive.infolist()
        if len(items) > 64 or sum(x.file_size for x in items) > 128 * 1024**2:
            raise ValueError("NPZ exceeds 128 MiB unpacked")
        for item in items:
            with archive.open(item) as src:
                fmt = np.lib.format
                version = fmt.read_magic(src)
                shape, _, dtype = (fmt.read_array_header_1_0 if version == (1, 0)
                                   else fmt.read_array_header_2_0)(src)
                if dtype.hasobject or math.prod(shape) * dtype.itemsize > item.file_size:
                    raise ValueError("Unsafe NPZ header")
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def constraints(args, length):
    import numpy as np
    from scipy.spatial.transform import Rotation
    tracks = list(args.get("constraints", []))
    if args.get("constraintFile"):
        tracks.extend(read(source(args["constraintFile"], {".json"}, 32)))
    for pin in args.get("pins", []):
        data = arrays(source(pin["source"], {".npz"}))
        frames = pin["frames"]
        mat = data["local_rot_mats"][frames]
        rot = Rotation.from_matrix(mat.reshape(-1, 3, 3)).as_rotvec().reshape(*mat.shape[:2], 3)
        tracks.append(dict(type=pin["type"], frame_indices=pin.get("targetFrames", frames),
                           local_joints_rot=rot.tolist(), root_positions=data["root_positions"][frames].tolist()))
    for track in tracks:
        ids = track["frame_indices"]
        if (track["type"] not in TYPES or not ids or any(type(i) is not int or not 0 <= i < length for i in ids)
                or ids != sorted(set(ids))):
            raise ValueError("Expected sorted, unique frame indices in [0, total frames)")
        required = ("smooth_root_2d",) if track["type"] == "root2d" else ("local_joints_rot", "root_positions")
        for key in set(required).union(track.keys() & {"smooth_root_2d", "global_root_heading"}):
            a = np.asarray(track[key], dtype=np.float32)
            if a.shape[0] != len(ids) or not np.isfinite(a).all():
                raise ValueError("Invalid track or frame count: " + key)
            if key == "local_joints_rot":
                if a.ndim != 3 or a.shape[1] not in (22, 30, 34, 77) or a.shape[2] != 3:
                    raise ValueError("Expected per-joint axis angles")
            elif a.shape != (len(ids), 3 if key == "root_positions" else 2):
                raise ValueError("Expected coordinates per frame: " + key)
            track[key] = a.tolist()
    return tracks


PATH_REACH = 60          # frames in which a segment still walks back to where a pinned pose wants it


def boundary_keys(tracks, frames):
    """Where the path is at the last frame of each segment, for ends that no key holds.

    The model draws one segment after the other and gives each only the keys of its own frames. So a segment runs on past its
    last key to anywhere, and the next one has to jump back to the path. One more key at its end keeps it on the path.
    """
    import numpy as np
    from scipy.interpolate import PchipInterpolator
    keys, path = {0: [0., 0.]}, set()               # A motion without a key at frame 0 starts at the origin.
    for track in sorted(tracks, key=lambda row: row["type"] == "root2d"):
        places = track.get("smooth_root_2d") or [[x, z] for x, _, z in track["root_positions"]]
        keys.update(zip(track["frame_indices"], places))
        if track["type"] == "root2d":
            path.update(track["frame_indices"])
    times = sorted(keys)
    curve = PchipInterpolator(times, np.array([keys[t] for t in times], dtype=float)) if len(times) > 1 else None
    found = []
    for end in np.cumsum(frames)[:-1].tolist():
        end -= 1
        after = next((t for t in times if t > end), None)
        if end in keys or after is None:
            continue
        before = max(t for t in times if t < end)
        # With time to walk, a pose far ahead leaves the way there to the text. So does a path that comes back to its place.
        if after-end > PATH_REACH and (after not in path or np.hypot(*np.subtract(keys[after], keys[before])) < .5):
            continue
        found.append((end, np.round(curve(end), 4).tolist()))
    return [dict(type="root2d", frame_indices=[end for end, _ in found], smooth_root_2d=[at for _, at in found])] if found else []


def kept_still(tracks, args, frames, first=0):
    """Frames of the finished motion that holding the feet must not touch: (hips, (left foot, right foot)).

    The hips stay where a pose, a hand or a foot is pinned or a contact was asked for, and a foot where it is itself pinned or in contact. A path
    over the ground asks for no height. first is the frame of the motion where the tracks begin.
    """
    hips, feet = set(), (set(), set())

    def keep(rows, *sides):
        rows = [row for row in rows if 0 <= row < frames]
        hips.update(rows)
        for side in sides:
            feet[side].update(rows)
    for track in tracks:
        names = track.get("joint_names", ()) if track["type"] == "end-effector" else ()
        if track["type"] != "root2d":
            keep([first+i for i in track["frame_indices"]], *(side for side, name in enumerate(("left", "right")) if track["type"] in ("fullbody", name+"-foot")
                                                              or name.title()+"Foot" in names))
    for row in args.get("scene", ()):
        if row["mode"] == "contact":
            keep(range(row.get("startFrame", 0), min(frames, row.get("endFrame", frames))), *(side for side, name in enumerate(("left-foot", "right-foot")) if name == row["joint"]))
    return sorted(hips), tuple(sorted(rows) for rows in feet)


def feet_way(args):
    """held or model. Without a word: held, but for a motion that was asked for as the model makes it, and for an edit that leaves the legs alone."""
    if args.get("replaceRange", {}).get("bodyPart", "fullbody") != "fullbody":
        return "model"
    return args.get("feet", "held" if args.get("postprocess", True) else "model")


def convert(path, target, args):
    from kimodo.exports.motion_convert_lib import convert_motion_files
    convert_motion_files(str(path), str(target), from_fmt=args.get("from"), to_fmt=args["to"],
                         source_fps=args.get("sourceFps"), z_up=args.get("zUp", True),
                         mujoco_rest_zero=args.get("mujocoRestZero", False),
                         bvh_standard_tpose=args.get("standardTPose", False))


def clear_model_frames(error):
    """Drop tensors and model references held by tracebacks, keeping diagnostic stack locations."""
    pending, seen = [error], set()
    while pending:
        current = pending.pop()
        if current is not None and id(current) not in seen:
            seen.add(id(current))
            traceback.clear_frames(current.__traceback__)
            pending.extend((current.__cause__, current.__context__))


def run_model(args, progress, run, *, role="motion", estimate=2048):
    """Own CUDA until the model has left scope, even after the stdio client exits."""
    import gc
    requested = args.get("device", "auto")
    if requested == "cpu":
        # This process is dedicated to one request. Hide CUDA from upstream auto probes too.
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    report = dict(schema=compute.SCHEMA, requested=requested, device="cpu", waitedMs=0)
    ticket = None
    try:
        if requested != "cpu" and torch.cuda.is_available():
            with timed(progress, "gpuQueueMs"):
                ticket = compute.Lease(role).acquire(compute.setting("RUYI_GPU_WAIT_SEC", 300, 1800), progress)
            report["waitedMs"] = ticket.wait_ms
            progress("GPU memory preflight")
            estimate = compute.setting("RUYI_MOTION_ESTIMATE_MIB", estimate, 65536) or estimate
            encoder = os.environ.get("TEXT_ENCODER_DEVICE", "cpu")
            # Drawing streams one layer. Scoring and the editor still load the whole encoder.
            drawing = "segments" in args
            extra = 2048 if drawing else 16384
            if encoder != "cpu" and drawing:
                # Preflight measures the current card only.
                supported = encoder in ("auto", "cuda", "cuda:0") and torch.cuda.is_bf16_supported(including_emulation=False)
                encoder = "cuda" if supported else "cpu"
                os.environ["TEXT_ENCODER_DEVICE"] = encoder
                if not supported:
                    report["encoderFallback"] = "cpu"
            budget = compute.preflight(torch, estimate + (extra if encoder != "cpu" else 0))
            if not budget["fits"] and encoder != "cpu" and (drawing or requested == "auto"):
                os.environ["TEXT_ENCODER_DEVICE"] = "cpu"
                report["encoderFallback"] = "cpu"
                budget = compute.preflight(torch, estimate)
            report.update(budget)
            if budget["fits"]:
                report["device"] = "cuda"
            else:
                # Following an initialized CUDA context upstream may still choose
                # CUDA internally. Do not retry with a second device in this process.
                raise RuntimeError(f"GPU preflight: {budget['freeMiB']} MiB free, "
                                   f"{budget['estimateMiB']} + {budget['reserveMiB']} MiB required. "
                                   "Close other GPU apps or request device=cpu.")
        elif requested == "cuda":
            raise RuntimeError("CUDA requested but unavailable")
        if report["device"] == "cpu":
            os.environ["TEXT_ENCODER_DEVICE"] = "cpu"
        report["encoder"] = os.environ.get("TEXT_ENCODER_DEVICE", "cpu")
        try:
            result = run(report["device"])
        except BaseException as exc:
            # A cancelled diffusion can otherwise retain its model through
            # exception frame locals past empty_cache() and GPU lease release.
            clear_model_frames(exc)
            raise
        result["compute"] = report
        return result
    finally:
        if ticket is not None:
            try:
                gc.collect()
                torch.cuda.empty_cache()
            finally:
                ticket.release()


def generate(job, args, progress):
    from motion_quality import candidate_checks, requirements, selection_gates
    draft = run_model(args, progress, lambda device: _generate(args, progress, device))
    # All returned channels are CPU arrays. Release the GPU before CPU-only conversion and review.
    if "biomechanics" in args and not selection_gates(args):
        draft["scores"] = []
        with timed(progress, "analysisMs"):
            for i, sample in enumerate(draft["batch"], 1):
                progress(f"measuring motion preferences {i}/{len(draft['batch'])}")
                evidence, failed = candidate_checks(sample, requirements(args), draft["fps"],
                                                     edit=args.get("replaceRange"))
                if failed:
                    raise ValueError("A deferred preference unexpectedly rejected a motion")
                draft["scores"].append(evidence)
            del sample
    progress("exporting")
    with timed(progress, "exportMs"):
        if "promptBatch" in args:
            result = _publish_generated(job, draft, args, progress=progress)
        else:
            result = _publish_generated(job, draft, args)
    del draft
    if args.get("review"):
        index = args.get("reviewCandidate", 1)
        if index > result["samples"]:
            result["reviewUnavailable"] = dict(candidate=index, reason="candidate_not_accepted")
        else:
            progress("Blender")
            texts = ([f"Motion {index}"] if "promptBatch" in args else [s["text"] for s in args["segments"]])
            master = job / f"{index:02d}/motion.npz"
            digest = rlink.sha256(master)
            try:
                with timed(progress, "previewMs"):
                    result["review"] = review(job, master, {"description": " ".join(texts)[:240]})
            except InterruptedError:
                raise
            except (OSError, RuntimeError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
                # The optional renderer can fail after acceptance and export. Keep its
                # diagnostics local and still require an intact primary delivery.
                traceback.print_exc()
                if rlink.sha256(master) != digest:
                    raise ValueError("The reviewed master changed during rendering")
                result["reviewUnavailable"] = dict(candidate=index, reason="preview_failed")
    return result


def _drawing_encoder(segments, progress, device):
    """Kimodo asks for one segment at a time. Prepare the group on the first call."""
    encoder = None

    def encode(texts):
        nonlocal encoder
        if encoder is None:
            from motion_text import TextEncoder
            from plugin import HUB
            encoder = TextEncoder(HUB, HOME, device)
            encoder.prepare([segment["text"] for segment in segments], progress)
        return encoder(texts)

    return encode


def _generate(args, progress, device):
    from kimodo import load_model
    model_name = args.get("model", DEFAULT)
    progress("loading " + model_name + " / " + device)
    with timed(progress, "modelLoadMs"):
        target = os.environ.get("TEXT_ENCODER_DEVICE", "cpu") if device == "cuda" else "cpu"
        encoder = _drawing_encoder(args["segments"], progress, target)
        model = load_model(model_name, device=device, text_encoder=encoder)
    if "promptBatch" in args:
        from functools import partial
        from motion_prompt_batch import generate as generate_prompts
        # Scene checks run once on the group. Each foot pass still needs the requested contacts.
        return generate_prompts(args, progress, device, model, partial(_generate_clip, contact_args=args))
    if "edit" in args:
        from motion_repose import generate as generate_edit
        return generate_edit(args, progress, device, model)
    return _generate_clip(args, progress, device, model)


def _generate_clip(args, progress, device, model, *, contact_args=None):
    import numpy as np
    from kimodo.tools import seed_everything
    from kimodo.constraints import load_constraints_lst
    model_name = args.get("model", DEFAULT)
    texts = [s["text"] for s in args["segments"]]
    from motion_revise import frames_of, validate
    from motion_quality import selection_gates
    fps = model.fps
    span = args.get("replaceRange")
    length = span["endFrame"]-span["startFrame"] if span else None
    frames = frames_of(args["segments"], fps, span and max(30, length))
    length = length or sum(frames)
    tracks = constraints(args, length)
    added = boundary_keys(tracks, frames) if len(frames) > 1 and tracks else []
    tracks += added
    if span and length < 30:
        for track in tracks:
            track["frame_indices"] = [i+(30-length)//2 for i in track["frame_indices"]]
    conditions = load_constraints_lst(tracks, model.skeleton)
    samples, steps = args.get("samples", 1), args.get("steps", 100)
    seed = args.get("seed", 42)
    mode = args.get("guidance")
    cfg = {"cfg_type": mode} if mode else {}
    if "weights" in args:
        cfg["cfg_weight"] = args["weights"][0] if mode == "regular" else args["weights"]
    def report(sequence, **_):
        for index, item in enumerate(sequence):
            if index % 5 == 0:
                progress(f"diffusion {index + 1}/{steps}")
            yield item
    from motion_revise import search, patch, window
    original = None
    if span:
        original = arrays(source(span["source"], {".npz"}))
        window(span, len(original["root_positions"]), sum(frames))

    # Frames that others count on stay as they are: pins, contacts, and in an edit the clip around it with the first and last frame of the new part.
    from compose import skeleton
    from motion_feet import finish
    offset = span["startFrame"]-max(0, 30-length)//2 if span else 0
    whole = len(original["root_positions"]) if span else sum(frames)
    still, still_feet = kept_still(tracks, contact_args or args, whole, offset)
    if span:
        around = {*range(span["startFrame"]+1), *range(span["endFrame"]-1, whole)}
        still, still_feet = sorted(around.union(still)), tuple(sorted(around.union(rows)) for rows in still_feet)
    window_of = (max(0, span["startFrame"]-1), min(whole, span["endFrame"]+1)) if span else None
    way, told = feet_way(args), {}

    def render(current, size=samples):
        progress("text encoding and diffusion")
        seed_everything(current)
        with timed(progress, "inferenceMs", seed=current, samples=size):
            output = model(texts, frames, num_denoising_steps=steps, constraint_lst=conditions, num_samples=size,
                           multi_prompt=True, num_transition_frames=args.get("transition", 5),
                           post_processing=args.get("postprocess", True) and "-G1-" not in model_name,
                           root_margin=args.get("rootMargin", .04), first_heading_angle=float(args.get("heading", 0)),
                           progress_bar=report, return_numpy=True, **cfg)
        batch = []
        for i in range(size):
            single = {k: v[i] if isinstance(v, np.ndarray) and v.ndim and len(v) == size else v
                      for k, v in output.items()}
            if len(single["posed_joints"]) != sum(frames) or not np.isfinite(single["posed_joints"]).all():
                raise ValueError("Invalid generated motion")
            candidate = patch(original, single, span) if span else single
            candidate, said = finish(candidate, skeleton(candidate["local_rot_mats"].shape[1]), way, still=still, still_feet=still_feet, window=window_of)
            validate(candidate)
            if said:
                told[current, i+1] = said
            batch.append(candidate)
        return batch

    try:
        batch, seed, quality = search(render, args.get("quality"), seed, span, samples=samples,
                                      requested=selection_gates(args), fps=fps)
    finally:
        # An interrupted nested callback retains closure cells even after its
        # ordinary frame locals have been cleared.
        del model, conditions
    samples = len(batch)
    meta = dict(texts=texts, durations=[f / fps for f in frames], diffusion_steps=steps,
                num_samples=samples, seed=seed, model=model_name)
    if mode:
        w = args.get("weights", [0])
        meta["cfg"] = dict(enabled=mode != "nocfg", text_weight=w[0], constraint_weight=w[-1])
    if span:
        meta["replaceRange"] = span
    # This boundary must not retain the model, a tensor, or a callback referencing either.
    return dict(batch=batch, quality=quality, original=original, meta=meta, tracks=tracks, segmentFrames=frames, feet=told,
                fps=fps, device=device, **({"boundaryKeys": added[0]} if added else {}))


def generation_config(draft, args):
    """Technical inputs only. Prompts and filenames are deliberately outside this digest."""
    from motion_quality import requirements
    model = draft["meta"]["model"]
    keys = ("type", "frame_indices", "local_joints_rot", "root_positions", "smooth_root_2d", "global_root_heading")
    if "edit" in args:
        keys += ("joint_names",)
    constraints = [{key: row[key] for key in keys if key in row} for row in draft["tracks"]]
    encoder = draft.get("compute", {}).get("encoder", "cpu" if draft["device"] == "cpu" else "unknown")
    config = dict(schema="ruyi.motion.generation.v1", engineVersion=VERSION, model=model,
                  modelRevision=LOCK.get("nvidia/"+model, {}).get("rev"), fps=draft["fps"],
                  device=draft["device"], requestedDevice=args.get("device", "auto"), encoder=encoder,
                  segmentFrames=draft["segmentFrames"], steps=draft["meta"]["diffusion_steps"],
                  transition=args.get("transition", 5), heading=float(args.get("heading", 0)),
                  rootMargin=float(args.get("rootMargin", .04)), guidance=args.get("guidance", "model_default"),
                  weights=[float(w) for w in args.get("weights", [])], standardTPose=args.get("standardTPose", False),
                  postprocess=args.get("postprocess", True) and "-G1-" not in model,
                  constraintsSha256=rlink.delivery_digest(constraints),
                  **(dict(feet=feet_way(args)) if draft.get("feet") else {}))
    if requirements(args):
        config["evaluationSha256"] = rlink.delivery_digest(dict(requirements(args), quality=args.get("quality")))
    if "edit" in args:
        config.update(heading=draft["heading"], rootMargin=draft["rootMargin"])
        config["edit"] = dict({key: value for key, value in args["edit"].items() if key != "source"}, sourceSha256=rlink.sha256(source(args["edit"]["source"], {".npz"})),
                              contextStartFrame=draft["contextStartFrame"], origin=draft["origin"])
    if "replaceRange" in args:
        span = args["replaceRange"]
        config["replaceRange"] = dict(sourceSha256=rlink.sha256(source(span["source"], {".npz"})),
                                      startFrame=span["startFrame"], endFrame=span["endFrame"],
                                      bodyPart=span.get("bodyPart", "fullbody"), blendFrames=span.get("blendFrames", 6),
                                      strength=float(span.get("strength", 1.)))
        from motion_revise import ARM_BLEND_PROFILE, arm_blend
        if arm_blend(span, "-G1-" in model):
            config["replaceRange"]["blendProfile"] = ARM_BLEND_PROFILE
    return config


def _publish_generated(job, draft, args, *, progress=None):
    from kimodo.exports.motion_io import save_kimodo_npz
    from compose import skeleton
    from motion_quality import leap_warning, motion_profile
    from motion_revise import measure
    batch, quality, meta = draft["batch"], draft["quality"], draft["meta"]
    samples, model_name, seed = len(batch), meta["model"], meta["seed"]
    span, original = meta.get("replaceRange"), draft["original"]
    fmt = "g1-csv" if "-G1-" in model_name else "amass" if "-SMPLX-" in model_name else "soma-bvh"
    prompts, warnings = draft.get("prompts"), []
    base_config = None if prompts else generation_config(draft, args)
    candidates = []
    for i in range(samples):
        current = prompts[i] if prompts else draft
        if prompts:
            if progress:
                progress(f"exporting prompt {i+1}/{samples}")
            base_config = generation_config(dict(current, compute=draft.get("compute", {})), args)
        folder = job / f"{i+1:02d}"
        folder.mkdir()
        single = batch[i]
        save_kimodo_npz(str(folder / "motion.npz"), single)
        if quality:
            provenance = quality["accepted"][i]
            metrics = quality["attempts"][provenance["batch"]-1]["metrics"][provenance["sample"]-1]
        else:
            provenance = draft.get("provenance") or dict(seed=seed, batch=1, sample=i+1, batchSize=samples)
            metrics = measure(single, span)
        digest = rlink.sha256(folder / "motion.npz")
        config = dict(base_config, **provenance)
        if prompts:
            config.update(promptIndex=i+1, outputSha256=digest)
        profile = motion_profile(single, skeleton(single["local_rot_mats"].shape[1]), draft["fps"])
        warnings += [f"Candidate {i+1}: {told}" for told in leap_warning(
            single["root_positions"], draft["fps"], "Give the path keys that a person can reach in time, or take another seed.")]
        candidate = dict(candidate=i+1, sha256=digest, metrics=metrics, profile=profile,
                         generationFingerprint=rlink.delivery_digest(config), **provenance)
        if quality:
            decisions = quality["attempts"][provenance["batch"]-1].get("decisions")
            if decisions is not None:
                candidate.update(decisions[provenance["sample"]-1])
        elif "scores" in draft:
            candidate.update(draft["scores"][i])
        # Every prompt of a batch was the only sample of its own draft.
        if feet := current.get("feet", {}).get((provenance["seed"], 1 if prompts else provenance["sample"])):
            candidate["feet"] = feet
        candidate.update({key: draft[key] for key in ("choice", "edit") if key in draft})
        kept = {}
        if span and "edit" not in args:
            # An edit of the source that is still in this motion. The next edit near it has to know of it.
            from motion_repose import edits_of, still_there
            if edits := still_there(edits_of(span["source"]), single):
                kept["edits"] = edits
        candidates.append(candidate)
        save(folder / "meta.json", {**current["meta"], **candidate, **kept, "generationConfig": config,
                                    "num_samples": 1 if prompts else provenance["batchSize"]})
        save(folder / "constraints.json", current["tracks"])
        convert(folder / "motion.npz", folder / ("motion_" + fmt + EXT[fmt]),
                {"to": fmt, "standardTPose": args.get("standardTPose", False)})
    result = dict(frames=len(batch[0]["posed_joints"]), fps=draft["fps"], samples=samples, model=model_name,
                  device=draft["device"], seed=seed, candidates=candidates)
    if warnings:
        result["warnings"] = warnings
    if "boundaryKeys" in draft:
        result["boundaryKeys"] = draft["boundaryKeys"]
    if prompts:
        del result["frames"]
        result["promptBatch"] = draft["promptBatch"]
    elif "biomechanics" in args:
        from motion_biomechanics import ranking
        result["ranking"] = ranking(candidates)
    if "compute" in draft:
        result["compute"] = draft["compute"]
    if span:
        # The file on disk must retain *all* source channels outside the changed interval.
        from motion_edit import verify_mask
        a, b = span["startFrame"], span["endFrame"]
        for i in range(samples):
            saved = arrays(job / f"{i+1:02d}/motion.npz")
            for key, data in original.items():
                if any(saved[key][part].tobytes() != data[part].tobytes() for part in (slice(a), slice(b, None))):
                    raise ValueError("A preserved frame changed")
            verify_mask(original, saved, span)
        result["replaceRange"] = dict(span, generatedFrames=b-a, preservedFrames=result["frames"]-(b-a))
    if quality:
        result["quality"] = quality
    return result


def prepare_preview_clip(local, options):
    """Give the proxy renderer at most its 3600-frame limit, keeping interpolation neighbors."""
    import numpy as np
    positions = arrays(local).get("posed_joints")
    if (positions is None or positions.ndim != 3 or positions.shape[1] not in rlink.SKELETONS
            or positions.shape[2] != 3 or not 2 <= len(positions) <= 9600):
        raise ValueError("Review needs a Kimodo posed_joints track with 2 to 9600 frames")
    count = len(positions)
    original_start, rate = options["start"], options["sourceFps"]
    first = original_start*rate
    if first >= count:
        raise ValueError("Review starts past the end of the source")
    original_digest = rlink.sha256(local)
    if count > 3600:
        requested = round(options["fps"]*options["seconds"])
        last = (original_start + (requested-1)/options["fps"])*rate
        offset = max(0, math.floor(first)-1)
        stop = min(count, math.ceil(last)+2)
        # local is a private copy. Neither the source nor the job snapshot is rewritten.
        turns = arrays(local).get("global_rot_mats")
        np.savez(local, posed_joints=positions[offset:stop], **({"global_rot_mats": turns[offset:stop]} if turns is not None else {}))
        options["start"] = (first-offset)/rate
        options["frameOffset"] = offset
        return count, original_start, original_digest, rlink.sha256(local)
    return count, original_start, original_digest, original_digest


def review_scene(name, count):
    """Where the boxes and objects of a key-pose clip are in each of its frames, in the size of the clip. None without any."""
    import motion_origin
    origin = motion_origin.of(name)
    if not origin or not origin.surrounded():
        return None
    try:
        objects, obstacles, size = origin.things()
        # What a job carried on, or a scene, says where things are in a file. A request alone says it in keys.
        whole = origin.operation != "motion_keyframe" or "base" in origin.args and "objects" not in origin.args
        return _scene(dict(objects=objects, obstacles=obstacles, characterScale=size), origin.file.parent if origin.file else origin.folder, count, whole=whole)
    except (ValueError, LookupError, TypeError, AttributeError, OSError):
        return None                               # The film shows the person without it as well.


def long_side(row):
    """From the handle of a thing to its tip, as far as a person would swing it."""
    import numpy as np
    way = np.array(row.get("points", (0., .08, 0.)), float)
    return way*min(1., 2.5/np.linalg.norm(way))


def _scene(args, job, count, whole=False):
    import numpy as np
    from motion_keys_solve import home_of, object_tracks
    from motion_solids import Solid
    size, moving = args.get("characterScale", 1.), object_tracks(args.get("objects", ()), count)
    if (whole or any("held" in row or "flights" in row for row in args.get("objects", ()))) and (job / "objects.json").is_file():
        # What the body carries was written down when the body was known.
        from scipy.spatial.transform import Rotation
        for row in read(job / "objects.json")["objects"]:
            at, turned = np.array(row["positions"], float), Rotation.from_quat(row["quaternions"]).as_matrix()
            if len(at) == count:
                moving[row["name"]] = turned, at
    corners, homes = [], {row["name"]: home_of(row) for row in args.get("objects", ())}
    for box in args.get("obstacles", ()):
        bounds = Solid(box).bounds                # The film of the 15 point figure knows only boxes.
        rows = np.array([[bounds[k >> axis & 1][axis] for axis in range(3)] for k in range(8)], float)
        if "object" in box:
            turned, at = moving[box["object"]]
            corners.append(np.einsum("nij,kj->nki", turned, rows-homes[box["object"]])+at[:, None])
        else:
            corners.append(np.tile(rows, (count, 1, 1)))
    for row in args.get("objects", ()):
        if ("held" in row or "flights" in row) and not any(box.get("object") == row["name"] for box in args.get("obstacles", ())):
            # A bar as long as the thing shows how it is turned. Without points it is a small block.
            way = long_side(row)
            side = np.cross(way, np.eye(3)[np.abs(way).argmin()])
            side *= (.015 if "points" in row else .04)/np.linalg.norm(side)
            other = np.cross(way, side)/np.linalg.norm(way)
            turned, at = moving[row["name"]]
            bar = np.array([way*(k & 1)+side*(1 if k & 2 else -1)+other*(1 if k & 4 else -1) for k in range(8)])
            corners.append(np.einsum("nij,kj->nki", turned, bar)+at[:, None])
    carried = []
    for row in args.get("objects", ()):
        # The picture has room for what a hand swings about. While nobody holds it, it counts as part of the body.
        tip = arrays(job / "motion.npz")["root_positions"][:count].astype(float)*size if row.get("held") and "points" in row else None
        if tip is not None and len(tip) == count:
            turned, at = moving[row["name"]]
            for hold in row["held"]:
                if hold["joint"].endswith("hand"):
                    a, b = hold["startFrame"], hold["endFrame"]
                    tip[a:b] = turned[a:b] @ long_side(row)+at[a:b]
            carried.append(tip)
    return dict(carried=(np.array(carried) if carried else np.zeros((0, count, 3)))/size, corners=(np.array(corners) if corners else np.zeros((0, count, 8, 3)))/size,
                points=(np.array([at for _, at in moving.values()]) if moving else np.zeros((0, count, 3)))/size)


def review(job, path, args):
    """A film, still pictures of several views, or both."""
    from motion_views import stills
    if args.get("quick") and args.get("film"):
        from motion_picture import quick_film
        return quick_film(job, path, args)
    summary = film(job, path, {k: v for k, v in args.items() if k not in ("views", "problems", "film")}) if args.get("film") or not stills(args) else None
    if stills(args):
        from motion_picture import pictures
        summary = pictures(job, path, args, summary)
    return summary


def skin_film(folder, path, args, options):
    """The film and its sheet with the skin of the body and the shape of the things around it. None where that is not possible: a robot, points
    without rotations, no Blender that draws. Then the 15 point body is filmed as before."""
    try:
        from motion_around import of_source
        from motion_picture import film as draw
        data = arrays(path)
        if data.get("local_rot_mats") is None or data["local_rot_mats"].shape[1] not in (22, 30, 77) or "root_positions" not in data:
            return None
        count = len(data["local_rot_mats"])
        return draw(folder, of_source(args.get("source"), data), options, count)
    except (OSError, RuntimeError, ValueError, LookupError, TypeError, ImportError, subprocess.SubprocessError):
        traceback.print_exc()
        for name in ("review.mp4", "sheet.png"):
            (folder / name).unlink(missing_ok=True)
        return None


def film(job, path, args):
    with tempfile.TemporaryDirectory(prefix="ruyi-motion-", dir=job) as tmp:
        folder = Path(tmp)
        local = "input" + path.suffix.lower()
        shutil.copyfile(path, folder / local)
        fps = film_fps(args)
        options = dict(fps=fps, seconds=min(8, 240 / fps), start=0, sourceFps=30, step=6, passes=2,
                       facing="auto", rig="reference", description="")
        options.update(args, source=local)
        clip = prepare_preview_clip(folder / local, options) if path.suffix.lower() == ".npz" else None
        notes = []
        if clip is not None:
            check_sheet_frames(args, clip[0], notes=notes)
            options.update({k: args[k] for k in ("frames",) if k in args})
        scene = review_scene(args.get("source"), clip[0]) if clip is not None else None
        if scene:
            import numpy as np
            # A long source was cut, and so is its scene.
            first = round((clip[1]-options["start"])*options["sourceFps"])
            np.savez(folder / "scene.npz", **{key: rows[:, first:first+3600] for key, rows in scene.items()})
        drawn = None
        if clip is not None and "rig" not in args:
            drawn = skin_film(folder, path, args, dict(options, start=clip[1]))
            options.update(film="given") if drawn else None
        save(folder / "request.json", options)
        proc = subprocess.run([sys.executable, "-I", "-m", "ruyi_motion_reference", "run"],
                              input=json.dumps({"directory": tmp}).encode(), stdout=subprocess.PIPE,
                              timeout=600)
        if proc.returncode:
            said = proc.stdout.decode(errors="replace")[:200]
            if "frames_outside" in said:
                raise ValueError("A frame in frames is not in the film. They count from 0 in the source. Ask for frames between start and start plus seconds, "
                                 "or leave frames out for an even spread.")
            raise RuntimeError(said or "Blender worker failed")
        target = HOME / "motions" / job.name
        if not target.resolve().is_relative_to(HOME.resolve()):
            raise ValueError("Invalid motion library")
        report = read(folder / "report.json")
        summary = report["summary"]
        if (type(summary["frameCount"]) is not int or not 1 <= summary["frameCount"] <= 240
                or not 1 <= summary["fps"] <= 240):
            raise ValueError("Invalid preview frame count or rate")
        summary["sourceSha256"] = rlink.sha256(folder / local)
        # The proxy worker interpolates NPZ positions at the requested times.
        # Report all contributing original frames, clamped for the last sample.
        if clip is not None:
            count, original_start, digest, staged_digest = clip
            if summary["sourceSha256"] != staged_digest:
                raise ValueError("Preview source changed while rendering")
            rate = options["sourceFps"]
            first = original_start*rate
            last = (original_start + (summary["frameCount"]-1)/summary["fps"])*rate
            start, stop = math.floor(first+1e-8), min(count, math.ceil(last-1e-8)+1)
            aligned = rate == summary["fps"] and abs(first-round(first)) < 1e-8 and stop-start == summary["frameCount"]
            summary.update(sourceSha256=digest, sourceStart=start, sourceEnd=stop,
                           sourceFps=rate, frameAligned=aligned)
        if notes:
            summary["readAs"] = notes
        if drawn and "sheet" not in summary:
            summary["sheet"] = dict(file="sheet.png", **drawn)
        save(folder / "report.json", report)
        # Publish all four files together into the Workbench's default motion_search library.
        staging = folder / "publish"
        staging.mkdir()
        for name in ("motion.json", "animation.blend", "review.mp4", "sheet.png", "report.json"):
            item = folder / name
            if name == "sheet.png" and not item.exists():
                raise RuntimeError("The film has no sheet.png. The installed Ruyi Motion Reference is older than this engine. Install the one of the same package.")
            if item.resolve(strict=True) != item or not item.is_file() or item.stat().st_size == 0:
                raise ValueError("Missing or empty preview output")
            item.replace(staging / name)
        if (job / "cancel").exists():
            raise InterruptedError()
        target.parent.mkdir(exist_ok=True)
        staging.rename(target)
        return summary


def score(args, progress=lambda stage: None):
    return run_model(args, progress, lambda device: _score(args, device, progress), estimate=1536)


def _score(args, device, progress):
    import torch
    from kimodo import load_model
    with timed(progress, "modelLoadMs"):
        model = load_model("tmr-soma-rp", device=device, default_family="TMR")
    with timed(progress, "inferenceMs"), torch.inference_mode():
        text = model.encode_raw_text([args["text"]], unit_vector=True)
        items = []
        for name in args["motions"]:
            joints = arrays(source(name, {".npz"}))["posed_joints"]
            motion = model.encode_motion(torch.from_numpy(joints).float().to(device), unit_vector=True)
            items.append({"source": name, "cosine": float((motion * text).sum().item())})
    return {"ranking": sorted(items, key=lambda x: -x["cosine"])}


def execute(job, operation, args, progress):
    """Run one operation, then write what goes with its motion: the GLB if asked for, and the file for the player."""
    if operation == "motion_scene" or rlink.staged(args) or operation == "motion_keyframe" and "versions" in args:
        return operate(job, operation, args, progress)      # A scene writes these files once for all of its performers.
    result = operate(job, operation, args, progress)
    if args.get("glb"):
        import motion_glb
        with timed(progress, "exportMs"):
            result["glb"] = motion_glb.deliver(job, args, result, progress)
    if rlink.viewer():
        import motion_view
        with timed(progress, "exportMs"):
            motion_view.publish(job, operation, args, result, progress)
    return result


def operate(job, operation, args, progress):
    if operation == "motion_scene":
        import motion_cast_files
        result = motion_cast_files.perform(job, args, progress)
    elif operation in ("motion_compose", "motion_loop") and rlink.staged(args):
        import motion_cast_files
        result = motion_cast_files.compose(job, operation, args, progress)
    elif operation == "kimodo_review" and rlink.staged(args):
        import motion_cast_picture
        with timed(progress, "previewMs"):
            result = motion_cast_picture.review(job, args, progress)
    elif operation == "kimodo_generate":
        result = generate(job, args, progress)
    elif operation == "kimodo_review" and args.get("viewOnly"):
        import motion_view
        with timed(progress, "exportMs"):
            result = motion_view.only(job, args, progress)
    elif operation == "kimodo_convert" and args["to"] == "glb":
        import motion_glb
        with timed(progress, "exportMs"):
            result = dict(format="glb", glb=motion_glb.convert(job, args, progress))
    elif operation == "kimodo_review":
        with timed(progress, "previewMs"):
            result = review(job, source(args["source"], {".npz", ".json", *FILMS}, 128), args)
    elif operation == "kimodo_score":
        result = score(args, progress)
    elif operation == "motion_analyze":
        from motion_quality import analyze
        with timed(progress, "analysisMs"):
            result = analyze(job, args, progress)
    elif operation == "motion_audition":
        from motion_audition import audition
        with timed(progress, "analysisMs"):
            result = audition(job, args, progress)
    elif operation in ("motion_compose", "motion_loop"):
        from compose import compose
        edit = args
        if operation == "motion_loop":
            source_spec = {k: args[k] for k in ("source", "sourceFps", "startFrame", "endFrame") if k in args}
            edit = dict(args, clips=[source_spec])
            if "blendFrames" in args:
                edit["loopBlendFrames"] = args["blendFrames"]
        result = compose(job, edit, progress)
    elif operation in rlink.ASSETS:
        import motion_asset
        with timed(progress, "analysisMs"):
            result = motion_asset.execute(job, operation, args, progress)
    elif operation == "motion_keyframe":
        from motion_keys import keyframe
        result = keyframe(job, args, progress)
    elif operation == "motion_perform":
        from motion_perform import perform
        with timed(progress, "analysisMs"):
            result = perform(job, args, progress)
    elif operation == "motion_listen":
        from motion_listen import listen
        with timed(progress, "analysisMs"):
            result = listen(job, args, progress)
    elif operation == "motion_fit":
        from motion_fit_solve import fit
        result = fit(job, args, progress)
    elif operation == "motion_follow":
        from motion_film import in_these_words
        from motion_follow import follow
        with timed(progress, "analysisMs"), in_these_words(args["source"]):
            result = follow(job, args, progress)
    elif operation == "motion_editor_import":
        from motion_editor import deliver
        with timed(progress, "editorMs"):
            result = deliver(job, args, progress)
    elif operation == "motion_editor_playback":
        from motion_editor import deliver_playback
        with timed(progress, "editorMs"):
            result = deliver_playback(job, args, progress)
    elif operation == "kimodo_convert":
        path = source(args["source"], {".npz", ".bvh", ".csv"})
        if "from" in args and path.suffix.lower() != EXT[args["from"]]:
            raise ValueError("Input extension does not match source format")
        with timed(progress, "exportMs"), tempfile.TemporaryDirectory(dir=job) as tmp:
            local = Path(tmp) / ("input" + path.suffix.lower())
            shutil.copyfile(path, local)
            if local.suffix == ".npz":
                arrays(local)
            convert(local, job / ("motion" + EXT[args["to"]]), args)
        result = {"format": args["to"]}
    else:
        raise ValueError("Unknown operation")
    return result


def cpu_headroom(gib):
    """Memory for one more job beside the main worker."""
    if not compute.setting("RUYI_MOTION_CPU_PARALLEL", 1, 1):
        return False
    try:
        import psutil
        return psutil.virtual_memory().available >= gib * 1024**3
    except (ImportError, OSError):
        return False


def acquire_worker(locks, progress, req):
    """Acquire the CPU or the host gate first if needed. No holder of worker.lock waits for either.

    An Unreal import beside a model that is loading needs room: with less memory host work stays in the main line.
    """
    from motion_queue import LEVELS, acquire as wait_for_lane
    priority = req.get("priority", "normal")
    if priority not in LEVELS:
        raise ValueError("Unknown Motion queue priority")
    progress.priority = priority
    def acquire(name):
        if name == "cpu.lock" and os.environ.get("RUYI_MOTION_CPU_SLOTS") in ("2", "3", "4"):
            return wait_for_lane(HOME, name, progress.priority, locks, progress, request=req)
        wait_for_lane(HOME, name, progress.priority, locks, progress)
    gate, gib = (("cpu.lock", 4) if rlink.cpu_task(req["name"], req["args"]) else
                 ("host.lock", 12) if rlink.host_task(req["name"], req["args"]) else (None, 0))
    if gate:
        progress.lane = "cpu"  # both gates: receipts know only cpu, worker and serial
        if acquire(gate) or cpu_headroom(gib):
            return
        progress.lane = "serial"
    acquire("worker.lock")


def light_package():
    """Give a job without a model the skeletons and file formats of the package kimodo, not its model loader: that brings transformers along and
    takes longer than most of these jobs."""
    import importlib.util
    import types
    spec = None if "kimodo" in sys.modules else importlib.util.find_spec("kimodo")
    if spec and spec.submodule_search_locations:
        package = types.ModuleType("kimodo", "Skeletons and file formats only.")
        package.__spec__, package.__file__, package.__path__ = spec, spec.origin, list(spec.submodule_search_locations)
        sys.modules["kimodo"] = package


def work(job):
    status = job / "status.json"
    progress = JobProgress(job)
    try:
        try:
            req = read(job / "request.json")
        except (OSError, ValueError):
            # A queued cancellation also works before a usable request exists.
            progress.check_cancel()
            raise
        # Cancellation may arrive between worker creation and queue entry.
        # Even a job that never loads a model must echo its admitted priority.
        if isinstance(req, dict) and req.get("priority") in ("interactive", "background"):
            progress.priority = req["priority"]
        progress.check_cancel()
        args = req["args"]
        if req["name"] == "kimodo_generate" and "promptBatch" in args:
            from motion_prompt_batch import validate
            progress.deadline = progress.start + validate(args) * 1_000_000_000
        with ExitStack() as locks:
            with timed(progress, "workerQueueMs"):
                acquire_worker(locks, progress, req)
            if os.name == "nt" and os.environ.get("RUYI_MOTION_CPU_PLACEMENT") == "auto":
                import motion_cpu_placement
                locks.enter_context(motion_cpu_placement.worker(req, progress))
            progress("loading")
            if req["name"] not in ("kimodo_generate", "kimodo_score") and not rlink.draws(req["name"], args):
                light_package()
            if (req["name"] == "motion_keyframe" and not args.get("draft") and "base" not in args
                    and not req.get("expectedSources") and os.environ.get("RUYI_MOTION_GEOMETRY_CACHE", "1") != "0"):
                import motion_geometry_cache
                locks.enter_context(motion_geometry_cache.job())
            import motion_acceleration
            stats = locks.enter_context(motion_acceleration.checking(req, progress))
            with rlink.capture_inputs(job, args, req.get("expectedSources", {}), source) as hashes:
                owed = motion_credits.gather(HOME, req["name"], args, rlink.snapshots)
                if "creditDigest" in req and req["creditDigest"] != rlink.delivery_digest(owed):
                    raise ValueError("Credits changed while waiting. Check the source and submit again. 署名已变，请核对后重新提交。")
                motion_credits.begin(owed)
                try:
                    result = execute(job, req["name"], args, progress)
                finally:
                    motion_credits.begin([])
            if owed:
                result["credits"] = owed
            progress("finalizing")
            with timed(progress, "validationMs"):
                manifest = rlink.describe(job, req["name"], args, result, hashes)
                if owed:
                    if req["name"] == "motion_asset_inspect":
                        manifest["credits"] = owed
                    else:
                        rlink.credited(job, manifest, owed)
                # Fields of their own: by which rules this was judged, and which request it was. The old fields stay as they were.
                manifest["rules"] = motion_rules.NOW
                if "request" in req:
                    manifest["request"] = req["request"]
            if req["name"] == "motion_follow":
                # Numbers for programs. In the result every model would have to read them.
                manifest["film"] = json.loads((job/"follow.json").read_text("utf8"))["film"]
            files = [item["path"] for item in manifest["artifacts"]]
            progress("publishing")
            preview = any(item["role"] == "preview" for item in manifest["artifacts"])
            manifest["timing"] = progress.snapshot(preview)
            done = dict(id=job.name, state="done", result=result, files=files, rlink=manifest, timing=manifest["timing"])
            if stats:
                done["acceleration"] = stats
            if req["name"] == "kimodo_generate":
                notices = []
                if result.get("quality", {}).get("passed") is False:
                    notices.append("Quality target not reached.")
                if result.get("reviewUnavailable"):
                    notices.append("Requested preview unavailable. Rebuild it separately with kimodo_review.")
                if notices:
                    done.update(state="partial", code="motion.partial",
                                message=" ".join(notices + ["Select a verified motion master explicitly."]))
            save(job / "delivery.json", dict(sha256=rlink.delivery_digest(done)))
            save(status, done)
    except InterruptedError:
        save(status, dict(id=job.name, state="cancelled", timing=progress.snapshot(), **progress.left(), **({"message": progress.kept} if progress.kept else {})))
    except PromptBatchTimeout as exc:
        save(status, dict(id=job.name, state="failed", code="motion.prompt_batch_timeout",
                          error=str(exc), timing=progress.snapshot()))
    except Exception as exc:
        traceback.print_exc()
        report = {"quality": exc.report} if type(exc).__name__ == "QualityRejected" else {}
        # Upstream encoder errors can include their raw text input.
        error = ("Prompt batch failed. Inspect the local job log."
                 if progress.deadline is not None and not report else str(exc)[:800])
        if progress.kept:
            error = f"{error.rstrip('. ') or type(exc).__name__}. {progress.kept}"
        save(status, dict(id=job.name, state="failed", error=error, log=f"jobs/{job.name}/log.txt",
                          timing=progress.snapshot(), **progress.left(), **report))
