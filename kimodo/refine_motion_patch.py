"""Opt-in right-arm boundary study on a trusted, intact output of verify_motion_patch.py.

Only the new review copy may change. Never edit the generated NPZ, the registered scene or a grant.
The optional solver fits four local channels in at most eleven keys, with no model inference.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from verify_editor_showcase import digest
from verify_motion_five import check_engine, require, save, snapshot
from verify_motion_patch import ARM, FPS, NAMES, native_check
from verify_motion_selection import MASTER, SCHEMA, SHA256, direct, parse_manifest, unique

LIMIT_DEGREES, LIMIT_METRES = 6., .035
MAX_BLEND, MAX_STEPS = 12, 80
FIELDS = ("localAngular", "worldAngular", "point", "wrist", "palm")
METRICS = [name+suffix for name in FIELDS for suffix in ("Speed", "VelocityGap")]


def read(path):
    return json.loads(direct(path).read_text("utf8"), object_pairs_hook=unique)


def transpose(x):
    return np.swapaxes(x, -2, -1)


def logarithm(a, b):
    diff = transpose(a) @ b
    return Rotation.from_matrix(diff.reshape(-1, 3, 3)).as_rotvec().reshape(*diff.shape[:-2], 3)


def matrices(q):
    q = np.asarray(q, float)
    require(np.isfinite(q).all() and np.max(np.abs(np.linalg.norm(q, axis=-1)-1)) <= .0001,
            "Invalid native arm rotations")
    return Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(*q.shape[:-1], 3, 3)


def native(scene, frames):
    ids = [scene["names"].index(name) for name in ARM]
    samples = [scene["samples"][i] for i in frames]
    local = matrices([[s["rotations"][j] for j in ids] for s in samples])
    world = matrices([[s["armWorld"][name] for name in ARM] for s in samples])
    points = np.array([[s["points"][j] for j in ids+[-1]] for s in samples])
    require(points.shape == (len(frames), 5, 3) and np.isfinite(points).all(), "Missing wrist or palm evidence")
    return local[None], world[None], points[None]


def measurements(local, world, points):
    """Speed on fade intervals and vector changes with one extra interval on either side."""
    for i, values in enumerate((local, world, points[:, :, :4], points[:, :, 3:4], points[:, :, 4:])):
        velocity = (np.degrees(logarithm(values[:, :-1], values[:, 1:])) if i < 2
                    else np.diff(values, axis=1)) * FPS
        yield np.linalg.norm(velocity[:, 1:-1], axis=-1)
        yield np.linalg.norm(np.diff(velocity, axis=1), axis=-1)


def peaks(pose):
    return np.stack([field.max(axis=(1, 2)) for field in measurements(*pose)], axis=1)


def numbers(values):
    return dict(zip(METRICS, map(float, values), strict=True))


def offsets(baseline, trial):
    angle = np.linalg.norm(np.degrees(logarithm(baseline[0], trial[0])), axis=-1)
    shift = np.linalg.norm(baseline[2]-trial[2], axis=-1)
    return angle, shift


class Fade:
    """Frame 0 is the outer neighbour. Frame 1 is the unchanged endpoint, 2 the desired inner key."""

    def __init__(self, original, edited):
        self.original, self.edited = original, edited
        local, world, points = edited
        self.blend = local.shape[1]-3
        self.limits = peaks(edited)[0]
        self.residual = logarithm(local[0, 2], original[0][0, 2])
        # Recover the native parent bases and offsets, including any unanimated
        # twist bone. Validate them against the independent original motion.
        self.basis = world @ transpose(local)
        self.basis[:, :, 1:] = transpose(world[:, :, :-1]) @ self.basis[:, :, 1:]
        self.links = transpose(world) @ np.diff(points, axis=2)[..., None]
        rebuilt = self.rebuild(original[0])
        require(np.linalg.norm(rebuilt[2]-original[2], axis=-1).max() <= .00002
                and np.linalg.norm(np.degrees(logarithm(rebuilt[1], original[1])), axis=-1).max() <= .001,
                "Unsupported target hierarchy or changing rest pose")

    def rebuild(self, local):
        world = self.basis @ local
        for i in range(1, 4):
            world[:, :, i] = world[:, :, i-1] @ world[:, :, i]
        points = np.repeat(self.edited[2], len(local), axis=0)
        points[:, :, 1:] = points[:, :, :1]+np.cumsum((world @ self.links)[..., 0], axis=2)
        return local, world, points

    def trial(self, weights):
        local = np.repeat(self.edited[0], len(weights), axis=0)
        vector = weights[..., None]*self.residual
        rotation = Rotation.from_rotvec(vector.reshape(-1, 3)).as_matrix().reshape(*vector.shape[:-1], 3, 3)
        local[:, 2:-2] = local[:, 2:-2] @ rotation
        return self.rebuild(local)

    def choose(self, weights):
        """No tradeoffs between the ten original peak limits and the amount of correction."""
        trial = self.trial(weights)
        angles, shift = offsets(self.edited, trial)
        valid = ((peaks(trial) <= self.limits).all(axis=1)
                 & (angles.max(axis=(1, 2)) <= LIMIT_DEGREES)
                 & (shift[:, :, 3:].max(axis=(1, 2)) <= LIMIT_METRES))
        if not valid.any():
            return None
        cost = (angles**2).sum(axis=(1, 2)) + .7*((shift*100)**2).sum(axis=(1, 2))
        return weights[np.argmin(np.where(valid, cost, np.inf))]

    def curves(self):
        # Small, fixed set of smooth residual envelopes. Never extend the requested fade.
        k = np.arange(1, self.blend)
        curves = []
        for length in range(2, self.blend+1):
            t = np.minimum(1., (k-1)/(length-1))
            curves.append(1-t*t*(3-2*t))
            for exponent in (1., 1.3, 1.6, 2., 3.):
                curves.append(k*(1-t)**exponent)
        return self.choose(np.repeat(np.unique(curves, axis=0)[:, :, None], 4, axis=2))

    def solve(self, steps):
        """Optional bounded SLSQP search. Batch all finite differences in one four-bone FK pass."""
        from scipy.optimize import minimize
        n = self.blend-2

        def unpack(xs):
            weights = np.ones((len(xs), n+1, 4))
            weights[:, 1:] = xs.reshape(len(xs), n, 4)
            return weights

        def evaluate(xs):
            trial = self.trial(unpack(xs))
            angles, shifts = offsets(self.edited, trial)
            cost = (angles**2).sum(axis=(1, 2)) + .7*((shifts*100)**2).sum(axis=(1, 2))
            bounds = []
            for i, (field, bound) in enumerate(zip(measurements(*trial), self.limits)):
                # Wrist is already constrained independently, remove only its duplicate.
                if i in (4, 5):
                    field = field[:, :, :3]
                bounds.append((.999-field/max(bound, 1e-9)).reshape(len(xs), -1))
            bounds.append(1.-angles[:, 2:-2].reshape(len(xs), -1)/LIMIT_DEGREES)
            bounds.append(1.-shifts[:, 2:-2, 3:].reshape(len(xs), -1)/LIMIT_METRES)
            return np.column_stack([cost/1000, *bounds])

        cache = {}

        def call(x):
            key = x.tobytes()
            if key not in cache:
                h = 1e-6
                y = evaluate(np.vstack([x, x+np.eye(len(x))*h]))
                cache.clear()
                cache[key] = y[0], ((y[1:]-y[0])/h).T
            return cache[key]

        k = np.arange(2, self.blend)
        guess = np.repeat(k*(1-(k-1)/(self.blend-1))**1.6, 4)
        iterations = 0

        class Feasible(Exception):
            pass

        def check(x):
            nonlocal iterations
            iterations += 1
            solution = self.choose(unpack(x[None]))
            if solution is not None:
                # Feasibility, not an optimum. Still subject to a fresh native readback.
                raise Feasible(solution)

        try:
            minimize(lambda x: call(x)[0][0], guess, jac=lambda x: call(x)[1][0],
                     bounds=[(0., 5.)]*len(guess), method="SLSQP", callback=check,
                     constraints=dict(type="ineq", fun=lambda x: call(x)[0][1:], jac=lambda x: call(x)[1][1:]),
                     options=dict(maxiter=steps, ftol=1e-6))
        except Feasible as found:
            return found.args[0], iterations
        return None, iterations


def indices(edge, blend):
    return edge["anchorFrame"] + edge["direction"]*np.arange(-1, blend+2)


def exceeds(before, after):
    require(before.shape == after.shape == (10,) and np.isfinite(before).all()
            and np.isfinite(after).all(), "Incomplete speed or gap evidence")
    return [name for name, old, new in zip(METRICS, before, after) if new > old]


def plan(trace, spec, direction, steps):
    """Decide one edge independently. A forced interval alone can rule the change out."""
    a, b, blend = spec["startFrame"], spec["endFrame"], spec["blendFrames"]
    anchor = a if direction == 1 else b-1
    inner = anchor + direction
    edge = dict(name="entry" if direction == 1 else "exit", direction=direction, anchorFrame=anchor,
                adjacentFrame=inner, iterations=0)
    if not 3 <= blend <= MAX_BLEND or b-a < 2*blend+2:
        return dict(edge, status="skipped", reason="insufficient_window")
    if not 0 <= anchor-direction < spec["frames"]:
        return dict(edge, status="skipped", reason="missing_context")
    if all(trace["Original"]["channels"][j]["frameHashes"][inner] ==
           trace["Patched"]["channels"][j]["frameHashes"][inner] for j in ARM):
        return dict(edge, status="skipped", reason="already_preserved")
    frames = indices(edge, blend)
    fade = Fade(*(native(trace[key], frames) for key in NAMES))
    forced = np.array([field[0, 0].max() for field in measurements(*fade.original)])
    conflicts = exceeds(fade.limits, forced)
    edge.update(before=numbers(fade.limits), forced=numbers(forced))
    if conflicts:
        return dict(edge, status="rejected", reason="forced_peak", conflicts=conflicts)
    angles, shifts = offsets(fade.edited, fade.original)
    edge.update(forcedCorrectionDegrees=float(angles[0, 2].max()),
                forcedCorrectionWristMetres=float(shifts[0, 2, 3]), forcedCorrectionPalmMetres=float(shifts[0, 2, 4]))
    if angles[0, 2].max() > LIMIT_DEGREES or shifts[0, 2, 3:].max() > LIMIT_METRES:
        return dict(edge, status="rejected", reason="forced_displacement")
    method, weights = "envelope", fade.curves()
    if weights is None and steps:
        method = "bounded_slsqp"
        weights, edge["iterations"] = fade.solve(steps)
    if weights is None:
        return dict(edge, status="rejected", reason="search_budget" if steps else "no_safe_curve")
    require(weights.shape == (blend-1, 4) and np.all(weights[0] == 1.)
            and np.all((weights >= 0.) & (weights <= 5.)), "Invalid arm correction weights")
    return dict(edge, status="proposed", method=method, weights=weights.tolist())


def per_joint(pose):
    fields = list(measurements(*pose))
    return {name: {metric: float(field[0, :, joint].max()) for metric, field in zip(METRICS[:4], fields[:4])}
            for joint, name in enumerate(ARM)}


def compare_edge(trace, edge, blend):
    frames = indices(edge, blend)
    old, edited, adjusted = [native(trace[key], frames) for key in (*NAMES, "Adjusted")]
    before, after = peaks(edited)[0], peaks(adjusted)[0]
    conflicts = exceeds(before, after)
    angle, shift = offsets(edited, adjusted)
    if angle.max() > LIMIT_DEGREES:
        conflicts.append("correctionAngle")
    if shift[:, :, 3:].max() > LIMIT_METRES:
        conflicts.append("correctionDistance")

    def wrist_change(pose):
        return float(np.linalg.norm(np.diff(pose[2]-old[2], axis=1)[0, 1, 3])*FPS)

    if wrist_change(adjusted) > .001:
        conflicts.append("wristVelocityChange")
    return dict(name=edge["name"], before=numbers(before), after=numbers(after), conflicts=conflicts,
                beforePerJoint=per_joint(edited), afterPerJoint=per_joint(adjusted),
                correctionDegrees=float(angle.max()), correctionWristMetres=float(shift[:, :, 3].max()),
                correctionPalmMetres=float(shift[:, :, 4].max()),
                wristVelocityChangeBefore=wrist_change(edited), wristVelocityChangeAfter=wrist_change(adjusted))


def compare_keys(trace, spec, selected):
    """Check every authored key, including time and transition, independently of runtime poses."""
    keep = {edge["adjacentFrame"] for edge in selected}
    allowed = {int(i) for edge in selected for i in indices(edge, spec["blendFrames"])[2:-2]}
    original, edited, adjusted = [trace[k]["channels"] for k in (*NAMES, "Adjusted")]
    changed = {}
    require(original.keys() == edited.keys() == adjusted.keys(), "Unexpected adjusted tracks")
    for name, channel in adjusted.items():
        a, b, c = [record[name]["frameHashes"] for record in (original, edited, adjusted)]
        require(channel["interpolation"] == edited[name]["interpolation"]
                and len(a) == len(b) == len(c) == spec["frames"] and all(SHA256.fullmatch(h) for h in a+b+c),
                "Invalid key hashes or interpolation")
        require(all(a[i] == c[i] for i in keep), "Did not exactly restore the adjacent key")
        frames = [i for i, (old, new) in enumerate(zip(b, c)) if old != new]
        if frames:
            require(name in ARM and set(frames) <= allowed, "Changed a protected authored key")
            changed[name] = frames
    require(changed, "Missing arm correction")
    return changed


def compare(trace, spec, selected):
    baseline = native_check(trace, spec)
    actual = native_check(dict(engine=trace["engine"], Original=trace["Original"], Patched=trace["Adjusted"]), spec)
    changes = compare_keys(trace, spec, selected)
    checks = [compare_edge(trace, edge, spec["blendFrames"]) for edge in selected]
    protected = sorted(set(range(spec["frames"])).difference(*changes.values()))
    previous, current = [native(trace[name], protected) for name in ("Patched", "Adjusted")]
    angle, shift = offsets(previous, current)
    world = np.degrees(np.linalg.norm(logarithm(previous[1], current[1]), axis=-1))
    require(max(angle.max(), world.max()) < .0001 and shift.max() < .000001, "Protected runtime arm motion changed")
    return dict(version=trace["engine"], framesChecked=actual["framesChecked"], changedKeys=changes,
                changedKeyCount=sum(map(len, changes.values())), remainingKeysEqual=True, adjacentKeysRestored=True,
                protectedFrames=len(protected), protectedRotationDegrees=float(max(angle.max(), world.max())),
                protectedPositionMetres=float(shift.max()),
                beforePeakLocalRotation=baseline["peakLocalRotation"], afterPeakLocalRotation=actual["peakLocalRotation"],
                after8Seconds=actual["after8Seconds"], edges=checks)


def inputs(root):
    """This is a development review tool for trusted local verification outputs only."""
    manifest, report = root / "selection.json", root / "receipt.json"
    godot, inbox = root / "Godot", root / "stage" / "studio" / "inbox"
    files = [manifest, report, godot / "Walker.tscn", *(godot / (k+".tscn") for k in NAMES),
             *(inbox / (k+".npz") for k in NAMES)]
    frozen = snapshot([direct(p) for p in files])
    receipt = read(report)
    spec, selection = receipt["replaceRange"], receipt["selection"]
    a, b, n, blend = [spec[k] for k in ("startFrame", "endFrame", "frames", "blendFrames")]
    require(receipt["schema"] == "ruyi.motion.arm-review.v1" and receipt["fps"] == FPS
            and receipt["originalVerifiedWithoutRewrite"] is True and spec["bodyPart"] == "right-arm"
            and all(type(v) is int for v in (a, b, n, blend)) and 0 <= a < b <= n <= 3600
            and 2 <= blend <= (b-a)//2 and type(spec["strength"]) in (int, float) and 0 < spec["strength"] <= 1
            and selection["schema"] == SCHEMA and selection["manifestSha256"] == frozen[manifest][0],
            "Invalid right-arm review or changed manifest")
    entries = parse_manifest(manifest.read_bytes(), NAMES)
    stages = receipt["stages"]
    require(stages["Original"]["profile"] == stages["Patched"]["profile"]
            and entries[0]["sha256"] != entries[1]["sha256"], "Expected two distinct clips on one character")
    hashes = {"Walker": receipt["characterSha256"]}
    for name, entry, action in zip(NAMES, entries, selection["actions"], strict=True):
        number = MASTER.fullmatch(entry["path"])[2]
        require(action["name"] == name and action["operation"] == "kimodo_generate"
                and number and type(action["candidate"]) is int and action["candidate"] == int(number)
                and action["fidelity"] == "generated" and action["fps"] == FPS
                and action["frames"] == stages[name]["framesChecked"] == n
                and frozen[inbox / (name+".npz")][0] == entry["sha256"] == action["sha256"],
                "Missing or changed original or patched master")
        hashes[name] = stages[name]["nativeSha256"]
    require(all(frozen[godot / (name+".tscn")][0] == value for name, value in hashes.items()),
            "The reviewed native character or animation changed")
    return spec, hashes, frozen


def stage(game, project, hashes):
    game.mkdir(exist_ok=True)
    (game / "project.godot").write_text('config_version=5\n[application]\nconfig/name="Ruyi Arm Refinement"\n', "utf8")
    for name, expected in hashes.items():
        target = game / (name+".tscn")
        shutil.copyfile(direct(project / target.name), target)
        require(digest(target) == expected, "Native scene changed while copying")
        source = target.read_text("utf8").lower()
        if name == "Walker":
            source = source.replace('skeleton = nodepath("../../characterrig")', '')
        links = [line for line in source.splitlines() if "[ext_resource" in line]
        require("script" not in source and "user://" not in source
                and ".." not in source.replace('nodepath("../character")', '')
                and len(links) == source.count("res://") == int(name != "Walker")
                and all('type="packedscene"' in line and 'path="res://walker.tscn"' in line for line in links),
                "Unexpected scripts or resources in a review scene")


def playback(editor, root, project, spec, hashes):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        game = Path(tmp)
        stage(game, project, hashes)
        save(game / "patch.json", dict(spec, sha256=hashes, details=True))
        check_engine(editor, game, ["--script", BASE / "test_motion_patch.gd"], "Native patch trace")
        return read(game / "trace.json")


def verify_attempt(editors, root, project, spec, hashes, selected):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        game = Path(tmp)
        stage(game, project, hashes)
        save(game / "weights.json", dict(sha256=hashes, edges=selected))
        check_engine(editors[0], game, ["--script", BASE / "test_motion_patch_refine.gd"],
                     "Saved separate arm review")
        candidate = direct(game / "Adjusted.tscn")
        expected = dict(hashes, Adjusted=digest(candidate))
        results = [compare(playback(editor, root, game, spec, expected), spec, selected) for editor in editors]
        failed = {edge["name"] for result in results for edge in result["edges"] if edge["conflicts"]}
        if not failed:
            target = project / "Adjusted.tscn"
            shutil.copyfile(candidate, target)
            require(digest(target) == expected["Adjusted"], "Verified candidate changed")
        return results, failed


def exercise(review, output, editors, steps=0, *, integrated=False):
    require(type(steps) is int and 0 <= steps <= MAX_STEPS, "Use a solver budget of 0 to 80 iterations per edge")
    require(editors, "At least one Godot executable is required")
    editors = [direct(editor) for editor in editors]
    review = direct(review, directory=True)
    root = output.absolute()
    require(not root.exists() and root.resolve() == root and not root.anchor.startswith(("//", "\\\\"))
            and ".." not in root.parts and not any(":" in p for p in root.parts[1:]) and not root.is_relative_to(BASE)
            and (root == review / "ArmRefinement" if integrated else not root.is_relative_to(review)),
            "Use a fresh local review directory outside the source review and engine")
    spec, hashes, frozen = inputs(review)
    root.mkdir(parents=True)
    report = dict(schema="ruyi.motion.arm-refinement.v1", fps=FPS, replaceRange=spec, sha256=hashes,
                  reviewSha256=frozen[review / "receipt.json"][0], fallback="Patched.tscn", solverStepsPerEdge=steps,
                  maxCorrectionDegrees=LIMIT_DEGREES, maxCorrectionMetres=LIMIT_METRES, attempts=[])
    try:
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            project = Path(tmp) / "review"
            stage(project, review / "Godot", hashes)
            baseline = playback(editors[0], root, project, spec, hashes)
            native_check(baseline, spec)
            edges = report["edges"] = [plan(baseline, spec, direction, steps) for direction in (1, -1)]
            selected = [edge for edge in edges if edge["status"] == "proposed"]
            if not selected:
                report["baselineVersions"] = [baseline["engine"], *[
                    native_check(playback(editor, root, project, spec, hashes), spec)["version"]
                    for editor in editors[1:]]]
            while selected:
                results, failed = verify_attempt(editors, root, project, spec, hashes, selected)
                report["attempts"].append(results)
                for edge in selected:
                    if edge["name"] in failed:
                        edge.update(status="rejected", reason="native_limit")
                if not failed:
                    for edge in selected:
                        edge.update(status="applied")
                    report["sha256"] = dict(hashes, Adjusted=digest(project / "Adjusted.tscn"))
                    break
                # The two windows and their neighbouring intervals are disjoint.
                # Re-save and check the surviving edge by itself before publication.
                selected = [edge for edge in selected if edge["status"] == "proposed"]
            applied = sum(edge["status"] == "applied" for edge in edges)
            report["status"] = ("unchanged", "partial", "applied")[applied]
            require(snapshot([direct(p) for p in frozen]) == frozen, "The source review changed during verification")
            project.rename(root / "Godot")
    except (ValueError, OSError, LookupError, TypeError, ArithmeticError, RuntimeError, subprocess.SubprocessError) as error:
        for edge in report.get("edges", []):
            if edge["status"] in ("applied", "proposed"):
                edge.update(status="rejected", reason="native_readback_failed")
        report.update(status="failed", reason="native_readback_failed", errorType=type(error).__name__, sha256=hashes)
        save(root / "receipt.json", report)
        raise
    save(root / "receipt.json", report)
    for edge in edges:
        print(edge["name"], edge["status"], edge.get("reason", edge.get("method")), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, required=True, help="Trusted local output of verify_motion_patch.py")
    parser.add_argument("--output", type=Path, required=True, help="New independent directory")
    parser.add_argument("--editor", type=Path, action="append", required=True, help="Godot 4. Repeat for other builds")
    parser.add_argument("--solver-steps", type=int, default=0, help="Optional SLSQP iterations per edge, 0 to 80")
    args = parser.parse_args()
    exercise(args.review, args.output, args.editor, args.solver_steps)


if __name__ == "__main__":
    main()
