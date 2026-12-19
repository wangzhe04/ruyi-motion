"""Read-only source, planned target and native Godot motion comparisons.

Only small aggregate measurements leave the worker. Support labels are estimates
from the source motion. A rest-height residual is not mesh-to-floor penetration.
"""
import numpy as np
from scipy.spatial.transform import Rotation

import motion_editor_rig as character
from motion_quality import support_runs


CONTACT_ROLES = ("leftfoot", "lefttoes", "rightfoot", "righttoes")
CONTACT_LABELS = ("left-foot", "left-toes", "right-foot", "right-toes")


def _positions(ids, parents, origins, rotations, scales):
    """Follow only the requested chains, including arbitrary static helper bones."""
    tracks = []
    for joint in ids:
        point = origins[joint]
        parent = parents[joint]
        while parent >= 0:
            point = origins[parent] + ((rotations[parent] @ point[..., None])[..., 0] * scales[parent])
            parent = parents[parent]
        tracks.append(point)
    return np.stack(tracks, axis=1)


class Comparison:
    def __init__(self, data, sk, rig, animation):
        src = character.indices(sk["names"], sk["parents"], character.autodetect(sk["names"]))
        dst = character.indices(rig["names"], rig["parents"], rig["mapping"])
        self.roles = ["hips", "lefthand", "righthand", "leftfoot", "rightfoot"]
        self.roles.extend(role for role in ("lefttoes", "righttoes") if role in src and role in dst)
        self.bones = [dst[role] for role in self.roles]
        source_rest = np.asarray(sk["rest"], dtype=float)
        rest, _, _, local = character.rest_pose(rig)
        source_axes, source_length = character.frame(source_rest, src)
        axes, length = character.frame(rest, dst, rig.get("up", (0., 1., 0.)))
        self.units = rig.get("metresPerUnit", 1.)
        self.up = axes[:, 1]
        self.travel = rig["rootMotion"] == "travel"
        self.rest = rest[self.bones] * self.units
        self.frames = len(data["root_positions"])
        # Derive the source positions again. Never use an unverified posed_joints cache.
        source_origins = [source_rest[j]-source_rest[p] if p >= 0 else np.asarray(data["root_positions"], float)
                          for j, p in enumerate(sk["parents"])]
        source = _positions([src[role] for role in self.roles], sk["parents"], source_origins,
                            np.swapaxes(data["local_rot_mats"], 0, 1), np.ones(len(sk["names"])))
        self.source = source @ source_axes @ axes.T * (length/source_length*self.units)
        origins = list(np.asarray(rig["positions"], float))
        origins[dst["hips"]] = np.asarray(animation["origin"], float)
        rotations = list(local)
        for item in animation["tracks"]:
            rotations[item["index"]] = Rotation.from_quat(item["rotations"]).as_matrix()
        self.expected = _positions(self.bones, rig["parents"], origins, rotations, rig["scales"]) * self.units
        self.mask = np.zeros((self.frames, 4), bool)
        if data.get("foot_contacts") is not None:
            labels = np.asarray(data["foot_contacts"])
            if labels.shape not in ((self.frames, 4), (self.frames, 6)) or not np.isfinite(labels).all():
                raise ValueError("Invalid source contact tracks")
            self.mask[:] = (labels[:, [0, 1, 3, 4]] if labels.shape[1] == 6 else labels) > .5
            for i, role in enumerate(CONTACT_ROLES):
                if role not in self.roles:
                    self.mask[:, i] = False
        if (not np.isfinite(self.source).all() or not np.isfinite(self.expected).all()
                or not np.isfinite(self.units) or self.units <= 0):
            raise ValueError("Invalid comparison coordinates")

    def report(self, points):
        raw = np.asarray(points)
        if raw.shape != (self.frames, len(self.roles), 3) or raw.dtype.kind not in "iuf":
            raise ValueError("Missing native position evidence")
        target = raw.astype(float) * self.units
        errors = np.linalg.norm(target-self.expected, axis=2)
        if not np.isfinite(errors).all() or errors.max() > .002:
            raise ValueError("Native motion differs from planned retargeting")
        report = dict(schema="ruyi.motion.rig-comparison.v1", framesChecked=self.frames,
                      nativePositionMaxMetres=float(errors.max()), nativePeakFrame=int(errors.max(axis=1).argmax()))
        # Separating root motion prevents intended in-place playback and origin
        # differences from being treated as body proportion errors.
        offsets = (target-target[:, :1])-(self.source-self.source[:, :1])
        for joint, pair in (("wrist", (1, 2)), ("ankle", (3, 4))):
            distance = np.linalg.norm(offsets[:, pair], axis=2)
            frame, side = np.unravel_index(distance.argmax(), distance.shape)
            report[joint+"OffsetP95Metres"] = float(np.percentile(distance, 95))
            report[joint+"OffsetMaxMetres"] = float(distance.max())
            report[joint+"PeakFrame"] = int(frame)
            report[joint+"PeakSide"] = ("left", "right")[side]
        report.update(self._support(target))
        return report

    def hand_errors(self, points):
        """The palms by the wrists that Godot played, against their places."""
        from unreal_import import hand_report, inside, missed
        arms, plan = self.hands

        def play(frame, role):
            at, rotation = plan[frame][role]
            return (tuple(points[frame][self.roles.index(role)]) if role in ("lefthand", "righthand") else at), rotation
        # Godot gives back the wrists only. How deep the skin is comes from the planned pose, which they have to match.
        deep = inside(arms, lambda frame, role: plan[frame][role]) if any("clear" in arm.get("body", ()) for arm in arms) else None
        return hand_report(missed(arms, play), self.units, dict(lefthand="left-hand", righthand="right-hand"), deep)

    def _support(self, target):
        active = self.mask.any(axis=1)
        runs = list(support_runs(self.mask))
        result = dict(supportFrames=int(active.sum()), supportRuns=len(runs),
                      supportHeightP95Metres=None, supportHeightMaxMetres=None, supportPeakFrame=None,
                      supportPeakJoint=None, scaledSourceDriftMetres=None, targetDriftMetres=None,
                      driftPeakFrame=None, driftPeakJoint=None, driftWindow=None)
        if not active.any():
            return result
        # Evaluate the exact landmark requested by each contact channel. A
        # missing toe never turns into an ankle sample or a zero-drift claim.
        ids = [self.roles.index(role) if role in self.roles else 0 for role in CONTACT_ROLES]
        height = np.abs((target[:, ids]-self.rest[ids]) @ self.up)
        worst = np.where(self.mask, height, -1.)
        frame, channel = np.unravel_index(worst.argmax(), worst.shape)
        result.update(supportHeightP95Metres=float(np.percentile(height[self.mask], 95)),
                      supportHeightMaxMetres=float(worst.max()), supportPeakFrame=int(frame),
                      supportPeakJoint=CONTACT_LABELS[channel])
        if not self.travel or not runs:
            return result
        source_peak, target_peak = 0., -1.
        for channel, start, end in runs:
            def drift(points):
                delta = points[start:end, ids[channel]]-points[start, ids[channel]]
                return np.linalg.norm(delta-(delta @ self.up)[:, None]*self.up, axis=1)

            source_peak = max(source_peak, float(drift(self.source).max()))
            moved = drift(target)
            if moved.max() > target_peak:
                target_peak = float(moved.max())
                result.update(driftPeakJoint=CONTACT_LABELS[channel], driftPeakFrame=start+int(moved.argmax()),
                              driftWindow=[start, end])
        result.update(scaledSourceDriftMetres=source_peak, targetDriftMetres=target_peak)
        return result
