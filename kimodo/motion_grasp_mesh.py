"""Sample the receiving hand's triangle surface against visible boxes on an opt-in trial.

Each triangle uses vertices belonging to this hand. The wrist seam, other shapes,
pair-wise friction and events between samples are outside this check.
"""

from functools import lru_cache

import numpy as np

import motion_grasp as grasp
import motion_palm_transfer as transfer
import motion_skin as skin
import motion_triangle_box as triangle

RATE = 4
ROUND_OFF = 0.0001
PINCH = 0.002


@lru_cache(maxsize=2)
def _faces(hand):
    data = skin.body()
    belongs = data["part"] == skin.PARTS.index(hand)
    index = np.full(len(belongs), -1, np.intp)
    index[belongs] = np.arange(belongs.sum())
    faces = index[data["faces"]]
    selected = np.ascontiguousarray(faces[(faces >= 0).all(axis=1)])
    if not len(selected):
        raise ValueError(f"No {hand} triangles are available.")
    selected.flags.writeable = False
    return selected


def _local(box, way, points, low, high):
    """Reject separated world bounds before materializing a body in each box frame."""
    if way is None:
        rotation, centre = box.turned, box.middle
    else:
        spin, shift = way
        rotation, centre = spin @ box.turned, spin @ box.middle + shift
    extent = np.abs(rotation) @ box.half
    near = np.flatnonzero(((low < centre + extent) & (high > centre - extent)).all(axis=1))
    if not len(near):
        return near, None
    if way is None:
        return near, (points[near] - centre) @ rotation
    return near, (points[near] - centre[near, None]) @ rotation[near]


def _scan(stage, hand, prop, held_limit):
    parts = [p for p in stage.placed.solids[: len(stage.obstacles)] if not p.ghost]
    boxes = [p for p in parts if p.shape == "box"]
    if not any(p.carrier == prop for p in boxes):
        raise ValueError(f"No visible box for {prop}. Check the binding.")
    for box in boxes:
        if box.carrier and box.carrier not in stage.moving:
            raise ValueError(f"Missing motion for box {box.name}.")
    faces = _faces(hand)
    ticks = np.arange((stage.n - 1) * RATE + 1) / RATE
    result = dict(
        samples=len(ticks),
        passed=True,
        handTriangles=len(faces),
        boxes=len(boxes),
        otherShapes=len(parts) - len(boxes),
        peakHeldMetres=0.0,
        peakOtherMetres=0.0,
    )
    first = None
    for i in range(0, len(ticks), 48):
        group = ticks[i : i + 48]
        scene = transfer._samples(stage, group)
        points = grasp._points(scene, hand, slice(None))
        if not np.isfinite(points).all():
            raise ValueError(f"Invalid hand surface near frame {group[0]:g}.")
        low, high = points.min(axis=1), points.max(axis=1)
        for box in boxes:
            way = scene.placed.way(box, len(group))
            indices, local = _local(box, way, points, low, high)
            if local is None:
                continue
            depth = triangle.depth(local, faces, box.half)
            carried = box.carrier == prop
            key = "peakHeldMetres" if carried else "peakOtherMetres"
            result[key] = max(result[key], float(depth.max()))
            limit = held_limit if carried else max(ROUND_OFF, box.soft)
            bad = np.flatnonzero(depth > limit)
            if not len(bad):
                continue
            j = int(bad[0])
            frame = float(group[indices[j]])
            if first is None or frame < first["sampleFrame"]:
                _, witness = triangle.depth(local[j : j + 1], faces, box.half, witness=True)
                first = dict(
                    passed=False,
                    sampleFrame=frame,
                    solid=box.name,
                    triangle=int(witness[0]),
                    depthMetres=round(float(depth[j]), 9),
                    limitMetres=limit,
                )
    for key in ("peakHeldMetres", "peakOtherMetres"):
        result[key] = round(result[key], 9)
    if first is not None:
        result.update(first)
    return result


def review(result, stage, hand, prop, *, pinch=False):
    """Keep a failed trial inspectable. No edits are published after a failed check."""
    limit = PINCH if pinch else ROUND_OFF
    report = dict(hand=hand, object=prop, samplesPerFrame=RATE, heldLimitMetres=limit, passed=False)
    result["handMesh"] = report
    for name in ("solved", "exported"):
        data = stage if name == "solved" else transfer.exported(stage)
        checked = _scan(data, hand, prop, limit)
        report[name] = checked
        if not checked["passed"]:
            report.update(track=name, **{k: checked[k] for k in ("sampleFrame", "solid", "depthMetres", "limitMetres", "triangle")})
            return (
                f"At frame {checked['sampleFrame']:g} the {name} {hand} mesh cuts {checked['solid']} by "
                f"{1000.0 * checked['depthMetres']:.3f} mm. Check the approach and finger keys on either side."
            )
    report["passed"] = True
    return None
