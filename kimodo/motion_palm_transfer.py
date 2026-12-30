"""Measure a proposed shelf pickup on the solved skin and actual rigid transforms.

A geometric centre lies in the XZ hull of the contacting palm and the part of
the shelf still under the box. This is not a force, friction or stability test.
"""

from copy import copy

import numpy as np
from scipy.spatial.transform import Rotation

from motion_around import Stage
import motion_grasp as grasp
import motion_grasp_contact as contact
import motion_keys_solve as solver
import motion_load_clearance as clearance
import motion_support_area as area
from motion_support_path import section
from motion_solids import Placed


def exported(stage):
    """Predict the object tracks read back from object_report, including quaternion normalization."""
    new = copy(stage)
    new.moving = {
        name: (Rotation.from_quat(Rotation.from_matrix(r).as_quat().round(8)).as_matrix(), p.round(6))
        for name, (r, p) in stage.moving.items()
    }
    new.placed = Placed(new.obstacles + new._bars(), new.moving, new.homes)
    return new


def _samples(stage, ticks):
    """Interpolate the local joints, then use FK. A held prop has its own world track."""
    a = ticks.astype(int)
    b = np.minimum(a + 1, stage.n - 1)
    w = ticks - a

    def turns(values):
        result = values[a].copy()
        mixed = w != 0
        rel = result[mixed].swapaxes(-1, -2) @ values[b[mixed]]
        if len(rel):
            vector = Rotation.from_matrix(rel.reshape(-1, 3, 3)).as_rotvec().reshape(*rel.shape[:-2], 3)
            vector *= w[mixed].reshape((-1,) + (1,) * (vector.ndim - 1))
            result[mixed] = result[mixed] @ Rotation.from_rotvec(vector.reshape(-1, 3)).as_matrix().reshape(rel.shape)
        return result

    def points(values):
        return values[a] + (values[b] - values[a]) * w[:, None]

    local = turns(stage.local)
    world, xyz = solver.forward(local, points(stage.root) / stage.size, stage.sk, solver.offsets_of(stage.sk))
    moving = {name: (turns(rotation), points(translation)) for name, (rotation, translation) in stage.moving.items()}
    return Stage(
        dict(local_rot_mats=local, global_rot_mats=world, posed_joints=xyz),
        stage.sk,
        size=stage.size,
        obstacles=stage.obstacles,
        moving=moving,
        homes=stage.homes,
        ground=stage.ground,
    )


def _batch(s, plan, ticks):
    solid, shelf = (next(p for p in s.placed.solids if not p.ghost and p.name == plan[k]) for k in ("solid", "shelf"))
    hand = "left-hand" if plan["hand"] == "leftHand" else "right-hand"
    arm = hand.replace("hand", "arm")
    item, top = section(s, solid), section(s, shelf)
    if solid.carrier != plan["load"] or shelf.carrier or solid.shape != "box" or shelf.shape != "box":
        raise ValueError("Use a rigid box and a fixed level shelf.")
    # Reuse precisely the palm vertices that count for a 5 mm palmBelow check.
    projection = contact.Projection([solid], solid.name, 0, s.n, capture=True)
    series = grasp._series(
        s, plan["load"], hand, 0, s.n, [solid], collect=True, on=solid.name, projections={(solid.name, grasp.BAND): projection}
    )
    if series is None or series["contact"] is None:
        raise ValueError("Cannot measure the solved hand patch.")
    margin = projection.margin.copy()
    # Once bound, the palm alone must cover the centre. Prior to that, count
    # only the part of the shelf in contact with the bottom, never its outline.
    for f, value in area._read([item, top], 0, int(np.searchsorted(ticks, plan["holdFrame"])), 1.0e-5):
        pieces = value["patches"]
        if f in projection.points:
            pieces = [*pieces, projection.points[f]]
        margin[f] = contact._margin(np.vstack(pieces))
    spin, shift = s.placed.way(solid, s.n)
    body = clearance.Body(solid, {plan["load"]: (spin, shift)})
    depth = clearance.penetration(body, clearance.Body(shelf, {}), np.arange(s.n))
    # Check the touching hand against the shelf and the forearm against both parts.
    points = grasp._points(s, arm, slice(None))
    limb = np.minimum(shelf.distance(points).min(1), solid.distance((points - shift[:, None]) @ spin).min(1))
    limb = np.minimum(limb, shelf.distance(grasp._points(s, hand, slice(None))).min(1))
    return series["gap"], margin, depth, limb


def measure(stage, plan):
    """Return the first unsafe sample and the test coverage. Only describe measured conditions."""
    step = 4
    ticks = np.arange((stage.n - 1) * step + 1) / step
    chunks = [ticks[f : f + 48] for f in range(0, len(ticks), 48)]
    data = [_batch(_samples(stage, times), plan, times) for times in chunks]
    gap, margin, depth, limb = map(np.concatenate, zip(*data))
    reach = ticks >= plan["contactFrom"]
    inside = np.isfinite(margin) & (margin >= -1.0e-7)
    near = np.isfinite(gap) & (abs(gap) <= grasp.BAND + 1.0e-7)
    report = dict(
        samples=len(ticks),
        samplesPerFrame=step,
        insideSamples=int(inside.sum()),
        contactFrom=plan["contactFrom"],
        nearSamples=int((near & reach).sum()),
        contactSamples=int(reach.sum()),
        scope="Geometric box centre on shelf and palm, then palm alone. No force test.",
    )
    for key, values in (
        ("minimumMarginMetres", margin),
        ("minimumHandGapMetres", gap),
        ("minimumClearanceMetres", limb),
        ("minimumShelfGapMetres", -depth),
    ):
        if np.isfinite(values).all():
            report[key] = round(float(values.min()), 7)
    failures = (
        (depth > 0.0001, "The box cuts into the shelf."),
        (limb < -0.0001, "The arm or hand cuts into the box or shelf."),
        (gap < -0.0001, "The receiving hand cuts into the box."),
        (~inside, "The centre leaves the measured support area."),
        (reach & ~near, "The hand loses the 5 mm contact band."),
        (~np.isfinite(depth + limb + gap), "Missing distances on the transfer."),
    )
    hits = [(int(np.argmax(mask)), text) for mask, text in failures if mask.any()]
    if hits:
        first, issue = min(hits, key=lambda x: x[0])
        return dict(report, passed=False, sampleFrame=float(ticks[first]), why=issue)
    return dict(report, passed=True)
