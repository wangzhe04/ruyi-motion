"""Evidence for an authored palm-up carry. A hand pose does not guarantee a bearing patch.

Automatic observations live under grasp, never under the author's task goals.
The short construction shown for a missing patch holds the object fixed and
changes no motion. A real correction must recheck contacts and the whole scene.
"""
import numpy as np

import motion_rules


def requests(stage, window=None, declared=()):
    """Check only explicitly selected palmPose intervals that intersect this report."""
    if motion_rules.rule() < 48:
        return []
    lo, hi = window or (0, stage.n)
    result = []
    for obj in stage.objects:
        if obj.get("foreign"):
            continue
        for hold in obj.get("held", ()):
            if "palmPose" not in hold or hold["joint"] not in ("left-hand", "right-hand"):
                continue
            a, b = max(lo, hold["startFrame"]), min(hi, hold["endFrame"], stage.n)
            if any(g.get("evidence") == "palmBelow" and g.get("object") == obj["name"]
                   and g.get("joint") == hold["joint"] and g.get("startFrame") == a and g.get("endFrame") == b
                   and g.get("toleranceMetres", .005) <= .005 for g in declared):
                continue
            if a < b:
                result.append(dict(object=obj["name"], joint=hold["joint"], startFrame=a, endFrame=b,
                                   evidence="palmBelow"))
    return result


def _section(stage, hand, box, frame, band):
    """Third closest upward palm vertex facing the underside of one box.

    Measure distance perpendicular to the bottom plane only inside the finite face.
    The actual patch test additionally checks the closest exposed surface. No claim
    about a contact is made here. Keep the palm and the whole-hand probes distinct.
    """
    import motion_grasp as grasp
    import motion_grasp_contact as patch
    import motion_skin
    spin, shift = stage.placed.way(box, stage.n)
    turn = spin[frame] @ box.turned
    i = int(np.argmax(np.abs(turn[1])))
    down = -np.sign(turn[1, i])*turn[:, i]
    # Near a tie between faces there is no unique load-bearing bottom.
    if -down[1] < .8:
        return None
    centre = spin[frame] @ box.middle+shift[frame]
    sample = slice(frame, frame+1)
    points = grasp._points(stage, hand, sample)[0]
    normals = patch._unit(motion_skin._every(hand).normals_at(stage.turned[sample])[0])
    region = patch._regions(hand) == 0
    up = region & (normals[:, 1] > .5) & (normals @ down < -.3)
    in_face = np.abs((points-centre) @ turn) <= box.half+1.e-9
    in_face[:, i] = True
    ids = np.flatnonzero(up & in_face.all(1))
    gap = (points-centre) @ down-box.half[i]
    record = dict(frame=frame, solid=box.name, upwardPoints=int(up.sum()), underFacePoints=len(ids),
                  bottomNormal=down.round(6).tolist(), bandMetres=band)
    if len(ids) < 3:
        fix = ("Rotate the palm to face the underside before lifting." if up.sum() < 3 else
               "Move the open palm beneath the finite bottom face. Check the shelf edge on approach.")
        return dict(record, fix=fix)
    # A rigid normal translation is an explanatory counterexample, not an IK edit.
    at = ids[np.argsort(np.abs(gap[ids]), kind="stable")[2]]
    d = float(gap[at])
    record.update(thirdGapMetres=round(d, 7), point=points[at].round(7).tolist(),
                  onBottom=(points[at]-d*down).round(7).tolist())
    if d > band+1.e-7:
        lift = d-band
        local = (points-down*lift-shift[frame]) @ spin[frame]
        distances = box.distance(local)
        least = int(distances.argmin())
        owner = motion_skin.body()["names"][motion_skin.owners(hand)[least]]
        record.update(liftOnlyMetres=round(lift, 7), predictedGapMetres=round(float(distances[least]), 7),
                      limitingJoint=owner)
        if distances[least] < -band:
            record["fix"] = (f"Translating the hand alone would push {owner} into the box. "
                             "Adjust finger shape and wrist pitch or roll, then recheck the approach.")
        else:
            record["fix"] = "Close the palm gap at pickup. Check finger clearance and remeasure the entire hold."
    elif d < -band:
        record["fix"] = "The palm enters the box. Back off along its bottom normal and recheck the wrist and fingers."
    else:
        record["fix"] = "Check the nearest exposed faces, whole-hand depth and wrist angle at this frame."
    return record


def explain(study, row):
    """Return one finite-face measurement only where the observed patch failed."""
    if motion_rules.rule() < 48 or row.get("passed") is not False or "missingFrame" not in row:
        return None
    obj, hand = row["object"], row["joint"]
    series = study.measure(obj, hand)
    if not series or len(series["parts"]) != 1:
        return None
    solid, = series["parts"]
    if solid.shape != "box" or row.get("onSolid", solid.name) != solid.name:
        return None
    return _section(study.stage, hand, solid, row["missingFrame"], row["evidenceBandMetres"])
