"""Local editing suggestions for measured hand and arm collisions. No pose or contact is changed.

Use the same delivered targets, skin hits and reach limits as the rest of the report.
An empty doorway is not a panel. Neither a change of side nor a straight line through a
bounding volume is enough to recommend an edit without a corresponding clearance hit.
"""
import motion_rules

LIMIT = 8


def covers(span, frame):
    return span["startFrame"] <= frame < span["endFrame"]


def finger_key(note, frame, hand, poses, targets, lock, hits):
    """Point to an earlier finger shape only if the same grip was reached without a reported hand collision there."""
    keys = [f for f, p in poses.items() if "fingers" in p.get(hand, {}) and note["startFrame"] <= f < note["endFrame"]]
    if not keys:
        return
    at = min(keys, key=lambda f: (abs(f-frame), f))
    note["keyFrame"] = at
    grip = poses[at][hand]
    # A clear open hand at pickup may lose the grip later. Only compare two poses attached to
    # the same obstacle, not a held object's hand passing another surface.
    if (not lock or not note.get("object") or lock.get("object") != note["object"] or not covers(lock, at)
            or not targets.get(at) or "position" not in grip):
        return
    for f in sorted(poses, reverse=True):
        if f >= note["startFrame"] or not covers(lock, f) or not targets.get(f):
            continue
        previous = poses[f].get(hand, {})
        if "fingers" not in previous or previous["fingers"] == "open" or previous["fingers"] == grip["fingers"]:
            continue
        if any(previous.get(k) != grip.get(k) for k in ("space", "position", "palm", "thumb", "swivelDegrees", "wristDegrees", "wristSideDegrees")):
            continue
        if any(h["part"] == note["part"] and covers(h, f) for h in hits):
            continue
        note["tryFingersFrom"] = f
        return


def advise(args, keys, hit, poses):
    frame, part, obstacle = hit["peakFrame"], hit["part"], hit["obstacle"]
    joint = part.replace("-arm", "-hand")
    hand = joint.split("-")[0]+"Hand"
    note = {field: hit[field] for field in ("part", "obstacle", "startFrame", "endFrame", "peakFrame")}
    solid = next((s for s in args.get("obstacles", ()) if s["name"] == obstacle), {})
    if solid.get("object"):
        note["object"] = solid["object"]
    targets = {r["frame"]: r["passed"] for r in keys.get("targets", ()) if r["joint"] == joint}
    locks = [c for c in args.get("contacts", ()) if c["joint"] == joint]
    locks.extend(h for o in args.get("objects", ()) for h in o.get("held", ()) if h["joint"] == joint)
    lock = next((c for c in locks if covers(c, frame)), None)
    if lock:
        note["contactFrames"] = [lock["startFrame"], lock["endFrame"]]
    reach = next((r for r in keys.get("reach", ()) if r["joint"] == joint and covers(r, frame)
                  and r["maxShortfallMetres"] > motion_rules.at("reach.target")), None)
    if reach:
        # Clamps include an arm too folded as well as one too stretched. Do not guess which way to move the shoulder.
        note.update(focus="reach", reachFrames=[reach["startFrame"], reach["endFrame"]], shortfallMetres=reach["maxShortfallMetres"],
                    fix=f"Check the shoulder-to-hand distance at frame {reach['peakFrame']} before rerouting {hand} around {obstacle}. "
                        "Try shifting the torso or changing the timing of the grip, then recheck reach and clearance.")
    elif part.endswith("-arm"):
        note.update(focus="arm", fix=f"Try adjusting {hand}.swivelDegrees near frame {frame} to steer the elbow around {obstacle}. "
                    "Keep the palm target and recheck the whole arm.")
    elif "fingers" in hit.get("where", "") and not hit.get("through"):
        finger_key(note, frame, hand, poses, targets, lock, keys["clearance"])
        if "tryFingersFrom" in note:
            fix = (f"Try the {hand}.fingers shape from frame {note['tryFingersFrom']} at frame {note['keyFrame']}. "
                   f"Keep the grip and recheck the fingers against {obstacle}.")
        else:
            fix = f"Check {hand}.fingers near frame {frame}. Try changing the curl or palm angle to clear {obstacle} while preserving any grip."
        note.update(focus="fingers", fix=fix)
    elif lock:
        note.update(focus="contact", fix=f"Keep the {hand} contact. Check the palm angle against {obstacle} near frame {frame}. "
                    "If the timing is flexible, try releasing earlier before adding a detour.")
    else:
        from motion_keys import MAX_POSES
        a = max((f for f in targets if f <= frame), default=None)
        b = min((f for f in targets if f > frame), default=None)
        # Both endpoints must have been reached. The transition may begin just after a release.
        # Leave one more free frame beside the proposed key on each side and never replace an authored hand.
        room = (a is not None and b is not None and targets[a] and targets[b]
                and a+1 < frame < b-1 and a < hit["startFrame"] and hit["endFrame"] <= b
                and not any(c["startFrame"] <= frame+1 and frame-1 < c["endFrame"] for c in locks)
                and not any(a < f < b and hand in p for f, p in poses.items())
                and (frame in poses or len(poses) < MAX_POSES))
        if room:
            note.update(focus="path", targetFrames=[a, b], keyFrame=frame)
            arm = joint.replace("-hand", "-arm")
            blocked = next((f for f in (a, b) for h in keys["clearance"] if h["part"] == arm and h["obstacle"] == obstacle and covers(h, f)), None)
            check = (f"The arm also hits at frame {blocked}. Check the elbow and stance there." if blocked is not None
                     else "Recheck the forearm and fingers throughout the move.")
            note["fix"] = f"The hand reached its targets at frames {a} and {b}. Try a {hand} key at frame {frame} to pass around {obstacle}. "+check
        else:
            note.update(focus="pose", fix=f"Check the target and palm direction of {hand} near frame {frame}. "
                        f"If the target must stay, try changing the approach to {obstacle}.")
    return note


def diagnose(args, keys):
    """Hand hits first, then arm hits in the measured order. This advice is not a verified patch."""
    hits = [h for h in keys.get("clearance", ()) if h["part"] in ("left-arm", "right-arm", "left-hand", "right-hand")]
    if not hits:
        return []
    poses = {p["frame"]: p for p in args.get("poses", ())}
    hits.sort(key=lambda h: h["part"].endswith("-arm"))
    return [advise(args, keys, hit, poses) for hit in hits[:LIMIT]]
