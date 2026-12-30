"""Optional chair staging and advice. Kit anchors are local. Warnings use actual scene geometry.

A seat can be approached from either side or sat on backwards. Never rewrite an authored
pelvis, feet or timing. The suggested walk, turn and descent use ordinary key poses.
"""
import math


def anchors(seat, depth, height, scale):
    """The pelvis at the end of the walk, after turning there and part way down."""
    # Leave the leg room to sweep past the front edge during the turn. For a high
    # cushion, keep the thighs clear of the edge until the final descent.
    y, z = .99*scale, depth/2+.235*scale
    lower = min(y, max(.60*y+.40*seat[1], height+.35*scale))
    return {
        "seat-approach": dict(position=[seat[0], y, z], yawDegrees=180., nearHeading=True),
        "seat-stand": dict(position=[seat[0], y, z], yawDegrees=0.),
        "seat-lower": dict(position=[seat[0], lower, .70*z+.30*seat[2]], yawDegrees=0., pitchDegrees=10.)}


def guide(preset):
    """An editable approach from the front. The same offset works on either side."""
    poses = []
    for f, anchor, move, lean in ((0, "seat-approach", "walk", 9), (72, "seat-approach", "turn", 9),
                                  (138, "seat-stand", None, 10), (156, "seat-lower", None, 25),
                                  (175, "seat", None, 16), (202, "seat", None, 10)):
        pose = dict(frame=f, pelvis=dict(anchor=anchor), spine=dict(leanDegrees=lean), support=["left-foot@ground", "right-foot@ground"])
        if f == 0:
            pose["pelvis"]["offset"] = [0., 0., 1.2]
        if move:
            pose["move"] = move
        if anchor == "seat":
            pose["support"].append("pelvis@seat")
        poses.append(pose)
    return dict(note="Walk up facing the seat, turn there and lower the hips with the feet planted. "
                     "Rotate or move the kit to place the whole approach. Switch side to mirror the turn. "
                     "朝座面走近，在椅前转身，站稳后坐下。随椅子一起平移、旋转，切换 side 可反向转身。",
                request=dict(kits=[dict(preset=preset)], poses=poses))


def _box(row):
    """Upright static boxes only. The seat and back must be identifiable without their names."""
    pitch, yaw, roll = row.get("turn", (0., 0., 0.))
    if row.get("ghost") or "object" in row or "boxMin" not in row or pitch or roll:
        return None
    low, high = row["boxMin"], row["boxMax"]
    x, z = ((low[k]+high[k])/2 for k in (0, 2))
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))

    def reach(dx, dz):
        return (abs(c*dx-s*dz)*(high[0]-low[0])+abs(s*dx+c*dz)*(high[2]-low[2]))/2
    return x, z, low[1], high[1], reach


def _front(seat, backs, scale):
    """Outward heading opposite a single adjacent, upright back."""
    x, z, _, top, reach = seat
    fronts = []
    for bx, bz, bottom, high, span in backs:
        length = math.hypot(x-bx, z-bz)
        if length < .08*scale or bottom > top+.2*scale or high < top+.16*scale:
            continue
        dx, dz = (x-bx)/length, (z-bz)/length
        if abs(length-reach(dx, dz)-span(dx, dz)) > .035*scale:
            continue
        if span(dx, dz) > .08*scale or span(dz, -dx) < .6*reach(dz, -dx):
            continue
        fronts.append((dx, dz))
    return fronts[0] if len(fronts) == 1 else None


def advice(args, scene):
    """Only an explicit, approached pelvis support can indicate a sitting intention."""
    scale = args.get("characterScale", 1.)
    seats, backs = {}, []
    for obstacle in args.get("obstacles", ()):
        if obstacle.get("kind") not in ("seat", "back") or not (bounds := _box(obstacle)):
            continue
        if obstacle["kind"] == "seat":
            seats[obstacle["name"]] = bounds
        else:
            backs.append(bounds)
    if not seats:
        return []
    notes, arrival = [], None
    for i, pose in enumerate(args["poses"]):
        places = [v.partition("@")[2] for v in pose.get("support", ()) if v.startswith("pelvis@")]
        if not places:
            if pose.get("move") in ("walk", "turn"):
                arrival = i
            continue
        if arrival is None:
            continue
        start, arrival = arrival, None
        if len(places) != 1 or places[0] not in seats:
            continue
        name, f = places[0], pose["frame"]
        seat = seats[name]
        x, z, _, top, reach = seat
        px, py, pz = scene.p[f]*scale
        if not .02*scale < py-top < .23*scale or abs(px-x) > reach(1., 0.)+.05*scale or abs(pz-z) > reach(0., 1.)+.05*scale:
            continue
        if start == i-1 and not ("leftFoot" in pose or "rightFoot" in pose):
            notes.append(f"The steps end in a seated pose on '{name}' at frame {f}. The feet may land under the seat. "
                         "End the walk standing in front, turn there, then lower the pelvis with both feet planted. "
                         "See seatApproach in motion_guide with kit 'chair'.")
        front = _front(seat, backs, scale)
        if front is None:
            continue
        dx, dz = front
        yaw = math.degrees(math.atan2(dx, dz))
        error = abs((scene.yaw[f]-yaw+180.) % 360.-180.)
        if error < 135.:
            continue
        ax, _, az = scene.p[args["poses"][start]["frame"]]*scale
        fix = ("Check the chair's yawDegrees. The approach starts behind its back." if (ax-x)*dx+(az-z)*dz < -.1*scale else
               f"For a forward sit, finish the turn facing yawDegrees {yaw:.1f} before lowering the hips.")
        notes.append(f"At frame {f} the pelvis faces the back of '{name}', {error:.0f} degrees from the seat's forward direction. {fix}")
    return notes
