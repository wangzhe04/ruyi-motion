"""The things that motion_kit knows: sizes of real cars, doors, chairs, ladders, and how to build their places and solids from them.

All numbers are metres in the axes of the kit: x away from the used side, y up, z to the front. A vehicle has its origin on the
ground, x 0 at the outer skin beside the seat and z 0 where the pelvis of the seated person is.
"""
import math

SIT = .125                                    # metres of the pelvis joint above an unloaded cushion

RUNGS = 50                                    # with the rails they still fit into the 64 obstacles of a request

# How a hand takes hold. `thumb` is where its thumb side points if the place itself does not say it, `room` how far off it opens.
# The curls of bar, rim and post are those at which the skin of the reference hand just touches a bar of 12, 16 and 20 mm radius.
GRIPS = dict(
    bar=dict(fingers=dict(thumb=[.5, .8, .8], index=[.75, .8, .5], middle=[.75, .85, .7], ring=[.7, .9, .8], pinky=[.35, .8, .45]), room=.05),
    flap=dict(fingers=dict(thumb=-.2, index=[.35, .75, .5], middle=[.4, .8, .5], ring=[.4, .8, .5], pinky=[.4, .75, .5]), room=.05),
    pull=dict(fingers=dict(thumb=[.5, .8, .8], index=[.75, .8, .5], middle=[.75, .85, .7], ring=[.7, .9, .8], pinky=[.4, .85, .5]), room=.05),
    rim=dict(fingers=dict(thumb=[.5, .6, .6], index=[.75, .65, .45], middle=[.75, .7, .7], ring=[.7, .75, .8], pinky=[.35, .65, .5]), room=.05),
    post=dict(fingers=dict(thumb=[.5, .6, .6], index=[.75, .5, .5], middle=[.75, .55, .75], ring=[.65, .65, .75], pinky=[.25, .5, .45]), room=.05),
    edge=dict(fingers=dict(thumb=-.3, index=[0., .4, .2], middle=[0., .4, .2], ring=[0., .35, .2], pinky=[0., .3, .2]), room=.05),
    lever=dict(fingers=dict(thumb=.3, index=[.45, .7, .4], middle=[.5, .75, .4], ring=[.6, .8, .5], pinky=[.65, .8, .5]), room=.05),
    knob=dict(fingers=dict(thumb=.5, index=.45, middle=.45, ring=.5, pinky=.5), room=.05),
    flat=dict(fingers=dict(thumb=-.25, index=[0., .04, .02], middle=[0., .04, .02], ring=[0., .04, .02], pinky=[0., .05, .02]), room=.05),
    pedal=dict(fingers="relaxed"), tread=dict(fingers="relaxed"), look=dict(fingers="relaxed"))

# What hands and feet do on a seat without a steering wheel. A place of the kit, or on the own body.
_LAP = {side: dict(space="pelvis", position=[x, .03, .36], fingers="relaxed", palm="down") for side, x in (("leftHand", .13), ("rightHand", -.13))}
STAND_INS = {**{name: dict(any=dict(anchor="dash"), seated=_LAP["rightHand"]) for name in ("wheel-top-right", "wheel-top-left", "wheel-top", "wheel-low")},
             **{name: dict(_LAP, any=dict(anchor="dash")) for name in ("wheel-left", "wheel-right")},
             **{name: dict(any=dict(anchor="floor")) for name in ("pedal-gas", "pedal-brake")},
             "grab": dict(any=dict(anchor="roof-edge")), "step": dict(any=dict(anchor="ground"))}

DEFAULTS = dict(
    vehicle=dict(
        width=1.84, seatHeight=.50, seatInset=.53, seatWidth=.50, cushionAhead=.34, seatBackDegrees=24., floorHeight=.25, sillHeight=.37, sillInset=.19,
        roofEdgeHeight=1.335, roofEdgeInset=.23, roofHeight=1.42, roofFrontAhead=.30, beltHeight=.95, doorBottom=.27, doorThick=.09,
        doorLength=1.08, hingeAhead=.72, openDegrees=62., firstStopDegrees=46., secondStopDegrees=0., doorKilograms=30., frame=1.,
        handleHeight=.85, handleFromEdge=.13, handleOut=.035, flap=0., pullHeight=.70, pullAhead=.16, ledgeAhead=-.06,
        wheelAhead=.38, wheelHeight=.94, wheelRadius=.185, wheelDegrees=26., pedalsAhead=.98, dashAhead=.62, dashHeight=.95, dashLow=.66,
        bonnetHeight=.98, stepHeight=0., stepOut=.10, grab=0., slides=0., slideMetres=1.0, tail=1.),
    door=dict(width=.88, height=2.05, thick=.045, handleHeight=1.03, handleFromEdge=.07, openDegrees=95., doorKilograms=25., toward=0., wall=.12, threshold=0.),
    cabinet=dict(width=.50, height=.70, depth=.40, bottom=1.35, handleHeight=.08, handleFromEdge=.04, openDegrees=105., doorKilograms=4., thick=.02),
    drawer=dict(width=.60, height=.18, depth=.50, bottom=.62, slideMetres=.38, doorKilograms=8., thick=.02, top=.90),
    chair=dict(seatHeight=.45, seatWidth=.44, seatDepth=.42, backHeight=.88, armrests=0., armrestHeight=.66, thick=.05),
    ladder=dict(rungs=9., spacing=.29, firstRung=.30, width=.40, leanDegrees=12., rungRadius=.016),
    motorbike=dict(saddleHeight=.80, saddleWidth=.24, gripHeight=1.02, gripAhead=.52, gripWidth=.70, pegHeight=.32, pegAhead=.02, pegWidth=.44, tankAhead=.30,
                   length=2.05, leanDegrees=0., tailHeight=.86, wheelRadius=.31),
    custom=dict())

# Sizes that differ from the defaults, rounded from the drawings of common cars of each class.
PRESETS = dict(
    sedan=dict(kind="vehicle", measures=dict()),
    compact=dict(kind="vehicle", measures=dict(
        width=1.76, seatHeight=.53, seatInset=.49, floorHeight=.27, sillHeight=.38, roofEdgeHeight=1.38, roofHeight=1.44, beltHeight=.97, doorLength=1.02, hingeAhead=.69,
        openDegrees=61., firstStopDegrees=46., handleHeight=.88, handleFromEdge=.12, pullHeight=.73, wheelHeight=.97, wheelAhead=.37, pedalsAhead=.94, dashAhead=.60,
        dashHeight=.98, dashLow=.69, bonnetHeight=1.0, doorKilograms=25., cushionAhead=.33)),
    suv=dict(kind="vehicle", measures=dict(
        width=1.92, seatHeight=.70, seatInset=.55, floorHeight=.43, sillHeight=.50, sillInset=.20, roofEdgeHeight=1.56, roofHeight=1.64, beltHeight=1.16, doorBottom=.40,
        doorLength=1.08, hingeAhead=.70, openDegrees=64., firstStopDegrees=48., handleHeight=1.03, pullHeight=.90, wheelHeight=1.13, wheelAhead=.38, wheelDegrees=28.,
        pedalsAhead=.92, dashAhead=.60, dashHeight=1.14, dashLow=.85, bonnetHeight=1.12, doorKilograms=34., grab=1.)),
    pickup=dict(kind="vehicle", measures=dict(
        width=2.02, seatHeight=.88, seatInset=.56, floorHeight=.60, sillHeight=.66, sillInset=.20, roofEdgeHeight=1.76, roofHeight=1.84, beltHeight=1.34, doorBottom=.56,
        doorLength=1.06, hingeAhead=.70, openDegrees=64., firstStopDegrees=50., handleHeight=1.18, pullHeight=1.08, wheelHeight=1.31, wheelAhead=.38, wheelDegrees=28.,
        pedalsAhead=.92, dashAhead=.60, dashHeight=1.32, dashLow=1.03, bonnetHeight=1.32, doorKilograms=38., stepHeight=.44, stepOut=.13, grab=1.)),
    sports=dict(kind="vehicle", measures=dict(
        width=1.86, seatHeight=.37, seatInset=.57, seatWidth=.48, cushionAhead=.38, seatBackDegrees=28., floorHeight=.19, sillHeight=.37, sillInset=.22, roofEdgeHeight=1.17,
        roofEdgeInset=.27, roofHeight=1.24, roofFrontAhead=.34, beltHeight=.86, doorBottom=.25, doorLength=1.24, hingeAhead=.80, openDegrees=60., firstStopDegrees=44.,
        handleHeight=.77, handleFromEdge=.14, flap=1., pullHeight=.61, pullAhead=.14, wheelAhead=.42, wheelHeight=.80, wheelRadius=.178, wheelDegrees=21., pedalsAhead=1.06,
        dashAhead=.67, dashHeight=.84, dashLow=.55, bonnetHeight=.80, frame=0., doorKilograms=32.)),
    supercar=dict(kind="vehicle", measures=dict(
        width=1.98, seatHeight=.28, seatInset=.66, seatWidth=.46, cushionAhead=.40, seatBackDegrees=32., floorHeight=.13, sillHeight=.40, sillInset=.32, roofEdgeHeight=1.05,
        roofEdgeInset=.38, roofHeight=1.11, roofFrontAhead=.36, beltHeight=.78, doorBottom=.22, doorLength=1.30, hingeAhead=.84, openDegrees=58., firstStopDegrees=42.,
        handleHeight=.70, handleFromEdge=.16, flap=1., pullHeight=.53, pullAhead=.14, wheelAhead=.43, wheelHeight=.70, wheelRadius=.172, wheelDegrees=18., pedalsAhead=1.10,
        dashAhead=.70, dashHeight=.74, dashLow=.47, bonnetHeight=.72, frame=0., doorKilograms=30.)),
    van=dict(kind="vehicle", measures=dict(
        width=1.98, seatHeight=.92, seatInset=.52, floorHeight=.58, sillHeight=.60, sillInset=.16, roofEdgeHeight=1.86, roofEdgeInset=.12, roofHeight=1.95, roofFrontAhead=.55,
        beltHeight=1.32, doorBottom=.44, doorLength=1.04, hingeAhead=.74, openDegrees=66., firstStopDegrees=50., handleHeight=1.15, pullHeight=1.10, seatBackDegrees=16., wheelAhead=.34,
        wheelHeight=1.32, wheelRadius=.20, wheelDegrees=42., pedalsAhead=.80, dashAhead=.62, dashHeight=1.30, dashLow=1.06, bonnetHeight=1.25, doorKilograms=36.,
        stepHeight=.40, stepOut=.03, grab=1.)),
    house_door=dict(kind="door", measures=dict()),
    cupboard=dict(kind="cabinet", measures=dict()),
    drawer=dict(kind="drawer", measures=dict()),
    chair=dict(kind="chair", measures=dict()),
    stool=dict(kind="chair", measures=dict(seatHeight=.62, seatWidth=.36, seatDepth=.36, backHeight=0.)),
    ladder=dict(kind="ladder", measures=dict()),
    motorbike=dict(kind="motorbike", measures=dict()),
    custom=dict(kind="custom", measures=dict()))
PRESETS["house-door"] = PRESETS.pop("house_door")

# A back seat: the hinge is at the pillar behind the front seat, and that seat stands where the dashboard would be.
REAR = dict(hingeAhead=.66, doorLength=1.02, wheelAhead=0., pedalsAhead=.86, dashAhead=.64, cushionAhead=.32, handleFromEdge=.11, pullAhead=.10,
            roofFrontAhead=.62, doorKilograms=25., openDegrees=62., firstStopDegrees=46.)


def _box(name, low, high, **more):
    return dict(name=name, boxMin=_round(low), boxMax=_round(high), **more)


def _bar(name, a, b, radius, **more):
    return dict(name=name, shape="capsule", **{"from": _round(a), "to": _round(b)}, radius=radius, **more)


def _hull(name, points, **more):
    return dict(name=name, shape="convex", points=[_round(p) for p in points], **more)


def _slab(name, low, high, xs, **more):
    """A slab between two lines seen from the side: low and high are (y, z, thickness ahead), over the width xs."""
    return _hull(name, [(x, y, z+dz) for x in xs for y, z, ahead in (low, high) for dz in (0., ahead)], **more)


def _round(v):
    return [round(float(x), 4)+0. for x in v]


def _place(position, grip="flat", part=None, **more):
    return dict(position=_round(position), grip=grip, **({"part": part} if part else {}), **more)


# ---------------------------------------------------------------- vehicle

def check_vehicle(m):
    """What cannot be a car, in one sentence, or None."""
    if not m["floorHeight"] < m["seatHeight"] < m["roofEdgeHeight"]-.5:
        return f"seatHeight {m['seatHeight']} must lie above floorHeight {m['floorHeight']} and at least 0.5 below roofEdgeHeight {m['roofEdgeHeight']}"
    if m["sillInset"] >= m["seatInset"]:
        return f"sillInset {m['sillInset']} must be smaller than seatInset {m['seatInset']}: the seat is behind the sill"
    if not .4 <= m["doorLength"] <= 2.:
        return f"doorLength {m['doorLength']} is no car door. It runs from the hinge to the rear edge, about 1.0"
    if not m["doorBottom"] < m["handleHeight"] <= m["beltHeight"]+.1:
        return f"handleHeight {m['handleHeight']} must lie on the door, between doorBottom {m['doorBottom']} and beltHeight {m['beltHeight']}"
    if m["seatInset"]+m["seatWidth"]/2 > m["width"]:
        return f"width {m['width']} leaves no room for a seat {m['seatInset']} from the outer skin"
    return None


def vehicle(m, spec):
    rear, wheel = spec.get("row") == "rear", spec.get("steering", "left") == spec.get("side", "left") and spec.get("row") != "rear"
    if rear:
        # What was written or measured on the real car stays.
        m.update({k: v for k, v in REAR.items() if k not in spec.get("given", {})})
    edge = m["hingeAhead"]-m["doorLength"]                     # where the door ends towards the back
    hinge = [-.05, 0., m["hingeAhead"]]
    parts = {"door": _door(m, hinge)}
    anchors = _vehicle_places(m, edge, wheel, spec.get("size", 1.))
    if rear:
        # Nothing to hold on to ahead but the seat in front: over its shoulder, a little below the top.
        (low, foot, _), (top, head, _) = _front_seat(m)
        high = top-.06
        anchors["dash"] = _place((-m["seatInset"]+.10, high, foot+(head-foot)*(high-low)/(top-low)), "flat", out=[0., .3, -1.])
    return dict(parts=parts, anchors=anchors, solids=_vehicle_solids(m, edge, wheel, rear))


def _front_seat(m):
    """The back rest of the seat ahead, seen from the side: its lower and its upper edge as (y, z, thickness)."""
    lean = math.tan(math.radians(m["seatBackDegrees"]))
    return (m["seatHeight"]-.14, m["dashAhead"]+.02, .14), (m["seatHeight"]+.58, m["dashAhead"]+.02-.58*lean*.8, .12)


def _door(m, hinge):
    if m["slides"]:
        # Out of the body first, then back along it.
        return dict(origin=[0., 0., 0.], axis=[0., 0., -1.], mechanism=dict(
            kind="slider", kilograms=m["doorKilograms"]*1.6, limit=m["slideMetres"], path=[[0., 0., 0.], [.10, 0., -.12], [.13, 0., -.24], [.13, 0., -m["slideMetres"]]],
            friction=16., latch=True, stops=[]))
    stops = [v for v in (m["firstStopDegrees"], m["secondStopDegrees"]) if 0 < v < m["openDegrees"]]
    return dict(origin=hinge, axis=[0., 1., 0.], mechanism=dict(
        kind="hinge", kilograms=m["doorKilograms"], lengthMetres=m["doorLength"], limit=m["openDegrees"], opens=-1, stops=stops, latch=True))


def _vehicle_places(m, edge, wheel, size):
    seat, belt, top = -m["seatInset"], m["beltHeight"], m["roofEdgeHeight"]
    handle = edge+m["handleFromEdge"]
    rows = {
        "ground": _place((0., 0., 0.), "look"),
        "seat": _place((seat, m["seatHeight"]+SIT*size, 0.), "look", yawDegrees=0., pitchDegrees=-2.-m["seatBackDegrees"]),
        "cushion": _place((seat, m["seatHeight"], .05), "flat"),
        "seat-edge": _place((seat+m["seatWidth"]/2, m["seatHeight"], .06), "flat", out=[.3, 1., 0.]),
        "sill": _place((-.02, m["sillHeight"], .12), "look"),
        "sill-inner": _place((-m["sillInset"], m["sillHeight"], .12), "look"),
        "floor": _place((seat, m["floorHeight"], m["pedalsAhead"]-.30), "tread", yawDegrees=0.),
        "foot-rest": _place((seat+.13, m["floorHeight"], m["pedalsAhead"]-.22), "tread", yawDegrees=4., pitchDegrees=-14.),
        "roof-edge": _place((-m["roofEdgeInset"], top, 0.), "edge", out=[1., 0., 0.], thumbs=[[0., 0., 1.], [0., 0., -1.]]),
        "hinge": _place((-.05, belt, m["hingeAhead"]), "look"),
        "belt": _place((-.05, belt, 0.), "look"),
        "dash": _place((seat, m["dashHeight"], m["dashAhead"]+.04), "flat", out=[0., .5, -1.]),
        "front": _place((seat, m["dashHeight"]+.15, 6.), "look"),
        # From below, thumb ahead and palm up. A handle at chest height is taken from above, thumb behind.
        "handle-outside": _place((m["handleOut"], m["handleHeight"], handle), "flap" if m["flap"] else "bar", "door", thick=.012, room=.08, **(
            dict(out=[1., -.5, 0.], palm=[-.7, .7, 0.], thumbs=[[0., 0., 1.], [0., 0., -1.]]) if m["handleHeight"] < 1.12 else
            dict(out=[1., .5, 0.], palm=[-.7, -.7, 0.], thumbs=[[0., 0., -1.], [0., 0., 1.]]))),
        "door-edge": _door_edge(m, edge),
        # The outer skin where a hand pushes the door shut: in front of the handle, never higher than the elbow.
        "door-panel": _place((0., min(belt-.02, m["handleHeight"]+.09, .97), handle+.15), "flat", "door", out=[1., 0., 0.]),
        "door-ledge": _place((-.05, belt, edge+.36), "flat", "door", out=[0., 1., 0.]),
        # The hand goes behind the bar, thumb up, so that it can draw the door in.
        "pull": _place((-m["doorThick"]-.045, m["pullHeight"], m["pullAhead"]), "pull", "door", thick=.012, room=.09, out=[-.8, .3, -.5],
                       palms=[[-.8, 0., .6], [-.8, 0., -.6]], thumbs=[[0., .9, .44], [0., .9, .44]]),
        "release": _place((-m["doorThick"]-.03, m["pullHeight"]+.09, m["pullAhead"]+.24), "lever", "door", out=[-.8, .2, -.5], palms=[[-.8, 0., .6], [-.8, 0., -.6]],
                          thumbs=[[0., .9, .4], [0., .9, .4]]),
    }
    if m["stepHeight"]:
        rows["step"] = _place((m["stepOut"]/2, m["stepHeight"], .12), "tread", yawDegrees=0.)
    if m["grab"]:
        rows["grab"] = _place((-m["roofEdgeInset"]+.0, belt+.62*(top-belt), m["roofFrontAhead"]+.18), "bar", out=[0., 0., -1.], thumbs=[[0., .9, -.45], [0., .9, -.45]])
    if wheel:
        rows.update(_wheel_places(m, seat))
        rows["pedal-gas"] = _place((seat-.10, m["floorHeight"], m["pedalsAhead"]-.17), "pedal", yawDegrees=-6., pitchDegrees=-24.)
        rows["pedal-brake"] = _place((seat, m["floorHeight"]+.04, m["pedalsAhead"]-.19), "pedal", yawDegrees=-4., pitchDegrees=-28.)
    return rows


def _door_edge(m, edge):
    """Where a hand takes the free end of an open door from inside its swing: around the upright of the window frame, thumb up. Without a
    frame, over the top of the door."""
    belt, top, inset = m["beltHeight"], m["roofEdgeHeight"], m["roofEdgeInset"]
    if m["slides"]:
        return _place((-.045, m["handleHeight"], edge+.005), "edge", "door", out=[.2, 0., -1.], palm=[0., 0., 1.], thumbs=[[0., 1., 0.], [0., 1., 0.]])
    if not m["frame"]:
        return _place((-.004, belt, edge+.09), "edge", "door", thick=.008, out=[-.4, 1., -.3], palm=[0., -1., 0.], thumbs=[[0., 0., 1.], [0., 0., -1.]])
    low, high = (-.05, belt, edge+.03), (-inset+.05, top-.01, edge-.02)
    up = [b-a for a, b in zip(low, high)]
    # At the height of the lower ribs, but well clear of the sill of the window.
    share = min(.55, (min(max(1.12, belt+.06), belt+.17)-belt)/up[1])
    return _place([a+share*c for a, c in zip(low, up)], "post", "door", thick=.02, out=[.3, 0., -1.], palms=[[-.5, 0., .87], [-.5, 0., .87]], thumbs=[up, up])


def _wheel_places(m, seat):
    """Around the rim, the thumb side along it. Hands at a quarter to three and at ten to two."""
    tilt, r = math.radians(m["wheelDegrees"]), m["wheelRadius"]
    up, face = [0., math.cos(tilt), math.sin(tilt)], [0., math.sin(tilt), -math.cos(tilt)]
    middle = [seat, m["wheelHeight"], m["wheelAhead"]]

    def at(degrees, name):
        # Degrees from the top towards the left of the driver.
        a = math.radians(degrees)
        rim = [middle[k]+r*(math.cos(a)*up[k]+(math.sin(a) if k == 0 else 0.)) for k in range(3)]
        along = [-math.cos(a)*(k == 0)+math.sin(a)*up[k] for k in range(3)]
        # The thumb of the left hand points to the top on the left side, and so does the one of the right hand on the right side.
        # From outside the rim and from the driver's side of it, fingers around the back.
        away = [.94*(math.cos(a)*up[k]+(math.sin(a) if k == 0 else 0.))+.34*face[k] for k in range(3)]
        return _place(rim, "rim", out=away, palm=[-v for v in away], thick=.016, thumbs=[_round(along), _round([-v for v in along])])
    return {"wheel": _place(middle, "look", out=face), "wheel-left": at(78., "l"), "wheel-right": at(-78., "r"), "wheel-top-left": at(42., "tl"),
            "wheel-top-right": at(-42., "tr"), "wheel-top": at(0., "t"), "wheel-low": at(-150., "low")}


def _vehicle_solids(m, edge, wheel, rear):
    w, seat, half, belt, top = m["width"], -m["seatInset"], m["seatWidth"]/2, m["beltHeight"], m["roofEdgeHeight"]
    inset, hinge, lean, high = m["roofEdgeInset"], m["hingeAhead"], math.tan(math.radians(m["seatBackDegrees"])), m["seatHeight"]
    front = max(m["pedalsAhead"]+.12, m["dashAhead"]+.2)
    far = -w-seat                                             # the seat on the other side
    # The front of the back rest touches the back of somebody who sits at z 0 and leans as far as it does.
    back = [(high+y, -.087*math.hypot(1., lean)-(y-SIT)*lean-.12, .12) for y in (.07, .60)]
    rows = [
        _box("floor", (-w+.06, m["floorHeight"]-.08, -.75), (-m["sillInset"]+.01, m["floorHeight"], front), kind="floor"),
        _box("sill", (-m["sillInset"], m["doorBottom"]-.09, edge-.05), (-.02, m["sillHeight"], hinge+.10), kind="frame", soft=.03),
        _box("hinge-pillar", (-.17, m["sillHeight"]-.02, hinge-.03), (-.055, belt, hinge+.14), kind="frame"),
        _bar("b-pillar", (-.12, m["sillHeight"], edge-.07), (-inset-.01, top+.03, edge-.11), .05, kind="frame"),
        _bar("roof-edge", (-inset, top+.035, m["roofFrontAhead"]), (-inset, top+.035, -1.25 if not rear else -.75), .035, kind="frame"),
        _box("roof", (-w+inset, m["roofHeight"], -1.2 if not rear else -.8), (-inset, m["roofHeight"]+.05, m["roofFrontAhead"]-.08), kind="frame"),
        _box("seat", (seat-half, high-.20, -.15), (seat+half, high, m["cushionAhead"]), kind="seat", soft=.06),
        _slab("seat-back", *back, (seat-half+.02, seat+half-.02), kind="back", soft=.04),
        _box("far-seat", (far-half, high-.20, -.15), (far+half, high, m["cushionAhead"]), kind="seat", soft=.06),
        _slab("far-seat-back", *back, (far-half+.02, far+half-.02), kind="back", soft=.04),
        _box("far-door", (-w, m["doorBottom"], edge), (-w+.09, belt, hinge), kind="panel"),
    ]
    if rear:
        rows.append(_slab("front-seat", *_front_seat(m), (seat-half, seat+half), kind="back", soft=.03))
    else:
        rows += [_hull("dashboard", [(x, y, z) for x in (-w+.12, -.17) for y, z in (
                     (m["dashLow"], m["dashAhead"]+.08), (m["dashHeight"]-.05, m["dashAhead"]), (m["dashHeight"], m["dashAhead"]+.07),
                     (m["dashHeight"], hinge+.32), (m["dashLow"], hinge+.32))], kind="panel"),
                 _bar("a-post", (-.13, belt, hinge+.10), (-inset, top+.035, m["roofFrontAhead"]), .035, kind="frame"),
                 _box("console", (-w/2-.09, m["floorHeight"], -.15), (-w/2+.09, high+.02, m["dashAhead"]+.1), kind="panel"),
                 _box("bonnet", (-w+.02, m["floorHeight"]+.10, hinge+.34), (-.03, m["bonnetHeight"]-.03, hinge+1.25), kind="panel")]
    if m["tail"]:
        rows.append(_box("side-panel", (-.10, m["doorBottom"], edge-1.05), (-.005, belt, edge-.02), kind="panel"))
    if m["stepHeight"]:
        rows.append(_box("step", (-.12, m["stepHeight"]-.05, edge+.05), (m["stepOut"], m["stepHeight"], hinge-.05), kind="floor"))
    if wheel:
        tilt = math.radians(m["wheelDegrees"])
        rows.append(dict(name="steering-wheel", shape="ring", center=_round((seat, m["wheelHeight"], m["wheelAhead"])),
                         axis=_round((0., math.sin(tilt), -math.cos(tilt))), radius=m["wheelRadius"], thickness=.032, kind="wheel"))
    return rows+_door_solids(m, edge, hinge)


def _door_solids(m, edge, hinge):
    belt, inset, top, thick = m["beltHeight"], m["roofEdgeInset"], m["roofEdgeHeight"], m["doorThick"]
    handle, bend = edge+m["handleFromEdge"], .02
    rows = [_box("door-leaf", (-thick, m["doorBottom"], edge+.01), (0., belt, hinge-.02), object="door", kind="panel"),
            _box("door-armrest", (-thick-.05, m["pullHeight"]-.09, m["pullAhead"]-.14), (-thick, m["pullHeight"]-.045, m["pullAhead"]+.20), object="door", kind="panel"),
            _bar("handle", (m["handleOut"], m["handleHeight"], handle-.08), (m["handleOut"], m["handleHeight"], handle+.08), .012, object="door", kind="handle", ghost=True),
            _bar("inside-pull", (-thick-.045, m["pullHeight"]-.072, m["pullAhead"]-.035), (-thick-.045, m["pullHeight"]+.072, m["pullAhead"]+.035), .012,
                 object="door", kind="handle", ghost=True)]
    if m["frame"] and not m["slides"]:
        # The window frame leans inwards with the side of the car and follows the slanted post in front.
        rows += [_bar("door-frame", (-.05, belt, edge+.03), (-inset+.05, top-.01, edge-.02), .02, object="door", kind="frame"),
                 _bar("door-frame-top", (-inset+.05, top-.01, edge-.02), (-inset+.05, top-.01, m["roofFrontAhead"]-.04), .02, object="door", kind="frame"),
                 _bar("door-frame-front", (-inset+.05, top-.01, m["roofFrontAhead"]-.04), (-.05, belt+bend, hinge-.02), .02, object="door", kind="frame")]
    elif m["slides"]:
        rows += [_box("door-window", (-.06, belt, edge+.01), (-.02, top-.02, hinge-.02), object="door", kind="glass")]
    return rows


# Which measures a measured place tells. p is the place in kit axes, m what is known so far.
SKIN = {"handle-outside": .035, "sill": -.02, "door-edge": -.045, "hinge": -.05, "step": .05}
SOCKETS = {
    "seat": lambda p, m: dict(seatHeight=p[1], seatInset=-p[0]),
    "sill": lambda p, m: dict(sillHeight=p[1]),
    "sill-inner": lambda p, m: dict(sillInset=-p[0]),
    "floor": lambda p, m: dict(floorHeight=p[1]),
    "hinge": lambda p, m: dict(hingeAhead=p[2], doorLength=m["doorLength"]+p[2]-m["hingeAhead"]),
    "door-edge": lambda p, m: dict(doorLength=m["hingeAhead"]-p[2]),
    "handle-outside": lambda p, m: dict(handleHeight=p[1], handleFromEdge=max(.03, p[2]-(m["hingeAhead"]-m["doorLength"]))),
    "pull": lambda p, m: dict(pullHeight=p[1], pullAhead=p[2]),
    "roof-edge": lambda p, m: dict(roofEdgeHeight=p[1], roofEdgeInset=max(.02, -p[0])),
    "belt": lambda p, m: dict(beltHeight=p[1]),
    "wheel": lambda p, m: dict(wheelHeight=p[1], wheelAhead=p[2]),
    "wheel-top": lambda p, m: _tilted(p, m),
    "dash": lambda p, m: dict(dashHeight=p[1], dashAhead=p[2]-.04),
    "pedal-gas": lambda p, m: dict(pedalsAhead=p[2]+.17),
    "pedal-brake": lambda p, m: dict(pedalsAhead=p[2]+.17),
    "step": lambda p, m: dict(stepHeight=p[1], stepOut=max(.02, 2*p[0])),
    "grab": lambda p, m: dict(grab=1.),
    "release": lambda p, m: {}, "ground": lambda p, m: {}, "front": lambda p, m: {}, "door-ledge": lambda p, m: {}}
EXACT = "handle-outside", "pull", "release", "grab", "door-ledge", "roof-edge"


def _tilted(p, m):
    up, ahead = p[1]-m["wheelHeight"], p[2]-m["wheelAhead"]
    return dict(wheelRadius=math.hypot(up, ahead), wheelDegrees=math.degrees(math.atan2(ahead, up)))


# ---------------------------------------------------------------- house

def door(m, spec):
    """A doorway in a wall. z 0 is the near face, the performer comes from -z. The hinge is on the used side."""
    half, way = m["width"]/2, 1 if m["toward"] else -1
    edge, z = -half+m["handleFromEdge"], m["thick"]/2
    # The hinge is at +x and the leaf runs to -x. Away from the performer is +z.
    parts = {"door": dict(origin=[half, 0., 0.], axis=[0., 1., 0.], mechanism=dict(
        kind="hinge", kilograms=m["doorKilograms"], lengthMetres=m["width"], limit=m["openDegrees"], opens=way*-1, stops=[], latch=True, friction=6.))}
    grips = dict(near=(edge, m["handleHeight"], -.06), far=(edge, m["handleHeight"], m["thick"]+.06))
    anchors = {
        "ground": _place((0., 0., 0.), "look"), "threshold": _place((0., m["threshold"], z), "look"),
        "handle": _place(grips["near"], "lever", "door", out=[0., 0., -1.], thumbs=[[1., 0., 0.], [1., 0., 0.]]),
        "handle-far": _place(grips["far"], "lever", "door", out=[0., 0., 1.], thumbs=[[1., 0., 0.], [1., 0., 0.]]),
        "door-edge": _place((-half+.005, 1.15, z), "edge", "door", out=[-1., 0., 0.], thumbs=[[0., 1., 0.], [0., 1., 0.]]),
        "push": _place((edge+.05, 1.2, -.005), "flat", "door", out=[0., 0., -1.], thumbs=[[.5, .8, 0.], [-.5, .8, 0.]]),
        "push-far": _place((edge+.05, 1.2, m["thick"]+.005), "flat", "door", out=[0., 0., 1.], thumbs=[[-.5, .8, 0.], [.5, .8, 0.]]),
        "frame-hinge": _place((half+.03, 1.2, -.02), "flat", out=[0., 0., -1.]), "frame-latch": _place((-half-.03, 1.2, -.02), "flat", out=[0., 0., -1.]),
        "hinge": _place((half, 1., z), "look")}
    high = m["height"]
    solids = [_box("wall-hinge", (half+.01, 0., 0.), (half+1.2, high+.3, m["wall"]), kind="frame"), _box("wall-latch", (-half-1.2, 0., 0.), (-half-.01, high+.3, m["wall"]), kind="frame"),
              _box("lintel", (-half-.01, high+.01, 0.), (half+.01, high+.3, m["wall"]), kind="frame"),
              _box("door-leaf", (-half+.005, .01, 0.), (half-.005, high, m["thick"]), object="door", kind="panel"),
              _bar("handle-bar", (edge, m["handleHeight"], -.06), (edge+.11, m["handleHeight"], -.06), .01, object="door", kind="handle", ghost=True),
              _bar("handle-bar-far", (edge, m["handleHeight"], m["thick"]+.06), (edge+.11, m["handleHeight"], m["thick"]+.06), .01, object="door", kind="handle", ghost=True)]
    if m["threshold"]:
        solids.append(_box("threshold", (-half, 0., 0.), (half, m["threshold"], m["wall"]), kind="floor"))
    return dict(parts=parts, anchors=anchors, solids=solids)


def cabinet(m, spec):
    """A wall cupboard. Its front is z 0 and looks to -z, where the performer stands. The hinge is on the used side."""
    half, low, high = m["width"]/2, m["bottom"], m["bottom"]+m["height"]
    edge = -half+m["handleFromEdge"]
    parts = {"door": dict(origin=[half, 0., 0.], axis=[0., 1., 0.], mechanism=dict(
        kind="hinge", kilograms=m["doorKilograms"], lengthMetres=m["width"], limit=m["openDegrees"], opens=-1, stops=[], latch=True, friction=2.))}
    t = m["thick"]
    anchors = {"ground": _place((0., 0., 0.), "look"), "handle": _place((edge, low+m["handleHeight"], -t-.03), "knob", "door", out=[0., 0., -1.], thumbs=[[1., .4, 0.], [1., .4, 0.]]),
               "door-edge": _place((-half+.005, low+.2, -t/2), "edge", "door", out=[-1., 0., 0.], thumbs=[[0., 1., 0.], [0., 1., 0.]]),
               "shelf": _place((0., low+.02, m["depth"]*.45), "flat", out=[0., 1., 0.]), "shelf-high": _place((0., low+m["height"]*.5, m["depth"]*.45), "flat", out=[0., 1., 0.])}
    solids = [_box("cabinet-bottom", (-half, low, 0.), (half, low+.02, m["depth"]), kind="panel"), _box("cabinet-top", (-half, high-.02, 0.), (half, high, m["depth"]), kind="panel"),
              _box("cabinet-side", (half-.02, low, 0.), (half, high, m["depth"]), kind="panel"), _box("cabinet-side-far", (-half, low, 0.), (-half+.02, high, m["depth"]), kind="panel"),
              _box("cabinet-back", (-half, low, m["depth"]-.02), (half, high, m["depth"]), kind="panel"),
              _box("door-leaf", (-half, low, -t), (half, high, 0.), object="door", kind="panel")]
    return dict(parts=parts, anchors=anchors, solids=solids)


def drawer(m, spec):
    half, low, high = m["width"]/2, m["bottom"], m["bottom"]+m["height"]
    parts = {"drawer": dict(origin=[0., 0., 0.], axis=[0., 0., -1.], mechanism=dict(
        kind="slider", kilograms=m["doorKilograms"], limit=m["slideMetres"], stops=[], latch=False, friction=9.))}
    anchors = {"ground": _place((0., 0., 0.), "look"), "handle": _place((0., (low+high)/2, -.045), "bar", "drawer", out=[0., 0., -1.], thumbs=[[-1., 0., 0.], [1., 0., 0.]]),
               "inside": _place((0., low+.05, m["depth"]*.35), "flat", "drawer", out=[0., 1., 0.]), "top": _place((0., m["top"], .15), "flat", out=[0., 1., 0.])}
    solids = [_box("top", (-half-.05, m["top"]-.04, 0.), (half+.05, m["top"], m["depth"]+.05), kind="panel"), _box("body", (-half-.05, 0., .02), (half+.05, low-.01, m["depth"]+.05), kind="panel"),
              _box("drawer-front", (-half, low, -m["thick"]), (half, high, 0.), object="drawer", kind="panel"),
              _box("drawer-floor", (-half+.01, low, 0.), (half-.01, low+.015, m["depth"]), object="drawer", kind="panel")]
    return dict(parts=parts, anchors=anchors, solids=solids)


def _chair_frame(m, half, deep, high, omit):
    """The seat is the only common load path. All dimensions here are local metres."""
    bottom = high-m["thick"]
    w = min(.038, .18*half, .18*deep)
    if bottom < .001 or w < .001 or "seat" in omit:
        return
    for side, sign in (("a", 1), ("b", -1)):
        x = sign*(half-w)
        for end, z in (("f", deep-w), ("r", w-deep)):
            yield _box("leg-"+end+side, (x-w/2, 0., z-w/2), (x+w/2, bottom, z+w/2), kind="frame")
        if m["backHeight"] and "seat-back" not in omit:
            yield _box("post-"+side, (x-w/2, bottom, -deep-w), (x+w/2, high+.10, -deep), kind="frame")
        rest = "armrest" if sign > 0 else "armrest-far"
        top = m["armrestHeight"]-.04
        if m["armrests"] and rest not in omit and top > bottom+.001 and deep > .025+2*w:
            x = sign*(half+w/2)
            for end, z in (("f", deep-.05-w), ("r", w-deep)):
                yield _box("arm-"+end+side, (x-w/2, bottom, z-w/2), (x+w/2, top, z+w/2), kind="frame")


def chair(m, spec):
    """z 0 is the middle of the seat, its front looks to +z."""
    half, deep, high, size = m["seatWidth"]/2, m["seatDepth"]/2, m["seatHeight"], spec.get("size", 1.)
    anchors = {"ground": _place((0., 0., 0.), "look"), "seat": _place((0., high+.115*size, -.02), "look", yawDegrees=0., pitchDegrees=-6.),
               "seat-edge": _place((half, high, .05), "edge", out=[1., .5, 0.], thumbs=[[0., 0., 1.], [0., 0., 1.]]),
               "seat-edge-far": _place((-half, high, .05), "edge", out=[-1., .5, 0.], thumbs=[[0., 0., 1.], [0., 0., 1.]]), "front": _place((0., high, deep), "look")}
    import motion_rules
    if motion_rules.rule() >= 11:
        import motion_seat_approach
        own = spec.get("anchors", {})
        seat = own.get("seat", {}).get("position", anchors["seat"]["position"])
        for key, place in motion_seat_approach.anchors(seat, m["seatDepth"], high, size).items():
            if "yawDegrees" in own.get(key, {}):
                place.pop("nearHeading", None)
            anchors[key] = _place(grip="look", **place)
    solids = [_box("seat", (-half, high-m["thick"], -deep), (half, high, deep), kind="seat", soft=.02)]
    if m["backHeight"]:
        solids.append(_box("seat-back", (-half, high+.10, -deep-.04), (half, m["backHeight"], -deep), kind="back", soft=.02))
        anchors["back"] = _place((0., m["backHeight"], -deep-.02), "edge", out=[0., 1., 0.], thumbs=[[1., 0., 0.], [-1., 0., 0.]])
    if m["armrests"]:
        for name, s in (("armrest", 1), ("armrest-far", -1)):
            solids.append(_box(name, tuple(min(a, b) for a, b in zip((s*half, 0, 0), (s*(half+.06), 0, 0)))[:1]+(m["armrestHeight"]-.04, -deep),
                               (max(s*half, s*(half+.06)), m["armrestHeight"], deep-.05), kind="panel"))
            anchors[name] = _place((s*(half+.03), m["armrestHeight"], deep-.12), "edge", out=[0., 1., 0.], thumbs=[[0., 0., 1.], [0., 0., 1.]])

    if motion_rules.rule() >= 38 and not spec.get("solids"):
        solids.extend(_chair_frame(m, half, deep, high, spec.get("without", ())))
    return dict(parts={}, anchors=anchors, solids=solids)


def check_ladder(m):
    """Longer than what a request can hold as solids, in one sentence, or None."""
    return None if 1 <= round(m["rungs"]) <= RUNGS else f"rungs {m['rungs']:g} must lie between 1 and {RUNGS}. Take the part of the ladder that is climbed in this take"


def ladder(m, spec):
    """It leans to +z, the climber stands at -z and looks to +z. z 0 is where it stands on the floor."""
    slope, half = math.tan(math.radians(m["leanDegrees"])), m["width"]/2
    count = int(round(m["rungs"]))
    anchors, solids = {"ground": _place((0., 0., 0.), "look")}, []
    for k in range(1, count+1):
        y = m["firstRung"]+(k-1)*m["spacing"]
        z = y*slope
        anchors[f"rung{k}"] = _place((0., y, z), "bar", out=[0., 0., -1.], thumbs=[[-1., 0., 0.], [1., 0., 0.]])
        anchors[f"tread{k}"] = _place((0., y+m["rungRadius"], z), "tread", yawDegrees=0.)
        solids.append(_bar(f"rung{k}", (-half, y, z), (half, y, z), m["rungRadius"], kind="handle"))
    top = m["firstRung"]+(count-1)*m["spacing"]+.15
    for name, s in (("rail", 1), ("rail-far", -1)):
        solids.append(_bar(name, (s*half, 0.02, 0.), (s*half, top, top*slope), .022, kind="handle"))
        anchors[name] = _place((s*half, 1.3, 1.3*slope), "bar", out=[0., 0., -1.], thumbs=[[0., 1., slope], [0., 1., slope]])
    return dict(parts={}, anchors=anchors, solids=solids)


def motorbike(m, spec):
    """It looks to +z. x 0 is its middle, z 0 where the rider sits. It is mounted from the used side."""
    high, size = m["saddleHeight"], spec.get("size", 1.)
    grips = {name: (s*m["gripWidth"]/2, m["gripHeight"], m["gripAhead"]) for name, s in (("grip-near", 1), ("grip-far", -1))}
    anchors = {"ground": _place((0., 0., 0.), "look"), "seat": _place((0., high+.12*size, 0.), "look", yawDegrees=0., pitchDegrees=8.),
               "tank": _place((0., high+.10, m["tankAhead"]), "flat", out=[0., 1., 0.]), "tail": _place((0., m["tailHeight"], -.45), "look"),
               **{name: _place(at, "bar", out=[0., 0., -1.], thumbs=[[-1., .1, 0.], [1., .1, 0.]]) for name, at in grips.items()},
               "peg-near": _place((m["pegWidth"]/2, m["pegHeight"], m["pegAhead"]), "tread", yawDegrees=4.),
               "peg-far": _place((-m["pegWidth"]/2, m["pegHeight"], m["pegAhead"]), "tread", yawDegrees=-4.)}
    half, r, reach = m["saddleWidth"]/2, m["wheelRadius"], m["length"]/2-m["wheelRadius"]
    solids = [_box("saddle", (-half, high-.10, -.42), (half, high, .18), kind="seat", soft=.05), _box("tail", (-.09, high, -.72), (.09, m["tailHeight"], -.44), kind="panel"),
              _box("tank-body", (-.13, high-.10, .18), (.13, high+.09, .50), kind="panel"), _box("engine", (-.17, .28, -.22), (.17, high-.12, .36), kind="panel"),
              *(dict(name=name, shape="cylinder", **{"from": [-.06, r, z], "to": [.06, r, z]}, radius=r, kind="frame") for name, z in (("front-tyre", reach), ("rear-tyre", -reach))),
              _bar("handlebar", grips["grip-near"], grips["grip-far"], .016, kind="handle"),
              *(_bar(name, (s*.17, m["pegHeight"]-.02, m["pegAhead"]+.02), (s*m["pegWidth"]/2+s*.03, m["pegHeight"]-.02, m["pegAhead"]+.02), .015, kind="floor") for name, s in (("peg", 1), ("peg-far", -1)))]
    return dict(parts={}, anchors=anchors, solids=solids)


def custom(m, spec):
    return dict(parts={}, anchors={"ground": _place((0., 0., 0.), "look")}, solids=[])


BUILDERS = dict(vehicle=vehicle, door=door, cabinet=cabinet, drawer=drawer, chair=chair, ladder=ladder, motorbike=motorbike, custom=custom)
