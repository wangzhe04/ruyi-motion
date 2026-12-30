"""Optional support for the free hand and a rigid sliding pad. All poses remain editable."""
from copy import deepcopy
import math


def _rest(row, body, radius, lift=0.):
    # The planted knee travels in an arc along Z. Follow its outer slope toward the thigh.
    pelvis = row["pelvis"]
    angle = math.radians(31.)
    x = .106+radius*math.cos(angle)
    y = .480+radius*math.sin(angle)+lift
    z = pelvis["position"][2]+.412-.0019*pelvis["yawDegrees"]
    row["leftHand"].update(position=[x, y, z], swivelDegrees=-15.+6.*body, wristDegrees=-36., wristSideDegrees=5.)


def sweep(row, body, push):
    """Move the free hand with the loaded thigh. Compensate for the varying surface under the heel of the palm."""
    z = row["pelvis"]["position"][2]
    _rest(row, body, .07315+.0004*body-.0002*push-.075*z)


def follow(rows, start, end):
    """Unload the arm before standing. Rotate and lift the chest without pulling the working palm up."""
    for row in rows:
        off = max(start-row["frame"], row["frame"]-end)
        if off > 40:
            continue
        left = row["leftHand"]
        if off >= 31:
            left.update(position=[.304, .604, .396], wristDegrees=0., swivelDegrees=1.)
        elif off >= 20:
            left.update(position=[.241, .586, .445], wristDegrees=-13., swivelDegrees=-6.)
        elif off >= 9:
            left.update(position=[.191, .542, .436], wristDegrees=-26., swivelDegrees=-9.)
        elif off > 0:
            _rest(row, .7, .080, .001)
        weight = min(1., max(0., 1.-off/30.))
        if not weight:
            continue
        row["spine"]["leanDegrees"] -= 7.5*weight
        row["spine"]["sideDegrees"] -= 5.*weight
        upper = row["shoulders"]
        upper["left"]["forwardDegrees"] -= 24.*weight
        upper["left"]["raiseDegrees"] = -9.*weight
        upper["right"]["forwardDegrees"] = min(30., upper["right"]["forwardDegrees"]+2.*weight)
        upper["right"]["raiseDegrees"] += 6.*weight
        row["head"]["lookAt"][1] += .145*weight
        row["rightHand"]["swivelDegrees"] += 2.*weight
        row["rightHand"]["position"][2] -= .018*weight


def pad(args, first, end):
    """Place a level pad under the palm and stop it before lifting the hand. Dimensions follow the performer."""
    rows, last, scale = args["poses"], args["frames"]-1, args["characterScale"]
    height = .012*scale
    # Reserve a short rest inside the existing recovery. The end of the sweep stays on its original frame.
    release = end+5
    for i, row in enumerate(rows):
        f = row["frame"]
        if first-10 <= f <= end+10:
            row["rightHand"]["position"][1] += height
        if f == first:
            x, _, z = row["rightHand"]["position"]
        if f == end:
            stop = i
        if f > end:
            row["frame"] = release+round((f-end)*(last-release)/(last-end))
    rows.insert(stop+1, dict(deepcopy(rows[stop]), frame=release))
    # hangs preserves the vertical axis while allowing yaw. Check actual support separately.
    hold = dict(joint="right-hand", startFrame=first, endFrame=release)
    args["objects"] = [dict(name="pad", origin=[x, height, z], held=[dict(hold, hangs=True)])]
    args["obstacles"] = [dict(name="padSurface", object="pad",
                              boxMin=[x-.083*scale, 0., z-.079*scale], boxMax=[x+.083*scale, height, z+.127*scale])]
    whole = dict(surface="ground", startFrame=0, endFrame=last+1)
    args["taskChecks"] = dict(holds=[dict(hold, object="pad")], touches=[dict(hold, object="pad", toleranceMetres=.005)],
                              supports=[dict(whole, object="pad")])
    palm = args["surfaceChecks"][0]
    palm.pop("support", None)
    palm.update(surface="padSurface", face="top")
    args["surfaceChecks"].append(dict(whole, solid="padSurface"))
