"""A simple face for the figure of a GLB: two eyes, brows and a mouth whose morph targets have the ARKit names of face.json.

It shows what the face of a take does, and it carries the curves by name into every program that knows morph targets. A character of
its own brings its own face: give its shapes the same names, or link them to the curves of this one.
"""
import numpy as np

_SIDES = ("Left", "Right")
TARGETS = tuple([name+side for name in ("eyeBlink", "eyeLookDown", "eyeLookIn", "eyeLookOut", "eyeLookUp", "eyeWide") for side in _SIDES] +
                ["browInnerUp", "jawOpen", "mouthFunnel", "mouthPucker"] + [name+side for name in ("mouthLowerDown", "mouthPress", "mouthSmile", "mouthStretch", "mouthUpperUp") for side in _SIDES] +
                ["mouthRollLower", "mouthRollUpper", "tongueOut"])
RADII = np.array([.079, .117, .099])           # of the skull in motion_body
EYE, MOUTH, BROW = (.031, .010, .0115, .0165), (0., -.060, .021, .0024), (.031, .059, .017, .0032)     # x, y, half width, half height
COLORS = dict(eyes=((.80, .95, 1.), .25), lips=((.021, .05, .08), .4))


def _disc(x, y, wide, high, around=20):
    """An oval as flat points around its middle, and its triangles."""
    turn = np.arange(around)*2*np.pi/around
    points = np.concatenate(([[x, y]], np.stack((x+wide*np.cos(turn), y+high*np.sin(turn)), axis=1)))
    k = np.arange(around)
    return points, np.stack((0*k, k+1, (k+1) % around+1), axis=1)


def _on_head(flat, lift):
    """Flat places before the face, laid onto the skull."""
    x, y = flat[:, 0], flat[:, 1]
    low = np.maximum(0., -y/RADII[1])
    level = np.sqrt(np.maximum(1.-(y/RADII[1])**2, .05))
    wide, deep = (RADII[k]*level*(1.-.2*low**2) for k in (0, 2))
    return np.stack((x, y, RADII[2]*.10*low+deep*np.sqrt(np.maximum(1.-(x/wide)**2, .02))*lift+.002), axis=1)


def _moved(name, flat, part, side):
    """Where the points of one part go when a channel is at 1."""
    out, mine = flat.copy(), side is None or not name.endswith(_SIDES) or name.endswith(side)
    if part == "eye" and mine:
        x, y, _, _ = EYE
        middle = np.array([x if side == "Left" else -x, y])
        away = 1. if side == "Left" else -1.
        if name.startswith("eyeBlink"):
            out[:, 1] = y-.007+(flat[:, 1]-y)*.07
        elif name.startswith("eyeWide"):
            out = middle+(flat-middle)*[1.05, 1.25]
        elif name.startswith("eyeLook"):
            out = flat+{"Down": (0., -.009), "Up": (0., .009), "In": (-.011*away, 0.), "Out": (.011*away, 0.)}[name[7:-len(side)]]
    elif part == "brow" and name == "browInnerUp":
        inner = np.clip((BROW[0]+BROW[2]-np.abs(flat[:, 0]))/(2*BROW[2]), 0., 1.)
        out[:, 1] += .003+.010*inner
    elif part == "mouth":
        x, y, wide, _ = MOUTH
        across, up = (flat[:, 0]-x)/wide, flat[:, 1]-y
        round_, half = np.sqrt(np.maximum(1.-across**2, 0.)), np.clip(.5+across*(1.5 if name.endswith("Left") else -1.5), 0., 1.)
        lower, upper = (up < -1e-6)*round_, (up > 1e-6)*round_
        kind = name[:-len("Left")] if name.endswith("Left") else name[:-len("Right")] if name.endswith("Right") else name
        out[:, 1] += dict(jawOpen=-.030*lower+.003*upper, mouthFunnel=-.007*lower+.007*upper, mouthPucker=-.004*lower+.004*upper, mouthLowerDown=-.006*lower*half, mouthUpperUp=.005*upper*half,
                          mouthPress=-.5*up*half, mouthRollLower=-.6*up*(up < 0), mouthRollUpper=-.6*up*(up > 0), mouthSmile=.008*np.abs(across)**2*half, tongueOut=-.004*lower).get(kind, 0.)
        out[:, 0] += dict(mouthFunnel=-.40*across*wide, mouthPucker=-.55*across*wide, mouthSmile=.005*across*half, mouthStretch=.008*across*half).get(kind, 0.)
    return out


def build(rig, size):
    """Two parts, eyes and lips: points, normals, indices, joints and weights as those of the figure, and one row of offsets for every target."""
    names, rest = rig.get("alias", rig["names"]), rig["rest"]/size
    if "Head" not in names or "Neck1" not in names:
        return {}
    top, neck, joint = rest[names.index("Head")], rest[names.index("Neck1")], names.index("Head")
    centre, done = np.array([top[0], neck[1]+.202, top[2]-.004]), {}
    x, y, wide, high = EYE
    bx, by, bw, bh = BROW
    rows = dict(eyes=[("eye", side, _disc(sign*x, y, wide, high), 1.055) for side, sign in (("Left", 1.), ("Right", -1.))],
                lips=[("mouth", None, _disc(*MOUTH, around=28), 1.01)]+[("brow", side, _disc(sign*bx, by, bw, bh), 1.02) for side, sign in (("Left", 1.), ("Right", -1.))])
    for name, group in rows.items():
        points, faces, offsets, count = [], [], [], 0
        for part, side, (flat, triangles), lift in group:
            here = _on_head(flat, lift)
            points.append(here)
            faces.append(triangles+count)
            offsets.append(np.stack([_on_head(_moved(target, flat, part, side), lift)-here for target in TARGETS]))
            count += len(flat)
        points = np.concatenate(points)
        normals = points/RADII**2
        joints, weights = np.zeros((len(points), 4), int), np.zeros((len(points), 4))
        joints[:, 0], weights[:, 0] = joint, 1.
        done[name] = dict(points=(centre+points)*size, normals=normals/np.linalg.norm(normals, axis=1, keepdims=True), indices=np.concatenate(faces).ravel(), joints=joints, weights=weights,
                          offsets=np.concatenate(offsets, axis=1)*size)
    return done


def weights(channels, frames):
    """(frames, targets) for the animation. A channel that the take does not have rests at 0."""
    out = np.zeros((frames, len(TARGETS)))
    for k, name in enumerate(TARGETS):
        if name in channels:
            out[:, k] = channels[name]
    return out
