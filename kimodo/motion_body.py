"""A plain figure for a GLB, lofted here over the rest pose of a skeleton. Its shape belongs to this engine, no scanned body is in it.

Every part is a tube: rings along a chain of joints, each ring with its radii and the joints that carry it.
"""
from functools import lru_cache

import numpy as np

# Linear colours, the ones of the review film.
MATERIALS = dict(shell=dict(color=(.83, .86, .79), rough=.45), suit=dict(color=(.025, .46, .48), rough=.6),
                 dark=dict(color=(.021, .05, .08), rough=.35), accent=dict(color=(.96, .19, .038), rough=.5))
FINGERS = dict(Index=.0088, Middle=.0092, Ring=.0087, Pinky=.0077)
UP, LEFT, AHEAD = np.eye(3)[1], np.eye(3)[0], np.eye(3)[2]


def soft(x):
    x = np.clip(x, 0., 1.)
    return x*x*(3-2*x)


class Mesh:
    """Triangles by material. Weights are per ring while a part is made, per vertex afterwards."""

    def __init__(self, joints):
        self.joints, self.parts = joints, {}

    def add(self, material, points, faces, weights):
        # Outside is where the volume grows.
        a, b, c = (points[faces[:, k]] for k in range(3))
        if np.einsum("ij,ij->", a, np.cross(b, c)) < 0:
            faces = faces[:, ::-1]
        normals, way = np.zeros_like(points), np.cross(points[faces[:, 1]]-points[faces[:, 0]], points[faces[:, 2]]-points[faces[:, 0]])
        for k in range(3):
            np.add.at(normals, faces[:, k], way)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        row = self.parts.setdefault(material, dict(points=[], normals=[], faces=[], weights=[], count=0))
        row["points"].append(points)
        row["normals"].append(normals)
        row["weights"].append(weights)
        row["faces"].append(faces+row["count"])
        row["count"] += len(points)

    def tube(self, material, centres, along, side, radii, weights, *, count=16, power=2., caps=(1., 1.)):
        """Rings with rounded ends. radii are across `side` and across the other way; caps say how far an end bulges."""
        centres, radii, weights = np.array(centres, float), np.array([np.broadcast_to(r, 2) for r in radii], float), np.array(weights, float)
        along = np.array(along, float)/np.linalg.norm(along, axis=1, keepdims=True)
        x = side-along*(along @ side)[:, None]
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        y = np.cross(along, x)
        rings = [(c, a, b, d, r, w) for c, a, b, d, r, w in zip(centres, x, y, along, radii, weights)]
        for end, sign in ((0, -1.), (-1, 1.)):
            c, a, b, d, r, w = rings[end]
            bulge = min(r)*caps[end]
            extra = [(c+d*sign*bulge*np.sin(t), a, b, d, r*np.cos(t), w) for t in np.radians((30., 55., 75.))]
            tip = (c+d*sign*bulge, a, b, d, r*0., w)
            rings = [tip, *extra[::-1], *rings] if end == 0 else [*rings, *extra, tip]
        angle = np.arange(count)*2*np.pi/count
        cos, sin = np.cos(angle), np.sin(angle)
        bent = 2/power
        cos, sin = np.sign(cos)*np.abs(cos)**bent, np.sign(sin)*np.abs(sin)**bent
        body = np.array([c+np.outer(cos*r[0], a)+np.outer(sin*r[1], b) for c, a, b, d, r, w in rings[1:-1]])
        n = len(body)
        points = np.concatenate((body.reshape(-1, 3), [rings[0][0], rings[-1][0]]))
        i, k = np.meshgrid(np.arange(n-1), np.arange(count), indexing="ij")
        a, b = (i*count+k).ravel(), (i*count+(k+1) % count).ravel()
        faces = [np.stack((a, b, b+count), 1), np.stack((a, b+count, a+count), 1)]
        k = np.arange(count)
        faces += [np.stack((np.full(count, n*count), (k+1) % count, k), 1),
                  np.stack((np.full(count, n*count+1), (n-1)*count+k, (n-1)*count+(k+1) % count), 1)]
        share = np.array([w for *_, w in rings[1:-1]]).repeat(count, axis=0)
        self.add(material, points, np.concatenate(faces), np.concatenate((share, [rings[0][-1], rings[-1][-1]])))

    def shares(self, rows):
        """One line of weights per ring from [(joint, weight)]."""
        out = np.zeros((len(rows), self.joints))
        for line, row in zip(out, rows):
            for joint, weight in row:
                line[joint] += weight
        return out/out.sum(axis=1, keepdims=True)

    def finish(self):
        """Per material: points, normals, indices, the four joints of a vertex and their weights."""
        done = {}
        for name, row in self.parts.items():
            points, weights = np.concatenate(row["points"]), np.concatenate(row["weights"])
            ids = np.argsort(-weights, axis=1, kind="stable")[:, :4]
            share = np.take_along_axis(weights, ids, 1)
            share[share < 1e-4] = 0.
            ids[share == 0.] = 0
            done[name] = dict(points=points, normals=np.concatenate(row["normals"]), indices=np.concatenate(row["faces"]).ravel(),
                              joints=ids, weights=share/share.sum(axis=1, keepdims=True))
        return done


def limb(mesh, points, owners, side, stations, *, bend=.22, **options):
    """A tube over the joints at `points`. A station is (place along the chain, radii, material): 1.5 is the middle of the second bone.

    owners[k] carries the bone from point k to k+1. Around a joint the skin goes from one to the other. A new material starts a new tube.
    """
    points = np.array(points, float)

    def at(s):
        k = int(np.clip(np.floor(s), 0, len(points)-2))
        return points[k]+(points[k+1]-points[k])*(s-k), points[k+1]-points[k]

    def way(s):
        k = round(s)
        if abs(s-k) < .02 and 0 < k < len(points)-1:
            one, two = (v/np.linalg.norm(v) for v in (points[k]-points[k-1], points[k+1]-points[k]))
            return one+two
        return at(s)[1]

    def carried(s):
        level = sum(float(soft((s-k+bend)/(2*bend))) for k in range(1, len(owners)))
        k = min(int(level), len(owners)-1)
        return [(owners[k], 1-(level-k)), (owners[min(k+1, len(owners)-1)], level-k)]
    group = []
    for i, (s, radii, material) in enumerate(stations):
        group.append((s, radii))
        if i+1 == len(stations) or stations[i+1][2] != material:
            follows = i+1 < len(stations)
            if follows:
                group.append(stations[i+1][:2])
            if len(group) > 1:
                places = [s for s, _ in group]
                mesh.tube(material, [at(s)[0] for s in places], [way(s) for s in places], side, [r for _, r in group],
                          mesh.shares([carried(s) for s in places]), caps=(options.get("start", 1.) if group[0][0] == stations[0][0] else .1,
                                                                          .1 if follows else options.get("end", 1.)),
                          count=options.get("count", 18), power=options.get("power", 2.))
            group = []


def head(mesh, centre, radii, shares, chin=.2):
    """An egg with a visor, so that anyone sees at once where it looks."""
    up = np.radians(np.linspace(-90, 90, 17)[1:-1])
    rings = [(centre+UP*radii[1]*np.sin(t)+AHEAD*radii[2]*.10*max(0., -np.sin(t)),
              radii[[0, 2]]*np.cos(t)*(1-chin*max(0., -np.sin(t))**2)) for t in up]
    mesh.tube("shell", [c for c, _ in rings], [UP]*len(rings), LEFT, [r for _, r in rings], mesh.shares([shares]*len(rings)), count=28, caps=(.1, .1))
    side, high = np.meshgrid(np.radians(np.linspace(-66, 66, 17)), np.radians(np.linspace(-13, 22, 7)))
    edge = (np.abs(np.linspace(-1, 1, 17))[None] > .99) | (np.abs(np.linspace(-1, 1, 7))[:, None] > .99)
    out = np.where(edge, .97, 1.035)
    points = centre+np.stack((radii[0]*np.sin(side)*np.cos(high)*out, radii[1]*np.sin(high), radii[2]*np.cos(side)*np.cos(high)*out), -1)
    i, k = np.meshgrid(np.arange(6), np.arange(16), indexing="ij")
    a = (i*17+k).ravel()
    faces = np.concatenate((np.stack((a, a+1, a+18), 1), np.stack((a, a+18, a+17), 1)))
    # Measured from the middle of the head, where the way out of this open patch is plain.
    mesh.add("dark", points.reshape(-1, 3)-centre, faces, mesh.shares([shares]*points[..., 0].size))
    mesh.parts["dark"]["points"][-1] += centre


def spine_shares(mesh, heights, ids, pivots, reach=.035):
    """Which vertebra carries a height of the trunk: every joint takes over around its own height."""
    rows = []
    for y in heights:
        level = sum(float(soft((y-p+reach)/(2*reach))) for p in pivots[1:])
        k = min(int(level), len(ids)-1)
        rows.append([(ids[k], 1-(level-k)), (ids[min(k+1, len(ids)-1)], level-k)])
    return mesh.shares(rows)


def shoe(mesh, ankle, toe, tip, owners, floor, size):
    """An upper and a sole. Both bend at the ball of the foot."""
    flat = (tip-ankle)*[1., 0., 1.]
    long = float(np.linalg.norm(flat))
    flat, ball = flat/long, float((toe-ankle) @ (flat/long))
    side = np.cross(UP, flat)
    base = ankle*[1., 0., 1.]
    rows = ((-.052, .030, .058), (-.03, .034, .070), (.02, .036, .074), (.45*ball+.01, .040, .058), (.8*ball, .046, .045), (ball+.02, .046, .037),
            (long-.012, .040, .028))
    places = [z*size if z < 0 else z for z, _, _ in rows]
    carried = mesh.shares([[(owners[0], 1-w), (owners[1], w)] for w in (float(soft((z-ball+.03*size)/(.05*size))) for z in places)])
    mesh.tube("dark", [base+flat*z+UP*(floor+(.012+h/2)*size) for z, (_, _, h) in zip(places, rows)], [flat]*len(rows), side,
              [(w*size, h/2*size) for _, w, h in rows], carried, count=20, power=2.6, caps=(.5, .5))
    mesh.tube("accent", [base+flat*z+UP*(floor+.008*size) for z in places], [flat]*len(rows), side,
              [((w+.004)*size, .008*size) for _, w, _ in rows], carried, count=20, power=3., caps=(1.6, 1.6))


def hand(mesh, at, has, side):
    """The palm with its fingers, or a mitten where the skeleton has none."""
    name = side+"Hand"
    wrist, owner = at(name), has(name)
    if has(name+"Index2") is None:
        end = has(name+"MiddleEnd")
        far = at(name+"MiddleEnd")-wrist if end is not None else (wrist-at(side+"ForeArm"))*.62
        long = np.linalg.norm(far)
        across = np.cross(far/long, UP)
        rows = [(.0, .024, .020), (.18, .036, .017), (.5, .041, .014), (.75, .036, .011), (.95, .024, .008)]
        mesh.tube("shell", [wrist+far*s for s, _, _ in rows], [far]*5, across, [(a, b) for _, a, b in rows], mesh.shares([[(owner, 1.)]]*5), power=2.5)
        tip = at(name+"ThumbEnd") if has(name+"ThumbEnd") is not None else wrist+far*.62+AHEAD*.055-UP*.02
        mesh.tube("shell", [wrist+far*.12+AHEAD*.012, wrist+far*.3+(tip-wrist-far*.3)*.55, tip], [tip-wrist]*3, UP, [.014, .013, .009],
                  mesh.shares([[(owner, 1.)]]*3), count=12)
        return
    knuckles = np.array([at(f"{name}{finger}2") for finger in FINGERS])
    middle, far = knuckles.mean(axis=0), knuckles.mean(axis=0)-wrist
    across = knuckles[0]-knuckles[-1]
    half = np.linalg.norm(across)/2
    rows = [(.0, .024, .021), (.25, half*.95, .019), (.6, half+.006, .0165), (.93, half+.0075, .0125), (1.03, half+.004, .009)]
    lift = lambda s: (middle*[0., 1., 1.]-wrist*[0., 1., 1.])*min(1., s*1.6)+wrist*[0., 1., 1.]+(wrist+far*s)*[1., 0., 0.]  # noqa: E731
    mesh.tube("shell", [lift(s) for s, _, _ in rows], [far]*len(rows), across, [(a, b) for _, a, b in rows],
              mesh.shares([[(owner, 1.)]]*len(rows)), count=18, power=2.6, caps=(.4, .8))
    for finger, r in FINGERS.items():
        ids = [f"{name}{finger}{k}" for k in (1, 2, 3, 4, "End")]
        limb(mesh, [at(i) for i in ids], [has(i) for i in ids[:4]], UP, [
            (.72, r, "shell"), (.95, r*1.04, "shell"), (1.05, r*1.04, "shell"), (1.5, r*.97, "shell"), (1.9, r, "shell"), (2.1, r*.98, "shell"),
            (2.5, r*.9, "shell"), (2.88, r*.92, "shell"), (3.12, r*.9, "shell"), (3.6, r*.84, "shell"), (3.85, r*.74, "shell")], bend=.15, count=10)
    ids = [f"{name}Thumb{k}" for k in (1, 2, 3, "End")]
    limb(mesh, [at(i) for i in ids], [has(i) for i in ids[:3]], UP, [
        (-.1, .0135, "shell"), (.45, .0145, "shell"), (.9, .0118, "shell"), (1.1, .0114, "shell"), (1.5, .0106, "shell"), (1.9, .0108, "shell"),
        (2.1, .0106, "shell"), (2.6, .0098, "shell"), (2.85, .008, "shell")], bend=.15, count=10)


def figure(rig):
    """A person for the SOMA skeletons and SMPL-X."""
    names, rest = rig.get("alias", rig["names"]), rig["rest"]
    mesh, at = Mesh(len(names)), lambda name: rest[names.index(name)]
    has = lambda name: names.index(name) if name in names else None  # noqa: E731
    hips, chest, neck, top = at("Hips"), at("Chest"), at("Neck1"), at("Head")
    line = (at("LeftLeg")+at("RightLeg"))/2
    # The trunk by its height, from the crotch to the shoulders. Skeletons differ in where their spine joints lie, not in their build.
    share = np.array((-.13, -.06, .02, .12, .22, .33, .44, .55, .67, .78, .88, .955, 1.02))
    wide = np.array((.075, .135, .158, .160, .146, .133, .134, .144, .157, .163, .148, .098, .055))
    deep = np.array((.075, .100, .108, .107, .100, .093, .095, .102, .109, .108, .092, .068, .055))
    middle = np.array([line+(neck-line)*s for s in share])
    middle[:, 2] = np.interp(share, (0., .25, .7, 1.), (line[2]-.018, line[2]-.012, max(chest[2], -.02)+.006, neck[2]+.004))
    ids = [names.index(n) for n in ("Hips", "Spine1", "Spine2", "Chest")]
    pivots = [rest[i][1] for i in ids]
    mesh.tube("suit", middle, [UP]*len(share), LEFT, np.stack((wide, deep), 1), spine_shares(mesh, middle[:, 1], ids, pivots), count=32, power=2.35, caps=(.6, .3))
    # The belt tells a turn of the hips from one of the chest.
    belt = [2.6, 3.0]
    mesh.tube("dark", [middle[2]+(middle[3]-middle[2])*(k-2) for k in belt], [UP]*2, LEFT, [np.array((np.interp(k, range(13), wide), np.interp(k, range(13), deep)))*1.03 for k in belt],
              mesh.shares([[(ids[0], 1.)]]*2), count=32, power=2.35, caps=(.05, .05))
    chain = [neck, at("Neck2"), top] if has("Neck2") is not None else [neck, top]
    owners = [has("Neck1"), has("Neck2")] if len(chain) == 3 else [has("Neck1")]
    last = len(chain)-1
    limb(mesh, [*chain, top+UP*.06], [*owners, has("Head")], LEFT, [(-.35, (.060, .056), "shell"), (.2, (.052, .052), "shell"), (last*.6, (.047, .049), "shell"), (last+.3, (.046, .050), "shell")],
         start=.2, end=.2, count=20)
    # Skeletons put the head joint at different heights, so the skull is measured from the neck.
    skull = np.array([top[0], neck[1]+.202, top[2]-.004])
    head(mesh, skull, np.array([.079, .117, .099]), [(has("Head"), 1.)])
    for side in ("Left", "Right"):
        arm = [at(side+n) for n in ("Arm", "ForeArm", "Hand")]
        across = arm[0]*[1., 0., 0.]
        yoke = [neck+across*.25-UP*.026, neck*.45+arm[0]*.55-UP*.004, arm[0]-UP*.004]
        mesh.tube("suit", yoke, [across]*3, UP, [(.050, .062), (.050, .059), (.046, .052)],
                  mesh.shares([[(has("Chest"), 1.)], [(has("Chest"), .4), (has(side+"Shoulder"), .6)], [(has(side+"Shoulder"), .5), (has(side+"Arm"), .5)]]), count=20)
        limb(mesh, arm, [has(side+"Arm"), has(side+"ForeArm")], UP, [
            (0., (.052, .054), "suit"), (.12, (.053, .055), "suit"), (.3, .051, "suit"), (.5, .048, "suit"), (.54, .0475, "shell"), (.75, .0435, "shell"), (.93, .041, "dark"), (1., .0415, "dark"),
            (1.07, .042, "shell"), (1.22, .0435, "shell"), (1.5, .038, "shell"), (1.8, .030, "shell"), (1.9, .0285, "accent"), (1.96, .028, "accent"), (1.99, .027, "accent")], start=.62)
        hand(mesh, at, has, side)
        leg = [at(side+n) for n in ("Leg", "Shin", "Foot")]
        limb(mesh, leg, [has(side+"Leg"), has(side+"Shin")], AHEAD, [
            (-.02, (.092, .082), "suit"), (.12, (.092, .083), "suit"), (.35, (.082, .075), "suit"), (.62, (.069, .063), "suit"), (.86, (.057, .054), "suit"), (.93, (.056, .053), "dark"),
            (1., (.056, .053), "dark"), (1.07, (.054, .052), "shell"), (1.25, (.056, .054), "shell"), (1.5, (.050, .048), "shell"), (1.8, (.037, .036), "shell"),
            (1.94, (.033, .033), "shell")], bend=.13, end=.4)
        ankle, toe = at(side+"Foot"), at(side+"ToeBase")
        flat = (toe-ankle)*[1., 0., 1.]
        shoe(mesh, ankle, toe, toe+flat/np.linalg.norm(flat)*.075, (has(side+"Foot"), has(side+"ToeBase")), min(ankle[1]-.071, toe[1]-.018), 1.)
    return mesh.finish()


def robot(rig):
    """The G1: plain housings in the measures of the robot."""
    names, rest = rig["names"], rig["rest"]
    mesh, at = Mesh(len(names)), lambda name: rest[names.index(name)]
    has = names.index
    chest = has("waist_pitch_skel")
    solid = lambda joint, count: mesh.shares([[(joint, 1.)]]*count)  # noqa: E731
    mesh.tube("dark", [UP*-.10, UP*-.06, UP*0., UP*.03], [UP]*4, LEFT, [(.055, .055), (.085, .068), (.080, .064), (.060, .055)], solid(0, 4), count=24, power=3., caps=(.4, .3))
    rows = ((.045, .062, .058), (.10, .078, .068), (.17, .098, .080), (.24, .106, .084), (.30, .092, .074), (.33, .055, .055))
    mesh.tube("shell", [UP*y+AHEAD*.004 for y, _, _ in rows], [UP]*6, LEFT, [r[1:] for r in rows], solid(chest, 6), count=28, power=3.2, caps=(.4, .3))
    mesh.tube("accent", [UP*.115, UP*.13], [UP]*2, LEFT, [(.086, .075), (.090, .077)], solid(chest, 2), count=28, power=3.2, caps=(.05, .05))
    mesh.tube("dark", [UP*.32, UP*.38], [UP]*2, LEFT, [.034, .034], solid(chest, 2))
    head(mesh, np.array([0., .440, .012]), np.array([.062, .086, .074]), [(chest, 1.)], chin=.1)
    for side in ("left", "right"):
        def bone(first, last, radii, material, start=0., end=1.):
            a, b = at(f"{side}_{first}_skel"), at(f"{side}_{last}_skel")
            places = np.linspace(start, end, 5)
            sizes = np.interp(places, (start, end), radii)
            mesh.tube(material, [a+(b-a)*s for s in places], [b-a]*5, LEFT if abs(b-a)[0] < np.linalg.norm(b-a)*.7 else UP, sizes,  # noqa: B023
                      solid(has(f"{side}_{first}_skel"), 5), power=2.6)
        bone("hip_pitch", "hip_roll", (.045, .048), "dark")
        bone("hip_roll", "hip_yaw", (.052, .054), "shell")
        bone("hip_yaw", "knee", (.056, .046), "shell", -.1, .85)
        bone("knee", "ankle_pitch", (.046, .030), "dark", 0., .12)
        bone("knee", "ankle_pitch", (.044, .028), "shell", .14, .95)
        ankle, toe = at(side+"_ankle_roll_skel"), at(side+"_toe_base")
        shoe(mesh, ankle, toe-AHEAD*.03, toe+AHEAD*.025, (has(side+"_ankle_roll_skel"), has(side+"_toe_base")), toe[1]-.006, .72)
        bone("shoulder_pitch", "shoulder_roll", (.046, .046), "dark", -.3)
        bone("shoulder_roll", "shoulder_yaw", (.046, .040), "shell", .1)
        bone("shoulder_yaw", "elbow", (.039, .036), "dark", .1)
        bone("elbow", "wrist_roll", (.037, .034), "shell", .1)
        bone("wrist_roll", "wrist_yaw", (.031, .029), "shell", .1)
        bone("wrist_yaw", "hand_roll", (.026, .030), "accent", .1, .25)
        bone("wrist_yaw", "hand_roll", (.030, .022), "dark", .3, .95)
    return mesh.finish()


@lru_cache(maxsize=8)
def _built(joints):
    from motion_take import rigs
    rig = rigs()[joints]
    return robot(rig) if rig["name"].startswith("g1") else figure(rig)


def build(rig, size=1.):
    """The parts of the body by material, in the size of the character."""
    parts = _built(len(rig["names"]))
    return {name: dict(row, points=row["points"]*size) for name, row in parts.items()}
