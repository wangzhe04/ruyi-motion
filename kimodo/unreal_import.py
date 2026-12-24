"""Run this script in UE 5.5 or 5.9 with one Manny/Quinn skeletal mesh selected.
The adjacent JSON is data only. No project script, remote server or pip packages required.
"""
import json
import math
from pathlib import Path

IDENTITY = (0., 0., 0., 1.)
ZERO = (0., 0., 0.)
# An arm neither locks straight nor folds flat. Before it is straight the shoulder blade comes along, then the back.
STRAIGHT, FOLDED, EASY = .995, .27, .93
SHRUG, STOOP = math.radians(20), math.radians(12)
REACHED = .02                                 # metres a palm may miss its place
# Centimetres on a body of the size of the master. Skin gives way a little: what lies deeper than the first number is moved
# out, so that nothing lies deeper than the second.
HAND_GIVES, FOREARM_GIVES = (.4, 1.), (.6, 1.4)
TRUNK_STEP, HAND_STEP, SPREAD, CUBE = 3.5, 2., 2., 6.   # distance of the skin points that are kept, how far they decide together, cubes to find them


def add(a, b):
    return tuple(x+y for x, y in zip(a, b))


def sub(a, b):
    return tuple(x-y for x, y in zip(a, b))


def scale(a, k):
    return tuple(x*k for x in a)


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def unit(a):
    s = math.sqrt(dot(a, a))
    if not math.isfinite(s) or s < 1e-8:
        raise ValueError("Degenerate direction or rotation")
    return scale(a, 1/s)


def cross(a, b):
    x, y, z = a
    u, v, w = b
    return (y*w-z*v, z*u-x*w, x*v-y*u)


def inv(q):
    return (-q[0], -q[1], -q[2], q[3])


def mul(a, b):
    x, y, z, w = a
    i, j, k, v = b
    return (w*i+x*v+y*k-z*j, w*j-x*k+y*v+z*i, w*k+x*j-y*i+z*v, w*v-x*i-y*j-z*k)


def apply(q, v):
    return mul(mul(q, (*v, 0.)), inv(q))[:3]


def blend(a, b, weight):
    if dot(a, b) < 0:
        b = scale(b, -1.)
    return unit(add(scale(a, 1-weight), scale(b, weight)))


def swing(a, b):
    a, b = unit(a), unit(b)
    if dot(a, b) < -.999999:
        return (*unit(cross(a, (0, 0, 1) if abs(a[2]) < .9 else (1, 0, 0))), 0.)
    return unit((*cross(a, b), 1+dot(a, b)))


def yaw(radians):
    return (0., 0., math.sin(radians/2), math.cos(radians/2))


def unwrapped(angle, previous):
    return previous + math.remainder(angle-previous, 2*math.pi)


def headings(turns):
    """Where the body faces in every frame, in radians about the vertical, from the rotations of the hips.

    A body that is upside down in a roll faces nowhere. There the heading goes over from before to after, or the actor whirls round once in a few
    frames. The hips are placed against it, so no pose changes. As motion_glb.heading, without NumPy and without its calm curve."""
    sure, last = [], 0.
    for frame, (_, _, z, w) in enumerate(turns):
        if math.hypot(z, w) > .5:
            last = unwrapped(2*math.atan2(z, w), last)
            sure.append((frame, last))
    if not sure:
        return [0.]*len(turns)
    result = [sure[0][1]]*sure[0][0]+[sure[0][1]]
    for (a, one), (b, two) in zip(sure, sure[1:]):
        result += [one+(two-one)*(k-a)/(b-a) for k in range(a+1, b+1)]
    return result+[sure[-1][1]]*(len(turns)-len(result))


def wound(angles):
    """The twist of a joint over time, given between -pi and pi, without a jump where it passes half a turn and comes back.

    A joint has no second turn. When it goes on to the other side it counts from there, so that a few bad frames do not leave a whole turn in the
    rest of the clip: a twist bone takes a part of this angle, and a part of a whole turn wrings the skin. As motion_edit.wound, without NumPy."""
    result, first = list(angles), None
    for i, angle in enumerate((*angles, 0.)):
        if abs(angle) > math.pi/2 and i < len(angles):
            if first is None:
                first = i
            else:
                result[i] = unwrapped(angle, result[i-1])
        elif first is not None:
            # Where the last passage was, if it ends on the other side.
            beyond = [abs(result[k]-angles[k]) > 1. for k in range(first, i)]
            if beyond[-1]:
                last = first+max(k for k in range(len(beyond)) if k == 0 or not beyond[k-1])
                result[last:i] = angles[last:i]
            first = None
    return result


def reference(mesh):
    import unreal as ue
    component = ue.SkeletalMeshComponent()
    component.set_skeletal_mesh_asset(mesh)
    local, world = {}, {None: (ZERO, IDENTITY)}
    for index in range(component.get_num_bones()):
        name = component.get_bone_name(index)
        parent = str(component.get_parent_bone(name)) if index else None
        transform = component.get_ref_pose_transform(index)
        if max(abs(x-1) for x in transform.scale3d.to_tuple()) > .001:
            raise ValueError("Expected unit-scale bones")
        p, q = transform.translation.to_tuple(), unit(transform.rotation.to_tuple())
        local[str(name)] = (parent, p, q)
        origin, rotation = world[parent]
        world[str(name)] = add(origin, apply(rotation, p)), mul(rotation, q)
    return local, world


def skin_of(mesh, local, bind, cm):
    """The skin points of a mesh in the editor, or None where this editor cannot tell them.

    Geometry Script belongs to the engine and is loaded with its modeling tools. Nobody has to switch it on for this.
    """
    import unreal as ue
    if not all(hasattr(ue, "GeometryScript_"+name) for name in ("AssetUtils", "MeshQueries", "Normals", "BoneWeights", "List")):
        return None

    def only(result, kind):
        return next(v for v in (result if isinstance(result, tuple) else (result,)) if isinstance(v, kind))

    def vectors(result):
        values = ue.GeometryScript_List.convert_vector_list_to_array(only(result, ue.GeometryScriptVectorList))
        return [v.to_tuple() for v in only(values, ue.Array)]
    try:
        shape, weights = ue.DynamicMesh(), ue.GeometryScript_BoneWeights
        ue.GeometryScript_AssetUtils.copy_mesh_from_skeletal_mesh(
            mesh, shape, ue.GeometryScriptCopyMeshFromAssetOptions(), ue.GeometryScriptMeshReadLOD())
        places = vectors(ue.GeometryScript_MeshQueries.get_all_vertex_positions(shape, False))
        normals = vectors(ue.GeometryScript_Normals.get_mesh_per_vertex_normals(shape))
        names = [str(bone.get_editor_property("name")) for bone in only(weights.get_all_bones_info(shape), ue.Array)]
        if not places or len(places) != len(normals):
            return None
        # One point of each small cube is enough, and asking for the bones takes longest.
        near = {}
        for i, p in enumerate(places):
            near.setdefault(tuple(math.floor(x/(.7*cm)) for x in p), i)
        vertices = ((places[i], normals[i], [(names[row.bone_index], row.weight) for row in only(
            weights.get_vertex_bone_weights(shape, i), ue.Array)]) for i in near.values())
        return samples(vertices, {name: row[0] for name, row in local.items()}, PARTS, cm, {name: row[0] for name, row in bind.items()})
    except Exception as error:  # An editor of another version may name or answer these otherwise.
        ue.log_warning(f"Ruyi Motion Engine: the skin of {mesh.get_name()} cannot be read ({error}). Hands follow the bones alone.")
        return None


def proportion(bind, ref):
    """How much longer the legs of the target are. Travel and height are multiplied by it."""
    return (bind["pelvis"][0][2] - bind["foot_l"][0][2]) / (ref["Hips"][2] - ref["LeftFoot"][2])


def facing(bind):
    left = sub(bind["thigh_l"][0], bind["thigh_r"][0])
    return yaw(math.atan2(left[1], left[0]))


def middle(bind, a, b):
    return scale(add(bind[a][0], bind[b][0]), .5)


def arm_goals(row, bind, names, turn, base, ratio, grown, back):
    """One arm, and where its palm belongs while it touches or holds something or rests on the body.

    Joint angles alone leave it beside that, because this character has other arms, shoulders and another back. A place in
    the scene is the palm of the master in the size of this character, seen from the actor. A place on the body is the same
    spot of the body, measured by the length from hips to shoulders. bind has position and rotation of each bone, names are
    the hips, the spine, clavicle, upper and lower arm and hand, and both thighs and upper arms.
    """
    hips, spine, bones, hand, thighs, shoulders = names

    def seen(bone, point):
        return apply(inv(bind[bone][1]), sub(point, bind[bone][0]))
    chain = [*spine, *bones, hand]
    links = [seen(a, bind[b][0]) for a, b in zip(chain, chain[1:])]
    upper, lower = bones[1:]
    line = unit(sub(bind[hand][0], bind[upper][0]))
    fold = sub(bind[lower][0], bind[upper][0])
    fold = sub(fold, scale(line, dot(fold, line)))
    fold = unit(fold if size(fold) > .002*size(links[-1]) else back)
    arm = dict(hips=hips, spine=spine, bones=bones, hand=hand, back=links[:len(spine)], offsets=links[len(spine):],
               palm=apply(inv(base), scale(apply(turn, row["palmCm"]), grown)), hinge=apply(inv(bind[upper][1]), fold))
    if "weight" in row:
        arm["scene"] = dict(weights=row["weight"], goals=[scale(apply(turn, p), ratio) for p in row["goalCm"]])
    if "body" in row:
        body, low, high = row["body"], middle(bind, *thighs), middle(bind, *shoulders)
        grown = size(sub(high, low))/body["trunkCm"]
        arm["body"] = dict(weights=body["weight"], chest=body["chest"], lift={}, turn={}, spots=[
            tuple(seen(bone, add(centre, scale(apply(turn, p), grown))) for bone, centre, p in ((hips, low, a), (spine[-1], high, b)))
            for a, b in zip(body["hipsCm"], body["chestCm"])])
        if body.get("found"):
            arm["body"]["found"] = True
        if "clearCm" in body:
            arm["body"].update(clear=[ratio*v for v in body["clearCm"]], rests=body["rests"])
    return arm


def nearest(point, segments):
    """The point of these lines that is closest."""
    best = None
    for a, b in segments:
        line, way = sub(b, a), sub(point, a)
        at = add(a, scale(line, within(dot(way, line)/max(dot(line, line), 1e-12), 0., 1.)))
        away = math.dist(point, at)
        if best is None or away < best[0]:
            best = away, at
    return best[1]


def outermost(rows):
    """Without what lies under another layer: a body under a shirt, a shirt under a coat."""
    cubes, edge = {}, 6.
    for row in rows:
        cubes.setdefault(tuple(math.floor(x/edge) for x in row[1]), []).append(row)

    def covered(row):
        i, j, k = (math.floor(x/edge) for x in row[1])
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                for c in (-1, 0, 1):
                    for other in cubes.get((i+a, j+b, k+c), ()):
                        way = sub(other[1], row[1])
                        out = dot(way, row[2])
                        if 1. < out < edge and dot(other[2], row[2]) > .5 and size(sub(way, scale(row[2], out))) < min(2.5, out/.6):
                            return True
        return False
    return [row for row in rows if not covered(row)]


def samples(vertices, parents, parts, cm, at=None):
    """The skin points that say where the trunk, the hands and the forearms end: [part, place, way out, [[bone, share]]].

    vertices are place, way out and shares by bone in the rest pose. parts tells the part of some bones, every other bone
    goes with its nearest parent among them. cm is a centimetre of the master on a character of this size. With the places
    of the bones in at, what a body wears and carries is told from the body: the inside of clothes, bags, tails and swords.
    """
    owners, cells, segments, reaches, body = {}, {}, [], {}, set()
    for bone in parts if at else ():
        above = parents.get(bone)
        while above is not None and above not in parts:
            above = parents.get(above)
        if above is not None and parts[bone] in ("trunk", "beside") and parts[above] in ("trunk", "beside"):
            segments.append((at[above], at[bone]))
        if above is not None and (parts[bone] or "").endswith(" hand"):
            reaches[parts[bone]] = at[bone], math.dist(at[above], at[bone])
        while bone is not None and bone not in body:
            body.add(bone)
            bone = parents.get(bone)

    def part_of(bone):
        chain = []
        while bone is not None and bone not in parts and bone not in owners:
            chain.append(bone)
            bone = parents.get(bone)
        part = owners[bone] if bone in owners else parts.get(bone)
        owners.update(dict.fromkeys(chain, part))
        return part
    for place, way, shares in vertices:
        total, count = {}, sum(share for _, share in shares)
        for bone, share in shares:
            part = part_of(bone)
            total[part] = total.get(part, 0.)+share
        part = max(total, key=total.get) if total else None
        if part is None or count <= 0 or size(way) < .5:
            continue
        if part in reaches and math.dist(place, reaches[part][0]) > reaches[part][1]:
            continue                              # No hand is longer than its forearm. This is what it holds.
        if part == "trunk" and segments and dot(way, sub(place, nearest(place, segments))) < 0:
            continue
        step = (HAND_STEP if part.endswith("hand") else TRUNK_STEP)*cm
        cell = (part, *(math.floor(x/step) for x in place))
        away = math.dist(place, [(x+.5)*step for x in cell[1:]])
        if cell not in cells or away < cells[cell][0]:
            kept = sorted(shares, key=lambda row: -row[1])[:3]
            count = sum(share for _, share in kept)
            cells[cell] = away, [part, [round(x/cm, 2) for x in place], [round(x, 3) for x in unit(way)],
                                 [[bone, round(share/count, 3)] for bone, share in kept]]
    rows = [cells[cell][1] for cell in sorted(cells)]
    if segments:
        # A skirt or a pocket lies on the body, a tail or a backpack leads away from it.
        own = [row[1] for row in rows if row[0] == "trunk" and row[3][0][0] in body]
        rows = [row for row in rows if row[0] != "trunk" or row[3][0][0] in body or any(math.dist(row[1], p) < 6. for p in own)]
        rows = [row for row in rows if row[0] != "trunk"]+outermost([row for row in rows if row[0] == "trunk"])
    # What grows out of the trunk counts next to it only.
    trunk = [row[1] for row in rows if row[0] == "trunk"]
    rows = [row for row in rows if row[0] != "beside" or any(math.dist(row[1], at) < 7. for at in trunk)]
    # Without one of these, or with normals that point inwards, nobody can say how far a hand is from the trunk.
    centre = scale(tuple(map(sum, zip(*trunk))), 1/len(trunk)) if trunk else ZERO
    outwards = sum(dot(row[2], sub(row[1], centre)) for row in rows if row[0] == "trunk") > 0
    return dict(cm=cm, rows=rows) if outwards and all(sum(row[0] == part for row in rows) >= least for part, least in (
        ("trunk", 40), ("left hand", 8), ("right hand", 8))) else None


class Skin:
    """The skin of a character in its rest pose, carried by the bones that the importer turns."""

    def __init__(self, skin, bind, parents, known):
        """known are the bones that get a rotation, parent first. All others stay fixed to the nearest one of them."""
        self.cm, self.bones, cm = skin["cm"], [], skin["cm"]
        self.parts, home = {}, {}
        for bone in bind:
            at = bone
            while at is not None and at not in known:
                at = parents.get(at)
            home[bone] = at
        for bone in known:
            parent = home.get(parents.get(bone))
            self.bones.append((bone, parent, None if parent is None else apply(inv(bind[parent][1]), sub(bind[bone][0], bind[parent][0]))))
        for part, place, way, shares in skin["rows"]:
            place, total = scale(place, cm), {}
            for bone, share in shares:
                if home.get(bone) is not None:
                    total[home[bone]] = total.get(home[bone], 0.)+share
            whole = sum(total.values())
            if whole > 0:
                self.parts.setdefault(part, []).append([(bone, share/whole, apply(inv(bind[bone][1]), sub(place, bind[bone][0])),
                                                         apply(inv(bind[bone][1]), way)) for bone, share in total.items()])

    def place(self, rot, hips):
        """Position and turning matrix of every bone, from the hips on."""
        world = {}
        for bone, parent, offset in self.bones:
            at = hips if parent is None else add(world[parent][0], turned(world[parent][1], offset))
            world[bone] = at, rows_of(rot[bone])
        return world

    def points(self, part, world, outward=False):
        """The points of a part, with the way out of each if asked."""
        result = []
        for shares in self.parts.get(part, ()):
            x = y = z = 0.
            for bone, share, (a, b, c), _ in shares:
                (px, py, pz), (r, s, t) = world[bone]
                x += share*(px+r[0]*a+r[1]*b+r[2]*c)
                y += share*(py+s[0]*a+s[1]*b+s[2]*c)
                z += share*(pz+t[0]*a+t[1]*b+t[2]*c)
            if outward:
                way = ZERO
                for bone, share, _, normal in shares:
                    way = add(way, scale(turned(world[bone][1], normal), share))
                result.append(((x, y, z), way))
            else:
                result.append((x, y, z))
        return result

    def trunk(self, world):
        """The skin of the trunk and of what grows out of it, sorted into cubes."""
        cubes, edge = {}, CUBE*self.cm
        for part, mine in (("trunk", 1.), ("beside", 0.)):
            for at, way in self.points(part, world, True):
                cubes.setdefault((at[0]//edge, at[1]//edge, at[2]//edge), []).append((*at, *way, mine))
        return cubes

    def look(self, point, cubes, rings):
        """Distance of one point from the skin and the way out there, or nothing if no skin is that near."""
        x, y, z = point
        edge, spread = CUBE*self.cm, 2*(SPREAD*self.cm)**2
        i, j, k = x//edge, y//edge, z//edge
        near = [row for a in range(-rings, rings+1) for b in range(-rings, rings+1) for c in range(-rings, rings+1)
                for row in cubes.get((i+a, j+b, k+c), ())]
        if not near:
            return None
        far = [(row[0]-x)**2+(row[1]-y)**2+(row[2]-z)**2 for row in near]
        least = min(far)
        if least > (rings*edge)**2:
            return None
        whole = flat = mine = a = b = c = 0.
        for row, d in zip(near, far):
            if d < least+5*spread:
                share = math.exp((least-d)/spread)
                whole += share
                flat += share*((x-row[0])*row[3]+(y-row[1])*row[4]+(z-row[2])*row[5])
                a, b, c, mine = a+share*row[3], b+share*row[4], c+share*row[5], mine+share*row[6]
        flat, mine = flat/whole, within((mine/whole-.3)/.4, 0., 1.)
        # A point in an arm, a thigh or the neck is not in the trunk.
        return flat*mine*mine*(3-2*mine) if flat < 0 else max(flat, math.sqrt(least)-SPREAD*self.cm), (a, b, c)

    def gap(self, points, cubes):
        """How far the closest of these points is from the skin of the trunk, below zero inside, the way out there, and the
        place of that point. Nothing if all are far away."""
        rows, rest = [], points
        for rings in (1, 2, 3):
            seen = [(point, self.look(point, cubes, rings)) for point in rest]
            rows += [(*row, point) for point, row in seen if row]
            rest = [point for point, row in seen if not row]
            if rows and min(row[0] for row in rows) >= 0 or not rest:
                break                         # The others are farther away than these.
        if not rows:
            return None
        least, way, at, whole = min(row[0] for row in rows), ZERO, ZERO, 0.
        for gap, out, point in rows:
            share = math.exp((least-gap)/(.3*self.cm))
            way, at, whole = add(way, scale(out, share)), add(at, scale(point, share)), whole+share
        return least, scale(way, 1/max(size(way), 1e-9)), scale(at, 1/whole)


def rows_of(q):
    """The rotation as three rows."""
    x, y, z, w = q
    return ((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)), (2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)),
            (2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)))


def turned(rows, v):
    return tuple(r[0]*v[0]+r[1]*v[1]+r[2]*v[2] for r in rows)


def excess(depth, gives, cm):
    """How far something this deep has to come out. It sets in softly."""
    low, high = scale(gives, cm)
    over = max(0., depth-low)
    return over-(high-low)*(1-math.exp(-over/(high-low)))


def lifted(arm, world, trunk, frame, place):
    """How far the place of a palm on the body has to move to be as far from this skin as the hand of the master is from its
    own. The spot between the bones alone knows nothing of a belly or a thin waist."""
    skin, body = arm["skin"], arm["body"]
    want, share = body["clear"][frame], body["rests"][frame]
    palm = add(world[arm["hand"]][0], turned(world[arm["hand"]][1], arm["palm"]))
    hand = [sub(p, palm) for p in skin.points(arm["part"]+" hand", world)]
    lift, goal = ZERO, None
    for _ in range(6):
        seen = skin.gap([add(p, add(place, lift)) for p in hand], trunk)
        if not seen:
            break
        gap, way, _ = seen
        if goal is None:
            goal = gap+share*(want-gap)
            # However far the hand of the master is, this one does not end inside.
            goal += excess(min(0., want)-goal, (0., .6), skin.cm)
        if abs(goal-gap) < .05*skin.cm:
            break
        lift = add(lift, scale(way, goal-gap))
    return lift


def clear_forearm(arm, rot, hips, trunk):
    """How far the elbow has to turn about the line from the shoulder to the wrist for the forearm to leave the trunk, and how
    deep it is before and after."""
    skin, (_, upper, lower), part = arm["skin"], arm["bones"], arm["part"]+" forearm"
    total, first, rot = 0., None, dict(rot)
    for _ in range(6):
        world = skin.place(rot, hips)
        seen = skin.gap(skin.points(part, world), trunk) if part in skin.parts else None
        left = excess(-seen[0], FOREARM_GIVES, skin.cm) if seen else 0.
        first = left if first is None else first
        if left < .05*skin.cm:
            break
        start = world[upper][0]
        line = unit(sub(world[arm["hand"]][0], start))
        gain = dot(cross(line, sub(seen[2], start)), seen[1])
        angle = within(total+gain*left/(gain*gain+(3*skin.cm)**2), -.7, .7)-total
        swivel(arm, rot, line, angle)
        total += angle
    return total, first, left


def swivel(arm, rot, line, angle):
    for bone in arm["bones"][1:]:
        rot[bone] = mul(turning(line, angle), rot[bone])


def smoothed(values, reach):
    """Values by frame, each the mean of its neighbours. A missing neighbour counts like the last one before it."""
    result = {}
    for frame in values:
        rows = [(reach+1, values[frame])]
        for way in (-1, 1):
            last = values[frame]
            for k in range(1, reach+1):
                last = values.get(frame+way*k, last)
                rows.append((reach+1-k, last))
        result[frame] = scale(tuple(map(sum, zip(*(scale(v, w) for w, v in rows)))), 1/sum(w for w, _ in rows))
    return result


def steady(arms):
    """What the skin asks for in one frame must not make the next one jump. True if there was something to ask for."""
    found = False
    for arm in arms:
        body = arm.get("body", {})
        if "skin" not in arm or not body["lift"]:
            continue
        found, turns, frames = True, body["turn"], sorted(body["turn"])
        while frames:
            # An elbow that cannot bring the forearm out, as of a straight arm, stays where it is.
            run = [frames.pop(0)]
            while turns[run[0]][0] and frames and frames[0] == run[-1]+1 and turns[frames[0]][0]:
                run.append(frames.pop(0))
            if max(turns[f][2] for f in run) > max(.4*arm["skin"].cm, .6*max(turns[f][1] for f in run)):
                turns.update(dict.fromkeys(run, (0., 0., 0.)))
        body.update(lift=smoothed(body["lift"], 1), turn=smoothed({f: turn[:1] for f, turn in turns.items()}, 3), steady=True)
    return found


def spot(body, frame, hips, chest):
    """The place on the body, from the position and rotation of the hips and of the chest."""
    (low, high), share = body["spots"][frame], body["chest"][frame]
    low, high = (add(at, apply(rotation, p)) for (at, rotation), p in ((hips, low), (chest, high)))
    return add(scale(low, 1-share), scale(high, share))


def hand_goals(data, bind, mapping, skin=None):
    """The arms of the packet that have a place to meet. skin is the one of the character, if the engine can tell it."""
    rows, n, number = data.get("hands", []), len(data["pelvisCm"]), (int, float)
    ref, axis, arms = dict(zip(data["names"], data["referenceCm"])), facing(bind), {}
    ratio = proportion(bind, ref)

    def sound(weights, *points):
        return (len(weights) == n and all(type(w) in number and 0 <= w <= 1 for w in weights) and all(len(p) == n for p in points)
                and all(len(p) == 3 and all(math.isfinite(x) and abs(x) < 1e6 for x in p) for track in points for p in track))
    for row in rows:
        side, source, body = {"left": "_l", "right": "_r"}[row["side"]], row["side"].capitalize()+"Hand", row.get("body")
        if (side in arms or not sound([0]*n, [row["palmCm"]]*n) or "weight" in row and not sound(row["weight"], row["goalCm"])
                or body and not (sound(body["weight"], body["hipsCm"], body["chestCm"]) and sound(body["chest"])
                                 and 1 < body["trunkCm"] < 1000) or body and "clearCm" in body and not (
                    sound(body["rests"]) and len(body["clearCm"]) == n and all(type(v) in number and abs(v) < 1e3 for v in body["clearCm"]))):
            raise ValueError("Invalid hand goals")
        if data["rootMotion"] == "inPlace" and "weight" in row:
            row = dict(row, goalCm=[(p[0]-at[0], p[1]-at[1], p[2]) for p, at in zip(row["goalCm"], data["pelvisCm"])])
        hand, knuckle, grown = "hand"+side, "middle_01"+side, ratio
        if source+"Middle2" in ref and knuckle in bind:
            # The same spot of the palm on a hand of another length.
            grown = math.dist(bind[knuckle][0], bind[hand][0])/math.dist(ref[source+"Middle2"], ref[source])
        names = ("pelvis", [f"spine_0{i}" for i in range(1, 6)], [part+side for part in ("clavicle", "upperarm", "lowerarm")], hand,
                 ("thigh_l", "thigh_r"), ("upperarm_l", "upperarm_r"))
        arms[side] = arm_goals(row, bind, names, axis, mapping[hand][1], ratio, grown, apply(axis, (0., -1., 0.)))
        if "rootXYCmYaw" in data and "scene" in arms[side]:
            # A clip with a root of its own walks its whole way, whatever the size of this character. What the hands hold lies on that way.
            arms[side]["scene"]["goals"] = [add(goal, scale((x, y, 0.), 1.-ratio)) for goal, (x, y, _) in zip(arms[side]["scene"]["goals"], data["rootXYCmYaw"])]
        if skin and body and "clearCm" in body:
            arms[side].update(skin=skin, part=row["side"])
    return list(arms.values())


def within(value, low, high):
    return max(low, min(high, value))


def size(v):
    return math.sqrt(dot(v, v))


def turning(axis, angle):
    return (*scale(unit(axis), math.sin(angle/2)), math.cos(angle/2)) if angle else IDENTITY


def follow(part, length, away, limit):
    """The turn of a bone that leads an arm of this length towards a place, at most by the limit. It sets in softly."""
    aside, long, far = cross(part, away), size(part), size(away)
    if size(aside) < 1e-6 or math.dist(away, part) <= length*EASY:
        return IDENTITY
    apart = math.atan2(size(aside), dot(part, away))
    more = apart-math.acos(within((long*long+far*far-(length*EASY)**2)/(2*long*far), -1., 1.))
    return turning(aside, limit*math.tanh(more*more/(more+.1)/limit))


def stretched(rot, arm, start, places):
    """Shoulder, elbow and wrist, each from the joint before, and how far the wrist has to be from the clavicle."""
    shoulder, elbow, end = (apply(rot[bone], p) for bone, p in zip(arm["bones"], arm["offsets"]))
    away, palm = add(shoulder, add(elbow, end)), apply(rot[arm["hand"]], arm["palm"])
    for place, weight in places:
        away = add(scale(away, 1-weight), scale(sub(sub(place, palm), start), weight))
    return shoulder, elbow, end, away


def climb(rot, arm, start):
    """The chest and the clavicle of an arm, from the first bone of the spine."""
    for bone, link in zip(arm["spine"], arm["back"]):
        chest, start = start, add(start, apply(rot[bone], link))
    return chest, start


def stoop(rot, arms, frame, start):
    """Bend the back a little if a shoulder alone cannot bring a hand to its object. Head and arms keep their rotation."""
    turns = []
    for arm in arms:
        weight = arm["scene"]["weights"][frame] if "scene" in arm else 0
        if weight == 0:
            continue
        top = climb(rot, arm, start)[1]
        shoulder, elbow, end, away = stretched(rot, arm, top, [(arm["scene"]["goals"][frame], weight)])
        length, top = size(elbow)+size(end), sub(top, start)
        shoulder = apply(follow(shoulder, length, away, SHRUG), shoulder)
        turns.append(scale(follow(add(top, shoulder), length*1.03, add(top, away), STOOP)[:3], weight))
    total = sum(map(size, turns))
    if total > 0:
        # Two hands that ask for the same bow get it once.
        turn, spine = ZERO, arms[0]["spine"]
        for part in turns:
            turn = add(turn, scale(part, size(part)/total))
        for i, bone in enumerate(spine, 1):
            rot[bone] = mul(unit((*scale(turn, min(1., 5/3*i/len(spine))), 1.)), rot[bone])


def reach(rot, arm, start, places, help):
    """Turn the clavicle, upper and lower arm until the palm is there. The hand keeps its rotation.

    The whole arm turns first, so the elbow keeps its side. Then it bends in its own plane.
    """
    clavicle, upper, lower = arm["bones"]
    shoulder, elbow, end, away = stretched(rot, arm, start, places)
    a, b, line = size(elbow), size(end), add(elbow, end)
    if help > 0:
        turn = blend(IDENTITY, follow(shoulder, a+b, away, SHRUG), help)
        rot[clavicle], shoulder = mul(turn, rot[clavicle]), apply(turn, shoulder)
    straight = sub(away, shoulder)
    # A place inside the shoulder has no direction, nor has an arm folded onto itself. They keep the one of the upper arm.
    line = line if size(line) > .01*(a+b) else elbow
    straight = straight if size(straight) > .01*(a+b) else line
    way, turn = unit(straight), swing(line, straight)
    distance = within(size(straight), (a+b)*FOLDED, (a+b)*STRAIGHT)
    elbow, end = apply(turn, elbow), apply(turn, end)
    # An almost straight arm has no plane of its own. It folds the way an elbow does.
    side = add(elbow, scale(apply(mul(turn, rot[upper]), arm["hinge"]), .004*(a+b)))
    side = unit(sub(side, scale(way, dot(side, way))))
    along = (a*a+distance*distance-b*b)/(2*distance)
    bent = add(scale(way, along), scale(side, math.sqrt(max(0., a*a-along*along))))
    rot[upper] = mul(mul(swing(elbow, bent), turn), rot[upper])
    rot[lower] = mul(mul(swing(end, sub(scale(way, distance), bent)), turn), rot[lower])


def hold(rot, arms, frame, hips, start):
    """Bring the hands of one frame to their places. rot has the rotation of every bone, start is the first bone of the spine."""
    stoop(rot, arms, frame, start)
    trunk = None
    for arm in arms:
        chest, top = climb(rot, arm, start)
        places, help = [], arm["scene"]["weights"][frame] if "scene" in arm else 0
        rests = "body" in arm and arm["body"]["weights"][frame] > 0
        if rests:
            place, skin, body = spot(arm["body"], frame, hips, (chest, rot[arm["spine"][-1]])), arm.get("skin"), arm["body"]
            if skin and "steady" not in body:
                world = skin.place(rot, hips[0])
                trunk = trunk or skin.trunk(world)
                body["lift"][frame] = lifted(arm, world, trunk, frame, place)
            places.append((add(place, body["lift"].get(frame, ZERO)), body["weights"][frame]))
        if help > 0:
            places.append((arm["scene"]["goals"][frame], help))
        if places:
            reach(rot, arm, top, places, help)
            if rests and skin and "steady" not in body:
                body["turn"][frame] = clear_forearm(arm, rot, hips[0], trunk) if help == 0 else (0., 0., 0.)
            elif rests and skin and (angle := body["turn"][frame][0]):
                shoulder, elbow, end, _ = stretched(rot, arm, top, [])
                swivel(arm, rot, unit(add(elbow, end)), angle)


def correspond(data, local, bind):
    """Check the packet and the mesh, and find the source joint and the corrected rest rotation of every bone."""
    if data["schema"] != "ruyi.ue.motion.v1" or data["fps"] != 30:
        raise ValueError("Unsupported Ruyi motion packet")
    names = data["names"]
    n = len(data["pelvisCm"])
    if (len(names) not in (22, 30, 77) or len(set(names)) != len(names)
            or not 3 <= n <= 3600 or n != len(data["rotations"])
            or data["rootMotion"] not in ("travel", "inPlace", "pelvis")):
        raise ValueError("Invalid motion packet")
    if "rootXYCmYaw" in data:
        path = data["rootXYCmYaw"]
        if (data["rootMotion"] != "travel" or len(path) != n
                or any(len(row) != 3 or not all(math.isfinite(v) and abs(v) <= 1e6 for v in row) for row in path)):
            raise ValueError("Invalid native UE root track")
    if "pelvisOffsetCm" in data and ("rootXYCmYaw" not in data or len(data["pelvisOffsetCm"]) != n or any(
            len(p) != 3 or not all(math.isfinite(v) and abs(v) < 1e4 for v in p) for p in data["pelvisOffsetCm"])):
        raise ValueError("Invalid native UE pelvis track")
    if "elbowRoll" in data and (len(data["elbowRoll"]) != n or any(
            len(p) != 2 or not all(math.isfinite(v) and abs(v) < 1e4 for v in p) for p in data["elbowRoll"])):
        raise ValueError("Invalid native UE forearm track")
    ref = dict(zip(names, data["referenceCm"]))
    expected = {"Hips", "Spine1", "Spine2", "Chest", "Head", "Neck1"}
    for side in ("Left", "Right"):
        expected.update(side+name for name in ("Leg", "Shin", "Foot", "ToeBase", "Shoulder", "Arm", "ForeArm", "Hand"))
    if (expected - ref.keys() or len(ref) != len(names)
            or any(len(p) != 3 or not all(math.isfinite(x) and abs(x) < 1000 for x in p) for p in ref.values())):
        raise ValueError("Invalid source reference skeleton")
    required = {"root", "pelvis", "head", "spine_05", "neck_02"}
    for side in ("_l", "_r"):
        required.update(x+side for x in ("thigh", "calf", "foot", "ball", "upperarm", "lowerarm", "hand", "clavicle"))
    if required - local.keys() or local["root"][0] is not None or local["pelvis"][0] != "root":
        raise ValueError("Select an Unreal 5 Manny/Quinn compatible Skeletal Mesh")
    axis = facing(bind)
    ratio = proportion(bind, ref)
    if not .25 < ratio < 4:
        raise ValueError("Expected a centimetre-scale humanoid reference pose")
    mapping = {}
    twist = {}
    ik = {}
    def link(dst, src, child=None, next_src=None, adjust=IDENTITY):
        if dst not in local or src not in ref:
            return adjust
        if child in bind and next_src in ref:
            actual = sub(bind[child][0], bind[dst][0])
            ideal = apply(axis, sub(ref[next_src], ref[src]))
            adjust = mul(swing(apply(adjust, actual), ideal), adjust)
        mapping[dst] = (src, mul(adjust, bind[dst][1]))
        return adjust

    link("pelvis", "Hips")
    link("head", "Head")
    link("neck_01", "Neck1")
    if "Neck2" in ref:
        link("neck_02", "Neck2")
    for side, prefix in [("_l", "Left"), ("_r", "Right")]:
        def limb(dst, src, child, next_src):
            link(dst+side, prefix+src, child+side, prefix+next_src)
        limb("clavicle", "Shoulder", "upperarm", "Arm")
        limb("upperarm", "Arm", "lowerarm", "ForeArm")
        limb("lowerarm", "ForeArm", "hand", "Hand")
        limb("thigh", "Leg", "calf", "Shin")
        limb("calf", "Shin", "foot", "Foot")
        # Both feet stand flat at rest, with ankles of another height. Only where the toes point is corrected.
        ahead = [(v[0], v[1], 0.) for v in (sub(bind["ball"+side][0], bind["foot"+side][0]),
                                            apply(axis, sub(ref[prefix+"ToeBase"], ref[prefix+"Foot"])))]
        turn = swing(*ahead) if min(map(size, ahead)) > 3. else IDENTITY
        link("foot"+side, prefix+"Foot", adjust=turn)
        link("ball"+side, prefix+"ToeBase", adjust=turn)
        palm = prefix+"Hand"
        if palm+"Middle2" in ref and "middle_01"+side in local:
            limb("hand", "Hand", "middle_01", "HandMiddle2")
            # Resolve palm roll with the index-to-pinky span, in addition to the hand axis.
            if all(f+"_01"+side in local for f in ("index", "pinky")):
                hand = "hand"+side
                q = mul(mapping[hand][1], inv(bind[hand][1]))
                along = unit(apply(axis, sub(ref[palm+"Middle2"], ref[palm])))
                actual = apply(q, sub(bind["index_01"+side][0], bind["pinky_01"+side][0]))
                ideal = apply(axis, sub(ref[palm+"Index2"], ref[palm+"Pinky2"]))
                roll = swing(cross(along, actual), cross(along, ideal))
                mapping[hand] = (palm, mul(roll, mapping[hand][1]))
        else:
            mapping["hand"+side] = (palm, mul(mul(mapping["lowerarm"+side][1],
                                                inv(bind["lowerarm"+side][1])), bind["hand"+side][1]))
        for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            slots = ["01", "02", "03"]
            if finger != "Thumb":
                slots.insert(0, "metacarpal")
            # Each finger rolls with its palm, bone by bone, and its tip points as the bone before.
            turn = mul(mapping["hand"+side][1], inv(bind["hand"+side][1]))
            for j, slot in enumerate(slots):
                child = finger.lower()+"_"+slots[j+1]+side if j+1 < len(slots) else ""
                turn = link(finger.lower()+"_"+slot+side, palm+finger+str(j+1), child, palm+finger+str(j+2), turn)
        for start, end in (("upperarm", "lowerarm"), ("lowerarm", "hand"), ("thigh", "calf"), ("calf", "foot")):
            base, tip = start+side, end+side
            segment = sub(bind[tip][0], bind[base][0])
            for i in ("01", "02"):
                name = start+"_twist_"+i+side
                if name in local and local[name][0] == base:
                    fraction = dot(sub(bind[name][0], bind[base][0]), segment)/dot(segment, segment)
                    twist[name] = (base, tip, unit(local[tip][1]), min(1., max(0., fraction)))
        for part in ("hand", "foot"):
            ik["ik_"+part+side] = part+side
    ik["ik_hand_gun"] = "hand_r"
    return mapping, twist, ik


def native_pelvis(data, bind, ratio, frame):
    """The pelvis of an Unreal clip against its own root, for legs of this length."""
    return add(bind["pelvis"][0], add(scale(data["pelvisOffsetCm"][frame], ratio), (*data["rootXYCmYaw"][frame][:2], 0.)))


PARTS = {**{f"spine_0{i}": "trunk" for i in range(1, 6)}, "pelvis": "trunk", "neck_01": "beside", "neck_02": None, "head": None, **{
    bone+side: part if part in ("trunk", "beside", None) else name+part for side, name in (("_l", "left"), ("_r", "right"))
    for bone, part in (("clavicle", "trunk"), ("upperarm", "beside"), ("thigh", "beside"), ("calf", None), ("lowerarm", " forearm"), ("hand", " hand"))}}


def solve(data, local, bind, skin=None):
    """The tracks of every bone that moves. skin are the samples() of this character."""
    return retarget(data, local, bind, skin)[0]


def retarget(data, local, bind, skin=None, arms=None):
    """Retarget global rotation deltas, correcting T/A rest directions from the actual mesh.

    Where a hand touches or holds something, the arm is then solved for the place of its palm. Returns the tracks and the arms.
    With a skin this goes over the frames twice, because what it asks for in one frame must not make the next one jump.
    """
    mapping, twist, ik = correspond(data, local, bind)
    names, axis, ref = data["names"], facing(bind), dict(zip(data["names"], data["referenceCm"]))
    ratio = proportion(bind, ref)
    spine = [f"spine_0{i}" for i in range(1, 6)]
    # The pelvis bone lies elsewhere between the hips than the one of the master. A body that turns, leans or rolls does so
    # about its hips, so it is they that have to be in place.
    middle_hips = scale(add(ref["LeftLeg"], ref["RightLeg"]), .5)
    apart = sub(scale(apply(axis, sub(middle_hips, ref["Hips"])), ratio), sub(middle(bind, "thigh_l", "thigh_r"), bind["pelvis"][0]))
    if skin:
        parents = {name: row[0] for name, row in local.items()}
        moving = {*mapping, *spine}
        skin = Skin(skin, {name: at for name, at in bind.items() if name}, parents, [
            name for name in local if name in moving and name != "root" and not name.startswith(("calf", "foot", "ball"))])
    arms = hand_goals(data, bind, mapping, skin) if arms is None else arms
    for arm in arms:
        if [local[b][0] for b in (*arm["spine"][1:], *arm["bones"], arm["hand"])] != [*arm["spine"], *arm["bones"]]:
            raise ValueError("Select an Unreal 5 Manny/Quinn compatible Skeletal Mesh")
    # The forearm of the master turns as one bone. A mesh with twist bones spreads that turn from the elbow to the wrist.
    # Its own elbow is a hinge: against the upper arm it rolls no further than at rest, or than it did in an Unreal clip.
    spread = [("lowerarm"+side, "upperarm"+side, unit(local["hand"+side][1]), k)
              for k, side in enumerate(("_l", "_r")) if any(base == "lowerarm"+side for base, *_ in twist.values())]
    active = set(mapping) | set(twist) | set(ik) | set(spine) | {"root"}
    tracks = {name: ([], []) for name in local if name in active}
    twisted = {name: ([], []) for name in twist}                  # each frame without its twist, and the whole angle of the joint
    for xyz, quats in zip(data["pelvisCm"], data["rotations"]):
        if (len(quats) != len(names) or any(len(q) != 4 or abs(dot(q, q)-1) > .005 for q in quats)
                or len(xyz) != 3 or not all(math.isfinite(x) and abs(x) < 1e6 for x in xyz)):
            raise ValueError("Invalid root or joint tracks")
    facing_ = headings([mul(mul(axis, unit(quats[names.index("Hips")])), inv(axis)) for quats in data["rotations"]])
    for frame, (xyz, quats) in enumerate(zip(data["pelvisCm"], data["rotations"])):
        source = {k: mul(mul(axis, unit(q)), inv(axis)) for k, q in zip(names, quats)}
        rot = {k: mul(source[src], base) for k, (src, base) in mapping.items()}
        for bone, upper, line, k in spread:
            joint = mul(inv(local[bone][2]), mul(inv(rot[upper]), rot[bone]))
            half = -math.atan2(dot(line, joint[:3]), joint[3])
            if "elbowRoll" in data:
                half += data["elbowRoll"][frame][k]/2
            rot[bone] = mul(rot[bone], (*scale(line, math.sin(half)), math.cos(half)))
        # Three source spine segments drive five separate target tracks.
        curve = [source[k] for k in ("Hips", "Spine1", "Spine2", "Chest")]
        for i, name in enumerate(spine, 1):
            t = i*3/5
            j = min(2, int(t))
            rot[name] = mul(blend(curve[j], curve[j+1], t-j), bind[name][1])
        mode = data["rootMotion"]
        travel = apply(axis, (xyz[0]*ratio, xyz[1]*ratio, 0.))
        if mode == "inPlace":
            travel = ZERO
        hips = source["Hips"]
        turn = yaw(facing_[frame]-facing_[0]) if mode == "travel" else IDENTITY
        root = travel if mode == "travel" else ZERO
        if "rootXYCmYaw" in data:
            # The source root is in UE space already. Fit pelvic sway to the mesh, never scale locomotion.
            x, y, angle = data["rootXYCmYaw"][frame]
            root, turn = (x, y, 0.), yaw(angle)
            travel = add(travel, scale(root, 1.-ratio))
        rot["root"] = mul(turn, bind["root"][1])
        targets = {"root": add(bind["root"][0], root),
                   "pelvis": add(travel, add(bind["pelvis"][0], (0., 0., (xyz[2]+ref["LeftFoot"][2]-7.5)*ratio)))}
        targets["pelvis"] = add(targets["pelvis"], sub(apply(hips, apart), apart))
        if "pelvisOffsetCm" in data:
            targets["pelvis"] = native_pelvis(data, bind, ratio, frame)
        world = {None: (ZERO, IDENTITY)}
        for name, (parent, p, q) in local.items():
            origin, rotation = world[parent]
            if name in ik:
                targets[name], rot[name] = world[ik[name]]
            if name in targets:
                p = apply(inv(rotation), sub(targets[name], origin))
            if arms and name == spine[0]:
                hold(rot, arms, frame, world["pelvis"], add(origin, apply(rotation, p)))
            if name in rot:
                q = mul(inv(rotation), rot[name])
            if name in twist:
                base, tip, line, fraction = twist[name]
                joint = mul(mul(inv(rot[base]), rot[tip]), inv(local[tip][2]))
                sin_half = dot(line, joint[:3])
                plain, angles = twisted[name]
                # What the angle counts from is known when all frames are. The twist is put in then.
                angles.append(math.remainder(2*math.atan2(sin_half, joint[3]), 2*math.pi) if math.hypot(sin_half, joint[3]) > 1e-7 else angles[-1] if angles else 0.)
                plain.append(q)
            q = unit(q)
            world[name] = add(origin, apply(rotation, p)), mul(rotation, q)
            if name in tracks:
                positions, rotations = tracks[name]
                positions.append(p)
                rotations.append(scale(q, -1.) if rotations and dot(q, rotations[-1]) < 0 else q)
    for name, (plain, angles) in twisted.items():
        line, fraction = twist[name][2:]
        rotations = tracks[name][1]
        for frame, (q, angle) in enumerate(zip(plain, wound(angles))):
            half = angle*fraction/2
            q = unit(mul((*scale(line, math.sin(half)), math.cos(half)), q))
            rotations[frame] = scale(q, -1.) if frame and dot(q, rotations[frame-1]) < 0 else q
    return retarget(data, local, bind, None, arms) if skin and steady(arms) else (tracks, arms)


def missed(arms, play):
    """How far the palms stay from their places. play gives the position and rotation of a bone at a frame."""
    rows = []
    for arm in arms:
        held = arm["scene"]["weights"] if "scene" in arm else None
        for on in ("scene", "body"):
            errors = {}
            for frame, weight in enumerate(arm[on]["weights"] if on in arm else ()):
                if weight < 1 or on == "body" and held and held[frame] > 0:
                    continue
                at, rotation = play(frame, arm["hand"])
                place = (arm["scene"]["goals"][frame] if on == "scene" else
                         add(spot(arm["body"], frame, play(frame, arm["hips"]), play(frame, arm["spine"][-1])), arm["body"]["lift"].get(frame, ZERO)))
                errors[frame] = math.dist(add(at, apply(rotation, arm["palm"])), place)
            if errors:
                rows.append((arm["hand"], on, errors, on == "body" and arm["body"].get("found", False)))
    return rows


def inside(arms, play):
    """The greatest depth of hand and forearm in the trunk while a hand rests on the body, by hand. None without a skin."""
    result = {}
    for arm in arms:
        if "body" not in arm:
            continue
        skin, deep = arm.get("skin"), [0., 0.]
        for frame, weight in enumerate(arm["body"]["weights"]) if skin else ():
            if weight == 1 and frame in arm["body"]["lift"]:
                world = {bone: (at, rows_of(q)) for bone, _, _ in skin.bones for at, q in [play(frame, bone)]}
                trunk = skin.trunk(world)
                for k, part in enumerate((" hand", " forearm")):
                    if points := skin.points(arm["part"]+part, world):
                        seen = skin.gap(points, trunk)
                        deep[k] = max(deep[k], -seen[0] if seen else 0.)
        result[arm["hand"]] = deep if skin else None
    return result


def hand_report(rows, metres, sides, deep=None):
    """The same in metres of the scene, one short row for each hand and kind of place."""
    report = []
    for hand, on, errors, found in rows:
        peak = max(errors, key=errors.get)
        report.append(dict(joint=sides[hand], on=on, frames=len(errors), missedFrames=sum(v*metres > REACHED for v in errors.values()),
                           maxErrorMetres=round(errors[peak]*metres, 4), peakFrame=peak, **({"found": True} if found else {})))
        if on == "body" and deep is not None:
            # Without the skin a hand follows the bones and may end in a body thicker than the master.
            depth = deep.get(hand)
            report[-1].update(dict(skin=False) if depth is None else dict(
                skin=True, maxInsideMetres=round(depth[0]*metres, 4), forearmInsideMetres=round(depth[1]*metres, 4)))
    return report


def rests_on_skin(data):
    return any("clearCm" in row.get("body", ()) for row in data.get("hands", []))


def check_hands(sequence, mesh, data):
    """How far the palms of the saved animation stay from their places, read back from the engine. For hands on the body
    also how deep they and their forearms are in the skin, or that this skin is not known."""
    import unreal as ue
    local, bind = reference(mesh)

    def play(frame, bone):
        pose = sequence.get_anim_pose_at_frame(frame, ue.AnimPoseEvaluationOptions())
        at = ue.AnimPoseExtensions.get_bone_pose(pose, bone, ue.AnimPoseSpaces.WORLD)
        return at.translation.to_tuple(), unit(at.rotation.to_tuple())
    if not data.get("hands"):
        return []
    skin = skin_of(mesh, local, bind, proportion(bind, dict(zip(data["names"], data["referenceCm"])))) if rests_on_skin(data) else None
    arms = retarget(data, local, bind, skin)[1] if skin else hand_goals(data, bind, correspond(data, local, bind)[0])
    return hand_report(missed(arms, play), .01, dict(hand_l="left-hand", hand_r="right-hand"), inside(arms, play))


def import_motion(mesh, packet, asset_name=None):
    import unreal as ue
    data = json.loads(Path(packet).read_text("utf8"))
    local, bind = reference(mesh)
    skin = skin_of(mesh, local, bind, proportion(bind, dict(zip(data["names"], data["referenceCm"])))) if rests_on_skin(data) else None
    tracks = solve(data, local, bind, skin)
    tools = ue.AssetToolsHelpers.get_asset_tools()
    factory = ue.AnimSequenceFactory()
    factory.set_editor_property("target_skeleton", mesh.get_editor_property("skeleton"))
    factory.set_editor_property("preview_skeletal_mesh", mesh)
    directory = "/Game/RuyiMotion"
    if asset_name is None:
        _, name = tools.create_unique_asset_name(directory + "/Ruyi_" + mesh.get_name(), "")
    else:
        import re
        if not re.fullmatch(r"Ruyi_[0-9a-f]{32}", asset_name) or ue.EditorAssetLibrary.does_asset_exist(
                directory + "/" + asset_name):
            raise ValueError("Invalid or occupied new asset name")
        name = asset_name
    asset = tools.create_asset(name, directory, ue.AnimSequence, factory)
    if not asset:
        raise RuntimeError("Cannot create AnimSequence")
    n = len(data["pelvisCm"])
    ctrl = asset.controller
    ctrl.open_bracket("Ruyi Motion Engine", False)
    try:
        ctrl.remove_all_bone_tracks(False)
        ctrl.set_frame_rate(ue.FrameRate(data["fps"], 1), False)
        ctrl.set_number_of_frames(ue.FrameNumber(n-1), False)
        scales = [ue.Vector(1, 1, 1)] * n
        for bone, (positions, rotations) in tracks.items():
            if not ctrl.add_bone_curve(bone, False) or not ctrl.set_bone_track_keys(
                    bone, [ue.Vector(*p) for p in positions], [ue.Quat(*q) for q in rotations], scales, False):
                raise RuntimeError("Cannot write bone " + bone)
    finally:
        ctrl.close_bracket(False)
    asset.set_editor_property("enable_root_motion", data["rootMotion"] == "travel")
    if not ue.EditorAssetLibrary.save_loaded_asset(asset):
        raise RuntimeError("Unable to save animation")
    ue.log(f"Ruyi Motion Engine: {asset.get_path_name()}  {len(tracks)} tracks  {n} keys")
    if asset_name is None:
        for row in check_hands(asset, mesh, data):
            ue.log("Ruyi Motion Engine: {joint} up to {maxErrorMetres} m from its place ({on}), at frame {peakFrame}".format(**row))
    return asset


def main():
    import unreal as ue
    selected = [x for x in ue.EditorUtilityLibrary.get_selected_assets() if isinstance(x, ue.SkeletalMesh)]
    if len(selected) != 1:
        raise ValueError("Select exactly one UE5 Manny/Quinn Skeletal Mesh in Content Browser")
    import_motion(selected[0], Path(__file__).with_name("motion.ue.json"))


if __name__ == "__main__":
    main()
