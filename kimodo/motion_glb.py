"""Write a take as one GLB (glTF 2.0): skeleton, skinned figure, moving things and cameras. numpy only, no Blender.

glTF has the axes of the engine: metres, Y up, a figure looks along +Z with its left at +X. The bones stand in the rest pose without a
turn of their own, so the inverse bind matrices are plain translations and a rotation in the file is the rotation of the master.
"""
import json
import math
import os
import struct

import motion_credits

SCHEMA = "ruyi.motion.glb.v1"
FLOAT, USHORT, UINT, UBYTE = 5126, 5123, 5125, 5121
WIDTH = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}
THING = ((.55, .42, .30), (.30, .42, .58), (.60, .52, .24), (.36, .50, .36), (.52, .34, .40))
STANDS = (.42, .43, .45)
KINDS = dict(seat=(.10, .11, .14), back=(.10, .11, .14), handle=(.96, .19, .038), wheel=(.05, .05, .06), glass=(.55, .72, .80), floor=(.30, .31, .33))
SUITS = (None, (.50, .07, .09), (.36, .24, .02), (.19, .10, .42))          # the first one wears the colour of the figure
# Loose parts: colour, how flat they are, how thick at their end.
LOOSE = dict(hair=((.055, .030, .018), .8, .45), ear=((.60, .45, .36), .45, .3), tail=((.10, .055, .03), 1., .4), rope=((.42, .32, .18), 1., 1.),
             strap=((.09, .055, .035), .3, 1.), scarf=((.55, .16, .03), .4, .85), cape=((.32, .025, .035), 1., 1.))
_LIMBS = dict(UpperArm="Arm", LowerArm="ForeArm", Hand="Hand", UpperLeg="Leg", LowerLeg="Shin", Foot="Foot", Toes="ToeBase", Shoulder="Shoulder")
_SPINE = dict(Hips="Hips", Spine="Spine1", Chest="Spine2", UpperChest="Chest", Neck="Neck1", Head="Head", Jaw="Jaw", LeftEye="LeftEye", RightEye="RightEye")


def humanoid(names):
    """Which joint is which bone of the humanoids of Unity and Godot. Unity's names are those of HumanTrait.BoneName."""
    unity, godot = dict(_SPINE), dict(_SPINE)
    for side in ("Left", "Right"):
        for table in (unity, godot):
            table.update({side+bone: side+joint for bone, joint in _LIMBS.items()})
        for finger, called in (("Index", "Index"), ("Middle", "Middle"), ("Ring", "Ring"), ("Pinky", "Little")):
            for k, bone in enumerate(("Proximal", "Intermediate", "Distal"), 2):
                unity[f"{side} {called} {bone}"] = godot[side+called+bone] = f"{side}Hand{finger}{k}"
        for k, (one, other) in enumerate((("Proximal", "Metacarpal"), ("Intermediate", "Proximal"), ("Distal", "Distal")), 1):
            unity[f"{side} Thumb {one}"] = godot[f"{side}Thumb{other}"] = f"{side}HandThumb{k}"
    godot["Root"] = "Root"
    known = {*names, "Root"}
    return dict(unity={bone: joint for bone, joint in unity.items() if joint in known}, godot={bone: joint for bone, joint in godot.items() if joint in known})


class Glb:
    """One JSON document and one binary buffer that grow together."""

    def __init__(self):
        self.doc = dict(asset=dict(version="2.0", generator="Ruyi Motion Engine"), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[],
                        accessors=[], bufferViews=[], skins=[], animations=[], cameras=[])
        self.blob, self.kept, self.looks = bytearray(), {}, {}

    def put(self, key, row):
        self.doc[key].append(row)
        return len(self.doc[key])-1

    def accessor(self, values, kind, component=FLOAT, *, target=None, bounds=False):
        """Data that is there already is used again: tracks share their times, and things that rest their places."""
        import numpy as np
        dtype = {FLOAT: "<f4", USHORT: "<u2", UINT: "<u4", UBYTE: "u1"}[component]
        data = np.ascontiguousarray(values, dtype=dtype).reshape(-1, WIDTH[kind])
        raw = data.tobytes()
        key = (raw, kind, component, target, bounds)
        if key in self.kept:
            return self.kept[key]
        if data.dtype.kind == "f" and not np.isfinite(data).all():
            raise ValueError("A number of this take does not fit into a GLB")
        self.blob += bytes(-len(self.blob) % 4)
        view = dict(buffer=0, byteOffset=len(self.blob), byteLength=len(raw), **({"target": target} if target else {}))
        self.blob += raw
        row = dict(bufferView=self.put("bufferViews", view), componentType=component, count=len(data), type=kind)
        if bounds:
            row.update(min=data.min(axis=0).tolist(), max=data.max(axis=0).tolist())
        self.kept[key] = self.put("accessors", row)
        return self.kept[key]

    def node(self, name, parent=None, **row):
        index = self.put("nodes", dict(name=name, **row))
        if parent is None:
            self.doc["scenes"][0]["nodes"].append(index)
        else:
            self.doc["nodes"][parent].setdefault("children", []).append(index)
        return index

    def material(self, name, color, rough=.5, sided=False):
        """One of each name. Glass lets one see who sits behind it."""
        if name not in self.looks:
            clear = name == "glass"
            look = dict(baseColorFactor=[*map(float, color), .25 if clear else 1.], metallicFactor=0., roughnessFactor=rough)
            self.looks[name] = self.put("materials", dict(name=name, pbrMetallicRoughness=look, **({"alphaMode": "BLEND"} if clear else {}), **({"doubleSided": True} if sided else {})))
        return self.looks[name]

    def bytes(self):
        doc = {key: value for key, value in self.doc.items() if value != []}
        self.blob += bytes(-len(self.blob) % 4)
        doc["buffers"] = [dict(byteLength=len(self.blob))]
        text = json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        text += b" "*(-len(text) % 4)
        total = 28+len(text)+len(self.blob)
        if total >= 2**32:
            raise ValueError("Too large for a GLB")
        return b"".join((struct.pack("<4sII", b"glTF", 2, total), struct.pack("<I4s", len(text), b"JSON"), text, struct.pack("<I4s", len(self.blob), b"BIN\0"), self.blob))


class Animation:
    """Tracks at the rate of the take. What does not move gets two keys, so that another clip cannot leave its pose behind."""

    def __init__(self, glb, name, frames, fps):
        import numpy as np
        self.glb, self.times = glb, np.arange(frames, dtype=np.float32)/np.float32(fps)
        self.row = dict(name=name, samplers=[], channels=[])

    def track(self, node, path, values, start=0, still=1e-7):
        import numpy as np
        times = self.times[start:start+len(values)]
        if len(values) > 2 and np.abs(values-values[:1]).max() <= still:
            times, values = times[[0, -1]], values[[0, 0]]
        sampler = dict(input=self.glb.accessor(times, "SCALAR", bounds=True), output=self.glb.accessor(values, "VEC4" if path == "rotation" else "SCALAR" if path == "weights" else "VEC3"), interpolation="LINEAR")
        self.row["samplers"].append(sampler)
        self.row["channels"].append(dict(sampler=len(self.row["samplers"])-1, target=dict(node=node, path=path)))

    def done(self):
        if self.row["channels"]:
            self.glb.put("animations", self.row)


# ---- the figure -------------------------------------------------------------------------------------------------------

def primitive(glb, part, material, skin=True):
    import numpy as np
    points = part["points"]
    small = len(points) < 65535
    attributes = dict(POSITION=glb.accessor(points, "VEC3", target=34962, bounds=True), NORMAL=glb.accessor(part["normals"], "VEC3", target=34962))
    if skin:
        weights = part["weights"].astype(np.float32)
        weights[:, 0] += 1-weights.sum(axis=1)
        # Joint 0 of the skin is the root on the floor. It carries no skin.
        ids = part["joints"]+1
        attributes.update(JOINTS_0=glb.accessor(ids, "VEC4", UBYTE if ids.max() < 256 else USHORT, target=34962), WEIGHTS_0=glb.accessor(weights, "VEC4", target=34962))
    return dict(attributes=attributes, indices=glb.accessor(part["indices"], "SCALAR", USHORT if small else UINT, target=34963), material=material, mode=4)


def character(glb, body):
    """Root on the floor, the joints of the master, and the figure that they carry. Returns their nodes and what extras say about them."""
    import numpy as np
    import motion_body
    rig = body["rig"]
    names, rest, parents = rig.get("alias", rig["names"]), rig["rest"], rig["parents"]
    holder = glb.node(body["name"])
    floor = [0., float(rest[rig["feet"], 1].min()-rest[0, 1]), 0.]
    first = glb.node("Root", holder)
    nodes = []
    for j, name in enumerate(names):
        here = rest[j]-rest[parents[j]] if parents[j] >= 0 else np.array([0., -floor[1], 0.])
        nodes.append(glb.node(name, nodes[parents[j]] if parents[j] >= 0 else first, translation=here.astype(np.float32).tolist()))
    # The bind pose stands on the floor under its hips, as the nodes do without an animation.
    stand = rest-rest[0]-np.array(floor)
    binds = np.tile(np.eye(4), (len(names)+1, 1, 1))
    binds[1:, 3, :3] = -stand
    strands, bones = strand_bones(glb, body, nodes, stand)
    binds = np.concatenate((binds, *(np.linalg.inv(row["bind"]).swapaxes(1, 2) for row in strands)))
    binds[:, :, 3] = [0., 0., 0., 1.]
    skin = glb.put("skins", dict(name=body["name"], inverseBindMatrices=glb.accessor(binds, "MAT4"), skeleton=first, joints=[first, *nodes, *bones]))
    look, suit = {}, SUITS[(len(glb.doc["skins"])-1) % len(SUITS)]
    for kind, row in motion_body.MATERIALS.items():
        look[kind] = glb.material(f"suit {len(glb.doc['skins'])}", suit, row["rough"]) if kind == "suit" and suit else glb.material(kind, row["color"], row["rough"])
    rows = [primitive(glb, dict(part, points=part["points"]-rest[0]-np.array(floor)), look[kind]) for kind, part in motion_body.build(rig, body["size"]).items()]
    glb.node(body["name"]+" body", holder, mesh=glb.put("meshes", dict(name=body["name"]+" body", primitives=rows)), skin=skin)
    for name, kind, part in strand_skins(strands, len(names)):
        look = glb.material(kind, LOOSE[kind][0], .75, sided=kind == "cape")
        glb.node(f"{body['name']} {name}", holder, mesh=glb.put("meshes", dict(name=name, primitives=[primitive(glb, part, look)])), skin=skin)
    mask = None
    if body["face"]:
        import motion_mask
        parts = motion_mask.build(rig, body["size"])
        rows = [dict(primitive(glb, dict(part, points=part["points"]-rest[0]-np.array(floor)), glb.material(name, *motion_mask.COLORS[name], sided=True)),
                     targets=[dict(POSITION=glb.accessor(row, "VEC3", target=34962, bounds=True)) for row in part["offsets"]]) for name, part in parts.items()]
        if rows:
            mask = glb.node(body["name"]+" face", holder, skin=skin, mesh=glb.put("meshes", dict(
                name=body["name"]+" face", primitives=rows, weights=[0.]*len(motion_mask.TARGETS), extras=dict(targetNames=list(motion_mask.TARGETS)))))
    loose = [dict(name=row["name"], kind=row["kind"], joint=row["joint"], bones=[glb.doc["nodes"][k]["name"] for k in row["nodes"]]) for row in strands]
    return dict(body=[first, *nodes], strands=strands, mask=mask), dict(name=body["name"], skeleton=rig["name"], joints=names, root="Root", **({"chains": loose} if loose else {}), **({"characterScale": body["size"]} if body["size"] != 1. else {}),
                                 **({"humanoid": humanoid(names)} if not rig["name"].startswith("g1") else {}))


def strand_poses(body, row):
    """Every piece of a chain as seen from the one before it, the first one from the joint that it hangs on."""
    import numpy as np
    j = body["rig"].get("alias", body["rig"]["names"]).index(row["joint"])
    turned = np.concatenate((body["world"][:, j][:, None], row["turned"]), axis=1)
    at = np.concatenate((body["xyz"][:, j][:, None], row["at"][:, :-1]), axis=1)
    back = turned[:, :-1].swapaxes(-1, -2)
    return back @ turned[:, 1:], np.einsum("nkij,nkj->nki", back, np.diff(at, axis=1)), j


def strand_bones(glb, body, nodes, stand):
    """A bone for every piece. They are bound as they hang in the first frame."""
    import numpy as np
    from motion_take import quaternions
    rows, bones = [], []
    for row in body["chains"]:
        turned, moved, j = strand_poses(body, row)
        # Blender and Godot give a point in a name a meaning of their own.
        parent, over, mine, bind, name = nodes[j], np.eye(4), [], [], row["name"].replace(".", "-")
        over[:3, 3] = stand[j]
        for k in range(turned.shape[1]):
            here = np.eye(4)
            here[:3, :3], here[:3, 3] = turned[0, k], moved[0, k]
            over = over @ here
            parent = glb.node(f"{name} {k+1}", parent, translation=moved[0, k].astype(np.float32).tolist(), rotation=_unit(quaternions(turned[:1, k])[0]))
            mine.append(parent)
            bind.append(over)
        rows.append(dict(row, nodes=mine, bind=np.array(bind), first=len(bones)))
        bones += mine
    return rows, bones


def strand_skins(rows, joints):
    """(name, kind, part) of what is seen: a tube along each chain, a surface between those that belong to one cloth."""
    import numpy as np
    from motion_body import Mesh
    clothes = {}
    for row in rows:
        clothes.setdefault(row.get("cloth", row["name"]), []).append(row)
    total = joints+sum(len(row["nodes"]) for row in rows)
    for name, group in clothes.items():
        group.sort(key=lambda row: row.get("column", 0))
        mesh, kind = Mesh(total), group[0]["kind"] if group[0]["kind"] in LOOSE else "rope"
        lines, shares = [], []
        for row in group:
            n, first = len(row["nodes"]), joints+row["first"]
            tip = row["bind"][-1, :3, 3]-row["bind"][-1, :3, 1]*np.linalg.norm(row["at"][0, -1]-row["at"][0, -2])
            lines.append(np.concatenate((row["bind"][:, :3, 3], [tip])))
            shares.append(mesh.shares([[(first+max(0, k-1), .5), (first+min(n-1, k), .5)] for k in range(n+1)]))
        if len(group) > 1 and len({len(line) for line in lines}) == 1:
            wide, long = len(lines), len(lines[0])
            i, k = np.meshgrid(np.arange(wide-1), np.arange(long-1), indexing="ij")
            a = (i*long+k).ravel()
            faces = np.concatenate((np.stack((a, a+long, a+long+1), 1), np.stack((a, a+long+1, a+1), 1)))
            mesh.add("part", np.concatenate(lines), faces, np.concatenate(shares))
        else:
            _, flat, end = LOOSE[kind]
            for row, line, share in zip(group, lines, shares):
                along = np.concatenate((line[1:]-line[:-1], line[-1:]-line[-2:-1]))
                along[1:-1] += line[1:-1]-line[:-2]
                sizes = row["radius"]*np.linspace(1., end, len(line))
                mesh.tube("part", line, along, row["bind"][0, :3, 0], np.stack((sizes, sizes*flat), 1), share, count=12)
        yield name, kind, mesh.finish()["part"]


def heading(turned, loop=False, soft=4.):
    """Where the body as a whole faces, in radians about the vertical. The sway of the hips with every step stays on the hips.

    A body that is upside down in a roll faces nowhere. There the heading goes over from before to after. Any curve would keep the
    pose, because the hips turn against it, but a jump in it would show between two frames."""
    import numpy as np
    from motion_take import quaternions
    quat = quaternions(turned)
    sure = np.flatnonzero(np.hypot(quat[:, 1], quat[:, 3]) > .5)
    n, t = len(quat), np.arange(len(quat))
    if not len(sure):
        return np.zeros(n)
    way = np.interp(t, sure, np.unwrap(2*np.arctan2(quat[sure, 1], quat[sure, 3])))
    wide = np.arange(-int(3*soft), int(3*soft)+1)
    share, at = np.exp(-(wide/soft)**2/2), t[:, None]+wide
    if loop and n > 2:
        rounds, at = np.divmod(at, n-1)                      # the last frame is the first one of the next round
        around = way[at]+rounds*(way[-1]-way[0])
    else:
        inside = np.clip(at, 0, n-1)
        around = way[inside]+np.where(at == inside, 0., way[inside]-way[np.clip(2*inside-at, 0, n-1)])
    return around @ share/share.sum()


def act(movie, made, body, ground=0., loop=False):
    """The root goes along on the floor and turns with the body, the hips move against it. Together they are where the master has them."""
    import numpy as np
    from motion_take import quaternions
    nodes = made["body"]
    way, half = body["root"]*[1., 0., 1.]+[0., ground, 0.], heading(body["local"][:, 0], loop)/2
    turned = np.stack((0*half, np.sin(half), 0*half, np.cos(half)), axis=1)
    c, s = np.cos(2*half), np.sin(2*half)
    back = np.stack((np.stack((c, 0*c, -s), -1), np.stack((0*c, 0*c+1, 0*c), -1), np.stack((s, 0*c, c), -1)), -2)
    movie.track(nodes[0], "translation", way)
    movie.track(nodes[0], "rotation", turned)
    movie.track(nodes[1], "translation", body["root"]-way)
    turns = quaternions(np.concatenate((back[:, None] @ body["local"][:, :1], body["local"][:, 1:]), axis=1))
    for j, node in enumerate(nodes[1:]):
        movie.track(node, "rotation", turns[:, j])
    if made.get("mask") is not None:
        import motion_mask
        movie.track(made["mask"], "weights", motion_mask.weights(body["face"] or {}, len(turns)))
    for bones, row in zip(made["strands"], body["chains"]):
        turned, moved, _ = strand_poses(body, row)
        turned = quaternions(turned)
        for k, node in enumerate(bones["nodes"]):
            movie.track(node, "translation", moved[:, k], still=2e-5)
            movie.track(node, "rotation", turned[:, k])


# ---- things and cameras -----------------------------------------------------------------------------------------------

def flat(triangles):
    """Corners of its own for every triangle, so that edges stay sharp."""
    import numpy as np
    way = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-12)
    return dict(points=triangles.reshape(-1, 3), normals=way.repeat(3, axis=0), indices=np.arange(3*len(triangles)))


def torus(radius, thickness, around=32, across=10):
    import numpy as np
    a, b = np.meshgrid(np.arange(around)*2*np.pi/around, np.arange(across)*2*np.pi/across, indexing="ij")
    out = np.stack((np.cos(a), 0*a, np.sin(a)), -1)
    normals = out*np.cos(b)[..., None]+np.array([0., 1., 0.])*np.sin(b)[..., None]
    i, k = np.meshgrid(np.arange(around), np.arange(across), indexing="ij")
    at = lambda i, k: (i % around*across+k % across).ravel()  # noqa: E731
    faces = np.concatenate((np.stack((at(i, k), at(i, k+1), at(i+1, k+1)), 1), np.stack((at(i, k), at(i+1, k+1), at(i+1, k)), 1)))
    return dict(points=(out*radius+normals*thickness/2).reshape(-1, 3), normals=normals.reshape(-1, 3), indices=faces.ravel())


def solid(part):
    """The shape of a thing in its own space. What is long or round lies along y."""
    import numpy as np
    from motion_body import Mesh, UP, LEFT
    if part["type"] == "ring":
        return torus(*part["size"])
    if part["type"] == "convex":
        return flat(np.array([[part["points"][face[k]] for k in (0, i, i+1)] for face in part["faces"] for i in range(1, len(face)-1)]))
    if part["type"] == "box":
        corners, normals, faces = [], [], []
        for axis in range(3):
            for sign in (-1., 1.):
                out, one = np.eye(3)[axis]*sign, np.eye(3)[(axis+1) % 3]
                other = np.cross(out, one)
                k = len(corners)
                corners += [(out+one*a+other*b)*np.array(part["size"])/2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                normals += [out]*4
                faces += [k, k+1, k+2, k, k+2, k+3]
        return dict(points=np.array(corners), normals=np.array(normals), indices=np.array(faces))
    mesh, radius = Mesh(1), part["size"][0]
    if part["type"] == "sphere":
        at = np.radians(np.linspace(-90, 90, 13)[1:-1])
        mesh.tube("thing", [UP*radius*np.sin(t) for t in at], [UP]*len(at), LEFT, [radius*np.cos(t) for t in at], [[1.]]*len(at), count=24, caps=(.13, .13))
    else:
        # A cylinder has nearly flat ends within its length, a capsule round ones beyond it.
        bulge = 1. if part["type"] == "capsule" else min(.12, part["size"][1]/4/radius)
        half = part["size"][1]/2-(0. if bulge == 1. else radius*bulge)
        mesh.tube("thing", [-UP*half, UP*half], [UP]*2, LEFT, [radius]*2, [[1.]]*2, count=24, caps=(bulge, bulge))
    return mesh.finish()["thing"]


def thing(glb, row, movie, color):
    """One node that moves, with a node for every shape of it."""
    import numpy as np
    from motion_take import quaternions
    turns = quaternions(row["turned"])
    first = dict(translation=row["at"][0].astype(np.float32).tolist(), rotation=_unit(turns[0]))
    alone = row["parts"][0] if len(row["parts"]) == 1 else None
    if alone and not np.abs(alone["at"]).any() and np.array_equal(alone["turn"], np.eye(3)):
        node = glb.node(row["name"], mesh=_mesh(glb, row["name"], alone, color), **first)
    else:
        node = glb.node(row["name"], **first)
        for part in row["parts"]:
            glb.node(f"{row['name']} {part['name']}", node, mesh=_mesh(glb, part["name"], part, color), translation=np.asarray(part["at"], np.float32).tolist(),
                     rotation=_unit(quaternions(part["turn"][None])[0]))
    if not row["fixed"]:
        movie.track(node, "translation", row["at"])
        movie.track(node, "rotation", turns)


def _unit(quat):
    import numpy as np
    return np.asarray(quat, np.float32).tolist()


def _mesh(glb, name, part, color):
    if part.get("kind") in KINDS:
        color = glb.material(part["kind"], KINDS[part["kind"]], .1 if part["kind"] == "glass" else .7)
    return glb.put("meshes", dict(name=name, primitives=[primitive(glb, solid(part), color, skin=False)]))


def camera(glb, film, movie):
    """glTF cannot change a lens on the way. Every shot has a camera of its own, so its first lens is its lens."""
    import numpy as np
    from motion_take import camera_turns, quaternions
    turns = quaternions(camera_turns(film))
    lens = glb.put("cameras", dict(name=film["name"], type="perspective", perspective=dict(yfov=math.radians(float(film["fov"][0])), znear=.05, zfar=1000.)))
    node = glb.node(film["name"], camera=lens, translation=film["eye"][0].astype(np.float32).tolist(), rotation=_unit(turns[0]))
    if len(film["eye"]) > 1:
        movie.track(node, "translation", film["eye"], film["start"])
        movie.track(node, "rotation", turns, film["start"])


def lenses(take):
    """The cameras whose lens changes on the way, in words. Only a path that somebody gave can do that."""
    names = [film["name"] for film in take["cameras"] if max(film["fov"])-min(film["fov"]) > .01]
    return [f"The lens of {', '.join(names[:8])}{' and more' if len(names) > 8 else ''} changes on the way. A camera in a GLB has one lens, here the one of its first frame. lens.json has "
            "that of every frame."] if names else []


def told(take, name):
    """What extras say about one clip."""
    return dict(name=name, frames=take["frames"], fps=take["fps"], **({"loop": True} if take["loop"] else {}), **({"sourceSha256": take["sha256"]} if take["sha256"] else {}),
                marks=[{key: row[key] for key in ("frame", "endFrame", "kind", "label") if key in row} for row in take["marks"]
                       if row["kind"] in ("key", "seam", "takeoff", "landing", "event", "contact")][:200])


def build(take, name="Motion", more=()):
    """The whole file as bytes. more: (take, name) of further clips that the same character plays, each an animation of its own."""
    glb = Glb()
    # Godot plays a clip in a circle when its name ends like this. Other programs show the name only.
    clips = [(row, title+"-loop" if row["loop"] else title) for row, title in ((take, name), *more)]
    # The figure has a face if any of its clips moves one.
    faces = [next((row["bodies"][k]["face"] for row, _ in clips if row["bodies"][k]["face"]), body["face"]) for k, body in enumerate(take["bodies"])]
    people = [character(glb, dict(body, face=face)) for body, face in zip(take["bodies"], faces)]
    for row, title in clips:
        movie = Animation(glb, title, row["frames"], row["fps"])
        for (made, _), body in zip(people, row["bodies"]):
            act(movie, made, body, row["ground"], row["loop"])
        if not more:
            surroundings(glb, row, movie)
        movie.done()
    glb.doc["extras"] = dict(schema=SCHEMA, fps=take["fps"], frames=take["frames"], unit="m", up="Y", forward="Z", **({"sourceSha256": take["sha256"]} if take["sha256"] else {}),
                             characters=[row for _, row in people], clips=[told(*row) for row in clips], **({"notes": take["notes"][:8]} if take["notes"] else {}))
    if owed := motion_credits.now():
        glb.doc["asset"]["copyright"] = ". ".join(map(motion_credits.line, owed))
        glb.doc["extras"]["credits"] = owed
    return glb.bytes()


def surroundings(glb, take, movie):
    moving = 0
    for row in take["things"]:
        moving += not row["fixed"]
        look = ("scene", STANDS) if row["fixed"] else (f"thing {(moving-1) % len(THING)+1}", THING[(moving-1) % len(THING)])
        thing(glb, row, movie, glb.material(*look, .7))
    for film in take["cameras"]:
        camera(glb, film, movie)


# ---- reading it back --------------------------------------------------------------------------------------------------

def read(raw):
    """The document and a function that gives the numbers of an accessor."""
    import numpy as np
    magic, version, total, size, tag = struct.unpack_from("<4sIII4s", raw)
    if (magic, version, total, tag) != (b"glTF", 2, len(raw), b"JSON"):
        raise ValueError("Not a GLB")
    doc, start = json.loads(raw[20:20+size]), 28+size

    def numbers(index):
        row = doc["accessors"][index]
        view = doc["bufferViews"][row["bufferView"]]
        dtype = {FLOAT: "<f4", USHORT: "<u2", UINT: "<u4", UBYTE: "u1"}[row["componentType"]]
        return np.frombuffer(raw, dtype, row["count"]*WIDTH[row["type"]], start+view["byteOffset"]).reshape(row["count"], -1)
    return doc, numbers


def places(raw, frames, clip=0):
    """Where the file itself puts the joints of every character in some frames of a clip, as a player would compute it."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    doc, numbers = read(raw)
    count, moving, movie = doc["extras"]["clips"][clip]["frames"], {}, doc["animations"][clip]
    for channel in movie["channels"]:
        sampler = movie["samplers"][channel["sampler"]]
        values = numbers(sampler["output"])
        moving[channel["target"]["node"], channel["target"]["path"]] = (values if len(values) == count else values[np.zeros(count, int)])[frames].astype(float)
    parent = {child: k for k, row in enumerate(doc["nodes"]) for child in row.get("children", ())}
    world = {}

    def at(k):
        if k not in world:
            row = doc["nodes"][k]
            move = moving.get((k, "translation"), np.tile(row.get("translation", (0., 0., 0.)), (len(frames), 1)))
            turn = Rotation.from_quat(moving.get((k, "rotation"), np.tile(row.get("rotation", (0., 0., 0., 1.)), (len(frames), 1)))).as_matrix()
            if k in parent:
                over, base = at(parent[k])
                move, turn = base+np.einsum("nij,nj->ni", over, move), over @ turn
            world[k] = turn, move
        return world[k]
    return [np.stack([at(k)[1] for k in skin["joints"][1:]], axis=1) for skin in doc["skins"]]


def about(path, digest):
    """Facts for the receipt, or None if this is not the file of these bytes."""
    try:
        doc, _ = read(path.read_bytes())
        extras = doc["extras"]
        if extras["schema"] != SCHEMA or extras["sourceSha256"] != digest:
            return None
        body = extras["characters"][0]
        return dict(frames=extras["frames"], fps=extras["fps"], joints=len(body["joints"]), skeleton=body["skeleton"], sourceSha256=digest)
    except (OSError, ValueError, LookupError, TypeError, struct.error):
        return None


def deliver(job, args, result, progress=lambda stage: None):
    """The GLB of the master that a job just made. It was asked for, so a failure fails the job."""
    from motion_hyperlink import sha256
    from motion_take import load
    progress("writing the GLB")
    path = job/"motion.npz"
    return write(job/"motion.glb", load(path, name=f"jobs/{job.name}/motion.npz", sha256=sha256(path), folder=job, args=args, result=result), label(job.name))


def convert(job, args, progress=lambda stage: None):
    """kimodo_convert to glb: any motion in the studio as it is, nothing is computed again."""
    from motion_take import asked, existing
    progress("writing the GLB")
    parts = args["source"].split("/")
    name = args.get("clipName", label(parts[1] if parts[0] == "jobs" else ""))
    return write(job/"motion.glb", asked(args), name, [(existing(row["source"], args.get("sourceFps", 30)), row["name"]) for row in args.get("clips", ())])


def label(name):
    """The clip name that an editor lists. Files of several jobs stay apart in one project."""
    return "Ruyi "+name[:8] if len(name) == 32 else "Ruyi motion"


def alike(take, more):
    """Clips of one character: the same joints in the same size. The set holds the person alone."""
    first = take["bodies"][0]
    for row, name in more:
        body = row["bodies"][0]
        if body["rig"]["name"] != first["rig"]["name"] or body["size"] != first["size"]:
            raise ValueError(f"The clip {name!r} belongs to {body['rig']['name']} at size {body['size']:g}, the first one to {first['rig']['name']} at {first['size']:g}. "
                             "One file holds the clips of one character. Join human skeletons with motion_compose first, or write a file for each.")
    known = [[(chain["name"], chain["joint"], chain["at"].shape[1]) for chain in row["bodies"][0]["chains"]] for row, _ in ((take, ""), *more)]
    if any(row != known[0] for row in known):
        for row, _ in ((take, ""), *more):
            row["bodies"][0]["chains"] = []
        take["notes"].append("Hair and cloth were left out, because not every clip has the same.")
    left = sorted({thing["name"] for row, _ in ((take, ""), *more) for thing in row["things"]})
    take["notes"] += [note for row, _ in more for note in row["notes"]]
    if left:
        take["notes"].append(f"A set of clips has the character alone. Left out: {', '.join(left[:8])}{' and more' if len(left) > 8 else ''}. The GLB of a single clip has them.")


def write(path, take, name="Motion", more=()):
    """Write the file, read it back and compare its joints with the masters."""
    import numpy as np
    if more:
        alike(take, more)
    raw, error, checked = build(take, name, more), 0., 0
    for k, row in enumerate((take, *(row for row, _ in more))):
        frames = np.unique(np.linspace(0, row["frames"]-1, min(row["frames"], 121), dtype=int))
        checked += len(frames)
        for found, body in zip(places(raw, frames, k), row["bodies"]):
            known = np.concatenate((body["xyz"], *(chain["at"][:, :-1] for chain in body["chains"])), axis=1)
            away = float(np.linalg.norm(found-known[frames], axis=-1).max())
            # A millimetre. Far from the origin single precision is coarser than that.
            if not away <= max(1e-3, 8*float(np.finfo(np.float32).eps)*float(np.abs(body["xyz"]).max())):
                raise ValueError(f"The GLB differs from the master by {away} m")
            error = max(error, away)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)
    doc, _ = read(raw)
    moving, notes = sum(not row["fixed"] for row in take["things"]), take["notes"]+([] if more else lenses(take))
    return dict(file=path.name, bytes=len(raw), frames=take["frames"], fps=take["fps"], joints=len(take["bodies"][0]["rig"]["names"]), characters=len(take["bodies"]),
                clips=[{key: clip[key] for key in ("name", "frames", "loop") if key in clip} for clip in doc["extras"]["clips"]],
                **(dict(movingThings=moving, standingThings=len(take["things"])-moving, cameras=len(take["cameras"])) if not more else {}),
                framesChecked=checked, maxPositionErrorMetres=round(error, 7), **({"notes": notes} if notes else {}))
