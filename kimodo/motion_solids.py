"""The solid things of a scene: boxes that may be turned, capsules, cylinders, rings and hulls. Distances and meshes.

Admission uses only the standard library. Every solid is written in world metres where the thing that carries it stands
at 0 degrees in its first place, exactly like the boxes of `obstacles` always were.
"""
from functools import cached_property, lru_cache
import json
import math

SHAPES = "box", "capsule", "cylinder", "ring", "convex"
KINDS = "seat", "back", "handle", "wheel", "panel", "frame", "floor", "glass", "body"
_NEEDS = dict(box=("boxMin", "boxMax"), capsule=("from", "to", "radius"), cylinder=("from", "to", "radius"),
              ring=("center", "axis", "radius", "thickness"), convex=("points",))
_FIELDS = {field for fields in _NEEDS.values() for field in fields}
_POINT = dict(type="array", minItems=3, maxItems=3, items=dict(type="number", minimum=-1000, maximum=1000))
_SIZE = dict(type="number", minimum=.001, maximum=100)
PROPERTIES = dict(
    shape=dict(type="string", enum=list(SHAPES), description="Default box. capsule and cylinder take from, to and radius: a pillar, a bar, a tyre. "
               "ring takes center, axis, radius of its middle line and thickness of its rim: a steering wheel. convex takes 4 to 32 points: a slanted "
               "pillar, a roof with a rake."),
    turn=dict(_POINT, description="Only for a box: degrees [pitch, yaw, roll] about its own middle, signs as in pelvis."),
    center=_POINT, axis=_POINT, radius=_SIZE, thickness=_SIZE,
    points=dict(type="array", minItems=4, maxItems=32, items=_POINT),
    soft=dict(type="number", minimum=0, maximum=.3, description="Metres that the body may sink in here at any time: a cushion .06, a back rest .04, a mattress .1."),
    kind=dict(type="string", enum=list(KINDS), description="What it is, for the colour in pictures and for advice. A handle or a wheel may lie in a closed hand."),
    ghost=dict(type="boolean", description="true: only drawn, never checked."),
    **{"from": _POINT, "to": _POINT})
CORNERS = 8
SPACING = .02
_XYZ_BATCH = 128*3


def shape(row):
    return row.get("shape", "box")


def validate(row, where):
    """Refuse a solid that has no volume, or fields of another shape."""
    kind = shape(row)
    gone = [field for field in _NEEDS[kind] if field not in row]
    if gone:
        raise ValueError(f"{where} is a {kind} and needs {', '.join(gone)}")
    extra = sorted(_FIELDS & row.keys()-set(_NEEDS[kind]))
    if extra or "turn" in row and kind != "box":
        raise ValueError(f"{where} is a {kind}, which has no {', '.join(extra or ['turn'])}")
    if kind == "box" and any(a >= b for a, b in zip(row["boxMin"], row["boxMax"])):
        raise ValueError(f"{where}.boxMin must be smaller than boxMax on every axis")
    if kind == "cylinder" and math.dist(row["from"], row["to"]) < 1e-4:
        raise ValueError(f"{where}.from and to are the same place. A cylinder needs a length")
    if kind == "ring" and math.hypot(*row["axis"]) < 1e-6:
        raise ValueError(f"{where}.axis must not be zero")
    if kind == "ring" and row["thickness"] >= 2*row["radius"]:
        raise ValueError(f"{where}.thickness must be smaller than twice its radius")
    if kind == "convex" and _flat(row["points"]):
        raise ValueError(f"{where}.points all lie in one plane. A hull needs a volume")


def _flat(points):
    """Do all points lie in one plane? The largest volume that a corner, its farthest neighbours and a fourth point span."""
    first = points[0]
    ways = [[b-a for a, b in zip(first, point)] for point in points[1:]]
    cross = lambda a, b: [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]  # noqa: E731
    one = max(ways, key=lambda way: math.hypot(*way))
    normal = max((cross(one, way) for way in ways), key=lambda way: math.hypot(*way))
    size = math.hypot(*normal)
    return size < 1e-9 or max(abs(sum(a*b for a, b in zip(normal, way)))/size for way in ways) < 1e-4


def known(row):
    """The solid of this row. The same one again for the same row, so that its hull is made once."""
    return _known(json.dumps(row, sort_keys=True))


@lru_cache(maxsize=256)
def _known(text):
    return Solid(json.loads(text))


def _length(points):
    """Batch of XYZ vectors. Keep the three-term sum in the order used by norm."""
    import numpy as np
    if type(points) is np.ndarray and points.dtype == np.float64 and points.size >= _XYZ_BATCH and points.shape[-1] == 3:
        x, y, z = points[..., 0], points[..., 1], points[..., 2]
        return np.sqrt(x*x+y*y+z*z)
    return np.linalg.norm(points, axis=-1)


class Solid:
    """One row of obstacles, ready to be measured and drawn."""

    def __init__(self, row):
        import numpy as np
        self.row, self.name, self.shape = row, row.get("name", ""), shape(row)
        self.carrier, self.soft, self.kind = row.get("object"), float(row.get("soft", 0.)), row.get("kind")
        self.ghost = bool(row.get("ghost"))
        take = lambda key: np.array(row[key], float)  # noqa: E731
        if self.shape == "box":
            low, high = take("boxMin"), take("boxMax")
            self.middle, self.half = (low+high)/2, (high-low)/2
            self.turned = turned(row["turn"]) if "turn" in row else np.eye(3)
        elif self.shape == "ring":
            self.middle, self.axis = take("center"), take("axis")/np.linalg.norm(take("axis"))
            self.radius, self.rim = float(row["radius"]), float(row["thickness"])/2
        elif self.shape == "convex":
            self.points = take("points")
            self.middle = (self.points.min(axis=0)+self.points.max(axis=0))/2
        else:
            self.a, self.b, self.radius = take("from"), take("to"), float(row["radius"])
            self.middle = (self.a+self.b)/2

    def __repr__(self):
        return f"Solid({self.name!r}, {self.shape})"

    @cached_property
    def hull(self):
        """Outward planes (normal, offset) and triangles of a convex solid."""
        from scipy.spatial import ConvexHull
        found = ConvexHull(self.points)
        return found.equations[:, :3], found.equations[:, 3], self.points[found.simplices]

    @cached_property
    def corners(self):
        """Points that span it: what its bounds and the planes it blocks are taken from."""
        import numpy as np
        if self.shape == "convex":
            return self.points
        if self.shape == "box":
            sides = np.array([[k >> axis & 1 for axis in range(3)] for k in range(CORNERS)])*2.-1.
            return self.middle+(sides*self.half) @ self.turned.T
        reach = self.radius+self.rim if self.shape == "ring" else self.radius
        along = self.axis if self.shape == "ring" else (self.b-self.a)/max(np.linalg.norm(self.b-self.a), 1e-9)
        ends = (self.middle-self.axis*self.rim, self.middle+self.axis*self.rim) if self.shape == "ring" else (
            (self.a-along*self.radius, self.b+along*self.radius) if self.shape == "capsule" else (self.a, self.b))
        one, other = across(along)
        return np.array([end+reach*(np.cos(v)*one+np.sin(v)*other) for end in ends for v in np.linspace(0, 2*np.pi, 13)[:-1]])

    @cached_property
    def bounds(self):
        return self.corners.min(axis=0), self.corners.max(axis=0)

    def distance(self, points, within=.3):
        """Metres from the surface, below zero inside. Any (..., 3). A hull is exact up to `within` metres away and too near beyond that,
        but never nearer than `within`. Who only asks what is close saves the way to every triangle."""
        import numpy as np
        if self.shape == "box":
            away = np.abs((points-self.middle) @ self.turned)-self.half
            # Many thousands of skin points, each with just three coordinates.
            # Keep the same x+y+z reduction order. Only overwrite this temporary.
            if type(away) is np.ndarray and away.dtype == np.float64 and away.size >= _XYZ_BATCH and away.shape[-1] == 3:
                x, y, z = away[..., 0], away[..., 1], away[..., 2]
                inner = np.maximum(np.maximum(x, y), z)
                np.minimum(inner, 0., out=inner)
                np.maximum(away, 0., out=away)
                np.square(away, out=away)
                return np.sqrt((x+y)+z)+inner
            return np.linalg.norm(np.maximum(away, 0.), axis=-1)+np.minimum(away.max(axis=-1), 0.)
        if self.shape == "capsule":
            return _length(points-self._on_line(points))-self.radius
        if self.shape == "cylinder":
            way = self.b-self.a
            size = np.linalg.norm(way)
            delta = points-self.middle
            along = delta @ (way/size)
            wide = _length(delta-along[..., None]*(way/size))
            return _corner(np.abs(along)-size/2, wide-self.radius)
        if self.shape == "ring":
            delta = points-self.middle
            along = delta @ self.axis
            wide = _length(delta-along[..., None]*self.axis)
            return np.hypot(wide-self.radius, along)-self.rim
        normals, offsets, _ = self.hull
        flat = (points @ normals.T+offsets).max(axis=-1)
        near = (flat > 1e-9) & (flat < within)
        if near.any():
            flat = np.where(near, flat, flat)
            flat[near] = np.linalg.norm(points[near]-self._on_hull(points[near]), axis=-1)
        return flat

    def _on_line(self, points):
        import numpy as np
        way = self.b-self.a
        t = np.clip((points-self.a) @ way/max(way @ way, 1e-12), 0., 1.)
        return self.a+t[..., None]*way

    def _on_hull(self, points):
        """The nearest place on the surface of a hull, (n, 3), for points outside."""
        import numpy as np
        from motion_rules import rule
        # A small query spends most of its time entering the same NumPy operations once per face.
        # Bound the product as well as the point count. Big arrays stay on the one-face-at-a-time path.
        if (rule() >= 19 and type(points) is np.ndarray and points.dtype == np.float64
                and points.ndim == 2 and points.shape[1] == 3 and points.flags.c_contiguous
                and 0 < len(points) <= 1024 and np.isfinite(points).all()):
            faces = self.hull[2]
            if (type(faces) is np.ndarray and faces.dtype == np.float64 and faces.shape[1:] == (3, 3)
                    and 4 <= len(faces) <= 60 and len(faces)*len(points) <= 16384 and np.isfinite(faces).all()):
                projected = _project_faces(points, faces)
                if projected is not None:
                    return projected
        best, place = np.full(len(points), np.inf), np.zeros_like(points)
        for corners in self.hull[2]:
            at = on_triangle(points, *corners)
            away = np.linalg.norm(points-at, axis=1)
            place = np.where((away < best)[:, None], at, place)
            best = np.minimum(best, away)
        return place

    def surface(self, points):
        """The nearest place on the surface, (n, 3). For a point inside too."""
        import numpy as np
        points = np.asarray(points, float)
        if self.shape == "box":
            local = (points-self.middle) @ self.turned
            held = np.clip(local, -self.half, self.half)
            inside, gap = (np.abs(local) < self.half).all(axis=1), self.half-np.abs(local)
            k, rows = gap.argmin(axis=1), np.arange(len(points))
            held[rows[inside], k[inside]] = np.where(local[rows, k] < 0, -1., 1.)[inside]*self.half[k[inside]]
            return self.middle+held @ self.turned.T
        if self.shape == "convex":
            normals, offsets, _ = self.hull
            depth = points @ normals.T+offsets
            k = depth.argmax(axis=1)
            flat = points-depth[np.arange(len(points)), k][:, None]*normals[k]
            outside = depth.max(axis=1) > 0
            if outside.any():
                flat[outside] = self._on_hull(points[outside])
            return flat
        if self.shape == "cylinder":
            way = (self.b-self.a)/np.linalg.norm(self.b-self.a)
            size = np.linalg.norm(self.b-self.a)/2
            along = (points-self.middle) @ way
            side = points-self.middle-along[:, None]*way
            wide = np.linalg.norm(side, axis=1)
            out = side/np.maximum(wide, 1e-9)[:, None]
            cap = (size-np.abs(along) < self.radius-wide) & (wide < self.radius)
            held, reach = np.where(cap, np.where(along < 0, -size, size), np.clip(along, -size, size)), np.where(cap, wide, self.radius)
            beyond = (np.abs(along) > size) & (wide < self.radius)
            reach = np.where(beyond, wide, reach)
            return self.middle+held[:, None]*way+reach[:, None]*out
        if self.shape == "ring":
            along = (points-self.middle) @ self.axis
            side = points-self.middle-along[:, None]*self.axis
            line, size = self.middle+side/np.maximum(np.linalg.norm(side, axis=1), 1e-9)[:, None]*self.radius, self.rim
        else:
            line, size = self._on_line(points), self.radius
        way = points-line
        return line+way/np.maximum(np.linalg.norm(way, axis=1), 1e-9)[:, None]*size

    def out(self, points):
        """The unit way to the surface from inside, and away from it outside, (n, 3)."""
        import numpy as np
        points = np.asarray(points, float)
        way = (self.surface(points)-points)*np.where(self.distance(points) < 0, 1., -1.)[:, None]
        size = np.linalg.norm(way, axis=1, keepdims=True)
        return np.where(size > 1e-9, way/np.maximum(size, 1e-9), [0., 1., 0.])

    def planes(self):
        """Directions through which a body part can leave it: the faces of a box or a hull, the sides of the others."""
        import numpy as np
        if self.shape == "box":
            return np.concatenate((self.turned.T, -self.turned.T))
        if self.shape == "convex":
            return np.unique(self.hull[0].round(4), axis=0)
        along = self.axis if self.shape == "ring" else (self.b-self.a)/max(np.linalg.norm(self.b-self.a), 1e-9)
        one, other = across(along)
        return np.array([along, -along]+[np.cos(v)*one+np.sin(v)*other for v in np.linspace(0, 2*np.pi, 13)[:-1]])

    @cached_property
    def samples(self):
        """Places all over its surface, about 2 cm apart, to ask whether some of it is inside a limb."""
        import numpy as np
        points, faces = self.mesh()
        rows = []
        for face in faces:
            a = points[face[0]]
            for k in range(1, len(face)-1):
                b, c = points[face[k]], points[face[k+1]]
                n = min(120, max(1, int(math.ceil(max(np.linalg.norm(b-a), np.linalg.norm(c-a), np.linalg.norm(c-b))/SPACING))))
                i, j = np.meshgrid(np.arange(n+1), np.arange(n+1), indexing="ij")
                keep = i+j <= n
                rows.append(a+(i[keep]/n)[:, None]*(b-a)+(j[keep]/n)[:, None]*(c-a))
        return np.concatenate(rows)

    @cached_property
    def sample_tree(self):
        from scipy.spatial import cKDTree
        return cKDTree(self.samples)

    @cached_property
    def slim(self):
        """Its second smallest size: a hand closes around what is thin twice, and only that."""
        import numpy as np
        if self.shape == "ring":
            return 2*self.rim
        if self.shape == "box":
            return float(np.sort(2*self.half)[1])
        if self.shape == "convex":
            away = self.points-self.points.mean(axis=0)
            return float(np.sort(np.ptp(away @ np.linalg.svd(away, full_matrices=False)[2].T, axis=0))[1])
        return min(2*self.radius, 2*self.radius+float(np.linalg.norm(self.b-self.a)))

    def places(self, points, reach):
        """Places on its surface, about 2 cm apart, that are within `reach` metres of these points, however long it is, and the nearest one to each:
        where a bone goes through a pane it is deepest, and that must not depend on how the others happen to lie."""
        import numpy as np
        points, reach = np.asarray(points, float), np.broadcast_to(np.asarray(reach, float), len(points))
        low, high = self.bounds
        if (high-low).max() <= 120*SPACING:
            return np.concatenate((self.samples[sorted({k for row in self.sample_tree.query_ball_point(points, reach) for k in row})], self._nearest(points, reach)))
        # 2 cm apart all over a wall of 40 m are millions. Only the piece near the points is asked, without the ends that cutting it makes.
        found = self._piece(points, float(reach.max()))
        near = (((found[:, None]-points[None])**2).sum(axis=2) < reach**2).any(axis=1)
        return np.concatenate((found[near], self._nearest(points, reach)))

    def _nearest(self, points, reach):
        import numpy as np
        near = self.surface(points)
        return near[np.linalg.norm(near-points, axis=1) < reach]

    def _piece(self, points, reach):
        import numpy as np
        if self.shape == "box":
            local = (points-self.middle) @ self.turned
            low, high = np.maximum(-self.half, local.min(axis=0)-reach), np.minimum(self.half, local.max(axis=0)+reach)
            if (low >= high).any():
                return np.zeros((0, 3))
            row = dict(boxMin=low.tolist(), boxMax=high.tolist())
            places = Solid(row).samples @ self.turned.T+self.middle
        elif self.shape in ("capsule", "cylinder"):
            size = float(np.linalg.norm(self.b-self.a))
            along = (self.b-self.a)/size
            t = (points-self.a) @ along
            low, high = max(0., float(t.min())-reach), min(size, float(t.max())+reach)
            if low >= high:
                low, high = (0., min(size, reach)) if high <= 0. else (max(0., size-reach), size)
            places = Solid(dict(self.row, **{"from": (self.a+along*low).tolist(), "to": (self.a+along*high).tolist()})).samples
        else:
            return np.concatenate([_on_face(points, reach, *corners) for corners in self.triangles])
        return places[np.abs(self.distance(places)) < 1e-3]

    @cached_property
    def triangles(self):
        points, faces = self.mesh()
        return [(points[face[0]], points[face[k]], points[face[k+1]]) for face in faces for k in range(1, len(face)-1)]

    def mesh(self):
        """Vertices and faces (lists of vertex numbers, outwards) to draw it."""
        import numpy as np
        if self.shape == "box":
            return self.corners, [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]]
        if self.shape == "convex":
            return _polygons(*self.hull, self.points)
        turns = np.linspace(0, 2*np.pi, 49 if self.shape == "ring" else 25)[:-1]
        along = self.axis if self.shape == "ring" else (self.b-self.a)/max(np.linalg.norm(self.b-self.a), 1e-9)
        one, other = across(along)
        out = np.cos(turns)[:, None]*one+np.sin(turns)[:, None]*other
        if self.shape == "ring":
            loops = [self.middle+out*(self.radius+self.rim*np.cos(v))+along*self.rim*np.sin(v) for v in np.linspace(0, 2*np.pi, 15)[:-1]]
            return np.concatenate(loops), _tube(len(loops), len(turns), closed=True)
        if self.shape == "cylinder":
            loops = [self.a+out*self.radius, self.b+out*self.radius]
        else:
            domes = np.linspace(0, np.pi/2, 5)[:-1]
            loops = [self.a+out*self.radius*np.cos(v)-along*self.radius*np.sin(v) for v in domes[::-1]]+[
                self.b+out*self.radius*np.cos(v)+along*self.radius*np.sin(v) for v in domes]
        n = len(turns)
        return np.concatenate(loops), [*_tube(len(loops), n), list(range(n))[::-1], list(range((len(loops)-1)*n, len(loops)*n))]


def _on_face(points, reach, a, b, c):
    """Places of one triangle about 2 cm apart near these points, its edges too."""
    import numpy as np
    near = on_triangle(points, a, b, c)
    near = near[np.linalg.norm(points-near, axis=1) < reach]
    normal = np.cross(b-a, c-a)
    size = float(np.linalg.norm(normal))
    if not len(near) or size < 1e-12:
        return near
    one = (b-a)/np.linalg.norm(b-a)
    other = np.cross(normal/size, one)
    steps = np.arange(-math.ceil(reach/SPACING), math.ceil(reach/SPACING)+1)
    i, j = (v.ravel() for v in np.meshgrid(steps, steps, indexing="ij"))
    cells = np.unique(np.concatenate([np.stack((i+round(float((q-a) @ one)/SPACING), j+round(float((q-a) @ other)/SPACING)), axis=1) for q in near]), axis=0)
    flat = a+SPACING*(cells[:, :1]*one+cells[:, 1:]*other)
    v, w = np.cross(flat-a, c-a) @ normal/size**2, np.cross(b-a, flat-a) @ normal/size**2
    rows = [near, flat[(v >= 0) & (w >= 0) & (v+w <= 1)]]
    for p, q in ((a, b), (b, c), (c, a)):
        long = float(np.linalg.norm(q-p))
        t = np.unique(np.concatenate([steps+round(float((x-p) @ (q-p))/long/SPACING) for x in near]))*SPACING
        rows.append(p+(q-p)*(t[(t >= 0) & (t <= long)]/long)[:, None])
    return np.concatenate(rows)


def _corner(a, b):
    import numpy as np
    return np.hypot(np.maximum(a, 0.), np.maximum(b, 0.))+np.minimum(np.maximum(a, b), 0.)


def _tube(loops, n, closed=False):
    return [[k*n+i, k*n+(i+1) % n, (k+1) % loops*n+(i+1) % n, (k+1) % loops*n+i] for k in range(loops if closed else loops-1) for i in range(n)]


def _polygons(normals, offsets, triangles, points):
    """The flat faces of a hull, each as one polygon, so that a drawing shows its edges and not its triangles."""
    import numpy as np
    faces, done = [], []
    for normal, offset in zip(normals, offsets):
        if any(normal @ other > .9999 for other in done):
            continue
        done.append(normal)
        flat = np.flatnonzero(np.abs(points @ normal+offset) < 1e-5)
        one, other = across(normal)
        away = points[flat]-points[flat].mean(axis=0)
        faces.append(flat[np.argsort(np.arctan2(away @ other, away @ one))].tolist())
    return points, faces


def across(way):
    """Two unit directions at right angles to this one and to each other, right handed with it."""
    import numpy as np
    # A ball has no long side. Any direction will do for it.
    way = way/np.linalg.norm(way) if np.linalg.norm(way) > 1e-9 else np.array([0., 1., 0.])
    one = np.cross(np.eye(3)[np.abs(way).argmin()], way)
    one = one/np.linalg.norm(one)
    return one, np.cross(way, one)


def turned(degrees):
    """Pitch, yaw and roll as the pelvis has them: yaw about up, then pitch about the left side, then roll about the front."""
    from scipy.spatial.transform import Rotation
    pitch, yaw, roll = degrees
    return Rotation.from_euler("YXZ", [yaw, pitch, -roll], degrees=True).as_matrix()


def _project_faces(points, faces):
    """Apply on_triangle across a small stack of faces. Preserve the original order for all ties."""
    import numpy as np

    def columns(vectors):
        # Give each vector a 32-byte stride. Unaligned 3-vectors can take a different dot-product path.
        vectors = np.pad(vectors, ((0, 0), (0, 1)))[:, :3]
        squares = np.array([max(v @ v, 1e-18) for v in vectors])[:, None]
        return vectors[:, :, None], squares

    n = len(points)
    # Pad the face stride to an even number of rows and remove the spare row before the dot products.
    aligned = points if n % 2 == 0 else np.vstack((points, points[:1]))
    a, b, c = (faces[:, k, None, :] for k in range(3))
    ab, ac = b-a, c-a
    normal, size = columns(np.cross(ab, ac)[:, 0])
    way = aligned-a
    v = (np.cross(way, ac)[:, :n] @ normal)[..., 0]/size
    w = (np.cross(ab, way)[:, :n] @ normal)[..., 0]/size
    best = a+v[..., None]*ab+w[..., None]*ac
    away = np.where((v >= 0) & (w >= 0) & (v+w <= 1), np.linalg.norm(points-best, axis=-1), np.inf)
    for p, q in ((a, b), (b, c), (c, a)):
        direction, length = columns((q-p)[:, 0])
        t = np.clip(((aligned-p)[:, :n] @ direction)[..., 0]/length, 0., 1.)
        at = p+t[..., None]*(q-p)
        far = np.linalg.norm(points-at, axis=-1)
        best, away = np.where((far < away)[..., None], at, best), np.minimum(away, far)
    if not np.isfinite(away).all():
        return None
    return best[away.argmin(axis=0), np.arange(n)]


def on_triangle(points, a, b, c):
    """The nearest place of a triangle to every point, (n, 3)."""
    import numpy as np
    ab, ac, normal = b-a, c-a, np.cross(b-a, c-a)
    size = max(normal @ normal, 1e-18)
    way = points-a
    v, w = np.cross(way, ac) @ normal/size, np.cross(ab, way) @ normal/size
    best = a+v[:, None]*ab+w[:, None]*ac
    away = np.where((v >= 0) & (w >= 0) & (v+w <= 1), np.linalg.norm(points-best, axis=1), np.inf)
    for p, q in ((a, b), (b, c), (c, a)):
        t = np.clip((points-p) @ (q-p)/max((q-p) @ (q-p), 1e-18), 0., 1.)
        at = p+t[:, None]*(q-p)
        far = np.linalg.norm(points-at, axis=1)
        best, away = np.where((far < away)[:, None], at, best), np.minimum(away, far)
    return best


def moved(row, shift, yaw=0., about=(0., 0., 0.)):
    """The same solid turned about the vertical through `about` (degrees) and then shifted. What was a plain box stays one unless it turns."""
    import numpy as np
    spin, about, shift = turned((0., yaw, 0.)), np.array(about, float), np.array(shift, float)
    put = lambda p: (spin @ (np.array(p, float)-about)+about+shift).round(6).tolist()  # noqa: E731
    result = dict(row)
    if shape(row) == "box":
        middle = put((np.array(row["boxMin"], float)+row["boxMax"])/2)
        half = (np.array(row["boxMax"], float)-row["boxMin"])/2
        result.update(boxMin=(middle-half).round(6).tolist(), boxMax=(middle+half).round(6).tolist())
        if abs(yaw) > 1e-9:
            pitch, before, roll = row.get("turn", (0., 0., 0.))
            result["turn"] = [pitch, before+yaw, roll]
        return result
    for key in ("from", "to", "center"):
        if key in row:
            result[key] = put(row[key])
    if "axis" in row:
        result["axis"] = (spin @ np.array(row["axis"], float)).round(6).tolist()
    if shape(row) == "convex":
        result["points"] = [put(point) for point in row["points"]]
    return result


_WORDS = dict(seat=("seat", "chair", "bench", "sofa", "cushion", "saddle", "stool", "座", "椅", "垫", "凳"), back=("backrest", "back-rest", "seatback", "靠背"),
              handle=("handle", "grip", "knob", "lever", "pull", "把手", "拉手", "扶手", "rail"), wheel=("wheel", "steering", "方向盘", "轮"),
              panel=("door", "leaf", "hood", "lid", "drawer", "门", "盖", "抽屉"), glass=("glass", "window", "windshield", "windscreen", "玻璃", "窗"),
              floor=("floor", "ground", "地板", "地面"), frame=("pillar", "sill", "roof", "frame", "柱", "门槛", "车顶", "框"))


def kind_of(solid):
    """What a solid is: as written, else guessed from its name."""
    if solid.kind:
        return solid.kind
    name = str(solid.name).lower()
    # The last word says what it is: a door handle is a handle.
    found = [(name.rfind(word), kind) for kind, words in _WORDS.items() for word in words if word in name]
    return max(found)[1] if found else None


class Placed:
    """Solids with the way of what carries them: from the scene into the frame a solid is written in, and back."""

    def __init__(self, rows, objects=None, homes=None):
        self.solids = [Solid(row) for row in rows]
        self.objects, self.homes = objects or {}, homes or {}

    def __iter__(self):
        return iter(self.solids)

    def way(self, solid, n):
        """Rotation and shift per frame that take the solid from where it is written into the scene, or None if it stands still."""
        import numpy as np
        if solid.carrier is None or solid.carrier not in self.objects:
            return None
        spin, at = self.objects[solid.carrier]
        home = np.asarray(self.homes.get(solid.carrier, at[0]), float)
        return spin[:n], at[:n]-spin[:n] @ home

    def local(self, solid, points):
        """Points (frames, m, 3) of the scene as the solid sees them."""
        import numpy as np
        way = self.way(solid, len(points))
        if way is None:
            return points
        return np.einsum("nji,nmj->nmi", way[0], points-way[1][:, None])
