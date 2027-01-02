"""An optional second route for an automatic reach under a horizontal obstacle.

A hand can reach every key and still take the load through a shelf between two keys. Try one
route that waits to rise until the load is out. Only the original request controls the targets.
Both alternatives are solved with the same checks as a take, including the return and release.
"""
from dataclasses import dataclass

import numpy as np

import motion_rules
from motion_solids import Solid
import motion_ways as ways


@dataclass
class Opening:
    roof: Solid
    out: np.ndarray                 # world unit vector pointing out through the opening
    lip: float                      # coordinate along out
    first: int                      # pickup frame
    pull: int                       # last low target
    lift: int                       # first high target
    hand: str
    room: float                    # nearest safe standing line, in reference metres
    depth: float                    # load behind the grip, measured into the opening
    size: float
    load: list
    fixed: list
    room_to_pull: bool = False

    def reserve(self, frames, feet, places):
        """Hold the same footing until the load is out. Leave room in front of the trunk for the rising hand."""
        for i in np.flatnonzero((self.first < frames) & (frames <= self.pull)):
            feet[i] = "held"
        for place in places:
            line = place["at"] @ self.out[[0, 2]]
            if line < self.room:
                for group in ("arm", "trunk"):
                    place[group][frames >= self.lift] = ways.NEVER
            # A hand may clear the lip while a long handle leaves the load inside.
            # Keep room for the .115 m arc below plus .105 m between grip and trunk.
            if self.room_to_pull and line < (self.lip+self.depth)/self.size+.22:
                for group in ("arm", "trunk"):
                    place[group][frames <= self.pull] = ways.NEVER


def eligible(args, rows):
    """A single automatic reach with one level load. A named way or a body, grip or timing under direct control stays as it is."""
    if len(rows) != 1 or not rows[0].get("done") or not rows[0]["part"].endswith("-hand") or not rows[0].get("write"):
        return False
    if (args.get("draft") or any(args.get(name) for name in ("base", "partners", "contacts", "ballistic", "speech", "chains"))
            or len(args.get("objects", ())) != 1 or not args.get("obstacles")):
        return False
    obj = args["objects"][0]
    if len(obj.get("held", ())) != 1 or any(k in obj for k in ("keys", "track", "flights", "points", "mechanism")):
        return False
    hold = obj["held"][0]
    if hold["joint"] != rows[0]["part"] or not hold.get("hangs") or hold.get("snap"):
        return False
    hand = hold["joint"].split("-")[0]+"Hand"
    for i, pose in enumerate(args["poses"]):
        if pose.get("way", "auto") != "auto" or pose.get("ease", "smooth") not in ("smooth", "linear"):
            return False
        if pose.keys()-{"frame", "name", "role", "purpose", "way", "pelvis", "ease", hand}:
            return False
        if "pelvis" in pose and (i or pose["pelvis"].keys()-{"yawDegrees"}):
            return False
        limb = pose.get(hand, {})
        if limb.keys()-{"position", "space", "relax", "fingers"} or limb.get("space", "world") != "world":
            return False
    # Bound the work of a second solve and its replay, independently of machine speed.
    return (any("way" in p for p in args["poses"]) and len(args["poses"]) <= 32 and len(args["obstacles"]) <= 24
            and args.get("frames", args["poses"][-1]["frame"]+1) <= 480)


def horizontal(solid):
    """Only solids for which the swept bounds below are known."""
    if solid.shape == "box":
        return np.allclose(solid.turned[:, 1], (0., 1., 0.), rtol=0, atol=1e-8)
    return solid.shape == "cylinder" and np.max(np.abs((solid.b-solid.a)[[0, 2]])) < 1e-8


def radius(solid, axis):
    """Extent of an upright solid along a horizontal outward normal."""
    return float(np.abs(axis @ solid.turned) @ solid.half) if solid.shape == "box" else solid.radius


def opening(args, row):
    """Find a low pull followed by a lift. Infer the open face from the requested pull in the axes of each possible cover."""
    obj, size = args["objects"][0], args.get("characterScale", 1.)
    hold = obj["held"][0]
    first, hand = hold["startFrame"], hold["joint"].split("-")[0]+"Hand"
    targets = {p["frame"]: np.array(p[hand]["position"], float) for p in args["poses"]
               if first <= p["frame"] < hold["endFrame"] and "position" in p.get(hand, {})}
    if first not in targets or len(targets) < 3:
        return None
    solids = [Solid(o) for o in args["obstacles"] if not o.get("ghost")]
    fixed = [s for s in solids if s.carrier is None]
    load = [s for s in solids if s.carrier == obj["name"]]
    if not load or len(load)+len(fixed) != len(solids) or not all(map(horizontal, solids)):
        return None
    a = targets[first]
    for roof in fixed:
        if roof.shape != "box":
            continue
        under, above = roof.bounds[0][1], roof.bounds[1][1]
        if not .1*size < under-a[1] < .65*size or max(s.bounds[1][1] for s in load) >= under:
            continue
        lift = next((f for f, p in targets.items() if p[1] > above), None)
        if lift is None:
            continue
        pull = max(f for f in targets if f < lift)
        b = targets[pull]
        step = any(first < p["frame"] < pull and "move" in p for p in row["write"])
        rise = motion_rules.rule() >= 12 and any(pull < p["frame"] < lift and p.get(hand, {}).get("space") == "chest" for p in row["write"])
        if b[1] > under-.09*size or lift-pull < 24 or pull-first < 10 or not (step or rise):
            continue
        delta = (b-a)*[1., 0., 1.]
        axis = int(np.abs(delta @ roof.turned).argmax())
        out = roof.turned[:, axis]*np.sign(delta @ roof.turned[:, axis])
        if delta @ out < max(.08*size, .8*np.linalg.norm(delta)):
            continue
        lip = roof.middle @ out+roof.half[axis]
        depth = max((a-s.middle) @ out+radius(s, out) for s in load)
        # A high board elsewhere in the scene does not cover the pickup.
        if not any(np.all(np.abs((s.middle-roof.middle) @ roof.turned[:, [0, 2]]) <=
                          roof.half[[0, 2]]+[radius(s, roof.turned[:, j]) for j in (0, 2)]) for s in load):
            continue
        if not 0 < depth < .5*size or not -.10*size < lip+depth-b @ out < .25*size:
            continue
        return Opening(roof, out, lip, first, pull, lift, hand, targets[lift] @ out/size+.18, depth, size, load, fixed)
    return None


def candidate(args, path, feedback):
    """Reprice the available stances. Add only missing keys to the new plan. Never paste it directly into the request."""
    import motion_keys
    rows = ways.advise(motion_keys.fit(args), path.size, feedback=feedback, _reserve=path.reserve)
    if not rows or len(rows) != 1 or not rows[0].get("done"):
        return None
    patches = {p["frame"]: p for p in rows[0].get("write", ())}
    poses = {p["frame"]: p for p in args["poses"]}
    hand, pull, size = path.hand, path.pull, path.size
    previous = max(f for f in poses if f < pull and "position" in poses[f].get(hand, {}))
    midway, leave = round((previous+pull)/2), pull+round(ways.DROP*ways.FPS/3)
    up = pull+round(ways.DROP*ways.FPS)
    low = patches.get(pull, {})
    if ("spine" not in low or "position" not in low.get("pelvis", {}) or patches.get(up, {}).get(hand, {}).get("space") != "chest"
            or any(f in poses or f in patches for f in (midway, leave)) or any("move" in p for f, p in patches.items() if path.first < f < up)):
        return None
    a, b = (np.array(poses[f][hand]["position"], float) for f in (previous, pull))
    middle = (a+b)/2
    middle[1] = max(a[1], b[1])
    # Include room for the swept arc between hand keys. The trials below check the actual held orientation.
    outside = b+path.out*max(0., path.lip+path.depth+.115*size-b @ path.out)
    outside[1] = min(b[1]+.03*size, path.roof.bounds[0][1]-.08*size)
    patches[midway] = dict(frame=midway, ease="linear", **{hand: dict(position=middle.tolist())})
    patches[leave] = dict(frame=leave, ease="linear", pelvis=low["pelvis"], spine=low["spine"], **{hand: dict(position=outside.tolist())})
    drop = max(poses[path.first][hand]["position"][1]-s.bounds[0][1] for s in path.load)
    height = max(args.get("groundMetres", 0.)+.98*size, path.roof.bounds[1][1]+drop+.10*size)
    outside[1] = min(poses[path.lift][hand]["position"][1], height)
    patches[up][hand] = dict(position=outside.tolist())
    # An unconstrained grip can swivel a hanging load into the sides. Ask for a steady direction only through the hold.
    release = args["objects"][0]["held"][0]["endFrame"]
    for f in sorted(poses.keys() | patches.keys()):
        if path.first <= f <= release and ("position" in poses.get(f, {}).get(hand, {}) or "position" in patches.get(f, {}).get(hand, {})):
            patches.setdefault(f, dict(frame=f)).setdefault(hand, {})["thumb"] = ([0., 1., 0.]-path.out).tolist()
    if len(patches.keys() | poses.keys()) > motion_keys.MAX_POSES:
        return None
    rows[0]["write"] = [patches[f] for f in sorted(patches)]
    rows[0]["why"] += f" Keep low until frame {leave} to bring the load clear of {path.roof.name} before lifting."
    return rows


def bounds(solid):
    """Half sizes and axes. An upright cylinder fits a square of its diameter in any horizontal axes."""
    if solid.shape == "box":
        return solid.half, solid.turned
    return np.array([solid.radius, abs(solid.b[1]-solid.a[1])/2, solid.radius]), np.eye(3)


def separation(path, turn, at, home):
    """Lower bounds in metres along the static obstacle axes, also between consecutive frames.
    For a level load a corner has acceleration at most radius * yawChange**2 over a unit interval.
    Its distance from linear interpolation is therefore bounded by one eighth that much.
    Both endpoints must clear the SAME face. A nonpositive result need not mean a collision.
    """
    if not np.allclose(turn[:, :, 1], (0., 1., 0.), rtol=0., atol=1e-6):
        return {}
    angle = np.unwrap(np.arctan2(turn[:, 0, 2], turn[:, 2, 2]))
    bend = np.diff(angle)**2/8
    gaps = {}
    for obstacle in path.fixed:
        half, axes = bounds(obstacle)
        nearest = np.inf
        for solid in path.load:
            radius, orientation = bounds(solid)
            offset = solid.middle-home
            center = (turn @ offset + at - obstacle.middle) @ axes
            span = np.abs(axes.T @ turn @ orientation) @ radius if solid.shape == "box" else radius
            face = np.concatenate((center-half-span, -center-half-span), axis=1)
            swept = np.minimum(face[:-1], face[1:])
            reach = np.linalg.norm(offset[[0, 2]])+np.linalg.norm(radius[[0, 2]])
            swept[:, [0, 2, 3, 5]] -= (reach*bend)[:, None]
            gap = swept.max(axis=1)
            if solid.shape == "cylinder":
                # A round load can pass a corner that its enclosing square would catch. Use a single
                # separating direction per interval, chosen at the midpoint and checked at both ends.
                flat = center[:, [0, 2]]
                middle = (flat[1:]+flat[:-1])/2
                extent = half[[0, 2]]
                normal = middle-np.clip(middle, -extent, extent)
                normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-10)
                support = np.abs(normal) @ extent + solid.radius
                radial = np.minimum((flat[:-1]*normal).sum(1), (flat[1:]*normal).sum(1))-support
                gap = np.maximum(gap, radial-reach*bend)
            nearest = min(nearest, float(gap.min()))
        gaps[obstacle.name] = nearest
    return gaps


def trial(args, rows, path=None):
    """Run the same solve and readback as other local repairs. The trial already has the planned poses.
    Removing way from that private copy keeps chosen(told=False) from invoking the planner again.
    """
    from compose import skeleton
    import motion_fixes
    import motion_keys
    import motion_keys_solve as solver

    # From rule 64 on the filled request also says where somebody walks and which hands the body was planned for. Without that it is another motion.
    made = ways.fill(args, [dict(row) for row in rows]) if motion_rules.rule() >= 64 else ways.applied(args, rows)
    for pose in made["poses"]:
        pose.pop("way", None)
    gaps = {}

    def inspect(asked, data, sk):
        tracks = solver.replay(data, sk)
        obj = asked["objects"][0]
        turn, at = solver.tracks_of(asked, len(data["root_positions"]), solver.carried_by(tracks, sk, path.size))[obj["name"]]
        gaps.update(separation(path, turn[path.first:], at[path.first:], solver.home_of(obj)))

    report, details = motion_fixes.measure(made, None, motion_keys.length(made), skeleton(77), None, False, inspect=inspect if path else None)
    return report, details, gaps


def accepted(path, before, after):
    """The trial must clear the body and load, preserve the targets and contacts and introduce no new interaction fault."""
    import motion_fixes
    old, prior, _ = before
    new, found, gaps = after
    return (new["passed"] and not new.get("clearance") and not new.get("loadClearance")
            and new["interaction"]["scoreV2"] >= old["interaction"]["scoreV2"]
            and motion_fixes.safer(old, prior, new, found, gains=True)
            and gaps.get(path.roof.name, 0.) > .005*path.size and all(gap >= -.001*path.size for gap in gaps.values()))


def guard(args, rows, feedback=None):
    """One deterministic trial route. A rejected trial changes no pose and offers no unverified patch."""
    if motion_rules.rule() < 11 or not rows or not eligible(args, rows):
        return rows
    path = opening(args, rows[0])
    if path is None:
        return rows
    replacement = None
    revised = []
    arm_hit = load_hit = False

    def crosses(r):
        return r["obstacle"] == path.roof.name and r["startFrame"] < path.lift and r["endFrame"] > path.first

    try:
        before = trial(args, rows)
        arm_hit = any(r["part"] in (rows[0]["part"], rows[0]["part"].replace("hand", "arm")) and crosses(r)
                      for r in before[0].get("clearance", ()))
        load_hit = motion_rules.rule() >= 12 and any(crosses(r) for r in before[0].get("loadClearance", ()))
        if not (arm_hit or load_hit):
            return rows
        path.room_to_pull = load_hit and not arm_hit
        proposal = candidate(args, path, revised)
        if proposal:
            after = trial(args, proposal, path)
            if accepted(path, before, after):
                replacement = proposal
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        # An infeasible gait or reach in an optional trial cannot invalidate the original.
        if motion_rules.rule() < 12 or not (arm_hit or load_hit):
            return rows
    if feedback is not None:
        if replacement:
            feedback[:] = revised
        note = dict(obstacle=path.roof.name, object=args["objects"][0]["name"], startFrame=path.first, endFrame=path.lift+1, done=bool(replacement))
        why = "The hand cleared the cover but the load crossed it." if path.room_to_pull else "The first route crossed the cover."
        if replacement:
            note.update(why=why+" The hand now draws the load out before rising.",
                        clearanceMetres=round(after[2][path.roof.name], 4))
        else:
            note.update(why=why+" No safe automatic alternative was confirmed.",
                        fix=f"Keep the hand low after frame {path.first}, pull the entire load past {path.roof.name}, then lift. Leave more time before frame {path.lift}.")
        for request in feedback:
            if request["frame"] <= path.pull and any(a.get("wayIndex") == 0 for a in request["actions"]):
                request["path"] = note
    return replacement or rows
