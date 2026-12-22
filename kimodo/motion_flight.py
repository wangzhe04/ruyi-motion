"""What a body and a thing do in the air. Gravity takes the centre of mass along its curve and the hips move about it, and a body
that turns free keeps its angular momentum: it turns fast while it is tucked and slowly while it is stretched.
"""
from functools import lru_cache

import numpy as np

GRAVITY, FPS = 9.81, 30
NEAR = .004                                   # metres of the mass beside its curve that nobody sees


@lru_cache(maxsize=1)
def _pieces():
    """The parts of a body as rods: the joints at both ends, their share of the mass, their radius."""
    from compose import skeleton
    from motion_readback import _BODY
    names = list(skeleton(77).bone_order_names)
    a, b, mass, radius, _ = zip(*_BODY)
    mass = np.array(mass)
    return np.array([names.index(v) for v in a]), np.array([names.index(v) for v in b]), mass/mass.sum(), np.array(radius)


def mass(xyz):
    """The centre of mass of joints (frames, 77, 3)."""
    a, b, share, _ = _pieces()
    return np.einsum("k,nki->ni", share, .5*(xyz[:, a]+xyz[:, b]))


def shape(local, solver):
    """The joints seen from the pelvis, in its own axes."""
    from motion_keys_solve import forward
    still = local.copy()
    still[:, 0] = np.eye(3)
    return forward(still, np.zeros((len(local), 3)), solver.sk, solver.rest)[1]


def _inertia(xyz):
    """Inertia about the centre of mass per unit of mass, and what the limbs turn by themselves, (n,3,3) and (n,3) a frame."""
    a, b, share, radius = _pieces()
    centre = mass(xyz)[:, None]
    rod, mid = xyz[:, b]-xyz[:, a], .5*(xyz[:, a]+xyz[:, b])-centre
    one = np.eye(3)
    square = lambda v: np.einsum("nkl,nkl,ij->nkij", v, v, one)-np.einsum("nki,nkj->nkij", v, v)  # noqa: E731
    whole = np.einsum("k,nkij->nij", share, square(mid)+square(rod)/12.+(.4*radius**2)[None, :, None, None]*one)
    spin = np.einsum("k,nki->ni", share, np.cross(mid, np.gradient(mid, axis=0))+np.cross(rod, np.gradient(rod, axis=0))/12.)
    return whole, spin


def momentum(turned, xyz):
    """Angular momentum in the axes of the world per unit of mass and frame, for a pelvis with these rotations and this shape."""
    from motion_keys_solve import apply, inv, vector
    whole, spin = _inertia(xyz)
    step = vector(inv(turned[:-1]) @ turned[1:])
    rate = np.concatenate((step[:1], .5*(step[1:]+step[:-1]), step[-1:]))
    return apply(turned, apply(whole, rate)+spin)


def _steps(turned):
    """Rotation from frame to frame in the axes of the world."""
    from motion_keys_solve import inv, vector
    return vector(turned[1:] @ inv(turned[:-1]))


def tumble(turned, xyz):
    """How the pelvis turns between its first and its last attitude if nothing but the start decides it, (n,3,3), or None."""
    from motion_keys_solve import inv, matrix, vector
    n = len(turned)
    whole, spin = _inertia(xyz)
    # Twice as many steps as frames, each with what is known half way through it.
    x = np.arange(.25, n-1, .5)
    k, share = np.minimum(x.astype(int), n-2), (x-x.astype(int))
    back = np.linalg.inv(whole[k]+(whole[k+1]-whole[k])*share[:, None, None])
    own = spin[k]+(spin[k+1]-spin[k])*share[:, None]

    def fly(start):
        now, path = turned[0], [turned[0]]
        for j in range(len(x)):
            half = back[j] @ (now.T @ start-own[j])
            middle = now @ matrix(half*.25)
            now = now @ matrix(back[j] @ (middle.T @ start-own[j])*.5)
            if j % 2:
                path.append(now)
        return np.array(path)
    mean = momentum(turned, xyz).mean(axis=0)
    if np.linalg.norm(mean) < 1e-6:
        return None
    axis, about = mean/np.linalg.norm(mean), lambda path: float((_steps(path) @ mean).sum()/np.linalg.norm(mean))  # noqa: E731
    # Whole turns count: the start is a push that brings it as often round as the poses say.
    whole = about(turned)
    pushes = np.linalg.norm(mean)*np.geomspace(.3, 3., 24)*np.sign(whole or 1.)
    start = axis*min(pushes, key=lambda push: abs(about(fly(axis*push))-whole))
    for _ in range(16):
        path = fly(start)
        miss = vector(path[-1] @ turned[-1].T)
        if np.linalg.norm(miss) < 1e-5:
            return path
        size = max(np.linalg.norm(start), 1e-4)*1e-3
        change = np.stack([vector(fly(start+size*axis)[-1] @ turned[-1].T)-miss for axis in np.eye(3)], axis=1)/size
        if abs(np.linalg.det(change)) < 1e-12:
            return None
        step = np.linalg.solve(change, -miss)
        start = start+step*min(1., .3*np.linalg.norm(start)/max(np.linalg.norm(step), 1e-12))
    path = fly(start)
    # The last bit is spread over the way, so that the landing is the one that was asked for.
    miss = vector(turned[-1] @ path[-1].T)
    return None if np.linalg.norm(miss) > .1 or abs(about(path)-whole) > 1.5 else np.array([matrix(miss*j/(n-1)) @ r for j, r in enumerate(path)])


def closest(turned, asked):
    """Yaw, pitch and roll of rotations, each as near as can be to the angles that were asked for and to the frame before."""
    from motion_keys_solve import over
    from scipy.spatial.transform import Rotation
    plain = Rotation.from_matrix(turned).as_euler("YXZ", degrees=True)*[1., 1., -1.]
    result, last = np.empty_like(plain), asked[0]
    for t, row in enumerate(plain):
        near = [v+360.*np.round((last-v)/360.) for v in (row, over(row))]
        result[t] = last = min(near, key=lambda v: np.abs(v-last).sum())
    return result


class Flown:
    """What the last round found out about the flights: where the mass is, seen from the hips, and how free bodies turn."""

    def __init__(self, off, turns):
        self.off, self.turns = off, turns


def rounds(solver, r, p):
    """What the next round has to know, and how far the mass is off its curve in this one."""
    windows = {(row["startFrame"], row["endFrame"]): row for row in solver.args.get("ballistic", ())}
    seen = shape(r, solver)
    centre = np.einsum("nij,nj->ni", r[:, 0], mass(seen))
    off, turns, error = np.zeros((len(p), 3)), {}, 0.
    was = getattr(solver.flown, "off", None)
    for (a, b), row in windows.items():
        if row.get("turn") == "free":
            path = tumble(r[a:b+1, 0], seen[a:b+1])
            if path is not None:
                error = max(error, float(np.abs(path-r[a:b+1, 0]).max())*.5)
                turns[a, b] = path
                centre[a:b+1] = np.einsum("nij,nj->ni", path, mass(seen)[a:b+1])
        if row.get("about", "mass") == "mass":
            # One frame on either side tells how the mass moves when the feet leave and touch the ground.
            span = slice(max(0, a-1), b+2)
            off[span] = centre[span]
            error = max(error, float(np.abs(centre[span]-(0. if was is None else was[span])-(0. if was is not None else centre[[a]])).max()))
    return Flown(off, turns), error


def of_file(args, tracks):
    """The same, read from a delivered motion."""
    off, turns = np.zeros_like(tracks["root_positions"]), {}
    centre = mass(tracks["posed_joints"])-tracks["root_positions"]
    for row in args.get("ballistic", ()):
        a, b = row["startFrame"], row["endFrame"]
        if row.get("about", "mass") == "mass":
            off[max(0, a-1):b+2] = centre[max(0, a-1):b+2]
        if row.get("turn") == "free":
            turns[a, b] = tracks["global_rot_mats"][a:b+1, 0]
    return Flown(off, turns)


def free(args):
    """The flights in which the body turns as its folding makes it."""
    return [(row["startFrame"], row["endFrame"]) for row in args.get("ballistic", ()) if row.get("turn") == "free"]


def short_ways(args, a, b):
    """A flip that is written with its two ends only looks like 350 to 10, and that is how it is read without the word free."""
    from motion_keys_solve import winding
    notes = []
    for name in ("pitchDegrees", "rollDegrees"):
        keys = [(row["frame"], row["pelvis"][name]) for row in args["poses"] if name in row.get("pelvis", {})]
        for (f, one), (g, two) in zip(keys, keys[1:]):
            if f < b and a < g and 180 < abs(two-one) < 360 and winding(two-one) != two-one:
                notes.append((-.4, f"pelvis.{name} goes from {one:g} to {two:g} in the flight {a} to {b}. That is read as {abs(winding(two-one)):.0f} degrees the short way, like 350 to 10. For a flip "
                              f"write \"turn\": \"free\" in this ballistic window, or a pose half way with {name} {(one+two)/2:g}."))
    return notes


def described(args, tracks, path):
    """One row per flight for the report, and notes about a body that turns as no body can."""
    size, rows, notes = args.get("characterScale", 1.), [], []
    centre = mass(tracks["posed_joints"])*size
    for row in args.get("ballistic", ()):
        a, b = row["startFrame"], row["endFrame"]
        about = row.get("about", "mass")
        way = (centre if about == "mass" else path*size)[a:b+1]
        rise = float(way[:, 1].max()-way[0, 1])
        line = dict(startFrame=a, endFrame=b, riseMetres=round(rise, 4),
                    launchSpeedMetresPerSecond=round(float((way[-1, 1]-way[0, 1])/(b-a)*FPS+GRAVITY*(b-a)/2/FPS), 4),
                    pelvis=[[t, *(tracks["root_positions"][t]*size).round(2).tolist()] for t in np.unique(np.linspace(a, b, min(9, b-a+1)).round().astype(int)).tolist()])
        rows.append(line)
        if rise > .6:
            notes.append((-.2, f"The flight {a} to {b} rises {rise:.2f} m. People reach about 0.3 to 0.5 m. Shorten the window."))
        turned = tracks["global_rot_mats"][a:b+1, 0]
        if row.get("turn") != "free":
            notes += short_ways(args, a, b)
        if b-a < 6:
            continue
        from motion_keys_solve import angles
        whole = float(angles(turned).sum())
        line["turnsDegrees"] = round(whole)
        if whole < 150. or row.get("turn") == "free":
            continue
        own = momentum(turned, np.einsum("nji,nkj->nki", turned, tracks["posed_joints"][a:b+1]-tracks["root_positions"][a:b+1, None]))
        axis = own.mean(axis=0)
        along = own @ axis/np.linalg.norm(axis)
        most, least = float(along[1:-1].max()), float(max(along[1:-1].min(), 0.))
        if least < .45*most:
            notes.append((-.15, f"The body turns {whole:.0f} degrees in the flight {a} to {b} by its keys, and its turning force is {most/max(least, .05*most):.0f} times as strong in one frame as in another. In the air it "
                          "stays the same: fast in the tuck, slow when stretched. Write \"turn\": \"free\" in that window. Then only the attitude at the take-off and at the landing count, and the poses between say how the body folds."))
    return rows, notes


# ---------------------------------------------------------------- things in the air

LIFT = .3                                     # metres per second at which a thing comes out of the floor in which it was let go
SOLID = .04                                   # metres from the middle of a thing to its skin if nothing says how big it is


def floors(args):
    """The ground and the obstacles that stand still, as low and high corners. And how far each thing with a box reaches below its origin."""
    if not any("flights" in row for row in args.get("objects", ())):
        return None
    from motion_keys_solve import home_of
    from motion_solids import Solid
    # A request for another size of body has its places in the metres of the reference body. Solids and flights stay real.
    size = args.get("fitted", 1.)
    still = [Solid(box).bounds for box in args.get("obstacles", ()) if "object" not in box and not box.get("ghost")]
    under = {}
    for row in args.get("objects", ()):
        low = [home_of(row)[1]*size-float(Solid(box).bounds[0][1]) for box in args.get("obstacles", ()) if box.get("object") == row["name"]]
        if low:
            under[row["name"]] = max(0., max(low))
    return dict(ground=args.get("groundMetres", 0.)*size, still=still, under=under, size=size)


def size_of(row, flight, world):
    return flight.get("radiusMetres", (world or {}).get("under", {}).get(row["name"], SOLID))


def push(flight, start, goal, frames):
    """Metres per second with which a thing has to leave to be there in so many frames."""
    time = frames/FPS
    return (np.asarray(goal, float)-start)/time+np.array([0., .5*flight.get("gravity", GRAVITY)*time, 0.])


def launch(row, flight, turned, at, n, world, palm=None):
    """fly for tracks in the metres of the reference body. Gravity, floors and `to` are real, so the flight is worked out in real metres:
    the thing is then where objects.json has it, and the hand finds it there."""
    size = (world or {}).get("size", 1.)
    if size == 1.:
        return fly(row, flight, turned, at, n, world, palm)
    real = at*size
    catch = None if palm is None else lambda frame: (palm(frame)[0]*size, palm(frame)[1])
    fly(row, flight, turned, real, n, world, catch)
    at[flight["startFrame"]:] = real[flight["startFrame"]:]/size


def fly(row, flight, turned, at, n, world, palm=None):
    """Write the flight into the tracks of the thing, from its start to the end of the clip. palm gives the place and the way out of
    the hand that catches it at a frame."""
    from motion_edit import _swing
    from motion_keys_solve import apply, inv, matrix, vector
    s, fall = flight["startFrame"], np.array([0., -flight.get("gravity", GRAVITY), 0.])
    end = flight.get("endFrame")
    if s >= n-1:
        return
    radius, long = size_of(row, flight, world), np.array(row["points"], float) if "points" in row else None
    goal = flight.get("to")
    if goal is None and end is not None and palm is not None:
        spot, out = palm(end)
        goal = spot+out*min(radius, .12)
    if "velocity" in flight:
        speed = np.array(flight["velocity"], float)
    elif goal is not None:
        speed = push(flight, at[s], goal, end-s)
    else:
        # What the hand gives it, seen in its last steps.
        back = [at[max(0, s-k)] for k in range(3)]
        speed = (1.5*(back[0]-back[1])-.5*(back[1]-back[2]))*FPS if s > 1 else (back[0]-back[1])*FPS
    first, base = at[s].copy(), turned[s].copy()
    last = min(n-1, end if end is not None and (goal is not None or "velocity" in flight) else n-1)
    t = np.arange(0, last-s+1)[:, None]/FPS
    path, going = first+speed*t+.5*fall*t*t, speed+fall*t
    if end is None or goal is None:
        # Down to whatever is there first.
        for k in range(1, len(path)):
            top = _floor(world, path[k-1], radius)
            if top is not None and path[k, 1] <= top:
                path, going, last = path[:k], going[:k], s+k-1
                break
    at[s:last+1] = path
    along = flight.get("turning") == "along" and long is not None
    frames = np.arange(len(path))
    if along:
        pointing, way = base @ long/np.linalg.norm(long), going/np.maximum(np.linalg.norm(going, axis=1), 1e-9)[:, None]
        # The point of an arrow or the butt of a spear, whichever goes ahead in the hand.
        way = way*(1. if pointing @ way[0] >= 0 else -1.)
        askew = vector(_swing(way[:1], pointing[None]))[0]
        turned[s:last+1] = matrix(askew*np.clip(1.-frames/5., 0., 1.)[:, None]) @ _swing(np.tile(way[0], (len(path), 1)), way) @ matrix(-askew) @ base
        rate = np.zeros(3)
    else:
        if "spinDegreesPerSecond" in flight:
            axis = np.array(flight.get("spinAxis", (1., 0., 0.)), float)
            rate = base @ axis/max(np.linalg.norm(axis), 1e-9)*np.radians(flight["spinDegreesPerSecond"])/FPS
        elif flight.get("turning", "hand") == "hand" and s:
            rate = vector(turned[s] @ inv(turned[s-1]))
            rate = rate*min(1., np.radians(25.)/max(np.linalg.norm(rate), 1e-9))
        else:
            rate = np.zeros(3)
        turned[s:last+1] = matrix(rate*frames[:, None]) @ base
    if last >= n-1 or goal is not None and palm is not None and "to" not in flight:
        at[last:], turned[last:] = at[last], turned[last]
        return
    if flight.get("stick"):
        at[last:] = at[last]
        turned[last:] = turned[last]
        if long is not None:
            # It shivers about the place where it is stuck.
            side = np.cross(turned[last] @ long, [0., 1., 0.])
            side = side/np.linalg.norm(side) if np.linalg.norm(side) > 1e-6 else np.array([1., 0., 0.])
            k = np.arange(n-last)
            shiver = matrix((np.radians(3.)*np.exp(-k/6.)*np.sin(k*2.1))[:, None]*side)
            tip = apply(turned[last], long*(1. if (turned[last] @ long) @ going[-1] >= 0 else -1.)*(np.linalg.norm(long) if False else 1.))
            at[last:] = at[last]+tip-apply(shiver, tip)
            turned[last:] = shiver @ turned[last]
        return
    _settle(flight, row, turned, at, last, n, going[-1], rate, world, radius, goal is not None)


def _floor(world, place, radius):
    """The height at which a thing over this place would lie, or None."""
    if world is None:
        return radius
    tops = [world["ground"]]+[high[1] for low, high in world["still"] if low[0] <= place[0] <= high[0] and low[2] <= place[2] <= high[2]]
    # What it is over is what lies below its middle, also where its underside is a little in it. The ground is below everything.
    return max([top for top in tops if top <= place[1]+.02] or tops[:1])+radius


def _settle(flight, row, turned, at, last, n, speed, rate, world, radius, arrived):
    """After the first touch: bounces that grow smaller, then it slides or rolls until it lies."""
    from motion_keys_solve import matrix, vector
    keep, fine = flight.get("bounce", .35), 12
    v, p, now, lying = speed.copy(), at[last].copy(), turned[last].copy(), None
    down, step = np.array([0., -flight.get("gravity", GRAVITY), 0.]), 1./FPS/fine
    top = _floor(world, p, radius)
    if arrived and (top is None or p[1] > top+.08) and np.hypot(v[0], v[2]) > .5:
        # A wall gives back what comes against it.
        flat = np.array([v[0], 0., v[2]])/np.hypot(v[0], v[2])
        v = v-(1.+keep)*(v @ flat)*flat
        v[1] *= .8
    spin, rests = rate.copy(), None
    for k in range(last+1, n):
        for _ in range(fine):
            top = _floor(world, p, radius)
            if top is not None and p[1] < top-1e-6 and (lying is not None or v[1] <= 0):
                # It was let go in the floor or in a table top, and comes out of it within a few frames.
                p[1] = min(top, p[1]+LIFT*step)
                v[1], lying, rests = 0., k, now.copy() if rests is None else rests
            if lying is None:
                v = v+down*step
                p = p+v*step
                if top is not None and p[1] <= top and v[1] < 0:
                    p[1], hard = top, -v[1]
                    v = v*[.8, 0., .8]
                    if hard*keep < .3:
                        lying, rests = k, now.copy()
                    else:
                        v[1] = hard*keep
                        spin = spin*.7
            else:
                pace = np.hypot(v[0], v[2])
                v = v*max(0., 1.-(.6 if "points" not in row and radius <= .2 else 3.5)*step/max(pace, 1e-6))
                p = p+v*step
                if top is None or p[1] > top+.03:
                    lying = None                 # Over the edge it falls again.
        if lying is None:
            now = matrix(spin) @ now
        elif rests is not None:
            # It comes to lie on its side within a few frames, and a ball rolls on.
            flat, share = _lying(row, rests), min(1., (k-lying+1)/6.)
            now = matrix(vector(flat @ rests.T)*share) @ rests
            if "points" not in row and radius <= .2:
                pace = np.hypot(v[0], v[2])
                rests = matrix(np.array([v[2], 0., -v[0]])/FPS/max(radius, .01)) @ rests if pace > .05 else rests
                now = rests
        at[k], turned[k] = p, now


def _lying(row, turned):
    """The nearest attitude in which a thing lies: a long one level, any other on one of its sides."""
    from motion_edit import _swing
    if "points" in row:
        long = turned @ np.array(row["points"], float)/np.linalg.norm(row["points"])
        level = long*[1., 0., 1.]
        return _swing(long[None], (level/max(np.linalg.norm(level), 1e-6))[None])[0] @ turned
    axes = np.concatenate((turned.T, -turned.T))
    return _swing(axes[[axes[:, 1].argmax()]], np.array([[0., 1., 0.]]))[0] @ turned


def told(args, moving):
    """How each flight left and arrived, and notes on hands that are too slow for it and on things that are lost under the floor."""
    from motion_readback import FAILS
    rows, notes, ground = [], [], args.get("groundMetres", 0.)
    for row in args.get("objects", ()):
        at = moving[row["name"]][1]
        if row.get("flights") and at[-1, 1] < ground-.02:
            notes.append(f"{row['name']!r} ends {ground-at[-1, 1]:.2f} m below the floor. Give its flight a `to` above it, or leave endFrame and to out: then it falls, bounces and lies on the floor."+FAILS)
        for flight in row.get("flights", ()):
            s, n = flight["startFrame"], len(at)
            if s+1 >= n:
                continue
            end = min(n-1, flight.get("endFrame", n-1))
            step = np.diff(at, axis=0)*FPS
            leaves = step[s]+np.array([0., .5*flight.get("gravity", GRAVITY)/FPS, 0.])
            line = dict(object=row["name"], startFrame=flight["startFrame"], **({"endFrame": end} if "endFrame" in flight else {}),
                        leavesMetresPerSecond=round(float(np.linalg.norm(leaves)), 1), highestMetres=round(float(at[s:end+1, 1].max()), 2),
                        from_=at[s].round(2).tolist(), arrives=at[end].round(2).tolist(), arrivesMetresPerSecond=round(float(np.linalg.norm(step[end-1])), 1))
            line["from"] = line.pop("from_")
            hold = next((h for h in row.get("held", ()) if h["endFrame"] == flight["startFrame"] and h["joint"].endswith("hand")), None)
            if hold and s > 1:
                way = step[s-1]
                quick, askew = float(np.linalg.norm(way)), float(np.degrees(np.arccos(np.clip(way @ leaves/max(np.linalg.norm(way)*np.linalg.norm(leaves), 1e-9), -1., 1.))))
                line.update(handMetresPerSecond=round(quick, 1), handOffDegrees=round(askew))
                if np.linalg.norm(leaves) > 1.5 and (quick < .6*np.linalg.norm(leaves) or askew > 35 and quick > 1.):
                    side = hold["joint"].split("-")[0]
                    ahead = at[s]+leaves*3./FPS*min(1., 6./np.linalg.norm(leaves))
                    behind = at[s]-leaves*4./FPS*min(1., 5./np.linalg.norm(leaves))
                    notes.append(f"{row['name']!r} leaves the {side}Hand at frame {flight['startFrame']} with {np.linalg.norm(leaves):.1f} m/s, but that hand has {quick:.1f}"
                                 + (f" and goes {askew:.0f} degrees beside that way" if askew > 35 else "") +
                                 f". It looks as if the thing flew off by itself. Put the hand on the line of the flight: about {behind.round(2).tolist()} 4 frames before, and {ahead.round(2).tolist()} 3 frames after it, "
                                 "or give the flight more frames.")
            rows.append(line)
    return rows, notes
