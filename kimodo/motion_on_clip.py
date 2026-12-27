"""What a key pose means on a finished clip. Since 2.4 the degrees that it writes are those of the body afterwards, whatever the clip has there, what it leaves
out stays as in the clip, and between two places a foot goes the way of the clip. Engines before put the degrees on top and drew the way anew.

Geometry for motion_keys_solve, on plain arrays: rotations (n, 3, 3), places (n, 3), Y up, 30 frames a second."""
import math

import numpy as np
from scipy.spatial.transform import Rotation

GOES, RISES, AIR = .25, .02, .05               # metres a second at which a foot is on its way, metres it is lifted in a step, and metres above which it is in the air anyway
CLEAR = .05                                    # metres that a long step at least lifts the foot
SETTLES = 6                                    # frames in which a foot that stands at one end takes up the pace of the clip, or loses it
HIGHER, TURNED = .1, 60.                       # metres and degrees that a foot may be off the clip for the step of the clip still to lead there
BENT = .42                                     # cosine of 65 degrees: from there on forward or back twist and side become one


def matrix(vectors):
    return Rotation.from_rotvec(np.asarray(vectors, float)).as_matrix()


def vector(rotations):
    return Rotation.from_matrix(rotations).as_rotvec()


def ease(x):
    x = np.clip(x, 0., 1.)
    return x*x*(3.-2.*x)


# ---------------------------------------------------------------- degrees of trunk, head and wrist

def least_twist(turned):
    """(n, 3) yaw, pitch and roll of these rotations as body() takes them. Two such readings say the same. This is the one that turns less about the other two axes."""
    plain = Rotation.from_matrix(np.reshape(turned, (-1, 3, 3))).as_euler("YXZ", degrees=True)*[1., 1., -1.]
    other = (np.stack((plain[:, 0]+180., 180.-plain[:, 1], plain[:, 2]-180.), axis=1)+180.) % 360.-180.
    return np.where((np.abs(other[:, ::2]).sum(axis=1) < np.abs(plain[:, ::2]).sum(axis=1)-1e-6)[:, None], other, plain)


def reading(turned):
    """The same as somebody would say it of a trunk or a head: twist, lean and side. Near a right angle forward or back twist and side are nearly one turn, and a
    hair of difference would read as a body that is wound up by 90 degrees and back. There each gets half of it."""
    twist, lean, side = least_twist(turned).T
    way = np.where(lean < 0, -1., 1.)
    both, rest = twist+way*side, (twist-way*side)*ease(np.abs(np.cos(np.radians(lean)))/BENT)
    return np.stack(((both+rest)/2., lean, way*(both-rest)/2.), axis=1)


def stacked(weights, turn, local):
    """The last of consecutive joints against the part below them, each with its share of this turn (a rotation vector) on top of its own rotation."""
    result = np.eye(3)
    for weight, own in zip(weights, local):
        result = result @ matrix(np.multiply(turn, weight)) @ own
    return result


def on_top(weights, local, goal):
    """The turn, as a rotation vector, that brings the last of these joints to this attitude if every joint gets its share."""
    left, turn = lambda turn: vector(goal @ stacked(weights, turn, local).T), np.zeros(3)  # noqa: E731
    for _ in range(12):
        now = left(turn)
        if np.abs(now).max() < 1e-9:
            break
        # Joints that are bent themselves turn the axes of the ones above them, so what is left is not simply more of the same.
        slope = np.stack([(left(turn+step)-now)/1e-5 for step in np.eye(3)*1e-5], axis=1)
        more = np.linalg.lstsq(slope, -now, rcond=None)[0]
        turn = turn+more*min(1., 1./max(np.linalg.norm(more), 1e-9))
    return turn


def bent_on_top(bend, measured, own, goal):
    """Degrees (to the palm, to the thumb) to bend this wrist by, so that it is bent like that in the end."""
    more = np.zeros(2)
    for _ in range(30):
        left = np.subtract(goal, measured(bend(*more) @ own))
        more = np.clip(more+left, -170., 170.)
        if np.abs(left).max() < 1e-6:
            break
    return tuple(more.tolist())


# ---------------------------------------------------------------- the way of a foot

def runs(marks):
    return np.flatnonzero(np.diff(np.r_[False, marks, False].astype(int))).reshape(-1, 2).tolist()


def risen(high):
    """How far a height comes above the straight line from its first value to its last one."""
    return float((high-np.linspace(high[0], high[-1], len(high))).max())


def steps(point, ground=0.):
    """[(first, last)] frames of every step that this foot takes in the clip: from the last one in which it stands to the first one in which it stands again. A foot that
    glides along the floor takes none."""
    n = len(point)
    if n < 5:
        return []
    speed = np.linalg.norm(np.gradient(point, axis=0), axis=1)*30.
    going = speed > GOES
    for a, b in runs(~going):
        if a and b < n and b-a <= 2:
            going[a:b] = True                    # The top of a step is slow at times.
    found = []
    for a, b in runs(going):
        first, last = max(0, a-1), min(n-1, b)
        high = point[first:last+1, 1]
        if b-a >= 4 and (risen(high) > RISES or high.min() > ground+AIR):
            found.append((first, last))
    return found


def within(found, tips, first, last):
    """The parts of these steps between two frames, at least four frames each. Without one, all of the time if the foot turns on its heel or ball there: tips is how high the
    higher end of its sole is."""
    parts = [(max(a, first), min(b, last)) for a, b in found]
    parts = [(a, b) for a, b in parts if b-a >= 4]
    return parts or [(first, last)]*(len(tips) > 0 and last-first >= 4 and risen(tips[first:last+1]) > RISES)


def elsewhere(off, turned):
    """Whether a foot is put down so high above or below the clip, or so far turned, that the step of the clip does not lead there: on the ground in the middle of its swing, say."""
    return bool(abs(off[1]) > HIGHER or np.degrees(np.linalg.norm(vector(turned))) > TURNED)


def led(clip, ends, parts, first, last, rests=(True, True), ground=0.):
    """A foot from one place to the next, along the way of the clip: (places, rotations, turns of the knee) of the frames first to last.

    clip and both ends are (place, rotation, knee) with the clip's own as tracks. What an end is off the clip changes over in the steps of the clip, where the foot is
    in the air, never while it stands. With several steps between, the foot is where the clip has it in the middle. rests: whether the foot stands still at that end. What the
    clip has below the floor stays out of it."""
    frames = np.arange(first, last+1)
    point, turned, knee = (np.array(track[first:last+1], float) for track in clip)
    off = []
    for (place, rotation, swivel), k in zip(ends, (0, -1)):
        off.append((place-point[k], rotation @ turned[k].T, (swivel-knee[k]+np.pi) % (2*np.pi)-np.pi))
    none = np.zeros(3), np.eye(3), 0.
    stops = [off[0], off[1]] if len(parts) == 1 else [off[0], none, off[1]]
    parts = parts if len(parts) == 1 else [parts[0], parts[-1]]
    move, turn, bend = np.zeros_like(point), np.tile(off[0][1], (len(frames), 1, 1)), np.full(len(frames), off[0][2])
    move[:] = off[0][0]
    for (a, b), start, stop in zip(parts, stops, stops[1:]):
        w, room = ease((frames-a)/(b-a)), float(min(SETTLES, b-a))
        out, into = (sign*room*x*(1.-x)**2 for sign, x in ((1., np.clip((frames-a)/room, 0., 1.)), (-1., np.clip((b-frames)/room, 0., 1.))))
        leave, arrive, spin, brake = (np.zeros(3) for _ in range(4))
        # A foot that stands at an end has no speed there, whatever the clip does at that moment.
        if a == first and rests[0]:
            leave, spin = (point[0]-point[1])*[1., 0., 1.], -vector(start[1] @ turned[1] @ turned[0].T @ start[1].T)
        if b == last and rests[1]:
            arrive, brake = (point[-2]-point[-1])*[1., 0., 1.], -vector(stop[1] @ turned[-1] @ turned[-2].T @ stop[1].T)
        on = frames >= a
        whole = vector(stop[1] @ start[1].T)
        move[on] = (start[0]+(stop[0]-start[0])*w[:, None]+leave*out[:, None]+arrive*into[:, None])[on]
        turn[on] = (matrix(whole*w[:, None]+spin*out[:, None]+brake*into[:, None]) @ start[1])[on]
        bend[on] = (start[2]+((stop[2]-start[2]+np.pi) % (2*np.pi)-np.pi)*w)[on]
    point = point+move
    for a, b in parts if all(rests) else ():
        # A step that scrapes along the floor, because somebody shuffles or a recording stands too high, goes in an arch. Any other stays as it is.
        way = slice(a-first, b-first+1)
        far = float(np.hypot(*(point[way][-1]-point[way][0])[[0, 2]]))
        arch = min(CLEAR, .02+.04*far)
        if far > .05 and risen(point[way, 1]) < arch:
            point[way, 1] = np.maximum(point[way, 1], np.linspace(point[a-first, 1], point[b-first, 1], b-a+1)+arch*np.sin(np.linspace(0., np.pi, b-a+1)))
    point[:, 1] = np.maximum(point[:, 1], min(ground, point[0, 1], point[-1, 1]))
    return point, turn @ turned, knee+bend


# ---------------------------------------------------------------- what to write instead

def seconds(first, last=None):
    """Frames as a sentence has them: the time of the clip, too."""
    return f"{first/30.:.2f} s" if last is None or last <= first else f"{first/30.:.2f} to {last/30.:.2f} s"


def heel(hip, sole, yaw, full, stands, most=40):
    """Degrees of pitchDegrees with which a foot at this place lets the leg get there without being pulled straight, None if that takes more than `most`.
    stands(x, height, z, yaw, pitch) is where the ankle of such a foot is."""
    return next((pitch for pitch in range(5, most+1, 5) if np.linalg.norm(stands(*sole, yaw, float(pitch))-hip) <= full), None)


def hips_for(joint, off):
    """How the hips have to move for a limb to get there that ends `off` its place: under a standing body down, else straight towards the place. A centimetre more than that."""
    far = np.linalg.norm(off)
    down = joint.endswith("foot") and -off[1] > .8*far
    return np.array([0., -far*far/-off[1]-.01, 0.]) if down else off*(1.+.01/far)


def beyond(joint, frame, first, last, *, far, folded, pelvis, shift, feet=None, place=None, space="world", held=None, written=()):
    """How to tell of a hand or foot of an edited clip that does not get to its place: (what is wrong, what to write instead, the same as parts of a request, one of them will do).
    Metres of the scene. Nothing gives way by itself on a clip: no hips that sink, no knee that goes along.

    pelvis(f) is where the hips are and shift how they would have to move, None where the place moves along with them, feet(f) the foot with its heel up that would do, place where
    the limb gets to at most, held the (first, end) of the contact that keeps it there, written the (part, frame) that poses in these frames have already: they have to change, too."""
    key, hand = joint.replace("-hand", "Hand").replace("-foot", "Foot"), joint.endswith("hand")
    # One pose holds for a few frames around it.
    frames = lambda part: sorted({*((first, frame, last) if last-first > 6 else (frame,)), *(f for name, f in written if name == part and first <= f <= last)})  # noqa: E731
    write, said = [], []
    if feet:
        write.append(dict(poses=[{"frame": f, key: feet(f)} for f in frames(key)]))
        said.append(f"{key}.pitchDegrees {feet(frame)['pitchDegrees']} with position {feet(frame)['position']}, so that it stands on its ball")
    elif place is not None:
        write.append(dict(poses=[{"frame": frame, key: dict(position=rounded(place), **({} if space == "world" else {"space": space}))}]))
        said.append(f"{key}.position {rounded(place)}{'' if space == 'world' else f' in space {space}'}, which is as {'near' if folded else 'far'} as it gets")
    if shift is not None:
        write.append(dict(poses=[dict(frame=f, pelvis=dict(position=rounded(pelvis(f)+shift))) for f in frames("pelvis")]))
        said.append(f"pelvis.position {rounded(pelvis(frame)+shift)} instead of {rounded(pelvis(frame))}")
    if held and last >= held[1]-2 and first-held[0] >= 2 and not any(part == key and first <= f < held[1] for part, f in written):
        write.append(dict(contacts=[dict(joint=joint, startFrame=held[0], endFrame=first)]))
        said.append(f"endFrame {first} for its contact {held[0]} to {held[1]}")
    joints = ("shoulder", "elbow") if hand else ("hip", "knee")
    how = f"too close to the {joints[0]} by {far:.2f} m: the {joints[1]} cannot fold further," if folded else f"{far:.2f} m out of reach"
    return (f"{key} is {how} at frame {frame} (frames {first} to {last}, {seconds(first, last)}).",
            f"On a clip nothing else gives way by itself. Write at frame {frame} {', or '.join(said)}.{' Its row in result.keys has the other frames under write.' if max(len(row.get('poses', ())) for row in write) > 1 else ''}", write)


def rounded(place):
    return [round(float(v), 2)+0. for v in place]


def twisted(side, degrees, first, last, peak, yaw, place, own):
    """The sentence about a foot of an edited clip that is turned too far about its shin, with the yawDegrees with which it is not. place: where it is, if no pose writes it there.
    own: the clip has it turned like that already."""
    better = round(yaw+degrees-math.copysign(30., degrees))
    better -= 360*round(better/360)
    return (f"The {side} foot is turned {abs(degrees):.0f} degrees about its shin{' in the clip already' if own else ''}, an ankle has about 30 (frames {first} to {last}, {seconds(first, last)}, most at {peak}). "
            f"{'This edit leaves it like that.' if own else 'On a clip the knee does not go along by itself.'} Write {side}Foot.yawDegrees {better} at frame {peak}{'' if place is None else f' with position {rounded(place)}'}, "
            f"it points to {round(yaw)} there, let the foot step, or turn the pelvis {abs(degrees)-30:.0f} degrees less.")
