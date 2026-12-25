"""Fingers of a granted character: which bones they are, and how they follow the fingers of the master.

Every bone gets the direction that the master's finger has in the master's palm. Names of joints, their number, bone rolls
and the pose in which the character rests may all differ.
"""
import re

import numpy as np
from scipy.spatial.transform import Rotation

DIGITS = ("thumb", "index", "middle", "ring", "pinky")
PARTS = ("metacarpal", "proximal", "intermediate", "distal")
# Parent first. A thumb has no intermediate bone.
CHAINS = {side: {digit: tuple(side+digit+part for part in PARTS if digit != "thumb" or part != "intermediate")
                 for digit in DIGITS} for side in ("left", "right")}
ROLES = tuple(role for chains in CHAINS.values() for chain in chains.values() for role in chain)
_WORDS = dict(thumb="thumb", index="index", mid="middle", ring="ring", pink="pinky", little="pinky")
_HELPER = re.compile("twist|half|bulge|mcp|pip|dip|slide|helper|correct|socket|attach")
_TIP = re.compile("end|tip|nub|leaf")


def own(name):
    """The name of a bone without the namespace of its character, which may well contain a finger or a tip: Legend:, Spring:, Helper:."""
    return re.split("[:|]", name)[-1].lower()


def digit_of(name):
    """thumb to pinky, fingers for a bone that carries all of them, or None."""
    word = re.sub("[^a-z0-9]", "", own(name))
    if _HELPER.search(word):
        return None
    # 3ds Max Biped numbers its fingers: Finger0 and Finger01 are the thumb, Finger1 and Finger11 the index.
    biped = re.search(r"finger([0-4])\d?(nub)?$", word) if word.startswith("bip") else None
    if biped:
        return DIGITS[int(biped[1])]
    return next((digit for key, digit in _WORDS.items() if key in word),
                "fingers" if "finger" in word or "mitten" in word else None)


def _length(v):
    return float(np.linalg.norm(v))


def _lines(names, parents, hand):
    """The longest line of bones of each digit below a hand. Two that are equally long say nothing."""
    inside, found = {hand}, {}
    grown = True
    while grown:
        more = {i for i, parent in enumerate(parents) if parent in inside}-inside
        inside |= more
        grown = bool(more)
    kinds = {i: digit_of(names[i]) for i in inside-{hand}}
    for digit in (*DIGITS, "fingers"):
        rows = []
        for i in (i for i, kind in kinds.items() if kind == digit):
            row, at = [i], parents[i]
            while at != hand:
                if kinds[at] == digit:
                    row.append(at)
                at = parents[at]
            rows.append(row[::-1])
        longest = [row for row in rows if len(row) == max(map(len, rows))]
        if len(longest) == 1:
            found[digit] = longest[0]
    whole = found.pop("fingers", None)
    if whole and not set(found)-{"thumb"}:
        found["middle"] = whole                                   # A mitten. It follows the longest finger.
    return found


def detect(names, parents, rest, mapping):
    """Roles of the fingers below the mapped hands, from names and from where the joints lie. Unclear ones are left out."""
    result, taken = {}, set(mapping.values())
    for side, chains in CHAINS.items():
        if side+"hand" not in mapping:
            continue
        hand = names.index(mapping[side+"hand"])
        for digit, line in _lines(names, parents, hand).items():
            line = list(line)
            while len(line) > 1 and _TIP.search(re.sub("[^a-z]", "", own(names[line[-1]]))):
                line.pop()
            step = lambda k: _length(rest[line[k+1]]-rest[line[k]])  # noqa: E731
            near = _length(rest[line[0]]-rest[hand])
            above, roles = parents[line[0]], list(chains[digit])
            if digit == "thumb":
                if len(line) == 2 and near > 1.5*step(0):
                    roles = roles[1:]                             # It begins at the knuckle.
            elif "carp" in own(names[line[0]]) or len(line) > 2 and near < (.7 if len(line) == 3 else 1.)*step(0):
                pass                                              # The first joint lies at the wrist.
            elif above != hand and re.search("palm|carp", own(names[above])) and sum(
                    parent == above and digit_of(names[i]) is not None for i, parent in enumerate(parents)) == 1:
                line.insert(0, above)
            else:
                roles = roles[1:]
            if len(line) == len(roles)+1:
                line.pop()                                        # Mixamo numbers the tip like a joint.
            picked = dict(zip(roles, (names[i] for i in line)))
            if len(line) <= len(roles) and not taken & set(picked.values()):
                result.update(picked)
                taken |= set(picked.values())
    return result


def _tip(names, parents, rest, joint):
    """The joint at the end of the last bone, if there is one."""
    ends = [i for i, parent in enumerate(parents) if parent == joint and not _HELPER.search(own(names[i]))
            and (digit_of(names[i]) or _TIP.search(own(names[i])))
            and _length(rest[i]-rest[joint]) > .1*_length(rest[joint]-rest[parents[joint]])]
    return ends[0] if len(ends) == 1 else None


def _unit(v):
    return v/np.linalg.norm(v, axis=-1, keepdims=True)


def _swing(a, b):
    """Shortest turns from directions a to b. Opposite ones turn about any axis across."""
    a, b = np.broadcast_arrays(_unit(a), _unit(b))
    q = np.concatenate((np.cross(a, b), 1.+np.sum(a*b, axis=-1, keepdims=True)), axis=-1)
    lost = np.linalg.norm(q, axis=-1) < 1e-7
    if np.any(lost):
        side = _unit(np.cross(a, np.eye(3)[np.abs(a).argmin(axis=-1)]))
        q = np.where(lost[..., None], np.concatenate((side, np.zeros_like(q[..., :1])), axis=-1), q)
    return Rotation.from_quat(q).as_matrix()


def _palm(hands, change):
    """The turn from the resting palm of the master to the one of the character. Each is its rest pose and its joints."""
    knuckles = [digit for digit in DIGITS[1:] if all(digit in joints for _, joints in hands)]
    frames = []
    for rest, joints in hands:
        hand = rest[joints["hand"]]
        along = hand-rest[joints["lowerarm"]]
        if knuckles:
            first, last = (rest[joints[knuckles[k]]] for k in (0, -1))
            along = (first+last)/2-hand
        if len(knuckles) > 1:
            across = first-last
        else:
            across = rest[joints["thumb"]]-hand if all("thumb" in row for _, row in hands) else np.zeros(3)
        frames.append((along, across, np.cross(along, across)))
    (a, _, _), (b, _, _) = frames
    if any(_length(up) < .2*_length(along)*_length(across) or not _length(up) for along, across, up in frames):
        # Nothing tells where this palm faces, so it faces as the one of the master does.
        return _swing(change @ a, b) @ change if _length(a) and _length(b) else change
    a, b = (np.column_stack((_unit(along), _unit(up), np.cross(_unit(along), _unit(up)))) for along, _, up in frames)
    return b @ a.T


def _way(rest, bind, joints, row, k, tip):
    """Where a bone of the character points at rest. Without a joint at its end, bones use the same axis of their own."""
    joint = row[k][1]
    if k+1 < len(row) or tip is not None:
        return rest[row[k+1][1] if k+1 < len(row) else tip]-rest[joint]
    start, end = (row[k-1][1], joint) if k else (joints["lowerarm"], joints["hand"])
    before = rest[end]-rest[start]
    near = before if k else rest[joint]-rest[joints["hand"]]
    way = bind[joint] @ bind[start].T @ before
    return way if way @ near > .5*_length(way)*_length(near) else near


def palms(sk, src, dst, rest, change):
    """Both hands: the turn from the resting palm of the master to that of the character, its joints, the master's fingers.

    A character that rests with its arms down has its hands down too. Its palms follow the master's all the same.
    """
    names, source, result = sk["names"], np.asarray(sk["rest"], float), {}
    for side in CHAINS:
        if any(side+part not in roles for part in ("hand", "lowerarm") for roles in (src, dst)):
            continue
        found = detect(names, sk["parents"], source, {side+"hand": names[src[side+"hand"]]})
        found = {role: names.index(name) for role, name in found.items()}
        hands = []
        for at, roles in ((source, {**src, **found}), (rest, dst)):
            starts = {d: side+d+("metacarpal" if d == "thumb" else "proximal") for d in DIGITS}
            hands.append((at, dict({part: roles[side+part] for part in ("hand", "lowerarm")},
                                   **{d: roles[role] for d, role in starts.items() if role in roles})))
        result[side] = _palm(hands, change), hands[1][1], found
    return result


def follow(sk, palms, world, src, rig, dst, rest, bind, poses):
    """Global rotations of the mapped finger bones, from those of the master and of the hands that the character has.

    A finger that the master does not have keeps its resting place in the hand.
    """
    names, source, result = sk["names"], np.asarray(sk["rest"], float), {}
    for side, (palm, joints, found) in palms.items():
        chains = CHAINS[side]
        mine = {digit: [(role, dst[role]) for role in chain if role in dst] for digit, chain in chains.items()}
        if not any(mine.values()):
            continue
        hand, wrist = dst[side+"hand"], src[side+"hand"]
        turned = poses[hand] @ bind[hand].T
        inner = turned @ palm @ world[:, wrist].swapaxes(-1, -2)
        for digit, row in mine.items():
            result.update((i, turned @ bind[i]) for _, i in row)
            theirs = [found[role] for role in chains[digit] if role in found]
            tip = _tip(names, sk["parents"], source, theirs[-1]) if theirs else None
            row = [(role, i) for role, i in row if role in found]
            if tip is None or not row:
                continue
            last = _tip(rig["names"], rig["parents"], rest, row[-1][1])
            for k, (role, i) in enumerate(row):
                j = found[role]
                if role.endswith("metacarpal") and digit != "thumb":
                    result[i] = inner @ world[:, j] @ palm.T @ bind[i]     # The palm keeps the shape of the character.
                    continue
                # A bone that stands for several of the master points to where those end.
                end = found[row[k+1][0]] if k+1 < len(row) else tip
                span, way, rotation = source[end]-source[j], _way(rest, bind, joints, row, k, last), world[:, j]
                if min(_length(span), _length(way)) < 1e-9:
                    continue
                if sk["parents"][end] != j:
                    chord, at = 0., end
                    while at != j:
                        parent = sk["parents"][at]
                        chord, at = chord+world[:, parent] @ (source[at]-source[parent]), parent
                    rotation = _swing(rotation @ span, chord) @ rotation
                result[i] = inner @ rotation @ palm.T @ _swing(way, palm @ span) @ bind[i]
    return result
