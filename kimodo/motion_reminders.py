"""What an author would want to hear about a take that breaks no limit, from rule 64 on. An agent stops at passed: true.

  a hand in the air   somebody sits, and a hand that has nothing to do stays some centimetres over the thigh
  a dry cup           the request says that the person drinks, and what the hand holds never comes to the lips

They are told among the warnings and fail nothing: a hand may hover on purpose, and a word in a name is no order."""
import re

import numpy as np

import motion_rules

LIPS = 0., -.005, .10                          # metres from the head joint, in its own axes, for a body of the reference size
FAR = dict(body=.06, line=.12, palm=.18)       # a drinking vessel is at the lips up to here: its solid, a thing without one, or the palm if the hand is empty
OVER = .02, .12                                # metres of air between hand and thigh that look like a hand forgotten there. Less is the softness of clothes.
REST, SWAY, EVERY = 30, .03, 6                 # frames that a hand has to stay, the way it may go meanwhile, and how often its skin is measured
TOUCHES = .015                                 # metres: lies on something else
LEVEL = .5                                     # sine of the slope up to which a thigh is a lap
FLAT = .5                                      # how much of the palm faces down or up. Hands that face each other hold something, drawn or not.

MOST = 200                                     # samples of the skin on one long stretch

# To drink is a word for doing and for a thing. It is something that is done unless one of these stands before it, or after it.
_THING_BEFORE = frozenset("""the a an his her their your my its our no this that these those of with for some any more another two three both hot cold warm cool soft fresh full empty
    last first long deep big small little tiny quick slow carry carries carrying carried pick picks picking put puts putting pick-up set sets setting take takes taking bring brings bringing
    serve serves serving pour pours pouring order orders ordering buy buys buying offer offers offering mix mixes mixing make makes making get gets getting fetch fetches hold holds holding
    hand hands handing give gives giving pass passes passing up down away back out""".split())
_THING_AFTER = re.compile(r" ?(?:glass|glasses|fountain|machine|trolley|cart|tray|holder|bottle|horn|game|menu|order)\b| (?:on|from|off|to|for|in) (?:(?:the|a|an|his|her|their) )?(?:\w+ )?(?:table|tray|shelf|counter|bar|waiter|fridge|guests?|hand)\b", re.I)
# In the same clause: it is not done, not yet, no longer, or by somebody else.
_NOT = re.compile(r"\b(?:not|never|without|before|after|until|instead|refuses?|stop(?:s|ped)?|finish(?:es|ed)?|lets?|offers?|gives?|helps?|watch(?:es)?)\b|n't\b", re.I)
_CLAUSE = re.compile(r"[.,;:!?]|\b(?:and|then|while)\b", re.I)
_DOES = re.compile(r"\b(?:drink|drinks|drinking|sip|sips|sipping|gulp|gulps|gulping|swig|swigs|swigging)\b", re.I)
_TAKES = re.compile(r"\b(?:take|takes|taking|have|has|having)(?: (?:an?|another|one|his|her))?(?: (?:last|first|long|deep|big|small|little|tiny|quick|slow))? (?:drink|sip|gulp|swig)\b", re.I)
_CHINESE = re.compile(r"喝(?![彩止令道醉问斥退完])|喝完(?=[这那一半最剩杯])|(?<=把)[^，。；]{1,8}喝完|饮(?=[用茶酒水])(?!水机|用水)|啜饮|抿一?口")
_CHINESE_NOT = re.compile(r"[没未别勿]|不(?![停断])|停止|禁止|拒绝|无法|[大吆]$|给(?!自己)|[喂递让请帮]")
# Without a cup: the lips go to the water, or a straw to the lips.
ELSEWHERE = re.compile(r"\bstraw\b|\b(?:from|at|out of|under) (?:(?:the|a|an) )?(?:\w+ )?(?:fountain|tap|faucet|stream|river|spring|hose)\b|吸管|水龙头|饮水机|(?:从|就着|趴在|俯身|蹲在).{0,6}[溪河泉湖]", re.I)


def drinking(text):
    """The words of this text that say that the person drinks, or None."""
    for found in _CHINESE.finditer(text):
        if not _CHINESE_NOT.search(re.split(r"[，。；、,.;]|然后|再(?!也)", text[:found.start()])[-1]):
            return found[0]
    for pattern in (_TAKES, _DOES):
        for found in pattern.finditer(text):
            before = _CLAUSE.split(text[:found.start()])[-1]
            words = before.split()
            if _NOT.search(before) or _THING_AFTER.match(text, found.end()) or pattern is _DOES and words and words[-1].lower() in _THING_BEFORE:
                continue
            return found[0]
    return None

def words(args):
    """What the request says that the person does: the names of its poses and the sentences for the drawing."""
    said = [pose["name"] for pose in args.get("poses", ()) if isinstance(pose.get("name"), str)]
    text = (args.get("between") or {}).get("text", "")
    return said+([text] if isinstance(text, str) else [part["text"] for part in text])


def drinks(args):
    """The words of the request that say so, or None."""
    said = words(args)
    if any(ELSEWHERE.search(text) for text in said):
        return None
    return next((found for text in said if (found := drinking(text))), None)


def in_hand(stage):
    """name of a thing -> hand -> frames in which this hand has it: it holds it, is fixed to it, or goes along with it."""
    found = {}

    def add(name, joint, first, end):
        for part in joint.split("+"):
            if part.endswith("-hand"):
                found.setdefault(name, {}).setdefault(part[:-5], np.zeros(stage.n, bool))[first:end] = True
    for row in stage.objects:
        for hold in row.get("held", ()):
            add(row["name"], hold["joint"], hold["startFrame"], hold["endFrame"])
    for row in stage.contacts:
        if row.get("object") in stage.moving:
            add(row["object"], row["joint"], row["startFrame"], row["endFrame"])
    for side in ("left", "right"):
        rows = [(pose["frame"], pose[side+"Hand"].get("space")) for pose in stage.poses if side+"Hand" in pose]
        for (a, space), (b, _) in zip(rows, (*rows[1:], (stage.n, None))):
            if space in stage.moving:
                add(space, side+"-hand", a, b)
    return found


def _to_lips(stage, name, lips):
    """Metres over time between this thing and the lips, how much of that is near enough, and the way to go."""
    solids = [solid for solid in stage.placed.solids if solid.carrier == name and not solid.ghost]
    for solid in solids:
        local = stage.placed.local(solid, lips[:, None])[:, 0]
        gap = solid.distance(local)

        def way(f, solid=solid, local=local, gap=gap):
            step = 1e-3*np.eye(3)
            slope = (solid.distance(local[f]+step)-solid.distance(local[f]-step))/2e-3
            seen = stage.placed.way(solid, stage.n)
            return gap[f]*(slope if seen is None else seen[0][f] @ slope)
        yield gap, FAR["body"]*stage.size, way
    if not solids and name in stage.moving:
        turn, at = stage.moving[name]
        row = next(one for one in stage.objects if one["name"] == name)
        for end in np.array([[0., 0., 0.], *np.reshape(row.get("points", ()), (-1, 3))]):
            spot = at+turn @ end
            yield np.linalg.norm(lips-spot, axis=1), FAR["line"]*stage.size, lambda f, spot=spot: lips[f]-spot[f]


def dry_cup(stage):
    """The sentence for a request to drink in which nothing comes to the lips."""
    said = drinks(stage.args or {})
    if not said:
        return []
    size, things = stage.size, in_hand(stage)
    lips = stage.joint("Head")+stage.turn("Head") @ np.array(LIPS)*size
    best = None                                                           # metres beyond what is near enough, metres, frame, thing, hand, way to go
    for name, sides in things.items():
        # Where it stood before it was taken and after it was put down says nothing about drinking.
        had = np.any(list(sides.values()), axis=0)
        for gap, near, way in _to_lips(stage, name, lips):
            f = int(np.where(had, gap, np.inf).argmin())
            if best is None or gap[f]-near < best[0]:
                best = float(gap[f])-near, float(gap[f]), f, name, next(side for side, frames in sides.items() if frames[f]), way
    if not things:
        for side in ("right", "left"):
            gap = np.linalg.norm(lips-stage.palms[side][0], axis=1)
            f = int(gap.argmin())
            if best is None or gap[f]-FAR["palm"]*size < best[0]:
                best = float(gap[f])-FAR["palm"]*size, float(gap[f]), f, None, side, None
    if best is None or best[0] <= 0:
        return []
    _, gap, f, name, side, way = best
    where = f"The nearest is frame {f}, where the lips are at {_spot(lips[f])}. "
    if name is None:
        return [f"The request says '{said}', but no hand comes nearer than {gap:.2f} m to the lips. {where}Bring the {side} hand there, or give it a cup to drink from."]
    way = way(f)*max(0., 1-.01*size/max(gap, 1e-9))
    # What is held goes with the hand. What has keys of its own takes the hand along.
    if any(hold["startFrame"] <= f < hold["endFrame"] for row in stage.objects if row["name"] == name for hold in row.get("held", ())):
        fix = _add(stage, side, f, way)
    else:
        fix = f"Add {_spot(way)} to the position of {name} in its keys there."
    return [f"The request says '{said}', but '{name}' comes no nearer than {gap:.2f} m to the lips. {where}{fix}"]


def _add(stage, side, f, way):
    """What to add to the place of a hand so that it goes this way in the scene. The place may be written in the axes of the chest or of a thing."""
    key = side+"Hand"
    poses = [pose for pose in stage.poses if isinstance(pose.get(key), dict) and "position" in pose[key]]
    if not poses:
        return f"Move the {side} hand by {_spot(way)} there."
    pose = min(poses, key=lambda pose: abs(pose["frame"]-f))
    space = pose[key].get("space", "world")
    turn = stage.turn("Chest") if space == "chest" else stage.turn("Hips") if space == "pelvis" else stage.moving[space][0] if space in stage.moving else None
    return f"Add {_spot(way if turn is None else turn[pose['frame']].T @ way)} to {key}.position{'' if turn is None else ', which is written in '+space+' space,'} at frame {pose['frame']}."


def _spot(p):
    return "["+", ".join(f"{round(float(v), 2)+0.:.2f}" for v in p)+"]"


def sits(stage):
    """Frames in which the hips are on something and the thighs lie: poses say so, or a solid is right under the hips."""
    seated = np.zeros(stage.n, bool)
    poses = stage.poses
    for a, b in zip(poses, (*poses[1:], None)):
        on = [any(part.split("@")[0] == "pelvis" for part in (row or {}).get("support", ())) for row in (a, b)]
        if on[0] and (b is None or on[1]):
            seated[a["frame"]:stage.n if b is None else b["frame"]+1] = True
    hips = stage.joint("Hips")
    for solid in stage.placed.solids:
        if solid.ghost:
            continue
        below = stage.placed.local(solid, np.stack([hips-[0., drop*stage.size, 0.] for drop in (.10, .15, .20)], axis=1))
        seated |= (solid.distance(below.reshape(-1, 3)).reshape(stage.n, -1) < 0).any(axis=1)
    lie = np.zeros(stage.n, bool)
    for side in ("Left", "Right"):
        thigh = stage.joint(side+"Shin")-stage.joint(side+"Leg")
        lie |= np.abs(thigh[:, 1]) < LEVEL*np.linalg.norm(thigh, axis=1)
    return seated & lie


def _busy(stage, side):
    """Frames in which this hand has something to do: it holds, touches or goes to a thing."""
    busy, joint = np.zeros(stage.n, bool), side+"-hand"
    for row in (*(hold for thing in stage.objects for hold in thing.get("held", ())), *stage.contacts):
        if row["joint"] == joint:
            busy[max(0, row["startFrame"]-1):row["endFrame"]+1] = True
    for a, b in zip(stage.poses, (*stage.poses[1:], None)):
        if any((row or {}).get(side+"Hand", {}).get("space", "world") in stage.moving for row in (a, b)):
            busy[a["frame"]:stage.n if b is None else b["frame"]+1] = True
    return busy


def _still(stage, side):
    """Frames of a second or more in which the palm keeps its place over the lap."""
    turn, hips = stage.turn("Hips"), stage.joint("Hips")
    local = np.einsum("nji,nj->ni", turn, stage.palms[side][0]-hips)
    still = np.zeros(stage.n, bool)
    if stage.n < REST:
        return still
    rows = np.lib.stride_tricks.sliding_window_view(local, REST, axis=0)
    for a in np.flatnonzero(np.linalg.norm(rows.max(axis=2)-rows.min(axis=2), axis=1) < SWAY*stage.size):
        still[a:a+REST] = True
    return still


def hovering(stage):
    """side -> [(first, end, metres over the thigh, frame)] of hands that hang over the lap."""
    from motion_lap_geometry import vertical
    import motion_body_touch as touch
    import motion_grasp as grasp
    seated, found = sits(stage), {}
    if seated.sum() < REST:
        return found
    for side in ("left", "right"):
        mask = seated & _still(stage, side) & ~_busy(stage, side) & (np.abs(stage.palms[side][1][:, 1]) > FLAT)
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int))).reshape(-1, 2)
        for a, b in edges[np.diff(edges, axis=1)[:, 0] >= REST]:
            every = max(EVERY, int(np.ceil((b-a)/MOST)))
            frames, over, gaps = np.arange(a+every//2, b, every), [], []
            for some in np.array_split(frames, np.ceil(len(frames)/25)):       # The skin of a long take would not fit into memory at once.
                hand, inside = grasp._points(stage, side+"-hand", some), []
                for leg in ("left", "right"):
                    skin, triangles = np.concatenate([grasp._points(stage, f"{leg}-{part}", some) for part in ("leg", "foot")], axis=1), touch._leg(leg)
                    inside.append([vertical(p, v[triangles]).max() for p, v in zip(hand, skin)])
                gap = -np.max(inside, axis=0)/stage.size
                gaps.extend(gap)
                over.extend((gap > OVER[0]) & (gap < OVER[1]) & ~_lies(stage, side, hand, some, gap))
            # The longest stretch without anything under the hand. A thing that comes by for a moment ends no more than its own.
            parts = np.flatnonzero(np.diff(np.r_[False, over, False].astype(int))).reshape(-1, 2)
            if not len(parts):
                continue
            first, end = max(parts, key=lambda part: part[1]-part[0])
            start, stop = a if first == 0 else int(frames[first]), b if end == len(frames) else int(frames[end-1])+1
            if stop-start >= REST:
                found.setdefault(side, []).append((int(start), int(stop), float(np.median(gaps[first:end]))*stage.size, int(frames[(first+end)//2])))
    return found


def _lies(stage, side, hand, frames, under):
    """Frames in which the hand is on something else, an armrest, a table, the belly or the other hand, or over something that lies on the lap."""
    from scipy.spatial import cKDTree
    import motion_grasp as grasp
    near, on = TOUCHES*stage.size, np.zeros(len(frames), bool)
    drops = np.arange(0., OVER[1]*stage.size, .005)[:, None]*[0., 1., 0.]
    for solid in stage.placed.solids:
        if solid.ghost:
            continue
        low, high = solid.bounds
        way = stage.placed.way(solid, stage.n)
        local = hand if way is None else np.einsum("nji,nmj->nmi", way[0][frames], hand-way[1][frames][:, None])
        close = ((local > low-near) & (local < high+near)).all(axis=2)
        for k in np.flatnonzero(close.any(axis=1) & ~on):
            on[k] = solid.distance(local[k][close[k]]).min() < near
        for k in np.flatnonzero(~on):
            # With no leg under the hand there is nothing to look down to.
            below = stage.palms[side][0][frames[k]]-drops[:max(1, int(np.clip(under[k], 0., OVER[1])*stage.size/.005))]
            on[k] = solid.distance(below if way is None else (below-way[1][frames[k]]) @ way[0][frames[k]]).min() < 0
    for part in ("right-hand" if side == "left" else "left-hand", "torso"):
        for k, skin in enumerate(grasp._points(stage, part, frames)):
            on[k] = on[k] or cKDTree(skin).query(hand[k])[0].min() < near
    return on


def hanging_hand(stage):
    rows = []
    for side, spans in hovering(stage).items():
        a, b, gap, f = max(spans, key=lambda row: row[1]-row[0])
        spot = stage.palms[side][0][f]-[0., gap, 0.]
        rows.append(f"The {side} hand stays {gap:.2f} m over the thigh in frames {a} to {b-1} while the person sits, with nothing under it. "
                    f"Lower it by that much: at frame {f} the palm would be at {_spot(spot)}. Or layers.lapFit \"{side}\" lays it down.")
    return rows


def told(stage):
    """All reminders for this take."""
    if motion_rules.rule() < 64 or not stage.args or stage.args.get("partners"):
        return []
    return dry_cup(stage)+hanging_hand(stage)
