"""Eyes, lids and mouth of a finished body: glances that arrive before the head, blinks, small darts, and a jaw that speaks.

The eyes and the jaw are joints of the skeleton and go into the motion itself. Lids and lips have no joints, so face.json carries them, and
everything else, as ARKit blendshape names from 0 to 1. No randomness: the same take gives the same face.
"""
import math

import motion_rules
import motion_timeline

FPS = 30
SCHEMA_ID = "ruyi.motion.face.v1"
JAW, EYES, HEAD, CHEST = 8, (9, 10), 6, 3
SIDE, UP, OPEN = 28., 20., 20.                # degrees that an eye turns to the side, up or down, and that a jaw opens at most
DOWN = 25.                                    # degrees that an eye turns down (rules 64)
_BOTH = ("Left", "Right")


def _pair(name, value):
    return {name+side: value for side in _BOTH}


# The shapes of ruyi.voice.mouth.v1, as the voice component of the workbench writes them.
SHAPES = dict(
    rest={}, closed=dict(_pair("mouthPress", .4), mouthRollLower=.25, mouthRollUpper=.2), bite=dict(_pair("mouthUpperUp", .25), jawOpen=.06, mouthRollLower=.45),
    tongue=dict(_pair("mouthLowerDown", .2), jawOpen=.15, tongueOut=.25), tip=dict(_pair("mouthLowerDown", .25), **_pair("mouthUpperUp", .1), jawOpen=.14),
    back=dict(_pair("mouthLowerDown", .2), **_pair("mouthStretch", .1), jawOpen=.2), push=dict(_pair("mouthLowerDown", .2), **_pair("mouthUpperUp", .15), jawOpen=.1, mouthFunnel=.5, mouthPucker=.2),
    narrow=dict(_pair("mouthStretch", .3), **_pair("mouthLowerDown", .3), **_pair("mouthUpperUp", .15), jawOpen=.04), curl=dict(jawOpen=.15, mouthFunnel=.3, mouthPucker=.25),
    open=dict(_pair("mouthLowerDown", .3), **_pair("mouthUpperUp", .15), jawOpen=.6), mid=dict(_pair("mouthStretch", .15), **_pair("mouthLowerDown", .3), **_pair("mouthUpperUp", .15), jawOpen=.33),
    wide=dict(_pair("mouthSmile", .3), **_pair("mouthStretch", .25), **_pair("mouthLowerDown", .25), jawOpen=.16), round=dict(jawOpen=.38, mouthFunnel=.55, mouthPucker=.15),
    pucker=dict(jawOpen=.14, mouthPucker=.75, mouthFunnel=.2))
SHUT = ("closed", "bite")
MOUTH = dict(type="object", required=["keys"], description="Mouth track of the voice tool (ruyi.voice.mouth.v1). Left out, the mouth is guessed from the spelling.", properties=dict(
    schema=dict(type="string"), durationMs=dict(type="number", minimum=0, maximum=600000),
    keys=dict(type="array", maxItems=6000, items=dict(type="array", minItems=3, maxItems=4), description="[fromMs, toMs, shape, strength 0..1]")))
SCHEMA = dict(anyOf=[dict(type="boolean"), dict(type="object", additionalProperties=False, properties=dict(
    eyes=dict(type="boolean"), blinks=dict(type="boolean"), mouth=dict(type="boolean")))],
    description="Eyes that look where the head will be, small darts, blinks, and with speech the jaw and lips. In the eye and jaw joints of the motion and in face.json (ARKit names). A new clip has it, false for none.")
_VOWEL = dict(a="open", e="mid", i="wide", o="round", u="pucker", y="wide")
_LETTER = dict(p="closed", b="closed", m="closed", f="bite", v="bite", t="tip", d="tip", n="tip", l="tip", k="back", g="back", h="back", s="narrow", z="narrow", c="narrow", j="push", r="curl", w="pucker", q="back", x="narrow")


def validate(args):
    mouth = args.get("speech", {}).get("mouth")
    for i, key in enumerate(mouth["keys"] if mouth else ()):
        ok = (all(type(v) in (int, float) and math.isfinite(v) for v in (*key[:2], *key[3:])) and key[2] in SHAPES and 0 <= key[0] < key[1] <= 600000 and all(0 <= v <= 1 for v in key[3:]))
        if not ok:
            raise ValueError(f"speech.mouth.keys[{i}] is [fromMs, toMs, shape, strength] with a shape of {', '.join(SHAPES)}.")


def parts(args):
    row = args.get("face", False)
    return dict.fromkeys(("eyes", "blinks", "mouth"), row) if isinstance(row, bool) else dict(dict.fromkeys(("eyes", "blinks", "mouth"), True), **row)


def spelled(word):
    """Mouth keys of one written word: its letters share its time, vowels take twice as much. A Chinese character is one open syllable."""
    text, rows = motion_timeline.bare(word["text"]), []
    for k, letter in enumerate(text):
        if "\u4e00" <= letter <= "\u9fff":
            rows += [("tip", 1.), (("open", "mid", "wide", "round")[ord(letter) % 4], 2.6)]
        elif letter in _VOWEL:
            # A silent e at the end keeps the mouth of what came before it.
            silent = letter == "e" and k == len(text)-1 and len(text) > 3
            rows.append((rows[-1][0], .4) if silent and rows else (_VOWEL[letter], 2.))
        elif letter in _LETTER:
            rows.append(("push", 1.) if letter in "cst" and text[k+1:k+2] == "h" else (_LETTER[letter], .8))
        elif letter.isdigit():
            rows.append(("mid", 2.))
    total, at, out = sum(w for _, w in rows) or 1., word["startMs"], []
    for shape, weight in rows:
        end = at+weight/total*(word["endMs"]-word["startMs"])
        out.append([at, end, shape, 1. if shape in SHUT else .55+.35*word.get("stress", .5)])
        at = end
    return out


# ---------------------------------------------------------------- numpy from here on

def mouth(speech, n, fade=60.):
    """Every ARKit channel of the mouth, (frames,) each."""
    import numpy as np
    keys = speech["mouth"]["keys"] if "mouth" in speech else [key for word in speech["words"] for key in spelled(word)]
    t, out = (np.arange(n)/FPS-speech.get("startSeconds", 0.))*1000., {}
    weights = {}
    for a, b, shape, *power in keys:
        if shape == "rest":
            continue
        weight = np.clip((t-a+fade/2)/fade, 0., 1.)*np.clip((b+fade/2-t)/fade, 0., 1.)*(power[0] if power else 1.)
        if shape in SHUT and n:
            # Lips that meet for less than a frame still meet in one.
            k = int(round(((a+b)/2000.+speech.get("startSeconds", 0.))*FPS))
            if 0 <= k < n:
                weight[k] = 1.
        weights[shape] = np.maximum(weights.get(shape, 0.), weight)
    total = np.maximum(1., sum(weights.values(), np.zeros(n)))
    shut = np.maximum.reduce([weights.get(shape, np.zeros(n)) for shape in SHUT])
    for shape, weight in weights.items():
        for name, value in SHAPES[shape].items():
            out[name] = out.get(name, 0.)+weight/total*value
    if "jawOpen" in out:
        out["jawOpen"] = out["jawOpen"]*(1.-.85*shut)
    return out


def _angles(way):
    """Degrees to the left and down of directions seen from a head that looks along +Z."""
    import numpy as np
    return np.stack((np.degrees(np.arctan2(way[..., 0], way[..., 2])), -np.degrees(np.arctan2(way[..., 1], np.hypot(way[..., 0], way[..., 2])))), axis=-1)


def looks(head, points, look_at, seed=11):
    """Where the eyes point, degrees left and down against the head, and the frames in which they jump.

    A head that turns goes to something: the eyes are there first and wait until the head has come. Then they dart about a little.
    """
    import numpy as np
    from scipy.ndimage import gaussian_filter1d
    n = len(head)
    ahead = head[:, :, 2]
    heading = np.stack((np.degrees(np.unwrap(np.arctan2(ahead[:, 0], ahead[:, 2]))), -np.degrees(np.arcsin(np.clip(ahead[:, 1], -1., 1.)))), axis=1)
    quiet = gaussian_filter1d(heading, 1.5, axis=0, mode="nearest")
    speed = np.r_[0., np.linalg.norm(np.diff(quiet, axis=0), axis=1)*FPS]
    goal, jumps = np.zeros((n, 2)), []
    moving = speed > 40.
    edges = np.flatnonzero(np.diff(np.r_[False, moving, False])).reshape(-1, 2)
    for a, b in edges:
        size = float(np.linalg.norm(quiet[min(b, n-1)]-quiet[a]))
        if size < 9. or b-a > 45:
            continue                          # A head that goes round for long follows something. So do the eyes.
        a, end = max(0, a-3), min(b, n-1)
        goal[a:end] = quiet[end]-quiet[a:end]
        jumps.append((a, size))
    if look_at:
        for a, b, at in look_at:
            way = np.einsum("nji,nj->ni", head[a:b], np.asarray(at, float)-points[a:b])
            goal[a:b] = _angles(way)
            jumps.append((a, float(np.linalg.norm(goal[a]))))
    goal = np.clip(goal, [-SIDE, -UP], [SIDE, UP if motion_rules.rule() < 64 else DOWN])
    # An eye jumps within a frame or two, it does not glide.
    rng, darts, at = np.random.default_rng(seed), np.zeros((n, 2)), 6
    while at < n:
        long = int(rng.integers(8, 48))
        if not moving[at:at+2].any():
            darts[at:at+long] = rng.normal(0., 1., 2)*[1.7, 1.1]
        at += long
    out = goal+np.clip(darts, -4., 4.)
    soft = out.copy()
    if n > 2:
        soft[1:-1] = .15*out[:-2]+.7*out[1:-1]+.15*out[2:]
    return soft, sorted(jumps)


def blinks(n, jumps, *, every=3.6, stops=(), seed=5):
    """0 open, 1 shut. People blink when the eyes jump far, at the end of a thought, and else at uneven times."""
    import numpy as np
    rng, starts = np.random.default_rng(seed), []
    for a, size in jumps:
        if size > 18. and (not starts or a-starts[-1] > 20):
            starts.append(max(0, a-1))
    starts += [s for s in stops if all(abs(s-other) > 20 for other in starts)]
    starts.sort()
    at, spaced = int(rng.integers(12, max(13, int(every*FPS)))), []
    for limit in [*starts, n]:
        while at < limit-16:
            spaced.append(at)
            at += int(max(18, every*FPS*rng.lognormal(-.12, .5)))
        at = max(at, limit+int(max(18, every*FPS*rng.lognormal(-.12, .5))))
    out = np.zeros(n)
    # Shut in two frames, open again in four.
    shape = np.array([.45, 1., .95, .62, .3, .1])
    for a in sorted((*starts, *spaced)):
        if 0 <= a < n:
            part = shape[:n-a]
            out[a:a+len(part)] = np.maximum(out[a:a+len(part)], part)
    return out


def calm(r, args):
    """Eyes and jaw back in the middle, where this request moves them again: the take that it starts from had a face already."""
    import numpy as np
    on, r = parts(args), r.copy()
    r[:, [*(EYES if on["eyes"] else ()), *((JAW,) if on["mouth"] and args.get("speech") else ())]] = np.eye(3)
    return r


def over(old, new, args):
    """The face of the take with what this request makes anew. A new text takes the old mouth away."""
    if not old or not new:
        return new or old
    on = parts(args)
    gone = [*(("mouth", "jaw", "tongue", "brow") if on["mouth"] and args.get("speech") else ()), *(("eyeLook",) if on["eyes"] else ()), *(("eyeBlink", "eyeWide") if on["blinks"] else ())]
    return dict(sorted(({k: v for k, v in old.items() if not k.startswith(tuple(gone))} | new).items()))


def gaze_windows(args, n):
    """(first, end, point) while the poses ask the head to look at a place. Since rules 64 a pose that says nothing about the head leaves it where it looks, as the neck does."""
    rows, poses = [], args.get("poses", ())
    if motion_rules.rule() >= 64:
        poses = [pose for pose in poses if "head" in pose or "pose" in pose]
    for a, b in zip(poses, [*poses[1:], None]):
        if "lookAt" in a.get("head", {}):
            # The eyes are there first: when the pose comes the look has arrived.
            rows.append((max(0, a["frame"]-3) if motion_rules.rule() >= 64 else a["frame"], min(n, b["frame"]-3) if b and "head" in b else min(n, b["frame"]) if b else n, a["head"]["lookAt"]))
    return [row for row in rows if row[1]-row[0] >= 3]


def act(r, p, args, sk, seen=None):
    """Turn the eyes and the jaw of the local rotations (frames, 77, 3, 3). Returns them and the face, or None without one.
    seen gives the places in metres, one per frame, of the things and people that lookAt names."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    from motion_quality import pose_tracks
    on, n = parts(args), len(r)
    if not any(on.values()):
        return r, None
    r, tracks = r.copy(), pose_tracks(r, p, sk, FPS)
    size, style, channels, jumps = args.get("characterScale", 1.), args.get("style", {}), {}, []
    head = tracks["global_rot_mats"][:, HEAD]
    if on["eyes"]:
        if motion_rules.rule() >= 64:
            r[:, list(EYES)] = np.eye(3)           # A look far down has turned them already. It comes again below, with all the rest.
        middle = tracks["posed_joints"][:, list(EYES)].mean(axis=1)
        eyes, jumps = looks(head, middle, [(a, b, (seen[at][a:b] if isinstance(at, str) else np.array(at))/size) for a, b, at in gaze_windows(args, n)])
        turned = Rotation.from_euler("YX", eyes, degrees=True).as_matrix()
        for j, side in zip(EYES, _BOTH):
            r[:, j] = turned @ r[:, j]
            left, down = eyes.T/[[SIDE], [UP]]
            outside = left if side == "Left" else -left
            channels.update({"eyeLookOut"+side: np.maximum(0., outside), "eyeLookIn"+side: np.maximum(0., -outside),
                             "eyeLookDown"+side: np.maximum(0., down), "eyeLookUp"+side: np.maximum(0., -down)})
    talk = args.get("speech")
    if on["blinks"]:
        ends = [int((talk.get("startSeconds", 0.)+w["endMs"]/1000.)*FPS)+2 for w, after in zip(talk["words"], [*talk["words"][1:], None])
                if after is None or after["startMs"]-w["endMs"] > 180] if talk else []
        shut = blinks(n, jumps, every=3.6*(1.-.45*style.get("nervous", 0.)), stops=ends[::2])
        # Tired lids hang and lids go down with the eyes.
        low = .32*style.get("tired", 0.)+.35*channels.get("eyeLookDownLeft", np.zeros(n))
        for side in _BOTH:
            channels["eyeBlink"+side] = low+(1.-low)*shut
        if style.get("nervous"):
            channels.update(_pair("eyeWide", .4*style["nervous"]*(1.-shut)))
    if on["mouth"] and talk:
        channels.update(mouth(talk, n))
        turned = Rotation.from_euler("x", channels.get("jawOpen", np.zeros(n))[:, None]*OPEN, degrees=True).as_matrix()
        r[:, JAW] = turned @ r[:, JAW]
        brow = np.zeros(n)
        for word in talk["words"]:
            if word.get("stress", 0.) >= .8:
                k = (talk.get("startSeconds", 0.)+motion_timeline.stressed_ms(word)/1000.)*FPS
                brow = np.maximum(brow, .5*np.exp(-((np.arange(n)-k)/5.)**2))
        if brow.any():
            channels["browInnerUp"] = brow
    return r, {name: np.clip(track, 0., 1.) for name, track in sorted(channels.items())}


def opened(file, frames=None):
    """The channels of a face.json, one value a frame. A file of another length belongs to another motion."""
    import numpy as np
    from motion_chains import unpack
    from plugin import read
    saved = read(file)
    n = saved["frames"]
    if saved["schema"] != SCHEMA_ID or type(n) is not int or n < 1 or frames is not None and n != frames:
        raise ValueError("face.json belongs to another motion")
    found = {name: unpack(text, n).astype(float) for name, text in saved["channels"].items()}
    if not all(np.isfinite(track).all() for track in found.values()):
        raise ValueError("face.json has a value that is no number")
    return {name: np.clip(track, 0., 1.) for name, track in found.items()}


def brief(channels, n):
    """The few numbers that a simple figure needs: lids, where the eyes look, jaw, round and wide lips, brows. Between 0 and 1, the look in degrees left and up."""
    import numpy as np
    get = lambda name: channels.get(name, np.zeros(n))  # noqa: E731
    found = dict(jaw=get("jawOpen"), round=np.maximum(get("mouthPucker"), get("mouthFunnel")), wide=np.clip(2.*np.maximum(get("mouthStretchLeft"), get("mouthSmileLeft")), 0., 1.),
                 brow=get("browInnerUp"), lids=np.stack([get("eyeBlink"+side) for side in _BOTH], axis=1))
    found = {name: track for name, track in found.items() if track.max(initial=0.) > 0.}
    if any(name.startswith("eyeLook") for name in channels):
        left = SIDE*(get("eyeLookOutLeft")-get("eyeLookInLeft"))
        found["look"] = np.stack((left, UP*(get("eyeLookUpLeft")-get("eyeLookDownLeft"))), axis=1)
    return found


def document(channels, n):
    """face.json and its short summary."""
    import numpy as np
    from motion_chains import pack
    shut = channels.get("eyeBlinkLeft", np.zeros(n))
    return (dict(schema=SCHEMA_ID, fps=FPS, frames=n, names="ARKit", encoding="base64 of little-endian float32, one value a frame",
                 joints=dict(jaw="Jaw", leftEye="LeftEye", rightEye="RightEye"), channels={name: pack(track) for name, track in channels.items()}),
            dict(channels=len(channels), blinks=int((np.diff((shut > .8).astype(int), prepend=0) > 0).sum()), speaks="jawOpen" in channels))
