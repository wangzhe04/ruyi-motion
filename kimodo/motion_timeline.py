"""When things happen: beats of music and spoken words become frames, and an accent lands on its frame.

A request may place a pose on a beat, a count or a word. Admission turns that into plain frames, so the solver, the report and a
stored request never see anything else. Admission uses only the standard library.
"""
import math
import re

import motion_mirror

FPS, MAX_FRAMES = 30, 1500                 # the longest clip of key poses, the one place that says it
LATE = 2                                      # frames beside its beat or word that nobody sees
SOFT, SHARP = 1.2, 3.6                         # how long a move keeps its speed before the weakest and the hardest accent stop it
PLACES = ("beat", "count", "word")
_COUNT = re.compile(r"(?:(\d{1,3})[.:])?(\d{1,2})([&ea]?)")
_PART = {"": 0., "e": .25, "&": .5, "a": .75}


def _number(low, high, text=None, kind="number"):
    row = dict(type=kind, minimum=low, maximum=high)
    return dict(row, description=text) if text else row


WORD = dict(type="object", required=["text", "startMs", "endMs"], properties=dict(
    text=dict(type="string", minLength=1, maxLength=80), startMs=_number(0, 600000), endMs=_number(0, 600000),
    stress=_number(0, 1, "How strongly the word is spoken, 1 for the ones that carry the sentence. Left out, it is guessed from the text."),
    stressMs=_number(0, 600000, "Where in the word its loud vowel begins, if known.")))
TEMPO = dict(
    type="object", additionalProperties=False, description="The beat of the music. Then a pose takes beat or count instead of frame, and "
    "result.keys.accents tells how many frames each accent is beside its beat. Give bpm, or the beats that motion_listen read from a file.",
    properties=dict(
        bpm=_number(20, 400), firstBeatSeconds=_number(0, 600, "Where beat 1 is. Default 0."),
        beats=dict(type="array", minItems=2, maxItems=1200, items=_number(0, 600), description="Seconds of every beat, rising, instead of bpm: result.beats of motion_listen."),
        countsPerPhrase=_number(2, 16, "Counts of one phrase for count, 8 for dancers. Default 8.", "integer")))
SPEECH = dict(
    type="object", additionalProperties=False, description="Spoken text with the time of every word, as words or as the file of a speech tool. Then a pose takes word instead of frame. "
    "With gestures the engine also adds beats of the hands on stressed words, fingers for numbers, glances at the ends of phrases and the mouth.",
    properties=dict(
        words=dict(type="array", minItems=1, maxItems=400, items=WORD, description="In order, as a speech tool reports them: [{text, startMs, endMs}]."),
        text=dict(type="string", minLength=1, maxLength=20000, description="The whole text with its signs, if the words come without them. Commas and full stops part the phrases."),
        source=dict(type="string", minLength=1, maxLength=512, description="Instead of words: timings.json of the voice tool (ruyi.voice.timings.v1) inside the studio. mouth.json beside it is taken along."),
        speaker=dict(type="string", minLength=1, maxLength=80, description="With source: only the lines of this speaker."),
        startSeconds=_number(0, 30, "Where in the clip the first millisecond of the recording is. Default 0.")))
PLACE = dict(
    beat=_number(-16, 2400, "Instead of frame, with tempo: 1 is the first beat, 1.5 half a beat later."),
    count=dict(type="string", pattern="^(\\d{1,3}[.:])?\\d{1,2}[&ea]?$", description="Instead of frame, with tempo, as dancers count: \"8\" in the first phrase, \"2.4&\" half a beat after 4 in the second one."),
    word=dict(anyOf=[dict(type="string", minLength=1, maxLength=80), dict(type="object", additionalProperties=False, required=["text"], properties=dict(
        text=dict(type="string", minLength=1, maxLength=80), nth=_number(1, 50, "Which one, if the word is said several times. Default 1.", "integer"),
        at=dict(type="string", enum=["stress", "start", "end"], description="Default stress: where its loud vowel begins. A stroke of the hand ends there."),
        frames=_number(-60, 60, "Frames later (+) or earlier (-).", "integer")))],
        description="Instead of frame, with speech: the word on which this pose arrives."),
    like=dict(type="string", minLength=1, maxLength=160, description="Take everything from the earlier pose with this name. What this pose writes itself wins. A beat that comes back, or the last pose of a loop."),
    mirror=dict(type="boolean", const=True, description="With like: left and right change places, about the plane x = 0 or that of mirrorX. A place of a kit needs a left and a right one, as wheel-left."),
    mirrorX=_number(-1000, 1000, "With mirror: x of the plane, for a body that has moved on."),
    holdFrames=_number(2, 300, "Keep this pose for so many frames before the way to the next one begins. The body goes on breathing and shifting its weight.", "integer"),
    accent=_number(0, 1, "The pose is a hit: it arrives at full speed, stops exactly on its frame and rings a little. 1 is as hard as a dancer hits, .4 a stressed gesture. Not in the middle of a swing."))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _said(seconds):
    return f"{seconds:.2f} s"


# ---------------------------------------------------------------- beats

def beat_seconds(tempo, beat):
    """Seconds of a beat number. 1 is the first one, parts of a beat lie evenly between two."""
    if "beats" not in tempo:
        return tempo.get("firstBeatSeconds", 0.)+(beat-1)*60./tempo["bpm"]
    beats = tempo["beats"]
    k = min(max(int(math.floor(beat-1)), 0), len(beats)-2)
    return beats[k]+(beat-1-k)*(beats[k+1]-beats[k])


def count_beat(text, phrase=8):
    """The beat number of a dancer's count."""
    match = _COUNT.fullmatch(text)
    _require(match, f"count {text!r} is written as 8, 8& or 2.8& (second phrase, count 8 and a half).")
    group, count = int(match[1] or 1), int(match[2])
    _require(1 <= count <= phrase and group >= 1, f"count {text!r}: a phrase has the counts 1 to {phrase}, the first phrase is 1.")
    return (group-1)*phrase+count+_PART[match[3]]


def beat_at(tempo, seconds):
    """The beat number of a moment, with its fraction."""
    if "beats" not in tempo:
        return 1+(seconds-tempo.get("firstBeatSeconds", 0.))*tempo["bpm"]/60.
    beats = tempo["beats"]
    k = min(max(sum(b <= seconds for b in beats)-1, 0), len(beats)-2)
    return 1+k+(seconds-beats[k])/(beats[k+1]-beats[k])


def nearest_beat(tempo, frame):
    """The beat, half or quarter that lies next to a frame, and how many frames later the frame is."""
    beat = beat_at(tempo, frame/FPS)
    beat = min((round(beat*part)/part for part in (1, 2, 4)), key=lambda b: abs(b-beat)+.04*(b % 1 > 0)+.04*(b*2 % 1 > 0))
    return beat, frame-beat_seconds(tempo, beat)*FPS


# ---------------------------------------------------------------- words

def bare(text):
    """A word without the signs around it, in small letters."""
    return re.sub(r"^\W+|\W+$", "", text.lower())


def stressed_ms(word):
    """Where the hand has to be: at the loud vowel, a little after the word begins. A long word is not stressed at its end."""
    if "stressMs" in word:
        return word["stressMs"]
    length = word["endMs"]-word["startMs"]
    return word["startMs"]+min(.3*length, 110.)


def word_seconds(speech, spec):
    spec = dict(text=spec) if isinstance(spec, str) else spec
    nth, wish = spec.get("nth", 1), bare(spec["text"])
    found = [w for w in speech["words"] if bare(w["text"]) == wish] or [w for w in speech["words"] if wish and wish in bare(w["text"])]
    _require(len(found) >= nth, f"The word {spec['text']!r} is {'said only '+str(len(found))+' times' if found else 'not'} in speech.words: "
             + " ".join(w["text"] for w in speech["words"])[:300])
    word = found[nth-1]
    ms = dict(stress=stressed_ms(word), start=word["startMs"], end=word["endMs"])[spec.get("at", "stress")]
    return speech.get("startSeconds", 0.)+ms/1000.+spec.get("frames", 0)/FPS


# ---------------------------------------------------------------- the same pose again

_WHEN = ("frame", *PLACES, "name", "ease", "move", "steps", "holdFrames", "accent", "like", "mirror", "mirrorX", "role", "purpose")


def _turns(pose, last):
    """A heading taken from another pose counts on from the turns that the body has made since."""
    yaw = pose.get("pelvis", {}).get("yawDegrees")
    if yaw is None or last is None:
        return pose
    more = 360*round((last-yaw)/360.)
    return {key: dict(row, yawDegrees=row["yawDegrees"]+more) if more and key in ("pelvis", "leftFoot", "rightFoot") and "yawDegrees" in row else row
            for key, row in pose.items()}


def _again(poses):
    """Write out like, mirror and holdFrames."""
    out, named, heading = [], {}, None
    for i, pose in enumerate(poses):
        _require("like" in pose or not {"mirror", "mirrorX"} & pose.keys(), f"poses[{i}].mirror needs like: the name of the pose to mirror.")
        _require("mirrorX" not in pose or "mirror" in pose, f"poses[{i}].mirrorX needs mirror: true.")
        if "like" in pose:
            _require(pose["like"] in named, f"poses[{i}].like is {pose['like']!r}. Earlier poses are called " + (", ".join(map(repr, named)) or "nothing yet: give them a name")+".")
            source = {k: v for k, v in named[pose["like"]].items() if k not in _WHEN}
            if "mirror" in pose:
                source = motion_mirror.pose(source, 2.*pose.get("mirrorX", 0.))
            again = pose["like"]+(" mirrored" if "mirror" in pose else " again")
            pose = _turns(dict(source), heading) | {k: v for k, v in pose.items() if k not in ("like", "mirror", "mirrorX")}
            pose.setdefault("name", again[:160])
        if "name" in pose:
            named[pose["name"]] = pose
        heading = pose.get("pelvis", {}).get("yawDegrees", heading)
        wait = pose.get("holdFrames")
        out.append({k: v for k, v in pose.items() if k != "holdFrames"})
        if wait:
            _require(i+1 == len(poses) or pose["frame"]+wait < poses[i+1]["frame"], f"poses[{i}].holdFrames is {wait}, but the next pose comes "
                     f"{poses[i+1]['frame']-pose['frame'] if i+1 < len(poses) else 0} frames later. Keep at least 3 frames to get there.")
            _require(pose.get("move") in (None, "ride"), f"poses[{i}] holds and {dict(walk='walks', turn='turns', run='runs', jump='jumps', slide='slides', fall='falls').get(pose.get('move'))}. "
                     "Give the way its own pose after the hold.")
            # A blow lands once, where the pose is reached.
            still = {k: v for k, v in pose.items() if k not in (*_WHEN, "hit") or k == "name"}
            # The way to the next pose starts after the hold, and so does its ease.
            out.append(dict(still, frame=pose["frame"]+wait, name=("still "+pose["name"])[:160] if "name" in pose else "still",
                            **{k: pose[k] for k in ("ease",) if k in pose}))
            out[-2].pop("ease", None)
    return out


# ---------------------------------------------------------------- admission

def uses(args):
    return isinstance(args, dict) and isinstance(args.get("poses"), list) and any(
        isinstance(p, dict) and not {*PLACES, "like", "mirror", "mirrorX", "holdFrames"}.isdisjoint(p) for p in args["poses"])


def check(args):
    """The clocks themselves, whoever uses them."""
    tempo, speech = args.get("tempo"), args.get("speech")
    if tempo is not None:
        _require(("bpm" in tempo) != ("beats" in tempo), "tempo needs either bpm or beats.")
        _require("beats" not in tempo or "firstBeatSeconds" not in tempo, "tempo.beats tells where the first beat is. Leave firstBeatSeconds out.")
        _require("beats" not in tempo or all(b > a for a, b in zip(tempo["beats"], tempo["beats"][1:])), "tempo.beats must rise.")
    if speech is not None:
        _require("words" in speech, "speech needs words, or source with a timings.json.")
        last = 0.
        for i, word in enumerate(speech["words"]):
            _require(word["endMs"] > word["startMs"], f"speech.words[{i}] {word['text']!r} ends before it starts.")
            _require(word["startMs"] >= last-1., f"speech.words[{i}] {word['text']!r} starts before the word in front of it.")
            _require(word["startMs"] <= word.get("stressMs", word["startMs"]) <= word["endMs"], f"speech.words[{i}].stressMs lies outside the word.")
            last = word["startMs"]


def expand(args):
    """The same request with a frame in every pose. One that already has them all comes back untouched."""
    for i, pose in enumerate(args.get("poses", ())):
        _require("frame" in pose or not {*PLACES}.isdisjoint(pose), f"poses[{i}]: frame is missing. Give frame, or beat or count with tempo, or word with speech.")
    check(args)
    if not uses(args):
        return args
    tempo, speech, poses = args.get("tempo"), args.get("speech"), []
    for i, pose in enumerate(args["poses"]):
        given = [k for k in ("frame", *PLACES) if k in pose]
        _require(len(given) == 1, f"poses[{i}] has {' and '.join(given)}. One of them tells when.")
        if given != ["frame"]:
            name = given[0]
            _require(speech if name == "word" else tempo, f"poses[{i}].{name} needs {'speech with its words' if name == 'word' else 'tempo'}.")
            seconds = (word_seconds(speech, pose["word"]) if name == "word" else
                       beat_seconds(tempo, pose["beat"] if name == "beat" else count_beat(pose["count"], tempo.get("countsPerPhrase", 8))))
            frame = int(math.floor(seconds*FPS+.5))
            _require(0 <= frame < MAX_FRAMES, f"poses[{i}].{name} {pose[name]!r} is at {_said(seconds)}, frame {frame}. A clip has the frames 0 to {MAX_FRAMES-1}.")
            pose = dict({k: v for k, v in pose.items() if k != name}, frame=frame)
            if poses:
                _require(frame > poses[-1]["frame"], f"poses[{i}].{name} is frame {frame}, not after the pose before it at {poses[-1]['frame']}.")
        poses.append(pose)
    return dict(args, poses=_again(poses))


# ---------------------------------------------------------------- accents: numbers only from here on

def accents(poses):
    """(frame, strength, frame of the pose before, frame of the pose after) of every hit."""
    rows = [(p["frame"], p.get("accent", 0.)) for p in poses]
    return [(f, power, rows[i-1][0], rows[i+1][0] if i+1 < len(rows) else None) for i, (f, power) in enumerate(rows) if power and i]


def clock(t, poses, still=()):
    """Frames as the body lives them. Before an accent the body keeps its speed until it stops dead on the frame, after it the body sets off again.

    Every key keeps its frame. still are stretches (first, last) whose timing belongs to gravity or to planned steps.
    """
    import numpy as np
    t = np.asarray(t, float)
    out = t.copy()

    def run(u, sharp):
        """0 to 1 at an even pace that only gives way at the end."""
        return ((sharp+1.)*u-u**(sharp+1.))/sharp
    hits = accents(poses)
    for frame, power, before, after in hits:
        sharp = SOFT+(SHARP-SOFT)*power
        for a, b, lands in ((before, frame, True), (frame, after, False)):
            if b is None or b-a < 2 or any(a < y and x < b for x, y in still):
                continue
            if not lands and any(b == other[0] for other in hits):
                continue                      # The next hit already decides this way.
            inside = (t > a) & (t < b)
            u = (t[inside]-a)/(b-a)
            out[inside] = a+(b-a)*(run(u, sharp) if lands else 1.-run(1.-u, sharp))
    return out


def ring(n, track, poses, cap, still=(), share=.11):
    """What a channel (frames, k) does after a hit: it goes a little too far and swings back, less each time."""
    import numpy as np
    extra = np.zeros_like(track)
    for frame, power, before, after in accents(poses):
        if any(a < frame+4 and frame < b for a, b in still):
            continue
        gone = track[frame]-track[max(before, frame-15)]
        room = min(n, after if after is not None else n)-frame
        if room < 5:
            continue
        x = np.arange(min(room, 24), dtype=float)
        fade = np.clip((room-x)/4., 0., 1.)
        wave = np.sin(x*2*np.pi/9.)*np.exp(-x/5.)*fade*fade*(3.-2.*fade)
        size = np.linalg.norm(gone)
        extra[frame:frame+len(x)] += wave[:, None]*gone*power*share*min(1., cap/max(size*share, 1e-9))
    return extra


def yields(n, poses, still=()):
    """0 to 1 while a hit pose is held: nobody freezes in it, the body gives way a little and is itself again on the way to the next pose."""
    import numpy as np
    t, out = np.arange(n, dtype=float), np.zeros(n)
    soft = lambda x: np.clip(x, 0., 1.)**2*(3.-2.*np.clip(x, 0., 1.))  # noqa: E731
    bare_pose = lambda p: {k: v for k, v in p.items() if k not in ("frame", "name", "accent", "ease", "role", "purpose", "hit", "flow")}  # noqa: E731
    for i, pose in enumerate(poses):
        power, a = pose.get("accent", 0.), pose["frame"]
        if not power or not i or i+1 >= len(poses) or bare_pose(poses[i+1]) != bare_pose(pose):
            continue
        b = poses[i+1]["frame"]
        if b-a < 4 or any(x < b and a < y for x, y in still):
            continue
        end = poses[i+2]["frame"] if i+2 < len(poses) else n-1
        out = np.maximum(out, power*min(1., (b-a)/8.)*soft((t-a-1)/max(b-a-1., 6.))*(1.-soft((t-b)/max(4., .6*(end-b)))))
    return out


def _stop(speed, frame, before, room):
    """Where the move into a frame comes to its end: the first frame of less than a third of its top speed."""
    a = max(min(before+1, frame), frame-12)
    peak = a+int(speed[a:frame+3].argmax())
    top = float(speed[peak])
    for k in range(peak, min(len(speed), frame+room+1)):
        if speed[k] < .3*top:
            return peak, top, k
    return peak, top, min(len(speed)-1, frame+room)


def landed(tracks, sk, args, size=1.):
    """How exactly every accent stops on its frame, read from the delivered motion, and the beat or word that it belongs to."""
    import numpy as np
    names, xyz, rows = list(sk.bone_order_names), tracks["posed_joints"], []
    parts = dict(pelvis="Hips", chest="Chest", head="HeadEnd", leftHand="LeftHand", rightHand="RightHand", leftFoot="LeftFoot", rightFoot="RightFoot")
    speed = {part: np.r_[0., np.linalg.norm(np.diff(xyz[:, names.index(name)], axis=0), axis=1)*FPS*size] for part, name in parts.items()}
    tempo, speech = args.get("tempo"), args.get("speech")
    known = {p["frame"]: p for p in args["poses"]}
    # A gesture is a move of the hands or the head, whatever the feet do meanwhile.
    seen = xyz-xyz[:, names.index("Hips")][:, None]
    gesture = {part: np.r_[0., np.linalg.norm(np.diff(seen[:, names.index(parts[part])], axis=0), axis=1)*FPS*size] for part in ("head", "leftHand", "rightHand")}
    for frame, power, before, after in accents(args["poses"]):
        room = min(10, (after or len(xyz))-frame-1)
        found = {part: _stop(track, frame, before, room) for part, track in (gesture if "auto" in known[frame] else speed).items()}
        part = max(found, key=lambda name: found[name][1])
        row = dict(frame=frame, strength=power, part=part, topMetresPerSecond=round(found[part][1], 2), stopsAfterFrames=found[part][2]-frame)
        if known[frame].get("name"):
            row["name"] = known[frame]["name"]
        if "auto" in known[frame]:
            row["gesture"] = True
        if tempo:
            beat, late = nearest_beat(tempo, frame)
            row.update(beat=round(beat, 2), framesBesideBeat=round(late, 1))
        if speech:
            start = speech.get("startSeconds", 0.)
            word = min(speech["words"], key=lambda w: abs(start+stressed_ms(w)/1000.-frame/FPS))
            row.update(word=word["text"], framesBesideWord=round(frame-(start+stressed_ms(word)/1000.)*FPS, 1))
        rows.append(row)
    return rows


def advise(rows):
    """What a person would hear and see: hits that come late, stand beside the beat or have no force."""
    notes, said = [], rows
    # How a gesture of the engine stops is nothing that the caller could change.
    rows = [row for row in rows if "gesture" not in row]
    late = [row for row in rows if row["stopsAfterFrames"] > LATE]
    if late:
        worst = max(late, key=lambda row: row["stopsAfterFrames"])
        notes.append(f"{len(late)} of {len(rows)} accents do not stop on their frame. At frame {worst['frame']} the {worst['part']} goes on for {worst['stopsAfterFrames']} frames. "
                     "Keep the pose with holdFrames 4 to 8, or let the next pose come later.")
    weak = [row["frame"] for row in rows if row["topMetresPerSecond"] < .5*row["strength"]]
    if weak:
        notes.append(f"The accent at frame {weak[0]} moves nothing faster than {next(r for r in rows if r['frame'] == weak[0])['topMetresPerSecond']:.1f} m/s, so nobody sees a hit. "
                     "Put a pose that goes the other way 6 to 10 frames before it.")
    for key, what in (("framesBesideBeat", "beat"), ("framesBesideWord", "word")):
        beside = [row for row in said if abs(row.get(key, 0.)) > (LATE-.5 if what == "beat" else 5.)]
        if beside:
            worst = max(beside, key=lambda row: abs(row[key]))
            notes.append(f"The accent at frame {worst['frame']} is {abs(worst[key]):.0f} frames {'after' if worst[key] > 0 else 'before'} the {what} {worst[what]}. "
                         f"Write {what} instead of frame in that pose.")
    return notes
