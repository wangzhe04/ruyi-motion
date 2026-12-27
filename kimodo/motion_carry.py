"""The face and the loose parts of a take go along when it is cut, joined, retimed, looped, edited or performed again.

A face is read at the frames of the source that the new take shows, and two faces fade into each other where their bodies do.
Loose parts are not read but hung on the new body again: a cape has to swing through a join as if there had never been one.
"""
import motion_chains
import motion_face
import motion_origin

FPS = 30


def beside(name, file):
    """The file of this name in the folder of a take, or None. Only the motions of jobs have any, a performer or one take of several its own."""
    origin = motion_origin.of(name)
    return origin.folder/file if origin and (origin.folder/file).is_file() else None


def has(name):
    return any(beside(name, kind+".json") for kind in ("face", "chains"))


def face_of(name, frames=None):
    """The channels of face.json beside a take, one value a frame, or None."""
    file = beside(name, "face.json")
    return motion_face.opened(file, frames) if file else None


def parts_of(name):
    """(rows as they were asked for, characterScale, groundMetres) of the loose parts beside a take, or None."""
    from plugin import read
    file = beside(name, "chains.json")
    if not file:
        return None
    made = read(file).get("made")
    if made is None:
        # A file of the first days does not say how it was made. The request of its job does.
        args = motion_origin.of(name).args
        made = dict(chains=args["chains"], characterScale=args.get("characterScale", 1.), groundMetres=args.get("groundMetres", 0.))
    motion_chains.validate(made["chains"])
    return made["chains"], float(made["characterScale"]), float(made["groundMetres"])


def shown(i, edits, seams, total, when=None):
    """The output frames that show clip i, the source frame in each, and how much of it is seen there while it fades in and out."""
    import numpy as np
    start = seams[i-1]["startFrame"] if i else 0
    stop = seams[i]["startFrame"]+seams[i]["frames"] if i < len(seams) else total
    t, clip = np.arange(start, stop), edits[i]
    length = clip["endFrame"]-clip["startFrame"]-1
    s = np.minimum((t-start)*clip["sourceFps"]*clip.get("speed", 1)/FPS, length*clip.get("repeat", 1))
    if clip.get("speed", 1) != 1:
        from compose import source_times
        s = source_times(length*clip.get("repeat", 1), clip["frames"], clip["sourceFps"], clip["speed"])[t-start]
    s = clip["startFrame"]+(s % length if "repeat" in clip else s)
    if when is not None and i == 0:
        s = np.asarray(when, float)[t]
    share = np.ones(len(t))
    for row, side in ((seams[i-1] if i else None, 1), (seams[i] if i < len(seams) else None, -1)):
        if row:
            x = np.linspace(0., 1., row["frames"])
            fade = (x*x*(3.-2.*x))[::side]
            span = slice(0, len(fade)) if side > 0 else slice(len(t)-len(fade), len(t))
            share[span] = np.minimum(share[span], fade)
    return t, s, share


def close(track, blend):
    """The same value at both ends of a loop. What is missing is spread over the fade of the body."""
    import numpy as np
    x = np.clip(1.-np.arange(len(track))/max(blend, 1), 0., 1.)
    x, off = x*x*(3.-2.*x), track[-1]-track[0]
    return np.clip(track+.5*off*x-.5*off*x[::-1], 0., 1.)


def faces(edits, seams, total, notes, when=None, blend=None):
    """The channels of the new take, or None when no clip has a face."""
    import numpy as np
    out = {}
    for i, clip in enumerate(edits):
        try:
            found = face_of(clip["source"])
        except (OSError, ValueError, LookupError, TypeError):
            notes.append(f"The face of clip {i+1} was left out, because face.json beside it is damaged or belongs to another motion.")
            continue
        if not found:
            continue
        t, s, share = shown(i, edits, seams, total, when)
        for name, track in found.items():
            out.setdefault(name, np.zeros(total))[t] += share*np.interp(s, np.arange(len(track)), track)
    if blend and out:
        out = {name: close(track, blend) for name, track in out.items()}
    return {name: np.clip(track, 0., 1.) for name, track in sorted(out.items())} or None


def parts(edits, notes):
    """The loose parts of all clips together, each name once: (rows, characterScale, groundMetres) or None."""
    rows, size, ground = [], None, 0.
    for i, clip in enumerate(edits):
        try:
            found = parts_of(clip["source"])
        except (OSError, ValueError, LookupError, TypeError):
            notes.append(f"The loose parts of clip {i+1} were left out, because chains.json beside it does not say how they were made. Give them again to motion_perform.")
            continue
        if not found:
            continue
        if size is not None and found[1] != size:
            notes.append(f"The loose parts of clip {i+1} were left out: characterScale {found[1]:g} differs from {size:g} of the first clip that has some.")
            continue
        _, size, ground = found
        for row in found[0]:
            same = next((old for old in rows if old["name"] == row["name"]), None)
            if same is None:
                rows.append(row)
            elif same != row:
                notes.append(f"{row['name']} is made differently in clip {i+1}. It stays as it was in the first clip that has it.")
    if len(rows) > motion_chains.SCHEMA["maxItems"]:
        notes.append(f"Only the first {motion_chains.SCHEMA['maxItems']} of {len(rows)} loose parts were kept.")
        rows = rows[:motion_chains.SCHEMA["maxItems"]]
    return (rows, size, ground) if rows else None


def along(job, edits, seams, values, sk, notes, *, when=None, blend=None, away=None, face=True, chains=True):
    """Write face.json and chains.json beside the new take. Returns what belongs into its report.

    away is the way in metres that a loop on the spot leaves out, first frame to last: hair and capes hang in the wind of the walk all the same.
    """
    import numpy as np
    from motion_keys_solve import replay
    from plugin import save
    found, total = {}, len(values["root_positions"])
    if not any(has(clip["source"]) for clip in edits):
        return found
    if sk.name != "somaskel77":
        notes.append("The face and the loose parts were left out, because the output is not the 77 joint body.")
        return found
    channels = faces(edits, seams, total, notes, when, blend) if face else None
    if channels:
        document, found["face"] = motion_face.document(channels, total)
        save(job / "face.json", document)
    made = parts(edits, notes) if chains else None
    if made:
        rows, size, ground = made
        tracks = replay(values, sk)
        walk = np.zeros((total, 3)) if away is None else np.linspace(0., 1., total)[:, None]*away
        document, found["chains"] = motion_chains.report(rows, dict(tracks, posed_joints=tracks["posed_joints"]+walk[:, None]), sk, size=size, ground=ground, away=walk)
        save(job / "chains.json", document)
    return found
