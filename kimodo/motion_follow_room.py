"""Several people of one film in one room. One person at a time is copied, and everybody after the first gets the camera of the first with cameraPath.

What the others left behind is looked at here: whose body a reading lies on, who covers whom, and how large a person has to be to stand on the floor of the first
one where the feet are seen. The size in the picture alone does not tell somebody small from somebody far away. The feet do, as long as they are on that floor."""
import json
import math
import re
import warnings

import motion_rules

limit = motion_rules.film
JOINTS = (*range(11, 17), *range(23, 29))     # shoulders, elbows, wrists, hips, knees, ankles
FEET = (29, 30, 31, 32)                       # heels and toes, left and right in turn
BONES = ((11, 12), (23, 24), (11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (24, 26), (26, 28))
MOST = 16                                     # people in one room
TALL = 1.76                                   # metres from the sole to the top of the head of the engine's body


def camera_job(name):
    """Only lenses in a job can lead to earlier fits."""
    match = re.fullmatch(r"jobs/([a-f0-9]{32})/lens\.json", name) if isinstance(name, str) else None
    return match[1] if match else ""


def previous_requests(name, shots):
    """Recover the requests for shots saved without a lens source. Follow only explicitly retained shots."""
    from plugin import source
    found, missing, seen = {}, set(shots), set()
    while missing and isinstance(name, str) and re.fullmatch(r"jobs/[a-f0-9]{32}/solution\.npz", name) and name not in seen and len(seen) < MOST:
        seen.add(name)
        try:
            request = source(name[:-len("solution.npz")]+"request.json", {".json"})
            args = json.loads(request.read_text("utf8"))["args"]
            fitted = missing.intersection(args.get("shots", missing))
            found.update(dict.fromkeys(fitted, args))
            missing -= fitted
            name = args.get("previous")
        except (OSError, ValueError, LookupError, TypeError, AttributeError, RecursionError):
            break
    return found


class Other:
    """Somebody who was copied from this film before, in the job of this number. camera: the cameraPath of that job, or None if the camera was found with the person. whole: the
    size that somebody gave, said: camera rows by shot, fixed: the settings actually used in each interval. place: the pelvis in the room at every frame, path: the camera of every frame; NaN where the job left the frame out. drawn: moments and places of
    the copy in the pictures. digest: of the readings that the copy was made from, readings: these, or None if they are gone. same: the job of an earlier copy of the same person
    from other readings, given: frames for which somebody said where joints are, doubtful: intervals whose own report does not trust the place."""

    def __init__(self, job, asked, place, path, drawn, digest, doubtful=()):
        self.job, self.camera, self.whole = job, asked.get("cameraPath"), asked.get("proportions", {}).get("whole")
        self.said = {row.get("shot"): row for row in asked.get("cameras", ())}
        self.fixed = []
        self.settings = []
        self.place, self.path, self.drawn, self.digest, self.readings = place, path, drawn, digest, None
        self.same, self.given = asked.get("samePersonAs"), [note["frame"] for note in asked.get("notes", ()) if note.get("kind") == "points"]
        self.doubtful = doubtful
        self.observed = None
        self.start = None
        self.warnings = []

    def settings_at(self, frame):
        """Camera source, scale and earlier identity of the shot that contains this frame."""
        return next((settings for a, b, settings in self.settings if a <= frame < b), (self.camera, self.whole, self.same))

    def pictures(self, start, end, at):
        """Nearest picture within the shot, for both identity and distance."""
        import numpy as np
        frames = self.drawn[0]
        mine = np.flatnonzero((frames >= start-1e-6) & (frames < end-1e-6))
        if not len(mine):
            return None
        return mine[nearest(frames[mine]-start, at)]


def without(readings, taken):
    """Omit discarded passes. Only the first pass supplied the outline."""
    import numpy as np
    if not taken.any():
        return readings
    points = readings["points"].copy()
    points[taken] = np.nan
    gone = taken.any(0) & ~np.isfinite(_middle(points)).all(-1).any(0)
    kept = dict(readings, points=points)
    for key, empty, wrong in (("hands", np.nan, gone), ("outline", False, gone | taken[0])):
        if readings[key] is not None:
            kept[key] = readings[key].copy()
            kept[key][wrong] = empty
    return kept


def _other(name, count):
    """The person of jobs/<id>/lens.json, or None if too little of the job is left."""
    import numpy as np
    import motion_film
    from motion_follow import _opened, about, load, path_file
    from motion_follow_solve import PictureNotes
    from motion_hyperlink import sha256
    from plugin import source
    folder, job = name[:-len("lens.json")], name.split("/")[-2]
    try:
        asked = json.loads(source(folder+"request.json", {".json"}).read_text("utf8"))["args"]
        drawn = _opened(source(folder+"drawn.npz", {".npz"}), str)
        frames, values, parts = path_file(name)
        root = np.asarray(_opened(source(folder+"motion.npz", {".npz"}, 128), str)["root_positions"], float)
        place, path = np.full((count, 3), np.nan), np.full((count, 8), np.nan)
        for start, end, first in parts or [(int(frames[0]), int(frames[-1])+1, 0)]:
            if start < count:
                end = min(end, count)
                place[start:end], path[start:end] = root[first:first+end-start], values[first:first+end-start]
        report = json.loads(source(folder+"follow.json", {".json"}).read_text("utf8")) if parts else dict(shots=[])
        found = Other(job, asked, place, path, (np.asarray(drawn["frames"], float), np.asarray(drawn["marks"], float)), str(drawn["readings"]), [])
        films = report.get("film", {}).get("shots", ())
        earlier = {}
        if "cameraJob" not in drawn and "shots" in asked and "previous" in asked:
            earlier = previous_requests(asked["previous"], [row["shot"] for row in films if row["shot"] not in asked["shots"]])
        for i, row in enumerate(report["shots"]):
            film = films[i] if i < len(films) else {}
            a, b = row["startFrame"], row["endFrame"]
            number = film.get("shot", row.get("shot", i))
            fixed = found.said.get(number, found.said.get(None, {}))
            if "fixed" in drawn:
                fixed = {key for key, given in zip(("focalPixels", "pitch"), drawn["fixed"][i]) if given}
            found.fixed.append((a, b, fixed))
            original = earlier.get(number, asked)
            camera, whole, same = original.get("cameraPath"), original.get("proportions", {}).get("whole"), original.get("samePersonAs")
            if "cameraDegrees" in film and not film.get("cameraPath"):
                camera = None
            elif "cameraJob" in drawn:
                parent = str(drawn["cameraJob"][i])
                camera = f"jobs/{parent}/lens.json" if parent else ""
            elif film.get("cameraPath") and camera is None:
                camera = ""
            if "samePersonAs" in drawn:
                same = str(drawn["samePersonAs"][i]) or None
            if "whole" in drawn:
                scale = float(drawn["whole"][i])
                whole = scale if .4 <= scale <= 1.5 else None
            found.settings.append((a, b, (camera, whole, same)))
            if not film.get("room", {}).get("trusted", True):
                found.doubtful.append((a, b))
            if camera is None:
                degrees = film.get("cameraDegrees")
                threshold = limit("camera.moves" if b-a >= 30*limit("camera.short") else "camera.movesInShort")
                moved = drawn["cameraWarning"][i] if "cameraWarning" in drawn else (degrees or 0.) > threshold
                if moved or film.get("backgroundLost"):
                    found.warnings.append((a, b, number, "lost the background" if degrees is None else "treated a moving camera as still"))
        found.observed = drawn.get("observed")
        if found.observed is not None and (found.observed.shape != found.drawn[0].shape or found.observed.dtype != bool):
            return None
        if "start" in drawn:
            found.start = float(drawn["start"])
    except (OSError, ValueError, LookupError, TypeError, AttributeError):
        return None
    try:
        file = source(folder+motion_film.NAME if motion_film.is_film(asked["source"]) else asked["source"], {".npz"}, 128)
        if sha256(file) == found.digest:
            read = load(file)
            frames = found.drawn[0]
            pick = nearest(read["frames"], frames)
            if "discarded" in drawn:
                mask = np.zeros(read["points"].shape[:2], bool)
                mask[:, pick] = drawn["discarded"].T
                read = without(read, mask)
            if found.observed is None:
                found.observed = np.isfinite(_middle(read["points"][:, pick])).all(-1).any(0)
                for a, b, _ in found.fixed:
                    mine = np.flatnonzero((frames >= a-1e-6) & (frames < b-1e-6))
                    if len(mine):
                        noted = [frame for frame in found.given if a <= frame < b]
                        found.observed[mine[nearest(frames[mine], np.asarray(noted))]] = True
            # Apply the original notes before a later reading can split this shot at another cut.
            saved = json.loads(str(drawn["floorNotes"])) if "floorNotes" in drawn else None
            for i, (a, b, _) in enumerate(found.fixed):
                original = earlier.get(films[i]["shot"], asked) if earlier else asked
                notes = saved[i] if saved is not None else about(original.get("notes", ()), a, b)
                if notes:
                    mine = pick[(frames >= a-1e-6) & (frames < b-1e-6)]
                    if len(mine):
                        corrections = PictureNotes(a, b, read["frames"][mine]-a, notes)
                        read["points"][:, mine], _ = floor_points(read["points"][:, mine], corrections)
            found.readings = read
            if found.start is None:
                found.start = read.get("start")
    except (OSError, ValueError, LookupError, TypeError, AttributeError, RecursionError):
        pass                                                 # Then nobody can say whose body it is and how large it is against this one. Where it stands is known all the same.
    return found


def everybody(name, count, frame=0, cache=None):
    """The people of the jobs that this camera path went through, whoever came last first: the one of the job that it belongs to, the one that this one had it from, and so on."""
    found, seen = [], set()
    if cache is None:
        cache = {}
    while isinstance(name, str) and name.startswith("jobs/") and name.endswith("/lens.json") and name not in seen and len(seen) < MOST:
        seen.add(name)
        if name not in cache:
            cache[name] = _other(name, count)
        one = cache[name]
        if one is None:
            break
        found.append(one)
        name = one.settings_at(frame)[0]
    return found


def others(chain, digest, same, frame=0):
    """Those of the chain who are somebody else. An earlier round of a person is not, whether it was made from the same readings or a request says so, and the last one of each counts."""
    groups = {}
    for one in chain:
        names = {one.digest, one.job, one.settings_at(frame)[2]} - {None}
        group = names.union(*(groups.get(name, ()) for name in names))
        for name in group:
            groups[name] = group
    found, known = [], {digest, same}
    for one in chain:
        if groups[one.job].isdisjoint(known):
            found.append(one)
            known.add(one.job)
    return found


def alike(a, b):
    """Whether two paths of a shot are one camera, so that both people stand in one room."""
    import numpy as np
    return a is not None and b is not None and a.shape == b.shape and np.allclose(a, b, atol=1e-6)


def nearest(moments, at):
    """Which of these rising moments is next to each of the others."""
    import numpy as np
    if len(moments) < 2:
        return np.zeros(len(at), int)
    k = np.searchsorted(moments, at).clip(1, len(moments)-1)
    return k-(at-moments[k-1] <= moments[k]-at)


# ---- how large, how far and how high ----------------------------------------------------------------------------------

def _body():
    """Lengths of the bones and of the trunk of the engine's body, and how high the hips, then heels and toes are when it stands."""
    import numpy as np
    import torch
    import motion_follow_solve as solver
    with torch.no_grad():
        world, xyz = solver.pose(torch.zeros(1, 3), torch.zeros(1, 3), solver.USUAL[None])
        marks, ground = solver.SPOTS(world, xyz).numpy()[0], float(solver.sole(world, xyz)[..., 1].min())
    return _long(marks[None])[0], marks[23, 1]-ground, marks[list(FEET), 1]-ground


def _lines(points):
    import numpy as np
    a, b = np.array(BONES).T
    return np.concatenate([points[:, a]-points[:, b], points[:, [11, 12]].mean(1, keepdims=True)-points[:, [23, 24]].mean(1, keepdims=True)], 1)


def _long(points):
    import numpy as np
    return np.linalg.norm(_lines(points), axis=-1)


def floor_points(points, notes, hidden=None):
    """Use the same picture corrections as the fit, leaving the reader's passes intact."""
    import numpy as np
    if notes and (notes.noted("points") or notes.noted("ignore")):
        points = points.copy()
        placed, ignored = notes.correct(points)
        points[:, ignored] = np.nan
        if hidden is not None:
            hidden = hidden & ~placed
    return points, hidden


class Measured:
    """What the pictures of one shot say about distance and size. near: metres along the axis of the camera at which a body of the engine's size would look as large as
    the person. foot: the same for heels and toes, rising: how far a metre along the axis goes up there. larger: how many times as large the person has to be to
    stand on the floor with the feet where they are seen, NaN in a picture without a foot that rests. ankles: metres along the axis from the hips to them, by the reader's own metres. All of it per
    picture."""

    def __init__(self, points, at, size, path, hidden=None, notes=None):
        """points: passes x pictures x 33 x 7, in the pixels of size. path: the camera of every frame, as Rooms takes it. hidden: pictures x 33, or None."""
        import numpy as np
        from motion_follow_solve import RAD, Rooms, untilted
        points, hidden = floor_points(points, notes, hidden)
        rooms, feet = Rooms(path, at, size), list(FEET)
        (long, self.leg, stands), (f, a, b, self.high, _) = _body(), rooms.values.T
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            seen, sure = np.nanmedian(points[..., :2], 0), np.nanmedian(points[..., 3], 0)
            read = np.nanmedian(untilted(points, rooms.values[:, 2:3], rooms.middle)[..., 4:7], 0)
            self.unseen = ~(sure >= limit("legs.unsure")) | ((seen < 0) | (seen > np.asarray(size, float))).any(-1) | (False if hidden is None else hidden)
            a, b = a[:, None]*RAD, b[:, None]*RAD
            u, v = ((seen[..., k]-rooms.middle[k])/f[:, None] for k in (0, 1))
            u, v = u*np.cos(b)+v*np.sin(b), v*np.cos(b)-u*np.sin(b)
            # Every bone as long as the engine has it, and as much across the view as the reader has it.
            lines, shown = _lines(read), _long(np.stack([u, v], -1))
            real = np.linalg.norm(lines, axis=-1)
            across = long*np.linalg.norm(lines[..., :2], axis=-1)/real
            self.near = np.nansum(across**2, 1)/np.nansum(shown*across, 1)
            # One who bends towards the camera looks small. How much of the body is across the view says how good the size is.
            self.across = np.sqrt(np.nansum(across**2, 1)/(long**2).sum())
            grown = np.nansum(long*real, 1)/np.nansum(real**2, 1)
            middle = np.nanmean(read[:, JOINTS], 1)
            self.foot = self.near[:, None]+(read[:, feet, 2]-middle[:, None, 2])*grown[:, None]
            self.rising, self.stands = np.sin(a)-v[:, feet]*np.cos(a), stands
            hips = [23, 24]
            self.hips = (self.near[:, None]+(read[:, hips, 2]-middle[:, None, 2])*grown[:, None])*(np.sin(a)-v[:, hips]*np.cos(a))
            self.hips[self.unseen[:, hips]] = np.nan
            self.hips = np.nanmean(self.hips, 1)
            self.ankles = np.where(self.unseen[:, [23, 24, 27, 28]].any(1), np.nan, (read[:, [27, 28], 2]-read[:, hips, 2]).mean(1)*grown)
            floor = (stands-self.high[:, None])/np.where(self.rising < -1e-3, self.rising, np.nan)
            low = (read[:, feet, 2]*np.sin(a)-read[:, feet, 1]*np.cos(a))*grown[:, None]-stands
            low = low < np.nanmin(low, 1, keepdims=True)+.04
            self.larger = np.nanmedian(np.where(low & ~self.unseen[:, feet], floor/self.foot, np.nan), 1)

    def pelvis(self, size):
        """Metres that the hips are above the floor in every picture, if the person is so many times as large as the engine's body."""
        return self.high+size*self.hips

    def height(self, size):
        """The same for the lowest foot. Where no foot is seen, the hips may say that it has to be far above the floor all the same: no leg is longer than when it stands. Else NaN."""
        import numpy as np
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            up = np.nanmin(np.where(self.unseen[:, list(FEET)], np.nan, self.high[:, None]+size*(self.foot*self.rising-self.stands)), 1)
            least = self.pelvis(size)-size*self.leg
            return np.where(np.isnan(up) & (least > 2.5*limit("room.off")), least, up)


def usual(measured):
    """The size that enough pictures of a shot agree on, or None. Whoever is lifted looks larger against the floor and never smaller, so the smallest size counts that a fifth
    of the pictures and at least three have. Pictures of one who bends towards the camera count only if there are no others."""
    import numpy as np
    larger, least = measured.larger, max(3, .2*len(measured.larger))
    for good in (larger[np.isfinite(larger) & (measured.across >= limit("room.across"))], larger[np.isfinite(larger)]):
        if len(good) >= least:
            first = np.sort(good)[int(.2*(len(good)-1))]
            mine = good[abs(good/first-1) < .06]
            if len(mine) >= least:
                return float(np.median(mine))
    return None


# ---- the room ---------------------------------------------------------------------------------------------------------

def _runs(mask, at, gap=2.):
    """Pictures in a row with small holes closed, as (first, last) in the list of pictures."""
    from motion_follow import _stretches
    return [(row[0], row[-1]) for row in _stretches(mask, at, gap)]


def _middle(points):
    """The middle of shoulders and hips."""
    return points[..., [11, 12, 23, 24], :2].mean(-2)


class Room:
    """This person among the others. paths: the camera of every shot that has one. whole: how large this person is against the first one, if somebody said it. same: the job
    of an earlier copy of this person from other readings. readings are those of the person without the pictures that lie on somebody else, and less sure of what somebody covers."""

    def __init__(self, name, readings, digest, paths, whole=None, same=None, notes=()):
        import numpy as np
        from motion_follow import same_start
        self.notes, self.paths, self.whole = notes, paths, whole
        self.readings, self.seen, self.size, self.by, self.ends = dict(readings), {}, {}, {}, {}
        self.solved, self.reference = {}, {}
        self.first, self.nearby, self.lost = {}, {}, {}
        cache = {}
        for k in paths:
            start = readings["shots"][k][0]
            chain = everybody(name, readings["count"], start, cache)
            self.nearby[k] = others(chain, digest, same, start)
            self.first[k] = chain[-1] if chain else None
            # Only the first job with an external path gives a scale against the engine.
            camera, scale, _ = chain[-1].settings_at(start) if chain else ("", None, None)
            self.solved[k], self.lost[k] = camera is None, str(camera).startswith("jobs/")
            self.reference[k] = 1. if self.solved[k] or self.lost[k] else scale or 1.
        jobs = [one.job for one in cache.values() if one]
        for one in cache.values():
            if one:
                same_start(readings, one.start)
        if same and same not in jobs:
            raise ValueError(f"samePersonAs names the job {same}, and cameraPath did not go through it. "+(f"Copied in this room are {', '.join(jobs)}. Name the one of them that "
                             "shows the same person as these readings, or leave it out" if jobs else "Leave it out: nobody else is known in this room"))
        self.people = list(dict.fromkeys(one for group in self.nearby.values() for one in group))
        if self.people:
            taken = np.zeros(readings["points"].shape[:2], bool)
            for k, group in self.nearby.items():
                if not group:
                    continue
                self.seen[k] = self._look(k)
                taken[:, self.seen[k].mine] = self.seen[k].taken
            self.readings = without(self.readings, taken)
        self._sizes()
        # Who covers whom depends on who is nearer, and that on the size.
        if any([self._cover(k, found) for k, found in self.seen.items()]):
            self._sizes()

    # -- the pictures

    def _their(self, other, k, at):
        """The other person in these pictures: whether anybody was read, the places that were read, those of the copy, the outline, how far these readings are aside of the others,
        and how large the picture of the others is. Pixels as these readings count them. None if it is not known where in the film one of the two was read."""
        import numpy as np
        theirs, mine = other.readings, self.readings
        whole = theirs and theirs["size"] == mine["size"] and all(row["corner"] is None or row["picture"] == row["size"] for row in (theirs, mine))
        if not theirs or not (whole or theirs["picture"] and mine["picture"]):
            return None
        shift = np.zeros(2) if whole else np.subtract(theirs["corner"], mine["corner"])
        start, end = mine["shots"][k]
        drawn = other.pictures(start, end, at)
        if drawn is None:
            return None
        frames, marks = other.drawn
        pick = nearest(theirs["frames"], frames[drawn])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            seen = np.nanmedian(theirs["points"][:, pick, :, :2], 0)+shift
        there = other.observed[drawn] & (abs(frames[drawn]-theirs["frames"][pick]) < .001)
        seen[~there] = np.nan
        copied = marks[drawn]+shift
        outline = None if theirs["outline"] is None else theirs["outline"][pick] & there[:, None, None]
        return there, seen, copied, outline, shift, theirs["size"]

    def _look(self, k):
        """One shot: whose body every picture shows, and where two people pass each other."""
        from types import SimpleNamespace
        from motion_follow import about
        from motion_follow_solve import PictureNotes
        import numpy as np
        read, (start, end) = self.readings, self.readings["shots"][k]
        mine = np.flatnonzero((read["frames"] >= start-1e-6) & (read["frames"] < end-1e-6))
        at, points = read["frames"][mine]-start, read["points"][:, mine].copy()
        found = SimpleNamespace(mine=mine, at=at, start=start, end=end, changed=False, there=np.isfinite(_middle(points)).all(-1).any(0), half=np.zeros(len(mine), bool), blind=np.zeros(len(mine), bool), same={}, astray={}, passes={}, covers={}, theirs={}, read={})
        taken = np.zeros(points.shape[:2], bool)
        for other in self.nearby[k]:
            their = self._their(other, k, at)
            if their is None:
                continue
            found.read[other.job], seen, copied, *found.theirs[other.job] = their
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore", RuntimeWarning)
                trunk = np.nanmedian(np.linalg.norm(seen[:, [11, 12]].mean(1)-seen[:, [23, 24]].mean(1), axis=-1))
                off = lambda a, b: np.nanmedian(np.linalg.norm((a-b)[..., JOINTS, :], axis=-1), -1)/trunk  # noqa: B023, E731
                # Where the other copy does not follow its own reading, that reading is the one that went astray.
                same = (off(points[..., :2], seen) < limit("room.same")) & (off(seen, copied) < 2*limit("room.same"))
            theirs = self._whose(same, points[..., :2], seen, trunk, at)
            if theirs.any():
                found.astray[other.job], same = theirs, same & ~theirs
            if same.any():
                found.same[other.job], taken = same, taken | same
            found.passes[other.job] = self._passing(np.where(same[..., None, None], np.nan, points[..., :2]), seen, trunk, at)
        found.taken = taken
        found.gone = taken.any(0) & (taken | ~np.isfinite(_middle(points)).all(-1)).all(0)
        points[taken] = np.nan
        found.notes = PictureNotes(start, end, at, about(self.notes, start, end))
        found.sizes = Measured(points, at, read["size"], self.paths[k], notes=found.notes)
        return found

    def _cover(self, k, found):
        """Which joints lie on the outline of somebody who is nearer, whatever the reader says of them. True if there are any."""
        import numpy as np
        read, path, near, hidden = self.readings, self.paths[k], found.sizes.near*self.size[k], np.zeros((len(found.at), 33), bool)
        points, now = read["points"][:, found.mine], np.clip(np.round(found.at).astype(int), 0, found.end-found.start-1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            seen = np.nanmedian(points[..., :2], 0)
        for other in self.nearby[k]:
            outline, shift, size = found.theirs.get(other.job, (None, None, None))
            if outline is None:
                continue
            cells = np.array([outline.shape[2], outline.shape[1]])
            spot = np.floor(np.nan_to_num((seen-shift)/size, nan=-1)*cells).astype(int)
            inside, spot = ((spot >= 0) & (spot < cells)).all(-1), spot.clip(0, cells-1)
            with np.errstate(invalid="ignore"):
                eye, look = (other.path[found.start:found.end][now, a:a+3] for a in (0, 3))
                before = ((other.place[found.start:found.end][now]-eye)*(look-eye)).sum(1)/np.linalg.norm(look-eye, axis=1) < .93*near
            over = inside & outline[np.arange(len(now))[:, None], spot[..., 1], spot[..., 0]] & before[:, None]
            if over[:, JOINTS+FEET].any():
                found.covers[other.job], hidden = over, hidden | over
        if hidden.any():
            points[..., 3] = np.where(hidden, np.minimum(points[..., 3], .1), points[..., 3])
            read["points"] = read["points"].copy()
            read["points"][:, found.mine] = points
            found.sizes = Measured(points, found.at, read["size"], path, hidden, found.notes)
        with np.errstate(invalid="ignore"):
            within = ((seen >= 0) & (seen <= np.asarray(read["size"], float))).all(-1)
        hidden_there = found.sizes.unseen & within
        found.half = found.there & ~found.gone & (hidden_there[:, JOINTS].mean(1) >= .5)
        # Behind a desk only hips and legs are gone. Shoulders and arms still say where the person is, though not how far away.
        found.blind = found.half & (hidden_there[:, 11:17].mean(1) >= .5)
        return hidden.any()

    @staticmethod
    def _whose(same, points, seen, trunk, at):
        """Pictures in which both readings lie on one body, and it is this one: the other reading is the one that leaves its way when it comes there or goes again. If that
        cannot be told, the first copy is right."""
        import numpy as np
        mine, both = np.zeros(len(at), bool), same.any(0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ours, others = np.nanmedian(_middle(points), 0)/trunk, _middle(seen)/trunk
        for first, last in _runs(both, at, 4.):
            off = np.zeros(2)
            for beside, inside in ((range(max(0, first-8), first), range(first, min(last+1, first+8))), (range(last+1, min(len(at), last+9)), range(max(first, last-7), last+1))):
                for k, way in enumerate((ours, others)):
                    a, b = (np.array([i for i in side if np.isfinite(way[i]).all()], int) for side in (beside, inside))
                    if len(a) > 2 and len(b):
                        # Where the way would have led, against where it is.
                        led = np.stack([np.polyval(np.polyfit(at[a], way[a, c], 1), at[b]) for c in (0, 1)], 1)
                        off[k] += np.linalg.norm(led-way[b], axis=1).mean()
            if off[1] > 2*off[0]+.15:
                mine[first:last+1] = both[first:last+1]
        return mine

    @staticmethod
    def _passing(points, seen, trunk, at):
        """Where two people lie over each other in the picture, and whether each seems to go on where the other one was going: (first, last, changed over)."""
        import numpy as np
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            a, b = np.nanmedian(_middle(points), 0)/trunk, _middle(seen)/trunk
        with np.errstate(invalid="ignore"):
            near, rows = np.linalg.norm(a-b, axis=1) < limit("room.passes"), []
        for first, last in _runs(near, at, 4.):
            before, after = (np.array([i for i in side if np.isfinite(a[i]).all() and np.isfinite(b[i]).all()], int) for side in (
                range(max(0, first-8), first), range(last+1, min(len(at), last+9))))
            changed = False
            if len(before) > 2 and len(after) > 2:
                t = at[after].mean()
                goes = [np.array([np.polyval(np.polyfit(at[before], v[before, c], 1), t) for c in (0, 1)]) for v in (a, b)]
                kept, turned = (sum(np.linalg.norm(goes[i]-v[after].mean(0)) for i, v in enumerate(way)) for way in ((a, b), (b, a)))
                changed = bool(kept > 2*turned+.4)
            rows.append((first, last, changed))
        return rows

    def refuse(self, number):
        """A shot that shows somebody else, or hardly anything of this person. Who is placed by what a reader made up stands in a wrong place and looks like the rest."""
        found = self.seen.get(number)
        if found is None:
            return
        m, there = len(found.at), int(found.there.sum())
        least = min(m, max(3, math.ceil(m/3)))
        left, name = int((found.there & ~found.gone & ~found.blind).sum()), f"Shot {number} (frames {found.start} to {found.end-1})"
        if there < least or left >= least:
            return
        if found.gone.sum() > found.blind.sum():
            job = max(found.same, key=lambda job: found.same[job].sum())
            raise ValueError(f"{name}: these readings lie on the person of jobs/{job} in {int(found.gone.sum())} of the {m} pictures, so this would be the same person once more. Read the film again with "
                             "read.crop around the other one, with the same start, seconds and cuts. If this is meant to be the same person, read anew, say so with "
                             f"samePersonAs=\"{job}\". If the right person was read here, the copy in that job lies on the wrong one. Or leave the shot out with shots")
        raise ValueError(f"{name}: half of this person or more is covered{self._by(found)} in {int(found.blind.sum())} of the {m} pictures. What is covered the reader only guesses, and with it the "
                         "person would stand in a wrong place. Leave the shot out with shots, or read a part of the film in which the person is free")

    @staticmethod
    def _by(found):
        return f" by the one of jobs/{max(found.covers, key=lambda job: found.covers[job].sum())}" if found.covers else ""

    # -- how large

    def _first(self, k):
        """How large the person whose camera it is comes out against the floor, by the readings. None: those feet do not say where the floor is."""
        import numpy as np
        first, read, (start, end) = self.first[k], self.first[k].readings, self.readings["shots"][k]
        if read is None or self.lost[k] or not alike(first.path[start:end], self.paths[k][:, :8]):
            return None
        mine = np.flatnonzero((read["frames"] >= start-1e-6) & (read["frames"] < end-1e-6))
        if len(mine) < 3:
            return None
        size = usual(Measured(read["points"][:, mine], read["frames"][mine]-start, read["size"], first.path[start:end]))
        return size if size and abs(size-1) < (.15 if self.solved[k] else .4) else None

    def _sizes(self):
        """One person has one size. Where the feet are on the floor it can be found; where they never are, it is that of the other shots."""
        own, self.feet = {}, {}
        for k, found in self.seen.items():
            # The camera of the first person was found around a body of the engine's size. What is not 1 there is the habit of the reader, and all the others have it too. A camera
            # that somebody gave has a floor of its own.
            # feet: what they say, whether it is believed or not.
            found.first, size = self._first(k), usual(found.sizes)
            found.floor = found.first is not None if self.solved[k] else not self.lost[k]
            if size and found.floor:
                self.feet[k] = size = size/(found.first if self.solved[k] else 1.)
                if .5 <= size/self.reference[k] <= limit("room.larger"):
                    own[k] = size/self.reference[k]
        sure = [size for size in own.values() if size <= 1.08*min(own.values())]
        for k in self.paths:
            if self.whole:
                self.size[k], self.by[k] = self.whole*self.reference[k], "given"
            elif k in own and own[k] in sure:
                self.size[k], self.by[k] = self.feet[k], "floor"
            else:
                self.size[k], self.by[k] = (sum(sure)/len(sure) if sure else 1.)*self.reference[k], "size"
            found = self.seen.get(k)
            if found:
                self._lift(found, self.size[k])

    def _lift(self, found, size):
        """Stretches in which the feet are above the floor and no jump explains it, as it lasts too long or the hips are too high for one that short: somebody carries this person, or
        there is a step, a table, a stage."""
        import numpy as np
        high, hips = found.sizes.height(size), found.sizes.pelvis(size)

        def jumps(a, b):
            t, up = (found.at[b]-found.at[a])/30, hips[a:b+1][np.isfinite(hips[a:b+1])]
            # Half of the time a jump is above three quarters of its height, and that follows from how long it lasts.
            return t < limit("room.jump") and (not len(up) or np.median(up)-size*found.sizes.leg < 2*limit("room.off")+.75*9.81*t**2/8)
        with np.errstate(invalid="ignore"):
            found.off = [(a, b) for a, b in _runs(high > limit("room.off"), found.at, 4.) if not jumps(a, b)]
            # A shot that is shorter than a jump, and the person is up all the time.
            if not found.off and np.isfinite(high).any() and (high[np.isfinite(high)] > limit("room.off")).all() and found.at[-1]-found.at[0] < 30*limit("room.jump"):
                found.off = [(0, len(found.at)-1)]
        found.high, found.lifted = high, np.full(len(high), np.nan)
        for a, b in found.off:
            up = hips[a:b+1]
            if np.isfinite(up).any():
                found.lifted[a:b+1] = np.interp(np.arange(b-a+1), np.flatnonzero(np.isfinite(up)), up[np.isfinite(up)])

    def signature(self, k):
        """Which people and observations went into this fit. A new job with identical material is still the same room."""
        import hashlib
        import numpy as np
        key = hashlib.sha256(np.asarray([self.size[k]], "<f8").tobytes())
        if not self.nearby[k]:
            return key.hexdigest()
        found = self.seen[k]
        for other in self.nearby[k]:
            key.update(other.digest.encode())
            key.update(other.place[found.start:found.end].tobytes())
            frames, marks = other.drawn
            pick = (frames >= found.start) & (frames < found.end)
            key.update(marks[pick].tobytes())
            if other.job in found.read:
                key.update(found.read[other.job].tobytes())
            if other.job in found.covers:
                key.update(found.covers[other.job].tobytes())
        key.update(found.taken.tobytes())
        return key.hexdigest()

    def goes_on(self, k, answer):
        """Whether an earlier answer stands in the same room as the next one: a little more or less in size is no reason to begin anew, but then it stays as it was."""
        size = answer.facts.get("size", 1.)
        if k not in self.size or abs(size-self.size[k]) > (0. if self.by[k] == "given" else .02) or (self.by[k] == "given") != (answer.facts.get("placedBy") == "given"):
            return k not in self.size
        self.size[k] = size
        return True

    def prepare(self, k, shot, answer=None):
        """The shot in the room as it is for a person of the engine's size: everything of the one so many times larger is so many times nearer and lower. answer: that of an earlier
        round, if it is taken over as it is."""
        size = self.size.get(k, 1.) if answer is None else answer.facts.get("size", 1.)
        if shot.path is not None:
            shot.path = smaller(shot.path, size)
        if k in self.seen:
            found = self.seen[k]
            if found.changed:
                return
            shot.others = found.gone
            # Pictures that say where this person is, by the reader or by somebody who looked.
            found.known = shot.observed
            if found.off:
                shot.lifted = found.lifted/size

    # -- where

    def settle(self, k, shot, answer):
        """Puts the answer into the room as it is. The take has the engine's body, so it is moved as a whole, on the floor alone: a larger person makes larger steps, and stretched
        ones would slide. The feet come to stand where they are seen on the floor, or where the size says it."""
        import numpy as np
        size, by, off, beside = self.size.get(k, 1.), self.by.get(k, "size"), None, {}
        if by == "floor" or by == "given" and abs(self.feet.get(k, 9.)/size-1) < .06:
            off = seen_beside(shot, answer, self.seen[k].sizes.unseen)
            if off and np.linalg.norm(off[1]) > .25:
                by, off, beside = "size" if by == "floor" else by, None, dict(beside=round(size*float(np.linalg.norm(off[1])), 2))
        if size == 1 and off is None:
            if k in self.seen or by == "given":
                answer.facts.update(size=1., placedBy=by, **beside)
            return
        feet, more = (answer.p[:, [0, 2]].mean(0), 0.) if off is None else off
        answer.facts.update(**beside, size=size, placedBy=by, moved=[round(float(v), 4) for v in size*(feet+more)-feet])
        answer.camera[3:5] *= size

    # -- the report

    def add(self, k, answer, places, before, rows, facts):
        """What the report says about a shot, with what there is to say about this person among the others."""
        more, numbers = self.told(k, answer, places, before)
        return rows+more, dict(facts, room=numbers) if numbers else facts

    def told(self, k, answer, places, before=None):
        """What there is to say about a shot of this person among the others: rows for the report, and the numbers. places: the pelvis in the room at every frame, before: that at
        the last frame of the shot before, if the take has it."""
        import numpy as np
        from motion_follow import camera_offset
        from motion_follow_solve import runs
        found = self.seen.get(k)
        if found is None:
            return [], None
        said, size, by, path, start = Said(k, found), answer.facts.get("size", 1.), answer.facts.get("placedBy", "size"), self.paths[k], found.start
        # The camera was found around a body of the engine's size, so every metre of this room goes by that.
        first = self.first[k]
        tall = {"firstPersonMetres": TALL} if self.solved[k] or self.lost[k] else {}
        reference = self.reference[k]
        same_path = alike(answer.path, path)
        if not same_path or found.changed:
            if same_path:
                said.camera(5.2, f"Shot {k} kept its earlier fit. Its readings or scale may differ. Refit with shots=[{k}] before using distances.")
            else:
                said.camera(5.2, "This shot was taken over from previous and does not stand in the room of this cameraPath, but "+("in that of an earlier one" if answer.path is not None else
                            "where its own camera saw it")+f". So its place among the others says nothing, and no distance is told. Fit it again: name it in shots, shots=[{k}].")
            where, eye = (places, answer.path[:, :3]) if answer.path is not None else (answer.p, np.array([0., 0., float(answer.camera[4])]))
            return said.rows, dict(size=round(size/reference, 3), placedBy=by, awayMetres=round(float(np.linalg.norm((where-eye)[:, [0, 2]], axis=1).mean()), 2), offFloorFrames=[], trusted=False, **tall,
                                   people=[dict(job=other.job) for other in self.nearby[k]])
        # An answer of an engine that did not ask how large the person is.
        old = "placedBy" not in answer.facts
        sure = by != "size" and "beside" not in answer.facts if not old else self.by[k] == "floor" and abs(self.size[k]-1) < .03
        eye, known = path[:, :3], found.known[said.near]
        away = float(np.linalg.norm((places-eye)[known if known.any() else slice(None)][:, [0, 2]], axis=1).mean())
        far, people = {}, []
        if camera_offset(self.readings, path):
            sure = False
            said.camera(5.1, f"The camera is off centre. Refit jobs/{first.job} without crop and use its new lens.json.")
        for a, b, number, why in first.warnings:
            if a < found.end and start < b:
                sure = False
                said.camera(7.5, f"jobs/{first.job} {why} in shot {number}. Distances may be wrong. Check that shot. If the camera moved, redo it with a measured cameraPath, then use its new lens.json.")
        for other in self.nearby[k]:
            one = dict(job=other.job)
            sure &= self._apart(k, other, places, known, one, far, said)
            self._mixed(found, other.job, one, said)
            people.append(one)
        for a, b in runs(found.half):
            one, last, legs = said.frame(a), said.frame(b-1)+1, found.blind[a:b].mean() < .5
            span = str(one) if last == one+1 else f"{one} to {last-1}"
            said.add(dict(kind="unseen", pictures=b-a), one, last, 3.5+.05*(b-a), f"Half of this person or more is covered{self._by(found)} at the frames {span}. "
                     "What is covered the reader only guesses, so it counts little and the movement there is made up from the pictures around. Give places that you see with points notes."
                     + (" Shoulders and arms are free: if this person stands behind something, the note of this row keeps the legs still and upright. Not for somebody who sits." if legs else ""),
                     [dict(kind="ignore", startFrame=one, endFrame=last, limbs=["left-leg", "right-leg"], **{"as": "standing"})] if legs else ())
        larger = round(100*(size/reference-1))
        whom = "the first person" if self.solved[k] or self.lost[k] or reference != 1 else "the body of the engine"
        # Whoever says how large the person is has looked, and then the size in the picture tells the place.
        sure &= not found.off or by == "given"
        for (a, b), (one, last) in zip(found.off, said.spans(found.off)):
            beside = [(float(np.nanmean(row[one-start:last-start])), job) for job, row in far.items() if np.isfinite(row[one-start:last-start]).any()]
            said.add(dict(kind="camera"), one, last, 5.5 if by != "given" else 3., f"The feet of this person are about {float(np.nanmedian(found.high[a:b+1])):.1f} m above the floor of this room at the frames {one} to {last-1}, "
                     "and no jump explains that. So somebody carries this person, or the person stands or sits on something. "
                     + (f"The one of jobs/{min(beside)[1]} is {min(beside)[0]:.1f} m beside. " if beside and min(beside)[0] < 1. else "")
                     + (f"The feet of the take are as high as in the film, and its hips {abs(1-size)*found.sizes.leg:.1f} m {'higher' if size < 1 else 'lower'}, because the take has the engine's body. " if abs(1-size) > .05 else "")
                     + ("The feet say nothing about the distance there, the place comes from the size in the picture alone. " if by != "given" else "The place comes from the size that was given. ")
                     + "Somebody who is carried belongs to the one who carries: put the two together by hand, or take only the poses.")
        if not self.solved[k] and first.settings_at(start)[1] is None and found.first and abs(found.first-1) > limit("room.first"):
            sure, theirs = False, float(np.nanmean(np.linalg.norm((first.place-first.path[:, :3])[start:found.end][:, [0, 2]], axis=1)))
            said.camera(4.9, f"The feet of the first person, jobs/{first.job}, say {abs(100*found.first-100):.0f} % {'larger' if found.first > 1 else 'smaller'} than the body of the engine on the "
                        f"floor of the camera that was given, but that copy was placed by the size in the picture. So it stands about {abs(found.first-1)*theirs:.1f} m too near or too far. Copy the first person again with the same "
                        f"cameraPath and proportions={{\"whole\":{found.first:.2f}}}, and then this one with the lens.json of that job.")
        if by == "floor" and size/reference > limit("room.sure"):
            sure = False
            said.camera(5., f"This person stands where the feet are seen on the floor, {away:.1f} m from the camera, and has to be {larger} % larger than {whom} for that. One camera cannot tell a "
                        f"large person from one who stands higher, on a step or a stage: as large as that, this person would be {away*reference/size:.1f} m away, with the feet "
                        f"{100*float(np.nanmedian(found.sizes.height(reference))):.0f} cm above the floor. Look at the picture. If the person stands higher, send the request again with proportions={{\"whole\":1}}.")
        if old and not sure:
            said.camera(4.6, "This shot was taken over from an earlier answer that did not ask how large the person is"
                        + (f", and the feet say {abs(100*self.size[k]-100):.0f} % {'larger' if self.size[k] > 1 else 'smaller'} than {whom}" if self.by[k] == "floor" else "")
                        + f". So its distance is not to be trusted. Fit it again: name it in shots, shots=[{k}].")
        elif not old and ("beside" in answer.facts or by == "size" and not found.off):
            self._unsure(k, answer, away, whom, said)
        sure &= self._doubts(k, answer, away, people, said)
        if before is not None and self.ends.get(k-1) and known[0] and (jump := float(np.linalg.norm((places[0]-before)[[0, 2]]))) > limit("room.cut"):
            said.add(dict(kind="camera"), start, start+1, 2.6, f"At the cut before frame {start} this person comes to stand {jump:.1f} m beside the last place. Either time passed there, or the way that the first person faces after "
                     "the cut was read wrong, and the room is turned about that person. The distances in each shot hold all the same.")
        self.ends[k] = bool(known[-1])
        return said.rows, dict(size=round(size/reference, 3), placedBy=by, awayMetres=round(away, 2), offFloorFrames=said.spans(found.off), trusted=bool(sure), **tall, people=people)

    def _apart(self, k, other, places, known, one, far, said):
        """How far this person is from another one, into one and far, whose rows are NaN where one of the two was not seen: there the place is made up. Gives whether that can be trusted."""
        import numpy as np
        from motion_follow_solve import runs
        found, path, job = self.seen[k], self.paths[k], other.job
        start, end = found.start, found.end
        there = np.isfinite(other.place[start:end]).all(1)
        if not there.any():                                  # That job left the shot out.
            return True
        if not alike(other.path[start:end][there], path[there, :8]):
            said.camera(5.1, f"The person of jobs/{job} does not stand in the room of this cameraPath in this shot, because that job took the shot over from an earlier one. So no distance between the two "
                        f"is told. Fit it there again, with previous and shots=[{k}], and then this one with the lens.json of the new job.")
            return False
        # Sample each copy at its own picture times. A slower second reading may skip a gap in the first.
        if other.observed is None:
            said.camera(4.7, f"Missing readings for jobs/{job}. Restore them or refit that job before measuring distances.")
            return False
        pick = other.pictures(start, end, np.arange(end-start))
        read = other.observed[pick] & there if pick is not None else np.zeros_like(there)
        both = known & read
        if job in found.astray:                              # Then that copy says nothing about where its person was.
            both &= ~found.astray[job][said.near]
        way, enough, sure = places-other.place[start:end], both.sum() >= max(1, (end-start)/3), True
        far[job] = np.where(both, np.linalg.norm(way[:, [0, 2]], axis=1), np.nan)
        if enough:
            ahead = (path[:, 3:6]-path[:, :3])[:, [0, 2]]
            one["apartMetres"] = [round(float(v), 2) for v in (np.nanmin(far[job]), np.nanmean(far[job]), np.nanmax(far[job]))]
            depth = ((way[:, [0, 2]]*ahead).sum(1)/np.linalg.norm(ahead, axis=1))[both]
            one["fartherMetres"] = round(float(depth.mean()), 2)
            one["depth"] = round(float(np.abs(depth).mean()), 2)  # Opposite directions cancel in the description alone.
            inside = np.flatnonzero((far[job] < limit("room.inside")) & (abs(way[:, 1]) < .5))
            if len(inside):
                close = int(inside[far[job][inside].argmin()])
                sure = False
                said.add(dict(kind="camera", priority=True), start+close, start+close+1, 4.8, f"The pelvis of this person is {far[job][close]*100:.0f} cm beside that of jobs/{job} at frame {start+close}: the two bodies are in one another. "
                         "Either one of the two distances from the camera is wrong, or one person carries the other. Or both jobs show the same person, read anew: then say so with "
                         f"samePersonAs=\"{job}\".")
        if any(a < end and start < b and both[max(a-start, 0):b-start].any() for a, b in other.doubtful):
            sure = False
            said.camera(3.4, f"The report on the person of jobs/{job} does not trust the place of that person in this shot, so neither can the distance to that person be trusted. Its look says why: settle it there, and then "
                        "copy this one with the lens.json of the new job.")
        empty = [[start+a, start+b] for a, b in runs(~(known & read))]
        if empty:
            one["madeUpFrames"] = empty
        gaps = [(start+a, start+b) for a, b in runs(~read)]
        if not enough or any(b-a > 2 for a, b in gaps):
            said.add(dict(kind="unseen", priority=not enough), *((start, end) if not enough else max(gaps, key=lambda row: row[1]-row[0])), 4.7 if not enough else 3.2,
                     (f"The person of jobs/{job} was not read at the frames {_listed((np.flatnonzero(~read)+start).tolist())}, so the place there is made up. " if gaps else "")
                     + ("The distance between the two is not counted there." if enough else
                        f"Only at {int(both.sum())} of the {end-start} frames of this shot it is known where both people are, so no distance between the two is told."))
        return enough and sure

    @staticmethod
    def _mixed(found, job, one, said):
        """Readings that lie on the wrong one of two people, and where they pass each other."""
        import numpy as np
        if job in found.same:
            mine = found.same[job].any(0)
            pictures = np.flatnonzero(mine)
            one["sameReadingFrames"] = sorted({said.frame(i) for i in pictures.tolist()})[:20]
            every = found.same[job][:, mine].all()
            said.add(dict(kind="unseen", pictures=len(pictures), priority=True), said.frame(pictures[0]), said.frame(pictures[-1])+1, 7., f"The reading lies on the person of jobs/{job} at the frames {said.listed(mine)}"
                     + ("" if every else ", in some of the passes of the reader")+": the two copies would be in the same pose in the same place. These readings were left out"
                     + (", so the movement there is made up from the pictures around. " if every else ". ")+"Look whose body it is. If it is the right person, the other copy is on the wrong one there. If "
                     "not, read the film again with read.crop around the right person, or cut the shot where the two pass each other.")
        if job in found.astray:
            pictures = np.flatnonzero(found.astray[job])
            one["otherAstrayFrames"] = sorted({said.frame(i) for i in pictures.tolist()})[:20]
            said.add(dict(kind="unseen", pictures=len(pictures), priority=True), said.frame(pictures[0]), said.frame(pictures[-1])+1, 6.8, f"At the frames {said.listed(found.astray[job])} the reading of the person of jobs/{job} lies on "
                     "this one: that copy went over to this person and leaves its own way there. This one is followed, and the distance between the two is not counted at these frames. Copy the person of that job again, with "
                     "read.crop around the right one or a cut where the two pass each other, and then this one with the new lens.json.")
        passes = [row for row in found.passes.get(job, ()) if row[1] > row[0]]
        if passes:
            one["passFrames"] = said.spans([row[:2] for row in passes])
            changed = [row for row in passes if row[2]]
            a, b = (said.frame(i) for i in (changed or passes)[0][:2])
            said.add(dict(kind="unseen"), a, b+1, 6.5 if changed else 3.1, f"This person and the one of jobs/{job} lie over each other in the picture at the frames "
                     f"{', '.join(f'{x} to {y-1}' for x, y in one['passFrames'][:6])}. There a reader changes from one to the other most easily"
                     + (f", and at the frames {a} to {b} it looks like that: afterwards each goes on where the other one was going. Or both turned round there. " if changed else ". ")
                     + "Look at the pictures before and after, in both copies, whether the lines stay on the same body. If they change over, read the film again with a cut there and read.crop around the "
                     "right person.")

    def _unsure(self, k, answer, away, whom, said):
        """Why only the size in the picture says how far away this person is, and what helps."""
        import numpy as np
        found, size, feet = self.seen[k], answer.facts["size"]/self.reference[k], self.feet.get(k)
        if feet:
            feet /= self.reference[k]
        larger, by, known = round(100*(size-1)), answer.facts["placedBy"], f"If you know the size, send the request again with proportions={{\"whole\":x}}: x times as large as {whom}."
        if "beside" in answer.facts:
            why = f"in the copy the feet that stand came to {answer.facts['beside']:.1f} m beside the place where they are seen on the floor, so one of the two is wrong and the feet were not used"
            known = f"Look at the legs in the picture first: points notes for the feet, or ignore for a leg that was read wrong. {known if by != 'given' else ''}"
        elif not found.floor:
            why = "nothing says where the floor is, because the feet of the first person were not seen on it, or the readings of that copy are gone"
        elif feet and not .5 <= feet <= limit("room.larger"):
            why = f"by the feet this person would be {feet:.2f} times as large as {whom}, and nobody is taken for {'smaller than half' if feet < 1 else 'so large'} without a word"
            known = f"If that is right, send the request again with proportions={{\"whole\":{feet:.2f}}}." if .4 <= feet <= 1.5 else "whole goes from 0.4 to 1.5, so a person of that size cannot be placed by the feet."
        else:
            why = "no foot is seen standing on the floor" if np.isfinite(found.high).mean() >= .2 else "the feet are outside the picture or covered"
        said.camera(4.6, f"How far away this person stands is not sure in this shot: {why}. Only the size in the picture tells it, {away:.1f} m from the camera for somebody who is "
                    + (f"as large as {whom}" if not larger else f"{abs(larger)} % {'larger' if larger > 0 else 'smaller'} than {whom}"+(", as was given" if by == "given" else ", as the feet say" if "beside" in answer.facts else ", as in the other shots"))
                    + f". One camera cannot tell somebody small from somebody far away: a person 10 % smaller than that is {away*.1:.2f} m nearer. {known}")

    def _doubts(self, k, answer, away, people, said):
        """How far off the distances may be, into the rows of people, and whether that is little. The metres towards the camera are the bad ones: a wrong focal length makes the room deeper
        or flatter as a whole, a wrong pitch tilts the floor about the place of the first person, and the marks of a reader lie beside the joints. Measured with invented readers of bad
        habits, see dev/film-studies/habits_fit.py: two of three distances are nearer to the truth than unsureMetres."""
        first, high, path = self.first[k], max(.3, float(self.paths[k][:, 1].mean())), self.paths[k]
        fixed = next((row for a, b, row in first.fixed if a <= self.seen[k].start < b), first.said.get(k, first.said.get(None, {})))
        guessed = [key for key in ("focalPixels", "pitch") if key not in fixed] if self.solved[k] or self.lost[k] else []
        lens = math.hypot(*(limit("room.focal") if key == "focalPixels" else math.radians(limit("room.pitch"))*away/high for key in guessed))
        # Feet that hang in the air ask for no place on the floor.
        lean, size, sure = 0. if self.seen[k].off else leaning(answer, self.seen[k], path), answer.facts.get("size", 1.), True
        rows = [one for one in people if "apartMetres" in one]
        for one in rows:
            apart, deep = one["apartMetres"][1], one["depth"]
            one["unsureMetres"] = round(math.hypot(limit("room.marks")*apart, min(1., deep/max(apart, .01))*math.hypot(limit("room.marks")*away, lens*deep, lean)), 2)
        if lean:
            sure = False
            said.camera(4.5, f"The hips of the copy are {abs(lean):.1f} m {'farther from' if lean < 0 else 'nearer to'} the camera, against its feet, than the reader has them: the size in the picture and the place of the feet do not fit "
                        "together, and the body leans to reach both. The feet are where they are seen, and the distances go from pelvis to pelvis. If the person stands upright there, send the request again with "
                        f"proportions={{\"whole\":{size/self.reference[k]*(1+lean/away):.2f}}}: that brings the hips back over the feet for the most part.")
        if not rows:
            return sure
        deep, one = max(((row.pop("depth"), row) for row in rows), key=lambda pair: max(
            lens*pair[0], min(1., pair[0]/max(pair[1]["apartMetres"][1], .01))*limit("room.marks")*away))
        where = f"{deep:.1f} m {'farther from' if one['fartherMetres'] > 0 else 'nearer to'} the camera than the one of jobs/{one['job']}"
        if deep > abs(one["fartherMetres"]):
            where = f"on average {deep:.1f} m nearer to or farther from the camera than the one of jobs/{one['job']}"
        if lens*deep > limit("room.unsure"):
            what = " and ".join(dict(focalPixels="the focal length", pitch="how far the camera looks up or down")[key] for key in guessed)
            said.camera(4.4, f"This person stands {where}. These metres depend on {what}, "
                        f"which was found with the first person and not given, and may be {lens*deep:.1f} m off. How far the two are apart across the picture hardly depends on it. If you know the camera, copy the first person "
                        f"again with {' and '.join(guessed)} in cameras, and then this one with the lens.json of that job.")
        elif min(1., deep/max(one["apartMetres"][1], .01))*limit("room.marks")*away > limit("room.unsure"):
            off = f"{limit('room.marks')*away:.1f} m"
            said.camera(2.4, f"This person stands {where}, and {away:.1f} m from the camera. "+(f"From there a mark of the reader that lies a few pixels beside a foot is about {off} beside it on the floor, "
                        if answer.facts.get("placedBy") == "floor" else f"A body that is read {100*limit('room.marks'):.0f} % too large or too small stands about {off} beside its place, ")
                        + f"towards the camera and not across the picture. So the distance between the two is about {one['apartMetres'][1]:.1f} m, give or take {one['unsureMetres']:.1f} m. Nothing in the request makes that better.")
        else:
            return sure
        return False


class Said:
    """The rows of the report about one shot, whose pictures are named by their frames."""

    def __init__(self, k, found):
        import numpy as np
        self.k, self.found, self.rows = k, found, []
        self.near = nearest(found.at, np.arange(found.end-found.start))      # The picture that shows each frame.

    def add(self, row, first, last, weight, text, notes=()):
        self.rows.append(dict(row, shot=self.k, frame=(first+last-1)//2, startFrame=first, endFrame=last, weight=weight, text=text, notes=list(notes)))

    def camera(self, weight, text):
        self.add(dict(kind="camera", priority=True), self.found.start, self.found.end, weight, text)

    def frame(self, i):
        return min(int(round(self.found.at[i])), self.found.end-self.found.start-1)+self.found.start

    def spans(self, pairs):
        return [[self.frame(a), self.frame(b)+1] for a, b in pairs]

    def listed(self, pictures):
        import numpy as np
        return _listed(sorted({self.frame(i) for i in np.flatnonzero(pictures).tolist()}))


def sentence(films):
    """The distances of all shots for the note of the result. films: what the report says about every shot."""
    apart, mixed, astray, rooms = {}, {}, {}, [row for row in films if "room" in row]
    for row in rooms:
        for one in row["room"]["people"]:
            if "sameReadingFrames" in one:
                mixed.setdefault(one["job"], []).append(row["shot"])
            if "otherAstrayFrames" in one:
                astray.setdefault(one["job"], []).append(row["shot"])
            if "apartMetres" in one:
                least, mean, most = one["apartMetres"]
                told, unsure = apart.setdefault(one["job"], ([], []))
                told.append(f"{mean:.2f} m in shot {row['shot']}"+(f" ({least:.2f} to {most:.2f})" if most-least > .05 else ""))
                unsure.append(one["unsureMetres"])
    doubtful = [row["shot"] for row in rooms if not row["room"]["trusted"]]
    scaled = [row["shot"] for row in rooms if "firstPersonMetres" in row["room"]]
    scale = ""
    if apart and scaled:
        scale = (f"These metres count as if the first person were {TALL:.2f} m tall, like the engine's body: for somebody of 1.60 m take {1.6/TALL:.2f} of them. " if len(scaled) == len(rooms)
                 else f"Only shots {scaled} assume the first person is {TALL:.2f} m tall. ")
    summary = "".join(f"In the shots {shots} some of the readings lie on the person of jobs/{job} and were left out, see look. " for job, shots in mixed.items()) + "".join(
        f"In the shots {shots} the copy in jobs/{job} went over to this person, see look. " for job, shots in astray.items()) + "".join(f"From pelvis to pelvis along the floor it is {', '.join(told)} to the person of jobs/{job}, give or take {max(unsure):.2f} m. " for job, (told, unsure) in apart.items()) + scale + (
        f"The distances in the shots {doubtful} are not to be trusted, the rows of look say why. " if doubtful else "")
    if len(summary) <= 640:
        return summary
    warning = f"Distances in {len(doubtful)} shots are not to be trusted. Check shot {doubtful[0]} first. " if doubtful else ""
    example = next((f"{told[0]} to jobs/{job}, give or take {unsure[0]:.2f} m. " for job, (told, unsure) in apart.items()), "")
    if scale:
        scale = f"{'All' if len(scaled) == len(rooms) else 'Some'} shots assume the first is {TALL:.2f} m tall. "
    return warning+example+scale+"See follow.json for distances and next steps. "


def _listed(frames):
    """24 to 33, 36 and more"""
    from motion_follow_solve import runs
    import numpy as np
    first = frames[0]
    rows = [(a+first, b+first-1) for a, b in runs(np.isin(np.arange(frames[-1]-first+1), np.subtract(frames, first)))]
    return ", ".join(str(a) if a == b else f"{a} to {b}" for a, b in rows[:6])+(" and more" if len(rows) > 6 else "")


def hanging(answer):
    """Metres by which every frame of the take has to be raised so that the lowest point of the body is as high as in the film, or None. The fit saw a room in which everything is so many
    times smaller, and a body that hangs in the air hung too high there, or too low. Where anything touches the floor this is 0, so whoever stands is not moved."""
    import numpy as np
    import torch
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    import motion_follow_solve as solver
    size = answer.facts.get("size", 1.)
    if size == 1:
        return None
    with torch.no_grad():
        world, xyz = solver.pose(*(torch.tensor(getattr(answer, key)) for key in ("p", "root", "q")))
        other = [k for k, name in enumerate(solver.NAMES) if "Foot" not in name and "Toe" not in name]
        low = np.minimum(solver.sole(world, xyz)[..., 1].amin((1, 2)).numpy(), xyz[:, other, 1].amin(1).numpy()-.1)      # Around the other joints there is flesh.
    # Never more than the body hangs at any frame, and without a jerk: the least of a third of a second, and the mean of that.
    low = uniform_filter1d(minimum_filter1d(np.maximum(0., low-.02).astype(float), 9, mode="nearest"), 9, mode="nearest")
    return (size-1)*low if low.any() else None


def leaning(answer, found, path):
    """Metres that the hips of the copy are too near to the camera against its feet, by the reader's own metres, less than 0 if they are too far away. 0 if that is no more than usual. In 220 fits
    of shots of real films, many of them of the same shot, it was 0.12 m too far away in the median and beyond the limit in one of a hundred."""
    import numpy as np
    import torch
    import motion_follow_solve as solver
    with torch.no_grad():
        marks = solver.SPOTS(*solver.pose(*(torch.tensor(getattr(answer, key)) for key in ("p", "root", "q")))).numpy()
    ahead = path[:, 3:6]-path[:, :3]
    ahead = ahead/np.linalg.norm(ahead, axis=1, keepdims=True)
    off = ((marks[:, [27, 28]]-marks[:, [23, 24]]).mean(1)*ahead).sum(1)[np.clip(np.round(found.at).astype(int), 0, len(marks)-1)]-found.sizes.ankles
    off = off[np.isfinite(off)]
    lean = float(np.median(off)) if len(off) >= max(3, len(found.at)/3) else 0.
    return lean if abs(lean) > limit("room.lean") else 0.


def smaller(path, size):
    """The camera of a room in which everything is so many times smaller."""
    import numpy as np
    return path if size == 1 else np.concatenate([path[:, :6]/size, path[:, 6:]], 1)


def seen_beside(shot, answer, unseen=None):
    """Where the feet that stand are in the room of the shot, and how far beside that they are seen on the floor. x and z, medians of the shot. None if hardly any foot stands."""
    import numpy as np
    import torch
    import motion_follow_solve as solver
    rooms, feet = solver.Rooms(shot.path, shot.at, shot.size), list(FEET)
    with torch.no_grad():
        marks = solver.SPOTS(*solver.pose(*(torch.tensor(getattr(answer, key)) for key in ("p", "root", "q")))).numpy()[:, feet].astype(float)
    high = _body()[2]                                        # Those of the answer are a little off, and a centimetre there is four on the floor.
    near = np.clip(np.round(shot.at).astype(int), 0, shot.count-1)
    marks, stands = marks[near], answer.contact[near][:, [0, 1, 0, 1], [0, 0, 2, 2]] > .5
    f, a, b, eye, *_ = (v[:, None] for v in rooms.values.T)
    a, b = a*solver.RAD, b*solver.RAD
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        points, _ = floor_points(shot.points, shot)
        seen = np.nanmedian(points[:, :, feet, :2], 0)
        u, v = ((seen[..., k]-rooms.middle[k])/f for k in (0, 1))
        u, v = u*np.cos(b)+v*np.sin(b), v*np.cos(b)-u*np.sin(b)
        rising = np.sin(a)-v*np.cos(a)
        far = (high-eye)/np.where(rising < -1e-3, rising, np.nan)
        spot = np.stack([u*far, 0*far, -(np.cos(a)+v*np.sin(a))*far], -1)
        spot = rooms.outside(solver.tensor(spot)).numpy()
        good = stands & np.isfinite(spot).all(-1) & (True if unseen is None else ~unseen[:, feet])
        if good.any(1).sum() < min(3, len(shot.at)):
            return None
        return np.median(marks[good][:, [0, 2]], 0), np.median((spot-marks)[good][:, [0, 2]], 0)
