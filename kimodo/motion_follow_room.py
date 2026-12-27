"""Several people of one film in one room. One person at a time is copied, and everybody after the first gets the camera of the first with cameraPath.

What the others left behind is looked at here: whose body a reading lies on, who covers whom, and how large a person has to be to stand on the floor of the first
one where the feet are seen. The size in the picture alone does not tell somebody small from somebody far away. The feet do, as long as they are on that floor."""
import json
import math
import warnings

import motion_rules

limit = motion_rules.film
JOINTS = (*range(11, 17), *range(23, 29))     # shoulders, elbows, wrists, hips, knees, ankles
FEET = (29, 30, 31, 32)                       # heels and toes, left and right in turn
BONES = ((11, 12), (23, 24), (11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (24, 26), (26, 28))
MOST = 16                                     # people in one room


class Other:
    """Somebody who was copied from this film before, in the job of this number. camera: the cameraPath of that job, or None if the camera was found with the person. whole: the
    size that somebody gave, said: the shots whose focal length and whose pitch somebody gave, None for all of them. place: the pelvis in the room at every frame, path: the camera of every frame; NaN where the job left the frame out. drawn: moments and places of
    the copy in the pictures. digest: of the readings that the copy was made from, readings: these, or None if they are gone."""

    def __init__(self, job, asked, place, path, drawn, digest):
        self.job, self.camera, self.whole = job, asked.get("cameraPath"), asked.get("proportions", {}).get("whole")
        self.said = {key: {row.get("shot") for row in asked.get("cameras", ()) if key in row} for key in ("focalPixels", "pitch")}
        self.place, self.path, self.drawn, self.digest, self.readings = place, path, drawn, digest, None


def _other(name, count):
    """The person of jobs/<id>/lens.json, or None if too little of the job is left."""
    import numpy as np
    from engine import arrays
    import motion_film
    from motion_follow import load, path_file
    from motion_hyperlink import sha256
    from plugin import source
    folder, job = name[:-len("lens.json")], name.split("/")[-2]
    try:
        asked = json.loads(source(folder+"request.json", {".json"}).read_text("utf8"))["args"]
        drawn = arrays(source(folder+"drawn.npz", {".npz"}))
        frames, values, parts = path_file(name)
        root = np.asarray(arrays(source(folder+"motion.npz", {".npz"}, 128))["root_positions"], float)
        place, path = np.full((count, 3), np.nan), np.full((count, 8), np.nan)
        for start, end, first in parts or [(int(frames[0]), int(frames[-1])+1, 0)]:
            place[start:end], path[start:end] = root[first:first+end-start], values[first:first+end-start]
        found = Other(job, asked, place, path, (np.asarray(drawn["frames"], float), np.asarray(drawn["marks"], float)), str(drawn["readings"]))
    except (OSError, ValueError, LookupError, TypeError, AttributeError):
        return None
    try:
        file = source(folder+motion_film.NAME if motion_film.is_film(asked["source"]) else asked["source"], {".npz"}, 128)
        if sha256(file) == found.digest:
            found.readings = load(file)
    except (OSError, ValueError, LookupError, TypeError):
        pass                                                 # Then nobody can say whose body it is and how large it is against this one. Where it stands is known all the same.
    return found


def everybody(name, count):
    """The people of the jobs that this camera path went through, whoever came last first: the one of the job that it belongs to, the one that this one had it from, and so on."""
    found, seen = [], set()
    while isinstance(name, str) and name.startswith("jobs/") and name.endswith("/lens.json") and name not in seen and len(seen) < MOST:
        seen.add(name)
        one = _other(name, count)
        if one is None:
            break
        found.append(one)
        name = one.camera
    return found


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


class Measured:
    """What the pictures of one shot say about distance and size. near: metres along the axis of the camera at which a body of the engine's size would look as large as
    the person. foot: the same for heels and toes, rising: how far a metre along the axis goes up there. larger: how many times as large the person has to be to
    stand on the floor with the feet where they are seen, NaN in a picture without a foot that rests. All of it per picture."""

    def __init__(self, points, at, size, path, hidden=None):
        """points: passes x pictures x 33 x 7, in the pixels of size. path: the camera of every frame, as Rooms takes it. hidden: pictures x 33, or None."""
        import numpy as np
        from motion_follow_solve import RAD, Rooms, untilted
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
    """This person among the others. paths: the camera of every shot that has one. whole: how large this person is against the first one, if somebody said it.
    readings are those of the person without the pictures that lie on somebody else, and less sure of what somebody covers."""

    def __init__(self, name, readings, digest, paths, whole=None):
        chain, known = everybody(name, readings["count"]), {digest}
        # Earlier rounds of this person, or of another one, are nobody else.
        self.people = [one for one in chain if not (one.digest in known or known.add(one.digest))]
        self.paths, self.whole, self.first = paths, whole, chain[-1] if chain else None
        # The camera was found with the first person, or somebody knew it from elsewhere, or that job is gone.
        self.solved = bool(chain) and chain[-1].camera is None
        self.lost = bool(chain) and str(chain[-1].camera).startswith("jobs/")
        self.readings, self.seen, self.size, self.by = dict(readings), {}, {}, {}
        for k in paths if self.people else ():
            self.seen[k] = self._look(k)
        self._sizes()
        # Who covers whom depends on who is nearer, and that on the size.
        if any([self._cover(k, found) for k, found in self.seen.items()]):
            self._sizes()

    # -- the pictures

    def _their(self, other, k, at):
        """The other person in these pictures: the places that were read, those of the copy, the outline, how far these readings are aside of the others, and how large the picture
        of the others is. Pixels as these readings count them. None if it is not known where in the film one of the two was read."""
        import numpy as np
        theirs, mine = other.readings, self.readings
        whole = theirs and theirs["corner"] is None and mine["corner"] is None and theirs["size"] == mine["size"]
        if not theirs or not (whole or theirs["picture"] and mine["picture"]):
            return None
        shift = np.zeros(2) if whole else np.subtract(theirs["corner"], mine["corner"])
        start, end = mine["shots"][k]
        there = np.flatnonzero((theirs["frames"] >= start-1e-6) & (theirs["frames"] < end-1e-6))
        if not len(there):
            return None
        pick = there[nearest(theirs["frames"][there]-start, at)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            seen = np.nanmedian(theirs["points"][:, pick, :, :2], 0)+shift
        seen[abs(theirs["frames"][pick]-start-at) > .75] = np.nan
        frames, marks = other.drawn
        copied = marks[nearest(frames, at+start)]+shift
        return seen, copied, None if theirs["outline"] is None else theirs["outline"][pick], shift, theirs["size"]

    def _look(self, k):
        """One shot: whose body every picture shows, and where two people pass each other."""
        from types import SimpleNamespace
        import numpy as np
        read, (start, end) = self.readings, self.readings["shots"][k]
        mine = np.flatnonzero((read["frames"] >= start-1e-6) & (read["frames"] < end-1e-6))
        at, points = read["frames"][mine]-start, read["points"][:, mine].copy()
        found = SimpleNamespace(mine=mine, at=at, start=start, end=end, there=np.isfinite(_middle(points)).all(-1).any(0), half=np.zeros(len(mine), bool), same={}, astray={}, passes={}, covers={}, theirs={})
        taken = np.zeros(points.shape[:2], bool)
        for other in self.people:
            their = self._their(other, k, at)
            if their is None:
                continue
            seen, copied, *found.theirs[other.job] = their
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
        found.gone = taken.any(0) & (taken | ~np.isfinite(_middle(points)).all(-1)).all(0)
        points[taken] = np.nan
        # The first pass of the reader draws the outline.
        for key, empty, wrong in (("points", None, None), ("hands", np.nan, found.gone), ("outline", False, found.gone | taken[0])):
            if read[key] is not None and taken.any():
                read[key] = read[key].copy()
                if key == "points":
                    read[key][:, mine] = points
                else:
                    read[key][mine[wrong]] = empty
        found.sizes = Measured(points, at, read["size"], self.paths[k])
        return found

    def _cover(self, k, found):
        """Which joints lie on the outline of somebody who is nearer, whatever the reader says of them. True if there are any."""
        import numpy as np
        read, path, near, hidden = self.readings, self.paths[k], found.sizes.near*self.size[k], np.zeros((len(found.at), 33), bool)
        points, now = read["points"][:, found.mine], np.clip(np.round(found.at).astype(int), 0, found.end-found.start-1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            seen = np.nanmedian(points[..., :2], 0)
        ahead = path[now, 3:6]-path[now, :3]
        ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
        for other in self.people:
            outline, shift, size = found.theirs.get(other.job, (None, None, None))
            if outline is None:
                continue
            cells = np.array([outline.shape[2], outline.shape[1]])
            spot = np.floor(np.nan_to_num((seen-shift)/size, nan=-1)*cells).astype(int)
            inside, spot = ((spot >= 0) & (spot < cells)).all(-1), spot.clip(0, cells-1)
            with np.errstate(invalid="ignore"):
                before = ((other.place[found.start:found.end][now]-path[now, :3])*ahead).sum(1) < .93*near
            over = inside & outline[np.arange(len(now))[:, None], spot[..., 1], spot[..., 0]] & before[:, None]
            if over[:, JOINTS].any():
                found.covers[other.job], hidden = over, hidden | over
        if hidden.any():
            points[..., 3] = np.where(hidden, np.minimum(points[..., 3], .1), points[..., 3])
            read["points"] = read["points"].copy()
            read["points"][:, found.mine] = points
            found.sizes = Measured(points, found.at, read["size"], path, hidden)
        with np.errstate(invalid="ignore"):
            within = ((seen >= 0) & (seen <= np.asarray(read["size"], float))).all(-1)
        found.half = found.there & ~found.gone & ((found.sizes.unseen & within)[:, JOINTS].mean(1) >= .5)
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
        left, name = int((found.there & ~found.gone & ~found.half).sum()), f"Shot {number} (frames {found.start} to {found.end-1})"
        if there < least or left >= least:
            return
        if found.gone.sum() > found.half.sum():
            job = max(found.same, key=lambda job: found.same[job].sum())
            raise ValueError(f"{name}: these readings lie on the person of jobs/{job} in {int(found.gone.sum())} of the {m} pictures, so this would be the same person once more. Read the film again with "
                             "read.crop around the other one, with the same start, seconds and cuts. If the right person was read here, the copy in that job lies on the wrong one. Or leave the shot out with shots")
        raise ValueError(f"{name}: half of this person or more is covered{self._by(found)} in {int(found.half.sum())} of the {m} pictures. What is covered the reader only guesses, and with it the "
                         "person would stand in a wrong place. Leave the shot out with shots, or read a part of the film in which the person is free")

    @staticmethod
    def _by(found):
        return f" by the one of jobs/{max(found.covers, key=lambda job: found.covers[job].sum())}" if found.covers else ""

    # -- how large

    def _first(self, k):
        """How large the person whose camera it is comes out against the floor, by the readings. None: those feet do not say where the floor is."""
        import numpy as np
        first = self.first
        if first.readings is None or self.lost:
            return None
        read, (start, end) = first.readings, self.readings["shots"][k]
        mine = np.flatnonzero((read["frames"] >= start-1e-6) & (read["frames"] < end-1e-6))
        if len(mine) < 3 or np.isnan(first.path[start:end]).any():
            return None
        size = usual(Measured(read["points"][:, mine], read["frames"][mine]-start, read["size"], first.path[start:end]))
        return size if size and abs(size-1) < (.15 if self.solved else .4) else None

    def _sizes(self):
        """One person has one size. Where the feet are on the floor it can be found; where they never are, it is that of the other shots."""
        self.own = own = {}
        for k, found in self.seen.items():
            # The camera of the first person was found around a body of the engine's size. What is not 1 there is the habit of the reader, and all the others have it too. A camera
            # that somebody gave has a floor of its own.
            found.first, size = self._first(k), usual(found.sizes)
            found.floor = found.first is not None if self.solved else not self.lost
            size = size and found.floor and size/(found.first if self.solved else 1.)
            if size and .5 <= size <= limit("room.larger"):
                own[k] = size
        sure = [size for size in own.values() if size <= 1.08*min(own.values())]
        for k in self.paths:
            if self.whole:
                self.size[k], self.by[k] = self.whole, "given"
            elif k in own and own[k] in sure:
                self.size[k], self.by[k] = own[k], "floor"
            else:
                self.size[k], self.by[k] = sum(sure)/len(sure) if sure else 1., "size"
            found = self.seen.get(k)
            if found:
                self._lift(found, self.size[k])

    def _lift(self, found, size):
        """Stretches in which the feet are above the floor for longer than a jump: somebody carries this person, or there is a step, a table, a stage."""
        import numpy as np
        high = found.sizes.height(size)
        with np.errstate(invalid="ignore"):
            found.off = [(a, b) for a, b in _runs(high > limit("room.off"), found.at, 4.) if found.at[b]-found.at[a] >= 30*limit("room.jump")]
            # A shot that is shorter than a jump, and the person is up all the time.
            if not found.off and np.isfinite(high).any() and (high[np.isfinite(high)] > limit("room.off")).all() and found.at[-1]-found.at[0] < 30*limit("room.jump"):
                found.off = [(0, len(found.at)-1)]
        found.high, found.lifted, hips = high, np.full(len(high), np.nan), found.sizes.pelvis(size)
        for a, b in found.off:
            up = hips[a:b+1]
            if np.isfinite(up).any():
                found.lifted[a:b+1] = np.interp(np.arange(b-a+1), np.flatnonzero(np.isfinite(up)), up[np.isfinite(up)])

    def goes_on(self, k, answer):
        """Whether an earlier answer stands in the same room as the next one: a little more or less in size is no reason to begin anew, but then it stays as it was."""
        size = answer.facts.get("size", 1.)
        if k not in self.size or abs(size-self.size[k]) > .02 or (self.by[k] == "given") != (answer.facts.get("placedBy") == "given"):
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
            shot.others = self.seen[k].gone
            if self.seen[k].off:
                shot.lifted = self.seen[k].lifted/size

    # -- where

    def settle(self, k, shot, answer):
        """Puts the answer into the room as it is. The take has the engine's body, so it is moved as a whole, on the floor alone: a larger person makes larger steps, and stretched
        ones would slide. The feet come to stand where they are seen on the floor, or where the size says it."""
        import numpy as np
        size, by, off = self.size.get(k, 1.), self.by.get(k, "size"), None
        if by == "floor" or by == "given" and abs(self.own.get(k, 9.)/size-1) < .06:
            off = seen_beside(shot, answer, self.seen[k].sizes.unseen)
            if off and np.linalg.norm(off[1]) > .25:
                by, off = "size" if by == "floor" else by, None
        if size == 1 and off is None:
            if k in self.seen:
                answer.facts.update(size=1., placedBy=by)
            return
        feet, more = (answer.p[:, [0, 2]].mean(0), 0.) if off is None else off
        answer.facts.update(size=round(size, 4), placedBy=by, moved=[round(float(v), 4) for v in size*(feet+more)-feet])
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
        found = self.seen.get(k)
        if found is None:
            return [], None
        rows, size, by, start = [], answer.facts.get("size", 1.), answer.facts.get("placedBy", "size"), found.start
        frame = lambda i: min(int(round(found.at[i])), found.end-start-1)+start  # noqa: E731
        spans = lambda pairs: [[frame(a), frame(b)+1] for a, b in pairs]  # noqa: E731

        def add(row, first, last, weight, text):
            rows.append(dict(row, shot=k, frame=(first+last-1)//2, startFrame=first, endFrame=last, weight=weight, text=text, notes=[]))
        eye = self.paths[k][:, :3]
        away, people, sure = float(np.linalg.norm((places-eye)[:, [0, 2]], axis=1).mean()), [], by != "size"
        # An answer of an engine that did not ask how large the person is.
        old = "placedBy" not in answer.facts
        ahead = (self.paths[k][:, 3:6]-eye)[:, [0, 2]]
        ahead, depth = ahead/np.linalg.norm(ahead, axis=1, keepdims=True), {}
        for other in self.people:
            job, apart = other.job, np.linalg.norm((places-other.place[start:found.end])[:, [0, 2]], axis=1)
            if job in found.astray:                          # Then that copy says nothing about where its person was.
                apart[found.astray[job][nearest(found.at, np.arange(len(apart)))]] = np.nan
            level = abs(places-other.place[start:found.end])[:, 1]
            one = dict(job=job)
            if np.isfinite(apart).any():
                one["apartMetres"] = [round(float(v), 2) for v in (np.nanmin(apart), np.nanmean(apart), np.nanmax(apart))]
                depth[job] = float(np.nanmean(((places-other.place[start:found.end])[:, [0, 2]]*ahead).sum(1)))
                one["fartherMetres"] = round(depth[job], 2)
                close = int(np.nanargmin(np.where(np.isfinite(apart), apart, np.inf)))
                if apart[close] < limit("room.inside") and level[close] < .5:
                    sure = False
                    add(dict(kind="camera"), start+close, start+close+1, 4.8, f"The pelvis of this person is {apart[close]*100:.0f} cm beside that of jobs/{job} at frame {start+close}: the two bodies are in one another. "
                        "Either one of the two distances from the camera is wrong, or one person carries the other.")
            if job in found.same:
                mine = found.same[job].any(0)
                pictures = np.flatnonzero(mine)
                one["sameReadingFrames"] = sorted({frame(i) for i in pictures.tolist()})[:20]
                every = found.same[job][:, mine].all()
                add(dict(kind="unseen", pictures=len(pictures)), frame(pictures[0]), frame(pictures[-1])+1, 7., f"The reading lies on the person of jobs/{job} at the frames {_listed(sorted({frame(i) for i in pictures.tolist()}))}"
                    + ("" if every else ", in some of the passes of the reader")+": the two copies would be in the same pose in the same place. These readings were left out"
                    + (", so the movement there is made up from the pictures around. " if every else ". ")+"Look whose body it is. If it is the right person, the other copy is on the wrong one there. If "
                    "not, read the film again with read.crop around the right person, or cut the shot where the two pass each other.")
            if job in found.astray:
                pictures = np.flatnonzero(found.astray[job])
                one["otherAstrayFrames"] = sorted({frame(i) for i in pictures.tolist()})[:20]
                add(dict(kind="unseen", pictures=len(pictures)), frame(pictures[0]), frame(pictures[-1])+1, 6.8, f"At the frames {_listed(sorted({frame(i) for i in pictures.tolist()}))} the reading of the person of jobs/{job} lies on "
                    "this one: that copy went over to this person and leaves its own way there. This one is followed, and the distance between the two is not counted at these frames. Copy the person of that job again, with "
                    "read.crop around the right one or a cut where the two pass each other, and then this one with the new lens.json.")
            passes = [row for row in found.passes.get(job, ()) if row[1] > row[0]]
            if passes:
                one["passFrames"] = spans([row[:2] for row in passes])
                changed = [row for row in passes if row[2]]
                a, b = (changed or passes)[0][:2]
                add(dict(kind="unseen"), frame(a), frame(b)+1, 6.5 if changed else 3.1, f"This person and the one of jobs/{job} lie over each other in the picture at the frames "
                    f"{', '.join(f'{x} to {y-1}' for x, y in one['passFrames'][:6])}. There a reader changes from one to the other most easily"
                    + (f", and at the frames {frame(a)} to {frame(b)} it looks like that: afterwards each goes on where the other one was going. Or both turned round there. " if changed else ". ")
                    + "Look at the pictures before and after, in both copies, whether the lines stay on the same body. If they change over, read the film again with a cut there and read.crop around the "
                    "right person.")
            people.append(one)
        if found.half.any():
            half = np.flatnonzero(found.half)
            add(dict(kind="unseen", pictures=len(half)), frame(half[0]), frame(half[-1])+1, 3.5+.05*len(half), f"Half of this person or more is covered{self._by(found)} at the frames {_listed(sorted({frame(i) for i in half.tolist()}))}. "
                "What is covered the reader only guesses, so it counts little and the movement there is made up from the pictures around. Give places that you see with points notes.")
        lifted = spans(found.off)
        if found.off and by != "given":
            sure = False
        # Whoever says how large the person is has looked, and then the size in the picture tells the place.
        for (a, b), (first, last) in zip(found.off, lifted) if by != "given" else ():
            up = float(np.nanmedian(found.high[a:b+1]))
            beside = [(float(np.nanmean(np.linalg.norm((places-other.place[start:found.end])[first-start:last-start, [0, 2]], axis=1))), other.job) for other in self.people
                      if np.isfinite(other.place[first:last]).any()]
            add(dict(kind="camera"), first, last, 5.5, f"The feet of this person are about {up:.1f} m above the floor of this room at the frames {first} to {last-1}, for longer than a jump lasts. So somebody carries this person, "
                "or the person stands or sits on something. "+(f"The one of jobs/{min(beside)[1]} is {min(beside)[0]:.1f} m beside. " if beside and min(beside)[0] < 1. else "")
                + "The feet say nothing about the distance there, the place comes from the size in the picture alone. Somebody who is carried belongs to the one who carries: put the two together "
                "by hand, or take only the poses.")
        larger, first = round(100*(size-1)), self.first
        whom = "the first person" if self.solved or self.lost else "the body of the engine"
        if not self.solved and first.whole is None and found.first and abs(found.first-1) > limit("room.first"):
            sure, theirs = False, float(np.nanmean(np.linalg.norm((first.place-first.path[:, :3])[start:found.end][:, [0, 2]], axis=1)))
            add(dict(kind="camera"), start, found.end, 4.9, f"The feet of the first person, jobs/{first.job}, say {abs(100*found.first-100):.0f} % {'larger' if found.first > 1 else 'smaller'} than the body of the engine on the "
                f"floor of the camera that was given, but that copy was placed by the size in the picture. So it stands about {abs(found.first-1)*theirs:.1f} m too near or too far. Copy the first person again with the same "
                f"cameraPath and proportions={{\"whole\":{found.first:.2f}}}, and then this one with the lens.json of that job.")
        if by == "floor" and size > limit("room.sure"):
            sure = False
            add(dict(kind="camera"), start, found.end, 5., f"This person stands where the feet are seen on the floor, {away:.1f} m from the camera, and has to be {larger} % larger than {whom} for that. One camera cannot tell a "
                f"large person from one who stands higher, on a step or a stage: as large as that, this person would be {away/size:.1f} m away, with the feet "
                f"{100*float(np.nanmedian(found.sizes.height(1.))):.0f} cm above the floor. Look at the picture. If the person stands higher, send the request again with proportions={{\"whole\":1}}.")
        if old:
            sure = self.by[k] == "floor" and abs(self.size[k]-1) < .03
        if old and not sure:
            add(dict(kind="camera"), start, found.end, 4.6, "This shot was taken over from an earlier answer that did not ask how large the person is"
                + (f", and the feet say {abs(100*self.size[k]-100):.0f} % {'larger' if self.size[k] > 1 else 'smaller'} than {whom}" if self.by[k] == "floor" else "")
                + f". So its distance is not to be trusted. Fit it again: name it in shots, shots=[{k}].")
        elif by == "size" and not found.off and not old:
            seen = np.isfinite(found.high).mean() >= .2
            why = "nothing says where the floor is, because the feet of the first person were not seen on it, or the readings of that copy are gone" if not found.floor else (
                "no foot is seen standing on the floor" if seen else "the feet are outside the picture or covered")
            add(dict(kind="camera"), start, found.end, 4.6, f"How far away this person stands is not sure in this shot: {why}. Only the size in the picture tells it, {away:.1f} m from the camera for somebody who is "
                + (f"as large as {whom}" if not larger else f"{abs(larger)} % {'larger' if larger > 0 else 'smaller'} than {whom}, as in the other shots")
                + f". One camera cannot tell somebody small from somebody far away: a person 10 % smaller than that is {away*.1:.2f} m nearer. If you know the size, send the request again with "
                f"proportions={{\"whole\":x}}: x times as large as {whom}.")
        job = max(depth, key=lambda job: abs(depth[job]), default=None)
        guessed = [key for key in first.said if not {k, None} & first.said[key]] if self.solved or self.lost else []
        if job and guessed:
            # A wrong focal length makes the room deeper or flatter as a whole. A wrong pitch tilts the floor about the place of the first person.
            unsure = math.hypot(*(limit("room.focal") if key == "focalPixels" else math.radians(limit("room.pitch"))*away/max(.3, float(eye[:, 1].mean())) for key in guessed))*abs(depth[job])
            if unsure > .1:
                sure, what = False, " and ".join(dict(focalPixels="the focal length", pitch="how far the camera looks up or down")[key] for key in guessed)
                add(dict(kind="camera"), start, found.end, 4.4, f"This person stands {abs(depth[job]):.1f} m {'farther from' if depth[job] > 0 else 'nearer to'} the camera than the one of jobs/{job}. These metres depend on {what}, "
                    f"which was found with the first person and not given, and may be {unsure:.1f} m off. How far the two are apart across the picture hardly depends on it. If you know the camera, copy the first person "
                    f"again with {' and '.join(guessed)} in cameras, and then this one with the lens.json of that job.")
        if before is not None and (jump := float(np.linalg.norm((places[0]-before)[[0, 2]]))) > limit("room.cut"):
            add(dict(kind="camera"), start, start+1, 2.6, f"At the cut before frame {start} this person comes to stand {jump:.1f} m beside the last place. Either time passed there, or the way that the first person faces after "
                "the cut was read wrong, and the room is turned about that person. The distances in each shot hold all the same.")
        return rows, dict(size=round(size, 3), placedBy=by, awayMetres=round(away, 2), offFloorFrames=lifted, trusted=bool(sure), people=people)


def sentence(films):
    """The distances of all shots for the note of the result. films: what the report says about every shot."""
    apart, mixed, astray = {}, {}, {}
    for row in films:
        for one in row.get("room", {}).get("people", ()):
            if "sameReadingFrames" in one:
                mixed.setdefault(one["job"], []).append(row["shot"])
            if "otherAstrayFrames" in one:
                astray.setdefault(one["job"], []).append(row["shot"])
            if "apartMetres" in one:
                least, mean, most = one["apartMetres"]
                apart.setdefault(one["job"], []).append(f"{mean:.2f} m in shot {row['shot']}"+(f" ({least:.2f} to {most:.2f})" if most-least > .05 else ""))
    doubtful = [row["shot"] for row in films if "room" in row and not row["room"]["trusted"]]
    return "".join(f"In the shots {shots} some of the readings lie on the person of jobs/{job} and were left out, see look. " for job, shots in mixed.items()) + "".join(
        f"In the shots {shots} the copy in jobs/{job} went over to this person, see look. " for job, shots in astray.items()) + "".join(f"From pelvis to pelvis along the floor it is {', '.join(rows)} to the person of jobs/{job}. " for job, rows in apart.items()) + (
        f"The distances in the shots {doubtful} are not to be trusted, the rows of look say why. " if doubtful else "")


def _listed(frames):
    """24 to 33, 36 and more"""
    from motion_follow_solve import runs
    import numpy as np
    first = frames[0]
    rows = [(a+first, b+first-1) for a, b in runs(np.isin(np.arange(frames[-1]-first+1), np.subtract(frames, first)))]
    return ", ".join(str(a) if a == b else f"{a} to {b}" for a, b in rows[:6])+(" and more" if len(rows) > 6 else "")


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
        seen = np.nanmedian(shot.points[:, :, feet, :2], 0)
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
