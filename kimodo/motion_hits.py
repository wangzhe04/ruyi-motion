"""A blow that lands: the striking hand, foot or blade is fastest where it meets the target, the body goes ahead of it, and what
comes then is a pause, a dead stop, a recoil or the way through.

One field on the pose of the contact asks for it. The timing of everything else stays as it is written: a pause is taken from
the way to the next pose.
"""
import math

KINDS = ("through", "stop", "bounce")
PARTS = ("left-hand", "right-hand", "left-foot", "right-foot")
MOST_PAUSE = 12
STEPPED = ("walk", "turn", "run")
# What a kind does if nothing else is written: metres that the limb springs back, degrees that the trunk is jolted.
RECOIL, JOLT = dict(through=0., stop=0., bounce=.06), dict(through=0., stop=2., bounce=2.5)
LEAD = 2                                      # frames that the hips are ahead of the hand, the chest half of that
GAIN = 2.2                                    # speed at the contact against the mean one of the swing. 3 is as much as a curve can take without overshooting
KEEP = .75                                    # what a limb keeps of its speed on its way through
SLOW = .7                                     # share of its best speed below which a blow has spent itself before it lands
_NUMBER = lambda low, high, kind="number", **more: dict(type=kind, minimum=low, maximum=high, **more)  # noqa: E731
SCHEMA = dict(anyOf=[dict(type="string", enum=list(KINDS)), dict(type="object", additionalProperties=False, properties=dict(
    kind=dict(type="string", enum=list(KINDS)),
    part=dict(type="string", minLength=1, maxLength=32, description="left-hand, right-hand, left-foot, right-foot or the object that hits. Left out, the long thing in a hand, else the limb that comes the farthest way."),
    pauseFrames=_NUMBER(0, MOST_PAUSE, "integer", description="Hit pause: the whole body freezes for so many frames after the contact, 2 to 4 for a blade, 4 to 8 for a heavy finish. Default 0, as in real life. The time is taken from the way to the next pose."),
    recoilMetres=_NUMBER(0, .3, description="How far the limb springs back. Default 0.06 for bounce, else 0."),
    joltDegrees=_NUMBER(0, 12, description="How far the blow shakes the own trunk. Default 2 for stop, 2.5 for bounce, else 0."),
    leadFrames=_NUMBER(0, 4, "integer", description="How far the hips are ahead of the limb, the chest half as much. Default 2.")))],
    description="This is the pose in which a blow lands. The limb or blade is fastest here and not before. through: it cuts on to the next pose. stop: it ends dead on "
                "something solid. bounce: it springs back a little and then goes on. Write the pose where the thing meets the target, no second pose for the stop. The next pose is where the limb goes then. result.keys.hits says how fast it landed.")


def rows(args):
    """The blows of a request, sorted: frame, kind, part or None, and what the kind does."""
    found, poses = [], args.get("poses", ())
    for i, pose in enumerate(poses):
        spec = pose.get("hit")
        if not spec:
            continue
        spec = dict(kind=spec) if isinstance(spec, str) else dict(spec)
        kind = spec.get("kind", "through")
        found.append(dict(frame=pose["frame"], kind=kind, part=spec.get("part"), pause=spec.get("pauseFrames", 0),
                          recoil=spec.get("recoilMetres", RECOIL[kind]), jolt=spec.get("joltDegrees", JOLT[kind]), lead=spec.get("leadFrames", LEAD),
                          before=poses[i-1]["frame"] if i else None, after=poses[i+1]["frame"] if i+1 < len(poses) else None, pose=i))
    return found


def validate(args, frames):
    names = [row["name"] for row in args.get("objects", ())]
    for row in rows(args):
        where, i = f"poses[{row['pose']}].hit", row["pose"]
        if row["before"] is None:
            raise ValueError(f"{where} is on the first pose. A blow needs the pose before it, from which it comes.")
        if row["part"] not in (None, *PARTS, *names):
            raise ValueError(f"{where}.part is {row['part']!r}. Use {', '.join((*PARTS, *names))}, or leave it out.")
        if not row["pause"]:
            continue
        if "base" in args:
            raise ValueError(f"{where}.pauseFrames holds only what this request writes, and base goes on below it. Leave pauseFrames out here and stop the finished take with timeMap of motion_compose.")
        end = row["after"] if row["after"] is not None else frames-1 if frames else None
        if end is not None and end-row["frame"] < row["pause"]+2:
            raise ValueError(f"{where}.pauseFrames is {row['pause']} and the {'next pose' if row['after'] is not None else 'end'} is {end-row['frame']} frames away. The pause is taken from that way, so "
                             f"it needs at least {row['pause']+2} frames. Put it at frame {row['frame']+row['pause']+4} or later.")
        a, b = row["frame"], end if end is not None else row["frame"]+row["pause"]+2
        if args["poses"][i].get("move") in STEPPED or any(p.get("move") in STEPPED and q["frame"] > a for p, q in zip(args["poses"][:i], args["poses"][i:i+1])):
            raise ValueError(f"{where}.pauseFrames lies in a walk that the engine steps. Let the walk end at frame {a}, or leave the pause out.")
        for name in ("contacts", "ballistic"):
            for j, window in enumerate(args.get(name, ())):
                for key in ("startFrame", "endFrame"):
                    if a < window[key]-(name == "contacts" and key == "endFrame") < b:
                        raise ValueError(f"{name}[{j}].{key} is {window[key]}, inside the way from the blow at frame {a} to the next pose at {b}, whose time the hit pause changes. Move it to one of the two frames.")


def clock(found, n):
    """The frame of the request that every delivered frame shows. A pause holds one, and up to the next pose the time is made up for."""
    import numpy as np
    times = np.arange(n, dtype=float)
    for row in found:
        a, pause = row["frame"], row["pause"]
        b = min(n-1, row["after"] if row["after"] is not None else n-1)
        if not pause or b-a <= pause:
            continue
        x = np.arange(1, b-a-pause+1)/(b-a-pause)
        span = b-a-pause
        times[a:a+pause+1] = a
        # It goes on as fast as it was held, is faster in the middle and on time at the next pose.
        times[a+pause+1:b+1] = a+(b-a)*x*x*(3.-2.*x)+span*(x*(1.-x)**2-x*x*(1.-x))
    return times


def ahead(found, n, share=1.):
    """Frames that the trunk is ahead of what is written, around each blow."""
    import numpy as np
    from motion_keys_solve import ease
    t, result = np.arange(n, dtype=float), np.zeros(n)
    for row in found:
        a, b = row["before"], row["frame"]
        most = min(row["lead"]*share, .4*(b-a))
        rise = max(1., .5*(b-a))
        result = np.maximum(result, most*ease((t-a+1.)/rise)*ease((b+row["pause"]+5.-t)/5.))
    return result


def spring(row, n):
    """How far a limb has sprung back in every frame, 0 to 1: up in three frames, back in ten."""
    import numpy as np
    x = np.maximum(0., np.arange(n)-row["frame"]-row["pause"])/3.
    end = row["after"] if row["after"] is not None else n+20
    return x*np.exp(1.-x)*np.clip((end-np.arange(n))/4., 0., 1.)


def struck(kind):
    """What a blow makes of the speeds at its key: gain into it, and the share kept after it."""
    return GAIN, KEEP if kind == "through" else 0.


def report(found, tips):
    """How each blow landed. tips gives the way of what hits, metres per frame of the scene."""
    import numpy as np
    result, notes = [], []
    for row in found:
        name, way = tips(row)
        a, b = row["before"], row["frame"]
        speed = np.linalg.norm(np.diff(way, axis=0), axis=1)*30.
        into, best = float(speed[b-1]), int(speed[a:b].argmax())+a
        after = b+row["pause"]
        left = float(speed[min(after, len(speed)-1)]) if after < len(speed) else 0.
        line = dict(frame=b, part=name, kind=row["kind"], speedMetresPerSecond=round(into, 1), fastestFrame=best+1, fastestMetresPerSecond=round(float(speed[best]), 1),
                    pauseFrames=row["pause"], goesOnMetresPerSecond=round(left, 1), place=way[b].round(3).tolist())
        result.append(line)
        if into < SLOW*speed[best] and speed[best] > 1.:
            notes.append(f"The blow at frame {b} lands with {into:.1f} m/s, and {name} was fastest at frame {best+1} with {speed[best]:.1f}. It has spent itself before it meets the target. "
                         f"Give the pose before it a place farther back, on one line with the target, or take out a pose between that and frame {b}.")
        elif into < (3. if name in PARTS else 6.):
            notes.append(f"The blow at frame {b} lands with {into:.1f} m/s, which is a touch. A punch has 6 to 9, a kick 10 or more, the tip of a blade 20 or more. Let it come from farther back or in fewer frames than {b-a}.")
        if row["pause"] == 0 and row["kind"] == "through" and left < .25*into:
            notes.append(f"The blow at frame {b} should go through, but {name} has only {left:.1f} m/s after it, because the next pose is near or asks for another direction. "
                         "Let the next pose lie farther on in the direction of the blow, or write stop.")
        if not math.isfinite(into):
            raise ValueError("A blow has no speed")
    return result, notes
