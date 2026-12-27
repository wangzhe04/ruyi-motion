"""Things in hands and in the air, as far as the server has to know them: who takes what from whom, and what may be thrown. Nothing here
loads the solver, because a server that admits a request must answer at once."""


def _number(low, high, kind="number", **more):
    return dict(type=kind, minimum=low, maximum=high, **more)


_XYZ = dict(type="array", minItems=3, maxItems=3, items=_number(-1000, 1000))
SCHEMA = dict(type="object", additionalProperties=False, required=["startFrame"], properties=dict(
    startFrame=_number(0, 100000, "integer", description="The frame in which it is let go, the endFrame of the hold before it."),
    endFrame=_number(1, 100000, "integer", description="The frame in which it arrives, at `to` or in the hand whose hold starts then: the engine finds the throw that brings it there. Leave it out and "
                     "it flies on with the speed that the hand gives it, falls, bounces and comes to rest."),
    to=dict(_XYZ, description="[x,y,z] metres where its origin is at endFrame. Not for a catch: the hold that starts at endFrame says who catches it, and the pose there where that hand is."),
    velocity=dict(_XYZ, description="[x,y,z] metres per second at the start, for a thing that nobody throws."),
    turning=dict(type="string", enum=["hand", "along", "still"], description="hand (default): it goes on turning as the hand turned it. along: its points stay in line with the flight, as a spear, an arrow or a paper plane. still: it keeps its attitude."),
    spinDegreesPerSecond=_number(-3600, 3600, description="Turns about spinAxis instead, as a knife or an axe."),
    spinAxis=dict(_XYZ, description="Axis of the spin in the axes of the thing. Default [1,0,0]."),
    gravity=_number(0, 30, description="Metres per second squared. Default 9.81. Less for a balloon or a leaf."),
    stick=dict(type="boolean", description="It sticks where it arrives. A long one shivers for a moment."),
    bounce=_number(0, .95, description="Share of its speed that it keeps when it hits the floor, the top of an obstacle or, at `to`, a wall. Default 0.35. A ball has 0.6 to 0.8, a sandbag 0."),
    radiusMetres=_number(0, 5, description="From its origin down to its underside. Default from its boxes in obstacles, else 0.04.")))
DESCRIPTION = ("Thrown, tossed, dropped or caught. Between two holds or after the last one, up to 8. Gravity decides the path. The hand that throws takes the speed of the flight at the release by itself, if its next pose lies on in that "
               "direction: give that pose 2 or 3 frames later. head.lookAt may be the name of the thing.")


def validate(args, frames):
    """Refuse flights that nobody can fly."""
    for i, row in enumerate(args.get("objects", ())):
        flights, held, where = row.get("flights", ()), row.get("held", ()), f"objects[{i}].flights"
        for j, flight in enumerate(flights):
            at, a, b = f"{where}[{j}]", flight["startFrame"], flight.get("endFrame")
            if frames is not None and max(a, b or 0) > frames-1:
                raise ValueError(f"{at} goes to frame {max(a, b or 0)}, the clip ends at {frames-1}.")
            if b is not None and b-a < 2:
                raise ValueError(f"{at} is {b-a} frames long. A flight takes 2 frames at least. Half a metre up and down takes 19.")
            if j and a < flights[j-1].get("endFrame", flights[j-1]["startFrame"]+1):
                raise ValueError(f"{at} starts at frame {a}, before the flight before it is over. Write them in the order of their frames.")
            holder = next((hold for hold in held if hold["startFrame"] <= a < hold["endFrame"]), None)
            if holder:
                raise ValueError(f"{at} starts at frame {a}, but {holder['joint']} holds {row['name']!r} up to frame {holder['endFrame']-1}. End the hold at frame {a}: endFrame is the first frame without it.")
            catch = next((hold for hold in held if hold["startFrame"] == b), None) if b is not None else None
            if b is not None and any(a < hold["startFrame"] < b for hold in held):
                raise ValueError(f"{at} ends at frame {b}, but {row['name']!r} is held again before that. End the flight where that hold starts.")
            if b is not None and "to" not in flight and "velocity" not in flight and not catch:
                raise ValueError(f"{at} ends at frame {b}, but nothing says where. Write to, or let a hold start at frame {b} for a catch. Without endFrame it flies on as it is thrown.")
            if "to" in flight and b is None:
                raise ValueError(f"{at}.to needs endFrame, the frame in which it is there. The hand that takes it or the target decides how long the flight is.")
            if "to" in flight and "velocity" in flight:
                raise ValueError(f"{at} takes to or velocity, not both.")
            if any(a <= key["frame"] < (b or 10**9) for key in row.get("keys", ())):
                raise ValueError(f"{where[:-8]}.keys place {row['name']!r} during its flight from frame {a} on. Take these keys out, gravity decides the path.")

        if flights and (late := next((key["frame"] for key in row.get("keys", ()) if key["frame"] > min(e["startFrame"] for e in (*held, *flights))), None)) is not None:
            raise ValueError(f"objects[{i}].keys has frame {late}, after {row['name']!r} was taken or thrown for the first time. Then only holds and flights move it.")


def uses(args, side):
    """The objects that this hand is placed on or touches, each with the last frame of it."""
    return ({(row[side+"Hand"].get("space"), row["frame"]) for row in args["poses"] if side+"Hand" in row}
            | {(c.get("object"), c["endFrame"]-1) for c in args.get("contacts", ()) if c["joint"] == side+"-hand"}
            | {(place, row["frame"]) for row in args["poses"] for part, _, place in (v.partition("@") for v in row.get("support", ())) if part == side+"-hand"})


def waits(args, side, other):
    """This hand goes onto a thing that the other one, or itself, has moved by then. Gives these holds."""
    return [(hold["startFrame"], hold["endFrame"], name, frame) for name, frame in uses(args, side) for row in args.get("objects", ()) if row["name"] == name
            for hold in row.get("held", ()) if hold["joint"] == other+"-hand" and hold["startFrame"] < frame]


def home_of(row):
    """Where an object stands at 0 degrees in its first place, the frame in which its boxes are written."""
    import numpy as np
    first = min((e["startFrame"] for e in (*row.get("held", ()), *row.get("flights", ()))), default=float("inf"))
    return np.array(next((key["position"] for key in row.get("keys", ()) if "position" in key and key["frame"] <= first),
                         row.get("origin", (0., 0., 0.))), float)
