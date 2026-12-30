"""A kit describes a thing apart from the performance: named places, solids and moving parts of a car, a door, a chair, a ladder.

Poses that are written against those names fit the next thing of the same kind. `expand` turns such a request into the plain one
that the solver, the reports and every other reader know. Admission code, standard library only.

The axes of a kit are the same for every thing: x points away from it on the side that is used, y up from the floor, z to its
front. A kit whose right side is used is the mirror image, so its x points to -X of the scene.
"""
import copy
import math
import re

import motion_drive
import motion_kits
import motion_readback
import motion_solids
from motion_kits import GRIPS

SIT = .125                                    # metres of the pelvis joint above an unloaded cushion that carries the body
FLESH, FLAT = .006, .014                      # metres from the centre of the palm to the skin: around a bar, and with the ball of the thumb on a plate
OPEN_HAND = dict(shape="relaxed", thumb=.1, index=.12, middle=.14, ring=.16, pinky=.18)
NAME = "^[a-z][a-z0-9-]{0,31}$"
_WORD = r"[a-z][a-z0-9]*(?:-[a-z][a-z0-9]*)*(?:\.[xyz])?"
_TERM = re.compile(rf"\s*([+-]?)\s*(?:(\d+(?:\.\d*)?|\.\d+)(?:\s*\*\s*({_WORD}))?|({_WORD}))\s*")
TEXT = dict(type="string", minLength=1, maxLength=80)
_POINT = dict(type="array", minItems=3, maxItems=3, items=dict(type="number", minimum=-1000, maximum=1000))
PLACE = dict(type="array", minItems=3, maxItems=3, items=dict(anyOf=[dict(type="number", minimum=-1000, maximum=1000), TEXT]),
             description="[x,y,z] metres of the scene. With kits a component may be a sum of named places instead: [\"sill+0.3\", \"ground\", \"seat-0.1\"]. "
                         "Then all three count in the axes of the kit: x away from the used side, y up from its floor, z to its front.")
ANCHOR = dict(type="string", minLength=1, maxLength=65, description="A named place of a kit instead of position: handle-outside, pull, wheel-left, seat... "
              "It brings space, thumb, palm and fingers along, what is written beside it wins. Two poses in a row on the same place also make the contact.")
OFFSET = dict(_POINT, description="Only with anchor: metres beside it in the axes of the kit, x away from it, y up, z to its front.")
HOVER = dict(type="number", minimum=0, maximum=.5, description="Only with anchor: metres in front of it instead of on it: a hand on its way, .06 just before it closes.")
SIDES = "left", "right"
ENGINES = {
    # How [x, y, z] of an engine becomes [left, up, front] in metres.
    "gltf": lambda x, y, z: (x, y, z), "unity": lambda x, y, z: (-x, y, z), "godot": lambda x, y, z: (-x, y, -z),
    "blender": lambda x, y, z: (x, z, -y), "unreal": lambda x, y, z: (-y/100, z/100, x/100)}


def _row(required=(), description=None, **properties):
    return dict(type="object", additionalProperties=False, properties=properties, **(dict(required=list(required)) if required else {}),
                **(dict(description=description) if description else {}))


KITS = dict(type="array", minItems=1, maxItems=4, description='Use motion_guide {"kit":"suv"} for places and measures. 用 kit 查点位和尺寸。 '
            "Use a place as an anchor or in position. The engine adds solids to obstacles and moving parts to objects. "
            "Use motion_fit to adapt the poses to another kit.",
            items=_row(
                ["preset"], preset=dict(type="string", enum=sorted(motion_kits.PRESETS), description="The nearest kind. Everything can be changed with measures. "
                                        "custom is empty: give anchors, parts and solids."),
                name=dict(type="string", pattern=NAME, description="Prefix of its places and parts, name-door. Only needed for a second kit."),
                side=dict(type="string", enum=list(SIDES), description="Side of the thing that is used, seen by somebody who faces its front. Default left: the "
                          "driver of a left-hand-drive car. The hinge of a house door."),
                row=dict(type="string", enum=["front", "rear"], description="Seat row of a vehicle. Default front."),
                steering=dict(type="string", enum=list(SIDES), description="Which side the steering wheel is on. Default left. A used seat without it is a passenger seat."),
                measures=dict(type="object", maxProperties=48, additionalProperties=dict(type="number", minimum=-10, maximum=10000),
                              description="Real sizes in metres, heights above the floor: seatHeight, sillHeight, roofEdgeHeight, doorLength, handleHeight ... What is "
                              "left out follows the preset. A wrong name answers with the list."),
                anchors=dict(type="object", maxProperties=32, propertyNames=dict(pattern=NAME), additionalProperties=_row(
                    (), position=_POINT, part=dict(type="string", pattern=NAME), grip=dict(type="string", enum=sorted(GRIPS)),
                    thumb=_POINT, palm=dict(_POINT, description="Where the palm looks there. A flat hand looks against out."),
                    thick=dict(type="number", minimum=0, maximum=.1, description="Radius of the bar that the hand closes around. position is its middle."), out=dict(_POINT, description="Direction away from the surface, where a hand comes from."), yawDegrees=dict(type="number"),
                    pitchDegrees=dict(type="number")), description="Move a named place or add one, in the axes of the kit with its moving parts closed."),
                parts=dict(type="array", minItems=1, maxItems=6, description="Moving parts of a custom kit.", items=_row(
                    ["name", "origin"], name=dict(type="string", pattern=NAME), origin=_POINT, axis=_POINT, mechanism=dict(type="object"))),
                solids=dict(type="array", minItems=1, maxItems=24, items=dict(type="object"), description="More solids, as rows of obstacles in the axes of the kit. "
                            "object is the name of one of its parts."),
                without=dict(type="array", maxItems=24, items=dict(type="string", minLength=1, maxLength=40), description="Names of solids to leave out."),
                sockets=_row(["points"], points=dict(type="array", minItems=2, maxItems=48, items=_row(
                    ["name", "position"], name=dict(type="string", minLength=1, maxLength=60), position=_POINT)),
                    engine=dict(type="string", enum=sorted(ENGINES), description="Whose axes and units the numbers have, the thing pointing ahead there. Default gltf: "
                                "metres, y up, front +Z, left +X."),
                    description="Places measured on the real model in the game engine: empties or sockets, closed doors, in the space of the model. Names as the "
                                "anchors (ground, seat, sill, handle-outside, pull, hinge, door-edge, wheel, wheel-top, roof-edge, floor ...). At least two, better "
                                "seat, sill, handle-outside, hinge, roof-edge, wheel and ground. The rest follows the preset."),
                position=dict(_POINT, description="Where its origin stands in the scene: on the floor, beside the seat at the outer skin of a car, in the middle of a doorway. Default [0,0,0]."),
                yawDegrees=dict(type="number", minimum=-720, maximum=720, description="Where its front points. Default 0, +Z.")))


def _held_to(schema, value, where):
    """What is written inside a kit follows the same rules as beside it."""
    from jsonschema import ValidationError, validate
    try:
        validate(value, schema)
    except ValidationError as error:
        from motion_keys import explain
        raise ValueError(f"{where}: {explain(error)}") from None


def _require(condition, message):
    if not condition:
        raise ValueError(message)


# ---------------------------------------------------------------- one thing

class Kit:
    """One resolved thing: its places, solids and parts in kit axes, and where it stands in the scene."""

    def __init__(self, spec, size=1.):
        self.spec, self.size = spec, size
        self.name, self.side = spec.get("name", ""), spec.get("side", "left")
        self.sign = 1. if self.side == "left" else -1.
        self.at, self.yaw = [float(v) for v in spec.get("position", (0., 0., 0.))], float(spec.get("yawDegrees", 0.))
        self.kind = motion_kits.PRESETS[spec["preset"]]["kind"]
        self.measures, exact, given = _measured(spec)
        built = motion_kits.BUILDERS[self.kind](self.measures, dict(spec, size=size, given=given))
        self.anchors, self.parts, self.solids = built["anchors"], built["parts"], built["solids"]
        self._change(spec, exact)
        self._sound()

    def _sound(self):
        """Sizes that nobody can build are told with the measures they come from, not with a crash of the solver. Its own rows have to be sound as well."""
        import motion_drive
        import motion_solids
        told = ", ".join(f"{key} {value:g}" for key, value in self.spec.get("measures", {}).items())
        own = {row["name"] for key in ("parts", "solids") for row in self.spec.get(key, ())}
        where = lambda what, name: f"kits.{what} {name!r}" if name in own else f"kits.measures: with {told or 'these sizes'}, {name!r} of the {self.spec['preset']}"  # noqa: E731
        for name, row in self.parts.items():
            motion_drive.check(row, where("parts", name))
        for row in self.solids:
            for key, rule in motion_solids.PROPERTIES.items():
                if key in row and "minimum" in rule:
                    _require(rule["minimum"] <= row[key] <= rule["maximum"], f"{where('solids', row['name'])}.{key} is {row[key]:g}, allowed are {rule['minimum']:g} to {rule['maximum']:g}.")
            motion_solids.validate(row, where("solids", row["name"]))

    def _change(self, spec, exact):
        for name, place in exact.items():
            if name in self.anchors:
                self.anchors[name] = dict(self.anchors[name], position=place)
        for name, row in spec.get("anchors", {}).items():
            _require("position" in row or name in self.anchors, f"kits: the anchor {name!r} is new and needs position. {guide_hint(spec['preset'])}")
            self.anchors[name] = {**self.anchors.get(name, dict(grip="flat")), **row}
        for i, row in enumerate(spec.get("parts", ())):
            _held_to(dict(motion_drive.MECHANISM, description=""), row.get("mechanism", {}), f"kits.parts[{i}].mechanism")
            _require(math.hypot(*row.get("axis", (0., 1., 0.))) > 1e-6, f"kits.parts[{i}].axis must not be zero.")
            self.parts[row["name"]] = dict(row)
        for name, row in self.anchors.items():
            _require(row.get("part") is None or row["part"] in self.parts, f"kits: the anchor {name!r} is on part {row.get('part')!r}. "
                     f"Known parts: {', '.join(self.parts) or 'none'}.")
        out = set(spec.get("without", ()))
        _require(out <= {row["name"] for row in self.solids}, f"kits.without: known solids are {', '.join(row['name'] for row in self.solids) or 'none'}.")
        more = spec.get("solids", ())
        for i, row in enumerate(more):
            _held_to(motion_readback.OBSTACLES["items"], row, f"kits.solids[{i}]")
            motion_solids.validate(row, f"kits.solids[{i}]")
            _require(row.get("object") is None or row["object"] in self.parts, f"kits.solids {row['name']!r}: object must be one of {', '.join(self.parts) or 'no parts'}.")
        names = {row["name"] for row in more}
        self.solids = [row for row in self.solids if row["name"] not in out | names]+[dict(row) for row in more]

    # ---- into the scene

    def called(self, name):
        return f"{self.name}-{name}" if self.name else name

    def way(self, v):
        """A direction of the kit in the scene."""
        x, y, z = v[0]*self.sign, v[1], v[2]
        c, s = math.cos(math.radians(self.yaw)), math.sin(math.radians(self.yaw))
        return [c*x+s*z, y, c*z-s*x]

    def place(self, v):
        return [a+b for a, b in zip(self.at, self.way(v))]

    def solid(self, row):
        """A row of obstacles in the scene."""
        row = copy.deepcopy(row)
        for key in ("from", "to", "center"):
            if key in row:
                row[key] = _short(self.place(row[key]))
        if "points" in row:
            row["points"] = [_short(self.place(p)) for p in row["points"]]
        if "axis" in row:
            row["axis"] = _short(self.way(row["axis"]))
        if "boxMin" in row:
            a, b = row["boxMin"], row["boxMax"]
            middle, half = [(x+y)/2 for x, y in zip(a, b)], [(y-x)/2 for x, y in zip(a, b)]
            pitch, yaw, roll = row.pop("turn", (0., 0., 0.))
            facing, middle = self.yaw+yaw*self.sign, self.place(middle)
            if not pitch and not roll and abs(facing/90-round(facing/90)) < 1e-9:
                half, facing = (half if round(facing/90) % 2 == 0 else half[::-1]), 0.
            row["boxMin"], row["boxMax"] = (_short([m+k*h for m, h in zip(middle, half)]) for k in (-1, 1))
            if pitch or roll or facing:
                row["turn"] = _short([pitch, facing, roll*self.sign])
        if "object" in row:
            row["object"] = self.called(row["object"])
        return dict(row, name=self.called(row["name"]))

    def part(self, name):
        """A moving part as a row of objects, closed."""
        row = self.parts[name]
        axis = [v*(-1. if self.sign < 0 else 1.) for v in _mirrored(row.get("axis", (0., 1., 0.)), self.sign)]
        mechanism = dict(row.get("mechanism", {}))
        slides = mechanism.get("kind") == "slider"
        way = self.way(row.get("axis", (0., 0., 1.))) if slides else _turned(axis, self.yaw)
        if "path" in mechanism:
            mechanism["path"] = [_short(self.way(p)) for p in mechanism["path"]]
        return dict(name=self.called(name), origin=_short(self.place(row["origin"])), axis=_short(way), mechanism=mechanism)


def _short(v):
    return [round(float(x), 6)+0. for x in v]


def _mirrored(axis, sign):
    """The axis about which a mirrored thing turns by the same number of degrees."""
    return list(axis) if sign > 0 else [-axis[0], axis[1], axis[2]]


def _turned(v, yaw):
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return [c*v[0]+s*v[2], v[1], c*v[2]-s*v[0]]


def guide_hint(preset):
    return f'查点位和尺寸。See motion_guide {{"kit":"{preset}"}}.'


def guide(name):
    """The same anchors and defaults as a request with just this preset, before moving any parts."""
    if name == "truck":
        return dict(guide("pickup"), note='For a light truck use preset "pickup". Measure a larger cab separately.')
    presets = motion_kits.PRESETS
    preset = name if name in presets else next((p for p, row in presets.items() if row["kind"] == name and not row["measures"]), None)
    if preset is None:
        choices = sorted(set(presets) | set(motion_kits.DEFAULTS))
        raise ValueError(f"kit {name!r} is unknown. Choose a preset or kind. 请选择预设或类别。 {', '.join(choices)}.")
    kit = Kit(dict(preset=preset))
    places = {}
    for key, row in kit.anchors.items():
        grip = row["grip"]
        use = {"look": "look", "tread": "step", "pedal": "step pedal", "flat": "palm"}.get(grip, "grip "+grip)
        if key == "seat":
            use = "seat pelvis"
        elif key in ("seat-approach", "seat-stand", "seat-lower"):
            use = "pelvis"
        elif key == "ground":
            use = "step"
        places[key] = [row["position"], use]
        if "part" in row:
            places[key].append(row["part"])
    units = dict(default="metres")
    if any(k.endswith("Degrees") for k in kit.measures):
        units["*Degrees"] = "degrees"
    if "doorKilograms" in kit.measures:
        units["doorKilograms"] = "kg"
    if "rungs" in kit.measures:
        units["rungs"] = "count"
    for key in ("frame", "flap", "grab", "slides", "tail", "toward", "armrests"):
        if key in kit.measures:
            units[key] = "0/1"
    side = "Facing +z, +x points left for side=left (default), right for side=right. +x 朝所选侧，默认左侧。"
    axes = "Kit metres [x out, y up, z forward]. 局部坐标，米，向外、向上、向前。"
    if kit.kind == "vehicle":
        side += " Front row, steering=left. Wheel and pedals at driver seat only. 前排左舵，仅驾驶位有方向盘和踏板。"
        axes += " Origin at ground level by seat, on outer skin. 原点在座位旁车身外沿的地面上。"
    elif kit.kind in ("door", "cabinet"):
        side += " Hinge on this side. 铰链在所选侧。"
    if kit.kind in ("cabinet", "drawer"):
        axes += " Front faces -z, +z goes in. 正面朝 -z，+z 向里。"
    answer = dict(preset=preset, kind=kit.kind, side=side, axes=axes,
                  placesFormat="[position, use, moving part if any] at rest. 静止时的位置、用途、活动部件（如有）。",
                  places=places, measures=kit.measures, units=units)
    if kit.kind == "chair" and "seat-approach" in kit.anchors:
        import motion_rules
        import motion_seat_approach
        answer["axes"] += " Front faces +z, back at -z. 椅面朝 +z，椅背在 -z。"
        answer["seatApproach"] = motion_seat_approach.guide(preset)
        if motion_rules.rule() >= 40:
            answer["seatCheck"] = ("Use taskChecks.seats with solid, startFrame and endFrame to check pelvic skin on the seat. "
                                   "poses[].support declares intent only. Check feet and hands after a height change.")
        frame = [row["name"] for row in kit.solids if row.get("kind") == "frame"]
        if frame:
            answer["frameSolids"] = frame
            answer["frameNote"] = ("Included by default. Use without for a suspended seat. Custom kit solids or obstacles "
                                   "under the seat may replace the frame. Use poses[].support for pelvis@seat.")
    return answer


def _measured(spec):
    """The sizes of the preset with what the caller knows better, and places that were measured exactly."""
    preset = motion_kits.PRESETS[spec["preset"]]
    # What one measured point tells of a back door counts from the usual back door, not from the one in front.
    known = {**motion_kits.DEFAULTS[preset["kind"]], **preset["measures"], **(motion_kits.REAR if preset["kind"] == "vehicle" and spec.get("row") == "rear" else {})}
    given, exact = dict(spec.get("measures", {})), {}
    if "sockets" in spec:
        _require(preset["kind"] == "vehicle", "kits.sockets are read for vehicles. For other things write them as anchors.")
        read, exact = _sockets(spec["sockets"], known, spec.get("side", "left"), spec["preset"])
        given = {**read, **given}
    wrong = sorted(set(given)-set(known))
    if wrong:
        fields = ", ".join(sorted(known)) or "no measures"
        raise ValueError(f"kits.measures: unknown {', '.join(wrong)[:48]}. A {preset['kind']} has {fields}. {guide_hint(spec['preset'])}")
    result = {**known, **given}
    if hasattr(motion_kits, "check_"+preset["kind"]):
        problem = getattr(motion_kits, "check_"+preset["kind"])(result)
        _require(problem is None, f"kits.measures: {problem}")
    return result, exact, given


ALIASES = {"handle": "handle-outside", "outside-handle": "handle-outside", "door-handle": "handle-outside", "inside-handle": "pull", "door-pull": "pull",
           "armrest": "pull", "steering-wheel": "wheel", "wheel-center": "wheel", "wheel-centre": "wheel", "roof": "roof-edge", "door-hinge": "hinge",
           "hip": "seat", "hip-point": "seat", "h-point": "seat", "cushion": "seat", "running-board": "step", "door-rear-edge": "door-edge", "floor-heel": "floor",
           "pedals": "pedal-gas", "accelerator": "pedal-gas", "brake": "pedal-brake"}


def _sockets(row, known, side, preset):
    """Sizes and exact places from points that somebody measured on the model."""
    turn, points = ENGINES[row.get("engine", "gltf")], {}
    for point in row["points"]:
        name = re.sub(r"[^a-z0-9]+", "-", point["name"].lower()).strip("-")
        name = re.sub(r"^(socket|anchor|empty|snap)-|-(socket|anchor|l|r|fl|fr|left|right)$", "", name)
        points[ALIASES.get(name, name)] = turn(*point["position"])
    allowed = {"ground", *motion_kits.SOCKETS}
    wrong = sorted(set(points)-allowed)
    _require(not wrong, f"kits.sockets: unknown {', '.join(wrong)[:100]}. Use {', '.join(sorted(allowed))}. {guide_hint(preset)}")
    sign = 1. if side == "left" else -1.
    points = {name: [sign*x, y, z] for name, (x, y, z) in points.items()}
    skin = next((points[name][0]-more for name, more in motion_kits.SKIN.items() if name in points), None)
    _require("seat" in points and skin is not None, "kits.sockets need seat (top of the cushion where one sits) and one of "
             f"{', '.join(motion_kits.SKIN)} to find the axes of the vehicle.")
    floor = points["ground"][1] if "ground" in points else min(0., points["seat"][1]-known["seatHeight"]) if "sill" not in points else 0.
    ahead = points["seat"][2]
    local = {name: [x-skin, y-floor, z-ahead] for name, (x, y, z) in points.items()}
    read = {}
    for name, place in local.items():
        for measure, value in motion_kits.SOCKETS.get(name, lambda p, m: {})(place, {**known, **read}).items():
            read[measure] = round(value, 4)
    exact = {name: _short(place) for name, place in local.items() if name in motion_kits.EXACT}
    return read, exact


# ---------------------------------------------------------------- names in poses

class Scene:
    """All kits of a request and the way from their names to the numbers of the scene."""

    def __init__(self, args):
        size = args.get("characterScale", 1.)
        self.kits = [Kit(spec, size) for spec in args.get("kits", ())]
        if args.get("obstacles"):
            import motion_scene_layout
            for kit in self.kits:
                if (kit.kind == "chair" and not kit.spec.get("solids")
                        and any(row.get("kind") == "frame" for row in kit.solids)
                        and motion_scene_layout.furnished(kit, args["obstacles"])):
                    kit.solids = [row for row in kit.solids if row.get("kind") != "frame"]
        names = [kit.name for kit in self.kits]
        _require(len(set(names)) == len(names), "kits: give every kit but one its own name, its places are then name-place.")
        self.anchors = {kit.called(name): (kit, row) for kit in self.kits for name, row in kit.anchors.items()}

    def hint(self, name):
        matches = [kit for kit in self.kits if kit.name and name.startswith(kit.name+"-")]
        kit = max(matches, key=lambda k: len(k.name)) if matches else next((k for k in self.kits if not k.name), None)
        return guide_hint((kit or self.kits[0]).spec["preset"] if self.kits else "sedan")

    def find(self, name, where):
        if name not in self.anchors:
            near = sorted(self.anchors, key=lambda known: -len(set(known.split("-")) & set(name.split("-"))))
            # Keep whole names and leave room for the guide call in a short refusal.
            near = near[:28]
            while len(", ".join(near)) > 420:
                near.pop()
            known = f"Known: {', '.join(near)}." if near else 'Add kits, for example [{"preset": "sedan"}].'
            raise ValueError(f"{where}: no kit has a place {name!r}. {known} {self.hint(name)}")
        return self.anchors[name]

    def term(self, text, axis, where):
        """The value of a sum like 0.5*sill+0.1 on one axis of the kit, and the kit it speaks of."""
        value, at, kit = 0., 0, None
        while at < len(text):
            found = _TERM.match(text, at)
            _require(found and found.end() > at and (at == 0 or found[1]), f"{where}: cannot read {text!r}. Write a sum of places and metres, "
                     "like \"sill+0.3\" or \"0.5*seat+0.5*sill\".")
            sign, number, factor_of, alone = -1. if found[1] == "-" else 1., found[2], found[3], found[4]
            word = factor_of or alone
            if word:
                name, _, own = word.partition(".")
                owner, row = self.find(name, where)
                _require(kit in (None, owner), f"{where}: {text!r} mixes two kits.")
                kit = owner
                value += sign*float(number or 1.)*row["position"]["xyz".index(own) if own else axis]
            else:
                value += sign*float(number)
            at = found.end()
        return value, kit

    def point(self, value, where):
        """A place of the scene from numbers, or from words in the axes of their kit."""
        if not any(isinstance(v, str) for v in value):
            return list(value)
        rows = [self.term(v, k, f"{where}[{k}]") if isinstance(v, str) else (float(v), None) for k, v in enumerate(value)]
        kits = [kit for _, kit in rows if kit]
        _require(kits and all(kit is kits[0] for kit in kits), f"{where}: name places of one kit.")
        return _short(kits[0].place([v for v, _ in rows]))


def _palm(row, near):
    """Where the palm looks at this place, in the axes of the kit. A flat hand lies on the surface, a grip says it itself or leaves it to the arm."""
    if row.get("palms"):
        return row["palms"][0 if near else 1]
    return row.get("palm") or ([-v for v in row.get("out", (1., 0., 0.))] if row.get("grip", "flat") == "flat" else None)


def _grip(kit, row, hand):
    """How this hand takes hold there: fingers, and where its thumb side or its palm points, in the scene."""
    grip = GRIPS[row.get("grip", "flat")]
    result = dict(fingers=copy.deepcopy(grip["fingers"]))
    # Written for the hand on the used side of a kit whose left side is used. The other hand comes from the other side.
    near = (hand == "leftHand") == (kit.sign > 0)
    thumb = row.get("thumb") or grip.get("thumb")
    if row.get("thumbs"):
        thumb = row["thumbs"][0 if near else 1]
    palm = _palm(row, near)
    if palm:
        result["palm"] = _short(kit.way(palm))
    if thumb and row.get("grip", "flat") != "flat":
        result["thumb"] = _short(kit.way(thumb if near or row.get("thumbs") or not grip.get("flips") else [-v for v in thumb]))
    return result


def _limb(scene, key, spec, where):
    """One hand or foot with the numbers of its anchor."""
    spec = dict(spec)
    name, offset, hover = spec.pop("anchor"), spec.pop("offset", (0., 0., 0.)), spec.pop("hover", 0.)
    _require("position" not in spec and "space" not in spec and "relax" not in spec, f"{where} takes anchor or position, not both. offset moves it beside the anchor.")
    kit, row = scene.find(name, where)
    out = row.get("out", (1., 0., 0.))
    at = [a+b+hover*c/max(1e-9, math.hypot(*out)) for a, b, c in zip(row["position"], offset, out)]
    palm = _palm(row, (key == "leftHand") == (kit.sign > 0)) if key.endswith("Hand") else None
    if palm:
        # The place is the surface, or the middle of a bar. The centre of the palm keeps off by the flesh in between.
        gap = row["thick"]+FLESH if "thick" in row else FLAT if row.get("grip", "flat") == "flat" else 0.
        at = [a-gap*c/max(1e-9, math.hypot(*palm)) for a, c in zip(at, palm)]
    result = {}
    if row.get("part"):
        origin = kit.parts[row["part"]]["origin"]
        result.update(position=_short(kit.way([a-b for a, b in zip(at, origin)])), space=kit.called(row["part"]))
    else:
        result["position"] = _short(kit.place(at))
    if key.endswith("Hand"):
        result.update(_grip(kit, row, key))
        if hover and "fingers" not in spec:
            result["fingers"] = OPEN_HAND.copy()
        if "palm" in spec or "wristDegrees" in spec or "wristSideDegrees" in spec:
            result.pop("thumb", None)
            result.pop("palm", None)
    else:
        if "yawDegrees" in row or row.get("grip") in ("pedal", "tread"):
            result["yawDegrees"] = kit.yaw+kit.sign*row.get("yawDegrees", 0.)
        if "pitchDegrees" in row:
            result["pitchDegrees"] = row["pitchDegrees"]
    return {**result, **spec}


def poses(args, scene):
    """Every pose with numbers instead of names, and which hand is on which place when."""
    rows, on = [], []
    for i, pose in enumerate(args["poses"]):
        pose, where = copy.deepcopy(pose), f"poses[{i}]"
        body = pose.get("pelvis")
        if body and "anchor" in body:
            _require("position" not in body, f"{where}.pelvis takes anchor or position, not both.")
            kit, row = scene.find(body.pop("anchor"), where+".pelvis")
            at = [a+b for a, b in zip(row["position"], body.pop("offset", (0., 0., 0.)))]
            yaw = kit.yaw+kit.sign*row.get("yawDegrees", 0.)
            if row.get("nearHeading") and rows and "yawDegrees" not in body:
                # Both headings face the seat. Join the preceding walk without a redundant
                # revolution and keep the turn to the standing anchor at half a turn.
                last = next((p["pelvis"]["yawDegrees"] for p in reversed(rows) if "yawDegrees" in p.get("pelvis", {})), 0.)
                yaw = min((yaw, 2*kit.yaw-yaw), key=lambda value: abs(value-last))
            pose["pelvis"] = {**dict(position=_short(kit.place(at)), yawDegrees=yaw),
                              **({"pitchDegrees": row["pitchDegrees"]} if "pitchDegrees" in row else {}), **body}
        elif body:
            _beside(body, where+".pelvis")
            if "position" in body:
                body["position"] = scene.point(body["position"], where+".pelvis.position")
        for key in ("leftHand", "rightHand", "leftFoot", "rightFoot"):
            spec = pose.get(key)
            if not isinstance(spec, dict):
                continue
            if "anchor" in spec:
                if key.endswith("Hand") and not spec.get("hover"):
                    on.append((pose["frame"], key, spec["anchor"], tuple(spec.get("offset", (0., 0., 0.))), scene.find(spec["anchor"], where+"."+key)))
                pose[key] = _limb(scene, key, spec, where+"."+key)
            else:
                _beside(spec, where+"."+key)
                if "position" in spec:
                    spec["position"] = scene.point(spec["position"], f"{where}.{key}.position")
        rows.append(pose)
    return rows, on


def looks(args, rows, scene, moved):
    """Gazes at named places. What is on a moving part is looked at where the part is in that frame."""
    for i, pose in enumerate(rows):
        look = pose.get("head", {}).get("lookAt")
        if look is None:
            continue
        where = f"poses[{i}].head.lookAt"
        if isinstance(look, str) and look not in scene.anchors and any(row["name"] == look for row in args.get("objects", ())):
            continue                              # A thing of the request itself. The solver follows it.
        if isinstance(look, str):
            kit, row = scene.find(look, where)
            at = row["position"]
            if row.get("part"):
                origin = kit.parts[row["part"]]["origin"]
                local = kit.way([a-b for a, b in zip(at, origin)])
                pose["head"]["lookAt"] = _short(moved(kit.called(row["part"]), pose["frame"], local))
            else:
                pose["head"]["lookAt"] = _short(kit.place(at))
        else:
            pose["head"]["lookAt"] = scene.point(look, where)
    return rows


def touching(args, on):
    """Windows in which a hand keeps the same named place over several poses. What the request says itself comes first."""
    result, given = [], list(args.get("contacts", ()))
    for key, joint in (("leftHand", "left-hand"), ("rightHand", "right-hand")):
        mine, k = [row for row in on if row[1] == key], 0
        while k < len(mine):
            first = last = k
            # The next pose that speaks of this hand has to name the place again, or it is on its way already.
            says = [pose["frame"] for pose in args["poses"] if key in pose]
            while last+1 < len(mine) and mine[last+1][2:4] == mine[k][2:4] and says.index(mine[last+1][0]) == says.index(mine[last][0])+1:
                last += 1
            a, b = mine[first][0], mine[last][0]+1
            kit, row = mine[k][4]
            if last > first and b >= a+2 and not any(c["joint"] == joint and c["startFrame"] < b and a < c["endFrame"] for c in given):
                result.append(dict(joint=joint, startFrame=a, endFrame=b, toleranceMetres=.02, **({"object": kit.called(row["part"])} if row.get("part") else {})))
            k = last+1
    return result


# ---------------------------------------------------------------- the plain request

def named(args):
    """Does anything in this request still have to be worked out?"""
    return "kits" in args or any("drive" in row for row in args.get("objects", ()))


def positions(args):
    """Expand world xyz shorthand before repeating, mirroring or placing poses."""
    keys = ("pelvis", "leftHand", "rightHand", "leftFoot", "rightFoot")
    poses = args.get("poses", ())
    if "base" not in args and any(isinstance(p.get(k), dict) and "by" in p[k] for p in poses for k in keys):
        raise ValueError("by needs a base clip. Otherwise give an absolute position.")
    if not any(isinstance(p.get(k), list) for p in poses for k in keys):
        return args
    return dict(args, poses=[dict(p, **{k: dict(position=p[k]) for k in keys if isinstance(p.get(k), list)}) for p in poses])


def expand(args):
    """The plain request: numbers instead of names, solids, moving parts with a key per frame. Others come back as they are."""
    args = positions(args)
    if not named(args):
        _unnamed(args)
        return args
    import motion_drive
    scene = Scene(args)
    rows, on = poses(args, scene)
    result = {k: v for k, v in args.items() if k not in ("kits", "poses", "objects", "obstacles", "contacts")}
    contacts = [*args.get("contacts", ()), *touching(args, on)]
    result["poses"] = _reaching(rows, on, contacts, scene)
    objects = _objects(args, scene)
    frames = args.get("frames") or args["poses"][-1]["frame"]+1
    driven = motion_drive.expand(objects, rows, contacts, frames)
    if driven["objects"]:
        result["objects"] = driven["objects"]
    result["poses"] = looks(args, result["poses"], scene, lambda name, frame, local: motion_drive.at(driven["objects"], name, frame, local))
    solids = [kit.solid(row) for kit in scene.kits for row in kit.solids]+list(args.get("obstacles", ()))
    names = [row["name"] for row in solids]
    twice = sorted({name for name in names if names.count(name) > 1})
    _require(not twice, f"obstacles: {', '.join(twice)} belongs to a kit already. Use another name, or leave it out of the kit with without.")
    most = motion_readback.OBSTACLES["maxItems"]
    _require(len(solids) <= most, f"kits: together they have {len(solids)} solids, and a request takes {most}. Leave out what nobody comes near with `without`, or a kit that is only scenery.")
    if solids:
        result["obstacles"] = solids
    if contacts:
        result["contacts"] = sorted(contacts, key=lambda row: (row["startFrame"], row["joint"]))
    _fits(args, result)
    return result


def _fits(args, result):
    """The request that comes out keeps the limits of one that was written by hand, or nobody could send it again."""
    from motion_keys import PROPERTIES
    for key, what, text in (("poses", "key poses", "with those in which a hand opens before it takes something and before it leaves it"),
                            ("objects", "objects", "with the moving parts of the kits"), ("contacts", "contacts", "with the hands that stay on their places")):
        count, most = len(result.get(key, ())), PROPERTIES[key]["maxItems"]
        _require(count <= max(most, len(args.get(key, ()))), f"{key}: {text} there are {count} {what}, and a request takes {most}. Leave some out, or cut the clip in two.")


def _beside(spec, where):
    """offset and hover count from a named place. Beside a position nothing would read them."""
    lost = sorted({"offset", "hover"} & spec.keys()) if "anchor" not in spec else ()
    _require(not lost, f"{where}.{(lost or [''])[0]} is written without an anchor: offset and hover belong to an anchor, a named place of a kit. Add the metres to position instead.")


def _unnamed(args):
    """Names need a kit. Said here, or the solver would stumble over a word."""
    for i, pose in enumerate(args.get("poses", ())):
        for key in ("pelvis", "leftHand", "rightHand", "leftFoot", "rightFoot"):
            spec = pose.get(key) or {}
            _beside(spec, f"poses[{i}].{key}")
            if "anchor" in spec or any(isinstance(v, str) for v in spec.get("position", ())):
                raise ValueError(f"poses[{i}].{key} names a place, but the request has no kits. Add kits, for example [{{\"preset\": \"sedan\"}}].")
        look = (pose.get("head") or {}).get("lookAt")
        if isinstance(look, str) and all(row["name"] != look for row in args.get("objects", ())) or not isinstance(look, str) and any(isinstance(v, str) for v in look or ()):
            raise ValueError(f"poses[{i}].head.lookAt names a place, but the request has no kits.")


def _objects(args, scene):
    """The parts of the kits, each with what the request says about its motion, and the objects of the request itself."""
    asked, rows = {row["name"]: row for row in args.get("objects", ())}, []
    for kit in scene.kits:
        for name in kit.parts:
            row, own = kit.part(name), asked.pop(kit.called(name), {})
            _require(not {"origin", "axis", "points", "held"} & own.keys(), f"objects {row['name']!r} is a part of a kit, which says where it is. Give only drive or keys.")
            rows.append({**row, **{k: v for k, v in own.items() if k in ("keys", "drive")}, "mechanism": {**row["mechanism"], **own.get("mechanism", {})}})
    return rows+[copy.deepcopy(row) for row in asked.values()]


REACH, LEAVE = 4, 4                           # frames in which a hand opens before it closes on something, and after it lets go


def approach(pose, side, contacts):
    """Frames from the open hand added by _reaching to the grip the caller actually wrote. The stored request has only the expanded poses."""
    if pose.get(side+"Hand", {}).get("fingers") == OPEN_HAND and any(
            row["joint"] == side+"-hand" and row["startFrame"] == pose["frame"]+REACH for row in contacts):
        return REACH
    return 0


def _reaching(rows, on, contacts, scene):
    """A hand comes to a handle open and from in front of it, and leaves it the same way. Adds the poses that say so."""
    frames, more, left, met = sorted(row["frame"] for row in rows), {}, {}, {}
    for joint, key in (("left-hand", "leftHand"), ("right-hand", "rightHand")):
        for c in (row for row in contacts if row["joint"] == joint):
            first, last = c["startFrame"], c["endFrame"]-1
            before = max((f for f in frames if f < first), default=first)
            after = min((f for f in frames if f > last), default=last)
            again = any(row["frame"] > last and key in row for row in rows)
            for edge, at, room in ((first, first-REACH, first-before), (last, last+LEAVE, after-last if again else 0)):
                mine = next((row for row in on if row[0] == edge and row[1] == key), None)
                if mine and room >= 2*REACH:
                    gap = mine[4][1].get("room", GRIPS[mine[4][1].get("grip", "flat")].get("room", .05))
                    more.setdefault(at, {})[key] = _limb(scene, key, dict(anchor=mine[2], offset=mine[3], hover=gap), "")
                    (met if edge == first else left).setdefault(key, []).append((edge, at))
    for key, gone in left.items():
        for edge, at in gone:
            # From one thing straight to the next: with little time only the pose before the next one stays. Both would leave the hand a frame or two
            # for the whole way.
            follows = min((hold for hold in met.get(key, ()) if hold[0] > edge), default=None)
            if follows and at < follows[1] and follows[0]-edge <= 2*(REACH+LEAVE) and not any(key in row and edge < row["frame"] < follows[0] for row in rows):
                del more[at][key]
                if not more[at]:
                    del more[at]
    for frame, limbs in more.items():
        near = [next(row for row in order if (row["frame"] < frame) == way) for order, way in ((rows[::-1], True), (rows, False))]
        kept = [part for part in near[0].get("support", ()) if part in near[1].get("support", ())]
        rows = sorted([*rows, dict(frame=frame, **({"support": kept} if "support" in near[0] else {}), **limbs)], key=lambda row: row["frame"])
    return rows
