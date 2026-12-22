"""Kits in a scene: one car, door or bench that several people use, each written as if it stood at the origin. Admission code, standard library only.

Every performer who uses a kit writes poses as in motion_keyframe with that kit. The engine puts them where the kit stands, on the
side that it has, and a door follows the hands of everybody who is on it.
"""
from copy import deepcopy

import motion_drive
import motion_fit
import motion_kit
import motion_kits
import motion_mirror

BOTH = dict(type="string", enum=["both"], description="Only in a scene, instead of side: a vehicle that people use on both sides. It becomes the kits `left` and `right` "
            "(`car-left`, `car-right` with the name car), where left has the driver's seat unless steering says right. position and yawDegrees are those of its left side.")
# What the two halves of one car would both bring along.
FAR = {"far-seat", "far-seat-back", "far-door"}
SHARED = {"floor", "roof", "console", "dashboard", "bonnet"}


def schema():
    """`kits` as in motion_keyframe, and a car that is used on both sides."""
    rows = deepcopy(motion_kit.KITS)
    rows["items"]["properties"]["sides"] = BOTH
    return rows


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def halves(spec):
    """One kit for each side of a vehicle. The solids in its middle belong to the left one."""
    if "sides" not in spec:
        return [spec]
    _require("side" not in spec, "kits: write side or sides, not both.")
    _require(motion_kits.PRESETS[spec["preset"]]["kind"] == "vehicle", f"kits: sides is for vehicles. A {spec['preset']} takes side.")
    plain, name, rows = {k: v for k, v in spec.items() if k not in ("sides", "without", "name")}, spec.get("name"), []
    for side in motion_kit.SIDES:
        row = dict(plain, side=side, name=f"{name}-{side}" if name else side)
        built = motion_kit.Kit(row)
        if side == "right":
            row["position"] = [round(v, 6) for v in rows[0][1].place([-built.measures["width"], 0., 0.])]
        known = {solid["name"] for solid in built.solids}
        out = known & {*FAR, *spec.get("without", ()), *(SHARED if side == "right" else ())}
        rows.append((dict(row, without=sorted(out)) if out else row, built))
    return [row for row, _ in rows]


class Use:
    """One performer with the kit that this person uses, both seen from there: the thing at the origin."""

    def __init__(self, name, spec, kit):
        self.name, self.spec, self.kit = name, spec, motion_kit.Kit(kit)
        self.mirror = spec.get("mirror", False)
        where = f"performers.{name}"
        _require("place" not in spec, f"{where} uses the kit {self.kit.name!r}, which says where this person's origin is. Leave place out, or write poses without kit.")
        _require(not self.mirror or self.kit.side == "right", f"{where}.mirror turns poses for the left side of a thing into poses for the right side, but the kit {self.kit.name!r} is used on its left side.")
        own = motion_fit.canonical(kit) if self.mirror else {k: v for k, v in kit.items() if k not in ("position", "yawDegrees")}
        own.pop("name", None)
        # Its solids stay behind. Only places and parts are asked for here.
        self.scene = motion_kit.Scene(dict(kits=[{k: v for k, v in own.items() if k != "without"}], characterScale=spec.get("characterScale", 1.)))
        self.own = self.scene.kits[0]
        # Looks at people and things of the scene are not places of the kit.
        poses, self.kept = deepcopy(spec["poses"]), {}
        for i, pose in enumerate(poses):
            look = pose.get("head", {}).get("lookAt")
            if isinstance(look, str) and look not in self.scene.anchors:
                self.kept[pose["frame"]] = pose.pop("head")
        asked = dict(poses=poses, contacts=spec.get("contacts", ()))
        try:
            if self.mirror:
                # Poses of a driver on the seat beside: no steering wheel there and no pedals.
                motion_fit.without_missing(asked, self.scene, {})
            self.poses, on = motion_kit.poses(asked, self.scene)
            self.contacts = [dict(row) for row in (*asked["contacts"], *motion_kit.touching(asked, on))]
            self.poses = motion_kit._reaching(self.poses, on, self.contacts, self.scene)
        except ValueError as exc:
            text = str(exc)
            raise ValueError(f"performers.{name}.{text}" if text.startswith("poses") else f"performers.{name}: {text}") from None

    def windows(self, part):
        return motion_drive.touches(dict(name=part), self.poses, self.contacts)

    def finished(self, doors, kits):
        """The performer with numbers only, in the words of the scene."""
        rows = motion_kit.looks(dict(), self.poses, self.scene, lambda name, frame, local: motion_drive.at(doors, name, frame, local))
        plain = dict(poses=rows, contacts=self.contacts, **{k: self.spec[k] for k in ("offsets", "chains") if k in self.spec})
        if self.mirror:
            plain = motion_mirror.request(plain)
        solids = {kit.name: {row["name"] for row in kit.solids} | set(kit.parts) for kit in kits}

        def called(name):
            if name in solids[self.kit.name]:
                return self.kit.called(name)
            # The middle of a car belongs to its other half.
            return next((kit.called(name) for kit in kits if name in solids[kit.name] and kit.name.rpartition("-")[0] == self.kit.name.rpartition("-")[0]), name)
        for pose in plain["poses"]:
            for key in motion_fit.LIMBS:
                limb = pose.get(key, {})
                if limb.get("space") in self.own.parts:
                    limb.update(space=self.kit.called(limb["space"]), position=_turned(limb["position"], self.kit.yaw))
                    if "thumb" in limb:
                        limb["thumb"] = _turned(limb["thumb"], self.kit.yaw)
            if "support" in pose:
                pose["support"] = [part+("@"+called(place) if place else "") for part, _, place in (text.partition("@") for text in pose["support"])]
            if pose["frame"] in self.kept:
                pose["head"] = self.kept[pose["frame"]]
        contacts = [dict(row, object=self.kit.called(row["object"])) if row.get("object") in self.own.parts else row for row in plain["contacts"]]
        spec = {**{k: v for k, v in self.spec.items() if k not in ("kit", "mirror", "contacts")}, **{k: plain[k] for k in ("offsets", "chains") if k in plain}}
        return dict(spec, poses=plain["poses"], place=dict(position=self.kit.at, yawDegrees=self.kit.yaw), **(
            {"contacts": sorted(contacts, key=lambda row: (row["startFrame"], row["joint"]))} if contacts else {}))


def _turned(v, yaw):
    return [round(x, 6) for x in motion_kit._turned(v, yaw)]


def moving(kit, name, asked, users, frames):
    """One door of a kit as a thing of the scene, and as the people on it know it. It follows every hand that is on it."""
    one = users[0].own if users else motion_kit.Kit({k: v for k, v in kit.spec.items() if k not in ("position", "yawDegrees", "name", "without")})
    row = one.part(name)
    _require(not {"origin", "axis", "points", "held"} & asked.keys(), f"objects {kit.called(name)!r} is a part of a kit, which says where it is. Give only drive or keys.")
    row.update({k: v for k, v in asked.items() if k in ("keys", "drive")}, mechanism={**row["mechanism"], **asked.get("mechanism", {})})
    # Whoever takes hold of it first braces against it. The others count as hands on it.
    first = min((user for user in users if user.windows(name)), key=lambda user: user.windows(name)[0], default=None)
    others = [dict(joint="left-hand", object=name, startFrame=a, endFrame=b) for user in users if user is not first for a, b in user.windows(name)]
    try:
        own = motion_drive.expand([row], first.poses if first else [], [*(first.contacts if first else ()), *others], frames)["objects"][0]
    except ValueError as exc:
        raise ValueError(str(exc).replace(f"objects {name!r}", f"objects {kit.called(name)!r}")) from None
    there = kit.part(name)
    there["mechanism"] = {**own["mechanism"], **({"path": there["mechanism"]["path"]} if "path" in there["mechanism"] else {})}
    if own["mechanism"].get("kind") == "slider":
        away = lambda place: [a-b for a, b in zip(place, own["origin"])]  # noqa: E731
        flip = lambda v: [v[0]*(kit.sign*one.sign), *v[1:]]  # noqa: E731
        there["keys"] = [dict(key, position=[round(a+b, 5) for a, b in zip(there["origin"], motion_kit._turned(flip(away(key["position"])), kit.yaw))]) if "position" in key else key for key in own["keys"]]
    else:
        there["keys"] = own["keys"]
    return there, own


def expand(args):
    """The scene without kits: numbers instead of names, solids in obstacles, doors with a key per frame in objects."""
    named = [name for name, spec in args["performers"].items() if {"kit", "mirror"} & spec.keys()]
    if "kits" not in args:
        _require(not named, f"performers.{', '.join(named)} has kit or mirror, but the scene has no kits. Add kits, for example [{{\"preset\": \"sedan\", \"sides\": \"both\"}}].")
        return args
    specs = [row for spec in args["kits"] for row in halves(spec)]
    kits = [motion_kit.Kit(spec) for spec in specs]
    names = [kit.name for kit in kits]
    _require(len(set(names)) == len(names), "kits: give every kit but one its own name, performers then choose one with kit.")
    users, people, brought = [], dict(args["performers"]), set()
    for name, spec in people.items():
        if "source" in spec or "poses" not in spec:
            if "kit" in spec:
                people[name] = taken(name, spec, kits)
                brought.add(spec["kit"])
            continue
        chosen = spec.get("kit", names[0] if len(names) == 1 and _speaks(spec) else None)
        if chosen is None:
            _require(not _speaks(spec), f"performers.{name} names places of a kit. Write which one this person uses: kit is one of {', '.join(map(repr, names))}.")
            continue
        _require(chosen in names, f"performers.{name}.kit is {chosen!r}. The kits are {', '.join(map(repr, names))}.")
        users.append(Use(name, spec, specs[names.index(chosen)]))
    frames = args.get("frames") or max((pose["frame"]+1 for spec in people.values() for pose in spec.get("poses", ())), default=2)
    asked, things, own = {row["name"]: row for row in args.get("objects", ())}, [], {}
    for kit in kits:
        mine = [user for user in users if user.kit.name == kit.name]
        _require(not mine or kit.name not in brought, f"kits: {kit.name!r} is used by a finished take, which brings its door along, and by poses. Give one of them another kit.")
        for name in kit.parts:
            if kit.name in brought:
                _require(kit.called(name) not in asked, f"objects {kit.called(name)!r} comes along with the finished take that uses this kit. Leave it out.")
                continue
            there, here = moving(kit, name, asked.pop(kit.called(name), {}), mine, frames)
            things.append(there)
            own.setdefault(kit.name, []).append(here)
    for user in users:
        people[user.name] = user.finished(own.get(user.kit.name, ()), kits)
    solids = [kit.solid(row) for kit in kits for row in kit.solids if not (kit.name in brought and "object" in row)]
    twice = sorted({row["name"] for row in args.get("obstacles", ())} & {row["name"] for row in solids})
    _require(not twice, f"obstacles: {', '.join(twice)} belongs to a kit already. Use another name, or leave it out of the kit with without.")
    result = {k: v for k, v in args.items() if k not in ("kits", "objects", "obstacles")}
    things, solids = [*things, *asked.values()], [*solids, *args.get("obstacles", ())]
    return dict(result, performers=people, **({"objects": things} if things else {}), **({"obstacles": solids} if solids else {}))


def taken(name, spec, kits):
    """A finished take that was made with this kind of thing at the origin, where that thing stands in the scene. Its door comes along."""
    kit = next((kit for kit in kits if kit.name == spec["kit"]), None)
    _require(kit, f"performers.{name}.kit is {spec['kit']!r}. The kits are {', '.join(repr(kit.name) for kit in kits)}.")
    _require("place" not in spec, f"performers.{name} uses the kit {kit.name!r}, which says where this take goes. Leave place out.")
    _require("mirror" not in spec, f"performers.{name}.mirror is for poses. Make a take for the other side with motion_fit and the kit's side.")
    return dict({k: v for k, v in spec.items() if k != "kit"}, place=dict(position=kit.at, yawDegrees=kit.yaw))


def _speaks(spec):
    """Does this performer name places of a kit?"""
    for pose in spec["poses"]:
        for key in (*motion_fit.LIMBS, "pelvis"):
            row = pose.get(key) or {}
            if "anchor" in row or any(isinstance(v, str) for v in row.get("position", ())):
                return True
    return False
