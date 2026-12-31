"""A take on its stage: the body in metres of the scene, the things around it, who holds or touches what, and the key poses.

The report on interactions and the pictures both read from here, for a key-pose job, a joined or looped take, or any NPZ with a scene.
"""
from functools import cached_property

import numpy as np

import motion_origin
from motion_solids import Placed

FPS = 30


class Stage:
    def __init__(self, tracks, sk, *, size=1., objects=(), obstacles=(), poses=(), contacts=(), moving=None, homes=None, ground=0., args=None, measured=None, partners=None):
        self.sk, self.size, self.ground = sk, size, ground
        self.turned = np.asarray(tracks["global_rot_mats"], float)
        self.xyz = np.asarray(tracks["posed_joints"], float)*size
        self.local = np.asarray(tracks["local_rot_mats"], float) if "local_rot_mats" in tracks else None
        self.root = self.xyz[:, 0]
        self.n, self.names = len(self.xyz), list(sk.bone_order_names)
        self.objects, self.poses, self.contacts = list(objects), list(poses), list(contacts)
        self.moving, self.homes, self.args = moving or {}, homes or {}, args
        self.partners = partners or {}                      # name to the stage of another person in the same scene, who is only shown
        # What motion_drive says about a door or a drawer with a mechanism: name to its row of result.keys.parts.
        self.measured = {row["name"]: row for row in measured or ()}
        self.obstacles = list(obstacles)
        self.loose = []                         # Hair, capes and ropes from chains.json: rows with `at`, for the pictures.
        self.placed = Placed(self.obstacles+self._bars(), self.moving, self.homes)

    def joint(self, name):
        return self.xyz[:, self.names.index(name)]

    def turn(self, name):
        return self.turned[:, self.names.index(name)]

    @cached_property
    def tracks(self):
        return dict(posed_joints=self.xyz, global_rot_mats=self.turned, **({"local_rot_mats": self.local} if self.local is not None else {}))

    @cached_property
    def palms(self):
        """The middle of each palm and the way it faces, per side: (frames, 3) twice."""
        from motion_keys_solve import SIDES
        result = {}
        for side, spec in SIDES.items():
            turned, at = self.turned[:, spec["arm"][3]], self.xyz[:, spec["arm"][3]]
            result[side] = at+turned @ spec["palm"]*self.size, -turned[:, :, 1]
        return result

    @cached_property
    def vertices(self):
        return {}

    def skin(self, frame):
        """Every point of the skin in one frame."""
        import motion_skin
        if frame not in self.vertices:
            self.vertices[frame] = motion_skin.vertices(self.turned[[frame]], self.xyz[[frame]], self.size)[0]
        return self.vertices[frame]

    def holds(self):
        """(thing, joint, first, end, hold) of everything that the body carries."""
        return [(row["name"], hold["joint"], hold["startFrame"], min(hold["endFrame"], self.n), hold) for row in self.objects for hold in row.get("held", ())]

    def _bars(self):
        """Things that no solid shows, as thin bars or small balls that are drawn and never checked."""
        shown, rows = {row.get("object") for row in self.obstacles}, []
        for row in self.objects:
            if row["name"] in shown or row["name"] not in self.moving:
                continue
            home = np.asarray(self.homes.get(row["name"], self.moving[row["name"]][1][0]), float)
            way = np.array(row.get("points", (0., 0., 0.)), float)
            long = float(np.linalg.norm(way))
            way = way*min(1., 2.5/long) if long > 1e-6 else way
            rows.append(dict(name=row["name"], object=row["name"], shape="capsule", radius=.014 if long > 1e-6 else .035, ghost=True,
                             **{"from": home.tolist(), "to": (home+way).tolist()}))
        return rows


def of_request(args, data, sk, parts=None):
    """The stage of a key-pose request on its delivered tracks. args are the ones of the caller, in real metres."""
    import motion_keys_solve as solver
    tracks = data if "global_rot_mats" in data and "local_rot_mats" in data else solver.replay(data, sk)
    size, objects = args.get("characterScale", 1.), args.get("objects", ())
    moving = solver.tracks_of(args, len(tracks["posed_joints"]), solver.carried_by(tracks, sk, size)) if objects else {}
    return Stage(tracks, sk, size=size, objects=objects, obstacles=args.get("obstacles", ()), poses=args.get("poses", ()), contacts=args.get("contacts", ()),
                 moving=moving, homes={row["name"]: solver.home_of(row) for row in objects}, ground=args.get("groundMetres", 0.), args=args, measured=parts)


def as_carried(origin, objects, count):
    """Where the things that a body carries or throws are, as the take wrote it down. The request alone does not say how far
    a handle leans in the fist: the solver finds that, up to 50 degrees."""
    from compose_objects import tracks
    names = {row["name"] for row in objects if "held" in row or "flights" in row}
    if not names or not origin.file:
        return {}
    try:
        moving = tracks(origin.file, count)[1]
    except (OSError, ValueError, LookupError, TypeError, AttributeError):
        return {}                                               # Then as the request has them.
    return {name: moving[name] for name in names if name in moving}


def body_of(data):
    """The 77 joint tracks of any human NPZ."""
    from compose import promote, skeleton
    import motion_keys_solve as solver
    local = np.asarray(data["local_rot_mats"], float)
    if local.shape[1] == 34:
        raise ValueError("A robot has no human skin and joints. Use kimodo_review for it")
    sk = skeleton(77)
    return solver.replay(dict(local_rot_mats=promote(local), root_positions=np.asarray(data["root_positions"], float)), sk), sk


def things_around(origin, count):
    """What a finished motion brings along, with its places: its size, things and solids. Of a scene only what this one performer has."""
    from compose_objects import tracks
    from motion_keys_solve import home_of
    objects, obstacles, size = origin.things()
    moving = tracks(origin.file, count)[1] if origin.file else {}
    objects = [row for row in objects if row["name"] in moving]
    return dict(size=size, objects=objects, obstacles=[box for box in obstacles if box.get("object", None) in moving or "object" not in box],
                moving={row["name"]: moving[row["name"]] for row in objects}, homes={row["name"]: np.asarray(row.get("origin", home_of(row)), float) for row in objects})


def of_source(name, data, scene=None, *, ground=None):
    """The stage of any NPZ of the studio. A key-pose job and what was joined from some bring their scene, `scene` adds or replaces it."""
    from plugin import read
    tracks, sk = body_of(data)
    n, scene = len(tracks["posed_joints"]), dict(scene or {})
    found, origin = {}, motion_origin.of(name)
    if origin and not origin.complaint:
        args, report = origin.args, origin.folder/"edit.json"
        try:
            if origin.performer:
                found = of_scene(origin, tracks, sk)
            elif origin.operation == "motion_keyframe" and not origin.performer and not ("base" in args and "objects" not in args and origin.file):
                told = read(report) if report.is_file() else {}
                stage = of_request(args, tracks, sk, (told.get("keys") or {}).get("parts"))
                moving = {**stage.moving, **as_carried(origin, stage.objects, n)}
                found = dict(size=stage.size, objects=stage.objects, obstacles=stage.obstacles, poses=stage.poses, contacts=stage.contacts, moving=moving,
                             homes=stage.homes, ground=stage.ground, args=args, measured=list(stage.measured.values()))
            else:
                found = things_around(origin, n)
                found.update(poses=args.get("poses", []), contacts=args.get("contacts", []), ground=args.get("groundMetres", 0.))
                if origin.operation in motion_origin.OWN:
                    poses, contacts, joined_ground = joined(report, n)
                    found.update(poses=poses, contacts=contacts, ground=args.get("groundMetres", joined_ground))
        except (OSError, ValueError, LookupError, TypeError, AttributeError):
            found = found if "moving" in found else {}              # The body is shown and judged without its scene too.
    if ground is not None:
        found["ground"] = ground
    if scene:
        import motion_keys_solve as solver
        size = scene.get("characterScale", found.get("size", 1.))
        found["size"] = size
        if "objects" in scene:
            moving = solver.tracks_of(dict(dict(groundMetres=found.get("ground", 0.), obstacles=found.get("obstacles", ())), **scene), n, solver.carried_by(tracks, sk, size))
            found.setdefault("moving", {}).update(moving)
            found.setdefault("homes", {}).update({row["name"]: solver.home_of(row) for row in scene["objects"]})
            mine = {row["name"] for row in scene["objects"]}
            found["objects"] = [row for row in found.get("objects", ()) if row["name"] not in mine]+list(scene["objects"])
        if "obstacles" in scene:
            mine = {row["name"] for row in scene["obstacles"]}
            found["obstacles"] = [row for row in found.get("obstacles", ()) if row["name"] not in mine]+list(scene["obstacles"])
        if "contacts" in scene:
            found["contacts"] = scene["contacts"]
        if "supports" in scene:
            found["poses"] = [dict(frame=row["frame"], support=row["support"]) for row in scene["supports"]]
        if "groundMetres" in scene:
            found["ground"] = scene["groundMetres"]
    stage = Stage(tracks, sk, **found)
    if origin and (origin.folder/"chains.json").is_file():
        import motion_chains
        try:
            stage.loose = motion_chains.opened(origin.folder/"chains.json", n)
        except (OSError, ValueError, LookupError, TypeError):
            pass                                                # Hair that is damaged costs the picture nothing else.
    return stage


def windows(origin):
    """When a hand of this take has a place in its scene."""
    return [dict(joint=row["joint"], startFrame=row["startFrame"], endFrame=row["endFrame"]) for row in origin.hands() if not row.get("body")]


def foreign(objects, contacts):
    """The things around one performer of a scene. What this person has no hand on is moved by somebody else, whose own report judges it. A place on a
    partner's body is no thing at all."""
    mine = {contact.get("object") for contact in contacts}
    return [row if "held" in row or row["name"] in mine and "." not in row["name"] and "[" not in row["name"] else
            dict(row, foreign=True, mechanism=dict(row.get("mechanism") or {}, powered=True)) for row in objects]


def of_scene(origin, tracks, sk):
    """What is around one performer of a scene: its things and solids, what this person holds, and the others."""
    from compose_objects import tracks as places
    from engine import arrays
    import motion_rules
    from motion_keys_solve import home_of
    scene, count, job = origin.performer, len(tracks["posed_joints"]), origin.job
    if scene["frames"] != count or not origin.file:
        return {}
    saved, moving = places(origin.file, count)
    me, mine = origin.me, origin.me["name"]+"."
    objects = [dict(row) for row in saved["objects"]]
    for row in objects:
        holds = row.pop("held", ())
        held = [dict(hold, joint=hold["joint"][len(mine):]) for hold in holds if hold["joint"].startswith(mine) and "+" not in hold["joint"]]
        if motion_rules.rule() >= 6:
            # Keep the handoff when the receiving performer is filtered out of this view.
            starts = {hold["startFrame"] for hold in holds}
            for hold in held:
                if hold["endFrame"] in starts:
                    hold["passed"] = True
        if held:
            row["held"] = held
    found = dict(size=me["characterScale"], ground=scene["groundMetres"], partners={}, objects=objects, obstacles=saved.get("obstacles", []), moving=moving,
                 homes={row["name"]: np.asarray(row.get("origin", home_of(row)), float) for row in objects}, contacts=windows(origin))
    if origin.operation == "motion_scene":
        from motion_cast import placed
        spec = origin.request["args"]["performers"][me["name"]]
        own = [row for row in spec.get("contacts", ()) if "." not in row.get("object", "")]
        # What the person holds alone is written with its thing. The touches with a partner are known by their frames only.
        found["contacts"] = own+[row for row in found["contacts"] if not any(row["joint"] == mine["joint"] and row["startFrame"] < mine["endFrame"] and mine["startFrame"] < row["endFrame"] for mine in own)]
        found["poses"] = placed({k: spec[k] for k in ("place", "poses") if k in spec}, ground=scene["groundMetres"]).get("poses", [])
        found["poses"] = struck(found["poses"], [row for row in scene.get("touches", ()) if row.get("as") == "strike" and str(row.get("who", "")).startswith(mine)])
    found["measured"] = me["keys"].get("parts")
    found["objects"] = foreign(found["objects"], found.get("contacts", ()))
    for row in scene["performers"]:
        if row["name"] != me["name"]:
            found["partners"][row["name"]] = Stage(body_of(arrays(job / f"{row['number']:02d}" / "motion.npz"))[0], sk, size=row["characterScale"])
    return found


def struck(poses, blows):
    """The poses with a hit where this person strikes somebody, as the solver has them: a blow may land in one frame."""
    poses = [dict(pose) for pose in poses]
    for blow in blows:
        pose = next((pose for pose in poses if pose["frame"] == blow["startFrame"]), None)
        if pose is None:
            pose = dict(frame=blow["startFrame"])
            poses.append(pose)
        pose.setdefault("hit", dict(kind="stop", part=blow["who"].split(".", 1)[1]))
    return sorted(poses, key=lambda pose: pose["frame"])


def joined(file, n):
    """Key poses and contacts of the clips that a take was joined from, at their frames in the result."""
    from compose import adjusted_step
    from plugin import read
    poses, contacts, ground = [], [], 0.
    report = read(file) if file.is_file() else {}
    clips, seams = report.get("clips", []), report.get("seams", [])
    for i, clip in enumerate(clips):
        origin = motion_origin.of(clip.get("source"))
        start = seams[i-1]["startFrame"]+seams[i-1]["frames"]//2 if i else 0
        end = seams[i]["startFrame"]+seams[i]["frames"]//2 if i < len(seams) else n
        first = seams[i-1]["startFrame"] if i else 0
        if not origin or "repeat" in clip or not (origin.performer or origin.operation == "motion_keyframe"):
            continue
        ground = origin.performer.get("groundMetres", ground) if origin.performer else origin.args.get("groundMetres", ground)
        pace = adjusted_step(clip) or clip.get("sourceFps", FPS)*clip.get("speed", 1)/FPS
        there = lambda frame: first+round((frame-clip.get("startFrame", 0))/pace)  # noqa: B023,E731
        poses += [dict({k: row[k] for k in ("name", "support", "move") if k in row}, frame=there(row["frame"])) for row in origin.args.get("poses", ())
                  if start <= there(row["frame"]) < end]
        contacts += [dict(row, startFrame=max(start, there(row["startFrame"])), endFrame=min(end, there(row["endFrame"])))
                     for row in (windows(origin) if origin.performer else origin.args.get("contacts", ())) if there(row["endFrame"]) > start+1 and there(row["startFrame"]) < end-1]
    return poses, contacts, ground
