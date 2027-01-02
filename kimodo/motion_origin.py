"""What a finished motion of this studio brings along: who made it, the things around it, the hands that have a place.

A job has its motion in its own folder. Where a job made several, each lies in a folder of its own: a take of motion_fit with the
request that makes it again, a performer of a scene, or one of several candidates. Whoever needs the past of a motion asks here.
"""
import json

OWN = ("motion_compose", "motion_loop", "motion_perform")


class Origin:
    """folder is the one of the motion, job the one of its job. args are those of motion_keyframe for this one person where there are any."""

    def __init__(self, job, folder, name):
        self.job, self.folder, self.name = job, folder, name
        self.request, self.performer, self.complaint = {}, None, None
        try:
            if folder == job or (folder/"request.json").is_file():
                self.request = json.loads((folder/"request.json").read_text("utf8"))
            elif (job/"scene.json").is_file():
                self.performer = json.loads((job/"scene.json").read_text("utf8"))
                self.request = json.loads((job/"request.json").read_text("utf8"))
        except (OSError, ValueError):
            self.complaint = "request.json cannot be read"
        self.args = self.request.get("args", {}) if isinstance(self.request, dict) else {}
        self.operation = self.request.get("name") if isinstance(self.request, dict) else None
        if self.operation == "motion_keyframe" and not self.performer:
            from motion_hand_arrival import as_solved
            try:
                self.args = as_solved(self.args, json.loads((folder/"edit.json").read_text("utf8"))["keys"])
            except (OSError, ValueError, LookupError, TypeError, AttributeError):
                pass                                            # A take without its receipt is read by what was written.
        if self.performer:
            number = int(folder.name)
            self.me = self.performer["performers"][number-1]
            asked = self.args.get("performers", {}).get(self.me["name"], {})
            self.args = {k: asked[k] for k in ("poses", "contacts") if k in asked}

    @property
    def file(self):
        """The things with their places in every frame, if the job wrote them down."""
        home = self.job if self.performer else self.folder
        return home/"objects.json" if (home/"objects.json").is_file() else None

    def things(self):
        """(objects, obstacles, characterScale) in the words of motion_keyframe. Solids that belong to a thing name it."""
        if self.performer:
            mine, scene = [], self.performer
            for row in scene["objects"]:
                held = [dict(hold, joint=hold["joint"].split(".")[1]) for hold in row.get("held", ()) if "+" not in hold["joint"] and hold["joint"].split(".")[0] == self.me["name"]]
                if held or not row.get("held") or any("+" in hold["joint"] and self.me["name"]+"." in hold["joint"] for hold in row["held"]):
                    mine.append(dict({k: v for k, v in row.items() if k != "held"}, **({"held": held} if held else {})))
            names = {row["name"] for row in mine}
            return mine, [box for box in scene.get("obstacles", ()) if box.get("object", None) in names or "object" not in box], self.me.get("characterScale", 1.)
        saved = json.loads(self.file.read_text("utf8")) if self.file else {}
        objects, obstacles = saved.get("objects", []), list(saved.get("obstacles", ()))
        if self.operation == "motion_keyframe":
            # The request says who holds a thing, and the file has what came along with a base.
            objects = self.args.get("objects", objects)
            known = {(box["name"], box.get("object")) for box in self.args.get("obstacles", ())}
            obstacles = [*self.args.get("obstacles", ()), *(box for box in obstacles if (box["name"], box.get("object")) not in known)]
        size = self.scale() if not saved and self.operation in OWN else self.args.get("characterScale", saved.get("characterScale", 1.))
        return objects, obstacles, size

    def left_behind(self):
        """Things of a scene that only its other performers have in their hands."""
        mine = {row["name"] for row in self.things()[0]}
        return [row["name"] for row in self.performer["objects"] if row["name"] not in mine] if self.performer else []

    def scale(self):
        """Size of this body even when no objects travelled with it."""
        from motion_take import scale_of
        return scale_of(self.me if self.performer else self.args, self.folder/"objects.json")

    def surrounded(self):
        """Is there anything around this motion that goes along with it?"""
        try:
            return self.file is not None or bool(self.things()[1]) or bool(self.left_behind())
        except (OSError, ValueError, LookupError, TypeError, AttributeError):
            return False

    def hands(self):
        """Frame windows in which a hand has a place, as the receipt of the job says. Nothing from a job that was changed since."""
        report = self.folder/"edit.json"
        if (self.job/"status.json").is_file():
            from motion_hyperlink import checked_status
            status = checked_status(self.job, json.loads((self.job/"status.json").read_text("utf8")))
            if self.folder == self.job:
                return status.get("result", {}).get("hands", [])
            if status.get("state") != "done":
                return []
        return json.loads(report.read_text("utf8")).get("hands", []) if report.is_file() else []

    def knows_hands(self, deep=8):
        """Would the makers of this motion know if a hand were on something?"""
        if self.operation == "motion_keyframe" or self.performer:
            return True
        if self.operation not in OWN or not deep:
            return False
        try:
            clips = json.loads((self.folder/"edit.json").read_text("utf8"))["clips"]
            return bool(clips) and all((before := of(clip["source"])) and before.knows_hands(deep-1) for clip in clips)
        except (OSError, ValueError, LookupError, TypeError):
            return False


def of(name):
    """The origin of jobs/<id>/motion.npz or jobs/<id>/NN/motion.npz. None for files that no job of this studio made."""
    from plugin import HOME
    parts = name.replace("\\", "/").split("/") if isinstance(name, str) else []
    if len(parts) not in (3, 4) or parts[0] != "jobs" or parts[-1] != "motion.npz" or ".." in parts or len(parts) == 4 and not parts[2].isdigit():
        return None
    folder = HOME.joinpath(*parts[:-1])
    return Origin(HOME/"jobs"/parts[1], folder, name)


def loop_mode(name):
    """travel or inPlace for a take that motion_loop closed, also with performances on it. None for every other take: nobody meant it to repeat."""
    for _ in range(8):
        origin = of(name)
        if not origin or origin.operation not in ("motion_loop", "motion_perform"):
            return None
        asked = origin.request.get("args", {})                 # Of a scene, origin.args has one performer only.
        if origin.operation == "motion_loop":
            return asked.get("loopMode")
        name = asked.get("source")
    return None
