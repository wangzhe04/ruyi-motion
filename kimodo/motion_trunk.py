"""How a person holds the trunk in a pose that says nothing about it: tilt of the hips, lean, side and twist of the spine, from where hips, feet and wrists are.

A small network in plain arrays, learned from recorded people. Its weights are a file of their own beside the models, and the public package has none.
It never touches an angle that a pose gives.
"""
from copy import deepcopy
from pathlib import Path

import numpy as np

from motion_between_request import WEIGHTS as FILE
PARTS = "rightHand", "leftHand", "rightFoot", "leftFoot"
CONTEXT, SMOOTH, NEAR = np.array([20., 50., 20.]), .05, 19          # Centimetres along the axes of the trunk. NEAR: numbers about one neighbour.
RANGE = dict(leanDegrees=(-40., 80.), sideDegrees=(-45., 45.), twistDegrees=(-60., 60.))


def ready():
    return FILE.is_file()


def _round(v, yaw):
    """Vectors in the space of somebody who faces this way."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack((c*v[..., 0]-s*v[..., 2], v[..., 1], s*v[..., 0]+c*v[..., 2]), axis=-1)


class Trunk:
    """Hips, heading, ankles and wrists of consecutive poses in, rotations of hips and chest without the heading out."""

    def __init__(self, path=None):
        with np.load(path or FILE, allow_pickle=False) as data:
            self.layers = [(data[f"w{i}"].astype(float), data[f"b{i}"].astype(float)) for i in range(4)]
            self.heads, self.scale = int(data["heads"]), float(data["scale"])
            self.rest, self.standing = data["rest"].astype(float), data["standing"].astype(float)
            self.floor = float(data["floor"])

    def seen(self, hips, yaw, ends, given, seconds):
        n = len(hips)
        own = np.stack([self.rest[k]+self.scale*(_round(ends[:, k]-hips, yaw)-self.standing[k]) for k in range(4)], axis=1)
        own = np.where(given[..., None], own, 0.)
        place = hips*self.scale-[0., self.floor, 0.]
        rows = []
        for c in range(n):
            row = [own[c].ravel()/30., place[c, 1:2]/30., given[c, :2].astype(float)]
            for j in (c-1, c+1):
                if not 0 <= j < n:
                    row.append(np.zeros(NEAR))
                    continue
                turned = yaw[j]-yaw[c]
                row += [_round(own[j], -turned).ravel()/30., np.clip(_round(place[j]-place[c], yaw[c])/30., -6., 6.),
                        [np.sin(turned), np.cos(turned), (seconds[j]-seconds[c])/1.5, 1.]]
            rows.append(np.concatenate(row))
        return np.array(rows)

    def __call__(self, hips, yaw, ends, given, seconds):
        x = self.seen(hips, yaw, ends, given, seconds)
        for i, (w, b) in enumerate(self.layers):
            x = x @ w.T+b
            x = x/(1.+np.exp(-x)) if i < 3 else x
        m, n = self.heads, len(x)
        six, likely = x[:, :m*12].reshape(n, m, 2, 6), x[:, m*12:]
        a = six[..., :3]+[1., 0., 0.]
        a /= np.linalg.norm(a, axis=-1, keepdims=True)
        b = six[..., 3:]+[0., 1., 0.]
        b -= (a*b).sum(-1, keepdims=True)*a
        b /= np.linalg.norm(b, axis=-1, keepdims=True)
        turned = np.stack((a, b, np.cross(a, b)), axis=-1)
        # Of several ways to hold it the likely one that also goes with the poses around it.
        likely = likely-likely.max(-1, keepdims=True) if m > 1 else np.zeros((n, 1))
        likely = likely-np.log(np.exp(likely).sum(-1, keepdims=True))
        cost, back = -likely[0], []
        for i in range(1, n):
            apart = np.sqrt((((turned[i-1, :, None, 1]-turned[i, None, :, 1])*CONTEXT)**2).sum((-1, -2))/3.)
            total = cost[:, None]+SMOOTH*apart/max(.1, seconds[i]-seconds[i-1])
            back.append(total.argmin(0))
            cost = total.min(0)-likely[i]
        pick = [int(cost.argmin())]
        for row in back[::-1]:
            pick.append(int(row[pick[-1]]))
        return turned[np.arange(n), pick[::-1]]


def _world(spec):
    return isinstance(spec, dict) and "position" in spec and not spec.get("relax") and not spec.get("swings") and spec.get("space", "world") not in ("chest", "pelvis")


def open_poses(original, rows):
    """Frames of the poses in which a hand has a place, and nothing says how the trunk gets there."""
    said = {row["frame"]: row for row in original["poses"]}
    flights = [(f["startFrame"], f["endFrame"]) for f in original.get("ballistic", ())]
    return [row["frame"] for row in rows if "auto" not in row and row["frame"] in said and not (
        {"spine", "pose"} & said[row["frame"]].keys() or {"pitchDegrees", "rollDegrees"} & said[row["frame"]].get("pelvis", {}).keys()
        or said[row["frame"]].get("support") == [] or any(a < row["frame"] < b for a, b in flights)
        ) and "pelvis" in row and any(_world(row.get(side)) for side in PARTS[:2])]


def filled(original, args, tracks, network=None):
    """The request with the open trunks filled in, and the frames in which that was done. tracks are the solved take of args."""
    import motion_keys_solve as solver
    import motion_on_clip
    rows = [row for row in args["poses"] if "auto" not in row and row["frame"] < len(tracks["root_positions"])]
    todo = open_poses(original, rows)
    if not todo:
        return args, []
    at = [row["frame"] for row in rows]
    ahead = tracks["global_rot_mats"][at, 0][:, :, 2]
    ends = np.stack([tracks["posed_joints"][at, j] for j in (solver.SIDES["right"]["arm"][3], solver.SIDES["left"]["arm"][3], solver.SIDES["right"]["leg"][2], solver.SIDES["left"]["leg"][2])], axis=1)
    given = np.array([[_world(row.get("rightHand")), _world(row.get("leftHand")), True, True] for row in rows])
    turned = (network or Trunk())(tracks["posed_joints"][at, 0], np.arctan2(ahead[:, 0], ahead[:, 2]), ends, given, np.array(at)/solver.FPS)
    args = deepcopy(args)
    for (hips, chest), row in zip(turned, [row for row in args["poses"] if row["frame"] in at and "auto" not in row]):
        if row["frame"] not in todo:
            if "pose" in row:
                continue
            # An angle that is left out comes from the poses around it. Here it stays what it was without them.
            hips, chest = tracks["global_rot_mats"][row["frame"], 0], tracks["global_rot_mats"][row["frame"], 3]
            facing = solver.body(solver.attitude(hips[None])[0][0][0]).T
            hips, chest = facing @ hips, facing @ chest
        _, pitch, roll = solver.attitude(hips[None])[0][0]
        pitch, roll = float(np.clip(pitch, -60., 85.)), float(np.clip(roll, -45., 45.))
        twist, lean, side = motion_on_clip.reading((solver.body(0., pitch, roll).T @ chest)[None])[0]
        found = dict(pitchDegrees=round(pitch, 1), rollDegrees=round(roll, 1))
        spine = {key: round(float(np.clip(value, *RANGE[key])), 1) for key, value in (("leanDegrees", lean), ("sideDegrees", side), ("twistDegrees", twist))}
        row["pelvis"], row["spine"] = dict(found, **row.get("pelvis", {})), dict(spine, **row.get("spine", {}))
    return args, todo
