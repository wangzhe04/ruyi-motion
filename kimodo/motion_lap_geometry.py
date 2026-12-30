"""Geometric proposals for optional seated palm placement. Never used as contact evidence."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

import motion_body_touch as touch
import motion_grasp as grasp


def vertical(points, triangles):
    """Topmost vertical intersection above each XZ sample, signed in metres. -inf if outside."""
    probe = points.copy()
    probe[:, 1] = 0.
    lo, hi = triangles.min(1), triangles.max(1)
    lo[:, 1] = hi[:, 1] = 0.
    top = np.full(len(points), -np.inf)
    for i, j in touch._pairs(probe, probe, lo, hi):
        a, b, c = triangles[j].transpose(1, 0, 2)
        e, f = b-a, c-a
        u, v = points[i, 0]-a[:, 0], points[i, 2]-a[:, 2]
        det = e[:, 0]*f[:, 2]-e[:, 2]*f[:, 0]
        valid = abs(det) > 1.e-12
        det = np.where(valid, det, 1.)
        r = (u*f[:, 2]-v*f[:, 0])/det
        t = (v*e[:, 0]-u*e[:, 2])/det
        good = valid & (r >= 0.) & (t >= 0.) & (r+t <= 1.)
        np.maximum.at(top, i[good], (a[:, 1]+r*e[:, 1]+t*f[:, 1]-points[i, 1])[good])
    return top


def skins(stage, side, indices):
    hand = grasp._points(stage, side+"-hand", indices)
    leg = np.concatenate([grasp._points(stage, side+"-"+part, indices) for part in ("leg", "foot")], axis=1)
    return hand, leg


def gaps(stage, side, frames):
    hand, leg = skins(stage, side, frames)
    triangles = touch._leg(side)
    palm = touch._arm(side)[3]
    measurements = np.array([vertical(p, v[triangles])*1000 for p, v in zip(hand, leg)])
    return np.column_stack([measurements.max(1), np.sort(measurements[:, palm], axis=1)[:, -3]])


@dataclass
class Sweep:
    side: str
    folded: float
    initial: object
    points: object
    triangles: object
    rotation: object
    centre: object

    @classmethod
    def from_trial(cls, stage, bent, side, frame, degrees):
        name = side.title()+"Hand"
        orient = stage.turn(name)[frame]
        rotation = Rotation.from_matrix(bent.turn(name)[frame] @ orient.T).as_rotvec()
        hand, leg = skins(stage, side, np.array([frame]))
        return cls(side, degrees, stage.palms[side][1][frame], hand[0], leg[0][touch._leg(side)],
                   rotation, stage.palms[side][0][frame])

    def score(self, angle, landing):
        change = Rotation.from_rotvec(self.rotation*(angle/self.folded)).as_matrix()
        facing = change @ self.initial
        if facing[1] > min(-.82, self.initial[1]+.0005):
            return None
        projected = (self.points-self.centre) @ change.T + self.centre
        delta = vertical(projected, self.triangles)*1000.
        full = delta.max()
        if not np.isfinite(full) or full > -.65:
            return None
        if not landing:
            # Retain the existing clean touch before the palm settles. Prefer a small bend.
            if full < -4.55:
                return None
            return .42*abs(full+2.15) + .025*abs(angle)
        _, _, _, palm, weights, _ = touch._arm(self.side)
        third = np.sort(delta[palm])[-3]
        if third < -4.75:
            return None
        area = (delta[palm] >= -4.7) @ weights
        return abs(third+2.5)*.35 + abs(full+1.65)*.20 - area*4 + .012*abs(angle)+2*(1+facing[1])

    def choose(self, landing):
        options = []
        for angle in range(0, -32, -1):
            cost = self.score(angle, landing)
            if cost is not None:
                options.append((float(cost), angle))
        best = min(options)[1] if options else None
        return best, options
