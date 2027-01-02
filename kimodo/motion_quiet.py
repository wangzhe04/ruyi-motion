"""Small weight changes on a seat and the last part of a free movement.

All lengths are reference metres. The tracks are added before the limb solves.
"""
from functools import cached_property

import motion_rules


def available(life):
    return (motion_rules.rule() >= 64 and life.n >= 24 and any(life.spec.values())
            and "base" not in life.args and not any(life.args.get(k) for k in ("tempo", "partners", "rides", "ballistic")))


def _window(row):
    a = row.get("startFrame", row.get("frame", 0))
    return a, row.get("endFrame", a+1 if "frame" in row else float("inf"))-1


def _room(t, windows, fade=11.):
    from motion_alive import ease
    import numpy as np
    gap = np.minimum(t, t[-1]-t)
    for a, b in windows:
        gap = np.minimum(gap, np.maximum(a-t, t-b))
    return ease(gap/fade)


def _rests(speed, limit):
    """Leave short pauses between strokes alone. Fade into a longer wait."""
    from motion_alive import ease, soft
    from scipy.ndimage import maximum_filter1d
    slow = ease(2.-speed/limit)
    return soft(1.-maximum_filter1d(1.-slow, 11), 6)


def _stops(path, speed, threshold):
    """Approach direction and strength where speed drops and stays low."""
    import numpy as np
    for f in np.flatnonzero((speed[1:] < threshold) & (speed[:-1] >= threshold))+1:
        if f < 8 or f+16 >= len(path) or speed[f:f+16].max() > threshold*1.4:
            continue
        d = path[f]-path[max(0, f-15)]
        if np.linalg.norm(d) > .055:
            yield f, d/max(.14, np.linalg.norm(d))


def _pulse(t, peak, end):
    from motion_alive import ease
    return ease(t/peak)*ease((end-t)/(end-peak))


def _seat(life, root, speed):
    """Also recognize a low rest without an explicit seat. Both feet out
    in front, or folded back under the sitter, distinguish it from a squat."""
    import numpy as np
    from motion_alive import ease
    if life.seat.any():
        return life.seat
    ground = life.args.get("groundMetres", 0.)
    low = root[:, 1]-ground
    if low.min() >= .74:
        return life.seat
    feet, keys = {}, {}
    for row in life.poses:
        f = row["frame"]
        for key in ("leftFoot", "rightFoot"):
            if "position" in row.get(key, {}):
                feet[key] = row[key]["position"]
        ahead = [(p-root[f]) @ life.front[f] for p in feet.values()]
        seated = row.get("pose", {}).get("preset") == "seated" or .07 < low[f] < .23
        if len(ahead) == 2:
            seated |= min(ahead) > .16 or (low[f] < .46 and max(ahead) < -.04)
        keys[f] = float(seated)
    if not keys:
        return life.seat
    # The low point of a lift can look like sitting for a few frames.
    low_rest = (low < .74) & (speed < .05) & (np.interp(life.t, list(keys), list(keys.values())) > .5)
    edges = np.flatnonzero(np.diff(np.r_[False, low_rest, False]))
    seat = life.seat.copy()
    for a, b in edges.reshape(-1, 2):
        if b-a >= 30:
            seat[a:b] = ease(np.minimum(life.t[a:b]-a if a else 10., b-1-life.t[a:b] if b < life.n else 10.)/10.)
    return seat


def _handles(args):
    """The approach to a moving handle and the release are part of the
    manipulation. The solver uses both arms to choose the stance there."""
    mechanisms = {row["name"] for row in args.get("objects", ()) if row.get("mechanism")}
    for contact in args.get("contacts", ()):
        if contact.get("object") not in mechanisms or not contact["joint"].endswith("-hand"):
            continue
        key = contact["joint"].split("-")[0]+"Hand"
        a, b = _window(contact)
        for p in args["poses"]:
            f = p["frame"]
            if a-30 <= f <= b+30 and p.get(key, {}).get("space") == contact["object"]:
                a, b = min(f, a), max(f, b)
        yield a-30, b+15


class Quiet:
    def __init__(self, life, root):
        import numpy as np
        self.life, self.root = life, root
        args, poses, t = life.args, life.poses, life.t
        # A short tail still belongs to the release. Starting a sway there
        # and braking immediately for the last frame looks like a second stop.
        all_parts = [(a, t[-1] if t[-1]-b <= 30 else b) for a, b in _handles(args)]
        body = []
        self.arms = {"left": [], "right": []}
        for i, p in enumerate(poses):
            f = p["frame"]
            end = poses[i+1]["frame"] if i+1 < len(poses) else t[-1]
            if p.get("ease") == "hold" or p.get("role") == "hold":
                all_parts.append((f, end))
            if p.get("hit") or p.get("accent") or p.get("role") == "contact":
                all_parts.append((f-6, f+8))
            if "source" in p.get("pose", {}):
                all_parts.append((f, end))
            for side in self.arms:
                if any(s.partition("@")[0] == side+"-hand" for s in p.get("support", ())):
                    self.arms[side].append((f, end))
                    body.append((f, end))
        holds = [h for obj in args.get("objects", ()) for h in obj.get("held", ())]
        shared = {p["leftHand"]["space"] for p in poses if "space" in p.get("leftHand", {})
                  and p["leftHand"]["space"] == p.get("rightHand", {}).get("space")}
        for obj in args.get("objects", ()):
            if obj["name"] in shared:
                body.extend(map(_window, obj.get("held", ())))
        checks = [r for rows in args.get("taskChecks", {}).values() for r in rows if isinstance(r, dict)]
        for row in (*args.get("contacts", ()), *holds, *args.get("surfaceChecks", ()), *args.get("targets", ()), *checks):
            part = row.get("joint", row.get("part", ""))
            if part in ("left-hand", "right-hand", "left-elbow", "right-elbow"):
                side = part.split("-")[0]
                self.arms[side].append(_window(row))
                # A one-handed load placed in the room stays there under IK.
                # A body-relative grip or a shared load would move with us.
                independent = (row in holds or row in args.get("taskChecks", {}).get("holds", ())
                               or row.get("part") in ("left-leg", "right-leg"))
                if not independent or any(
                        p.get(side+"Hand", {}).get("space", "world") != "world" for p in poses):
                    body.append(_window(row))
            elif part in ("head", "chest", "pelvis", "spine"):
                body.append(_window(row))
        self.room = _room(t, all_parts)*life.free
        self.body = self.room*_room(t, body)
        speed = np.linalg.norm(life.v, axis=1)
        self.still = _rests(speed, .07)
        self.stops = list(_stops(root, speed, .09))
        if life.spec["sway"]:
            life.seat = _seat(life, root, speed)
        self.seated = life.seat*self.body*self.still
        self.counter = None

    def rock(self, tilt, p, size):
        """Roll about the seat, a palm's breadth below the hips. Keep the seat height."""
        import numpy as np
        t = self.life.t/30.
        phase = 2*np.pi*t/2.45+.32*np.sin(2.2*t)
        gain = self.seated*size
        across = gain*(1.85*np.sin(phase)+1.15*np.sin(1.37*t))
        ahead = gain*(1.6*np.cos(phase+.45)+.7*np.cos(1.63*t))
        tilt[:, 1] += ahead
        tilt[:, 2] += across
        p += .115*np.radians(across[:, None]*self.life.left+ahead[:, None]*self.life.front)
        # Stack the head over the seat instead of swinging it through the
        # entire arc of the hips. The spine starts partway up that lever.
        self.counter = -1.4*np.stack((ahead, across), axis=1)

    def settle(self, out, strength, head=False):
        """The back goes through first, then the neck. Never retime the root."""
        life = self.life
        for f, d in self.stops:
            pulse = _pulse(life.t-f+3, 12, 26) if head else _pulse(life.t-f+3, 6, 21)
            share = pulse*self.body*strength*1.9
            out[:, int(head)] += share*(life.front @ d)
            out[:, 2 if head else 1] += share*(life.left @ d)

    @cached_property
    def strength(self):
        life = self.life
        return min(1.6, max(life.spec["drag"]*(1.+life.look["drag"]),
                            .8*life.spec["breath"]*(1.+life.look["breath"]))/.6)

    def drift(self, side):
        """Separate arcs in the horizontal plane. The forearm gives a little on the way back."""
        import numpy as np
        t = self.life.t/30.
        left = side == "left"
        u = 2*np.pi*t/(2.74 if left else 3.17)+(.26 if left else 2.26)
        u += .37*np.sin(2.1*t+(.3 if left else 3.5))
        across = .011*np.cos(u)+.004*np.sin(4.25*t+(1. if left else .3))
        ahead = .016*np.sin(u)+.004*np.cos(3.62*t+(2. if left else .1))
        return np.stack((across, .004*np.sin(u-.65), ahead), axis=1)

    def hanging(self, side):
        """Convert palm travel to degrees about the shoulder for a hanging arm."""
        import numpy as np
        from motion_alive import idle_arm
        life = self.life
        # A fully occupied arm is also the IK solver's reference. Changing
        # its swing can change the elbow even with the palm pinned.
        if not idle_arm(life.args, side, life.n).any():
            return np.zeros((life.n, 2))
        gain = self.room*_room(life.t, self.arms[side])*self.still*self.strength*idle_arm(life.args, side, life.n, reference=True)
        move = self.drift(side)*gain[:, None]
        return np.degrees(move[:, [2, 0]]/[.68, .55 if side == "left" else -.55])

    def placed(self, side, point, chest, wrist):
        """At an unoccupied point, ease out of the key and back before the next one."""
        import numpy as np
        from motion_alive import ease, soft
        life = self.life
        if not self.strength:
            return point, wrist
        t, args = life.t, life.args
        rows = [(p["frame"], p[side+"Hand"]) for p in life.poses if side+"Hand" in p]
        windows = self.arms[side].copy()
        for i, (f, hand) in enumerate(rows):
            if ("position" not in hand or hand.get("space", "world") not in ("world", "chest", "pelvis")
                    or "anchor" in hand or "thumb" in hand or hand.get("fingers") == "grip"):
                windows.append((rows[i-1][0] if i else 0, rows[i+1][0] if i+1 < len(rows) else t[-1]))
            else:
                windows.append((f, f))
        if not rows:
            return point, wrist
        gain = self.room*_room(t, windows, 10.)*life.arm_gain[side]*self.strength
        if not gain.any():
            return point, wrist
        rotation, origin = chest
        local = np.einsum("nji,nj->ni", rotation, point-origin)
        arm = local-[.165 if side == "left" else -.165, .232, -.004]
        reach = np.linalg.norm(arm, axis=1)
        bend = ease((.64-reach)/.11)
        gain *= ease((rotation[:, 1, 1]-.25)/.45)
        # Two palms down are often braced on thighs or a table.
        palms = {p["frame"]: float(all(p.get(s+"Hand", {}).get("palm") == "down" for s in self.arms))
                 for p in life.poses if side+"Hand" in p}
        gain *= 1.-ease(np.interp(t, list(palms), list(palms.values())))
        gain *= ease((point[:, 1]-args.get("groundMetres", 0.)-.09)/.10)
        if args.get("obstacles") or args.get("objects"):
            from motion_idle import _clear
            from motion_keys_solve import tracks_of
            from scipy.ndimage import distance_transform_edt
            clear = _clear(args, point, tracks_of(args, life.n), per_frame=True)
            if not clear.all():
                # A fixed hand beside a passing solid may be waiting for it.
                if all(h.get("space", "world") == "world" and np.array_equal(h.get("position"), rows[0][1].get("position"))
                       for _, h in rows):
                    return point, wrist
                gain *= ease(distance_transform_edt(clear)/9.)
        relative = point-self.root
        # Leave the outgoing approach to its own interpolation, even when
        # waiting for the other arm or for the body to catch up.
        for (a, h), (b, k) in zip(rows, rows[1:]):
            if ("position" in h and "position" in k and
                    np.linalg.norm(np.subtract(k["position"], h["position"])) > .05):
                gain[a:b] = 0.
        speed = np.linalg.norm(np.gradient(soft(relative, 5), axis=0), axis=1)*30.
        move = self.drift(side)*(self.still*_rests(speed, .09))[:, None]
        delta = np.einsum("nij,nj->ni", rotation, move)
        drag = life.spec["drag"]*(1.+life.look["drag"])
        if drag:
            for f, direction in [*self.stops, *_stops(relative, speed, .13)]:
                pulse = _pulse(t-f+2, 11 if side == "left" else 13, 28)
                # Do not let the phase of the quieter motion cancel the
                # overshoot, or double it on the way out.
                share = pulse*min(1., drag/(.6*self.strength))
                delta += share[:, None]*direction*(.013-delta @ direction)[:, None]
        # A hand low beside the pelvis can still travel along the arc of
        # a nearly straight arm. Suppress the component along the bones.
        low = [float(h.get("space") == "pelvis" and h.get("position", (0., 0.))[1] < -.1) for _, h in rows]
        if any(low):
            swing = np.interp(t, [f for f, _ in rows], low)*(1.-bend)*ease((.66-reach)/.04)
            # A released arm brings its own swing into the first low key.
            # Let that die away before adding a second swing about the shoulder.
            for (_, previous), (f, _) in zip(rows, rows[1:]):
                if previous.get("relax"):
                    swing[f:] *= ease((t[f:]-f-30.)/15.)
            axis = np.einsum("nij,nj->ni", rotation, arm)/np.maximum(reach, 1e-8)[:, None]
            delta -= axis*(swing*np.sum(delta*axis, axis=1))[:, None]
            bend += swing
        gain *= bend
        room = life.clear(local)
        # A palm held against the chest has almost no room to translate.
        # Let the wrist yield around the palm without lifting it away.
        if any(h.get("space") == "chest" for _, h in rows):
            free = [float(h.get("space") == "chest" and "wristDegrees" not in h) for _, h in rows]
            wrist = wrist+220.*move[:, 2]*gain*(1.-room)*np.interp(t, [f for f, _ in rows], free)
        delta *= (gain*room)[:, None]
        delta *= np.minimum(1., .026/np.maximum(1e-8, np.linalg.norm(delta, axis=1)))[:, None]
        return point+delta, wrist+130.*np.sum(delta*life.front, axis=1)
