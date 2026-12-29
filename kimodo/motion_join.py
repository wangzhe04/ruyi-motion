"""Feet across a join of two clips: measure a foot that is dragged over the floor, and step instead.

The contact classifier calls a foot planted only while it is slow, so a foot dragged quickly is
invisible to every check built on it. This one goes by height: a foot that is as low as it stands,
toe and ankle both, and travels, is sliding. A swinging foot lifts its ankle, a rolling or pivoting
foot keeps its ankle or its toe in place.
"""
import numpy as np

import motion_rules as rules

FPS = 30
PACE, SLIDE, SKATE = rules.at("feet.moving"), rules.at("feet.slide"), rules.at("feet.skate")


def _runs(mask):
    edge = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return list(zip(edge[::2], edge[1::2]))


def _speed(track, fps=FPS):
    """Metres per second of each frame, the slower of the steps before and after it."""
    step = np.linalg.norm(np.diff(track[..., [0, 2]], axis=0), axis=-1)*fps
    return np.minimum(np.concatenate((step[:1], step)), np.concatenate((step, step[-1:])))


def standing(foot, fps=FPS, floor=None):
    """Height of the ankle and the toe while this foot stands still, or None. foot: frames x (ankle, toe) x 3.

    A foot held still in the air does not stand: floor is the lowest place any toe reaches nearby.
    """
    still = _speed(foot, fps).max(axis=1) < .1
    if still.sum() < 3:
        return None
    low = foot[still, :, 1]
    lowest = low.sum(axis=1) <= np.percentile(low.sum(axis=1), 25)+.02
    rest = np.median(low[lowest], axis=0)
    return rest if floor is None or rest[1] < floor+.04 else None


def stances(feet, fps=FPS):
    """standing() of the left and the right foot. feet: frames x (left, right) x (ankle, toe) x 3."""
    # Two percent leave room for a frame of noise under the floor.
    floor = np.percentile(feet[:, :, 1, 1].min(axis=1), 2)
    return [standing(feet[:, side], fps, floor) for side in (0, 1)]


def slide_rests(feet, fps=FPS, ground=None):
    """Use a standing opposite foot only for observation, never to plant a foot in an edit."""
    own = stances(feet, fps)
    rests = own.copy()
    if rules.rule() >= 4:
        for side in (0, 1):
            if own[side] is not None:
                continue
            rest = own[1-side]
            if rest is None and ground is not None:
                # With neither foot standing, only a flat track close to the
                # given floor distinguishes a glide from the low part of a stride.
                height = feet[:, side, :, 1]
                if (np.abs(height[:, 1]-ground).max() < .04 and height[:, 0].max() < ground+.10
                        and (np.ptp(height, axis=0) < [.02, .015]).all()):
                    rest = height.min(axis=0)
            if rest is not None and (feet[:, side, :, 1] < rest+[.02, .015]).all(axis=1).any():
                rests[side] = rest
    return own, rests


def excursion(foot, *, editing=False):
    """Furthest simultaneous displacement of ankle and toe. Edits use net travel between keys."""
    span = foot if rules.rule() >= 4 and not editing else foot[-1:]
    return float(np.linalg.norm((span-foot[0])[..., [0, 2]], axis=-1).min(axis=1).max())


def _down(foot, rest):
    return (foot[..., 1] < rest+[.02, .015]).all(axis=1)


def _grounded_span(down, a, b):
    """Trim airborne edges only after the moving run or the two stands qualify."""
    while a < b and not down[a]:
        a += 1
    while b > a and not down[b]:
        b -= 1
    return a, b


def slides(foot, rest=None, fps=FPS, *, evidence=False, editing=False):
    """Runs (first, last, metres) where a foot is down and travels, last frame included."""
    rest = standing(foot, fps) if rest is None else rest
    if rest is None or len(foot) < 4:
        return []
    down = _down(foot, rest)
    moving = _speed(foot, fps).min(axis=1) > PACE
    found = []
    for a, b in _runs(down & moving):
        # At a clip boundary a grounded endpoint still counts toward the minimum duration.
        duration = b-a+int((a > 0 and down[a-1]) or (b < len(foot) and down[b]))
        a, b = max(0, a-1), min(len(foot)-1, b)
        if b-a < .1*fps and (editing or rules.rule() < 5 or duration < .1*fps):
            continue
        # The edit needs the steps into and out of the run. Reports measure only the low frames.
        if evidence or rules.rule() >= 4 and not editing:
            a, b = _grounded_span(down, a, b)
        way = excursion(foot[a:b+1], editing=editing)
        if evidence or way > SLIDE:
            found.append((int(a), int(b), way))
    return found


def drags(foot, rest, floor, fps=FPS, *, evidence=False, editing=False):
    """slides() and the quicker fault beside it: a foot that stands, skates to another place and stands again.

    Two clips stand at slightly different heights, so such a foot can float a centimetre over its rest and still
    never be lifted. floor is the lowest place any toe reaches nearby.
    """
    grounded = evidence or rules.rule() >= 4 and not editing
    if grounded and rest is None:
        rest = standing(foot, fps)
        if rest is None:
            return []
    found = slides(foot, rest, fps, evidence=evidence, editing=editing)
    height = foot[..., 1]
    # Allow both standing endpoints the same 2 cm height difference. Check
    # lift in between against the higher stand, including the stricter toe limit.
    down = (height < rest+.02).all(axis=1) if grounded else None
    still = (foot[:, 1, 1] < floor+.04) & (_speed(foot, fps).min(axis=1) < .25)
    stands = [run for run in _runs(still) if run[1]-run[0] > 1]
    for (_, a), (b, _) in zip(stands, stands[1:]):
        a -= 1
        if grounded:
            # An end that floats is no stand. There the foot is on the ground while it keeps the height of the
            # other stand; on its way up or down it does not.
            kept = [i for i in (a, b) if down[i]]
            if len(kept) < 2:
                a, b = _grounded_span(down & _down(foot, np.maximum(rest, height[kept[0]]) if kept else rest), a, b)
            if a == b or not down[a:b+1].all():
                continue
        lifted = height[a:b+1].max(axis=0) > np.maximum(height[a], height[b])+[.02, .015]
        if lifted.any():
            continue
        way = excursion(foot[a:b+1], editing=editing)
        if way > SKATE and not any(c < b and d > a and dist > SLIDE for c, d, dist in found):
            found.append((int(a), int(b), way))
    return sorted(found)


def supported_drags(ground, rest, floor, things, fps=FPS, *, evidence=False):
    """Return support-relative drags and whether the foot ever stood on a support or the ground."""
    rows, stood = [], rest is not None
    for on, track in things:
        if (base := standing(track[on], fps)) is not None:
            stood = True
            low = np.percentile(track[on][:, 1, 1], 2)
            rows += [(a, b, way, track, base) for a, b, way in drags(track, base, low, fps, evidence=evidence)
                     if on[a:b+1].all()]
    told = [row[:2] for row in rows]
    for a, b, way in drags(ground, rest, floor, fps, evidence=evidence) if rest is not None else ():
        own = [_own_way(on, track, a, b) for on, track in things if on[a:b+1].mean() > .8]
        if not own or min(own) > SLIDE and not any(c <= b and a <= d for c, d in told):
            rows.append((a, b, min([way, *own]), ground, rest))
            continue
        # The support carried the foot. What it slides on for after that is its own, unless it still goes along with the support.
        carriers = [(on, track) for on, track in things if on[a:b+1].mean() > .8]
        for lo, hi in _runs(~np.any([on[a:b+1] for on, _ in carriers], axis=0)):
            c, d = max(a, a+lo-1), a+hi-1
            if hi-lo >= .1*fps and (left := min(excursion(way[c:d+1]) for way in (ground, *(track for _, track in carriers)))) > SLIDE:
                rows.append((c, d, left, ground, rest))
    return rows, stood


def _own_way(on, track, a, b):
    """Extrapolate relative travel over the short gap at either end of a contact."""
    there = a+np.flatnonzero(on[a:b+1])
    way = excursion(track[there])
    return float(way*(b-a)/max(1, there[-1]-there[0]))


def lowest(feet):
    """floor for drags(). feet: frames x (left, right) x (ankle, toe) x 3."""
    return np.percentile(feet[:, :, 1, 1].min(axis=1), 2)


def on_the_spot(feet, root, fps=FPS):
    """Metres per second at which the floor would have to run under a clip that walks without going anywhere. None for other clips."""
    seconds = max(1, len(root)-1)/fps
    if len(root) < 4 or np.linalg.norm((root[-1]-root[0])[[0, 2]])/seconds > .2:
        return None
    toes = feet[:, :, 1]
    side = toes[..., 1].argmin(axis=1)
    step = np.diff(toes[..., [0, 2]], axis=0)*fps
    if rules.rule() >= 4 and (np.linalg.norm(step, axis=2).max(axis=0) < PACE).any():
        return None  # A planted foot rules out a moving floor.
    same = side[1:] == side[:-1]
    if same.sum() < 3:
        return None
    # The lower foot of a clip that travels stays where it is. Here it runs back all the time, in one direction.
    way = np.median(step[np.arange(len(step)), side[1:]][same], axis=0)
    pace = float(np.linalg.norm(way))
    return pace if pace > .4 else None


def worst(data, sk, fps, offset=0, *, ground=None, supports=None, with_part=False):
    """The largest low-foot excursion, or None without a height reference."""
    from motion_quality import foot_indices
    feet = data["posed_joints"][:, foot_indices(sk)].reshape(-1, 2, 2, 3)
    return worst_feet(feet, fps, offset, ground=ground, supports=supports, with_part=with_part)


def worst_feet(feet, fps, offset=0, *, ground=None, supports=None, with_part=False):
    """Measure on the actual reloaded feet or on the master, in Y-up metres."""
    return slide_evidence(feet, fps, offset, ground, supports=supports, with_part=with_part)[0]


def slide_evidence(feet, fps, offset, ground, contact=None, limit=None, *, supports=None, with_part=False):
    """Keep low-foot travel separate from drift measured during classified support."""
    own, rests = slide_rests(feet, fps, ground)
    floor = lowest(feet)
    selection = slice(offset, offset+len(feet))
    known, uncertain = False, False
    peak, interval, part, gap, coverage = 0., None, None, None, []
    for side, rest in enumerate(rests):
        name = ("left", "right")[side]
        foot = feet[:, side]
        things = [(on[selection], track[selection]) for on, track in (supports or {}).get(name, ())]
        rows, stood = supported_drags(foot, rest, floor, things, fps, evidence=True)
        known |= stood
        labels = None if contact is None else contact[:, 2*side:2*side+2].any(axis=1)
        if labels is not None:
            baseline = "standing" if own[side] is not None else "no standing baseline"
            coverage.append(f"{name} {labels.mean():.0%} ({baseline})")
        # A requested drift limit can be tighter than the slide reporting threshold.
        for a, b, way, track, _ in rows:
            span = [a+offset, b+offset+1]
            if track is foot and own[side] is None and way <= SLIDE:
                uncertain = True
                if limit is not None and way > limit:
                    gap = span
                continue
            if way > SLIDE and way > peak:
                peak, interval, part = way, span, name+"-foot"
            # Brief adjustments with some lift need only the usual slide note.
            # A low run outside this foot's labels cannot clear a tighter drift limit.
            if (limit is not None and way > limit and labels is not None and not labels[a:b+1].all()
                    and (way > SKATE or np.ptp(track[a:b+1, :, 1], axis=0).max() < .01)):
                gap = span
    distance = None if (not known or uncertain) and not peak else round(peak, 4)
    metrics = dict(footSlideMetres=distance, footSlideFrames=interval)
    if with_part and part is not None:
        metrics["footSlidePart"] = part
    return metrics, gap, ", ".join(coverage)


def slide_summary(metrics, coverage=""):
    """Separate low moving feet from drift during slow, classified contact."""
    distance = metrics["footSlideMetres"]
    interval = metrics["footSlideFrames"]
    support = metrics.get("contactEvidence", {})
    if distance is None:
        status, note = "unknown", "A standing baseline is missing. Cannot rule out sliding."
    elif distance > 0:
        status = "suspected"
        note = ("Report this low-foot movement even when contact drift is small. "
                "A fast sliding foot can fall outside the contact classifier. Review the interval.")
    else:
        status = "not_detected"
        note = "No qualifying low-foot slide detected. Check contact coverage before judging the whole clip."
    if coverage and distance != 0:
        note += f" Contact coverage by foot is {coverage}."
    return dict(status=status, metres=distance, framesExclusive=interval,
                **(dict(part=metrics["footSlidePart"]) if "footSlidePart" in metrics else {}),
                supportCoverage=support.get("coverage"), plantedDriftMetres=metrics.get("maxContactDriftMetres"),
                note=note)


def remeasure(report, data, sk, start, end):
    """The slides of one join in the finished motion, after every later edit."""
    from motion_quality import foot_indices
    first, last = max(0, start-12), min(len(data["posed_joints"]), end+12)
    feet = data["posed_joints"][first:last, foot_indices(sk)].reshape(-1, 2, 2, 3)
    rests = stances(feet)
    if any(rest is None for rest in rests):
        return report
    known, rows = report["slides"], []
    for side, name in enumerate(("left", "right")):
        for a, b, way in drags(feet[:, side], rests[side], lowest(feet)):
            a, b = a+first, b+first
            if b > start and a < end-1:
                own = any(row["foot"] == name and row["inSource"] and a <= row["endFrame"] and b >= row["startFrame"]
                          for row in known)
                rows.append(dict(foot=name, startFrame=a, endFrame=b, metres=round(way, 4), inSource=own))
    return dict(report, slides=rows)


def _smooth(t):
    t = np.clip(t, 0., 1.)
    return t*t*(3-2*t)


def _arc(t, start, end):
    """Least height of a stepping ankle over where it stands, so it comes down only when it has arrived."""
    way = float(np.linalg.norm((end-start)[[0, 2]]))
    return np.sin(np.pi*np.clip(t, 0., 1.))*min(.07, .03+.15*way)


def _state(foot, rest):
    """True where the foot stands: low and slow. Single frames of noise do not count."""
    down = (foot[..., 1] < rest+[.03, .025]).all(axis=1) & (_speed(foot).min(axis=1) < .25)
    for a, b in _runs(down):
        if b-a < 2 and a > 0 and b < len(down):
            down[a:b] = False
    for a, b in _runs(~down):
        if b-a < 3 and a > 0 and b < len(down):
            down[a:b] = True
    return down


def _handover(x, y, down_x, down_y, busy):
    """(weight, least height, cost, kind) that takes one foot from its track x to its track y, or None.

    The foot changes clips while one of them has it in the air. A foot that stands in both at
    nearly one place simply stays. Otherwise it takes a step of its own while the other foot stands.
    """
    n = len(x)
    frames = np.arange(n)
    gap = np.linalg.norm((x-y)[:, 0][:, [0, 2]], axis=1)
    both = down_x & down_y
    if both.sum() > n/2 and gap[both].max() < .015 and all(b == n or a == 0 for a, b in _runs(~both)):
        return _smooth(frames/(n-1)), None, float(gap.max()), "stays"
    best = None
    for down, which in ((down_x, "outgoing step"), (down_y, "incoming step")):
        for a, b in _runs(~down):
            a, b = max(0, a-1), min(n-1, b)
            # Up to this step the foot must be fine on its old track, and after it on the new one.
            if b-a < 5 or not (down_x[:a].all() if which == "incoming step" else True):
                continue
            cost = gap[b]/(b-a)*6 + .002*abs((a+b)/2-n/2)
            if best is None or cost < best[2]:
                best = _smooth((frames-a)/(b-a)), _arc((frames-a)/(b-a), x[a, 0], y[b, 0]), float(cost), which
    if best:
        return best
    length = int(np.clip(round(8+30*gap.mean()), 8, 14))
    for a in sorted(range(1, n-length-1), key=lambda a: abs(a+length/2-n/2)):
        if busy[a:a+length+1].any() or not both[a:a+length+1].all():
            continue
        t = (frames-a)/length
        return _smooth(t), _arc(t, x[a, 0], y[a+length, 0]), .25+float(gap[a]), "added step"
    return None


def _peak(path):
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).max())*FPS


def _raised(feet, rest):
    """True where both feet are up."""
    return np.stack([(feet[:, s, :, 1] > rest[s]+[.04, .035]).all(axis=1) for s in (0, 1)], axis=1).all(axis=1)


def _flexion(xyz, legs):
    """Smallest bend of either knee in degrees."""
    least = 180.
    for top, mid, end in legs:
        a, b = xyz[:, mid]-xyz[:, top], xyz[:, end]-xyz[:, mid]
        cosine = (a*b).sum(axis=1)/(np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1))
        least = min(least, float(np.degrees(np.arccos(np.clip(cosine, -1, 1))).min()))
    return least


def feet_first(r, p, v, q, w, x, y, sk, rest, body):
    """Join two aligned overlaps so that no standing foot is dragged.

    r, p: outgoing overlap. v, q: incoming. w: body weight of the incoming clip, frames x 1.
    x, y: their feet, frames x (left, right) x (ankle, toe) x 3. body: the plain fade, kept above
    the legs. Returns the best of a few horizontal shifts of the incoming clip as (rotations, root,
    shift, details), or None. A dragged foot looks bad, a hovering body or a whipping leg looks
    worse, so a candidate that does either is no candidate.
    """
    from compose import fk, mix
    from motion_edit import solve_limb
    from motion_quality import effector_index, pose_tracks
    n = len(r)
    down = [[_state(track[:, side], rest[side]) for side in (0, 1)] for track in (x, y)]
    shifts = {"body": np.zeros(3)}
    for side, name in enumerate(("left foot", "right foot")):
        # Where the outgoing clip last stands on this foot is where the incoming clip should have it.
        last, first = np.flatnonzero(down[0][side]), np.flatnonzero(down[1][side])
        if len(last) and len(first):
            step = x[last[-1], side, 0]-y[first[np.abs(first-last[-1]).argmin()], side, 0]
            shifts[name] = np.array([step[0], 0., step[2]])
    legs = []
    for joint in ("left-foot", "right-foot"):
        end = effector_index(sk, joint)
        legs.append((int(sk.joint_parents[int(sk.joint_parents[end])]), int(sk.joint_parents[end]), end))
    joints = [i for leg in legs for i in leg]

    def turn(rotations):
        a = rotations[:, joints]
        return float(np.degrees(np.arccos(np.clip((np.einsum("tjab,tjab->tj", a[1:], a[:-1])-1)/2, -1, 1))).max())

    hover = _raised(x, rest) | _raised(y, rest)
    quick = max(25., 1.5*turn(body))
    sources = [pose_tracks(a, b, sk, FPS) for a, b in ((r, p), (v, q))]
    bend = min(_flexion(part["posed_joints"], legs) for part in sources)
    faded = p*(1-w)+q*w
    pace, rise = _peak(faded[:, [0, 2]]), _peak(faded[:, [1]])
    best = None
    for name, shift in shifts.items():
        if np.linalg.norm(shift) > .45:
            continue
        moved = y+shift
        plan, busy = [None, None], np.zeros(n, dtype=bool)
        # The foot that is never in the air steps last, when it is known where the other one stands.
        order = sorted((0, 1), key=lambda side: (down[0][side] & down[1][side]).all())
        for side in order:
            plan[side] = _handover(x[:, side], moved[:, side], down[0][side], down[1][side], busy)
            if plan[side] is None:
                break
            weight = plan[side][0]
            busy |= (weight > 0) & (weight < 1) if plan[side][3] != "stays" else False
        if None in plan:
            continue
        root = p*(1-w)+(q+shift)*w
        if _peak(root[:, [0, 2]]) > max(1., 1.3*pace):
            continue
        targets = [x[:, s, 0]*(1-plan[s][0][:, None])+moved[:, s, 0]*plan[s][0][:, None] for s in (0, 1)]
        for s in (0, 1):
            if plan[s][1] is not None:
                targets[s][:, 1] = np.maximum(targets[s][:, 1], np.where(plan[s][1] > 0, rest[s][0]+plan[s][1], -np.inf))
        data = pose_tracks(body, root, sk, FPS)
        # A leg that cannot reach its place lowers the body a little.
        drop = np.zeros(n)
        for s, joint in enumerate(("left-foot", "right-foot")):
            end = effector_index(sk, joint)
            mid = int(sk.joint_parents[end])
            top = int(sk.joint_parents[mid])
            xyz = data["posed_joints"]
            length = .995*(np.linalg.norm(xyz[0, mid]-xyz[0, top])+np.linalg.norm(xyz[0, end]-xyz[0, mid]))
            away = targets[s]-xyz[:, top]
            flat = np.linalg.norm(away[:, [0, 2]], axis=1)
            drop = np.maximum(drop, -away[:, 1]-np.sqrt(np.maximum(0., length**2-flat**2)))
        if drop.max() > .06:
            continue
        if drop.max() > 1e-4:
            wide = np.max([np.pad(drop, (4, 4))[k:k+n] for k in range(9)], axis=0)
            drop = np.convolve(np.pad(wide, 4, mode="edge"), np.hanning(11)[1:-1]/np.hanning(11).sum(), "valid")
            drop *= _smooth(np.minimum(np.arange(n), np.arange(n)[::-1])/max(3, n//3))
            root = root-np.outer(drop, [0., 1., 0.])
            if _peak(root[:, [1]]) > max(.45, 1.3*rise):
                continue
            data = pose_tracks(body, root, sk, FPS)
        out = body.copy()
        turned = data["global_rot_mats"].copy()
        for s, joint in enumerate(("left-foot", "right-foot")):
            end = effector_index(sk, joint)
            first, second = (part["global_rot_mats"][:, end] for part in sources)
            turned[:, end] = mix(first[:, None], second[:, None], plan[s][0][:, None, None], continuous=True)[:, 0]
        data["global_rot_mats"] = turned
        for s, joint in enumerate(("left-foot", "right-foot")):
            end = effector_index(sk, joint)
            delta = targets[s]-data["posed_joints"][:, end]
            delta[np.linalg.norm(delta, axis=1) < 1e-8] = [0., 2e-9, 0.]
            solve_limb(out, data, sk, joint, delta)
            # The toes go with the foot, not with the body.
            toe = [i for i in range(len(sk.joint_parents)) if int(sk.joint_parents[i]) == end]
            for i in toe:
                out[:, i] = mix(r[:, [i]], v[:, [i]], plan[s][0][:, None, None], continuous=True)[:, 0]
        out[0], out[-1] = r[0], v[-1]
        xyz = fk(out, root)
        toes = [[i for i in range(len(sk.joint_parents)) if int(sk.joint_parents[i]) == leg[2]][0] for leg in legs]
        feet = np.stack([xyz[:, [leg[2], toe]] for leg, toe in zip(legs, toes)], axis=1)
        if ((_raised(feet, rest) & ~hover).sum() >= 3 or turn(out) > quick
                or _flexion(xyz, legs) < min(3., bend-2.)):
            continue
        missed = np.linalg.norm(feet[:, :, 0]-np.stack(targets, axis=1), axis=-1)
        cost = (sum(part[2] for part in plan)+.5*float(np.linalg.norm(shift))+4*float(missed[1:-1].max())
                + 2*float(drop.max()))
        if best is None or cost < best[0]:
            best = cost, out, root, shift, dict(
                alignedOn=name, shiftXZMetres=[round(float(shift[0]), 4), round(float(shift[2]), 4)],
                left=plan[0][3], right=plan[1][3], maxMissMetres=round(float(missed.max()), 4),
                loweredMetres=round(float(drop.max()), 4))
    return best and best[1:]
