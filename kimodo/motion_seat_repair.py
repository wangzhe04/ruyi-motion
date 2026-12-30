"""Advisory only: no public input fields, authored poses or task checks are mutated."""
from dataclasses import dataclass
import numpy as np
import motion_seat_geometry as geometry
import motion_seat_trajectory as trajectory
import motion_seat_hands as hands
import motion_seat_kinematics as kine
import motion_seat_advice as advice
import motion_seat_review as review
import motion_seat_balance as balance


@dataclass(frozen=True)
class Draft:
    request: dict
    plan: dict
    edits: tuple
    seat: object
    trial: object
    rise: np.ndarray
    arms: tuple


def propose(stage,steps,solve):
    """Measure the unmodified delivered take. solve(hip, hands) -> Stage uses
    the original post-style plan and corrections in real metres. The return
    value is a proposal only. Publish and assess it again before considering it.
    'plan' is strictly solver-private; never accept it as a public request."""
    seat,why=geometry.measure(stage)
    if why:return None,why
    why=geometry.eligible(stage,seat)
    if why:return None,why
    if (stage.local is None or not np.isfinite(stage.local).all() or not np.isfinite(stage.root).all()
            or any(k in steps for k in ('_panelReach','pelvisShift'))):
        return None,'unavailablePlan'
    hip=trajectory.vertical(stage,seat)
    if hip is None:return None,'bounds'
    hip,latest=balance.calibrated(stage,seat,solve,hip)
    def trial(h):
        nonlocal latest
        latest=solve(hip,h)
        return latest
    arms,why=hands.suggest(stage,latest,seat,trial,half=kine.midframes(stage))
    if why:return None,why
    q,_,plan,edits=advice.prepare(steps,latest,seat,hip,arms)
    return Draft(q,plan,tuple(edits),seat,latest,hip,tuple(arms)),None


def inspect(original,saved,draft):
    """Post-publication independent geometry checks. All engine checks remain mandatory."""
    seat=draft.seat
    new,why=review.check_seat(saved,seat)
    audit=kine.verify(original,saved,seat)
    failures=review.veto(audit,seat)
    if why:failures.insert(0,why)
    return new,audit,failures
