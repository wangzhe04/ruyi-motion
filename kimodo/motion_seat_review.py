"""Read-only eligibility and hand/seat vetoes, independent of any solver layer."""
import numpy as np
import motion_seat_geometry as geo


def bearing(gaps,soft):
    """Plausible physical seat: no deep puncture, 3 points within +5mm."""
    return (gaps[:,0]>=-soft-.005)&(gaps[:,2]<=.005)


def check_seat(stage,base):
    """A suggestion must not postpone either old proximity or plausible loading.
    Hold limits have no extra millimetres and use the original timeline."""
    new,why=geo.measure(stage)
    if why:return None,why
    first=min(base.still,base.fixed)
    if new.touch!=base.touch:
        return None,'nearPhaseChanged'
    if new.fixed!=base.fixed or new.solid.name!=base.solid.name:
        return None,'differentSeat'
    gaps=new.gaps
    old=bearing(base.gaps,base.soft)
    now=bearing(gaps,base.soft)
    if np.any((old&~now)[base.touch:]):
        return None,'lostBearing'
    if np.any(gaps[base.touch:,0]<-base.soft):
        return None,'tooDeep'
    if np.any(gaps[first:,2]>0.) or np.any(stage.root[first:,1]<=base.top):
        return None,'unsupported'
    if np.any(new.hits[base.touch:]<3):
        return None,'lostNear'
    return new,None


def veto(audit,seat):
    """No new hand crossing, loss of previous measured clean contacts, or planted foot motion."""
    vetoes=[]
    for when in ('hands','half'):
        result=audit[when]
        if result['missed']:vetoes.append('lostClean'+when.title())
        if result['newClips']:vetoes.append('newHandCross'+when.title())
        if result['newSurface']:vetoes.append('handObstacle'+when.title())
    lo,hi=audit['seatHalf']
    if lo < -seat.soft*1000. or hi>0.:vetoes.append('seatBetweenFrames')
    feet=audit['feet']
    if feet['footLost'] or feet['afterAir'] or feet['footDeltaMM']>.5:
        vetoes.append('foot')
    if feet['footLowMM'][1]<feet['footLowMM'][0]-.1:
        vetoes.append('shoeFloor')
    if feet['comDeltaMM']>5.*seat.size:vetoes.append('horizontalCOM')
    # Before and after seating, compare static support with the original. The
    # projected acceleration is also recorded. It is not a multi-contact solver.
    for i in (0,2):
        old=feet['before'][i];new=feet['after'][i]
        if not old[0] or not new[0] or new[0]<old[0] or new[1]>old[1] or min(0.,new[2])<min(0.,old[2])-.5:
            vetoes.append('staticCOM')
    # For multi-height contact use the same force-line projection both before
    # and after. Retain the ground-only calculation, too, for comparison.
    old,new=feet['projectedAtEachHeight']
    if sum(s[0] for s in new)<sum(s[0] for s in old) or sum(s[1] for s in new)>sum(s[1] for s in old):
        vetoes.append('dynamicCOM')
    if len(audit['after']['stops'])>len(audit['before']['stops']):vetoes.append('newStop')
    return vetoes
