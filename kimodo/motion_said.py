"""A stable code, and the numbers, for the sentences in which the engine says what it found.

The solvers and the checks write sentences. A program that wants to say the same in another language needs a name for each of them that does not change, and
the things in it as data: the part of the body, the thing, how much and the limit. They are read from the sentence, so old jobs have them too and no saved
answer changes. A sentence that is not known here keeps the code of its list. Every sentence that the engine appends is held against this table by
test_motion_findings, so a reworded one is noticed there. The codes are listed in MOTION_2.md.

Standard library only: the program that answers has no numpy loaded."""
import re

_N = r"-?\d+(?:\.\d+)?"


def _rule(code, pattern, unit=None):
    """In a pattern: %p the part of the body, %o the thing, %v how much, %l the limit. # is a number."""
    pattern = pattern.replace("%v", f"(?P<v>{_N})").replace("%l", f"(?P<l>{_N})").replace("#", _N)
    pattern = pattern.replace("%p", r"(?P<p>[\w.'-]+(?: (?:hand|foot|knee|arm|leg|thigh|shin|wrist|forearm|elbow|toes|torso|head))?)")
    pattern = pattern.replace("%o", r"'?(?P<o>[^'\"]+?)'?")
    return code, re.compile(pattern), unit


# The first that matches wins.
RULES = [_rule(*row) for row in (
    # Reach, hands and feet
    ("out_of_reach_note", r"%p is (?:too close to the \w+ by )?%v m\b.*?at frame # \(frames # to #\)\. .*(?:[Mm]ove the pelvis|stays at its last place)", "m"),
    ("out_of_reach_note", r"%p is .+? at frame # \(frames # to #\)\. .*(?:[Mm]ove the pelvis|stays at its last place)"),
    ("position_missed", r"%p at frame # misses its position by %v m", "m"),
    ("wrist_off", r"The (?P<p>\w+ wrist) is at \w+ %v at frame #, not at %l", "degrees"),
    ("palm_off", r"The %p palm faces %v degrees away", "degrees"),
    ("held_tip_off", r"What the %p holds points %v degrees off", "degrees"),
    ("direction_missed", r"the %p.*? misses the asked direction by %v degrees", "degrees"),
    ("contact_drift", r"%p drifts %v m at frame # while it should stay on %o\.", "m"),
    ("foot_slips", r"The %p is in support up to frame #, but its place there is %v m away", "m"),
    ("foot_pivot_off", r"The %p turns on its \w+, so at frame # it stands %v m from the place", "m"),
    ("long_step", r"The (?P<p>\w+ foot) travels %v m in one step", "m"),
    ("knee_turns_back", r"The (?P<p>\w+) knee turns back by %v degrees", "degrees"),
    ("head_short_of_look", r"The head stops %v degrees short of lookAt", "degrees"),
    ("long_way_round", r"%o swings %v degrees round between frames # and #, though it points only %l degrees", "degrees"),
    # Pelvis and floor
    ("pelvis_off_in_flight", r"The pelvis position at frame # is %v m off", "m"),
    ("pelvis_slides", r"The pelvis slides %v m on its support", "m"),
    ("pelvis_lowered", r"The pelvis was lowered %v m", "m"),
    ("pelvis_sinks", r"The pelvis sinks %v m at frame", "m"),
    ("toes_below_floor", r"The toes are %v m below the floor", "m"),
    ("foot_below_floor", r"A foot is %v m below the floor", "m"),
    ("below_floor", r"The %p is %v m below the floor", "m"),
    ("slides_on_floor", r"The body slides %v m over the floor", "m"),
    # Bodies, limbs and things
    ("thing_through", r"%p goes right through %o at frame # .*?it is %v m past", "m"),
    ("thing_inside", r"%p is %v m inside '(?P<o>[^']+)' ", "m"),
    ("legs_through", r"The %p is %v m inside the (?P<o>.+?) at frame .*measured on the skin", "m"),
    ("hand_in_torso", r"The %p is %v m inside the (?P<o>.+?) at frame # \(frames # to #\)\. Place the hand", "m"),
    ("limbs_through", r"The %p is %v m inside the (?P<o>.+?) at frame", "m"),
    ("held_through_body", r"%o in the (?P<p>\w+) hand goes %v m deep through the", "m"),
    ("people_move_apart", r"Move (?P<o>.+?) at least %v m towards", "m"),
    ("people_in_each_other", r"(?P<o>.+?) stand in each other from frame"),
    ("people_pass_through", r"'s (?P<p>[\w -]+?) goes through (?P<o>.+?) between the frames"),
    ("people_overlap", r"'s (?P<p>[\w -]+?) is %v m inside (?P<o>.+?) at frame", "m"),
    ("people_overlap", r"(?P<p>.+?) is %v m inside (?P<o>.+?) at frame # \(frames # to #\)\. .*(?:meet there)", "m"),
    # Holding and letting go
    ("snap_pulls", r"snap pulls %o %v m into the (?P<p>\w+)", "m"),
    ("taken_from_afar", r"The (?P<p>\w+) takes %o at frame # from %v m away", "m"),
    ("askew_in_hand", r"%o lies %v degrees askew in the (?P<p>\w+)", "degrees"),
    ("other_way_round", r"%o lies the other way round in the (?P<p>\w+)"),
    ("jumps_when_let_go", r"%o jumps when it is let go: .*?%v m away", "m"),
    ("let_go_moving", r"%o is let go at frame # while the (?P<p>\w+) still moves %v m/s", "m/s"),
    ("put_down_beside", r"%o is put down at frame # %v m beside", "m"),
    ("thing_ends_below_floor", r"%o ends %v m below the floor", "m"),
    ("thing_flies_off", r"%o leaves the (?P<p>\w+?)Hand at frame # with %v m/s", "m/s"),
    # Blows, accents and rhythm
    ("blow_spent", r"The blow at frame # lands with %v m/s, and %p was fastest", "m/s"),
    ("blow_stops_short", r"The blow at frame # should go through, but %p has only %v m/s", "m/s"),
    ("blow_is_a_touch", r"The blow at frame # lands with %v m/s, which is a touch", "m/s"),
    ("swing_loses_speed", r"The tip of %o loses its speed at frame #"),
    ("accents_run_on", r"%v of %l accents do not stop on their frame"),
    ("accent_weak", r"The accent at frame # moves nothing faster than %v m/s", "m/s"),
    ("accent_off_beat", r"The accent at frame # is %v frames", "frames"),
    ("rhythm_even", r"The rhythm may be too even"),
    # How it moves
    ("foot_shoots", r"The (?P<p>\w+) foot shoots %v m", "m"),
    ("walks_sideways", r"The body walks sideways for %v m", "m"),
    ("arms_hang_still", r"Both arms hang still while the person takes %v steps"),
    ("never_stands_up", r"The person never stands up: .*?bent by %v degrees", "degrees"),
    ("walk_crouched", r"The walk in frames # to # is done on bent knees \(%v degrees", "degrees"),
    ("steps_by_hand", r"%v footsteps in frames # to # were placed by hand"),
    ("jump_stiff", r"The jump from frame # to # looks stiff"),
    ("flight_high", r"The flight # to # rises %v m\. People reach about %l", "m"),
    ("flight_turn_uneven", r"The body turns %v degrees in the flight", "degrees"),
    ("flight_turn_short_way", r"pelvis\.\w+ goes from # to # in the flight"),
    ("teleport", r"The character teleports: its root moves %v m", "m"),
    # Joins, loops and clips
    ("join_turn", r"At the join at frame # %p turns %v degrees in one frame", "degrees"),
    ("joins_rough", r"^(?:[^:]+: )?Rough joins"),
    ("time_map_reverted", r"Nothing was retimed"),
    ("expected_frames_old", r"expectedFrames names the length"),
    ("walk_and_spot_joined", r"Clips that walk on the spot"),
    ("clip_short", r"Clip # takes only %v frames of its source", "frames"),
    ("loop_played_again", r"plays the closed loop of clip"),
    ("clip_turned", r"Clip # was turned by %v degrees", "degrees"),
    ("root_dropped", r"Multi-clip, loop, time map or root edit"),
    ("loop_sways", r"The loop ends where it starts, but the body moves up to %v m", "m"),
    ("frames_left_out", r"leaves out the last %v frames of base", "frames"),
    ("loop_end_apart", r"%o ends %v m away from where it begins", "m"),
    ("draft", r"This is a draft"),
    ("warnings_left_out", r"%v more warnings are left out"),
    # Scenes of several people
    ("touch_off", r"(?P<p>\S+) is %v m away from its place on %o at frame", "m"),
    ("touch_short", r"(?P<p>\S+) stops %v m away from %o at frame", "m"),
    ("touch_weak", r"It lands with only %v m/s", "m/s"),
    ("touch_hand_off", r"%p's hand is %v m away from its place", "m"),
    ("thing_handover_jerks", r"%o changes its speed by %v m/s", "m/s"),
    ("scene_moved", r"Scene # was moved by %v m", "m"),
    ("performer_glides", r"%p is %v m away from where scene # left", "m"),
    ("foot_slides_at_join", r"'s (?P<p>\w+ foot) slides %v m while it is down at the join", "m"),
    ("travel_uneven", r"%p travels %v m more or less than the others", "m"),
    ("scene_things_lost", r"What stands in the world of scene # was left out"),
    ("scene_too_long", r"The finished takes go on to frame"),
    ("no_room_for_life", r"The life of .+? has no room"),
    # Performances, things and files beside them
    ("frames_of_take_left_out", r"The take has the frames 0 to # ?\. Left out|The take has the frames 0 to #\. Left out"),
    ("no_hit_found", r"No hit was found in this take"),
    ("feet_off_floor", r"The feet are above the floor at %v m", "m"),
    ("limb_out_of_reach_styled", r"The %p is up to %v m from where it was", "m"),
    ("hits_without_beat", r"%v of %l hits have no beat"),
    ("held_left_out", r"What the hands hold was left out"),
    ("held_things_left_out", r"Things held in a hand were left out"),
    ("things_rest_outside", r"Things that belong to a part of the motion rest"),
    ("thing_turns_at_join", r"%o turns (?:by )?%v degrees", "degrees"),
    ("thing_shifts_at_join", r"%o changes its place in the \w+ by %v m", "m"),
    ("thing_jumps_at_join", r"%o jumps by %v degrees at frame", "degrees"),
    ("things_in_world", r"so its things are placed in the world|The .+?, so its things"),
    ("performer_things_stay", r"is one performer of a scene"),
    ("things_scale_differs", r"The things of clip # were left out: characterScale"),
    ("things_apart", r"of clip # stands %v m from where an earlier clip has it", "m"),
    ("things_world_lost", r"What stands in the world of clip # was left out"),
    ("things_damaged", r"The things of clip # were left out because .+?objects\.json"),
    ("thing_in_world", r"The thing %o stands in the world"),
    ("loose_parts_kept_first", r"Only the first \S+ of # loose parts"),
    ("face_and_loose_left_out", r"The face and the loose parts were left out"),
    ("loose_scale_differs", r"The loose parts of clip # were left out: characterScale"),
    ("face_damaged", r"The face of clip # was left out"),
    ("loose_origin_unknown", r"The loose parts of clip # were left out, because chains\.json"),
    ("loose_made_differently", r"%o is made differently in clip"),
    ("hair_cloth_left_out", r"Hair and cloth were left out"),
    ("set_has_character_only", r"A set of clips has the character alone"),
    ("file_not_made", r"could not be made.*delivered without that|Not all files beside the motions|scene\.glb could not be made"),
    ("notes_left_out", r"%v more notes about things are left out"),
)]

CODES = sorted({code for code, _, _ in RULES})
_BODY = re.compile(r"(left|right)[- ]?(Hand|Foot|Knee|Arm|Leg|Thigh|Shin|Wrist|Forearm|Elbow|Toes|hand|foot|knee|arm|leg|thigh|shin|wrist|forearm|elbow|toes)")


def _part(text):
    """leftHand, left hand and left-hand are one part."""
    found = _BODY.fullmatch(text)
    return f"{found[1]}-{found[2].lower()}" if found else text.strip("'\"")


def said(text):
    """code, value, limit, unit, part, object of this sentence, as far as it says them; {} for a sentence that is not in the table."""
    for code, pattern, unit in RULES:
        found = pattern.search(text)
        if not found:
            continue
        groups = {key: value for key, value in found.groupdict().items() if value}
        made = dict(code=code)
        for key, name in (("v", "value"), ("l", "limit")):
            if key in groups:
                made[name] = float(groups[key])
        if unit and "value" in made:
            made["unit"] = unit
        if "p" in groups:
            made["part"] = _part(groups["p"])
        if "o" in groups:
            made["object"] = groups["o"][:80]
        return made
    return {}
