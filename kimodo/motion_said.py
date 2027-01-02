"""A stable code, and the numbers, for the sentences in which the engine says what it found.

The solvers, the checks and the imports write sentences. A program that wants to say the same in another language needs a name for each of them that does not
change, and the things in it as data: the part of the body, the thing, the person, how much. They are read from the sentence, so old jobs have them too and no
saved answer changes. A sentence that is not known here keeps the code of its list. test_motion_said finds the sentences in the source and wants a real
example of each, so a new or reworded one is noticed there. The codes and what comes with them are listed in MOTION_2.md.

Standard library only: the program that answers has no numpy loaded."""
import re

_N = r"-?\d+(?:\.\d+)?"
_PART = r"(?:[Ll]eft|[Rr]ight)(?:[-_ ]?upper[- ]arm|Hand wrist|[-_ ]?\w+(?:-\w+)*)|[A-Za-z][\w-]*"
_SIDED = ("hand", "fingers", "wrist", "forearm", "elbow", "upper-arm", "arm", "shoulder", "chest", "ribs", "waist", "hip", "thigh", "knee", "shin", "leg", "ankle", "foot", "toes", "cheek", "jaw")
# Every name of a part of the body that comes with a code. Whose left and right it is: that of the person.
PARTS = frozenset(("head", "forehead", "chin", "back-of-head", "neck", "chest", "breastbone", "belly", "back", "upper-back", "lower-back", "spine", "torso", "pelvis",
                   *(f"{side}-{name}" for side in ("left", "right") for name in _SIDED)))
_SAME = {"fore-arm": "forearm", "hand-wrist": "wrist", "toe": "toes", "collar": "shoulder", "hips": "pelvis", "waist": "spine", "one": "foot"}
_BONES = {"arm": "upper-arm", "leg": "thigh", "jaw": "head", "eye": "head"}     # As the skeleton calls them: LeftArm goes from the shoulder to the elbow.
_BESIDE = re.compile(r"^(?:touches\[\d+\]|Take [^:]+|Candidate \d+): ")       # Whose sentence it is, before the sentence.
_PLACES = dict(p="part", q="other", h="hand")
_WORDS = dict(o="object", O="object", w="person", x="partner")


def part(name):
    """leftHand, left hand, left-hand and the bone LeftHand are one part. None for what is no part of a person."""
    words = [word.lower() for word in re.findall(r"[A-Z]?[a-z]+", name) if word not in ("skel", "pitch", "roll", "yaw", "base", "Base", "End")]
    side, words = (words[0]+"-", words[1:]) if words[:1] in (["left"], ["right"]) else ("", words)
    rest = "-".join(words)
    if name[:1].isupper():
        rest = "fingers" if rest.startswith("hand-") else _BONES.get(rest, rest)
        side = "" if rest == "head" else side
    if rest != "waist" or not side:
        rest = _SAME.get(rest, rest)
    return side+rest if side+rest in PARTS else None


def _rule(code, pattern, unit=None):
    """The beginning of a sentence. In a pattern: # is a number, %v how much, %l the limit, %n(name) a number with that name, %p the part of the body, %q the
    other part, %h the hand that holds, %t a part or a thing, %o a thing in quotes, which may have one in its name, %u a thing without quotes, %w the person, %x the other person."""
    name = r"[a-z][a-z0-9_]*"
    for short, long in (("%o", "(?:'(?P<o>.+?)'|\"(?P<O>.+?)\")"), ("%u", "(?P<o>.+?)"), ("%t", r"(?P<t>[\w.-]+(?: \w+)*?)"), ("%w", f"(?P<w>{name})"), ("%x", f"(?P<x>{name})"), ("%p", f"(?P<p>{_PART})"),
                        ("%q", f"(?P<q>{_PART})"), ("%h", f"(?P<h>{_PART})"), ("%v", "(?P<v>#)"), ("%l", "(?P<l>#)")):
        pattern = pattern.replace(short, long)
    return code, re.compile(re.sub(r"%n\((\w+)\)", r"(?P<n_\1>#)", pattern).replace("#", _N)), unit


# The first that matches wins.
RULES = [_rule(*row) for row in (
    # Reach, hands and feet
    ("hands_exchanged", r"leftHand and rightHand look exchanged: in every pose that places both, the left palm is on the person's right of the right one, by %v m at frame #", "m"),
    ("out_of_reach_note", r"%p is %v m out of reach at frame #", "m"),
    ("pelvis_followed", r"The pelvis moved %v m in frames # to #\. The %p miss fell from %n(before) to %n(after) m", "m"),
    ("pelvis_held", r"The pelvis stayed on its track because "),
    ("too_close_to_fold", r"%p is too close to the \w+ by %v m: the \w+ cannot fold further", "m"),
    ("position_missed", r"%p at frame # misses its position by %v m", "m"),
    ("wrist_off", r"The %p is at \w+ %v at frame #, not at %n(asked)\.", "degrees"),
    ("palm_off", r"The %p palm faces %v degrees away from the asked direction", "degrees"),
    ("held_tip_off", r"What the %p holds points %v degrees off at frame", "degrees"),
    ("direction_missed", r"(?:What|The thumb side of) the %p(?: holds)? misses the asked direction by %v degrees", "degrees"),
    ("contact_drift", r"%p drifts %v m at frame # while it should stay on (?:(?:world|touches\[\d+\])\.|%u\.(?:$| On a clip ))", "m"),
    ("contact_cannot_stay", r"The %p steps between frames # and #, so it cannot stay in its contact # to #"),
    ("foot_slips", r"The %p is in support up to frame #, but its place there is %v m away", "m"),
    ("heel_raised", r"On the %p, the heel comes up by %v degrees at frame #", "degrees"),
    ("seat_walk_in", r"The steps end in a seated pose on %o at frame #\."),
    ("seat_facing_back", r"At frame # the pelvis faces the back of %o, %v degrees from the seat's forward direction", "degrees"),
    ("foot_pivot_off", r"The %p turns on its \w+, so at frame # it stands %v m from the place", "m"),
    ("long_step", r"The %p travels %v m in one step between", "m"),
    ("knee_turns_back", r"The %p turns back by %v degrees between", "degrees"),
    ("leg_twisted", r"The %p stays planted while the pelvis faces %v degrees away from it", "degrees"),
    ("head_short_of_look", r"The %p stops %v degrees short of lookAt", "degrees"),
    ("long_way_round", r"%o swings %v degrees round between frames # and #, though it points only %n(needed) degrees further", "degrees"),
    # Pelvis and floor
    ("pelvis_off_in_flight", r"The pelvis position at frame # is %v m off", "m"),
    ("pelvis_slides", r"The pelvis slides %v m on its support", "m"),
    ("pelvis_lowered", r"The pelvis was lowered %v m at frame", "m"),
    ("pelvis_sinks", r"The pelvis sinks %v m at frame", "m"),
    ("pelvis_too_fast", r"The pelvis moves at %v m/s at frame", "m/s"),
    ("turn_goes_back", r"(?:pitch|roll)Degrees goes from # back to # through upright"),
    ("toes_below_floor", r"The toes are %v m below the floor", "m"),
    ("foot_below_floor", r"A foot is %v m below the floor", "m"),
    ("below_floor", r"The %p is %v m below the floor at frame", "m"),
    ("slides_on_floor", r"The body slides %v m over the floor", "m"),
    # Bodies, limbs and things
    ("thing_through", r"%p goes right through %o at frame # .*?: it is %v m past the side", "m"),
    ("thing_inside", r"%p is %v m inside %o (?:at frame|\(frames)", "m"),
    ("load_inside", r"'.+?' on %o is %v m inside '", "m"),
    ("load_cuts_corner", r"%o takes the short way from frame # to #: the body turns by %v degrees", "degrees"),
    ("hand_in_air", r"The %p stays %v m over the thigh in frames", "m"),
    ("cup_not_at_lips", r"The request says '.+?', but (?:%o comes|no hand comes) (?:no )?nearer than %v m to the lips", "m"),
    ("legs_through", r"The %p is %v m inside the %q (?:at frame .*measured on the skin|\(frames # to #, most at #\))", "m"),
    ("hand_in_torso", r"The %p is %v m inside the %q at frame # \(frames # to #\)\. Place the hand", "m"),
    ("limbs_through", r"The %p is %v m inside the %q at frame", "m"),
    ("held_through_body", r"%o in the %h goes %v m deep through the %p at frame", "m"),
    ("joint_snaps", r"%p turns %v degrees from frame # to #\. Look at it", "degrees"),
    ("ankle_wrung_in_clip", r"The %p is turned %v degrees about its shin in the clip already", "degrees"),
    ("ankle_wrung", r"The %p is turned %v degrees about its shin", "degrees"),
    ("wrist_wrung", r"The %p is turned %v degrees about its forearm", "degrees"),
    ("people_in_each_other", r"%w and %x stand in each other from frame"),
    ("people_pass_through", r"%w's %p goes through %x's %q between the frames"),
    ("people_overlap", r"%w's %p is %v m inside %x's %q at frame", "m"),
    ("held_through_partner", r"%o of %w goes %v m deep through %x's %p at frame", "m"),
    # Holding and letting go
    ("snap_pulls", r"snap pulls %o %v m into the %p within", "m"),
    ("taken_from_afar", r"The %p takes %o at frame # from %v m away", "m"),
    ("taken_from_afar", r"The %p takes %o at frame #.*?, but neither palm nor fingers touch it: it floats %v m from them", "m"),
    ("askew_in_hand", r"%o lies %v degrees askew in the %p from", "degrees"),
    ("other_way_round", r"%o lies the other way round in the %p from"),
    ("jumps_when_let_go", r"%o jumps when it is let go: .*? at frame #, %v m away", "m"),
    ("moves_without_hand", r"At frame # %o has moved %v m without the %p\. The hand is %n(away) m away\.", "m"),
    ("no_hand_assigned", r"No hand is assigned to %o\. At frame # the nearest palm \(%p\) is %v m from", "m"),
    ("hand_taken_for_idle", r"The %p was taken for idle at frame # and hangs %v m from its place", "m"),
    ("elbow_above_shoulder", r"The %p stands above the shoulder at frame #\."),
    ("part_waits", r"%o waits from frame # to frame # for the %p\."),
    ("let_go_moving", r"%o is let go at frame # while the %p still moves %v m/s", "m/s"),
    ("put_down_beside", r"%o is put down at frame # %v m beside where it was taken, tilted by %n(tilted) degrees", "m"),
    ("thing_ends_below_floor", r"%o ends %v m below the floor", "m"),
    ("thing_flies_off", r"%o leaves the %p at frame # with %v m/s", "m/s"),
    ("thing_floats", r"%o floats %v m from %w's %p when its hold begins", "m"),
    ("base_things_again", r"The base already holds "),
    ("base_things_left_out", r"The base also has "),
    # Doors, drawers and other parts that move. Where the interaction report has a word for the same, it is that word.
    ("moves_alone", r"%o moves by itself from frame"),
    ("moves_alone", r"%o gets faster at frame # .*? while nobody is on it"),
    ("stops_dead", r"%o stops dead at frame"),
    ("hand_flies", r"%o drags the %p along with %v m/s", "m/s"),
    ("too_heavy", r"%o takes %v N of the %p at frame", "N"),
    ("part_not_shut", r"%o ends %v degrees open and is not shut", "degrees"),
    ("part_not_shut", r"%o ends %v m open and is not shut", "m"),
    ("part_does_not_latch", r"%o comes to its latch at frame # with only %v m/s", "m/s"),
    # Blows, accents and rhythm
    ("blow_spent", r"The blow at frame # lands with %v m/s, and %t was fastest", "m/s"),
    ("blow_stops_short", r"The blow at frame # should go through, but %t has only %v m/s", "m/s"),
    ("blow_is_a_touch", r"The blow at frame # lands with %v m/s, which is a touch", "m/s"),
    ("swing_loses_speed", r"The tip of %o loses its speed at frame"),
    ("accents_run_on", r"%v of %n(total) accents do not stop on their frame"),
    ("accent_weak", r"The accent at frame # moves nothing faster than %v m/s", "m/s"),
    ("accent_off_beat", r"The accent at frame # is %v frames (?P<s_way>after|before) the", "frames"),
    ("rhythm_even", r"The rhythm may be too even: "),
    # Steps
    ("steps_missing", r"No steps from frame # to #, although the body travels %v m", "m"),
    ("steps_need_pelvis", r"No steps between frames # and #: every pose of a walk"),
    ("steps_flight_inside", r"No steps between frames # and #: a flight lies inside"),
    ("steps_no_way", r"No steps between frames # and #: the pelvis neither travels nor turns"),
    ("walk_hurried", r"People usually take %v seconds to walk from rest to rest between frames # and #\.", "s"),
    ("steps_do_not_fit", r"%v steps do not fit between frames # and # .*?Give it about %n(needed) frames", "steps"),
    ("step_count_differs", r"%v (?:running )?steps between frames # and #, not %n(asked)\b", "steps"),
    ("steps_count_misplaced", r"steps counts the whole way between"),
    ("step_on_other_foot", r"The running steps between frames # and # do not come down on the %p at frame"),
    ("step_on_other_foot", r"The steps between frames # and # pass frame # on the \w+ foot, not on the (?P<p>(?:left|right) one) as asked"),
    ("legs_cross_in_steps", r"One (?:knee|leg) passes through the other between"),
    ("run_too_short", r"The run between frames # and # is too short for a step: .*? has %v frames", "frames"),
    ("run_too_fast", r"The run between frames # and # reaches %v m/s", "m/s"),
    ("run_too_slow", r"The run between frames # and # has only %v m/s", "m/s"),
    ("run_push_hard", r"The run between frames # and # speeds up or slows down by %v m/s in a second", "m/s2"),
    # How it moves
    ("foot_shoots", r"The %p shoots %v m between", "m"),
    ("walks_sideways", r"The body walks sideways for %v m", "m"),
    ("arms_hang_still", r"Both arms hang still while the person takes %n(steps) steps"),
    ("never_stands_up", r"The person never stands up: .*?bent by %v degrees", "degrees"),
    ("walk_crouched", r"The walk in frames # to # is done on bent knees \(%v degrees", "degrees"),
    ("steps_by_hand", r"%v footsteps in frames # to # were placed by hand", "steps"),
    ("stop_and_go", r"The whole body comes to rest %v times between moves", "times"),
    ("jump_stiff", r"The jump from frame # to # looks stiff"),
    ("flight_high", r"The flight # to # rises %v m\. People reach about # to %l m", "m"),
    ("flight_turn_uneven", r"The body turns %n(turned) degrees in the flight # to # by its keys, and its turning force is %v times as strong", "times"),
    ("flight_turn_short_way", r"pelvis\.\w+ goes from # to # in the flight"),
    ("teleport", r"The character teleports: its root moves %v m", "m"),
    ("root_speed_high", r"Root speed reaches %v m/s", "m/s"),
    ("analysis_frame_limit", r"%v frames exceed the analysis limit of %l", "frames"),
    # Joins, loops and clips
    ("join_turn", r"At the join at frame # %p turns %v degrees in one frame", "degrees"),
    ("joins_rough", r"Rough joins: "),
    ("foot_slides", r"The %p slides %v cm over the floor while it is down", "cm"),
    ("time_map_reverted", r"Nothing was retimed"),
    ("saved_frame_count", r"Kept the saved frame count to fit this edit\."),
    ("expected_frames_old", r"expectedFrames names the length"),
    ("walk_and_spot_joined", r"Clips that walk on the spot"),
    ("clip_short", r"Clip # takes only %v frames of its source", "frames"),
    ("loop_played_again", r"Clip # plays the closed loop of clip"),
    ("clip_turned", r"Clip # was turned by %v degrees", "degrees"),
    ("root_dropped", r"Multi-clip, loop, time map or root edit|A set facing drops the separate UE root"),
    ("loop_sways", r"The loop ends where it starts, but the body moves up to %v m", "m"),
    ("frames_left_out", r"frames # leaves out the last %v frames of base", "frames"),
    ("loop_end_apart", r"%o ends %v m away from where it begins", "m"),
    ("loop_end_turned", r"%o ends %v° from its starting angle\. Repeat eases it back\.", "degrees"),
    ("draft", r"This is a draft"),
    # Scenes of several people
    ("touch_off", r"%w\.%p is %v m away from its place on %u at frame", "m"),
    ("touch_short", r"%w\.%p stops %v m away from %x\.%q at frame", "m"),
    ("strike_too_early", r"%w\.%p is already there at frame #, %v frames before the blow", "frames"),
    ("touch_weak", r"It lands with only %v m/s", "m/s"),
    ("touch_hand_off", r"%w's hand is %v m away from its place", "m"),
    ("thing_handover_jerks", r"%o changes its speed by %v m/s in one frame", "m/s"),
    ("scene_moved", r"Scene # was moved by %v m and turned by %n(turned) degrees", "m"),
    ("performer_glides", r"%w is %v m away from where scene # left", "m"),
    ("foot_slides_at_join", r"%w's %p slides %v m while it is down at the join", "m"),
    ("travel_uneven", r"%w travels %v m more or less than the others", "m"),
    ("scene_things_lost", r"What stands in the world of scene # was left out"),
    ("scene_too_long", r"The finished takes go on to frame"),
    ("no_room_for_life", r"The life of .+? has no room"),
    ("performers_unsettled", r"The performers still move by %v mm from round to round", "mm"),
    ("scene_not_measured", r"Touches and bodies in each other could not be measured"),
    ("performer_not_judged", r"The motion of %w could not be judged"),
    ("face_not_made", r"The eyes and mouth of %w could not be made"),
    ("extras_not_saved", r"The face and the loose parts of %w could not be saved"),
    # Performances, things and files beside them
    ("frames_of_take_left_out", r"The take has the frames 0 to #\. Left out: "),
    ("no_hit_found", r"No hit was found in this take"),
    ("feet_off_floor", r"The feet are above the floor at # m in all of the take"),
    ("limb_out_of_reach_styled", r"The %p is up to %v m from where it was", "m"),
    ("hits_without_beat", r"%v of %n(total) hits have no beat"),
    ("held_left_out", r"What the hands (?:of the base )?hold was left out"),
    ("held_things_left_out", r"Things held in a hand were left out"),
    ("things_rest_outside", r"Things that belong to a part of the motion rest"),
    ("thing_turns_at_join", r"%u turns by %v degrees (?:in the %p at frame #, where clip|about its long side within)", "degrees"),
    ("thing_shifts_at_join", r"%u changes its place in the %p by %v m at frame", "m"),
    ("thing_jumps_at_join", r"%u jumps by %v degrees at frame #, where clip", "degrees"),
    ("things_in_world", r"The .+, so its things are placed in the world"),
    ("performer_things_stay", r"Clip # is one performer of a scene"),
    ("character_scale_unread", r"Cannot read characterScale for clip #\. Using 1\."),
    ("clips_scale_differs", r"The clips have different sizes\. Using characterScale # from clip 1\."),
    ("things_scale_differs", r"The things of clip # were left out(?:: characterScale|\. Match characterScale)"),
    ("things_apart", r"%u of clip # stands %v m from where an earlier clip has it", "m"),
    ("things_world_lost", r"What stands in the world of clip # was left out"),
    ("things_damaged", r"The things of clip # were left out because .+?objects\.json"),
    ("thing_in_world", r"The thing %u stands in the world while"),
    ("loose_parts_kept_first", r"Only the first %v of %n(total) loose parts"),
    ("face_and_loose_left_out", r"The face and the loose parts were left out"),
    ("loose_scale_differs", r"(?:The loose parts of clip # were left out: characterScale|Skipped loose parts from clip #\. Match characterScale)"),
    ("face_damaged", r"The face of clip # was left out"),
    ("loose_origin_unknown", r"The loose parts of clip # were left out, because chains\.json"),
    ("loose_made_differently", r"%u is made differently in clip"),
    ("file_not_made", r"The files of %w for Unreal or Blender could not be made|Not all files beside the motions could be made|(?P<o>[\w-]+\.\w+) could not be (?:made|put together)"),
    # Imports
    ("project_errors", r"The project logged errors of its own"),
    ("scripts_disabled", r"Scripts disabled"),
    ("layers_not_combined", r"FBX animation layers are separate Actions"),
    ("scale_guessed", r"BVH has no unit metadata"),
    ("bones_without_bind", r"%v FBX bones use default transforms"),
    ("action_before_shows", r".+ keeps .+ of the previously active Action"),
    ("rest_display", r"Armature in rest display"),
    ("scale_not_uniform", r"Non-uniform object scale"),
    ("spine_guessed", r"Spine roles taken from the bones between hips and arms"),
    ("spine_unmapped", r"Unmapped spine bones"),
    ("bones_guessed", r"Anatomy inferred from rest positions"),
    ("fingers_unmapped", r"Unmapped finger joints"),
    ("toes_unknown", r"No toes were recognised for the %p"),
    ("rest_pose_lies", r"The rest pose does not stand"),
    ("rest_pose_replaced", r"The rest pose of this file is no standing body: .+? was measured from frame %v"),
    ("soles_levelled", r"Sole tilt was adjusted by up to %v degrees", "degrees"),
    ("soles_unsure", r"The legs of the rest pose are %v degrees from upright", "degrees"),
    ("spine_bone_turned", r"The spine bone %u is turned %v degrees against its neighbours", "degrees"),
    ("trunk_bones_apart", r"The bones %u and .+? are turned %v degrees against each other", "degrees"),
    ("hand_turned_back", r"The file turns the %p %v degrees farther about its forearm", "degrees"),
    ("foot_not_held", r"A standing foot drifts %v m", "m"),
    ("foot_hold_limited", r"The foot hold was reduced to avoid a leg jump"),
    ("floor_height_unsure", r"The upright stance is %v m above the estimated floor", "m"),
    ("floor_contact_adjusted", r"Floor contact was adjusted"),
    ("leg_length_unusual", r"Unusual leg length"),
    ("virtual_bones_left_out", r"Virtual bones outside the raw skeleton omitted"),
    ("rate_scale_left_out", r"Source key timing preserved"),
    ("bone_scale_left_out", r"Bone scale affects sampled positions"),
    ("clip_on_the_spot", r"This clip does not travel: .*? back under the feet at %v m/s", "m/s"),
    ("import_differs", r"Back on its own skeleton this clip differs from the source by up to %v degrees at .+? and %n(cm) cm", "degrees"),
)]

CODES = sorted({code for code, _, _ in RULES})


def carries(pattern, unit):
    """What can come with a code: value with its unit, limit, and the names in args. The tables in MOTION_2.md say it, too."""
    names = set(pattern.groupindex)
    found = [f"value ({unit})" if unit else "value"]*("v" in names)+["limit"]*("l" in names)
    found += [name for key, name in _PLACES.items() if key in names or key == "p" and "t" in names]
    found += [name for key, name in dict(o="object", w="performer", x="partner").items() if key in names or key == "o" and "t" in names]
    return found+sorted(name[2:] for name in names if name[1:2] == "_")


def said(text):
    """What this sentence says about itself, as far as it is known here: code, value, limit, unit, part, object, person, and args with the rest by name. {} for a
    sentence that is not in the table."""
    text = _BESIDE.sub("", text)
    for code, pattern, unit in RULES:
        found = pattern.match(text)
        if not found:
            continue
        groups, made, args = {key: value for key, value in found.groupdict().items() if value}, dict(code=code), {}
        if "t" in groups:                                       # What deals a blow. A thing may be called chest, but no thing has a left hand.
            groups["p" if (part(groups["t"]) or "").startswith(("left-", "right-")) else "o"] = groups["t"]
        for key, name in dict(v="value", l="limit").items():
            if key in groups:
                made[name] = float(groups[key])
        if unit and "value" in made:
            made["unit"] = unit
        for key, value in groups.items():
            name = _PLACES.get(key) or _WORDS.get(key) or key[2:]
            value = part(value) if key in _PLACES else float(value) if key.startswith("n_") else value[:80]
            if name and value is not None:
                (made if name in ("part", "object", "person") else args)[name] = value
        return dict(made, **({"args": args} if args else {}))
    return {}
