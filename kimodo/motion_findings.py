"""One list of everything that did not pass in a finished job, whatever tool made it.

Every report of this engine has its own form: checks, targets, findings of the interaction report, issues of an analysis, joins, places in a film. A
page that shows them needs one form. The list is read from the saved answer each time somebody asks for it, so it works for old jobs too, and it is
never saved: the receipt keeps its seal. It only goes to a host that asks for it, because it can hold as much as the rest of the answer. Nothing is
judged here. A row says what the report says, by the rules of the report.

rlink.findings is the plain list that the workbench reads (its docs/components/findings-v1). The readers below make rows of our own, with the four
grades of ORDER and frames as [first, end), and Clock turns them into that form at the end.

The list also has to say when it is not everything. Whatever part of a report does not become a row goes to Left: as a number if the report tells one,
else by its name. A field that this file does not know counts as such a part, so a new field of a report has to be entered here (READ or PLAIN) before
the list calls itself complete again. rlink.findingsInfo has that for programs, and the last row says it to people.

Standard library only: the program that answers has no numpy loaded."""
import json
import math
import re

import motion_rules
import motion_said

SCHEMA = "ruyi.motion.findings.v1"
VERSIONS = 1,                                  # what a host may ask for: _meta["ruyi.hyperlink/host"] = {"findings": [1]}
ROWS, BYTES, TEXT, NAMES = 64, 24*1024, 300, 12
# failed: a limit is broken. unknown: nobody could measure or check it. score: a number for the whole take. warning: it will be seen. note: worth a look.
ORDER = "failed", "unknown", "score", "warning", "note", "fact"
# The words of the workbench. What shows and breaks no limit is a measurement there, and the field level tells how much it matters.
STATUS = dict(failed="failed", unknown="inconclusive", score="measured", warning="measured", note="measured", fact="measured")
LEVELS = "warning", "note"
GRADE = dict(error="failed", warning="warning", note="note")
# The words by which any part of a report says that something is wrong.
WORDS = dict(failed="failed", partial="failed", reverted="failed", rejected="warning", conflict="warning", inconclusive="unknown", unavailable="unknown", not_verified="unknown")
LEFT_OUT = re.compile(r"(\d+) more [a-z ]+ are left out")
FAILS = "The take fails for it."                # motion_readback ends a sentence with it. That file needs numpy.
# What a check that did not pass means, for a person who has never seen its name.
CHECKS = dict(
    effector_targets=("reach", "A hand or foot misses its place, or does not stay on what it holds."), limb_reach=("reach", "An arm or a leg is too short for its place."),
    contacts_kept=("reach", "What stood still in the source moves now."), body_clearance=("clearance", "The body is inside something."),
    biomechanics_limits=("joints", "A joint goes beyond a limit of the request."), scene_constraints=("space", "The motion breaks a rule of scene in the request."),
    space_constraints=("space", "The motion breaks a rule of space in the request."), numerical_quality=("numbers", "Not all wanted takes met the limits."),
    analysis_limits=("numbers", "A measured value is beyond a limit of the request."), seam_sliding=("joins", "A foot slides at a join."), time_map_guard=("timing", "The new timing was not used."),
    audition_constraints=("takes", "No take passed everything that was asked."), fit_takes=("takes", "Not every take passed."), follow_review=("review", "Nobody has compared the take with the film."),
    craft_review=("review", "Nobody has watched the clip."), retarget_review=("review", "Nobody has compared the take with its source."),
    ue_asset_reload=("files", "Nobody has opened the asset in Unreal to check it."), preview_unavailable=("files", "The preview could not be made."),
    auxiliary_integrity=("files", "The files beside the motion were not checked."))
METRIC_UNITS = dict(peakAngularSpeedDegrees="degrees/s", maxRootAcceleration="m/s²",
                    speedMin="m/s", speedMax="m/s", startSpeedMin="m/s", endSpeedMax="m/s", maxLoopVelocityGap="m/s")
UNITS = dict(Metres="m", Degrees="degrees", Fraction="fraction", MetresPerSecond="m/s", DegreesPerSecond="degrees/s", PerSecond="1/s")
BOUNDS = dict(minDegrees="degrees", maxDegrees="degrees", maxSpeedDegreesPerSecond="degrees/s", maxChangeDegreesPerFrame="deg/frame")
# Fields that only describe: names, numbers without a limit, places of files. The usual words of a fault are looked for in them all the same (sweep).
PLAIN = frozenset("""onTheWay allowedTouch supportNotes idle unattended readAs mode rotationGapDegrees sidewaysDriftMetres measured written loopCheck softDepths cameIn credits accents activity along angles artifacts asset assetSha256 alias ballistic base baseEdit bracedSteps panelReach passageFit seatFit lapFit sceneNotes batch batchSize beats beatsPerBar bitrate blendFrames blendReadback body boundaryKeys bpm briefId
    category chains changes characterScale characters clips confidence contactSource cosine count counts created cycleClosure description detours device directory downbeats draft eased edited
    eligible eligibleCount engine even eyeContact face facing fewerPins fidelity file files film flights footLock format fps frame frameAligned frames glb groundMetres hands handsKnown
    held hits id index inputs issueCount joint joints kept kit leans limits lookCount looks loop manifest margins mesh meta metrics minFootHeightMetres minutesEstimated model name nativeFeet next
    note numericStatus objects obstacles otherPace output package parts path pauses pelvisLoweredMetres phaseCount phasesSha256 pinTargets pins placement points poseDifference poses profile
    project projectRelativePath promptBatch ranking read reactions reference reloaded repair replaceRange retimed review reviewFrames reviewRequired revision rhythm rootMotion rootReadback
    rounds rules sampledFrames samples schema score scores scoresV2 scoreV2 seams seconds seed segments sha256 shots size skeleton sheet solids source sourceEnd sourceSha256 sourceStart
    start startFrame endFrame step steps strength support surface take target targetRevision targetRig tracks travel unreal variant verdict verifyOnlyId view viewOnly ways weight where words
    ueRoot exportReadback sourceAssets resource passes rig sourceFps frameCount options comparison fitted effort takeStart notes meets number sceneSummary spaceSummary promptIndex
    sheets sheetFrames closeups tags sideCorrections facingEvidence framing pathInset silhouetteTarget silhouetteIoU lowConfidenceFraction worstFrames
    silhouetteTrials focusFrame initialKeys finalKeys beforePx afterPx width height readerModel""".split())
# They hold the usual words and mean no fault of this job: tries that were thrown away, numbers that nobody gave a limit.
QUIET = frozenset(("metrics", "profile", "ranking", "promptBatch", "compute", "timing", "counts", "scores", "scoresV2", "rules", "before", "after", "trial", "proposed", "delivered", "choice"))
# The same words in a sentence.
SAYS = dict(failed="did not pass", partial="was reached only in part", reverted="was taken back", rejected="was given up", conflict="does not fit what was asked", inconclusive="could not be decided",
            unavailable="could not be measured", not_verified="was not checked")
ODD = KeyError, IndexError, TypeError, ValueError, AttributeError, ArithmeticError
FPS = 30                                       # Frames a second of every take that this engine makes.
# Files that are judged as they were handed in, at the rate that the request names.
AS_GIVEN = "motion_analyze", "motion_audition", "kimodo_review"
# Why a job failed, from the sentence that says it. job_failed is every sentence that is not told apart here.
CAUSED = (("gpu_memory", r"GPU preflight: (\d+) MiB free, (\d+) \+ (\d+) MiB"), ("gpu_memory_unknown", r"GPU preflight: None MiB free"), ("gpu_busy", r"^GPU busy"), ("gpu_queue_full", r"^GPU queue full"),
          ("gpu_queue_busy", r"^GPU queue registry busy"), ("cuda_unavailable", r"^CUDA requested but unavailable"), ("gpu_out_of_memory", r"(?i)out of memory"),
          ("disk_full", r"No space left|could write nothing more"), ("quality_rejected", r"^Motion did not meet the numerical thresholds"), ("worker_not_started", r"^Worker startup failed"),
          ("worker_never_started", r"^This job never started"), ("prompt_batch_failed", r"^Prompt batch failed"))
# What only the field code of the answer tells. A sentence that says why comes first: a worker stops because the drive is full.
BY_CODE = {"motion.worker_stopped": "worker_stopped", "motion.prompt_batch_timeout": "prompt_batch_timeout", "motion.artifact_changed": "artifact_changed"}
CAUSES = sorted({name for name, _ in CAUSED} | set(BY_CODE.values()) | {"job_failed"})
MOST = 2**53                                   # From here on a whole number is not exact in every program, and nothing in a report counts as far as that.


class Left:
    """What the list leaves out: how much of it is known, and the parts of the report that have more, but nobody knows how much."""

    def __init__(self):
        self.more, self.missing = 0, []

    def out(self, part, count=None):
        if type(count) is int and count < MOST:
            self.more += max(0, count)
        elif part not in self.missing:
            self.missing.append(part)


# One row ------------------------------------------------------------------------------------------------------------------------------------

def code(text):
    """A name as hosts take it: lower case, at most 48 characters. joint_kneeTurn becomes joint_knee_turn."""
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(text)).lower()
    text = re.sub(r"[^a-z0-9_.-]+", "_", text).strip("_.-")[:48]
    return text if text[:1].isalpha() else "x_"+text[:46] if text else "other"


def words(name):
    """maxRootStepMetres, or no_planted_foot, as a person writes it."""
    text = re.sub(r"(Metres|Degrees)?(PerSecond)?$", "", str(name)) or str(name)
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text).replace("_", " ").replace("-", " ").strip().lower()


def big(text):
    return text[:1].upper()+text[1:]


def cut(text):
    """(at most TEXT letters that end with a sentence, the rest)"""
    if len(text) <= TEXT:
        return text, ""
    ends = [found.end(1) for found in re.finditer(r"([.!?]) (?=\S)", text[:TEXT+1])]
    return (text[:ends[-1]], text[ends[-1]+1:]) if ends and ends[-1] > 40 else (text[:TEXT-1].rstrip()+"…", "")


def short(value):
    """A number as a sentence can bear it."""
    return f"{round(value, 4):.4g}"


def number(value):
    return value if type(value) is float and math.isfinite(value) or type(value) is int and abs(value) < MOST else None


def row(name, group, status, text, *, fix=None, tried=None, frames=None, frame=None, value=None, limit=None, before=None, unit=None, part=None, take=None, rules=None, object=None, person=None, args=None):
    """What does not fit into one sentence goes on in `fix`, if the report has none."""
    text, rest = cut(" ".join(str(text).split()))
    fix = cut(" ".join(str(fix or rest).split()))[0]
    if not (isinstance(frames, (list, tuple)) and len(frames) == 2 and all(type(k) is int for k in frames) and 0 <= frames[0] < frames[1] < MOST):
        frames = None
    value, frame = number(value), frame if type(frame) is int and 0 <= frame < MOST-1 else None
    more = dict(frames=frames and list(frames), frame=frame, value=value, limit=None if value is None else number(limit), before=None if value is None else number(before),
                unit=unit if value is not None and isinstance(unit, str) and 0 < len(unit) <= 12 else None, part=part and str(part), take=take, rules=rules, fix=fix or None, tried=tried, object=object and str(object), person=person, args=args)
    return dict(code=code(name), group=code(group), status=status, text=text, **{key: value for key, value in more.items() if value is not None})


def rate(value):
    """Frames a second as a report has them, or None."""
    return value if number(value) is not None and 1 <= value <= 1000 else None


def span(first, end):
    """[first, end) as everywhere in a receipt."""
    return None if first is None or end is None else [first, end]


def known(text, other):
    """(code, what the sentence says about itself as row takes it) by the table of motion_said; `other` is the code of a sentence that is not in it."""
    said = motion_said.said(text)
    return said.pop("code", other), said


def moment(text):
    """The frames of the take that a sentence names, as [first, end). "frames 60" alone is a length, and what is said about a source counts in the source."""
    found = re.search(r"\bat frame (\d+)", text) or re.search(r"\bframe (\d+)(?: (?:to|and) (\d+))?", text) or re.search(r"\bframes (\d+) (?:to|and) (\d+)", text)
    if not found or text.startswith("Clip ") or "of its source" in text:
        return None
    first = int(found[1])
    return [first, max(first, int(found[2]))+1 if found.re.groups > 1 and found[2] else first+1]


def broken(value, expected):
    """The end of the expected range that the value is beyond."""
    if not isinstance(expected, list) or len(expected) != 2 or not all(type(v) in (int, float) for v in (value, *expected)):
        return None
    return expected[1] if value > expected[1] else expected[0] if value < expected[0] else None


def unit_of(name, bound=None):
    return BOUNDS.get(bound) or METRIC_UNITS.get(name) or next((word for end, word in UNITS.items() if str(name).endswith(end)), None)


# Reading a report ---------------------------------------------------------------------------------------------------------------------------

def each(rows, part, left, turn):
    """The rows that `turn` makes of every entry. An entry that cannot be read costs itself and not the list, and the host is told where it was."""
    found = []
    if rows is not None and not isinstance(rows, (list, tuple)):
        left.out(part)
        rows = ()
    for one in rows or ():
        try:
            found += turn(one)
        except ODD:
            left.out(part)
    return found


def full(rows, most, part, left):
    """A list that was cut at `most` rows does not say what it lost."""
    if isinstance(rows, (list, tuple)) and len(rows) >= most:
        left.out(part)


def sweep(name, node, who=None):
    """The faults that any part of a report names by the usual words: status, passed, warnings."""
    if isinstance(node, list):
        return [found for one in node if isinstance(one, (dict, list)) for found in sweep(name, one, who)]
    if not isinstance(node, dict):
        return []
    found = [one for key, value in node.items() if key not in QUIET and key != "warnings" for one in sweep(name if key == "stages" else key, value, who)]
    word = node.get("status")
    grade = WORDS.get(word) if isinstance(word, str) else None
    if grade is None and node.get("passed") is False:
        word, grade = "failed", "failed"
    if grade and not found:                                  # Else one of its parts has said it, and more exactly.
        what = next((node[key] for key in ("stage", "name", "joint", "side", "kind") if isinstance(node.get(key), str)), "")
        reason = node.get("reason")
        found.append(row(f"{name}_{word}", name, grade, f"{big(words(name))}{what and ', '+words(what)} {SAYS[word]}{f': {words(reason)}' if isinstance(reason, str) else ''}.",
                         frames=span(node.get("startFrame"), node.get("endFrame")), frame=node.get("peakFrame", node.get("frame")), part=node.get("joint"), **who or {}))
    if isinstance(node.get("warnings"), list):
        found += [one for text in node["warnings"] if isinstance(text, str) for one in advice([text], [], Left(), who)]
    return found


def rest(part, node, read, left, who=None):
    """What the readers of this report did not take. Fields that nobody has entered here may hold more than the usual words."""
    found = []
    for key, value in node.items():
        if key not in read:
            found += [] if key in QUIET else sweep(key, value, who)
            if key not in PLAIN and key not in QUIET:
                left.out(f"{part}.{key}")
    return found


def told(text, rows):
    """The row that says already what this sentence says: the same words, or the same fault of the same part at the same time."""
    text = re.sub(r"^touches\[\d+\]: ", "", text)
    plain, frames = text.replace("'", ""), moment(text)
    meets = lambda one: frames and (  # noqa: E731
        one.get("frame") == frames[0] or "frames" in one and one["frames"][0] < frames[1] and frames[0] < one["frames"][1])
    thing = re.match(r"(\S+) (?:is [\d.]+ m inside|goes right through) '(.+?)'", text)
    load = re.match(r"'(.+?)' on '(.+?)' is [\d.]+ m inside '(.+?)' at frame", text)
    inner = re.match(r"(The [a-z]+(?: [a-z]+)?) (?:is|are) [\d.]+ m inside the ", text)
    far = re.match(r"(left|right)(Hand|Foot) .*?(?:out of reach|too close to the|misses its position)", text)
    for one in rows:
        if one["text"].replace("'", "") == plain:
            return one
        if one["code"] == dict(Nothing="time_map_guard", Rough="seam_sliding" if "pushed" not in text else "").get(text.split(" ")[0]):
            return one
        if not meets(one):
            continue
        if load and one["code"] == "load_overlap" and one["text"].startswith(f"{load[1]} on {load[2]} overlaps {load[3]} "):
            return one
        if thing and one["group"] == "clearance" and thing[2] in one["text"] and one.get("part", thing[1]) == thing[1] and (
                one.get("frame", frames[0]) == frames[0] or frames[1]-frames[0] > 1):
            return one
        if inner and one["group"] == "self_clipping" and one["text"].startswith(inner[1]+" "):
            return one
        if far and one["code"] in ("out_of_reach", "target_missed") and one.get("part") == f"{far[1]}-{far[2].lower()}":
            return one
        if one["code"] == "bodies_overlap" and all(name in text for name in re.fullmatch(r"(.+?) is [\d.]+ m inside (.+) at frame \d+\.", one["text"]).groups()):
            return one
    return None


def advice(texts, rows, left, who=None, part="warnings"):
    """The sentences of a report that say something new. The others give their advice to the row that has said it."""
    found = []

    def say(text):
        gone = LEFT_OUT.match(text)
        if gone:
            left.out(part, int(gone[1]))
            return []
        if text.startswith("Rough joins") and (gone := re.search(r"\. (\d+) more\. ", text)):
            left.out(part, int(gone[1]))
        failed, home = text.endswith(FAILS), told(text, [*rows, *found])
        if home is None:
            frames, of_take = moment(text), re.match(r"Candidate (\d+): (.)", text)
            if of_take:
                told_text = of_take[2]+text[of_take.end():]
                if any(one.get("take") == int(of_take[1]) and one["text"] == told_text for one in rows):
                    return []
                code_, more_ = known(told_text, "warning")
                found.append(row(code_, "advice", "warning", told_text, frames=frames, frame=frames and frames[0], take=int(of_take[1]), **more_))
                return []
            code_, more_ = known(text, "warning")
            found.append(row(code_, "advice", "failed" if failed else "warning", text, frames=frames, frame=frames and frames[0], **{**more_, **(who or {})}))
            return []
        more = re.search(r"[.)] (?=[A-Z'])", text)
        if "fix" not in home and more and (way := text[more.end():].replace(FAILS, "").strip()):
            home["fix"] = cut(way)[0]
        if failed:
            home["status"] = "failed"
        return []
    each(texts, part, left, say)
    return found


# What each kind of report turns into --------------------------------------------------------------------------------------------------------

def checks(link, result, left):
    """Every check that did not pass. Where the report knows more than the one word of the check, the row says that."""
    slides = [(number, one) for number, seam in enumerate(link.get("seams") or (), 1) for one in (seam.get("feet") or {}).get("slides") or ()]
    slides.sort(key=lambda item: (item[1]["inSource"], -item[1]["metres"]))

    def one_check(one):
        name, word, reason, more = one["name"], one["status"], one.get("reason"), {}
        if word == "passed":
            return []
        group, means = CHECKS.get(name, ("files", None))
        status = WORDS.get(word, "unknown")
        text = reason or (means if means and (status == "failed" or word == "not_verified") else
                          f"{big(words(name))} could not be decided: something could not be measured." if status == "unknown" else f"{big(words(name))}: {words(word)}.")
        if name == "seam_sliding" and slides:
            # It is never "failed", because older hosts drop a result for that. But it was measured.
            number, worst = slides.pop(0)
            status, where = "note" if worst["inSource"] else "warning", re.match(r".*?frames \d+ to \d+\. ", text)
            more = dict(slide(number, worst), fix=text[where.end():] if where else None)
            text = more.pop("text")
        elif name == "fit_takes" and word == "inconclusive":
            status = "failed"                               # Every take was measured. One that does not fit is told as an answer there.
        elif name == "audition_constraints" and word == "inconclusive" and not any(row.get("status") == "inconclusive" for row in result.get("candidates") or ()):
            status, text = "note", "The takes were only measured: the request has nothing that a take must pass."
        elif name == "contacts_kept":
            moved = {part: far for part, far in (result.get("kept") or {}).items() if far > .01}
            more = dict(value=one.get("maxMetres"), limit=.01, unit="m", part=max(moved, key=moved.get) if moved else None) if status == "failed" else {}
            if moved:
                text = f"{big(', '.join(f'{words(part)} {far:.2f} m' for part, far in moved.items()))} away from where it stood in the source."
        elif name == "time_map_guard" and isinstance(result.get("timeMap"), dict):
            # Also where the check is "inconclusive": the motion is the unchanged clip, and that is certain.
            timed = result["timeMap"]
            why = dict(regression=f"it made {', '.join(map(words, timed.get('regressions') or ('something',)))} worse", missing_evidence="its result could not be measured",
                       no_change="it changes no frame").get(timed.get("reason"), words(timed.get("reason")))
            status, text = "failed" if timed.get("status") == "reverted" else status, f"{means[:-1]}: {why}."
        elif name == "numerical_quality" and isinstance(result.get("quality"), dict):
            quality = result["quality"]
            more = dict(value=quality["acceptedCount"], limit=quality["targetAccepted"])
            text = f"Only {quality['acceptedCount']} of {quality['targetAccepted']} wanted takes met the limits, out of {quality['totalSamples']} that were tried."
        elif name == "preview_unavailable":
            text = dict(preview_failed="The picture program failed. Make the preview again with kimodo_review.",
                        candidate_not_accepted="The take for the preview was not accepted.").get(reason, means)
        person = whose(name, result) if status == "failed" else None
        if person:
            text = f"{result['performers'][person-1]['name']}: {text}"
        return [row(name, group, status, text, take=person or one.get("candidate"), **more)]
    found = each(link.get("checks"), "checks", left, one_check)
    if "checks" not in link:
        left.out("checks")
    return found+[row("seam_slide", "joins", "note" if one["inSource"] else "warning", **slide(number, one)) for number, one in slides]


def whose(name, result):
    """Whose fault a failed check of a scene is, counted from 1, if it can only be one person's. What two people do to each other belongs to nobody alone."""
    people = result.get("performers")
    if name not in ("effector_targets", "limb_reach", "body_clearance") or not isinstance(people, list) or not all(isinstance(one, dict) for one in people):
        return None
    if name == "effector_targets" and any(one.get("passed") is False for one in result.get("touches") or ()) or name == "body_clearance" and result.get("between"):
        return None
    faulty = [k for k, one in enumerate(people, 1) if (one.get("clearance") if name == "body_clearance" else one.get("passed") is False)]
    return faulty[0] if len(faulty) == 1 else None


def slide(number, one):
    return dict(text=f"The {one['foot']} foot slides {one['metres']:.2f} m while it is down at join {number}, frames {one['startFrame']} to {one['endFrame']-1}"
                     + (", as in the source clip." if one["inSource"] else "."),
                frames=span(one["startFrame"], one["endFrame"]), value=one["metres"], unit="m", part=one["foot"]+"-foot")


def missed(one, who):
    return [row("target_missed", "reach", "failed", f"{big(words(one['joint']))} misses its place by {one['errorMetres']:.3f} m at frame {one['frame']}.", frames=[one["frame"], one["frame"]+1],
                frame=one["frame"], value=one["errorMetres"], limit=one.get("toleranceMetres"), before=one.get("beforeMetres"), unit="m", part=one["joint"], fix=one.get("fix"), **who)]


def moment_in(row, way):
    """Whether a row of frames and an advice speak of the same time."""
    first, end = row.get("frames") or (row.get("frame", -1), row.get("frame", -1)+1)
    return first < way.get("endFrame", way["frame"]+1) and way.get("startFrame", way["frame"]) < end


def reach_of(keys):
    """How far a limb may stay from its place, by the rules that this report was made by."""
    with motion_rules.by(motion_rules.of(keys)):
        return motion_rules.at("reach.target")


def checked_goals(keys, left, who, part):
    """Only failures and unknowns of explicitly requested checks. Geometry has its own findings."""
    def surface(check):
        focus = check.get("part", check.get("solid"))
        if check.get("unmeasured"):
            return [row("surface_unmeasured", "contact", "unknown", check["unmeasured"], part=focus,
                        frames=span(check["startFrame"], check["endFrame"]), **who)]
        def peak(problem):
            depth = problem["valueMetres"]
            return [row("surface_"+problem["kind"], "contact", "failed",
                        f"{focus} at {check['surface']}: {problem['kind']} of {depth:.4f} m at frame {problem['frame']}.",
                        part=problem.get("part", focus), frames=span(problem["startFrame"], problem["endFrame"]), frame=problem["frame"],
                        value=depth, limit=check["toleranceMetres"], unit="m", fix=problem.get("fix"), **who)]
        left.out(part+".surfaceChecks", check["intervals"]-len(check["worst"]))
        return each(check["worst"], part+".surfaceChecks.worst", left, peak)

    def goal(name, check):
        if check["passed"] is True:
            return []
        focus = check.get("name", check.get("object", check.get("joint", "")))
        why = check.get("why") or (f"expected {check['count']}, observed {check['steps']}." if name == "steps" else "outside the requested condition.")
        if name == "passages":
            focus = check.get("obstacle") or " / ".join(check.get("jambs", ()))
            if check.get("clear") is False and "signedMetres" in check:
                why = f"{check['bone']} clearance {check['signedMetres']*1000:.1f} mm near frame {check['closestFrame']:.2f}."
            elif "leastSideDegrees" in check and check["leastSideDegrees"] < check.get("minSideDegrees", 0.):
                why = f"Shoulder angle fell to {check['leastSideDegrees']:.1f} degrees, requested {check['minSideDegrees']:.1f}."
        if name == "bodyTouches":
            focus += " on "+check.get("part", "leg")
        if name == "seats":
            focus = check["solid"]
        if name == "relative" and "signedMetres" in check:
            why += f" Measured {check['signedMetres']:.3f} m at frame {check['frame']}."
        return [row("task_"+name, "task", "unknown" if check["passed"] is None else "failed", f"{name} {focus}: {why}",
                    part=focus, frames=span(check.get("startFrame"), check.get("endFrame")), frame=check.get("frame"), fix=check.get("fix"), **who)]

    def request(item):
        def action(one):
            if one["done"] or not one.get("why"):
                return []
            return [row("way_skipped", "body", "note", one["why"], frame=one["frame"], part=one.get("part"), fix=one.get("fix"), **who)]
        rows = each(item["actions"], part+".wayRequests.actions", left, action)
        path = item.get("path")
        if path and not path["done"]:
            rows.append(row("way_blocked", "body", "note", path["why"], frames=span(path["startFrame"], path["endFrame"]), fix=path.get("fix"), **who))
        return rows

    found = each(keys.get("wayRequests"), part+".wayRequests", left, request)
    def load(hit):
        f = hit["peakFrame"]
        when = f"between frames {f} and {f+1}" if "betweenFrames" in hit else f"at frame {f}"
        return [row("load_overlap", "clearance", "warning",
                    f"{hit['solid']} on {hit['object']} overlaps {hit['obstacle']} {when}.",
                    frame=f, frames=span(hit["startFrame"], hit["endFrame"]), part=hit["solid"],
                    value=hit["depthMetres"], limit=hit["toleranceMetres"], unit="m", fix=hit["fix"], **who)]
    found += each(keys.get("loadClearance"), part+".loadClearance", left, load)
    def sole(item):
        return [row("sole_motion", "support", "note",
                    f"Check {item['joint']} moving along {item['surface']} around frame {item['peakFrame']}.",
                    frame=item["peakFrame"], frames=span(item["startFrame"], item["endFrame"]),
                    part=item["joint"], value=item["driftMetres"], unit="m", fix=item["fix"], **who)]
    found += each(keys.get("soleMotion"), part+".soleMotion", left, sole)

    def crossing(item):
        inside, outer = item.get("insideBone", item["bone"]), item.get("surfaceBone", item["otherBone"])
        depth = item.get("depthEstimateMetres")
        detail = "" if depth is None else f" Estimated local depth {depth*1000:.1f} mm."
        return [row("opposite_limb_cut", "selfClipping", "note",
                    f"{inside} crosses {outer} at frame {item['sampleFrame']:.3f}.{detail}",
                    part=item["joint"], frame=item.get("frame"), frames=span(item["startFrame"], item["endFrame"]),
                    value=depth, unit="m", fix=item["fix"], **who)]
    if "handCrossings" in keys:
        label = part+".handCrossings"
        try:
            report = keys["handCrossings"]
            found += each(report["events"], label, left, crossing)
            left.out(label, report["eventCount"]-len(report["events"]))
            if "sampling" in report:
                info = report["sampling"]
                found.append(row("hand_sampling", "selfClipping", "unknown",
                                 f"Limited hand sampling from frame {info['firstSample']:.1f}.", fix=info["fix"], **who))
        except ODD:
            left.out(label)

    def grip(item):
        if "fix" not in item:
            return []
        focus, hand = item["peak"], item["joint"]
        gap = focus["signedMetres"]
        words = "separation from" if gap > 0 else "depth inside"
        return [row("grasp_distance", "grip", "note",
                    f"Check {focus['bone']} at frame {focus['frame']}, {abs(gap)*1000:.1f} mm {words} {focus['solid']}.",
                    frame=focus["frame"], frames=span(item["startFrame"], item["endFrame"]),
                    part=hand, value=abs(gap), limit=keys["grasp"]["reviewMetres"], unit="m", fix=item["fix"], **who)]
    if "grasp" in keys:
        try:
            found += each(keys["grasp"]["holds"], part+".grasp.holds", left, grip)
            found += each(keys["grasp"].get("anchors"), part+".grasp.anchors", left, grip)
            for handoff in keys["grasp"]["transfers"]:
                if "fix" in handoff:
                    found.append(row("handoff_gap", "grip", "note", handoff["fix"], frame=handoff["frame"],
                                     part=handoff["object"], frames=span(handoff["startFrame"], handoff["endFrame"]), **who))
        except ODD:
            left.out(part+".grasp")
    def suggestion(note):
        return [row("hand_path", "clearance", "note", f"Check {note['part']} near {note['obstacle']} at frame {note['peakFrame']}.",
                    frame=note["peakFrame"], frames=span(note["startFrame"], note["endFrame"]), part=note["part"],
                    fix=note["fix"], **who)]
    found += each(keys.get("handPath"), part+".handPath", left, suggestion)
    for field in ("surfaceChecks", "task"):
        if field not in keys:
            continue
        try:
            checks = keys[field]["checks"]
            if field == "surfaceChecks":
                found += each(checks, part+"."+field, left, surface)
            else:
                for name, rows in checks.items():
                    found += each(rows, part+".task."+name, left, lambda one: goal(name, one))
        except ODD:
            left.out(part+"."+field)
    return found


def poses(keys, left, who=None, part="keys", edited=False, number=None):
    """Targets, holds, reach, overlaps and findings of a key pose take, as far as its report lists them. One place that a limb cannot get to is told once,
    and so is one overlap: the report has it as a measurement, as a finding and as a sentence."""
    if not isinstance(keys, dict):
        left.out(part)
        return []
    who, targets, windows = who or {}, keys.get("targets"), []
    try:
        limit = reach_of(keys)
    except ODD:
        left.out(part+".rules")
        limit = motion_rules.at("reach.target")

    def reach(one):
        if one["maxShortfallMetres"] <= limit:
            return []
        windows.append((one["joint"], one["startFrame"], one["endFrame"]))
        lost = sum(row.get("passed") is False and within(row["joint"], row["frame"]) == windows[-1] for row in targets or ())
        slips = any(row.get("passed") is False and within(row["joint"], row["driftFrame"]) == windows[-1] for row in keys.get("contacts") or ())
        so = [text for text in (lost and f"misses {lost} place{'s' if lost > 1 else ''} there", slips and "does not stay on what it holds") if text]
        text = f"{big(words(one['joint']))} is {one['maxShortfallMetres']:.3f} m short of its place at frame {one['peakFrame']} (frames {one['startFrame']} to {one['endFrame']-1})"
        return [row("out_of_reach", "reach", "failed", text+(f", so it {' and '.join(so)}." if so else "."), frames=span(one["startFrame"], one["endFrame"]), frame=one["peakFrame"],
                    value=one["maxShortfallMetres"], limit=limit, unit="m", part=one["joint"], **who)]

    def within(joint, frame):
        return next((window for window in windows if window[0] == joint and window[1] <= frame < window[2]), None)

    def target(one):
        return [] if one.get("passed") is not False or within(one["joint"], one["frame"]) else missed(one, who)

    def contact(one):
        return [] if one.get("passed") is not False or within(one["joint"], one["driftFrame"]) else [row(
            "contact_drifts", "reach", "failed", f"{big(words(one['joint']))} drifts {one['maxDriftMetres']:.3f} m from what it holds on to at frame {one['driftFrame']}.",
            frames=span(one["startFrame"], one["endFrame"]), frame=one["driftFrame"], value=one["maxDriftMetres"], limit=one.get("toleranceMetres"), unit="m", part=one["joint"], **who)]
    def way(one):
        # Where the hand does not get there, the way to get there is what to do about it. Else it is only the way that a person would take.
        if "why" not in one:
            return []
        home = next((row for row in found if row["code"] == "out_of_reach" and row.get("part") == one["part"] and moment_in(row, one)), None)
        if home:
            home.setdefault("fix", cut(one["why"])[0])
            return []
        return [row("easier_way", "body", "note", one["why"], frame=one["frame"], frames=span(one["frame"], one["frame"]+1), part=one["part"], **who)]
    found = each(keys.get("reach"), part+".reach", left, reach)+each(targets, part+".targets", left, target)+each(keys.get("contacts"), part+".contacts", left, contact)
    found += each(keys.get("ways"), part+".ways", left, way)
    found += checked_goals(keys, left, who, part)
    found += interaction(_local_trials(keys, left, part), left, who, part+".interaction", keys.get("clearance"), edited, number)
    full(keys.get("reach"), 24, part+".reach", left)
    full(keys.get("clearance"), 24, part+".clearance", left)
    spoken(keys.get("warnings"), 0, part+".warnings", left)
    drawn = keys.get("between")
    said = keys.get("warnings")
    if isinstance(drawn, dict) and isinstance(said, list):
        said = [text for text in said if not str(text).startswith("between: ")]
    found += advice(said, found, left, who, part+".warnings")
    if isinstance(drawn, dict) and drawn.get("kept") is False and isinstance(drawn.get("why"), str):
        # The refused drawings are no part of this take. That it is the one of the poses alone, somebody should know.
        found.append(row("between_not_used", "flow", "note", "The take of the poses alone was kept. "+cut(drawn["why"])[0], **who))
    if isinstance(keys.get("upright"), dict) and isinstance(keys["upright"].get("note"), str):
        found.append(row("stands_upright", "body", "note", keys["upright"]["note"], **who))
    if isinstance(keys.get("reachLean"), dict) and isinstance(keys["reachLean"].get("note"), str):
        found.append(row("trunk_turns_on", "body", "note", keys["reachLean"]["note"], **who))
    return found+rest(part, keys, ("between", "upright", "reachLean", "next", "unmeasured", "targets", "contacts", "reach", "clearance", "interaction", "warnings", "ways", "wayRequests", "repairTrials", "handPath", "loadClearance", "grasp", "graspFit", "gripOffsets", "baseEdit", "phrasing", "bracedSteps", "panelReach", "passageFit", "seatFit", "lapFit", "handCrossings", "soleMotion", "task", "surfaceChecks", "surfaceFit", "passed"), left, who)


def _local_trials(keys, left, part):
    """A raw position in the original report is still a hypothesis until the whole edit is verified."""
    report = keys.get("interaction")
    if not keys.get("repairTrials"):
        return report
    label = part+".repairTrials"
    try:
        rows = list(report["worst"])
        for trial in keys["repairTrials"]:
            i = trial["worstIndex"]
            if type(i) is not int or not 0 <= i < len(rows):
                left.out(label)
                continue
            item = rows[i]
            state = trial["trialState"]
            if (state not in ("improved", "unverified", "insufficient", "regression")
                    or any(trial.get(k) != item.get(k) for k in ("kind", "part", "frame", "category", "tried"))
                    or (state == "improved") != isinstance(item.get("tried"), dict)):
                left.out(label)
                continue
            if state == "unverified" and item.get("fix"):
                rows[i] = dict(item, fix="Unverified option. Check the full take before using it. "+item["fix"])
        return dict(report, worst=rows)
    except ODD:
        left.out(label)
        return report


def spoken(texts, more, part, left):
    """The solver hands on ten sentences at most, and does not say when it had others. From ten on nobody knows."""
    if isinstance(texts, list):
        gone = [found and int(found[1]) for found in (LEFT_OUT.match(text) for text in texts if isinstance(text, str))]
        if sum(1 if count is None else count for count in gone)+more >= 10:
            left.out(part)


EDIT_SCOPE = "An edit can omit issues inherited from its base. Compare both takes with the same checks and baseline."


def score(report, number, who, edited=False):
    """How the take reads as a whole. `score` always goes by rule 1, whoever made the take. scoreV2 goes by the rules of the report, which are not always known."""
    by_now = number is not None and type(report.get("scoreV2")) in (int, float)
    value, version = (report["scoreV2"], number) if by_now else (report.get("score"), motion_rules.OLD)
    if type(value) not in (int, float):
        return []
    text = f"Score {value:g} of 100, rules version {version}."
    if edited:
        text += " "+EDIT_SCOPE
    return [row("score", "takes", "score", text, value=value, rules=version, **who)]


def interaction(report, left, who=None, part="interaction", overlaps=None, edited=False, number=None):
    """The findings about hands, things and weight: the whole list if the report has it, else the worst in full and the next in one line. overlaps are
    the measurements behind the findings of the kind clipping. They are all there, also where the finding is not among the worst."""
    who, report = who or {}, {} if report is None else report
    if not isinstance(report, dict):
        left.out(part)
        report = {}
    listed = [one for key in ("findings", "worst", "next") for one in each(report.get(key), f"{part}.{key}", left, lambda one: [dict(one)])]
    # A hand that comes out behind a thing is the same overlap once more.
    same = lambda hole, one: one.get("frame") == hole["peakFrame"] and str(hole["obstacle"]) in one["text"] and str(hole.get("where", "")) in one["text"] and (  # noqa: E731
        one.get("kind", "clipping") in ("clipping", "hand_through") and one.get("category", "clearance") in ("clearance", "grip"))
    used, shown, bare = set(), [], []

    def overlap(hole):
        twins = [k for k, one in enumerate(listed) if same(hole, one)]
        used.update(twins)
        best = max((listed[k] for k in twins), key=lambda one: ("fix" in one, one.get("kind") == "clipping"), default={})
        (shown if twins else bare).append(hole)
        where = words(hole.get("where", hole["part"]))
        text = best.get("text") or (f"The {where} {'are' if where.endswith(('fingers', 'toes')) else 'is'} {hole['depthMetres']*100:.0f} cm inside {hole['obstacle']} at frame "
                                    f"{hole['peakFrame']} (frames {hole['startFrame']} to {hole['endFrame']-1}).")
        return [row("clipping", "clearance", "failed", text, frames=span(hole["startFrame"], hole["endFrame"]), frame=hole["peakFrame"], value=hole["depthMetres"],
                    limit=broken(best.get("value"), best.get("expected")), unit="m", part=hole["part"], fix=best.get("fix"), tried=best.get("tried"), object=hole.get("obstacle"), **who)]

    def finding(one):
        group = one.get("category", "clearance" if one.get("kind") == "clipping" else "flow")
        item = row(one.get("kind") or group+"_more", group, GRADE[one["severity"]], one["text"], frames=one.get("frames"), frame=one.get("frame"), value=one.get("value"),
                   limit=broken(one.get("value"), one.get("expected")), unit=one.get("unit"), part=one.get("part"), fix=one.get("fix"), tried=one.get("tried"), **who)
        if "eventFrames" in one:
            item["eventFrames"] = one["eventFrames"]
        return [item]
    def tilt(one):
        name, degrees, frame = one["object"], one["degrees"], one["frame"]
        if any(r.get("kind") == "held_tilt" and r.get("part") == name and r.get("frame") == frame for r in listed):
            return []
        return [row("held_tilt", "grip", "fact", f"{name} tilts most at frame {frame} ({degrees:g} degrees).",
                    frames=one["frames"], frame=frame, value=degrees, unit="degrees", object=name, part=one["joint"], **who)]

    found = each(overlaps, part.rsplit(".", 1)[0]+".clearance", left, overlap)
    found += each([one for k, one in enumerate(listed) if k not in used], part, left, finding)
    found += score(report, number, who, edited=edited)
    found += each(report.get("heldTilt"), part+".heldTilt", left, tilt)
    if "propSupport" in report:
        support = report["propSupport"]
        if isinstance(support, dict) and "findings" in support:
            found += each(support["findings"], part+".propSupport.findings", left, finding)
        else:
            left.out(part+".propSupport")
    counts = report.get("counts")
    if isinstance(counts, dict) and all(type(value) is int for value in counts.values()):
        # The report counts one overlap of a part within half a second, and in an edit none that the clip had before.
        alone = [] if edited else [hole for k, hole in enumerate(bare) if not any(
            hole["part"] == old["part"] and hole["startFrame"] < old["endFrame"]+15 and old["startFrame"] < hole["endFrame"]+15 for old in [*shown, *bare[:k]])]
        left.out(part, sum(counts.values())-len(listed)-len(alone))
    elif len(listed) > 2 or listed and (listed[0].get("severity") == "error" or len({one.get("category") for one in listed}) < len(listed)):
        # The summary of a scene has the worst three only: two of a category at most, and no notes after an error. It does not say of how many.
        left.out(part)
    partners = report.get("withPartners")
    if isinstance(partners, dict):
        found += meetings(partners, left, part+".withPartners")
    found += checked_goals(report, left, who, part)
    return found+rest(part, report, ("findings", "worst", "next", "heldTilt", "propSupport", "task", "surfaceChecks", "loadClearance", "handCrossings", "counts", "more", "scene", "withPartners"), left, who)


def issues(rows, left, who=None, count=None, part="issues"):
    """What an analysis or an audition measured against a limit."""
    def issue(one):
        name, value, limit, bound = one["metric"], number(one.get("value")), number(one.get("limit")), one.get("bound")
        unit, seen = unit_of(one.get("quantity", name), bound), number(one.get("observedValue"))
        if name == "framesMax" and one.get("action") == "missing_evidence" and one.get("message"):
            return [row("analysis_frame_limit", "numbers", "unknown", one["message"], value=seen, limit=limit,
                        unit="frames", **who or {})]
        ends = re.fullmatch(r"(.+)(Min|Max)(Metres|Degrees)?", name)
        what = big(words(ends[1] if ends else name))
        if one.get("part"):
            what += f" at {one['part']}"
        edge = "" if limit is None else f", and at {dict(Min='least', Max='most')[ends[2]]} {short(limit)} was asked for" if ends else f", and the limit is {short(limit)}"
        text = (f"{what} is {short(value)}{' '+unit if unit else ''}{edge}." if value is not None else
                f"{what} is {short(seen)}{' '+unit if unit else ''} where it could be measured, but that is too little to decide{edge}." if seen is not None else f"{what} could not be measured{edge}.")
        return [row(name, "numbers", "unknown" if value is None else "failed", text, frames=one.get("frames"), value=value if seen is None else seen,
                    limit=limit, unit=unit, part=one.get("part") or one.get("joint"), **who or {})]
    left.out(part, (count or 0)-len(rows or ()))
    # An analysis has the first six jumps of the root.
    full([one for one in rows or () if isinstance(one, dict) and one.get("metric") == "rootLeapMetres"], 6, part, left)
    return each(rows, part, left, issue)


def space(kind, report, left, who=None):
    """The rules about places that a motion was held to."""
    def rule(one):
        if one["status"] == "passed":
            return []
        deep, far = one.get("maxPenetrationMetres"), one.get("maxContactErrorMetres", one.get("maxReachErrorMetres"))
        value, status = far if deep is None else deep, WORDS.get(one["status"], "unknown")
        what = dict(avoid="stay out of its box", inside="stay inside its box", contact="stay on its place", reach="get to its place").get(one["mode"], one["mode"])
        text = f"{value:.3f} m off at frame {one['peakFrame']}" if status == "failed" and value is not None else "this could not be measured in all frames"
        return [row(f"{kind}_{one['mode']}", "space", status, f"{big(words(one['joint']))} should {what} ({kind} {one['index']}): {text}.", frames=span(one["startFrame"], one["endFrame"]),
                    frame=one.get("peakFrame"), value=value, limit=one.get("toleranceMetres"), unit="m", part=one["joint"], **who or {})]
    if not isinstance(report, dict):
        return []
    return each(report.get("constraints"), kind+".constraints", left, rule)+sweep(kind+"Repair", report.get("repair"), who)


def joints(report, left, who=None, part="biomechanics"):
    """Limits of joints from the request, hard and soft, and what the engine expects of an activity by itself. Only the first are a wish of anybody."""
    who = who or {}

    def limited(one):
        if one["status"] == "passed":
            return []
        status = WORDS.get(one["status"], "unknown")
        value, limit, unit, at, hard = number(one.get("value")), one["limit"], BOUNDS.get(one.get("bound")), one.get("peakFrame"), one["kind"] == "hard"
        what = big(words(one["metric"])) + (f" at {one['part']}" if one.get("part") else "")
        text = f"{what} could not be measured in all frames." if status == "unknown" or value is None else (
            f"{what} is {short(value)} {unit or ''}{'' if at is None else f' at frame {at}'}. "
            f"The request {'allows' if hard else 'prefers'} at {'least' if one.get('bound') == 'minDegrees' else 'most'} {short(limit)}.")
        return [row(one["metric"], "joints", status if hard or status == "unknown" else "warning", text, frames=None if at is None else [at, at+1],
                    frame=at, value=value, limit=limit, unit=unit, part=one.get("part"), **who)]

    def expected(one):
        name, value, limit, at = one["metric"], number(one.get("value")), one["limit"], one.get("peakFrame")
        knee, unit = re.fullmatch(r"(left|right)KneeFlexion", name), unit_of(name) or ("degrees" if one["action"] == "review_reversal" or name.endswith(("Flexion", "Swing", "Twist")) else None)
        text = (f"{big(words(name))} jumps back by {short(value)} degrees at frame {at}. About {short(limit)} would be usual in this motion." if one["action"] == "review_reversal" else
                (f"The {knee[1]} knee bends and stretches by only {short(value)} degrees" if knee else f"{big(words(name))} is {short(value)}{' '+unit if unit else ''}")
                + f". The activity {report.get('activity', '')!r} usually has at {'most' if value > limit else 'least'} {short(limit)}.")
        text += " This is what the engine expects, the request has no limit for it."
        return [row(name, "joints", "warning", text, frames=None if at is None else [at, at+1], frame=at, value=value, limit=limit, unit=unit, **who)]
    if not isinstance(report, dict):
        return []
    found = []
    if "reason" in report:
        found.append(row("biomechanics_unmeasured", "joints", "unknown", f"The joints could not be judged: {words(report['reason'])}.", **who))
    if "limits" in report:
        return found+each(report["limits"], part+".limits", left, limited)+each(report.get("hints"), part+".hints", left, expected)
    rows = report.get("highlights")
    known = report.get("hardFailures", 0)+report.get("softWarnings", 0)
    if len(rows or ()) >= 4:                                # The short form has the first four, and does not count the hard ones that are unknown.
        left.out(part, known-len(rows)) if not report.get("unknownCount") else left.out(part)
    return found+each(rows, part+".highlights", left, lambda one: limited(one) if "bound" in one else expected(one))


def craft(report, left, who=None, part="craft"):
    """Notes on the acting. They are advice, and none of them is a fault."""
    if not isinstance(report, dict):
        return []
    who, found = who or {}, []
    lists = [report.get("findings")] if "findings" in report else [(report.get("general") or {}).get("findings"), *(one.get("findings") for one in report.get("checks") or ())]
    if report.get("status") == "unavailable":
        found.append(row("craft_unavailable", "craft", "unknown", f"The acting could not be measured: {words(report.get('reason', 'unknown'))}. Look at the clip.", **who))
    else:
        for one in report.get("checks") or [dict(type=name, coverage="not_covered") for name in report.get("notCovered") or ()]:
            if one.get("coverage") == "not_covered":
                found.append(row("craft_not_covered", "craft", "unknown", f"Nothing was measured for {words(one['type'])}. {one.get('reason') or ''}", **who))

    def note(one):
        parts, amount = one.get("parts") or (), "" if number(one.get("value")) is None else f": {short(one['value'])} {one.get('unit') or ''}".rstrip()
        return [row(one["kind"], "craft", "note", one.get("why") or f"{big(words(one['kind']))}{amount}.", frames=one.get("frames"), value=one.get("value"), unit=str(one.get("unit") or "")[:12] or None,
                    part=parts[0] if len(parts) == 1 else None, fix=one.get("try"), **who)]
    left.out(part, report.get("findingCount", 0)-sum(len(rows or ()) for rows in lists))
    return found+[one for rows in lists for one in each(rows, part+".findings", left, note)]


def cues(node, who, part, left):
    """Does the motion look like the movement that was asked for? A conflict costs a take the recommendation, though it passed every check."""
    found, frames = [], span(node.get("startFrame"), node.get("endFrame"))
    for key in ("intent", "gesture"):
        cue = node.get(key)
        if isinstance(cue, dict) and cue.get("status") != "supported":
            what = cue.get("activity", cue.get("kind", key))
            why = ", ".join(map(words, cue.get("reasons") or ([cue["reason"]] if cue.get("reason") else ())))
            text = dict(conflict=f"This does not look like {what!r}", weak=f"This looks only a little like {what!r}").get(cue.get("status"), f"Nobody can tell whether this is {what!r}")
            found.append(row(f"{key}_{cue.get('status')}", "intent", dict(conflict="warning", weak="note").get(cue.get("status"), "unknown"),
                             text+(f" in the frames {frames[0]} to {frames[1]-1}" if frames else "")+(f": {why}." if why else "."), frames=frames, **who))
        elif cue is not None and not isinstance(cue, dict):
            left.out(f"{part}.{key}")
    return found


def audition(result, left):
    """Takes that were compared. Their rows have the first three issues and count the rest."""
    def take(one):
        who, rows, stages = dict(take=one["index"]), list(one["issues"]), one.get("phases") or ()
        rows += [issue for stage in stages for issue in stage.get("issues") or () if issue not in rows]
        found = issues(rows, left, who, one.get("issueCount"), "candidates.issues")+craft(one.get("craft"), left, who, "candidates.craft")+cues(one, who, "candidates", left)
        for stage in stages:
            found += cues(stage, who, "candidates.phases", left)+craft(stage.get("craft"), left, who, "candidates.phases.craft")
            found += rest("candidates.phases", stage, ("issues", "craft", "intent", "gesture", "status", "checks"), left, who)
        if "biomechanics" in (one.get("checks") or {}) and one.get("score") != 100:
            left.out("candidates.biomechanics")              # Something was taken off the score, and the row does not say for what.
        beside = one.get("reference")
        if isinstance(beside, dict) and beside.get("status") == "inconclusive":
            why = dict(static_motion="it hardly moves", insufficient_evidence="too little of it could be measured", reference_unavailable="the reference itself could not be measured",
                       estimated_source="its joints are only estimated", skeleton_mismatch="the two have different skeletons", unsupported_skeleton="this kind of skeleton cannot be compared")
            reason = beside.get("reason")
            found.append(row("reference_not_compared", "takes", "unknown", f"This take could not be compared with the reference: {why.get(reason, words(reason))}.", **who))
        if one.get("eligible") is False and not found:
            found.append(row("take_failed", "takes", "failed", "This take did not pass, and the answer does not say why.", **who))
        return found+rest("candidates", one, ("issues", "phases", "craft", "intent", "gesture", "status", "checks", "phaseIntentStatus", "phaseGestureStatus", "selectionScore", "reference"), left, who)
    found = each(result["candidates"], "candidates", left, take)
    if result.get("recommendedIndex", 0) is None and result.get("eligibleCount"):
        text = f"No take is recommended, though {result['eligibleCount']} of {result.get('count')} passed the checks: what they show is in conflict with what was asked."
        found.append(row("nothing_recommended", "takes", "warning", text))
    advised = result.get("timeMapSuggestion")
    if isinstance(advised, dict) and advised.get("status") != "proposed":
        found.append(row("no_time_map", "timing", "unknown", f"No timing could be proposed: {words(advised.get('reason', 'unknown'))}."))
    return found


def feet(one, who):
    """What will be seen of the feet and joints of a take of a model, and whether an edited joint got to its place."""
    said, edit, found, limit = one.get("feet"), one.get("edit"), [], motion_rules.generated("told")
    if said and said["way"] != "model":                          # Whoever asks for the feet of the model wants them to slide, on skates for example.
        most = round(limit["slide"]*max(1., said["seconds"]/limit["seconds"]), 3)
        if (way := said["slideMetres"]) is None:
            found.append(row("feet_uncertain", "feet", "unknown", said["note"], fix="Check the motion before comparing slide distances.", **who))
        elif way > most:
            found.append(row("feet_slide", "feet", "warning", f"The feet slide {way*100:.0f} cm over the ground in {said['seconds']:g} s. The limit is {limit['slide']*100:g} cm in {limit['seconds']:g} s.",
                             value=way, limit=most, unit="m", fix="Take another seed.", **who))
    if said and said["beyondDegrees"] > limit["joint"]:
        found.append(row("joint_past_limit", "joints", "warning", f"The {said['beyondJoint']} goes {said['beyondDegrees']:.0f} degrees past its limit at frame {said['beyondFrame']}.",
                         frame=said["beyondFrame"], value=said["beyondDegrees"], limit=limit["joint"], unit="degrees", part=said["beyondJoint"], fix="Take another seed.", **who))
    if edit and "flaw" in edit:
        found.append(row("edit_flaw", "flow", "warning", f"{big(edit['flaw'])}.", fix="Take another seed.", **who))
    for one in [edit]*(edit is not None and not edit["arrived"])+[old for old in (edit or {}).get("earlier", ()) if not old["stayed"]]:
        found += missed(dict(joint=one["joint"], frame=one["frame"], errorMetres=one["offMetres"], toleranceMetres=motion_rules.generated("edit.off"), fix=edit.get("fix")), who)
    return found


def generated(result, left):
    """Takes of a model. What was thrown away on the way is no fault of those that are here."""
    return each(result["candidates"], "candidates", left, lambda one: joints(one.get("biomechanics"), left, dict(take=one["candidate"]), "candidates.biomechanics")+feet(
        one, dict(take=one["candidate"]))+rest("candidates", one, ("biomechanics", "candidate", "sample", "generationFingerprint", "feet", "edit"), left, dict(take=one["candidate"])))


def fits(result, link, left):
    """One take per kit. The receipt counts what its report measured, the row has the worst three findings and the first three warnings."""
    counted = {one.get("candidate"): one["keys"] for one in link.get("artifacts") or () if isinstance(one.get("keys"), dict)}

    def take(one):
        who, found, draft = dict(take=one["take"]), [], one.get("verdict") == "draft"
        texts, why = one.get("warnings") or [], one.get("reason") or ""
        if one.get("passed") is False and not draft:
            # Where the reason is only the first warnings once more, these have rows of their own.
            why = "" if texts and why.startswith(texts[0]) else why
            found.append(row("take_failed", "takes", "failed", f"{one.get('kit', 'This kit')}: not possible{': '+why if why else ', see the other rows of this take'}{'' if why.endswith('.') else '.'}", **who))
        found += each(one.get("instead"), "takes.instead", left, lambda text: [row("other_way", "takes", "note", text, **who)])
        found += interaction({key: one[key] for key in ("worst", "counts", "score", "scoreV2") if key in one}, left, who, "takes.interaction", number=link.get("rules"))
        if not draft:
            facts = counted.get(one["take"])
            found += advice(texts, found, left, who, "takes.warnings")
            full(texts, 3, "takes.warnings", left)
            if facts:
                left.out("takes.targets", sum(facts.get(key) or 0 for key in ("failedTargets", "failedContacts", "outOfReach")))
            elif one.get("passed") is False:
                left.out("takes.targets")
        return found+rest("takes", one, ("passed", "reason", "instead", "worst", "counts", "warnings"), left, who)
    return each(result["takes"], "takes", left, take)+each(result.get("notMade"), "notMade", left, lambda one: [
        row("kit_not_made", "takes", "failed", f"{one['kit']}: no take was made. {one['reason']}")])


def edited(result, operation, left):
    """What an edit or an analysis was held to."""
    found = [one for kind in ("scene", "space") for one in space(kind, result.get(kind), left)]
    known = isinstance(result.get("biomechanics"), dict)
    held = [one for one in result.get("issues") or () if not (isinstance(one, dict) and (
        str(one.get("metric")).startswith(("scene", "space")) and "index" in one and found or known and "bound" in one))]
    found = issues(held, left)+found+joints(result.get("biomechanics"), left)+craft(result.get("craft"), left)
    if not isinstance(result.get("issues") or [], list):
        left.out("issues")
    if operation in ("motion_compose", "motion_loop"):
        found += each(result.get("targets"), "targets", left, lambda one: missed(one, {}) if one.get("passed") is False else [])
    return found


def film(result, left):
    """Places of a copied film to compare with the pictures. Only a person or an agent can say whether they are right."""
    shots = {one["shot"]: one["takeStart"]-one["startFrame"] for one in result.get("shots") or () if isinstance(one, dict) and {"shot", "takeStart", "startFrame"} <= set(one)}

    def place(one):
        # They count in the film. The take begins later where shots were left out, and the player shows the take.
        away = shots.get(one.get("shot"), 0)
        at = lambda key: None if one.get(key) is None else one[key]+away  # noqa: E731
        # Nothing was read there, or not from this person. A moving camera shows as steps that nobody made, unless nobody could see whether it moved. The
        # others are places to compare.
        status = "unknown" if one["text"].startswith("Nobody could see") else dict(unseen="unknown", camera="warning").get(one["kind"], "note")
        return [row("look_"+one["kind"], "review", status, one["text"], frames=span(at("startFrame"), at("endFrame")), frame=at("frame"), part=one.get("limb") or one.get("joint") or one.get("side"))]
    found = each(result.get("look"), "look", left, place)
    left.out("look", result.get("lookCount", 0)-len(result.get("look") or ()))
    if result.get("notFitted"):
        found.append(row("shots_not_fitted", "review", "warning", f"The shots {', '.join(map(str, result['notFitted']))} were taken over as they are, though what was asked for them is new or they are drafts."))
    for key, text in (("notesNotUsed", "belong to shots that were not fitted now"), ("notesNoLongerGiven", "of the earlier job were not given again, so they no longer count")):
        if result.get(key):
            found.append(row(key, "review", "note", f"{len(result[key])} notes {text}."))
    return found


def pictured(result, left):
    """What a problem sheet shows: only what can be drawn, and not how bad it is. The report of motion_analyze has the rest."""
    left.out("problems")
    def problem(one):
        code_, more = known(one["text"], "problem")
        return [row(code_, "review", "warning", one["text"], frames=[one["frame"], one["frame"]+1], frame=one["frame"], **more)]
    return each(result["problems"], "problems", left, problem)


def meetings(node, left, part):
    """What several people do to each other, and who is in whom."""
    def touch(one):
        more = dict(frames=span(one.get("startFrame"), one.get("endFrame")), part=one["who"])
        missing = [] if one.get("passed") is not False else [row("touch_missed", "grip", "failed", one.get("why") or f"{one['who']} does not reach {one['on']}.", unit="m",
                                                                 value=one.get("maxErrorMetres", one.get("missMetres")), limit=one.get("toleranceMetres"), **more)]
        if not one.get("note"):
            return missing
        code_, said = known(one["note"], "touch_note")
        if code_ != "touch_note":                                # The sentence does not say who, and this row does.
            person, _, limb = one["who"].partition(".")
            more.update(part=motion_said.part(limb), person=person)
        return missing+[row(code_, "grip", "warning", one["note"], **{**said, **more})]

    def overlap(one):
        names = [text.replace(".", "'s ").replace("-", " ") for text in one["parts"]]
        return [row("bodies_overlap", "clearance", "failed", f"{names[0]} is {one['metres']:.2f} m inside {names[1]} at frame {one['peakFrame']}.", object=one["parts"][1], frames=span(one.get("startFrame"), one.get("endFrame")),
                    frame=one["peakFrame"], value=one["metres"], unit="m", part=one["parts"][0])]
    full(node.get("between"), 24, part+".between", left)
    return each(node.get("touches"), part+".touches", left, touch)+each(node.get("between"), part+".between", left, overlap)


def scene(result, link, left):
    """Several people: each one alone, and then together. The summary of a person has the first six or eight rows of each kind and only sometimes says
    how many there are."""
    missed = any(isinstance(one, dict) and one.get("name") in ("effector_targets", "limb_reach") and one.get("status") != "passed" for one in link.get("checks") or ())

    def person(one):
        who = dict(take=people.index(one)+1)
        keys = {name: one[key] for key, name in (("missedTargets", "targets"), ("clearance", "clearance"), ("interaction", "interaction"), ("warnings", "warnings")) if key in one}
        found = poses(keys, left, who, "performers")
        full(one.get("missedTargets"), 8, "performers.missedTargets", left)
        full(one.get("clearance"), 6, "performers.clearance", left)
        left.out("performers.warnings", one.get("moreWarnings", 0))
        spoken(one.get("warnings"), one.get("moreWarnings", 0), "performers.warnings", left)
        if one.get("passed") is False and missed:
            left.out("performers.contacts")                  # Its holds and its reach are in scene.json only.
        if one.get("passed") is False and not any(row["status"] == "failed" for row in found):
            found.append(row("performer_failed", "takes", "failed", "This person's motion did not pass. The file scene.json says why.", **who))
        for line in found:
            line["text"], more = cut(f"{one['name']}: {line['text']}")
            if more:
                line.setdefault("fix", cut(more)[0])
        return found+rest("performers", one, (*keys, "missedTargets", "moreWarnings", "passed", "targets"), left, who)
    people = result["performers"]
    # Three sentences about things that go through somebody or float are the most that a scene has.
    full([text for text in result.get("warnings") or () if re.match(r"(?:'[^']+'|\"[^\"]+\") (?:of .+? goes|floats) ", str(text))], 3, "result.warnings", left)
    return each(people, "performers", left, person)+meetings(result, left, "result")


# The list -----------------------------------------------------------------------------------------------------------------------------------

# Fields of a result that the readers above take.
READ = frozenset(("idleHands", "keys", "interaction", "issues", "candidates", "takes", "notMade", "look", "notFitted", "notesNotUsed", "notesNoLongerGiven", "performers", "touches", "between", "warnings",
                  "problems", "scene", "space", "biomechanics", "craft", "timeMap", "intent", "targets", "status", "passed", "quality", "reviewUnavailable", "recommendedIndex",
                  "timeMapSuggestion", "footSlide", "upright", "reachLean"))


def foot_slide(one, left, found):
    """Low moving feet have their own evidence even when planted drift is zero."""
    if one["status"] == "not_detected":
        return []
    if one["status"] == "unknown":
        return [row("foot_slide", "feet", "unknown", one["note"], fix="Include a standing interval to establish foot height.")]
    if one["status"] != "suspected" or number(one.get("metres")) is None:
        left.out("footSlide")
        return []
    # A clipped interaction keeps the full travel. Otherwise only the rounding differs.
    for item in found:
        if item["code"] not in ("foot_slide", "foot_skate") or not item.get("part") or item.get("unit") != "m":
            continue
        if item["part"] != one.get("part", item["part"]) or item.get("frames") != one["framesExclusive"]:
            continue
        if abs(item["value"]-one["metres"]) <= .00055:
            return []
        if one.get("part") and (event := item.get("eventFrames")):
            a, b = item["frames"]
            if event[0] <= a < b <= event[1] and event != [a, b]:
                return []
    return [row("foot_slide", "feet", "warning", f"A low foot moved {short(one['metres'])} m. Sliding is suspected.",
                value=one["metres"], unit="m", frames=one["framesExclusive"], part=one.get("part"), fix=one["note"])]


def idle_hands(points, sk, args, keys, stage=None):
    """Highest free elbow per side on the delivered motion, in world metres."""
    import numpy as np
    notes = []
    names = list(sk.bone_order_names)
    for side in ("left", "right"):
        joint = side+"-hand"
        shoulder, elbow, wrist = (points[:, names.index(side.title()+bone), 1] for bone in ("Arm", "ForeArm", "Hand"))
        height = elbow-shoulder
        free = (height > .08) & (wrist < elbow)
        if not free.any():
            continue
        windows = [*args.get("contacts", ()), *keys.get("contacts", ()), *args.get("busy", ()),
                   *keys.get("surfaceChecks", {}).get("checks", ())]
        for obj in args.get("objects", ()):
            windows.extend(obj.get("held", ()))
        for group in ("touches", "bodyTouches"):
            windows.extend(keys.get("task", {}).get("checks", {}).get(group, ()))
        for item in windows:
            if joint in (item.get("part"), item.get("joint")):
                free[item.get("startFrame", 0):item.get("endFrame", len(free))] = False
        poses = args.get("poses", [])
        for pose, following in zip(poses, [*poses[1:], dict(frame=len(free))]):
            if any(place.partition("@")[0] == joint for place in pose.get("support", ())):
                free[pose["frame"]:following["frame"]] = False
        if stage is not None and free.any():
            from motion_readback import exclude_touches
            exclude_touches(stage, joint, free)
        if free.any():
            frame = int(np.argmax(np.where(free, height, -np.inf)))
            cm = float(height[frame])*100
            notes.append(row("idle_elbow", "pose", "note",
                             f"At frame {frame} the {side} elbow is {cm:.1f} cm above the shoulder.",
                             fix=f'If this hand has nothing to do, write "{side}Hand": {{"relax": true}} to let it hang.',
                             part=side+"-elbow", frame=frame, value=round(cm, 2), limit=8, unit="cm"))
    return notes


def finished(report, args, stage, keys):
    """Advisory observations only. Keep these out of the checks of a saved take."""
    from motion_readback import clearance
    if notes := idle_hands(stage.xyz, stage.sk, args, keys, stage):
        report["idleHands"] = notes
    soft = [item for item in args.get("obstacles", ()) if item.get("soft") and not item.get("ghost")]
    if soft:
        fists = [(name, joint.split("-")[0], a, b) for name, joint, a, b, _ in stage.holds() if joint.endswith("-hand")]
        _, depths = clearance(stage.tracks, stage.sk, soft, stage.poses, stage.moving, homes=stage.homes,
                              fists=fists, scale=stage.size, ground=stage.ground, report_soft=True)
        if depths:
            report["softDepths"] = depths


def everything(status, left):
    link, result, found = status["rlink"], status["result"], []
    operation = link.get("operation")

    def section(name, make):
        """One part of the answer. If it cannot be read, the others still can."""
        try:
            found.extend(make())
        except ODD:
            left.out(name)
    section("checks", lambda: checks(link, result, left))
    if "idleHands" in result:
        section("idleHands", lambda: result["idleHands"])
    if "keys" in result:
        section("keys", lambda: poses(result["keys"], left, edited=bool(result.get("clips")), number=rules(status)))
    if "interaction" in result:
        section("interaction", lambda: interaction(result["interaction"], left, number=rules(status)))
    if "footSlide" in result:
        section("footSlide", lambda: foot_slide(result["footSlide"], left, found))
    if operation == "motion_audition":
        section("candidates", lambda: audition(result, left))
    elif "candidates" in result:
        section("candidates", lambda: generated(result, left))
    if "takes" in result:
        section("takes", lambda: fits(result, link, left))
    if "look" in result:
        section("look", lambda: film(result, left))
    if "problems" in result:
        section("problems", lambda: pictured(result, left))
    if isinstance(result.get("performers"), list) and any(isinstance(one, dict) for one in result["performers"]):
        section("performers", lambda: scene(result, link, left))
    else:
        section("result", lambda: edited(result, operation, left))
    section("result", lambda: rest("result", result, READ, left))
    section("warnings", lambda: advice(result.get("warnings"), found, left))
    return found


def rules(status):
    """The rules that the report was judged by, or None if nobody can know. Engines up to 2.2 wrote them down only for key poses."""
    link, keys = status["rlink"], status["result"].get("keys")
    if type(link.get("rules")) is int and link["rules"] > 0:
        return link["rules"]
    try:
        return motion_rules.of(keys) if link.get("operation") == "motion_keyframe" and isinstance(keys, dict) and ("rules" in keys or "interaction" in keys) else None
    except ODD:
        return None


class Clock:
    """Which file of the answer a row is about. Frames only mean something together with the file that they count in."""

    def __init__(self, status, left):
        link, result = status["rlink"], status["result"]
        if not isinstance(link.get("artifacts", []), list):
            left.out("artifacts")
        rows = lambda value: [(k, one) for k, one in enumerate(value) if isinstance(one, dict)] if isinstance(value, list) else []  # noqa: E731
        files = rows(link.get("artifacts"))
        self.files = [(k, one) for k, one in files if one.get("type") == "motion.clip" and one.get("role") == "master"]
        people = result.get("performers") if rows(result.get("performers")) else []
        self.names = [one["name"] if isinstance(one, dict) and isinstance(one.get("name"), str) else None for one in people]
        # An analysis, an audition and a review judge files that were handed in, and so does an import into an editor. These are no artifacts of the answer
        # but stand in its sources: take -> (number there, how many frames, name). rates: take -> frames a second of that file, if the answer says it.
        self.given, operation = {}, link.get("operation")
        self.rates, self.usual = {}, None if operation in AS_GIVEN else rate(result.get("fps")) or FPS
        names, hashes = link.get("sources") if isinstance(link.get("sources"), list) else [], link.get("sourceHashes") if isinstance(link.get("sourceHashes"), dict) else {}

        def place(digest, count=None):
            name = next((name for name in (*names, *hashes) if isinstance(name, str) and isinstance(digest, str) and hashes.get(name) == digest), None)
            return names.index(name) if name in names else None, count, name
        if operation == "motion_audition":
            self.given = {one["index"]: place(one.get("sha256"), one.get("frames")) for _, one in rows(result.get("candidates")) if type(one.get("index")) is int}
            self.rates = {one["index"]: rate(one.get("fps")) for _, one in rows(result.get("candidates")) if type(one.get("index")) is int}
        elif operation in ("motion_analyze", "kimodo_review"):
            digest = next((one["sourceSha256"] for _, one in files if "sourceSha256" in one), None)
            self.given = {None: place(digest, result.get("sourceEnd") if operation == "motion_analyze" else None)}
            self.rates = {None: rate(result.get("fps" if operation == "motion_analyze" else "sourceFps"))}
        elif operation == "motion_editor_import" and len(names) == 1:
            self.given = {None: (0, result.get("frames"), names[0])}

    def person(self, one):
        """Whose row this is in a scene, or None if it is about the whole scene. All of them count alike, so a row about two people goes to the first. A name can
        be a word like a, so it only counts where the engine writes one."""
        if one.get("take"):
            return self.names[one["take"]-1]
        if one.get("person") and one["person"] in self.names:
            return one["person"]
        owner, dot, _ = str(one.get("part", "")).partition(".")
        if dot and owner in self.names:
            return owner
        ways = r"(?<!\w){0}(?:'s |\.(?:left|right|head|neck|chest|torso|pelvis)\b)|^{0} (?:is|and|travels) |\bof {0} (?:could|for|goes|and|has) "
        found = [(place.start(), name) for name in self.names if name and (place := re.search(ways.format(re.escape(name)), one["text"]))]
        return min(found)[1] if found else None

    def file(self, one):
        """({"of": number in artifacts} or {"source": number in sources} or nothing, how many frames that file has, frames a second)"""
        if self.names:
            who = self.person(one)
            mine = [(k, item) for k, item in self.files if who and item.get("performer") == who][:1]
        else:
            mine = [(k, item) for k, item in self.files if item.get("candidate") == one.get("take")]
        if len(mine) == 1:
            return dict(of=mine[0][0]), mine[0][1].get("frames"), rate(mine[0][1].get("fps")) or self.usual
        number, count, _ = self.given.get(one.get("take"), (None, None, None))
        return *(({}, None) if number is None else (dict(source=number), count)), self.rates.get(one.get("take"), self.usual)

    def told(self, one):
        """A row in the form of the workbench: frames as [first, last], and only with the file that they count in. If the answer does not name that file, the
        sentence and args name the frames."""
        (shown, count, fps), frames, at = self.file(one), one.get("frames"), one.get("frame")
        frames = frames or (None if at is None else [at, at+1])
        args = {key: value[:80] if isinstance(value, str) else number(value) for key, value in dict(
            part=one.get("part"), object=one.get("object"), rules=one.get("rules"), **(dict(performer=self.person(one)) if self.names else dict(take=one.get("take"))), **one.get("args", {})).items()}
        args = {key: value for key, value in args.items() if value is not None}
        text = one["text"]
        if frames and shown:
            first, last = frames[0], (frames[1] if type(count) is not int else min(frames[1], count))-1
            if first <= last:
                shown.update(frames=[first, last], **({"at": at} if at is not None and first <= at <= last else {}))
        elif frames:
            name = self.given.get(one.get("take"), (None, None, None))[2]
            args.update(dict(source=name) if name and len(name) <= 80 else {}, first=frames[0], last=frames[1]-1)
            if not re.search(r"\b[Ff]rames? \d", text):
                text = cut(text.rstrip(".")+(f" (frame {frames[0]})." if frames[1]-frames[0] == 1 else f" (frames {frames[0]} to {frames[1]-1})."))[0]
        for key in ("object", *one.get("args", {})):    # The workbench takes six. What else there was is in the sentence.
            if len(args) > 6:
                args.pop(key, None)
        # The time in the file that the frames count in. Nobody can know it where the answer does not say how fast that file runs.
        seconds = dict(seconds=[round(frames[0]/fps, 3), round((frames[1] if type(count) is not int else max(frames[0]+1, min(frames[1], count)))/fps, 3)]) if frames and fps else {}
        if "fix" in one and ("tried" in one or re.search(r"\d", one["fix"])):
            tried = one.get("tried")
            shown["tried"] = tried if (isinstance(tried, dict) and set(tried) == {"from", "to", "unit"} and number(tried["from"]) is not None
                                       and number(tried["to"]) is not None and 0 <= 3*tried["to"] <= 2*tried["from"]
                                       and isinstance(tried["unit"], str) and 0 < len(tried["unit"]) <= 12) else False
        return dict(code=one["code"], group=one["group"], status=STATUS[one["status"]], **(dict(level=one["status"]) if one["status"] in LEVELS else {}), text=text, **shown, **seconds,
                    **{key: one[key] for key in ("value", "limit", "before", "unit", "fix") if key in one}, **({"args": args} if args else {}))


def weight(rows):
    """Bytes of these rows as JSON."""
    return len(json.dumps(rows, ensure_ascii=False).encode("utf8", "replace"))


def remainder(more, missing):
    """The last row of a list that is not everything."""
    called = dict(keys="key pose report", candidates="takes", performers="people", result="answer")
    names = [" of the ".join(called.get(name, words(name)) for name in reversed(part.split("."))) for part in missing]
    names = ", ".join(names[:3])+(f" and {len(names)-3} more parts" if len(names) > 3 else "")
    why = [text for text in (more and f"{more} more {'is' if more == 1 else 'are'} known", names and f"nobody can tell how much is missing from the {names}") if text]
    return dict(code="not_everything", group="list", status="inconclusive", text=cut(f"This list is not everything: {' and '.join(why)}.")[0], **({"value": more} if more else {}))


def build(status):
    """The two fields for one saved answer. findings is the list, what is worst first. findingsInfo says how to take it: more is what is known to be left
    out, missing names the parts of the answer that have more or could not be read, without anybody knowing how much, and complete says that there is
    neither. rules are those of the report, or None if nobody can know."""
    left = Left()
    found, number = everything(status, left), rules(status)
    clock = Clock(status, left)
    found.sort(key=lambda one: ORDER.index(one["status"]))
    rows = each(found, "result", left, lambda one: [clock.told(one)])
    missing = [name[:60] for name in left.missing]
    missing = missing[:NAMES-1]+["others"] if len(missing) > NAMES else missing
    kept, last = rows, []
    while True:
        more = len(rows)-len(kept)+left.more
        last = [remainder(more, missing)] if more or missing else []
        if len(kept)+len(last) <= ROWS and weight(kept+last) <= BYTES:
            break
        kept = kept[:min(len(kept)-1, ROWS-1)]
    return dict(findings=kept+last, findingsInfo=dict(schema=SCHEMA, rules=number, more=more, missing=missing, complete=not last))


def asked(meta):
    """Did the host ask for the list, in a version that this engine has?"""
    host = meta.get("ruyi.hyperlink/host") if isinstance(meta, dict) else None
    versions = host.get("findings") if isinstance(host, dict) else None
    return isinstance(versions, list) and any(type(number) is int and number in VERSIONS for number in versions)


def cause(answer):
    """Why this job failed, as data beside its sentence: a code, and for the memory of the card how much was free and how much was needed."""
    error = answer["error"]
    for name, pattern in CAUSED:
        if found := re.search(pattern, error):
            if name == "gpu_memory":
                return dict(code=name, value=int(found[1]), limit=int(found[2])+int(found[3]), unit="MiB")
            return dict(code=name)
    return dict(code=BY_CODE.get(answer.get("code"), "job_failed"))


def beside(answer):
    """The same answer with the list and its info in the receipt, and for a failed job the cause as data. What is no finished job comes back as it is, and so does
    the short view with scope=masters: it has no result to read."""
    if isinstance(answer, dict) and answer.get("state") == "failed" and isinstance(answer.get("error"), str):
        return dict(answer, cause=cause(answer))
    if not isinstance(answer, dict) or answer.get("state") not in ("done", "partial") or not isinstance(answer.get("rlink"), dict) or not isinstance(answer.get("result"), dict):
        return answer
    try:
        made = build(answer)
    except Exception:                                        # noqa: BLE001
        # The list is a service, and the job is as good without it. But nobody may take silence for a good job.
        made = dict(findings=[dict(code="not_everything", group="list", status="inconclusive", text="The list of what did not pass could not be made. The result of the job says it in its own form.")],
                    findingsInfo=dict(schema=SCHEMA, rules=None, more=0, missing=["everything"], complete=False))
    return dict(answer, rlink=dict(answer["rlink"], **made))
