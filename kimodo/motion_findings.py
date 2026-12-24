"""One list of everything that is wrong with a finished job, whatever tool made it.

Every report of this engine has its own form: checks, targets, findings of the interaction report, issues of an analysis, joins, places in a film. A
page that shows them needs one form. The list is read from the saved answer each time somebody asks for it, so it works for old jobs too, and it is
never saved: the receipt keeps its seal. It stands in the new field rlink.findings and only goes to a host that asks for it, because it can hold as
much as the rest of the answer. Nothing is judged here. A row says what the report says, by the rules of the report.

Standard library only: the program that answers has no numpy loaded."""
import json
import re

SCHEMA = "ruyi.motion.findings.v1"
VERSIONS = 1,                                  # what a host may ask for: _meta["ruyi.hyperlink/host"] = {"findings": [1]}
ROWS, BYTES = 64, 24*1024
# failed: a limit is broken. warning: it will be seen. unknown: nobody could measure or check it. note: worth a look.
ORDER = "failed", "warning", "unknown", "note"
GRADE = dict(error="failed", warning="warning", note="note")
CHECK = dict(failed="failed", partial="failed")
GROUP = dict(effector_targets="reach", limb_reach="reach", contacts_kept="reach", body_clearance="clearance", biomechanics_limits="joints", scene_constraints="space", space_constraints="space",
             numerical_quality="numbers", analysis_limits="numbers", seam_sliding="joins", time_map_guard="timing", audition_constraints="takes", fit_takes="takes",
             follow_review="review", craft_review="review", retarget_review="review")
UNITS = dict(Metres="m", Degrees="degrees", Fraction="fraction")


def code(text):
    """A name as hosts take it: lower case, at most 48 characters. joint_kneeTurn becomes joint_knee_turn."""
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(text)).lower()
    return re.sub(r"[^a-z0-9_.-]+", "_", text).strip("_")[:48] or "other"


def row(name, group, status, text, **more):
    return dict(code=code(name), group=code(group), status=status, text=str(text)[:600], **{key: value for key, value in more.items() if value is not None})


def span(first, end):
    """[first, end) as everywhere in a receipt."""
    return None if first is None or end is None else [first, end]


def moment(text):
    """The frames that a sentence names, as [first, end)."""
    found = re.search(r"\bat frame (\d+)", text) or re.search(r"\bframes? (\d+)(?: (?:to|and) (\d+))?", text)
    if not found:
        return None
    first = int(found[1])
    return [first, max(first, int(found[2]))+1 if found.re.groups > 1 and found[2] else first+1]


def broken(value, expected):
    """The end of the expected range that the value is beyond."""
    if not isinstance(expected, list) or len(expected) != 2 or not all(type(v) in (int, float) for v in (value, *expected)):
        return None
    return expected[1] if value > expected[1] else expected[0] if value < expected[0] else None


# What each kind of report turns into. They yield rows and add to `left` what the report leaves out. -------------------------------------------

def allowed():
    """How far a limb may stay from its place, by the same number as the check limb_reach."""
    from motion_keys import TARGET
    return TARGET


def checks(link):
    for one in link["checks"]:
        if one["status"] != "passed":
            yield row(one["name"], GROUP.get(one["name"], "files"), CHECK.get(one["status"], "unknown"), one.get("reason") or f"{one['name']}: {one['status']}",
                      value=one.get("maxMetres"), unit="m" if "maxMetres" in one else None, take=one.get("candidate"))


def poses(keys, left, who=None):
    """Targets, holds, reach and overlaps of a key pose take, as far as its report lists them."""
    for one in keys.get("targets") or ():
        if one.get("passed") is False:
            yield row("target_missed", "reach", "failed", f"{one['joint']} misses its place by {one['errorMetres']:.3f} m at frame {one['frame']}.", frames=[one["frame"], one["frame"]+1],
                      frame=one["frame"], value=one["errorMetres"], limit=one.get("toleranceMetres"), unit="m", part=one["joint"], **who or {})
    for one in keys.get("contacts") or ():
        if one.get("passed") is False:
            yield row("contact_drifts", "reach", "failed", f"{one['joint']} drifts {one['maxDriftMetres']:.3f} m from what it holds on to at frame {one['driftFrame']}.",
                      frames=span(one["startFrame"], one["endFrame"]), frame=one["driftFrame"], value=one["maxDriftMetres"], limit=one.get("toleranceMetres"), unit="m", part=one["joint"], **who or {})
    for one in keys.get("reach") or ():
        if one["maxShortfallMetres"] > allowed():
            yield row("out_of_reach", "reach", "failed", f"{one['joint']} is {one['maxShortfallMetres']:.3f} m short of its place at frame {one['peakFrame']}.", frames=span(one["startFrame"], one["endFrame"]),
                      frame=one["peakFrame"], value=one["maxShortfallMetres"], limit=allowed(), unit="m", part=one["joint"], **who or {})
    for one in keys.get("clearance") or ():
        yield row("overlap", "clearance", "failed", f"{one['part']} is {one['depthMetres']:.3f} m inside {one['obstacle']} at frame {one['peakFrame']}.",
                  frames=span(one["startFrame"], one["endFrame"]), frame=one["peakFrame"], value=one["depthMetres"], unit="m", part=one["part"], **who or {})
    yield from interaction(keys.get("interaction"), left, who)


def interaction(report, left, who=None):
    """The findings about hands, things and weight. The whole list if the report has it, else the worst in full and the next in one line."""
    if not report:
        return
    told = [*(report.get("findings") or ()), *(report.get("worst") or ()), *(report.get("next") or ())]
    for one in told:
        group = one.get("category", "flow")
        yield row(one.get("kind") or group+"_more", group, GRADE[one["severity"]], one["text"], frames=one.get("frames"), frame=one.get("frame"), value=one.get("value"),
                  limit=broken(one.get("value"), one.get("expected")), unit=one.get("unit"), part=one.get("part"), fix=one.get("fix"), **who or {})
    if "counts" in report:
        left.append(max(0, sum(report["counts"].values())-len(told)))
    elif told:
        left.append(None)                                      # The summary of a scene has only the worst, and does not say of how many.


def issues(rows, left, who=None, count=None):
    """What an analysis or an audition measured against a limit."""
    for one in rows or ():
        name, value, limit = one["metric"], one.get("value"), one.get("limit")
        unit = next((word for end, word in UNITS.items() if name.endswith(end)), "degrees" if one.get("bound") in ("minDegrees", "maxDegrees") else None)
        text = f"{name} could not be measured." if value is None else f"{name} is {value:.4g}"+(f", the limit is {limit:.4g}." if type(limit) in (int, float) else ".") if type(value) in (int, float) else f"{name}: {value}"
        yield row(name, "numbers", "unknown" if value is None else "failed", text, frames=one.get("frames"), value=value, limit=limit, unit=unit, part=one.get("joint"), **who or {})
    left.append(max(0, (count or 0)-len(rows or ())))


def edited(link):
    """The constraints and joint limits that an edit was held to. An analysis has the same ones among its issues."""
    for item in link["artifacts"]:
        if link["operation"] not in ("motion_compose", "motion_loop") or item["role"] != "master":
            continue
        for kind in ("scene", "space"):
            for one in (item.get(kind) or {}).get("constraints") or ():
                if one["status"] == "passed":
                    continue
                deep, far = one.get("maxPenetrationMetres"), one.get("maxContactErrorMetres", one.get("maxReachErrorMetres"))
                value = far if deep is None else deep
                text = "could not be measured." if value is None else f"{value:.3f} m off at frame {one['peakFrame']}."
                yield row(f"{kind}_{one['mode']}", "space", CHECK.get(one["status"], "unknown"), f"{kind} {one['index']}, {one['joint']} {one['mode']}: {text}",
                          frames=span(one["startFrame"], one["endFrame"]), frame=one.get("peakFrame"), value=value, limit=one.get("toleranceMetres"), unit="m", part=one["joint"])
        for one in (item.get("biomechanics") or {}).get("highlights") or ():
            at, degrees = one.get("peakFrame"), "degrees" if one.get("bound") in ("minDegrees", "maxDegrees") else None
            yield row(one["metric"], "joints", CHECK.get(one["status"], "unknown") if one.get("kind") == "hard" else "warning", f"{one['metric']} is out of what was asked"+(
                "." if at is None else f" at frame {at}."), frame=at, value=one.get("value"), limit=one.get("limit"), unit=degrees)


def joins(link):
    for number, seam in enumerate(link.get("seams") or (), 1):
        for one in (seam.get("feet") or {}).get("slides") or ():
            yield row("seam_slide", "joins", "note" if one["inSource"] else "warning", f"The {one['foot']} foot slides {one['metres']:.2f} m while it is down at join {number}"+(
                ", as in the source clip." if one["inSource"] else "."), frames=span(one["startFrame"], one["endFrame"]), value=one["metres"], unit="m", part=one["foot"]+"-foot")


def film(result, left):
    """Places of a copied film to compare with the pictures. Only a person or an agent can say whether they are right."""
    for one in result.get("look") or ():
        yield row("look_"+one["kind"], "review", "note", one["text"], frames=span(one.get("startFrame"), one.get("endFrame")), frame=one.get("frame"), part=one.get("side"))
    left.append(max(0, result.get("lookCount", 0)-len(result.get("look") or ())))


def scene(result, left):
    """Several people: each one alone, what they do to each other, and who is in whom."""
    for number, person in enumerate(result.get("performers") or (), 1):
        who = dict(take=number)
        yield from poses(dict(targets=person.get("missedTargets"), clearance=person.get("clearance"), interaction=person.get("interaction")), left, who)
    for one in result.get("touches") or ():
        if one.get("passed") is False:
            yield row("touch_missed", "grip", "failed", one.get("why") or f"{one['who']} does not reach {one['on']}.", frames=span(one.get("startFrame"), one.get("endFrame")), part=one["who"])
    for one in result.get("between") or ():
        yield row("bodies_overlap", "clearance", "failed", f"{one['parts'][0]} is {one['metres']:.2f} m inside {one['parts'][1]}.", frame=one["peakFrame"], value=one["metres"], unit="m", part=one["parts"][0])


def everything(status, left):
    link, result = status["rlink"], status["result"]
    yield from checks(link)
    yield from poses(result.get("keys") or {}, left)
    yield from interaction(result.get("interaction"), left)
    yield from issues(result.get("issues"), left)
    for one in result.get("candidates") or ():
        if "issues" in one:                                    # An audition. The candidates of a generation have none.
            yield from issues(one["issues"], left, dict(take=one["index"]), one.get("issueCount"))
    for one in result.get("takes") or ():
        yield from interaction(dict(worst=one.get("worst")), left, dict(take=one["take"]))
    yield from edited(link)
    yield from joins(link)
    yield from film(result, left)
    yield from scene(result, left)
    for text in (*(result.get("warnings") or ()), *((result.get("keys") or {}).get("warnings") or ())):
        if frames := moment(text):                             # The others stay where they are: nobody could show them.
            yield row("warning", "advice", "warning", text, frames=frames, frame=frames[0])


def rules(status):
    """The rules that the report was judged by, or None if nobody can know. Engines up to 2.2 wrote them down only for key poses."""
    import motion_rules
    link, keys = status["rlink"], status["result"].get("keys")
    if type(link.get("rules")) is int:
        return link["rules"]
    try:
        return motion_rules.of(keys) if link["operation"] == "motion_keyframe" and isinstance(keys, dict) and ("rules" in keys or "interaction" in keys) else None
    except ValueError:
        return None


def build(status):
    """The list for one saved answer: what is worst first. more is what is known to be left out, complete whether there can be anything else."""
    left = []
    found, said = [], set()
    for one in everything(status, left):
        # The report of a key pose take says some things twice: as a finding, and as a sentence among its warnings.
        plain = one["text"].replace("'", "")
        if one["code"] != "warning" or plain not in said:
            found.append(one)
            said.add(plain)
    found.sort(key=lambda one: ORDER.index(one["status"]))
    kept, size = [], 0
    for one in found[:ROWS]:
        size += len(json.dumps(one, ensure_ascii=False).encode("utf8", "replace"))+2
        if size > BYTES:
            break
        kept.append(one)
    more = len(found)-len(kept)+sum(count or 0 for count in left)
    return dict(schema=SCHEMA, rules=rules(status), rows=kept, more=more, complete=not more and None not in left)


def asked(meta):
    """Did the host ask for the list, in a version that this engine has?"""
    host = meta.get("ruyi.hyperlink/host") if isinstance(meta, dict) else None
    versions = host.get("findings") if isinstance(host, dict) else None
    return isinstance(versions, list) and any(type(number) is int and number in VERSIONS for number in versions)


def beside(answer):
    """The same answer with the list in its receipt. What is no finished job comes back as it is, and so does a report that this cannot read: the
    list is a service, and the job is as good without it."""
    if not isinstance(answer, dict) or answer.get("state") not in ("done", "partial") or not isinstance(answer.get("rlink"), dict) or not isinstance(answer.get("result"), dict):
        return answer
    try:
        return dict(answer, rlink=dict(answer["rlink"], findings=build(answer)))
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return answer
