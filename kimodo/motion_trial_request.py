"""Resubmit the complete, verified input of a read-only hand trial in the same studio.

The short reference is only a locator. Resolve through the normal checked status,
verify content and rules, and run the standard keyframe validation again. Nothing is
loaded directly by path, and a short reference never becomes the worker input.
"""

import base64
from copy import deepcopy
import hashlib
import json
import re

import motion_rules

PREFIX = "fit-"
ID = r"[0-9a-f]{32}"
REF = re.compile(PREFIX + "(" + ID + r")-([A-Za-z0-9_-]{43})")
OPTIONS = {"priority", "idempotencyKey", "expectedSources"}
FORBIDDEN = OPTIONS | {"wait", "sequence", "graspFit", "surfaceFit", "draft", "base", "continues", "speech", "partners"}
PLACEHOLDER = [dict(frame=0)]


def _proposal(status):
    """Require one real master and a fully specified request with no external dependencies."""
    ident = status.get("id")
    receipt = status.get("rlink") or {}
    keys = (status.get("result") or {}).get("keys") or {}
    trial = keys.get("graspFit") or {}
    if (
        motion_rules.rule() < 61
        or not isinstance(ident, str)
        or not re.fullmatch(ID, ident)
        or status.get("state") != "done"
        or receipt.get("operation") != "motion_keyframe"
        or not re.fullmatch("[0-9a-f]{64}", str(receipt.get("request", "")))
        or keys.get("draft")
        or keys.get("rules") != motion_rules.NOW
        or motion_rules.rule() != motion_rules.NOW
        or receipt.get("rules") != motion_rules.NOW
        or receipt.get("sources")
        or trial.get("tested") is not True
        or trial.get("recommended") is not True
        or not trial.get("edits")
    ):
        return None
    if not any(
        row.get("role") == "master" and row.get("path") == f"jobs/{ident}/motion.npz" for row in receipt.get("artifacts", ())
    ):
        return None
    value = trial.get("candidate")
    if (
        not isinstance(value, dict)
        or not value.get("poses")
        or FORBIDDEN.intersection(value)
        or any(not isinstance(p, dict) or (isinstance(p.get("pose"), dict) and "source" in p["pose"]) for p in value["poses"])
    ):
        return None
    return value


def _example(status, candidate):
    """One literal fits the 80 characters allowed for a sequence example."""
    ident = status["id"]
    body = ["fit.v1", ident, status["rlink"]["request"], motion_rules.NOW, candidate]
    raw = json.dumps(body, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    digest = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).decode("ascii").rstrip("=")
    return PREFIX + ident + "-" + digest


def short(status):
    if candidate := _proposal(status):
        return dict(sequence=dict(example=_example(status, candidate)), poses=deepcopy(PLACEHOLDER))


def planning(candidate, *, brief=False):
    """Executing an authored take may be possible without declaring who carries weight."""
    from motion_plan import needs_support

    poses = candidate["poses"]
    missing = [
        (i, p["frame"])
        for i, (p, manual) in enumerate(zip(poses, needs_support(poses)))
        if manual and "support" not in p and "frame" in p
    ]
    if not missing:
        return {}
    i, frame = missing[0]
    hint = dict(
        count=len(missing),
        field=f"poses[{i}].support",
        frame=frame,
        fix="For motion_plan, set the weight-bearing supports in the full candidate. Use [] only in flight.",
    )
    if not brief:
        hint["frames"] = [frame for _, frame in missing]
    return dict(planNeedsSupport=hint)


def expand(args, lookup):
    example = args.get("sequence", {}).get("example", "")
    if not isinstance(example, str) or not example.startswith(PREFIX):
        return args
    matched = REF.fullmatch(example)
    if not matched:
        raise ValueError("Copy the complete shortRequest from the recommended trial in this studio.")
    if (
        set(args) - OPTIONS != {"sequence", "poses"}
        or set(args["sequence"]) != {"example"}
        or args["poses"] != PLACEHOLDER
        or args.get("expectedSources")
    ):
        raise ValueError("Use shortRequest exactly. To customize, edit the full candidate instead.")
    ident = matched[1]
    status = lookup(ident)
    value = _proposal(status)
    if value is None or status.get("id") != ident or example != _example(status, value):
        raise ValueError(
            "This trial changed, is unavailable, or uses older rules. Read the current job or resubmit the full candidate."
        )
    return dict(deepcopy(value), **{k: args[k] for k in OPTIONS if k in args})
