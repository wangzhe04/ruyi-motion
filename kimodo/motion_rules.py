"""By which rules a take is made and judged. The numbers are in motion_rules.json, which other programs may read too, and nowhere else, but for
the findings that are measured by motion_craft.py and say so in the table.

A report is checked by building it again, so a take of an older engine is checked by the rules of that one."""
from contextlib import contextmanager
from contextvars import ContextVar
import json
from pathlib import Path

FILE = Path(__file__).with_name("motion_rules.json")
TABLE = json.loads(FILE.read_text("utf8"))
# `score` always goes by rule 1, so that it says the same of every take, whoever made it. What the versions are stands in the table.
OLD, NOW = 1, TABLE["version"]
_RULE = ContextVar("motion_rule", default=NOW)


class Row(dict):
    """A row of the table with its fields as attributes."""
    __getattr__ = dict.__getitem__


FINDINGS = {kind: Row({k: Row(v) if isinstance(v, dict) else v for k, v in row.items()}) for kind, row in TABLE["findings"].items()}
JOINTS, SCORE, AUDITION = (Row(row) for row in (TABLE["joints"]["regions"], TABLE["score"], TABLE["audition"]))


def rule():
    return _RULE.get()


def at(name):
    """The value of this name by the rules in force."""
    row = TABLE["values"][name]
    for number, value in sorted(row.get("before", {}).items(), key=lambda item: int(item[0])):
        if _RULE.get() <= int(number):
            return value
    return row["value"]


def film(name):
    """A limit of the report on a copied film. They have a version of their own, `film.version` in the table."""
    return TABLE["film"]["values"][name]["value"]


def generated(name):
    """A number by which a motion out of the model is measured and put right. They have a version of their own, `generated.version` in the table."""
    return TABLE["generated"]["values"][name]["value"]


def versions(operation):
    """The numbers of the rules that a new answer of this operation goes by. Limits for what is said about a film have a number of their own in the
    table."""
    return dict(rules=NOW, **({"film": TABLE["film"]["version"]} if operation == "motion_follow" else {}))


def told():
    """Where the table is and which one it is, for whoever judges by it."""
    import hashlib
    return dict(schema=TABLE["schema"], version=NOW, file=str(FILE), sha256=hashlib.sha256(FILE.read_bytes()).hexdigest())


@contextmanager
def by(number):
    """Work by the rules of this number, in this thread only."""
    token = _RULE.set(number)
    try:
        yield
    finally:
        _RULE.reset(token)


def of(keys):
    """The rules that a saved report was written by."""
    number = keys.get("rules", 2 if "scoreV2" in (keys.get("interaction") or {}) else OLD)
    if type(number) is not int or not OLD <= number <= NOW:
        raise ValueError(f"This report goes by version {number} of the rules, and this engine knows versions {OLD} to {NOW}")
    return number
