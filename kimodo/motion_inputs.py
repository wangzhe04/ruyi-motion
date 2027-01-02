"""Read MCP container fields and studio job references before validation."""
from difflib import SequenceMatcher
from functools import cached_property
import json
import re


def from_text(value, schema, fields, path="", *extra):
    """Follow container shapes only. Free text, including JSON in a prompt, stays literal."""
    forms = []
    for row in (schema, *extra):
        if isinstance(row, dict):
            forms.extend([row] if "type" in row else row.get("anyOf", [row]))

    def takes(row, kind):
        types = row.get("type", ())
        return kind == types if isinstance(types, str) else kind in types

    if isinstance(value, str):
        kind = {"[": "array", "{": "object"}.get(value.lstrip()[:1])
        if kind and any(takes(form, kind) for form in forms):
            try:
                value = json.loads(value)
            except ValueError:
                return value
            fields.append(path or "arguments")
    if isinstance(value, list):
        items = [r["items"] for r in forms if "items" in r]
        if items:
            return [from_text(item, items[0], fields, f"{path}[{i}]", *items[1:])
                    for i, item in enumerate(value)]
    if isinstance(value, dict):
        props = {}
        more = None
        for form in forms:
            for key, rule in form.get("properties", {}).items():
                if key in value:
                    props.setdefault(key, []).append(rule)
            if isinstance(form.get("additionalProperties"), dict):
                more = form["additionalProperties"]
        read = {}
        for k, v in value.items():
            rules = props.get(k, [more] if more else [])
            read[k] = from_text(v, rules[0], fields, f"{path}.{k}" if path else k, *rules[1:]) if rules else v
        return read
    return value


def receipt(result, fields):
    if fields:
        return dict(result, readAs=[*result.get("readAs", ()), f"Read {', '.join(fields)} from text as JSON."])
    return result


FILES = {"source", "previous", "cameraPath", "constraintFile", "restSource", "buffers",
         "others", "motions", "reference", "partner", "approved", "next"}
FULL = re.compile("[a-f0-9]{32}")


class Jobs:
    """One directory snapshot per call. Suggestions never select a job."""
    def __init__(self, folder):
        self.folder = folder

    @cached_property
    def ids(self):
        if not self.folder.is_dir():
            return set()
        return {p.name for p in self.folder.iterdir() if FULL.fullmatch(p.name) and p.is_dir()}

    def short(self, ident):
        for n in range(6, 32):
            if not any(other != ident and other.startswith(ident[:n]) for other in self.ids):
                return ident[:n]
        return ident

    def resolve(self, value):
        value = value.lower()
        if FULL.fullmatch(value) and (self.folder/value).exists():
            return value                                        # Without a look at all the other jobs.
        matches = sorted(i for i in self.ids if i.startswith(value))
        if len(matches) == 1 and len(value) >= 6:
            return matches[0]
        if len(value) < 6:
            why = "Give at least 6 hex digits of a job ID."
        elif matches:
            why = "Ambiguous job ID. Give more digits."
        else:
            why = "No job has this ID. Nothing was submitted under it."
        if self.ids:
            if not matches:
                pattern = value[:32]

                def rank(ident):
                    return -SequenceMatcher(None, pattern, ident[:len(pattern)]).ratio(), ident

                matches = sorted(self.ids, key=rank)
            why += " Closest jobs: " + ", ".join(self.short(i) for i in matches[:3])
        raise ValueError(why)

    def expand(self, value, faults, field="", path=""):
        def lookup(token):
            try:
                return self.resolve(token)
            except ValueError as error:
                faults.append(f"{path}: {error}")
                return token

        if isinstance(value, str):
            if field in ("id", "job", "verifyOnlyId", "samePersonAs") and path == field:
                return lookup(value)
            if field in FILES and value.startswith("jobs/"):
                token, slash, rest = value[5:].partition("/")
                if slash and token and token not in (".", "..") and "\\" not in token and ":" not in token:
                    return f"jobs/{lookup(token)}/{rest}"
            if path == "sequence.example" and (match := re.fullmatch(r"fit-([^-]+)-([A-Za-z0-9_-]{43})", value)):
                if not FULL.fullmatch(match[1]):
                    return f"fit-{lookup(match[1])}-{match[2]}"
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                here = f"{path}.{key}" if path else key
                if field == "expectedSources":
                    key = self.expand(key, faults, "source", here)
                    if key in result:
                        faults.append(f"{here}: duplicate source after expanding job IDs.")
                result[key] = self.expand(item, faults, key, here)
            return result
        if isinstance(value, list):
            return [self.expand(item, faults, field, f"{path}[{i}]") for i, item in enumerate(value)]
        return value
