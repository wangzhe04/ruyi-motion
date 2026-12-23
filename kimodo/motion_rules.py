"""By which rules a take is made and judged. A report is checked by building it again, so a take of an older engine is checked by the rules of that one."""
from contextlib import contextmanager
from contextvars import ContextVar

# 1: engines up to 2.1.0. 2: since 2.1.1 a hand on a surface may sink in less than a fist around a bar, the whole wrist has a limit and not only its
# correction, and feet that slide count in scoreV2. `score` always goes by rule 1, so that it says the same of every take, whoever made it.
OLD, NOW = 1, 2
_RULE = ContextVar("motion_rule", default=NOW)


def rule():
    return _RULE.get()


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
    return NOW if "scoreV2" in (keys.get("interaction") or {}) else OLD
