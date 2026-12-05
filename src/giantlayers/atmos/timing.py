"""Per-phase wall-clock accounting for the model iterations.

``phase(name)`` is a context manager that charges the time spent inside it to
``name``.  Phases nest, and the accounting is exclusive: time spent in an
inner phase is charged to it and not to the phase around it, so the totals of
one iteration add up to the time that was timed.  The overhead is two
``perf_counter`` calls per phase, which is negligible next to a chemistry
solve or an opacity sum.
"""

import time
from contextlib import contextmanager

_totals = {}
_stack = []   # [name, start, time charged to inner phases]


@contextmanager
def phase(name):
    entry = [name, time.perf_counter(), 0.0]
    _stack.append(entry)
    try:
        yield
    finally:
        _stack.pop()
        elapsed = time.perf_counter() - entry[1]
        _totals[name] = _totals.get(name, 0.0) + elapsed - entry[2]
        if _stack:
            _stack[-1][2] += elapsed


def start_iteration():
    """Clear the totals and any phase left open by an earlier exception, and
    open the catch-all phase ``other`` for the code that no phase covers."""
    _stack.clear()
    _totals.clear()
    _stack.append(["other", time.perf_counter(), 0.0])


def end_iteration():
    """Close ``other`` and return this iteration's totals."""
    if _stack and _stack[0][0] == "other":
        entry = _stack[0]
        _stack.clear()
        elapsed = time.perf_counter() - entry[1]
        _totals["other"] = _totals.get("other", 0.0) + elapsed - entry[2]
    return reset()


def reset():
    """Clear the totals and return the ones gathered since the last reset."""
    out = dict(_totals)
    _totals.clear()
    return out


def format_phases(totals):
    """One line, largest phase first: ``lines 3.21s  chemistry 1.05s ...``."""
    parts = sorted(totals.items(), key=lambda kv: -kv[1])
    return "  ".join(f"{k} {v:.2f}s" for k, v in parts)
