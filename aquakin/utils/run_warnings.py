"""The warnings a piece of work raises, collected while they are shown as before."""

from __future__ import annotations

import contextlib
import contextvars
import sys
import warnings
from collections.abc import Iterator

#: Classes Python hides from a script by default: they speak to whoever
#: maintains the code that raised them, not to whoever runs a plant.
HIDDEN = (DeprecationWarning, PendingDeprecationWarning, ImportWarning, ResourceWarning)

#: How many different messages of one class are kept. A warning that quotes the
#: numbers it found has a new message in every run of a sweep.
KEPT_PER_CLASS = 10

#: The key and the name :func:`raised_in` gives the entries of its block.
_WITHIN: contextvars.ContextVar[tuple[str, str] | None] = contextvars.ContextVar(
    "raised_in", default=None
)


class _Collected:
    """The distinct warnings of a block, the first :data:`KEPT_PER_CLASS` of each
    class whole and the rest counted."""

    def __init__(self):
        self.entries: list[dict] = []
        # Per class, each message seen and the entry that stands for it.
        self._seen: dict[str, dict[str, dict]] = {}
        self._rest: dict[str, dict] = {}

    def add(self, name: str, message: str) -> None:
        seen = self._seen.setdefault(name, {})
        if message not in seen:
            seen[message] = self._entry(name, message, len(seen))
        within = _WITHIN.get()
        if within is not None:
            key, where = within
            names = seen[message].setdefault(key, [])
            if where not in names:
                names.append(where)

    def _entry(self, name: str, message: str, before: int) -> dict:
        if before < KEPT_PER_CLASS:
            self.entries.append({"class": name, "message": message})
            return self.entries[-1]
        if name not in self._rest:
            self._rest[name] = {"class": name, "left_out": 0}
            self.entries.append(self._rest[name])
        self._rest[name]["left_out"] += 1
        return self._rest[name]


def _action(filters, message: Warning, module: str, lineno: int) -> str:
    """What ``filters`` say to do with a warning (as :func:`warnings.warn`)."""
    text = str(message)
    for action, msg, category, mod, line in filters:
        if (
            (msg is None or msg.match(text))
            and isinstance(message, category)
            and (mod is None or mod.match(module))
            and (line == 0 or line == lineno)
        ):
            return action
    return "default"


def _module_of(filename: str) -> str:
    """The name of the module a warning points at, which a filter may name."""
    frame = sys._getframe(1)
    while frame is not None:
        if frame.f_code.co_filename == filename:
            return frame.f_globals.get("__name__") or "<unknown>"
        frame = frame.f_back
    return filename.removesuffix(".py")  # as warnings names a file it is only told of


@contextlib.contextmanager
def collect_warnings() -> Iterator[list[dict]]:
    """Collect what a block warns about, each distinct warning once.

    The caller's own filters still decide what is shown and what is raised as an
    error, but not what is collected: a warning the caller ignores, or has
    already been shown once, is collected too. What the block itself silences
    (a ``catch_warnings`` of its own) is not. Python keeps its warning filters
    per process, so blocks in two threads of one process must not overlap.

    Yields
    ------
    list of dict
        Filled while the block runs, in the order raised: ``"class"`` (the
        warning's class name) and ``"message"``. After :data:`KEPT_PER_CLASS`
        different messages of a class, one more entry of it counts the further
        ones: ``"class"`` and ``"left_out"``. An entry raised within
        :func:`raised_in` also names where.

    Examples
    --------
    >>> with collect_warnings() as raised:
    ...     plant.solve(t_span=(0.0, 10.0))
    """
    collected = _Collected()
    shown: set[tuple] = set()

    with warnings.catch_warnings():
        filters = list(warnings.filters)
        show = warnings.showwarning

        def record(message, category, filename, lineno, file=None, line=None):
            if not issubclass(category, HIDDEN):
                collected.add(category.__name__, str(message))
            module = _module_of(filename)
            action = _action(filters, message, module, lineno)
            if action == "error":
                raise message
            if action == "ignore":
                return
            text = (str(message), category)
            key = {"once": text, "module": (*text, module)}.get(action, (*text, module, lineno))
            if action not in ("always", "all") and key in shown:
                return
            shown.add(key)
            show(message, category, filename, lineno, file, line)

        warnings.simplefilter("always")
        warnings.showwarning = record
        try:
            yield collected.entries
        finally:
            warnings.showwarning = show


@contextlib.contextmanager
def raised_in(key: str, name: str) -> Iterator[None]:
    """Name the part of a run the warnings of this block come from.

    Parameters
    ----------
    key : str
        The key of :func:`collect_warnings`' entries that lists the names.
    name : str
        This part's name, added once to each warning raised in the block.
    """
    token = _WITHIN.set((key, name))
    try:
        yield
    finally:
        _WITHIN.reset(token)


def warning_text(entry: dict) -> str:
    """One collected warning as a line of text.

    Parameters
    ----------
    entry : dict
        An entry of :func:`collect_warnings`.

    Returns
    -------
    str
        The class and its message, or how many more of the class there were,
        and the scenarios that raised it when the entry names them.
    """
    what = (
        f"{entry['left_out']} more with other messages, not kept"
        if "left_out" in entry
        else entry["message"]
    )
    where = f" (scenarios: {', '.join(entry['scenarios'])})" if "scenarios" in entry else ""
    return f"{entry['class']}: {what}{where}"
