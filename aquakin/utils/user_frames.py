"""Which frames a warning skips so that it names the user's own call."""

from pathlib import Path

#: The ``skip_file_prefixes`` of a warning about the user's setup, so that it
#: names the user's call, the first frame outside the package: the installed
#: ``aquakin`` directory, and the ``__init__`` a dataclass unit is given (it
#: calls the unit's ``__post_init__``), whose file name is ``<string>``. That
#: one is matched by ``<string`` because CPython 3.13 never matches a prefix
#: as long as the whole file name.
USER_CALL_SKIP = (str(Path(__file__).resolve().parents[1]), "<string")
