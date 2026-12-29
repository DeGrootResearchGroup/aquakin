"""Print a short name for this machine's processor type, for a CI cache key.

JAX's persistent compilation cache keys every program by the processor it was
compiled for (its model and the instructions it has), so a cache filled on one
type of runner holds nothing another type can use. GitHub gives a job a runner
of any of several types.

Usage::

    python scripts/cpu_type.py

Prints ``type=<model name>-<hash>`` for ``$GITHUB_OUTPUT``. The hash covers the
model and the instructions; the name before it is for a reader of the log.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

FIELDS = ("vendor_id", "cpu family", "model", "flags")


def cpu_type(cpuinfo: str) -> str:
    """
    The processor type of the first core listed.

    Parameters
    ----------
    cpuinfo : str
        The text of ``/proc/cpuinfo``.

    Returns
    -------
    str
        Letters, digits and hyphens only.

    Raises
    ------
    KeyError
        If a field that tells processor types apart is missing.
    """
    first = cpuinfo.strip().split("\n\n")[0]
    fields = {}
    for line in first.splitlines():
        name, _, value = line.partition(":")
        fields[name.strip()] = value.strip()
    # The order the kernel lists the flags in is not part of the type.
    fields["flags"] = " ".join(sorted(fields["flags"].split()))
    told_apart = "\n".join(fields[f] for f in FIELDS)
    name = re.sub(r"[^A-Za-z0-9]+", "-", fields.get("model name", "")).strip("-")
    return f"{name}-{hashlib.sha256(told_apart.encode()).hexdigest()[:12]}"


if __name__ == "__main__":
    print(f"type={cpu_type(Path('/proc/cpuinfo').read_text(encoding='utf-8'))}")
