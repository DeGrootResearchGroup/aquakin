"""Print a short name for this machine's processor type, for a CI cache key.

JAX's persistent compilation cache keys every program by the processor it was
compiled for (its model and the instructions it has), so a cache filled on one
type of runner holds nothing another type can use. GitHub gives a job a runner
of any of several types.

Usage::

    python scripts/cpu_type.py

Prints ``type=<model name>-<fingerprint>`` for ``$GITHUB_OUTPUT``. The
fingerprint is the number JAX puts in its key, so two machines share a name
exactly when they can share programs; a hash of ``/proc/cpuinfo`` would also
change with the kernel's list of mitigations. The call is private to JAX: an
update of jax that removes it fails this script, and with it the job. The model
name is there for a reader of the log.
"""

from __future__ import annotations

import re
from pathlib import Path

import jax
from jax._src.lib import xla_client


def fingerprint() -> int:
    """The number that stands for this machine in the key of JAX's compilation cache."""
    return xla_client.get_topology_for_devices(jax.devices()).fingerprint()


def cpu_type(cpuinfo: str, number: int) -> str:
    """
    The processor's name, fit for a cache key.

    Parameters
    ----------
    cpuinfo : str
        The text of ``/proc/cpuinfo``.
    number : int
        The machine's :func:`fingerprint`.

    Returns
    -------
    str
        Letters, digits and hyphens only.
    """
    found = re.search(r"^model name\s*:\s*(.+)$", cpuinfo, flags=re.MULTILINE)
    name = re.sub(r"[^A-Za-z0-9]+", "-", found[1] if found else "unnamed").strip("-")
    return f"{name}-{number:016x}"


if __name__ == "__main__":
    print(f"type={cpu_type(Path('/proc/cpuinfo').read_text(encoding='utf-8'), fingerprint())}")
