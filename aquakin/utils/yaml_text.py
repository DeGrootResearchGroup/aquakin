"""YAML text for the files aquakin writes for people to read.

A file a user opens (a flowsheet spec, a study, a model, a results summary)
should read as written by hand: keys in the order given, no ``&id001`` anchor
and ``*id001`` alias where two entries happen to hold the same Python object,
and units such as ``m³`` written as themselves.
"""

from __future__ import annotations

from typing import Any

import yaml


class _PlainDumper(yaml.SafeDumper):
    """A safe dumper that writes a value shared by two entries out twice."""

    def ignore_aliases(self, data: Any) -> bool:
        return True


def dump_yaml(data: Any) -> str:
    """``data`` as YAML text: keys in their given order, repeated values
    written in full rather than as anchors and aliases, non-ASCII characters
    as themselves.

    Parameters
    ----------
    data : Any
        Plain data (mappings, sequences, strings, numbers, booleans, ``None``).

    Returns
    -------
    str
        The YAML document.

    Examples
    --------
    >>> ports = ["in"]
    >>> print(dump_yaml({"a": ports, "b": ports}), end="")
    a:
    - in
    b:
    - in
    """
    return yaml.dump(data, Dumper=_PlainDumper, sort_keys=False, allow_unicode=True)
