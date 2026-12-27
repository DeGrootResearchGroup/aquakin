"""YAML text for the files aquakin reads and writes for people.

Every YAML file aquakin reads (a model, a flowsheet spec, a study, a results
summary) is read with YAML 1.2 core-schema scalars (:func:`load_yaml`). PyYAML
on its own follows YAML 1.1, where ``NO``, ``ON``, ``yes``, ``off``, ``y`` and
``n`` are booleans: a species named ``NO`` (nitric oxide) or a port named
``on`` would load as ``False`` / ``True`` unless quoted. Under YAML 1.2 only
``true`` / ``false`` are booleans, so such names need no quotes.

A file a user opens should also read as written by hand (:func:`dump_yaml`):
keys in the order given, no ``&id001`` anchor and ``*id001`` alias where two
entries happen to hold the same Python object, and units such as ``m³`` written
as themselves.
"""

from __future__ import annotations

import re
from collections.abc import Hashable
from pathlib import Path
from typing import Any

import yaml


class Yaml12Loader(yaml.SafeLoader):
    """PyYAML's safe loader with YAML 1.2 core-schema scalars.

    PyYAML follows YAML 1.1, where ``yes``/``no``/``on``/``off``/``y``/``n`` are
    booleans, ``1e-5`` (no dot) is a string, ``010`` is octal, ``1:30`` is a
    base-60 integer and ``2026-01-01`` a date; in a model or spec those would
    silently turn a species named ``NO`` into ``False`` or a concentration into
    text. Here booleans are ``true``/``false`` only, integers are decimal (or
    ``0o``/``0x``), floats include ``1e-5``, and dates stay text.

    A mapping that repeats a key is refused: the safe loader would keep the
    last of two equal keys without a word, so a unit setting given twice, a
    unit id pasted twice or a stoichiometry naming a species twice would read
    as whichever came last.
    """

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        if isinstance(node, yaml.MappingNode):
            seen: dict = {}
            for key_node, _ in node.value:
                if key_node.tag == "tag:yaml.org,2002:merge":
                    continue  # ``<<:`` merges are overridden by explicit keys by design
                key = self.construct_object(key_node, deep=True)
                if not isinstance(key, Hashable):
                    continue  # the safe loader refuses an unhashable key itself
                if key in seen:
                    raise yaml.constructor.ConstructorError(
                        "while constructing a mapping",
                        node.start_mark,
                        f"found duplicate key {key!r} (first given on line {seen[key].line + 1})",
                        key_node.start_mark,
                    )
                seen[key] = key_node.start_mark
        return super().construct_mapping(node, deep=deep)


_SCALAR_TAGS = (
    "tag:yaml.org,2002:bool",
    "tag:yaml.org,2002:int",
    "tag:yaml.org,2002:float",
    "tag:yaml.org,2002:timestamp",
)
Yaml12Loader.yaml_implicit_resolvers = {
    first: [(tag, regexp) for tag, regexp in resolvers if tag not in _SCALAR_TAGS]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
Yaml12Loader.add_implicit_resolver(
    "tag:yaml.org,2002:bool", re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF")
)
Yaml12Loader.add_implicit_resolver(
    "tag:yaml.org,2002:int",
    re.compile(r"^(?:[-+]?[0-9]+|0o[0-7]+|0x[0-9a-fA-F]+)$"),
    list("-+0123456789"),
)
Yaml12Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(
        r"^(?:[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?"
        r"|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$"
    ),
    list("-+0123456789."),
)


def _yaml12_bool(loader: yaml.SafeLoader, node: yaml.ScalarNode) -> bool:
    return loader.construct_scalar(node).lower() == "true"


def _yaml12_int(loader: yaml.SafeLoader, node: yaml.ScalarNode) -> int:
    text = loader.construct_scalar(node)
    if text.startswith(("0o", "0x")):
        return int(text, 0)
    return int(text, 10)  # a leading zero is still decimal, as in YAML 1.2


Yaml12Loader.add_constructor("tag:yaml.org,2002:bool", _yaml12_bool)
Yaml12Loader.add_constructor("tag:yaml.org,2002:int", _yaml12_int)


def load_yaml(text: str) -> Any:
    """Parse YAML text with the safe loader and YAML 1.2 core-schema scalars.

    Parameters
    ----------
    text : str
        The YAML text.

    Returns
    -------
    Any
        The parsed document as plain data (``None`` for an empty document).

    Raises
    ------
    yaml.YAMLError
        If the text is not valid YAML, or a mapping in it repeats a key (the
        message names the key and both lines).

    Examples
    --------
    >>> load_yaml("{species: [NO, ON, N2O], enabled: true}")
    {'species': ['NO', 'ON', 'N2O'], 'enabled': True}
    >>> load_yaml("bounds: [1e-6, 1.0e4]")
    {'bounds': [1e-06, 10000.0]}
    """
    return yaml.load(text, Loader=Yaml12Loader)  # a SafeLoader subclass


class NotUTF8Error(yaml.YAMLError, ValueError):
    """A YAML file that is not saved as UTF-8. The message names the file."""


def read_yaml_text(path) -> str:
    """The text of a YAML file a person may have written or edited.

    aquakin 0.6.0 wrote a file in the system's own encoding, so one with an
    accented letter that it wrote on Windows is not UTF-8.

    Parameters
    ----------
    path : str or pathlib.Path

    Returns
    -------
    str

    Raises
    ------
    NotUTF8Error
        If the file is not UTF-8: the message names the file and the line, and
        says what to do.
    """
    content = Path(path).read_bytes()
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        line = content.count(b"\n", 0, exc.start) + 1
        raise NotUTF8Error(
            f"{path} is not saved as UTF-8: line {line} holds a character in another "
            f"encoding. Open the file in a text editor, check that line, and save it as UTF-8"
        ) from None
    return text.replace("\r\n", "\n").replace("\r", "\n")


_STR_TAG = "tag:yaml.org,2002:str"


class _PlainDumper(yaml.SafeDumper):
    """A safe dumper that writes a value shared by two entries out twice, and
    quotes a string that either a YAML 1.1 or a YAML 1.2 reader would take for
    something else (``'NO'`` for 1.1 readers, ``'1e-5'`` for 1.2 ones)."""

    def ignore_aliases(self, data: Any) -> bool:
        return True

    def resolve(self, kind: Any, value: Any, implicit: Any) -> str:
        tag = super().resolve(kind, value, implicit)
        if kind is yaml.ScalarNode and implicit[0] and tag == _STR_TAG:
            resolvers = Yaml12Loader.yaml_implicit_resolvers
            candidates = resolvers.get(value[:1] if value else "", []) + resolvers.get(None, [])
            for candidate, regexp in candidates:
                if regexp.match(value):
                    return candidate
        return tag


def dump_yaml(data: Any) -> str:
    """``data`` as YAML text: keys in their given order, repeated values
    written in full rather than as anchors and aliases, non-ASCII characters
    as themselves, and a string quoted wherever a YAML 1.1 or 1.2 reader would
    take it for a number or boolean, so :func:`load_yaml` and PyYAML's own
    ``safe_load`` both read it back as text.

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
