"""The YAML reader and writer every aquakin file goes through."""

import pytest
import yaml

from aquakin.utils.yaml_text import dump_yaml, load_yaml


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("NO", "NO"),
        ("ON", "ON"),
        ("off", "off"),
        ("yes", "yes"),
        ("y", "y"),
        ("N", "N"),
        ("true", True),
        ("False", False),
        ("1e-5", 1e-5),
        ("1.0e4", 1.0e4),
        ("010", 10),
        ("0o17", 15),
        ("0x1F", 31),
        ("1:30", "1:30"),
        ("2026-01-01", "2026-01-01"),
        (".inf", float("inf")),
        ("null", None),
    ],
)
def test_load_yaml_reads_yaml_1_2_scalars(text, value):
    """Only ``true``/``false`` are booleans; ``1e-5`` is a float, a leading
    zero is decimal, and base-60 numbers and dates stay text."""
    loaded = load_yaml(f"key: {text}")["key"]
    assert loaded == value
    assert type(loaded) is type(value)


def test_dump_yaml_quotes_strings_either_yaml_version_reads_otherwise():
    """A string that YAML 1.1 (``NO``, ``010``) or YAML 1.2 (``1e-5``, ``0o7``)
    would take for a number or boolean is quoted, so both ``load_yaml`` and
    PyYAML's own ``safe_load`` read the file back as written; other names stay
    bare."""
    data = {
        "NO": "NO",
        "a": "1e-5",
        "b": "0o7",
        "c": "010",
        "d": "true",
        "e": "NO2",
        "f": 1e-5,
        "g": True,
        "h": "",
    }
    text = dump_yaml(data)
    assert load_yaml(text) == data
    assert yaml.safe_load(text) == data
    assert "a: '1e-5'" in text
    assert "b: '0o7'" in text
    assert "e: NO2" in text


@pytest.mark.parametrize(
    ("text", "key", "lines"),
    [
        ("units:\n  tank:\n    volume: 1234.5\n    volume: 99.0\n", "volume", (3, 4)),
        ("units:\n  tank: {kind: cstr}\n  tank: {kind: mixer}\n", "tank", (2, 3)),
    ],
)
def test_load_yaml_refuses_a_repeated_key(text, key, lines):
    """A repeated key in a spec, study or result file is refused with both lines,
    not read as the last one given (#1340)."""
    with pytest.raises(yaml.YAMLError, match=rf"duplicate key '{key}' \(first given on line {lines[0]}\)") as err:
        load_yaml(text)
    assert f"line {lines[1]}" in str(err.value)


def test_load_yaml_lets_explicit_keys_override_a_merge():
    assert load_yaml("base: &b {x: 1, y: 2}\nd:\n  <<: *b\n  x: 3\n")["d"] == {"x": 3, "y": 2}
