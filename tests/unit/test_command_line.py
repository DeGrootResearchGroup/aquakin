"""The ``aquakin`` command line's own start-up, apart from what each command does."""

import pytest

import aquakin.__main__ as cli


def test_the_command_line_starts_without_its_docstring(monkeypatch, capsys):
    """``python -OO`` strips docstrings, so the module's ``__doc__`` is ``None``;
    the parser takes its description from it and must still build."""
    monkeypatch.setattr(cli, "__doc__", None)
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    assert exc.value.code == 0
    assert "{serve,catalog,mcp,study}" in capsys.readouterr().out
