"""The pyright ratchet over ``aquakin`` (``scripts/check_types.py``).

It reads ``pyright --outputjson``; the reports below are written by hand, so
each file's errors are known by inspection. Running pyright itself is the
``typecheck (pyright)`` CI job's part, not this test's.
"""

import json

import pytest

from tests.script_repo import load_script


@pytest.fixture(scope="module")
def ct():
    return load_script("check_types")


def _report(root, *rows):
    """A pyright report with one diagnostic per ``(relative path, severity)``."""
    return {
        "generalDiagnostics": [
            {"file": str(root / path), "severity": severity, "message": "m"} for path, severity in rows
        ]
    }


def test_error_counts_counts_errors_per_file_and_nothing_else(ct, tmp_path):
    report = _report(
        tmp_path,
        ("aquakin/a.py", "error"),
        ("aquakin/a.py", "error"),
        ("aquakin/a.py", "warning"),
        ("aquakin/b/c.py", "error"),
        ("aquakin/d.py", "information"),
    )
    assert ct.error_counts(report, tmp_path) == {"aquakin/a.py": 2, "aquakin/b/c.py": 1}


def test_type_problems(ct):
    problems = ct.type_problems({"a.py": 3, "b.py": 1, "new.py": 1}, {"a.py": 2, "b.py": 2})
    assert problems == [
        "a.py has 3 pyright errors, 1 more than its recorded 2. Run `pyright a.py` and fix "
        "what the change added: narrow a value that can be None, correct the annotation, "
        "or declare the attribute.",
        "b.py now has 1, below its recorded 2: set its entry to 1 in RECORDED in "
        "check_types.py so the debt cannot grow back.",
        "new.py has 1 pyright errors, 1 more than its recorded 0. Run `pyright new.py` and "
        "fix what the change added: narrow a value that can be None, correct the annotation, "
        "or declare the attribute.",
    ]


def test_main_passes_at_the_record_and_fails_over_it(ct, tmp_path, monkeypatch, capsys):
    saved = tmp_path / "report.json"
    rows = [("aquakin/a.py", "error"), ("aquakin/a.py", "error")]
    saved.write_text(json.dumps(_report(ct.ROOT, *rows)))
    monkeypatch.setattr(ct, "RECORDED", {"aquakin/a.py": 2})
    assert ct.main(["--results", str(saved)]) == 0
    assert capsys.readouterr().out == "2 pyright errors in 1 files of aquakin.\n"
    saved.write_text(json.dumps(_report(ct.ROOT, *rows, ("aquakin/a.py", "error"))))
    assert ct.main(["--results", str(saved)]) == 1
    assert "aquakin/a.py has 3 pyright errors, 1 more than its recorded 2" in capsys.readouterr().out


def test_a_pyright_that_produced_no_report_is_an_error(ct, tmp_path, monkeypatch):
    """Pyright exits 1 for errors found, which is the usual case here; any other
    exit means there is no report to read (pyright missing, a bad configuration)."""
    import subprocess

    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(args, 2, stdout="", stderr="config error")

    monkeypatch.setattr(ct.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match=r"pyright failed \(exit 2\):\nconfig error"):
        ct.run_pyright(tmp_path)


def test_the_recorded_files_exist_and_are_in_the_package(ct):
    for path in ct.RECORDED:
        assert path.startswith(f"{ct.PACKAGE}/") and (ct.ROOT / path).is_file(), path
    assert all(n > 0 for n in ct.RECORDED.values())
