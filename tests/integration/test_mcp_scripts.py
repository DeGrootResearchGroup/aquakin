"""The opt-in script tool, ``run_python`` (``aquakin mcp --allow-python``): what
a script sees, what comes back, and the server offering it only when asked."""

from __future__ import annotations

import asyncio
import builtins
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("mcp", reason="the mcp extra is not installed")

from mcp import Client

import aquakin
from aquakin.mcp import scripts, server
from aquakin.mcp.scripts import OUTPUT_LIMIT, run_python


def test_a_script_runs_in_the_project_with_aquakin_and_reports_what_it_wrote(tmp_path):
    (tmp_path / ".git").mkdir()
    code = (
        "import os, aquakin\n"
        "print(os.getcwd())\n"
        "print(aquakin.__version__)\n"
        "print(os.environ['MPLBACKEND'])\n"
        "os.makedirs('figures', exist_ok=True)\n"
        "open('figures/out.txt', 'w').write('done')\n"
        "open('.git/ignored', 'w').write('x')\n"
    )
    result = run_python(str(tmp_path), code)
    assert result["exit_code"] == 0 and not result["timed_out"]
    assert result["stdout"].splitlines() == [str(tmp_path), aquakin.__version__, "Agg"]
    assert result["stderr"] == "" and not result["truncated"]
    assert result["files"] == ["figures/out.txt"]  # not .git/
    assert (tmp_path / "figures" / "out.txt").read_text() == "done"
    assert "saved_as" not in result


def test_a_failing_script_reports_its_exit_code_and_traceback(tmp_path):
    result = run_python(str(tmp_path), "1 / 0\n")
    assert result["exit_code"] == 1
    assert result["stderr"].rstrip().endswith("ZeroDivisionError: division by zero")
    assert result["files"] == []


def test_a_script_past_its_timeout_is_stopped_with_what_it_printed(tmp_path):
    code = "import time\nprint('started', flush=True)\ntime.sleep(60)\n"
    result = run_python(str(tmp_path), code, timeout=2)
    assert result["timed_out"] and result["exit_code"] is None
    assert result["stdout"] == "started\n"
    assert result["seconds"] < 60


def test_long_output_keeps_its_end(tmp_path):
    result = run_python(str(tmp_path), f"print('a' * {OUTPUT_LIMIT + 10}, end='')\nprint('END')\n")
    assert result["truncated"]
    assert len(result["stdout"]) == OUTPUT_LIMIT and result["stdout"].endswith("aEND\n")


def test_a_kept_script_is_saved_in_the_project_and_never_written_over(tmp_path):
    code = "open('result.txt', 'w').write('1')\n"
    result = run_python(str(tmp_path), code, save_as="scripts/fit.py")
    assert result["saved_as"] == "scripts/fit.py"
    assert (tmp_path / "scripts" / "fit.py").read_text() == code
    assert result["files"] == ["result.txt"]  # the script itself is not "written by the run"
    with pytest.raises(FileExistsError, match=r"fit\.py already exists; choose another save_as"):
        run_python(str(tmp_path), "print(2)\n", save_as="scripts/fit.py")
    assert (tmp_path / "scripts" / "fit.py").read_text() == code
    with pytest.raises(ValueError, match=r"save_as must be a path inside the project, not '\.\./x\.py'"):
        run_python(str(tmp_path), "print(3)\n", save_as="../x.py")
    assert not (tmp_path.parent / "x.py").exists()


def test_output_that_is_not_utf8_comes_back_with_its_bytes_replaced(tmp_path):
    code = "import sys\nsys.stdout.buffer.write(b'ok \\xff\\xfe end\\n')\nprint('é')\n"
    result = run_python(str(tmp_path), code)
    assert result["exit_code"] == 0
    assert result["stdout"] == "ok \ufffd\ufffd end\né\n"


@pytest.mark.skipif(sys.platform == "win32", reason="reads a process's state through os.kill")
def test_a_timeout_also_stops_the_processes_the_script_started(tmp_path):
    """The script's child outlives nothing: at the timeout its whole process
    group is stopped, not only the script."""
    code = (
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        "open('child.pid', 'w').write(str(child.pid))\n"
        "time.sleep(120)\n"
    )
    result = run_python(str(tmp_path), code, timeout=3)
    assert result["timed_out"]
    pid = int((tmp_path / "child.pid").read_text())
    deadline = time.monotonic() + 10
    while _alive(pid) and time.monotonic() < deadline:
        time.sleep(0.05)  # polling the condition, under a deadline
    assert not _alive(pid)


def _alive(pid: int) -> bool:
    """Whether ``pid`` is a running process (not gone, nor a zombie).

    Reads ``/proc/<pid>/status`` where there is one, since ``kill(pid, 0)``
    also succeeds on a zombie. The read is tried rather than checked for first:
    the process can be reaped at any moment, so the file can vanish before it
    is opened (``FileNotFoundError``) or between the open and the read, which
    Linux reports as ``ProcessLookupError``. Either way it is gone.
    ``kill(pid, 0)`` could still succeed for a moment then (#2164), so it answers
    only on a platform with no ``/proc``.
    """
    try:
        with open(f"/proc/{pid}/status") as fh:
            return "\nState:\tZ" not in fh.read()
    except (FileNotFoundError, ProcessLookupError):
        if Path("/proc/self").exists():
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.skipif(not Path("/proc/self/status").exists(), reason="needs /proc")
@pytest.mark.parametrize("reaped_at", ["open", "read"])
def test_alive_is_false_for_a_process_reaped_while_its_status_is_read(
    monkeypatch, request, reaped_at
):
    """A process reaped while ``_alive`` reads its ``/proc`` entry is gone, not
    an error: before the file is opened, or after the open and before the read."""
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])

    def reap():
        proc.kill()
        proc.wait()

    request.addfinalizer(reap)  # killing a reaped Popen is a no-op
    status = f"/proc/{proc.pid}/status"
    assert Path(status).exists() and _alive(proc.pid)

    def racing_open(path, *args, **kwargs):
        assert path == status
        if reaped_at == "open":
            reap()
        handle = builtins.open(path, *args, **kwargs)  # noqa: SIM115 -- _alive's with-block closes it
        if reaped_at == "read":
            reap()
        return handle

    # Shadow the builtin for this module's ``_alive`` alone.
    monkeypatch.setitem(globals(), "open", racing_open)
    assert not _alive(proc.pid)
    assert proc.returncode is not None  # the race really happened inside the read


@pytest.mark.skipif(not Path("/proc/self/status").exists(), reason="needs /proc")
def test_alive_is_false_for_a_reaped_process_that_kill_still_finds(monkeypatch):
    """The status is gone a moment before ``kill(pid, 0)`` fails (#2164)."""
    proc = subprocess.Popen([sys.executable, "-c", ""])
    proc.wait()
    monkeypatch.setattr(os, "kill", lambda pid, signal: None)
    assert not _alive(proc.pid)


def test_the_project_is_importable_wherever_the_script_is_kept(tmp_path):
    """The project's own modules import with the script kept or not, and a kept
    script named like a library does not hide it."""
    (tmp_path / "helper.py").write_text("VALUE = 42\n")
    code = "import helper, aquakin\nprint(helper.VALUE, aquakin.__version__)\n"
    expected = f"42 {aquakin.__version__}\n"
    assert run_python(str(tmp_path), code)["stdout"] == expected
    assert run_python(str(tmp_path), code, save_as="scripts/aquakin.py")["stdout"] == expected


def test_a_kept_script_is_found_through_a_link_or_an_absolute_path(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real, target_is_directory=True)
    result = run_python(str(tmp_path / "link"), "print(1)\n", save_as=str(real / "a.py"))
    assert result["saved_as"] == "a.py" and result["stdout"] == "1\n"
    result = run_python(str(real), "print(2)\n", save_as="b/../c.py")
    assert result["saved_as"] == "c.py" and (real / "c.py").is_file()
    assert not (real / "b").exists()


def test_files_written_are_listed_up_to_a_limit_copies_included(tmp_path):
    (tmp_path / "source.txt").write_text("x")
    code = (
        "import shutil\n"
        "shutil.copy2('source.txt', 'copy.txt')\n"
        f"for i in range({scripts.FILES_LIMIT + 4}):\n"
        "    open(f'out/{i:04d}.txt', 'w').write('x')\n"
    )
    (tmp_path / "out").mkdir()
    result = run_python(str(tmp_path), code)
    assert result["exit_code"] == 0, result["stderr"]
    assert "copy.txt" in result["files"]
    assert len(result["files"]) == scripts.FILES_LIMIT
    assert result["files_written"] == scripts.FILES_LIMIT + 5  # 204 outputs and the copy


@pytest.mark.parametrize("timeout", [0, -1, scripts.MAX_TIMEOUT + 1])
def test_a_timeout_outside_its_range_is_refused(tmp_path, timeout):
    with pytest.raises(ValueError, match="timeout must be more than 0 and at most 3600 seconds"):
        run_python(str(tmp_path), "print(1)\n", timeout=timeout)


def test_a_project_that_is_not_a_folder_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="is not a folder"):
        run_python(str(tmp_path / "nowhere"), "print(1)\n")


def test_a_file_removed_while_the_folder_is_read_is_left_out(tmp_path, monkeypatch):
    (tmp_path / "gone.txt").write_text("x")
    (tmp_path / "kept.txt").write_text("y")
    real = scripts.Path.stat

    def stat(path, *args, **kwargs):
        if path.name == "gone.txt":
            raise FileNotFoundError(path)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(scripts.Path, "stat", stat)
    assert scripts._written_since(tmp_path, 0) == ["kept.txt"]


def test_the_server_offers_the_tool_only_when_allowed(tmp_path):
    async def tools(allow):
        async with Client(server.build_server(allow_python=allow)) as client:
            listed = {t.name: t for t in (await client.list_tools()).tools}
            result = None
            if allow:
                result = await client.call_tool(
                    "run_python", {"project": str(tmp_path), "code": "print(6 * 7)"}
                )
            return listed, result

    listed, _ = asyncio.run(tools(False))
    assert "run_python" not in listed
    assert "run_python" not in server.build_server().instructions
    listed, result = asyncio.run(tools(True))
    hints = listed["run_python"].annotations
    assert (hints.read_only_hint, hints.destructive_hint) == (False, True)
    assert "run_python runs a Python script" in server.build_server(allow_python=True).instructions
    assert not result.is_error
    # The text is the SDK's JSON of the result, whose spacing changes between
    # releases: compare what it says, not how it is written.
    assert json.loads(result.content[0].text)["stdout"] == "42\n"


def test_the_command_line_flag_turns_the_tool_on(monkeypatch):
    from aquakin.__main__ import main

    seen = []
    monkeypatch.setattr(server, "main", lambda *, allow_python: seen.append(allow_python))
    assert main(["mcp"]) == 0 and main(["mcp", "--allow-python"]) == 0
    assert seen == [False, True]
