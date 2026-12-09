"""The opt-in script tool: run a Python script the assistant wrote, in a project.

Most of aquakin's API has no tool of its own (a reactor fit, a sensitivity
analysis, a plot). ``run_python`` lets an assistant reach it by writing a
script, as Claude Code does with its own shell. It runs any code, so it is
offered only when the server is started with ``aquakin mcp --allow-python``,
and its annotations mark it as able to change files, so the user's app asks
before each run.

The script runs in a process of its own, in the project folder, with the
Python that runs the server (so ``import aquakin`` works) and matplotlib set
to write files rather than open windows.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

#: Seconds a script may run when the call does not say, and at most.
DEFAULT_TIMEOUT, MAX_TIMEOUT = 300.0, 3600.0
#: Characters of standard output and of standard error returned (the end of each).
OUTPUT_LIMIT = 20_000
#: Files the run wrote that are listed (``files_written`` counts them all).
FILES_LIMIT = 200


def _tail(path: Path) -> tuple[str, bool]:
    """The last :data:`OUTPUT_LIMIT` characters of an output file, and whether
    it was cut. Only its end is read, so a script that printed gigabytes costs
    the server no more memory than one that printed a page; bytes that are not
    UTF-8 are replaced, never an error."""
    size = path.stat().st_size
    with open(path, "rb") as handle:
        handle.seek(max(size - 4 * OUTPUT_LIMIT, 0))  # a character is at most 4 bytes
        text = handle.read().decode("utf-8", errors="replace")
    if len(text) <= OUTPUT_LIMIT and size <= 4 * OUTPUT_LIMIT:
        return text, False
    return text[-OUTPUT_LIMIT:], True


def _written_since(project: Path, start_ns: int) -> list[str]:
    """Files under ``project`` written or created at or after ``start_ns``,
    relative, sorted (a copy keeps its source's modification time, so the
    change time counts too).

    Folders whose name starts with a dot (``.git``) are left out.
    """
    out = []
    for root, dirs, names in os.walk(project):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for name in names:
            path = Path(root) / name
            try:
                stat = path.stat()
            except OSError:  # removed while the folder was read
                continue
            if max(stat.st_mtime_ns, stat.st_ctime_ns) >= start_ns:
                out.append(path.relative_to(project).as_posix())
    return sorted(out)


def _kept(folder: Path, save_as: str | None, code: str) -> Path | None:
    """The file ``code`` is kept in (resolved, inside the resolved ``folder``),
    written; ``None`` when it is not kept."""
    if save_as is None:
        return None
    saved = (folder / save_as).resolve()
    if not saved.is_relative_to(folder):
        raise ValueError(f"save_as must be a path inside the project, not {save_as!r}")
    if saved.exists():
        raise FileExistsError(f"{saved} already exists; choose another save_as")
    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.write_text(code, encoding="utf-8")
    return saved


def _stop(process: subprocess.Popen) -> None:
    """Stop a script and every process it started (its process group)."""
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


def _run(
    script: Path, folder: Path, scratch: Path, timeout: float
) -> tuple[int | None, Path, Path]:
    """Run ``script`` in ``folder``; its exit code (``None`` when stopped at
    the timeout) and the files holding its standard output and error.

    The project folder is first on the script's import path, wherever the
    script is kept, and the script's own folder is not on it (``-P``), so a
    kept script named like a library does not hide it.
    """
    out, err = scratch / "stdout", scratch / "stderr"
    path = os.pathsep.join(filter(None, [str(folder), os.environ.get("PYTHONPATH")]))
    env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8", "PYTHONPATH": path}
    with open(out, "wb") as stdout, open(err, "wb") as stderr:
        process = subprocess.Popen(
            [sys.executable, "-P", str(script)],
            cwd=folder,
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            env=env,
            # Its own process group, so a timeout stops what it started too.
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0,
            start_new_session=sys.platform != "win32",
        )
        try:
            return process.wait(timeout=timeout), out, err
        except subprocess.TimeoutExpired:
            _stop(process)
            return None, out, err


def run_python(
    project: str, code: str, timeout: float = DEFAULT_TIMEOUT, save_as: str | None = None
) -> dict:
    """Run a Python script in a project folder and return its output and the
    files it wrote. Use it for what no other tool does (a reactor fit, a
    sensitivity analysis, a plot saved to a file); look the functions up with
    describe_api first. Prefer a study for an analysis a study kind covers:
    it is saved, and the editor shows it.

    Parameters
    ----------
    project : str
        The folder the script runs in (its working directory).
    code : str
        The script. It runs with the Python that runs aquakin, so ``import
        aquakin`` works, and can import the project's own modules;
        matplotlib writes figures to files (``savefig``).
    timeout : float, optional
        Seconds before the script is stopped (default 300, at most 3600).
    save_as : str, optional
        Also keep the script in the project, at this path relative to it
        (for example ``"scripts/fit_ozone.py"``), so the user can run it again.
        An existing file is not written over.

    Returns
    -------
    dict
        ``exit_code`` (``None`` when stopped at the timeout), ``timed_out``,
        ``seconds``, ``stdout`` and ``stderr`` (their last 20,000 characters,
        with ``truncated`` saying whether either was cut), ``files``: the
        project's files the run wrote (the first 200, sorted, with
        ``files_written`` counting them when there are more), and
        ``saved_as`` when kept.
    """
    folder = Path(project).resolve()
    if not folder.is_dir():
        raise FileNotFoundError(f"{project} is not a folder")
    if not 0 < timeout <= MAX_TIMEOUT:
        raise ValueError(f"timeout must be more than 0 and at most {MAX_TIMEOUT:g} seconds")
    saved = _kept(folder, save_as, code)
    with tempfile.TemporaryDirectory(prefix="aquakin-script-") as scratch:
        script = saved if saved is not None else Path(scratch) / "script.py"
        if saved is None:
            script.write_text(code, encoding="utf-8")
        start_ns, start = time.time_ns(), time.monotonic()
        exit_code, stdout, stderr = _run(script, folder, Path(scratch), timeout)
        seconds = round(time.monotonic() - start, 3)
        out, cut_out = _tail(stdout)
        err, cut_err = _tail(stderr)
    kept = None if saved is None else saved.relative_to(folder).as_posix()
    files = [f for f in _written_since(folder, start_ns) if f != kept]
    result = {
        "exit_code": exit_code,
        "timed_out": exit_code is None,
        "seconds": seconds,
        "stdout": out,
        "stderr": err,
        "truncated": cut_out or cut_err,
        "files": files[:FILES_LIMIT],
    }
    if len(files) > FILES_LIMIT:
        result["files_written"] = len(files)
    if kept is not None:
        result["saved_as"] = kept
    return result
