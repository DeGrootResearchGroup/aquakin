"""``aquakin-ui``: its arguments, its failure messages, and a real start-up.

The argument tests replace the trame server and the editor with recorders, so
nothing is served and no window or browser opens. The start-up test serves the real page
on a port the system picks (``--port 0``) and reads it over HTTP.
"""

import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

import pytest
import trame.app

import aquakin_ui
import aquakin_ui.app
from aquakin_ui.__main__ import main

from .conftest import PROJECTS


class _Recorder:
    """Stands in for the trame server and the editor, recording what ``main`` did."""

    def __init__(self, fail_with=None):
        self.calls = []
        self.ready = []
        self.fail_with = fail_with
        recorder = self

        class Ready:
            def add(self, callback):
                recorder.ready.append(callback)

        class Bind:
            def add(self, callback):
                recorder.calls.append(("on_server_bind", None))

        class Controller:
            on_server_ready = Ready()
            on_server_bind = Bind()

        class Cli:
            def set_defaults(self, **defaults):
                recorder.calls.append(("cli", sorted(defaults)))
                recorder.secret = defaults["authKey"]

        class Server:
            controller = Controller()
            cli = Cli()
            port = 8123

            def start(self, **kwargs):
                recorder.calls.append(("start", kwargs))
                if recorder.fail_with is not None:
                    raise recorder.fail_with

        class Worker:
            def stop(self):
                recorder.calls.append(("worker.stop", None))

        class Editor:
            def __init__(self, server, path=None):
                recorder.calls.append(("Editor", path))
                self.worker = Worker()

            def stop_runs(self):
                recorder.calls.append(("stop_runs", None))

        self.server = Server()
        self.editor = Editor

    def get_server(self, client_type):
        self.calls.append(("get_server", client_type))
        return self.server


@pytest.fixture
def recorder(monkeypatch):
    rec = _Recorder()
    monkeypatch.setattr(trame.app, "get_server", rec.get_server)
    monkeypatch.setattr(aquakin_ui.app, "Editor", rec.editor)
    return rec


#: How ``main`` starts the server: trame opens no browser and prints no
#: address, since neither would carry the launch's secret.
START = {"host": "127.0.0.1", "open_browser": False, "show_connection_info": False}


@pytest.fixture
def shown(monkeypatch):
    """Where the page was shown: ``("window", url)`` or ``("browser", url)``."""
    import aquakin_ui.__main__
    import aquakin_ui.access

    places = []
    monkeypatch.setattr(
        aquakin_ui.__main__, "_show", lambda server, stopping, url: places.append(("window", url))
    )
    monkeypatch.setattr(aquakin_ui.access, "open_in_browser", lambda url: places.append(("browser", url)))
    return places


def test_with_no_arguments_an_empty_editor_is_served_locally_and_shown_in_a_window(
    recorder, shown, capsys
):
    """The server is guarded by a new secret (the default of trame's
    ``--authKey``, and the middleware added once the web application exists);
    once it is ready the page, its address carrying the secret, is shown in the
    editor's own window, and the address is printed."""
    assert main([]) == 0
    assert recorder.calls == [
        ("get_server", "vue3"),
        ("cli", ["authKey"]),
        ("on_server_bind", None),
        ("Editor", None),
        ("start", {"port": 0, **START}),
        ("stop_runs", None),
        ("worker.stop", None),
    ]
    assert len(recorder.secret) == 43
    (ready,) = recorder.ready
    ready()
    url = f"http://127.0.0.1:8123/?secret={recorder.secret}"
    assert shown == [("window", url)]
    assert capsys.readouterr().out == f"aquakin is at {url}\n"


@pytest.mark.parametrize(
    ("option", "place"), [("--no-browser", []), ("--browser", ["browser"])]
)
def test_the_flowsheet_port_and_browser_options_reach_the_editor_and_server(
    recorder, shown, capsys, option, place
):
    """``--browser`` opens the page in the browser, ``--no-browser`` only
    prints its address; neither opens a window."""
    assert main(["plant.yaml", "--port", "8123", option]) == 0
    assert ("Editor", "plant.yaml") in recorder.calls
    assert ("start", {"port": 8123, **START}) in recorder.calls
    (ready,) = recorder.ready
    ready()
    url = f"http://127.0.0.1:8123/?secret={recorder.secret}"
    assert shown == [(where, url) for where in place]
    assert capsys.readouterr().out == f"aquakin is at {url}\n"


def test_each_launch_has_its_own_secret(recorder):
    secrets = set()
    for _ in range(2):
        main(["--no-browser"])
        secrets.add(recorder.secret)
    assert len(secrets) == 2


def test_runs_and_the_worker_are_stopped_when_the_server_stops_with_an_error(recorder):
    """Ctrl-C (or a port already taken) ends the server with an exception: the
    runs are cancelled and the worker stopped before it propagates."""
    recorder.fail_with = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        main(["--no-browser"])
    assert [c for c, _ in recorder.calls[-2:]] == ["stop_runs", "worker.stop"]


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--port", "eighty"], "argument --port: invalid int value: 'eighty'"),
        (["a.yaml", "b.yaml"], "unrecognized arguments: b.yaml"),
        (["--browser", "--no-browser"], "argument --no-browser: not allowed with argument --browser"),
        (["--app"], "unrecognized arguments: --app"),
    ],
)
def test_bad_arguments_are_refused_before_anything_starts(recorder, capsys, argv, message):
    with pytest.raises(SystemExit) as info:
        main(argv)
    assert info.value.code == 2
    err = capsys.readouterr().err
    assert " ".join(err.split()).startswith(  # argparse wraps it to the terminal's width
        "usage: aquakin-ui [-h] [--port PORT] [--browser | --no-browser | --install-launcher]"
        " [flowsheet]"
    )
    assert message in err
    assert recorder.calls == []


def test_help_names_every_option(recorder, capsys):
    with pytest.raises(SystemExit) as info:
        main(["--help"])
    assert info.value.code == 0
    out = capsys.readouterr().out
    for text in (
        "a flowsheet spec file to open",
        "port (default: a free one)",
        "--no-browser",
        "open in the browser, not a window of its own",
        "add aquakin to this computer's applications",
    ):
        assert text in out
    assert recorder.calls == []



def test_install_launcher_adds_the_launcher_says_where_and_serves_nothing(
    recorder, monkeypatch, capsys
):
    import aquakin_ui.launcher

    monkeypatch.setattr(aquakin_ui.launcher, "install_launcher", lambda: "Open it from there.")
    assert main(["--install-launcher"]) == 0
    assert capsys.readouterr().out == "Open it from there.\n"
    assert recorder.calls == []


def test_with_no_console_the_output_goes_to_a_log_file(recorder, monkeypatch):
    """Started from a Windows shortcut (``pythonw.exe``) there is no standard
    output or error; what the server prints is kept in a log file instead."""
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    assert main(["--no-browser"]) == 0
    log = sys.stdout
    assert log is sys.stderr and Path(log.name).name.startswith("aquakin-ui-")
    print("App running at: here")
    log.close()
    assert Path(log.name).read_text() == "App running at: here\n"
    Path(log.name).unlink()

def test_the_editor_starts_and_serves_its_page(tmp_path):
    """``python -m aquakin_ui flowsheet.yaml --no-browser --port 0`` serves the
    page and the canvas bundle on this machine, at the port it prints."""
    env = {**os.environ, "AQUAKIN_UI_CONFIG": str(tmp_path / "ui.json")}
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "aquakin_ui",
            str(PROJECTS / "bsm1" / "flowsheet.yaml"),
            "--no-browser",
            "--port",
            "0",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    try:
        seen = []
        for line in proc.stdout:
            seen.append(line)
            found = re.search(r"http://(localhost|127\.0\.0\.1):(\d+)/", line)
            if found:
                break
        assert found, "".join(seen)
        port = int(found.group(2))
        assert port != 0
        base = f"http://127.0.0.1:{port}"
        page = urllib.request.urlopen(base + "/", timeout=30).read().decode()
        assert 'data-app-name="trame"' in page
        # The canvas is served from the package as built (module.serve).
        serve = Path(aquakin_ui.__file__).parent / "widget" / "serve"
        for name in ("aquakin-flowsheet.umd.js", "aquakin-flowsheet.css"):
            served = urllib.request.urlopen(f"{base}/__aquakin_flowsheet/{name}", timeout=30)
            assert served.read() == (serve / name).read_bytes()
    finally:
        proc.terminate()
        proc.wait(30)


def test_without_the_ui_extra_it_says_what_to_install(monkeypatch, capsys):
    """Without trame (``pip install aquakin`` alone), ``aquakin-ui`` names the
    extra to install instead of dying with a traceback (#1346); another missing
    module is not hidden behind that advice."""
    import builtins

    real_import = builtins.__import__
    missing = {"name": "trame"}

    def importing(name, *args, **kwargs):
        if name == "trame.app":
            raise ModuleNotFoundError(f"No module named {missing['name']!r}", name=missing["name"])
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", importing)
    assert main([]) == 1
    assert capsys.readouterr().err == 'aquakin-ui needs the "ui" extra: pip install "aquakin[ui]"\n'
    missing["name"] = "wslink"
    with pytest.raises(ModuleNotFoundError, match="wslink"):
        main([])
