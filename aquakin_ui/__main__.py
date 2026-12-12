"""``aquakin-ui``: open the flowsheet editor in a window of its own.

Usage::

    aquakin-ui [flowsheet.yaml] [--port PORT] [--browser | --no-browser]
    aquakin-ui --install-launcher

The page is served on this machine only, to the page this launch opens (its
address carries a secret: ``access.py``), and shown in the editor's own window;
closing the window stops aquakin. ``--browser`` opens it in the browser instead
and ``--no-browser`` only prints its address; stop either with Ctrl-C.
``--install-launcher`` adds aquakin to the computer's applications (the
installers run it).
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import tempfile
import threading


def main(argv=None) -> int:
    """Run the editor."""
    parser = argparse.ArgumentParser(prog="aquakin-ui", description="aquakin flowsheet editor")
    parser.add_argument("flowsheet", nargs="?", help="a flowsheet spec file to open")
    parser.add_argument("--port", type=int, default=0, help="port (default: a free one)")
    shown = parser.add_mutually_exclusive_group()
    shown.add_argument(
        "--browser", action="store_true", help="open in the browser, not a window of its own"
    )
    shown.add_argument("--no-browser", action="store_true", help="print the address only")
    shown.add_argument(
        "--install-launcher",
        action="store_true",
        help="add aquakin to this computer's applications, then exit",
    )
    args = parser.parse_args(argv)
    if args.install_launcher:
        from aquakin_ui.launcher import install_launcher

        print(install_launcher())
        return 0

    _log_without_console()
    try:
        from trame.app import get_server
    except ModuleNotFoundError as exc:
        if (exc.name or "").partition(".")[0] != "trame":
            raise
        print(
            'aquakin-ui needs the "ui" extra: pip install "aquakin[ui]"',
            file=sys.stderr,
        )
        return 1

    from aquakin_ui import access
    from aquakin_ui.app import Editor

    server = get_server(client_type="vue3")
    # get_server creates the server when none exists (create_if_missing defaults
    # to True), so it returns None only when asked not to create one.
    assert server is not None
    secret = access.new_secret()
    access.guard(server, secret)
    editor = Editor(server, path=args.flowsheet)
    windows, stopping = [], threading.Event()

    def ready(**_) -> None:
        url = access.page_url(server.port, secret)
        print(f"aquakin is at {url}", flush=True)
        if args.browser:
            access.open_in_browser(url)
        elif not args.no_browser:
            windows.append(_show(server, stopping, url))

    server.controller.on_server_ready.add(ready)
    try:
        # trame's own address line and browser would leave out the secret
        server.start(
            port=args.port, host="127.0.0.1", open_browser=False, show_connection_info=False
        )
    finally:
        stopping.set()  # closing the window now must not stop the server again
        for window in windows:
            window.close()
        editor.stop_runs()
        editor.worker.stop()
    return 0


def _log_without_console() -> None:
    """Started with no console (``pythonw.exe``, from a Windows shortcut), the
    process has no standard output or error: send them to a log file in the
    temporary folder, so the server's messages and any traceback are kept."""
    if sys.stdout is None or sys.stderr is None:
        fd, name = tempfile.mkstemp(prefix="aquakin-ui-", suffix=".log")
        os.close(fd)
        log = open(name, "w", buffering=1, encoding="utf-8")  # noqa: SIM115 -- held for the process's life
        sys.stdout = sys.stdout or log
        sys.stderr = sys.stderr or log


def _show(server, stopping: threading.Event, url: str):
    """Open ``url``, the served page, in the application window; closing it
    stops ``server``, on the server's loop, unless ``stopping`` says it is
    already."""
    from aquakin_ui.window import open_window

    loop = asyncio.get_running_loop()

    def stop() -> None:
        if not stopping.is_set():
            loop.call_soon_threadsafe(lambda: loop.create_task(server.stop()))

    return open_window(url, stop)


if __name__ == "__main__":
    sys.exit(main())
