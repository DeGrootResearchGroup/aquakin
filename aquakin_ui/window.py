"""The editor's own application window (pywebview), shown by a child process.

``aquakin-ui`` serves the page and, by default, starts ``python -m
aquakin_ui.window`` to show it in a window of its own rather than a browser
tab, sending it the page's address on its standard input (the address carries
the launch's secret, and a command line is readable by other users). The window runs in its own process because a native window needs the
process's main thread, which the server already has. Closing the window ends
that process; the server sees it end and stops, so closing the window quits
aquakin. When no window can be opened (pywebview missing, or on Linux no GTK or
Qt), the child exits with :data:`NO_WINDOW` and the page opens in the browser
instead.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from aquakin_ui.access import open_in_browser
from aquakin_ui.icons import APP_ICONS
from aquakin_ui.process import Piped, start_piped

__all__ = ["ICON", "NO_WINDOW", "TITLE", "Dialogs", "main", "open_window"]

#: The window's title, and the application's name.
TITLE = "aquakin"

#: The application icon (the Dock, the taskbar and the launchers).
ICON = APP_ICONS / "aquakin.png"

#: The exit status of a window process that could not open a window.
NO_WINDOW = 3

#: The window's first size in screen points, and the least it can be made.
SIZE = (1440, 900)
MIN_SIZE = (900, 600)

#: The kinds of file the Open and Save dialogs offer, flowsheets first.
FILE_TYPES = ("Flowsheet (*.yaml;*.yml)", "All files (*.*)")

#: The name the Save dialog suggests for a flowsheet with no file yet.
NEW_NAME = "flowsheet.yaml"

#: pywebview's renderers whose Save dialog returns an existing file without
#: asking whether to replace it (GTK's); :class:`Dialogs` asks instead, so a
#: path the Save dialog returns has always been confirmed.
ASKS_NOT_TO_REPLACE = ("gtkwebkit2",)


def open_window(url: str, on_closed: Callable[[], None], command: list[str] | None = None) -> Piped:
    """Show ``url`` in the application window, in a child process.

    Parameters
    ----------
    url : str
        The page's address, sent on the window process's standard input.
    on_closed : callable
        Called with no arguments, on the child's reader thread, once the window
        is gone: the user closed it, it failed (its reason is printed), or
        :meth:`Piped.close` ended it. Not called when no window could be
        opened (:data:`NO_WINDOW`): the page is then opened in the browser.
    command : list of str, optional
        The window process's command line (default ``python -m
        aquakin_ui.window``); a test passes a stand-in.

    Returns
    -------
    Piped
        The window process. Discard it with :meth:`Piped.close`, which closes
        the window if it is still open.
    """

    def wait(piped: Piped) -> None:
        piped.stdout.read()  # the child writes nothing; this ends when it does
        status = piped.proc.wait()
        piped.close()
        reason = _reason(piped)
        piped.log_path.unlink(missing_ok=True)
        if status == NO_WINDOW:
            print(f"No application window ({reason}); opening {url} in the browser.")
            open_in_browser(url)
            return
        if status != 0:
            print(f"The application window stopped ({reason}).")
        on_closed()

    command = command or [sys.executable, "-m", "aquakin_ui.window"]
    piped = start_piped(command, "aquakin-window-", wait)
    try:
        piped.stdin.write(url + "\n")
        piped.stdin.flush()
    except (BrokenPipeError, ValueError):
        # the window process ended first (``ValueError``: the reader thread has
        # already discarded it and closed the pipe); ``wait`` reports how
        pass
    return piped


def _reason(piped: Piped) -> str:
    """The last line the window process wrote to its log, or its exit status."""
    lines = piped.log_path.read_text(errors="replace").strip().splitlines()
    return lines[-1] if lines else f"exit status {piped.proc.returncode}"


class Dialogs:
    """What the page may ask of the window: the computer's own file dialogs.

    pywebview hands this object to the page as ``window.pywebview.api``, so the
    page's Open and Save buttons can ask where a flowsheet is, and the New
    project dialog which folder to start a project in, rather than have it
    typed. A page in a browser tab has no such object and keeps the typed path.

    Parameters
    ----------
    windows : sequence, optional
        Where the window is found when a dialog is asked for (default pywebview's
        own list, whose first entry is the editor's window); a test passes a
        stand-in.
    """

    def __init__(self, windows: Sequence | None = None) -> None:
        self._windows = windows

    def choose_file(self, purpose: str, current: str = "") -> str | None:
        """Ask the user for a flowsheet file to open, where to save one, or a
        folder.

        Parameters
        ----------
        purpose : {"open", "save", "folder"}
            Which dialog to show.
        current : str, optional
            The path as the page has it: for a flowsheet, the dialog starts in
            its folder and the Save dialog suggests its name (empty starts where
            the computer's dialog starts by itself and suggests
            :data:`NEW_NAME`); for a folder, the dialog starts in it, or in its
            parent when it does not exist yet.

        Returns
        -------
        str or None
            The chosen path, or ``None`` when the user cancelled. A Save path
            that exists is one the user agreed to replace: the computer's dialog
            asked, or this does where it does not (:data:`ASKS_NOT_TO_REPLACE`).
        """
        import webview

        windows = webview.windows if self._windows is None else self._windows
        chosen = windows[0].create_file_dialog(**dialog_options(purpose, current))
        if not chosen:
            return None
        # an Open dialog returns a sequence of paths; a Save dialog a path, or
        # one in a sequence, depending on the platform's backend
        path = str(chosen) if isinstance(chosen, str) else str(chosen[0])
        if purpose == "save" and webview.renderer in ASKS_NOT_TO_REPLACE and Path(path).exists():
            question = f"{Path(path).name} already exists. Replace it?"
            if not windows[0].create_confirmation_dialog(TITLE, question):
                return None
        return path


def dialog_options(purpose: str, current: str = "") -> dict:
    """The arguments of pywebview's ``create_file_dialog`` for one dialog.

    Parameters
    ----------
    purpose : {"open", "save", "folder"}
        Which dialog.
    current : str, optional
        The path as the page has it, perhaps empty: a flowsheet's for Open and
        Save, a folder's for a folder.

    Returns
    -------
    dict
        ``dialog_type``, ``directory`` and, for a flowsheet, ``file_types``;
        for Save, also ``save_filename``.

    Raises
    ------
    ValueError
        For a ``purpose`` that is none of these.
    """
    import webview

    kinds = {
        "open": webview.FileDialog.OPEN,
        "save": webview.FileDialog.SAVE,
        "folder": webview.FileDialog.FOLDER,
    }
    if purpose not in kinds:
        raise ValueError(f"no {purpose!r} dialog: it is 'open', 'save' or 'folder'")
    path = Path(current.strip()).expanduser() if current.strip() else None
    if purpose == "folder":
        # a folder not made yet starts the dialog in its parent
        start = path if path is not None and path.is_dir() else path.parent if path else None
        return {
            "dialog_type": kinds[purpose],
            "directory": str(start) if start is not None and start.is_dir() else "",
        }
    folder = path.parent if path is not None else None
    options = {
        "dialog_type": kinds[purpose],
        "directory": str(folder) if folder is not None and folder.is_dir() else "",
        "file_types": FILE_TYPES,
    }
    if purpose == "save":
        options["save_filename"] = path.name if path is not None else NEW_NAME
    return options


def main(argv: list[str] | None = None) -> int:
    """Show one page in the application window until the user closes it.

    Parameters
    ----------
    argv : list of str, optional
        ``[url]``; by default the first line of standard input, where
        :func:`open_window` sends it.

    Returns
    -------
    int
        0 once the window is closed, :data:`NO_WINDOW` when none could be opened.
    """
    (url,) = (sys.stdin.readline().strip(),) if argv is None else argv
    _name_the_application()
    try:
        import webview
    except ImportError:
        print("pywebview is not installed", file=sys.stderr)
        return NO_WINDOW
    webview.create_window(
        TITLE, url, width=SIZE[0], height=SIZE[1], min_size=MIN_SIZE, js_api=Dialogs()
    )
    try:
        webview.start(icon=str(ICON))
    except webview.WebViewException as exc:  # no GUI toolkit to draw it with
        print(exc, file=sys.stderr)
        return NO_WINDOW
    return 0


def _name_the_application() -> None:
    """Show :data:`TITLE` as the application's name in the macOS menu bar,
    rather than the Python's own name. It must be set before the application
    starts, which pywebview does when the window is started. Elsewhere the
    window takes its name from its title."""
    if sys.platform != "darwin":
        return
    import Foundation  # pyobjc, which pywebview depends on on macOS

    bundle = Foundation.NSBundle  # pyright: ignore[reportAttributeAccessIssue] -- pyobjc makes its classes at run time
    info = bundle.mainBundle().infoDictionary()
    if info is not None:  # no bundle: a Python that is not a framework build
        info["CFBundleName"] = TITLE


if __name__ == "__main__":
    sys.exit(main())
