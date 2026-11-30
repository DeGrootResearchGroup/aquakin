"""The editor's own application window (pywebview), shown by a child process.

``aquakin-ui`` serves the page and, by default, starts ``python -m
aquakin_ui.window URL`` to show it in a window of its own rather than a browser
tab. The window runs in its own process because a native window needs the
process's main thread, which the server already has. Closing the window ends
that process; the server sees it end and stops, so closing the window quits
aquakin. When no window can be opened (pywebview missing, or on Linux no GTK or
Qt), the child exits with :data:`NO_WINDOW` and the page opens in the browser
instead.
"""

from __future__ import annotations

import sys
import webbrowser
from collections.abc import Callable
from pathlib import Path

from aquakin_ui.process import Piped, start_piped

__all__ = ["ICON", "NO_WINDOW", "TITLE", "main", "open_window"]

#: The window's title, and the application's name.
TITLE = "aquakin"

#: The application icon (the Dock, the taskbar and the launchers).
ICON = Path(__file__).parent / "icons" / "app" / "aquakin.png"

#: The exit status of a window process that could not open a window.
NO_WINDOW = 3

#: The window's first size in screen points, and the least it can be made.
SIZE = (1440, 900)
MIN_SIZE = (900, 600)


def open_window(url: str, on_closed: Callable[[], None], command: list[str] | None = None) -> Piped:
    """Show ``url`` in the application window, in a child process.

    Parameters
    ----------
    url : str
        The page's address.
    on_closed : callable
        Called with no arguments, on the child's reader thread, once the window
        is gone: the user closed it, it failed (its reason is printed), or
        :meth:`Piped.close` ended it. Not called when no window could be
        opened (:data:`NO_WINDOW`): the page is then opened in the browser.
    command : list of str, optional
        The window process's command line (default ``python -m
        aquakin_ui.window url``); a test passes a stand-in.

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
            webbrowser.open(url)
            return
        if status != 0:
            print(f"The application window stopped ({reason}).")
        on_closed()

    command = command or [sys.executable, "-m", "aquakin_ui.window", url]
    return start_piped(command, "aquakin-window-", wait)


def _reason(piped: Piped) -> str:
    """The last line the window process wrote to its log, or its exit status."""
    lines = piped.log_path.read_text(errors="replace").strip().splitlines()
    return lines[-1] if lines else f"exit status {piped.proc.returncode}"


def main(argv: list[str] | None = None) -> int:
    """Show one page in the application window until the user closes it.

    Parameters
    ----------
    argv : list of str, optional
        ``[url]`` (default ``sys.argv[1:]``).

    Returns
    -------
    int
        0 once the window is closed, :data:`NO_WINDOW` when none could be opened.
    """
    (url,) = sys.argv[1:] if argv is None else argv
    _name_the_application()
    try:
        import webview
    except ImportError:
        print("pywebview is not installed", file=sys.stderr)
        return NO_WINDOW
    webview.create_window(TITLE, url, width=SIZE[0], height=SIZE[1], min_size=MIN_SIZE)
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
