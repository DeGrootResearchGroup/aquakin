"""The editor's own window: the child process that shows it, and what the
editor does when it closes or cannot open.

A stand-in command takes the window's place, so a test decides how it ends (the
user closed it, no window could be opened, the editor stopped first) without a
window on the screen. A pipe or process left open is an error, as in
``test_processes.py``; every test collects at its end so a leak is charged to
the test that made it. ``window.main`` is run against a stand-in ``webview``
module.
"""

import asyncio
import io
import sys
import threading
import types

import pytest

from aquakin_ui import window
from aquakin_ui.__main__ import _show

from .children import collect_at_the_end  # noqa: F401 -- autouse fixture, active by being imported
from .children import discarded as _discarded
from .children import script as _script

pytestmark = pytest.mark.filterwarnings(
    "error::ResourceWarning", "error::pytest.PytestUnraisableExceptionWarning"
)

URL = "http://127.0.0.1:8123/"


@pytest.fixture
def browser(monkeypatch):
    """The addresses opened in the browser, none really opened."""
    opened = []
    monkeypatch.setattr(window, "open_in_browser", opened.append)
    return opened


def test_closing_the_window_calls_on_closed_and_opens_no_browser(browser):
    closed = threading.Event()
    piped = window.open_window(URL, closed.set, _script("raise SystemExit(0)"))
    assert closed.wait(30)
    piped.reader.join(30)
    assert _discarded(piped) and piped.proc.returncode == 0
    assert browser == []


def test_with_no_window_the_page_opens_in_the_browser_and_the_reason_is_shown(browser, capsys):
    """A window process that cannot open a window exits with ``NO_WINDOW``:
    the editor keeps serving and opens the page in the browser, saying why."""
    closed = threading.Event()
    piped = window.open_window(
        URL,
        closed.set,
        _script(
            f"""
            import sys
            print("Traceback ...", file=sys.stderr)
            print("You must have either QT or GTK installed", file=sys.stderr)
            raise SystemExit({window.NO_WINDOW})
            """
        ),
    )
    piped.reader.join(30)
    assert _discarded(piped) and piped.proc.returncode == window.NO_WINDOW
    assert browser == [URL] and not closed.is_set()
    assert capsys.readouterr().out == (
        f"No application window (You must have either QT or GTK installed); "
        f"opening {URL} in the browser.\n"
    )
    assert not piped.log_path.exists()


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ("raise RuntimeError('the web view crashed')", "RuntimeError: the web view crashed"),
        ("raise SystemExit(7)", "exit status 7"),
    ],
)
def test_a_window_that_fails_says_why_and_stops_the_editor(browser, capsys, body, reason):
    """A window that ends in an error is gone as surely as a closed one: the
    editor stops rather than serve a page nobody can see (from a launcher
    there is no terminal to stop it from). No browser opens."""
    closed = threading.Event()
    piped = window.open_window(URL, closed.set, _script(body))
    piped.reader.join(30)
    assert closed.is_set() and browser == []
    assert capsys.readouterr().out == f"The application window stopped ({reason}).\n"
    assert not piped.log_path.exists()


def test_stopping_the_editor_closes_a_window_still_open(browser):
    """The editor stopped another way (Ctrl-C): ``close`` ends the window, and
    no browser opens for it."""
    piped = window.open_window(URL, lambda: None, _script("import time; time.sleep(60)"))
    piped.close()
    piped.reader.join(30)
    assert _discarded(piped) and piped.proc.returncode != 0
    assert browser == [] and not piped.log_path.exists()


def test_the_default_window_command_runs_this_module_with_no_address_on_it(monkeypatch):
    """The address carries the launch's secret, and a command line is readable
    by other users of the computer: it is not on it."""
    started = []

    def start(command, prefix, read):
        started.append(command)
        return types.SimpleNamespace(stdin=io.StringIO())

    monkeypatch.setattr(window, "start_piped", start)
    piped = window.open_window(URL, lambda: None)
    assert started == [[sys.executable, "-m", "aquakin_ui.window"]]
    assert piped.stdin.getvalue() == URL + "\n"


def test_the_window_process_reads_its_address_on_standard_input(browser):
    """The window process is sent the address on its standard input."""
    closed = threading.Event()
    piped = window.open_window(
        URL,
        closed.set,
        _script(
            f"""
            import sys
            raise SystemExit(0 if sys.stdin.readline() == {URL!r} + "\\n" else 9)
            """
        ),
    )
    piped.reader.join(30)
    assert closed.is_set() and piped.proc.returncode == 0


@pytest.mark.parametrize("discarded_first", [True, False])
def test_a_window_process_gone_before_its_address_is_sent_is_reported_as_closed(
    browser, monkeypatch, discarded_first
):
    """Sending the address to a process that already ended is not an error,
    whether the reader thread has discarded it yet (the pipe closed) or not (a
    broken pipe): the reader thread reports the ending."""
    import aquakin_ui.window as module

    real = module.start_piped

    def ended_first(command, prefix, read):
        piped = real(command, prefix, read)
        piped.proc.wait(30)
        if discarded_first:
            piped.reader.join(30)  # the reader has closed the pipes
        return piped

    monkeypatch.setattr(module, "start_piped", ended_first)
    closed = threading.Event()
    piped = window.open_window(
        "x" * 1_000_000, closed.set, _script("import os; os.close(0); raise SystemExit(0)")
    )
    piped.reader.join(30)
    assert closed.is_set() and _discarded(piped)


def test_closing_the_window_stops_the_server(monkeypatch):
    """``_show`` opens the served page, and the window's closing (reported on
    another thread) stops the server on the server's own loop."""

    class Server:
        port = 8123
        stopped_on = None
        stopped: asyncio.Event

        async def stop(self):
            Server.stopped_on = asyncio.get_running_loop()
            self.stopped.set()

    def open_now(url, on_closed):
        assert url == URL
        threading.Thread(target=on_closed).start()  # as the reader thread would
        return "the window"

    monkeypatch.setattr(window, "open_window", open_now)

    async def serve():
        server = Server()
        server.stopped = asyncio.Event()
        assert _show(server, threading.Event(), URL) == "the window"
        await asyncio.wait_for(server.stopped.wait(), 30)
        return asyncio.get_running_loop()

    loop = asyncio.run(serve())
    assert Server.stopped_on is loop


def test_a_window_closed_while_the_editor_stops_does_not_stop_it_again(monkeypatch):
    """The editor closes its window as it stops (Ctrl-C): that closing must
    not schedule a second stop on a loop that is ending."""
    closings = []
    monkeypatch.setattr(window, "open_window", lambda url, on_closed: closings.append(on_closed))
    stopping = threading.Event()

    class Server:
        port = 8123

        async def stop(self):
            raise AssertionError("stopped twice")

    scheduled = []

    async def serve():
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(loop, "call_soon_threadsafe", lambda *args: scheduled.append(args))
        _show(Server(), stopping, URL)
        stopping.set()
        closings[0]()

    asyncio.run(serve())
    assert scheduled == []


class _Webview(types.ModuleType):
    """A stand-in ``webview`` module recording the window it was asked for."""

    class WebViewException(Exception):
        pass

    class FileDialog:
        OPEN, SAVE, FOLDER = "open dialog", "save dialog", "folder dialog"

    def __init__(self, fail=None, windows=(), renderer="cocoa"):
        super().__init__("webview")
        self.calls = []
        self.fail = fail
        self.windows = list(windows)
        self.renderer = renderer

    def create_window(self, *args, **kwargs):
        self.calls.append(("create_window", args, kwargs))

    def start(self, **kwargs):
        self.calls.append(("start", (), kwargs))
        if self.fail:
            raise self.WebViewException(self.fail)


def test_the_window_shows_the_page_with_the_application_title_and_icon(monkeypatch):
    webview = _Webview()
    monkeypatch.setitem(sys.modules, "webview", webview)
    monkeypatch.setattr(sys, "platform", "linux")
    assert window.main([URL]) == 0
    (_, args, options), start = webview.calls
    # the page's Open and Save reach the computer's own file dialogs through it
    assert isinstance(options.pop("js_api"), window.Dialogs)
    assert (args, options) == (("aquakin", URL), {"width": 1440, "height": 900, "min_size": (900, 600)})
    assert start == ("start", (), {"icon": str(window.ICON)})
    assert window.ICON.is_file()


def test_with_no_arguments_the_window_shows_the_address_read_on_standard_input(monkeypatch):
    webview = _Webview()
    monkeypatch.setitem(sys.modules, "webview", webview)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sys, "stdin", io.StringIO(URL + "\n"))
    assert window.main() == 0
    (_, args, _options), _start = webview.calls
    assert args == ("aquakin", URL)


class _DialogWindow:
    """A stand-in window whose file dialog answers ``answer``."""

    def __init__(self, answer, replace=None):
        self.answer = answer
        self.replace = replace
        self.asked = []
        self.questions = []

    def create_file_dialog(self, **options):
        self.asked.append(options)
        return self.answer

    def create_confirmation_dialog(self, title, message):
        self.questions.append((title, message))
        return self.replace


def test_the_open_dialog_starts_in_the_flowsheets_folder(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "webview", _Webview())
    spec = tmp_path / "plant.yaml"
    assert window.dialog_options("open", f"  {spec} ") == {
        "dialog_type": "open dialog",
        "directory": str(tmp_path),
        "file_types": ("Flowsheet (*.yaml;*.yml)", "All files (*.*)"),
    }


def test_the_save_dialog_suggests_the_flowsheets_name_or_a_new_one(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "webview", _Webview())
    named = window.dialog_options("save", str(tmp_path / "plant.yaml"))
    assert (named["dialog_type"], named["directory"], named["save_filename"]) == (
        "save dialog",
        str(tmp_path),
        "plant.yaml",
    )
    new = window.dialog_options("save", "")
    assert (new["directory"], new["save_filename"]) == ("", "flowsheet.yaml")
    # a typed folder that does not exist is left to the computer's dialog
    gone = window.dialog_options("save", str(tmp_path / "nowhere" / "plant.yaml"))
    assert (gone["directory"], gone["save_filename"]) == ("", "plant.yaml")


def test_the_folder_dialog_starts_in_the_folder_or_the_parent_it_would_be_made_in(
    monkeypatch, tmp_path
):
    """A folder dialog lists no file types and suggests no name; it starts in
    the typed folder, in its parent when the folder is not made yet, and where
    the computer's dialog starts by itself when neither exists."""
    monkeypatch.setitem(sys.modules, "webview", _Webview())
    (tmp_path / "plant").mkdir()
    assert window.dialog_options("folder", f" {tmp_path / 'plant'} ") == {
        "dialog_type": "folder dialog",
        "directory": str(tmp_path / "plant"),
    }
    assert window.dialog_options("folder", str(tmp_path / "new"))["directory"] == str(tmp_path)
    assert window.dialog_options("folder", str(tmp_path / "no" / "new"))["directory"] == ""
    assert window.dialog_options("folder")["directory"] == ""


def test_a_dialog_is_open_save_or_folder(monkeypatch):
    monkeypatch.setitem(sys.modules, "webview", _Webview())
    with pytest.raises(ValueError, match="no 'print' dialog: it is 'open', 'save' or 'folder'"):
        window.dialog_options("print")


def test_a_chosen_folder_that_exists_is_returned_without_a_question(monkeypatch, tmp_path):
    """Only a Save path is confirmed: a folder that exists is where a project
    may start, and aquakin refuses to write over its files itself."""
    monkeypatch.setitem(sys.modules, "webview", _Webview(renderer="gtkwebkit2"))
    shown = _DialogWindow((str(tmp_path),))
    assert window.Dialogs([shown]).choose_file("folder", "") == str(tmp_path)
    assert shown.asked == [{"dialog_type": "folder dialog", "directory": ""}]
    assert shown.questions == []


@pytest.mark.parametrize(
    ("answer", "chosen"),
    [(("/a/plant.yaml",), "/a/plant.yaml"), ("/a/plant.yaml", "/a/plant.yaml"), (None, None), ((), None)],
)
def test_choose_file_returns_the_one_path_chosen_or_none(monkeypatch, tmp_path, answer, chosen):
    monkeypatch.setitem(sys.modules, "webview", _Webview())
    shown = _DialogWindow(answer)
    assert window.Dialogs([shown]).choose_file("save", str(tmp_path / "plant.yaml")) == chosen
    assert shown.asked == [window.dialog_options("save", str(tmp_path / "plant.yaml"))]


def test_choose_file_asks_pywebviews_first_window_by_default(monkeypatch):
    shown = _DialogWindow(("/a/plant.yaml",))
    monkeypatch.setitem(sys.modules, "webview", _Webview(windows=[shown]))
    assert window.Dialogs().choose_file("open") == "/a/plant.yaml"
    assert shown.asked[0]["dialog_type"] == "open dialog"


def test_with_no_gui_toolkit_the_window_process_exits_with_no_window(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "webview", _Webview(fail="You must have either QT or GTK"))
    monkeypatch.setattr(sys, "platform", "linux")
    assert window.main([URL]) == window.NO_WINDOW
    assert capsys.readouterr().err == "You must have either QT or GTK\n"


def test_without_pywebview_the_window_process_exits_with_no_window(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "webview", None)  # import fails
    monkeypatch.setattr(sys, "platform", "linux")
    assert window.main([URL]) == window.NO_WINDOW
    assert capsys.readouterr().err == "pywebview is not installed\n"


@pytest.mark.parametrize("has_bundle", [True, False])
def test_on_macos_the_application_is_named_aquakin_before_it_starts(monkeypatch, has_bundle):
    """The menu bar and the Dock name the application from its bundle, which is
    the Python's own: the name is replaced before pywebview starts it. A Python
    with no bundle has nothing to rename."""
    info = {"CFBundleName": "Python"} if has_bundle else None
    seen = []

    class NSBundle:
        @staticmethod
        def mainBundle():
            return types.SimpleNamespace(infoDictionary=lambda: info)

    foundation = types.ModuleType("Foundation")
    foundation.NSBundle = NSBundle
    webview = _Webview()
    webview.start = lambda **kwargs: seen.append(dict(info) if info is not None else None)
    monkeypatch.setitem(sys.modules, "Foundation", foundation)
    monkeypatch.setitem(sys.modules, "webview", webview)
    monkeypatch.setattr(sys, "platform", "darwin")
    assert window.main([URL]) == 0
    assert seen == [{"CFBundleName": "aquakin"} if has_bundle else None]


def test_run_as_a_module_the_window_shows_the_address_it_reads_and_exits_with_its_status(monkeypatch):
    """``python -m aquakin_ui.window``, the command the editor starts, its
    address on standard input."""
    import runpy

    webview = _Webview(fail="no toolkit")
    monkeypatch.setitem(sys.modules, "webview", webview)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sys, "argv", ["window.py"])
    monkeypatch.setattr(sys, "stdin", io.StringIO(URL + "\n"))
    monkeypatch.delitem(sys.modules, "aquakin_ui.window")  # run afresh, as `-m` does
    with pytest.raises(SystemExit) as info:
        runpy.run_module("aquakin_ui.window", run_name="__main__")
    assert info.value.code == window.NO_WINDOW
    assert webview.calls[0][1] == ("aquakin", URL)


@pytest.mark.parametrize("replace", [True, False])
def test_where_the_save_dialog_does_not_ask_to_replace_a_file_the_window_does(
    monkeypatch, tmp_path, replace
):
    existing = tmp_path / "plant.yaml"
    existing.write_text("units: {}\n")
    shown = _DialogWindow((str(existing),), replace=replace)
    monkeypatch.setitem(sys.modules, "webview", _Webview(renderer="gtkwebkit2"))
    chosen = window.Dialogs([shown]).choose_file("save")
    assert shown.questions == [("aquakin", "plant.yaml already exists. Replace it?")]
    assert chosen == (str(existing) if replace else None)


@pytest.mark.parametrize(
    ("renderer", "purpose", "exists"),
    [("cocoa", "save", True), ("gtkwebkit2", "save", False), ("gtkwebkit2", "open", True)],
)
def test_the_window_asks_to_replace_only_what_no_dialog_asked_about(
    monkeypatch, tmp_path, renderer, purpose, exists
):
    """A dialog that asks for itself (macOS, Windows, Qt), a new file and an
    Open dialog need no question."""
    path = tmp_path / "plant.yaml"
    if exists:
        path.write_text("units: {}\n")
    shown = _DialogWindow((str(path),))
    monkeypatch.setitem(sys.modules, "webview", _Webview(renderer=renderer))
    assert window.Dialogs([shown]).choose_file(purpose) == str(path)
    assert shown.questions == []
