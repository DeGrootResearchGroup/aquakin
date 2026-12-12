---
paths:
  - "aquakin_ui/__main__.py"
  - "aquakin_ui/window.py"
  - "aquakin_ui/launcher.py"
  - "aquakin_ui/access.py"
  - "aquakin_ui/icons/app/**"
  - "installers/**"
  - "scripts/make_app_icon.py"
  - "scripts/stamp_installers.py"
  - "tests/ui/test_main.py"
  - "tests/ui/test_window.py"
  - "tests/ui/test_launcher.py"
  - "tests/ui/test_access.py"
  - "tests/unit/test_installers.py"
---

# Rules — the editor as an application: its window, launchers and installers

`aquakin-ui` serves the page (`.claude/rules/ui.md`) and shows it in a
pywebview window of its own; the installers put a launcher for it among the
computer's applications.

## The window (`window.py`)

- **The window is a child process, `python -m aquakin_ui.window`**, started
  through `process.start_piped` and discarded through `Piped.close` like every
  other child: a native window needs the process's main thread, and the server
  already has it. Do not run pywebview in the server's process. **Its address
  goes on its standard input, never its command line**: it carries the
  launch's secret, and another user can read a command line.
- **Only the page this launch opened may use the server** (`access.py`,
  installed by `access.guard` in `__main__` before `server.start`): a random
  secret per launch (the default of trame's `--authKey`; the page reads it from
  its address, `access.page_url`, and strips it), and the `local_only`
  middleware refusing a `Host` other than `127.0.0.1:<port>` / `localhost:<port>`
  (DNS rebinding) and an `Origin` of another site. trame's own address line and
  browser are off (`show_connection_info=False`, `open_browser=False`): neither
  carries the secret; `__main__` prints the address and opens the browser on a
  private redirect file (`access.open_in_browser`), never the address on a
  command line. Never serve the page without them. A reloaded page has lost
  its secret (the trame client keeps it only in memory).
  `tests/ui/test_access.py` drives the real server as another client would.
- **Its exit status decides what the editor does**: `NO_WINDOW` (no pywebview,
  or no GTK / Qt on Linux) opens the page in the browser and keeps serving;
  anything else stops the server, because a window that failed is as gone as a
  closed one and from a launcher there is no terminal to stop the editor. The
  reader thread calls `on_closed`, which `__main__._show` turns into
  `server.stop()` on the server's loop, unless `__main__` is already stopping
  (it closes the window itself as it stops, and must not stop twice).
- **The page reaches the window only through `Dialogs`** (pywebview's
  `js_api`, `window.pywebview.api` in the page): the computer's file and
  folder dialogs, their options built by `dialog_options`. Expose nothing else there: every
  public attribute of that object is callable from the page. **A Save path it
  returns that exists was confirmed**: the editor replaces it without asking, so
  where the platform's dialog does not ask (`ASKS_NOT_TO_REPLACE`), `Dialogs` asks.
- **On macOS the window process renames the application** (`CFBundleName`)
  before pywebview starts it, or the menu bar and Dock say "Python".
- `--browser` and `--no-browser` open no window. With no console
  (`pythonw.exe`), `__main__` sends standard output and error to a log file.

## The launchers (`launcher.py`, `aquakin-ui --install-launcher`)

- **Launchers are written here, never in the installers**, so they are tested
  Python, not shell and batch. Each starts `sys.executable -m aquakin_ui` in the
  user's Documents folder with no terminal, and replaces the one an earlier
  install wrote.
- **macOS:** `/Applications/aquakin.app` when the user may write there
  (`SYSTEM_APPLICATIONS`; it then removes the `~/Applications` one an earlier
  install wrote), otherwise `~/Applications/aquakin.app`; its program a shell script, with
  `LSUIElement` so only the window process has a Dock icon. The Desktop script
  earlier installers wrote is removed only when it starts with their text
  (`OLD_MAC_SCRIPT`); a user's own file of that name is left alone.
- **Windows:** Desktop and Start-menu shortcuts to the `pythonw.exe` beside
  the Python (no console), through PowerShell with the paths in environment
  variables, never spliced into the script.
- **Linux:** a `.desktop` entry that keeps `Terminal=true` unless a GTK / Qt
  binding imports (`LINUX_TOOLKITS`): without one the editor opens in the
  browser, and only the terminal can stop it.
- **The icons (`icons/app/`) are drawn by `scripts/make_app_icon.py`**: change
  the script and run it, never edit the images. `check_ui_package.py` requires
  them in the wheel.

## The installers (`installers/`)

`install-aquakin.sh` (macOS, Linux) and `install-aquakin.bat` (Windows) install
the editor with uv, then run `aquakin-ui --install-launcher`. **The two must
install the same thing**: the same `PYTHON_VERSION`, uv options and, once
`scripts/stamp_installers.py` fills in `AQUAKIN_VERSION` at release, that
release's `constraints.txt`. `tests/unit/test_installers.py` compares them and
runs the shell one against a stand-in uv and a stand-in `aquakin-ui`; test a
change to the batch file on Windows and say so. It is checked out with CRLF
(`.gitattributes`); cmd misreads bare LF.
