"""Adding aquakin to the computer's applications (``aquakin-ui --install-launcher``).

The installers run this once aquakin is installed, so the launcher is written
by tested Python rather than by each installer's own script. It starts the
editor with the Python it was installed with (``sys.executable -m
aquakin_ui``), in the user's Documents folder, with no terminal window:

- macOS: ``/Applications/aquakin.app`` when the user may write there (an
  administrator), otherwise ``~/Applications/aquakin.app``; Spotlight,
  Launchpad and the Finder find it like any other application;
- Windows: a shortcut on the Desktop and in the Start menu, through
  ``pythonw.exe``, which opens no console;
- Linux: an ``aquakin.desktop`` entry in the applications menu. pywebview
  draws its window there with GTK or Qt, whose Python bindings a Python
  installed by uv usually lacks; the editor then opens in the browser, so the
  entry keeps a terminal open to stop it, unless a toolkit can be imported.

Each is written over the one an earlier install made, so running the installer
again updates it.
"""

from __future__ import annotations

import importlib.util
import os
import plistlib
import shlex
import shutil
import stat
import subprocess
import sys
from pathlib import Path, PureWindowsPath

from aquakin_ui.icons import APP_ICONS
from aquakin_ui.window import TITLE

__all__ = ["install_launcher"]

#: The application icons, beside the window's PNG.
ICONS = APP_ICONS

#: The macOS application's bundle identifier.
BUNDLE_ID = "io.github.degrootresearchgroup.aquakin"

#: The Python modules through which pywebview reaches GTK (``gi``) or Qt on Linux.
LINUX_TOOLKITS = ("gi", "qtpy", "PyQt6", "PyQt5", "PySide6", "PySide2")

#: The Applications folder every account of a Mac shares. An administrator may
#: write to it; another account gets the app in its own ``~/Applications``.
SYSTEM_APPLICATIONS = Path("/Applications")

#: The first line after the shebang of the Desktop script earlier installers
#: wrote on macOS; a file that starts so is that script, replaced by the app.
OLD_MAC_SCRIPT = "#!/bin/sh\n# Opens the aquakin flowsheet editor in the browser."


def install_launcher(
    platform: str | None = None,
    home: Path | None = None,
    python: str | None = None,
    run=subprocess.run,
) -> str:
    """Add the editor to this computer's applications.

    Parameters
    ----------
    platform : str, optional
        ``sys.platform`` (default this computer's).
    home : pathlib.Path, optional
        The user's home folder (default ``Path.home()``).
    python : str, optional
        The Python the editor runs on (default ``sys.executable``).
    run : callable, optional
        Runs a command, like :func:`subprocess.run` (on Windows, the
        PowerShell that writes the shortcuts); a test passes a recorder.

    Returns
    -------
    str
        Where the launcher is, as a sentence for the person installing.

    Raises
    ------
    subprocess.CalledProcessError
        If PowerShell could not write the Windows shortcuts.
    """
    platform = platform or sys.platform
    home = home or Path.home()
    python = python or sys.executable
    if platform == "darwin":
        app = _mac_app(home, python)
        return f'Open "{TITLE}" from Applications, Launchpad or Spotlight ({app}).'
    if platform == "win32":
        _windows_shortcuts(python, run)
        return f'Open "{TITLE}" from the Start menu or the Desktop.'
    entry = _desktop_entry(home, python)
    return f'Open "{TITLE}" from the applications menu ({entry}).'


def _mac_app(home: Path, python: str) -> Path:
    """Write ``aquakin.app`` in :data:`SYSTEM_APPLICATIONS` when this user may,
    otherwise in ``~/Applications``, and remove the one an earlier install
    wrote in ``~/Applications`` once the app is in the shared folder."""
    own = home / "Applications" / f"{TITLE}.app"
    if not os.access(SYSTEM_APPLICATIONS, os.W_OK):
        return _mac_bundle(own, home, python)
    app = _mac_bundle(SYSTEM_APPLICATIONS / f"{TITLE}.app", home, python)
    if own.exists():
        shutil.rmtree(own)
    return app


def _mac_bundle(app: Path, home: Path, python: str) -> Path:
    """Write the bundle ``app``, whose program is a script that starts the
    editor, so it opens with no Terminal window."""
    contents = app / "Contents"
    if app.exists():
        shutil.rmtree(app)  # the one an earlier install wrote
    (contents / "MacOS").mkdir(parents=True)
    (contents / "Resources").mkdir()
    shutil.copyfile(ICONS / "aquakin.icns", contents / "Resources" / "aquakin.icns")
    info = {
        "CFBundleName": TITLE,
        "CFBundleDisplayName": TITLE,
        "CFBundleIdentifier": BUNDLE_ID,
        "CFBundleExecutable": TITLE,
        "CFBundleIconFile": "aquakin",
        "CFBundlePackageType": "APPL",
        "CFBundleInfoDictionaryVersion": "6.0",
        "NSHighResolutionCapable": True,
        # The window is drawn by a process of its own, which has its own Dock
        # icon; without this the launcher would show a second one.
        "LSUIElement": True,
    }
    with open(contents / "Info.plist", "wb") as f:
        plistlib.dump(info, f)
    _executable(
        contents / "MacOS" / TITLE,
        "#!/bin/sh\n"
        "# Starts the aquakin flowsheet editor; closing its window stops it.\n"
        'cd "$HOME/Documents" 2>/dev/null || cd "$HOME"\n'
        f"exec {shlex.quote(python)} -m aquakin_ui\n",
    )
    old = home / "Desktop" / f"{TITLE}.command"
    if old.is_file() and old.read_text(errors="replace").startswith(OLD_MAC_SCRIPT):
        old.unlink()
    return app


def _desktop_entry(home: Path, python: str) -> Path:
    """Write the applications menu's ``aquakin.desktop`` (freedesktop.org)."""
    data = Path(os.environ.get("XDG_DATA_HOME") or home / ".local" / "share")
    entry = data / "applications" / f"{TITLE}.desktop"
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        f"Name={TITLE}\n"
        "Comment=aquakin flowsheet editor\n"
        f'Exec="{python}" -m aquakin_ui\n'
        f"Path={home / 'Documents' if (home / 'Documents').is_dir() else home}\n"
        f"Icon={ICONS / 'aquakin.png'}\n"
        f"Terminal={'false' if _linux_toolkit() else 'true'}\n"
        "Categories=Science;Education;\n",
        encoding="utf-8",  # the encoding of a .desktop file, whatever the locale's
    )
    return entry


def _linux_toolkit() -> bool:
    """Whether pywebview can draw a window here: one of :data:`LINUX_TOOLKITS`
    is importable. Without one the editor opens in the browser, and only its
    terminal can stop it."""
    return any(importlib.util.find_spec(name) is not None for name in LINUX_TOOLKITS)


def _windows_shortcuts(python: str, run) -> None:
    """Write ``aquakin.lnk`` on the Desktop and in the Start menu, starting the
    editor through the ``pythonw.exe`` beside ``python`` (no console)."""
    pythonw = PureWindowsPath(python).with_name("pythonw.exe")
    script = (
        "$shell = New-Object -ComObject WScript.Shell;"
        "foreach ($folder in 'Desktop', 'Programs') {"
        "  $link = $shell.CreateShortcut((Join-Path ([Environment]::GetFolderPath($folder))"
        f" '{TITLE}.lnk'));"
        "  $link.TargetPath = $env:AQUAKIN_PYTHONW;"
        "  $link.Arguments = '-m aquakin_ui';"
        "  $link.WorkingDirectory = [Environment]::GetFolderPath('MyDocuments');"
        "  $link.IconLocation = $env:AQUAKIN_ICON;"
        "  $link.Description = 'aquakin flowsheet editor';"
        "  $link.Save()"
        "}"
    )
    run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
        check=True,
        env={
            **os.environ,
            "AQUAKIN_PYTHONW": str(pythonw),
            "AQUAKIN_ICON": str(ICONS / "aquakin.ico"),
        },
    )


def _executable(path: Path, text: str) -> None:
    """Write the script ``text`` to ``path`` in UTF-8, the encoding of macOS
    paths, whatever the locale's, and make it executable."""
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
