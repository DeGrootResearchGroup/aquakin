"""``aquakin-ui --install-launcher``: the launcher each platform gets.

Each is written into a temporary home folder; the Windows one is the
PowerShell command it would run, recorded rather than run.
"""

import os
import plistlib
import subprocess
import sys
from pathlib import Path

import pytest

from aquakin_ui import launcher

PYTHON = "/tools/aquakin/bin/python"


@pytest.fixture(autouse=True)
def no_system_applications(tmp_path, monkeypatch):
    """Keep every test out of this computer's ``/Applications``: by default
    the shared folder does not exist, so the app goes in the home folder's."""
    system = tmp_path / "system" / "Applications"
    monkeypatch.setattr(launcher, "SYSTEM_APPLICATIONS", system)
    return system


def test_the_application_icons_are_shipped_at_their_sizes():
    from PIL import Image

    with Image.open(launcher.ICONS / "aquakin.png") as png:
        assert png.size == (1024, 1024)
    with Image.open(launcher.ICONS / "aquakin.ico") as ico:
        assert (256, 256) in ico.info["sizes"] and (16, 16) in ico.info["sizes"]
    with Image.open(launcher.ICONS / "aquakin.icns") as icns:
        assert icns.format == "ICNS"


def test_on_macos_aquakin_is_an_application_that_runs_the_editor_without_a_terminal(tmp_path):
    message = launcher.install_launcher("darwin", tmp_path, PYTHON)
    app = tmp_path / "Applications" / "aquakin.app"
    assert message == f'Open "aquakin" from Applications, Launchpad or Spotlight ({app}).'
    with open(app / "Contents" / "Info.plist", "rb") as f:
        info = plistlib.load(f)
    assert info["CFBundleName"] == "aquakin" and info["CFBundleExecutable"] == "aquakin"
    assert info["CFBundlePackageType"] == "APPL" and info["CFBundleIconFile"] == "aquakin"
    assert info["LSUIElement"] is True  # the window has the Dock icon, not the launcher
    icns = app / "Contents" / "Resources" / "aquakin.icns"
    assert icns.read_bytes() == (launcher.ICONS / "aquakin.icns").read_bytes()
    program = app / "Contents" / "MacOS" / "aquakin"
    assert os.access(program, os.X_OK)
    assert program.read_text() == (
        "#!/bin/sh\n"
        "# Starts the aquakin flowsheet editor; closing its window stops it.\n"
        'cd "$HOME/Documents" 2>/dev/null || cd "$HOME"\n'
        "exec /tools/aquakin/bin/python -m aquakin_ui\n"
    )


def test_on_macos_the_app_goes_in_the_shared_applications_folder_when_it_can(
    tmp_path, no_system_applications
):
    """An administrator can write to ``/Applications``: the app goes there,
    and the one an earlier install put in ``~/Applications`` is removed, but
    nothing else there."""
    home = tmp_path / "home"
    earlier = home / "Applications" / "aquakin.app"
    launcher.install_launcher("darwin", home, PYTHON)  # no shared folder yet
    assert (earlier / "Contents" / "Info.plist").is_file()
    yours = home / "Applications" / "Yours.app"
    yours.mkdir()
    no_system_applications.mkdir(parents=True)
    message = launcher.install_launcher("darwin", home, PYTHON)
    app = no_system_applications / "aquakin.app"
    assert message == f'Open "aquakin" from Applications, Launchpad or Spotlight ({app}).'
    assert (app / "Contents" / "Info.plist").is_file()
    assert not earlier.exists() and yours.is_dir()
    assert launcher.install_launcher("darwin", home, PYTHON) == message  # and again
    assert not earlier.exists()


def test_on_macos_the_app_goes_in_the_home_folder_when_the_shared_one_is_read_only(
    tmp_path, no_system_applications, monkeypatch
):
    """The shared folder exists but the user may not write to it: the app goes
    in the home folder, and nothing is written in the shared one. The "may
    write" check is faked rather than made with mode bits, which root (a cloud
    session, a container) and Windows ignore (#1276)."""
    no_system_applications.mkdir(parents=True)
    access = os.access

    def not_writable(path, mode, **kwargs):
        if mode & os.W_OK and Path(path) == no_system_applications:
            return False
        return access(path, mode, **kwargs)

    monkeypatch.setattr(launcher.os, "access", not_writable)
    launcher.install_launcher("darwin", tmp_path, PYTHON)
    assert (tmp_path / "Applications" / "aquakin.app" / "Contents" / "Info.plist").is_file()
    assert list(no_system_applications.iterdir()) == []


@pytest.mark.skipif(sys.platform == "win32", reason="runs the launcher's POSIX shell script")
def test_the_macos_program_starts_the_editor_in_documents(tmp_path):
    """The bundle's program, run as macOS runs it, starts ``python -m
    aquakin_ui`` in the user's Documents folder."""
    home = tmp_path / "home"
    (home / "Documents").mkdir(parents=True)
    python = tmp_path / "bin" / "py thon"  # a space, as in "Application Support"
    python.parent.mkdir()
    python.write_text('#!/bin/sh\necho "$PWD" "$@"\n')
    python.chmod(0o755)
    launcher.install_launcher("darwin", home, str(python))
    program = home / "Applications" / "aquakin.app" / "Contents" / "MacOS" / "aquakin"
    done = subprocess.run([str(program)], env={"HOME": str(home)}, capture_output=True, text=True)
    assert done.stdout == f"{home / 'Documents'} -m aquakin_ui\n"


def test_installing_again_replaces_the_application(tmp_path):
    launcher.install_launcher("darwin", tmp_path, PYTHON)
    stray = tmp_path / "Applications" / "aquakin.app" / "Contents" / "MacOS" / "old"
    stray.write_text("from an earlier version")
    launcher.install_launcher("darwin", tmp_path, "/elsewhere/python")
    program = tmp_path / "Applications" / "aquakin.app" / "Contents" / "MacOS" / "aquakin"
    assert "exec /elsewhere/python -m aquakin_ui" in program.read_text()
    assert not stray.exists()


def test_the_desktop_script_earlier_installers_wrote_is_replaced_and_nothing_else(tmp_path):
    desktop = tmp_path / "Desktop"
    desktop.mkdir()
    old = desktop / "aquakin.command"
    old.write_text(
        "#!/bin/sh\n# Opens the aquakin flowsheet editor in the browser. Closing this window stops it.\n"
        'cd "$HOME/Documents" 2>/dev/null || cd "$HOME"\nexec "/x/aquakin-ui"\n'
    )
    launcher.install_launcher("darwin", tmp_path, PYTHON)
    assert not old.exists()
    # A file of the user's own by that name is left alone.
    old.write_text("#!/bin/sh\necho my own script\n")
    launcher.install_launcher("darwin", tmp_path, PYTHON)
    assert old.read_text() == "#!/bin/sh\necho my own script\n"


@pytest.mark.parametrize(("xdg", "toolkit"), [(False, True), (True, True), (False, False)])
def test_on_linux_aquakin_is_in_the_applications_menu_with_a_terminal_only_if_needed(
    tmp_path, monkeypatch, xdg, toolkit
):
    """With GTK or Qt bindings the editor has its own window and needs no
    terminal; without, it opens in the browser and the terminal is how it is
    stopped."""
    monkeypatch.setattr(launcher, "_linux_toolkit", lambda: toolkit)
    if xdg:
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
        entry = tmp_path / "data" / "applications" / "aquakin.desktop"
    else:
        monkeypatch.delenv("XDG_DATA_HOME", raising=False)
        entry = tmp_path / ".local" / "share" / "applications" / "aquakin.desktop"
    (tmp_path / "Documents").mkdir()
    message = launcher.install_launcher("linux", tmp_path, PYTHON)
    assert message == f'Open "aquakin" from the applications menu ({entry}).'
    assert entry.read_text() == (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=aquakin\n"
        "Comment=aquakin flowsheet editor\n"
        'Exec="/tools/aquakin/bin/python" -m aquakin_ui\n'
        f"Path={tmp_path / 'Documents'}\n"
        f"Icon={launcher.ICONS / 'aquakin.png'}\n"
        f"Terminal={'false' if toolkit else 'true'}\n"
        "Categories=Science;Education;\n"
    )


@pytest.mark.parametrize("found", [None, "qtpy"])
def test_a_linux_toolkit_is_one_pywebview_can_import(monkeypatch, found):
    looked = []

    def find_spec(name):
        looked.append(name)
        return object() if name == found else None

    monkeypatch.setattr(launcher.importlib.util, "find_spec", find_spec)
    assert launcher._linux_toolkit() is (found is not None)
    assert looked == (["gi", "qtpy"] if found else list(launcher.LINUX_TOOLKITS))


def test_on_linux_with_no_documents_folder_the_editor_starts_at_home(tmp_path, monkeypatch):
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    launcher.install_launcher("linux", tmp_path, PYTHON)
    entry = tmp_path / ".local" / "share" / "applications" / "aquakin.desktop"
    assert f"Path={tmp_path}\n" in entry.read_text()


def test_on_windows_the_shortcuts_start_pythonw_with_the_icon(tmp_path):
    calls = []
    message = launcher.install_launcher(
        "win32",
        tmp_path,
        r"C:\Users\me\AppData\Roaming\uv\tools\aquakin\Scripts\python.exe",
        run=lambda command, **kwargs: calls.append((command, kwargs)),
    )
    assert message == 'Open "aquakin" from the Start menu or the Desktop.'
    ((command, kwargs),) = calls
    assert command[:5] == ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command"]
    script = command[5]
    for part in (
        "foreach ($folder in 'Desktop', 'Programs')",
        "'aquakin.lnk'",
        "$link.TargetPath = $env:AQUAKIN_PYTHONW;",
        "$link.Arguments = '-m aquakin_ui';",
        "[Environment]::GetFolderPath('MyDocuments')",
        "$link.IconLocation = $env:AQUAKIN_ICON;",
        "$link.Save()",
    ):
        assert part in script, part
    assert kwargs["check"] is True
    assert kwargs["env"]["AQUAKIN_PYTHONW"].endswith("Scripts\\pythonw.exe")
    assert kwargs["env"]["AQUAKIN_ICON"] == str(launcher.ICONS / "aquakin.ico")


def test_the_defaults_are_this_computer_and_this_python(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(launcher.Path, "home", lambda: tmp_path)
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    launcher.install_launcher()
    entry = tmp_path / ".local" / "share" / "applications" / "aquakin.desktop"
    assert f'Exec="{sys.executable}" -m aquakin_ui\n' in entry.read_text()


#: Installs the macOS and Linux launchers for a Python whose path is not
#: ASCII, as under a user name with an accent.
ASCII_LOCALE_INSTALL = """
import sys
from pathlib import Path

from aquakin_ui import launcher

home = Path(sys.argv[1])
launcher.SYSTEM_APPLICATIONS = home / "no-shared-folder"
launcher.install_launcher("darwin", home, "/Users/Ren\\u00e9/aquakin/bin/python")
launcher.install_launcher("linux", home, "/home/Ren\\u00e9/aquakin/bin/python")
"""


def test_the_launchers_are_utf8_whatever_the_locale(tmp_path):
    """A ``.desktop`` entry is UTF-8 by its specification and macOS reads a
    script's bytes as UTF-8 paths, so a Python under a home folder that is not
    ASCII is written in UTF-8 even where the locale encoding cannot hold it.
    (Windows writes no file: PowerShell gets the paths in its environment.)"""
    home = tmp_path / "home"
    home.mkdir()
    env = {**os.environ, "LC_ALL": "C", "LANG": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"}
    env.pop("XDG_DATA_HOME", None)
    root = str(Path(launcher.__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join([root, *filter(None, [os.environ.get("PYTHONPATH")])])
    done = subprocess.run(
        [sys.executable, "-c", ASCII_LOCALE_INSTALL, str(home)],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert done.returncode == 0, done.stderr
    program = home / "Applications" / "aquakin.app" / "Contents" / "MacOS" / "aquakin"
    assert "exec '/Users/René/aquakin/bin/python' -m aquakin_ui\n" in program.read_text(
        encoding="utf-8"
    )
    entry = home / ".local" / "share" / "applications" / "aquakin.desktop"
    assert 'Exec="/home/René/aquakin/bin/python" -m aquakin_ui\n' in entry.read_text(
        encoding="utf-8"
    )
