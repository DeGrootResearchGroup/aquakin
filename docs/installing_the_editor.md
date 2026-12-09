# Installing the editor without Python

The flowsheet editor can be installed by someone who has never used Python or
a terminal. An installer fetches everything it needs, including Python, into a
folder of its own. It leaves any other Python on the computer alone, and it
needs no administrator rights.

The installer installs the release it came with. It also installs the exact
versions of aquakin's dependencies that the release was tested with. The first
installation downloads about 300 MB.

## Windows

1. Download
   [install-aquakin.bat](https://github.com/DeGrootResearchGroup/aquakin/releases/latest/download/install-aquakin.bat).
2. Double-click it in your Downloads folder. If Windows shows "Windows protected
   your PC", click **More info**, then **Run anyway**.
3. Wait for the window to say "aquakin is installed", then press any key to
   close it.

An **aquakin** shortcut is now on your Desktop and in the Start menu.

## macOS and Linux

1. Open **Terminal** (on a Mac, press ⌘-Space, type *Terminal* and press Return).
2. Paste this line and press Return:

   ```bash
   curl -LsSf https://github.com/DeGrootResearchGroup/aquakin/releases/latest/download/install-aquakin.sh | sh
   ```

3. Wait for it to say "aquakin is installed", then close Terminal.

On a Mac, **aquakin** is now in the Applications folder, so Launchpad and
Spotlight find it too. If your account is not an administrator's, it is in the
Applications folder inside your home folder instead. On Linux, **aquakin** is in your applications menu.

## Using the editor

Open **aquakin**. The editor opens in a window of its own; the first start can
take a minute. Close the window when you are done to stop aquakin. The editor
starts in your Documents folder. To begin from a plant that runs at once, use
**New project** and choose one of the benchmark plants.

On Linux the window needs the GTK or Qt bindings for Python, which the
installer does not fetch. Without them the editor opens in your web browser
instead, and a terminal window opens beside it: keep that open while you work,
and close it to stop aquakin.

The editor itself is described in
[Flowsheet files, studies and the editor](plant_files.md#the-flowsheet-editor).

## Updating and removing

To update, download and run the installer again, the same way as the first
time. It replaces the installed version with the newest release.

To remove aquakin, delete the **aquakin** shortcuts (Windows), the **aquakin**
app in Applications or in the Applications folder of your home folder (macOS) or `~/.local/share/applications/aquakin.desktop`
(Linux), and run this in a terminal (Command Prompt on Windows):

```bash
uv tool uninstall aquakin
```

## If you already use Python

The installer is a convenience. If you manage Python environments yourself,
install the editor as described in [Getting started](getting_started.md):

```bash
pip install "aquakin[ui]"
aquakin-ui
```
