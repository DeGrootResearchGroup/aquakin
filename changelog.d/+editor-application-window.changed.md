The flowsheet editor opens in a window of its own instead of a browser tab, and
closing the window stops it. The installers now add aquakin to the computer's
applications without a terminal window: an app in Applications on macOS
(replacing the Desktop launcher earlier installers wrote), Start menu and
Desktop shortcuts on Windows, and an applications-menu entry on Linux.
`aquakin-ui --browser` keeps the browser tab, and `aquakin-ui
--install-launcher` adds the launcher to an existing installation. On Linux the
window needs Python's GTK or Qt bindings; without them the editor opens in the
browser as before. The `ui` extra now depends on pywebview.
