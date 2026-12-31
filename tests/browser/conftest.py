"""The editor served on a free port and driven in Chromium with Playwright.

These tests run in the ``browser`` CI job, not in the required gate (which runs
``tests/unit``, ``tests/integration`` and ``tests/ui``); run them with
``pytest tests/browser``. They need the ``browser`` extra (Playwright) and its
Chromium (``python -m playwright install chromium``); without Playwright they
are skipped.
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PROJECTS = Path(__file__).parents[2] / "aquakin" / "projects"

#: How long a wait on the worker may take (ms): a round of checks, or a request
#: that builds the plant (New study's ``plant_choices``), on a fresh worker
#: that builds every unit cold, which takes many seconds on a loaded machine.
BUILD_TIMEOUT_MS = 60_000


def worker_answered(page, name):
    """Wait until the editor has answered a request: its state ``name`` is set
    and no worker request is under way (``busy``, which disables the toolbar
    and New study).

    A click that asks the worker (New study builds the plant) is answered only
    when the worker is done, so a wait for what the answer draws must not be
    Playwright's 5 s default (#1514). ``name`` must be state the answer sets,
    not ``busy`` alone: right after the click the page may not have heard
    that the request began."""
    page.wait_for_function(
        f"() => window.trame.state.get({name!r}) && !window.trame.state.get('busy')",
        timeout=BUILD_TIMEOUT_MS,
    )


def checks_finished(page):
    """Wait until aquakin's background checks have finished: the editor's
    ``checked`` state is set and ``checking`` is not (the state the Checks tab
    draws from), read from the page without changing what it shows.

    The checks share the one worker with every other request, so a request
    made while a round runs (Open's ``read_spec``, the study dialog's
    ``study_form``) is answered only after it, and a round on a fresh worker
    builds every unit cold, which takes many seconds on a loaded machine.
    The timeout is the time a whole round may take, like the ``page``
    fixture's wait for the first drawing."""
    page.wait_for_function(
        "() => window.trame.state.get('checked') && !window.trame.state.get('checking')",
        timeout=BUILD_TIMEOUT_MS,
    )


def checks_done(page):
    """Wait until aquakin's background checks have finished (after which no
    republish of the flowsheet is pending), and show that they found nothing:
    the Checks tab says so."""
    checks_finished(page)
    expect = pytest.importorskip("playwright.sync_api").expect
    page.get_by_role("tab", name=re.compile(r"^Checks")).click()
    expect(page.get_by_text("None: aquakin built every unit and the plant.")).to_be_visible()


def record_messages(page):
    """Keep every message the snackbar shows (it closes after a few seconds)."""
    page.evaluate(
        """() => {
          window.akMessages = [];
          new MutationObserver(() => {
            for (const el of document.querySelectorAll('.v-snackbar__content')) {
              const text = el.innerText.trim();
              if (text && window.akMessages.at(-1) !== text) window.akMessages.push(text);
            }
          }).observe(document.body, {childList: true, subtree: true, characterData: true});
        }"""
    )


def messages(page):
    """The messages :func:`record_messages` kept, oldest first."""
    return page.evaluate("() => window.akMessages")


@pytest.fixture(scope="session")
def browser():
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as p:
        b = p.chromium.launch()
        yield b
        b.close()


def pushed_state(message):
    """The state a message from Python pushes, by name (empty for an answer to a
    request, or a part of a message sent in several)."""
    header, body = message[:12], message[12:]  # wslink's: id, offset and size
    if len(body) != int.from_bytes(header[8:], "little"):
        return {}
    import msgpack  # what the server writes with: there wherever it runs

    content = msgpack.unpackb(body)
    topic = str(content.get("id", "")).startswith("publish:trame.state.topic")
    return content["result"] if topic else {}


def python_answered(page):
    """Wait until the page has applied all that Python had sent it: an answer to
    a request made now comes after it."""
    page.evaluate("async () => { await window.trame.client.getRemote().Trame.getState(); }")


class Relay:
    """The page's websocket, passed through here so a test can hold back what
    Python sends (``hold``) and deliver it later (``release``): what the page
    does while an answer is on its way."""

    def __init__(self):
        self._held = None
        self._last = None  # hold what follows the message this accepts

    def route(self, ws):
        server = ws.connect_to_server()

        def to_page(message):
            if self._held is None:
                ws.send(message)
                if self._last is not None and self._last(pushed_state(message)):
                    self.hold()
            else:
                self._held.append((ws, message))

        server.on_message(to_page)
        ws.on_message(server.send)

    def hold(self):
        self._held, self._last = [], None

    def hold_after(self, last):
        """Hold what Python sends after the next message whose state (a dict)
        ``last`` accepts, which is still delivered."""
        self._last = last

    def release(self):
        held, self._held = self._held or [], None
        for ws, message in held:
            ws.send(message)

    def delay(self, page, ms):
        """Hold what Python sends from now until ``ms`` milliseconds have passed
        on the page's clock, then deliver it: an answer as slow as a worker
        request on a loaded machine, whatever the speed of this one. The page
        logs a marker when its timer fires, and the release runs in the
        handler of that log, while the test waits on whatever it waits for."""
        marker = "aquakin-test-release"

        def on_console(message):
            if message.text == marker:
                page.remove_listener("console", on_console)
                self.release()

        self.hold()
        page.on("console", on_console)
        page.evaluate(f"() => setTimeout(() => console.log({marker!r}), {ms})")


@pytest.fixture
def relay():
    return Relay()


@pytest.fixture
def project(request, tmp_path):
    """A copy of the BSM1 project; a test may change its flowsheet before the
    editor opens it (``parametrize("project", [edit], indirect=True)``)."""
    folder = tmp_path / "bsm1"
    shutil.copytree(PROJECTS / "bsm1", folder)
    edit = getattr(request, "param", None)
    if edit is not None:
        edit(folder / "flowsheet.yaml")
    return folder


@pytest.fixture
def init_script(request):
    """JavaScript the page runs before any of its own: none, unless a test gives
    one (``parametrize("init_script", [js], indirect=True)``)."""
    return getattr(request, "param", "")


@pytest.fixture
def page(browser, tmp_path, project, relay, init_script):
    """The editor on a copy of the BSM1 project, drawn in a fresh page, its
    websocket passed through ``relay``, once the checks it starts with have
    finished (:func:`checks_finished`): a test's own requests then find the
    worker free, and its waits time only them."""
    env = {**os.environ, "AQUAKIN_UI_CONFIG": str(tmp_path / "ui.json")}
    cmd = [sys.executable, "-m", "aquakin_ui", str(project / "flowsheet.yaml")]
    proc = subprocess.Popen(
        [*cmd, "--no-browser", "--port", "0"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    try:
        seen = []
        for line in proc.stdout:
            seen.append(line)
            found = re.search(r"aquakin is at (http://127\.0\.0\.1:\d+/\?secret=[\w-]+)", line)
            if found:
                break
        else:
            raise AssertionError("the editor did not start:\n" + "".join(seen))
        pg = browser.new_page(viewport={"width": 1400, "height": 900})
        pg.add_init_script(init_script)
        pg.route_web_socket(re.compile(".*"), relay.route)
        pg.goto(found.group(1))  # the address with the launch's secret
        pg.wait_for_selector(".vue-flow__node", timeout=BUILD_TIMEOUT_MS)
        checks_finished(pg)
        yield pg
        pg.close()
    finally:
        proc.terminate()
        proc.wait(30)
