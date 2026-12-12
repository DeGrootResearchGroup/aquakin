"""Who may use the editor's server (``access.py``): only the page this launch
opened, which knows the launch's secret, on the server's own address.

The served tests start the real editor (``--no-browser --port 0``) and talk to
it as another program on the computer, or a web page in the user's browser,
would: over HTTP and the trame WebSocket, with chosen ``Host`` and ``Origin``
headers and secrets.
"""

import asyncio
import os
import re
import stat
import subprocess
import sys
import threading
import types
from pathlib import Path

import aiohttp
import msgpack
import pytest
from aiohttp import web
from aiohttp.test_utils import make_mocked_request
from wslink.chunking import UnChunker, generate_chunks

from aquakin_ui import access

#: Seconds the editor has to print its address.
DEADLINE = 120

ADDRESS = re.compile(r"aquakin is at (http://127\.0\.0\.1:(\d+)/\?secret=([\w-]+))$")


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    """An empty editor, served; ``(port, secret)`` from the address it prints."""
    config = tmp_path_factory.mktemp("ui") / "ui.json"
    proc = subprocess.Popen(
        [sys.executable, "-m", "aquakin_ui", "--no-browser", "--port", "0"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env={**os.environ, "AQUAKIN_UI_CONFIG": str(config)},
    )
    # an editor that never prints its address is stopped, which ends the loop
    deadline = threading.Timer(DEADLINE, proc.kill)
    deadline.start()
    try:
        seen = []
        assert proc.stdout is not None
        for line in proc.stdout:
            seen.append(line)
            found = ADDRESS.search(line.strip())
            if found:
                break
        else:
            raise AssertionError("the editor printed no address:\n" + "".join(seen))
        deadline.cancel()
        yield int(found.group(2)), found.group(3)
    finally:
        deadline.cancel()
        proc.terminate()
        proc.wait(30)


async def _hello(port: int, secret: str, **connect) -> tuple[dict, dict]:
    """Connect to the trame WebSocket, greet with ``secret``, then ask for the
    page state: both replies."""
    async with aiohttp.ClientSession() as session:
        ws = await session.ws_connect(f"ws://127.0.0.1:{port}/ws", **connect)
        unchunk = UnChunker()
        unchunk.set_max_message_size(1 << 30)  # the page state is large

        async def call(rpc_id: str, method: str, args: list) -> dict:
            message = msgpack.packb(
                {"wslink": "1.0", "id": rpc_id, "method": method, "args": args, "kwargs": {}}
            )
            for chunk in generate_chunks(message, 0):
                await ws.send_bytes(chunk)
            while True:
                received = await asyncio.wait_for(ws.receive(), 60)
                assert received.type == aiohttp.WSMsgType.BINARY, received
                reply = unchunk.process_chunk(received.data)
                if reply is not None:
                    reply = reply if isinstance(reply, dict) else msgpack.unpackb(reply)
                    if reply.get("id") == rpc_id:
                        return reply

        hello = await call("system:c0:1", "wslink.hello", [{"secret": secret}])
        state = await call("rpc:c0:2", "trame.state.get", [])
        await ws.close()
        return hello, state


def _own_origin(port: int) -> dict:
    return {"origin": f"http://127.0.0.1:{port}"}


def test_the_page_with_the_launch_secret_is_answered(served):
    """The secret the editor printed opens the WebSocket: greeted, and the
    page state is sent."""
    port, secret = served
    hello, state = asyncio.run(_hello(port, secret, **_own_origin(port)))
    assert hello["result"]["clientID"].startswith("c")
    assert "spec_path" in state["result"]["state"]


@pytest.mark.parametrize("secret", ["wslink-secret", "", "x" * 43])
def test_a_client_without_the_secret_is_refused_and_told_nothing(served, secret):
    """The WebSocket library's well-known default secret, an empty one and a
    guess are refused, and the page state is not sent after it."""
    port, _ = served
    hello, state = asyncio.run(_hello(port, secret, **_own_origin(port)))
    assert hello["error"]["message"] == "Authentication failed"
    assert "result" not in state and state["error"]


def test_each_launch_has_its_own_secret():
    secrets = {access.new_secret() for _ in range(3)}
    assert len(secrets) == 3 and all(len(s) == 43 for s in secrets)


@pytest.mark.parametrize(
    "origin", ["http://evil.example", "null", "http://127.0.0.1:1", "https://127.0.0.1"]
)
def test_a_websocket_from_another_site_is_refused_even_with_the_secret(served, origin):
    """A browser sends the page's ``Origin`` with a WebSocket handshake; any
    but this server's is refused before the handshake completes."""
    port, secret = served
    with pytest.raises(aiohttp.WSServerHandshakeError) as refused:
        asyncio.run(_hello(port, secret, origin=origin))
    assert refused.value.status == 403


async def _get(port: int, host: str) -> tuple[int, str]:
    async with aiohttp.ClientSession() as session:
        async with session.get(f"http://127.0.0.1:{port}/", headers={"Host": host}) as reply:
            return reply.status, await reply.text()


def test_the_page_is_served_to_its_own_address_and_refused_to_another_name(served):
    """``Host`` must name this server: a name an attacker's DNS points at
    127.0.0.1 (DNS rebinding) gets nothing, the page or its WebSocket."""
    port, secret = served
    for host in (f"127.0.0.1:{port}", f"localhost:{port}", f"LOCALHOST:{port}"):
        status, page = asyncio.run(_get(port, host))
        assert status == 200 and 'data-app-name="trame"' in page
    for host in ("attacker.example", f"attacker.example:{port}", "127.0.0.1", "127.0.0.1:1"):
        status, text = asyncio.run(_get(port, host))
        assert (status, text) == (403, "aquakin serves only 127.0.0.1 and localhost")
    with pytest.raises(aiohttp.WSServerHandshakeError) as refused:
        asyncio.run(_hello(port, secret, headers={"Host": "attacker.example"}))
    assert refused.value.status == 403


class _Socket:
    """A transport whose socket is ``sockname`` (``None``: closed)."""

    def __init__(self, sockname):
        self.sockname = sockname

    def get_extra_info(self, name, default=None):
        return self.sockname if name == "sockname" else default


async def _handled(request):
    return web.Response(text="handled")


def _through(headers: dict, sockname=("127.0.0.1", 8123)) -> str:
    """What ``local_only`` does with a request arriving on ``sockname``: the
    handler's text, or the refusal's."""
    request = make_mocked_request("GET", "/ws", headers=headers, transport=_Socket(sockname))
    try:
        return asyncio.run(access.local_only(request, _handled)).text
    except web.HTTPForbidden as refused:
        return f"403 {refused.text}"


@pytest.mark.parametrize(
    "headers",
    [
        {"Host": "127.0.0.1:8123"},
        {"Host": "localhost:8123"},
        {"Host": "Localhost:8123", "Origin": "HTTP://127.0.0.1:8123"},
        {"Host": "127.0.0.1:8123", "Origin": "http://localhost:8123"},
    ],
)
def test_the_middleware_lets_through_this_server_s_own_address_and_page(headers):
    assert _through(headers) == "handled"


@pytest.mark.parametrize(
    ("headers", "refusal"),
    [
        ({}, "aquakin serves only 127.0.0.1 and localhost"),
        ({"Host": "attacker.example:8123"}, "aquakin serves only 127.0.0.1 and localhost"),
        ({"Host": "127.0.0.1:8124"}, "aquakin serves only 127.0.0.1 and localhost"),
        ({"Host": "127.0.0.1:8123", "Origin": "http://evil.example"}, "aquakin serves only its own page"),
        ({"Host": "127.0.0.1:8123", "Origin": "http://127.0.0.1:8124"}, "aquakin serves only its own page"),
        ({"Host": "127.0.0.1:8123", "Origin": ""}, "aquakin serves only its own page"),
    ],
)
def test_the_middleware_refuses_another_address_or_site(headers, refusal):
    """The port is the one the request arrived on (8123 here), so another
    port's name or page is refused too."""
    assert _through(headers) == f"403 {refusal}"


def test_a_request_on_a_closed_connection_is_refused():
    """With no socket to read the port from, nothing can be checked."""
    assert _through({"Host": "127.0.0.1:8123"}, sockname=None) == "403 the connection has closed"
    gone = types.SimpleNamespace(transport=None, headers={"Host": "127.0.0.1:8123"})
    with pytest.raises(web.HTTPForbidden) as refused:
        asyncio.run(access.local_only(gone, _handled))
    assert refused.value.text == "the connection has closed"


def test_the_address_names_the_loopback_port_and_secret():
    assert access.page_url(8123, "s3cr3t") == "http://127.0.0.1:8123/?secret=s3cr3t"


def test_the_browser_is_sent_to_a_private_redirect_file_removed_at_exit(monkeypatch):
    """The secret never reaches the browser's command line: it gets the address
    of a file only this user can read, which redirects to the page."""
    opened, at_exit = [], []
    monkeypatch.setattr(access.webbrowser, "open", opened.append)
    monkeypatch.setattr(access.atexit, "register", lambda f, **kw: at_exit.append((f, kw)))
    url = "http://127.0.0.1:8123/?secret=abc&x='<y>"
    path = access.open_in_browser(url)
    try:
        assert opened == [path.as_uri()] and "abc" not in opened[0]
        if sys.platform != "win32":  # POSIX permissions
            assert stat.S_IMODE(path.stat().st_mode) == 0o600
        text = path.read_text(encoding="utf-8")
        escaped = "http://127.0.0.1:8123/?secret=abc&amp;x=&#x27;&lt;y&gt;"
        assert f"content='0;url={escaped}'" in text and f"href='{escaped}'" in text
        ((remove, options),) = at_exit
        remove(**options)
        assert not path.exists()
    finally:
        Path(path).unlink(missing_ok=True)
