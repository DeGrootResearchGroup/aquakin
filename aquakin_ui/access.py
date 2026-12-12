"""Who may use the editor's server: the page this launch opened, and nothing else.

The server listens on 127.0.0.1, but that alone lets in any program on the
computer, another user's included, and a web page open in the user's browser
(a WebSocket handshake is not held to the same-origin policy). So each launch:

- makes a random secret (:func:`new_secret`) that the page must present before
  the server answers it (the WebSocket library's own token check, which
  otherwise accepts a well-known default), handed to the page in its address
  (:func:`page_url`); the page removes it from the address bar as it loads;
- refuses an HTTP request or WebSocket handshake whose ``Host`` is not this
  server's loopback address, which stops DNS rebinding, or whose ``Origin`` is
  another site (:func:`local_only`);
- keeps the secret off command lines, which other users of the computer can
  read: the window process reads its address on its standard input
  (``window.py``) and a browser is sent to a private redirect file
  (:func:`open_in_browser`).
"""

from __future__ import annotations

import atexit
import html
import os
import secrets
import tempfile
import webbrowser
from pathlib import Path

from aiohttp import web

__all__ = ["LOOPBACK", "guard", "local_only", "new_secret", "open_in_browser", "page_url"]

#: The host names the page may be reached by: the address the server listens on.
LOOPBACK = ("127.0.0.1", "localhost")


def new_secret() -> str:
    """A secret for one launch: 256 random bits, URL-safe."""
    return secrets.token_urlsafe(32)


def page_url(port: int, secret: str) -> str:
    """The page's address with ``secret``, which the page sends when it connects."""
    return f"http://127.0.0.1:{port}/?secret={secret}"


def _allowed(port: int) -> tuple[set[str], set[str]]:
    """The ``Host`` and ``Origin`` values of this server on ``port``."""
    hosts = {f"{name}:{port}" for name in LOOPBACK}
    return hosts, {f"http://{host}" for host in hosts}


@web.middleware
async def local_only(request: web.Request, handler):
    """Refuse a request not addressed to this server's loopback address, or sent
    from a page of another site.

    ``Host`` must be ``127.0.0.1:<port>`` or ``localhost:<port>``, the port the
    request arrived on: a name an attacker's DNS points at 127.0.0.1 (DNS
    rebinding) is refused. An ``Origin``, which a browser sends with every
    WebSocket handshake, must be this server; a request without one (a page's
    own navigation, a program on the computer) is let through, and the
    WebSocket still needs the launch's secret.
    """
    sockname = request.transport.get_extra_info("sockname") if request.transport else None
    if not sockname:
        raise web.HTTPForbidden(text="the connection has closed")
    hosts, origins = _allowed(sockname[1])
    if (request.headers.get("Host") or "").lower() not in hosts:
        raise web.HTTPForbidden(text="aquakin serves only 127.0.0.1 and localhost")
    origin = request.headers.get("Origin")
    if origin is not None and origin.lower() not in origins:
        raise web.HTTPForbidden(text="aquakin serves only its own page")
    return await handler(request)


def guard(server, secret: str) -> None:
    """Make trame ``server`` require ``secret`` and refuse foreign requests.

    Call before ``server.start``. The secret becomes the default of trame's
    ``--authKey`` (its command line is the program's, which refuses that
    option), and :func:`local_only` is added to the web application once it
    exists, before it starts serving.
    """
    server.cli.set_defaults(authKey=secret)
    server.controller.on_server_bind.add(
        lambda web_server: web_server.app.middlewares.append(local_only)
    )


def open_in_browser(url: str) -> Path:
    """Open ``url`` in the browser without putting it on a command line.

    The browser is started on a redirect file only this user can read (the way
    Jupyter keeps its token out of the process list), deleted when the editor
    exits.

    Returns
    -------
    Path
        The redirect file.
    """
    fd, name = tempfile.mkstemp(prefix="aquakin-ui-", suffix=".html")  # mode 0600
    target = html.escape(url, quote=True)
    with os.fdopen(fd, "w", encoding="utf-8") as page:
        page.write(
            "<!DOCTYPE html>\n<html><head><meta charset='utf-8'>"
            f"<meta http-equiv='refresh' content='0;url={target}'>"
            f"<title>aquakin</title></head><body><a href='{target}'>Open aquakin</a></body></html>\n"
        )
    path = Path(name)
    atexit.register(path.unlink, missing_ok=True)
    webbrowser.open(path.as_uri())
    return path
