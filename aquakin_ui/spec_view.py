"""The Spec tab: the flowsheet as the file it will be saved as.

The text comes from the worker (``spec_text``), which writes it with the same
writer as Save, so the tab shows exactly what Save writes: YAML 1.2, with a
name such as ``NO`` bare and a text such as ``1e5`` quoted. The page never
writes YAML itself. Bound onto :class:`~aquakin_ui.app.Editor` as a method
(``self`` is the editor).
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from trame.app import asynchronous

from aquakin_ui.worker import WorkerError

if TYPE_CHECKING:
    from aquakin_ui.app import Editor


def _spec_text(self: Editor, spec: dict) -> str:
    """The worker's text of ``spec``, or a line saying why there is none (safe
    off the page's thread: it reads only its argument)."""
    try:
        return self.worker.request("spec_text", spec=spec)
    except WorkerError as exc:
        return f"# The spec could not be written: {exc}"


def publish_spec(self: Editor) -> None:
    """Show the document's spec text while the Spec tab is open.

    The document is read now, on the page's thread; the worker is asked off
    it, so a slow check ahead of it in the worker's queue never holds up the
    canvas. A newer edit cancels an older request, so the tab ends on the
    latest document. Without a served page (at start-up, in tests) the text is
    asked for here and now.
    """
    if self.state.panel != "spec":
        return
    spec = self.doc.to_spec()
    if self._spec_task is not None:
        self._spec_task.cancel()
        self._spec_task = None
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        self.state.spec_text = self._spec_text(spec)
        return

    async def run():
        text = await loop.run_in_executor(None, self._spec_text, spec)
        with self.state:
            self.state.spec_text = text

    self._spec_task = asynchronous.create_task(run())
