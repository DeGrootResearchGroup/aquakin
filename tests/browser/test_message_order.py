"""The page applies Python's messages in the order they were sent
(``ui-widget/src/ordered.js``), however long one takes to decode."""

import pytest

from .conftest import BUILD_TIMEOUT_MS

sync_api = pytest.importorskip("playwright.sync_api")
expect = sync_api.expect

#: Each read of a part of a message goes through ``akRead``, once a test sets it.
READS = """
  const read = Blob.prototype.arrayBuffer;
  Blob.prototype.arrayBuffer = async function () {
    const buffer = await read.call(this);
    if (window.akRead) await window.akRead(new TextDecoder("latin1").decode(buffer));
    return buffer;
  };
"""
reads = pytest.mark.parametrize("init_script", [READS], indirect=True, ids=["reads"])

#: Hold back the message that sets ``busy`` true until the page has applied the
#: one that sets it false. A page that keeps the order applies nothing meanwhile,
#: so the hold also ends a second after that message came. ``akBusy`` lists the
#: values the page applied, in order.
SLOW_BUSY = """() => {
  const {state} = window.trame;
  let release;
  const released = new Promise((resolve) => { release = resolve; });
  window.akBusy = [];
  state.addListener(({type, keys}) => {
    if (type !== "dirty-state" || !keys.includes("busy")) return;
    window.akBusy.push(state.get("busy"));
    if (!state.get("busy")) release();
  });
  window.akRead = async (text) => {  // MessagePack: a4 a name of 4 letters, c3 true, c2 false
    if (!text.includes("trame.state.topic")) return;
    if (text.includes("\\u00a4busy\\u00c2")) setTimeout(release, 1000);
    if (text.includes("\\u00a4busy\\u00c3")) await released;
  };
}"""


@reads
def test_a_message_slow_to_decode_is_applied_before_the_next(page):
    """The Studies tab sets ``busy`` while the worker lists the studies. With its
    ``true`` applied after its ``false``, Save, Open, Simulate and New study stayed
    disabled for good (#2224)."""
    page.evaluate(SLOW_BUSY)
    page.get_by_role("tab", name="Studies").click()
    page.wait_for_function("() => window.akBusy.length === 2", timeout=BUILD_TIMEOUT_MS)
    assert page.evaluate("() => window.akBusy") == [True, False]
    for button in ("Save", "Open", "Simulate", "New study"):
        expect(page.get_by_role("button", name=button, exact=True)).to_be_enabled()


@reads
def test_a_message_that_cannot_be_read_does_not_hold_up_the_next(page):
    """A read that fails loses its own message only."""
    page.evaluate("""() => {
      window.akFailed = false;
      window.akRead = async () => {
        if (window.akFailed) return;
        window.akFailed = true;
        throw new Error("cannot be read");
      };
      window.trame.client.getRemote().Trame.getState();  // its answer is the one lost
    }""")
    page.wait_for_function("() => window.akFailed")
    page.locator('.vue-flow__node[data-id="tank2"]').click()
    expect(page.get_by_label("identifier")).to_have_value("tank2")
