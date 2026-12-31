"""The widget's bundle keeps the server's messages in order, run in Node.

The page's websocket client decodes a message with two reads of a Blob and
applies it when they are done, so a slow read let the next message overtake it
(#2224). ``tests/browser/test_message_order.py`` drives the real client; this
runs the committed bundle without a browser, on Blobs whose reads finish when
the test says.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import trame_client

import aquakin_ui.widget

VUE = Path(trame_client.__file__).parent / "module" / "vue3-www" / "vue.global.js"
BUNDLE = Path(aquakin_ui.widget.__file__).parent / "serve" / "aquakin-flowsheet.umd.js"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="runs the bundle in Node")

#: Load the bundle as the page does, then decode messages 1, 2 and 3 as the
#: client does. Message 3's reads finish first, then 2's (or they fail), then 1's.
SCRIPT = """
const fs = require("fs"), vm = require("vm");
const [vue, bundle, second] = process.argv.slice(2);
globalThis.window = globalThis;
globalThis.document = { createElement: () => ({}), querySelector: () => null };
for (const file of [vue, bundle]) vm.runInThisContext(fs.readFileSync(file, "utf8"));

const finish = {};
const finished = Object.fromEntries([1, 2, 3].map((n) => [n, new Promise((resolve, reject) => {
  finish[n] = n === 2 && second === "fails" ? () => reject(new Error("read")) : resolve;
})]));
Blob.prototype.arrayBuffer = function () { return finished[this.message]; };
window.aquakin_flowsheet.install({ component() {} });

const applied = [];
async function receive(message) {
  const header = Object.assign(new Blob(), { message });
  const content = Object.assign(new Blob(), { message });
  await header.arrayBuffer();
  await content.arrayBuffer();
  applied.push(message);
}
const settle = () => new Promise((resolve) => setTimeout(resolve, 0));
(async () => {
  for (const n of [1, 2, 3]) receive(n).catch(() => {});
  for (const n of [3, 2, 1]) { finish[n](); await settle(); }
  console.log(JSON.stringify(applied));
})();
"""


@pytest.mark.parametrize(("second", "expected"), [("arrives", [1, 2, 3]), ("fails", [1, 3])])
def test_messages_are_applied_in_the_order_they_came(tmp_path, second, expected):
    script = tmp_path / "order.cjs"
    script.write_text(SCRIPT, encoding="utf-8")
    run = subprocess.run(
        ["node", str(script), str(VUE), str(BUNDLE), second],
        capture_output=True, text=True, timeout=60, check=False,
    )  # fmt: skip
    assert run.returncode == 0, run.stderr[-2000:]
    assert json.loads(run.stdout) == expected
