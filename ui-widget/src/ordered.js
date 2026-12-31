// Apply the server's messages in the order they arrive.
//
// trame's websocket client (wslink) decodes each message with two asynchronous
// reads of a Blob, its header and then its content, and applies it when they are
// done, so a message can be applied before the one it follows. When Python sets
// a value twice in quick succession (`busy`, true then false), the page could
// then keep the first for good: Python sends a value only when it changes.
//
// The client takes no hook of its own, so the reads are kept in order instead:
// each finishes only once those begun before it have. A message's header is then
// read before the next one's, so its content is asked for first and read first.
export function readInOrder() {
  const read = Blob.prototype.arrayBuffer;
  let last = Promise.resolve();
  Blob.prototype.arrayBuffer = function () {
    const mine = read.call(this);
    mine.catch(() => {}); // a failure is the caller's to see, in its turn
    const inTurn = last.then(() => mine);
    last = inTurn.catch(() => {}); // and does not stop the next
    return inTurn;
  };
}
