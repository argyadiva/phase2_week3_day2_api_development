import test from "node:test";
import assert from "node:assert/strict";
import { createSSEParser, readSSE } from "../static/sse.mjs";

const wire = 'event: delta\ndata: {"text":"Hello ☕\\nWorld"}\n\nevent: done\ndata: {}\n\n';

test("every possible text chunk boundary preserves SSE frames", () => {
  for (let split = 0; split <= wire.length; split++) {
    const events = [];
    const parser = createSSEParser((event, data) => events.push([event, data]));
    parser.feed(wire.slice(0, split));
    parser.feed(wire.slice(split));
    assert.deepEqual(events, [["delta", { text: "Hello ☕\nWorld" }], ["done", {}]]);
  }
});

test("CRLF split at any position and comment frames", () => {
  const text = (': heartbeat\n\n' + wire).replaceAll('\n', '\r\n');
  const events = [];
  const parser = createSSEParser((event, data) => events.push(event));
  for (const char of text) parser.feed(char);
  assert.deepEqual(events, ["delta", "done"]);
});

function response(text) {
  const bytes = new TextEncoder().encode(text);
  return new Response(new ReadableStream({
    start(controller) {
      // Deliberately split the multi-byte coffee symbol across network reads.
      for (const byte of bytes) controller.enqueue(Uint8Array.of(byte));
      controller.close();
    },
  }));
}

test("byte-by-byte UTF-8 streaming", async () => {
  const events = [];
  await readSSE(response(wire), (event, data) => events.push([event, data]));
  assert.equal(events[0][1].text, "Hello ☕\nWorld");
  assert.equal(events.at(-1)[0], "done");
});

test("EOF without a terminal event is incomplete", async () => {
  await assert.rejects(readSSE(response('event: delta\ndata: {"text":"partial"}\n\n'), () => {}), /ended early/);
});

test("terminal error propagates and never becomes success", async () => {
  await assert.rejects(readSSE(response('event: error\ndata: {"message":"failed"}\n\n'), (event, data) => {
    if (event === "error") throw new Error(data.message);
  }), /failed/);
});

test("malformed data is rejected", async () => {
  await assert.rejects(readSSE(response('event: delta\ndata: invalid\n\n'), () => {}), SyntaxError);
});

test("raw view preserves the exact decoded response, including UTF-8 and blank lines", async () => {
  let raw = "";
  await readSSE(response(wire), () => {}, text => { raw += text; });
  assert.equal(raw, wire);
});

test("raw error event is captured before the event handler throws", async () => {
  const failure = 'event: error\ndata: {"message":"failed"}\n\n';
  let raw = "";
  await assert.rejects(readSSE(response(failure), (event, data) => {
    if (event === "error") throw new Error(data.message);
  }, text => { raw += text; }), /failed/);
  assert.equal(raw, failure);
});
