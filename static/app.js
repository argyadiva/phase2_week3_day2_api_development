import { readSSE } from "/static/sse.mjs";

const input = document.querySelector("#message");
const answer = document.querySelector("#answer");
const status = document.querySelector("#status");
const buttons = [...document.querySelectorAll("button")];

async function ask(streaming) {
  if (!input.value.trim()) { status.textContent = "Please enter a question."; return; }
  buttons.forEach(button => { button.disabled = true; });
  answer.textContent = "";
  status.textContent = "Waiting for the agent…";
  const started = performance.now();
  let firstText;
  let deltaCount = 0;
  const mode = streaming ? "stream" : "normal";
  const trace = {
    request: document.querySelector(`#${mode}-request`),
    headers: document.querySelector(`#${mode}-headers`),
    body: document.querySelector(`#${mode}-body`),
    summary: document.querySelector(`#${mode}-summary`),
  };
  const endpoint = streaming ? "/chat/stream" : "/chat";
  const headers = {
    "Content-Type": "application/json",
    "Accept": streaming ? "text/event-stream" : "application/json",
  };
  // Display exactly the body and explicit headers passed to fetch().
  const requestBody = JSON.stringify({ message: input.value }, null, 2);
  trace.request.textContent = `POST ${endpoint}\n${Object.entries(headers).map(([name, value]) => `${name}: ${value}`).join("\n")}\n\n${requestBody}`;
  trace.headers.textContent = "Waiting for response headers…";
  trace.body.textContent = "";
  trace.summary.textContent = "Request sent · waiting…";
  try {
    const response = await fetch(endpoint, {
      method: "POST",
      headers,
      body: requestBody,
    });
    const selectedHeaders = ["content-type", "cache-control", "x-accel-buffering"]
      .filter(name => response.headers.has(name))
      .map(name => `${name}: ${response.headers.get(name)}`);
    trace.headers.textContent = `HTTP ${response.status}${response.statusText ? ` ${response.statusText}` : ""}\n${selectedHeaders.join("\n")}`;
    if (!response.ok) {
      trace.body.textContent = await response.text();
      throw new Error(`Request failed (HTTP ${response.status}). Check your input or server configuration.`);
    }
    if (streaming) {
      if (!response.headers.get("content-type")?.includes("text/event-stream")) {
        trace.body.textContent = await response.text();
        throw new Error("Expected an SSE response, but received a different content type.");
      }
      await readSSE(response, (event, data) => {
        if (event === "error") {
          trace.summary.textContent = `${deltaCount} delta events · error`;
          throw new Error(data.message);
        }
        if (event === "delta") {
          deltaCount += 1;
          trace.summary.textContent = `${deltaCount} delta events · receiving…`;
          firstText ??= (performance.now() - started) / 1000;
          answer.textContent += data.text;
          status.textContent = `Streaming… First text after ${firstText.toFixed(2)} s.`;
        }
        if (event === "done") trace.summary.textContent = `${deltaCount} delta events · done`;
      }, text => {
        // Capture decoded transport text before parsing; even error frames stay visible.
        const follow = trace.body.scrollTop + trace.body.clientHeight >= trace.body.scrollHeight - 24;
        trace.body.textContent += text;
        if (follow) trace.body.scrollTop = trace.body.scrollHeight;
      });
    } else {
      const rawBody = await response.text();
      trace.body.textContent = rawBody;
      answer.textContent = JSON.parse(rawBody).answer;
      trace.summary.textContent = "One complete JSON response";
    }
    const elapsed = (performance.now() - started) / 1000;
    status.textContent = `Complete in ${elapsed.toFixed(2)} s.${streaming && firstText !== undefined ? ` First text: ${firstText.toFixed(2)} s.` : ""}`;
  } catch (error) {
    if (!trace.summary.textContent.endsWith("· error")) trace.summary.textContent = "Request failed or incomplete";
    status.textContent = `${error.message} Any text shown may be incomplete.`;
  } finally {
    buttons.forEach(button => { button.disabled = false; });
  }
}

document.querySelector("#normal").addEventListener("click", () => ask(false));
document.querySelector("#stream").addEventListener("click", () => ask(true));
