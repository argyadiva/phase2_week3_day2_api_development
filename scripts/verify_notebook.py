"""Execute the complete notebook against a LOCAL SCRIPTED provider, with no billing.

This is instructor verification code, not a fallback provider in the application.
It exercises ChatOpenAI, real create_agent tool calls, local HTTP and SSE end to end.
"""

import asyncio
import json
import os
import socket
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import nbformat
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from main import app as cafe_app  # noqa: E402

provider = FastAPI()
provider_calls = []


@provider.post("/v1/chat/completions")
async def completions(request: Request):
    body = await request.json()
    provider_calls.append(body)
    last = body["messages"][-1]
    after_tool = last["role"] == "tool"
    memory_question = last["role"] == "user" and "favorite menu item" in last.get("content", "").lower()
    if memory_question:
        # Test-only reply based on the supplied transcript, not hidden model state.
        remembered_tea = any(
            entry["role"] == "user" and "my favorite menu item is tea" in entry.get("content", "").lower()
            for entry in body["messages"]
        )
        answer = "Your favorite menu item is tea." if remembered_tea else "I do not know your favorite menu item yet."
        message = {"role": "assistant", "content": answer}
    elif after_tool:
        message = {"role": "assistant", "content": f"Menu says: {last['content']}"}
    else:
        item = "pizza" if "pizza" in last.get("content", "").lower() else "latte"
        message = {"role": "assistant", "content": None, "tool_calls": [{
            "id": "offline-call-1", "type": "function",
            "function": {"name": "get_menu_price", "arguments": json.dumps({"item": item})},
        }]}
    finish = "tool_calls" if message.get("tool_calls") else "stop"
    if not body.get("stream"):
        return {
            "id": "offline-completion", "object": "chat.completion", "created": 1,
            "model": "offline-test-model", "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

    async def chunks():
        if memory_question:
            deltas = [{"role": "assistant", "content": message["content"]}]
        elif after_tool:
            deltas = [{"role": "assistant", "content": "Menu says: "}, {"content": last["content"]}]
        else:
            call = {**message["tool_calls"][0], "index": 0}
            deltas = [{"role": "assistant", "tool_calls": [call]}]
        for delta in [*deltas, {}]:
            chunk = {
                "id": "offline-completion", "object": "chat.completion.chunk", "created": 1,
                "model": "offline-test-model", "choices": [{"index": 0, "delta": delta,
                    "finish_reason": finish if not delta else None}],
            }
            yield f"data: {json.dumps(chunk)}\n\n"
            await asyncio.sleep(0)
        yield "data: [DONE]\n\n"

    return StreamingResponse(chunks(), media_type="text/event-stream")


@contextmanager
def serve(app):
    """Bind an unused loopback port and shut down even if verification fails."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(128)
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="on"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("Local verification server did not start")
                time.sleep(0.02)
            yield f"http://127.0.0.1:{port}"
        finally:
            server.should_exit = True
            thread.join(timeout=10)


def verify():
    keys = ["API_KEY", "AGENT_MODEL", "API_BASE_URL", "LAB_API_URL", "LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"]
    previous = {key: os.environ.get(key) for key in keys}
    try:
        os.environ.update(API_KEY="offline-test-key", AGENT_MODEL="offline-test-model",
                          LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")
        with serve(provider) as provider_url:
            os.environ["API_BASE_URL"] = provider_url + "/v1"
            with serve(cafe_app) as cafe_url, tempfile.TemporaryDirectory(prefix="m12-kernel-") as folder:
                os.environ["LAB_API_URL"] = cafe_url
                # Explicitly use this environment's Python; no global kernel installation.
                kernel = Path(folder) / "lab-python"
                kernel.mkdir()
                (kernel / "kernel.json").write_text(json.dumps({
                    "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                    "display_name": "Module 12 offline verification", "language": "python",
                }), encoding="utf-8")
                notebook = nbformat.read(ROOT / "walkthrough.ipynb", as_version=4)
                # Exercise the optional branch only in this in-memory test copy.
                # The distributed notebook keeps the extra billable requests off.
                for cell in notebook.cells:
                    if "optional-memory-setting" in cell.metadata.get("tags", []):
                        assert "RUN_MEMORY_DEMO = False" in cell.source
                        cell.source = cell.source.replace("RUN_MEMORY_DEMO = False", "RUN_MEMORY_DEMO = True")
                nbformat.validate(notebook)
                client = NotebookClient(notebook, timeout=90, kernel_name="lab-python",
                                        resources={"metadata": {"path": str(ROOT)}})
                client.km = client.create_kernel_manager()
                client.km.kernel_spec_manager = KernelSpecManager(kernel_dirs=[folder])
                client.execute()
                errors = [output for cell in notebook.cells if cell.cell_type == "code"
                          for output in cell.outputs if output.output_type == "error"]
                assert not errors
                assert any(body.get("stream") for body in provider_calls)
                assert any(body["messages"][-1]["role"] == "tool" for body in provider_calls)
                maya = cafe_app.state.conversations[("maya", "notebook-memory")]
                budi = cafe_app.state.conversations[("budi", "notebook-memory")]
                assert sum(message.type == "human" for message in maya) == 2
                assert "tea" in maya[-1].content
                assert sum(message.type == "human" for message in budi) == 1
                assert "tea" not in budi[-1].content
                print(f"PASS: {len(notebook.cells)} notebook cells executed; {len(provider_calls)} local scripted provider calls.")
                print("Real HTTP + ChatOpenAI + tools + JSON + SSE + optional memory verified. No live provider called.")
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


if __name__ == "__main__":
    verify()
