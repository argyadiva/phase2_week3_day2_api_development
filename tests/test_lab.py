"""Offline engineering checks. ScriptedModel is a test double, not a real LLM."""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient
from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

import agent
import main


class ScriptedModel(BaseChatModel):
    @property
    def _llm_type(self):
        return "offline-scripted-cafe-test"

    def bind_tools(self, tools, **kwargs):
        return self

    def _reply(self, messages):
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content=f"Menu says: {messages[-1].content}")
        question = messages[-1].content.lower()
        item = "pizza" if "pizza" in question else "latte"
        return AIMessage(content="", tool_calls=[
            {"name": "get_menu_price", "args": {"item": item}, "id": "lookup-1", "type": "tool_call"}
        ])

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=self._reply(messages))])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        reply = self._reply(messages)
        if reply.tool_calls:
            yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=[{
                "name": "get_menu_price", "args": json.dumps(reply.tool_calls[0]["args"]),
                "id": "lookup-1", "index": 0,
            }]))
        else:
            for text in ["Menu says: ", messages[-1].content]:
                yield ChatGenerationChunk(message=AIMessageChunk(content=text))


def offline_agent():
    return create_agent(model=ScriptedModel(), tools=[agent.get_menu_price], system_prompt=agent.SYSTEM_PROMPT)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "build_agent", offline_agent)
    with TestClient(main.app) as client:
        yield client


def frames(response):
    result = []
    for frame in response.text.strip().split("\n\n"):
        event, data = frame.split("\n")
        result.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return result


def test_tool_known_unknown_and_normalization():
    assert agent.get_menu_price.invoke({"item": " LATTE "}) == "latte: IDR 30,000"
    assert "not found" in agent.get_menu_price.invoke({"item": "pizza"})
    assert "not found" in agent.get_menu_price.invoke({"item": ""})


def test_actual_create_agent_executes_tool():
    result = offline_agent().invoke({"messages": [{"role": "user", "content": "latte"}]})
    assert result["messages"][1].tool_calls[0]["name"] == "get_menu_price"
    assert isinstance(result["messages"][2], ToolMessage)
    assert "30,000" in result["messages"][2].content
    assert "30,000" in result["messages"][-1].content


def test_normal_and_stream_with_real_agent_graph(client):
    normal = client.post("/chat", json={"message": "How much is a latte?"})
    assert normal.status_code == 200
    assert "30,000" in normal.json()["answer"]
    response = client.post("/chat/stream", json={"message": "How much is a latte?"})
    assert response.headers["content-type"].startswith("text/event-stream")
    events = frames(response)
    assert [event for event, _ in events] == ["delta", "delta", "done"]
    assert "".join(data["text"] for event, data in events if event == "delta") == normal.json()["answer"]
    assert "lookup-1" not in response.text


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
@pytest.mark.parametrize("body", [{}, {"message": ""}, {"message": "  \n "},
                                  {"message": "x" * 1001}, {"message": 123},
                                  {"message": None}, {"message": []}])
def test_invalid_input_never_calls_agent(client, path, body):
    class MustNotRun:
        def __getattr__(self, name):
            raise AssertionError("Validation should run before the agent")
    main.app.state.agent = MustNotRun()
    assert client.post(path, json=body).status_code == 422


@pytest.mark.parametrize("length", [1, 1000])
def test_length_boundaries_and_no_shared_history(client, length):
    calls = []

    class Recorder:
        async def ainvoke(self, payload, **kwargs):
            calls.append(payload)
            return {"messages": [AIMessage(content="ok")]}

    main.app.state.agent = Recorder()
    for _ in range(2):
        assert client.post("/chat", json={"message": "x" * length}).status_code == 200
    assert all(len(call["messages"]) == 1 for call in calls)
    assert calls[0] is not calls[1]


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
def test_unknown_item(client, path):
    response = client.post(path, json={"message": "How much is pizza?"})
    assert response.status_code == 200
    assert "not found" in response.text


def test_lifespan_builds_agent_once(monkeypatch):
    builds = []

    def build():
        builds.append(True)
        return offline_agent()

    monkeypatch.setattr(main, "build_agent", build)
    with TestClient(main.app) as client:
        client.post("/chat", json={"message": "latte"})
        client.post("/chat/stream", json={"message": "latte"})
    assert len(builds) == 1


def test_health_and_web_page(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert "Normal response" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/sse.mjs").status_code == 200


def test_sse_framing_and_filtering():
    frame = main.sse("delta", {"text": "First\nSecond ☕"})
    assert frame.endswith("\n\n")
    assert len(frame.strip().splitlines()) == 2
    chunk = AIMessageChunk(content=[
        {"type": "text", "text": "visible"},
        {"type": "reasoning", "reasoning": "hidden"},
        {"type": "tool_call", "name": "hidden", "args": {}},
    ])
    assert agent.text_only(chunk) == "visible"


class BrokenAgent:
    async def ainvoke(self, *args, **kwargs):
        raise RuntimeError("SECRET_KEY provider internals")

    async def astream(self, *args, **kwargs):
        yield AIMessageChunk(content="Partial"), {}
        raise RuntimeError("SECRET_KEY provider internals")


def test_sanitized_failure_after_partial_text(client):
    main.app.state.agent = BrokenAgent()
    normal = client.post("/chat", json={"message": "latte"})
    assert normal.status_code == 502
    stream = client.post("/chat/stream", json={"message": "latte"})
    assert stream.status_code == 200
    assert [kind for kind, _ in frames(stream)] == ["delta", "error"]
    assert "SECRET_KEY" not in normal.text + stream.text


def test_empty_answer_is_failure(client):
    class EmptyAgent:
        async def ainvoke(self, *args, **kwargs):
            return {"messages": [AIMessage(content="")]}

        async def astream(self, *args, **kwargs):
            yield AIMessageChunk(content="", tool_call_chunks=[{
                "name": "secret", "args": "{}", "id": "a", "index": 0,
            }]), {}

    main.app.state.agent = EmptyAgent()
    assert client.post("/chat", json={"message": "latte"}).status_code == 502
    assert [kind for kind, _ in frames(client.post("/chat/stream", json={"message": "latte"}))] == ["error"]


def test_timeout_is_terminal(client, monkeypatch):
    class SlowAgent:
        async def ainvoke(self, *args, **kwargs):
            await asyncio.sleep(10)

        async def astream(self, *args, **kwargs):
            await asyncio.sleep(10)
            yield AIMessageChunk(content="too late"), {}

    monkeypatch.setattr(main, "RUN_TIMEOUT_SECONDS", 0.01)
    main.app.state.agent = SlowAgent()
    assert client.post("/chat", json={"message": "latte"}).status_code == 504
    response = client.post("/chat/stream", json={"message": "latte"})
    assert [kind for kind, _ in frames(response)] == ["error"]


def test_disconnect_cancels_waiting_generation(monkeypatch):
    async def run():
        disconnected = asyncio.Event()
        closed = asyncio.Event()
        sent = []

        class WaitingAgent:
            async def astream(self, *args, **kwargs):
                try:
                    yield AIMessageChunk(content="first"), {}
                    await asyncio.sleep(30)
                finally:
                    closed.set()

        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1", "method": "POST", "scheme": "http",
            "path": "/chat/stream", "raw_path": b"/chat/stream", "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "client": ("127.0.0.1", 1234), "server": ("127.0.0.1", 8000),
        }
        first_receive = True

        async def receive():
            nonlocal first_receive
            if first_receive:
                first_receive = False
                return {"type": "http.request", "body": b'{"message":"latte"}', "more_body": False}
            await disconnected.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)
            if b"event: delta" in message.get("body", b""):
                disconnected.set()

        monkeypatch.setattr(main, "build_agent", WaitingAgent)
        async with main.lifespan(main.app):
            await asyncio.wait_for(main.app(scope, receive, send), timeout=2)
        assert closed.is_set()
        assert not any(b"event: done" in item.get("body", b"") for item in sent)

    asyncio.run(run())


def test_configuration_is_explicit_and_uses_chat_completions(monkeypatch):
    monkeypatch.setattr(agent, "load_dotenv", lambda *args: None)
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("AGENT_MODEL", raising=False)
    with pytest.raises(ValueError, match="API_KEY and AGENT_MODEL"):
        agent.build_agent()
    monkeypatch.setenv("API_KEY", "offline-test-key")
    monkeypatch.setenv("AGENT_MODEL", "offline-model")
    monkeypatch.setenv("API_BASE_URL", "http://127.0.0.1:9999/v1")
    settings = {}

    def model(**kwargs):
        settings.update(kwargs)
        return ScriptedModel()

    monkeypatch.setattr(agent, "ChatOpenAI", model)
    agent.build_agent()
    assert settings["use_responses_api"] is False
    assert settings["base_url"] == "http://127.0.0.1:9999/v1"
    assert settings["max_retries"] == 0
    assert settings["timeout"] == 30


def test_real_http_is_incremental_and_disconnect_closes_generator(monkeypatch):
    import threading
    import httpx
    from scripts.verify_notebook import serve

    closed = threading.Event()

    class WaitingAgent:
        async def astream(self, *args, **kwargs):
            try:
                yield AIMessageChunk(content="first text"), {}
                await asyncio.sleep(30)
            finally:
                closed.set()

    monkeypatch.setattr(main, "build_agent", WaitingAgent)
    with serve(main.app) as url:
        with httpx.stream("POST", url + "/chat/stream", json={"message": "latte"}, timeout=3) as response:
            lines = response.iter_lines()
            assert next(lines) == "event: delta"
            assert json.loads(next(lines).removeprefix("data: ")) == {"text": "first text"}
            # Receiving this before the 30-second wait finishes proves incremental delivery.
        assert closed.wait(timeout=3), "Closing the HTTP client must cancel the waiting generation"


def test_recursion_limit_stops_endless_tool_calls():
    from langgraph.errors import GraphRecursionError

    class LoopingModel(ScriptedModel):
        def _reply(self, messages):
            return AIMessage(content="", tool_calls=[{
                "name": "get_menu_price", "args": {"item": "latte"}, "id": "loop", "type": "tool_call",
            }])

    graph = create_agent(model=LoopingModel(), tools=[agent.get_menu_price])
    with pytest.raises(GraphRecursionError):
        graph.invoke({"messages": [{"role": "user", "content": "latte"}]}, config=agent.RUN_CONFIG)


class RememberingModel(ScriptedModel):
    """Answer using supplied messages, never model-instance state."""

    def _reply(self, messages):
        choices = [message.content.removeprefix("I choose ") for message in messages
                   if isinstance(message, HumanMessage) and message.content.startswith("I choose ")]
        if messages[-1].content.startswith("I choose "):
            return AIMessage(content="Noted.")
        return AIMessage(content=choices[-1] if choices else "No earlier choice in this conversation.")

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        yield ChatGenerationChunk(message=AIMessageChunk(content=self._reply(messages).content))


def remembering_agent():
    return create_agent(model=RememberingModel(), tools=[agent.get_menu_price], system_prompt=agent.SYSTEM_PROMPT)


def test_memory_follow_up_and_user_conversation_isolation(client):
    main.app.state.agent = remembering_agent()

    def ask(user, conversation, text):
        response = client.post("/chat/memory", json={
            "user_id": user, "conversation_id": conversation, "message": text,
        })
        assert response.status_code == 200
        assert response.json()["user_id"] == user
        assert response.json()["conversation_id"] == conversation
        return response.json()["answer"]

    ask("maya", "cafe-1", "I choose tea")
    assert ask("maya", "cafe-1", "What did I choose?") == "tea"
    assert "No earlier choice" in ask("budi", "cafe-1", "What did I choose?")
    assert "No earlier choice" in ask("maya", "cafe-2", "What did I choose?")
    ask("budi", "cafe-1", "I choose espresso")
    assert ask("budi", "cafe-1", "What did I choose?") == "espresso"
    assert ask("maya", "cafe-1", "What did I choose?") == "tea"


def test_memory_key_avoids_ambiguous_id_concatenation(client):
    main.app.state.agent = remembering_agent()
    client.post("/chat/memory", json={"user_id": "a:b", "conversation_id": "c", "message": "I choose tea"})
    response = client.post("/chat/memory", json={"user_id": "a", "conversation_id": "b:c", "message": "What did I choose?"})
    assert "No earlier choice" in response.json()["answer"]


def test_original_endpoints_do_not_use_memory(client):
    main.app.state.agent = remembering_agent()
    client.post("/chat/memory", json={"user_id": "maya", "conversation_id": "one", "message": "I choose tea"})
    response = client.post("/chat", json={"message": "What did I choose?"})
    assert "No earlier choice" in response.json()["answer"]
    response = client.post("/chat/stream", json={"message": "What did I choose?"})
    assert "No earlier choice" in response.text


@pytest.mark.parametrize("fields", [
    {}, {"user_id": "maya"}, {"user_id": "", "conversation_id": "one"},
    {"user_id": "maya", "conversation_id": " "}, {"user_id": 2, "conversation_id": "one"},
    {"user_id": "x" * 65, "conversation_id": "one"},
    {"user_id": "maya", "conversation_id": "x" * 65},
])
def test_memory_ids_are_required_and_validated(client, fields):
    assert client.post("/chat/memory", json={**fields, "message": "hello"}).status_code == 422
    assert main.app.state.conversations == {}


def test_memory_preserves_tool_call_history(client):
    for text in ["How much is a latte?", "Tell me again."]:
        response = client.post("/chat/memory", json={"user_id": "maya", "conversation_id": "one", "message": text})
        assert response.status_code == 200
    history = main.app.state.conversations[("maya", "one")]
    assert sum(isinstance(message, HumanMessage) for message in history) == 2
    assert sum(isinstance(message, ToolMessage) for message in history) == 2


def test_memory_failure_and_timeout_do_not_replace_history(client, monkeypatch):
    main.app.state.agent = remembering_agent()
    payload = {"user_id": "maya", "conversation_id": "one", "message": "I choose tea"}
    client.post("/chat/memory", json=payload)
    previous = list(main.app.state.conversations[("maya", "one")])
    main.app.state.agent = BrokenAgent()
    assert client.post("/chat/memory", json={**payload, "message": "next"}).status_code == 502
    assert main.app.state.conversations[("maya", "one")] == previous

    class SlowAgent:
        async def ainvoke(self, *args, **kwargs):
            await asyncio.sleep(10)

    monkeypatch.setattr(main, "RUN_TIMEOUT_SECONDS", 0.01)
    main.app.state.agent = SlowAgent()
    assert client.post("/chat/memory", json=payload).status_code == 504
    assert main.app.state.conversations[("maya", "one")] == previous
    assert not main.app.state.conversation_locks[("maya", "one")].locked()


def test_memory_turn_limit(client, monkeypatch):
    main.app.state.agent = remembering_agent()
    monkeypatch.setattr(main, "MAX_MEMORY_TURNS", 1)
    payload = {"user_id": "maya", "conversation_id": "one", "message": "I choose tea"}
    assert client.post("/chat/memory", json=payload).status_code == 200
    assert client.post("/chat/memory", json=payload).status_code == 409
    assert client.post("/chat/memory", json={**payload, "conversation_id": "two"}).status_code == 200


def test_memory_overlap_rejected_and_other_conversation_allowed(monkeypatch):
    import httpx

    async def run():
        started = asyncio.Event()
        release = asyncio.Event()

        class WaitingAgent:
            async def ainvoke(self, payload, **kwargs):
                if payload["messages"][-1]["content"] == "wait":
                    started.set()
                    await release.wait()
                return {"messages": [HumanMessage(content="hello"), AIMessage(content="ok")]}

        monkeypatch.setattr(main, "build_agent", WaitingAgent)
        async with main.lifespan(main.app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test") as api:
                payload = {"user_id": "maya", "conversation_id": "one", "message": "wait"}
                first = asyncio.create_task(api.post("/chat/memory", json=payload))
                try:
                    await asyncio.wait_for(started.wait(), timeout=2)
                    assert (await api.post("/chat/memory", json={**payload, "message": "another"})).status_code == 409
                    assert (await api.post("/chat/memory", json={**payload, "user_id": "budi", "message": "hello"})).status_code == 200
                finally:
                    release.set()
                    assert (await first).status_code == 200
                assert not main.app.state.conversation_locks[("maya", "one")].locked()

    asyncio.run(run())


def test_memory_lost_on_restart(monkeypatch):
    monkeypatch.setattr(main, "build_agent", remembering_agent)
    with TestClient(main.app) as client:
        client.post("/chat/memory", json={"user_id": "maya", "conversation_id": "one", "message": "I choose tea"})
    with TestClient(main.app) as client:
        response = client.post("/chat/memory", json={"user_id": "maya", "conversation_id": "one", "message": "What did I choose?"})
        assert "No earlier choice" in response.json()["answer"]
