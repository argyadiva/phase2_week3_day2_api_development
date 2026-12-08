"""Cafe API. Read in order: normal response, streaming, then optional memory."""

import asyncio
import json
import logging
from contextlib import aclosing, asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage, AIMessageChunk
from pydantic import BaseModel, ConfigDict, Field

from agent import RUN_CONFIG, RUN_TIMEOUT_SECONDS, build_agent, text_only

STATIC = Path(__file__).with_name("static")
logger = logging.getLogger(__name__)
FAILURE_MESSAGE = "The agent could not finish. Check the model configuration or try again."
MAX_MEMORY_TURNS = 10


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Prepare one agent and empty conversation storage when the server starts.
    app.state.agent = build_agent()
    app.state.conversations = {}
    app.state.conversation_locks = {}
    yield


app = FastAPI(title="Cafe Agent: Notebook to API", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    message: str = Field(strict=True, min_length=1, max_length=1000)


class ChatResponse(BaseModel):
    answer: str


@app.get("/", include_in_schema=False)
async def home():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
async def health():
    """Check the server, without calling the model."""
    return {"status": "ok"}


async def run_agent(messages: list) -> dict:
    """Used by normal and memory chat. Return the answer and complete history."""
    # app is our FastAPI application; startup stored the agent in app.state.
    agent = app.state.agent
    agent_input = {"messages": messages}
    try:
        # Wait for a complete answer, with a time limit for the whole run.
        async with asyncio.timeout(RUN_TIMEOUT_SECONDS):
            result = await agent.ainvoke(agent_input, config=RUN_CONFIG)

        final_message = result["messages"][-1]
        answer = text_only(final_message)
        if not isinstance(final_message, AIMessage) or not answer.strip():
            raise ValueError("No assistant text returned")
        return {"answer": answer, "messages": result["messages"]}
    except TimeoutError:
        raise HTTPException(504, "The agent took too long. Try a shorter question.") from None
    except Exception as exc:
        # Do not send private provider error details to the client.
        logger.warning("Chat failed (%s)", type(exc).__name__)
        raise HTTPException(502, FAILURE_MESSAGE) from None


# 1. NORMAL RESPONSE: send a question, wait, return one JSON answer.
@app.post("/chat", response_model=ChatResponse)
async def chat(body: ChatRequest):
    messages = [{"role": "user", "content": body.message}]
    result = await run_agent(messages)
    return {"answer": result["answer"]}


def sse(event: str, data: dict) -> str:
    """Format an SSE event. The blank line marks its end."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def stream_events(message: str):
    """Send text pieces as they arrive, then done; send error if the run fails."""
    agent = app.state.agent
    messages = [{"role": "user", "content": message}]
    agent_input = {"messages": messages}
    sent_text = False
    try:
        async with asyncio.timeout(RUN_TIMEOUT_SECONDS):
            # astream gives us pieces rather than a completed result.
            agent_stream = agent.astream(
                agent_input, config=RUN_CONFIG, stream_mode="messages",
            )
            # Close the stream when finished, on error, or on cancellation.
            async with aclosing(agent_stream) as stream:
                async for chunk, metadata in stream:
                    if not isinstance(chunk, AIMessageChunk):
                        continue
                    text = text_only(chunk)
                    if text:
                        if text.strip():
                            sent_text = True
                        yield sse("delta", {"text": text})
        if not sent_text:
            raise ValueError("No assistant text returned")
        yield sse("done", {})
    except TimeoutError:
        yield sse("error", {"message": "The agent took too long. Try a shorter question."})
    except Exception as exc:
        logger.warning("Stream failed (%s)", type(exc).__name__)
        yield sse("error", {"message": FAILURE_MESSAGE})


# 2. SSE RESPONSE: the browser receives each event without waiting for the end.
@app.post("/chat/stream", response_class=StreamingResponse,
          responses={200: {"content": {"text/event-stream": {}}}})
async def chat_stream(body: ChatRequest):
    events = stream_events(body.message)
    return StreamingResponse(
        events,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


class MemoryChatRequest(ChatRequest):
    # Classroom labels, not authentication. Use fictional data only.
    user_id: str = Field(strict=True, min_length=1, max_length=64)
    conversation_id: str = Field(strict=True, min_length=1, max_length=64)


class MemoryChatResponse(ChatResponse):
    user_id: str
    conversation_id: str


# 3. MEMORY RESPONSE: add previous messages before calling the same agent.
@app.post("/chat/memory", response_model=MemoryChatResponse)
async def chat_memory(body: MemoryChatRequest):
    """Same IDs continue the history. IDs are not login. Restart clears memory."""
    key = (body.user_id, body.conversation_id)
    conversations = app.state.conversations
    locks = app.state.conversation_locks

    # Only one turn at a time for this conversation, to avoid lost messages.
    if key not in locks:
        locks[key] = asyncio.Lock()
    lock = locks[key]
    if lock.locked():
        raise HTTPException(409, "This conversation is answering. Wait before sending another turn.")

    async with lock:
        # Read history and keep this exercise's conversations short.
        history = conversations.get(key, [])
        turns = 0
        for message in history:
            if message.type == "human":
                turns += 1
        if turns >= MAX_MEMORY_TURNS:
            raise HTTPException(
                409, f"This demo allows {MAX_MEMORY_TURNS} turns. Use a new conversation_id to start fresh.",
            )

        # Add the new question without changing saved history yet.
        new_message = {"role": "user", "content": body.message}
        messages = history + [new_message]
        result = await run_agent(messages)

        # Save only a successful run, including its tool calls and results.
        conversations[key] = result["messages"]
        return {
            "answer": result["answer"],
            "user_id": body.user_id,
            "conversation_id": body.conversation_id,
        }
