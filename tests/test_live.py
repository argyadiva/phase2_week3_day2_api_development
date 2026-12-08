"""Explicitly opt in: python -m pytest -m live. May incur provider charges."""

import pytest
from fastapi.testclient import TestClient

import main
from agent import RUN_CONFIG, build_agent
from langchain_core.messages import ToolMessage


@pytest.mark.live
def test_live_tool_call():
    result = build_agent().invoke(
        {"messages": [{"role": "user", "content": "Use get_menu_price to check the price of latte."}]},
        config=RUN_CONFIG,
    )
    assert any(isinstance(message, ToolMessage) and "30,000" in message.content for message in result["messages"])


@pytest.mark.live
def test_live_normal_and_stream():
    with TestClient(main.app) as client:
        normal = client.post("/chat", json={"message": "How much is a latte?"})
        assert normal.status_code == 200
        assert normal.json()["answer"].strip()
        with client.stream("POST", "/chat/stream", json={"message": "How much is a latte?"}) as response:
            lines = list(response.iter_lines())
        assert "event: delta" in lines
        assert lines.count("event: done") == 1
        assert "event: error" not in lines
